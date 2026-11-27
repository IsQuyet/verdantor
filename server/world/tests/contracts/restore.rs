//! 盘上恢复加载、未确认暂缓重试、空间准入与跨运行候选隔离合同测试。

use edit::{EditCommand, EditContent, OpId, Precondition};
use space::{SpaceId, WorldPos};
use voxel::Lookup;
use world::{
    ChunkReplacement, EditPublishError, InstallOutcome, InterestId, InterestOrder, LoadOutcome,
    Residency, ResidencyError, WorldEditPreparation,
};
use world_state::{
    BrickChanges, ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, RunEpoch, SavedWatermark,
    StateError, WorldId, WorldRun,
};

use super::fixtures::{
    accounting_bounds, accounting_key, fill_residents, generator, limits, run, shared_directory,
    shared_generator,
};

fn restored_snapshot(
    run: WorldRun,
    key: space::ChunkKey,
    gen_id: world_state::GenerationId,
    baseline: content::ContentChunk,
    seq: CommitSeq,
) -> Result<LoadOutcome, StateError> {
    ChunkSnapshot::new(
        key,
        gen_id,
        baseline,
        [
            ColumnVersion::BASELINE,
            ColumnVersion::from_commit(seq),
            ColumnVersion::BASELINE,
        ],
        CommitPoint::new(run, seq),
        BrickChanges::uniform(seq),
    )
    .map(LoadOutcome::Ready)
}

// 恢复加载支持暂缓阻塞重试，并显式拒绝加载失败与越过发布切点的未来快照。
#[test]
fn run_with_handles_deferred_and_rejects_failed_or_future_loads() {
    let run2 = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST.next().unwrap(),
    };
    let resumed = CommitPoint::new(run2, CommitSeq::new(10));
    let mut residency =
        Residency::new_at(run2, resumed, generator(), limits(16, 4, 4, 1_000_000)).unwrap();
    let bounds = accounting_bounds(0, 0);
    let key = accounting_key(0);
    residency
        .set_interest(
            InterestId(1),
            bounds,
            bounds,
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();

    let job = residency.load_requests(1).unwrap().pop().unwrap();
    let mut scratch = worldgen::Scratch::default();
    let completion = job.run_with(&mut scratch, |_, _, _| Ok::<_, &str>(LoadOutcome::Deferred));
    assert_eq!(
        residency.complete(completion).unwrap(),
        InstallOutcome::Deferred
    );
    assert_eq!(residency.stats().blocked, 0);
    assert_eq!(residency.deferred_count(), 1);
    assert!(residency.retry(key));

    let job = residency.load_requests(1).unwrap().pop().unwrap();
    let completion = job.run_with(&mut scratch, |_, _, _| {
        Err::<LoadOutcome, _>("读盘校验失败")
    });
    assert!(matches!(
        residency.complete(completion),
        Err(ResidencyError::Load { key: failed_key, ref message })
            if failed_key == key && message == "读盘校验失败"
    ));
    assert!(residency.retry(key));

    let job = residency.load_requests(1).unwrap().pop().unwrap();
    let completion = job.run_with(&mut scratch, |k, gen_id, baseline| {
        restored_snapshot(run2, k, gen_id, baseline, CommitSeq::new(11))
    });
    assert_eq!(
        residency.complete(completion),
        Err(ResidencyError::SourceMismatch { key })
    );
    assert!(residency.retry(key));
}

// 旧世代已耐久快照卸载后再次加载，恢复出完全一致的 BrickChanges 与 revision_id。
#[test]
fn restored_previous_epoch_snapshot_preserves_revision_after_evict_reload() {
    let run2 = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST.next().unwrap(),
    };
    let resumed = CommitPoint::new(run2, CommitSeq::new(10));
    let mut residency =
        Residency::new_at(run2, resumed, generator(), limits(16, 4, 4, 1_000_000)).unwrap();
    let bounds = accounting_bounds(0, 0);
    let key = accounting_key(0);
    residency
        .set_interest(
            InterestId(1),
            bounds,
            bounds,
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();

    let mut scratch = worldgen::Scratch::default();
    let restored_seq = CommitSeq::new(7);
    let job = residency.load_requests(1).unwrap().pop().unwrap();
    assert_eq!(
        residency
            .complete(job.run_with(&mut scratch, |k, g, b| {
                restored_snapshot(run2, k, g, b, restored_seq)
            }))
            .unwrap(),
        InstallOutcome::Installed
    );
    let Lookup::Known(first) = residency.snapshot(key) else {
        panic!("恢复快照应已驻留");
    };
    let first_revision = first.revision_id();
    let first_bricks = first.brick_changes().clone();

    residency.remove_interest(InterestId(1));
    assert_eq!(
        residency
            .evict_saved(4, SavedWatermark::from_confirmed(resumed))
            .unwrap(),
        vec![key]
    );
    residency
        .set_interest(
            InterestId(2),
            bounds,
            bounds,
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    let job = residency.load_requests(1).unwrap().pop().unwrap();
    assert_eq!(
        residency
            .complete(job.run_with(&mut scratch, |k, g, b| {
                restored_snapshot(run2, k, g, b, restored_seq)
            }))
            .unwrap(),
        InstallOutcome::Installed
    );
    let Lookup::Known(reloaded) = residency.snapshot(key) else {
        panic!("再次加载后快照应已驻留");
    };
    assert_eq!(reloaded.brick_changes(), &first_bricks);
    assert_eq!(reloaded.revision_id(), first_revision);
}

// 本世代编辑在确认前占用保护槽；确认后可接纳新兴趣、卸载并精确恢复原快照。
#[test]
fn confirmed_current_epoch_snapshot_frees_admission_capacity_and_reloads() {
    let run = run();
    let saved = SavedWatermark::baseline(run);
    let mut world = Residency::new_at(
        run,
        saved.point(),
        shared_generator(false),
        limits(4, 1, 1, 1_000_000),
    )
    .unwrap();
    let id = InterestId(1);
    let first = accounting_bounds(0, 0);
    let second = accounting_bounds(1, 1);
    let key = accounting_key(0);
    let order = InterestOrder::RangeMidpoint;
    world.set_interest(id, first, first, 0, order).unwrap();
    let job = world.load_requests(1).unwrap().pop().unwrap();
    let generated = job.run_with(&mut (), |k, generation, baseline| {
        Ok::<_, StateError>(LoadOutcome::Ready(ChunkSnapshot::baseline(
            run, k, generation, baseline,
        )))
    });
    assert_eq!(
        world.complete(generated).unwrap(),
        InstallOutcome::Installed
    );

    let Lookup::Known(original) = world.snapshot(key) else {
        panic!("基线已驻留")
    };
    let mut data = original.data().data().edit();
    let index = voxel::ChunkIndex::new(0).unwrap();
    let stone = original
        .data()
        .content()
        .block_id("verdantor:stone_cube")
        .unwrap();
    data.set_block(index, stone);
    let data =
        content::ContentChunk::new(original.data().content().clone(), data.finish()).unwrap();
    let changed = world
        .publish(vec![ChunkReplacement {
            key,
            base: original.changed_at(),
            data,
        }])
        .unwrap()
        .unwrap();
    let Lookup::Known(edited) = world.snapshot(key) else {
        panic!("编辑已发布")
    };
    assert_eq!(
        world.set_interest(id, second, second, 0, order),
        Err(ResidencyError::ResidencyBudget { limit: 1 })
    );
    assert!(world.remove_interest(id));
    assert!(world.evict_saved(1, saved).unwrap().is_empty());
    let future = SavedWatermark::from_confirmed(changed.next().unwrap());
    assert_eq!(
        world.evict_saved(1, future),
        Err(ResidencyError::FutureWatermark)
    );
    assert!(matches!(world.snapshot(key), Lookup::Known(_)));

    let confirmed = saved.advance(changed).unwrap();
    assert_eq!(world.observe_saved(confirmed), Ok(true));
    assert_eq!(
        world.observe_saved(saved),
        Err(StateError::WatermarkRegression.into())
    );
    world.set_interest(id, second, second, 0, order).unwrap();
    assert_eq!(world.evict_saved(1, confirmed).unwrap(), [key]);
    assert!(matches!(world.snapshot(key), Lookup::NotResident));
    world.set_interest(id, first, first, 0, order).unwrap();
    let job = world.load_requests(1).unwrap().pop().unwrap();
    let restored = job.run_with(&mut (), |_, _, _| {
        Ok::<_, StateError>(LoadOutcome::Ready(edited.clone()))
    });
    assert_eq!(world.complete(restored).unwrap(), InstallOutcome::Installed);
    let Lookup::Known(actual) = world.snapshot(key) else {
        panic!("快照已恢复")
    };
    assert_eq!(actual.revision_id(), edited.revision_id());
    assert_eq!(actual.column_versions(), edited.column_versions());
    assert_eq!(actual.brick_changes(), edited.brick_changes());
}

// 持久实例必须走恢复器；仅生成的载荷不能覆盖可能存在的耐久状态。
#[test]
fn persistent_residency_rejects_a_generated_only_completion() {
    let run = run();
    let mut world = Residency::new_at(
        run,
        CommitPoint::baseline(run),
        shared_generator(false),
        limits(4, 1, 1, 1_000_000),
    )
    .unwrap();
    let bounds = accounting_bounds(0, 0);
    let key = accounting_key(0);
    world
        .set_interest(
            InterestId(1),
            bounds,
            bounds,
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    let job = world.load_requests(1).unwrap().pop().unwrap();
    assert_eq!(
        world.complete(job.run(&mut ())),
        Err(ResidencyError::SourceMismatch { key })
    );
    assert!(matches!(world.snapshot(key), Lookup::NotResident));
}

// 登记空间清单后，未登记空间的兴趣请求在接纳前即返回 UnknownSpace。
#[test]
fn allowed_spaces_rejects_unregistered_space_before_loading() {
    let mut directory = shared_directory(2, 1_000_000, false);
    directory.set_allowed_spaces([SpaceId(9)]);

    let foreign = accounting_bounds(0, 0);
    assert_eq!(foreign.min().space, SpaceId(1));
    assert_eq!(
        directory.set_interest(
            InterestId(1),
            foreign,
            foreign,
            0,
            InterestOrder::RangeMidpoint,
        ),
        Err(ResidencyError::UnknownSpace(SpaceId(1)))
    );
    assert_eq!(directory.desired_len(), 0);
}

// 即使两个独立世界拥有相同均匀基线和内容身份，跨运行旧候选也不得发布到新世界。
#[test]
fn cross_run_candidate_is_rejected_even_on_identical_uniform_baseline() {
    let mut world_a = shared_directory(2, 1_000_000, false);
    let mut world_b = shared_directory(2, 1_000_000, false);
    let bounds = accounting_bounds(0, 0);
    for directory in [&mut world_a, &mut world_b] {
        directory
            .set_interest(
                InterestId(1),
                bounds,
                bounds,
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        fill_residents(directory);
    }

    let origin = accounting_key(0).origin();
    let target = WorldPos::new(
        origin.space,
        [
            origin.coords[0] + 1,
            origin.coords[1] + 1,
            origin.coords[2] + 1,
        ],
    );
    let stone = world_a
        .content()
        .block_id("verdantor:stone_cube")
        .expect("基础内容含石块");
    let cmd = EditCommand::place_voxel(
        OpId::FIRST,
        target,
        EditContent::Block(stone),
        Precondition::None,
    );
    let WorldEditPreparation::Candidate(candidate_from_a) =
        world_a.evaluate_edit(&cmd).expect("世界 A 计算候选成功")
    else {
        panic!("应产生候选");
    };

    let err = world_b
        .publish_candidate(&candidate_from_a, |_, _| -> Result<(), &'static str> {
            Ok(())
        })
        .expect_err("跨运行旧候选必须被世界 B 拒绝");
    assert_eq!(
        err,
        EditPublishError::Residency(ResidencyError::State(StateError::RunMismatch))
    );
    assert_eq!(
        world_b.published_at(),
        CommitPoint::baseline(world_b.run_id())
    );
}

// 暂缓状态独立于容量阻塞：驱逐其他区域不会提前唤醒暂缓项，移除最后兴趣会自动清理暂缓槽位，
// 显式按预算 resume_deferred 才会重新排队。
#[test]
fn deferred_state_is_isolated_from_eviction_and_dropped_with_last_interest() {
    let mut directory = shared_directory(4, 1_000_000, false);
    let b0 = accounting_bounds(0, 0);
    let b1 = accounting_bounds(1, 1);
    let b2 = accounting_bounds(2, 2);
    directory
        .set_interest(InterestId(1), b0, b0, 0, InterestOrder::RangeMidpoint)
        .unwrap();
    directory
        .set_interest(InterestId(2), b1, b1, 0, InterestOrder::RangeMidpoint)
        .unwrap();
    directory
        .set_interest(InterestId(3), b2, b2, 0, InterestOrder::RangeMidpoint)
        .unwrap();

    let jobs = directory.load_requests(3).unwrap();
    assert_eq!(jobs.len(), 3);
    let mut scratch = ();
    for job in jobs {
        if job.key() == accounting_key(0) {
            assert_eq!(
                directory.complete(job.run(&mut scratch)).unwrap(),
                InstallOutcome::Installed
            );
        } else {
            let completion =
                job.run_with(&mut scratch, |_, _, _| Ok::<_, &str>(LoadOutcome::Deferred));
            assert_eq!(
                directory.complete(completion).unwrap(),
                InstallOutcome::Deferred
            );
        }
    }
    assert_eq!(directory.deferred_count(), 2);
    assert_eq!(directory.stats().blocked, 0);

    // 卸载已驻留的 chunk 0 不得唤醒处于 Deferred 状态的 chunk 1 与 chunk 2。
    directory.remove_interest(InterestId(1));
    let saved = SavedWatermark::baseline(directory.run_id());
    let evicted = directory.evict_saved(4, saved).unwrap();
    assert_eq!(evicted, vec![accounting_key(0)]);
    assert_eq!(directory.deferred_count(), 2);
    assert!(directory.load_requests(4).unwrap().is_empty());

    // 移除 chunk 2 的最后一个兴趣后，其 Deferred 槽位随之回收，不会残留。
    directory.remove_interest(InterestId(3));
    assert_eq!(directory.deferred_count(), 1);

    // 按预算恢复暂缓项，仅剩余仍被需要的 chunk 1 重新排队。
    assert_eq!(directory.resume_deferred(1), 1);
    assert_eq!(directory.deferred_count(), 0);
    let requeued = directory.load_requests(4).unwrap();
    assert_eq!(requeued.len(), 1);
    assert_eq!(requeued[0].key(), accounting_key(1));
}
