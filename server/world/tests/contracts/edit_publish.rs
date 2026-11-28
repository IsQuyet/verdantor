//! 权威编辑候选复核、写集合并、下游预留屏障与跨世代初始化合同测试。

use std::sync::Arc;

use edit::{EditCommand, EditContent, EditError, OpId, Precondition, RevalidateError};
use space::{ChunkKey, WorldPos};
use voxel::{BlockId, ChunkIndex, ColumnKind, Lookup};
use world::{
    EditPublishError, InterestId, InterestOrder, Residency, ResidencyError, WorldEditPreparation,
};
use world_state::{CommitPoint, CommitSeq, RunEpoch, StateError, WorldId, WorldRun};

use super::fixtures::{
    accounting_bounds, accounting_key, assert_resident_accounting, fill_residents, shared_directory,
};

fn chunk_pos(key: ChunkKey, local: [i64; 3]) -> WorldPos {
    let origin = key.origin();
    WorldPos::new(
        key.space(),
        [
            origin.coords[0] + local[0],
            origin.coords[1] + local[1],
            origin.coords[2] + local[2],
        ],
    )
}

// 同步编辑单格放置与移除经由预留屏障原子生效，无变化编辑不触发预留。
#[test]
fn apply_edit_places_removes_and_skips_reservation_on_no_change() {
    let mut directory = shared_directory(2, 1_000_000, false);
    let bounds = accounting_bounds(0, 0);
    directory
        .set_interest(
            InterestId(1),
            bounds,
            bounds,
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    fill_residents(&mut directory);
    directory.take_interest_changes(InterestId(1)).unwrap();

    let key = accounting_key(0);
    let target = chunk_pos(key, [2, 3, 4]);
    let stone = directory
        .content()
        .block_id("verdantor:stone_cube")
        .expect("基础内容含立方体石头");

    let mut reserved_points = Vec::new();
    let place = EditCommand::place_voxel(
        OpId::FIRST,
        target,
        EditContent::Block(stone),
        Precondition::None,
    );
    let (commit, ticket) = directory
        .apply_edit(&place, |at, chunks| -> Result<usize, &'static str> {
            reserved_points.push((at, chunks.len()));
            Ok(chunks.len())
        })
        .expect("放置应成功")
        .expect("放置应产生提交");

    assert_eq!(ticket, 1);
    assert_eq!(commit.point().seq(), CommitSeq::new(1));
    assert_eq!(commit.chunks().len(), 1);
    assert_eq!(reserved_points, vec![(commit.point(), 1)]);
    assert_eq!(directory.published_at(), commit.point());
    assert!(
        directory
            .take_interest_changes(InterestId(1))
            .unwrap()
            .contains(&key)
    );
    let Lookup::Known(sample) = directory.sample(target) else {
        panic!("已驻留区域可读");
    };
    assert_eq!(sample.sample().block, stone);

    // 移除空液体列返回无变化，且不调用下游预留回调。
    let mut called = false;
    let noop = EditCommand::remove_voxel(
        OpId::FIRST.next().unwrap(),
        target,
        ColumnKind::Liquid,
        Precondition::None,
    );
    let outcome = directory
        .apply_edit(&noop, |_, _| -> Result<(), &'static str> {
            called = true;
            Ok(())
        })
        .expect("空列移除不报错");
    assert!(outcome.is_none());
    assert!(!called);
    assert_eq!(directory.published_at(), commit.point());

    // 重复放置同列返回占有冲突。
    let err = directory
        .apply_edit(&place, |_, _| -> Result<(), &'static str> { Ok(()) })
        .expect_err("同列已占不得覆盖");
    assert!(matches!(
        err,
        EditPublishError::Evaluation(EditError::TargetOccupied {
            column: ColumnKind::Block,
            ..
        })
    ));
    assert_resident_accounting(&directory);
}

// 后台计算只读冻结输入；曾为空的读取变化后，旧的无变化结论不能发布。
#[test]
fn frozen_noop_is_revalidated_after_an_edit_changes_its_read_brick() {
    let mut world = shared_directory(2, 1_000_000, false);
    let bounds = accounting_bounds(0, 0);
    world
        .set_interest(
            InterestId(1),
            bounds,
            bounds,
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    fill_residents(&mut world);
    let key = accounting_key(0);
    let pos = chunk_pos(key, [1, 2, 3]);
    let remove = EditCommand::remove_voxel(OpId::FIRST, pos, ColumnKind::Block, Precondition::None);
    let frozen = world.freeze_edit(remove).unwrap();
    let stone = world.content().block_id("verdantor:stone_cube").unwrap();
    let place = EditCommand::place_voxel(
        OpId::FIRST.next().unwrap(),
        pos,
        EditContent::Block(stone),
        Precondition::None,
    );
    let (published, ()) = world
        .apply_edit(&place, |_, _| Ok::<_, std::convert::Infallible>(()))
        .unwrap()
        .unwrap();

    let candidate = std::thread::spawn(move || frozen.prepare())
        .join()
        .unwrap()
        .unwrap();
    assert_eq!(candidate.candidate().write_chunks().count(), 0);
    let reserve = |_, _: &[world_state::ChunkSnapshot]| -> Result<(), std::convert::Infallible> {
        panic!("冲突不得预留发布容量");
    };
    assert!(matches!(world.publish_candidate(&candidate, reserve),
        Err(EditPublishError::Revalidate(RevalidateError::BrickConflict { key: found, column: ColumnKind::Block, .. })) if found == key));
    assert_eq!(world.published_at(), published.point());
    assert!(matches!(world.sample(pos), Lookup::Known(read) if read.sample().block == stone));
}

// 后台拒绝只有实读仍一致时成立；移除冲突占用后需重试原命令。
#[test]
fn frozen_rejection_checks_current_occupancy_before_returning_the_reason() {
    let mut world = shared_directory(2, 1_000_000, false);
    let bounds = accounting_bounds(0, 0);
    world
        .set_interest(
            InterestId(1),
            bounds,
            bounds,
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    fill_residents(&mut world);
    let key = accounting_key(0);
    let target = chunk_pos(key, [1, 2, 3]);
    let stone = world.content().block_id("verdantor:stone_cube").unwrap();
    let place = EditCommand::place_voxel(
        OpId::FIRST,
        target,
        EditContent::Block(stone),
        Precondition::None,
    );
    let reserve = |_, _: &[world_state::ChunkSnapshot]| Ok::<_, std::convert::Infallible>(());
    world.apply_edit(&place, reserve).unwrap().unwrap();
    let candidate = world.freeze_edit(place).unwrap().prepare().unwrap();
    assert!(matches!(
        world.publish_candidate(&candidate, reserve),
        Err(EditPublishError::Evaluation(
            EditError::TargetOccupied { .. }
        ))
    ));
    let remove =
        EditCommand::remove_voxel(OpId::FIRST, target, ColumnKind::Block, Precondition::None);
    world.apply_edit(&remove, reserve).unwrap().unwrap();
    assert!(
        matches!(world.publish_candidate(&candidate, reserve), Err(EditPublishError::Revalidate(RevalidateError::BrickConflict { key: found, .. })) if found == key)
    );
    let retry = world.freeze_edit(place).unwrap().prepare().unwrap();
    world.publish_candidate(&retry, reserve).unwrap().unwrap();
    assert!(matches!(world.sample(target), Lookup::Known(read) if read.sample().block == stone));
}

// 同一 Chunk 内无关 Brick 并发修改后，候选写集复核通过且保留另一 Brick 的修改与历史。
#[test]
fn publish_candidate_merges_disjoint_brick_preserving_concurrent_changes() {
    let mut directory = shared_directory(2, 1_000_000, false);
    let bounds = accounting_bounds(0, 0);
    directory
        .set_interest(
            InterestId(1),
            bounds,
            bounds,
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    fill_residents(&mut directory);

    let key = accounting_key(0);
    let pos_a = chunk_pos(key, [1, 1, 1]);
    let pos_b = chunk_pos(key, [25, 25, 25]);
    let stone = directory
        .content()
        .block_id("verdantor:stone_cube")
        .unwrap();
    let stair = directory
        .content()
        .block_id("verdantor:stone_stair")
        .unwrap();

    let cmd_a = EditCommand::place_voxel(
        OpId::FIRST,
        pos_a,
        EditContent::Block(stone),
        Precondition::None,
    );
    let WorldEditPreparation::Candidate(candidate_a) = directory
        .evaluate_edit(&cmd_a)
        .expect("离线候选 A 计算成功")
    else {
        panic!("应产生候选");
    };

    // 候选 A 等待期间，同一 Chunk 的 Brick B 由另一笔提交修改。
    let cmd_b = EditCommand::place_voxel(
        OpId::FIRST.next().unwrap(),
        pos_b,
        EditContent::Block(stair),
        Precondition::None,
    );
    let (commit_b, ()) = directory
        .apply_edit(&cmd_b, |_, _| -> Result<(), &'static str> { Ok(()) })
        .unwrap()
        .unwrap();
    assert_eq!(commit_b.point().seq(), CommitSeq::new(1));

    // 发布候选 A：应合并写集而非覆盖 Brick B，且两处 Brick 历史各自保留。
    let (commit_a, ()) = directory
        .publish_candidate(&candidate_a, |_, _| -> Result<(), &'static str> { Ok(()) })
        .expect("不相交 Brick 复核应通过")
        .expect("应产生提交");
    assert_eq!(commit_a.point().seq(), CommitSeq::new(2));

    let Lookup::Known(snapshot) = directory.snapshot(key) else {
        panic!("已驻留");
    };
    assert_eq!(
        snapshot
            .data()
            .data()
            .get(ChunkIndex::containing(pos_a))
            .block,
        stone
    );
    assert_eq!(
        snapshot
            .data()
            .data()
            .get(ChunkIndex::containing(pos_b))
            .block,
        stair
    );
    let (brick_a, _) = ChunkIndex::containing(pos_a).split();
    let (brick_b, _) = ChunkIndex::containing(pos_b).split();
    assert_eq!(
        snapshot.brick_changes().at(ColumnKind::Block, brick_a),
        CommitSeq::new(2)
    );
    assert_eq!(
        snapshot.brick_changes().at(ColumnKind::Block, brick_b),
        CommitSeq::new(1)
    );
    assert_resident_accounting(&directory);
}

// 下游预留拒绝或跨 Chunk 读集失配时，不修改任何快照、切点与兴趣脏标。
#[test]
fn reservation_rejection_and_cross_chunk_conflict_leave_world_unchanged() {
    let mut directory = shared_directory(2, 1_000_000, false);
    let bounds = accounting_bounds(0, 1);
    directory
        .set_interest(
            InterestId(1),
            bounds,
            bounds,
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    fill_residents(&mut directory);
    directory.take_interest_changes(InterestId(1)).unwrap();

    let key0 = accounting_key(0);
    let key1 = accounting_key(1);
    let support = chunk_pos(key0, [31, 2, 2]);
    let target = chunk_pos(key1, [0, 2, 2]);
    let stone = directory
        .content()
        .block_id("verdantor:stone_cube")
        .unwrap();

    // 先把支撑块放好。
    directory
        .apply_edit(
            &EditCommand::place_voxel(
                OpId::FIRST,
                support,
                EditContent::Block(stone),
                Precondition::None,
            ),
            |_, _| -> Result<(), &'static str> { Ok(()) },
        )
        .unwrap()
        .unwrap();
    directory.take_interest_changes(InterestId(1)).unwrap();

    let before_point = directory.published_at();
    let before_stats = directory.stats();

    // 预留拒绝：权威状态必须纹丝不动。
    let cmd = EditCommand::place_voxel(
        OpId::FIRST.next().unwrap(),
        target,
        EditContent::Block(stone),
        Precondition::Expect {
            pos: support,
            content: EditContent::Block(stone),
        },
    );
    let err = directory
        .apply_edit(&cmd, |_, _| -> Result<(), &'static str> {
            Err("storage_backpressure")
        })
        .expect_err("预留拒绝必须中止发布");
    assert_eq!(err, EditPublishError::Reservation("storage_backpressure"));
    assert_eq!(directory.published_at(), before_point);
    assert_eq!(directory.stats(), before_stats);
    assert!(
        directory
            .take_interest_changes(InterestId(1))
            .unwrap()
            .is_empty()
    );
    let Lookup::Known(sample) = directory.sample(target) else {
        panic!("已驻留");
    };
    assert_eq!(sample.sample().block, BlockId(0));

    // 跨 Chunk 读集失配：预留不应被调用。
    let WorldEditPreparation::Candidate(candidate) = directory.evaluate_edit(&cmd).unwrap() else {
        panic!("应产生候选");
    };
    directory
        .apply_edit(
            &EditCommand::remove_voxel(
                OpId::FIRST.next().unwrap().next().unwrap(),
                support,
                ColumnKind::Block,
                Precondition::None,
            ),
            |_, _| -> Result<(), &'static str> { Ok(()) },
        )
        .unwrap()
        .unwrap();

    let mut reserve_called = false;
    let err = directory
        .publish_candidate(&candidate, |_, _| -> Result<(), &'static str> {
            reserve_called = true;
            Ok(())
        })
        .expect_err("跨 Chunk 前置支撑被移除后复核必须拒绝");
    assert!(!reserve_called);
    assert!(matches!(
        err,
        EditPublishError::Revalidate(RevalidateError::BrickConflict {
            key,
            column: ColumnKind::Block,
            ..
        }) if key == key0
    ));
    assert_resident_accounting(&directory);
}

// 冷启新世代可继承已确认耐久序号作为起始切点，跨运行切点必须拒绝。
#[test]
fn new_at_initializes_epoch_from_durable_seq_and_rejects_mismatched_run() {
    let run2 = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST.next().unwrap(),
    };
    let wrong_run = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(2)),
        epoch: RunEpoch::FIRST,
    };
    let generator = super::fixtures::generator();
    let limits = super::fixtures::limits(16, 4, 4, 1_000_000);

    let err = Residency::new_at(
        run2,
        CommitPoint::new(wrong_run, CommitSeq::new(42)),
        Arc::clone(&generator),
        limits,
    )
    .err()
    .expect("跨运行切点必须拒绝");
    assert_eq!(err, ResidencyError::State(StateError::RunMismatch));

    let resumed = CommitPoint::new(run2, CommitSeq::new(42));
    let residency =
        Residency::new_at(run2, resumed, generator, limits).expect("同运行切点可初始化");
    assert_eq!(residency.run_id(), run2);
    assert_eq!(residency.published_at(), resumed);
    assert!(matches!(
        residency.sample(WorldPos::new(space::SpaceId(0), [0, 0, 0])),
        Lookup::NotResident
    ));
}
