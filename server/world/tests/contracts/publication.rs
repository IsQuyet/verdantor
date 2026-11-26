//! 权威内容发布的净差异、失败原子性与容量合同。

use std::sync::Arc;

use content::{ContentChunk, compile};
use voxel::{ChunkData, ChunkIndex, Lookup, NaturalId, NaturalSample, VoxelSample};
use world::{ChunkReplacement, InterestId, InterestOrder, ResidencyError};
use world_state::{ColumnVersion, CommitPoint, CommitSeq, RunEpoch, StateError, WorldId, WorldRun};

use super::fixtures::{
    accounting_bounds, accounting_key, assert_resident_accounting, fill_residents, payload,
    shared_directory,
};

// 同批区域共享一个提交，恢复原内容仍保留新历史，无净变化不消耗提交。
#[test]
fn publication_tracks_net_changes_and_restoration_atomically() {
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
    let originals: Vec<_> = [0, 1]
        .into_iter()
        .map(|x| {
            let Lookup::Known(snapshot) = directory.snapshot(accounting_key(x)) else {
                panic!("已驻留事实");
            };
            snapshot
        })
        .collect();
    let updates = originals
        .iter()
        .map(|snapshot| {
            let mut editor = snapshot.data().data().edit();
            editor.set_natural(
                ChunkIndex::new(0).unwrap(),
                NaturalSample::new(NaturalId(0), 200).unwrap(),
            );
            ChunkReplacement {
                key: snapshot.key(),
                base: snapshot.changed_at(),
                data: ContentChunk::new(Arc::clone(snapshot.data().content()), editor.finish())
                    .unwrap(),
            }
        })
        .collect();
    let first = directory.publish(updates).unwrap().unwrap();
    assert_eq!(first.seq(), CommitSeq::new(1));
    for original in &originals {
        let Lookup::Known(current) = directory.snapshot(original.key()) else {
            panic!("已驻留事实")
        };
        assert_eq!(current.changed_at(), first);
        assert_eq!(
            current.brick_changes().since(CommitSeq::BASELINE),
            [1, 0, 0]
        );
        assert_eq!(
            original.brick_changes(),
            &world_state::BrickChanges::BASELINE
        );
        assert_eq!(current.column_versions()[1..], [ColumnVersion::BASELINE; 2]);
    }
    let restores = originals
        .iter()
        .map(|original| ChunkReplacement {
            key: original.key(),
            base: first,
            data: original.data().clone(),
        })
        .collect();
    let second = directory.publish(restores).unwrap().unwrap();
    assert_eq!(second.seq(), CommitSeq::new(2));
    for original in &originals {
        let Lookup::Known(current) = directory.snapshot(original.key()) else {
            panic!("已驻留事实")
        };
        assert_eq!(
            current
                .data()
                .data()
                .differing_bricks(original.data().data()),
            [0; 3]
        );
        assert_eq!(current.brick_changes().since(first.seq()), [1, 0, 0]);
    }
    let noops = originals
        .iter()
        .map(|original| ChunkReplacement {
            key: original.key(),
            base: second,
            data: original.data().clone(),
        })
        .collect();
    assert_eq!(directory.publish(noops).unwrap(), None);
    assert_eq!(directory.publish(Vec::new()).unwrap(), None);
    assert_eq!(directory.published_at(), second);
    assert_resident_accounting(&directory);
}

// 没有恢复加载器时，足够保存水位也不能使非基线内容或恢复后的历史被重新生成覆盖。
#[test]
fn saved_history_remains_resident_and_charges_future_admission() {
    for restore in [false, true] {
        let mut directory = shared_directory(1, 1_000_000, false);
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
        let data = payload(&directory, true);
        let first = directory
            .publish(vec![ChunkReplacement {
                key: accounting_key(0),
                base: directory.published_at(),
                data,
            }])
            .unwrap()
            .unwrap();
        if restore {
            let data = payload(&directory, false);
            directory
                .publish(vec![ChunkReplacement {
                    key: accounting_key(0),
                    base: first,
                    data,
                }])
                .unwrap()
                .unwrap();
        }
        let Lookup::Known(expected) = directory.snapshot(accounting_key(0)) else {
            panic!("已发布事实")
        };
        directory.remove_interest(InterestId(1));
        let saved = world_state::SavedWatermark::from_confirmed(directory.published_at());
        assert!(directory.evict_saved(1, saved).unwrap().is_empty());
        let before = directory.stats();
        assert_eq!(
            directory.set_interest(
                InterestId(2),
                accounting_bounds(1, 1),
                accounting_bounds(1, 1),
                0,
                InterestOrder::RangeMidpoint,
            ),
            Err(ResidencyError::ResidencyBudget { limit: 1 })
        );
        assert_eq!(directory.stats(), before);
        assert_eq!(directory.take_interest_changes(InterestId(2)), None);
        directory
            .set_interest(
                InterestId(2),
                bounds,
                bounds,
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        fill_residents(&mut directory);
        let Lookup::Known(actual) = directory.snapshot(accounting_key(0)) else {
            panic!("可恢复事实")
        };
        assert_eq!(actual.changed_at(), expected.changed_at());
        assert_eq!(actual.brick_changes(), expected.brick_changes());
        assert_eq!(
            actual
                .data()
                .data()
                .differing_bricks(expected.data().data()),
            [0; 3]
        );
        assert_resident_accounting(&directory);
    }
}

// 后续目标前置状态失配或容量不足，不能改变先前目标、计费和世界切点。
#[test]
fn failed_publication_preserves_all_authoritative_facts() {
    let mut edit = ChunkData::uniform(VoxelSample::AIR).edit();
    edit.set_natural(
        ChunkIndex::new(0).unwrap(),
        NaturalSample::new(NaturalId(0), 200).unwrap(),
    );
    let capacity = edit.finish().memory_usage().total_bytes()
        + ChunkData::uniform(VoxelSample::AIR)
            .memory_usage()
            .total_bytes();
    let mut directory = shared_directory(2, capacity, false);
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
    let before = directory.stats();
    let mixed = payload(&directory, true);
    let baseline = directory.published_at();
    let updates = |second_base| {
        vec![
            ChunkReplacement {
                key: accounting_key(0),
                base: baseline,
                data: mixed.clone(),
            },
            ChunkReplacement {
                key: accounting_key(1),
                base: second_base,
                data: mixed.clone(),
            },
        ]
    };
    assert!(matches!(
        directory.publish(updates(baseline.next().unwrap())),
        Err(ResidencyError::PublicationConflict { .. })
    ));
    assert!(
        directory
            .take_interest_changes(InterestId(1))
            .unwrap()
            .is_empty()
    );
    assert!(matches!(
        directory.publish(updates(baseline)),
        Err(ResidencyError::PayloadLimit { .. })
    ));
    assert!(
        directory
            .take_interest_changes(InterestId(1))
            .unwrap()
            .is_empty()
    );
    assert_eq!(directory.published_at(), baseline);
    assert_eq!(directory.stats(), before);
    for x in [0, 1] {
        let Lookup::Known(snapshot) = directory.snapshot(accounting_key(x)) else {
            panic!("已驻留事实")
        };
        assert_eq!(snapshot.changed_at(), baseline);
        assert_eq!(
            snapshot.brick_changes(),
            &world_state::BrickChanges::BASELINE
        );
    }
    assert_resident_accounting(&directory);
}

// 非法写目标与外部来源在发布前被拒绝，不改变已驻留事实。
#[test]
fn publication_rejects_duplicate_missing_and_foreign_targets() {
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
    let base = directory.published_at();
    let before = directory.stats();
    let data = payload(&directory, false);
    let update = |key, base| ChunkReplacement {
        key,
        base,
        data: data.clone(),
    };
    assert_eq!(
        directory.publish(vec![
            update(accounting_key(0), base),
            update(accounting_key(0), base)
        ]),
        Err(ResidencyError::DuplicateUpdate {
            key: accounting_key(0)
        }),
    );
    assert_eq!(
        directory.publish(vec![update(accounting_key(1), base)]),
        Err(ResidencyError::NotResident {
            key: accounting_key(1)
        })
    );
    let foreign = CommitPoint::baseline(WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(999)),
        epoch: RunEpoch::FIRST,
    });
    assert_eq!(
        directory.publish(vec![update(accounting_key(0), foreign)]),
        Err(ResidencyError::State(StateError::RunMismatch))
    );
    let foreign_data = ContentChunk::new(
        Arc::new(compile(&[]).unwrap()),
        ChunkData::uniform(VoxelSample::AIR),
    )
    .unwrap();
    assert_eq!(
        directory.publish(vec![ChunkReplacement {
            key: accounting_key(0),
            base,
            data: foreign_data,
        }]),
        Err(ResidencyError::SourceMismatch {
            key: accounting_key(0)
        })
    );
    assert_eq!(directory.stats(), before);
    assert_eq!(directory.published_at(), base);
}

// 整批先释放被替换载荷的计费，交换大小不会被临时峰值错误拒绝。
#[test]
fn publication_capacity_uses_final_batch_usage() {
    let mut data = ChunkData::uniform(VoxelSample::AIR).edit();
    data.set_natural(
        ChunkIndex::new(0).unwrap(),
        NaturalSample::new(NaturalId(0), 200).unwrap(),
    );
    let capacity = data.finish().memory_usage().total_bytes()
        + ChunkData::uniform(VoxelSample::AIR)
            .memory_usage()
            .total_bytes();
    let mut directory = shared_directory(2, capacity, false);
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
    let small = payload(&directory, false);
    let large = payload(&directory, true);
    let baseline = directory.published_at();
    let first = directory
        .publish(vec![ChunkReplacement {
            key: accounting_key(1),
            base: baseline,
            data: large.clone(),
        }])
        .unwrap()
        .unwrap();
    let usage = directory.stats().resident_bytes;
    let second = directory
        .publish(vec![
            ChunkReplacement {
                key: accounting_key(0),
                base: baseline,
                data: large,
            },
            ChunkReplacement {
                key: accounting_key(1),
                base: first,
                data: small,
            },
        ])
        .unwrap()
        .unwrap();
    assert_eq!(second.seq(), CommitSeq::new(2));
    assert_eq!(directory.stats().resident_bytes, usage);
    assert_resident_accounting(&directory);
}
