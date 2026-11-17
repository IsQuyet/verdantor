//! 按实际读取列复核派生依赖，不混用提交顺序与内容来源。

use std::sync::Arc;

use content::{CompiledContent, ContentChunk, PackSource, compile};
use space::{ChunkKey, SpaceId};
use voxel::{ChunkData, ColumnKind, Lookup, VoxelSample};
use world_state::{
    ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, ContextStatus, GenerationId, RunEpoch,
    SourceManifest, StateError, WorldId, WorldRun,
};

fn run() -> WorldRun {
    WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    }
}
fn content() -> Arc<CompiledContent> {
    Arc::new(compile(&[]).unwrap())
}
fn key(x: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap()
}
fn snapshot(x: i64, versions: [u64; 3], changed: u64) -> ChunkSnapshot {
    ChunkSnapshot::new(
        key(x),
        GenerationId::from_hash(blake3::hash(b"base")),
        ContentChunk::new(content(), ChunkData::uniform(VoxelSample::AIR)).unwrap(),
        versions.map(|seq| ColumnVersion::from_commit(CommitSeq::new(seq))),
        CommitPoint::new(run(), CommitSeq::new(changed)),
    )
    .unwrap()
}

#[test]
fn 显示可解释性不要求列版本最新但输入缺失不能冒充兼容() {
    let baseline = snapshot(0, [0; 3], 0);
    let changed = snapshot(0, [1, 0, 0], 1);
    let mut sources = SourceManifest::new(run(), content());
    sources.record(&baseline, ColumnKind::Natural).unwrap();
    assert!(!sources.matches(|_| Lookup::Known(&changed)));
    assert_eq!(
        sources.context_status(|_| Lookup::Known(&changed)),
        ContextStatus::Compatible
    );
    assert_eq!(
        sources.context_status(|_| Lookup::NotResident),
        ContextStatus::Missing
    );
    let redefined = ChunkSnapshot::baseline(
        run(),
        key(0),
        GenerationId::from_hash(blake3::hash(b"redefined")),
        baseline.data().clone(),
    );
    assert_eq!(
        sources.context_status(|_| Lookup::Known(&redefined)),
        ContextStatus::Changed
    );
}

#[test]
fn 已确认上下文变化优先于其他区域暂时缺失() {
    let first = snapshot(0, [0; 3], 0);
    let second = snapshot(1, [0; 3], 0);
    let foreign = ChunkSnapshot::baseline(
        WorldRun {
            epoch: run().epoch.next().unwrap(),
            ..run()
        },
        key(1),
        second.generation(),
        second.data().clone(),
    );
    let mut sources = SourceManifest::new(run(), content());
    sources.record(&first, ColumnKind::Natural).unwrap();
    sources.record(&second, ColumnKind::Natural).unwrap();
    assert_eq!(
        sources.context_status(|key| if key == first.key() {
            Lookup::NotResident
        } else {
            Lookup::Known(&second)
        }),
        ContextStatus::Missing
    );
    assert_eq!(
        sources.context_status(|key| if key == first.key() {
            Lookup::NotResident
        } else {
            Lookup::Known(&foreign)
        }),
        ContextStatus::Changed
    );
}

#[test]
fn 未读取的列变化不使来源失效而缺失实际依赖会失效() {
    let baseline = snapshot(0, [0; 3], 0);
    let block_changed = snapshot(0, [0, 1, 0], 1);
    let mut sources = SourceManifest::new(run(), Arc::clone(baseline.data().content()));
    sources.record(&baseline, ColumnKind::Natural).unwrap();
    sources.record(&baseline, ColumnKind::Natural).unwrap();
    assert_eq!(sources.len(), 1);
    assert!(sources.matches(|key| if key == baseline.key() {
        Lookup::Known(&block_changed)
    } else {
        Lookup::NotResident
    }));
    assert!(!sources.matches(|_| Lookup::NotResident));
    assert_eq!(sources.run_id(), run());
    assert!(Arc::ptr_eq(sources.content(), baseline.data().content()));
    assert!(sources.memory_usage().heap_bytes > 0);
}

#[test]
fn 不同读取列合并为一个区域且每列来源都必须匹配() {
    let original = snapshot(0, [1, 2, 0], 2);
    let updated = snapshot(0, [1, 3, 0], 3);
    let mut sources = SourceManifest::new(run(), content());
    sources.record(&original, ColumnKind::Natural).unwrap();
    sources.record(&original, ColumnKind::Block).unwrap();
    assert_eq!(sources.len(), 1);
    assert!(sources.matches(|_| Lookup::Known(&original)));
    assert!(!sources.matches(|_| Lookup::Known(&updated)));
    assert_eq!(
        sources.record(&updated, ColumnKind::Block),
        Err(StateError::SourceConflict)
    );
    assert!(sources.matches(|_| Lookup::Known(&original)));
}

#[test]
fn 返回基线后的持久变化不冒充列变化且标记归零可正常复核() {
    let baseline = snapshot(0, [0; 3], 0);
    let restored = snapshot(0, [0; 3], 9);
    let mut sources = SourceManifest::new(run(), content());
    sources.record(&baseline, ColumnKind::Natural).unwrap();
    assert!(sources.matches(|_| Lookup::Known(&restored)));
    sources.record(&restored, ColumnKind::Natural).unwrap();
    assert_eq!(sources.len(), 1);
}

#[test]
fn 运行内容生成或区域不符不能复用来源且失败登记不改变清单() {
    let baseline = snapshot(0, [0; 3], 0);
    let other_content = PackSource::parse(
        r#"{"format_version":4,"id":"other","dependencies":[]}"#,
        r#"[{"operation":"define","id":"other:rock","definition":{"kind":"natural"}}]"#,
    )
    .unwrap();
    let others = [
        (
            ChunkSnapshot::baseline(
                WorldRun {
                    epoch: run().epoch.next().unwrap(),
                    ..run()
                },
                key(0),
                baseline.generation(),
                baseline.data().clone(),
            ),
            StateError::RunMismatch,
        ),
        (
            ChunkSnapshot::baseline(
                run(),
                key(0),
                baseline.generation(),
                ContentChunk::new(
                    Arc::new(compile(&[other_content]).unwrap()),
                    ChunkData::uniform(VoxelSample::AIR),
                )
                .unwrap(),
            ),
            StateError::ContentMismatch,
        ),
        (
            ChunkSnapshot::baseline(
                run(),
                key(0),
                GenerationId::from_hash(blake3::hash(b"other")),
                baseline.data().clone(),
            ),
            StateError::SourceConflict,
        ),
    ];
    let wrong_key = snapshot(1, [0; 3], 0);
    for (other, expected) in others {
        let mut sources = SourceManifest::new(run(), content());
        sources.record(&baseline, ColumnKind::Natural).unwrap();
        assert_eq!(sources.record(&other, ColumnKind::Natural), Err(expected));
        assert!(sources.matches(|_| Lookup::Known(&baseline)));
        assert!(!sources.matches(|_| Lookup::Known(&other)));
        assert!(!sources.matches(|_| Lookup::Known(&wrong_key)));
    }
}

#[test]
fn 独立派生部分合并来源后任一实读列变化都会失效() {
    let original = snapshot(0, [1, 2, 0], 2);
    let mut natural = SourceManifest::new(run(), content());
    natural.record(&original, ColumnKind::Natural).unwrap();
    let mut block = SourceManifest::new(run(), content());
    block.record(&original, ColumnKind::Block).unwrap();
    natural.merge(&block).unwrap();
    assert_eq!(natural.len(), 1);
    assert!(natural.matches(|_| Lookup::Known(&original)));
    for versions in [[2, 2, 0], [1, 3, 0]] {
        let changed = snapshot(0, versions, 3);
        assert!(!natural.matches(|_| Lookup::Known(&changed)));
    }
    let liquid_only = snapshot(0, [1, 2, 3], 3);
    assert!(natural.matches(|_| Lookup::Known(&liquid_only)));
}

#[test]
fn 合并来源冲突时不会先安装另一半依赖() {
    let original = snapshot(1, [1, 0, 0], 1);
    let conflicting = snapshot(1, [2, 0, 0], 2);
    let new_chunk = snapshot(0, [0; 3], 0);
    let mut destination = SourceManifest::new(run(), content());
    destination.record(&original, ColumnKind::Natural).unwrap();
    let mut incoming = SourceManifest::new(run(), content());
    incoming.record(&new_chunk, ColumnKind::Block).unwrap();
    incoming.record(&conflicting, ColumnKind::Natural).unwrap();
    assert_eq!(
        destination.merge(&incoming),
        Err(StateError::SourceConflict)
    );
    assert_eq!(destination.len(), 1);
    assert!(destination.matches(|key| if key == original.key() {
        Lookup::Known(&original)
    } else {
        Lookup::NotResident
    }));
}

#[test]
fn 多区域依赖必须全部匹配而清单不持有区域载荷() {
    let first = snapshot(0, [0; 3], 0);
    let second = snapshot(1, [0; 3], 0);
    let mut sources = SourceManifest::new(run(), content());
    assert!(sources.is_empty());
    sources.record(&first, ColumnKind::Natural).unwrap();
    sources.record(&second, ColumnKind::Liquid).unwrap();
    assert_eq!(sources.len(), 2);
    assert!(sources.matches(|key| if key == first.key() {
        Lookup::Known(&first)
    } else {
        Lookup::Known(&second)
    }));
    assert!(!sources.matches(|key| if key == first.key() {
        Lookup::Known(&first)
    } else {
        Lookup::NotResident
    }));
    let copied = sources.clone();
    drop(sources);
    assert_eq!(copied.len(), 2);
}
