//! 按实际读取列复核派生依赖，不混用提交顺序与内容来源。

use std::sync::Arc;

use content::{CompiledContent, ContentChunk, PackSource, SOURCE_FORMAT_VERSION, compile};
use voxel::{ChunkData, ColumnKind, Lookup, VoxelSample};
use world_state::{
    ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, ContextStatus, SourceManifest,
    StateError, WorldRun,
};

use super::support::{input, key, run};

fn content() -> Arc<CompiledContent> {
    Arc::new(compile(&[]).unwrap())
}

fn snapshot(x: i64, versions: [u64; 3], changed: u64) -> ChunkSnapshot {
    ChunkSnapshot::new(
        key(x),
        input(b"base"),
        ContentChunk::new(content(), ChunkData::uniform(VoxelSample::AIR)).unwrap(),
        versions.map(|seq| ColumnVersion::from_commit(CommitSeq::new(seq))),
        CommitPoint::new(run(1), CommitSeq::new(changed)),
        world_state::BrickChanges::uniform(
            (CommitPoint::new(run(1), CommitSeq::new(changed))).seq(),
        ),
    )
    .unwrap()
}

// 显示可解释性不要求列版本最新但输入缺失不能冒充兼容
#[test]
fn compatible_context_allows_older_columns_but_not_missing_inputs() {
    let baseline = snapshot(0, [0; 3], 0);
    let changed = snapshot(0, [1, 0, 0], 1);
    let mut sources = SourceManifest::new(run(1), content());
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
    let redefined =
        ChunkSnapshot::baseline(run(1), key(0), input(b"redefined"), baseline.data().clone());
    assert_eq!(
        sources.context_status(|_| Lookup::Known(&redefined)),
        ContextStatus::Changed
    );
}

// 已确认上下文变化优先于其他区域暂时缺失
#[test]
fn confirmed_context_changes_take_precedence_over_missing_chunks() {
    let first = snapshot(0, [0; 3], 0);
    let second = snapshot(1, [0; 3], 0);
    let foreign = ChunkSnapshot::baseline(
        WorldRun {
            epoch: run(1).epoch.next().unwrap(),
            ..run(1)
        },
        key(1),
        second.generation(),
        second.data().clone(),
    );
    let mut sources = SourceManifest::new(run(1), content());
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

// 未读取的列变化不使来源失效而缺失实际依赖会失效
#[test]
fn unread_column_changes_preserve_sources_but_missing_dependencies_invalidate_them() {
    let baseline = snapshot(0, [0; 3], 0);
    let block_changed = snapshot(0, [0, 1, 0], 1);
    let mut sources = SourceManifest::new(run(1), Arc::clone(baseline.data().content()));
    sources.record(&baseline, ColumnKind::Natural).unwrap();
    sources.record(&baseline, ColumnKind::Natural).unwrap();
    assert_eq!(sources.len(), 1);
    assert!(sources.matches(|key| if key == baseline.key() {
        Lookup::Known(&block_changed)
    } else {
        Lookup::NotResident
    }));
    assert!(!sources.matches(|_| Lookup::NotResident));
    assert_eq!(sources.run_id(), run(1));
    assert!(Arc::ptr_eq(sources.content(), baseline.data().content()));
    assert!(sources.memory_usage().heap_bytes > 0);
}

// 不同读取列合并为一个区域且每列来源都必须匹配
#[test]
fn recorded_columns_share_one_chunk_entry_and_must_all_match() {
    let original = snapshot(0, [1, 2, 0], 2);
    let updated = snapshot(0, [1, 3, 0], 3);
    let mut sources = SourceManifest::new(run(1), content());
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

// 返回基线后的持久变化不冒充列变化且标记归零可正常复核
#[test]
fn restoring_baseline_keeps_column_sources_valid_despite_later_durable_changes() {
    let baseline = snapshot(0, [0; 3], 0);
    let restored = snapshot(0, [0; 3], 9);
    let mut sources = SourceManifest::new(run(1), content());
    sources.record(&baseline, ColumnKind::Natural).unwrap();
    assert!(sources.matches(|_| Lookup::Known(&restored)));
    sources.record(&restored, ColumnKind::Natural).unwrap();
    assert_eq!(sources.len(), 1);
}

// 运行内容生成或区域不符不能复用来源且失败登记不改变清单
#[test]
fn mismatched_source_contexts_are_rejected_without_changing_the_manifest() {
    let baseline = snapshot(0, [0; 3], 0);
    let other_content = PackSource::parse(
        &format!(r#"{{"format_version":{SOURCE_FORMAT_VERSION},"id":"other","dependencies":[]}}"#),
        r#"[{"operation":"define","id":"other:rock","definition":{"kind":"natural"}}]"#,
    )
    .unwrap();
    let others = [
        (
            ChunkSnapshot::baseline(
                WorldRun {
                    epoch: run(1).epoch.next().unwrap(),
                    ..run(1)
                },
                key(0),
                baseline.generation(),
                baseline.data().clone(),
            ),
            StateError::RunMismatch,
        ),
        (
            ChunkSnapshot::baseline(
                run(1),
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
            ChunkSnapshot::baseline(run(1), key(0), input(b"other"), baseline.data().clone()),
            StateError::SourceConflict,
        ),
    ];
    let wrong_key = snapshot(1, [0; 3], 0);
    for (other, expected) in others {
        let mut sources = SourceManifest::new(run(1), content());
        sources.record(&baseline, ColumnKind::Natural).unwrap();
        assert_eq!(sources.record(&other, ColumnKind::Natural), Err(expected));
        assert!(sources.matches(|_| Lookup::Known(&baseline)));
        assert!(!sources.matches(|_| Lookup::Known(&other)));
        assert!(!sources.matches(|_| Lookup::Known(&wrong_key)));
    }
}

// 独立派生部分合并来源后任一实读列变化都会失效
#[test]
fn merged_sources_are_invalidated_by_changes_to_any_recorded_column() {
    let original = snapshot(0, [1, 2, 0], 2);
    let mut natural = SourceManifest::new(run(1), content());
    natural.record(&original, ColumnKind::Natural).unwrap();
    let mut block = SourceManifest::new(run(1), content());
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

// 合并来源冲突时不会先安装另一半依赖
#[test]
fn conflicting_source_merge_does_not_install_partial_dependencies() {
    let original = snapshot(1, [1, 0, 0], 1);
    let conflicting = snapshot(1, [2, 0, 0], 2);
    let new_chunk = snapshot(0, [0; 3], 0);
    let mut destination = SourceManifest::new(run(1), content());
    destination.record(&original, ColumnKind::Natural).unwrap();
    let mut incoming = SourceManifest::new(run(1), content());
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

// 多区域依赖必须全部匹配而清单不持有区域载荷
#[test]
fn all_chunk_dependencies_must_match_and_manifests_do_not_own_payloads() {
    let first = snapshot(0, [0; 3], 0);
    let second = snapshot(1, [0; 3], 0);
    let mut sources = SourceManifest::new(run(1), content());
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
