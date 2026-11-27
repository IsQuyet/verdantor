//! 按实际读取的空间 Brick 复核派生依赖，不混用列来源与最后逻辑变化。

use std::sync::Arc;

use content::{CompiledContent, ContentChunk, PackSource, SOURCE_FORMAT_VERSION, compile};
use voxel::{
    BrickPosition, ChunkData, ChunkIndex, ColumnKind, Lookup, NaturalId, NaturalSample, VoxelSample,
};
use world_state::{
    BrickChanges, ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, ContextStatus,
    SourceManifest, StateError, WorldRun,
};

use super::support::{input, key, run};

fn content() -> Arc<CompiledContent> {
    Arc::new(compile(&[]).unwrap())
}

pub(super) fn snapshot(x: i64, changes: [u64; 3], latest: u64) -> ChunkSnapshot {
    let mut bricks = BrickChanges::BASELINE;
    let mut sequences = changes
        .into_iter()
        .filter(|&seq| seq != 0)
        .collect::<Vec<_>>();
    sequences.sort_unstable();
    sequences.dedup();
    for sequence in sequences {
        let masks = changes.map(|value| if value == sequence { u64::MAX } else { 0 });
        bricks = bricks.advanced(CommitSeq::new(sequence), masks).unwrap();
    }
    ChunkSnapshot::new(
        key(x),
        input(b"base"),
        ContentChunk::new(content(), ChunkData::uniform(VoxelSample::AIR)).unwrap(),
        changes.map(|seq| ColumnVersion::from_commit(CommitSeq::new(seq))),
        CommitPoint::new(run(1), CommitSeq::new(latest)),
        bricks,
    )
    .unwrap()
}

fn change_brick(
    baseline: &ChunkSnapshot,
    column: ColumnKind,
    position: BrickPosition,
    sequence: u64,
) -> ChunkSnapshot {
    let sequence = CommitSeq::new(sequence);
    let mut differences = [0; 3];
    differences[column.index()] = 1 << position.linear();
    let mut columns = baseline.column_versions();
    columns[column.index()] = ColumnVersion::from_commit(sequence);
    ChunkSnapshot::new(
        baseline.key(),
        baseline.generation(),
        baseline.data().clone(),
        columns,
        CommitPoint::new(run(1), sequence),
        baseline
            .brick_changes()
            .advanced(sequence, differences)
            .unwrap(),
    )
    .unwrap()
}

// 临时序号相同但样本不同的候选不能绑定；未读取的槽或正式序号变化不阻止绑定。
#[test]
fn rebind_checks_payload_when_provisional_sequences_can_collide() {
    let a = snapshot(0, [1, 0, 0], 1);
    let position = BrickPosition::new(0).unwrap();
    let mut sources = SourceManifest::new(run(1), content());
    sources
        .record_brick(&a, ColumnKind::Natural, position)
        .unwrap();
    let with_edit = |index: ChunkIndex, seq: u64| {
        let mut editor = a.data().data().edit();
        editor.set_natural(index, NaturalSample::new(NaturalId(0), 140).unwrap());
        let seq = CommitSeq::new(seq);
        ChunkSnapshot::new(
            a.key(),
            a.generation(),
            ContentChunk::new(content(), editor.finish()).unwrap(),
            [
                ColumnVersion::from_commit(seq),
                ColumnVersion::BASELINE,
                ColumnVersion::BASELINE,
            ],
            CommitPoint::new(run(1), seq),
            BrickChanges::uniform(seq),
        )
        .unwrap()
    };
    let stale = with_edit(ChunkIndex::new(0).unwrap(), 1);
    assert!(sources.matches(|_| Lookup::Known(&stale)));
    assert!(!sources.matches_payload(|_| Lookup::Known(&stale)));
    assert!(sources.rebound(|_| Lookup::Known(&stale)).is_none());
    assert!(sources.rebound(|_| Lookup::NotResident).is_none());
    assert!(sources.matches_payload(|_| Lookup::Known(&a)));

    let live = with_edit(ChunkIndex::new(32767).unwrap(), 5);
    let rebound = sources.rebound(|_| Lookup::Known(&live)).unwrap();
    assert!(rebound.matches(|_| Lookup::Known(&live)));
    assert!(!rebound.matches(|_| Lookup::Known(&a)));
}

// 区域遍历精确覆盖实际登记清单，多列、多 Brick 和合并都只贡献一个区域键。
#[test]
fn chunk_keys_iterate_unique_recorded_regions_without_growing_the_manifest() {
    let first = snapshot(0, [0; 3], 0);
    let second = snapshot(1, [0; 3], 0);
    let mut sources = SourceManifest::new(run(1), content());
    assert_eq!(sources.chunk_keys().count(), 0);
    sources.record(&first, ColumnKind::Natural).unwrap();
    sources.record(&first, ColumnKind::Block).unwrap();
    let mut other = SourceManifest::new(run(1), content());
    other
        .record_brick(
            &first,
            ColumnKind::Natural,
            BrickPosition::from_coords([0; 3]).unwrap(),
        )
        .unwrap();
    other.record(&second, ColumnKind::Liquid).unwrap();
    sources.merge(&other).unwrap();
    let before = sources.memory_usage();
    let keys: std::collections::HashSet<_> = sources.chunk_keys().collect();
    assert_eq!(
        keys,
        std::collections::HashSet::from([first.key(), second.key()])
    );
    assert_eq!(sources.chunk_keys().count(), sources.len());
    assert_eq!(sources.memory_usage(), before);
}

// 显示可解释性不要求 Brick 最新但输入缺失不能冒充兼容。
#[test]
fn compatible_context_allows_older_bricks_but_not_missing_inputs() {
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

// 已确认上下文变化优先于其他区域暂时缺失。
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

// 依赖只由实读 Brick 的最后变化决定，不随同列其他 Brick 或未读列失效。
#[test]
fn unread_bricks_and_columns_preserve_recorded_dependencies() {
    let baseline = snapshot(0, [0; 3], 0);
    let read = BrickPosition::from_coords([0; 3]).unwrap();
    let unread = BrickPosition::from_coords([1; 3]).unwrap();
    let mut sources = SourceManifest::new(run(1), content());
    sources
        .record_brick(&baseline, ColumnKind::Natural, read)
        .unwrap();
    sources
        .record_brick(&baseline, ColumnKind::Natural, read)
        .unwrap();
    assert_eq!(sources.len(), 1);
    for (column, position) in [
        (ColumnKind::Natural, unread),
        (ColumnKind::Block, read),
        (ColumnKind::Liquid, read),
    ] {
        let updated = change_brick(&baseline, column, position, 1);
        assert!(
            sources.matches(|_| Lookup::Known(&updated)),
            "{column:?} {position:?}"
        );
    }
    let updated = change_brick(&baseline, ColumnKind::Natural, read, 1);
    assert!(!sources.matches(|_| Lookup::Known(&updated)));
    assert!(!sources.matches(|_| Lookup::NotResident));
    assert_eq!(sources.run_id(), run(1));
}

// 完整读取列实际依赖其所有 Brick，而非列来源标记。
#[test]
fn whole_column_reads_cover_every_brick_and_ignore_column_versions() {
    let original = snapshot(0, [0; 3], 0);
    let mut sources = SourceManifest::new(run(1), content());
    sources.record(&original, ColumnKind::Natural).unwrap();
    let only_column = ChunkSnapshot::new(
        original.key(),
        original.generation(),
        original.data().clone(),
        [
            ColumnVersion::from_commit(CommitSeq::new(1)),
            ColumnVersion::BASELINE,
            ColumnVersion::BASELINE,
        ],
        CommitPoint::new(run(1), CommitSeq::new(1)),
        BrickChanges::BASELINE,
    )
    .unwrap();
    assert!(sources.matches(|_| Lookup::Known(&only_column)));
    for position in BrickPosition::all() {
        let changed = change_brick(&original, ColumnKind::Natural, position, 1);
        assert!(!sources.matches(|_| Lookup::Known(&changed)));
    }
}

// 返回生成基线仍是已读 Brick 的新逻辑变化，不能因列版本归零恢复旧来源。
#[test]
fn restoring_baseline_invalidates_logically_changed_bricks() {
    let baseline = snapshot(0, [0; 3], 0);
    let restored = ChunkSnapshot::new(
        baseline.key(),
        baseline.generation(),
        baseline.data().clone(),
        [ColumnVersion::BASELINE; 3],
        CommitPoint::new(run(1), CommitSeq::new(9)),
        BrickChanges::uniform(CommitSeq::new(9)),
    )
    .unwrap();
    let mut sources = SourceManifest::new(run(1), content());
    sources.record(&baseline, ColumnKind::Natural).unwrap();
    assert!(!sources.matches(|_| Lookup::Known(&restored)));
    assert_eq!(
        sources.record(&restored, ColumnKind::Natural),
        Err(StateError::SourceConflict)
    );
    assert!(sources.matches(|_| Lookup::Known(&baseline)));
}

// 运行、内容、生成或返回区域错误均不能复用来源，登记失败不改变清单。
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
        assert_eq!(
            sources.context_status(|_| Lookup::Known(&other)),
            ContextStatus::Changed
        );
    }
}

// 独立派生部分合并后任一实读 Brick 变化都会失效，液体变化不影响自然和方块。
#[test]
fn merged_sources_track_every_recorded_brick_but_not_liquids() {
    let original = snapshot(0, [1, 2, 0], 2);
    let mut natural = SourceManifest::new(run(1), content());
    natural.record(&original, ColumnKind::Natural).unwrap();
    let mut block = SourceManifest::new(run(1), content());
    block.record(&original, ColumnKind::Block).unwrap();
    natural.merge(&block).unwrap();
    assert_eq!(natural.len(), 1);
    assert!(natural.matches(|_| Lookup::Known(&original)));
    for versions in [[3, 2, 0], [1, 3, 0]] {
        let changed = snapshot(0, versions, 3);
        assert!(!natural.matches(|_| Lookup::Known(&changed)));
    }
    let liquid_only = snapshot(0, [1, 2, 3], 3);
    assert!(natural.matches(|_| Lookup::Known(&liquid_only)));
}

// 合并冲突在预检阶段失败，不会安装前面无冲突的新区域依赖。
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

// 未读 Brick 的历史前进不妨碍同区域已读来源合并。
#[test]
fn merging_sources_accepts_history_changes_outside_the_combined_read_set() {
    let original = snapshot(0, [0; 3], 0);
    let first = BrickPosition::from_coords([0; 3]).unwrap();
    let second = BrickPosition::from_coords([1; 3]).unwrap();
    let unread = BrickPosition::from_coords([2; 3]).unwrap();
    let updated = change_brick(&original, ColumnKind::Natural, unread, 1);
    let mut destination = SourceManifest::new(run(1), content());
    destination
        .record_brick(&original, ColumnKind::Natural, first)
        .unwrap();
    let mut incoming = SourceManifest::new(run(1), content());
    incoming
        .record_brick(&updated, ColumnKind::Natural, second)
        .unwrap();
    destination.merge(&incoming).unwrap();
    assert!(destination.matches(|_| Lookup::Known(&updated)));
    assert!(destination.matches(|_| Lookup::Known(&original)));
}

// 单区域的证明快照必须覆盖合并后的全部实读 Brick，不能拼接不一致的冻结输入。
#[test]
fn disjoint_reads_cannot_merge_inconsistent_frozen_snapshots() {
    let original = snapshot(0, [0; 3], 0);
    let first = BrickPosition::from_coords([0; 3]).unwrap();
    let second = BrickPosition::from_coords([1; 3]).unwrap();
    let updated = change_brick(&original, ColumnKind::Natural, second, 1);
    let mut destination = SourceManifest::new(run(1), content());
    destination
        .record_brick(&original, ColumnKind::Natural, first)
        .unwrap();
    let mut incoming = SourceManifest::new(run(1), content());
    incoming
        .record_brick(&updated, ColumnKind::Natural, second)
        .unwrap();
    assert_eq!(
        destination.merge(&incoming),
        Err(StateError::SourceConflict)
    );
    assert_eq!(
        destination.record_brick(&updated, ColumnKind::Natural, second),
        Err(StateError::SourceConflict)
    );
    assert!(destination.matches(|_| Lookup::Known(&updated)));
    assert!(destination.matches(|_| Lookup::Known(&original)));
}

// 清单独立强持有可证明的冻结数据和历史，计费包含可达载荷但不重复计内联句柄。
#[test]
fn manifests_retain_frozen_payloads_and_charge_reachable_memory() {
    let first = snapshot(0, [1, 0, 0], 1);
    let second = snapshot(1, [0; 3], 0);
    let mut sources = SourceManifest::new(run(1), Arc::clone(first.data().content()));
    assert!(sources.is_empty());
    sources.record(&first, ColumnKind::Natural).unwrap();
    sources.record(&second, ColumnKind::Liquid).unwrap();
    assert_eq!(sources.len(), 2);
    assert!(sources.memory_usage().heap_bytes >= first.payload_bytes() + second.payload_bytes());
    assert!(Arc::ptr_eq(sources.content(), first.data().content()));
    let copied = sources.clone();
    drop(sources);
    drop(first);
    drop(second);
    assert_eq!(copied.len(), 2);
    assert!(!copied.matches(|_| Lookup::NotResident));
}

// 去重只绑定本会话的活引用，换快照或清单仍必须严格核对来源。
#[test]
fn read_sessions_deduplicate_live_inputs_without_hiding_conflicting_snapshots() {
    let original = snapshot(0, [0; 3], 0);
    let position = BrickPosition::from_coords([1; 3]).unwrap();
    let conflicting = change_brick(&original, ColumnKind::Natural, position, 1);
    let cloned = original.clone();
    let mut sources = SourceManifest::new(run(1), content());
    {
        let mut reads = sources.read_session();
        for _ in 0..64 {
            reads
                .record_brick(&original, ColumnKind::Natural, position)
                .unwrap();
        }
        assert_eq!(reads.recorded_bricks(), 1);
        let cached_bytes = reads.memory_usage();
        for _ in 0..1024 {
            reads
                .record_brick(&original, ColumnKind::Natural, position)
                .unwrap();
        }
        assert_eq!(reads.recorded_bricks(), 1);
        assert_eq!(reads.memory_usage(), cached_bytes);
        reads
            .record_brick(&cloned, ColumnKind::Natural, position)
            .unwrap();
        assert_eq!(reads.recorded_bricks(), 2);
        assert_eq!(
            reads.record_brick(&conflicting, ColumnKind::Natural, position),
            Err(StateError::SourceConflict)
        );
        assert!(reads.manifest().matches(|_| Lookup::Known(&original)));
    }
    let mut another = SourceManifest::new(run(1), content());
    {
        let mut reads = another.read_session();
        reads
            .record_brick(&conflicting, ColumnKind::Natural, position)
            .unwrap();
        assert_eq!(
            reads.record_brick(&original, ColumnKind::Natural, position),
            Err(StateError::SourceConflict)
        );
    }
    assert!(!sources.matches(|_| Lookup::Known(&conflicting)));
    assert!(another.matches(|_| Lookup::Known(&conflicting)));
}
