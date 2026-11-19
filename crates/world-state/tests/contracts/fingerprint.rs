//! 规范区域内容身份的跨运行、解释上下文与编码无关性合同。

use std::sync::Arc;

use content::{CompiledContent, ContentChunk, PackSource, SOURCE_FORMAT_VERSION, compile};
use voxel::{
    BlockId, BrickPosition, BrickView, ChunkData, ChunkIndex, IdEncoding, LiquidId, NaturalId,
    NaturalSample, VoxelSample,
};
use world_state::{
    BrickChanges, ChunkContentId, ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, RunEpoch,
    WorldRun,
};

use super::support::{input, key, run};

fn context() -> Arc<CompiledContent> {
    let source = PackSource::parse(
        &format!(r#"{{"format_version":{SOURCE_FORMAT_VERSION},"id":"test","dependencies":[]}}"#),
        r#"[
            {"operation":"define","id":"test:rock","definition":{"kind":"natural"}},
            {"operation":"define","id":"test:soil","definition":{"kind":"natural"}},
            {"operation":"define","id":"test:paint","definition":{"kind":"texture","source":{"kind":"solid","size":[1,1],"color":[1,2,3,255]}}},
            {"operation":"define","id":"test:surface","definition":{"kind":"surface","albedo":"test:paint"}},
            {"operation":"define","id":"test:cube_a","definition":{"kind":"cube","faces":["test:surface","test:surface","test:surface","test:surface","test:surface","test:surface"],"period":{"cells":1,"repeats":1}}},
            {"operation":"define","id":"test:cube_b","definition":{"kind":"cube","faces":["test:surface","test:surface","test:surface","test:surface","test:surface","test:surface"],"period":{"cells":1,"repeats":1}}},
            {"operation":"define","id":"test:water","definition":{"kind":"liquid","max_level":2}}
        ]"#,
    )
    .unwrap();
    Arc::new(compile(&[source]).unwrap())
}

fn snapshot(content: Arc<CompiledContent>, data: ChunkData) -> ChunkSnapshot {
    ChunkSnapshot::baseline(
        run(1),
        key(0),
        input(b"generator"),
        ContentChunk::new(content, data).unwrap(),
    )
}

// 显式格式映射保留摘要全部字节，不把它解释成生成来源身份。
#[test]
fn explicit_hash_mapping_preserves_all_digest_bytes() {
    let hash = blake3::hash(b"external cache manifest digest");
    let id = ChunkContentId::from_hash(hash);
    assert_eq!(id.bytes(), *hash.as_bytes());
}

// 不共享 Arc 的相同解释上下文及载荷得到相同身份。
#[test]
fn independently_allocated_equal_contexts_and_payloads_have_equal_ids() {
    let first = snapshot(context(), ChunkData::uniform(VoxelSample::AIR));
    let second = snapshot(context(), ChunkData::from_fn(|_| VoxelSample::AIR));
    assert!(!Arc::ptr_eq(
        first.data().content(),
        second.data().content()
    ));
    assert_eq!(first.data().content().id(), second.data().content().id());
    assert_eq!(first.content_id(), second.content_id());
}

// 死调色板、混合载荷与均匀编码只要解码结果相同就具有相同内容身份。
#[test]
fn logical_equality_ignores_dead_palettes_and_compaction_in_all_columns() {
    let content = context();
    let original = snapshot(Arc::clone(&content), ChunkData::uniform(VoxelSample::AIR));
    let indices = [0, 1, 2].map(|value| ChunkIndex::new(value).unwrap());
    let mut edit = original.data().data().edit();
    edit.set_natural(indices[0], NaturalSample::saturated(NaturalId(1)));
    edit.set_block(indices[1], BlockId(1));
    edit.set_liquid(indices[2], LiquidId(1));
    edit.set_natural(indices[0], NaturalSample::AIR);
    edit.set_block(indices[1], BlockId(0));
    edit.set_liquid(indices[2], LiquidId(0));
    let mixed = edit.finish();
    let position = BrickPosition::new(0).unwrap();
    let BrickView::Mixed(natural) = mixed.natural_brick(position) else {
        panic!("未整理自然列应保留死调色板");
    };
    let BrickView::Mixed(block) = mixed.block_brick(position) else {
        panic!("未整理方块列应保留死调色板");
    };
    let BrickView::Mixed(liquid) = mixed.liquid_brick(position) else {
        panic!("未整理液体列应保留死调色板");
    };
    let dead_palette = IdEncoding::Palette {
        bits: 1,
        entries: 2,
    };
    assert_eq!(natural.id_encoding(), dead_palette);
    assert_eq!(block.encoding(), dead_palette);
    assert_eq!(liquid.encoding(), dead_palette);
    assert_eq!(mixed.uniform_value(), None);
    let compact = mixed.compacted([u64::MAX; 3]);
    assert_eq!(compact.uniform_value(), Some(VoxelSample::AIR));
    let mixed = snapshot(Arc::clone(&content), mixed);
    let compact = snapshot(content, compact);
    assert_eq!(original.content_id(), mixed.content_id());
    assert_eq!(mixed.content_id(), compact.content_id());
}

// 自然材料、内部密度、方块编号与液体完整状态分别参与身份，包括最后一个空间槽位。
#[test]
fn each_logical_column_field_changes_the_content_id() {
    let content = context();
    let natural = NaturalSample::saturated(NaturalId(1));
    let pairs = [
        (
            VoxelSample {
                natural,
                ..VoxelSample::AIR
            },
            VoxelSample {
                natural: NaturalSample::saturated(NaturalId(2)),
                ..VoxelSample::AIR
            },
        ),
        (
            VoxelSample {
                natural,
                ..VoxelSample::AIR
            },
            VoxelSample {
                natural: NaturalSample::new(NaturalId(1), 96).unwrap(),
                ..VoxelSample::AIR
            },
        ),
        (
            VoxelSample {
                block: BlockId(1),
                ..VoxelSample::AIR
            },
            VoxelSample {
                block: BlockId(2),
                ..VoxelSample::AIR
            },
        ),
        (
            VoxelSample {
                liquid: LiquidId(1),
                ..VoxelSample::AIR
            },
            VoxelSample {
                liquid: LiquidId(2),
                ..VoxelSample::AIR
            },
        ),
    ];
    let last = ChunkIndex::all().next_back().unwrap();
    for (before, after) in pairs {
        let before = snapshot(
            Arc::clone(&content),
            ChunkData::from_fn(|index| {
                if index == last {
                    before
                } else {
                    VoxelSample::AIR
                }
            }),
        );
        let after = snapshot(
            Arc::clone(&content),
            ChunkData::from_fn(|index| {
                if index == last {
                    after
                } else {
                    VoxelSample::AIR
                }
            }),
        );
        assert_ne!(before.content_id(), after.content_id());
    }
}

// material 为 0 的详细外部密度不被空气占用汇总吞掉。
#[test]
fn detailed_outside_density_changes_the_id_without_material_occupancy() {
    let content = context();
    let air = snapshot(Arc::clone(&content), ChunkData::uniform(VoxelSample::AIR));
    let mut edit = air.data().data().edit();
    edit.set_natural(
        ChunkIndex::new(17459).unwrap(),
        NaturalSample::new(NaturalId(0), 144).unwrap(),
    );
    let outside = snapshot(content, edit.finish());
    assert_eq!(air.data().data().summary(), outside.data().data().summary());
    assert_ne!(air.content_id(), outside.content_id());
}

// 每列的格位置都是逻辑内容，不能只对材料集合或占用数量求摘要。
#[test]
fn moving_samples_within_or_across_bricks_changes_each_column_id() {
    let content = context();
    let first = ChunkIndex::from_coords([0, 0, 0]).unwrap();
    for sample in [
        VoxelSample {
            natural: NaturalSample::new(NaturalId(1), 96).unwrap(),
            ..VoxelSample::AIR
        },
        VoxelSample {
            block: BlockId(1),
            ..VoxelSample::AIR
        },
        VoxelSample {
            liquid: LiquidId(1),
            ..VoxelSample::AIR
        },
    ] {
        let original = snapshot(
            Arc::clone(&content),
            ChunkData::from_fn(|index| {
                if index == first {
                    sample
                } else {
                    VoxelSample::AIR
                }
            }),
        );
        for coords in [[1, 0, 0], [8, 0, 0], [0, 8, 0], [0, 0, 8]] {
            let moved = ChunkIndex::from_coords(coords).unwrap();
            let moved = snapshot(
                Arc::clone(&content),
                ChunkData::from_fn(|index| {
                    if index == moved {
                        sample
                    } else {
                        VoxelSample::AIR
                    }
                }),
            );
            assert_ne!(original.content_id(), moved.content_id());
        }
    }
}

// 编辑改回后即使列来源和 Brick 历史继续前进，内容身份也恢复原值。
#[test]
fn restoring_payload_restores_id_despite_advanced_column_and_brick_history() {
    let content = context();
    let original = snapshot(Arc::clone(&content), ChunkData::uniform(VoxelSample::AIR));
    let index = ChunkIndex::new(17).unwrap();
    let mut edit = original.data().data().edit();
    edit.set_block(index, BlockId(1));
    let edited = snapshot(Arc::clone(&content), edit.finish());
    assert_ne!(original.content_id(), edited.content_id());
    let mut edit = edited.data().data().edit();
    edit.set_block(index, BlockId(0));
    let sequence = CommitSeq::new(7);
    let restored = ChunkSnapshot::new(
        key(0),
        input(b"generator"),
        ContentChunk::new(content, edit.finish()).unwrap(),
        [ColumnVersion::from_commit(sequence); 3],
        CommitPoint::new(run(1), sequence),
        BrickChanges::BASELINE
            .advanced(sequence, [0, 1, 0])
            .unwrap(),
    )
    .unwrap();
    assert_ne!(original.column_versions(), restored.column_versions());
    assert_ne!(original.brick_changes(), restored.brick_changes());
    assert_eq!(original.content_id(), restored.content_id());
}

// 世界、区域、启动世代、生成来源和提交元数据不混入区域内容摘要。
#[test]
fn equal_payloads_keep_their_id_across_runs_and_source_metadata() {
    let original = snapshot(context(), ChunkData::uniform(VoxelSample::AIR));
    let next_run = WorldRun {
        epoch: RunEpoch::FIRST.next().unwrap(),
        ..run(1)
    };
    for (run, key, generation) in [
        (next_run, key(0), input(b"generator")),
        (run(2), key(0), input(b"generator")),
        (run(1), key(1), input(b"generator")),
        (run(1), key(0), input(b"different generator")),
    ] {
        let sequence = CommitSeq::new(11);
        let other = ChunkSnapshot::new(
            key,
            generation,
            original.data().clone(),
            [ColumnVersion::from_commit(sequence); 3],
            CommitPoint::new(run, sequence),
            BrickChanges::uniform(sequence),
        )
        .unwrap();
        assert_eq!(original.content_id(), other.content_id());
    }
}

// 相同非零裸编号不能跨不同内容解释上下文复用摘要。
#[test]
fn equal_raw_values_have_different_ids_in_different_content_contexts() {
    let compile_natural = |name| {
        let source = PackSource::parse(
            &format!(
                r#"{{"format_version":{SOURCE_FORMAT_VERSION},"id":"test","dependencies":[]}}"#
            ),
            &format!(
                r#"[{{"operation":"define","id":"test:{name}","definition":{{"kind":"natural"}}}}]"#
            ),
        )
        .unwrap();
        Arc::new(compile(&[source]).unwrap())
    };
    let raw = VoxelSample {
        natural: NaturalSample::saturated(NaturalId(1)),
        ..VoxelSample::AIR
    };
    let first = snapshot(compile_natural("rock"), ChunkData::uniform(raw));
    let second = snapshot(compile_natural("soil"), ChunkData::uniform(raw));
    assert_eq!(
        first.data().data().uniform_value(),
        second.data().data().uniform_value()
    );
    assert_ne!(first.data().content().id(), second.data().content().id());
    assert_ne!(first.content_id(), second.content_id());
}

// 计算身份不在载荷内隐藏新缓存，也不改变快照已有内存计费。
#[test]
fn computing_content_ids_does_not_change_payload_memory_accounting() {
    let snapshot = snapshot(context(), ChunkData::uniform(VoxelSample::AIR));
    let bytes = snapshot.payload_bytes();
    let usage = snapshot.data().data().memory_usage();
    assert_eq!(usage.heap_bytes, 0);
    let first = snapshot.content_id();
    assert_eq!(first, snapshot.content_id());
    assert_eq!(snapshot.payload_bytes(), bytes);
    assert_eq!(snapshot.data().data().memory_usage(), usage);
}
