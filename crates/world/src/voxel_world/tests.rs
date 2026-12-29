use std::{
    collections::{HashMap, HashSet},
    io,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use voxel::{
    BlockId, ChunkCoord, ChunkData, EmissiveRules, LiquidId, LocalPos, LodCoord, NaturalId,
    NaturalSample, RegionClass, RegionState, UndoConflict, VoxelSample, WorldVoxel,
};
use worldgen::{TerrainConfig, TerrainGenerator};

use super::{ChunkUniformSummary, ColdChunkSource, VoxelWorld};
use crate::VdbUndoError;

struct MockColdSource {
    chunks: HashMap<ChunkCoord, Arc<ChunkData>>,
    fail_coord: Option<ChunkCoord>,
    readonly: AtomicBool,
    readonly_reason: Option<String>,
}

impl MockColdSource {
    fn new() -> Self {
        Self {
            chunks: HashMap::new(),
            fail_coord: None,
            readonly: AtomicBool::new(false),
            readonly_reason: None,
        }
    }
}

impl ColdChunkSource for MockColdSource {
    fn load_chunk(&self, coord: ChunkCoord) -> io::Result<Option<Arc<ChunkData>>> {
        if self.fail_coord == Some(coord) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "simulated cold chunk read error",
            ));
        }
        Ok(self.chunks.get(&coord).cloned())
    }

    fn saved_chunk_coords(&self) -> Vec<ChunkCoord> {
        let mut coords: Vec<ChunkCoord> = self.chunks.keys().copied().collect();
        coords.sort_unstable();
        coords
    }

    fn peek_uniform_summary(
        &self,
        coords: &[ChunkCoord],
    ) -> HashMap<ChunkCoord, ChunkUniformSummary> {
        let mut out = HashMap::new();
        for &coord in coords {
            if let Some(chunk) = self.chunks.get(&coord)
                && (chunk.uniform_value().is_some() || chunk.solid_uniform_value().is_some())
            {
                out.insert(
                    coord,
                    ChunkUniformSummary {
                        full: chunk.uniform_value(),
                        solid: chunk.solid_uniform_value(),
                    },
                );
            }
        }
        out
    }

    fn is_readonly(&self) -> bool {
        self.readonly.load(Ordering::Acquire)
    }

    fn readonly_reason(&self) -> Option<String> {
        self.is_readonly().then(|| {
            self.readonly_reason
                .clone()
                .unwrap_or_else(|| "mock readonly".to_owned())
        })
    }
}

fn flat_generator() -> TerrainGenerator {
    TerrainGenerator::new(TerrainConfig {
        seed: 7,
        base_height: 0,
        relief: 0.0,
        caves: false,
        sea_level: -64,
    })
}

fn empty_emissive() -> EmissiveRules {
    EmissiveRules::from_ids([], [], [])
}

#[test]
fn edits_return_full_authoritative_dirty_set_and_undo_rejects_conflicts() {
    let mut world = VoxelWorld::new(flat_generator(), empty_emissive());
    // 远在高空且位于负坐标区块边界角点：不依赖任何视觉驻留仍须返回全部 8 个受影响 L0 块。
    let corner = [0_i64, 192, 0];
    let report = world.edit_block(corner, BlockId(1)).unwrap();
    assert_eq!(report.modified_voxels, 1);
    assert_eq!(report.world_rev, 1);
    assert_eq!(report.dirty_chunks.len(), 8);
    assert!(report.dirty_chunks.contains(&ChunkCoord::new(0, 6, 0)));
    assert!(report.dirty_chunks.contains(&ChunkCoord::new(-1, 5, -1)));
    assert_eq!(world.sample_voxel(corner).unwrap().block, BlockId(1));

    let changes = world.drain_changes();
    assert_eq!(changes.len(), 1);
    assert_eq!(changes[0].world_rev, 1);
    assert_eq!(changes[0].dirty_chunks, report.dirty_chunks);

    // 同一值写入不递增版本号也不记录变更。
    let noop = world.edit_block(corner, BlockId(1)).unwrap();
    assert_eq!(noop.modified_voxels, 0);
    assert_eq!(noop.world_rev, 1);
    assert!(world.drain_changes().is_empty());

    // 经 VDB 提交编辑并执行冲突校验与撤销。
    let pos = WorldVoxel::new(10, 192, 10);
    let target = VoxelSample {
        block: BlockId(2),
        ..VoxelSample::AIR
    };
    let (vdb_rep, undo) = world.commit_vdb_edits(&[(pos, target)]).unwrap();
    assert_eq!(vdb_rep.world_rev, 2);
    assert_eq!(world.sample_voxel([10, 192, 10]).unwrap().block, BlockId(2));

    // 纯液体变更不递增固体表面版本号。
    let liq_coord = ChunkCoord::new(3, 6, 3);
    let liq_rev_before = world.surface_input_rev(liq_coord);
    let liq_pos = WorldVoxel::new(100, 196, 100);
    let (liq_rep, liq_undo) = world
        .commit_vdb_edits(&[(
            liq_pos,
            VoxelSample {
                liquid: LiquidId(1),
                ..VoxelSample::AIR
            },
        )])
        .unwrap();
    assert!(liq_rep.dirty_chunks.is_empty());
    assert_eq!(world.surface_input_rev(liq_coord), liq_rev_before);
    assert!(world.has_active_dirty_l0(liq_coord));
    assert!(!world.has_active_surface_dirty_l0(liq_coord));
    world.apply_vdb_undo(liq_undo).unwrap();
    assert!(!world.has_active_dirty_l0(liq_coord));

    // 冲突撤销整批拒绝且零修改。
    let stale_undo = undo.clone();
    world.edit_block([10, 192, 10], BlockId(3)).unwrap();
    let err = world
        .apply_vdb_undo(stale_undo)
        .expect_err("已覆写体素的旧撤销必须冲突");
    assert!(matches!(
        err,
        VdbUndoError::Conflict(UndoConflict::VoxelModified { .. })
    ));
    assert_eq!(world.sample_voxel([10, 192, 10]).unwrap().block, BlockId(3));

    // 恢复到 BlockId(2) 后正常应用原撤销回退至空气并折叠纯内存块。
    world.edit_block([10, 192, 10], BlockId(2)).unwrap();
    let _ = world.apply_vdb_undo(undo).unwrap();
    assert_eq!(world.sample_voxel([10, 192, 10]).unwrap().block, BlockId(0));

    // 跨块球形自然雕刻也返回全部受影响邻块。
    let sphere_rep = world
        .edit_natural_sphere([16.0, 0.0, 16.0], 2.0, 120, NaturalId(1))
        .unwrap();
    assert!(sphere_rep.modified_voxels > 0);
    assert!(sphere_rep.dirty_chunks.len() >= 2);
}

#[test]
fn cold_read_errors_propagate_without_falling_back_to_baseline() {
    let bad_coord = ChunkCoord::new(2, 5, 2);
    let neighbor_coord = ChunkCoord::new(1, 5, 1);
    let air_baseline_coord = ChunkCoord::new(10, 5, 10);
    let mut mock = MockColdSource::new();
    mock.chunks.insert(
        bad_coord,
        Arc::new(ChunkData::uniform(VoxelSample {
            block: BlockId(5),
            ..VoxelSample::AIR
        })),
    );
    mock.chunks.insert(
        air_baseline_coord,
        Arc::new(ChunkData::uniform(VoxelSample::AIR)),
    );
    mock.fail_coord = Some(bad_coord);

    let mut world =
        VoxelWorld::with_cold_source(flat_generator(), empty_emissive(), Arc::new(mock));
    // 与程序化纯空基线一致的冷块在构造期自动折叠，远离活跃脏块时仍判为纯空。
    assert!(!world.has_active_dirty_l0(air_baseline_coord));
    assert_eq!(
        world.classify_region(LodCoord::l0(air_baseline_coord)),
        RegionClass::AlwaysAir
    );
    // 紧邻活跃脏块的区块保守降级为 MaybeSurface，防止漏建跨块边界表面。
    assert_eq!(
        world.classify_region(LodCoord::l0(neighbor_coord)),
        RegionClass::MaybeSurface
    );
    assert!(world.has_active_dirty_l0(bad_coord));
    assert!(world.has_active_surface_dirty_l0(bad_coord));

    let origin = bad_coord.origin_voxel().unwrap();
    assert_eq!(
        world.sample_voxel(origin).unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
    let mut cache = None;
    assert_eq!(
        world
            .sample_voxel_cached(origin, &mut cache)
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidData
    );
    assert!(cache.is_none());
    assert_eq!(
        world.sample_chunk(bad_coord).unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );

    let mut box_out = vec![VoxelSample::AIR; 4];
    assert_eq!(
        world
            .read_voxel_box(origin, [2, 2, 2], &mut box_out)
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidData
    );
    assert!(box_out.is_empty());

    assert_eq!(
        world.query_chunk_summary(bad_coord).unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
    assert_eq!(
        world.query_region_summary(origin, 8).unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
    assert_eq!(
        world.edit_block(origin, BlockId(1)).unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
}

#[test]
fn checkpoint_failure_restores_dirty_chunks_and_success_evicts_cold_pages() {
    let mock = Arc::new(MockColdSource::new());
    let mock_source: Arc<dyn ColdChunkSource> = Arc::clone(&mock) as Arc<dyn ColdChunkSource>;
    let mut world = VoxelWorld::with_cold_source(flat_generator(), empty_emissive(), mock_source);
    let target = [40_i64, 192, 40];
    let coord = ChunkCoord::from_world_voxel(target[0], target[1], target[2]);
    let lp = LocalPos::from_world_voxel(target[0], target[1], target[2]);
    let _ = world.edit_block(target, BlockId(4)).unwrap();
    assert_eq!(world.dirty_chunk_count(), 1);
    assert_eq!(world.pending_dirty_chunks(), 1);
    assert!(world.vdb_contains_for_test(coord));

    // 首次取走检查点载荷并模拟失败：全量退回 dirty_chunks 且不释放内存页。
    let batch = world.take_dirty_chunks_for_checkpoint();
    assert_eq!(batch.len(), 1);
    assert_eq!(batch[0].0, coord);
    assert_eq!(batch[0].1.get(lp.index()).block, BlockId(4));
    assert_eq!(world.dirty_chunk_count(), 0);
    assert_eq!(world.flushing_chunk_count_for_test(), 1);
    assert!(world.take_dirty_chunks_for_checkpoint().is_empty());

    world.apply_checkpoint_result(false, &[coord]);
    assert_eq!(world.dirty_chunk_count(), 1);
    assert_eq!(world.flushing_chunk_count_for_test(), 0);
    assert!(world.vdb_contains_for_test(coord));

    // 重试成功且期间未再变脏 -> 清理 flushing 并释放冷页。
    let retry = world.take_dirty_chunks_for_checkpoint();
    assert_eq!(retry.len(), 1);
    world.apply_checkpoint_result(true, &[]);
    assert_eq!(world.pending_dirty_chunks(), 0);
    assert!(!world.vdb_contains_for_test(coord));

    // 再次编辑并验证：刷写期间并发变脏时，成功回执不得误淘汰最新内存页。
    let _ = world.edit_block(target, BlockId(7)).unwrap();
    let _ = world.take_dirty_chunks_for_checkpoint();
    let _ = world.edit_block([41, 192, 40], BlockId(8)).unwrap();
    world.apply_checkpoint_result(true, &[]);
    assert_eq!(world.dirty_chunk_count(), 1);
    assert!(world.vdb_contains_for_test(coord));
    assert_eq!(world.sample_voxel([41, 192, 40]).unwrap().block, BlockId(8));

    // 验证摘要查询与只读态拒绝写入。
    let summary = world.query_chunk_summary(coord).unwrap();
    assert_eq!(summary.state, RegionState::Mixed);
    mock.readonly.store(true, Ordering::Release);
    assert!(world.is_readonly());
    assert!(world.edit_block([42, 192, 40], BlockId(9)).is_err());

    let mut dirty_set = HashSet::new();
    dirty_set.insert(coord);
    assert!(
        world
            .commit_chunk_batch(
                vec![(
                    coord,
                    Arc::new(ChunkData::uniform(VoxelSample {
                        natural: NaturalSample::AIR,
                        ..VoxelSample::AIR
                    }))
                )],
                dirty_set,
                1,
                &[[42, 192, 40]],
            )
            .is_err()
    );
}

#[test]
fn world_storage_cold_source_adapter_round_trips_edits() {
    use std::time::{SystemTime, UNIX_EPOCH};

    use storage::{SaveCheckpoint, WorldMeta, WorldStorage};

    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = TempDirGuard(std::env::temp_dir().join(format!(
        "verdantor_voxel_world_storage_{}_{}",
        std::process::id(),
        unique
    )));
    let storage = Arc::new(WorldStorage::create_new(&dir.0, WorldMeta::with_seed(7)).unwrap());
    let storage_source: Arc<dyn ColdChunkSource> = Arc::clone(&storage) as Arc<dyn ColdChunkSource>;
    let target = [33_i64, 192, 33];
    let coord = ChunkCoord::from_world_voxel(target[0], target[1], target[2]);

    {
        let mut world = VoxelWorld::with_cold_source(
            flat_generator(),
            empty_emissive(),
            Arc::clone(&storage_source),
        );
        let _ = world.edit_block(target, BlockId(3)).unwrap();
        let chunks = world.take_dirty_chunks_for_checkpoint();
        assert_eq!(chunks.len(), 1);
        storage
            .save_checkpoint_blocking(SaveCheckpoint {
                chunks,
                meta: WorldMeta::with_seed(7),
                player_state: None,
            })
            .unwrap();
        world.apply_checkpoint_result(true, &[]);
        assert_eq!(world.pending_dirty_chunks(), 0);
        assert!(!world.vdb_contains_for_test(coord));
    }

    let reopened = VoxelWorld::with_cold_source(flat_generator(), empty_emissive(), storage_source);
    assert!(reopened.has_active_dirty_l0(coord));
    assert_eq!(reopened.sample_voxel(target).unwrap().block, BlockId(3));

    drop(reopened);
    storage.close().unwrap();
}
