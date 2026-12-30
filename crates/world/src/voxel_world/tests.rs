use std::{
    collections::{HashMap, HashSet},
    io,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use voxel::{
    BlockId, ChunkCoord, ChunkData, EmissiveRules, LiquidId, LocalPos, LodCoord, NaturalId,
    NaturalSample, RegionClass, RegionState, UndoConflict, VoxelSample, WorldVoxel,
};
use worldgen::{TerrainConfig, TerrainGenerator};

use super::{
    ActiveAnchorId, ChunkUniformSummary, ColdChunkSource, DEFAULT_ACTIVE_ANCHOR_RADIUS,
    LOCAL_PLAYER_ANCHOR, UNANCHORED_BURST_CAP, VoxelWorld,
};
use crate::VdbUndoError;

struct MockColdSource {
    chunks: Mutex<HashMap<ChunkCoord, Arc<ChunkData>>>,
    load_counts: Mutex<HashMap<ChunkCoord, usize>>,
    fail_coord: Option<ChunkCoord>,
    readonly: AtomicBool,
    readonly_reason: Option<String>,
}

impl MockColdSource {
    fn new() -> Self {
        Self {
            chunks: Mutex::new(HashMap::new()),
            load_counts: Mutex::new(HashMap::new()),
            fail_coord: None,
            readonly: AtomicBool::new(false),
            readonly_reason: None,
        }
    }

    fn insert_chunk(&self, coord: ChunkCoord, chunk: Arc<ChunkData>) {
        self.chunks.lock().unwrap().insert(coord, chunk);
    }

    fn load_count(&self, coord: ChunkCoord) -> usize {
        self.load_counts
            .lock()
            .unwrap()
            .get(&coord)
            .copied()
            .unwrap_or(0)
    }
}

impl ColdChunkSource for MockColdSource {
    fn load_chunk(&self, coord: ChunkCoord) -> io::Result<Option<Arc<ChunkData>>> {
        *self.load_counts.lock().unwrap().entry(coord).or_insert(0) += 1;
        if self.fail_coord == Some(coord) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "simulated cold chunk read error",
            ));
        }
        Ok(self.chunks.lock().unwrap().get(&coord).cloned())
    }

    fn saved_chunk_coords(&self) -> Vec<ChunkCoord> {
        let mut coords: Vec<ChunkCoord> = self.chunks.lock().unwrap().keys().copied().collect();
        coords.sort_unstable();
        coords
    }

    fn peek_uniform_summary(
        &self,
        coords: &[ChunkCoord],
    ) -> HashMap<ChunkCoord, ChunkUniformSummary> {
        let chunks = self.chunks.lock().unwrap();
        let mut out = HashMap::new();
        for &coord in coords {
            if let Some(chunk) = chunks.get(&coord)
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
        ..TerrainConfig::default()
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
    mock.insert_chunk(
        bad_coord,
        Arc::new(ChunkData::uniform(VoxelSample {
            block: BlockId(5),
            ..VoxelSample::AIR
        })),
    );
    mock.insert_chunk(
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
    assert!(world.vdb_has_chunk(coord));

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
    assert!(world.vdb_has_chunk(coord));

    // 重试成功且期间未再变脏 -> 清理 flushing 并释放冷页。
    let retry = world.take_dirty_chunks_for_checkpoint();
    assert_eq!(retry.len(), 1);
    world.apply_checkpoint_result(true, &[]);
    assert_eq!(world.pending_dirty_chunks(), 0);
    assert!(!world.vdb_has_chunk(coord));

    // 再次编辑并验证：刷写期间并发变脏时，成功回执不得误淘汰最新内存页。
    let _ = world.edit_block(target, BlockId(7)).unwrap();
    let _ = world.take_dirty_chunks_for_checkpoint();
    let _ = world.edit_block([41, 192, 40], BlockId(8)).unwrap();
    world.apply_checkpoint_result(true, &[]);
    assert_eq!(world.dirty_chunk_count(), 1);
    assert!(world.vdb_has_chunk(coord));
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
fn active_residency_reuses_arc_and_respects_single_cold_read() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<VoxelWorld>();

    let cold_coord = ChunkCoord::new(1, 0, 1);
    let baseline_coord = ChunkCoord::new(0, 0, 0);
    let outside_coord = ChunkCoord::new(10, 0, 10);
    let mock = Arc::new(MockColdSource::new());
    mock.insert_chunk(
        cold_coord,
        Arc::new(ChunkData::uniform(VoxelSample {
            block: BlockId(6),
            ..VoxelSample::AIR
        })),
    );
    let world = VoxelWorld::with_cold_source(
        flat_generator(),
        empty_emissive(),
        Arc::clone(&mock) as Arc<dyn ColdChunkSource>,
    );
    // 设置锚点只登记票据与淘汰越界项，绝不同步预生成整盒。
    world.set_active_anchor(
        LOCAL_PLAYER_ANCHOR,
        ChunkCoord::new(0, 0, 0),
        DEFAULT_ACTIVE_ANCHOR_RADIUS,
    );
    assert_eq!(world.active_resident_chunk_count(), 0);

    let c1 = world.sample_chunk(cold_coord).unwrap();
    let c2 = world.sample_chunk(cold_coord).unwrap();
    assert!(Arc::ptr_eq(&c1, &c2));
    assert_eq!(mock.load_count(cold_coord), 1);
    assert_eq!(world.active_resident_chunk_count(), 1);

    // `sample_voxel_cached` 优先命中活跃驻留并回填单块热缓存，不触发二次冷读。
    let mut hot = None;
    let v = world
        .sample_voxel_cached(cold_coord.origin_voxel().unwrap(), &mut hot)
        .unwrap();
    assert_eq!(v.block, BlockId(6));
    assert_eq!(mock.load_count(cold_coord), 1);
    assert!(
        hot.as_ref()
            .is_some_and(|(cc, arc)| *cc == cold_coord && Arc::ptr_eq(arc, &c1))
    );

    // 未修改程序化基线块同样只生成一次并复用同一 Arc。
    let b1 = world.sample_chunk(baseline_coord).unwrap();
    let b2 = world.sample_chunk(baseline_coord).unwrap();
    assert!(Arc::ptr_eq(&b1, &b2));
    assert_eq!(world.active_resident_chunk_count(), 2);

    // 锚点外单格采样保持轻量，不触发整块驻留写入。
    let _ = world
        .sample_voxel_cached(outside_coord.origin_voxel().unwrap(), &mut hot)
        .unwrap();
    assert_eq!(world.active_resident_chunk_count(), 2);

    // 锚点外冷块即便 `sample_chunk` 读取也不污染活跃驻留表。
    let _ = world.sample_chunk(outside_coord).unwrap();
    assert_eq!(world.active_resident_chunk_count(), 2);
}

#[test]
fn active_anchor_hysteresis_and_multi_anchor_eviction() {
    let world = VoxelWorld::new(flat_generator(), empty_emissive());
    let anchor_b = ActiveAnchorId(1);
    world.set_active_anchor(LOCAL_PLAYER_ANCHOR, ChunkCoord::new(0, 0, 0), 3);

    let edge = ChunkCoord::new(3, 0, 0);
    let edge_arc = world.sample_chunk(edge).unwrap();
    assert_eq!(world.active_resident_chunk_count(), 1);

    // 移至 (-1, 0, 0) 后，edge 距新中心 4 块，仍在 radius(3) + 滞回(1) 内 -> 严禁淘汰。
    world.set_active_anchor(LOCAL_PLAYER_ANCHOR, ChunkCoord::new(-1, 0, 0), 3);
    assert_eq!(world.active_resident_chunk_count(), 1);
    let edge_again = world.sample_chunk(edge).unwrap();
    assert!(Arc::ptr_eq(&edge_arc, &edge_again));

    // 在滞回带内未命中的块不应主动写入驻留缓存。
    let hysteresis_miss = ChunkCoord::new(3, 0, 1);
    let _ = world.sample_chunk(hysteresis_miss).unwrap();
    assert_eq!(world.active_resident_chunk_count(), 1);

    // 额外登记锚点 B 覆盖 edge，即使主锚点移远仍应保留。
    world.set_active_anchor(anchor_b, ChunkCoord::new(4, 0, 0), 2);
    world.set_active_anchor(LOCAL_PLAYER_ANCHOR, ChunkCoord::new(-2, 0, 0), 3);
    assert_eq!(world.active_resident_chunk_count(), 1);

    // 移除锚点 B 后，edge 距主锚点 5 块（> 3 + 1），应干净淘汰。
    world.remove_active_anchor(anchor_b);
    assert_eq!(world.active_resident_chunk_count(), 0);

    // 清空所有锚点同时清空驻留表。
    let _ = world.sample_chunk(ChunkCoord::new(-2, 0, 0)).unwrap();
    assert_eq!(world.active_resident_chunk_count(), 1);
    world.clear_active_anchors();
    assert_eq!(world.active_resident_chunk_count(), 0);
}

#[test]
fn edits_undo_and_checkpoint_eviction_invalidate_active_residency() {
    let mock = Arc::new(MockColdSource::new());
    let mut world = VoxelWorld::with_cold_source(
        flat_generator(),
        empty_emissive(),
        Arc::clone(&mock) as Arc<dyn ColdChunkSource>,
    );
    let target = [8_i64, 192, 8];
    let coord = ChunkCoord::from_world_voxel(target[0], target[1], target[2]);
    world.set_active_anchor(LOCAL_PLAYER_ANCHOR, coord, DEFAULT_ACTIVE_ANCHOR_RADIUS);

    // 预热基线块进活跃驻留表。
    let base_arc = world.sample_chunk(coord).unwrap();
    assert_eq!(
        base_arc
            .get(LocalPos::from_world_voxel(8, 192, 8).index())
            .block,
        BlockId(0)
    );
    assert_eq!(world.active_resident_chunk_count(), 1);
    assert_eq!(mock.load_count(coord), 1);

    // 编辑写入后立即失效驻留旧快照并读到新值（load_cold_bases 直接复用活跃驻留不重读冷盘）；
    // 撤销折叠回基线同样不返回旧数据。
    let (_, undo) = world
        .commit_vdb_edits(&[(
            WorldVoxel::new(8, 192, 8),
            VoxelSample {
                block: BlockId(5),
                ..VoxelSample::AIR
            },
        )])
        .unwrap();
    assert_eq!(mock.load_count(coord), 1);
    assert_eq!(world.active_resident_chunk_count(), 0);
    assert_eq!(world.sample_voxel(target).unwrap().block, BlockId(5));
    world.apply_vdb_undo(undo).unwrap();
    assert_eq!(world.sample_voxel(target).unwrap().block, BlockId(0));

    // 编辑 -> 刷盘成功释放冷页：模拟冷盘已落盘为 BlockId(9)，随后读取绝不能命中旧缓存。
    let _ = world.edit_block(target, BlockId(9)).unwrap();
    let batch = world.take_dirty_chunks_for_checkpoint();
    assert_eq!(batch.len(), 1);
    mock.insert_chunk(coord, Arc::clone(&batch[0].1));
    world.apply_checkpoint_result(true, &[]);
    assert!(!world.vdb_has_chunk(coord));
    assert_eq!(world.active_resident_chunk_count(), 0);

    let reloaded = world.sample_chunk(coord).unwrap();
    assert_eq!(
        reloaded
            .get(LocalPos::from_world_voxel(8, 192, 8).index())
            .block,
        BlockId(9)
    );
    // 预热基线时查过 1 次冷盘（未命中），检查点释放后首次重载再查 1 次（命中新值）。
    assert_eq!(mock.load_count(coord), 2);

    // 再次从驻留命中应直接复用，不重复访问冷盘。
    let reloaded_again = world.sample_chunk(coord).unwrap();
    assert!(Arc::ptr_eq(&reloaded, &reloaded_again));
    assert_eq!(mock.load_count(coord), 2);
}

#[test]
fn cold_read_error_inside_active_anchor_is_never_cached_or_masked() {
    let bad_coord = ChunkCoord::new(0, 5, 0);
    let mut mock = MockColdSource::new();
    mock.fail_coord = Some(bad_coord);
    let mock = Arc::new(mock);
    let world = VoxelWorld::with_cold_source(
        flat_generator(),
        empty_emissive(),
        Arc::clone(&mock) as Arc<dyn ColdChunkSource>,
    );
    world.set_active_anchor(LOCAL_PLAYER_ANCHOR, bad_coord, DEFAULT_ACTIVE_ANCHOR_RADIUS);

    for _ in 0..2 {
        assert_eq!(
            world.sample_chunk(bad_coord).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        let mut cache = None;
        assert_eq!(
            world
                .sample_voxel_cached(bad_coord.origin_voxel().unwrap(), &mut cache)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
        assert!(cache.is_none());
        assert_eq!(world.active_resident_chunk_count(), 0);
    }
    assert_eq!(mock.load_count(bad_coord), 4);
}

#[test]
fn unanchored_burst_window_reuses_chunks_and_stays_bounded() {
    let world = VoxelWorld::new(flat_generator(), empty_emissive());
    let first = ChunkCoord::new(0, 0, 0);
    let a = world.sample_chunk(first).unwrap();
    let b = world.sample_chunk(first).unwrap();
    assert!(Arc::ptr_eq(&a, &b));
    assert_eq!(world.active_resident_chunk_count(), 1);

    for i in 1..=(UNANCHORED_BURST_CAP as i64 + 16) {
        let _ = world.sample_chunk(ChunkCoord::new(i, 0, 0)).unwrap();
        assert!(world.active_resident_chunk_count() <= UNANCHORED_BURST_CAP);
    }
    assert_eq!(world.active_resident_chunk_count(), UNANCHORED_BURST_CAP);
    // 最早插入的块已被 FIFO 淘汰，重新采样应触发重新生成而非命中旧 Arc。
    let a_reloaded = world.sample_chunk(first).unwrap();
    assert!(!Arc::ptr_eq(&a, &a_reloaded));
    assert_eq!(world.active_resident_chunk_count(), UNANCHORED_BURST_CAP);
}
