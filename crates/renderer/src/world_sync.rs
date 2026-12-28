mod gpu_cache;
mod pack_install;
mod render_telemetry;
mod swaps;
mod view_stream;

use std::collections::HashMap;
use std::sync::Arc;
#[cfg(any(test, feature = "test-support"))]
use std::sync::Weak;
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::Instant;

use bevy::prelude::*;
use bevy::render::{ExtractSchedule, Render, RenderApp, RenderSystems};
use mesher::SurfaceGeometry;
use storage::{StorageStats, WorldStorage};
use voxel::ChunkCoord;
#[cfg(any(test, feature = "test-support"))]
use world::MeshSwapBatch;
#[cfg(test)]
use world::TerrainGenerator;
use world::{
    ContentRegistry, LOD_LEVEL_COUNT, LodCoord, LodQuality, LodViewParams, MAX_LOD_LEVEL,
    StreamerConfig, TerrainConfig, WorldEvent, WorldStats, WorldStreamer,
    terrain_generator_from_registry,
};

use crate::arena::{ExtractedArenaDelta, SharedTerrainArena, TerrainGpuPools};
#[cfg(any(test, feature = "test-support"))]
use crate::arena::{GeometryAllocation, PoolSlice, TerrainSlotGpu};
use crate::arena_render::{
    ExtractedTerrainDraws, TerrainArenaBindGroups, TerrainChunkInfo, TerrainIndirectState,
    TerrainPipelineCache, TerrainViewDrawTable, dispatch_terrain_culling, extract_arena_delta,
    extract_terrain_draws, init_terrain_arena_layouts, init_terrain_culling,
    init_terrain_material_layout_holder, prepare_terrain_arena_pools, queue_terrain_arena_non_mesh,
};
use crate::camera::ClientStep;
use crate::light_volume::LightVolumeUniformParams;
use crate::mesh_pack::CHUNK_SIZE_METERS;

use gpu_cache::{GpuMeshLru, InstalledChunk, PendingInstallItem};
use pack_install::PackDone;
pub use render_telemetry::{
    ExtractedTerrainMeshes, RENDER_CPU_RING_CAP, RenderCpuFrameTimer, RenderCpuSample,
    RenderSnapshot, RenderTelemetry, SharedRenderTelemetry, mark_render_cpu_start,
    record_render_cpu_end,
};
use render_telemetry::{
    collect_render_metrics, extract_terrain_meshes, mark_mesh_alloc_end, mark_mesh_alloc_start,
    mark_render_graph_begin, mark_render_graph_finish, mark_render_graph_submit_end,
    mark_render_graph_submit_start, mark_render_system_end, mark_render_system_start,
    mark_swapchain_acquire_end, mark_swapchain_acquire_start, record_render_done,
};
use swaps::{PendingSwapBatch, SwapInstallSlot};
use view_stream::{drive_world_streaming, rebase_world_origin};

/// 无头默认 SSE 参考视口高度（像素）；存在主窗口时实际使用 3D 渲染像素高度。
#[cfg(test)]
pub(crate) const SSE_REFERENCE_HEIGHT_PX: f32 = world::DEFAULT_SSE_VIEWPORT_HEIGHT_PX;

/// 单帧主线程流式子系统耗时与打包/安装队列只读快照（供 HUD 与诊断包读取）。
#[derive(Debug, Clone, Copy, Default)]
pub struct SyncQueueSnapshot {
    pub pending_pack: usize,
    pub in_flight_pack: usize,
    pub pending_install: usize,
    pub superseded: usize,
    pub total_triangles: usize,
    pub stream_view_ms: f32,
    pub stream_poll_ms: f32,
    pub pack_install_ms: f32,
}

/// 单帧主线程 `drive_world_streaming` 分项耗时、事件计数与队列水位快照（零堆分配，供基准/诊断归因）。
#[derive(Debug, Clone, Copy, Default)]
pub struct SyncFrameProfile {
    pub stream_view_ms: f32,
    pub stream_poll_ms: f32,
    pub poll_streamer_ms: f32,
    pub poll_light_ms: f32,
    pub poll_swap_merge_ms: f32,
    pub poll_other_events_ms: f32,
    pub pack_install_ms: f32,
    pub pack_recv_dispatch_ms: f32,
    pub lru_sweep_ms: f32,
    pub install_ready_ms: f32,
    pub commit_swap_ms: f32,
    pub install_standalone_ms: f32,
    pub slot_deactivate_ms: f32,
    pub arena_free_ms: f32,
    pub arena_upload_ms: f32,
    pub gpu_lru_ops_ms: f32,
    pub events_drained: u32,
    pub swap_batches_received: u32,
    pub swap_batches_merged: u32,
    pub swap_overlap_scans: u32,
    pub logical_unloads_req: u32,
    pub logical_unloads_installed: u32,
    pub swap_batches_committed: u32,
    pub chunks_installed_fresh: u32,
    pub chunks_installed_restored: u32,
    pub gpu_lru_parked: u32,
    pub gpu_lru_evicted: u32,
    pub chunks_unloaded_immediate: u32,
    pub pending_swaps_len: u32,
    pub coord_to_swap_len: u32,
    pub gpu_lru_len: u32,
    pub superseded: u32,
    pub pending_pack_len: u32,
    pub in_flight_pack_len: u32,
    pub pending_install_len: u32,
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct SyncFrameProfileAccum {
    pub(super) poll_swap_merge_ns: u64,
    pub(super) poll_other_events_ns: u64,
    pub(super) commit_swap_ns: u64,
    pub(super) install_standalone_ns: u64,
    pub(super) slot_deactivate_ns: u64,
    pub(super) arena_free_ns: u64,
    pub(super) arena_upload_ns: u64,
    pub(super) gpu_lru_ops_ns: u64,
    pub(super) events_drained: u32,
    pub(super) swap_batches_received: u32,
    pub(super) swap_batches_merged: u32,
    pub(super) swap_overlap_scans: u32,
    pub(super) logical_unloads_req: u32,
    pub(super) logical_unloads_installed: u32,
    pub(super) swap_batches_committed: u32,
    pub(super) chunks_installed_fresh: u32,
    pub(super) chunks_installed_restored: u32,
    pub(super) gpu_lru_parked: u32,
    pub(super) gpu_lru_evicted: u32,
    pub(super) chunks_unloaded_immediate: u32,
}

/// 基准阶段边界对固定空间参考点的覆盖分类结果（绝不进入生产热路径）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpatialProbeStatus {
    TargetPrecisionReady,
    ValidParentFallback,
    ValidEmptyAir,
    MissingOrOverlapping,
}

/// 基准阶段边界的唯一空间需求与目标交付对账快照（绝不进入生产热路径）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, world::serde::Serialize)]
#[serde(crate = "world::serde")]
pub struct SpatialDemandSnapshot {
    pub desired_chunks: usize,
    pub streamer_delivered_target_chunks: usize,
    pub delivered_target_chunks: usize,
    pub undelivered_target_chunks: usize,
}

/// 可选的初始内存世界种子覆写（供 `--seed` / `--repro-pose` 直达复现使用）。
#[derive(Resource, Debug, Clone, Copy)]
pub struct InitialWorldSeed(pub u64);

#[derive(Resource)]
pub struct WorldSyncState {
    events: Vec<WorldEvent>,
    pending_pack: HashMap<LodCoord, Arc<SurfaceGeometry>>,
    in_flight_pack: HashMap<LodCoord, u64>,
    next_pack_ticket: u64,
    pending_install: HashMap<LodCoord, PendingInstallItem>,
    pending_restored_count: usize,
    next_swap_id: u64,
    pending_swaps: HashMap<u64, PendingSwapBatch>,
    coord_to_swap: HashMap<LodCoord, u64>,
    pending_swap_unloads: usize,
    gpu_lru: GpuMeshLru,
    installed: HashMap<LodCoord, InstalledChunk>,
    installed_by_level: [usize; LOD_LEVEL_COUNT],
    l0_skylight: HashMap<ChunkCoord, bool>,
    last_light_vol_params: Option<LightVolumeUniformParams>,
    candidates: Vec<(i128, LodCoord)>,
    pub last_focus: Option<ChunkCoord>,
    pub last_lod_max: Option<u8>,
    pub last_lod_quality: Option<LodQuality>,
    last_view: Option<LodViewParams>,
    last_view_sync_at: Option<Instant>,
    last_stats: WorldStats,
    last_storage_stats: Option<StorageStats>,
    save_error: Option<String>,
    storage_fatal_reason: Option<String>,
    streamer_idle: bool,
    pub total_input_vertices: usize,
    pub total_output_vertices: usize,
    pub total_triangles: usize,
    resident_gpu_bytes: usize,
    pub chunks_installed_total: u64,
    pub chunks_unloaded_total: u64,
    pub gpu_lru_restores_total: u64,
    pub burst_load_budget: bool,
    last_stream_view_ms: f32,
    last_stream_poll_ms: f32,
    last_pack_install_ms: f32,
    detailed_profiling: bool,
    frame_profile_accum: SyncFrameProfileAccum,
    last_frame_profile: SyncFrameProfile,
    active_seed: u64,
    active_world_name: Option<String>,
    world_epoch: u64,
}

pub struct StreamerHost {
    pub streamer: Option<WorldStreamer>,
    pack_tx: Sender<PackDone>,
    pack_rx: Receiver<PackDone>,
}

fn build_world_streamer(
    lod_max: u8,
    storage: Option<Arc<WorldStorage>>,
    seed_override: Option<u64>,
    content: &ContentRegistry,
) -> WorldStreamer {
    let seed = storage.as_ref().map_or_else(
        || seed_override.unwrap_or_else(|| TerrainConfig::default().seed),
        |s| s.meta().seed,
    );
    let generator = terrain_generator_from_registry(
        TerrainConfig {
            seed,
            ..TerrainConfig::default()
        },
        content,
    )
    .expect("内容包必须包含基础地形自然材质");
    let config = StreamerConfig {
        max_lod: lod_max.min(MAX_LOD_LEVEL),
        ..StreamerConfig::default()
    };
    match storage {
        Some(storage) => WorldStreamer::with_storage(generator, config, storage),
        None => WorldStreamer::new(generator, config),
    }
    .with_content(Arc::new(content.clone()))
}

impl StreamerHost {
    #[cfg(any(test, feature = "test-support"))]
    pub fn from_streamer(streamer: WorldStreamer) -> Self {
        let (pack_tx, pack_rx) = mpsc::channel();
        Self {
            streamer: Some(streamer),
            pack_tx,
            pack_rx,
        }
    }

    pub fn empty() -> Self {
        let (pack_tx, pack_rx) = mpsc::channel();
        Self {
            streamer: None,
            pack_tx,
            pack_rx,
        }
    }

    pub fn install_new(
        &mut self,
        lod_max: u8,
        storage: Option<Arc<WorldStorage>>,
        content: &ContentRegistry,
    ) {
        self.install_new_with_seed(lod_max, storage, None, content);
    }

    pub fn install_new_with_seed(
        &mut self,
        lod_max: u8,
        storage: Option<Arc<WorldStorage>>,
        seed_override: Option<u64>,
        content: &ContentRegistry,
    ) {
        let (pack_tx, pack_rx) = mpsc::channel();
        let old_rx = std::mem::replace(&mut self.pack_rx, pack_rx);
        self.pack_tx = pack_tx;
        while old_rx.try_recv().is_ok() {}
        self.streamer = Some(build_world_streamer(
            lod_max,
            storage,
            seed_override,
            content,
        ));
    }

    pub fn take_and_reset_channel(&mut self) -> Option<WorldStreamer> {
        let (pack_tx, pack_rx) = mpsc::channel();
        let old_rx = std::mem::replace(&mut self.pack_rx, pack_rx);
        self.pack_tx = pack_tx;
        while old_rx.try_recv().is_ok() {}
        self.streamer.take()
    }

    fn new(
        lod_max: u8,
        storage: Option<Arc<WorldStorage>>,
        seed_override: Option<u64>,
        content: &ContentRegistry,
    ) -> Self {
        let (pack_tx, pack_rx) = mpsc::channel();
        Self {
            streamer: Some(build_world_streamer(
                lod_max,
                storage,
                seed_override,
                content,
            )),
            pack_tx,
            pack_rx,
        }
    }
}

impl WorldSyncState {
    pub fn new(burst_load_budget: bool) -> Self {
        Self {
            events: Vec::with_capacity(512),
            pending_pack: HashMap::new(),
            in_flight_pack: HashMap::new(),
            next_pack_ticket: 0,
            pending_install: HashMap::new(),
            pending_restored_count: 0,
            next_swap_id: 0,
            pending_swaps: HashMap::new(),
            coord_to_swap: HashMap::new(),
            pending_swap_unloads: 0,
            gpu_lru: GpuMeshLru::default(),
            installed: HashMap::new(),
            installed_by_level: [0; LOD_LEVEL_COUNT],
            l0_skylight: HashMap::new(),
            last_light_vol_params: None,
            candidates: Vec::with_capacity(512),
            last_focus: None,
            last_lod_max: None,
            last_lod_quality: None,
            last_view: None,
            last_view_sync_at: None,
            last_stats: WorldStats::default(),
            last_storage_stats: None,
            save_error: None,
            storage_fatal_reason: None,
            streamer_idle: false,
            total_input_vertices: 0,
            total_output_vertices: 0,
            total_triangles: 0,
            resident_gpu_bytes: 0,
            chunks_installed_total: 0,
            chunks_unloaded_total: 0,
            gpu_lru_restores_total: 0,
            burst_load_budget,
            last_stream_view_ms: 0.0,
            last_stream_poll_ms: 0.0,
            last_pack_install_ms: 0.0,
            detailed_profiling: false,
            frame_profile_accum: SyncFrameProfileAccum::default(),
            last_frame_profile: SyncFrameProfile::default(),
            active_seed: TerrainConfig::default().seed,
            active_world_name: None,
            world_epoch: 0,
        }
    }

    pub fn queue_snapshot(&self) -> SyncQueueSnapshot {
        SyncQueueSnapshot {
            pending_pack: self.pending_pack.len(),
            in_flight_pack: self.in_flight_pack.len(),
            pending_install: self.pending_install.len(),
            superseded: self.pending_swap_unloads,
            total_triangles: self.total_triangles,
            stream_view_ms: self.last_stream_view_ms,
            stream_poll_ms: self.last_stream_poll_ms,
            pack_install_ms: self.last_pack_install_ms,
        }
    }

    #[inline]
    #[must_use]
    pub const fn last_frame_profile(&self) -> SyncFrameProfile {
        self.last_frame_profile
    }

    /// 启用或停用流式同步的逐项读钟与扫描计数剖析（仅基准/剖析模式开启，默认生产路径保持关闭）。
    #[inline]
    pub fn set_detailed_profiling(&mut self, active: bool) {
        self.detailed_profiling = active;
        if !active {
            self.frame_profile_accum = SyncFrameProfileAccum::default();
            self.last_frame_profile = SyncFrameProfile::default();
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    #[inline]
    #[must_use]
    pub const fn detailed_profiling(&self) -> bool {
        self.detailed_profiling
    }

    pub fn active_seed(&self) -> u64 {
        self.active_seed
    }

    pub fn active_world_name(&self) -> Option<&str> {
        self.active_world_name.as_deref()
    }

    #[inline]
    #[must_use]
    pub const fn world_epoch(&self) -> u64 {
        self.world_epoch
    }

    pub fn set_active_world(&mut self, world_name: Option<String>, seed: u64) {
        self.active_world_name = world_name;
        self.active_seed = seed;
        self.save_error = None;
        self.storage_fatal_reason = None;
        self.world_epoch = self.world_epoch.wrapping_add(1);
    }

    pub fn stats(&self) -> WorldStats {
        self.last_stats
    }

    pub fn storage_stats(&self) -> Option<StorageStats> {
        self.last_storage_stats
    }

    /// 查询当前活动世界存储是否已进入不可恢复的只读损坏态（`fatal_error`）。
    #[must_use]
    pub fn is_storage_fatal(&self) -> bool {
        self.storage_fatal_reason.is_some()
    }

    /// 查询最近一次自动保存或手动保存是否失败（可恢复瞬态错误或致命错误）。
    #[must_use]
    pub fn last_save_error(&self) -> Option<&str> {
        self.save_error.as_deref()
    }

    /// 从权威流式器同步存储只读态与最近保存错误；进入 `fatal_error` 时返回 `true`。
    pub fn sync_storage_status(&mut self, streamer: &WorldStreamer) -> bool {
        self.save_error = streamer.last_save_error();
        if streamer.is_storage_fatal() {
            if self.storage_fatal_reason.is_none() {
                self.storage_fatal_reason = streamer.storage_fatal_reason();
            }
            return true;
        }
        if self.storage_fatal_reason.is_some() {
            self.storage_fatal_reason = None;
        }
        false
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn set_test_save_status(
        &mut self,
        save_error: Option<String>,
        fatal_reason: Option<String>,
    ) {
        self.save_error = save_error;
        self.storage_fatal_reason = fatal_reason;
    }

    pub fn visible_mesh_count(&self) -> usize {
        self.installed.len()
    }

    pub fn lod_mesh_counts(&self) -> [usize; LOD_LEVEL_COUNT] {
        self.installed_by_level
    }

    /// 当前因等待权威换挡批次打包就绪而暂留屏幕的旧网格数量（O(1)）。
    pub fn superseded_count(&self) -> usize {
        self.pending_swap_unloads
    }

    /// 返回权威流式器真实的 CPU 网格缓存（`MeshLruCache`）驻留字节数。
    pub fn cpu_mesh_cache_bytes(&self) -> usize {
        self.last_stats.mesh_cache_bytes
    }

    /// O(1) 返回全部常驻 GPU Arena 区块数（含在屏 `installed`、`gpu_lru` 隐藏泊位与待恢复 `pending_install::Restored`）。
    #[inline]
    #[must_use]
    pub fn resident_chunk_count(&self) -> usize {
        self.installed.len() + self.gpu_lru.entries.len() + self.pending_restored_count
    }

    /// O(1) 返回全部常驻 GPU 地形区块的几何字节数（随 Arena 分配 / 热替换 / 释放严格守恒）。
    #[inline]
    #[must_use]
    pub fn resident_gpu_bytes(&self) -> usize {
        self.resident_gpu_bytes
    }

    /// 将当前全部可见地形区块的槽位与相对浮动原点的世界 AABB 写入渲染提取缓冲（零每块 ECS 实体）。
    pub(crate) fn write_extracted_draws(
        &self,
        anchor: ChunkCoord,
        out: &mut Vec<TerrainChunkInfo>,
    ) {
        out.clear();
        out.reserve(self.installed.len());
        for chunk in self.installed.values() {
            if chunk.alloc.index_count == 0 {
                continue;
            }
            let (world_min, world_max) = chunk.slot_gpu.world_aabb(anchor);
            out.push(TerrainChunkInfo {
                slot_id: chunk.slot_id,
                vertex_pool: chunk.alloc.vertex.pool_id,
                index_pool: chunk.alloc.index.pool_id,
                first_index: chunk.alloc.first_index(),
                index_count: chunk.alloc.index_count,
                index_is_u32: chunk.alloc.index_is_u32,
                casts_shadow: chunk.casts_shadow,
                world_min,
                world_max,
            });
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn gpu_lru_len(&self) -> usize {
        self.gpu_lru.entries.len()
    }

    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn test_installed_draw_signatures(&self) -> Vec<(u32, u32, u32)> {
        let mut sigs: Vec<_> = self
            .installed
            .values()
            .map(|c| (c.slot_id, c.alloc.first_index(), c.alloc.index_count))
            .collect();
        sigs.sort_unstable();
        sigs
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn seed_test_installed_bytes(&mut self, coord: LodCoord, gpu_bytes: usize) {
        if let Some(prev) = self.installed.remove(&coord) {
            self.subtract_installed_stats(coord, &prev);
            self.resident_gpu_bytes -= prev.gpu_bytes;
        }
        let l0_coord = ChunkCoord::new(
            coord.coord.x << coord.level,
            coord.coord.y << coord.level,
            coord.coord.z << coord.level,
        );
        self.installed.insert(
            coord,
            InstalledChunk {
                slot_id: 0,
                alloc: GeometryAllocation {
                    vertex: PoolSlice {
                        pool_id: 0,
                        offset: 0,
                        size: gpu_bytes as u64,
                    },
                    index: PoolSlice {
                        pool_id: 0,
                        offset: 0,
                        size: 0,
                    },
                    vertex_count: 0,
                    index_count: 0,
                    index_is_u32: false,
                },
                slot_gpu: TerrainSlotGpu::new_active(
                    l0_coord,
                    Vec3::ZERO,
                    Vec3::splat(16.0),
                    coord.level,
                    0,
                    0,
                    0,
                    0,
                    0,
                    false,
                    true,
                ),
                enclosed_underground: false,
                source_geom: Weak::new(),
                input_vertices: 0,
                output_vertices: 0,
                triangles: 0,
                gpu_bytes,
                casts_shadow: true,
            },
        );
        self.resident_gpu_bytes += gpu_bytes;
        self.installed_by_level[coord.level as usize] += 1;
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn test_sync_from_streamer(&mut self, streamer: &WorldStreamer) {
        self.last_stats = streamer.stats();
        self.streamer_idle = streamer.is_idle();
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn test_apply_mesh_event(&mut self, ev: WorldEvent, defer_install: bool) {
        let make_dummy = |coord: LodCoord, geometry: &Arc<SurfaceGeometry>| InstalledChunk {
            slot_id: 0,
            alloc: GeometryAllocation {
                vertex: PoolSlice {
                    pool_id: 0,
                    offset: 0,
                    size: 4096,
                },
                index: PoolSlice {
                    pool_id: 0,
                    offset: 0,
                    size: 0,
                },
                vertex_count: geometry.vertices.len() as u32,
                index_count: geometry.indices.len() as u32,
                index_is_u32: false,
            },
            slot_gpu: TerrainSlotGpu::new_active(
                ChunkCoord::new(
                    coord.coord.x << coord.level,
                    coord.coord.y << coord.level,
                    coord.coord.z << coord.level,
                ),
                Vec3::ZERO,
                Vec3::splat(16.0),
                coord.level,
                0,
                0,
                0,
                0,
                geometry.indices.len() as u32,
                false,
                true,
            ),
            enclosed_underground: geometry.enclosed_underground,
            source_geom: Arc::downgrade(geometry),
            input_vertices: geometry.vertices.len(),
            output_vertices: geometry.vertices.len(),
            triangles: geometry.indices.len() / 3,
            gpu_bytes: 4096,
            casts_shadow: true,
        };
        match ev {
            WorldEvent::MeshReady { coord, geometry } => {
                if self.has_overlapping_pending_swap(coord) {
                    self.test_apply_mesh_event(
                        WorldEvent::MeshSwap(MeshSwapBatch {
                            install: vec![(coord, geometry)],
                            unload: Vec::new(),
                        }),
                        defer_install,
                    );
                    return;
                }
                self.cancel_pending_pack(coord, None);
                if geometry.is_empty() {
                    if let Some(prev) = self.installed.remove(&coord) {
                        self.subtract_installed_stats(coord, &prev);
                        self.resident_gpu_bytes -= prev.gpu_bytes;
                    }
                } else if defer_install {
                    let dummy = make_dummy(coord, &geometry);
                    self.resident_gpu_bytes += dummy.gpu_bytes;
                    self.insert_pending_install(coord, PendingInstallItem::Restored(dummy), None);
                } else {
                    self.seed_test_installed_bytes(coord, 4096);
                    self.chunks_installed_total += 1;
                }
            }
            WorldEvent::MeshUnloaded(coord) => {
                if self.has_overlapping_pending_swap(coord) {
                    self.test_apply_mesh_event(
                        WorldEvent::MeshSwap(MeshSwapBatch {
                            install: Vec::new(),
                            unload: vec![coord],
                        }),
                        defer_install,
                    );
                    return;
                }
                self.cancel_pending_pack(coord, None);
                self.chunks_unloaded_total += 1;
                if let Some(prev) = self.installed.remove(&coord) {
                    self.subtract_installed_stats(coord, &prev);
                    self.resident_gpu_bytes -= prev.gpu_bytes;
                }
            }
            WorldEvent::MeshSwap(batch) => {
                if !defer_install {
                    for (coord, geometry) in batch.install {
                        self.cancel_pending_pack(coord, None);
                        if geometry.is_empty() {
                            if let Some(prev) = self.installed.remove(&coord) {
                                self.subtract_installed_stats(coord, &prev);
                                self.resident_gpu_bytes -= prev.gpu_bytes;
                            }
                        } else {
                            self.seed_test_installed_bytes(coord, 4096);
                            self.chunks_installed_total += 1;
                        }
                    }
                    for coord in batch.unload {
                        self.cancel_pending_pack(coord, None);
                        self.chunks_unloaded_total += 1;
                        if let Some(prev) = self.installed.remove(&coord) {
                            self.subtract_installed_stats(coord, &prev);
                            self.resident_gpu_bytes -= prev.gpu_bytes;
                        }
                    }
                    return;
                }
                let mut merged = self.take_overlapping_swaps(&batch.install, &batch.unload);
                for (coord, geometry) in batch.install {
                    merged.unloads.remove(&coord);
                    if let Some(SwapInstallSlot::Packing) = merged.installs.remove(&coord) {
                        merged.remaining_packs -= 1;
                    }
                    self.cancel_pending_pack(coord, None);
                    if geometry.is_empty() {
                        merged.installs.insert(coord, SwapInstallSlot::Empty);
                    } else {
                        let dummy = make_dummy(coord, &geometry);
                        self.resident_gpu_bytes += dummy.gpu_bytes;
                        self.insert_pending_install(
                            coord,
                            PendingInstallItem::Restored(dummy),
                            None,
                        );
                        merged.installs.insert(coord, SwapInstallSlot::Ready);
                    }
                }
                for coord in batch.unload {
                    self.chunks_unloaded_total += 1;
                    if let Some(prev_slot) = merged.installs.remove(&coord)
                        && matches!(prev_slot, SwapInstallSlot::Packing)
                    {
                        merged.remaining_packs -= 1;
                    }
                    self.cancel_pending_pack(coord, None);
                    if self.installed.contains_key(&coord) {
                        merged.unloads.insert(coord);
                    }
                }
                if merged.installs.is_empty() {
                    for u in merged.unloads {
                        if let Some(prev) = self.installed.remove(&u) {
                            self.subtract_installed_stats(u, &prev);
                            self.resident_gpu_bytes -= prev.gpu_bytes;
                        }
                    }
                } else {
                    self.store_swap_batch(merged);
                }
            }
            WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    fn install_test_pending_restored(&mut self, coord: LodCoord, chunk: InstalledChunk) {
        if let Some(prev) = self.installed.remove(&coord) {
            self.subtract_installed_stats(coord, &prev);
            self.resident_gpu_bytes -= prev.gpu_bytes;
        }
        self.add_installed_chunk_stats(coord.level, &chunk);
        self.installed.insert(coord, chunk);
        self.chunks_installed_total += 1;
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn test_drain_pending_installs(&mut self, max_count: usize) -> usize {
        let mut drained = 0_usize;
        let mut ready_swaps: Vec<u64> = self
            .pending_swaps
            .iter()
            .filter_map(|(&id, batch)| (batch.remaining_packs == 0).then_some(id))
            .collect();
        ready_swaps.sort_unstable();
        for swap_id in ready_swaps {
            if drained >= max_count && max_count > 0 {
                break;
            }
            let Some(batch) = self.take_swap_batch(swap_id) else {
                continue;
            };
            for (coord, slot) in batch.installs {
                match slot {
                    SwapInstallSlot::Ready => {
                        if let Some(PendingInstallItem::Restored(chunk)) =
                            self.remove_pending_install(coord)
                        {
                            self.install_test_pending_restored(coord, chunk);
                            drained += 1;
                        }
                    }
                    SwapInstallSlot::Empty => {
                        if let Some(prev) = self.installed.remove(&coord) {
                            self.subtract_installed_stats(coord, &prev);
                            self.resident_gpu_bytes -= prev.gpu_bytes;
                        }
                    }
                    SwapInstallSlot::Packing => {}
                }
            }
            for u in batch.unloads {
                if let Some(old) = self.installed.remove(&u) {
                    self.subtract_installed_stats(u, &old);
                    self.resident_gpu_bytes -= old.gpu_bytes;
                }
            }
        }
        let mut keys: Vec<LodCoord> = self
            .pending_install
            .keys()
            .copied()
            .filter(|c| !self.coord_to_swap.contains_key(c))
            .collect();
        keys.sort_unstable();
        for coord in keys {
            if drained >= max_count {
                break;
            }
            if let Some(PendingInstallItem::Restored(chunk)) = self.remove_pending_install(coord) {
                self.install_test_pending_restored(coord, chunk);
                drained += 1;
            }
        }
        drained
    }

    /// 只读汇总当前唯一空间需求数与客户端已完成目标交付的块数（仅基准阶段边界调用）。
    #[must_use]
    pub fn spatial_demand_snapshot(
        &self,
        streamer: Option<&WorldStreamer>,
    ) -> SpatialDemandSnapshot {
        let Some(streamer) = streamer else {
            let queued_empty_swaps = self
                .pending_swaps
                .values()
                .flat_map(|b| b.installs.values())
                .filter(|slot| matches!(slot, SwapInstallSlot::Empty))
                .count();
            let queued = self.pending_pack.len()
                + self.in_flight_pack.len()
                + self.pending_install.len()
                + queued_empty_swaps;
            let installed = self.installed.len();
            let desired = installed + queued;
            return SpatialDemandSnapshot {
                desired_chunks: desired,
                streamer_delivered_target_chunks: desired,
                delivered_target_chunks: installed,
                undelivered_target_chunks: queued,
            };
        };

        let (desired_chunks, streamer_delivered_target_chunks) = streamer.spatial_demand_counts();
        let client_queued_target = self
            .pending_pack
            .keys()
            .chain(self.in_flight_pack.keys())
            .chain(self.pending_install.keys())
            .chain(self.pending_swaps.values().flat_map(|b| {
                b.installs
                    .iter()
                    .filter_map(|(c, slot)| matches!(slot, SwapInstallSlot::Empty).then_some(c))
            }))
            .filter(|&&coord| streamer.is_target_delivered_desired(coord))
            .count();
        let delivered_target_chunks =
            streamer_delivered_target_chunks.saturating_sub(client_queued_target);
        let undelivered_target_chunks = desired_chunks.saturating_sub(delivered_target_chunks);
        SpatialDemandSnapshot {
            desired_chunks,
            streamer_delivered_target_chunks,
            delivered_target_chunks,
            undelivered_target_chunks,
        }
    }

    /// 只读抽查单个世界坐标参考点的流式交付覆盖状态（仅基准阶段边界调用，零堆分配）。
    #[must_use]
    pub fn probe_spatial_point(
        &self,
        world_pos_m: [f32; 3],
        streamer: Option<&WorldStreamer>,
    ) -> SpatialProbeStatus {
        let l0_coord = ChunkCoord::new(
            (world_pos_m[0] / CHUNK_SIZE_METERS).floor() as i64,
            (world_pos_m[1] / CHUNK_SIZE_METERS).floor() as i64,
            (world_pos_m[2] / CHUNK_SIZE_METERS).floor() as i64,
        );
        let l0 = LodCoord::l0(l0_coord);

        let mut visible_count = 0_usize;
        let mut visible_node = None;
        let mut cur = l0;
        loop {
            if self.installed.contains_key(&cur) {
                visible_count += 1;
                visible_node = Some(cur);
            }
            if cur.level >= MAX_LOD_LEVEL {
                break;
            }
            cur = cur.parent();
        }
        if visible_count > 1 {
            return SpatialProbeStatus::MissingOrOverlapping;
        }

        let is_client_queued = |node: LodCoord| -> bool {
            self.pending_pack.contains_key(&node)
                || self.in_flight_pack.contains_key(&node)
                || self.pending_install.contains_key(&node)
                || self
                    .coord_to_swap
                    .get(&node)
                    .and_then(|id| self.pending_swaps.get(id))
                    .is_some_and(|batch| batch.installs.contains_key(&node))
        };

        let Some(streamer) = streamer else {
            let mut any_queued = false;
            let mut q = l0;
            loop {
                if is_client_queued(q) {
                    any_queued = true;
                    break;
                }
                if q.level >= MAX_LOD_LEVEL {
                    break;
                }
                q = q.parent();
            }
            if any_queued {
                return if visible_count == 1 {
                    SpatialProbeStatus::ValidParentFallback
                } else {
                    SpatialProbeStatus::MissingOrOverlapping
                };
            }
            if let Some(vis) = visible_node {
                return if !self.is_pending_swap_unload(vis) {
                    SpatialProbeStatus::TargetPrecisionReady
                } else {
                    SpatialProbeStatus::ValidParentFallback
                };
            }
            // 无权威流式器时无法证明空白点为合法空气，一律保守归类为 MissingOrOverlapping。
            return SpatialProbeStatus::MissingOrOverlapping;
        };

        let (
            desired,
            target_streamer_ready,
            target_has_geometry,
            streamer_cover_count,
            is_point_air,
        ) = streamer.probe_point_coverage(world_pos_m);
        if streamer_cover_count > 1 {
            return SpatialProbeStatus::MissingOrOverlapping;
        }
        let Some(target) = desired else {
            return if is_point_air && visible_count == 0 {
                SpatialProbeStatus::ValidEmptyAir
            } else {
                SpatialProbeStatus::MissingOrOverlapping
            };
        };

        let target_queued = is_client_queued(target);
        if target_streamer_ready && !target_queued {
            if target_has_geometry {
                // 权威流式器确认该块含非空表面几何：客户端缺失可见网格绝不得盲标为 ValidEmptyAir。
                match visible_node {
                    Some(vis)
                        if vis == target
                            && self.installed.contains_key(&target)
                            && !self.is_pending_swap_unload(target) =>
                    {
                        SpatialProbeStatus::TargetPrecisionReady
                    }
                    Some(vis) if vis.level > target.level => {
                        SpatialProbeStatus::ValidParentFallback
                    }
                    None | Some(_) => SpatialProbeStatus::MissingOrOverlapping,
                }
            } else {
                // 权威流式器确证该块为空几何（0 三角形）：按真实体素区分合法空域与内部纯实体。
                match visible_node {
                    None => {
                        if is_point_air {
                            SpatialProbeStatus::ValidEmptyAir
                        } else {
                            SpatialProbeStatus::TargetPrecisionReady
                        }
                    }
                    Some(vis) if vis.level > target.level => {
                        SpatialProbeStatus::ValidParentFallback
                    }
                    Some(_) => SpatialProbeStatus::MissingOrOverlapping,
                }
            }
        } else {
            match visible_node {
                Some(vis) if vis.level > target.level => SpatialProbeStatus::ValidParentFallback,
                Some(vis) if vis == target && self.installed.contains_key(&target) => {
                    SpatialProbeStatus::ValidParentFallback
                }
                Some(vis) if vis.level < target.level => SpatialProbeStatus::ValidParentFallback,
                Some(_) => SpatialProbeStatus::MissingOrOverlapping,
                None => {
                    if !target_has_geometry && is_point_air && streamer_cover_count == 1 {
                        SpatialProbeStatus::ValidEmptyAir
                    } else {
                        SpatialProbeStatus::MissingOrOverlapping
                    }
                }
            }
        }
    }

    pub fn is_settled(&self) -> bool {
        self.streamer_idle
            && self.pending_pack.is_empty()
            && self.in_flight_pack.is_empty()
            && self.pending_install.is_empty()
            && self.pending_swaps.is_empty()
    }

    /// 切世界/退回标题页时彻底清空全部 Arena 槽位/物理池与同步状态（保留单调 `next_pack_ticket` 防旧任务串台）。
    pub fn clear_all(&mut self, arena: &SharedTerrainArena) {
        self.events.clear();
        self.pending_pack.clear();
        self.in_flight_pack.clear();
        self.pending_install.clear();
        self.pending_restored_count = 0;
        self.pending_swaps.clear();
        self.coord_to_swap.clear();
        self.pending_swap_unloads = 0;
        self.gpu_lru.clear();
        self.installed.clear();
        // 直接整体清空 Arena（避免对测试预置的占位条目逐个调用 free_chunk 触发断言）。
        arena.with_bridge(crate::arena::TerrainArenaBridge::clear_all);

        self.installed_by_level = [0; LOD_LEVEL_COUNT];
        self.l0_skylight.clear();
        self.last_light_vol_params = None;
        self.candidates.clear();
        self.last_focus = None;
        self.last_lod_max = None;
        self.last_lod_quality = None;
        self.last_view = None;
        self.last_view_sync_at = None;
        self.last_stats = WorldStats::default();
        self.last_storage_stats = None;
        self.save_error = None;
        self.storage_fatal_reason = None;
        self.streamer_idle = false;
        self.total_input_vertices = 0;
        self.total_output_vertices = 0;
        self.total_triangles = 0;
        self.resident_gpu_bytes = 0;
        self.chunks_installed_total = 0;
        self.chunks_unloaded_total = 0;
        self.gpu_lru_restores_total = 0;
        self.last_stream_view_ms = 0.0;
        self.last_stream_poll_ms = 0.0;
        self.last_pack_install_ms = 0.0;
        self.frame_profile_accum = SyncFrameProfileAccum::default();
        self.last_frame_profile = SyncFrameProfile::default();
        self.active_world_name = None;
        self.world_epoch = self.world_epoch.wrapping_add(1);
    }
}

pub struct WorldSyncPlugin {
    pub burst_load_budget: bool,
    pub lod_max: u8,
    pub load_initial_world: bool,
    pub storage: Option<Arc<WorldStorage>>,
    pub content: Arc<ContentRegistry>,
}

impl Plugin for WorldSyncPlugin {
    fn build(&self, app: &mut App) {
        let telemetry = Arc::new(RenderTelemetry::default());
        telemetry.clock_epoch.get_or_init(Instant::now);
        let shared_arena = SharedTerrainArena::default();
        let seed_override = app.world().get_resource::<InitialWorldSeed>().map(|s| s.0);
        let initial_seed = self.storage.as_ref().map_or_else(
            || seed_override.unwrap_or_else(|| TerrainConfig::default().seed),
            |s| s.meta().seed,
        );
        let host = if self.load_initial_world {
            StreamerHost::new(
                self.lod_max,
                self.storage.clone(),
                seed_override,
                &self.content,
            )
        } else {
            StreamerHost::empty()
        };
        let mut sync_state = WorldSyncState::new(self.burst_load_budget);
        sync_state.set_active_world(None, initial_seed);
        app.insert_resource(SharedRenderTelemetry(Arc::clone(&telemetry)))
            .insert_resource(shared_arena.clone())
            .insert_resource(sync_state)
            .insert_non_send(host)
            .add_systems(
                Update,
                (
                    rebase_world_origin.in_set(ClientStep::Rebase),
                    drive_world_streaming.in_set(ClientStep::Stream),
                ),
            );

        // 同步注册 RenderStartup 与 RenderPhase 资源。
        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .insert_resource(SharedRenderTelemetry(telemetry))
                .insert_resource(shared_arena)
                .init_resource::<TerrainGpuPools>()
                .init_resource::<ExtractedArenaDelta>()
                .init_resource::<TerrainIndirectState>()
                .init_resource::<TerrainViewDrawTable>()
                .init_resource::<ExtractedTerrainDraws>()
                .init_resource::<TerrainArenaBindGroups>()
                .init_resource::<TerrainPipelineCache>()
                .init_resource::<ExtractedTerrainMeshes>()
                .init_resource::<RenderCpuFrameTimer>()
                .add_systems(
                    bevy::render::RenderStartup,
                    (
                        init_terrain_arena_layouts,
                        init_terrain_culling,
                        init_terrain_material_layout_holder,
                    ),
                )
                .add_systems(First, mark_render_cpu_start)
                .add_systems(
                    ExtractSchedule,
                    (
                        extract_arena_delta,
                        extract_terrain_meshes,
                        extract_terrain_draws,
                    ),
                )
                .add_systems(
                    Render,
                    (
                        // 必须在 PrepareMeshes（严格早于 CreateViews/QueueMeshes）刷入本帧提取快照，避免新池首帧漏画或并发错拍。
                        prepare_terrain_arena_pools.in_set(RenderSystems::PrepareMeshes),
                        queue_terrain_arena_non_mesh.in_set(RenderSystems::QueueMeshes),
                        // 在 Render 阶段全部绘制命令实际发射后才统计并发布批次数（避免管线未就绪被 Skip 时误报正批次数）。
                        (
                            collect_render_metrics,
                            record_render_done,
                            record_render_cpu_end,
                        )
                            .chain()
                            .in_set(RenderSystems::PostCleanup),
                    ),
                );
        }
    }

    fn finish(&self, app: &mut App) {
        use crate::arena_render::{draw_late_prepass, finish_terrain_depth, retest_terrain};
        use bevy::core_pipeline::core_3d::Opaque3d;
        use bevy::core_pipeline::core_3d::{main_opaque_pass_3d, main_transparent_pass_3d};
        use bevy::core_pipeline::deferred::node::late_deferred_prepass;
        use bevy::core_pipeline::prepass::Opaque3dPrepass;
        use bevy::core_pipeline::schedule::{Core3d, Core3dSystems};
        use bevy::pbr::Shadow;
        use bevy::render::render_phase::{AddRenderCommand, DrawFunctions};
        use bevy::render::renderer::{RenderGraph, RenderGraphSystems};

        // 在 finish 阶段注册自定义 NonMesh 绘制命令，避免插件注册顺序差异或无 3D 相位的最小无头测试 panic。
        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            if render_app.get_schedule(RenderGraph).is_some() {
                render_app.add_systems(
                    RenderGraph,
                    dispatch_terrain_culling
                        .after(RenderGraphSystems::Begin)
                        .before(RenderGraphSystems::Render),
                );
            }
            if render_app.get_schedule(Core3d).is_some() {
                render_app.add_systems(
                    Core3d,
                    (
                        // 同属 Prepass，确保所有 after(Prepass) 的屏幕空间效果读到完整附件。
                        (retest_terrain, draw_late_prepass)
                            .chain()
                            .after(late_deferred_prepass)
                            .in_set(Core3dSystems::Prepass),
                        finish_terrain_depth
                            .after(main_opaque_pass_3d)
                            .before(main_transparent_pass_3d),
                    ),
                );
            }
            if render_app
                .world()
                .contains_resource::<DrawFunctions<Opaque3d>>()
            {
                render_app
                    .add_render_command::<Opaque3d, crate::arena_render::DrawTerrainArenaOpaque>();
            }
            if render_app
                .world()
                .contains_resource::<DrawFunctions<Opaque3dPrepass>>()
            {
                render_app
                    .add_render_command::<Opaque3dPrepass, crate::arena_render::DrawTerrainArenaPrepass>()
                    .add_render_command::<Opaque3dPrepass, crate::arena_render::DrawTerrainArenaLatePrepass>();
            }
            if render_app
                .world()
                .contains_resource::<DrawFunctions<Shadow>>()
            {
                render_app
                    .add_render_command::<Shadow, crate::arena_render::DrawTerrainArenaShadow>();
            }
        }
    }
}

/// 仅在基准/精细剖析启用时向 `RenderApp` 注册分段检查点探针，避免默认游戏路径承担额外调度与读钟开销。
pub fn register_detailed_render_profiling(render_app: &mut bevy::app::SubApp) {
    use bevy::render::renderer::{RenderGraph, RenderGraphSystems, render_system};
    use bevy::render::view::window::prepare_windows;

    render_app
        .init_resource::<RenderCpuFrameTimer>()
        .add_systems(
            Render,
            (
                mark_mesh_alloc_start
                    .in_set(RenderSystems::PrepareMeshes)
                    .before(prepare_terrain_arena_pools),
                mark_mesh_alloc_end
                    .in_set(RenderSystems::PrepareMeshes)
                    .after(prepare_terrain_arena_pools),
                mark_swapchain_acquire_start
                    .in_set(RenderSystems::PrepareViews)
                    .before(prepare_windows),
                mark_swapchain_acquire_end
                    .in_set(RenderSystems::PrepareViews)
                    .after(prepare_windows),
                mark_render_system_start
                    .in_set(RenderSystems::Render)
                    .before(render_system),
                mark_render_system_end
                    .in_set(RenderSystems::Render)
                    .after(render_system),
            ),
        )
        .add_systems(
            RenderGraph,
            (
                mark_render_graph_begin.in_set(RenderGraphSystems::Begin),
                mark_render_graph_submit_start
                    .after(RenderGraphSystems::Render)
                    .before(RenderGraphSystems::Submit),
                mark_render_graph_submit_end
                    .after(RenderGraphSystems::Submit)
                    .before(RenderGraphSystems::Finish),
                mark_render_graph_finish.in_set(RenderGraphSystems::Finish),
            ),
        );
}

#[cfg(test)]
mod tests;
