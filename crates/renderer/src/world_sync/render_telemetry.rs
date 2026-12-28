use std::any::TypeId;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use bevy::core_pipeline::core_3d::Opaque3d;
use bevy::ecs::system::SystemParam;
use bevy::pbr::Shadow;
use bevy::prelude::*;
use bevy::render::Extract;
use bevy::render::batching::gpu_preprocessing::{
    GpuPreprocessingMode, GpuPreprocessingSupport, IndirectParametersBuffers,
};
use bevy::render::render_phase::ViewBinnedRenderPhases;
use bevy::render::render_resource::WgpuFeatures;
use bevy::render::renderer::{RenderAdapterInfo, RenderDevice};

use crate::arena::{SharedTerrainArena, TerrainGpuPools};
use crate::arena_render::TerrainViewDrawTable;
use crate::material::TerrainMaterial;
use crate::telemetry::MainCpuFrameTimer;

use super::WorldSyncState;

pub const RENDER_CPU_RING_CAP: usize = 16;

/// 渲染线程单帧分段墙钟耗时与 `MeshAllocator` Slab 分配状态快照（零堆分配，按 `frame_seq` + `world_epoch` 回填）。
///
/// # 口径说明（非可加窗口）
/// - `render_cpu_ns` 覆盖 `RenderApp` 从 `First` 到 `RenderSystems::PostCleanup` 的完整墙钟区间；
/// - `mesh_alloc_ns`、`swapchain_acquire_ns`、`graph_encode_ns`、`graph_submit_ns`、`post_graph_tail_ns`
///   是关键检查点子区间，不含检查点之间其余 `RenderApp` 系统耗时，彼此之和不等于 `render_cpu_ns`；
/// - `graph_submit_ns` 仅覆盖 `RenderGraphSystems::Submit`（图提交段）；
/// - `post_graph_tail_ns` 覆盖 `RenderGraphSystems::Finish` 后至 `render_system` 结束的图后尾段
///   （含 Bevy 读回解析、二次 `queue.submit` 与交换链呈现等）。
/// - `gpu_geom_bytes` 仅在同帧执行 `collect_render_metrics` 盘点时为 `Some`，缺测为 `None`。
#[derive(Debug, Clone, Copy, Default)]
pub struct RenderCpuSample {
    pub frame_seq: u64,
    pub world_epoch: Option<u64>,
    pub render_cpu_ns: u64,
    pub extract_enter_ns: u64,
    pub render_start_ns: u64,
    pub render_end_ns: u64,
    pub mesh_alloc_ns: u64,
    pub swapchain_acquire_ns: u64,
    pub graph_encode_ns: u64,
    pub graph_submit_ns: u64,
    pub post_graph_tail_ns: u64,
    pub gpu_geom_bytes: Option<u64>,
    pub slab_count: u32,
    pub slabs_bytes: u64,
    pub displaced_keys: u32,
    pub extracted_mesh_adds: u32,
    pub extracted_mesh_removes: u32,
}

/// 预分配定容的渲染线程帧耗环形槽位，按 `frame_seq` 跨线程回填主世界 `TraceRow` 与基准样本。
/// 全程零堆分配，容量满时覆盖最旧条目。
pub(crate) struct RenderCpuRing {
    entries: [RenderCpuSample; RENDER_CPU_RING_CAP],
    head: usize,
    len: usize,
}

impl Default for RenderCpuRing {
    fn default() -> Self {
        Self {
            entries: [RenderCpuSample::default(); RENDER_CPU_RING_CAP],
            head: 0,
            len: 0,
        }
    }
}

impl RenderCpuRing {
    pub(crate) fn push(&mut self, sample: RenderCpuSample) {
        if self.len == RENDER_CPU_RING_CAP {
            self.entries[self.head] = sample;
            self.head = (self.head + 1) % RENDER_CPU_RING_CAP;
        } else {
            let tail = (self.head + self.len) % RENDER_CPU_RING_CAP;
            self.entries[tail] = sample;
            self.len += 1;
        }
    }

    pub(crate) fn drain_into(&mut self, out: &mut [RenderCpuSample; RENDER_CPU_RING_CAP]) -> usize {
        let count = self.len;
        for (i, slot) in out.iter_mut().enumerate().take(count) {
            *slot = self.entries[(self.head + i) % RENDER_CPU_RING_CAP];
        }
        self.head = 0;
        self.len = 0;
        count
    }
}

/// 渲染线程与主线程共享的真实 GPU 批次、几何缓冲字节、`RenderApp` 耗时与就绪统计。
/// 渲染线程单帧发布的批次与几何统计快照（由同一把互斥锁保护，防止跨字段撕裂读取）。
#[derive(Debug, Clone, Copy, Default)]
pub struct PublishedRenderMetrics {
    pub gpu_ready_meshes: usize,
    pub gpu_geom_bytes: usize,
    pub main_opaque_batches: usize,
    pub main_opaque_bins: usize,
    /// 地形首遍和复检预通道的实际 API 绘制调用数。
    pub terrain_prepass_batches: usize,
    pub shadow_batches: usize,
    pub shadow_views: usize,
    pub metrics_frame_seq: u64,
    pub metrics_world_epoch: u64,
}

#[derive(Default)]
pub struct RenderTelemetry {
    published_metrics: Mutex<PublishedRenderMetrics>,
    pub preprocessing_mode: AtomicU8,
    /// 设备特性位，保留 HUD / bench 的能力口径。DX12 地形即使支持也使用固定次数 MDI。
    pub multi_draw_indirect_count: AtomicBool,
    pub adapter_info: OnceLock<(String, String)>,
    pub clock_epoch: OnceLock<Instant>,
    pub(crate) render_cpu_ring: Mutex<RenderCpuRing>,
    pub timestamp_query_supported: AtomicBool,
    pub inventory_hud_visible: AtomicBool,
    pub inventory_bench_active: AtomicBool,
    pub inventory_diag_active: AtomicBool,
    /// 仅在基准/精细剖析启用时置 `true`；默认游戏路径保持 `false` 以避免额外读钟与跨线程时间片开销。
    pub detailed_profiling_active: AtomicBool,
    pub gpu_geom_bytes_fresh: AtomicBool,
    pub mesh_inventory_passes: AtomicUsize,
    /// 最近一次提交给渲染提取的全局编辑序号（与具体区块网格版本解耦）。
    pub submitted_edit_seq: AtomicU64,
    /// 渲染线程 `RenderSystems::PostCleanup` 最近回签的全局编辑序号（非目标网格上传或像素上屏证明）。
    pub render_ack_edit_seq: AtomicU64,
    /// 对应 `render_ack_edit_seq` 在 `PostCleanup` 阶段记录的时钟纳秒戳。
    pub render_ack_edit_ns: AtomicU64,
}

impl RenderTelemetry {
    #[inline]
    pub fn published_metrics_snapshot(&self) -> PublishedRenderMetrics {
        self.published_metrics
            .lock()
            .map_or_else(|e| *e.into_inner(), |g| *g)
    }

    #[inline]
    pub fn update_published_metrics(&self, f: impl FnOnce(&mut PublishedRenderMetrics)) {
        match self.published_metrics.lock() {
            Ok(mut guard) => f(&mut guard),
            Err(poisoned) => f(&mut poisoned.into_inner()),
        }
    }

    #[inline]
    pub fn reset_gpu_mesh_counters(&self) {
        self.update_published_metrics(|m| {
            m.gpu_ready_meshes = 0;
            m.gpu_geom_bytes = 0;
        });
    }

    pub fn elapsed_ns(&self) -> u64 {
        self.clock_epoch
            .get()
            .map_or(0, |t| t.elapsed().as_nanos() as u64)
    }

    #[inline]
    pub fn needs_mesh_inventory(&self) -> bool {
        self.inventory_hud_visible.load(Ordering::Relaxed)
            || self.inventory_bench_active.load(Ordering::Relaxed)
            || self.inventory_diag_active.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn set_hud_inventory_active(&self, active: bool) {
        let prev = self.inventory_hud_visible.swap(active, Ordering::Relaxed);
        if prev && !active && !self.needs_mesh_inventory() {
            self.gpu_geom_bytes_fresh.store(false, Ordering::Release);
        }
    }

    #[inline]
    pub fn set_bench_inventory_active(&self, active: bool) {
        let prev = self.inventory_bench_active.swap(active, Ordering::Relaxed);
        if prev && !active && !self.needs_mesh_inventory() {
            self.gpu_geom_bytes_fresh.store(false, Ordering::Release);
        }
    }

    #[inline]
    pub fn set_diag_inventory_active(&self, active: bool) {
        let prev = self.inventory_diag_active.swap(active, Ordering::Relaxed);
        if prev && !active && !self.needs_mesh_inventory() {
            self.gpu_geom_bytes_fresh.store(false, Ordering::Release);
        }
    }

    #[inline]
    pub fn set_detailed_profiling_active(&self, active: bool) {
        self.detailed_profiling_active
            .store(active, Ordering::Release);
    }

    #[inline]
    #[must_use]
    pub fn detailed_profiling_active(&self) -> bool {
        self.detailed_profiling_active.load(Ordering::Acquire)
    }

    #[inline]
    #[must_use]
    pub fn gpu_geom_bytes_is_fresh(&self) -> bool {
        self.gpu_geom_bytes_fresh.load(Ordering::Acquire)
    }

    /// 统一读取当前地形 GPU 几何字节数：仅当渲染线程已完成有效盘点时使用 `gpu_geom_bytes`，
    /// 否则回退至 O(1) 的 `WorldSyncState::resident_gpu_bytes()`（含 `installed + gpu_lru`）。
    #[inline]
    #[must_use]
    pub fn effective_gpu_geom_bytes(&self, sync: &WorldSyncState) -> usize {
        if self.gpu_geom_bytes_is_fresh() {
            self.published_metrics_snapshot().gpu_geom_bytes
        } else {
            sync.resident_gpu_bytes()
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    #[inline]
    pub fn mesh_inventory_passes(&self) -> usize {
        self.mesh_inventory_passes.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn push_render_timing_sample(&self, sample: RenderCpuSample) {
        if sample.frame_seq == 0 {
            return;
        }
        if let Ok(mut ring) = self.render_cpu_ring.lock() {
            ring.push(sample);
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    #[inline]
    pub fn push_render_cpu_sample(&self, frame_seq: u64, render_cpu_ns: u64) {
        self.push_render_timing_sample(RenderCpuSample {
            frame_seq,
            render_cpu_ns,
            ..RenderCpuSample::default()
        });
    }

    #[inline]
    pub fn drain_render_timing_samples(
        &self,
        out: &mut [RenderCpuSample; RENDER_CPU_RING_CAP],
    ) -> usize {
        self.render_cpu_ring
            .lock()
            .map_or(0, |mut ring| ring.drain_into(out))
    }

    #[cfg(any(test, feature = "test-support"))]
    #[inline]
    pub fn drain_render_cpu_samples(&self, out: &mut [(u64, u64); RENDER_CPU_RING_CAP]) -> usize {
        let mut samples = [RenderCpuSample::default(); RENDER_CPU_RING_CAP];
        let count = self.drain_render_timing_samples(&mut samples);
        for i in 0..count {
            out[i] = (samples[i].frame_seq, samples[i].render_cpu_ns);
        }
        count
    }

    pub fn snapshot(&self) -> RenderSnapshot {
        let m = self.published_metrics_snapshot();
        RenderSnapshot {
            gpu_ready_meshes: m.gpu_ready_meshes,
            gpu_geom_bytes: m.gpu_geom_bytes,
            main_opaque_batches: m.main_opaque_batches,
            main_opaque_bins: m.main_opaque_bins,
            shadow_batches: m.shadow_batches,
            shadow_views: m.shadow_views,
            preprocessing_mode: self.preprocessing_mode.load(Ordering::Relaxed),
            multi_draw_indirect_count: self.multi_draw_indirect_count.load(Ordering::Relaxed),
            timestamp_query_supported: self.timestamp_query_supported.load(Ordering::Relaxed),
            adapter: self.adapter_info.get().cloned(),
            metrics_frame_seq: m.metrics_frame_seq,
            metrics_world_epoch: m.metrics_world_epoch,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RenderSnapshot {
    pub gpu_ready_meshes: usize,
    pub gpu_geom_bytes: usize,
    pub main_opaque_batches: usize,
    pub main_opaque_bins: usize,
    pub shadow_batches: usize,
    pub shadow_views: usize,
    pub preprocessing_mode: u8,
    pub multi_draw_indirect_count: bool,
    pub timestamp_query_supported: bool,
    pub adapter: Option<(String, String)>,
    pub metrics_frame_seq: u64,
    pub metrics_world_epoch: u64,
}

#[derive(Resource, Clone)]
pub struct SharedRenderTelemetry(pub Arc<RenderTelemetry>);

#[derive(Resource, Default)]
pub struct ExtractedTerrainMeshes {
    pub(super) draw_bytes: usize,
    pub(super) draw_count: usize,
    pub(super) collect_inventory: bool,
    edit_seq: u64,
    pub frame_seq: u64,
    pub world_epoch: u64,
    pub extract_enter_ns: u64,
}

#[derive(Resource, Default)]
pub struct RenderCpuFrameTimer {
    frame_start: Option<Instant>,
    render_start_ns: u64,
    mesh_alloc_start: Option<Instant>,
    mesh_alloc_ns: u64,
    swapchain_acquire_start: Option<Instant>,
    swapchain_acquire_ns: u64,
    render_system_start: Option<Instant>,
    graph_begin: Option<Instant>,
    graph_submit_start: Option<Instant>,
    graph_submit_end: Option<Instant>,
    graph_finish: Option<Instant>,
    render_system_end: Option<Instant>,
    gpu_geom_bytes: Option<u64>,
    slab_count: u32,
    slabs_bytes: u64,
    displaced_keys: u32,
    extracted_mesh_adds: u32,
    extracted_mesh_removes: u32,
}

pub fn mark_render_cpu_start(
    mut timer: ResMut<RenderCpuFrameTimer>,
    telemetry: Option<Res<SharedRenderTelemetry>>,
) {
    let render_start_ns = telemetry
        .as_deref()
        .filter(|t| t.0.detailed_profiling_active())
        .map_or(0, |t| t.0.elapsed_ns());
    *timer = RenderCpuFrameTimer {
        frame_start: Some(Instant::now()),
        render_start_ns,
        ..RenderCpuFrameTimer::default()
    };
}

pub(crate) fn mark_mesh_alloc_start(mut timer: ResMut<RenderCpuFrameTimer>) {
    timer.mesh_alloc_start = Some(Instant::now());
}

pub(crate) fn mark_mesh_alloc_end(
    mut timer: ResMut<RenderCpuFrameTimer>,
    arena: Option<Res<SharedTerrainArena>>,
    gpu_pools: Option<Res<TerrainGpuPools>>,
) {
    if let Some(start) = timer.mesh_alloc_start.take() {
        timer.mesh_alloc_ns = gpu_pools
            .as_deref()
            .map_or_else(|| start.elapsed().as_nanos() as u64, |p| p.last_upload_ns);
    }
    if let Some(pools) = gpu_pools.as_deref() {
        timer.slab_count = pools.uploaded_pool_count;
        timer.slabs_bytes = pools.uploaded_capacity_bytes;
        // 自定义按需物理大池永不触发整池搬迁拷贝，displaced_keys 恒为 0。
        timer.displaced_keys = 0;
        timer.extracted_mesh_adds = pools.uploaded_added_chunks;
        timer.extracted_mesh_removes = pools.uploaded_freed_chunks;
    } else if let Some(arena) = arena {
        let stats = arena.stats_snapshot();
        timer.slab_count = stats.total_pool_count();
        timer.slabs_bytes = stats.total_capacity_bytes();
        timer.displaced_keys = 0;
        timer.extracted_mesh_adds = 0;
        timer.extracted_mesh_removes = 0;
    }
}

pub(crate) fn mark_swapchain_acquire_start(mut timer: ResMut<RenderCpuFrameTimer>) {
    timer.swapchain_acquire_start = Some(Instant::now());
}

pub(crate) fn mark_swapchain_acquire_end(mut timer: ResMut<RenderCpuFrameTimer>) {
    if let Some(start) = timer.swapchain_acquire_start.take() {
        timer.swapchain_acquire_ns = start.elapsed().as_nanos() as u64;
    }
}

pub(crate) fn mark_render_system_start(mut timer: ResMut<RenderCpuFrameTimer>) {
    timer.render_system_start = Some(Instant::now());
}

pub(crate) fn mark_render_graph_begin(mut timer: ResMut<RenderCpuFrameTimer>) {
    timer.graph_begin = Some(Instant::now());
}

pub(crate) fn mark_render_graph_submit_start(mut timer: ResMut<RenderCpuFrameTimer>) {
    timer.graph_submit_start = Some(Instant::now());
}

pub(crate) fn mark_render_graph_submit_end(mut timer: ResMut<RenderCpuFrameTimer>) {
    timer.graph_submit_end = Some(Instant::now());
}

pub(crate) fn mark_render_graph_finish(mut timer: ResMut<RenderCpuFrameTimer>) {
    timer.graph_finish = Some(Instant::now());
}

pub(crate) fn mark_render_system_end(mut timer: ResMut<RenderCpuFrameTimer>) {
    timer.render_system_end = Some(Instant::now());
}

/// 量度 `RenderApp` 从 `First` 到 `RenderSystems::PostCleanup` 的调度墙钟耗时（启用精细剖析时附带分段检查点与实测几何字节），
/// 并按提取帧序号 `frame_seq` + `world_epoch` 写入定容环形槽位等待主世界精确回填。
pub fn record_render_cpu_end(
    mut timer: ResMut<RenderCpuFrameTimer>,
    extracted: Res<ExtractedTerrainMeshes>,
    telemetry: Res<SharedRenderTelemetry>,
) {
    if let Some(start) = timer.frame_start.take() {
        let render_cpu_ns = start.elapsed().as_nanos() as u64;
        let detailed = telemetry.0.detailed_profiling_active();
        let render_end_ns = if detailed {
            telemetry.0.elapsed_ns()
        } else {
            0
        };
        let graph_encode_ns = match (
            timer.graph_begin.or(timer.render_system_start),
            timer.graph_submit_start,
        ) {
            (Some(a), Some(b)) => b.saturating_duration_since(a).as_nanos() as u64,
            _ => 0,
        };
        let graph_submit_ns = match (timer.graph_submit_start, timer.graph_submit_end) {
            (Some(a), Some(b)) => b.saturating_duration_since(a).as_nanos() as u64,
            _ => 0,
        };
        let post_graph_tail_ns = match (
            timer.graph_finish.or(timer.graph_submit_end),
            timer.render_system_end,
        ) {
            (Some(a), Some(b)) => b.saturating_duration_since(a).as_nanos() as u64,
            _ => 0,
        };
        telemetry.0.push_render_timing_sample(RenderCpuSample {
            frame_seq: extracted.frame_seq,
            world_epoch: Some(extracted.world_epoch),
            render_cpu_ns,
            extract_enter_ns: extracted.extract_enter_ns,
            render_start_ns: timer.render_start_ns,
            render_end_ns,
            mesh_alloc_ns: timer.mesh_alloc_ns,
            swapchain_acquire_ns: timer.swapchain_acquire_ns,
            graph_encode_ns,
            graph_submit_ns,
            post_graph_tail_ns,
            gpu_geom_bytes: timer.gpu_geom_bytes,
            slab_count: timer.slab_count,
            slabs_bytes: timer.slabs_bytes,
            displaced_keys: timer.displaced_keys,
            extracted_mesh_adds: timer.extracted_mesh_adds,
            extracted_mesh_removes: timer.extracted_mesh_removes,
        });
    }
}

pub(super) fn extract_terrain_meshes(
    main_timer: Extract<Option<Res<MainCpuFrameTimer>>>,
    sync: Extract<Option<Res<WorldSyncState>>>,
    telemetry: Res<SharedRenderTelemetry>,
    mut extracted: ResMut<ExtractedTerrainMeshes>,
) {
    extracted.extract_enter_ns = if telemetry.0.detailed_profiling_active() {
        telemetry.0.elapsed_ns()
    } else {
        0
    };
    let collect_inventory = telemetry.0.needs_mesh_inventory();
    extracted.collect_inventory = collect_inventory;
    extracted.draw_count = 0;
    extracted.draw_bytes = 0;
    if collect_inventory {
        extracted.draw_count = sync
            .as_deref()
            .map_or(0, WorldSyncState::resident_chunk_count);
        extracted.draw_bytes = sync
            .as_deref()
            .map_or(0, WorldSyncState::resident_gpu_bytes);
    } else {
        telemetry
            .0
            .gpu_geom_bytes_fresh
            .store(false, Ordering::Release);
    }
    extracted.edit_seq = telemetry.0.submitted_edit_seq.load(Ordering::Acquire);
    extracted.frame_seq = main_timer
        .as_deref()
        .map_or(0, MainCpuFrameTimer::current_seq);
    extracted.world_epoch = sync.as_deref().map_or(0, WorldSyncState::world_epoch);
}

pub(super) fn record_render_done(
    telemetry: Res<SharedRenderTelemetry>,
    extracted: Res<ExtractedTerrainMeshes>,
) {
    let seq = extracted.edit_seq;
    // 仅在渲染调度完成 PostCleanup 时回签全局帧序号，不代表目标网格已完成 GPU 呈现或像素上屏。
    if seq > telemetry.0.render_ack_edit_seq.load(Ordering::Relaxed) {
        telemetry
            .0
            .render_ack_edit_ns
            .store(telemetry.0.elapsed_ns(), Ordering::Relaxed);
        telemetry
            .0
            .render_ack_edit_seq
            .store(seq, Ordering::Release);
    }
}

#[derive(SystemParam)]
pub(super) struct RenderPhaseMetrics<'w> {
    opaque_phases: Option<Res<'w, ViewBinnedRenderPhases<Opaque3d>>>,
    shadow_phases: Option<Res<'w, ViewBinnedRenderPhases<Shadow>>>,
    indirect_buffers: Option<Res<'w, IndirectParametersBuffers>>,
    preprocessing: Option<Res<'w, GpuPreprocessingSupport>>,
    adapter_info: Option<Res<'w, RenderAdapterInfo>>,
    render_device: Option<Res<'w, RenderDevice>>,
}

pub(super) fn collect_render_metrics(
    telemetry: Res<SharedRenderTelemetry>,
    extracted: Res<ExtractedTerrainMeshes>,
    gpu_pools: Option<Res<TerrainGpuPools>>,
    draw_table: Option<Res<TerrainViewDrawTable>>,
    mut timer: Option<ResMut<RenderCpuFrameTimer>>,
    phases: RenderPhaseMetrics,
) {
    if let Some(info) = phases.adapter_info {
        telemetry
            .0
            .adapter_info
            .get_or_init(|| (info.name.clone(), format!("{:?}", info.backend)));
    }
    if let Some(support) = phases.preprocessing {
        let code = match support.max_supported_mode {
            GpuPreprocessingMode::None => 0,
            GpuPreprocessingMode::PreprocessingOnly => 1,
            GpuPreprocessingMode::Culling => 2,
        };
        telemetry
            .0
            .preprocessing_mode
            .store(code, Ordering::Relaxed);
    }
    if let Some(device) = phases.render_device {
        let features = device.features();
        telemetry.0.multi_draw_indirect_count.store(
            features.contains(WgpuFeatures::MULTI_DRAW_INDIRECT_COUNT),
            Ordering::Relaxed,
        );
        telemetry.0.timestamp_query_supported.store(
            features.contains(WgpuFeatures::TIMESTAMP_QUERY),
            Ordering::Relaxed,
        );
    }

    let inventory_sample = if extracted.collect_inventory {
        // 仅上报已完成 queue.write_buffer 刷入 GPU 的活跃槽位与字节数，绝不提前把主世界待上传项计入就绪。
        let (ready, geom_bytes) = if let Some(pools) = gpu_pools.as_deref() {
            (
                pools.uploaded_active_slots as usize,
                pools.uploaded_geom_bytes as usize,
            )
        } else {
            (extracted.draw_count, extracted.draw_bytes)
        };
        telemetry
            .0
            .mesh_inventory_passes
            .fetch_add(1, Ordering::Relaxed);
        Some((ready, geom_bytes))
    } else {
        telemetry
            .0
            .gpu_geom_bytes_fresh
            .store(false, Ordering::Release);
        None
    };

    let terrain_type_id = TypeId::of::<TerrainMaterial>();
    let terrain_main_calls = draw_table
        .as_deref()
        .map_or(0, |t| t.executed_main_calls.load(Ordering::Relaxed));
    let terrain_main_bins = draw_table
        .as_deref()
        .map_or(0, |t| t.executed_main_bins.load(Ordering::Relaxed));
    let terrain_shadow_calls = draw_table
        .as_deref()
        .map_or(0, |t| t.executed_shadow_calls.load(Ordering::Relaxed));

    // 主视图每桶分别统计首遍与复检的预通道、主通道调用，主通道桶数只计一次。
    // 阴影视图每桶单遍。间接命令可见数可能为零，CPU 兜底逐块计数，Skip 不计，无需 GPU 回读。
    let terrain_prepass_batches = draw_table
        .as_deref()
        .map_or(0, |t| t.executed_prepass_calls.load(Ordering::Relaxed));
    let main_opaque_batches = if let Some(opaque_phases) = phases.opaque_phases {
        let mut batches = terrain_main_calls;
        for phase in opaque_phases.values() {
            batches += phase.multidrawable_meshes.len()
                + phase.batchable_meshes.len()
                + phase
                    .unbatchable_meshes
                    .values()
                    .map(|u| u.entities.len())
                    .sum::<usize>()
                + phase
                    .non_mesh_items
                    .iter()
                    .filter(|((_, bin), _)| bin.asset_id.type_id() != terrain_type_id)
                    .map(|(_, n)| n.entities.len())
                    .sum::<usize>();
        }
        Some(batches)
    } else {
        draw_table.as_deref().map(|_| terrain_main_calls)
    };

    let bevy_bins = phases.indirect_buffers.and_then(|indirect| {
        indirect
            .get(&TypeId::of::<Opaque3d>())
            .map(|opaque| opaque.indexed.batch_count())
    });
    let main_opaque_bins = match (bevy_bins, draw_table.as_deref()) {
        (Some(b), Some(_)) => Some(b + terrain_main_bins),
        (Some(b), None) => Some(b),
        (None, Some(_)) => Some(terrain_main_bins),
        (None, None) => None,
    };

    let shadow_sample = if let Some(shadow_phases) = phases.shadow_phases {
        let mut batches = terrain_shadow_calls;
        for phase in shadow_phases.values() {
            batches += phase.multidrawable_meshes.len()
                + phase.batchable_meshes.len()
                + phase
                    .unbatchable_meshes
                    .values()
                    .map(|u| u.entities.len())
                    .sum::<usize>()
                + phase
                    .non_mesh_items
                    .iter()
                    .filter(|((_, bin), _)| bin.asset_id.type_id() != terrain_type_id)
                    .map(|(_, n)| n.entities.len())
                    .sum::<usize>();
        }
        Some((shadow_phases.len(), batches))
    } else {
        None
    };

    if let Some(t) = timer.as_deref_mut() {
        t.gpu_geom_bytes = inventory_sample.map(|(_, geom_bytes)| geom_bytes as u64);
    }

    // 单锁整体发布同一提取帧的全部批次、网格与纪元/帧序号字段，消除跨线程撕裂快照。
    telemetry.0.update_published_metrics(|m| {
        if let Some((ready, geom_bytes)) = inventory_sample {
            m.gpu_ready_meshes = ready;
            m.gpu_geom_bytes = geom_bytes;
        }
        if let Some(batches) = main_opaque_batches {
            m.main_opaque_batches = batches;
        }
        m.terrain_prepass_batches = terrain_prepass_batches;
        if let Some(bins) = main_opaque_bins {
            m.main_opaque_bins = bins;
        }
        if let Some((views, batches)) = shadow_sample {
            m.shadow_views = views;
            m.shadow_batches = batches;
        }
        m.metrics_world_epoch = extracted.world_epoch;
        m.metrics_frame_seq = extracted.frame_seq;
    });
    if inventory_sample.is_some() {
        telemetry
            .0
            .gpu_geom_bytes_fresh
            .store(true, Ordering::Release);
    }
}
