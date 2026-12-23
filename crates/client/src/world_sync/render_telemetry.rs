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
use bevy::render::mesh::{RenderMesh, RenderMeshBufferInfo};
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_phase::ViewBinnedRenderPhases;
use bevy::render::render_resource::{IndexFormat, WgpuFeatures};
use bevy::render::renderer::{RenderAdapterInfo, RenderDevice};

use crate::diagnostics::MainCpuFrameTimer;

use super::{TerrainChunk, WorldSyncState};

pub(crate) const RENDER_CPU_RING_CAP: usize = 16;

/// 预分配定容的渲染线程帧耗环形槽位，按 `(frame_seq, render_cpu_ns)` 跨线程回填主世界 `TraceRow`。
/// 全程零堆分配，容量满时覆盖最旧条目。
pub(crate) struct RenderCpuRing {
    entries: [(u64, u64); RENDER_CPU_RING_CAP],
    head: usize,
    len: usize,
}

impl Default for RenderCpuRing {
    fn default() -> Self {
        Self {
            entries: [(0, 0); RENDER_CPU_RING_CAP],
            head: 0,
            len: 0,
        }
    }
}

impl RenderCpuRing {
    pub(crate) fn push(&mut self, frame_seq: u64, render_cpu_ns: u64) {
        if self.len == RENDER_CPU_RING_CAP {
            self.entries[self.head] = (frame_seq, render_cpu_ns);
            self.head = (self.head + 1) % RENDER_CPU_RING_CAP;
        } else {
            let tail = (self.head + self.len) % RENDER_CPU_RING_CAP;
            self.entries[tail] = (frame_seq, render_cpu_ns);
            self.len += 1;
        }
    }

    pub(crate) fn drain_into(&mut self, out: &mut [(u64, u64); RENDER_CPU_RING_CAP]) -> usize {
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
    pub shadow_batches: usize,
    pub shadow_views: usize,
    pub metrics_frame_seq: u64,
    pub metrics_world_epoch: u64,
}

#[derive(Default)]
pub struct RenderTelemetry {
    published_metrics: Mutex<PublishedRenderMetrics>,
    pub preprocessing_mode: AtomicU8,
    pub multi_draw_indirect_count: AtomicBool,
    pub adapter_info: OnceLock<(String, String)>,
    pub clock_epoch: OnceLock<Instant>,
    pub(crate) render_cpu_ring: Mutex<RenderCpuRing>,
    pub timestamp_query_supported: AtomicBool,
    pub inventory_hud_visible: AtomicBool,
    pub inventory_bench_active: AtomicBool,
    pub inventory_diag_active: AtomicBool,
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

    #[cfg(test)]
    #[inline]
    pub fn mesh_inventory_passes(&self) -> usize {
        self.mesh_inventory_passes.load(Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn push_render_cpu_sample(&self, frame_seq: u64, render_cpu_ns: u64) {
        if frame_seq == 0 {
            return;
        }
        if let Ok(mut ring) = self.render_cpu_ring.lock() {
            ring.push(frame_seq, render_cpu_ns);
        }
    }

    #[inline]
    pub(crate) fn drain_render_cpu_samples(
        &self,
        out: &mut [(u64, u64); RENDER_CPU_RING_CAP],
    ) -> usize {
        self.render_cpu_ring
            .lock()
            .map_or(0, |mut ring| ring.drain_into(out))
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
pub(crate) struct ExtractedTerrainMeshes {
    pub(super) meshes: Vec<AssetId<Mesh>>,
    pub(super) collect_inventory: bool,
    edit_seq: u64,
    pub(crate) frame_seq: u64,
    pub(crate) world_epoch: u64,
}

#[derive(Resource, Default)]
pub(crate) struct RenderCpuFrameTimer(Option<Instant>);

pub(crate) fn mark_render_cpu_start(mut timer: ResMut<RenderCpuFrameTimer>) {
    timer.0 = Some(Instant::now());
}

/// 量度 `RenderApp` 从 `First` 到 `RenderSystems::PostCleanup` 的调度墙钟耗时（含交换链/呈现等待），
/// 并按提取帧序号 `frame_seq` 写入定容环形槽位等待主世界按序号回填。
pub(crate) fn record_render_cpu_end(
    mut timer: ResMut<RenderCpuFrameTimer>,
    extracted: Res<ExtractedTerrainMeshes>,
    telemetry: Res<SharedRenderTelemetry>,
) {
    if let Some(start) = timer.0.take() {
        telemetry
            .0
            .push_render_cpu_sample(extracted.frame_seq, start.elapsed().as_nanos() as u64);
    }
}

pub(super) fn extract_terrain_meshes(
    query: Extract<Query<&Mesh3d, With<TerrainChunk>>>,
    main_timer: Extract<Option<Res<MainCpuFrameTimer>>>,
    sync: Extract<Option<Res<WorldSyncState>>>,
    telemetry: Res<SharedRenderTelemetry>,
    mut extracted: ResMut<ExtractedTerrainMeshes>,
) {
    let collect_inventory = telemetry.0.needs_mesh_inventory();
    extracted.collect_inventory = collect_inventory;
    extracted.meshes.clear();
    if collect_inventory {
        extracted.meshes.extend(query.iter().map(|m| m.0.id()));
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
    render_meshes: Res<RenderAssets<RenderMesh>>,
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
        let mut ready = 0_usize;
        let mut geom_bytes = 0_usize;
        for id in &extracted.meshes {
            if let Some(mesh) = render_meshes.get(*id) {
                ready += 1;
                let vertex_bytes =
                    mesh.vertex_count as usize * mesh.layout.0.layout().array_stride as usize;
                let index_bytes = match mesh.buffer_info {
                    RenderMeshBufferInfo::Indexed {
                        count,
                        index_format,
                    } => {
                        count as usize
                            * match index_format {
                                IndexFormat::Uint16 => 2,
                                IndexFormat::Uint32 => 4,
                            }
                    }
                    RenderMeshBufferInfo::NonIndexed => 0,
                };
                geom_bytes += vertex_bytes + index_bytes;
            }
        }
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

    let main_opaque_batches = phases.opaque_phases.map(|opaque_phases| {
        let mut batches = 0_usize;
        for phase in opaque_phases.values() {
            batches += phase.multidrawable_meshes.len()
                + phase.batchable_meshes.len()
                + phase
                    .unbatchable_meshes
                    .values()
                    .map(|u| u.entities.len())
                    .sum::<usize>();
        }
        batches
    });

    let main_opaque_bins = phases.indirect_buffers.and_then(|indirect| {
        indirect
            .get(&TypeId::of::<Opaque3d>())
            .map(|opaque| opaque.indexed.batch_count())
    });

    let shadow_sample = phases.shadow_phases.map(|shadow_phases| {
        let mut batches = 0_usize;
        for phase in shadow_phases.values() {
            batches += phase.multidrawable_meshes.len()
                + phase.batchable_meshes.len()
                + phase
                    .unbatchable_meshes
                    .values()
                    .map(|u| u.entities.len())
                    .sum::<usize>();
        }
        (shadow_phases.len(), batches)
    });

    // 单锁整体发布同一提取帧的全部批次、网格与纪元/帧序号字段，消除跨线程撕裂快照。
    telemetry.0.update_published_metrics(|m| {
        if let Some((ready, geom_bytes)) = inventory_sample {
            m.gpu_ready_meshes = ready;
            m.gpu_geom_bytes = geom_bytes;
        }
        if let Some(batches) = main_opaque_batches {
            m.main_opaque_batches = batches;
        }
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
