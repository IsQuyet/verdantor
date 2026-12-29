//! 每个视图独立持有命令与计数缓冲，共用本帧槽位、锚点和按池排序的桶表。
mod hiz;

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use crate::arena::{SharedTerrainArena, TerrainGpuPools};
use crate::world_sync::ExtractedTerrainMeshes;
use bevy::anti_alias::taa::TemporalAntiAliasing;
use bevy::core_pipeline::prepass::DepthPrepass;
use bevy::prelude::*;
use bevy::render::camera::TemporalJitter;
use bevy::render::render_resource::{
    BindGroup, BindGroupLayout, Buffer, BufferDescriptor, BufferUsages, BufferVec, CommandEncoder,
    ComputePassDescriptor, ComputePipeline, DownlevelFlags, DynamicBindGroupEntries, MapMode,
    PollType, RawComputePipelineDescriptor, ShaderModule, ShaderModuleDescriptor, ShaderSource,
    ShaderType, TextureUsages, UniformBuffer, UninitBufferVec, WgpuFeatures,
};
use bevy::render::renderer::{
    CurrentView, RenderAdapter, RenderAdapterInfo, RenderContext, RenderDevice, RenderQueue,
};
use bevy::render::settings::Backends;
use bevy::render::texture::CachedTexture;
use bevy::render::view::{ExtractedView, ViewDepthStencilTexture};

use super::{
    DRAW_INDEXED_INDIRECT_ARGS_BYTES, DrawIndexedIndirectArgs, TerrainIndirectBatch,
    ViewFrustumPlanes,
};

#[cfg(test)]
mod tests;

const SHADER: &str = include_str!("../terrain_cull.wgsl");
const SKIP_NEAR_PLANE: u32 = 1;
const REQUIRE_CASTS_SHADOW: u32 = 2;
const FIXED_COUNT: u32 = 4;
const RETEST: u32 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum IndirectMode {
    Count,
    Fixed,
}

fn indirect_mode(
    backend: Backends,
    features: WgpuFeatures,
    flags: DownlevelFlags,
) -> Option<IndirectMode> {
    if !features.contains(WgpuFeatures::INDIRECT_FIRST_INSTANCE)
        || !flags.contains(DownlevelFlags::COMPUTE_SHADERS | DownlevelFlags::INDIRECT_EXECUTION)
    {
        return None;
    }
    // 与 Bevy 的 RenderPhase 一致，规避 wgpu#7974。
    if !backend.contains(Backends::DX12)
        && features.contains(WgpuFeatures::MULTI_DRAW_INDIRECT_COUNT)
    {
        Some(IndirectMode::Count)
    } else {
        Some(IndirectMode::Fixed)
    }
}

#[derive(Clone, Default, ShaderType)]
struct CullView {
    planes: [Vec4; 6],
    slot_limit: u32,
    bucket_count: u32,
    flags: u32,
    padding: u32,
    clip_from_world: Mat4,
}

struct ViewBuffers {
    params: UniformBuffer<CullView>,
    args: UninitBufferVec<DrawIndexedIndirectArgs>,
    counts: UninitBufferVec<u32>,
}

impl Default for ViewBuffers {
    fn default() -> Self {
        // UninitBufferVec 另加 COPY_DST，供编码器在派发前清零计数器。
        let usage = BufferUsages::STORAGE | BufferUsages::INDIRECT;
        #[cfg(test)]
        let usage = usage | BufferUsages::COPY_SRC;
        Self {
            params: UniformBuffer::default(),
            args: UninitBufferVec::new(usage),
            counts: UninitBufferVec::new(usage),
        }
    }
}

impl ViewBuffers {
    fn bind(
        &mut self,
        device: &RenderDevice,
        queue: &RenderQueue,
        pools: &TerrainGpuPools,
        buckets: &BufferVec<UVec4>,
        layout: &BindGroupLayout,
        depth: Option<(&UninitBufferVec<u32>, &hiz::Pyramid, &UninitBufferVec<u32>)>,
    ) -> BindGroup {
        self.params.write_buffer(device, queue);
        self.args.reserve(pools.slot_capacity, device);
        self.counts.reserve(buckets.len(), device);
        let mut entries = DynamicBindGroupEntries::sequential((
            pools.slot_buffer.as_ref().unwrap().as_entire_binding(),
            pools
                .frame_uniform_buffer
                .as_ref()
                .unwrap()
                .as_entire_binding(),
            self.params.binding().unwrap(),
            buckets.binding().unwrap(),
            self.args.binding().unwrap(),
            self.counts.binding().unwrap(),
        ));
        if let Some((candidates, pyramid, visibility)) = depth {
            entries = entries.extend_sequential((
                candidates.binding().unwrap(),
                &pyramid.view,
                visibility.binding().unwrap(),
            ));
        }
        device.create_bind_group("terrain_cull", layout, &entries)
    }
}

#[derive(Resource, Default)]
pub struct TerrainIndirectState(pub(super) Option<GpuCulling>);

pub(super) struct GpuCulling {
    pub(super) mode: IndirectMode,
    pipeline: ComputePipeline,
    layout: BindGroupLayout,
    buckets: BufferVec<UVec4>,
    batches: Vec<TerrainIndirectBatch>,
    views: Vec<ViewBuffers>,
    queued: usize,
    groups: Vec<BindGroup>,
    slot_limit: u32,
    pub(super) main: Option<(Entity, usize)>,
    occlusion: Option<Occlusion>,
}

const HIZ_READBACK_RING_LEN: usize = 3;

enum ReadbackState {
    Idle,
    Copied {
        world_epoch: u64,
        frame_seq: u64,
        word_count: usize,
    },
    Mapping {
        world_epoch: u64,
        frame_seq: u64,
        word_count: usize,
        ready: Arc<AtomicBool>,
        ok: Arc<AtomicBool>,
    },
}

struct ReadbackSlot {
    buffer: Option<Buffer>,
    word_capacity: usize,
    state: ReadbackState,
}

impl Default for ReadbackSlot {
    fn default() -> Self {
        Self {
            buffer: None,
            word_capacity: 0,
            state: ReadbackState::Idle,
        }
    }
}

#[derive(Default)]
struct ReadbackRing {
    slots: [ReadbackSlot; HIZ_READBACK_RING_LEN],
    cursor: usize,
}

impl ReadbackRing {
    fn poll_and_advance(&mut self, device: &RenderDevice, arena: &SharedTerrainArena) {
        if self
            .slots
            .iter()
            .any(|s| matches!(s.state, ReadbackState::Mapping { .. }))
        {
            let _ = device.poll(PollType::Poll);
        }

        for slot in &mut self.slots {
            match std::mem::replace(&mut slot.state, ReadbackState::Idle) {
                ReadbackState::Idle => {}
                ReadbackState::Mapping {
                    world_epoch,
                    frame_seq,
                    word_count,
                    ready,
                    ok,
                } => {
                    if !ready.load(Ordering::Acquire) {
                        slot.state = ReadbackState::Mapping {
                            world_epoch,
                            frame_seq,
                            word_count,
                            ready,
                            ok,
                        };
                        continue;
                    }
                    if ok.load(Ordering::Acquire)
                        && let Some(buf) = slot.buffer.as_ref()
                    {
                        let byte_len = (word_count * 4) as u64;
                        if let Ok(mapped) = buf.slice(..byte_len).get_mapped_range() {
                            let words: Vec<u32> = mapped
                                .chunks_exact(4)
                                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                .collect();
                            drop(mapped);
                            arena.publish_hiz_visibility_feedback(world_epoch, frame_seq, words);
                        }
                        buf.unmap();
                    }
                }
                ReadbackState::Copied {
                    world_epoch,
                    frame_seq,
                    word_count,
                } => {
                    if !arena.is_hiz_world_epoch_current(world_epoch) {
                        continue;
                    }
                    let Some(buf) = slot.buffer.as_ref() else {
                        continue;
                    };
                    let byte_len = (word_count * 4) as u64;
                    let ready = Arc::new(AtomicBool::new(false));
                    let ok = Arc::new(AtomicBool::new(false));
                    let ready_cb = Arc::clone(&ready);
                    let ok_cb = Arc::clone(&ok);
                    buf.slice(..byte_len).map_async(MapMode::Read, move |res| {
                        ok_cb.store(res.is_ok(), Ordering::Release);
                        ready_cb.store(true, Ordering::Release);
                    });
                    slot.state = ReadbackState::Mapping {
                        world_epoch,
                        frame_seq,
                        word_count,
                        ready,
                        ok,
                    };
                }
            }
        }
    }

    fn try_copy(
        &mut self,
        device: &RenderDevice,
        encoder: &mut CommandEncoder,
        src: &Buffer,
        world_epoch: u64,
        frame_seq: u64,
        word_count: usize,
    ) -> bool {
        if word_count == 0 {
            return false;
        }
        let Some(offset) = (0..HIZ_READBACK_RING_LEN).find(|&off| {
            let idx = (self.cursor + off) % HIZ_READBACK_RING_LEN;
            matches!(self.slots[idx].state, ReadbackState::Idle)
        }) else {
            return false;
        };
        let idx = (self.cursor + offset) % HIZ_READBACK_RING_LEN;
        self.cursor = (idx + 1) % HIZ_READBACK_RING_LEN;
        let slot = &mut self.slots[idx];
        if slot.buffer.is_none() || slot.word_capacity < word_count {
            let cap = word_count.next_power_of_two().max(64);
            slot.buffer = Some(device.create_buffer(&BufferDescriptor {
                label: Some("verdantor_terrain_hiz_visibility_staging"),
                size: (cap * 4) as u64,
                usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            slot.word_capacity = cap;
        }
        let buf = slot.buffer.as_ref().unwrap();
        encoder.copy_buffer_to_buffer(src, 0, buf, 0, (word_count * 4) as u64);
        slot.state = ReadbackState::Copied {
            world_epoch,
            frame_seq,
            word_count,
        };
        true
    }
}

struct Occlusion {
    pipeline: ComputePipeline,
    layout: BindGroupLayout,
    reduction: hiz::Pipelines,
    history: Option<History>,
    candidates: UninitBufferVec<u32>,
    visibility: UninitBufferVec<u32>,
    visibility_word_count: usize,
    pass1_encoded: bool,
    capture_epoch: u64,
    capture_frame_seq: u64,
    readback: ReadbackRing,
    late: ViewBuffers,
    late_group: Option<BindGroup>,
}

struct History {
    camera: Entity,
    epoch: u64,
    pyramid: hiz::Pyramid,
    clip: Mat4,
    complete: bool,
}

struct DepthFrame<'a> {
    depth: &'a CachedTexture,
    epoch: u64,
    frame_seq: u64,
    clip: Mat4,
    reset: bool,
}

fn pipeline(device: &RenderDevice, module: &ShaderModule, entry: &str) -> ComputePipeline {
    device.create_compute_pipeline(&RawComputePipelineDescriptor {
        label: Some(entry),
        layout: None,
        module,
        entry_point: Some(entry),
        compilation_options: default(),
        cache: None,
    })
}

pub(crate) fn init_terrain_culling(
    device: Res<RenderDevice>,
    info: Res<RenderAdapterInfo>,
    adapter: Res<RenderAdapter>,
    mut state: ResMut<TerrainIndirectState>,
) {
    state.0 = indirect_mode(
        info.backend.into(),
        device.features(),
        adapter.get_downlevel_capabilities().flags,
    )
    .filter(|_| device.limits().max_storage_buffers_per_shader_stage >= 4)
    .map(|mode| GpuCulling::new(&device, mode));
}

impl GpuCulling {
    fn new(device: &RenderDevice, mode: IndirectMode) -> Self {
        let label = Some("verdantor_terrain_cull");
        let module = device.create_and_validate_shader_module(ShaderModuleDescriptor {
            label,
            source: ShaderSource::Wgsl(SHADER.into()),
        });
        let occlusion = (device.limits().max_storage_buffers_per_shader_stage >= 6).then(|| {
            let pipeline = pipeline(device, &module, "occlusion");
            Occlusion {
                layout: pipeline.get_bind_group_layout(0).into(),
                pipeline,
                reduction: hiz::Pipelines::new(device),
                history: None,
                candidates: UninitBufferVec::new(BufferUsages::STORAGE),
                visibility: UninitBufferVec::new(BufferUsages::STORAGE | BufferUsages::COPY_SRC),
                visibility_word_count: 0,
                pass1_encoded: false,
                capture_epoch: 0,
                capture_frame_seq: 0,
                readback: ReadbackRing::default(),
                late: ViewBuffers::default(),
                late_group: None,
            }
        });
        let pipeline = pipeline(device, &module, "cull");
        Self {
            main: None,
            occlusion,
            mode,
            layout: pipeline.get_bind_group_layout(0).into(),
            pipeline,
            buckets: BufferVec::new(BufferUsages::STORAGE),
            batches: Vec::new(),
            views: Vec::new(),
            queued: 0,
            groups: Vec::new(),
            slot_limit: 0,
        }
    }

    pub(super) fn begin_frame(
        &mut self,
        pools: &TerrainGpuPools,
        device: &RenderDevice,
        queue: &RenderQueue,
    ) {
        self.groups.clear();
        self.queued = 0;
        self.main = None;
        if let Some(occlusion) = &mut self.occlusion {
            occlusion.late_group = None;
            occlusion.pass1_encoded = false;
            occlusion.visibility_word_count = 0;
        }
        self.batches.clear();
        self.buckets.clear();
        self.slot_limit = pools.slots_shadow.len() as u32;
        if pools.draw_buckets.is_empty() {
            self.views.clear();
            return;
        }
        let mut start = 0;
        for (&(ids, fmt), &capacity) in &pools.draw_buckets {
            let bucket = self.buckets.push(UVec4::new(ids, fmt, start, capacity));
            self.batches.push(TerrainIndirectBatch {
                vertex_pool: ids as u16,
                index_pool: (ids >> 16) as u16,
                index_is_u32: fmt != 0,
                indirect_offset: u64::from(start) * DRAW_INDEXED_INDIRECT_ARGS_BYTES as u64,
                count_offset: bucket as u64 * 4,
                view_index: 0,
                draw_count: capacity,
                fallback_range: 0..0,
            });
            start += capacity;
        }
        self.buckets.write_buffer(device, queue);
    }

    pub(super) fn queue_view(
        &mut self,
        pools: &TerrainGpuPools,
        frustum: &ViewFrustumPlanes,
        shadow: bool,
    ) -> Vec<TerrainIndirectBatch> {
        if pools.slot_buffer.is_none()
            || pools.frame_uniform_buffer.is_none()
            || self.batches.is_empty()
        {
            return Vec::new();
        }
        let view_index = self.queued;
        self.queued += 1;
        if self.views.len() == view_index {
            self.views.push(ViewBuffers::default());
        }
        let view = &mut self.views[view_index];
        let mut flags = 0;
        if frustum.skip_near {
            flags |= SKIP_NEAR_PLANE;
        }
        if shadow {
            flags |= REQUIRE_CASTS_SHADOW;
        }
        if self.mode == IndirectMode::Fixed {
            flags |= FIXED_COUNT;
        }
        view.params.set(CullView {
            planes: frustum.planes,
            slot_limit: self.slot_limit,
            bucket_count: self.buckets.len() as u32,
            flags,
            padding: 0,
            clip_from_world: Mat4::IDENTITY,
        });
        self.batches
            .iter()
            .cloned()
            .map(|mut batch| {
                batch.view_index = view_index;
                batch
            })
            .collect()
    }

    pub(super) fn buffers(&self, index: usize) -> Option<(&Buffer, &Buffer)> {
        self.groups.get(index)?;
        let view = &self.views[index];
        Some((view.args.buffer()?, view.counts.buffer()?))
    }

    pub(super) fn late_buffers(&self, index: usize) -> Option<(&Buffer, &Buffer)> {
        let occlusion = self.occlusion.as_ref()?;
        occlusion.late_group.as_ref()?;
        if self.main?.1 != index {
            return None;
        }
        Some((
            occlusion.late.args.buffer()?,
            occlusion.late.counts.buffer()?,
        ))
    }

    pub(super) fn poll_readback(&mut self, device: &RenderDevice, arena: &SharedTerrainArena) {
        if let Some(o) = &mut self.occlusion {
            o.readback.poll_and_advance(device, arena);
        }
    }

    /// QueueMeshes 之后才有实际深度附件，等到此时统一上传参数、绑定每个视图。
    fn prepare_groups(
        &mut self,
        device: &RenderDevice,
        queue: &RenderQueue,
        pools: &TerrainGpuPools,
        frame: Option<DepthFrame>,
    ) {
        if let Some(o) = &mut self.occlusion {
            o.late_group = None;
            o.pass1_encoded = false;
        }
        let active = self.prepare_depth(device, pools, frame);
        for (index, view) in self.views[..self.queued].iter_mut().enumerate() {
            let (layout, depth) = if active == Some(index) {
                let o = self.occlusion.as_mut().unwrap();
                let depth = Some((
                    &o.candidates,
                    &o.history.as_ref().unwrap().pyramid,
                    &o.visibility,
                ));
                o.late_group =
                    Some(
                        o.late
                            .bind(device, queue, pools, &self.buckets, &o.layout, depth),
                    );
                (&o.layout, depth)
            } else {
                (&self.layout, None)
            };
            self.groups
                .push(view.bind(device, queue, pools, &self.buckets, layout, depth));
        }
    }

    fn prepare_depth(
        &mut self,
        device: &RenderDevice,
        pools: &TerrainGpuPools,
        frame: Option<DepthFrame>,
    ) -> Option<usize> {
        let o = self.occlusion.as_mut()?;
        let (Some((camera, index)), Some(frame)) = (self.main, frame) else {
            o.history = None;
            return None;
        };
        let early = &mut self.views[index];
        // TAA 采样偏移会改变边缘像素，首遍视锥也要使用实际光栅化矩阵。
        early.params.get_mut().planes =
            ViewFrustumPlanes::from_clip_from_world(frame.clip, false).planes;
        let depth = frame.depth;
        if o.history
            .as_ref()
            .is_none_or(|h| !h.pyramid.matches(&depth.default_view))
        {
            o.history = Some(History {
                camera,
                epoch: frame.epoch,
                pyramid: hiz::Pyramid::new(
                    device,
                    &o.reduction,
                    &depth.default_view,
                    UVec2::new(depth.texture.width(), depth.texture.height()),
                    depth.texture.sample_count(),
                ),
                clip: frame.clip,
                complete: false,
            });
        }
        // 只有上一次主通道结束后写完整的金字塔才有资格参与首遍裁剪。
        let history = o.history.as_mut().unwrap();
        let valid = history.complete
            && history.camera == camera
            && history.epoch == frame.epoch
            && !frame.reset;
        let previous = history.clip;
        history.complete = false;
        history.camera = camera;
        history.epoch = frame.epoch;
        history.clip = frame.clip;
        o.capture_epoch = frame.epoch;
        o.capture_frame_seq = frame.frame_seq;
        o.visibility_word_count = (self.slot_limit as usize).div_ceil(16);
        if !valid {
            return None;
        }

        early.params.get_mut().clip_from_world = previous;
        let mut current = early.params.get().clone();
        current.clip_from_world = frame.clip;
        current.flags |= RETEST;
        o.late.params.set(current);
        // 首字为实际长度，每个活跃槽至多写一次。
        o.candidates.reserve(1 + pools.slot_capacity, device);
        o.visibility
            .reserve(pools.slot_capacity.div_ceil(16).max(1), device);
        Some(index)
    }

    fn encode(&mut self, encoder: &mut CommandEncoder) {
        let two_phase = self.occlusion.as_ref().filter(|o| o.late_group.is_some());
        if let Some(o) = two_phase {
            encoder.clear_buffer(o.candidates.buffer().unwrap(), 0, Some(4));
            encoder.clear_buffer(o.visibility.buffer().unwrap(), 0, None);
        }
        for view in &self.views[..self.groups.len()] {
            encoder.clear_buffer(view.counts.buffer().unwrap(), 0, None);
        }
        let mut main_pass1_dispatched = false;
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("verdantor_terrain_cull"),
                timestamp_writes: None,
            });
            for (index, group) in self.groups.iter().enumerate() {
                let is_main_two_phase =
                    two_phase.is_some() && self.main.is_some_and(|(_, i)| i == index);
                let pipeline = if is_main_two_phase {
                    main_pass1_dispatched = true;
                    &two_phase.unwrap().pipeline
                } else {
                    &self.pipeline
                };
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, group, &[]);
                pass.dispatch_workgroups(self.slot_limit.div_ceil(64), 1, 1);
            }
        }
        if main_pass1_dispatched && let Some(o) = &mut self.occlusion {
            o.pass1_encoded = true;
        }
    }

    fn retest(&mut self, device: &RenderDevice, encoder: &mut CommandEncoder) {
        let Some(o) = &mut self.occlusion else {
            return;
        };
        let Some(group) = &o.late_group else { return };
        o.history
            .as_ref()
            .unwrap()
            .pyramid
            .build(&o.reduction, encoder);
        encoder.clear_buffer(o.late.counts.buffer().unwrap(), 0, None);
        if self.mode == IndirectMode::Fixed {
            encoder.clear_buffer(o.late.args.buffer().unwrap(), 0, None);
        }
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("terrain_retest"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&o.pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(self.slot_limit.div_ceil(64), 1, 1);
        }
        // 严格有效性守卫：仅当本帧主视图完整执行两阶段 Hi-Z 后才拷贝可见性位图进空闲 staging 槽。
        if o.pass1_encoded
            && o.visibility_word_count > 0
            && o.capture_frame_seq > 0
            && let Some(vis_buf) = o.visibility.buffer()
        {
            o.readback.try_copy(
                device,
                encoder,
                vis_buf,
                o.capture_epoch,
                o.capture_frame_seq,
                o.visibility_word_count,
            );
        }
    }

    fn finish_depth(&mut self, encoder: &mut CommandEncoder) {
        if let Some(o) = &mut self.occlusion
            && let Some(h) = &mut o.history
        {
            h.pyramid.build(&o.reduction, encoder);
            h.complete = true;
        }
    }
}

type DepthCamera = (
    &'static ExtractedView,
    &'static ViewDepthStencilTexture,
    Option<&'static TemporalJitter>,
    Option<&'static TemporalAntiAliasing>,
);

/// 根图仅执行一次，先于相机驱动的阴影、预通道和不透明通道。
pub(crate) fn dispatch_terrain_culling(
    mut context: RenderContext,
    mut state: ResMut<TerrainIndirectState>,
    queue: Res<RenderQueue>,
    pools: Res<TerrainGpuPools>,
    extracted: Res<ExtractedTerrainMeshes>,
    arena: Res<SharedTerrainArena>,
    cameras: Query<DepthCamera, With<DepthPrepass>>,
) {
    let Some(gpu) = &mut state.0 else { return };
    gpu.poll_readback(context.render_device(), &arena);
    let frame = gpu.main.and_then(|(entity, _)| {
        let (view, depth, jitter, taa) = cameras.get(entity).ok()?;
        let texture = depth.texture();
        let size = UVec2::new(texture.width(), texture.height());
        if !texture.usage().contains(TextureUsages::TEXTURE_BINDING)
            || view.viewport != UVec4::new(0, 0, size.x, size.y)
        {
            return None;
        }
        // 与 Bevy prepare_view_uniforms 一致，深度对应的是抖动后的投影。
        let mut projection = view.clip_from_view;
        let clip = if let Some(jitter) = jitter {
            jitter.jitter_projection(&mut projection, size.as_vec2());
            projection * view.world_from_view.to_matrix().inverse()
        } else {
            view.clip_from_world
                .unwrap_or_else(|| projection * view.world_from_view.to_matrix().inverse())
        };
        clip.is_finite().then_some(DepthFrame {
            depth: &depth.attachment.texture,
            clip,
            epoch: extracted.world_epoch,
            frame_seq: extracted.sync_frame_seq,
            reset: taa.is_some_and(|t| t.reset),
        })
    });
    gpu.prepare_groups(context.render_device(), &queue, &pools, frame);
    if !gpu.groups.is_empty() {
        gpu.encode(context.command_encoder());
    }
}

pub(crate) fn retest_terrain(
    mut context: RenderContext,
    device: Res<RenderDevice>,
    view: Res<CurrentView>,
    mut state: ResMut<TerrainIndirectState>,
) {
    if let Some(gpu) = &mut state.0
        && gpu.main.is_some_and(|(camera, _)| camera == view.0)
    {
        gpu.retest(&device, context.command_encoder());
    }
}

pub(crate) fn finish_terrain_depth(
    mut context: RenderContext,
    view: Res<CurrentView>,
    mut state: ResMut<TerrainIndirectState>,
) {
    if let Some(gpu) = &mut state.0
        && gpu.main.is_some_and(|(camera, _)| camera == view.0)
    {
        gpu.finish_depth(context.command_encoder());
    }
}
