//! 每个视图独立持有命令与计数缓冲，共用本帧槽位、锚点和按池排序的桶表。
use bevy::prelude::*;
use bevy::render::render_resource::{
    BindGroup, BindGroupEntries, BindGroupLayout, Buffer, BufferUsages, BufferVec, CommandEncoder,
    ComputePassDescriptor, ComputePipeline, DownlevelFlags, RawComputePipelineDescriptor,
    ShaderModuleDescriptor, ShaderSource, ShaderType, UniformBuffer, UninitBufferVec, WgpuFeatures,
};
use bevy::render::renderer::{
    RenderAdapter, RenderAdapterInfo, RenderContext, RenderDevice, RenderQueue,
};
use bevy::render::settings::Backends;

use super::{
    DRAW_INDEXED_INDIRECT_ARGS_BYTES, DrawIndexedIndirectArgs, TerrainIndirectBatch,
    ViewFrustumPlanes,
};
use crate::arena::TerrainGpuPools;

#[cfg(test)]
mod tests;

const SHADER: &str = include_str!("../terrain_cull.wgsl");
const SKIP_NEAR_PLANE: u32 = 1;
const REQUIRE_CASTS_SHADOW: u32 = 2;
const FIXED_COUNT: u32 = 4;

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

#[derive(Default, ShaderType)]
struct CullView {
    planes: [Vec4; 6],
    slot_limit: u32,
    bucket_count: u32,
    flags: u32,
    padding: u32,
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

#[derive(Resource, Default)]
pub struct TerrainIndirectState(pub(super) Option<GpuCulling>);

pub(super) struct GpuCulling {
    pub(super) mode: IndirectMode,
    pipeline: ComputePipeline,
    layout: BindGroupLayout,
    buckets: BufferVec<UVec4>,
    batches: Vec<TerrainIndirectBatch>,
    views: Vec<ViewBuffers>,
    groups: Vec<BindGroup>,
    slot_limit: u32,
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
        let pipeline = device.create_compute_pipeline(&RawComputePipelineDescriptor {
            label,
            layout: None,
            module: &module,
            entry_point: Some("cull"),
            compilation_options: default(),
            cache: None,
        });
        Self {
            mode,
            layout: pipeline.get_bind_group_layout(0).into(),
            pipeline,
            buckets: BufferVec::new(BufferUsages::STORAGE),
            batches: Vec::new(),
            views: Vec::new(),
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
        device: &RenderDevice,
        queue: &RenderQueue,
        frustum: &ViewFrustumPlanes,
        shadow: bool,
    ) -> Vec<TerrainIndirectBatch> {
        let (Some(slots), Some(frame), Some(buckets)) = (
            &pools.slot_buffer,
            &pools.frame_uniform_buffer,
            self.buckets.binding(),
        ) else {
            return Vec::new();
        };
        if self.batches.is_empty() {
            return Vec::new();
        }
        let view_index = self.groups.len();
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
        });
        view.params.write_buffer(device, queue);
        view.args.reserve(pools.slot_capacity, device);
        view.counts.reserve(self.buckets.len(), device);
        self.groups.push(device.create_bind_group(
            "verdantor_terrain_cull",
            &self.layout,
            &BindGroupEntries::sequential((
                slots.as_entire_binding(),
                frame.as_entire_binding(),
                view.params.binding().unwrap(),
                buckets,
                view.args.binding().unwrap(),
                view.counts.binding().unwrap(),
            )),
        ));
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

    fn encode(&self, encoder: &mut CommandEncoder) {
        for view in &self.views[..self.groups.len()] {
            encoder.clear_buffer(view.counts.buffer().unwrap(), 0, None);
        }
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("verdantor_terrain_cull"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        for group in &self.groups {
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(self.slot_limit.div_ceil(64), 1, 1);
        }
    }
}

/// 根图仅执行一次，先于相机驱动的阴影、预通道和不透明通道。
pub(crate) fn dispatch_terrain_culling(
    mut context: RenderContext,
    state: Res<TerrainIndirectState>,
) {
    if let Some(gpu) = &state.0
        && !gpu.groups.is_empty()
    {
        gpu.encode(context.command_encoder());
    }
}
