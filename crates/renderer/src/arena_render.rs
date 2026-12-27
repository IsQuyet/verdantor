//! 基于按需物理大池 GPU Arena、StorageBuffer Vertex Pulling、逐视图视锥剔除与
//! `multi_draw_indexed_indirect` 的三通道 `NonMesh` 渲染接入。
//!
//! # 架构概览
//! - **零几何副本**：DepthPrepass（`Opaque3dPrepass`）、主不透明通道（`Opaque3d`）与 4 级 CSM 定向阴影（`Shadow`）
//!   全部共享同一份 [`TerrainGpuPools`] 物理大池缓冲、槽位表与 16 B [`TerrainFrameUniform`]；
//! - **真合批 + 真视锥剔除**：
//!   - `prepare_terrain_arena_pools` 在 `RenderSystems::PrepareMeshes` 阶段率先完成新池创建、子区间上传、
//!     槽位表更新与 `Group(2)` 绑定组重建，避免新池首帧在 `Queue` 阶段被跳过；
//!   - `queue_terrain_arena_non_mesh` 在 `RenderSystems::QueueMeshes` 对每个主相机视锥裁剪一次（`DepthPrepass` 与
//!     `Opaque3d` 共享同一份可见列表与间接缓冲区间），并对每级 CSM 阴影视图独立裁剪（放开近平面以保留遮挡体并过滤
//!     `casts_shadow == false`）；
//!   - 可见块按 `(vertex_pool, index_pool, index_is_u32)` 分桶写入单一 `indirect_buffer`，硬件支持
//!     `MULTI_DRAW_INDIRECT` 时每桶仅发 **1 次** `multi_draw_indexed_indirect`（单池常规场景恒为 `main=1 / shadow=4`）；
//!     缺少该特性时按实际裁剪结果回退 `draw_indexed`，并由 [`TerrainViewDrawTable`] 如实记录真实 GPU Draw Call 数。
//! - **主通道拓扑**：显式为 `MeshPipelineKey` 设置 `PrimitiveTopology::TriangleList`（Bevy 0.20.1 零位为 `PointList`）。

use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};

use bevy::asset::{RenderAssetUsages, UntypedAssetId};
use bevy::camera::Camera3d;
use bevy::core_pipeline::core_3d::{Opaque3d, Opaque3dBatchSetKey, Opaque3dBinKey};
use bevy::core_pipeline::prepass::{
    Opaque3dPrepass, OpaqueNoLightmap3dBatchSetKey, OpaqueNoLightmap3dBinKey,
};
use bevy::ecs::system::lifetimeless::{Read, SRes};
use bevy::ecs::system::{SystemParam, SystemParamItem};
use bevy::mesh::{MeshVertexBufferLayoutRef, MeshVertexBufferLayouts, PrimitiveTopology};
use bevy::pbr::{
    LightEntity, LightKeyCache, MeshPipeline, MeshPipelineKey, PreparedMaterial, PrepassPipeline,
    Shadow, ShadowBatchSetKey, ShadowBinKey, ShadowView, ViewKeyCache, ViewKeyPrepassCache,
};
use bevy::prelude::*;
use bevy::render::erased_render_asset::ErasedRenderAssets;
use bevy::render::mesh::allocator::MeshSlabId;
use bevy::render::render_phase::{
    BinnedRenderPhaseType, DrawFunctions, InputUniformIndex, PhaseItem, RenderCommand,
    RenderCommandResult, SetItemPipeline, TrackedRenderPass, ViewBinnedRenderPhases,
};
use bevy::render::render_resource::{
    BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries, Buffer,
    BufferDescriptor, BufferUsages, CachedRenderPipelineId, CompareFunction, DepthBiasState,
    DepthStencilState, FragmentState, IndexFormat, MultisampleState, PipelineCache, PrimitiveState,
    RenderPipelineDescriptor, ShaderStages, ShaderType, SpecializedMeshPipeline, StencilFaceState,
    StencilState, VertexState, WgpuFeatures,
    binding_types::{storage_buffer_read_only_sized, uniform_buffer},
};
use bevy::render::renderer::{RenderDevice, RenderQueue};
use bevy::render::sync_world::MainEntity;
use bevy::render::view::{ExtractedView, RetainedViewEntity};
use bevy::shader::ShaderDefVal;

use crate::arena::{
    ExtractedArenaDelta, SharedTerrainArena, TerrainFrameUniform, TerrainGpuPools, TerrainSlotGpu,
};
use crate::camera::CameraState;
use crate::material::{
    SharedTerrainMaterial, TerrainMaterial, terrain_prepass_shader_handle, terrain_shader_handle,
};
use crate::world_sync::WorldSyncState;

/// 单个 `wgpu` `DrawIndexedIndirectArgs` 结构体字节大小（20 B）。
pub const DRAW_INDEXED_INDIRECT_ARGS_BYTES: usize = 20;
const INITIAL_INDIRECT_BUFFER_BYTES: u64 = 4096;

/// 渲染世界每帧提取的单个活跃地形区块描述符。
#[derive(Clone, Copy, Debug)]
pub struct TerrainChunkInfo {
    pub slot_id: u32,
    pub vertex_pool: u16,
    pub index_pool: u16,
    pub first_index: u32,
    pub index_count: u32,
    pub index_is_u32: bool,
    pub casts_shadow: bool,
    pub world_min: Vec3,
    pub world_max: Vec3,
}

/// 渲染世界每帧提取的活跃地形区块平面列表（供全部视图独立视锥裁剪）。
#[derive(Resource, Default)]
pub struct ExtractedTerrainDraws {
    pub chunks: Vec<TerrainChunkInfo>,
    pub material_asset_id: Option<AssetId<TerrainMaterial>>,
}

/// 符合 `wgpu` `DrawIndexedIndirect` 规范的 20 B 间接绘制参数。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct DrawIndexedIndirectArgs {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub base_vertex: i32,
    pub first_instance: u32,
}

impl DrawIndexedIndirectArgs {
    #[inline]
    pub fn encode_into(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.index_count.to_le_bytes());
        out.extend_from_slice(&self.instance_count.to_le_bytes());
        out.extend_from_slice(&self.first_index.to_le_bytes());
        out.extend_from_slice(&self.base_vertex.to_le_bytes());
        out.extend_from_slice(&self.first_instance.to_le_bytes());
    }
}

/// 基于 Reverse-Z NDC（`x,y in [-w,w], z in [0,w]`）的 Gribb-Hartmann 六平面视锥。
#[derive(Clone, Copy, Debug)]
pub struct ViewFrustumPlanes {
    /// 平面 `(nx, ny, nz, d)` 满足视锥内点 `dot(n, p) + d >= 0`。
    /// 顺序：`[left, right, bottom, top, far, near]`。
    planes: [Vec4; 6],
    skip_near: bool,
}

impl ViewFrustumPlanes {
    #[must_use]
    pub fn from_clip_from_world(clip_from_world: Mat4, skip_near: bool) -> Self {
        let r0 = clip_from_world.row(0);
        let r1 = clip_from_world.row(1);
        let r2 = clip_from_world.row(2);
        let r3 = clip_from_world.row(3);
        Self {
            planes: [
                r3 + r0, // left
                r3 - r0, // right
                r3 + r1, // bottom
                r3 - r1, // top
                r2,      // far (Reverse-Z: z >= 0)
                r3 - r2, // near (Reverse-Z: z <= w)
            ],
            skip_near,
        }
    }

    #[must_use]
    pub fn from_extracted_view(view: &ExtractedView, skip_near: bool) -> Self {
        let clip_from_world = view
            .clip_from_world
            .unwrap_or_else(|| view.clip_from_view * view.world_from_view.to_matrix().inverse());
        Self::from_clip_from_world(clip_from_world, skip_near)
    }

    /// 正顶点测试：无归一化除法，对无限远平面（`r2 = (0,0,0,near)`）天然安全且零 NaN。
    #[inline]
    #[must_use]
    pub fn intersects_aabb(&self, min: Vec3, max: Vec3) -> bool {
        let count = if self.skip_near { 5 } else { 6 };
        for p in &self.planes[..count] {
            let pv = Vec3::new(
                if p.x >= 0.0 { max.x } else { min.x },
                if p.y >= 0.0 { max.y } else { min.y },
                if p.z >= 0.0 { max.z } else { min.z },
            );
            if p.x * pv.x + p.y * pv.y + p.z * pv.z + p.w < 0.0 {
                return false;
            }
        }
        true
    }
}

/// 单个视图内按 `(vertex_pool, index_pool, index_is_u32)` 聚合后的间接绘制桶。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TerrainIndirectBatch {
    pub vertex_pool: u16,
    pub index_pool: u16,
    pub index_is_u32: bool,
    pub indirect_offset: u64,
    pub draw_count: u32,
    pub fallback_range: Range<usize>,
}

/// 对单个视图执行视锥剔除（阴影视图额外过滤 `casts_shadow == true`），按池组与索引格式打包间接参数。
pub fn cull_chunks_for_view(
    chunks: &[TerrainChunkInfo],
    frustum: &ViewFrustumPlanes,
    shadow_only: bool,
    out_args: &mut Vec<DrawIndexedIndirectArgs>,
) -> Vec<TerrainIndirectBatch> {
    let mut grouped: HashMap<(u16, u16, bool), Vec<DrawIndexedIndirectArgs>> = HashMap::new();
    for chunk in chunks {
        if shadow_only && !chunk.casts_shadow {
            continue;
        }
        if !frustum.intersects_aabb(chunk.world_min, chunk.world_max) {
            continue;
        }
        grouped
            .entry((chunk.vertex_pool, chunk.index_pool, chunk.index_is_u32))
            .or_default()
            .push(DrawIndexedIndirectArgs {
                index_count: chunk.index_count,
                instance_count: 1,
                first_index: chunk.first_index,
                base_vertex: 0,
                first_instance: chunk.slot_id,
            });
    }

    let mut keys: Vec<(u16, u16, bool)> = grouped.keys().copied().collect();
    keys.sort_unstable();

    let mut batches = Vec::with_capacity(keys.len());
    for key in keys {
        let args = grouped.remove(&key).expect("key exists");
        let start = out_args.len();
        let draw_count = args.len() as u32;
        out_args.extend(args);
        let end = out_args.len();
        batches.push(TerrainIndirectBatch {
            vertex_pool: key.0,
            index_pool: key.1,
            index_is_u32: key.2,
            indirect_offset: (start * DRAW_INDEXED_INDIRECT_ARGS_BYTES) as u64,
            draw_count,
            fallback_range: start..end,
        });
    }
    batches
}

/// 全局共享的单帧 `DrawIndexedIndirectArgs` GPU 缓冲。
#[derive(Resource, Default)]
pub struct TerrainIndirectState {
    pub buffer: Option<Buffer>,
    pub capacity_bytes: u64,
}

impl TerrainIndirectState {
    fn upload(
        &mut self,
        device: &RenderDevice,
        queue: &RenderQueue,
        args: &[DrawIndexedIndirectArgs],
    ) {
        if args.is_empty() {
            return;
        }
        let byte_len = (args.len() * DRAW_INDEXED_INDIRECT_ARGS_BYTES) as u64;
        if self.buffer.is_none() || byte_len > self.capacity_bytes {
            let cap = byte_len
                .max(INITIAL_INDIRECT_BUFFER_BYTES)
                .next_power_of_two();
            self.buffer = Some(device.create_buffer(&BufferDescriptor {
                label: Some("verdantor_terrain_indirect_args"),
                size: cap,
                usage: BufferUsages::INDIRECT | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.capacity_bytes = cap;
        }
        if let Some(buf) = self.buffer.as_ref() {
            let mut bytes = Vec::with_capacity(byte_len as usize);
            for arg in args {
                arg.encode_into(&mut bytes);
            }
            queue.write_buffer(buf, 0, &bytes);
        }
    }
}

/// `DrawTerrainArenaPool` 通道标识：用于在真正发射绘制命令后分别原子记账。
pub const TERRAIN_PASS_OPAQUE: u8 = 0;
pub const TERRAIN_PASS_PREPASS: u8 = 1;
pub const TERRAIN_PASS_SHADOW: u8 = 2;

/// 判定设备是否同时支持无模拟 MDI 与间接绘制中的非零 `first_instance`（用于传递 `slot_id`）。
#[inline]
#[must_use]
pub fn supports_arena_mdi(features: WgpuFeatures) -> bool {
    features
        .contains(WgpuFeatures::MULTI_DRAW_INDIRECT_COUNT | WgpuFeatures::INDIRECT_FIRST_INSTANCE)
}

/// 本帧全部视图裁剪后的间接绘制表与真实绘制后原子计数器（供 `DrawTerrainArenaPool` 与遥测共用）。
#[derive(Resource, Default)]
pub struct TerrainViewDrawTable {
    pub by_view_batch: HashMap<(RetainedViewEntity, u32), TerrainIndirectBatch>,
    pub fallback_args: Vec<DrawIndexedIndirectArgs>,
    pub supports_mdi: bool,
    /// 仅在 `Render` 阶段实际发射 GPU 绘制命令后递增（若被 `SetItemPipeline` / 绑定组跳过则保持为 0）。
    pub executed_main_calls: AtomicUsize,
    pub executed_main_bins: AtomicUsize,
    pub executed_shadow_calls: AtomicUsize,
    pub executed_prepass_calls: AtomicUsize,
    pub executed_main_chunks: AtomicUsize,
    pub executed_shadow_chunks: AtomicUsize,
}

impl TerrainViewDrawTable {
    pub fn clear(&mut self, supports_mdi: bool) {
        self.by_view_batch.clear();
        self.fallback_args.clear();
        self.supports_mdi = supports_mdi;
        self.executed_main_calls.store(0, Ordering::Relaxed);
        self.executed_main_bins.store(0, Ordering::Relaxed);
        self.executed_shadow_calls.store(0, Ordering::Relaxed);
        self.executed_prepass_calls.store(0, Ordering::Relaxed);
        self.executed_main_chunks.store(0, Ordering::Relaxed);
        self.executed_shadow_chunks.store(0, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_executed_batch(&self, pass_kind: u8, chunk_count: u32) {
        let calls = if self.supports_mdi {
            1
        } else {
            chunk_count as usize
        };
        match pass_kind {
            TERRAIN_PASS_OPAQUE => {
                self.executed_main_calls.fetch_add(calls, Ordering::Relaxed);
                self.executed_main_bins.fetch_add(1, Ordering::Relaxed);
                self.executed_main_chunks
                    .fetch_add(chunk_count as usize, Ordering::Relaxed);
            }
            TERRAIN_PASS_PREPASS => {
                self.executed_prepass_calls
                    .fetch_add(calls, Ordering::Relaxed);
            }
            TERRAIN_PASS_SHADOW => {
                self.executed_shadow_calls
                    .fetch_add(calls, Ordering::Relaxed);
                self.executed_shadow_chunks
                    .fetch_add(chunk_count as usize, Ordering::Relaxed);
            }
            _ => {}
        }
    }
}

/// `Group(2)` 地形 Arena 绑定组布局（槽位表 + 顶点物理池 + 帧重基准 uniform）及空顶点缓冲布局。
#[derive(Resource, Clone)]
pub struct TerrainArenaLayouts {
    pub arena_group_layout: BindGroupLayoutDescriptor,
    pub empty_mesh_layout: MeshVertexBufferLayoutRef,
}

/// 按 `vertex_pool_id` 缓存的 `Group(2)` 绑定组（仅在池创建/销毁或槽位表/帧 uniform 重建时刷新）。
#[derive(Resource, Default)]
pub struct TerrainArenaBindGroups {
    pub generation: u64,
    pub by_vertex_pool: HashMap<u16, BindGroup>,
}

/// 自定义 `NonMesh` 地形管线缓存（按视图键缓存主通道、深度预通道、阴影通道管线）。
#[derive(Resource, Default)]
pub struct TerrainPipelineCache {
    pub main_pipelines: HashMap<MeshPipelineKey, CachedRenderPipelineId>,
    pub prepass_pipelines: HashMap<MeshPipelineKey, CachedRenderPipelineId>,
    pub shadow_pipelines: HashMap<MeshPipelineKey, CachedRenderPipelineId>,
}

fn create_empty_mesh_layout() -> MeshVertexBufferLayoutRef {
    let mut layouts = MeshVertexBufferLayouts::default();
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .get_mesh_vertex_buffer_layout(&mut layouts)
}

fn build_arena_group_layout() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor::new(
        "verdantor_terrain_arena_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::VERTEX_FRAGMENT,
            (
                // @binding(0): 地形区块槽位表 TerrainSlotGpu[]
                storage_buffer_read_only_sized(false, Some(TerrainSlotGpu::min_size())),
                // @binding(1): 物理大池 packed 16 B 顶点数据 vec4<u32>[]
                storage_buffer_read_only_sized(false, Some(std::num::NonZeroU64::new(16).unwrap())),
                // @binding(2): 帧级浮动原点锚点与重基准偏移 uniform（48 B）
                uniform_buffer::<TerrainFrameUniform>(false).visibility(ShaderStages::VERTEX),
            ),
        ),
    )
}

pub fn init_terrain_arena_layouts(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    arena: Res<SharedTerrainArena>,
) {
    let limits = render_device.limits();
    arena.with_bridge(|b| {
        b.apply_hardware_limits(
            limits.max_storage_buffer_binding_size,
            limits.max_buffer_size,
        );
    });
    commands.insert_resource(TerrainArenaLayouts {
        arena_group_layout: build_arena_group_layout(),
        empty_mesh_layout: create_empty_mesh_layout(),
    });
}

/// 在 `ExtractSchedule` 直接从 `WorldSyncState` 轻量记录与当前浮动原点提取可见地形区块及世界 AABB
/// （零每块 ECS `Entity`、零 `Transform`、零 `MeshAllocator`）。
pub fn extract_terrain_draws(
    sync: bevy::render::Extract<Option<Res<WorldSyncState>>>,
    cam_state: bevy::render::Extract<Option<Res<CameraState>>>,
    shared_mat: bevy::render::Extract<Option<Res<SharedTerrainMaterial>>>,
    mut extracted: ResMut<ExtractedTerrainDraws>,
) {
    extracted.chunks.clear();
    extracted.material_asset_id = shared_mat.as_deref().map(|m| m.0.id());

    let Some(sync) = sync.as_deref() else {
        return;
    };
    let anchor = cam_state
        .as_deref()
        .map_or_else(voxel::ChunkCoord::default, |c| c.anchor);
    sync.write_extracted_draws(anchor, &mut extracted.chunks);
}

/// 在 `ExtractSchedule` 同步窗口一次性提取主世界本帧 Arena 增量快照与当前浮动原点。
pub fn extract_arena_delta(
    arena: Res<SharedTerrainArena>,
    cam_state: bevy::render::Extract<Option<Res<CameraState>>>,
    mut out_delta: ResMut<ExtractedArenaDelta>,
) {
    let cam_anchor = cam_state.as_deref().map(|c| c.anchor);
    *out_delta = arena.with_bridge(|b| {
        if let Some(a) = cam_anchor {
            b.set_anchor(a);
        }
        b.drain_frame_delta()
    });
}

/// 在 `RenderSystems::PrepareMeshes`（严格早于 `QueueMeshes`）仅消费 `ExtractSchedule` 提取的本帧快照，
/// 刷新物理大池、槽位表与 `Group(2)` 绑定组，彻底消除与主世界 `N+1` 帧并发产生的错拍。
pub fn prepare_terrain_arena_pools(
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    pipeline_cache: Res<PipelineCache>,
    mut delta: ResMut<ExtractedArenaDelta>,
    layouts: Res<TerrainArenaLayouts>,
    mut gpu_pools: ResMut<TerrainGpuPools>,
    mut bind_groups: ResMut<TerrainArenaBindGroups>,
) {
    gpu_pools.sync_from_delta(&render_device, &render_queue, &mut delta);

    if bind_groups.generation == gpu_pools.bind_group_generation {
        return;
    }
    bind_groups.by_vertex_pool.clear();
    bind_groups.generation = gpu_pools.bind_group_generation;

    let (Some(slot_buf), Some(frame_buf)) = (
        gpu_pools.slot_buffer.as_ref(),
        gpu_pools.frame_uniform_buffer.as_ref(),
    ) else {
        return;
    };
    let layout = pipeline_cache.get_bind_group_layout(&layouts.arena_group_layout);
    for (pool_id, vbuf_opt) in gpu_pools.vertex_buffers.iter().enumerate() {
        let Some(vbuf) = vbuf_opt.as_ref() else {
            continue;
        };
        let label = format!("verdantor_terrain_arena_bg_{pool_id}");
        let bg = render_device.create_bind_group(
            Some(label.as_str()),
            &layout,
            &BindGroupEntries::sequential((
                slot_buf.as_entire_binding(),
                vbuf.as_entire_binding(),
                frame_buf.as_entire_binding(),
            )),
        );
        bind_groups.by_vertex_pool.insert(pool_id as u16, bg);
    }
}

#[derive(SystemParam)]
pub struct TerrainQueueRes<'w> {
    render_device: Res<'w, RenderDevice>,
    render_queue: Res<'w, RenderQueue>,
    pipeline_cache: Res<'w, PipelineCache>,
    mesh_pipeline: Res<'w, MeshPipeline>,
    prepass_pipeline: Res<'w, PrepassPipeline>,
    layouts: Res<'w, TerrainArenaLayouts>,
    material_layout: Res<'w, TerrainMaterialLayoutHolder>,
    view_key_cache: Res<'w, ViewKeyCache>,
    view_prepass_cache: Res<'w, ViewKeyPrepassCache>,
    light_key_cache: Res<'w, LightKeyCache>,
    prepared_materials: Res<'w, ErasedRenderAssets<PreparedMaterial>>,
    opaque_draw_fns: Res<'w, DrawFunctions<Opaque3d>>,
    prepass_draw_fns: Res<'w, DrawFunctions<Opaque3dPrepass>>,
    shadow_draw_fns: Res<'w, DrawFunctions<Shadow>>,
}

#[derive(SystemParam)]
pub struct TerrainQueueArenaState<'w> {
    gpu_pools: Res<'w, TerrainGpuPools>,
    bind_groups: Res<'w, TerrainArenaBindGroups>,
    indirect_state: ResMut<'w, TerrainIndirectState>,
    draw_table: ResMut<'w, TerrainViewDrawTable>,
}

#[derive(SystemParam)]
pub struct TerrainQueuePhases<'w> {
    opaque_phases: ResMut<'w, ViewBinnedRenderPhases<Opaque3d>>,
    prepass_phases: ResMut<'w, ViewBinnedRenderPhases<Opaque3dPrepass>>,
    shadow_phases: ResMut<'w, ViewBinnedRenderPhases<Shadow>>,
}

fn terrain_non_mesh_slabs() -> bevy::render::mesh::allocator::MeshSlabs {
    let slabs = MeshSlabId::default();
    bevy::render::mesh::allocator::MeshSlabs {
        vertex_slab_id: slabs,
        index_slab_id: Some(slabs),
        ..default()
    }
}

#[derive(SystemParam)]
pub struct TerrainQueueViews<'w, 's> {
    views: Query<'w, 's, (Entity, &'static ExtractedView), With<Camera3d>>,
    shadow_views:
        Query<'w, 's, (Entity, &'static ExtractedView, &'static LightEntity), With<ShadowView>>,
}

fn terrain_bin_uuid(
    vertex_pool: u16,
    index_pool: u16,
    index_is_u32: bool,
) -> bevy::asset::uuid::Uuid {
    bevy::asset::uuid::Uuid::from_u128(
        ((vertex_pool as u128) << 17) | ((index_pool as u128) << 1) | u128::from(index_is_u32),
    )
}

fn ensure_proxy_entities(proxies: &mut Vec<Entity>, needed: usize) {
    while proxies.len() < needed {
        let idx = proxies.len() as u32;
        proxies.push(Entity::from_raw_u32(0x4000_0000 | idx).unwrap());
    }
}

/// 为主通道 `MeshPipelineKey` 显式写入 `PrimitiveTopology::TriangleList`（Bevy 0.20.1 零位为 `PointList`）。
#[inline]
#[must_use]
pub fn terrain_main_pipeline_key(view_key: MeshPipelineKey) -> MeshPipelineKey {
    view_key
        | MeshPipelineKey::from_primitive_topology_and_strip_index(
            PrimitiveTopology::TriangleList,
            None,
        )
}

/// 在 `RenderSystems::QueueMeshes` 对主相机与 4 级 CSM 分别执行视锥剔除、打包间接绘制缓冲并注册 `NonMesh` 桶。
pub fn queue_terrain_arena_non_mesh(
    extracted: Res<ExtractedTerrainDraws>,
    mut arena_state: TerrainQueueArenaState,
    res: TerrainQueueRes,
    mut phases: TerrainQueuePhases,
    views: TerrainQueueViews,
    mut pipelines: ResMut<TerrainPipelineCache>,
    mut proxy_entities: Local<Vec<Entity>>,
) {
    // 每帧先清理上一帧注册的旧 NonMesh 代理项。
    for phase in phases.opaque_phases.values_mut() {
        for &proxy in &proxy_entities {
            phase.remove(MainEntity::from(proxy));
        }
    }
    for phase in phases.prepass_phases.values_mut() {
        for &proxy in &proxy_entities {
            phase.remove(MainEntity::from(proxy));
        }
    }
    for phase in phases.shadow_phases.values_mut() {
        for &proxy in &proxy_entities {
            phase.remove(MainEntity::from(proxy));
        }
    }

    let supports_mdi = supports_arena_mdi(res.render_device.features());
    arena_state.draw_table.clear(supports_mdi);

    if extracted.chunks.is_empty() || arena_state.gpu_pools.slot_buffer.is_none() {
        return;
    }
    let Some(ref mat_layout) = res.material_layout.layout else {
        return;
    };

    let main_draw_fn = res.opaque_draw_fns.read().id::<DrawTerrainArenaOpaque>();
    let prepass_draw_fn = res.prepass_draw_fns.read().id::<DrawTerrainArenaPrepass>();
    let shadow_draw_fn = res.shadow_draw_fns.read().id::<DrawTerrainArenaShadow>();

    let shader_main = res.material_layout.main_shader.clone();
    let shader_prepass = res.material_layout.prepass_shader.clone();
    let material_bind_group_index = extracted
        .material_asset_id
        .and_then(|id| res.prepared_materials.get(id.untyped()))
        .map(|m| m.binding.group.0);

    let mut all_args = Vec::with_capacity(extracted.chunks.len() * 2);

    // 1. 主不透明通道与 DepthPrepass：每个相机只裁剪一次，共享同一份可见桶与间接缓冲区间。
    for (_view_entity, extracted_view) in &views.views {
        let rve = extracted_view.retained_view_entity;
        let frustum = ViewFrustumPlanes::from_extracted_view(extracted_view, false);
        let batches = cull_chunks_for_view(&extracted.chunks, &frustum, false, &mut all_args);
        let ready_batches: Vec<TerrainIndirectBatch> = batches
            .into_iter()
            .filter(|b| {
                arena_state
                    .bind_groups
                    .by_vertex_pool
                    .contains_key(&b.vertex_pool)
                    && arena_state
                        .gpu_pools
                        .index_buffers
                        .get(b.index_pool as usize)
                        .and_then(Option::as_ref)
                        .is_some()
            })
            .collect();
        if ready_batches.is_empty() {
            continue;
        }
        ensure_proxy_entities(&mut proxy_entities, ready_batches.len());

        if let Some(mat_group_idx) = material_bind_group_index
            && let Some(view_key) = res.view_key_cache.get(&rve)
            && let Some(opaque_phase) = phases.opaque_phases.get_mut(&rve)
        {
            let main_key = terrain_main_pipeline_key(*view_key);
            let pipe_id = match pipelines.main_pipelines.get(&main_key).copied() {
                Some(id) => Some(id),
                None => build_main_pipeline_descriptor(
                    &res.mesh_pipeline,
                    &res.layouts.empty_mesh_layout,
                    &res.layouts.arena_group_layout,
                    mat_layout,
                    main_key,
                    shader_main.clone(),
                )
                .map(|desc| {
                    let id = res.pipeline_cache.queue_render_pipeline(desc);
                    pipelines.main_pipelines.insert(main_key, id);
                    id
                }),
            };
            if let Some(pipe_id) = pipe_id {
                for (batch_idx, batch) in ready_batches.iter().enumerate() {
                    let proxy = proxy_entities[batch_idx];
                    opaque_phase.add(
                        Opaque3dBatchSetKey {
                            pipeline: pipe_id,
                            draw_function: main_draw_fn,
                            material_bind_group_index: Some(mat_group_idx),
                            slabs: terrain_non_mesh_slabs(),
                            lightmap_slab: None,
                        },
                        Opaque3dBinKey {
                            asset_id: UntypedAssetId::Uuid {
                                type_id: std::any::TypeId::of::<TerrainMaterial>(),
                                uuid: terrain_bin_uuid(
                                    batch.vertex_pool,
                                    batch.index_pool,
                                    batch.index_is_u32,
                                ),
                            },
                        },
                        (proxy, MainEntity::from(proxy)),
                        InputUniformIndex(batch_idx as u32),
                        BinnedRenderPhaseType::NonMesh,
                    );
                }
            }
        }

        if let Some(prepass_key) = res.view_prepass_cache.get(&rve)
            && let Some(prepass_phase) = phases.prepass_phases.get_mut(&rve)
        {
            let pipe_id = *pipelines
                .prepass_pipelines
                .entry(*prepass_key)
                .or_insert_with(|| {
                    let desc = build_prepass_pipeline_descriptor(
                        &res.prepass_pipeline,
                        &res.layouts.arena_group_layout,
                        *prepass_key,
                        shader_prepass.clone(),
                    );
                    res.pipeline_cache.queue_render_pipeline(desc)
                });
            for (batch_idx, batch) in ready_batches.iter().enumerate() {
                let proxy = proxy_entities[batch_idx];
                prepass_phase.add(
                    OpaqueNoLightmap3dBatchSetKey {
                        pipeline: pipe_id,
                        draw_function: prepass_draw_fn,
                        material_bind_group_index: None,
                        slabs: terrain_non_mesh_slabs(),
                    },
                    OpaqueNoLightmap3dBinKey {
                        asset_id: UntypedAssetId::Uuid {
                            type_id: std::any::TypeId::of::<TerrainMaterial>(),
                            uuid: terrain_bin_uuid(
                                batch.vertex_pool,
                                batch.index_pool,
                                batch.index_is_u32,
                            ),
                        },
                    },
                    (proxy, MainEntity::from(proxy)),
                    InputUniformIndex(batch_idx as u32),
                    BinnedRenderPhaseType::NonMesh,
                );
            }
        }

        for (batch_idx, batch) in ready_batches.into_iter().enumerate() {
            arena_state
                .draw_table
                .by_view_batch
                .insert((rve, batch_idx as u32), batch);
        }
    }

    // 2. 4 级 CSM 定向阴影视图：各自独立正交视锥裁剪（skip_near = true 保留太阳侧遮挡体）并过滤 casts_shadow。
    for (_sv_entity, extracted_light_view, _light_entity) in &views.shadow_views {
        let rve = extracted_light_view.retained_view_entity;
        let Some(light_key) = res.light_key_cache.get(&rve) else {
            continue;
        };
        let Some(shadow_phase) = phases.shadow_phases.get_mut(&rve) else {
            continue;
        };
        let frustum = ViewFrustumPlanes::from_extracted_view(extracted_light_view, true);
        let batches = cull_chunks_for_view(&extracted.chunks, &frustum, true, &mut all_args);
        let ready_batches: Vec<TerrainIndirectBatch> = batches
            .into_iter()
            .filter(|b| {
                arena_state
                    .bind_groups
                    .by_vertex_pool
                    .contains_key(&b.vertex_pool)
                    && arena_state
                        .gpu_pools
                        .index_buffers
                        .get(b.index_pool as usize)
                        .and_then(Option::as_ref)
                        .is_some()
            })
            .collect();
        if ready_batches.is_empty() {
            continue;
        }
        ensure_proxy_entities(&mut proxy_entities, ready_batches.len());

        let pipe_id = *pipelines
            .shadow_pipelines
            .entry(*light_key)
            .or_insert_with(|| {
                let desc = build_prepass_pipeline_descriptor(
                    &res.prepass_pipeline,
                    &res.layouts.arena_group_layout,
                    *light_key,
                    shader_prepass.clone(),
                );
                res.pipeline_cache.queue_render_pipeline(desc)
            });

        for (batch_idx, batch) in ready_batches.into_iter().enumerate() {
            let proxy = proxy_entities[batch_idx];
            shadow_phase.add(
                ShadowBatchSetKey {
                    pipeline: pipe_id,
                    draw_function: shadow_draw_fn,
                    material_bind_group_index: None,
                    slabs: terrain_non_mesh_slabs(),
                },
                ShadowBinKey {
                    asset_id: UntypedAssetId::Uuid {
                        type_id: std::any::TypeId::of::<TerrainMaterial>(),
                        uuid: terrain_bin_uuid(
                            batch.vertex_pool,
                            batch.index_pool,
                            batch.index_is_u32,
                        ),
                    },
                },
                (proxy, MainEntity::from(proxy)),
                InputUniformIndex(batch_idx as u32),
                BinnedRenderPhaseType::NonMesh,
            );
            arena_state
                .draw_table
                .by_view_batch
                .insert((rve, batch_idx as u32), batch);
        }
    }

    if supports_mdi {
        arena_state
            .indirect_state
            .upload(&res.render_device, &res.render_queue, &all_args);
    } else {
        arena_state.draw_table.fallback_args = all_args;
    }
}

/// 缓存地形扩展材质 `BindGroupLayoutDescriptor` 与着色器句柄供 `NonMesh` 管线共享。
#[derive(Resource, Default)]
pub struct TerrainMaterialLayoutHolder {
    pub layout: Option<BindGroupLayoutDescriptor>,
    pub main_shader: Handle<Shader>,
    pub prepass_shader: Handle<Shader>,
}

fn build_main_pipeline_descriptor(
    mesh_pipeline: &MeshPipeline,
    empty_mesh_layout: &MeshVertexBufferLayoutRef,
    arena_layout: &BindGroupLayoutDescriptor,
    material_layout: &BindGroupLayoutDescriptor,
    key: MeshPipelineKey,
    shader: Handle<Shader>,
) -> Option<RenderPipelineDescriptor> {
    let key = terrain_main_pipeline_key(key);
    // 直接复用 Bevy MeshPipeline::specialize 作为单一权威来源生成全部视图布局与宏定义，
    // 确保 @group(0)/@group(1) 与全部渲染特性（色调映射、雾效、IBL、TAA、SSAO、PCSS 等）严格一致。
    let mut desc = match mesh_pipeline.specialize(key, empty_mesh_layout) {
        Ok(desc) => desc,
        Err(err) => {
            error!("构建地形 Arena 主通道管线描述符失败: {err:?}");
            return None;
        }
    };
    desc.label = Some("verdantor_terrain_arena_main_pipeline".into());
    desc.layout[2] = arena_layout.clone();
    desc.layout.push(material_layout.clone());
    desc.primitive.topology = PrimitiveTopology::TriangleList;
    desc.vertex.shader = shader.clone();
    desc.vertex.buffers.clear();
    desc.vertex.shader_defs.push("TERRAIN_ARENA_PULLING".into());
    desc.vertex
        .shader_defs
        .push(ShaderDefVal::UInt("MATERIAL_BIND_GROUP".into(), 3));
    if let Some(fragment) = desc.fragment.as_mut() {
        fragment.shader = shader;
        fragment.shader_defs.push("TERRAIN_ARENA_PULLING".into());
        fragment
            .shader_defs
            .push(ShaderDefVal::UInt("MATERIAL_BIND_GROUP".into(), 3));
    }
    Some(desc)
}

fn prepass_pipeline_shader_defs(
    key: MeshPipelineKey,
    depth_clip_control_supported: bool,
    binding_arrays_are_usable: bool,
    metadata_use_uniform_buffers: bool,
) -> (Vec<ShaderDefVal>, bool, bool) {
    let mut shader_defs = Vec::new();
    shader_defs.push("TERRAIN_ARENA_PULLING".into());
    shader_defs.push("PREPASS_PIPELINE".into());
    shader_defs.push(ShaderDefVal::UInt("MATERIAL_BIND_GROUP".into(), 3));

    let view_projection = key.intersection(MeshPipelineKey::VIEW_PROJECTION_RESERVED_BITS);
    if view_projection == MeshPipelineKey::VIEW_PROJECTION_NONSTANDARD {
        shader_defs.push("VIEW_PROJECTION_NONSTANDARD".into());
    } else if view_projection == MeshPipelineKey::VIEW_PROJECTION_PERSPECTIVE {
        shader_defs.push("VIEW_PROJECTION_PERSPECTIVE".into());
    } else if view_projection == MeshPipelineKey::VIEW_PROJECTION_ORTHOGRAPHIC {
        shader_defs.push("VIEW_PROJECTION_ORTHOGRAPHIC".into());
    }
    if key.contains(MeshPipelineKey::DEPTH_PREPASS) {
        shader_defs.push("DEPTH_PREPASS".into());
    }
    if key.contains(MeshPipelineKey::NORMAL_PREPASS) {
        shader_defs.push("NORMAL_PREPASS".into());
    }
    if key.intersects(MeshPipelineKey::NORMAL_PREPASS | MeshPipelineKey::DEFERRED_PREPASS) {
        shader_defs.push("NORMAL_PREPASS_OR_DEFERRED_PREPASS".into());
    }
    if key.contains(MeshPipelineKey::MOTION_VECTOR_PREPASS) {
        shader_defs.push("MOTION_VECTOR_PREPASS".into());
    }
    if key.intersects(MeshPipelineKey::MOTION_VECTOR_PREPASS | MeshPipelineKey::DEFERRED_PREPASS) {
        shader_defs.push("MOTION_VECTOR_PREPASS_OR_DEFERRED_PREPASS".into());
    }
    if key.contains(MeshPipelineKey::DEFERRED_PREPASS) {
        shader_defs.push("DEFERRED_PREPASS".into());
    }
    if binding_arrays_are_usable {
        shader_defs.push("MULTIPLE_LIGHTMAPS_IN_ARRAY".into());
    }
    if metadata_use_uniform_buffers {
        shader_defs.push("METADATA_USE_UNIFORM_BUFFERS".into());
    }
    let emulate_unclipped =
        key.contains(MeshPipelineKey::UNCLIPPED_DEPTH_ORTHO) && !depth_clip_control_supported;
    if emulate_unclipped {
        shader_defs.push("UNCLIPPED_DEPTH_ORTHO_EMULATION".into());
    }
    let fragment_required = emulate_unclipped
        || key.intersects(
            MeshPipelineKey::NORMAL_PREPASS
                | MeshPipelineKey::MOTION_VECTOR_PREPASS
                | MeshPipelineKey::DEFERRED_PREPASS,
        );
    if fragment_required {
        shader_defs.push("PREPASS_FRAGMENT".into());
    }
    let unclipped_depth =
        key.contains(MeshPipelineKey::UNCLIPPED_DEPTH_ORTHO) && depth_clip_control_supported;
    (shader_defs, unclipped_depth, fragment_required)
}

fn build_prepass_pipeline_descriptor(
    prepass_pipeline: &PrepassPipeline,
    arena_layout: &BindGroupLayoutDescriptor,
    key: MeshPipelineKey,
    shader: Handle<Shader>,
) -> RenderPipelineDescriptor {
    let (shader_defs, unclipped_depth, fragment_required) = prepass_pipeline_shader_defs(
        key,
        prepass_pipeline.depth_clip_control_supported,
        prepass_pipeline.binding_arrays_are_usable,
        prepass_pipeline.metadata_use_uniform_buffers,
    );
    let view_layout = if key.contains(MeshPipelineKey::MOTION_VECTOR_PREPASS) {
        prepass_pipeline.view_layout_motion_vectors.clone()
    } else {
        prepass_pipeline.view_layout_no_motion_vectors.clone()
    };

    let mut targets = bevy::core_pipeline::prepass::prepass_target_descriptors(
        key.contains(MeshPipelineKey::NORMAL_PREPASS),
        key.contains(MeshPipelineKey::MOTION_VECTOR_PREPASS),
        key.contains(MeshPipelineKey::DEFERRED_PREPASS),
    );
    if targets.iter().all(Option::is_none) {
        targets.clear();
    }
    let fragment = (fragment_required || !targets.is_empty()).then(|| FragmentState {
        shader: shader.clone(),
        shader_defs: shader_defs.clone(),
        targets,
        ..default()
    });

    RenderPipelineDescriptor {
        label: Some("verdantor_terrain_arena_prepass_pipeline".into()),
        layout: vec![
            view_layout,
            prepass_pipeline.empty_layout.clone(),
            arena_layout.clone(),
        ],
        vertex: VertexState {
            shader,
            shader_defs,
            buffers: Vec::new(),
            ..default()
        },
        fragment,
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleList,
            cull_mode: Some(bevy::render::render_resource::Face::Back),
            unclipped_depth,
            ..default()
        },
        depth_stencil: Some(DepthStencilState {
            format: bevy::core_pipeline::core_3d::CORE_3D_DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(CompareFunction::GreaterEqual),
            stencil: StencilState {
                front: StencilFaceState::IGNORE,
                back: StencilFaceState::IGNORE,
                read_mask: 0,
                write_mask: 0,
            },
            bias: DepthBiasState::default(),
        }),
        multisample: MultisampleState {
            count: key.msaa_samples(),
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        ..default()
    }
}

/// 绑定 `Group(2)` 地形 Arena 与对应索引大池并发射单次 `multi_draw_indexed_indirect`（无双特性时回退 `draw_indexed`），
/// 仅在真实发出绘制命令后向 [`TerrainViewDrawTable`] 原子记账。
pub struct DrawTerrainArenaPool<const PASS_KIND: u8>;
impl<P: PhaseItem, const PASS_KIND: u8> RenderCommand<P> for DrawTerrainArenaPool<PASS_KIND> {
    type Param = (
        SRes<TerrainGpuPools>,
        SRes<TerrainArenaBindGroups>,
        SRes<TerrainIndirectState>,
        SRes<TerrainViewDrawTable>,
    );
    type ViewQuery = Read<ExtractedView>;
    type ItemQuery = ();

    #[inline]
    fn render<'w>(
        item: &P,
        view: &ExtractedView,
        _entity: Option<()>,
        (gpu_pools, bind_groups, indirect_state, draw_table): SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let batch_idx = item.main_entity().id().index_u32() & 0x3FFF_FFFF;
        let table = draw_table.into_inner();
        let Some(batch) = table
            .by_view_batch
            .get(&(view.retained_view_entity, batch_idx))
        else {
            return RenderCommandResult::Skip;
        };
        let Some(bg) = bind_groups
            .into_inner()
            .by_vertex_pool
            .get(&batch.vertex_pool)
        else {
            return RenderCommandResult::Skip;
        };
        let Some(ibuf) = gpu_pools
            .into_inner()
            .index_buffers
            .get(batch.index_pool as usize)
            .and_then(Option::as_ref)
        else {
            return RenderCommandResult::Skip;
        };

        let fmt = if batch.index_is_u32 {
            IndexFormat::Uint32
        } else {
            IndexFormat::Uint16
        };
        if table.supports_mdi {
            let Some(indirect_buf) = indirect_state.into_inner().buffer.as_ref() else {
                return RenderCommandResult::Skip;
            };
            pass.set_bind_group(2, bg, &[]);
            pass.set_index_buffer(ibuf.slice(..), fmt);
            pass.multi_draw_indexed_indirect(indirect_buf, batch.indirect_offset, batch.draw_count);
        } else {
            pass.set_bind_group(2, bg, &[]);
            pass.set_index_buffer(ibuf.slice(..), fmt);
            for args in &table.fallback_args[batch.fallback_range.clone()] {
                pass.draw_indexed(
                    args.first_index..(args.first_index + args.index_count),
                    args.base_vertex,
                    args.first_instance..(args.first_instance + args.instance_count),
                );
            }
        }
        table.record_executed_batch(PASS_KIND, batch.draw_count);
        RenderCommandResult::Success
    }
}

pub type DrawTerrainArenaOpaque = (
    SetItemPipeline,
    bevy::pbr::SetMeshViewBindGroup<0>,
    bevy::pbr::SetMeshViewBindingArrayBindGroup<1>,
    SetTerrainMaterialBindGroup<3>,
    DrawTerrainArenaPool<TERRAIN_PASS_OPAQUE>,
);

pub type DrawTerrainArenaPrepass = (
    SetItemPipeline,
    bevy::pbr::SetPrepassViewBindGroup<0>,
    bevy::pbr::SetPrepassViewEmptyBindGroup<1>,
    DrawTerrainArenaPool<TERRAIN_PASS_PREPASS>,
);

pub type DrawTerrainArenaShadow = (
    SetItemPipeline,
    bevy::pbr::SetPrepassViewBindGroup<0>,
    bevy::pbr::SetPrepassViewEmptyBindGroup<1>,
    DrawTerrainArenaPool<TERRAIN_PASS_SHADOW>,
);

/// 为主不透明 `NonMesh` 地形绘制绑定全局唯一的 `TerrainMaterial` 绑定组（`@group(3)`）。
pub struct SetTerrainMaterialBindGroup<const I: usize>;
impl<P: PhaseItem, const I: usize> RenderCommand<P> for SetTerrainMaterialBindGroup<I> {
    type Param = (
        SRes<ExtractedTerrainDraws>,
        SRes<ErasedRenderAssets<PreparedMaterial>>,
        SRes<bevy::render::material_bind_groups::MaterialBindGroupAllocators>,
    );
    type ViewQuery = ();
    type ItemQuery = ();

    #[inline]
    fn render<'w>(
        _item: &P,
        _view: (),
        _entity: Option<()>,
        (extracted, materials, allocators): SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let Some(mat_id) = extracted.into_inner().material_asset_id else {
            return RenderCommandResult::Skip;
        };
        let untyped = mat_id.untyped();
        let Some(allocator) = allocators.into_inner().get(&untyped.type_id()) else {
            return RenderCommandResult::Skip;
        };
        let Some(mat) = materials.into_inner().get(untyped) else {
            return RenderCommandResult::Skip;
        };
        let Some(slab) = allocator.get(mat.binding.group) else {
            return RenderCommandResult::Skip;
        };
        let Some(bind_group) = slab.bind_group() else {
            return RenderCommandResult::Skip;
        };
        pass.set_bind_group(I, bind_group, &[]);
        RenderCommandResult::Success
    }
}

/// 在 `RenderStartup` 从 `ExtendedMaterial<StandardMaterial, TerrainExtension>` 构建 `@group(3)` 布局描述符。
pub fn init_terrain_material_layout_holder(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    asset_server: Res<AssetServer>,
) {
    use bevy::render::render_resource::AsBindGroup;
    let layout = TerrainMaterial::bind_group_layout_descriptor(&render_device);
    let main_shader = terrain_shader_handle(&asset_server);
    let prepass_shader = terrain_prepass_shader_handle(&asset_server);
    commands.insert_resource(TerrainMaterialLayoutHolder {
        layout: Some(layout),
        main_shader,
        prepass_shader,
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::render::render_resource::BindGroupLayoutEntry;

    fn has_bool_def(defs: &[ShaderDefVal], name: &str) -> bool {
        defs.iter()
            .any(|d| matches!(d, ShaderDefVal::Bool(n, true) if n.as_ref() == name))
    }

    #[test]
    fn terrain_main_pipeline_key_enforces_triangle_list_topology() {
        // Bevy 0.20.1 默认零位是 PointList；主通道键必须显式设为 TriangleList。
        assert_eq!(
            MeshPipelineKey::NONE.primitive_topology(),
            PrimitiveTopology::PointList
        );
        let key = terrain_main_pipeline_key(
            MeshPipelineKey::DEPTH_PREPASS | MeshPipelineKey::VIEW_PROJECTION_PERSPECTIVE,
        );
        assert_eq!(key.primitive_topology(), PrimitiveTopology::TriangleList);
        assert!(key.contains(MeshPipelineKey::DEPTH_PREPASS));
        assert!(key.contains(MeshPipelineKey::VIEW_PROJECTION_PERSPECTIVE));
    }

    #[test]
    fn arena_group_layout_has_slot_vertex_and_frame_uniform_bindings() {
        let layout = build_arena_group_layout();
        let entries: &[BindGroupLayoutEntry] = &layout.entries;
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].binding, 0);
        assert_eq!(entries[1].binding, 1);
        assert_eq!(entries[2].binding, 2);
        assert_eq!(entries[2].visibility, ShaderStages::VERTEX);
    }

    #[test]
    fn frustum_culling_filters_offscreen_and_shadow_non_casters_and_groups_mdi_buckets() {
        // 构造正交 Reverse-Z 投影（x,y in [-10, 10]，z = -20 -> 0.0 远平面，z = -2 -> 1.0 近平面）。
        let proj = Mat4::from_cols(
            Vec4::new(0.1, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 0.1, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 1.0 / 18.0, 0.0),
            Vec4::new(0.0, 0.0, 20.0 / 18.0, 1.0),
        );
        let cam_frustum = ViewFrustumPlanes::from_clip_from_world(proj, false);
        let shadow_frustum = ViewFrustumPlanes::from_clip_from_world(proj, true);

        let make_chunk =
            |slot_id: u32, vp: u16, ip: u16, is_u32: bool, shadow: bool, min: Vec3, max: Vec3| {
                TerrainChunkInfo {
                    slot_id,
                    vertex_pool: vp,
                    index_pool: ip,
                    first_index: slot_id * 6,
                    index_count: 6,
                    index_is_u32: is_u32,
                    casts_shadow: shadow,
                    world_min: min,
                    world_max: max,
                }
            };

        let chunks = vec![
            // 可见、投射阴影、pool(0,0) u16
            make_chunk(
                0,
                0,
                0,
                false,
                true,
                Vec3::new(-2.0, -2.0, -10.0),
                Vec3::new(2.0, 2.0, -8.0),
            ),
            // 可见、地下无天光不投射阴影、pool(0,0) u16
            make_chunk(
                1,
                0,
                0,
                false,
                false,
                Vec3::new(1.0, 1.0, -12.0),
                Vec3::new(3.0, 3.0, -10.0),
            ),
            // 可见、pool(0,0) u32
            make_chunk(
                2,
                0,
                0,
                true,
                true,
                Vec3::new(-1.0, -1.0, -14.0),
                Vec3::new(1.0, 1.0, -12.0),
            ),
            // 相机近平面前方（z = +5）：相机裁剪剔除，阴影级联 skip_near=true 保留！
            make_chunk(
                3,
                0,
                0,
                false,
                true,
                Vec3::new(-1.0, -1.0, 4.0),
                Vec3::new(1.0, 1.0, 6.0),
            ),
            // 侧面完全出界（x = 50）：相机与阴影均剔除。
            make_chunk(
                4,
                0,
                0,
                false,
                true,
                Vec3::new(50.0, 0.0, -10.0),
                Vec3::new(52.0, 2.0, -8.0),
            ),
        ];

        let mut args = Vec::new();
        let cam_batches = cull_chunks_for_view(&chunks, &cam_frustum, false, &mut args);
        assert_eq!(
            cam_batches.len(),
            2,
            "应按 (vp, ip, is_u32) 分为 u16 与 u32 两桶"
        );
        assert_eq!(
            (cam_batches[0].index_is_u32, cam_batches[0].draw_count),
            (false, 2)
        );
        assert_eq!(cam_batches[0].indirect_offset, 0);
        assert_eq!(
            (cam_batches[1].index_is_u32, cam_batches[1].draw_count),
            (true, 1)
        );
        assert_eq!(cam_batches[1].indirect_offset, 40);

        let shadow_batches = cull_chunks_for_view(&chunks, &shadow_frustum, true, &mut args);
        assert_eq!(shadow_batches.len(), 2);
        // u16 桶保留 slot 0 与近平面前方遮挡体 slot 3，排除无阴影 slot 1 与出界 slot 4。
        assert_eq!(shadow_batches[0].draw_count, 2);
        let shadow_u16_slots: Vec<u32> = args[shadow_batches[0].fallback_range.clone()]
            .iter()
            .map(|a| a.first_instance)
            .collect();
        assert_eq!(shadow_u16_slots, vec![0, 3]);
        assert_eq!(shadow_batches[1].draw_count, 1);
        assert_eq!(
            args[shadow_batches[1].fallback_range.start].first_instance,
            2
        );

        // 验证 20 B 间接参数小端编码。
        let mut encoded = Vec::new();
        args[0].encode_into(&mut encoded);
        assert_eq!(encoded.len(), DRAW_INDEXED_INDIRECT_ARGS_BYTES);
        assert_eq!(u32::from_le_bytes(encoded[0..4].try_into().unwrap()), 6);
        assert_eq!(u32::from_le_bytes(encoded[4..8].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(encoded[8..12].try_into().unwrap()), 0);
        assert_eq!(i32::from_le_bytes(encoded[12..16].try_into().unwrap()), 0);
        assert_eq!(u32::from_le_bytes(encoded[16..20].try_into().unwrap()), 0);
    }

    #[test]
    fn prepass_shader_defs_cover_depth_shadow_normal_and_motion_vectors() {
        let (defs, unclipped, frag) = prepass_pipeline_shader_defs(
            MeshPipelineKey::DEPTH_PREPASS
                | MeshPipelineKey::UNCLIPPED_DEPTH_ORTHO
                | MeshPipelineKey::VIEW_PROJECTION_ORTHOGRAPHIC,
            true,
            false,
            false,
        );
        assert!(unclipped);
        assert!(!frag);
        assert!(has_bool_def(&defs, "TERRAIN_ARENA_PULLING"));
        assert!(has_bool_def(&defs, "PREPASS_PIPELINE"));
        assert!(has_bool_def(&defs, "DEPTH_PREPASS"));
        assert!(has_bool_def(&defs, "VIEW_PROJECTION_ORTHOGRAPHIC"));
        assert!(!has_bool_def(&defs, "PREPASS_FRAGMENT"));

        let (defs, unclipped, frag) = prepass_pipeline_shader_defs(
            MeshPipelineKey::DEPTH_PREPASS | MeshPipelineKey::UNCLIPPED_DEPTH_ORTHO,
            false,
            false,
            false,
        );
        assert!(!unclipped);
        assert!(frag);
        assert!(has_bool_def(&defs, "UNCLIPPED_DEPTH_ORTHO_EMULATION"));
        assert!(has_bool_def(&defs, "PREPASS_FRAGMENT"));

        let (defs, _, frag) = prepass_pipeline_shader_defs(
            MeshPipelineKey::DEPTH_PREPASS
                | MeshPipelineKey::NORMAL_PREPASS
                | MeshPipelineKey::MOTION_VECTOR_PREPASS
                | MeshPipelineKey::VIEW_PROJECTION_PERSPECTIVE,
            true,
            true,
            true,
        );
        assert!(frag);
        assert!(has_bool_def(&defs, "NORMAL_PREPASS"));
        assert!(has_bool_def(&defs, "NORMAL_PREPASS_OR_DEFERRED_PREPASS"));
        assert!(has_bool_def(&defs, "MOTION_VECTOR_PREPASS"));
        assert!(has_bool_def(
            &defs,
            "MOTION_VECTOR_PREPASS_OR_DEFERRED_PREPASS"
        ));
        assert!(has_bool_def(&defs, "PREPASS_FRAGMENT"));
        assert!(has_bool_def(&defs, "VIEW_PROJECTION_PERSPECTIVE"));
        assert!(has_bool_def(&defs, "MULTIPLE_LIGHTMAPS_IN_ARRAY"));
        assert!(has_bool_def(&defs, "METADATA_USE_UNIFORM_BUFFERS"));
    }

    #[test]
    fn supports_arena_mdi_requires_both_indirect_count_and_first_instance() {
        assert!(!supports_arena_mdi(WgpuFeatures::empty()));
        assert!(!supports_arena_mdi(WgpuFeatures::MULTI_DRAW_INDIRECT_COUNT));
        assert!(!supports_arena_mdi(WgpuFeatures::INDIRECT_FIRST_INSTANCE));
        assert!(supports_arena_mdi(
            WgpuFeatures::MULTI_DRAW_INDIRECT_COUNT | WgpuFeatures::INDIRECT_FIRST_INSTANCE
        ));
    }

    #[test]
    fn executed_draw_counters_only_advance_after_draw_and_reset_on_clear() {
        let mut table = TerrainViewDrawTable::default();
        table.clear(true);
        assert_eq!(table.executed_main_calls.load(Ordering::Relaxed), 0);
        assert_eq!(table.executed_main_bins.load(Ordering::Relaxed), 0);
        assert_eq!(table.executed_shadow_calls.load(Ordering::Relaxed), 0);

        table.record_executed_batch(TERRAIN_PASS_OPAQUE, 42);
        table.record_executed_batch(TERRAIN_PASS_PREPASS, 42);
        table.record_executed_batch(TERRAIN_PASS_SHADOW, 17);
        assert_eq!(table.executed_main_calls.load(Ordering::Relaxed), 1);
        assert_eq!(table.executed_main_bins.load(Ordering::Relaxed), 1);
        assert_eq!(table.executed_main_chunks.load(Ordering::Relaxed), 42);
        assert_eq!(table.executed_prepass_calls.load(Ordering::Relaxed), 1);
        assert_eq!(table.executed_shadow_calls.load(Ordering::Relaxed), 1);
        assert_eq!(table.executed_shadow_chunks.load(Ordering::Relaxed), 17);

        table.clear(false);
        assert_eq!(table.executed_main_calls.load(Ordering::Relaxed), 0);
        assert_eq!(table.executed_main_bins.load(Ordering::Relaxed), 0);
        assert_eq!(table.executed_shadow_calls.load(Ordering::Relaxed), 0);
        table.record_executed_batch(TERRAIN_PASS_OPAQUE, 5);
        table.record_executed_batch(TERRAIN_PASS_SHADOW, 3);
        assert_eq!(table.executed_main_calls.load(Ordering::Relaxed), 5);
        assert_eq!(table.executed_main_bins.load(Ordering::Relaxed), 1);
        assert_eq!(table.executed_shadow_calls.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn extract_terrain_draws_and_arena_delta_stay_synchronized_across_rebase() {
        use bevy::render::{ExtractSchedule, MainWorld};
        use mesher::{SurfaceGeometry, SurfaceVertex};
        use voxel::{ChunkCoord, NaturalId};
        use world::LodCoord;

        let mut main_world = World::new();
        let baseline_entities = main_world.entities().len();
        let arena = SharedTerrainArena::default();
        let mut sync = WorldSyncState::new(false);
        let anchor = ChunkCoord::new(50_000_000, 0, -50_000_000);
        let mut cam_state = CameraState::new(false);
        cam_state.anchor = anchor;

        let geom_lit = std::sync::Arc::new(SurfaceGeometry {
            vertices: vec![
                SurfaceVertex {
                    position: [1.0, 1.0, 1.0],
                    normal: [0.0, 1.0, 0.0],
                    materials: [NaturalId(1), NaturalId(0), NaturalId(0), NaturalId(0)],
                    weights: [1.0, 0.0, 0.0, 0.0],
                },
                SurfaceVertex {
                    position: [2.0, 1.0, 1.0],
                    normal: [0.0, 1.0, 0.0],
                    materials: [NaturalId(1), NaturalId(0), NaturalId(0), NaturalId(0)],
                    weights: [1.0, 0.0, 0.0, 0.0],
                },
                SurfaceVertex {
                    position: [1.0, 1.0, 2.0],
                    normal: [0.0, 1.0, 0.0],
                    materials: [NaturalId(1), NaturalId(0), NaturalId(0), NaturalId(0)],
                    weights: [1.0, 0.0, 0.0, 0.0],
                },
            ],
            indices: vec![0, 1, 2],
            enclosed_underground: false,
        });
        let geom_dark = std::sync::Arc::new(SurfaceGeometry {
            enclosed_underground: true,
            ..(*geom_lit).clone()
        });
        let c_lit = LodCoord::l0(anchor);
        let c_dark = LodCoord::new(1, ChunkCoord::new(anchor.x >> 1, -2, anchor.z >> 1));
        sync.install_meshes_immediately_for_test(&[(c_lit, geom_lit), (c_dark, geom_dark)], &arena);
        assert_eq!(main_world.entities().len(), baseline_entities);

        main_world.insert_resource(arena.clone());
        main_world.insert_resource(sync);
        main_world.insert_resource(cam_state);

        let mut mw = MainWorld::default();
        *mw = main_world;
        let mut render_world = World::new();
        render_world.insert_resource(mw);
        render_world.insert_resource(arena);
        render_world.init_resource::<ExtractedTerrainDraws>();
        render_world.init_resource::<ExtractedArenaDelta>();

        let mut extract_sched = Schedule::new(ExtractSchedule);
        extract_sched.add_systems((extract_arena_delta, extract_terrain_draws));
        extract_sched.run(&mut render_world);

        let extracted = render_world.resource::<ExtractedTerrainDraws>();
        let delta = render_world.resource::<ExtractedArenaDelta>();
        assert_eq!(extracted.chunks.len(), 2);
        assert_eq!(delta.anchor, anchor);
        assert_eq!(delta.added_chunks_this_frame, 2);
        assert_eq!(
            extracted.chunks.iter().filter(|c| c.casts_shadow).count(),
            1
        );
        assert_eq!(
            extracted.chunks.iter().filter(|c| !c.casts_shadow).count(),
            1
        );
        let lit_info = extracted.chunks.iter().find(|c| c.casts_shadow).unwrap();
        assert!(lit_info.world_min.x >= 0.0 && lit_info.world_max.x <= 16.0);
    }
}
