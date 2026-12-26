//! 基于自定义按需物理大池 GPU Arena + StorageBuffer Vertex Pulling 的三通道 `NonMesh` 渲染接入。
//!
//! # 架构概览
//! - **零几何副本**：DepthPrepass（`Opaque3dPrepass`）、主不透明通道（`Opaque3d`）与 4 级 CSM 定向阴影（`Shadow`）
//!   全部共享同一份 [`TerrainGpuPools`] 物理大池缓冲与 [`TerrainSlotGpu`] 槽位表；
//! - **彻底绕开 Bevy `MeshAllocator`**：地形实体不再携带 `Mesh3d`（零 Slab 扩容搬迁尖刺），
//!   而是携带 [`TerrainChunkDraw`]（槽位 ID、池 ID、索引范围与阴影标志）；
//! - **按物理池组合批（个位数绘制批次）**：
//!   在 `RenderSystems::QueueMeshes` 阶段，三个相位分别只插入每 `(vertex_pool_id, index_pool_id)` 组合一个
//!   `NonMesh` 代理绘制项（单池场景恒为 `main=1 / shadow=4`），并在自定义 [`RenderCommand`] 中通过
//!   `draw_indexed` 按槽位批量绘制，使用 `first_instance = slot_id` 供着色器直读 `terrain_slots[slot_id]`
//!   与 `terrain_vertices[first_vertex + vertex_id]`。

use std::collections::HashMap;

use bevy::asset::{RenderAssetUsages, UntypedAssetId};
use bevy::camera::Camera3d;
use bevy::core_pipeline::core_3d::{Opaque3d, Opaque3dBatchSetKey, Opaque3dBinKey};
use bevy::core_pipeline::prepass::{
    Opaque3dPrepass, OpaqueNoLightmap3dBatchSetKey, OpaqueNoLightmap3dBinKey,
};
use bevy::ecs::system::lifetimeless::SRes;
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
    BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
    CachedRenderPipelineId, CompareFunction, DepthBiasState, DepthStencilState, FragmentState,
    IndexFormat, MultisampleState, PipelineCache, PrimitiveState, RenderPipelineDescriptor,
    ShaderStages, ShaderType, SpecializedMeshPipeline, StencilFaceState, StencilState, VertexState,
    binding_types::storage_buffer_read_only_sized,
};
use bevy::render::renderer::{RenderDevice, RenderQueue};
use bevy::render::sync_world::MainEntity;
use bevy::render::view::ExtractedView;
use bevy::shader::ShaderDefVal;

use crate::arena::{GeometryAllocation, SharedTerrainArena, TerrainGpuPools, TerrainSlotGpu};
use crate::material::{
    SharedTerrainMaterial, TerrainMaterial, terrain_prepass_shader_handle, terrain_shader_handle,
};

/// 主世界侧挂在每个活跃地形区块上的渲染组件（完全替代 `Mesh3d`）。
#[derive(Component, Clone, Copy, Debug)]
pub struct TerrainChunkDraw {
    pub slot_id: u32,
    pub vertex_pool: u16,
    pub index_pool: u16,
    pub first_index: u32,
    pub index_count: u32,
    pub index_is_u32: bool,
    pub casts_shadow: bool,
    pub visible: bool,
}

impl TerrainChunkDraw {
    #[inline]
    #[must_use]
    pub const fn from_alloc(
        slot_id: u32,
        alloc: GeometryAllocation,
        casts_shadow: bool,
        visible: bool,
    ) -> Self {
        Self {
            slot_id,
            vertex_pool: alloc.vertex.pool_id,
            index_pool: alloc.index.pool_id,
            first_index: alloc.first_index(),
            index_count: alloc.index_count,
            index_is_u32: alloc.index_is_u32,
            casts_shadow,
            visible,
        }
    }
}

/// 按 `(vertex_pool_id, index_pool_id)` 桶分组的待绘制批次。
#[derive(Clone, Debug, Default)]
pub struct TerrainPoolBatch {
    pub vertex_pool: u16,
    pub index_pool: u16,
    pub items: Vec<TerrainDrawItem>,
}

/// 单个绘制项（对应一个可见地形区块的槽位与索引区间）。
#[derive(Clone, Copy, Debug)]
pub struct TerrainDrawItem {
    pub slot_id: u32,
    pub first_index: u32,
    pub index_count: u32,
    pub index_is_u32: bool,
    pub casts_shadow: bool,
}

/// 渲染世界每帧提取的地形绘制列表（按物理池组合分组，主通道/预通道/阴影共享同一份池列表）。
#[derive(Resource, Default)]
pub struct ExtractedTerrainDraws {
    pub batches: Vec<TerrainPoolBatch>,
    pub total_active_chunks: usize,
    pub material_asset_id: Option<AssetId<TerrainMaterial>>,
}

/// `Group(2)` 地形 Arena 绑定组布局（Vertex Pulling：槽位表 + 当前顶点物理池）及空顶点缓冲布局。
#[derive(Resource, Clone)]
pub struct TerrainArenaLayouts {
    pub arena_group_layout: BindGroupLayoutDescriptor,
    pub empty_mesh_layout: MeshVertexBufferLayoutRef,
}

/// 按 `vertex_pool_id` 缓存的 `Group(2)` 绑定组（仅在池创建/销毁或槽位表扩容时重建）。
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
    let arena_group_layout = BindGroupLayoutDescriptor::new(
        "verdantor_terrain_arena_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::VERTEX_FRAGMENT,
            (
                // @binding(0): 地形区块槽位表 TerrainSlotGpu[]
                storage_buffer_read_only_sized(false, Some(TerrainSlotGpu::min_size())),
                // @binding(1): 物理大池 packed 16 B 顶点数据 vec4<u32>[]
                storage_buffer_read_only_sized(false, Some(std::num::NonZeroU64::new(16).unwrap())),
            ),
        ),
    );
    commands.insert_resource(TerrainArenaLayouts {
        arena_group_layout,
        empty_mesh_layout: create_empty_mesh_layout(),
    });
}

/// 在 `ExtractSchedule` 提取主世界可见的 `TerrainChunkDraw`（零 `Mesh3d`、零 `MeshAllocator`）。
pub fn extract_terrain_draws(
    chunks: bevy::render::Extract<Query<&TerrainChunkDraw>>,
    shared_mat: bevy::render::Extract<Option<Res<SharedTerrainMaterial>>>,
    mut extracted: ResMut<ExtractedTerrainDraws>,
) {
    extracted.batches.clear();
    extracted.total_active_chunks = 0;
    extracted.material_asset_id = shared_mat.as_deref().map(|m| m.0.id());

    let mut map: HashMap<(u16, u16), usize> = HashMap::new();
    for draw in &chunks {
        if !draw.visible || draw.index_count == 0 {
            continue;
        }
        extracted.total_active_chunks += 1;
        let key = (draw.vertex_pool, draw.index_pool);
        let idx = *map.entry(key).or_insert_with(|| {
            let i = extracted.batches.len();
            extracted.batches.push(TerrainPoolBatch {
                vertex_pool: key.0,
                index_pool: key.1,
                items: Vec::with_capacity(64),
            });
            i
        });
        extracted.batches[idx].items.push(TerrainDrawItem {
            slot_id: draw.slot_id,
            first_index: draw.first_index,
            index_count: draw.index_count,
            index_is_u32: draw.index_is_u32,
            casts_shadow: draw.casts_shadow,
        });
    }
}

/// 在 `RenderSystems::PrepareResources` 将主世界增量上传队列刷入物理大池并重建变更的绑定组。
pub fn prepare_terrain_arena_pools(
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    pipeline_cache: Res<PipelineCache>,
    arena: Res<SharedTerrainArena>,
    layouts: Res<TerrainArenaLayouts>,
    mut gpu_pools: ResMut<TerrainGpuPools>,
    mut bind_groups: ResMut<TerrainArenaBindGroups>,
) {
    arena.with_bridge(|bridge| {
        gpu_pools.sync_from_bridge(&render_device, &render_queue, bridge);
    });

    if bind_groups.generation == gpu_pools.bind_group_generation {
        return;
    }
    bind_groups.by_vertex_pool.clear();
    bind_groups.generation = gpu_pools.bind_group_generation;

    let Some(slot_buf) = gpu_pools.slot_buffer.as_ref() else {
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
            &BindGroupEntries::sequential((slot_buf.as_entire_binding(), vbuf.as_entire_binding())),
        );
        bind_groups.by_vertex_pool.insert(pool_id as u16, bg);
    }
}

#[derive(SystemParam)]
pub struct TerrainQueueRes<'w> {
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

/// 在 `RenderSystems::QueueMeshes` 将地形物理池批次注册为 `NonMesh` 项，供主通道/Prepass/4 级 CSM 共享绘制。
#[expect(
    clippy::too_many_arguments,
    reason = "Bevy Render 系统同时消费地形提取批次、物理池、管线资源、三相位与代理实体表"
)]
pub fn queue_terrain_arena_non_mesh(
    extracted: Res<ExtractedTerrainDraws>,
    gpu_pools: Res<TerrainGpuPools>,
    bind_groups: Res<TerrainArenaBindGroups>,
    res: TerrainQueueRes,
    mut phases: TerrainQueuePhases,
    views: TerrainQueueViews,
    mut pipelines: ResMut<TerrainPipelineCache>,
    mut proxy_entities: Local<Vec<Entity>>,
) {
    // 每帧先清理上一帧注册的旧 NonMesh 代理项，避免池销毁或世界清空后残留过期绘制项。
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

    if extracted.batches.is_empty() || gpu_pools.slot_buffer.is_none() {
        return;
    }
    let Some(ref mat_layout) = res.material_layout.layout else {
        return;
    };

    // 确保代理 Entity 数量覆盖全部活跃物理池组合（固定复用避免每帧分配）。
    while proxy_entities.len() < extracted.batches.len() {
        let idx = proxy_entities.len() as u32;
        proxy_entities.push(Entity::from_raw_u32(0x4000_0000 | idx).unwrap());
    }

    let main_draw_fn = res.opaque_draw_fns.read().id::<DrawTerrainArenaOpaque>();
    let prepass_draw_fn = res.prepass_draw_fns.read().id::<DrawTerrainArenaPrepass>();
    let shadow_draw_fn = res.shadow_draw_fns.read().id::<DrawTerrainArenaShadow>();

    let shader_main = res.material_layout.main_shader.clone();
    let shader_prepass = res.material_layout.prepass_shader.clone();
    let material_bind_group_index = extracted
        .material_asset_id
        .and_then(|id| res.prepared_materials.get(id.untyped()))
        .map(|m| m.binding.group.0);

    // 1. 主不透明通道与 DepthPrepass（含法线 / 运动矢量宏分支）。
    for (view_entity, extracted_view) in &views.views {
        let rve = extracted_view.retained_view_entity;
        if let Some(mat_group_idx) = material_bind_group_index
            && let Some(view_key) = res.view_key_cache.get(&rve)
            && let Some(opaque_phase) = phases.opaque_phases.get_mut(&rve)
        {
            let pipe_id = match pipelines.main_pipelines.get(view_key).copied() {
                Some(id) => Some(id),
                None => build_main_pipeline_descriptor(
                    &res.mesh_pipeline,
                    &res.layouts.empty_mesh_layout,
                    &res.layouts.arena_group_layout,
                    mat_layout,
                    *view_key,
                    shader_main.clone(),
                )
                .map(|desc| {
                    let id = res.pipeline_cache.queue_render_pipeline(desc);
                    pipelines.main_pipelines.insert(*view_key, id);
                    id
                }),
            };

            if let Some(pipe_id) = pipe_id {
                for (batch_idx, batch) in extracted.batches.iter().enumerate() {
                    if !bind_groups.by_vertex_pool.contains_key(&batch.vertex_pool)
                        || gpu_pools
                            .index_buffers
                            .get(batch.index_pool as usize)
                            .and_then(Option::as_ref)
                            .is_none()
                    {
                        continue;
                    }
                    let proxy = proxy_entities[batch_idx];
                    let batch_set_key = Opaque3dBatchSetKey {
                        pipeline: pipe_id,
                        draw_function: main_draw_fn,
                        material_bind_group_index: Some(mat_group_idx),
                        slabs: terrain_non_mesh_slabs(),
                        lightmap_slab: None,
                    };
                    let bin_key = Opaque3dBinKey {
                        asset_id: UntypedAssetId::Uuid {
                            type_id: std::any::TypeId::of::<TerrainMaterial>(),
                            uuid: bevy::asset::uuid::Uuid::from_u128(
                                ((batch.vertex_pool as u128) << 16) | (batch.index_pool as u128),
                            ),
                        },
                    };
                    opaque_phase.add(
                        batch_set_key,
                        bin_key,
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

            for (batch_idx, batch) in extracted.batches.iter().enumerate() {
                if !bind_groups.by_vertex_pool.contains_key(&batch.vertex_pool)
                    || gpu_pools
                        .index_buffers
                        .get(batch.index_pool as usize)
                        .and_then(Option::as_ref)
                        .is_none()
                {
                    continue;
                }
                let proxy = proxy_entities[batch_idx];
                let batch_set_key = OpaqueNoLightmap3dBatchSetKey {
                    pipeline: pipe_id,
                    draw_function: prepass_draw_fn,
                    material_bind_group_index: None,
                    slabs: terrain_non_mesh_slabs(),
                };
                let bin_key = OpaqueNoLightmap3dBinKey {
                    asset_id: UntypedAssetId::Uuid {
                        type_id: std::any::TypeId::of::<TerrainMaterial>(),
                        uuid: bevy::asset::uuid::Uuid::from_u128(
                            ((batch.vertex_pool as u128) << 16) | (batch.index_pool as u128),
                        ),
                    },
                };
                prepass_phase.add(
                    batch_set_key,
                    bin_key,
                    (proxy, MainEntity::from(proxy)),
                    InputUniformIndex(batch_idx as u32),
                    BinnedRenderPhaseType::NonMesh,
                );
            }
        }
        let _ = view_entity;
    }

    // 2. 4 级 CSM 定向阴影视图（共享同一份几何池与槽位表，绘制命令过滤 casts_shadow == true）。
    for (_sv_entity, extracted_light_view, _light_entity) in &views.shadow_views {
        let rve = extracted_light_view.retained_view_entity;
        let Some(light_key) = res.light_key_cache.get(&rve) else {
            continue;
        };
        let Some(shadow_phase) = phases.shadow_phases.get_mut(&rve) else {
            continue;
        };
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
        for (batch_idx, batch) in extracted.batches.iter().enumerate() {
            if !batch.items.iter().any(|it| it.casts_shadow) {
                continue;
            }
            if !bind_groups.by_vertex_pool.contains_key(&batch.vertex_pool)
                || gpu_pools
                    .index_buffers
                    .get(batch.index_pool as usize)
                    .and_then(Option::as_ref)
                    .is_none()
            {
                continue;
            }
            let proxy = proxy_entities[batch_idx];
            let batch_set_key = ShadowBatchSetKey {
                pipeline: pipe_id,
                draw_function: shadow_draw_fn,
                material_bind_group_index: None,
                slabs: terrain_non_mesh_slabs(),
            };
            let bin_key = ShadowBinKey {
                asset_id: UntypedAssetId::Uuid {
                    type_id: std::any::TypeId::of::<TerrainMaterial>(),
                    uuid: bevy::asset::uuid::Uuid::from_u128(
                        ((batch.vertex_pool as u128) << 16) | (batch.index_pool as u128),
                    ),
                },
            };
            shadow_phase.add(
                batch_set_key,
                bin_key,
                (proxy, MainEntity::from(proxy)),
                InputUniformIndex(batch_idx as u32),
                BinnedRenderPhaseType::NonMesh,
            );
        }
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

/// 绑定 `Group(2)` 地形 Arena 与对应索引大池并批量发射 `draw_indexed`。
fn draw_arena_batch<'w, const SHADOW_ONLY: bool>(
    batch_idx: usize,
    extracted: &ExtractedTerrainDraws,
    gpu_pools: &'w TerrainGpuPools,
    bind_groups: &'w TerrainArenaBindGroups,
    pass: &mut TrackedRenderPass<'w>,
) -> RenderCommandResult {
    let Some(batch) = extracted.batches.get(batch_idx) else {
        return RenderCommandResult::Skip;
    };
    let Some(bg) = bind_groups.by_vertex_pool.get(&batch.vertex_pool) else {
        return RenderCommandResult::Skip;
    };
    let Some(ibuf) = gpu_pools
        .index_buffers
        .get(batch.index_pool as usize)
        .and_then(Option::as_ref)
    else {
        return RenderCommandResult::Skip;
    };

    pass.set_bind_group(2, bg, &[]);

    let mut cur_format: Option<IndexFormat> = None;
    for item in &batch.items {
        if SHADOW_ONLY && !item.casts_shadow {
            continue;
        }
        let fmt = if item.index_is_u32 {
            IndexFormat::Uint32
        } else {
            IndexFormat::Uint16
        };
        if cur_format != Some(fmt) {
            pass.set_index_buffer(ibuf.slice(..), fmt);
            cur_format = Some(fmt);
        }
        pass.draw_indexed(
            item.first_index..(item.first_index + item.index_count),
            0,
            item.slot_id..(item.slot_id + 1),
        );
    }
    RenderCommandResult::Success
}

pub struct DrawTerrainArenaPool<const SHADOW_ONLY: bool>;
impl<P: PhaseItem, const SHADOW_ONLY: bool> RenderCommand<P> for DrawTerrainArenaPool<SHADOW_ONLY> {
    type Param = (
        SRes<ExtractedTerrainDraws>,
        SRes<TerrainGpuPools>,
        SRes<TerrainArenaBindGroups>,
    );
    type ViewQuery = ();
    type ItemQuery = ();

    #[inline]
    fn render<'w>(
        item: &P,
        _view: (),
        _entity: Option<()>,
        (extracted, gpu_pools, bind_groups): SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let batch_idx = (item.main_entity().id().index_u32() & 0x3FFF_FFFF) as usize;
        draw_arena_batch::<SHADOW_ONLY>(
            batch_idx,
            extracted.into_inner(),
            gpu_pools.into_inner(),
            bind_groups.into_inner(),
            pass,
        )
    }
}

pub type DrawTerrainArenaOpaque = (
    SetItemPipeline,
    bevy::pbr::SetMeshViewBindGroup<0>,
    bevy::pbr::SetMeshViewBindingArrayBindGroup<1>,
    SetTerrainMaterialBindGroup<3>,
    DrawTerrainArenaPool<false>,
);

pub type DrawTerrainArenaPrepass = (
    SetItemPipeline,
    bevy::pbr::SetPrepassViewBindGroup<0>,
    bevy::pbr::SetPrepassViewEmptyBindGroup<1>,
    DrawTerrainArenaPool<false>,
);

pub type DrawTerrainArenaShadow = (
    SetItemPipeline,
    bevy::pbr::SetPrepassViewBindGroup<0>,
    bevy::pbr::SetPrepassViewEmptyBindGroup<1>,
    DrawTerrainArenaPool<true>,
);

/// 为主不透明 `NonMesh` 地形绘制绑定全局唯一的 `TerrainMaterial` 绑定组（`@group(3)`）。
pub struct SetTerrainMaterialBindGroup<const I: usize>;
impl<P: PhaseItem, const I: usize> RenderCommand<P> for SetTerrainMaterialBindGroup<I> {
    type Param = (
        SRes<ExtractedTerrainDraws>,
        SRes<bevy::render::erased_render_asset::ErasedRenderAssets<PreparedMaterial>>,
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
    fn arena_group_layout_has_slot_table_and_vertex_pool_bindings() {
        let mut world = World::new();
        world.insert_resource(TerrainArenaLayouts {
            arena_group_layout: BindGroupLayoutDescriptor::new(
                "verdantor_terrain_arena_layout",
                &BindGroupLayoutEntries::sequential(
                    ShaderStages::VERTEX_FRAGMENT,
                    (
                        storage_buffer_read_only_sized(false, Some(TerrainSlotGpu::min_size())),
                        storage_buffer_read_only_sized(
                            false,
                            Some(std::num::NonZeroU64::new(16).unwrap()),
                        ),
                    ),
                ),
            ),
            empty_mesh_layout: create_empty_mesh_layout(),
        });
        let layouts = world.resource::<TerrainArenaLayouts>();
        let entries: &[BindGroupLayoutEntry] = &layouts.arena_group_layout.entries;
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].binding, 0);
        assert_eq!(entries[1].binding, 1);
    }

    #[test]
    fn prepass_shader_defs_cover_depth_shadow_normal_and_motion_vectors() {
        // 1. 纯深度 / 原生 unclipped shadow 通道无需片段着色器。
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

        // 2. 不支持深度裁剪控制的 GPU 必须开启 UNCLIPPED_DEPTH_ORTHO_EMULATION + PREPASS_FRAGMENT。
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

        // 3. TAA 运动矢量 + 法线预通道必须同时开启 PREPASS_FRAGMENT 与相应宏分支。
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
}
