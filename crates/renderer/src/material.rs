use std::borrow::Cow;
use std::sync::Arc;

use bevy::asset::{AssetPath, RenderAssetUsages, embedded_path};
use bevy::material::OpaqueRendererMethod;
use bevy::mesh::MeshVertexBufferLayoutRef;
use bevy::pbr::{
    ExtendedMaterial, MaterialExtension, MaterialExtensionKey, MaterialExtensionPipeline,
    MaterialPlugin,
};
use bevy::prelude::*;
use bevy::render::render_resource::encase::StorageBuffer;
use bevy::render::render_resource::{
    AsBindGroup, RenderPipelineDescriptor, ShaderType, SpecializedMeshPipelineError,
};
use bevy::render::storage::ShaderBuffer;
use bevy::shader::{ShaderDefVal, ShaderRef, load_shader_library};
use voxel::ChunkCoord;
#[cfg(any(test, feature = "test-support"))]
use voxel::{BlockId, NaturalId};
use world::ContentRegistry;

use crate::light_volume::{
    LightVolumeUniformParams, build_light_volume_images, init_light_volume_resources,
};
use crate::mesh_pack::ATTRIBUTE_PACKED_VERTEX;
use crate::pbr_atlas::{DEFAULT_MAX_TEXTURE_SIZE, PbrLayerAssignment, build_pbr_atlas};

/// GPU 材质参数查找表槽位上限（槽位 `0` 保留为空气/兜底回退）。
pub const GPU_MATERIAL_SLOTS: usize = 256;

/// 全世界唯一共享的地形 PBR 材质类型。
pub type TerrainMaterial = ExtendedMaterial<StandardMaterial, TerrainExtension>;

/// 供 `TerrainPlugin` 持有的唯一材质句柄，确保全地形所有 Chunk 自动合批。
#[derive(Resource, Clone)]
pub struct SharedTerrainMaterial(pub Handle<TerrainMaterial>);

/// 供 `TerrainExtension` 绑定的持久 GPU 全局参数缓冲句柄（仅原地 `write_buffer`，永不标脏共享材质）。
#[derive(Resource, Clone)]
pub struct SharedTerrainUniformBuffer(pub Handle<ShaderBuffer>);

/// 主世界单一权威动态地形渲染全局参数（昼夜环境光、浮动原点、3D 光照体窗口与 F4 调试通道）。
///
/// 各子系统仅修改本资源，由 `PostUpdate` 中的 [`flush_terrain_globals_system`] 合并去重并原地写入
/// [`SharedTerrainUniformBuffer`]，避免调用 `Assets<TerrainMaterial>::get_mut` 触发全地形数千实体重特化。
#[derive(Resource, Debug, Clone, PartialEq, Default)]
pub struct TerrainGlobals {
    pub uniform: TerrainUniform,
}

impl TerrainGlobals {
    /// 更新浮动原点世界偏移（保留 `w` 通道的 F4 调试视图模式）。
    #[inline]
    pub fn set_world_offset(&mut self, anchor: ChunkCoord) {
        let debug_w = self.uniform.world_offset.w;
        self.uniform.world_offset = world_offset_vec4(anchor);
        self.uniform.world_offset.w = debug_w;
    }

    /// 更新昼夜天空与洞穴环境光参数。
    #[inline]
    pub fn set_ambient(&mut self, sky: Vec4, cave: Vec4) {
        self.uniform.sky_ambient_color = sky;
        self.uniform.cave_ambient_color = cave;
    }

    /// 更新 3D 环形光照体窗口相对当前浮动原点的相位参数。
    #[inline]
    pub fn set_light_volume(&mut self, params: LightVolumeUniformParams) {
        self.uniform.light_vol_center_local = params.center_local;
        self.uniform.light_vol_half_extents = params.half_extents;
        self.uniform.light_vol_anchor_wrap = params.anchor_wrap;
    }

    /// 更新 `world_offset.w` 通道的 F4 调试覆盖层模式。
    #[inline]
    pub fn set_debug_mode(&mut self, mode: f32) {
        self.uniform.world_offset.w = mode;
    }
}

/// 将 [`TerrainUniform`] 按 WGSL `storage` 布局编码为定长 96 字节缓冲。
#[must_use]
pub fn encode_terrain_uniform(uniform: &TerrainUniform) -> Vec<u8> {
    let mut encoded = StorageBuffer::new(Vec::with_capacity(96));
    encoded
        .write(uniform)
        .expect("TerrainUniform ShaderType encoding should never fail");
    encoded.into_inner()
}

/// 构造定长 96 字节、可原地 `write_buffer` 复用的 [`ShaderBuffer`]。
#[must_use]
pub fn new_terrain_uniform_buffer(uniform: &TerrainUniform) -> ShaderBuffer {
    let mut buf = ShaderBuffer::new(
        encode_terrain_uniform(uniform),
        RenderAssetUsages::default(),
    );
    buf.label = Cow::Borrowed("terrain_globals");
    buf
}

/// 在 `PostUpdate` 将变更后的 [`TerrainGlobals`] 原地同步至 [`ShaderBuffer`]（定长 96 B，零 BindGroup 重建）。
pub fn flush_terrain_globals_system(
    globals: Res<TerrainGlobals>,
    shared_buf: Option<Res<SharedTerrainUniformBuffer>>,
    mut buffers: Option<ResMut<Assets<ShaderBuffer>>>,
    mut last_uploaded: Local<Option<TerrainUniform>>,
) {
    if *last_uploaded == Some(globals.uniform) {
        return;
    }
    let (Some(shared_buf), Some(buffers)) = (shared_buf.as_deref(), buffers.as_deref_mut()) else {
        return;
    };
    if let Some(mut buf) = buffers.get_mut(&shared_buf.0) {
        let bytes = encode_terrain_uniform(&globals.uniform);
        buf.clear();
        buf.extend_from_slice(&bytes);
        *last_uploaded = Some(globals.uniform);
    }
}

/// 启动期烘焙的基础 PBR 贴图数组槽位分配（按基准 `ContentRegistry` 槽位索引，跨世界只读复用）。
#[derive(Resource, Clone, Default)]
pub struct BasePbrAtlasSlots(pub Vec<PbrLayerAssignment>);

#[inline]
pub(crate) fn world_offset_vec4(anchor: ChunkCoord) -> Vec4 {
    Vec4::new(
        anchor.x as f32 * crate::mesh_pack::CHUNK_SIZE_METERS,
        anchor.y as f32 * crate::mesh_pack::CHUNK_SIZE_METERS,
        anchor.z as f32 * crate::mesh_pack::CHUNK_SIZE_METERS,
        0.0,
    )
}

/// 按当前世界绑定调色板刷新全局共享 `TerrainMaterial` 查找表，并同步世界锚点偏移。
pub fn refresh_terrain_material(
    shared_mat: &SharedTerrainMaterial,
    materials: &mut Assets<TerrainMaterial>,
    globals: Option<&mut TerrainGlobals>,
    registry: &ContentRegistry,
    atlas_slots: &[PbrLayerAssignment],
    anchor: ChunkCoord,
) {
    if let Some(globals) = globals {
        globals.set_world_offset(anchor);
    }
    let Some(mut mat) = materials.get_mut(&shared_mat.0) else {
        return;
    };
    let uniform = mat.extension.uniform.clone();
    let albedo = mat.extension.albedo_array.clone();
    let normal = mat.extension.normal_array.clone();
    let orm = mat.extension.orm_array.clone();
    let light_volume = mat.extension.light_volume.clone();
    let light_valid_volume = mat.extension.light_valid_volume.clone();
    mat.extension = TerrainExtension::from_registry_with_atlas(
        registry,
        atlas_slots,
        uniform,
        albedo,
        normal,
        orm,
        light_volume,
        light_valid_volume,
    );
}

pub(crate) const DAY_SKY_AMBIENT: Vec4 = Vec4::new(0.24, 0.27, 0.32, 1.0);
pub(crate) const DAY_CAVE_AMBIENT: Vec4 = Vec4::new(0.015, 0.018, 0.025, 2.2);
pub(crate) const NIGHT_SKY_AMBIENT: Vec4 = Vec4::new(0.030, 0.042, 0.075, 0.08);
pub(crate) const NIGHT_CAVE_AMBIENT: Vec4 = Vec4::new(0.012, 0.015, 0.024, 2.4);

#[inline]
#[must_use]
pub const fn pack_emissive_rgb(emissive: [u8; 3]) -> u32 {
    let r = ((emissive[0] & 15) as u32) * 17;
    let g = ((emissive[1] & 15) as u32) * 17;
    let b = ((emissive[2] & 15) as u32) * 17;
    (r << 16) | (g << 8) | b
}

#[derive(Clone, Copy, Debug, PartialEq, Reflect, ShaderType)]
pub struct TerrainUniform {
    pub world_offset: Vec4,
    /// `rgb = 天空环境光色`（随 Day/Night 缩放），`w = 日照可见缩放`。
    pub sky_ambient_color: Vec4,
    /// `rgb = 深洞穴极暗底轮廓光`，`w = 静态方块光增强系数`。
    pub cave_ambient_color: Vec4,
    /// `xyz = GPU 3D 环形光照体中心相对当前浮动原点的局部米制坐标`。
    pub light_vol_center_local: Vec4,
    /// `xyz = GPU 3D 环形光照体半尺寸（米）`。
    pub light_vol_half_extents: Vec4,
    /// `xyz = 浮动原点相对环形光照体周期的相位偏移（米）`。
    pub light_vol_anchor_wrap: Vec4,
}

impl Default for TerrainUniform {
    fn default() -> Self {
        let lv = LightVolumeUniformParams::default();
        Self {
            world_offset: Vec4::ZERO,
            sky_ambient_color: DAY_SKY_AMBIENT,
            cave_ambient_color: DAY_CAVE_AMBIENT,
            light_vol_center_local: lv.center_local,
            light_vol_half_extents: lv.half_extents,
            light_vol_anchor_wrap: lv.anchor_wrap,
        }
    }
}

/// 严格 16-byte 对齐（32 B）的统一物质 GPU 参数条目。
#[derive(Clone, Copy, Default, Debug, PartialEq, Reflect, ShaderType)]
pub struct MaterialGpuParams {
    /// `xyz = base_color`（无反照率贴图时的线性回退基色）, `w = roughness`
    pub base_color_roughness: Vec4,
    /// 世界空间贴图平铺密度（repeats / meter）
    pub uv_scale: f32,
    /// 对应 `Texture2DArray` 层索引（仅 `map_flags != 0` 时由着色器采样）
    pub texture_layer: u32,
    /// 贴图通道掩码（bit0=albedo, bit1=normal, bit2=roughness, bit3=ao）
    pub map_flags: u32,
    /// 自发光 RGB（低 24 位按 `(r8 << 16) | (g8 << 8) | b8` 存储，保持 32 B 步长零膨胀）
    pub emissive_packed: u32,
}

/// 256 槽统一物质参数查找表（8,192 B，一次性上传 GPU）。
#[derive(Clone, Copy, Debug, PartialEq, Reflect, ShaderType)]
#[reflect(opaque)]
pub struct MaterialTable {
    pub entries: [MaterialGpuParams; GPU_MATERIAL_SLOTS],
}

impl Default for MaterialTable {
    fn default() -> Self {
        let fallback = MaterialGpuParams {
            base_color_roughness: Vec4::new(0.45, 0.45, 0.45, 0.90),
            uv_scale: 0.5,
            texture_layer: 0,
            map_flags: 0,
            emissive_packed: 0,
        };
        Self {
            entries: [fallback; GPU_MATERIAL_SLOTS],
        }
    }
}

/// 自然形态 ID (`0..=255`) 与硬方块 ID (`0..=255`) 到统一 `MaterialTable` 槽位的扁平查找表。
/// 使用 `[UVec4; 64]` 打包 256 个 `u32`（每张 1,024 B），满足 WGSL `var<uniform>` 数组 16-byte 步长要求。
#[derive(Clone, Copy, Debug, PartialEq, Reflect, ShaderType)]
#[reflect(opaque)]
pub struct MaterialSlotMap {
    pub natural_to_slot: [UVec4; GPU_MATERIAL_SLOTS / 4],
    pub block_to_slot: [UVec4; GPU_MATERIAL_SLOTS / 4],
}

impl Default for MaterialSlotMap {
    fn default() -> Self {
        Self {
            natural_to_slot: [UVec4::ZERO; GPU_MATERIAL_SLOTS / 4],
            block_to_slot: [UVec4::ZERO; GPU_MATERIAL_SLOTS / 4],
        }
    }
}

impl MaterialSlotMap {
    #[inline]
    fn set_entry(table: &mut [UVec4; GPU_MATERIAL_SLOTS / 4], id: u16, slot: u16) {
        let idx = usize::from(id);
        if idx >= GPU_MATERIAL_SLOTS {
            return;
        }
        table[idx >> 2][idx & 3] = u32::from(slot);
    }

    #[cfg(any(test, feature = "test-support"))]
    #[inline]
    #[must_use]
    fn get_entry(table: &[UVec4; GPU_MATERIAL_SLOTS / 4], id: u16) -> u32 {
        let idx = usize::from(id);
        if idx >= GPU_MATERIAL_SLOTS {
            return 0;
        }
        table[idx >> 2][idx & 3]
    }

    #[cfg(any(test, feature = "test-support"))]
    #[inline]
    #[must_use]
    pub fn natural_slot(&self, id: NaturalId) -> u32 {
        Self::get_entry(&self.natural_to_slot, id.0)
    }

    #[cfg(any(test, feature = "test-support"))]
    #[inline]
    #[must_use]
    pub fn block_slot(&self, id: BlockId) -> u32 {
        Self::get_entry(&self.block_to_slot, id.0)
    }
}

/// 统一物质 PBR 地形材质扩展：持久动态全局参数缓冲 + 统一参数查找表 + ID 槽位映射 + 三套 `Texture2DArray` + 3D 环形光照体。
#[derive(Asset, AsBindGroup, Reflect, Debug, Clone, Default)]
pub struct TerrainExtension {
    #[storage(100, read_only)]
    pub uniform: Handle<ShaderBuffer>,
    #[uniform(101)]
    pub materials: MaterialTable,
    #[uniform(102)]
    pub slot_map: MaterialSlotMap,
    #[texture(103, dimension = "2d_array")]
    #[sampler(104)]
    pub albedo_array: Handle<Image>,
    #[texture(105, dimension = "2d_array")]
    pub normal_array: Handle<Image>,
    #[texture(107, dimension = "2d_array")]
    pub orm_array: Handle<Image>,
    #[texture(108, dimension = "3d")]
    #[sampler(109)]
    pub light_volume: Handle<Image>,
    #[texture(110, dimension = "3d")]
    pub light_valid_volume: Handle<Image>,
}

impl TerrainExtension {
    /// 仅根据 [`ContentRegistry`] 烘焙 GPU 统一材质表（无真实 GPU 纹理句柄，适用于纯数据/单元测试）。
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn from_registry(registry: &ContentRegistry) -> Self {
        Self::from_registry_with_atlas(
            registry,
            &[],
            Handle::default(),
            Handle::default(),
            Handle::default(),
            Handle::default(),
            Handle::default(),
            Handle::default(),
        )
    }

    /// 从已绑定世界调色板的 [`ContentRegistry`]、`pbr_atlas` 层分配结果与 3D 环形光照体句柄烘焙 GPU 材质扩展。
    #[expect(
        clippy::too_many_arguments,
        reason = "统一地形材质扩展需要传入持久全局参数缓冲、三套 PBR 贴图数组与 3D 光照体双纹理句柄"
    )]
    #[must_use]
    pub fn from_registry_with_atlas(
        registry: &ContentRegistry,
        atlas_slots: &[PbrLayerAssignment],
        uniform: Handle<ShaderBuffer>,
        albedo_array: Handle<Image>,
        normal_array: Handle<Image>,
        orm_array: Handle<Image>,
        light_volume: Handle<Image>,
        light_valid_volume: Handle<Image>,
    ) -> Self {
        let mut materials = MaterialTable::default();
        let mut slot_map = MaterialSlotMap::default();

        for def in registry.materials() {
            let slot = usize::from(def.slot);
            if slot == 0 || slot >= GPU_MATERIAL_SLOTS || def.id.is_empty() {
                continue;
            }
            let assign = atlas_slots.get(slot).copied().unwrap_or_default();
            materials.entries[slot] = MaterialGpuParams {
                base_color_roughness: Vec4::new(
                    def.base_color[0],
                    def.base_color[1],
                    def.base_color[2],
                    def.roughness,
                ),
                uv_scale: def.uv_scale,
                texture_layer: assign.texture_layer,
                map_flags: assign.map_flags,
                emissive_packed: pack_emissive_rgb(def.emissive_light),
            };

            if let Some(nat_id) = def.natural_id {
                MaterialSlotMap::set_entry(&mut slot_map.natural_to_slot, nat_id.0, def.slot);
            }
            if let Some(blk_id) = def.block_id {
                MaterialSlotMap::set_entry(&mut slot_map.block_to_slot, blk_id.0, def.slot);
            }
        }

        Self {
            uniform,
            materials,
            slot_map,
            albedo_array,
            normal_array,
            orm_array,
            light_volume,
            light_valid_volume,
        }
    }
}

fn specialize_terrain_pipeline(
    descriptor: &mut RenderPipelineDescriptor,
    layout: &MeshVertexBufferLayoutRef,
) -> Result<(), SpecializedMeshPipelineError> {
    let has_def =
        |flag: &str| {
            descriptor.vertex.shader_defs.iter().any(
                |value| matches!(value, ShaderDefVal::Bool(name, true) if name.as_ref() == flag),
            )
        };
    if has_def("MESH_PIPELINE") {
        descriptor.label = Some(Cow::Borrowed("verdantor_terrain_mesh_pipeline"));
        descriptor.vertex.buffers = vec![
            layout
                .0
                .get_layout(&[ATTRIBUTE_PACKED_VERTEX.at_shader_location(0)])?,
        ];
    } else if has_def("PREPASS_PIPELINE") {
        descriptor.label = Some(Cow::Borrowed("verdantor_terrain_prepass_pipeline"));
        descriptor.vertex.buffers = vec![
            layout
                .0
                .get_layout(&[ATTRIBUTE_PACKED_VERTEX.at_shader_location(0)])?,
        ];
    }
    Ok(())
}

impl MaterialExtension for TerrainExtension {
    fn vertex_shader() -> ShaderRef {
        terrain_shader()
    }

    fn fragment_shader() -> ShaderRef {
        terrain_shader()
    }

    fn prepass_vertex_shader() -> ShaderRef {
        terrain_prepass_shader()
    }

    fn specialize(
        _pipeline: &MaterialExtensionPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        layout: &MeshVertexBufferLayoutRef,
        _key: MaterialExtensionKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        specialize_terrain_pipeline(descriptor, layout)
    }
}

fn terrain_shader() -> ShaderRef {
    ShaderRef::Path(
        AssetPath::from_path_buf(embedded_path!("terrain.wesl")).with_source("embedded"),
    )
}

fn terrain_prepass_shader() -> ShaderRef {
    ShaderRef::Path(
        AssetPath::from_path_buf(embedded_path!("terrain_prepass.wesl")).with_source("embedded"),
    )
}

pub(crate) fn terrain_shader_handle(asset_server: &AssetServer) -> Handle<Shader> {
    asset_server
        .load(AssetPath::from_path_buf(embedded_path!("terrain.wesl")).with_source("embedded"))
}

pub(crate) fn terrain_prepass_shader_handle(asset_server: &AssetServer) -> Handle<Shader> {
    asset_server.load(
        AssetPath::from_path_buf(embedded_path!("terrain_prepass.wesl")).with_source("embedded"),
    )
}

/// 注册单一全局地形 PBR 材质插件、内嵌着色器与启动期 `Texture2DArray` 资产打包。
pub struct TerrainPlugin {
    pub content: Arc<ContentRegistry>,
    pub max_texture_size: u32,
    pub force_texture_size: Option<u32>,
}

impl Default for TerrainPlugin {
    fn default() -> Self {
        Self {
            content: Arc::new(ContentRegistry::builtin_core().clone()),
            max_texture_size: DEFAULT_MAX_TEXTURE_SIZE,
            force_texture_size: None,
        }
    }
}

impl Plugin for TerrainPlugin {
    fn build(&self, app: &mut App) {
        load_shader_library!(app, "terrain.wesl");
        load_shader_library!(app, "terrain_prepass.wesl");
        app.add_plugins(MaterialPlugin::<TerrainMaterial>::default());

        let atlas = build_pbr_atlas(
            &self.content,
            self.max_texture_size,
            self.force_texture_size,
        );
        let atlas_stats = atlas.stats;
        let atlas_slots = atlas.slots;
        let (light_img, valid_img) = build_light_volume_images();
        let (albedo_handle, normal_handle, orm_handle, light_handle, valid_handle) = {
            let mut images = app.world_mut().resource_mut::<Assets<Image>>();
            (
                images.add(atlas.albedo_array),
                images.add(atlas.normal_array),
                images.add(atlas.orm_array),
                images.add(light_img),
                images.add(valid_img),
            )
        };
        init_light_volume_resources(app, light_handle.clone(), valid_handle.clone());

        let terrain_globals = TerrainGlobals::default();
        let uniform_handle = app
            .world_mut()
            .resource_mut::<Assets<ShaderBuffer>>()
            .add(new_terrain_uniform_buffer(&terrain_globals.uniform));
        let extension = TerrainExtension::from_registry_with_atlas(
            &self.content,
            &atlas_slots,
            uniform_handle.clone(),
            albedo_handle,
            normal_handle,
            orm_handle,
            light_handle,
            valid_handle,
        );
        let material = app
            .world_mut()
            .resource_mut::<Assets<TerrainMaterial>>()
            .add(ExtendedMaterial {
                base: StandardMaterial {
                    perceptual_roughness: 0.9,
                    opaque_render_method: OpaqueRendererMethod::Forward,
                    ..default()
                },
                extension,
            });
        app.insert_resource(terrain_globals);
        app.insert_resource(SharedTerrainUniformBuffer(uniform_handle));
        app.insert_resource(SharedTerrainMaterial(material));
        app.insert_resource(BasePbrAtlasSlots(atlas_slots));
        app.insert_resource(atlas_stats);
        app.add_systems(PostUpdate, flush_terrain_globals_system);
    }
}

#[cfg(test)]
mod tests {
    use bevy::render::render_resource::ShaderSize;

    use super::*;

    #[test]
    fn gpu_material_tables_match_wgsl_16_byte_alignment_and_sizes() {
        assert_eq!(std::mem::size_of::<TerrainUniform>(), 96);
        assert_eq!(TerrainUniform::SHADER_SIZE.get(), 96);
        assert_eq!(TerrainUniform::METADATA.alignment().get(), 16);

        assert_eq!(std::mem::size_of::<MaterialGpuParams>(), 32);
        assert_eq!(std::mem::align_of::<MaterialGpuParams>(), 16);
        assert_eq!(MaterialGpuParams::SHADER_SIZE.get(), 32);
        assert_eq!(MaterialGpuParams::METADATA.alignment().get(), 16);

        assert_eq!(std::mem::size_of::<MaterialTable>(), 32 * 256);
        assert_eq!(MaterialTable::SHADER_SIZE.get(), 32 * 256);
        assert_eq!(MaterialTable::METADATA.alignment().get(), 16);

        assert_eq!(std::mem::size_of::<MaterialSlotMap>(), 2 * 16 * 64);
        assert_eq!(MaterialSlotMap::SHADER_SIZE.get(), 2 * 16 * 64);
        assert_eq!(MaterialSlotMap::METADATA.alignment().get(), 16);
    }

    #[test]
    fn terrain_extension_populates_unified_gpu_slots_and_shares_dual_form_slot() {
        let reg = ContentRegistry::builtin_core();
        let ext = TerrainExtension::from_registry(reg);

        let grass = reg.natural_id_by_name("core:grass").unwrap();
        let grass_def = reg.natural(grass).unwrap();
        let grass_slot = ext.slot_map.natural_slot(grass) as usize;
        assert_eq!(grass_slot, usize::from(grass_def.slot));
        let gpu_grass = ext.materials.entries[grass_slot];
        assert_eq!(
            gpu_grass.base_color_roughness,
            Vec4::new(
                grass_def.base_color[0],
                grass_def.base_color[1],
                grass_def.base_color[2],
                grass_def.roughness,
            )
        );
        assert_eq!(gpu_grass.uv_scale, grass_def.uv_scale);

        let wood = reg.block_id_by_name("core:wood").unwrap();
        let wood_def = reg.block(wood).unwrap();
        let wood_slot = ext.slot_map.block_slot(wood) as usize;
        assert_eq!(wood_slot, usize::from(wood_def.slot));
        let gpu_wood = ext.materials.entries[wood_slot];
        assert_eq!(
            gpu_wood.base_color_roughness,
            Vec4::new(
                wood_def.base_color[0],
                wood_def.base_color[1],
                wood_def.base_color[2],
                wood_def.roughness,
            )
        );

        // 双形态物质 core:rock 在自然地形与硬方块中必须映射至同一统一 GPU 材质表槽位。
        let rock_nat = reg.natural_id_by_name("core:rock").unwrap();
        let rock_blk = reg.block_id_by_name("core:rock").unwrap();
        let rock_nat_slot = ext.slot_map.natural_slot(rock_nat);
        let rock_blk_slot = ext.slot_map.block_slot(rock_blk);
        assert_ne!(rock_nat_slot, 0);
        assert_eq!(rock_nat_slot, rock_blk_slot);
        assert_eq!(
            rock_nat_slot as usize,
            usize::from(reg.material_by_name("core:rock").unwrap().slot)
        );
        assert_eq!(gpu_wood.emissive_packed, 0);

        let lantern_blk = reg.block_id_by_name("core:lantern_stone").unwrap();
        let lantern_slot = ext.slot_map.block_slot(lantern_blk) as usize;
        assert_eq!(
            ext.materials.entries[lantern_slot].emissive_packed,
            pack_emissive_rgb([15, 11, 6])
        );
        assert_eq!(
            ext.materials.entries[lantern_slot].emissive_packed,
            (255 << 16) | (187 << 8) | 102
        );
    }

    #[test]
    fn terrain_globals_flush_preserves_in_place_shader_buffer_identity() {
        use bevy::render::render_resource::BufferUsages;

        let mut app = App::new();
        app.init_resource::<TerrainGlobals>()
            .init_resource::<Assets<ShaderBuffer>>()
            .add_systems(PostUpdate, flush_terrain_globals_system);

        let initial_buf = new_terrain_uniform_buffer(&TerrainUniform::default());
        assert_eq!(initial_buf.buffer_size(), 96);
        assert_eq!(&*initial_buf.label, "terrain_globals");
        assert!(initial_buf.buffer_usage.contains(BufferUsages::COPY_DST));
        let expected_usage = initial_buf.buffer_usage;

        let handle = app
            .world_mut()
            .resource_mut::<Assets<ShaderBuffer>>()
            .add(initial_buf);
        app.insert_resource(SharedTerrainUniformBuffer(handle.clone()));

        {
            let mut globals = app.world_mut().resource_mut::<TerrainGlobals>();
            globals.set_debug_mode(2.0);
            globals.set_world_offset(ChunkCoord::new(3, -1, 5));
            globals.set_ambient(NIGHT_SKY_AMBIENT, NIGHT_CAVE_AMBIENT);
        }
        app.update();

        let buf = app
            .world()
            .resource::<Assets<ShaderBuffer>>()
            .get(&handle)
            .unwrap();
        assert_eq!(buf.buffer_size(), 96);
        assert_eq!(&*buf.label, "terrain_globals");
        assert_eq!(buf.buffer_usage, expected_usage);

        let bytes = buf.cast_slice::<u8>().unwrap();
        assert_eq!(bytes.len(), 96);
        let read_f32 = |idx: usize| -> f32 {
            let off = idx * 4;
            f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
        };
        assert!((read_f32(0) - 48.0).abs() < 1e-6);
        assert!((read_f32(1) + 16.0).abs() < 1e-6);
        assert!((read_f32(2) - 80.0).abs() < 1e-6);
        // set_world_offset 必须保留 w 通道的调试视图模式。
        assert!((read_f32(3) - 2.0).abs() < 1e-6);
        assert!((read_f32(4) - NIGHT_SKY_AMBIENT.x).abs() < 1e-6);
        assert!((read_f32(8) - NIGHT_CAVE_AMBIENT.x).abs() < 1e-6);
    }

    #[test]
    fn reordered_and_added_pack_materials_flow_through_registry_gpu_slots_and_mesh_pack() {
        use mesher::{ChunkNeighborhood, SurfaceScratch, extract_surface};
        use voxel::{ChunkData, LocalPos, NaturalSample, VoxelSample};

        use crate::mesh_pack::{
            MeshPackScratch, PackedMaterial, TERRAIN_VERTEX_STRIDE_BYTES, pack_terrain_mesh,
            unpack_terrain_vertex,
        };

        let pack_toml = include_str!("../../../packs/core/pack.toml");
        let core_materials_toml = include_str!("../../../packs/core/materials.toml");

        // 1. 反转核心内容包全部 [[materials]] 声明顺序，并动态追加全新双形态发光物质 mod:crystal_quartz。
        let mut sections: Vec<String> = core_materials_toml
            .split("[[materials]]")
            .filter(|s| !s.trim().is_empty())
            .map(|s| format!("[[materials]]{s}"))
            .collect();
        sections.reverse();
        sections.push(
            r#"
[[materials]]
id = "mod:crystal_quartz"
display_name = "Crystal Quartz"
forms = ["natural", "block"]
grid_size = [1, 1]
stack_limit = 100
hardness = 1.8
diggable = true
base_color = [0.12, 0.78, 0.92]
roughness = 0.22
uv_scale = 2.5
emissive_light = [3, 9, 14]
"#
            .to_owned(),
        );
        let reordered_toml = sections.join("\n");
        let reordered_reg = ContentRegistry::from_toml_strs(pack_toml, &reordered_toml)
            .expect("重排并追加新材质后的内容包必须解析成功");

        let core_reg = ContentRegistry::builtin_core();
        let core_grass_nat = core_reg.natural_id_by_name("core:grass").unwrap();
        let reordered_grass_nat = reordered_reg.natural_id_by_name("core:grass").unwrap();
        assert_ne!(
            core_grass_nat, reordered_grass_nat,
            "反转顺序后 core:grass 的运行时 NaturalId 必须实际发生重排"
        );

        let crystal_nat = reordered_reg
            .natural_id_by_name("mod:crystal_quartz")
            .unwrap();
        let crystal_blk = reordered_reg
            .block_id_by_name("mod:crystal_quartz")
            .unwrap();
        let brick_blk = reordered_reg.block_id_by_name("core:brick").unwrap();

        // 2. 验证 TerrainExtension GPU 查找表与槽位映射完全跟随重排与新增物质，不依赖硬编码编号。
        let core_ext = TerrainExtension::from_registry(core_reg);
        let ext = TerrainExtension::from_registry(&reordered_reg);

        let core_grass_gpu =
            core_ext.materials.entries[core_ext.slot_map.natural_slot(core_grass_nat) as usize];
        let reordered_grass_gpu =
            ext.materials.entries[ext.slot_map.natural_slot(reordered_grass_nat) as usize];
        assert_eq!(core_grass_gpu, reordered_grass_gpu);

        let crystal_nat_slot = ext.slot_map.natural_slot(crystal_nat) as usize;
        let crystal_blk_slot = ext.slot_map.block_slot(crystal_blk) as usize;
        assert_ne!(crystal_nat_slot, 0);
        assert_eq!(crystal_nat_slot, crystal_blk_slot);
        let crystal_gpu = ext.materials.entries[crystal_nat_slot];
        assert_eq!(
            crystal_gpu.base_color_roughness,
            Vec4::new(0.12, 0.78, 0.92, 0.22)
        );
        assert_eq!(crystal_gpu.uv_scale, 2.5);
        assert_eq!(crystal_gpu.emissive_packed, pack_emissive_rgb([3, 9, 14]));

        // 3. 构造包含重排草地、动态新增自然水晶与硬方块砖的体素块，完整流过 extract_surface -> pack_terrain_mesh -> GPU 槽位解析。
        let mut editor = ChunkData::uniform(VoxelSample::AIR).edit();
        for z in 4..10_u8 {
            for x in 4..10_u8 {
                let nat_id = if x < 7 {
                    reordered_grass_nat
                } else {
                    crystal_nat
                };
                for y in 4..7_u8 {
                    let idx = LocalPos::new(x, y, z).unwrap().index();
                    editor.set_natural(idx, NaturalSample::saturated(nat_id));
                }
            }
        }
        editor.set_block(LocalPos::new(14, 8, 8).unwrap().index(), brick_blk);
        editor.set_block(LocalPos::new(16, 8, 8).unwrap().index(), crystal_blk);
        let chunk = editor.finish();

        let mut surf_scratch = SurfaceScratch::default();
        let geom = extract_surface(&ChunkNeighborhood::new(&chunk), &mut surf_scratch);
        let mut pack_scratch = MeshPackScratch::default();
        let packed = pack_terrain_mesh(&geom, &mut pack_scratch).expect("应成功打包网格");

        assert_eq!(
            packed.vertex_bytes.len(),
            packed.stats.output_vertices * TERRAIN_VERTEX_STRIDE_BYTES
        );
        let packed_vertices = packed.vertex_words();

        let mut saw_grass_gpu = false;
        let mut saw_crystal_nat_gpu = false;
        let mut saw_crystal_blk_gpu = false;
        let mut saw_brick_gpu = false;

        for raw in packed_vertices {
            match unpack_terrain_vertex(raw).material {
                PackedMaterial::Block { id } => {
                    let blk = BlockId(u16::try_from(id).expect("BlockId 应在 u16 范围内"));
                    let slot = ext.slot_map.block_slot(blk) as usize;
                    assert_ne!(slot, 0);
                    let params = ext.materials.entries[slot];
                    if blk == crystal_blk {
                        assert_eq!(params, crystal_gpu);
                        saw_crystal_blk_gpu = true;
                    } else if blk == brick_blk {
                        let core_brick = core_reg.block_id_by_name("core:brick").unwrap();
                        let core_brick_gpu = core_ext.materials.entries
                            [core_ext.slot_map.block_slot(core_brick) as usize];
                        assert_eq!(params, core_brick_gpu);
                        saw_brick_gpu = true;
                    }
                }
                PackedMaterial::Natural { ids, weights } => {
                    for (&raw_id, &w) in ids.iter().zip(weights.as_array().iter()) {
                        if raw_id == 0 || w == 0 {
                            continue;
                        }
                        let nid = NaturalId(u16::from(raw_id));
                        let slot = ext.slot_map.natural_slot(nid) as usize;
                        assert_ne!(slot, 0);
                        let params = ext.materials.entries[slot];
                        if nid == reordered_grass_nat {
                            assert_eq!(params, core_grass_gpu);
                            saw_grass_gpu = true;
                        } else if nid == crystal_nat {
                            assert_eq!(params, crystal_gpu);
                            saw_crystal_nat_gpu = true;
                        }
                    }
                }
            }
        }

        assert!(saw_grass_gpu, "打包网格必须能通过重排槽位表还原 core:grass");
        assert!(
            saw_crystal_nat_gpu,
            "打包网格必须还原动态新增自然材质 mod:crystal_quartz"
        );
        assert!(
            saw_crystal_blk_gpu,
            "打包网格必须还原动态新增硬方块 mod:crystal_quartz"
        );
        assert!(saw_brick_gpu, "打包网格必须还原重排后硬方块 core:brick");
    }

    #[test]
    fn terrain_wesl_shaders_parse_with_bevy_wesl_frontend() {
        let terrain_src = include_str!("terrain.wesl");
        let terrain =
            bevy::shader::Shader::from_wesl(terrain_src, "embedded://renderer/terrain.wesl");
        assert!(
            !terrain.imports.is_empty(),
            "terrain.wesl 必须通过 Bevy WESL 语法前端解析并提取 bevy_pbr 导入"
        );
        assert!(terrain_src.contains("@location(0) packed: vec4<u32>"));
        assert!(terrain_src.contains("TERRAIN_ARENA_PULLING"));
        assert!(terrain_src.contains("@group(2) @binding(0) var<storage, read> terrain_slots"));
        assert!(terrain_src.contains("@group(2) @binding(1) var<storage, read> terrain_vertices"));
        assert!(
            !terrain_src.contains("pbr_bindings::"),
            "TERRAIN_ARENA_PULLING 不得引用 pbr_bindings，避免与 BINDLESS 布局冲突"
        );

        let prepass_src = include_str!("terrain_prepass.wesl");
        let prepass = bevy::shader::Shader::from_wesl(
            prepass_src,
            "embedded://renderer/terrain_prepass.wesl",
        );
        assert!(
            !prepass.imports.is_empty(),
            "terrain_prepass.wesl 必须通过 Bevy WESL 语法前端解析并提取 bevy_pbr 导入"
        );
        assert!(prepass_src.contains("@location(0) packed: vec4<u32>"));
        assert!(prepass_src.contains("TERRAIN_ARENA_PULLING"));
        assert!(prepass_src.contains("@group(2) @binding(0) var<storage, read> terrain_slots"));
        assert!(prepass_src.contains("@group(2) @binding(1) var<storage, read> terrain_vertices"));
    }

    #[test]
    fn packed_mesh_vertex_buffer_layout_matches_16b_pipeline_specialization() {
        use bevy::mesh::MeshVertexBufferLayouts;
        use bevy::render::render_resource::{
            MultisampleState, PrimitiveState, VertexFormat, VertexState,
        };
        use mesher::{SurfaceGeometry, SurfaceVertex};
        use voxel::NaturalId;

        use crate::mesh_pack::{MeshPackScratch, TERRAIN_VERTEX_STRIDE_BYTES, pack_terrain_mesh};

        let geom = SurfaceGeometry {
            vertices: vec![
                SurfaceVertex {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    materials: [NaturalId(1), NaturalId(0), NaturalId(0), NaturalId(0)],
                    weights: [1.0, 0.0, 0.0, 0.0],
                },
                SurfaceVertex {
                    position: [1.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    materials: [NaturalId(1), NaturalId(0), NaturalId(0), NaturalId(0)],
                    weights: [1.0, 0.0, 0.0, 0.0],
                },
                SurfaceVertex {
                    position: [0.0, 0.0, 1.0],
                    normal: [0.0, 1.0, 0.0],
                    materials: [NaturalId(1), NaturalId(0), NaturalId(0), NaturalId(0)],
                    weights: [1.0, 0.0, 0.0, 0.0],
                },
            ],
            indices: vec![0, 1, 2],
            enclosed_underground: false,
        };

        let mut scratch = MeshPackScratch::default();
        let packed = pack_terrain_mesh(&geom, &mut scratch).expect("非空网格必须成功打包");
        let mut test_mesh = Mesh::new(
            bevy::mesh::PrimitiveTopology::TriangleList,
            bevy::asset::RenderAssetUsages::default(),
        );
        test_mesh.insert_attribute(
            ATTRIBUTE_PACKED_VERTEX,
            bevy::mesh::VertexAttributeValues::Uint32x4(packed.vertex_words()),
        );
        let mut layouts = MeshVertexBufferLayouts::default();
        let layout_ref = test_mesh.get_mesh_vertex_buffer_layout(&mut layouts);

        // 直接通过真实 RenderPipelineDescriptor 调用管线特化分支（覆盖主通道、Depth/CSM 阴影、法线/运动矢量 Prepass）。
        let cases: &[(&[&str], &str)] = &[
            (&["MESH_PIPELINE"], "verdantor_terrain_mesh_pipeline"),
            (
                &["PREPASS_PIPELINE", "UNCLIPPED_DEPTH_ORTHO_EMULATION"],
                "verdantor_terrain_prepass_pipeline",
            ),
            (
                &[
                    "PREPASS_PIPELINE",
                    "NORMAL_PREPASS_OR_DEFERRED_PREPASS",
                    "MOTION_VECTOR_PREPASS",
                ],
                "verdantor_terrain_prepass_pipeline",
            ),
        ];

        for &(defs, expected_label) in cases {
            let mut desc = RenderPipelineDescriptor {
                label: None,
                layout: Vec::new(),
                immediate_size: 0,
                vertex: VertexState {
                    shader_defs: defs
                        .iter()
                        .map(|&name| ShaderDefVal::Bool(name.into(), true))
                        .collect(),
                    ..default()
                },
                primitive: PrimitiveState::default(),
                depth_stencil: None,
                multisample: MultisampleState::default(),
                fragment: None,
                zero_initialize_workgroup_memory: true,
            };
            specialize_terrain_pipeline(&mut desc, &layout_ref)
                .expect("主通道与各类 Prepass 分支必须特化成功");

            assert_eq!(desc.label.as_deref(), Some(expected_label));
            assert_eq!(desc.vertex.buffers.len(), 1);
            let specialized = &desc.vertex.buffers[0];
            assert_eq!(specialized.array_stride, TERRAIN_VERTEX_STRIDE_BYTES as u64);
            assert_eq!(specialized.attributes.len(), 1);
            assert_eq!(specialized.attributes[0].shader_location, 0);
            assert_eq!(specialized.attributes[0].offset, 0);
            assert_eq!(specialized.attributes[0].format, VertexFormat::Uint32x4);
        }
    }
}
