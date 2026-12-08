use std::sync::Arc;

use bevy::asset::{AssetPath, embedded_path};
use bevy::material::OpaqueRendererMethod;
use bevy::mesh::MeshVertexBufferLayoutRef;
use bevy::pbr::{
    ExtendedMaterial, MaterialExtension, MaterialExtensionKey, MaterialExtensionPipeline,
    MaterialPlugin,
};
use bevy::prelude::*;
use bevy::render::render_resource::{
    AsBindGroup, RenderPipelineDescriptor, ShaderType, SpecializedMeshPipelineError,
};
use bevy::shader::{ShaderDefVal, ShaderRef, load_shader_library};
use world::ContentRegistry;

use crate::mesh_pack::{ATTRIBUTE_MAT_IDS, ATTRIBUTE_MAT_WEIGHTS};

/// GPU 材质参数查找表槽位上限（槽位 `0` 保留为空气/兜底回退）。
pub const GPU_MATERIAL_SLOTS: usize = 256;

/// 全世界唯一共享的地形 PBR 材质类型。
pub type TerrainMaterial = ExtendedMaterial<StandardMaterial, TerrainExtension>;

/// 供 `TerrainPlugin` 持有的唯一材质句柄，确保全地形所有 Chunk 自动合批。
#[derive(Resource, Clone)]
pub struct SharedTerrainMaterial(pub Handle<TerrainMaterial>);

#[derive(Clone, Copy, Default, Debug, Reflect, ShaderType)]
pub struct TerrainUniform {
    pub world_offset: Vec4,
}

/// 严格 16-byte 对齐（32 B）的自然材质 GPU 参数条目。
#[derive(Clone, Copy, Default, Debug, PartialEq, Reflect, ShaderType)]
pub struct NaturalMaterialParams {
    /// `xyz = base_color`, `w = roughness`
    pub base_color_roughness: Vec4,
    /// `xyz = secondary_color`, `w = detail_scale`
    pub secondary_color_scale: Vec4,
}

/// 严格 16-byte 对齐（32 B）的硬方块 GPU 参数条目。
#[derive(Clone, Copy, Default, Debug, PartialEq, Reflect, ShaderType)]
pub struct BlockMaterialParams {
    /// `xyz = base_color`, `w = roughness`
    pub base_color_roughness: Vec4,
    /// `xyz = edge_color`, `w = active_flag (1.0 / 0.0)`
    pub edge_color_flags: Vec4,
}

/// 256 槽自然材质参数查找表（8,192 B，一次性上传 GPU）。
#[derive(Clone, Copy, Debug, PartialEq, Reflect, ShaderType)]
#[reflect(opaque)]
pub struct NaturalMaterialTable {
    pub entries: [NaturalMaterialParams; GPU_MATERIAL_SLOTS],
}

impl Default for NaturalMaterialTable {
    fn default() -> Self {
        let fallback = NaturalMaterialParams {
            base_color_roughness: Vec4::new(0.45, 0.45, 0.45, 0.92),
            secondary_color_scale: Vec4::new(0.36, 0.36, 0.36, 0.50),
        };
        Self {
            entries: [fallback; GPU_MATERIAL_SLOTS],
        }
    }
}

/// 256 槽硬方块参数查找表（8,192 B，一次性上传 GPU）。
#[derive(Clone, Copy, Debug, PartialEq, Reflect, ShaderType)]
#[reflect(opaque)]
pub struct BlockMaterialTable {
    pub entries: [BlockMaterialParams; GPU_MATERIAL_SLOTS],
}

impl Default for BlockMaterialTable {
    fn default() -> Self {
        let fallback = BlockMaterialParams {
            base_color_roughness: Vec4::new(0.55, 0.52, 0.48, 0.85),
            edge_color_flags: Vec4::new(0.25, 0.24, 0.22, 0.0),
        };
        Self {
            entries: [fallback; GPU_MATERIAL_SLOTS],
        }
    }
}

/// 极简地形材质扩展：全局世界锚点偏移 + 启动期一次性上传的自然/硬方块查找表。
#[derive(Asset, AsBindGroup, Reflect, Debug, Clone, Default)]
pub struct TerrainExtension {
    #[uniform(100)]
    pub uniform: TerrainUniform,
    #[uniform(101)]
    pub naturals: NaturalMaterialTable,
    #[uniform(102)]
    pub blocks: BlockMaterialTable,
}

impl TerrainExtension {
    /// 从已绑定世界调色板的 [`ContentRegistry`] 一次性烘焙 GPU 材质查找表。
    #[must_use]
    pub fn from_registry(registry: &ContentRegistry) -> Self {
        let mut naturals = NaturalMaterialTable::default();
        for def in registry.naturals() {
            let slot = usize::from(def.runtime_id.0);
            if slot == 0 || slot >= GPU_MATERIAL_SLOTS || def.id.is_empty() {
                continue;
            }
            naturals.entries[slot] = NaturalMaterialParams {
                base_color_roughness: Vec4::new(
                    def.base_color[0],
                    def.base_color[1],
                    def.base_color[2],
                    def.roughness,
                ),
                secondary_color_scale: Vec4::new(
                    def.secondary_color[0],
                    def.secondary_color[1],
                    def.secondary_color[2],
                    def.detail_scale,
                ),
            };
        }

        let mut blocks = BlockMaterialTable::default();
        for def in registry.blocks() {
            let slot = usize::from(def.runtime_id.0);
            if slot == 0 || slot >= GPU_MATERIAL_SLOTS || def.id.is_empty() {
                continue;
            }
            blocks.entries[slot] = BlockMaterialParams {
                base_color_roughness: Vec4::new(
                    def.base_color[0],
                    def.base_color[1],
                    def.base_color[2],
                    def.roughness,
                ),
                edge_color_flags: Vec4::new(
                    def.edge_color[0],
                    def.edge_color[1],
                    def.edge_color[2],
                    1.0,
                ),
            };
        }

        Self {
            uniform: TerrainUniform::default(),
            naturals,
            blocks,
        }
    }
}

impl MaterialExtension for TerrainExtension {
    fn vertex_shader() -> ShaderRef {
        terrain_shader()
    }

    fn fragment_shader() -> ShaderRef {
        terrain_shader()
    }

    fn specialize(
        _pipeline: &MaterialExtensionPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        layout: &MeshVertexBufferLayoutRef,
        _key: MaterialExtensionKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        let main_pass = descriptor.vertex.shader_defs.iter().any(|value| {
            matches!(value, ShaderDefVal::Bool(name, true) if name.as_ref() == "MESH_PIPELINE")
        });
        if main_pass {
            descriptor.vertex.buffers = vec![layout.0.get_layout(&[
                Mesh::ATTRIBUTE_POSITION.at_shader_location(0),
                Mesh::ATTRIBUTE_NORMAL.at_shader_location(1),
                ATTRIBUTE_MAT_IDS.at_shader_location(8),
                ATTRIBUTE_MAT_WEIGHTS.at_shader_location(9),
            ])?];
        }
        Ok(())
    }
}

fn terrain_shader() -> ShaderRef {
    ShaderRef::Path(
        AssetPath::from_path_buf(embedded_path!("terrain.wesl")).with_source("embedded"),
    )
}

/// 注册单一全局地形材质插件与内嵌着色器。
pub struct TerrainPlugin {
    pub content: Arc<ContentRegistry>,
}

impl Default for TerrainPlugin {
    fn default() -> Self {
        Self {
            content: Arc::new(ContentRegistry::builtin_core().clone()),
        }
    }
}

impl Plugin for TerrainPlugin {
    fn build(&self, app: &mut App) {
        load_shader_library!(app, "terrain.wesl");
        app.add_plugins(MaterialPlugin::<TerrainMaterial>::default());

        let extension = TerrainExtension::from_registry(&self.content);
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
        app.insert_resource(SharedTerrainMaterial(material));
    }
}

#[cfg(test)]
mod tests {
    use bevy::render::render_resource::ShaderSize;

    use super::*;

    #[test]
    fn gpu_material_tables_match_wgsl_16_byte_alignment_and_sizes() {
        assert_eq!(std::mem::size_of::<NaturalMaterialParams>(), 32);
        assert_eq!(std::mem::align_of::<NaturalMaterialParams>(), 16);
        assert_eq!(NaturalMaterialParams::SHADER_SIZE.get(), 32);
        assert_eq!(NaturalMaterialParams::METADATA.alignment().get(), 16);

        assert_eq!(std::mem::size_of::<BlockMaterialParams>(), 32);
        assert_eq!(std::mem::align_of::<BlockMaterialParams>(), 16);
        assert_eq!(BlockMaterialParams::SHADER_SIZE.get(), 32);
        assert_eq!(BlockMaterialParams::METADATA.alignment().get(), 16);

        assert_eq!(std::mem::size_of::<NaturalMaterialTable>(), 32 * 256);
        assert_eq!(NaturalMaterialTable::SHADER_SIZE.get(), 32 * 256);
        assert_eq!(NaturalMaterialTable::METADATA.alignment().get(), 16);

        assert_eq!(std::mem::size_of::<BlockMaterialTable>(), 32 * 256);
        assert_eq!(BlockMaterialTable::SHADER_SIZE.get(), 32 * 256);
        assert_eq!(BlockMaterialTable::METADATA.alignment().get(), 16);
    }

    #[test]
    fn terrain_extension_populates_gpu_slots_from_registry() {
        let reg = ContentRegistry::builtin_core();
        let ext = TerrainExtension::from_registry(reg);
        let grass = reg.natural_id_by_name("core:grass").unwrap();
        let grass_def = reg.natural(grass).unwrap();
        let gpu_grass = ext.naturals.entries[usize::from(grass.0)];
        assert_eq!(
            gpu_grass.base_color_roughness,
            Vec4::new(
                grass_def.base_color[0],
                grass_def.base_color[1],
                grass_def.base_color[2],
                grass_def.roughness,
            )
        );
        assert_eq!(
            gpu_grass.secondary_color_scale,
            Vec4::new(
                grass_def.secondary_color[0],
                grass_def.secondary_color[1],
                grass_def.secondary_color[2],
                grass_def.detail_scale,
            )
        );

        let wood = reg.block_id_by_name("core:wood").unwrap();
        let wood_def = reg.block(wood).unwrap();
        let gpu_wood = ext.blocks.entries[usize::from(wood.0)];
        assert_eq!(
            gpu_wood.base_color_roughness,
            Vec4::new(
                wood_def.base_color[0],
                wood_def.base_color[1],
                wood_def.base_color[2],
                wood_def.roughness,
            )
        );
        assert_eq!(
            gpu_wood.edge_color_flags,
            Vec4::new(
                wood_def.edge_color[0],
                wood_def.edge_color[1],
                wood_def.edge_color[2],
                1.0,
            )
        );
    }
}
