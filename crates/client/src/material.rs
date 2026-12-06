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

use crate::mesh_pack::{ATTRIBUTE_MAT_IDS, ATTRIBUTE_MAT_WEIGHTS};

/// 全世界唯一共享的地形 PBR 材质类型。
pub type TerrainMaterial = ExtendedMaterial<StandardMaterial, TerrainExtension>;

/// 供 `TerrainPlugin` 持有的唯一材质句柄，确保全地形所有 Chunk 自动合批。
#[derive(Resource, Clone)]
pub struct SharedTerrainMaterial(pub Handle<TerrainMaterial>);

#[derive(Clone, Copy, Default, Debug, Reflect, ShaderType)]
pub struct TerrainUniform {
    pub world_offset: Vec4,
}

/// 极简地形材质扩展：零逐块缓冲、零二级纹理查找，只传递全局世界锚点偏移。
#[derive(Asset, AsBindGroup, Reflect, Debug, Clone, Default)]
pub struct TerrainExtension {
    #[uniform(100)]
    pub uniform: TerrainUniform,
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
pub struct TerrainPlugin;

impl Plugin for TerrainPlugin {
    fn build(&self, app: &mut App) {
        load_shader_library!(app, "terrain.wesl");
        app.add_plugins(MaterialPlugin::<TerrainMaterial>::default());

        let material = app
            .world_mut()
            .resource_mut::<Assets<TerrainMaterial>>()
            .add(ExtendedMaterial {
                base: StandardMaterial {
                    perceptual_roughness: 0.9,
                    opaque_render_method: OpaqueRendererMethod::Forward,
                    ..default()
                },
                extension: TerrainExtension::default(),
            });
        app.insert_resource(SharedTerrainMaterial(material));
    }
}
