use bevy_app::{App, Plugin};
use bevy_asset::{Asset, AssetPath, Handle};
use bevy_image::Image;
use bevy_mesh::{Mesh, MeshVertexBufferLayoutRef};
use bevy_pbr::{
    ExtendedMaterial, MaterialExtension, MaterialExtensionKey, MaterialExtensionPipeline,
    MaterialPlugin, StandardMaterial,
};
use bevy_reflect::Reflect;
use bevy_render::{
    render_resource::{AsBindGroup, RenderPipelineDescriptor, SpecializedMeshPipelineError},
    storage::ShaderBuffer,
};
use bevy_shader::{ShaderDefVal, ShaderRef, load_shader_library};

use super::{
    TerrainUniform,
    mesh::{ATTRIBUTE_BARYCENTRIC, ATTRIBUTE_MATERIAL_SPAN},
};

/// 同一自然材质管线的求值方式，不把缺失内容外观当作几何检查。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Reflect)]
pub enum ShadingMode {
    /// 使用冻结内容的纹理和表面规则。
    #[default]
    Content,
    /// 显式检查实际几何，不要求语义测试内容具有外观。
    Geometry,
}

impl ShadingMode {
    pub(crate) const fn shader_value(self) -> u32 {
        match self {
            Self::Content => 0,
            Self::Geometry => 1,
        }
    }
}

/// 自然地表沿用标准 PBR 灯光、阴影和场景网格管线。
///
/// 当前能力为不透明、无位移、无法线贴图的前向表面，标准 prepass 与 shadow
/// 只处理同一几何。不能通过修改 base 的 alpha 或 renderer method 宣称其他路径已接入。
pub type TerrainMaterial = ExtendedMaterial<StandardMaterial, TerrainExtension>;

/// 自然地表的实际资源绑定，由受检准备结果构造。
#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
pub struct TerrainExtension {
    #[uniform(100)]
    pub(crate) uniform: TerrainUniform,
    #[texture(101, dimension = "2d_array")]
    pub(crate) image: Handle<Image>,
    #[storage(103, read_only, visibility(fragment))]
    pub(crate) surfaces: Handle<ShaderBuffer>,
    #[storage(104, read_only, visibility(fragment))]
    pub(crate) naturals: Handle<ShaderBuffer>,
    #[storage(105, read_only, visibility(fragment))]
    pub(crate) hard_neighbors: Handle<ShaderBuffer>,
    #[storage(106, read_only, visibility(fragment))]
    pub(crate) influences: Handle<ShaderBuffer>,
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
        // 主通道也携带相机 prepass bits，不能据那些 bits 误改阴影输入布局。
        let main_pass = descriptor.vertex.shader_defs.iter().any(|value| {
            matches!(value, ShaderDefVal::Bool(name, true) if name.as_ref() == "MESH_PIPELINE")
        });
        if main_pass {
            descriptor.vertex.buffers = vec![layout.0.get_layout(&[
                Mesh::ATTRIBUTE_POSITION.at_shader_location(0),
                Mesh::ATTRIBUTE_NORMAL.at_shader_location(1),
                Mesh::ATTRIBUTE_UV_0.at_shader_location(2),
                ATTRIBUTE_MATERIAL_SPAN.at_shader_location(8),
                ATTRIBUTE_BARYCENTRIC.at_shader_location(9),
            ])?];
        }
        Ok(())
    }
}

fn terrain_shader() -> ShaderRef {
    ShaderRef::Path(
        AssetPath::from_path_buf(bevy_asset::embedded_path!("terrain.wesl"))
            .with_source("embedded"),
    )
}

/// 注册正式自然材质与其实际使用的内嵌 shader 模块。
pub struct TerrainPlugin;

impl Plugin for TerrainPlugin {
    fn build(&self, app: &mut App) {
        load_shader_library!(app, "types.wesl");
        load_shader_library!(app, "evaluation.wesl");
        load_shader_library!(app, "terrain.wesl");
        app.add_plugins(MaterialPlugin::<TerrainMaterial>::default());
        crate::scene::release::install(app);
    }
}
