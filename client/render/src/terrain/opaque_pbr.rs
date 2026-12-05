//! 地形共用标准 PBR 绑定，几何预通道交给 Bevy 的默认着色器。

use bevy_asset::Asset;
use bevy_ecs::system::SystemParamItem;
use bevy_material::OpaqueRendererMethod;
use bevy_mesh::MeshVertexBufferLayoutRef;
use bevy_pbr::{Material, MaterialPipeline, MaterialPipelineKey, StandardMaterial};
use bevy_reflect::Reflect;
use bevy_render::{
    render_resource::{
        AsBindGroup, AsBindGroupError, BindGroupBuilder, BindGroupLayout, BindGroupLayoutEntry,
        BindlessDescriptor, BindlessSlabResourceLimit, RenderPipelineDescriptor,
        SpecializedMeshPipelineError,
    },
    renderer::RenderDevice,
};

/// 不透明前向地形的标准 PBR 参数与绑定。
///
/// 现有地形的预通道只需要固定三角形覆盖与深度。默认几何着色器保留不支持原生
/// 深度裁剪时的模拟路径；原生纯深度时，Bevy 可省略逐材质绑定并合批。
#[derive(Asset, Reflect, Debug, Clone)]
pub struct OpaqueTerrainPbr(StandardMaterial);

impl OpaqueTerrainPbr {
    pub(super) fn terrain() -> Self {
        Self(StandardMaterial {
            perceptual_roughness: 0.95,
            opaque_render_method: OpaqueRendererMethod::Forward,
            ..StandardMaterial::default()
        })
    }
}

impl AsBindGroup for OpaqueTerrainPbr {
    type Data = <StandardMaterial as AsBindGroup>::Data;
    type Param = <StandardMaterial as AsBindGroup>::Param;

    fn label() -> &'static str {
        <StandardMaterial as AsBindGroup>::label()
    }

    fn bind_group_data(&self) -> Self::Data {
        self.0.bind_group_data()
    }

    fn build_bind_group(
        &self,
        layout: &BindGroupLayout,
        render_device: &RenderDevice,
        param: &mut SystemParamItem<'_, '_, Self::Param>,
        force_no_bindless: bool,
        output: &mut BindGroupBuilder,
    ) -> Result<(), AsBindGroupError> {
        self.0
            .build_bind_group(layout, render_device, param, force_no_bindless, output)
    }

    fn bind_group_layout_entries(
        render_device: &RenderDevice,
        force_no_bindless: bool,
    ) -> Vec<BindGroupLayoutEntry> {
        StandardMaterial::bind_group_layout_entries(render_device, force_no_bindless)
    }

    fn bindless_descriptor() -> Option<BindlessDescriptor> {
        StandardMaterial::bindless_descriptor()
    }

    fn bindless_slot_count() -> Option<BindlessSlabResourceLimit> {
        StandardMaterial::bindless_slot_count()
    }

    fn bindless_supported(render_device: &RenderDevice) -> bool {
        StandardMaterial::bindless_supported(render_device)
    }
}

impl Material for OpaqueTerrainPbr {
    fn opaque_render_method(&self) -> OpaqueRendererMethod {
        self.0.opaque_render_method()
    }

    fn specialize(
        pipeline: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        layout: &MeshVertexBufferLayoutRef,
        key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        StandardMaterial::specialize(
            pipeline,
            descriptor,
            layout,
            MaterialPipelineKey::<StandardMaterial> {
                mesh_key: key.mesh_key,
                bind_group_data: key.bind_group_data,
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use bevy_pbr::Material;
    use bevy_shader::ShaderRef;

    use crate::TerrainMaterial;

    #[test]
    fn terrain_prepass_inherits_only_default_geometry_shaders() {
        assert!(matches!(
            TerrainMaterial::prepass_vertex_shader(),
            ShaderRef::Default
        ));
        assert!(matches!(
            TerrainMaterial::prepass_fragment_shader(),
            ShaderRef::Default
        ));
    }
}
