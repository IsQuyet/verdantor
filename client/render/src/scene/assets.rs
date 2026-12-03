use std::sync::Arc;

use bevy_asset::{Assets, Handle};
use bevy_image::Image;
use bevy_mesh::Mesh;
use bevy_render::storage::ShaderBuffer;

use crate::terrain::{ContentGpuAssets, TerrainMaterial};

use super::release::GpuReleases;

/// 安装自然材质资产组实际需要的四类资源，不持有世界或通用上下文。
pub struct SceneAssets<'a> {
    /// Chunk-local 标准网格。
    pub meshes: &'a mut Assets<Mesh>,
    /// 标准 PBR 自然材质。
    pub materials: &'a mut Assets<TerrainMaterial>,
    /// 共享内容表与独占权重缓冲。
    pub buffers: &'a mut Assets<ShaderBuffer>,
    /// 冻结内容的共享颜色纹理数组。
    pub images: &'a mut Assets<Image>,
}

pub(super) struct AssetGroup {
    pub(super) mesh: Handle<Mesh>,
    pub(super) material: Handle<TerrainMaterial>,
    pub(super) buffer: Handle<ShaderBuffer>,
    pub(super) content: Arc<ContentGpuAssets>,
    pub(super) bytes: usize,
    #[cfg(feature = "profiling")]
    pub(super) profiling_tag: super::packing::PackKey,
}

impl AssetGroup {
    pub(super) fn remove(self, assets: &mut SceneAssets<'_>, releases: &GpuReleases) {
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(target: "verdantor::profiling", "render.scene.reclaim", key = ?self.profiling_tag.key, ticket = self.profiling_tag.ticket.value(), mode = ?self.profiling_tag.mode, bytes = self.bytes).entered();
        let Self {
            mesh,
            material,
            buffer,
            content,
            ..
        } = self;
        let (mesh_id, material_id, buffer_id) = (mesh.id(), material.id(), buffer.id());
        releases.record([
            mesh_id.untyped(),
            material_id.untyped(),
            buffer_id.untyped(),
        ]);
        assets.meshes.remove(mesh_id);
        assets.materials.remove(material_id);
        assets.buffers.remove(buffer_id);
        drop(content);
        #[cfg(feature = "profiling")]
        tracing::info!(target: "verdantor::profiling", key = ?self.profiling_tag.key, ticket = self.profiling_tag.ticket.value(), mode = ?self.profiling_tag.mode, bytes = self.bytes, "render.scene.reclaimed");
    }
}
