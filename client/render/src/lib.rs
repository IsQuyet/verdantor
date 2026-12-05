//! 客户端图形场景：打包冻结的 CPU 地形、按帧提交图形资源并推进退役。
//!
//! 后台打包复用显示任务使用的计算池，场景采用前复核显示实例、票号与来源。
//! 图形资源的安装与回收独立于确认副本和权威交互几何。

mod mesh_asset;
mod scene;
mod terrain;

pub use mesh_asset::{
    NaturalMeshAsset, chunk_translation, prepare_display_mesh, prepare_natural_mesh,
};
pub use scene::{
    NaturalChunk, NaturalScene, SceneAdvance, SceneAssets, SceneBudget, SceneError, SceneLimits,
    SceneProgress, SceneRetirement, SceneStats,
};
pub use terrain::{
    ContentGpuAssets, ContentGpuLimits, ContentGpuPlan, PackedTerrainMesh, PreparedTerrainMesh,
    ShadingMode, TerrainError, TerrainExtension, TerrainInfluence, TerrainLayout, TerrainMaterial,
    TerrainPlugin, TerrainResources, pack_terrain_mesh, prepare_terrain_mesh,
};
