//! 客户端显示投影，不持有权威状态，也不把渐进显示结果用作确认交互几何。
//!
//! CPU 计算使用宿主注入的共享池。任务只读不可变邻域，显示按作用域和取快照票号采用，
//! 不用世界提交号、列版本大小或相机锚点决定显示先后。

mod appearance;
mod config;
mod display;
mod error;
mod identity;
mod mesh_asset;
mod scene;
mod task;
mod terrain;
mod view;

pub use appearance::{AppearanceError, MaterialInfluence, MaterialMixtures};
pub use config::{DisplayBudget, DisplayLimits};
pub use display::{
    DisplayEnd, DisplayIssue, DisplayProgress, DisplayRecord, DisplayShutdown, DisplayStats,
    DisplayTicket, NaturalDisplay,
};
pub use error::DisplayError;
pub use identity::DisplayGroupId;
pub use mesh_asset::{
    NaturalMeshAsset, chunk_translation, prepare_display_mesh, prepare_natural_mesh,
};
pub use scene::{
    NaturalChunk, NaturalScene, SceneAssets, SceneBudget, SceneError, SceneLimits, SceneProgress,
    SceneRetirement, SceneStats,
};
pub use terrain::{
    ContentGpuAssets, ContentGpuLimits, ContentGpuPlan, PackedTerrainMesh, PreparedTerrainMesh,
    ShadingMode, TerrainError, TerrainExtension, TerrainInfluence, TerrainLayout, TerrainMaterial,
    TerrainPlugin, TerrainResources, pack_terrain_mesh, prepare_terrain_mesh,
};
pub use view::{DisplayMemoryBreakdown, DisplayMesh, NaturalView};
