//! Verdantor 独立 3D 渲染层：相机与渲染缩放、昼夜光照、统一材质 PBR 着色器、贴图数组、3D 环形光照体、纯视觉 LOD/光照/缓存/流式生产链与底层帧/GPU 计时原语。
//!
//! 新增纯视觉生产链仅只读消费 `world::VoxelWorld`、`worldgen`、`mesher` 与 `content`，
//! 零引用 `client`、物理碰撞、模拟规则与持久化层。

pub mod arena;
pub mod arena_render;
pub mod camera;
pub mod config;
pub mod day_night;
pub mod light_volume;
pub mod lighting;
pub mod lod_tree;
pub mod material;
pub mod mesh_cache;
pub mod mesh_pack;
pub mod pbr_atlas;
pub mod telemetry;
pub mod visual_streamer;
pub mod world_sync;

pub use lighting::{
    ChunkLight, ChunkLightSummary, LIGHT_EDGE, LightChunkUpdate, LightTileData, LightWorld,
    OpaqueMask,
};
pub use lod_tree::{
    DEFAULT_FOV_Y_RAD, DEFAULT_SSE_VIEWPORT_HEIGHT_PX, LodContentBounds, LodCutDiff, LodQuality,
    LodTree, LodViewParams, terrain_content_bounds,
};
pub use visual_streamer::{
    DEFAULT_INTERACTIVE_LIGHT_BUDGET, ThreadBudget, VisualEvent, VisualStats, VisualStreamer,
    VisualStreamerConfig, VisualSwapBatch, active_thread_budget, compute_thread_budget,
    visual_worker_threads,
};
