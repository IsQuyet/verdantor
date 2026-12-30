//! Verdantor 独立 3D 渲染层：相机与渲染缩放、昼夜光照、统一材质 PBR 着色器、贴图数组、3D 环形光照体、纯视觉 LOD/光照/缓存/流式生产链与底层帧/GPU 计时原语。
//!
//! 本包仅只读消费 `world::VoxelWorld`、`worldgen`、`mesher` 与 `content`，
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

use content::ContentRegistry;
use voxel::NaturalId;
use worldgen::{TerrainConfig, TerrainGenerator, TerrainPalette};

pub use arena_render::terrain_render_plugin;
pub use lighting::{
    ChunkLight, ChunkLightSummary, LIGHT_EDGE, LightChunkUpdate, LightTileData, LightWorld,
    OpaqueMask,
};
pub use lod_tree::{
    ADAPTIVE_LOD_NEAR_PROTECT_M, DEFAULT_FOV_Y_RAD, DEFAULT_SSE_THRESHOLD, LodContentBounds,
    LodCutDiff, LodQuality, LodSplitPolicy, LodTree, LodViewParams, MAX_SSE_THRESHOLD,
    MIN_ADAPTIVE_ERROR_SCALE, MIN_SSE_THRESHOLD, sanitize_sse_threshold_override,
    terrain_content_bounds,
};
pub use visual_streamer::{
    DEFAULT_INTERACTIVE_LIGHT_BUDGET, SchedulingFrustum, ThreadBudget, VisualEvent, VisualStats,
    VisualStreamer, VisualStreamerConfig, VisualSwapBatch, active_thread_budget,
    compute_thread_budget, visual_worker_threads,
};
pub use world_sync::{ActiveVoxelWorld, VisualHost};

/// 初始化期从只读 [`ContentRegistry`] 解析地形所需的自然材质表。
///
/// `grass` / `soil` / `rock` / `sand` 为必需基础材质；`snow` / `glow_crystal` / `magma`
/// 为多生态扩展材质，在最小自定义内容包缺省时安全回退至 `rock`。
pub fn terrain_palette_from_registry(registry: &ContentRegistry) -> Result<TerrainPalette, String> {
    let resolve = |name: &str| -> Result<NaturalId, String> {
        registry
            .natural_id_by_name(name)
            .filter(|id| id.0 != 0)
            .ok_or_else(|| format!("内容包缺少地形必需自然材质 '{name}'"))
    };
    let resolve_opt = |name: &str, fallback: NaturalId| -> NaturalId {
        registry
            .natural_id_by_name(name)
            .filter(|id| id.0 != 0)
            .unwrap_or(fallback)
    };
    let rock = resolve("core:rock")?;
    Ok(TerrainPalette {
        grass: resolve("core:grass")?,
        soil: resolve("core:soil")?,
        rock,
        sand: resolve("core:sand")?,
        snow: resolve_opt("core:snow", rock),
        glow_crystal: resolve_opt("core:glow_crystal", rock),
        magma: resolve_opt("core:magma", rock),
    })
}

/// 从指定 [`ContentRegistry`] 一次性解析地形材质调色板并构造 [`TerrainGenerator`]。
pub fn terrain_generator_from_registry(
    config: TerrainConfig,
    registry: &ContentRegistry,
) -> Result<TerrainGenerator, String> {
    let palette = terrain_palette_from_registry(registry)?;
    TerrainGenerator::with_palette(config, palette)
}
