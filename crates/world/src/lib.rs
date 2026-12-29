//! Verdantor 确定性基础地形生成、单一权威流式调度与共享几何碰撞编辑内核。

mod edit;
mod lighting;
mod lod_overlay;
mod lod_tree;
mod mesh_cache;
mod streamer;
mod terrain_bridge;
mod voxel_world;

pub use content::{
    ContentRegistry, ItemDef, MAX_BLOCK_ID, MAX_ITEM_GRID_SIZE, MAX_NATURAL_ID, MaterialDef,
    MaterialForm, MineCapability, PackMeta, PlaceCapability, RecipeDef, RecipeIngredient,
    ShapeCapability,
};
pub use edit::{BLOCK_AIR, EditOutcome, block_dirty_chunks, natural_dirty_chunks};
pub use lighting::{
    ChunkLight, ChunkLightSummary, LIGHT_EDGE, LightChunkUpdate, LightTileData, LightWorld,
    OpaqueMask,
};
pub use lod_overlay::LodOverlay;
pub use lod_tree::{
    DEFAULT_FOV_Y_RAD, DEFAULT_SSE_VIEWPORT_HEIGHT_PX, LodContentBounds, LodCutDiff, LodQuality,
    LodTree, LodViewParams,
};
pub use physics::{
    BvhNode, CHARACTER_EYE_HEIGHT, CHARACTER_HEIGHT, CHARACTER_RADIUS, CHUNK_SIZE_METERS,
    CapsuleHit, CharacterInput, CharacterState, ChunkCollider, MAX_SLOPE_ANGLE_DEG, MAX_STEP_UP,
    RaycastHit, VOXEL_SIZE_METERS, WorldCollider, character_sweep_aabb, step_character,
};
pub use streamer::{
    AabbCollisionReadiness, AimRaycastOutcome, MeshSwapBatch, StreamerConfig, ThreadBudget,
    VdbUndoError, WorldEvent, WorldStats, WorldStreamer, active_thread_budget,
    compute_thread_budget, world_worker_threads,
};
pub use terrain_bridge::{
    fill_lod_halo, generate_lod_mesh_into, terrain_content_bounds, terrain_generator_from_registry,
    terrain_palette_from_registry,
};
pub use voxel::{LOD_LEVEL_COUNT, LodCoord, MAX_LOD_LEVEL, RegionClass};
pub use voxel_world::{
    ChunkUniformSummary, ColdChunkSource, VoxelWorld, WorldChange, WorldEditReport,
};
pub use worldgen::{TerrainConfig, TerrainGenerator, TerrainPalette, WorldgenScratch};
