//! Verdantor 确定性基础地形生成、单一权威流式调度与共享几何碰撞编辑内核。

mod character;
mod collision;
mod content;
mod edit;
mod inventory;
mod lighting;
mod lod;
mod lod_overlay;
mod lod_tree;
mod mesh_cache;
mod placement;
mod saves;
mod sculpt;
mod storage;
mod streamer;
mod worldgen;

pub use character::{
    CHARACTER_EYE_HEIGHT, CHARACTER_HEIGHT, CHARACTER_RADIUS, CharacterInput, CharacterState,
    MAX_SLOPE_ANGLE_DEG, MAX_STEP_UP, character_sweep_aabb, step_character,
};
pub use collision::{
    BvhNode, CHUNK_SIZE_METERS, CapsuleHit, ChunkCollider, RaycastHit, VOXEL_SIZE_METERS,
    WorldCollider,
};
pub use content::{
    ContentRegistry, ItemDef, MAX_BLOCK_ID, MAX_ITEM_GRID_SIZE, MAX_NATURAL_ID, MaterialDef,
    MaterialForm, MineCapability, PackMeta, PlaceCapability, RecipeDef, RecipeIngredient,
    ShapeCapability,
};
pub use edit::{BLOCK_AIR, EditOutcome, MinedVoxel, PickedVoxel, pick_voxel, pick_voxel_from_hit};
pub use inventory::{
    DEFAULT_INVENTORY_HEIGHT, DEFAULT_INVENTORY_WIDTH, ItemInstance, MoveOutcome, PlayMode,
    PlayerProfile, SpatialInventory, rotated_dims,
};
pub use lighting::{
    ChunkLight, ChunkLightSummary, LIGHT_EDGE, LightChunkUpdate, LightTileData, LightWorld,
    OpaqueMask,
};
pub use lod::{LOD_LEVEL_COUNT, LodCoord, MAX_LOD_LEVEL};
pub use lod_tree::{
    DEFAULT_ASPECT_RATIO, DEFAULT_FOV_Y_RAD, DEFAULT_SSE_VIEWPORT_HEIGHT_PX,
    FRUSTUM_GUARD_ANGLE_RAD, LodContentBounds, LodCutDiff, LodQuality, LodTree, LodViewParams,
    MIN_GEOM_ERROR_SCALE, NEAR_OMNI_RADIUS_M, NodeEval, OFFSCREEN_TAU_MULTIPLIER, RegionClass,
};
pub use placement::{
    DEFAULT_DOCK_SLOTS, DockEntry, DockSlotStatus, DockTarget, MAX_PLACEMENT_SIZE,
    NaturalPlacementMode, PlacementContext, PlacementOutcome, PlacementPreview, PlacementRequest,
    PlacementShape, PlayerAabb, QuickAccessBar, ResolvedDockSlot, execute_placement_transaction,
    generate_shape_voxels, preview_placement, sample_placement_candidates,
};
pub use saves::{
    MAX_WORLD_DISPLAY_NAME_CHARS, WorldHealth, WorldSummary, create_world_dir, delete_world_dir,
    inspect_world_health, is_date_crockford_world_dir_name, list_worlds, next_default_world_name,
    normalize_world_display_name, parse_seed_input,
};
pub use sculpt::{
    MAX_SCULPT_RADIUS, MAX_SCULPT_STRENGTH_LEVEL, SCULPT_STRENGTH_VALUES, SculptContext,
    SculptMode, SculptOutcome, execute_sdf_sculpt, preview_sdf_sculpt,
};
pub use storage::{
    CheckpointResult, ChunkRecordAnomaly, SaveCheckpoint, StorageStats, WorldMeta, WorldStorage,
    WorldStorageInspection, inspect_world_storage,
};
pub use streamer::{
    AabbCollisionReadiness, AimRaycastOutcome, MeshSwapBatch, StreamerConfig, ThreadBudget,
    VdbUndoError, WorldEvent, WorldStats, WorldStreamer, active_thread_budget,
    compute_thread_budget, world_worker_threads,
};
pub use worldgen::{
    DEFAULT_CAVE_MOUTH_DEPTH_VOXELS, MacroShellClass, TerrainConfig, TerrainFieldMode,
    TerrainGenerator, TerrainPalette, WorldgenScratch,
};

#[doc(hidden)]
pub use {serde, toml};
