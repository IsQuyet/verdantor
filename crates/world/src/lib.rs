//! Verdantor 确定性基础地形生成、单一权威流式调度与共享几何碰撞编辑内核。

mod character;
mod collision;
mod content;
mod edit;
mod lod;
mod lod_overlay;
mod saves;
mod storage;
mod streamer;
mod worldgen;

pub use character::{
    CHARACTER_EYE_HEIGHT, CHARACTER_HEIGHT, CHARACTER_RADIUS, CharacterInput, CharacterState,
    MAX_SLOPE_ANGLE_DEG, MAX_STEP_UP, step_character,
};
pub use collision::{
    BvhNode, CHUNK_SIZE_METERS, CapsuleHit, ChunkCollider, RaycastHit, VOXEL_SIZE_METERS,
    WorldCollider,
};
pub use content::{
    ContentRegistry, MAX_BLOCK_ID, MAX_NATURAL_ID, MaterialDef, MaterialForm, PackMeta,
};
pub use edit::{BLOCK_AIR, EditOutcome, MinedVoxel, PickedVoxel, pick_natural_break_and_place};
pub use lod::{LOD_LEVEL_COUNT, LodCoord, MAX_LOD_LEVEL};
pub use saves::{
    WorldSummary, create_world_dir, delete_world_dir, list_worlds, next_default_world_name,
    parse_seed_input, sanitize_world_name,
};
pub use storage::{StorageStats, WorldMeta, WorldStorage};
pub use streamer::{StreamerConfig, WorldEvent, WorldStats, WorldStreamer};
pub use worldgen::{TerrainConfig, TerrainGenerator, TerrainPalette, WorldgenScratch};
