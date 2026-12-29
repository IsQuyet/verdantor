//! Verdantor 独立近身碰撞派生、BVH 查询、射线拾取与运动学胶囊角色控制内核。

mod character;
mod collision;
mod physics_world;

pub use character::{
    CHARACTER_EYE_HEIGHT, CHARACTER_HEIGHT, CHARACTER_RADIUS, CharacterInput, CharacterState,
    MAX_SLOPE_ANGLE_DEG, MAX_STEP_UP, character_sweep_aabb, step_character,
};
pub use collision::{
    BvhNode, CHUNK_SIZE_METERS, CapsuleHit, ChunkCollider, RaycastHit, VOXEL_SIZE_METERS,
    WorldCollider, aabb_overhang_chunk_bounds, collect_ray_overhang_chunks, normalize_ray,
};
pub use physics_world::{DEFAULT_RETENTION_PAD_CHUNKS, PhysicsVoxelSource, PhysicsWorld};
