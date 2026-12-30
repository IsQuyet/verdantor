//! Verdantor 纯权威模拟与玩法规则库：空间背包、快捷栏纯引用、多形状建造事务、SDF 塑形与体素拾取破坏。
//!
//! 全部读写规则通过极薄的 [`SimulationWorld`] 接口访问权威体素世界，不绑定视觉驻留、持久化或窗口生命周期。

mod interaction;
mod inventory;
mod placement;
mod sculpt;
mod spawn;
mod world_access;

pub use interaction::{
    MinedVoxel, PickedVoxel, break_natural_voxel, break_voxel, pick_voxel, pick_voxel_from_hit,
};
pub use inventory::{
    DEFAULT_INVENTORY_HEIGHT, DEFAULT_INVENTORY_WIDTH, ItemInstance, MoveOutcome, PlayMode,
    PlayerProfile, SpatialInventory, rotated_dims,
};
pub use placement::{
    DEFAULT_DOCK_SLOTS, DockEntry, DockSlotStatus, DockTarget, MAX_PLACEMENT_SIZE,
    NaturalPlacementMode, PlacementContext, PlacementOutcome, PlacementPreview, PlacementRequest,
    PlacementShape, PlayerAabb, QuickAccessBar, ResolvedDockSlot, execute_placement_transaction,
    generate_shape_voxels, preview_placement, sample_placement_candidates,
};
pub use sculpt::{
    MAX_SCULPT_RADIUS, MAX_SCULPT_STRENGTH_LEVEL, SCULPT_STRENGTH_VALUES, SculptContext,
    SculptMode, SculptOutcome, execute_sdf_sculpt, preview_sdf_sculpt,
};
pub use spawn::{SafeSpawnQuery, SafeSpawnResult, find_safe_spawn};
pub use world_access::{SimulationWorld, WorldPhysicsSource};
