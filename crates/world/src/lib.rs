//! Verdantor 纯净多尺度权威体素世界数据核：管理 `VdbVolume`、程序化地形基线、稀疏 `LodOverlay`
//! 脏块覆盖索引、冷块只读接口、权威编辑/撤销与单调变更通知。
//!
//! 本包仅依赖 `voxel` 与 `worldgen`，不包含构网、物理碰撞、光照、流式调度或持久化实现。

mod edit;
mod lod_overlay;
mod voxel_world;

pub use edit::{BLOCK_AIR, EditOutcome, block_dirty_chunks, natural_dirty_chunks};
pub use lod_overlay::{LodOverlay, edited_voxels_touch_lod_halo};
pub use voxel_world::{
    ActiveAnchorId, ChunkUniformSummary, ColdChunkSource, DEFAULT_ACTIVE_ANCHOR_RADIUS,
    LOCAL_PLAYER_ANCHOR, VdbUndoError, VoxelWorld, WorldChange, WorldEditReport,
};
