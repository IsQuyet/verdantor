//! Verdantor 纯持久化能力库：单文件 ACID `world.redb`、旁侧 `world.meta` 快读（双 CRC32）、
//! `world_instance_id` 防串档、原子临时文件替换、坏档诊断隔离与无锁世界目录健康扫描。

mod player_state;
mod saves;
mod storage;

pub use player_state::{
    DEFAULT_PERSISTED_INVENTORY_HEIGHT, DEFAULT_PERSISTED_INVENTORY_WIDTH,
    MAX_PERSISTED_INVENTORY_DIM, MAX_PERSISTED_PLACEMENT_SIZE, MAX_PERSISTED_SCULPT_RADIUS,
    MAX_PERSISTED_SCULPT_STRENGTH, PERSISTED_DOCK_SLOTS, PersistedDockEntry, PersistedDockState,
    PersistedDockTarget, PersistedItemInstance, PersistedNaturalPlacementMode,
    PersistedPlacementContext, PersistedPlacementShape, PersistedPlayMode, PersistedPlayerState,
    PersistedSculptContext, PersistedSculptMode,
};

pub use saves::{
    MAX_WORLD_DISPLAY_NAME_CHARS, WorldHealth, WorldSummary, create_world_dir, delete_world_dir,
    inspect_world_health, is_date_crockford_world_dir_name, list_worlds, next_default_world_name,
    normalize_world_display_name, parse_seed_input,
};
pub use storage::{
    CheckpointResult, ChunkRecordAnomaly, DEFAULT_WORLD_SEED, META_FILE, META_FORMAT_VERSION,
    PeekedUniformSummary, REDB_FILE, SaveCheckpoint, StorageStats, WorldMeta, WorldStorage,
    WorldStorageInspection, crc32, inspect_world_storage,
};

#[cfg(feature = "test-support")]
pub mod test_support {
    //! 仅供跨 crate 集成测试使用的 `redb` 故障注入与载荷构造辅助函数。

    pub use super::storage::{
        corrupt_live_chunk, create_toggleable_storage, inject_corrupt_chunk_record,
        make_valid_crc_bad_payload_chunk_record,
    };
}
