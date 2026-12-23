use std::{fs, io, path::Path};

use redb::{
    ReadOnlyDatabase, ReadableDatabase, ReadableTable, ReadableTableMetadata, TableDefinition,
};
use voxel::ChunkCoord;

use super::{
    WorldStorage,
    codec::{decode_chunk_key, decode_chunk_record, decode_player_record_toml},
    meta::{LEGACY_LOG_FILE, META_FILE, REDB_FILE, WorldMeta},
    redb_io::{
        CHUNK_DIFFS_TABLE, COARSE_LOD_CACHE_TABLE, META_RECORD_KEY, META_TABLE, PLAYER_STATE_KEY,
        PLAYER_STATE_TABLE, REGION_ENTITIES_TABLE, WORLD_INSTANCE_ID_KEY, WORLD_INSTANCE_ID_LEN,
        redb_err_to_io,
    },
};

/// 单个损坏或不可读区块记录的只读检查摘要。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkRecordAnomaly {
    pub coord: ChunkCoord,
    pub reason: String,
}

/// 单文件 `world.redb` 的轻量只读诊断快照（绝不修改数据库文件）。
#[derive(Debug, Clone, PartialEq)]
pub struct WorldStorageInspection {
    pub db_bytes: u64,
    pub sidecar_meta: Option<WorldMeta>,
    pub db_meta: Option<WorldMeta>,
    pub meta_entries: u64,
    pub player_state_entries: u64,
    pub valid_player_state: bool,
    pub chunk_diff_entries: u64,
    pub valid_chunk_diffs: u64,
    pub reserved_coarse_lod_entries: u64,
    pub reserved_region_entity_entries: u64,
    pub anomalies: Vec<String>,
    pub corrupt_chunks: Vec<ChunkRecordAnomaly>,
}

/// 轻量只读检查指定世界目录中的 `world.meta` 与 `world.redb`（绝不修改数据库文件）。
pub fn inspect_world_storage(dir: impl AsRef<Path>) -> io::Result<WorldStorageInspection> {
    let dir = dir.as_ref();
    let db_path = dir.join(REDB_FILE);
    let legacy_log_path = dir.join(LEGACY_LOG_FILE);

    let fs_meta = match fs::symlink_metadata(&db_path) {
        Ok(m) => m,
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            if fs::symlink_metadata(&legacy_log_path).is_ok() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "unsupported legacy chunks.log save format",
                ));
            }
            return Err(err);
        }
        Err(err) => return Err(err),
    };
    if !fs_meta.is_file() || fs_meta.len() == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "corrupted or empty world.redb",
        ));
    }

    let db = ReadOnlyDatabase::open(&db_path).map_err(|e| redb_err_to_io(e.into()))?;
    let res = inspect_readable_db(&db, dir, fs_meta.len());
    let close_res = db.close().map_err(|e| redb_err_to_io(e.into()));
    let inspection = res?;
    close_res?;
    Ok(inspection)
}

pub(super) fn inspect_readable_db(
    db: &impl ReadableDatabase,
    dir: &Path,
    db_bytes: u64,
) -> io::Result<WorldStorageInspection> {
    let mut anomalies = Vec::new();
    let sidecar_meta = match fs::symlink_metadata(dir.join(META_FILE)) {
        Ok(_) => match WorldStorage::read_meta(dir) {
            Ok(m) => Some(m),
            Err(err) => {
                anomalies.push(format!("sidecar world.meta error: {err}"));
                None
            }
        },
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            anomalies.push("missing sidecar world.meta".to_owned());
            None
        }
        Err(err) => {
            anomalies.push(format!("sidecar world.meta access error: {err}"));
            None
        }
    };

    let read_txn = db.begin_read().map_err(|e| redb_err_to_io(e.into()))?;

    let mut db_meta = None;
    let mut meta_entries = 0_u64;
    match read_txn.open_table(META_TABLE) {
        Ok(table) => {
            meta_entries = table.len().map_err(|e| redb_err_to_io(e.into()))?;
            match table
                .get(META_RECORD_KEY)
                .map_err(|e| redb_err_to_io(e.into()))?
            {
                Some(val) => match WorldMeta::decode(val.value()) {
                    Ok(m) => db_meta = Some(m),
                    Err(err) => anomalies.push(format!("corrupt db world_meta record: {err}")),
                },
                None => anomalies.push("missing db world_meta record".to_owned()),
            }
            if let Some(raw_id) = table
                .get(WORLD_INSTANCE_ID_KEY)
                .map_err(|e| redb_err_to_io(e.into()))?
                && raw_id.value().len() != WORLD_INSTANCE_ID_LEN
            {
                anomalies.push(format!(
                    "invalid world_instance_id length in world_meta: {} bytes (expected {WORLD_INSTANCE_ID_LEN})",
                    raw_id.value().len()
                ));
            }
        }
        Err(redb::TableError::TableDoesNotExist(_)) => {
            anomalies.push("missing world_meta table".to_owned());
        }
        Err(err) => return Err(redb_err_to_io(err.into())),
    }

    if let (Some(sidecar), Some(in_db)) = (&sidecar_meta, &db_meta)
        && sidecar != in_db
    {
        anomalies.push("sidecar world.meta differs from world_meta table".to_owned());
    }

    let mut player_state_entries = 0_u64;
    let mut valid_player_state = false;
    match read_txn.open_table(PLAYER_STATE_TABLE) {
        Ok(table) => {
            player_state_entries = table.len().map_err(|e| redb_err_to_io(e.into()))?;
            match table
                .get(PLAYER_STATE_KEY)
                .map_err(|e| redb_err_to_io(e.into()))?
            {
                Some(val) => match decode_player_record_toml(val.value()) {
                    Ok(_) => valid_player_state = true,
                    Err(err) => anomalies.push(format!("corrupt db player_state record: {err}")),
                },
                None => anomalies.push("missing db player_state record".to_owned()),
            }
        }
        Err(redb::TableError::TableDoesNotExist(_)) => {
            anomalies.push("missing player_state table".to_owned());
        }
        Err(err) => return Err(redb_err_to_io(err.into())),
    }

    let mut chunk_diff_entries = 0_u64;
    let mut valid_chunk_diffs = 0_u64;
    let mut corrupt_chunks = Vec::new();
    match read_txn.open_table(CHUNK_DIFFS_TABLE) {
        Ok(table) => {
            chunk_diff_entries = table.len().map_err(|e| redb_err_to_io(e.into()))?;
            for item in table.iter().map_err(|e| redb_err_to_io(e.into()))? {
                let (key, val) = item.map_err(|e| redb_err_to_io(e.into()))?;
                let coord = decode_chunk_key(&key.value());
                match decode_chunk_record(coord, val.value()) {
                    Ok(_) => valid_chunk_diffs += 1,
                    Err(err) => {
                        let reason = err.to_string();
                        anomalies.push(format!(
                            "corrupt chunk_diffs record at ({}, {}, {}): {reason}",
                            coord.x, coord.y, coord.z
                        ));
                        corrupt_chunks.push(ChunkRecordAnomaly { coord, reason });
                    }
                }
            }
        }
        Err(redb::TableError::TableDoesNotExist(_)) => {
            anomalies.push("missing chunk_diffs table".to_owned());
        }
        Err(err) => return Err(redb_err_to_io(err.into())),
    }

    let reserved_coarse_lod_entries = optional_table_len(&read_txn, COARSE_LOD_CACHE_TABLE)?;
    let reserved_region_entity_entries = optional_table_len(&read_txn, REGION_ENTITIES_TABLE)?;

    Ok(WorldStorageInspection {
        db_bytes,
        sidecar_meta,
        db_meta,
        meta_entries,
        player_state_entries,
        valid_player_state,
        chunk_diff_entries,
        valid_chunk_diffs,
        reserved_coarse_lod_entries,
        reserved_region_entity_entries,
        anomalies,
        corrupt_chunks,
    })
}

fn optional_table_len<K: redb::Key + 'static, V: redb::Value + 'static>(
    read_txn: &redb::ReadTransaction,
    def: TableDefinition<'_, K, V>,
) -> io::Result<u64> {
    match read_txn.open_table(def) {
        Ok(table) => table.len().map_err(|e| redb_err_to_io(e.into())),
        Err(redb::TableError::TableDoesNotExist(_)) => Ok(0),
        Err(err) => Err(redb_err_to_io(err.into())),
    }
}
