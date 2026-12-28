use std::{
    collections::HashSet,
    fs, io,
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

use redb::{
    CompactionMode, Database, ReadOnlyDatabase, ReadableDatabase, ReadableTable,
    ReadableTableMetadata, TableDefinition,
};
use voxel::ChunkCoord;

#[cfg(test)]
use super::codec::encode_chunk_key;
#[cfg(test)]
use super::meta::REDB_FILE;
use super::{
    WorldStorage,
    codec::{
        decode_chunk_key, decode_player_record_toml, encode_player_record, validate_chunk_record,
    },
    meta::{META_FILE, WorldMeta, write_meta_atomic},
};
use content::ContentRegistry;

use crate::inventory::PlayerProfile;

pub(super) const REDB_CACHE_BYTES: usize = 32 * 1024 * 1024;

pub(super) const META_TABLE: TableDefinition<'_, &str, &[u8]> = TableDefinition::new("world_meta");
pub(super) const META_RECORD_KEY: &str = "world_meta";
pub(super) const WORLD_INSTANCE_ID_KEY: &str = "world_instance_id";
pub(super) const WORLD_INSTANCE_ID_LEN: usize = 16;
pub(super) const PLAYER_STATE_TABLE: TableDefinition<'_, &str, &[u8]> =
    TableDefinition::new("player_state");
pub(super) const PLAYER_STATE_KEY: &str = "local";
pub(super) const CHUNK_DIFFS_TABLE: TableDefinition<'_, [u8; 24], &[u8]> =
    TableDefinition::new("chunk_diffs");
pub(super) const COARSE_LOD_CACHE_TABLE: TableDefinition<'_, &[u8], &[u8]> =
    TableDefinition::new("coarse_lod_cache");
pub(super) const REGION_ENTITIES_TABLE: TableDefinition<'_, &[u8], &[u8]> =
    TableDefinition::new("region_entities");

pub(super) fn lock_poisoned() -> io::Error {
    io::Error::other("storage mutex poisoned")
}

pub(super) fn redb_err_to_io(err: redb::Error) -> io::Error {
    match err {
        redb::Error::Io(io_err) => io_err,
        redb::Error::Corrupted(msg) => io::Error::new(io::ErrorKind::InvalidData, msg),
        err @ (redb::Error::TableDoesNotExist(_)
        | redb::Error::TableTypeMismatch(_)
        | redb::Error::TableIsMultimap(_)
        | redb::Error::TableIsNotMultimap(_)
        | redb::Error::TypeDefinitionChanged(_)
        | redb::Error::UpgradeRequired(_)) => {
            io::Error::new(io::ErrorKind::InvalidData, err.to_string())
        }
        other => io::Error::other(other.to_string()),
    }
}

#[inline]
pub(super) fn is_db_format_io_error(err: &io::Error) -> bool {
    matches!(
        err.kind(),
        io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof
    )
}

#[inline]
pub(super) fn is_redb_schema_or_corrupt(err: &redb::Error) -> bool {
    matches!(
        err,
        redb::Error::Corrupted(_)
            | redb::Error::TableDoesNotExist(_)
            | redb::Error::TableTypeMismatch(_)
            | redb::Error::TableIsMultimap(_)
            | redb::Error::TableIsNotMultimap(_)
            | redb::Error::TypeDefinitionChanged(_)
            | redb::Error::UpgradeRequired(_)
    )
}

#[inline]
pub(super) fn is_redb_io_latch(err: &redb::Error) -> bool {
    matches!(
        err,
        redb::Error::Io(_) | redb::Error::PreviousIo | redb::Error::Backend(_)
    )
}

fn generate_world_instance_id() -> [u8; 16] {
    static NEXT_SEQ: AtomicU64 = AtomicU64::new(1);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0_u128, |d| d.as_nanos());
    let seq = NEXT_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut id = [0_u8; 16];
    id[0..8]
        .copy_from_slice(&((nanos as u64) ^ (u64::from(std::process::id()) << 32)).to_le_bytes());
    id[8..16].copy_from_slice(&(seq ^ ((nanos >> 64) as u64)).to_le_bytes());
    id
}

pub(super) fn read_existing_meta(
    read_txn: &redb::ReadTransaction,
) -> io::Result<(WorldMeta, Option<[u8; 16]>)> {
    let meta_table = read_txn.open_table(META_TABLE).map_err(|e| match e {
        redb::TableError::TableDoesNotExist(_) => io::Error::new(
            io::ErrorKind::InvalidData,
            "existing world.redb is missing world_meta table",
        ),
        other => redb_err_to_io(other.into()),
    })?;
    let meta_val = meta_table
        .get(META_RECORD_KEY)
        .map_err(|e| redb_err_to_io(e.into()))?
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "existing world.redb is missing world_meta record",
            )
        })?;
    let meta = WorldMeta::decode(meta_val.value())?;
    let instance_id = match meta_table
        .get(WORLD_INSTANCE_ID_KEY)
        .map_err(|e| redb_err_to_io(e.into()))?
    {
        Some(raw) => {
            let bytes = raw.value();
            if bytes.len() != WORLD_INSTANCE_ID_LEN {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid world_instance_id length in world_meta",
                ));
            }
            let mut arr = [0_u8; WORLD_INSTANCE_ID_LEN];
            arr.copy_from_slice(bytes);
            Some(arr)
        }
        None => None,
    };
    Ok((meta, instance_id))
}

fn validate_readable_schema(db: &impl ReadableDatabase) -> io::Result<WorldMeta> {
    let read_txn = db.begin_read().map_err(|e| redb_err_to_io(e.into()))?;
    let (db_meta, _) = read_existing_meta(&read_txn)?;
    let player_table = read_txn
        .open_table(PLAYER_STATE_TABLE)
        .map_err(|e| match e {
            redb::TableError::TableDoesNotExist(_) => io::Error::new(
                io::ErrorKind::InvalidData,
                "existing world.redb is missing player_state table",
            ),
            other => redb_err_to_io(other.into()),
        })?;
    let player_val = player_table
        .get(PLAYER_STATE_KEY)
        .map_err(|e| redb_err_to_io(e.into()))?
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "existing world.redb is missing player_state record",
            )
        })?;
    let _ = decode_player_record_toml(player_val.value())?;
    read_txn
        .open_table(CHUNK_DIFFS_TABLE)
        .map_err(|e| match e {
            redb::TableError::TableDoesNotExist(_) => io::Error::new(
                io::ErrorKind::InvalidData,
                "existing world.redb is missing chunk_diffs table",
            ),
            other => redb_err_to_io(other.into()),
        })?;
    Ok(db_meta)
}

pub(super) fn open_validated_existing_db(db_path: &Path) -> io::Result<Database> {
    match ReadOnlyDatabase::open(db_path) {
        Ok(ro_db) => {
            let schema_res = validate_readable_schema(&ro_db);
            let close_res = ro_db.close().map_err(|e| redb_err_to_io(e.into()));
            let _ = schema_res?;
            close_res?;
        }
        Err(redb::DatabaseError::RepairAborted) => {
            // 异常退出使 redb 处于待恢复态，ReadOnlyDatabase 会返回 RepairAborted；
            // 放行给读写打开完成崩溃恢复，并在任何写事务前立即严格验表。
        }
        Err(err) => return Err(redb_err_to_io(err.into())),
    }
    let db = redb::Builder::new()
        .set_cache_size(REDB_CACHE_BYTES)
        .set_check_integrity_on_open(true)
        .open(db_path)
        .map_err(|e| redb_err_to_io(e.into()))?;
    let _ = validate_readable_schema(&db)?;
    Ok(db)
}

pub(super) fn load_existing_db_state(
    dir: &Path,
    db: &Database,
) -> io::Result<(WorldMeta, [u8; 16], HashSet<ChunkCoord>)> {
    let read_txn = db.begin_read().map_err(|e| redb_err_to_io(e.into()))?;
    let (db_meta, maybe_instance_id) = read_existing_meta(&read_txn)?;

    let chunks_table = read_txn
        .open_table(CHUNK_DIFFS_TABLE)
        .map_err(|e| match e {
            redb::TableError::TableDoesNotExist(_) => io::Error::new(
                io::ErrorKind::InvalidData,
                "existing world.redb is missing chunk_diffs table",
            ),
            other => redb_err_to_io(other.into()),
        })?;
    let mut saved_coords =
        HashSet::with_capacity(chunks_table.len().map_err(|e| redb_err_to_io(e.into()))? as usize);
    for item in chunks_table.iter().map_err(|e| redb_err_to_io(e.into()))? {
        let (key, val) = item.map_err(|e| redb_err_to_io(e.into()))?;
        let coord = decode_chunk_key(&key.value());
        // 打开阶段纯字节校验 VDCK 魔数/头长度/CRC32（不解码体素），坏记录直接拒载。
        let _ = validate_chunk_record(coord, val.value())?;
        saved_coords.insert(coord);
    }
    drop(chunks_table);
    drop(read_txn);

    let instance_id = if let Some(existing_id) = maybe_instance_id {
        existing_id
    } else {
        let fresh = generate_world_instance_id();
        let write_txn = db.begin_write().map_err(|e| redb_err_to_io(e.into()))?;
        {
            let mut table = write_txn
                .open_table(META_TABLE)
                .map_err(|e| redb_err_to_io(e.into()))?;
            table
                .insert(WORLD_INSTANCE_ID_KEY, fresh.as_slice())
                .map_err(|e| redb_err_to_io(e.into()))?;
        }
        write_txn.commit().map_err(|e| redb_err_to_io(e.into()))?;
        fresh
    };

    let sidecar_matches = match fs::symlink_metadata(dir.join(META_FILE)) {
        Ok(_) => WorldStorage::read_meta(dir).is_ok_and(|s| s == db_meta),
        Err(_) => false,
    };
    if !sidecar_matches {
        write_meta_atomic(dir, &db_meta).map_err(|err| {
            if is_db_format_io_error(&err) {
                io::Error::other(format!("failed to sync world.meta sidecar: {err}"))
            } else {
                err
            }
        })?;
    }

    Ok((db_meta, instance_id, saved_coords))
}

pub(super) fn init_new_db_tables(db: &Database, encoded_meta: &[u8]) -> io::Result<[u8; 16]> {
    let instance_id = generate_world_instance_id();
    let encoded_player = encode_player_record(&PlayerProfile::default())?;
    let write_txn = db.begin_write().map_err(|e| redb_err_to_io(e.into()))?;
    {
        let mut meta_table = write_txn
            .open_table(META_TABLE)
            .map_err(|e| redb_err_to_io(e.into()))?;
        meta_table
            .insert(META_RECORD_KEY, encoded_meta)
            .map_err(|e| redb_err_to_io(e.into()))?;
        meta_table
            .insert(WORLD_INSTANCE_ID_KEY, instance_id.as_slice())
            .map_err(|e| redb_err_to_io(e.into()))?;
        let mut player_table = write_txn
            .open_table(PLAYER_STATE_TABLE)
            .map_err(|e| redb_err_to_io(e.into()))?;
        player_table
            .insert(PLAYER_STATE_KEY, encoded_player.as_slice())
            .map_err(|e| redb_err_to_io(e.into()))?;
        let _chunks_table = write_txn
            .open_table(CHUNK_DIFFS_TABLE)
            .map_err(|e| redb_err_to_io(e.into()))?;
    }
    write_txn.commit().map_err(|e| redb_err_to_io(e.into()))?;
    Ok(instance_id)
}

pub(super) fn read_player_profile_from_db_inner(
    db: &impl ReadableDatabase,
    content: &ContentRegistry,
) -> Result<PlayerProfile, Result<redb::Error, io::Error>> {
    let read_txn = db.begin_read().map_err(|e| Ok(e.into()))?;
    let table = read_txn
        .open_table(PLAYER_STATE_TABLE)
        .map_err(|e| match e {
            redb::TableError::TableDoesNotExist(_) => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "missing player_state table in world.redb",
            )),
            other => Ok(other.into()),
        })?;
    let value = table
        .get(PLAYER_STATE_KEY)
        .map_err(|e| Ok(e.into()))?
        .ok_or_else(|| {
            Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "missing player_state record in world.redb",
            ))
        })?;
    let text = decode_player_record_toml(value.value()).map_err(Err)?;
    PlayerProfile::from_toml_str(text, content)
        .map_err(|msg| Err(io::Error::new(io::ErrorKind::InvalidData, msg)))
}

pub(super) fn read_player_profile_from_readable(
    db: &impl ReadableDatabase,
    content: &ContentRegistry,
) -> io::Result<PlayerProfile> {
    match read_player_profile_from_db_inner(db, content) {
        Ok(profile) => Ok(profile),
        Err(Ok(redb_err)) => Err(redb_err_to_io(redb_err)),
        Err(Err(io_err)) => Err(io_err),
    }
}

pub(super) fn compact_db(db_mut: &mut Database) -> Result<(), redb::Error> {
    db_mut
        .compact(CompactionMode::Maximum)
        .map(|_| ())
        .map_err(Into::into)
}

#[cfg(test)]
pub(crate) fn inject_corrupt_chunk_record_for_test(dir: &Path, coord: ChunkCoord, raw: &[u8]) {
    let db = Database::open(dir.join(REDB_FILE)).expect("open redb for fault injection");
    let txn = db.begin_write().expect("begin write");
    {
        let mut table = txn.open_table(CHUNK_DIFFS_TABLE).expect("open chunk_diffs");
        table
            .insert(&encode_chunk_key(coord), raw)
            .expect("insert corrupt bytes");
    }
    txn.commit().expect("commit fault injection");
}

#[cfg(test)]
pub(crate) fn make_valid_crc_bad_payload_chunk_record_for_test(
    coord: ChunkCoord,
    bad_payload: &[u8],
) -> Vec<u8> {
    let key = encode_chunk_key(coord);
    let mut out = Vec::with_capacity(8 + bad_payload.len());
    out.extend_from_slice(b"VDCK");
    out.extend_from_slice(&[0_u8; 4]);
    out.extend_from_slice(bad_payload);
    let crc = super::codec::crc32_update(super::codec::crc32(&key), bad_payload);
    out[4..8].copy_from_slice(&crc.to_le_bytes());
    out
}

/// 可在测试中按需注入真实 `io::Error` 的 `FileBackend` 包装器，用于验证 `redb 5.0.0` `PreviousIo` 丢句柄重开恢复。
#[cfg(test)]
#[derive(Debug)]
pub(crate) struct ToggleableFileBackend {
    inner: redb::backends::FileBackend,
    fail_writes: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

#[cfg(test)]
impl ToggleableFileBackend {
    pub(crate) fn open_path(
        path: &Path,
        fail_writes: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) -> io::Result<Self> {
        let file = fs::OpenOptions::new().read(true).write(true).open(path)?;
        let inner = redb::backends::FileBackend::new(file);
        Ok(Self { inner, fail_writes })
    }

    fn check_write(&self) -> Result<(), redb::BackendError> {
        if self.fail_writes.load(Ordering::SeqCst) {
            return Err(redb::BackendError::Io(io::Error::new(
                io::ErrorKind::StorageFull,
                "injected transient write io error",
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
impl redb::StorageBackend for ToggleableFileBackend {
    fn len(&self) -> Result<u64, redb::BackendError> {
        self.inner.len()
    }

    fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), redb::BackendError> {
        self.inner.read(offset, out)
    }

    fn set_len(&self, len: u64) -> Result<(), redb::BackendError> {
        self.check_write()?;
        self.inner.set_len(len)
    }

    fn sync_data(&self) -> Result<(), redb::BackendError> {
        self.check_write()?;
        self.inner.sync_data()
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<(), redb::BackendError> {
        self.check_write()?;
        self.inner.write(offset, data)
    }

    fn close(&self) -> Result<(), redb::BackendError> {
        self.inner.close()
    }

    fn try_lock_range(
        &self,
        start: std::ops::Bound<u64>,
        end: std::ops::Bound<u64>,
    ) -> Result<bool, redb::BackendError> {
        self.inner.try_lock_range(start, end)
    }

    fn try_lock_shared_range(
        &self,
        start: std::ops::Bound<u64>,
        end: std::ops::Bound<u64>,
    ) -> Result<bool, redb::BackendError> {
        self.inner.try_lock_shared_range(start, end)
    }

    fn lock_range(
        &self,
        start: std::ops::Bound<u64>,
        end: std::ops::Bound<u64>,
    ) -> Result<(), redb::BackendError> {
        self.inner.lock_range(start, end)
    }

    fn lock_shared_range(
        &self,
        start: std::ops::Bound<u64>,
        end: std::ops::Bound<u64>,
    ) -> Result<(), redb::BackendError> {
        self.inner.lock_shared_range(start, end)
    }

    fn unlock_range(
        &self,
        start: std::ops::Bound<u64>,
        end: std::ops::Bound<u64>,
    ) -> Result<(), redb::BackendError> {
        self.inner.unlock_range(start, end)
    }

    fn query_lock_range(
        &self,
        start: std::ops::Bound<u64>,
        end: std::ops::Bound<u64>,
    ) -> Result<bool, redb::BackendError> {
        self.inner.query_lock_range(start, end)
    }
}
