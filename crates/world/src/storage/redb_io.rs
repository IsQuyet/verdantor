use std::{
    collections::{HashMap, HashSet},
    fs, io,
    path::Path,
    sync::{
        Arc, RwLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

use redb::{
    CompactionMode, Database, ReadOnlyDatabase, ReadableDatabase, ReadableTable,
    ReadableTableMetadata, TableDefinition,
};
use voxel::ChunkCoord;

#[cfg(test)]
use super::codec::encode_chunk_key;
use super::{
    WorldStorage,
    codec::{decode_chunk_key, decode_player_record_toml, encode_player_record},
    meta::{LEGACY_LOG_FILE, META_FILE, REDB_FILE, WorldMeta, write_meta_atomic},
};
use crate::{content::ContentRegistry, inventory::PlayerProfile};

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

#[derive(Default)]
pub(super) struct DiskState {
    pub(super) known_coords: HashSet<ChunkCoord>,
    pub(super) verified_coords: HashSet<ChunkCoord>,
    pub(super) faulted_chunks: HashMap<ChunkCoord, String>,
    pub(super) db_bytes: u64,
}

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
fn is_db_format_io_error(err: &io::Error) -> bool {
    matches!(
        err.kind(),
        io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof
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

fn validate_readable_schema(
    db: &impl ReadableDatabase,
    expected_identity: Option<(u64, [u8; 16])>,
) -> io::Result<WorldMeta> {
    let read_txn = db.begin_read().map_err(|e| redb_err_to_io(e.into()))?;
    let (db_meta, instance_id) = read_existing_meta(&read_txn)?;
    if let Some((seed, expected_id)) = expected_identity {
        if db_meta.seed != seed {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "world.redb seed mismatch on reopen (expected {seed}, found {})",
                    db_meta.seed
                ),
            ));
        }
        if instance_id != Some(expected_id) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "world.redb world_instance_id mismatch on reopen",
            ));
        }
    }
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

/// 轻量只读体检主库 `world.redb` 的结果分类（绝不修改数据库文件也不扫描区块正文）。
pub(crate) enum AuthoritativeDbProbe {
    /// 主库表头与必选表（`world_meta`、16 字节 `world_instance_id`、`player_state`、`chunk_diffs`）校验通过。
    Intact,
    /// 主库处于崩溃待恢复态（`redb::DatabaseError::RepairAborted`），须由显式打开流程完成恢复与表结构校验。
    RepairRequired,
    /// 已确认的主库缺失、空文件、不兼容格式、损坏或必选表/记录非法（含非法 `world_instance_id` 长度）。
    Faulted(String),
    /// 锁占用、权限受限或其他瞬态访问错误，不应将完好主库误标为永久损坏。
    TransientError,
}

fn format_probe_io_error(prefix: &str, err: &io::Error) -> String {
    let msg = err.to_string();
    if msg.is_ascii() && !msg.is_empty() {
        format!("{prefix}: {msg}")
    } else {
        format!("{prefix} ({:?})", err.kind())
    }
}

fn classify_database_error(err: redb::DatabaseError) -> AuthoritativeDbProbe {
    match err {
        redb::DatabaseError::RepairAborted => AuthoritativeDbProbe::RepairRequired,
        redb::DatabaseError::UpgradeRequired(ver) => AuthoritativeDbProbe::Faulted(format!(
            "Invalid or unreadable world.redb: unsupported file format version {ver}"
        )),
        redb::DatabaseError::DatabaseAlreadyOpen
        | redb::DatabaseError::LockProtocolMismatch
        | redb::DatabaseError::TransactionInProgress => AuthoritativeDbProbe::TransientError,
        redb::DatabaseError::Storage(storage_err) => match storage_err {
            redb::StorageError::Corrupted(msg) => {
                AuthoritativeDbProbe::Faulted(format!("Invalid or unreadable world.redb: {msg}"))
            }
            redb::StorageError::Io(io_err) if is_db_format_io_error(&io_err) => {
                AuthoritativeDbProbe::Faulted(format_probe_io_error(
                    "Invalid or unreadable world.redb",
                    &io_err,
                ))
            }
            _ => AuthoritativeDbProbe::TransientError,
        },
        _ => AuthoritativeDbProbe::TransientError,
    }
}

/// 轻量只读体检主库 `world.redb` 表头与必选表结构（`world_meta`、16 字节 `world_instance_id`、`player_state` 与 `chunk_diffs`），
/// 绝不修改数据库文件也不扫描区块正文；与打开路径共享同一 [`validate_readable_schema`] 校验口径。
pub(crate) fn probe_authoritative_db(dir: &Path) -> AuthoritativeDbProbe {
    let db_path = dir.join(REDB_FILE);
    let legacy_log_path = dir.join(LEGACY_LOG_FILE);

    let fs_meta = match fs::symlink_metadata(&db_path) {
        Ok(m) => m,
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            if fs::symlink_metadata(&legacy_log_path).is_ok_and(|m| m.is_file()) {
                return AuthoritativeDbProbe::Faulted(
                    "Unsupported legacy chunks.log format".to_owned(),
                );
            }
            return AuthoritativeDbProbe::Faulted("Missing world.redb".to_owned());
        }
        Err(_) => return AuthoritativeDbProbe::TransientError,
    };
    if !fs_meta.is_file() || fs_meta.len() == 0 {
        return AuthoritativeDbProbe::Faulted("Empty or invalid world.redb".to_owned());
    }

    let ro_db = match ReadOnlyDatabase::open(&db_path) {
        Ok(db) => db,
        Err(err) => return classify_database_error(err),
    };

    let schema_res = validate_readable_schema(&ro_db, None);
    let close_res = ro_db.close();
    match schema_res {
        Ok(_) => match close_res {
            Ok(()) => AuthoritativeDbProbe::Intact,
            Err(err) => classify_database_error(err),
        },
        Err(err) if is_db_format_io_error(&err) => AuthoritativeDbProbe::Faulted(
            format_probe_io_error("Invalid or unreadable world.redb", &err),
        ),
        Err(_) => AuthoritativeDbProbe::TransientError,
    }
}

pub(super) fn open_validated_existing_db(
    db_path: &Path,
    expected_identity: Option<(u64, [u8; 16])>,
) -> io::Result<Database> {
    match ReadOnlyDatabase::open(db_path) {
        Ok(ro_db) => {
            let schema_res = validate_readable_schema(&ro_db, expected_identity);
            let close_res = ro_db.close().map_err(|e| redb_err_to_io(e.into()));
            let _ = schema_res?;
            close_res?;
        }
        Err(redb::DatabaseError::RepairAborted) => {
            // PreviousIo 或异常退出使 redb 处于待恢复态，ReadOnlyDatabase 会返回 RepairAborted；
            // 放行给读写打开完成崩溃恢复，并在任何写事务前立即严格验表。
        }
        Err(err) => return Err(redb_err_to_io(err.into())),
    }
    let db = redb::Builder::new()
        .set_cache_size(REDB_CACHE_BYTES)
        .set_check_integrity_on_open(true)
        .open(db_path)
        .map_err(|e| redb_err_to_io(e.into()))?;
    let _ = validate_readable_schema(&db, expected_identity)?;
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
    let mut known_coords =
        HashSet::with_capacity(chunks_table.len().map_err(|e| redb_err_to_io(e.into()))? as usize);
    for item in chunks_table.iter().map_err(|e| redb_err_to_io(e.into()))? {
        let (key, _) = item.map_err(|e| redb_err_to_io(e.into()))?;
        known_coords.insert(decode_chunk_key(&key.value()));
    }
    drop(chunks_table);
    drop(read_txn);

    let instance_id = match maybe_instance_id {
        Some(id) => id,
        None => {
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
        }
    };

    let sidecar_matches = match fs::symlink_metadata(dir.join(META_FILE)) {
        Ok(_) => WorldStorage::read_meta(dir).is_ok_and(|s| s == db_meta),
        Err(_) => false,
    };
    if !sidecar_matches {
        write_meta_atomic(dir, &db_meta)?;
    }

    Ok((db_meta, instance_id, known_coords))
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

pub(super) fn ensure_db_ready(
    db_path: &Path,
    db: &Arc<RwLock<Option<Database>>>,
    needs_reopen: &AtomicBool,
    closed: &AtomicBool,
    disk: &Arc<RwLock<DiskState>>,
    expected_identity: (u64, [u8; 16]),
) -> io::Result<()> {
    if closed.load(Ordering::Acquire) {
        return Err(io::Error::other("world.redb closed"));
    }
    if !needs_reopen.load(Ordering::Acquire) {
        return Ok(());
    }
    reopen_db_after_io_error(db_path, db, needs_reopen, closed, disk, expected_identity)
}

fn reopen_db_after_io_error(
    db_path: &Path,
    db: &Arc<RwLock<Option<Database>>>,
    needs_reopen: &AtomicBool,
    closed: &AtomicBool,
    disk: &Arc<RwLock<DiskState>>,
    expected_identity: (u64, [u8; 16]),
) -> io::Result<()> {
    let mut db_guard = db.write().map_err(|_| lock_poisoned())?;
    if closed.load(Ordering::Acquire) {
        return Err(io::Error::other("world.redb closed"));
    }
    if !needs_reopen.load(Ordering::Acquire) && db_guard.is_some() {
        return Ok(());
    }
    // 释放陷入 PreviousIo 锁存的旧 Database 句柄以解除文件锁，再先只读验表（含 world_instance_id）后安全重开。
    *db_guard = None;
    let fs_meta = fs::symlink_metadata(db_path)?;
    if !fs_meta.is_file() || fs_meta.len() == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "corrupted or empty world.redb",
        ));
    }
    let reopened = open_validated_existing_db(db_path, Some(expected_identity))?;
    *db_guard = Some(reopened);
    if let Ok(mut disk_guard) = disk.write() {
        disk_guard.verified_coords.clear();
    }
    needs_reopen.store(false, Ordering::Release);
    Ok(())
}

pub(super) fn compact_db(
    db_path: &Path,
    expected_identity: (u64, [u8; 16]),
    db: &Arc<RwLock<Option<Database>>>,
    needs_reopen: &AtomicBool,
    closed: &AtomicBool,
    disk: &Arc<RwLock<DiskState>>,
) -> io::Result<()> {
    ensure_db_ready(db_path, db, needs_reopen, closed, disk, expected_identity)?;
    {
        let mut db_guard = db.write().map_err(|_| lock_poisoned())?;
        if let Some(db_mut) = db_guard.as_mut()
            && let Err(err) = db_mut.compact(CompactionMode::Maximum)
        {
            let redb_err: redb::Error = err.into();
            if is_redb_io_latch(&redb_err) {
                needs_reopen.store(true, Ordering::Release);
            }
            return Err(redb_err_to_io(redb_err));
        }
    }
    let db_bytes = fs::metadata(db_path).map_or(0, |m| m.len());
    disk.write().map_err(|_| lock_poisoned())?.db_bytes = db_bytes;
    Ok(())
}

pub(super) fn close_db(db: &Arc<RwLock<Option<Database>>>, closed: &AtomicBool) -> io::Result<()> {
    closed.store(true, Ordering::Release);
    let taken = db.write().map_err(|_| lock_poisoned())?.take();
    if let Some(db_owned) = taken {
        db_owned.close().map_err(|e| redb_err_to_io(e.into()))?;
    }
    Ok(())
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
