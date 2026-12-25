mod codec;
mod inspect;
mod meta;
mod redb_io;

#[cfg(test)]
mod tests;

use std::{
    collections::{HashMap, HashSet},
    fs::{self, OpenOptions},
    io,
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex, RwLock,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
};

use redb::{Database, ReadOnlyDatabase, ReadableDatabase, ReadableTable};
use voxel::{ChunkCoord, ChunkData, VoxelSample};

use self::{
    codec::{decode_chunk_record, encode_chunk_key, encode_chunk_record, encode_player_record},
    inspect::inspect_readable_db,
    meta::{
        META_TMP_FILE as SIDECAR_META_TMP_FILE, cleanup_stale_tmp, has_existing_world_files,
        replace_file, rollback_created_files, write_initial_meta_exclusive, write_synced_temp_file,
    },
    redb_io::{
        CHUNK_DIFFS_TABLE, META_RECORD_KEY, META_TABLE, PLAYER_STATE_KEY, PLAYER_STATE_TABLE,
        REDB_CACHE_BYTES, compact_db, init_new_db_tables, is_db_format_io_error, is_redb_fatal,
        load_existing_db_state, lock_poisoned, open_validated_existing_db,
        read_player_profile_from_db_inner, read_player_profile_from_readable, redb_err_to_io,
        rotate_backup_best_effort,
    },
};
use crate::{content::ContentRegistry, inventory::PlayerProfile};

pub use inspect::{ChunkRecordAnomaly, WorldStorageInspection, inspect_world_storage};
pub use meta::WorldMeta;
pub(crate) use meta::{LEGACY_LOG_FILE, META_FILE, REDB_FILE, WORLD_ARTIFACT_FILES};
#[cfg(test)]
use meta::{META_TMP_FILE, REDB_BAK_FILE};
#[cfg(test)]
pub(crate) use redb_io::inject_corrupt_chunk_record_for_test;

/// 单次整世界原子检查点载荷：全部待落盘地形块、世界元数据与可选玩家档案。
#[derive(Debug, Clone)]
pub struct SaveCheckpoint {
    pub chunks: Vec<(ChunkCoord, Arc<ChunkData>)>,
    pub meta: WorldMeta,
    pub player: Option<PlayerProfile>,
}

/// 后台检查点回执：成功返回本次已原子落盘的区块坐标；失败返回退回调用方的区块坐标与错误。
pub type CheckpointResult = Result<Vec<ChunkCoord>, (Vec<ChunkCoord>, io::Error)>;

/// 启动期对持久化历史脏块只读窥探得到的单态摘要（不触发故障锁存与写盘）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PeekedUniformSummary {
    /// 全三列均均匀一致时为 `Some(sample)`（用于完整脏索引折叠）。
    pub(crate) full: Option<VoxelSample>,
    /// 自然列与方块列各自均匀一致时的 `(natural, block)`（忽略液体列，用于固体表面脏索引折叠）。
    pub(crate) solid: (voxel::NaturalSample, voxel::BlockId),
}

/// 持久化层只读统计信息（供调试 HUD 与测试读取）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StorageStats {
    pub saved_chunks: usize,
    pub pending_dirty: usize,
    pub log_bytes: u64,
    pub total_records: usize,
}

#[derive(Default)]
struct DiskIndex {
    saved_coords: HashSet<ChunkCoord>,
    db_bytes: u64,
}

#[derive(Default)]
struct WriterShared {
    in_flight: Option<SaveCheckpoint>,
    in_flight_count: usize,
    completed: Option<CheckpointResult>,
    busy: bool,
    shutdown: bool,
    writer_exited: bool,
    last_save_error: Option<String>,
    fatal_error: Option<String>,
}

/// 极简整世界检查点快照持久化存储（单文件 ACID `redb` + 旁侧 `world.meta` + 滚动 `.bak`）。
///
/// 后台单写者线程最多同时处理 1 个在途 Checkpoint，零无限队列、零微事务屏障、零单块故障隔离状态机：
/// - 瞬态写盘失败回滚单笔事务并退回脏块坐标，记录 `last_save_error`，后续任意 Checkpoint 成功即清除；
/// - 数据库格式/读取损坏锁存 `fatal_error`，停止后续一切写入且绝不覆盖已有 `world.redb.bak`。
pub struct WorldStorage {
    dir: PathBuf,
    db_path: PathBuf,
    meta: Arc<Mutex<WorldMeta>>,
    db: Arc<RwLock<Option<Database>>>,
    closed: Arc<AtomicBool>,
    fatal_atomic: Arc<AtomicBool>,
    disk: Arc<RwLock<DiskIndex>>,
    shared: Arc<Mutex<WriterShared>>,
    cvar: Arc<Condvar>,
    join_handle: Mutex<Option<JoinHandle<()>>>,
}

impl WorldStorage {
    /// 在全新世界目录中初始化 `world.redb` 与旁侧 `world.meta`。
    pub fn create_new(dir: impl AsRef<Path>, meta: WorldMeta) -> io::Result<Self> {
        Self::create_new_with(
            dir.as_ref(),
            meta,
            |file| {
                redb::Builder::new()
                    .set_cache_size(REDB_CACHE_BYTES)
                    .create_with_backend(redb::backends::FileBackend::new(file))
                    .map_err(|e| redb_err_to_io(e.into()))
            },
            init_new_db_tables,
            write_initial_meta_exclusive,
        )
    }

    fn create_new_with<FOpen, FInit, FMeta>(
        dir: &Path,
        meta: WorldMeta,
        open_db: FOpen,
        init_db: FInit,
        write_meta: FMeta,
    ) -> io::Result<Self>
    where
        FOpen: FnOnce(fs::File) -> io::Result<Database>,
        FInit: FnOnce(&Database, &[u8]) -> io::Result<()>,
        FMeta: FnOnce(&Path, &[u8]) -> Result<(), (io::Error, bool)>,
    {
        let dir = dir.to_path_buf();
        let db_path = dir.join(REDB_FILE);
        let meta_path = dir.join(META_FILE);
        let legacy_log_path = dir.join(LEGACY_LOG_FILE);

        let encoded = meta.encode()?;

        match fs::symlink_metadata(&db_path) {
            Ok(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "world.redb already exists in world directory",
                ));
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(err),
        }
        match fs::symlink_metadata(&legacy_log_path) {
            Ok(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "unsupported legacy chunks.log save format",
                ));
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(err),
        }
        if has_existing_world_files(&dir)? {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "existing world files present in target directory",
            ));
        }

        fs::create_dir_all(&dir)?;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&db_path)?;

        let db = match open_db(file) {
            Ok(db) => db,
            Err(err) => return Err(rollback_created_files(err, &db_path, None)),
        };

        if let Err(err) = init_db(&db, &encoded) {
            drop(db);
            return Err(rollback_created_files(err, &db_path, None));
        }

        if let Err((err, created_meta)) = write_meta(&meta_path, &encoded) {
            drop(db);
            return Err(rollback_created_files(
                err,
                &db_path,
                created_meta.then_some(meta_path.as_path()),
            ));
        }

        match Self::spawn_with_db(dir, db_path.clone(), db, meta, HashSet::new()) {
            Ok(storage) => Ok(storage),
            Err(err) => Err(rollback_created_files(err, &db_path, Some(&meta_path))),
        }
    }

    /// 打开已有世界存储目录（严格验表校验；缺失或损坏直接报错且绝不覆盖已有 `world.redb.bak`）。
    pub fn open_existing(dir: impl AsRef<Path>) -> io::Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let db_path = dir.join(REDB_FILE);
        let legacy_log_path = dir.join(LEGACY_LOG_FILE);

        match fs::symlink_metadata(&db_path) {
            Ok(fs_meta) => {
                if !fs_meta.is_file() || fs_meta.len() == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "corrupted or empty world.redb",
                    ));
                }
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                if fs::symlink_metadata(&legacy_log_path).is_ok() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "unsupported legacy chunks.log save format",
                    ));
                }
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    "missing world.redb in existing world directory",
                ));
            }
            Err(err) => return Err(err),
        }

        let db = open_validated_existing_db(&db_path)?;
        let (meta, saved_coords) = load_existing_db_state(&dir, &db)?;
        cleanup_stale_tmp(&dir);
        // 在 Windows 上 redb 持有文件字节锁期间禁止跨句柄读取；先显式关闭已验健康的主库再轮转 `.bak`，随后重开。
        db.close().map_err(|e| redb_err_to_io(e.into()))?;
        rotate_backup_best_effort(&db_path, &dir);
        let db = redb::Builder::new()
            .set_cache_size(REDB_CACHE_BYTES)
            .open(&db_path)
            .map_err(|e| redb_err_to_io(e.into()))?;
        Self::spawn_with_db(dir, db_path, db, meta, saved_coords)
    }

    /// 从完好主库重建旁侧 `world.meta` 并打开已有世界（与 [`Self::open_existing`] 共用同一验库路径）。
    pub fn recover_existing(dir: impl AsRef<Path>) -> io::Result<Self> {
        Self::open_existing(dir)
    }

    /// 判断打开或读取已有 `world.redb` 返回的 `io::Error` 是否属于已确认的主库内容/schema 故障。
    #[must_use]
    pub fn is_confirmed_db_fault_error(err: &io::Error) -> bool {
        is_db_format_io_error(err)
    }

    fn spawn_with_db(
        dir: PathBuf,
        db_path: PathBuf,
        db: Database,
        meta: WorldMeta,
        saved_coords: HashSet<ChunkCoord>,
    ) -> io::Result<Self> {
        let db_bytes = fs::metadata(&db_path).map_or(0, |m| m.len());
        let meta_lock = Arc::new(Mutex::new(meta));
        let db_lock = Arc::new(RwLock::new(Some(db)));
        let closed = Arc::new(AtomicBool::new(false));
        let fatal_atomic = Arc::new(AtomicBool::new(false));
        let disk = Arc::new(RwLock::new(DiskIndex {
            saved_coords,
            db_bytes,
        }));
        let shared = Arc::new(Mutex::new(WriterShared::default()));
        let cvar = Arc::new(Condvar::new());

        let ctx = WriterCtx {
            dir: dir.clone(),
            db_path: db_path.clone(),
            meta: Arc::clone(&meta_lock),
            db: Arc::clone(&db_lock),
            closed: Arc::clone(&closed),
            fatal_atomic: Arc::clone(&fatal_atomic),
            disk: Arc::clone(&disk),
            shared: Arc::clone(&shared),
            cvar: Arc::clone(&cvar),
        };
        let handle = thread::Builder::new()
            .name("verdantor-storage".to_owned())
            .spawn(move || writer_loop(ctx))?;

        Ok(Self {
            dir,
            db_path,
            meta: meta_lock,
            db: db_lock,
            closed,
            fatal_atomic,
            disk,
            shared,
            cvar,
            join_handle: Mutex::new(Some(handle)),
        })
    }

    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    #[must_use]
    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    #[must_use]
    pub fn meta(&self) -> WorldMeta {
        self.meta.lock().expect("meta lock poisoned").clone()
    }

    /// 读取指定目录中的 `world.meta`。
    pub fn read_meta(dir: impl AsRef<Path>) -> io::Result<WorldMeta> {
        let bytes = fs::read(dir.as_ref().join(META_FILE))?;
        WorldMeta::decode(&bytes)
    }

    /// 以只读方式读取指定世界目录 `world.redb` 中的权威玩家状态。
    pub fn read_player_profile(
        dir: impl AsRef<Path>,
        content: &ContentRegistry,
    ) -> io::Result<PlayerProfile> {
        let db_path = dir.as_ref().join(REDB_FILE);
        let fs_meta = fs::symlink_metadata(&db_path)?;
        if !fs_meta.is_file() || fs_meta.len() == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "corrupted or empty world.redb",
            ));
        }
        let db = ReadOnlyDatabase::open(&db_path).map_err(|e| redb_err_to_io(e.into()))?;
        let res = read_player_profile_from_readable(&db, content);
        let close_res = db.close().map_err(|e| redb_err_to_io(e.into()));
        let profile = res?;
        close_res?;
        Ok(profile)
    }

    /// 从当前已打开的 `world.redb` 加载权威玩家状态；损坏或不可读时锁存 `fatal_error` 并报错。
    pub fn load_player_profile(&self, content: &ContentRegistry) -> io::Result<PlayerProfile> {
        if self.closed.load(Ordering::Acquire) {
            return Err(io::Error::other("world.redb closed"));
        }
        let res: Result<PlayerProfile, Result<redb::Error, io::Error>> = (|| {
            let db_guard = self.db.read().map_err(|_| Err(lock_poisoned()))?;
            let db = db_guard
                .as_ref()
                .ok_or_else(|| Err(io::Error::other("world.redb closed")))?;
            read_player_profile_from_db_inner(db, content)
        })();
        match res {
            Ok(profile) => Ok(profile),
            Err(Ok(redb_err)) => {
                let io_err = redb_err_to_io(redb_err);
                self.latch_fatal(io_err.to_string());
                Err(io_err)
            }
            Err(Err(io_err)) => {
                if is_db_format_io_error(&io_err) {
                    self.latch_fatal(io_err.to_string());
                }
                Err(io_err)
            }
        }
    }

    /// 向后台单写者线程提交最多 1 个在途检查点；若已有在途任务、未收割回执、已进入 `fatal_error` 或已关闭，
    /// 则直接将 `cp` 退回给调用方（零吞脏块）。
    #[expect(
        clippy::result_large_err,
        reason = "拒绝提交时原样退回 SaveCheckpoint 以免额外堆装箱并保留调用方脏集"
    )]
    pub fn submit_checkpoint(&self, cp: SaveCheckpoint) -> Result<bool, SaveCheckpoint> {
        if self.closed.load(Ordering::Acquire) || self.is_fatal() {
            return Err(cp);
        }
        let Ok(mut state) = self.shared.lock() else {
            return Err(cp);
        };
        if state.busy
            || state.completed.is_some()
            || state.fatal_error.is_some()
            || state.shutdown
            || state.writer_exited
        {
            return Err(cp);
        }
        state.in_flight_count = cp.chunks.len();
        state.busy = true;
        state.in_flight = Some(cp);
        self.cvar.notify_one();
        Ok(true)
    }

    /// 非阻塞收割已完成的后台检查点回执。
    #[must_use]
    pub fn poll_checkpoint_result(&self) -> Option<CheckpointResult> {
        self.shared.lock().ok().and_then(|mut s| s.completed.take())
    }

    /// 等待当前唯一在途检查点完成（若有）并收割其回执。
    pub fn wait_in_flight_checkpoint(&self) -> Option<CheckpointResult> {
        let mut state = self.shared.lock().ok()?;
        while state.busy && !state.writer_exited {
            state = self.cvar.wait(state).ok()?;
        }
        state.completed.take()
    }

    /// 查询当前是否已有在途或待收割的后台检查点。
    #[must_use]
    pub fn has_in_flight_checkpoint(&self) -> bool {
        self.shared
            .lock()
            .is_ok_and(|s| s.busy || s.completed.is_some())
    }

    /// 阻塞等待任何在途检查点完成，随后在一笔 `redb` ACID 写事务内原子写入 `cp`
    /// （即使 `cp.chunks` 为空也写入 `world_meta` 与可选 `player_state`），并刷新旁侧 `world.meta`；
    /// 成功且无 `fatal_error` 时最佳努力轮转 `world.redb.bak`。
    pub fn save_checkpoint_blocking(&self, cp: SaveCheckpoint) -> io::Result<Vec<ChunkCoord>> {
        if self.closed.load(Ordering::Acquire) {
            return Err(io::Error::other("world.redb closed"));
        }
        {
            let mut state = self.shared.lock().map_err(|_| lock_poisoned())?;
            while state.busy && !state.writer_exited {
                state = self.cvar.wait(state).map_err(|_| lock_poisoned())?;
            }
            if let Some(reason) = state.fatal_error.as_ref() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, reason.clone()));
            }
            if self.closed.load(Ordering::Acquire) {
                return Err(io::Error::other("world.redb closed"));
            }
            state.busy = true;
            state.in_flight_count = cp.chunks.len();
        }

        let ctx = WriterCtx {
            dir: self.dir.clone(),
            db_path: self.db_path.clone(),
            meta: Arc::clone(&self.meta),
            db: Arc::clone(&self.db),
            closed: Arc::clone(&self.closed),
            fatal_atomic: Arc::clone(&self.fatal_atomic),
            disk: Arc::clone(&self.disk),
            shared: Arc::clone(&self.shared),
            cvar: Arc::clone(&self.cvar),
        };
        let res = execute_checkpoint_commit(&ctx, &cp);
        if res.is_ok() && !self.is_fatal() {
            self.rotate_backup_while_idle();
        }
        if let Ok(mut state) = self.shared.lock() {
            state.busy = false;
            state.in_flight_count = 0;
            self.cvar.notify_all();
        }
        match res {
            Ok(saved) => Ok(saved),
            Err((_, err)) => Err(err),
        }
    }

    /// 仅在 `busy == true` 且 `!is_fatal()` 时安全关闭、轮转 `world.redb.bak` 并重开主库（规避 Windows 文件字节锁）。
    fn rotate_backup_while_idle(&self) {
        if self.closed.load(Ordering::Acquire) || self.is_fatal() {
            return;
        }
        let Ok(mut db_guard) = self.db.write() else {
            return;
        };
        let Some(db_owned) = db_guard.take() else {
            return;
        };
        if let Err(err) = db_owned.close() {
            let io_err = redb_err_to_io(err.into());
            self.latch_fatal(io_err.to_string());
            return;
        }
        rotate_backup_best_effort(&self.db_path, &self.dir);
        match redb::Builder::new()
            .set_cache_size(REDB_CACHE_BYTES)
            .open(&self.db_path)
        {
            Ok(reopened) => *db_guard = Some(reopened),
            Err(err) => {
                let io_err = redb_err_to_io(err.into());
                self.latch_fatal(io_err.to_string());
            }
        }
    }

    /// 同步更新并原子落盘 `world_meta` 与旁侧 `world.meta`（`chunks` 为空）。
    pub fn save_meta(&self, meta: WorldMeta) -> io::Result<()> {
        self.save_checkpoint_blocking(SaveCheckpoint {
            chunks: Vec::new(),
            meta,
            player: None,
        })
        .map(|_| ())
    }

    /// O(1) 内存索引短路读取：未落盘块直接返回 `Ok(None)`；已落盘块从 `world.redb` 解码并校验 CRC32，
    /// 一旦遇到损坏或读取错误立即锁存 `fatal_error` 停止后续一切写入。
    pub fn load_chunk(&self, coord: ChunkCoord) -> io::Result<Option<Arc<ChunkData>>> {
        {
            let disk = self.disk.read().map_err(|_| lock_poisoned())?;
            if !disk.saved_coords.contains(&coord) {
                return Ok(None);
            }
        }
        if self.closed.load(Ordering::Acquire) {
            return Err(io::Error::other("world.redb closed"));
        }
        let key = encode_chunk_key(coord);
        let decoded: Result<ChunkData, Result<redb::Error, io::Error>> = (|| {
            let db_guard = self.db.read().map_err(|_| Err(lock_poisoned()))?;
            let db = db_guard
                .as_ref()
                .ok_or_else(|| Err(io::Error::other("world.redb closed")))?;
            let read_txn = db.begin_read().map_err(|e| Ok(e.into()))?;
            let table = read_txn
                .open_table(CHUNK_DIFFS_TABLE)
                .map_err(|e| Ok(e.into()))?;
            let value = table.get(&key).map_err(|e| Ok(e.into()))?.ok_or_else(|| {
                Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "missing expected chunk_diffs record",
                ))
            })?;
            decode_chunk_record(coord, value.value()).map_err(Err)
        })();

        match decoded {
            Ok(chunk) => Ok(Some(Arc::new(chunk))),
            Err(Ok(redb_err)) => {
                let io_err = redb_err_to_io(redb_err);
                self.latch_fatal(io_err.to_string());
                Err(io_err)
            }
            Err(Err(io_err)) => {
                self.latch_fatal(io_err.to_string());
                Err(io_err)
            }
        }
    }

    fn latch_fatal(&self, reason: String) {
        self.fatal_atomic.store(true, Ordering::Release);
        if let Ok(mut state) = self.shared.lock() {
            if state.fatal_error.is_none() {
                state.fatal_error = Some(reason.clone());
            }
            state.last_save_error = Some(reason);
            self.cvar.notify_all();
        }
    }

    /// 查询最近一次瞬态或致命保存错误原因；最近一次保存成功后自动清零。
    #[must_use]
    pub fn last_save_error(&self) -> Option<String> {
        self.shared
            .lock()
            .ok()
            .and_then(|s| s.last_save_error.clone())
    }

    /// 查询是否已因数据库格式/读取损坏进入全局只读 `fatal_error` 状态。
    #[must_use]
    pub fn is_fatal(&self) -> bool {
        self.fatal_atomic.load(Ordering::Acquire)
    }

    /// 返回锁存的 `fatal_error` 原因。
    #[must_use]
    pub fn fatal_reason(&self) -> Option<String> {
        if !self.is_fatal() {
            return None;
        }
        self.shared
            .lock()
            .ok()
            .and_then(|s| s.fatal_error.clone())
            .or_else(|| Some("storage fatal error".to_owned()))
    }

    #[must_use]
    pub fn saved_chunk_count(&self) -> usize {
        self.disk.read().map(|d| d.saved_coords.len()).unwrap_or(0)
    }

    /// 返回当前已落盘的全部脏 L0 区块坐标清单。
    #[must_use]
    pub fn saved_chunk_coords(&self) -> Vec<ChunkCoord> {
        let mut coords: Vec<ChunkCoord> = self
            .disk
            .read()
            .map(|d| d.saved_coords.iter().copied().collect())
            .unwrap_or_default();
        coords.sort_unstable();
        coords
    }

    /// 无副作用只读窥探一批已落盘历史脏块中当前为有效均匀单态或固体单态的记录。
    pub(crate) fn peek_uniform_summary(
        &self,
        coords: &[ChunkCoord],
    ) -> HashMap<ChunkCoord, PeekedUniformSummary> {
        let mut out = HashMap::new();
        if coords.is_empty() || self.is_fatal() || self.closed.load(Ordering::Acquire) {
            return out;
        }
        let disk_lookup: Vec<ChunkCoord> = self
            .disk
            .read()
            .map(|d| {
                coords
                    .iter()
                    .copied()
                    .filter(|c| d.saved_coords.contains(c))
                    .collect()
            })
            .unwrap_or_default();
        if disk_lookup.is_empty() {
            return out;
        }
        if let Ok(db_guard) = self.db.read()
            && let Some(db) = db_guard.as_ref()
            && let Ok(read_txn) = db.begin_read()
            && let Ok(table) = read_txn.open_table(CHUNK_DIFFS_TABLE)
        {
            for coord in disk_lookup {
                let key = encode_chunk_key(coord);
                if let Ok(Some(value)) = table.get(&key)
                    && let Ok(chunk) = decode_chunk_record(coord, value.value())
                    && let Some(solid) = chunk.solid_uniform_value()
                {
                    out.insert(
                        coord,
                        PeekedUniformSummary {
                            full: chunk.uniform_value(),
                            solid,
                        },
                    );
                }
            }
        }
        out
    }

    #[must_use]
    pub fn stats(&self) -> StorageStats {
        let pending_dirty = self.shared.lock().map(|s| s.in_flight_count).unwrap_or(0);
        let (saved_chunks, log_bytes) = self
            .disk
            .read()
            .map(|d| (d.saved_coords.len(), d.db_bytes))
            .unwrap_or((0, 0));
        StorageStats {
            saved_chunks,
            pending_dirty,
            log_bytes,
            total_records: saved_chunks,
        }
    }

    /// 对当前已打开的 `world.redb` 执行只读诊断检查。
    pub fn inspect(&self) -> io::Result<WorldStorageInspection> {
        let db_bytes = fs::metadata(&self.db_path)?.len();
        let db_guard = self.db.read().map_err(|_| lock_poisoned())?;
        let db = db_guard
            .as_ref()
            .ok_or_else(|| io::Error::other("world.redb closed"))?;
        inspect_readable_db(db, &self.dir, db_bytes)
    }

    /// 等待在途检查点完成后对 `world.redb` 执行一次 CoW 空闲页压缩回收。
    pub fn compact(&self) -> io::Result<()> {
        {
            let mut state = self.shared.lock().map_err(|_| lock_poisoned())?;
            while state.busy && !state.writer_exited {
                state = self.cvar.wait(state).map_err(|_| lock_poisoned())?;
            }
            if let Some(reason) = state.fatal_error.as_ref() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, reason.clone()));
            }
            if self.closed.load(Ordering::Acquire) {
                return Err(io::Error::other("world.redb closed"));
            }
            state.busy = true;
        }
        let res = (|| -> io::Result<()> {
            let mut db_guard = self.db.write().map_err(|_| lock_poisoned())?;
            if let Some(db_mut) = db_guard.as_mut()
                && let Err(redb_err) = compact_db(db_mut)
            {
                let fatal = is_redb_fatal(&redb_err);
                let io_err = redb_err_to_io(redb_err);
                if fatal {
                    self.latch_fatal(io_err.to_string());
                }
                return Err(io_err);
            }
            drop(db_guard);
            let db_bytes = fs::metadata(&self.db_path).map_or(0, |m| m.len());
            self.disk.write().map_err(|_| lock_poisoned())?.db_bytes = db_bytes;
            Ok(())
        })();
        if let Ok(mut state) = self.shared.lock() {
            state.busy = false;
            self.cvar.notify_all();
        }
        res
    }

    fn shutdown_inner(&self, rotate_backup: bool) -> io::Result<()> {
        {
            let mut state = self.shared.lock().map_err(|_| lock_poisoned())?;
            state.shutdown = true;
            self.cvar.notify_all();
        }
        let handle = self.join_handle.lock().map_err(|_| lock_poisoned())?.take();
        if let Some(handle) = handle
            && handle.join().is_err()
        {
            return Err(io::Error::other("storage writer thread panicked"));
        }
        let should_rotate =
            rotate_backup && !self.is_fatal() && !self.closed.load(Ordering::Acquire);
        let close_res = {
            self.closed.store(true, Ordering::Release);
            let taken = self.db.write().map_err(|_| lock_poisoned())?.take();
            match taken {
                Some(db_owned) => db_owned.close().map_err(|e| redb_err_to_io(e.into())),
                None => Ok(()),
            }
        };
        if close_res.is_ok() && should_rotate {
            rotate_backup_best_effort(&self.db_path, &self.dir);
        }
        close_res
    }

    /// 等待在途检查点结束、关闭 `world.redb` 并在无 `fatal_error` 时轮转 `world.redb.bak`（幂等）。
    pub fn close(&self) -> io::Result<()> {
        self.shutdown_inner(true)
    }

    /// [`Self::close`] 的语义别名。
    pub fn flush_and_shutdown(&self) -> io::Result<()> {
        self.close()
    }

    /// 退出后台写者线程并关闭 `world.redb`（不等待业务侧新提交，也不覆写 `world.redb.bak`）。
    pub fn shutdown_without_flush(&self) {
        if let Ok(mut state) = self.shared.lock() {
            state.in_flight = None;
            state.in_flight_count = 0;
            state.shutdown = true;
            self.cvar.notify_all();
        }
        let _ = self.shutdown_inner(false);
    }
}

impl Drop for WorldStorage {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

struct WriterCtx {
    dir: PathBuf,
    db_path: PathBuf,
    meta: Arc<Mutex<WorldMeta>>,
    db: Arc<RwLock<Option<Database>>>,
    closed: Arc<AtomicBool>,
    fatal_atomic: Arc<AtomicBool>,
    disk: Arc<RwLock<DiskIndex>>,
    shared: Arc<Mutex<WriterShared>>,
    cvar: Arc<Condvar>,
}

impl WriterCtx {
    fn record_transient_error(&self, msg: String) {
        if let Ok(mut state) = self.shared.lock() {
            state.last_save_error = Some(msg);
        }
    }

    fn latch_fatal(&self, reason: String) {
        self.fatal_atomic.store(true, Ordering::Release);
        if let Ok(mut state) = self.shared.lock() {
            if state.fatal_error.is_none() {
                state.fatal_error = Some(reason.clone());
            }
            state.last_save_error = Some(reason);
        }
    }
}

fn writer_loop(ctx: WriterCtx) {
    loop {
        let next = {
            let Ok(mut state) = ctx.shared.lock() else {
                return;
            };
            while state.in_flight.is_none() && !state.shutdown {
                match ctx.cvar.wait(state) {
                    Ok(s) => state = s,
                    Err(_) => return,
                }
            }
            if let Some(cp) = state.in_flight.take() {
                Some(cp)
            } else {
                state.writer_exited = true;
                ctx.cvar.notify_all();
                return;
            }
        };

        if let Some(cp) = next {
            let outcome = execute_checkpoint_commit(&ctx, &cp);
            if let Ok(mut state) = ctx.shared.lock() {
                state.completed = Some(outcome);
                state.busy = false;
                state.in_flight_count = 0;
                ctx.cvar.notify_all();
            }
        }
    }
}

fn execute_checkpoint_commit(ctx: &WriterCtx, cp: &SaveCheckpoint) -> CheckpointResult {
    let coords: Vec<ChunkCoord> = cp.chunks.iter().map(|(c, _)| *c).collect();
    if ctx.closed.load(Ordering::Acquire) {
        let err = io::Error::other("world.redb closed");
        ctx.record_transient_error(err.to_string());
        return Err((coords, err));
    }
    if ctx.fatal_atomic.load(Ordering::Acquire) {
        let msg = ctx
            .shared
            .lock()
            .ok()
            .and_then(|s| s.fatal_error.clone())
            .unwrap_or_else(|| "storage fatal error".to_owned());
        return Err((coords, io::Error::new(io::ErrorKind::InvalidData, msg)));
    }

    let encoded_meta = match cp.meta.encode() {
        Ok(bytes) => bytes,
        Err(err) => {
            ctx.record_transient_error(err.to_string());
            return Err((coords, err));
        }
    };
    let encoded_player = match cp.player.as_ref() {
        Some(player) => match encode_player_record(player) {
            Ok(bytes) => Some(bytes),
            Err(err) => {
                ctx.record_transient_error(err.to_string());
                return Err((coords, err));
            }
        },
        None => None,
    };

    // 在开启数据库提交前先落盘并同步旁侧临时文件：若磁盘满或路径受阻，事务未提交且零部分写入。
    let tmp_meta_path = match write_synced_temp_file(&ctx.dir, SIDECAR_META_TMP_FILE, &encoded_meta)
    {
        Ok(path) => path,
        Err(err) => {
            ctx.record_transient_error(err.to_string());
            return Err((coords, err));
        }
    };

    let commit_res: Result<(), Result<redb::Error, io::Error>> = (|| {
        let db_guard = ctx.db.read().map_err(|_| Err(lock_poisoned()))?;
        let db = db_guard
            .as_ref()
            .ok_or_else(|| Err(io::Error::other("world.redb closed")))?;
        let write_txn = db.begin_write().map_err(|e| Ok(e.into()))?;
        {
            let mut meta_table = write_txn.open_table(META_TABLE).map_err(|e| Ok(e.into()))?;
            meta_table
                .insert(META_RECORD_KEY, encoded_meta.as_slice())
                .map_err(|e| Ok(e.into()))?;
            if let Some(player_bytes) = encoded_player.as_deref() {
                let mut player_table = write_txn
                    .open_table(PLAYER_STATE_TABLE)
                    .map_err(|e| Ok(e.into()))?;
                player_table
                    .insert(PLAYER_STATE_KEY, player_bytes)
                    .map_err(|e| Ok(e.into()))?;
            }
            if !cp.chunks.is_empty() {
                let mut chunks_table = write_txn
                    .open_table(CHUNK_DIFFS_TABLE)
                    .map_err(|e| Ok(e.into()))?;
                let mut scratch = Vec::with_capacity(4096);
                for (coord, chunk) in &cp.chunks {
                    let key = encode_chunk_key(*coord);
                    encode_chunk_record(&key, chunk, &mut scratch);
                    chunks_table
                        .insert(&key, scratch.as_slice())
                        .map_err(|e| Ok(e.into()))?;
                }
            }
        }
        write_txn.commit().map_err(|e| Ok(e.into()))?;
        Ok(())
    })();

    match commit_res {
        Ok(()) => {}
        Err(Ok(redb_err)) => {
            let _ = fs::remove_file(&tmp_meta_path);
            let fatal = is_redb_fatal(&redb_err);
            let io_err = redb_err_to_io(redb_err);
            if fatal {
                ctx.latch_fatal(io_err.to_string());
            } else {
                ctx.record_transient_error(io_err.to_string());
            }
            return Err((coords, io_err));
        }
        Err(Err(io_err)) => {
            let _ = fs::remove_file(&tmp_meta_path);
            ctx.record_transient_error(io_err.to_string());
            return Err((coords, io_err));
        }
    }

    let db_bytes = fs::metadata(&ctx.db_path).map_or(0, |m| m.len());
    if let Ok(mut meta_guard) = ctx.meta.lock() {
        *meta_guard = cp.meta.clone();
    }
    if let Ok(mut disk) = ctx.disk.write() {
        for &coord in &coords {
            disk.saved_coords.insert(coord);
        }
        disk.db_bytes = db_bytes;
    }

    if let Err(err) = replace_file(&tmp_meta_path, &ctx.dir.join(META_FILE)) {
        let _ = fs::remove_file(&tmp_meta_path);
        ctx.record_transient_error(err.to_string());
        return Err((coords, err));
    }

    if let Ok(mut state) = ctx.shared.lock() {
        state.last_save_error = None;
    }
    Ok(coords)
}
