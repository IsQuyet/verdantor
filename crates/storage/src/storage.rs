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
        REDB_CACHE_BYTES, compact_db, init_new_db_tables, is_db_format_io_error, is_redb_io_latch,
        is_redb_schema_or_corrupt, load_existing_db_state, lock_poisoned,
        open_validated_existing_db, read_existing_meta, read_player_state_from_db_inner,
        read_player_state_from_readable, redb_err_to_io,
    },
};

pub use codec::crc32;
pub use inspect::{ChunkRecordAnomaly, WorldStorageInspection, inspect_world_storage};
#[cfg(test)]
use meta::META_TMP_FILE;
pub use meta::{DEFAULT_WORLD_SEED, META_FILE, META_FORMAT_VERSION, REDB_FILE, WorldMeta};
pub(crate) use meta::{
    MAX_WORLD_DISPLAY_NAME_BYTES, MetaReadOutcome, WORLD_ARTIFACT_FILES, read_meta_outcome,
};
#[cfg(any(test, feature = "test-support"))]
use redb_io::ToggleableFileBackend;
#[cfg(any(test, feature = "test-support"))]
pub use redb_io::{inject_corrupt_chunk_record, make_valid_crc_bad_payload_chunk_record};

#[cfg(any(test, feature = "test-support"))]
type DbOpener = dyn Fn(&Path) -> io::Result<Database> + Send + Sync;

use crate::player_state::PersistedPlayerState;

/// 单次整世界原子检查点载荷：全部待落盘地形块、世界元数据与可选结构化玩家状态。
#[derive(Debug, Clone)]
pub struct SaveCheckpoint {
    pub chunks: Vec<(ChunkCoord, Arc<ChunkData>)>,
    pub meta: WorldMeta,
    pub player_state: Option<PersistedPlayerState>,
}

/// 后台检查点回执：成功返回本次已原子落盘的区块坐标；失败返回退回调用方的区块坐标与错误。
pub type CheckpointResult = Result<Vec<ChunkCoord>, (Vec<ChunkCoord>, io::Error)>;

/// 启动期对持久化历史脏块只读窥探得到的单态摘要（不触发故障锁存与写盘）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeekedUniformSummary {
    /// 全三列均均匀一致时为 `Some(sample)`（用于完整脏索引折叠）。
    pub full: Option<VoxelSample>,
    /// 自然列与方块列各自均匀一致时的 `(natural, block)`（忽略液体列，用于固体表面脏索引折叠）。
    pub solid: (voxel::NaturalSample, voxel::BlockId),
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

/// 极简整世界检查点快照持久化存储（单文件 ACID `redb` + 旁侧 `world.meta`）。
///
/// 后台单写者线程最多同时处理 1 个在途 Checkpoint，零无限队列、零微事务屏障、零单块故障隔离状态机：
/// - 瞬态写盘失败回滚单笔事务并丢弃可能锁存 `PreviousIo` 的旧 `Database` 句柄（后续操作透明重开），
///   退回脏块坐标并记录 `last_save_error`，后续任意 Checkpoint 提交成功即清除；
/// - 数据库格式/schema 或读取损坏锁存 `fatal_error`，在 `db` 写锁内彻底停止后续一切写入与压缩。
pub struct WorldStorage {
    dir: PathBuf,
    db_path: PathBuf,
    authoritative_instance_id: [u8; 16],
    meta: Arc<Mutex<WorldMeta>>,
    db: Arc<RwLock<Option<Database>>>,
    #[cfg(any(test, feature = "test-support"))]
    db_opener: Option<Arc<DbOpener>>,
    closed: Arc<AtomicBool>,
    fatal_atomic: Arc<AtomicBool>,
    disk: Arc<RwLock<DiskIndex>>,
    shared: Arc<Mutex<WriterShared>>,
    cvar: Arc<Condvar>,
    join_handle: Mutex<Option<JoinHandle<()>>>,
}

impl WorldStorage {
    /// 在全新世界目录中初始化 `world.redb` 与旁侧 `world.meta`（`player_state` 表初始为空）。
    pub fn create_new(dir: impl AsRef<Path>, meta: WorldMeta) -> io::Result<Self> {
        Self::create_new_with_player(dir, meta, None)
    }

    /// 在全新世界目录中初始化 `world.redb`、`world.meta` 与可选初始结构化玩家状态。
    pub fn create_new_with_player(
        dir: impl AsRef<Path>,
        meta: WorldMeta,
        initial_player_state: Option<&PersistedPlayerState>,
    ) -> io::Result<Self> {
        Self::create_new_with(
            dir.as_ref(),
            meta,
            initial_player_state,
            |file| {
                redb::Builder::new()
                    .set_cache_size(REDB_CACHE_BYTES)
                    .create_with_backend(redb::backends::FileBackend::new(file))
                    .map_err(|e| redb_err_to_io(e.into()))
            },
            init_new_db_tables,
            write_initial_meta_exclusive,
            #[cfg(any(test, feature = "test-support"))]
            None,
        )
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn create_new_with_opener_for_test(
        dir: impl AsRef<Path>,
        meta: WorldMeta,
        db_opener: Arc<DbOpener>,
    ) -> io::Result<Self> {
        let dir_ref = dir.as_ref();
        let db_path = dir_ref.join(REDB_FILE);
        let opener_for_create = Arc::clone(&db_opener);
        Self::create_new_with(
            dir_ref,
            meta,
            None,
            move |file| {
                drop(file);
                opener_for_create(&db_path)
            },
            init_new_db_tables,
            write_initial_meta_exclusive,
            Some(db_opener),
        )
    }

    fn create_new_with<FOpen, FInit, FMeta>(
        dir: &Path,
        meta: WorldMeta,
        initial_player_state: Option<&PersistedPlayerState>,
        open_db: FOpen,
        init_db: FInit,
        write_meta: FMeta,
        #[cfg(any(test, feature = "test-support"))] db_opener: Option<Arc<DbOpener>>,
    ) -> io::Result<Self>
    where
        FOpen: FnOnce(fs::File) -> io::Result<Database>,
        FInit: FnOnce(&Database, &[u8], Option<&PersistedPlayerState>) -> io::Result<[u8; 16]>,
        FMeta: FnOnce(&Path, &[u8]) -> Result<(), (io::Error, bool)>,
    {
        let dir = dir.to_path_buf();
        let db_path = dir.join(REDB_FILE);
        let meta_path = dir.join(META_FILE);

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

        let instance_id = match init_db(&db, &encoded, initial_player_state) {
            Ok(id) => id,
            Err(err) => {
                drop(db);
                return Err(rollback_created_files(err, &db_path, None));
            }
        };

        if let Err((err, created_meta)) = write_meta(&meta_path, &encoded) {
            drop(db);
            return Err(rollback_created_files(
                err,
                &db_path,
                created_meta.then_some(meta_path.as_path()),
            ));
        }

        match Self::spawn_with_db(
            dir,
            db_path.clone(),
            instance_id,
            db,
            meta,
            HashSet::new(),
            #[cfg(any(test, feature = "test-support"))]
            db_opener,
        ) {
            Ok(storage) => Ok(storage),
            Err(err) => Err(rollback_created_files(err, &db_path, Some(&meta_path))),
        }
    }

    /// 打开已有世界存储目录（严格验表校验并遍历校验全部 `chunk_diffs` 头与 CRC32；缺失或损坏直接报错拒载）。
    pub fn open_existing(dir: impl AsRef<Path>) -> io::Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let db_path = dir.join(REDB_FILE);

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
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    "missing world.redb in existing world directory",
                ));
            }
            Err(err) => return Err(err),
        }

        let db = open_validated_existing_db(&db_path)?;
        let (meta, instance_id, saved_coords) = load_existing_db_state(&dir, &db)?;
        cleanup_stale_tmp(&dir);
        Self::spawn_with_db(
            dir,
            db_path,
            instance_id,
            db,
            meta,
            saved_coords,
            #[cfg(any(test, feature = "test-support"))]
            None,
        )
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
        authoritative_instance_id: [u8; 16],
        db: Database,
        meta: WorldMeta,
        saved_coords: HashSet<ChunkCoord>,
        #[cfg(any(test, feature = "test-support"))] db_opener: Option<Arc<DbOpener>>,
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
            authoritative_instance_id,
            meta: Arc::clone(&meta_lock),
            db: Arc::clone(&db_lock),
            #[cfg(any(test, feature = "test-support"))]
            db_opener: db_opener.clone(),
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
            authoritative_instance_id,
            meta: meta_lock,
            db: db_lock,
            #[cfg(any(test, feature = "test-support"))]
            db_opener,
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

    /// 以只读方式读取指定世界目录 `world.redb` 中的结构化权威玩家状态（未写入过时返回 `Ok(None)`）。
    pub fn read_player_state(dir: impl AsRef<Path>) -> io::Result<Option<PersistedPlayerState>> {
        let db_path = dir.as_ref().join(REDB_FILE);
        let fs_meta = fs::symlink_metadata(&db_path)?;
        if !fs_meta.is_file() || fs_meta.len() == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "corrupted or empty world.redb",
            ));
        }
        let db = ReadOnlyDatabase::open(&db_path).map_err(|e| redb_err_to_io(e.into()))?;
        let res = read_player_state_from_readable(&db);
        let close_res = db.close().map_err(|e| redb_err_to_io(e.into()));
        let state = res?;
        close_res?;
        Ok(state)
    }

    /// 在持有 `db` 读锁或写锁临界区内执行读取与必要的 `latch_fatal`，
    /// 确保并发写者/压缩获取写锁时绝不可能越过 `fatal_atomic` 复检继续提交。
    fn with_open_db_read<T>(
        &self,
        read_op: impl Fn(&Database) -> Result<T, Result<redb::Error, io::Error>>,
        should_latch_fatal: impl Fn(&Result<redb::Error, io::Error>) -> bool,
    ) -> io::Result<T> {
        let map_and_latch = |err: Result<redb::Error, io::Error>| -> io::Error {
            let need_latch = should_latch_fatal(&err);
            let io_err = match err {
                Ok(redb_err) => redb_err_to_io(redb_err),
                Err(io_err) => io_err,
            };
            if need_latch {
                self.latch_fatal(io_err.to_string());
            }
            io_err
        };
        {
            let db_guard = self.db.read().map_err(|_| lock_poisoned())?;
            if let Some(db) = db_guard.as_ref() {
                return read_op(db).map_err(map_and_latch);
            }
        }
        let mut db_guard = self.db.write().map_err(|_| lock_poisoned())?;
        if let Err(io_err) = reopen_db_locked(
            &self.db_path,
            self.authoritative_instance_id,
            &self.closed,
            &self.fatal_atomic,
            &self.shared,
            &self.cvar,
            &mut db_guard,
            #[cfg(any(test, feature = "test-support"))]
            self.db_opener.as_deref(),
        ) {
            return Err(map_and_latch(Err(io_err)));
        }
        let db = db_guard
            .as_ref()
            .ok_or_else(|| io::Error::other("world.redb closed"))?;
        read_op(db).map_err(map_and_latch)
    }

    /// 从当前已打开的 `world.redb` 加载结构化权威玩家状态（未写入过时返回 `Ok(None)`）；
    /// 损坏或不可读时在 `db` 锁内锁存 `fatal_error` 并报错。
    pub fn load_player_state(&self) -> io::Result<Option<PersistedPlayerState>> {
        if self.closed.load(Ordering::Acquire) {
            return Err(io::Error::other("world.redb closed"));
        }
        self.with_open_db_read(read_player_state_from_db_inner, |err| match err {
            Ok(_) => true,
            Err(io_err) => is_db_format_io_error(io_err),
        })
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
    /// （即使 `cp.chunks` 为空也写入 `world_meta` 与可选 `player_state`），并最佳努力刷新旁侧 `world.meta`。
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
            authoritative_instance_id: self.authoritative_instance_id,
            meta: Arc::clone(&self.meta),
            db: Arc::clone(&self.db),
            #[cfg(any(test, feature = "test-support"))]
            db_opener: self.db_opener.clone(),
            closed: Arc::clone(&self.closed),
            fatal_atomic: Arc::clone(&self.fatal_atomic),
            disk: Arc::clone(&self.disk),
            shared: Arc::clone(&self.shared),
            cvar: Arc::clone(&self.cvar),
        };
        let res = execute_checkpoint_commit(&ctx, &cp);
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

    /// 同步更新并原子落盘 `world_meta` 与旁侧 `world.meta`（`chunks` 为空）。
    pub fn save_meta(&self, meta: WorldMeta) -> io::Result<()> {
        self.save_checkpoint_blocking(SaveCheckpoint {
            chunks: Vec::new(),
            meta,
            player_state: None,
        })
        .map(|_| ())
    }

    /// O(1) 内存索引短路读取：未落盘块直接返回 `Ok(None)`；已知已落盘块从 `world.redb` 解码并校验 CRC32，
    /// 任意重开或读取失败（含占用/权限/I/O 错误或损坏记录）均在 `db` 锁内锁存 `fatal_error` 停止后续一切写入。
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
        let chunk = self.with_open_db_read(
            |db| {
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
            },
            |_| true,
        )?;
        Ok(Some(Arc::new(chunk)))
    }

    fn latch_fatal(&self, reason: String) {
        latch_fatal_state(&self.fatal_atomic, &self.shared, &self.cvar, reason);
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
    #[must_use]
    pub fn peek_uniform_summary(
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
        self.with_open_db_read(
            |db| inspect_readable_db(db, &self.dir, db_bytes).map_err(Err),
            |_| false,
        )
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
            reopen_db_locked(
                &self.db_path,
                self.authoritative_instance_id,
                &self.closed,
                &self.fatal_atomic,
                &self.shared,
                &self.cvar,
                &mut db_guard,
                #[cfg(any(test, feature = "test-support"))]
                self.db_opener.as_deref(),
            )?;
            if let Some(db_mut) = db_guard.as_mut()
                && let Err(redb_err) = compact_db(db_mut)
            {
                let corrupt = is_redb_schema_or_corrupt(&redb_err);
                let drop_handle = is_redb_io_latch(&redb_err);
                let io_err = redb_err_to_io(redb_err);
                if corrupt {
                    self.latch_fatal(io_err.to_string());
                } else {
                    if drop_handle {
                        let _ = db_guard.take();
                    }
                    if let Ok(mut state) = self.shared.lock() {
                        state.last_save_error = Some(io_err.to_string());
                    }
                }
                return Err(io_err);
            }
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

    fn shutdown_inner(&self) -> io::Result<()> {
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
        self.closed.store(true, Ordering::Release);
        let taken = self.db.write().map_err(|_| lock_poisoned())?.take();
        match taken {
            Some(db_owned) => db_owned.close().map_err(|e| redb_err_to_io(e.into())),
            None => Ok(()),
        }
    }

    /// 等待在途检查点结束并关闭 `world.redb`（幂等）。
    pub fn close(&self) -> io::Result<()> {
        self.shutdown_inner()
    }

    /// [`Self::close`] 的语义别名。
    pub fn flush_and_shutdown(&self) -> io::Result<()> {
        self.close()
    }

    #[cfg(feature = "test-support")]
    pub(crate) fn corrupt_live_chunk_for_test(&self, coord: ChunkCoord, raw: &[u8]) {
        let db_guard = self.db.write().expect("db write lock");
        let db = db_guard.as_ref().expect("db open");
        let txn = db.begin_write().expect("begin write");
        {
            let mut table = txn.open_table(CHUNK_DIFFS_TABLE).expect("open chunk_diffs");
            table
                .insert(&encode_chunk_key(coord), raw)
                .expect("overwrite chunk record");
        }
        txn.commit().expect("commit live corruption");
    }

    /// 退出后台写者线程并关闭 `world.redb`（丢弃尚未执行的后台检查点）。
    pub fn shutdown_without_flush(&self) {
        if let Ok(mut state) = self.shared.lock() {
            state.in_flight = None;
            state.in_flight_count = 0;
            state.shutdown = true;
            self.cvar.notify_all();
        }
        let _ = self.shutdown_inner();
    }
}

impl Drop for WorldStorage {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

/// 测试辅助：创建可按需注入真实写盘 `io::Error` 并统计打开次数的 [`WorldStorage`]。
#[cfg(feature = "test-support")]
pub fn create_toggleable_storage(
    dir: &Path,
    meta: WorldMeta,
    fail_writes: Arc<AtomicBool>,
    open_count: Option<Arc<std::sync::atomic::AtomicUsize>>,
) -> io::Result<WorldStorage> {
    let opener = Arc::new(move |db_path: &Path| {
        if let Some(counter) = open_count.as_ref() {
            counter.fetch_add(1, Ordering::SeqCst);
        }
        let backend = ToggleableFileBackend::open_path(db_path, Arc::clone(&fail_writes))?;
        redb::Builder::new()
            .set_cache_size(REDB_CACHE_BYTES)
            .set_check_integrity_on_open(true)
            .create_with_backend(backend)
            .map_err(|e| redb_err_to_io(e.into()))
    });
    WorldStorage::create_new_with_opener_for_test(dir, meta, opener)
}

/// 测试辅助：向已打开的 `WorldStorage` 实时覆写指定区块记录原始字节。
#[cfg(feature = "test-support")]
pub fn corrupt_live_chunk(storage: &WorldStorage, coord: ChunkCoord, raw: &[u8]) {
    storage.corrupt_live_chunk_for_test(coord, raw);
}

struct WriterCtx {
    dir: PathBuf,
    db_path: PathBuf,
    authoritative_instance_id: [u8; 16],
    meta: Arc<Mutex<WorldMeta>>,
    db: Arc<RwLock<Option<Database>>>,
    #[cfg(any(test, feature = "test-support"))]
    db_opener: Option<Arc<DbOpener>>,
    closed: Arc<AtomicBool>,
    fatal_atomic: Arc<AtomicBool>,
    disk: Arc<RwLock<DiskIndex>>,
    shared: Arc<Mutex<WriterShared>>,
    cvar: Arc<Condvar>,
}

fn latch_fatal_state(
    fatal_atomic: &AtomicBool,
    shared: &Mutex<WriterShared>,
    cvar: &Condvar,
    reason: String,
) {
    fatal_atomic.store(true, Ordering::Release);
    if let Ok(mut state) = shared.lock() {
        if state.fatal_error.is_none() {
            state.fatal_error = Some(reason.clone());
        }
        state.last_save_error = Some(reason);
        cvar.notify_all();
    }
}

impl WriterCtx {
    fn record_transient_error(&self, msg: String) {
        if let Ok(mut state) = self.shared.lock() {
            state.last_save_error = Some(msg);
        }
    }

    fn latch_fatal(&self, reason: String) {
        latch_fatal_state(&self.fatal_atomic, &self.shared, &self.cvar, reason);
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

fn verify_reopened_identity(
    db: &impl ReadableDatabase,
    authoritative_instance_id: [u8; 16],
) -> io::Result<()> {
    let read_txn = db.begin_read().map_err(|e| redb_err_to_io(e.into()))?;
    let (_, maybe_instance_id) = read_existing_meta(&read_txn)?;
    match maybe_instance_id {
        Some(actual_id) if actual_id == authoritative_instance_id => Ok(()),
        Some(_) => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "reopened world.redb world_instance_id mismatch",
        )),
        None => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "reopened world.redb is missing world_instance_id",
        )),
    }
}

#[cfg_attr(
    any(test, feature = "test-support"),
    expect(
        clippy::too_many_arguments,
        reason = "测试构建额外传入可选 db_opener 注入点以验证 PreviousIo 重开与身份校验"
    )
)]
fn reopen_db_locked(
    db_path: &Path,
    authoritative_instance_id: [u8; 16],
    closed: &AtomicBool,
    fatal_atomic: &AtomicBool,
    shared: &Mutex<WriterShared>,
    cvar: &Condvar,
    db_guard: &mut Option<Database>,
    #[cfg(any(test, feature = "test-support"))] db_opener: Option<&DbOpener>,
) -> io::Result<()> {
    if closed.load(Ordering::Acquire) {
        return Err(io::Error::other("world.redb closed"));
    }
    if fatal_atomic.load(Ordering::Acquire) {
        let msg = shared
            .lock()
            .ok()
            .and_then(|s| s.fatal_error.clone())
            .unwrap_or_else(|| "storage fatal error".to_owned());
        return Err(io::Error::new(io::ErrorKind::InvalidData, msg));
    }
    if db_guard.is_some() {
        return Ok(());
    }

    // 先以只读方式核对不可变 128-bit world_instance_id，确保误换入的健康他档被零字节修改拒载。
    match ReadOnlyDatabase::open(db_path) {
        Ok(ro_db) => {
            let id_res = verify_reopened_identity(&ro_db, authoritative_instance_id);
            let close_res = ro_db.close().map_err(|e| redb_err_to_io(e.into()));
            if let Err(io_err) = id_res {
                latch_fatal_state(fatal_atomic, shared, cvar, io_err.to_string());
                return Err(io_err);
            }
            if let Err(io_err) = close_res {
                if is_db_format_io_error(&io_err) {
                    latch_fatal_state(fatal_atomic, shared, cvar, io_err.to_string());
                }
                return Err(io_err);
            }
        }
        Err(redb::DatabaseError::RepairAborted) => {
            // 上次瞬态写错使 redb 处于待恢复态时，放行读写打开完成恢复后再强校验身份。
        }
        Err(err) => {
            let io_err = redb_err_to_io(err.into());
            if is_db_format_io_error(&io_err) {
                latch_fatal_state(fatal_atomic, shared, cvar, io_err.to_string());
            }
            return Err(io_err);
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    let open_res = match db_opener {
        Some(open_fn) => open_fn(db_path),
        None => redb::Builder::new()
            .set_cache_size(REDB_CACHE_BYTES)
            .set_check_integrity_on_open(true)
            .open(db_path)
            .map_err(|e| redb_err_to_io(e.into())),
    };
    #[cfg(not(any(test, feature = "test-support")))]
    let open_res = redb::Builder::new()
        .set_cache_size(REDB_CACHE_BYTES)
        .set_check_integrity_on_open(true)
        .open(db_path)
        .map_err(|e| redb_err_to_io(e.into()));

    let reopened = match open_res {
        Ok(db) => db,
        Err(io_err) => {
            if is_db_format_io_error(&io_err) {
                latch_fatal_state(fatal_atomic, shared, cvar, io_err.to_string());
            }
            return Err(io_err);
        }
    };

    // 读写打开后再次核对身份，关闭只读预检与读写重开之间的竞态窗口。
    if let Err(io_err) = verify_reopened_identity(&reopened, authoritative_instance_id) {
        drop(reopened);
        latch_fatal_state(fatal_atomic, shared, cvar, io_err.to_string());
        return Err(io_err);
    }

    *db_guard = Some(reopened);
    Ok(())
}

fn refresh_sidecar_meta_best_effort(dir: &Path, encoded_meta: &[u8]) {
    match write_synced_temp_file(dir, SIDECAR_META_TMP_FILE, encoded_meta) {
        Ok(tmp_path) => {
            if let Err(err) = replace_file(&tmp_path, &dir.join(META_FILE)) {
                let _ = fs::remove_file(&tmp_path);
                eprintln!(
                    "verdantor: failed to replace sidecar world.meta in '{}': {err}",
                    dir.display()
                );
            }
        }
        Err(err) => {
            eprintln!(
                "verdantor: failed to write sidecar world.meta.tmp in '{}': {err}",
                dir.display()
            );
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

    // 全部编码与校验在获取写锁、开启 redb 写事务之前完成，确保事务内零校验失败路径。
    let encoded_meta = match cp.meta.encode() {
        Ok(bytes) => bytes,
        Err(err) => {
            ctx.record_transient_error(err.to_string());
            return Err((coords, err));
        }
    };
    let encoded_player = match cp
        .player_state
        .as_ref()
        .map(encode_player_record)
        .transpose()
    {
        Ok(bytes) => bytes,
        Err(err) => {
            ctx.record_transient_error(err.to_string());
            return Err((coords, err));
        }
    };
    let mut chunk_entries = Vec::with_capacity(cp.chunks.len());
    let mut chunk_buf = Vec::new();
    let mut scratch = Vec::new();
    for (coord, chunk) in &cp.chunks {
        let key = encode_chunk_key(*coord);
        encode_chunk_record(&key, chunk, &mut scratch);
        let start = chunk_buf.len();
        chunk_buf.extend_from_slice(&scratch);
        chunk_entries.push((key, start, chunk_buf.len()));
    }

    let mut db_guard = match ctx.db.write() {
        Ok(guard) => guard,
        Err(_) => {
            let err = lock_poisoned();
            ctx.record_transient_error(err.to_string());
            return Err((coords, err));
        }
    };

    // 必须在持有 db 写锁的临界区内再次复查 closed/fatal_error 并校验重开文件身份，杜绝并发锁存竞态与串档。
    if let Err(io_err) = reopen_db_locked(
        &ctx.db_path,
        ctx.authoritative_instance_id,
        &ctx.closed,
        &ctx.fatal_atomic,
        &ctx.shared,
        &ctx.cvar,
        &mut db_guard,
        #[cfg(any(test, feature = "test-support"))]
        ctx.db_opener.as_deref(),
    ) {
        if !ctx.fatal_atomic.load(Ordering::Acquire) {
            ctx.record_transient_error(io_err.to_string());
        }
        return Err((coords, io_err));
    }

    let commit_res: Result<(), redb::Error> = (|| {
        let db = db_guard
            .as_ref()
            .expect("reopen_db_locked guarantees open Database handle");
        let write_txn = db.begin_write()?;
        {
            let mut meta_table = write_txn.open_table(META_TABLE)?;
            meta_table.insert(META_RECORD_KEY, encoded_meta.as_slice())?;
            if let Some(player_bytes) = encoded_player.as_deref() {
                let mut player_table = write_txn.open_table(PLAYER_STATE_TABLE)?;
                player_table.insert(PLAYER_STATE_KEY, player_bytes)?;
            }
            if !chunk_entries.is_empty() {
                let mut chunks_table = write_txn.open_table(CHUNK_DIFFS_TABLE)?;
                for &(key, start, end) in &chunk_entries {
                    chunks_table.insert(&key, &chunk_buf[start..end])?;
                }
            }
        }
        write_txn.commit()?;
        Ok(())
    })();

    if let Err(redb_err) = commit_res {
        let corrupt = is_redb_schema_or_corrupt(&redb_err);
        let drop_handle = is_redb_io_latch(&redb_err);
        let io_err = redb_err_to_io(redb_err);
        if corrupt {
            ctx.latch_fatal(io_err.to_string());
        } else {
            // redb 5.0.0 在首次写盘 io::Error 后永久锁存 PreviousIo；立即丢弃旧句柄，后续操作透明重开恢复。
            if drop_handle {
                let _ = db_guard.take();
            }
            ctx.record_transient_error(io_err.to_string());
        }
        return Err((coords, io_err));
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
    if let Ok(mut state) = ctx.shared.lock()
        && !ctx.fatal_atomic.load(Ordering::Acquire)
        && state.fatal_error.is_none()
    {
        state.last_save_error = None;
    }
    drop(db_guard);

    // 主库 commit() 已权威落盘：旁侧 world.meta 刷新仅最佳努力告警，绝不推翻或退回已提交坐标。
    refresh_sidecar_meta_best_effort(&ctx.dir, &encoded_meta);
    Ok(coords)
}
