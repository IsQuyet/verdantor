mod codec;
mod inspect;
mod meta;
mod redb_io;
mod writer;

#[cfg(test)]
mod tests;

use std::{
    collections::{HashMap, HashSet},
    fs::{self, OpenOptions},
    io,
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex, RwLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
};

#[cfg(test)]
use redb::StorageBackend;
use redb::{Database, ReadOnlyDatabase, ReadableDatabase, ReadableTable};
use voxel::{ChunkCoord, ChunkData, VoxelSample};

#[cfg(test)]
use self::meta::{META_TMP_FILE, write_atomic_bytes};
use self::{
    codec::{
        decode_chunk_record, decode_player_record_toml, encode_chunk_key, encode_player_record,
    },
    inspect::inspect_readable_db,
    meta::{
        cleanup_stale_tmp, has_existing_world_files, rollback_created_files,
        write_initial_meta_exclusive,
    },
    redb_io::{
        CHUNK_DIFFS_TABLE, DiskState, REDB_CACHE_BYTES, ensure_db_ready, init_new_db_tables,
        is_db_format_io_error, is_redb_io_latch, load_existing_db_state, lock_poisoned,
        open_validated_existing_db, read_player_profile_from_db_inner,
        read_player_profile_from_readable, redb_err_to_io,
    },
    writer::{
        ActiveEditTx, BATCH_FLUSH_CHUNKS, PendingBatch, PendingError, SharedState, SnapshotRequest,
        StagedMeta, StagedPlayer, check_poisoned, has_publishable_pending, poison_session,
        publishable_chunk_count, recompute_published_seq, record_error, writer_loop,
    },
};
use crate::{content::ContentRegistry, inventory::PlayerProfile};

pub use inspect::{ChunkRecordAnomaly, WorldStorageInspection, inspect_world_storage};
pub use meta::WorldMeta;
pub(crate) use meta::{LEGACY_LOG_FILE, META_FILE, REDB_FILE, WORLD_ARTIFACT_FILES};
#[cfg(test)]
pub(crate) use redb_io::inject_corrupt_chunk_record_for_test;

/// 启动期对持久化历史脏块只读窥探得到的单态摘要（不触发故障登记与写盘）。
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
    pub faulted_chunks: usize,
}

/// 轻量编辑事务屏障守卫：在地形脏块入队与对应玩家状态（位姿/背包/快捷栏）更新完成之间，
/// 阻止后台写者提前拆批刷出未配对的脏块，确保 `chunk_diffs`、`world_meta` 与 `player_state`
/// 始终按一致代际成对发布。支持同线程嵌套与交错守卫安全隔离，防挂起、防偷渡。
pub struct EditTxGuard<'a> {
    storage: &'a WorldStorage,
    tx_id: u64,
    finished: bool,
    /// 编译期约束 `!Send + !Sync`，禁止跨线程借用或传递守卫导致 `mark_dirty_batch` 线程归属失配。
    _not_send_sync: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl EditTxGuard<'_> {
    /// 判断该编辑事务守卫是否处于活跃状态且归属指定 `WorldStorage` 实例。
    #[must_use]
    pub(crate) fn is_active_for(&self, storage: &WorldStorage) -> bool {
        std::ptr::eq(self.storage, storage) && !self.finished
    }

    /// 原子发布本编辑事务期间入队的全部地形脏块及配对玩家状态（`WorldMeta` 与 `PlayerProfile`）。
    pub fn commit(
        mut self,
        meta: Option<WorldMeta>,
        player: Option<&PlayerProfile>,
    ) -> io::Result<()> {
        self.finished = true;
        let encoded_meta = match meta {
            Some(m) => match m.encode() {
                Ok(bytes) => Some((m, bytes)),
                Err(err) => {
                    self.abort_unpaired_with_error(err.kind(), err.to_string());
                    return Err(err);
                }
            },
            None => None,
        };
        let encoded_player = match player {
            Some(p) => match encode_player_record(p) {
                Ok(bytes) => Some(bytes),
                Err(err) => {
                    self.abort_unpaired_with_error(err.kind(), err.to_string());
                    return Err(err);
                }
            },
            None => None,
        };

        let mut state = self.storage.shared.lock().map_err(|_| lock_poisoned())?;
        let my_entry = state
            .active_edit_txs
            .iter()
            .position(|tx| tx.id == self.tx_id)
            .map(|idx| state.active_edit_txs.remove(idx));
        if let Err(err) = check_poisoned(&state) {
            self.storage.cvar.notify_all();
            return Err(err);
        }
        if state.writer_exited {
            self.storage.cvar.notify_all();
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "storage writer thread has exited",
            ));
        }

        let inherited_meta = my_entry.as_ref().and_then(|e| e.staged_meta.clone());
        let inherited_player = my_entry.as_ref().and_then(|e| e.staged_player.clone());
        let effective_meta = encoded_meta.or(inherited_meta);
        let effective_player = encoded_player.or(inherited_player);

        let tid = thread::current().id();
        if let Some(parent_idx) = state
            .active_edit_txs
            .iter()
            .rposition(|tx| tx.thread == tid && tx.id < self.tx_id)
        {
            let parent_id = state.active_edit_txs[parent_idx].id;
            if let Some(m) = effective_meta {
                state.active_edit_txs[parent_idx].staged_meta = Some(m);
            }
            if let Some(p) = effective_player {
                state.active_edit_txs[parent_idx].staged_player = Some(p);
            }
            for batch in &mut state.pending {
                if batch.owner_tx == Some(self.tx_id) {
                    batch.owner_tx = Some(parent_id);
                }
            }
            return Ok(());
        }

        for batch in &mut state.pending {
            if batch.owner_tx == Some(self.tx_id) {
                batch.owner_tx = None;
            }
        }
        if let Some((meta_val, bytes)) = effective_meta {
            state.next_staged_seq += 1;
            let seq = state.next_staged_seq;
            state.staged_meta = Some(StagedMeta {
                seq,
                meta: meta_val,
                encoded: bytes,
            });
        }
        if let Some(bytes) = effective_player {
            state.next_staged_seq += 1;
            let seq = state.next_staged_seq;
            state.staged_player = Some(StagedPlayer {
                seq,
                encoded: bytes,
            });
        }
        recompute_published_seq(&mut state);
        let queued = publishable_chunk_count(&state);
        let urgent = queued >= BATCH_FLUSH_CHUNKS
            || state.shutdown
            || state.flush_requested_seq > state.flushed_seq
            || state.snapshot_req.is_some()
            || state.active_edit_txs.is_empty();
        drop(state);
        if urgent {
            self.storage.cvar.notify_all();
        } else if queued > 0 {
            self.storage.cvar.notify_one();
        }
        Ok(())
    }

    fn abort_unpaired_with_error(&self, kind: io::ErrorKind, msg: String) {
        if let Ok(mut state) = self.storage.shared.lock() {
            if let Some(idx) = state
                .active_edit_txs
                .iter()
                .position(|tx| tx.id == self.tx_id)
            {
                state.active_edit_txs.remove(idx);
            }
            let had_owned_batches = state.pending.iter().any(|b| b.owner_tx == Some(self.tx_id));
            if had_owned_batches {
                poison_session(
                    &mut state,
                    (kind, msg),
                    &self.storage.flushed_seq_atomic,
                    &self.storage.poisoned_atomic,
                );
            } else {
                recompute_published_seq(&mut state);
            }
            self.storage.cvar.notify_all();
        }
    }
}

impl Drop for EditTxGuard<'_> {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        if let Ok(mut state) = self.storage.shared.lock() {
            if let Some(idx) = state
                .active_edit_txs
                .iter()
                .position(|tx| tx.id == self.tx_id)
            {
                state.active_edit_txs.remove(idx);
            }
            let had_owned_batches = state.pending.iter().any(|b| b.owner_tx == Some(self.tx_id));
            if had_owned_batches {
                poison_session(
                    &mut state,
                    (
                        io::ErrorKind::Other,
                        "edit transaction dropped without publishing paired player state"
                            .to_owned(),
                    ),
                    &self.storage.flushed_seq_atomic,
                    &self.storage.poisoned_atomic,
                );
            } else {
                recompute_published_seq(&mut state);
            }
            self.storage.cvar.notify_all();
        }
    }
}

#[cfg(test)]
type BeforeEnqueueHook = Box<dyn FnOnce(&WorldStorage) + Send>;

/// 脏区块批次入队门的结构化拒绝原因（严格区分会话毒锁与单批并发坏块隔离）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DirtyBatchEnqueueError {
    /// 会话已进入毒锁只读冻结态（或本批在配对事务下因故障块升级为毒锁）。
    Poisoned(String),
    /// 无配对事务/暂存状态时批次命中并发故障块，整批拒绝入队。
    ChunkFaulted { coord: ChunkCoord, reason: String },
}

/// 零阻塞后台单写者脏区块持久化存储（基于纯 Rust 单文件 ACID `redb`，仅保存净差异 L0 Chunk）。
pub struct WorldStorage {
    dir: PathBuf,
    db_path: PathBuf,
    authoritative_identity: (u64, [u8; 16]),
    meta: Arc<Mutex<WorldMeta>>,
    meta_write_lock: Mutex<()>,
    db: Arc<RwLock<Option<Database>>>,
    needs_reopen: Arc<AtomicBool>,
    closed: Arc<AtomicBool>,
    shared: Arc<Mutex<SharedState>>,
    cvar: Arc<Condvar>,
    disk: Arc<RwLock<DiskState>>,
    flushed_seq_atomic: Arc<AtomicU64>,
    faulted_seq_atomic: Arc<AtomicU64>,
    poisoned_atomic: Arc<AtomicBool>,
    #[cfg(test)]
    test_before_enqueue_hook: Mutex<Option<BeforeEnqueueHook>>,
    join_handle: Mutex<Option<JoinHandle<()>>>,
}

impl WorldStorage {
    /// 在全新世界目录中初始化 `world.redb` 与旁侧 `world.meta`。
    ///
    /// - 通过 OS 原子独占标志（`OpenOptions::create_new(true)`）分别创建 `world.redb` 与初始 `world.meta`，
    ///   绝不覆盖、截断或替换既有 `world.redb`、`world.meta` 或 `world.meta.tmp`；
    /// - 若目录内已存在 `world.redb`、`world.meta`、`player.toml` 或旧版 `chunks.log` 等世界文件，
    ///   直接返回错误，绝不覆盖或误删他人文件；
    /// - 初始化任一步失败时先释放数据库与文件句柄，仅回滚本次调用实际创建的文件，并在清理失败时将清理错误串联回报。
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
        FInit: FnOnce(&Database, &[u8]) -> io::Result<[u8; 16]>,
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

        let instance_id = match init_db(&db, &encoded) {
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

        match Self::spawn_with_db(dir, db_path.clone(), db, meta, instance_id, HashSet::new()) {
            Ok(storage) => Ok(storage),
            Err(err) => Err(rollback_created_files(err, &db_path, Some(&meta_path))),
        }
    }

    /// 打开已有世界存储目录（要求存在有效 `world.redb`，绝不静默新建空库）。
    ///
    /// - 缺失 `world.redb` 时直接返回明确错误（若存在旧版 `chunks.log` 返回 `InvalidData`，否则返回 `NotFound`），
    ///   绝不创建新的 `world.redb`；
    /// - 遇到空/损坏/缺表的 `world.redb` 直接返回错误，绝不静默截断、补表或重建；
    /// - 拒开检查完成前绝不修改或清理目录内任何文件。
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

        let db = open_validated_existing_db(&db_path, None)?;
        let (meta, instance_id, known_coords) = load_existing_db_state(&dir, &db)?;
        cleanup_stale_tmp(&dir);
        Self::spawn_with_db(dir, db_path, db, meta, instance_id, known_coords)
    }

    /// 判断打开或读取已有 `world.redb` 返回的 `io::Error` 是否属于已确认的主库内容/schema 故障
    /// （损坏页、截断、格式版本不兼容、必选表缺失/类型不符、非法 `world_instance_id` 长度或坏 `world_meta`/`player_state`）。
    ///
    /// 锁占用、权限受限、`world.meta` 路径冲突或其他瞬态访问错误返回 `false`。
    #[must_use]
    pub fn is_confirmed_db_fault_error(err: &io::Error) -> bool {
        is_db_format_io_error(err)
    }

    #[cfg(test)]
    fn create_with_backend<B: StorageBackend>(
        dir: &Path,
        meta: WorldMeta,
        backend: B,
    ) -> io::Result<Self> {
        let dir = dir.to_path_buf();
        let db_path = dir.join(REDB_FILE);
        let encoded = meta.encode()?;
        fs::create_dir_all(&dir)?;
        let db = redb::Builder::new()
            .set_cache_size(REDB_CACHE_BYTES)
            .create_with_backend(backend)
            .map_err(|e| redb_err_to_io(e.into()))?;
        let instance_id = init_new_db_tables(&db, &encoded)?;
        write_atomic_bytes(&dir, META_TMP_FILE, META_FILE, &encoded)?;
        cleanup_stale_tmp(&dir);
        Self::spawn_with_db(dir, db_path, db, meta, instance_id, HashSet::new())
    }

    fn spawn_with_db(
        dir: PathBuf,
        db_path: PathBuf,
        db: Database,
        meta: WorldMeta,
        world_instance_id: [u8; 16],
        known_coords: HashSet<ChunkCoord>,
    ) -> io::Result<Self> {
        let db_bytes = fs::metadata(&db_path).map_or(0, |m| m.len());

        let disk_state = DiskState {
            known_coords,
            verified_coords: HashSet::new(),
            faulted_chunks: HashMap::new(),
            db_bytes,
        };

        let shared = Arc::new(Mutex::new(SharedState::default()));
        let cvar = Arc::new(Condvar::new());
        let disk = Arc::new(RwLock::new(disk_state));
        let db_lock = Arc::new(RwLock::new(Some(db)));
        let meta_lock = Arc::new(Mutex::new(meta));
        let needs_reopen = Arc::new(AtomicBool::new(false));
        let closed = Arc::new(AtomicBool::new(false));
        let flushed_seq_atomic = Arc::new(AtomicU64::new(0));
        let faulted_seq_atomic = Arc::new(AtomicU64::new(0));
        let poisoned_atomic = Arc::new(AtomicBool::new(false));

        let authoritative_identity = (
            meta_lock.lock().expect("meta lock poisoned").seed,
            world_instance_id,
        );
        let writer_dir = dir.clone();
        let writer_db_path = db_path.clone();
        let writer_meta = Arc::clone(&meta_lock);
        let writer_db = Arc::clone(&db_lock);
        let writer_reopen = Arc::clone(&needs_reopen);
        let writer_closed = Arc::clone(&closed);
        let writer_shared = Arc::clone(&shared);
        let writer_cvar = Arc::clone(&cvar);
        let writer_disk = Arc::clone(&disk);
        let writer_flushed_seq = Arc::clone(&flushed_seq_atomic);
        let writer_faulted_seq = Arc::clone(&faulted_seq_atomic);
        let writer_poisoned = Arc::clone(&poisoned_atomic);
        let handle = thread::Builder::new()
            .name("verdantor-storage".to_owned())
            .spawn(move || {
                writer_loop(
                    writer_dir,
                    writer_db_path,
                    authoritative_identity,
                    writer_meta,
                    writer_db,
                    writer_reopen,
                    writer_closed,
                    writer_shared,
                    writer_cvar,
                    writer_disk,
                    writer_flushed_seq,
                    writer_faulted_seq,
                    writer_poisoned,
                );
            })?;

        Ok(Self {
            dir,
            db_path,
            authoritative_identity,
            meta: meta_lock,
            meta_write_lock: Mutex::new(()),
            db: db_lock,
            needs_reopen,
            closed,
            shared,
            cvar,
            disk,
            flushed_seq_atomic,
            faulted_seq_atomic,
            poisoned_atomic,
            #[cfg(test)]
            test_before_enqueue_hook: Mutex::new(None),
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

    /// 以只读方式读取指定世界目录 `world.redb` 中的权威玩家状态（绝不修改数据库文件）。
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

    /// 从当前已打开的 `world.redb` 加载权威玩家状态（优先命中未刷盘暂存快照以保持写后立读一致性；损坏或缺失时明确报错，绝不静默清空）。
    pub fn load_player_profile(&self, content: &ContentRegistry) -> io::Result<PlayerProfile> {
        {
            let state = self.shared.lock().map_err(|_| lock_poisoned())?;
            if let Some(staged) = state.staged_player.as_ref() {
                let text = decode_player_record_toml(&staged.encoded)?;
                return PlayerProfile::from_toml_str(text, content)
                    .map_err(|msg| io::Error::new(io::ErrorKind::InvalidData, msg));
            }
        }

        ensure_db_ready(
            &self.db_path,
            &self.db,
            &self.needs_reopen,
            &self.closed,
            &self.disk,
            self.authoritative_identity,
        )?;

        let decoded: Result<PlayerProfile, Result<redb::Error, io::Error>> = (|| {
            let db_guard = self.db.read().map_err(|_| Err(lock_poisoned()))?;
            let db = db_guard
                .as_ref()
                .ok_or_else(|| Err(io::Error::other("world.redb closed")))?;
            read_player_profile_from_db_inner(db, content)
        })();

        match decoded {
            Ok(profile) => Ok(profile),
            Err(Ok(redb_err)) => {
                if is_redb_io_latch(&redb_err) {
                    self.needs_reopen.store(true, Ordering::Release);
                }
                Err(redb_err_to_io(redb_err))
            }
            Err(Err(io_err)) => Err(io_err),
        }
    }

    fn poison_if_pending_dirty(&self, kind: io::ErrorKind, msg: String) {
        if let Ok(mut state) = self.shared.lock()
            && !state.pending.is_empty()
        {
            poison_session(
                &mut state,
                (kind, msg),
                &self.flushed_seq_atomic,
                &self.poisoned_atomic,
            );
            self.cvar.notify_all();
        }
    }

    /// 开启一次轻量编辑事务屏障：在此守卫调用 [`EditTxGuard::commit`] 前，期间入队的地形脏块不会被后台自动刷盘提前拆出提交。
    #[must_use]
    pub fn begin_edit_tx(&self) -> EditTxGuard<'_> {
        let tid = thread::current().id();
        let tx_id = if let Ok(mut state) = self.shared.lock() {
            while state.active_edit_txs.iter().any(|tx| tx.thread != tid)
                && state.poisoned_error.is_none()
                && !state.writer_exited
            {
                match self.cvar.wait(state) {
                    Ok(next) => state = next,
                    Err(_) => {
                        return EditTxGuard {
                            storage: self,
                            tx_id: 0,
                            finished: true,
                            _not_send_sync: std::marker::PhantomData,
                        };
                    }
                }
            }
            if state.poisoned_error.is_some() || state.writer_exited {
                0
            } else {
                state.next_edit_tx_id += 1;
                let id = state.next_edit_tx_id;
                state.active_edit_txs.push(ActiveEditTx {
                    id,
                    thread: tid,
                    staged_meta: None,
                    staged_player: None,
                });
                id
            }
        } else {
            0
        };
        EditTxGuard {
            storage: self,
            tx_id,
            finished: tx_id == 0,
            _not_send_sync: std::marker::PhantomData,
        }
    }

    /// 零阻塞暂存最新玩家状态快照（可选 `WorldMeta` 位姿/模式与 `PlayerProfile` 背包/快捷栏），与待刷盘地形脏块在下一笔 `redb::WriteTransaction` 中同批原子提交。
    pub fn stage_player_state(
        &self,
        meta: Option<WorldMeta>,
        player: Option<&PlayerProfile>,
    ) -> io::Result<()> {
        let encoded_meta = match meta {
            Some(m) => match m.encode() {
                Ok(bytes) => Some((bytes, m)),
                Err(err) => {
                    self.poison_if_pending_dirty(err.kind(), err.to_string());
                    return Err(err);
                }
            },
            None => None,
        };
        let encoded_player = match player {
            Some(p) => match encode_player_record(p) {
                Ok(bytes) => Some(bytes),
                Err(err) => {
                    self.poison_if_pending_dirty(err.kind(), err.to_string());
                    return Err(err);
                }
            },
            None => None,
        };
        let mut state = self.shared.lock().map_err(|_| lock_poisoned())?;
        check_poisoned(&state)?;
        while !state.active_edit_txs.is_empty()
            && state.poisoned_error.is_none()
            && !state.writer_exited
        {
            state = self.cvar.wait(state).map_err(|_| lock_poisoned())?;
        }
        check_poisoned(&state)?;
        if state.writer_exited {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "storage writer thread has exited",
            ));
        }
        if let Some((encoded, meta_val)) = encoded_meta {
            state.next_staged_seq += 1;
            let seq = state.next_staged_seq;
            state.staged_meta = Some(StagedMeta {
                seq,
                meta: meta_val,
                encoded,
            });
        }
        if let Some(encoded) = encoded_player {
            state.next_staged_seq += 1;
            let seq = state.next_staged_seq;
            state.staged_player = Some(StagedPlayer { seq, encoded });
        }
        Ok(())
    }

    /// 零阻塞暂存最新玩家档案快照，与待刷盘地形脏块在下一笔 `redb::WriteTransaction` 中同批原子提交。
    pub fn stage_player_profile(&self, profile: &PlayerProfile) -> io::Result<()> {
        self.stage_player_state(None, Some(profile))
    }

    /// 单笔 `redb::WriteTransaction` 原子提交截至入队时刻（`cutoff_seq`）的待落盘地形脏块、`WorldMeta`（含玩家位姿/朝向/移动模式）与可选 `PlayerProfile`（游玩模式/背包/快捷栏），并同步更新旁侧 `world.meta`。
    ///
    /// - 任一环节（先前锁存/未决后台错误、旁侧临时文件准备、数据库事务写入或提交、故障块校验）失败时整笔回滚，
    ///   绝不出现地形与玩家状态分裂导致的物品复制或丢失；
    /// - 瞬时 I/O 或旁侧文件失败时保留配对玩家快照随待写脏块滞留，确保后续后台重试仍成对原子提交；
    /// - 不可恢复的混合批次/编码故障永久锁存，禁止后续快照在回滚地形上覆写新玩家状态。
    pub fn commit_snapshot(
        &self,
        meta: WorldMeta,
        player: Option<&PlayerProfile>,
    ) -> io::Result<()> {
        let _guard = self.meta_write_lock.lock().map_err(|_| lock_poisoned())?;
        let encoded_meta = match meta.encode() {
            Ok(bytes) => bytes,
            Err(err) => {
                self.poison_if_pending_dirty(err.kind(), err.to_string());
                return Err(err);
            }
        };
        let encoded_player = match player {
            Some(p) => match encode_player_record(p) {
                Ok(bytes) => Some(bytes),
                Err(err) => {
                    self.poison_if_pending_dirty(err.kind(), err.to_string());
                    return Err(err);
                }
            },
            None => None,
        };
        if self.closed.load(Ordering::Acquire) {
            return Err(io::Error::other("world.redb closed"));
        }

        let req_id = {
            let mut state = self.shared.lock().map_err(|_| lock_poisoned())?;
            check_poisoned(&state)?;
            while !state.active_edit_txs.is_empty()
                && state.poisoned_error.is_none()
                && !state.writer_exited
            {
                state = self.cvar.wait(state).map_err(|_| lock_poisoned())?;
            }
            check_poisoned(&state)?;
            if state.writer_exited {
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "storage writer thread has exited",
                ));
            }
            if matches!(state.last_error, Some(PendingError::Unreconciled(_))) {
                let err = state.last_error.take().expect("checked unreconciled error");
                let parts = err.into_parts();
                poison_session(
                    &mut state,
                    parts.clone(),
                    &self.flushed_seq_atomic,
                    &self.poisoned_atomic,
                );
                self.cvar.notify_all();
                return Err(io::Error::new(parts.0, parts.1));
            }

            let cutoff_seq = state.published_seq;
            state.next_staged_seq += 1;
            let meta_seq = state.next_staged_seq;
            state.staged_meta = Some(StagedMeta {
                seq: meta_seq,
                meta: meta.clone(),
                encoded: encoded_meta.clone(),
            });
            let (snap_encoded_player, player_seq) = if let Some(encoded_p) = encoded_player {
                state.next_staged_seq += 1;
                let pseq = state.next_staged_seq;
                state.staged_player = Some(StagedPlayer {
                    seq: pseq,
                    encoded: encoded_p.clone(),
                });
                (Some(encoded_p), Some(pseq))
            } else if let Some(sp) = state.staged_player.as_ref() {
                (Some(sp.encoded.clone()), Some(sp.seq))
            } else {
                (None, None)
            };

            state.next_snapshot_id += 1;
            let id = state.next_snapshot_id;
            state.snapshot_req = Some(SnapshotRequest {
                id,
                cutoff_seq,
                meta,
                encoded_meta,
                meta_seq,
                encoded_player: snap_encoded_player,
                player_seq,
            });
            state.snapshot_result = None;
            #[cfg(test)]
            if state.test_unpause_on_snapshot {
                state.test_unpause_on_snapshot = false;
                state.test_pause_writer = false;
                state.test_writer_parked = false;
            }
            self.cvar.notify_all();
            id
        };

        let commit_res = {
            let mut state = self.shared.lock().map_err(|_| lock_poisoned())?;
            while state
                .snapshot_result
                .as_ref()
                .is_none_or(|(id, _)| *id != req_id)
                && !state.writer_exited
            {
                state = self.cvar.wait(state).map_err(|_| lock_poisoned())?;
            }
            match state.snapshot_result.take() {
                Some((id, res)) if id == req_id => res,
                _ => Err((
                    io::ErrorKind::BrokenPipe,
                    "storage writer thread exited before completing snapshot commit".to_owned(),
                )),
            }
        };

        if let Err((kind, msg)) = commit_res {
            return Err(io::Error::new(kind, msg));
        }
        Ok(())
    }

    /// 先准备临时旁文件再单笔提交 `world.redb` 权威元数据表（与待落盘脏块同事务），成功后再原子替换旁侧 `world.meta`。
    pub fn save_meta(&self, meta: WorldMeta) -> io::Result<()> {
        self.commit_snapshot(meta, None)
    }

    /// 零阻塞标记 L0 脏区块（主线程仅做内存插入与唤醒后台单写者；若为已知不可读故障块则拒绝覆写）。
    pub fn mark_dirty(&self, coord: ChunkCoord, chunk: Arc<ChunkData>) {
        self.mark_dirty_batch(&[(coord, chunk)]);
    }

    /// 单次加锁将同一编辑事务涉及的脏区块以 FIFO 原子批次入队，保证单批全成或全拒，且后继覆盖前批时保留早先已验证批次。
    pub fn mark_dirty_batch(&self, chunks: &[(ChunkCoord, Arc<ChunkData>)]) {
        let _ = self.try_mark_dirty_batch(chunks);
    }

    /// 原子校验毒锁与故障块后将脏块批次入队；若会话已毒锁或命中并发故障块则返回对应结构化错误且保持零入队。
    pub(crate) fn try_mark_dirty_batch(
        &self,
        chunks: &[(ChunkCoord, Arc<ChunkData>)],
    ) -> Result<(), DirtyBatchEnqueueError> {
        if chunks.is_empty() {
            return match self.poison_reason() {
                Some(reason) => Err(DirtyBatchEnqueueError::Poisoned(reason)),
                None => Ok(()),
            };
        }
        #[cfg(test)]
        if let Some(hook) = self
            .test_before_enqueue_hook
            .lock()
            .ok()
            .and_then(|mut g| g.take())
        {
            hook(self);
        }
        let tid = thread::current().id();
        let mut state = self.shared.lock().map_err(|_| {
            DirtyBatchEnqueueError::Poisoned("storage state lock poisoned".to_owned())
        })?;
        if let Some((kind, msg)) = state.poisoned_error.as_ref() {
            return Err(DirtyBatchEnqueueError::Poisoned(format_poison_reason(
                *kind, msg,
            )));
        }
        // 全程按统一锁序 `shared -> disk` 持读锁直至入队完成，消除检查坏块与 push_back 之间的插队窗口。
        let disk = self.disk.read().map_err(|_| {
            DirtyBatchEnqueueError::Poisoned("storage disk lock poisoned".to_owned())
        })?;
        let faulted_hit = chunks
            .iter()
            .find_map(|(coord, _)| disk.faulted_chunks.get(coord).map(|r| (*coord, r.clone())));
        if let Some((coord, reason)) = faulted_hit {
            drop(disk);
            let has_paired = state.active_edit_txs.iter().any(|tx| tx.thread == tid)
                || state.staged_meta.is_some()
                || state.staged_player.is_some();
            if has_paired {
                poison_session(
                    &mut state,
                    (io::ErrorKind::InvalidData, reason.clone()),
                    &self.flushed_seq_atomic,
                    &self.poisoned_atomic,
                );
                self.cvar.notify_all();
                return Err(DirtyBatchEnqueueError::Poisoned(reason));
            }
            record_error(
                &mut state.last_error,
                PendingError::Unreconciled((io::ErrorKind::InvalidData, reason.clone())),
            );
            return Err(DirtyBatchEnqueueError::ChunkFaulted { coord, reason });
        }
        let owner_tx = state
            .active_edit_txs
            .iter()
            .rev()
            .find(|tx| tx.thread == tid)
            .map(|tx| tx.id);
        state.next_seq += 1;
        let seq = state.next_seq;
        state.pending.push_back(PendingBatch {
            seq,
            owner_tx,
            chunks: chunks.iter().map(|(c, ch)| (*c, Arc::clone(ch))).collect(),
        });
        recompute_published_seq(&mut state);
        drop(disk);
        if owner_tx.is_none() && has_publishable_pending(&state) {
            let queued_chunks = publishable_chunk_count(&state);
            let urgent = queued_chunks >= BATCH_FLUSH_CHUNKS || state.shutdown;
            drop(state);
            if urgent {
                self.cvar.notify_all();
            } else {
                self.cvar.notify_one();
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn set_test_before_enqueue_hook(
        &self,
        hook: impl FnOnce(&WorldStorage) + Send + 'static,
    ) {
        if let Ok(mut guard) = self.test_before_enqueue_hook.lock() {
            *guard = Some(Box::new(hook));
        }
    }

    #[cfg(test)]
    pub(crate) fn mark_chunk_faulted_for_test(&self, coord: ChunkCoord, reason: &str) {
        if let Ok(mut disk) = self.disk.write() {
            disk.faulted_chunks.insert(coord, reason.to_owned());
            self.faulted_seq_atomic.fetch_add(1, Ordering::Release);
        }
    }

    /// 写后立读一致性加载：故障块返回错误；先逆序查内存未刷盘 FIFO `pending`，再查 `world.redb`；未命中返回 `Ok(None)`。
    pub fn load_chunk(&self, coord: ChunkCoord) -> io::Result<Option<Arc<ChunkData>>> {
        if let Some(reason) = self
            .disk
            .read()
            .map_err(|_| lock_poisoned())?
            .faulted_chunks
            .get(&coord)
            .cloned()
        {
            return Err(io::Error::new(io::ErrorKind::InvalidData, reason));
        }

        {
            let state = self.shared.lock().map_err(|_| lock_poisoned())?;
            if let Some(chunk) = state.pending.iter().rev().find_map(|batch| {
                batch
                    .chunks
                    .iter()
                    .rev()
                    .find_map(|(c, ch)| (*c == coord).then(|| Arc::clone(ch)))
            }) {
                return Ok(Some(chunk));
            }
        }

        {
            let disk = self.disk.read().map_err(|_| lock_poisoned())?;
            if !disk.known_coords.contains(&coord) {
                return Ok(None);
            }
        }

        if let Err(err) = ensure_db_ready(
            &self.db_path,
            &self.db,
            &self.needs_reopen,
            &self.closed,
            &self.disk,
            self.authoritative_identity,
        ) {
            if let Ok(mut disk) = self.disk.write() {
                disk.faulted_chunks.insert(coord, err.to_string());
                self.faulted_seq_atomic.fetch_add(1, Ordering::Release);
            }
            return Err(err);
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
            Ok(chunk) => {
                if let Ok(mut disk) = self.disk.write() {
                    disk.verified_coords.insert(coord);
                }
                Ok(Some(Arc::new(chunk)))
            }
            Err(Ok(redb_err)) => {
                if is_redb_io_latch(&redb_err) {
                    self.needs_reopen.store(true, Ordering::Release);
                }
                let io_err = redb_err_to_io(redb_err);
                if let Ok(mut disk) = self.disk.write() {
                    disk.faulted_chunks.insert(coord, io_err.to_string());
                    self.faulted_seq_atomic.fetch_add(1, Ordering::Release);
                }
                Err(io_err)
            }
            Err(Err(io_err)) => {
                if let Ok(mut disk) = self.disk.write() {
                    disk.faulted_chunks.insert(coord, io_err.to_string());
                    self.faulted_seq_atomic.fetch_add(1, Ordering::Release);
                }
                Err(io_err)
            }
        }
    }

    #[must_use]
    pub(crate) fn faulted_seq(&self) -> u64 {
        self.faulted_seq_atomic.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn is_chunk_faulted(&self, coord: ChunkCoord) -> bool {
        if self.faulted_seq_atomic.load(Ordering::Acquire) == 0 {
            return false;
        }
        self.disk
            .read()
            .is_ok_and(|d| d.faulted_chunks.contains_key(&coord))
    }

    /// 一次性返回以 `center` 为中心的 `3×3×3` 邻域内处于故障态的槽位位图（无故障块时 O(1) 返回 0）。
    #[must_use]
    pub(crate) fn faulted_neighborhood_mask(&self, center: ChunkCoord) -> u32 {
        if self.faulted_seq_atomic.load(Ordering::Acquire) == 0 {
            return 0;
        }
        let Ok(disk) = self.disk.read() else {
            return 0;
        };
        if disk.faulted_chunks.is_empty() {
            return 0;
        }
        let mut mask = 0_u32;
        for slot in 0..27_u32 {
            let dx = (slot % 3) as i64 - 1;
            let dy = ((slot / 3) % 3) as i64 - 1;
            let dz = (slot / 9) as i64 - 1;
            if let Some(nb) = center.offset(dx, dy, dz)
                && disk.faulted_chunks.contains_key(&nb)
            {
                mask |= 1_u32 << slot;
            }
        }
        mask
    }

    #[must_use]
    pub fn faulted_chunks(&self) -> Vec<(ChunkCoord, String)> {
        let mut out: Vec<(ChunkCoord, String)> = self
            .disk
            .read()
            .map(|d| {
                d.faulted_chunks
                    .iter()
                    .map(|(&c, r)| (c, r.clone()))
                    .collect()
            })
            .unwrap_or_default();
        out.sort_unstable_by_key(|(c, _)| (c.z, c.y, c.x));
        out
    }

    /// 查询当前持久化会话是否已进入不可恢复毒锁（只读冻结态）。
    #[must_use]
    pub fn is_poisoned(&self) -> bool {
        self.poisoned_atomic.load(Ordering::Acquire)
    }

    /// 返回当前会话毒锁原因；正常读写态返回 `None`。
    #[must_use]
    pub fn poison_reason(&self) -> Option<String> {
        if !self.is_poisoned() {
            return None;
        }
        match self.shared.lock() {
            Ok(state) => Some(state.poisoned_error.as_ref().map_or_else(
                || "storage session poisoned".to_owned(),
                |(kind, msg)| format_poison_reason(*kind, msg),
            )),
            Err(_) => Some("storage state lock poisoned".to_owned()),
        }
    }

    #[must_use]
    pub fn is_chunk_persisted_clean(&self, coord: ChunkCoord) -> bool {
        if self.is_poisoned() {
            return false;
        }
        let dirty_in_memory = match self.shared.lock() {
            Ok(s) => {
                if s.poisoned_error.is_some() || s.unreconciled_coords.contains(&coord) {
                    return false;
                }
                s.pending
                    .iter()
                    .any(|b| b.chunks.iter().any(|(c, _)| *c == coord))
            }
            Err(_) => return false,
        };
        if dirty_in_memory {
            return false;
        }
        let clean_on_disk = self.disk.read().is_ok_and(|d| {
            d.known_coords.contains(&coord) && !d.faulted_chunks.contains_key(&coord)
        });
        clean_on_disk && !self.is_poisoned()
    }

    #[must_use]
    pub fn flushed_seq(&self) -> u64 {
        self.flushed_seq_atomic.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn saved_chunk_count(&self) -> usize {
        self.disk.read().map(|d| d.known_coords.len()).unwrap_or(0)
    }

    #[must_use]
    pub fn pending_dirty_count(&self) -> usize {
        self.shared
            .lock()
            .map(|s| {
                let mut distinct = HashSet::new();
                for b in &s.pending {
                    for (c, _) in &b.chunks {
                        distinct.insert(*c);
                    }
                }
                distinct.len()
            })
            .unwrap_or(0)
    }

    /// 返回当前已持久化或待落盘的全部脏 L0 区块坐标集合（零负载读取）。
    #[must_use]
    pub fn dirty_coords(&self) -> Vec<ChunkCoord> {
        let mut coords: Vec<ChunkCoord> = self
            .disk
            .read()
            .map(|d| d.known_coords.iter().copied().collect())
            .unwrap_or_default();
        if let Ok(state) = self.shared.lock()
            && !state.pending.is_empty()
        {
            for b in &state.pending {
                coords.extend(b.chunks.iter().map(|(c, _)| *c));
            }
            coords.sort_unstable();
            coords.dedup();
        }
        coords
    }

    /// 无副作用只读窥探一批历史脏块中当前已为有效均匀单态或固体单态的记录（不改写 `faulted_chunks` / `verified_coords`）。
    ///
    /// 固体混合块、损坏块或不可读块均不写入结果映射，确保调用方保守保留活跃脏索引且不改变既有延迟故障传播语义。
    pub(crate) fn peek_uniform_chunks(
        &self,
        coords: &[ChunkCoord],
    ) -> HashMap<ChunkCoord, PeekedUniformSummary> {
        let mut out = HashMap::new();
        if coords.is_empty() {
            return out;
        }
        let mut disk_lookup = Vec::new();
        {
            let pending_state = self.shared.lock().ok();
            let faulted_guard = self.disk.read().ok();
            for &coord in coords {
                if faulted_guard
                    .as_ref()
                    .is_some_and(|d| d.faulted_chunks.contains_key(&coord))
                {
                    continue;
                }
                if let Some(chunk) = pending_state.as_ref().and_then(|state| {
                    state.pending.iter().rev().find_map(|batch| {
                        batch
                            .chunks
                            .iter()
                            .rev()
                            .find_map(|(c, ch)| (*c == coord).then(|| Arc::clone(ch)))
                    })
                }) {
                    if let Some(solid) = chunk.solid_uniform_value() {
                        out.insert(
                            coord,
                            PeekedUniformSummary {
                                full: chunk.uniform_value(),
                                solid,
                            },
                        );
                    }
                    continue;
                }
                if faulted_guard
                    .as_ref()
                    .is_some_and(|d| d.known_coords.contains(&coord))
                {
                    disk_lookup.push(coord);
                }
            }
        }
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
        let pending_dirty = self.pending_dirty_count();
        let disk = self
            .disk
            .read()
            .map(|d| (d.known_coords.len(), d.db_bytes, d.faulted_chunks.len()));
        let (saved_chunks, log_bytes, faulted_chunks) = disk.unwrap_or((0, 0, 0));
        StorageStats {
            saved_chunks,
            pending_dirty,
            log_bytes,
            total_records: saved_chunks,
            faulted_chunks,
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

    /// 立即唤醒后台写者并将所有当前待写脏块提交到 `world.redb`（保持后台线程运行）。
    pub fn flush(&self) -> io::Result<()> {
        let mut state = self.shared.lock().map_err(|_| lock_poisoned())?;
        check_poisoned(&state)?;
        if let Some(err) = state.last_error.take() {
            return Err(err.into_io());
        }
        let target_seq = state.next_seq;
        if state.flushed_seq >= target_seq {
            return Ok(());
        }
        if state.writer_exited {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "storage writer thread has exited",
            ));
        }
        state.flush_requested_seq = state.flush_requested_seq.max(target_seq);
        self.cvar.notify_all();
        while state.flushed_seq < target_seq && !state.writer_exited {
            check_poisoned(&state)?;
            if let Some(err) = state.last_error.take() {
                return Err(err.into_io());
            }
            state = self.cvar.wait(state).map_err(|_| lock_poisoned())?;
        }
        check_poisoned(&state)?;
        if let Some(err) = state.last_error.take() {
            return Err(err.into_io());
        }
        if state.flushed_seq < target_seq && state.writer_exited {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "storage writer thread has exited",
            ));
        }
        Ok(())
    }

    /// 排空待写脏块并对 `world.redb` 执行一次 CoW 空闲页压缩回收。
    pub fn compact(&self) -> io::Result<()> {
        let mut state = self.shared.lock().map_err(|_| lock_poisoned())?;
        check_poisoned(&state)?;
        if let Some(err) = state.last_error.take() {
            return Err(err.into_io());
        }
        if state.writer_exited {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "storage writer thread has exited",
            ));
        }
        let target_seq = state.next_seq;
        let target_gen = state.compact_gen + 1;
        state.flush_requested_seq = state.flush_requested_seq.max(target_seq);
        state.compact_target_seq = state.compact_target_seq.max(target_seq);
        state.compact_requested = true;
        self.cvar.notify_all();
        while state.compact_gen < target_gen && !state.writer_exited {
            check_poisoned(&state)?;
            if let Some(err) = state.last_error.take() {
                return Err(err.into_io());
            }
            state = self.cvar.wait(state).map_err(|_| lock_poisoned())?;
        }
        check_poisoned(&state)?;
        if let Some(err) = state.last_error.take() {
            return Err(err.into_io());
        }
        Ok(())
    }

    fn join_writer(&self) -> io::Result<()> {
        let handle = self.join_handle.lock().map_err(|_| lock_poisoned())?.take();
        if let Some(handle) = handle
            && handle.join().is_err()
        {
            return Err(io::Error::other("storage writer thread panicked"));
        }

        let mut state = self.shared.lock().map_err(|_| lock_poisoned())?;
        while !state.writer_exited {
            state = self.cvar.wait(state).map_err(|_| lock_poisoned())?;
        }
        check_poisoned(&state)?;
        if let Some(err) = state.last_error.take() {
            return Err(err.into_io());
        }
        Ok(())
    }

    /// 优雅关闭：唤醒后台线程排空全部脏块（大库按需 compact）并安全关闭 `world.redb` 后 `join` 退出（幂等）。
    pub fn flush_and_shutdown(&self) -> io::Result<()> {
        {
            let mut state = self.shared.lock().map_err(|_| lock_poisoned())?;
            state.shutdown = true;
            let target_seq = state.next_seq;
            state.flush_requested_seq = state.flush_requested_seq.max(target_seq);
            self.cvar.notify_all();
        }
        self.join_writer()
    }

    /// 立即丢弃未刷盘脏块队列与暂存玩家状态并退出后台写者线程（不刷盘、不紧凑重整），供显式“放弃并返回标题”使用。
    pub fn shutdown_without_flush(&self) {
        if let Ok(mut state) = self.shared.lock() {
            state.discard_pending = true;
            state.pending.clear();
            state.staged_meta = None;
            state.staged_player = None;
            if let Some(snap) = state.snapshot_req.take() {
                state.snapshot_result = Some((
                    snap.id,
                    Err((
                        io::ErrorKind::BrokenPipe,
                        "storage writer thread discarded pending writes".to_owned(),
                    )),
                ));
            }
            state.compact_requested = false;
            state.shutdown = true;
            self.cvar.notify_all();
        }
        let _ = self.join_writer();
    }
}

impl Drop for WorldStorage {
    fn drop(&mut self) {
        let _ = self.flush_and_shutdown();
    }
}

#[inline]
fn format_poison_reason(kind: io::ErrorKind, msg: &str) -> String {
    if msg.is_empty() {
        format!("{kind:?}")
    } else {
        msg.to_owned()
    }
}
