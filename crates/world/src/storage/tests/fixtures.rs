use std::{
    fs::{self, OpenOptions},
    io,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use redb::{Database, ReadableDatabase, ReadableTable, StorageBackend};
use voxel::{BlockId, ChunkCoord, ChunkData, ChunkIndex};

use super::super::{
    CHUNK_DIFFS_TABLE, META_FILE, REDB_FILE, SharedState, WorldMeta, WorldStorage,
    codec::{decode_chunk_record, decode_player_record_toml, encode_chunk_key},
    redb_io::{PLAYER_STATE_KEY, PLAYER_STATE_TABLE, read_existing_meta},
};
use crate::{ContentRegistry, PlayerProfile};

pub(super) fn brick_id() -> BlockId {
    ContentRegistry::builtin_core()
        .block_id_by_name("core:brick")
        .expect("core:brick")
}

pub(super) struct TempWorldDir {
    pub(super) path: PathBuf,
}

impl TempWorldDir {
    pub(super) fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("verdantor_storage_wb_{label}_{pid}_{id}"));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempWorldDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[derive(Debug)]
pub(super) struct ToggleableBackend<B> {
    inner: B,
    fail_writes: Arc<AtomicBool>,
}

impl<B: StorageBackend> StorageBackend for ToggleableBackend<B> {
    fn len(&self) -> Result<u64, redb::BackendError> {
        self.inner.len()
    }

    fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), redb::BackendError> {
        self.inner.read(offset, out)
    }

    fn set_len(&self, len: u64) -> Result<(), redb::BackendError> {
        if self.fail_writes.load(Ordering::Acquire) {
            return Err(redb::BackendError::Io(io::Error::other(
                "injected set_len fault",
            )));
        }
        self.inner.set_len(len)
    }

    fn sync_data(&self) -> Result<(), redb::BackendError> {
        if self.fail_writes.load(Ordering::Acquire) {
            return Err(redb::BackendError::Io(io::Error::other(
                "injected sync fault",
            )));
        }
        self.inner.sync_data()
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<(), redb::BackendError> {
        if self.fail_writes.load(Ordering::Acquire) {
            return Err(redb::BackendError::Io(io::Error::other(
                "injected write fault",
            )));
        }
        self.inner.write(offset, data)
    }
}

pub(super) fn open_redb_file(dir: &Path) -> fs::File {
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(dir.join(REDB_FILE))
        .expect("open redb file")
}

pub(super) fn create_toggleable_file_storage(
    dir: &Path,
    meta: WorldMeta,
) -> (WorldStorage, Arc<AtomicBool>) {
    let fail_writes = Arc::new(AtomicBool::new(false));
    let backend = ToggleableBackend {
        inner: redb::backends::FileBackend::new(open_redb_file(dir)),
        fail_writes: Arc::clone(&fail_writes),
    };
    let storage = WorldStorage::create_with_backend(dir, meta, backend).unwrap();
    (storage, fail_writes)
}

pub(super) fn create_toggleable_memory_storage(
    dir: &Path,
    meta: WorldMeta,
) -> (WorldStorage, Arc<AtomicBool>) {
    let fail_writes = Arc::new(AtomicBool::new(false));
    let backend = ToggleableBackend {
        inner: redb::backends::InMemoryBackend::new(),
        fail_writes: Arc::clone(&fail_writes),
    };
    let storage = WorldStorage::create_with_backend(dir, meta, backend).unwrap();
    (storage, fail_writes)
}

pub(super) fn edit_single_block(
    base: &ChunkData,
    idx: ChunkIndex,
    block: BlockId,
) -> Arc<ChunkData> {
    let mut e = base.edit();
    e.set_block(idx, block);
    Arc::new(e.finish())
}

pub(super) fn commit_paused_baseline(
    storage: &WorldStorage,
    chunks: &[(ChunkCoord, Arc<ChunkData>)],
    meta: WorldMeta,
    profile: &PlayerProfile,
    pause_after: bool,
) {
    storage.set_test_pause_writer(true);
    storage.mark_dirty_batch(chunks);
    storage.arm_test_unpause_on_snapshot(pause_after);
    storage
        .commit_snapshot(meta, Some(profile))
        .expect("commit baseline snapshot");
    if pause_after {
        storage.wait_for_writer_paused();
    }
}

pub(super) fn assert_reopened_block_meta_profile(
    dir: &Path,
    coord: ChunkCoord,
    idx: ChunkIndex,
    expected_block: BlockId,
    expected_meta: &WorldMeta,
    expected_profile: &PlayerProfile,
    reg: &ContentRegistry,
) {
    let reopened = WorldStorage::open_existing(dir).expect("reopen storage");
    assert_eq!(reopened.meta(), *expected_meta);
    assert_eq!(
        reopened.load_player_profile(reg).unwrap(),
        *expected_profile
    );
    assert_eq!(
        reopened.load_chunk(coord).unwrap().unwrap().get(idx).block,
        expected_block
    );
    reopened.flush_and_shutdown().unwrap();
}

pub(super) fn read_db_snapshot_from(
    db: &Database,
    coord: ChunkCoord,
    content: &ContentRegistry,
) -> (Option<ChunkData>, WorldMeta, PlayerProfile) {
    let read_txn = db.begin_read().unwrap();
    let chunks_table = read_txn.open_table(CHUNK_DIFFS_TABLE).unwrap();
    let key = encode_chunk_key(coord);
    let chunk = chunks_table
        .get(&key)
        .unwrap()
        .map(|v| decode_chunk_record(coord, v.value()).unwrap());
    let (meta, _) = read_existing_meta(&read_txn).unwrap();
    let player_table = read_txn.open_table(PLAYER_STATE_TABLE).unwrap();
    let player_raw = player_table.get(PLAYER_STATE_KEY).unwrap().unwrap();
    let text = decode_player_record_toml(player_raw.value()).unwrap();
    let profile = PlayerProfile::from_toml_str(text, content).unwrap();
    (chunk, meta, profile)
}

pub(super) fn read_committed_db_snapshot(
    storage: &WorldStorage,
    coord: ChunkCoord,
    content: &ContentRegistry,
) -> (Option<ChunkData>, WorldMeta, PlayerProfile) {
    let db_guard = storage.db.read().unwrap();
    let db = db_guard.as_ref().expect("db open");
    read_db_snapshot_from(db, coord, content)
}

pub(super) fn read_disk_db_snapshot(
    db_path: &Path,
    coord: ChunkCoord,
    content: &ContentRegistry,
) -> (Option<ChunkData>, WorldMeta, PlayerProfile) {
    let snap_dir = TempWorldDir::new("disk_db_snapshot_copy");
    let copy_path = snap_dir.path.join(REDB_FILE);
    fs::copy(db_path, &copy_path).unwrap();
    let db = Database::open(&copy_path).unwrap();
    read_db_snapshot_from(&db, coord, content)
}

pub(super) fn run_with_timeout<T: Send + 'static>(
    timeout: Duration,
    label: &str,
    f: impl FnOnce() -> T + Send + 'static,
) -> T {
    let (tx, rx) = std::sync::mpsc::channel();
    thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(timeout)
        .unwrap_or_else(|_| panic!("{label} timed out after {timeout:?} (deadlock!)"))
}

pub(super) fn assert_meta_sidecar_unchanged(dir: &Path, expected: &[u8]) {
    assert_eq!(fs::read(dir.join(META_FILE)).unwrap(), expected);
}

impl WorldStorage {
    fn wait_shared_until(&self, label: &str, pred: impl Fn(&SharedState) -> bool) {
        let mut state = self.shared.lock().unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        while !pred(&state) && !state.writer_exited {
            let rem = deadline
                .checked_duration_since(Instant::now())
                .unwrap_or_else(|| panic!("timed out waiting for {label}"));
            let (next, _) = self.cvar.wait_timeout(state, rem).unwrap();
            state = next;
        }
        assert!(pred(&state), "writer exited before {label}");
    }

    pub(super) fn set_test_pause_writer(&self, paused: bool) {
        let mut state = self.shared.lock().unwrap();
        state.test_pause_writer = paused;
        if !paused {
            state.test_pause_after_next_flush = false;
            state.test_writer_parked = false;
        }
        self.cvar.notify_all();
    }

    pub(super) fn arm_test_unpause_on_snapshot(&self, pause_after_flush: bool) {
        let mut state = self.shared.lock().unwrap();
        state.test_unpause_on_snapshot = true;
        state.test_pause_after_next_flush = pause_after_flush;
    }

    pub(super) fn release_one_test_flush(&self) {
        let mut state = self.shared.lock().unwrap();
        state.test_pause_after_next_flush = true;
        state.test_pause_writer = false;
        state.test_writer_parked = false;
        self.cvar.notify_all();
    }

    pub(super) fn arm_test_pause_before_commit(&self) {
        let mut state = self.shared.lock().unwrap();
        state.test_pause_before_commit = true;
        state.test_in_commit_pause = false;
    }

    pub(super) fn wait_for_commit_pause(&self) {
        self.wait_shared_until("writer pre-commit pause", |s| s.test_in_commit_pause);
    }

    pub(super) fn release_commit_pause(&self) {
        let mut state = self.shared.lock().unwrap();
        state.test_pause_before_commit = false;
        self.cvar.notify_all();
    }

    pub(super) fn active_edit_tx_count(&self) -> usize {
        self.shared.lock().unwrap().active_edit_txs.len()
    }

    pub(super) fn test_compact_gen(&self) -> u64 {
        self.shared.lock().unwrap().compact_gen
    }

    pub(super) fn test_compact_requested(&self) -> bool {
        self.shared.lock().unwrap().compact_requested
    }

    pub(super) fn poke_writer_and_wait_eval(&self) {
        let target = {
            let mut state = self.shared.lock().unwrap();
            assert!(
                !state.test_pause_writer,
                "poke_writer_and_wait_eval requires unpaused writer"
            );
            let target = state.test_writer_eval_count + 1;
            state.test_eval_requested = true;
            self.cvar.notify_all();
            target
        };
        self.wait_shared_until("writer eval pass", |s| s.test_writer_eval_count >= target);
    }

    pub(super) fn wait_for_writer_paused(&self) {
        self.wait_shared_until("writer to re-pause", |s| {
            s.test_pause_writer && s.test_writer_parked
        });
    }

    pub(super) fn wait_for_snapshot_queued(&self) {
        self.wait_shared_until("snapshot_req enqueue", |s| s.snapshot_req.is_some());
    }

    pub(super) fn wait_for_compact_requested(&self) {
        self.wait_shared_until("compact_requested", |s| s.compact_requested);
    }

    pub(super) fn wait_for_pending_zero(&self) {
        self.wait_shared_until("pending queue to drain", |s| s.pending.is_empty());
    }

    pub(super) fn wait_for_flushed_seq(&self, target: u64) {
        self.wait_shared_until("flushed_seq", |s| s.flushed_seq >= target);
    }

    pub(super) fn current_next_seq(&self) -> u64 {
        self.shared.lock().unwrap().next_seq
    }
}
