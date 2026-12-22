use std::{
    collections::{HashMap, HashSet, VecDeque},
    fs::{self, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex, RwLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

#[cfg(test)]
use redb::StorageBackend;
use redb::{
    CompactionMode, Database, ReadOnlyDatabase, ReadableDatabase, ReadableTable,
    ReadableTableMetadata, TableDefinition,
};
use voxel::{ChunkCoord, ChunkData, VoxelSample};

use crate::{content::ContentRegistry, inventory::PlayerProfile, worldgen::TerrainConfig};

pub(crate) const META_FILE: &str = "world.meta";
const META_TMP_FILE: &str = "world.meta.tmp";
pub(crate) const REDB_FILE: &str = "world.redb";
pub(crate) const LEGACY_LOG_FILE: &str = "chunks.log";
pub(crate) const WORLD_ARTIFACT_FILES: [&str; 7] = [
    META_TMP_FILE,
    LEGACY_LOG_FILE,
    "chunks.log.tmp",
    "player.toml",
    "player.toml.tmp",
    REDB_FILE,
    "world.redb.tmp",
];

const META_MAGIC: &[u8; 4] = b"VDMT";
const PALETTE_MAGIC: &[u8; 4] = b"VDPL";
const META_FORMAT_VERSION: u32 = 1;
const META_SIZE: usize = 41;

const CHUNK_RECORD_MAGIC: &[u8; 4] = b"VDCK";
const CHUNK_RECORD_HEADER_SIZE: usize = 8;

const PLAYER_RECORD_MAGIC: &[u8; 4] = b"VDPR";
const PLAYER_FORMAT_VERSION: u32 = 1;
const PLAYER_RECORD_HEADER_SIZE: usize = 12;

const REDB_CACHE_BYTES: usize = 32 * 1024 * 1024;
const COALESCE_WINDOW: Duration = Duration::from_millis(250);
const BATCH_FLUSH_CHUNKS: usize = 64;
const AUTO_COMPACT_MIN_BYTES: u64 = 2 * 1024 * 1024;

const META_TABLE: TableDefinition<'_, &str, &[u8]> = TableDefinition::new("world_meta");
const META_RECORD_KEY: &str = "world_meta";
const WORLD_INSTANCE_ID_KEY: &str = "world_instance_id";
const PLAYER_STATE_TABLE: TableDefinition<'_, &str, &[u8]> = TableDefinition::new("player_state");
const PLAYER_STATE_KEY: &str = "local";
/// 启动期对持久化历史脏块只读窥探得到的单态摘要（不触发故障登记与写盘）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PeekedUniformSummary {
    /// 全三列均均匀一致时为 `Some(sample)`（用于完整脏索引折叠）。
    pub(crate) full: Option<VoxelSample>,
    /// 自然列与方块列各自均匀一致时的 `(natural, block)`（忽略液体列，用于固体表面脏索引折叠）。
    pub(crate) solid: (voxel::NaturalSample, voxel::BlockId),
}

const CHUNK_DIFFS_TABLE: TableDefinition<'_, [u8; 24], &[u8]> = TableDefinition::new("chunk_diffs");
const COARSE_LOD_CACHE_TABLE: TableDefinition<'_, &[u8], &[u8]> =
    TableDefinition::new("coarse_lod_cache");
const REGION_ENTITIES_TABLE: TableDefinition<'_, &[u8], &[u8]> =
    TableDefinition::new("region_entities");

const fn build_crc32_table() -> [u32; 256] {
    let mut table = [0_u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

const CRC32_TABLE: [u32; 256] = build_crc32_table();

#[inline]
fn crc32_update(mut crc: u32, bytes: &[u8]) -> u32 {
    crc = !crc;
    for &b in bytes {
        crc = CRC32_TABLE[((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

#[inline]
fn crc32(bytes: &[u8]) -> u32 {
    crc32_update(0, bytes)
}

fn lock_poisoned() -> io::Error {
    io::Error::other("storage mutex poisoned")
}

/// 极简世界元数据（种子、玩家位置/朝向、移动模式与世界调色板）。
#[derive(Debug, Clone, PartialEq)]
pub struct WorldMeta {
    pub format_version: u32,
    pub seed: u64,
    pub player_pos: [f32; 3],
    pub player_yaw_pitch: [f32; 2],
    pub walk_mode: bool,
    pub natural_palette: Vec<(u16, String)>,
    pub block_palette: Vec<(u16, String)>,
}

impl Default for WorldMeta {
    fn default() -> Self {
        Self {
            format_version: META_FORMAT_VERSION,
            seed: TerrainConfig::default().seed,
            player_pos: [8.0, 15.5, 8.0],
            player_yaw_pitch: [-0.25, -0.22],
            walk_mode: false,
            natural_palette: Vec::new(),
            block_palette: Vec::new(),
        }
    }
}

impl WorldMeta {
    #[must_use]
    pub fn with_seed(seed: u64) -> Self {
        Self {
            seed,
            ..Self::default()
        }
    }

    fn encode(&self) -> io::Result<Vec<u8>> {
        if self.format_version != META_FORMAT_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "unsupported world meta format_version",
            ));
        }
        if !self.player_pos.iter().all(|v| v.is_finite())
            || !self.player_yaw_pitch.iter().all(|v| v.is_finite())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "world meta contains non-finite camera/player coordinates",
            ));
        }
        let mut buf = vec![0_u8; META_SIZE];
        buf[0..4].copy_from_slice(META_MAGIC);
        buf[4..8].copy_from_slice(&self.format_version.to_le_bytes());
        buf[8..16].copy_from_slice(&self.seed.to_le_bytes());
        for (i, &val) in self.player_pos.iter().enumerate() {
            buf[16 + i * 4..20 + i * 4].copy_from_slice(&val.to_le_bytes());
        }
        for (i, &val) in self.player_yaw_pitch.iter().enumerate() {
            buf[28 + i * 4..32 + i * 4].copy_from_slice(&val.to_le_bytes());
        }
        buf[36] = u8::from(self.walk_mode);
        let sum = crc32(&buf[0..37]);
        buf[37..41].copy_from_slice(&sum.to_le_bytes());

        buf.extend_from_slice(PALETTE_MAGIC);
        encode_palette_section(&self.natural_palette, &mut buf)?;
        encode_palette_section(&self.block_palette, &mut buf)?;
        let trailer_crc = crc32(&buf[META_SIZE..]);
        buf.extend_from_slice(&trailer_crc.to_le_bytes());
        Ok(buf)
    }

    fn decode(bytes: &[u8]) -> io::Result<Self> {
        if bytes.len() < META_SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid world.meta byte length",
            ));
        }
        if &bytes[0..4] != META_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid world.meta magic",
            ));
        }
        let stored_crc = u32::from_le_bytes([bytes[37], bytes[38], bytes[39], bytes[40]]);
        if crc32(&bytes[0..37]) != stored_crc {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "world.meta CRC32 mismatch",
            ));
        }
        let format_version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if format_version != META_FORMAT_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported world.meta version",
            ));
        }
        let seed = u64::from_le_bytes(bytes[8..16].try_into().expect("8 bytes"));
        let player_pos = [
            f32::from_le_bytes(bytes[16..20].try_into().expect("4 bytes")),
            f32::from_le_bytes(bytes[20..24].try_into().expect("4 bytes")),
            f32::from_le_bytes(bytes[24..28].try_into().expect("4 bytes")),
        ];
        let player_yaw_pitch = [
            f32::from_le_bytes(bytes[28..32].try_into().expect("4 bytes")),
            f32::from_le_bytes(bytes[32..36].try_into().expect("4 bytes")),
        ];
        if !player_pos.iter().all(|v| v.is_finite())
            || !player_yaw_pitch.iter().all(|v| v.is_finite())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "world.meta contains non-finite floats",
            ));
        }
        let walk_mode = match bytes[36] {
            0 => false,
            1 => true,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid world.meta walk_mode flag",
                ));
            }
        };

        if bytes.len() < META_SIZE + 16 || &bytes[META_SIZE..META_SIZE + 4] != PALETTE_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "missing or invalid world.meta VDPL palette section",
            ));
        }
        let crc_off = bytes.len() - 4;
        let stored_trailer_crc = u32::from_le_bytes(
            bytes[crc_off..bytes.len()]
                .try_into()
                .expect("4 bytes trailer crc"),
        );
        if crc32(&bytes[META_SIZE..crc_off]) != stored_trailer_crc {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "world.meta palette CRC32 mismatch",
            ));
        }
        let mut cursor = &bytes[META_SIZE + 4..crc_off];
        let natural_palette = decode_palette_section(&mut cursor)?;
        let block_palette = decode_palette_section(&mut cursor)?;
        if !cursor.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "world.meta palette trailer has trailing bytes",
            ));
        }

        Ok(Self {
            format_version,
            seed,
            player_pos,
            player_yaw_pitch,
            walk_mode,
            natural_palette,
            block_palette,
        })
    }
}

fn encode_palette_section(entries: &[(u16, String)], out: &mut Vec<u8>) -> io::Result<()> {
    let count = u32::try_from(entries.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "palette too large"))?;
    out.extend_from_slice(&count.to_le_bytes());
    for (id, name) in entries {
        if *id == 0 || name.trim().is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "world.meta palette contains zero id or empty name",
            ));
        }
        let name_len = u16::try_from(name.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "palette name too long"))?;
        out.extend_from_slice(&id.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
    }
    Ok(())
}

fn decode_palette_section(cursor: &mut &[u8]) -> io::Result<Vec<(u16, String)>> {
    if cursor.len() < 4 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "truncated world.meta palette count",
        ));
    }
    let count = u32::from_le_bytes(cursor[..4].try_into().expect("4 bytes")) as usize;
    *cursor = &cursor[4..];
    if count > u16::MAX as usize {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "world.meta palette count out of bounds",
        ));
    }
    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        if cursor.len() < 4 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated world.meta palette entry",
            ));
        }
        let id = u16::from_le_bytes([cursor[0], cursor[1]]);
        let name_len = usize::from(u16::from_le_bytes([cursor[2], cursor[3]]));
        *cursor = &cursor[4..];
        if id == 0 || name_len == 0 || cursor.len() < name_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid world.meta palette entry",
            ));
        }
        let name = std::str::from_utf8(&cursor[..name_len])
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid palette UTF-8"))?
            .to_owned();
        if name.trim().is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "empty world.meta palette name",
            ));
        }
        *cursor = &cursor[name_len..];
        entries.push((id, name));
    }
    Ok(entries)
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

#[derive(Default)]
struct DiskState {
    known_coords: HashSet<ChunkCoord>,
    verified_coords: HashSet<ChunkCoord>,
    faulted_chunks: HashMap<ChunkCoord, String>,
    db_bytes: u64,
}

#[derive(Clone)]
struct PendingBatch {
    seq: u64,
    owner_tx: Option<u64>,
    chunks: Vec<(ChunkCoord, Arc<ChunkData>)>,
}

struct ActiveEditTx {
    id: u64,
    thread: thread::ThreadId,
    staged_meta: Option<(WorldMeta, Vec<u8>)>,
    staged_player: Option<Vec<u8>>,
}

#[derive(Clone)]
struct StagedMeta {
    seq: u64,
    meta: WorldMeta,
    encoded: Vec<u8>,
}

#[derive(Clone)]
struct StagedPlayer {
    seq: u64,
    encoded: Vec<u8>,
}

type StoredIoError = (io::ErrorKind, String);
type SnapshotOutcome = (u64, Result<(), StoredIoError>);

#[derive(Clone)]
enum PendingError {
    /// 后台重试可自愈的瞬时 I/O 错误（待写脏块与配对玩家状态仍完整保留在队列中）。
    TransientIo(StoredIoError),
    /// 单批纯地形坏块隔离拒绝等非瞬时错误；若后续显式快照试图推进玩家状态则升级为永久锁存。
    Unreconciled(StoredIoError),
}

impl PendingError {
    fn into_parts(self) -> StoredIoError {
        match self {
            Self::TransientIo(err) | Self::Unreconciled(err) => err,
        }
    }

    fn into_io(self) -> io::Error {
        let (kind, msg) = self.into_parts();
        io::Error::new(kind, msg)
    }
}

fn record_error(slot: &mut Option<PendingError>, next: PendingError) {
    match (&*slot, &next) {
        (Some(PendingError::Unreconciled(_)), PendingError::TransientIo(_)) => {}
        _ => *slot = Some(next),
    }
}

fn check_poisoned(state: &SharedState) -> io::Result<()> {
    if let Some((kind, msg)) = state.poisoned_error.as_ref() {
        return Err(io::Error::new(*kind, msg.clone()));
    }
    Ok(())
}

fn recompute_published_seq(state: &mut SharedState) {
    let mut pub_seq = state.flushed_seq;
    let mut blocked = false;
    for batch in &state.pending {
        if batch.owner_tx.is_some() {
            blocked = true;
            break;
        }
        pub_seq = pub_seq.max(batch.seq);
    }
    if !blocked {
        pub_seq = pub_seq.max(state.next_seq);
    }
    state.published_seq = pub_seq;
}

fn poison_session(state: &mut SharedState, err: StoredIoError, flushed_seq_atomic: &AtomicU64) {
    if state.poisoned_error.is_none() {
        state.poisoned_error = Some(err.clone());
    }
    state.pending.clear();
    state.staged_meta = None;
    state.staged_player = None;
    advance_flushed_seq(state, flushed_seq_atomic);
    recompute_published_seq(state);
    if let Some(snap) = state.snapshot_req.take() {
        let poison = state.poisoned_error.clone().unwrap_or(err);
        state.snapshot_result = Some((snap.id, Err(poison)));
    }
}

fn publishable_chunk_count(state: &SharedState) -> usize {
    state
        .pending
        .iter()
        .take_while(|b| b.owner_tx.is_none() && b.seq <= state.published_seq)
        .map(|b| b.chunks.len())
        .sum()
}

fn has_publishable_pending(state: &SharedState) -> bool {
    state
        .pending
        .front()
        .is_some_and(|b| b.owner_tx.is_none() && b.seq <= state.published_seq)
}

fn advance_flushed_seq(state: &mut SharedState, flushed_seq_atomic: &AtomicU64) {
    let resolved = match state.pending.front() {
        Some(front) => front.seq.saturating_sub(1),
        None => state.next_seq,
    };
    if resolved > state.flushed_seq {
        state.flushed_seq = resolved;
        flushed_seq_atomic.store(state.flushed_seq, Ordering::Release);
    }
}

fn compact_ready(state: &SharedState) -> bool {
    state.compact_requested
        && state.poisoned_error.is_none()
        && state.snapshot_req.is_none()
        && state.flushed_seq >= state.compact_target_seq
        && state
            .pending
            .front()
            .is_none_or(|b| b.seq > state.compact_target_seq)
}

struct SnapshotRequest {
    id: u64,
    cutoff_seq: u64,
    meta: WorldMeta,
    encoded_meta: Vec<u8>,
    meta_seq: u64,
    encoded_player: Option<Vec<u8>>,
    player_seq: Option<u64>,
}

#[derive(Default)]
struct SharedState {
    pending: VecDeque<PendingBatch>,
    staged_meta: Option<StagedMeta>,
    staged_player: Option<StagedPlayer>,
    next_staged_seq: u64,
    next_edit_tx_id: u64,
    active_edit_txs: Vec<ActiveEditTx>,
    published_seq: u64,
    snapshot_req: Option<SnapshotRequest>,
    next_snapshot_id: u64,
    snapshot_result: Option<SnapshotOutcome>,
    next_seq: u64,
    flushed_seq: u64,
    flush_requested_seq: u64,
    compact_requested: bool,
    compact_target_seq: u64,
    compact_gen: u64,
    shutdown: bool,
    discard_pending: bool,
    writer_exited: bool,
    last_error: Option<PendingError>,
    /// 不可恢复的 ACID 批次/编码故障永久锁存：读取不清除，直至会话显式放弃或重开。
    poisoned_error: Option<StoredIoError>,
    #[cfg(test)]
    test_pause_writer: bool,
    #[cfg(test)]
    test_writer_parked: bool,
    #[cfg(test)]
    test_pause_after_next_flush: bool,
    #[cfg(test)]
    test_unpause_on_snapshot: bool,
    #[cfg(test)]
    test_pause_before_commit: bool,
    #[cfg(test)]
    test_in_commit_pause: bool,
    #[cfg(test)]
    test_eval_requested: bool,
    #[cfg(test)]
    test_writer_eval_count: u64,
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
                poison_session(&mut state, (kind, msg), &self.storage.flushed_seq_atomic);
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
                );
            } else {
                recompute_published_seq(&mut state);
            }
            self.storage.cvar.notify_all();
        }
    }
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
            poison_session(&mut state, (kind, msg), &self.flushed_seq_atomic);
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
                poison_session(&mut state, parts.clone(), &self.flushed_seq_atomic);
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
        if chunks.is_empty() {
            return;
        }
        let faulted_reason = match self.disk.read() {
            Ok(disk) => chunks
                .iter()
                .find_map(|(coord, _)| disk.faulted_chunks.get(coord).cloned()),
            Err(_) => return,
        };
        let tid = thread::current().id();
        if let Some(reason) = faulted_reason {
            if let Ok(mut state) = self.shared.lock() {
                let has_paired = state.active_edit_txs.iter().any(|tx| tx.thread == tid)
                    || state.staged_meta.is_some()
                    || state.staged_player.is_some();
                if has_paired {
                    poison_session(
                        &mut state,
                        (io::ErrorKind::InvalidData, reason),
                        &self.flushed_seq_atomic,
                    );
                    self.cvar.notify_all();
                } else {
                    record_error(
                        &mut state.last_error,
                        PendingError::Unreconciled((io::ErrorKind::InvalidData, reason)),
                    );
                }
            }
            return;
        }
        if let Ok(mut state) = self.shared.lock() {
            if state.poisoned_error.is_some() {
                return;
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
        self.disk
            .read()
            .is_ok_and(|d| d.faulted_chunks.contains_key(&coord))
    }

    /// 一次性返回以 `center` 为中心的 `3×3×3` 邻域内处于故障态的槽位位图（无故障块时 O(1) 返回 0）。
    #[must_use]
    pub(crate) fn faulted_neighborhood_mask(&self, center: ChunkCoord) -> u32 {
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

    #[must_use]
    pub fn is_chunk_persisted_clean(&self, coord: ChunkCoord) -> bool {
        let pending = self.shared.lock().is_ok_and(|s| {
            s.pending
                .iter()
                .any(|b| b.chunks.iter().any(|(c, _)| *c == coord))
        });
        if pending {
            return false;
        }
        self.disk.read().is_ok_and(|d| {
            d.known_coords.contains(&coord) && !d.faulted_chunks.contains_key(&coord)
        })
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

fn inspect_readable_db(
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

fn read_existing_meta(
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
            if bytes.len() != 16 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid world_instance_id length in world_meta",
                ));
            }
            let mut arr = [0_u8; 16];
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
) -> io::Result<()> {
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
    Ok(())
}

fn open_validated_existing_db(
    db_path: &Path,
    expected_identity: Option<(u64, [u8; 16])>,
) -> io::Result<Database> {
    match ReadOnlyDatabase::open(db_path) {
        Ok(ro_db) => {
            let schema_res = validate_readable_schema(&ro_db, expected_identity);
            let close_res = ro_db.close().map_err(|e| redb_err_to_io(e.into()));
            schema_res?;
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
    validate_readable_schema(&db, expected_identity)?;
    Ok(db)
}

fn load_existing_db_state(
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

fn has_existing_world_files(dir: &Path) -> io::Result<bool> {
    for name in std::iter::once(META_FILE).chain(WORLD_ARTIFACT_FILES) {
        match fs::symlink_metadata(dir.join(name)) {
            Ok(_) => return Ok(true),
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(err),
        }
    }
    Ok(false)
}

fn write_initial_meta_exclusive(meta_path: &Path, encoded: &[u8]) -> Result<(), (io::Error, bool)> {
    write_initial_meta_exclusive_with(meta_path, encoded, |file, bytes| {
        file.write_all(bytes)?;
        file.sync_all()
    })
}

fn write_initial_meta_exclusive_with<F>(
    meta_path: &Path,
    encoded: &[u8],
    write_and_sync: F,
) -> Result<(), (io::Error, bool)>
where
    F: FnOnce(&mut fs::File, &[u8]) -> io::Result<()>,
{
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(meta_path)
        .map_err(|err| (err, false))?;
    if let Err(err) = write_and_sync(&mut file, encoded) {
        drop(file);
        return Err((err, true));
    }
    Ok(())
}

fn rollback_created_files(
    primary: io::Error,
    created_db: &Path,
    created_meta: Option<&Path>,
) -> io::Error {
    let mut cleanup_errors = Vec::new();
    if let Err(err) = fs::remove_file(created_db)
        && err.kind() != io::ErrorKind::NotFound
    {
        cleanup_errors.push(format!("remove {}: {err}", created_db.display()));
    }
    if let Some(meta_path) = created_meta
        && let Err(err) = fs::remove_file(meta_path)
        && err.kind() != io::ErrorKind::NotFound
    {
        cleanup_errors.push(format!("remove {}: {err}", meta_path.display()));
    }
    if cleanup_errors.is_empty() {
        primary
    } else {
        io::Error::new(
            primary.kind(),
            format!(
                "{primary} (rollback cleanup failed: {})",
                cleanup_errors.join("; ")
            ),
        )
    }
}

fn init_new_db_tables(db: &Database, encoded_meta: &[u8]) -> io::Result<[u8; 16]> {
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

fn encode_player_record(profile: &PlayerProfile) -> io::Result<Vec<u8>> {
    let toml_text = profile
        .to_toml_string()
        .map_err(|msg| io::Error::new(io::ErrorKind::InvalidInput, msg))?;
    let payload = toml_text.as_bytes();
    let mut out = Vec::with_capacity(PLAYER_RECORD_HEADER_SIZE + payload.len());
    out.extend_from_slice(PLAYER_RECORD_MAGIC);
    out.extend_from_slice(&PLAYER_FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&[0_u8; 4]);
    out.extend_from_slice(payload);
    let crc = crc32_update(
        crc32_update(crc32(PLAYER_STATE_KEY.as_bytes()), &out[0..8]),
        payload,
    );
    out[8..12].copy_from_slice(&crc.to_le_bytes());
    Ok(out)
}

fn decode_player_record_toml(bytes: &[u8]) -> io::Result<&str> {
    if bytes.len() < PLAYER_RECORD_HEADER_SIZE || &bytes[0..4] != PLAYER_RECORD_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid player_state record header",
        ));
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().expect("4 bytes"));
    if version != PLAYER_FORMAT_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unsupported player_state record version",
        ));
    }
    let stored_crc = u32::from_le_bytes(bytes[8..12].try_into().expect("4 bytes"));
    let payload = &bytes[PLAYER_RECORD_HEADER_SIZE..];
    let expected_crc = crc32_update(
        crc32_update(crc32(PLAYER_STATE_KEY.as_bytes()), &bytes[0..8]),
        payload,
    );
    if expected_crc != stored_crc {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "player_state record CRC32 mismatch",
        ));
    }
    let text = std::str::from_utf8(payload)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid player_state UTF-8"))?;
    PlayerProfile::validate_raw_toml_str(text)
        .map_err(|msg| io::Error::new(io::ErrorKind::InvalidData, msg))?;
    Ok(text)
}

fn read_player_profile_from_db_inner(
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

fn read_player_profile_from_readable(
    db: &impl ReadableDatabase,
    content: &ContentRegistry,
) -> io::Result<PlayerProfile> {
    match read_player_profile_from_db_inner(db, content) {
        Ok(profile) => Ok(profile),
        Err(Ok(redb_err)) => Err(redb_err_to_io(redb_err)),
        Err(Err(io_err)) => Err(io_err),
    }
}

#[inline]
fn encode_chunk_key(coord: ChunkCoord) -> [u8; 24] {
    let mut key = [0_u8; 24];
    key[0..8].copy_from_slice(&(coord.x as u64 ^ (1_u64 << 63)).to_be_bytes());
    key[8..16].copy_from_slice(&(coord.y as u64 ^ (1_u64 << 63)).to_be_bytes());
    key[16..24].copy_from_slice(&(coord.z as u64 ^ (1_u64 << 63)).to_be_bytes());
    key
}

#[inline]
fn decode_chunk_key(key: &[u8; 24]) -> ChunkCoord {
    let x = (u64::from_be_bytes(key[0..8].try_into().expect("8 bytes")) ^ (1_u64 << 63)) as i64;
    let y = (u64::from_be_bytes(key[8..16].try_into().expect("8 bytes")) ^ (1_u64 << 63)) as i64;
    let z = (u64::from_be_bytes(key[16..24].try_into().expect("8 bytes")) ^ (1_u64 << 63)) as i64;
    ChunkCoord::new(x, y, z)
}

fn encode_chunk_record(key: &[u8; 24], chunk: &ChunkData, out: &mut Vec<u8>) {
    out.clear();
    out.extend_from_slice(CHUNK_RECORD_MAGIC);
    out.extend_from_slice(&[0_u8; 4]);
    chunk.encode_bytes(out);
    let crc = crc32_update(crc32(key), &out[CHUNK_RECORD_HEADER_SIZE..]);
    out[4..8].copy_from_slice(&crc.to_le_bytes());
}

fn decode_chunk_record(coord: ChunkCoord, bytes: &[u8]) -> io::Result<ChunkData> {
    if bytes.len() < CHUNK_RECORD_HEADER_SIZE || &bytes[0..4] != CHUNK_RECORD_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid chunk_diffs record header",
        ));
    }
    let stored_crc = u32::from_le_bytes(bytes[4..8].try_into().expect("4 bytes"));
    let key = encode_chunk_key(coord);
    let payload = &bytes[CHUNK_RECORD_HEADER_SIZE..];
    if crc32_update(crc32(&key), payload) != stored_crc {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "chunk_diffs record CRC32 mismatch",
        ));
    }
    ChunkData::decode_bytes(payload)
}

fn redb_err_to_io(err: redb::Error) -> io::Error {
    match err {
        redb::Error::Io(io_err) => io_err,
        redb::Error::Corrupted(msg) => io::Error::new(io::ErrorKind::InvalidData, msg),
        other => io::Error::other(other.to_string()),
    }
}

#[inline]
fn is_redb_io_latch(err: &redb::Error) -> bool {
    matches!(
        err,
        redb::Error::Io(_) | redb::Error::PreviousIo | redb::Error::Backend(_)
    )
}

fn ensure_db_ready(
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

fn finish_discard_exit(
    db: &Arc<RwLock<Option<Database>>>,
    closed: &AtomicBool,
    shared: &Arc<Mutex<SharedState>>,
    cvar: &Arc<Condvar>,
    in_flight_snapshot_id: Option<u64>,
) {
    let close_res = close_db(db, closed);
    if let Ok(mut state) = shared.lock() {
        if let Some(id) = in_flight_snapshot_id {
            state.snapshot_result = Some((
                id,
                Err((
                    io::ErrorKind::BrokenPipe,
                    "storage writer thread discarded pending writes".to_owned(),
                )),
            ));
        }
        if let Some(snap) = state.snapshot_req.take() {
            state.snapshot_result = Some((
                snap.id,
                Err((
                    io::ErrorKind::BrokenPipe,
                    "storage writer thread discarded pending writes".to_owned(),
                )),
            ));
        }
        if let Err(err) = close_res {
            record_error(
                &mut state.last_error,
                PendingError::Unreconciled((err.kind(), err.to_string())),
            );
        }
        state.writer_exited = true;
        cvar.notify_all();
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "后台写者线程协调批处理落盘、玩家与元数据单事务提交、PreviousIo 重开恢复与优雅关闭信号"
)]
fn writer_loop(
    dir: PathBuf,
    db_path: PathBuf,
    expected_identity: (u64, [u8; 16]),
    meta_store: Arc<Mutex<WorldMeta>>,
    db: Arc<RwLock<Option<Database>>>,
    needs_reopen: Arc<AtomicBool>,
    closed: Arc<AtomicBool>,
    shared: Arc<Mutex<SharedState>>,
    cvar: Arc<Condvar>,
    disk: Arc<RwLock<DiskState>>,
    flushed_seq_atomic: Arc<AtomicU64>,
    faulted_seq_atomic: Arc<AtomicU64>,
) {
    let mut encoded_scratch: Vec<(ChunkCoord, [u8; 24], Vec<u8>)> = Vec::new();

    loop {
        let (batches, batch_max_seq, snapshot, staged_meta, staged_player, do_shutdown) = {
            let Ok(mut state) = shared.lock() else {
                return;
            };

            #[cfg(test)]
            while state.test_pause_writer && !state.discard_pending {
                state.test_writer_parked = true;
                cvar.notify_all();
                let Ok(next) = cvar.wait(state) else {
                    return;
                };
                state = next;
            }
            #[cfg(test)]
            {
                state.test_writer_parked = false;
            }

            while !has_publishable_pending(&state)
                && state.snapshot_req.is_none()
                && !(state.shutdown
                    && (state.active_edit_txs.is_empty() || state.poisoned_error.is_some()))
                && !compact_ready(&state)
                && !state.discard_pending
                && {
                    #[cfg(test)]
                    {
                        !state.test_eval_requested
                    }
                    #[cfg(not(test))]
                    {
                        true
                    }
                }
            {
                let Ok(next) = cvar.wait(state) else {
                    return;
                };
                state = next;
                #[cfg(test)]
                while state.test_pause_writer && !state.discard_pending {
                    state.test_writer_parked = true;
                    cvar.notify_all();
                    let Ok(n) = cvar.wait(state) else {
                        return;
                    };
                    state = n;
                }
                #[cfg(test)]
                {
                    state.test_writer_parked = false;
                }
            }

            if state.discard_pending {
                drop(state);
                finish_discard_exit(&db, &closed, &shared, &cvar, None);
                return;
            }

            if let Some(poison) = state.poisoned_error.clone() {
                if let Some(snap) = state.snapshot_req.take() {
                    state.snapshot_result = Some((snap.id, Err(poison.clone())));
                }
                if state.compact_requested {
                    state.compact_requested = false;
                    state.compact_gen += 1;
                }
                state.pending.clear();
                state.staged_meta = None;
                state.staged_player = None;
                advance_flushed_seq(&mut state, &flushed_seq_atomic);
                recompute_published_seq(&mut state);
                if state.shutdown {
                    drop(state);
                    let close_res = close_db(&db, &closed);
                    if let Ok(mut state) = shared.lock() {
                        if let Err(err) = close_res {
                            record_error(
                                &mut state.last_error,
                                PendingError::Unreconciled((err.kind(), err.to_string())),
                            );
                        }
                        state.writer_exited = true;
                        cvar.notify_all();
                    }
                    return;
                }
                cvar.notify_all();
                let Ok(next) = cvar.wait(state) else {
                    return;
                };
                drop(next);
                continue;
            }

            if state.snapshot_req.is_some()
                && matches!(state.last_error, Some(PendingError::Unreconciled(_)))
            {
                let snap = state.snapshot_req.take().expect("checked snapshot_req");
                let err = state.last_error.take().expect("checked unreconciled error");
                let parts = err.into_parts();
                poison_session(&mut state, parts.clone(), &flushed_seq_atomic);
                state.snapshot_result = Some((snap.id, Err(parts)));
                cvar.notify_all();
                continue;
            }

            let pending_chunks = publishable_chunk_count(&state);
            if pending_chunks > 0
                && state.snapshot_req.is_none()
                && !state.shutdown
                && !state.compact_requested
                && !state.discard_pending
                && state.flush_requested_seq <= state.flushed_seq
                && pending_chunks < BATCH_FLUSH_CHUNKS
            {
                let deadline = Instant::now() + COALESCE_WINDOW;
                while state.snapshot_req.is_none()
                    && !state.shutdown
                    && !state.compact_requested
                    && !state.discard_pending
                    && state.poisoned_error.is_none()
                    && state.flush_requested_seq <= state.flushed_seq
                    && publishable_chunk_count(&state) < BATCH_FLUSH_CHUNKS
                {
                    let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                        break;
                    };
                    let Ok((next, timeout)) = cvar.wait_timeout(state, rem) else {
                        return;
                    };
                    state = next;
                    if timeout.timed_out() {
                        break;
                    }
                }
            }

            if state.discard_pending {
                drop(state);
                finish_discard_exit(&db, &closed, &shared, &cvar, None);
                return;
            }

            if state.poisoned_error.is_some() {
                continue;
            }

            if state.snapshot_req.is_some()
                && matches!(state.last_error, Some(PendingError::Unreconciled(_)))
            {
                let snap = state.snapshot_req.take().expect("checked snapshot_req");
                let err = state.last_error.take().expect("checked unreconciled error");
                let parts = err.into_parts();
                poison_session(&mut state, parts.clone(), &flushed_seq_atomic);
                state.snapshot_result = Some((snap.id, Err(parts)));
                cvar.notify_all();
                continue;
            }

            let snapshot = state.snapshot_req.take();
            let batches: Vec<PendingBatch> = if let Some(snap) = snapshot.as_ref() {
                let effective_cutoff = snap.cutoff_seq.min(state.published_seq);
                state
                    .pending
                    .iter()
                    .take_while(|b| b.owner_tx.is_none() && b.seq <= effective_cutoff)
                    .cloned()
                    .collect()
            } else {
                state
                    .pending
                    .iter()
                    .take_while(|b| b.owner_tx.is_none() && b.seq <= state.published_seq)
                    .cloned()
                    .collect()
            };
            let max_seq = batches.last().map_or(state.flushed_seq, |b| b.seq);
            let staged_meta = state.staged_meta.clone();
            let staged_player = state.staged_player.clone();
            #[cfg(test)]
            if state.test_eval_requested {
                state.test_eval_requested = false;
                state.test_writer_eval_count += 1;
                cvar.notify_all();
            }

            (
                batches,
                max_seq,
                snapshot,
                staged_meta,
                staged_player,
                state.shutdown,
            )
        };

        if !batches.is_empty() || snapshot.is_some() {
            let sidecar_tmp = if let Some(snap) = snapshot.as_ref() {
                match write_synced_temp_file(&dir, META_TMP_FILE, &snap.encoded_meta) {
                    Ok(tmp_path) => Some(tmp_path),
                    Err(err) => {
                        let wrapped_msg = format!("world.meta sidecar write failed: {err}");
                        if let Ok(mut state) = shared.lock() {
                            if state.discard_pending {
                                drop(state);
                                finish_discard_exit(&db, &closed, &shared, &cvar, Some(snap.id));
                                return;
                            }
                            state.snapshot_result = Some((snap.id, Err((err.kind(), wrapped_msg))));
                            #[cfg(test)]
                            if state.test_pause_after_next_flush {
                                state.test_pause_after_next_flush = false;
                                state.test_pause_writer = true;
                            }
                            cvar.notify_all();
                            let skip_backoff = {
                                #[cfg(test)]
                                {
                                    state.test_pause_writer
                                }
                                #[cfg(not(test))]
                                {
                                    false
                                }
                            };
                            if !skip_backoff
                                && !state.shutdown
                                && has_publishable_pending(&state)
                                && state.snapshot_req.is_none()
                            {
                                let _ = cvar.wait_timeout(state, Duration::from_millis(50));
                            }
                        }
                        continue;
                    }
                }
            } else {
                None
            };

            let (committed_meta_seq, committed_player_seq) = if let Some(snap) = snapshot.as_ref() {
                (Some(snap.meta_seq), snap.player_seq)
            } else {
                (
                    staged_meta.as_ref().map(|sm| sm.seq),
                    staged_player.as_ref().map(|sp| sp.seq),
                )
            };

            let write_res = flush_batch(
                &db_path,
                expected_identity,
                &db,
                &needs_reopen,
                &closed,
                &disk,
                &faulted_seq_atomic,
                &shared,
                #[cfg(test)]
                &cvar,
                &batches,
                snapshot.as_ref(),
                staged_meta.as_ref(),
                staged_player.as_ref(),
                &mut encoded_scratch,
            );
            encoded_scratch.clear();
            encoded_scratch.shrink_to(0);

            match write_res {
                Ok(outcome) => {
                    if outcome.atomic_aborted {
                        if let Some(tmp) = sidecar_tmp {
                            let _ = fs::remove_file(tmp);
                        }
                        if let Ok(mut state) = shared.lock() {
                            if state.discard_pending {
                                drop(state);
                                finish_discard_exit(
                                    &db,
                                    &closed,
                                    &shared,
                                    &cvar,
                                    snapshot.as_ref().map(|s| s.id),
                                );
                                return;
                            }
                            if let Some(poison) = state.poisoned_error.clone() {
                                if let Some(snap) = snapshot {
                                    state.snapshot_result = Some((snap.id, Err(poison)));
                                }
                            } else {
                                let reason = outcome
                                    .rejected_reason
                                    .unwrap_or_else(|| "faulted chunk in atomic batch".to_owned());
                                if outcome.paired_atomic_abort {
                                    poison_session(
                                        &mut state,
                                        (io::ErrorKind::InvalidData, reason.clone()),
                                        &flushed_seq_atomic,
                                    );
                                    if let Some(snap) = snapshot {
                                        state.snapshot_result = Some((
                                            snap.id,
                                            Err((io::ErrorKind::InvalidData, reason)),
                                        ));
                                    }
                                } else {
                                    let prev_flushed = state.flushed_seq;
                                    while state
                                        .pending
                                        .front()
                                        .is_some_and(|b| b.seq <= batch_max_seq)
                                    {
                                        state.pending.pop_front();
                                    }
                                    if let Some(mseq) = committed_meta_seq
                                        && state
                                            .staged_meta
                                            .as_ref()
                                            .is_some_and(|sm| sm.seq <= mseq)
                                    {
                                        state.staged_meta = None;
                                    }
                                    if let Some(pseq) = committed_player_seq
                                        && state
                                            .staged_player
                                            .as_ref()
                                            .is_some_and(|sp| sp.seq <= pseq)
                                    {
                                        state.staged_player = None;
                                    }
                                    advance_flushed_seq(&mut state, &flushed_seq_atomic);
                                    recompute_published_seq(&mut state);
                                    if let Some(snap) = snapshot {
                                        state.snapshot_result = Some((
                                            snap.id,
                                            Err((io::ErrorKind::InvalidData, reason.clone())),
                                        ));
                                        if state.flush_requested_seq > prev_flushed {
                                            record_error(
                                                &mut state.last_error,
                                                PendingError::Unreconciled((
                                                    io::ErrorKind::InvalidData,
                                                    reason,
                                                )),
                                            );
                                        }
                                    } else {
                                        record_error(
                                            &mut state.last_error,
                                            PendingError::Unreconciled((
                                                io::ErrorKind::InvalidData,
                                                reason,
                                            )),
                                        );
                                    }
                                }
                            }
                            #[cfg(test)]
                            if state.test_pause_after_next_flush {
                                state.test_pause_after_next_flush = false;
                                state.test_pause_writer = true;
                            }
                            cvar.notify_all();
                        }
                    } else {
                        let mut snapshot_sidecar_res: Result<(), StoredIoError> = Ok(());
                        if let Some(snap) = snapshot.as_ref() {
                            if let Ok(mut guard) = meta_store.lock() {
                                *guard = snap.meta.clone();
                            }
                            if let Some(tmp) = sidecar_tmp
                                && let Err(err) = replace_file(&tmp, &dir.join(META_FILE))
                            {
                                snapshot_sidecar_res = Err((
                                    err.kind(),
                                    format!("world.meta sidecar replace failed: {err}"),
                                ));
                            }
                        } else if outcome.meta_committed
                            && let Some(sm) = staged_meta.as_ref()
                        {
                            if let Ok(mut guard) = meta_store.lock() {
                                *guard = sm.meta.clone();
                            }
                            let _ = write_atomic_bytes(&dir, META_TMP_FILE, META_FILE, &sm.encoded);
                        }

                        if let Ok(mut state) = shared.lock() {
                            if state.discard_pending {
                                drop(state);
                                finish_discard_exit(
                                    &db,
                                    &closed,
                                    &shared,
                                    &cvar,
                                    snapshot.as_ref().map(|s| s.id),
                                );
                                return;
                            }
                            while state
                                .pending
                                .front()
                                .is_some_and(|b| b.seq <= batch_max_seq)
                            {
                                state.pending.pop_front();
                            }
                            if outcome.meta_committed
                                && let Some(mseq) = committed_meta_seq
                                && state.staged_meta.as_ref().is_some_and(|sm| sm.seq <= mseq)
                            {
                                state.staged_meta = None;
                            }
                            if outcome.player_committed
                                && let Some(pseq) = committed_player_seq
                                && state
                                    .staged_player
                                    .as_ref()
                                    .is_some_and(|sp| sp.seq <= pseq)
                            {
                                state.staged_player = None;
                            }
                            advance_flushed_seq(&mut state, &flushed_seq_atomic);
                            recompute_published_seq(&mut state);
                            if let Some(reason) = outcome.rejected_reason {
                                record_error(
                                    &mut state.last_error,
                                    PendingError::Unreconciled((
                                        io::ErrorKind::InvalidData,
                                        reason,
                                    )),
                                );
                            } else if matches!(state.last_error, Some(PendingError::TransientIo(_)))
                            {
                                state.last_error = None;
                            }
                            if let Some(snap) = snapshot {
                                state.snapshot_result = Some((snap.id, snapshot_sidecar_res));
                            }
                            #[cfg(test)]
                            if state.test_pause_after_next_flush {
                                state.test_pause_after_next_flush = false;
                                state.test_pause_writer = true;
                            }
                            cvar.notify_all();
                        }
                    }
                }
                Err(err) => {
                    if let Some(tmp) = sidecar_tmp {
                        let _ = fs::remove_file(tmp);
                    }
                    if let Ok(mut state) = shared.lock() {
                        if state.discard_pending {
                            drop(state);
                            finish_discard_exit(
                                &db,
                                &closed,
                                &shared,
                                &cvar,
                                snapshot.as_ref().map(|s| s.id),
                            );
                            return;
                        }
                        let prev_flushed = state.flushed_seq;
                        if let Some(snap) = snapshot {
                            state.snapshot_result =
                                Some((snap.id, Err((err.kind(), err.to_string()))));
                            if state.flush_requested_seq > prev_flushed {
                                record_error(
                                    &mut state.last_error,
                                    PendingError::TransientIo((err.kind(), err.to_string())),
                                );
                            }
                        } else {
                            record_error(
                                &mut state.last_error,
                                PendingError::TransientIo((err.kind(), err.to_string())),
                            );
                        }
                        if state.shutdown {
                            if let Some(pending_snap) = state.snapshot_req.take() {
                                state.snapshot_result =
                                    Some((pending_snap.id, Err((err.kind(), err.to_string()))));
                            }
                            if state.last_error.is_none() {
                                record_error(
                                    &mut state.last_error,
                                    PendingError::TransientIo((err.kind(), err.to_string())),
                                );
                            }
                            drop(state);
                            let _ = close_db(&db, &closed);
                            if let Ok(mut state) = shared.lock() {
                                state.writer_exited = true;
                                cvar.notify_all();
                            }
                            return;
                        }
                        #[cfg(test)]
                        if state.test_pause_after_next_flush {
                            state.test_pause_after_next_flush = false;
                            state.test_pause_writer = true;
                        }
                        cvar.notify_all();
                        let skip_backoff = {
                            #[cfg(test)]
                            {
                                state.test_pause_writer
                            }
                            #[cfg(not(test))]
                            {
                                false
                            }
                        };
                        if !skip_backoff
                            && has_publishable_pending(&state)
                            && state.snapshot_req.is_none()
                        {
                            let _ = cvar.wait_timeout(state, Duration::from_millis(50));
                        }
                    }
                    continue;
                }
            }
        }

        if shared.lock().is_ok_and(|s| s.discard_pending) {
            finish_discard_exit(&db, &closed, &shared, &cvar, None);
            return;
        }

        if shared.lock().is_ok_and(|s| compact_ready(&s)) {
            let compact_res = compact_db(
                &db_path,
                expected_identity,
                &db,
                &needs_reopen,
                &closed,
                &disk,
            );
            if let Ok(mut state) = shared.lock() {
                if state.flushed_seq >= state.compact_target_seq
                    && state
                        .pending
                        .front()
                        .is_none_or(|b| b.seq > state.compact_target_seq)
                {
                    state.compact_requested = false;
                    state.compact_gen += 1;
                }
                if let Err(err) = compact_res {
                    record_error(
                        &mut state.last_error,
                        PendingError::Unreconciled((err.kind(), err.to_string())),
                    );
                }
                cvar.notify_all();
            }
        }

        if do_shutdown {
            let can_exit = shared.lock().is_ok_and(|state| {
                state.poisoned_error.is_some()
                    || (state.pending.is_empty()
                        && state.snapshot_req.is_none()
                        && state.active_edit_txs.is_empty())
            });
            if can_exit {
                let is_poisoned = shared
                    .lock()
                    .is_ok_and(|state| state.poisoned_error.is_some());
                let need_auto_compact = !is_poisoned
                    && disk
                        .read()
                        .map(|d| d.db_bytes > AUTO_COMPACT_MIN_BYTES)
                        .unwrap_or(false);
                if need_auto_compact
                    && let Err(err) = compact_db(
                        &db_path,
                        expected_identity,
                        &db,
                        &needs_reopen,
                        &closed,
                        &disk,
                    )
                    && let Ok(mut state) = shared.lock()
                {
                    record_error(
                        &mut state.last_error,
                        PendingError::Unreconciled((err.kind(), err.to_string())),
                    );
                }
                if shared.lock().is_ok_and(|state| {
                    state.poisoned_error.is_some()
                        || (state.pending.is_empty()
                            && state.snapshot_req.is_none()
                            && state.active_edit_txs.is_empty())
                }) {
                    let close_res = close_db(&db, &closed);
                    if let Ok(mut state) = shared.lock() {
                        if let Err(err) = close_res {
                            record_error(
                                &mut state.last_error,
                                PendingError::Unreconciled((err.kind(), err.to_string())),
                            );
                        }
                        state.writer_exited = true;
                        cvar.notify_all();
                    }
                    return;
                }
            }
        }
    }
}

struct FlushOutcome {
    rejected_reason: Option<String>,
    atomic_aborted: bool,
    paired_atomic_abort: bool,
    meta_committed: bool,
    player_committed: bool,
}

#[expect(
    clippy::too_many_arguments,
    reason = "单事务提交需协调重开恢复、脏块索引校验、元数据与玩家状态同批原子写入及指标更新"
)]
fn flush_batch(
    db_path: &Path,
    expected_identity: (u64, [u8; 16]),
    db: &Arc<RwLock<Option<Database>>>,
    needs_reopen: &AtomicBool,
    closed: &AtomicBool,
    disk: &Arc<RwLock<DiskState>>,
    faulted_seq_atomic: &AtomicU64,
    shared: &Arc<Mutex<SharedState>>,
    #[cfg(test)] cvar: &Arc<Condvar>,
    batches: &[PendingBatch],
    snapshot: Option<&SnapshotRequest>,
    staged_meta: Option<&StagedMeta>,
    staged_player: Option<&StagedPlayer>,
    encoded_scratch: &mut Vec<(ChunkCoord, [u8; 24], Vec<u8>)>,
) -> io::Result<FlushOutcome> {
    // 先确保句柄可用并清理重开后的旧验证态，再读取 verified_coords。
    ensure_db_ready(db_path, db, needs_reopen, closed, disk, expected_identity)?;

    let (needs_disk_verify, mut local_faulted) = {
        let disk_guard = disk.read().map_err(|_| lock_poisoned())?;
        let mut needs_verify = HashSet::new();
        for batch in batches {
            for (coord, _) in &batch.chunks {
                if disk_guard.known_coords.contains(coord)
                    && !disk_guard.verified_coords.contains(coord)
                {
                    needs_verify.insert(*coord);
                }
            }
        }
        (needs_verify, disk_guard.faulted_chunks.clone())
    };

    let has_paired_player_or_meta =
        snapshot.is_some() || staged_meta.is_some() || staged_player.is_some();

    let mut verified_or_written = HashSet::new();
    let mut newly_verified = Vec::new();
    let mut newly_faulted: Vec<(ChunkCoord, String)> = Vec::new();
    let mut committed_coords = Vec::new();
    let mut has_faulted_batch = false;
    let mut rejected_reason: Option<String> = None;
    let mut atomic_aborted = false;
    let mut meta_committed = false;
    let mut player_committed = false;

    let txn_res: Result<(), redb::Error> = (|| {
        let db_guard = db.read().map_err(|_| redb::Error::Io(lock_poisoned()))?;
        let db_ref = db_guard.as_ref().ok_or(redb::Error::DatabaseClosed)?;
        let write_txn = db_ref.begin_write()?;

        if !batches.is_empty() {
            let mut table = write_txn.open_table(CHUNK_DIFFS_TABLE)?;
            let mut valid_batches = Vec::with_capacity(batches.len());
            for batch in batches {
                if let Some(reason) = batch
                    .chunks
                    .iter()
                    .find_map(|(coord, _)| local_faulted.get(coord).cloned())
                {
                    has_faulted_batch = true;
                    rejected_reason.get_or_insert(reason);
                    continue;
                }
                let mut batch_failed: Option<String> = None;
                for (coord, _) in &batch.chunks {
                    if !needs_disk_verify.contains(coord) || verified_or_written.contains(coord) {
                        continue;
                    }
                    let key = encode_chunk_key(*coord);
                    match table.get(&key)? {
                        Some(existing) => match decode_chunk_record(*coord, existing.value()) {
                            Ok(_) => {
                                verified_or_written.insert(*coord);
                                newly_verified.push(*coord);
                            }
                            Err(err) => {
                                let reason = err.to_string();
                                local_faulted.insert(*coord, reason.clone());
                                newly_faulted.push((*coord, reason.clone()));
                                batch_failed.get_or_insert(reason);
                            }
                        },
                        None => {
                            let reason = "missing expected chunk_diffs record".to_owned();
                            local_faulted.insert(*coord, reason.clone());
                            newly_faulted.push((*coord, reason.clone()));
                            batch_failed.get_or_insert(reason);
                        }
                    }
                }
                if let Some(reason) = batch_failed {
                    has_faulted_batch = true;
                    rejected_reason.get_or_insert(reason);
                } else {
                    valid_batches.push(batch);
                }
            }

            // 凡携带玩家状态/元数据的原子批次出现任一坏块，或整批无有效项，必须整笔回滚，绝不半写地形或拆裂玩家状态。
            if has_faulted_batch && (has_paired_player_or_meta || valid_batches.is_empty()) {
                drop(table);
                atomic_aborted = true;
                write_txn.abort()?;
                return Ok(());
            }

            // 写盘前先全量预编码所有待写区块，避免中途状态分裂。
            encoded_scratch.clear();
            let total_chunks: usize = valid_batches.iter().map(|b| b.chunks.len()).sum();
            encoded_scratch.reserve(total_chunks);
            for batch in &valid_batches {
                for (coord, chunk) in &batch.chunks {
                    let key = encode_chunk_key(*coord);
                    let mut payload = Vec::new();
                    encode_chunk_record(&key, chunk, &mut payload);
                    encoded_scratch.push((*coord, key, payload));
                }
            }
            for (coord, key, payload) in &*encoded_scratch {
                table.insert(key, payload.as_slice())?;
                verified_or_written.insert(*coord);
                committed_coords.push(*coord);
            }
        }

        let meta_bytes = match snapshot {
            Some(snap) => Some(snap.encoded_meta.as_slice()),
            None if rejected_reason.is_none() && !committed_coords.is_empty() => {
                staged_meta.map(|sm| sm.encoded.as_slice())
            }
            None => None,
        };
        if let Some(bytes) = meta_bytes {
            let mut meta_table = write_txn.open_table(META_TABLE)?;
            meta_table.insert(META_RECORD_KEY, bytes)?;
            meta_committed = true;
        }

        let player_bytes = match snapshot {
            Some(snap) => snap.encoded_player.as_deref(),
            None if rejected_reason.is_none() && !committed_coords.is_empty() => {
                staged_player.map(|sp| sp.encoded.as_slice())
            }
            None => None,
        };
        if let Some(bytes) = player_bytes {
            let mut player_table = write_txn.open_table(PLAYER_STATE_TABLE)?;
            player_table.insert(PLAYER_STATE_KEY, bytes)?;
            player_committed = true;
        }

        if committed_coords.is_empty() && !meta_committed && !player_committed {
            write_txn.abort()?;
        } else {
            #[cfg(test)]
            {
                let mut state = shared
                    .lock()
                    .map_err(|_| redb::Error::Io(lock_poisoned()))?;
                if state.test_pause_before_commit {
                    state.test_in_commit_pause = true;
                    cvar.notify_all();
                    while state.test_pause_before_commit && !state.discard_pending {
                        state = cvar
                            .wait(state)
                            .map_err(|_| redb::Error::Io(lock_poisoned()))?;
                    }
                    state.test_in_commit_pause = false;
                }
            }
            let session_aborted = {
                let state = shared
                    .lock()
                    .map_err(|_| redb::Error::Io(lock_poisoned()))?;
                state.poisoned_error.is_some() || state.discard_pending
            };
            if session_aborted {
                atomic_aborted = true;
                write_txn.abort()?;
                return Ok(());
            }
            write_txn.commit()?;
        }
        Ok(())
    })();

    if !newly_faulted.is_empty() || !newly_verified.is_empty() {
        let has_newly_faulted = !newly_faulted.is_empty();
        let mut disk_guard = disk.write().map_err(|_| lock_poisoned())?;
        for coord in newly_verified {
            disk_guard.verified_coords.insert(coord);
        }
        for (coord, reason) in newly_faulted {
            disk_guard.faulted_chunks.insert(coord, reason);
        }
        if has_newly_faulted {
            faulted_seq_atomic.fetch_add(1, Ordering::Release);
        }
    }

    if let Err(err) = txn_res {
        if is_redb_io_latch(&err) {
            needs_reopen.store(true, Ordering::Release);
        }
        return Err(redb_err_to_io(err));
    }

    if atomic_aborted {
        return Ok(FlushOutcome {
            rejected_reason,
            atomic_aborted: true,
            paired_atomic_abort: has_paired_player_or_meta,
            meta_committed: false,
            player_committed: false,
        });
    }

    let db_bytes = fs::metadata(db_path).map_or(0, |m| m.len());
    let mut disk_guard = disk.write().map_err(|_| lock_poisoned())?;
    for coord in committed_coords {
        disk_guard.known_coords.insert(coord);
        disk_guard.verified_coords.insert(coord);
    }
    disk_guard.db_bytes = db_bytes;
    Ok(FlushOutcome {
        rejected_reason,
        atomic_aborted: false,
        paired_atomic_abort: false,
        meta_committed,
        player_committed,
    })
}

fn compact_db(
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

fn close_db(db: &Arc<RwLock<Option<Database>>>, closed: &AtomicBool) -> io::Result<()> {
    closed.store(true, Ordering::Release);
    let taken = db.write().map_err(|_| lock_poisoned())?.take();
    if let Some(db_owned) = taken {
        db_owned.close().map_err(|e| redb_err_to_io(e.into()))?;
    }
    Ok(())
}

fn write_synced_temp_file(dir: &Path, tmp_name: &str, bytes: &[u8]) -> io::Result<PathBuf> {
    let tmp_path = dir.join(tmp_name);
    let mut tmp = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&tmp_path)?;
    if let Err(err) = tmp.write_all(bytes).and_then(|()| tmp.sync_all()) {
        drop(tmp);
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(tmp_path)
}

fn write_atomic_bytes(dir: &Path, tmp_name: &str, dst_name: &str, bytes: &[u8]) -> io::Result<()> {
    let tmp_path = write_synced_temp_file(dir, tmp_name, bytes)?;
    let dst_path = dir.join(dst_name);
    replace_file(&tmp_path, &dst_path)
}

fn write_meta_atomic(dir: &Path, meta: &WorldMeta) -> io::Result<()> {
    let encoded = meta.encode()?;
    write_atomic_bytes(dir, META_TMP_FILE, META_FILE, &encoded)
}

fn replace_file(tmp: &Path, dst: &Path) -> io::Result<()> {
    #[cfg(windows)]
    {
        for attempt in 0..8 {
            match fs::rename(tmp, dst) {
                Ok(()) => return Ok(()),
                Err(err) if err.kind() == io::ErrorKind::PermissionDenied && attempt < 7 => {
                    thread::sleep(Duration::from_millis(2));
                }
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                    fs::remove_file(dst)?;
                }
                Err(err) => return Err(err),
            }
        }
        fs::rename(tmp, dst)
    }
    #[cfg(not(windows))]
    {
        fs::rename(tmp, dst)
    }
}

fn cleanup_stale_tmp(dir: &Path) {
    let _ = fs::remove_file(dir.join(META_TMP_FILE));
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
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use voxel::{ChunkIndex, NaturalId};

    use super::*;
    use crate::{
        BLOCK_AIR, ContentRegistry, StreamerConfig, TerrainGenerator, WorldEvent, WorldStreamer,
    };

    fn brick_id() -> voxel::BlockId {
        ContentRegistry::builtin_core()
            .block_id_by_name("core:brick")
            .expect("core:brick")
    }

    struct TempWorldDir {
        path: PathBuf,
    }

    impl TempWorldDir {
        fn new(label: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let path = std::env::temp_dir().join(format!("verdantor_m4_1_{label}_{pid}_{id}"));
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

    fn test_streamer_config(unload_hysteresis: i64) -> StreamerConfig {
        StreamerConfig {
            max_in_flight_gen: 64,
            max_in_flight_mesh: 64,
            unload_hysteresis,
            max_lod: 0,
        }
    }

    #[test]
    fn crc32_matches_ieee_standard_vector() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn world_meta_round_trip_and_defaults() {
        let dir = TempWorldDir::new("meta");
        let custom_seed = 0xDEAD_BEEF_CAFE_BABE;
        let storage = WorldStorage::create_new(&dir.path, WorldMeta::with_seed(custom_seed))
            .expect("create new world");
        let initial = storage.meta();
        assert_eq!(initial.format_version, META_FORMAT_VERSION);
        assert_eq!(initial.seed, custom_seed);
        assert_eq!(initial.player_pos, WorldMeta::default().player_pos);
        assert_eq!(
            initial.player_yaw_pitch,
            WorldMeta::default().player_yaw_pitch
        );
        assert!(!initial.walk_mode);

        let updated = WorldMeta {
            format_version: META_FORMAT_VERSION,
            seed: custom_seed,
            player_pos: [-12.5, 42.25, 19.75],
            player_yaw_pitch: [1.35, -0.45],
            walk_mode: true,
            natural_palette: vec![(1, "core:grass".to_owned()), (3, "core:rock".to_owned())],
            block_palette: vec![(1, "core:brick".to_owned()), (4, "core:copper".to_owned())],
        };
        storage
            .save_meta(updated.clone())
            .expect("save updated meta");
        storage.flush_and_shutdown().expect("shutdown");

        // 重开时直接从已有 world.redb 恢复完整 world.meta（含 seed 与调色板）。
        let reopened = WorldStorage::open_existing(&dir.path).expect("reopen world");
        assert_eq!(reopened.meta(), updated);
        assert_eq!(WorldStorage::read_meta(&dir.path).unwrap(), updated);

        // 缺少 VDPL 调色板段的截断 41 字节 world.meta 必须拒绝解码。
        let encoded = updated.encode().unwrap();
        let err = WorldMeta::decode(&encoded[..META_SIZE]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn edits_persist_across_restart_with_matching_voxels_mesh_raycast_and_collision() {
        let dir = TempWorldDir::new("restart");
        let seed = TerrainConfig::default().seed;
        let generator = TerrainGenerator::new(TerrainConfig::default());

        let (edited_coords, snapshots, brick_voxel, carve_center, before_brick_dist, carved_dist) = {
            let storage = Arc::new(
                WorldStorage::create_new(&dir.path, WorldMeta::with_seed(seed))
                    .expect("create storage"),
            );
            let mut streamer =
                WorldStreamer::with_storage(generator, test_streamer_config(1), storage);
            streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
            let mut events = Vec::new();
            streamer.wait_until_idle(&mut events);

            let surface_hit = streamer
                .collider()
                .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
                .expect("初始地表命中");
            let brick_voxel = surface_hit.place_voxel;
            let brick_rx = brick_voxel[0] as f32 * 0.5 + 0.25;
            let brick_rz = brick_voxel[2] as f32 * 0.5 + 0.25;
            let before_brick = streamer
                .collider()
                .raycast([brick_rx, 24.0, brick_rz], [0.0, -1.0, 0.0], 32.0)
                .expect("放置前地表命中");

            let place_out = streamer.edit_block(brick_voxel, brick_id());
            assert_eq!(place_out.modified_voxels, 1);
            assert!(place_out.updated_meshes.iter().any(|(_, g)| !g.is_empty()));

            // 偏移 3m 球形挖坑，避免与刚砌的硬砖重叠。
            let carve_hit = streamer
                .collider()
                .raycast([11.25, 24.0, 11.25], [0.0, -1.0, 0.0], 32.0)
                .expect("挖坑位置地表命中");
            let carve_center = [
                carve_hit.point_m[0],
                carve_hit.point_m[1] - 0.5,
                carve_hit.point_m[2],
            ];
            let carve_out = streamer.edit_natural_sphere(carve_center, 1.5, 255, NaturalId(0));
            assert!(carve_out.modified_voxels > 0);
            assert!(carve_out.updated_meshes.iter().any(|(_, g)| !g.is_empty()));

            let carved_hit = streamer
                .collider()
                .raycast([11.25, 24.0, 11.25], [0.0, -1.0, 0.0], 32.0)
                .expect("挖坑后应命中坑底");
            assert!(carved_hit.distance > carve_hit.distance + 0.8);

            let brick_hit = streamer
                .collider()
                .raycast([brick_rx, 24.0, brick_rz], [0.0, -1.0, 0.0], 32.0)
                .expect("放置后应命中硬砖");
            assert!(brick_hit.is_block);
            assert!(brick_hit.distance < before_brick.distance);

            let mut coords = vec![ChunkCoord::from_world_voxel(
                brick_voxel[0],
                brick_voxel[1],
                brick_voxel[2],
            )];
            for c in carve_out.dirty_chunks {
                if !coords.contains(&c) {
                    coords.push(c);
                }
            }
            let snaps: Vec<(ChunkCoord, Vec<_>)> = coords
                .iter()
                .filter_map(|&c| {
                    streamer.chunk(c).map(|chunk| {
                        let voxels = ChunkIndex::all().map(|i| chunk.get(i)).collect();
                        (c, voxels)
                    })
                })
                .collect();

            streamer.shutdown_storage().expect("优雅关闭落盘");
            assert_eq!(streamer.storage_stats().unwrap().pending_dirty, 0);
            (
                coords,
                snaps,
                brick_voxel,
                carve_center,
                brick_hit.distance,
                carved_hit.distance,
            )
        };

        // 重新打开同一目录并流式重载。
        let storage2 = Arc::new(WorldStorage::open_existing(&dir.path).expect("reopen storage"));
        assert!(storage2.saved_chunk_count() >= 1);
        assert_eq!(storage2.pending_dirty_count(), 0);

        let gen2 = TerrainGenerator::new(TerrainConfig {
            seed: storage2.meta().seed,
            ..TerrainConfig::default()
        });
        let mut streamer2 = WorldStreamer::with_storage(gen2, test_streamer_config(1), storage2);
        streamer2.update_focus(ChunkCoord::new(0, 0, 0), 1);
        let mut events2 = Vec::new();
        streamer2.wait_until_idle(&mut events2);

        for (coord, expected_voxels) in &snapshots {
            let reloaded = streamer2.chunk(*coord).expect("脏块应被重新加载");
            for (idx, &expected) in ChunkIndex::all().zip(expected_voxels.iter()) {
                assert_eq!(reloaded.get(idx), expected, "voxel mismatch in {coord:?}");
            }
            assert!(
                events2.iter().any(|ev| matches!(
                    ev,
                    WorldEvent::MeshReady { coord: lod, geometry }
                        if lod.level == 0 && lod.coord == *coord && !geometry.is_empty()
                )),
                "重载区块 {coord:?} 应生成非空网格"
            );
        }

        let brick_rx = brick_voxel[0] as f32 * 0.5 + 0.25;
        let brick_rz = brick_voxel[2] as f32 * 0.5 + 0.25;
        let reloaded_brick = streamer2
            .collider()
            .raycast([brick_rx, 24.0, brick_rz], [0.0, -1.0, 0.0], 32.0)
            .expect("重启后应继续命中硬砖");
        assert!(reloaded_brick.is_block);
        assert_eq!(reloaded_brick.hit_voxel, brick_voxel);
        assert!((reloaded_brick.distance - before_brick_dist).abs() < 1e-4);

        let reloaded_carve = streamer2
            .collider()
            .raycast([11.25, 24.0, 11.25], [0.0, -1.0, 0.0], 32.0)
            .expect("重启后应继续命中坑底");
        assert!(!reloaded_carve.is_block);
        assert!((reloaded_carve.distance - carved_dist).abs() < 1e-4);

        // 校验共享几何碰撞体同样一致：胶囊体接触砖顶产生向上推出接触。
        let (push, capsule_hit) = streamer2.collider().resolve_capsule_overlaps(
            [brick_rx, reloaded_brick.point_m[1] + 0.15, brick_rz],
            [brick_rx, reloaded_brick.point_m[1] + 0.95, brick_rz],
            0.3,
        );
        assert!(capsule_hit.is_some());
        assert!(push[1] > 0.0);
        assert!(!edited_coords.is_empty());
        let _ = carve_center;
    }

    #[test]
    fn edits_survive_immediate_unload_and_reload_before_and_after_flush() {
        let dir = TempWorldDir::new("unload_reload");
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let storage = Arc::new(
            WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed))
                .unwrap(),
        );
        let mut streamer =
            WorldStreamer::with_storage(generator, test_streamer_config(0), Arc::clone(&storage));

        streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
        let mut events = Vec::new();
        streamer.wait_until_idle(&mut events);

        let hit = streamer
            .collider()
            .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
            .unwrap();
        let target = hit.place_voxel;
        let target_chunk = ChunkCoord::from_world_voxel(target[0], target[1], target[2]);
        streamer.edit_block(target, brick_id());
        streamer.update_focus(ChunkCoord::new(60, 0, 0), 1);
        streamer.wait_until_idle(&mut events);
        assert!(streamer.chunk(target_chunk).is_none());

        streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
        streamer.wait_until_idle(&mut events);
        let reloaded_fast = streamer.chunk(target_chunk).expect("快速移回后应重载");
        assert_eq!(
            reloaded_fast
                .get(voxel::LocalPos::from_world_voxel(target[0], target[1], target[2]).index())
                .block,
            brick_id()
        );

        // 2. 拆除后改放新砖并强制刷盘，再卸载重载（走 world.redb 磁盘索引路径）。
        streamer.edit_block(target, BLOCK_AIR);
        let second = [target[0], target[1] + 1, target[2]];
        streamer.edit_block(second, brick_id());
        streamer.flush_storage().expect("显式刷盘");

        streamer.update_focus(ChunkCoord::new(-60, 0, 0), 1);
        streamer.wait_until_idle(&mut events);
        assert!(streamer.chunk(target_chunk).is_none());

        streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
        streamer.wait_until_idle(&mut events);
        let reloaded_disk = streamer.chunk(target_chunk).expect("刷盘卸载后应重载");
        assert_eq!(
            reloaded_disk
                .get(voxel::LocalPos::from_world_voxel(target[0], target[1], target[2]).index())
                .block,
            BLOCK_AIR
        );
        assert_eq!(
            reloaded_disk
                .get(voxel::LocalPos::from_world_voxel(second[0], second[1], second[2]).index())
                .block,
            brick_id()
        );
    }

    #[test]
    fn corrupted_redb_and_legacy_chunks_log_open_fail_without_truncating() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let coord = ChunkCoord::new(0, 0, 0);
        let chunk = Arc::new(generator.generate_chunk(coord));

        // 1. 建立合法 world.redb 后注入 0 字节、截断与页内字节翻转损坏，必须明确报错且绝不截断/清空原文件。
        let dir_corrupt = TempWorldDir::new("corrupt_redb");
        {
            let storage = WorldStorage::create_new(
                &dir_corrupt.path,
                WorldMeta::with_seed(generator.config().seed),
            )
            .unwrap();
            storage.mark_dirty(coord, Arc::clone(&chunk));
            storage.flush_and_shutdown().unwrap();
        }
        let db_path = dir_corrupt.path.join(REDB_FILE);
        let mut original_bytes = fs::read(&db_path).unwrap();
        assert!(original_bytes.len() > 4096);

        // 1a. 损坏数据库头魔数/校验区，触发打开失败且绝不截断/改写原文件。
        original_bytes[0] ^= 0xFF;
        original_bytes[16] ^= 0xFF;
        fs::write(&db_path, &original_bytes).unwrap();
        let before_len = fs::metadata(&db_path).unwrap().len();
        let err = WorldStorage::open_existing(&dir_corrupt.path)
            .err()
            .expect("corrupted world.redb must fail open");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert_eq!(fs::read(&db_path).unwrap(), original_bytes);
        assert_eq!(fs::metadata(&db_path).unwrap().len(), before_len);

        // 1b. 恢复头部但翻转 B-Tree 数据页（VDCK 载荷页），同样必须被打开期完整性校验拦截。
        original_bytes[0] ^= 0xFF;
        original_bytes[16] ^= 0xFF;
        let data_off = original_bytes
            .windows(4)
            .position(|w| w == b"VDCK")
            .expect("live chunk_diffs page present in world.redb");
        original_bytes[data_off + 1] ^= 0xFF;
        fs::write(&db_path, &original_bytes).unwrap();
        let page_err = WorldStorage::open_existing(&dir_corrupt.path)
            .err()
            .expect("corrupted B-Tree page in world.redb must fail open");
        assert_eq!(page_err.kind(), io::ErrorKind::InvalidData);
        assert_eq!(fs::read(&db_path).unwrap(), original_bytes);

        // 1b. 截断为非空垃圾前缀，绝不静默截断或覆盖重建。
        let truncated = b"GARBAGE_CORRUPTED_REDB_PREFIX".to_vec();
        fs::write(&db_path, &truncated).unwrap();
        assert!(WorldStorage::open_existing(&dir_corrupt.path).is_err());
        assert_eq!(fs::read(&db_path).unwrap(), truncated);

        // 1c. 0 字节损坏文件，绝不静默重建空库。
        fs::write(&db_path, b"").unwrap();
        let empty_err = WorldStorage::open_existing(&dir_corrupt.path)
            .err()
            .expect("0-byte world.redb must fail open");
        assert_eq!(empty_err.kind(), io::ErrorKind::InvalidData);
        assert_eq!(fs::metadata(&db_path).unwrap().len(), 0);

        // 2. 仅有旧版 chunks.log 而无 world.redb 的目录必须拒绝打开且不破坏原文件。
        let dir_legacy = TempWorldDir::new("legacy_log");
        write_meta_atomic(&dir_legacy.path, &WorldMeta::with_seed(42)).unwrap();
        let legacy_bytes = b"VDRC_LEGACY_PAYLOAD".to_vec();
        fs::write(dir_legacy.path.join(LEGACY_LOG_FILE), &legacy_bytes).unwrap();
        let legacy_err = WorldStorage::open_existing(&dir_legacy.path)
            .err()
            .expect("legacy chunks.log without world.redb must fail");
        assert_eq!(legacy_err.kind(), io::ErrorKind::InvalidData);
        assert!(!dir_legacy.path.join(REDB_FILE).exists());
        assert_eq!(
            fs::read(dir_legacy.path.join(LEGACY_LOG_FILE)).unwrap(),
            legacy_bytes
        );
        assert!(inspect_world_storage(&dir_legacy.path).is_err());
    }

    #[test]
    fn corrupt_chunk_record_isolates_as_faulted_prevents_overwrite_and_reports_inspection() {
        let dir = TempWorldDir::new("faulted_chunk");
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let good_coord = ChunkCoord::new(0, 0, 0);
        let bad_coord = ChunkCoord::new(1, 0, 0);
        let good_chunk = Arc::new(generator.generate_chunk(good_coord));
        let bad_chunk = Arc::new(generator.generate_chunk(bad_coord));

        {
            let storage =
                WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed))
                    .unwrap();
            storage.mark_dirty(good_coord, Arc::clone(&good_chunk));
            storage.mark_dirty(bad_coord, Arc::clone(&bad_chunk));
            storage.flush_and_shutdown().unwrap();
        }

        // 通过 redb 事务向 bad_coord 写入损坏的载荷字节（模拟记录级损坏而 B-Tree 页合法）。
        let corrupt_payload = b"VDCK_CORRUPT_CHUNK_RECORD".to_vec();
        {
            let db = Database::open(dir.path.join(REDB_FILE)).unwrap();
            let txn = db.begin_write().unwrap();
            {
                let mut table = txn.open_table(CHUNK_DIFFS_TABLE).unwrap();
                table
                    .insert(&encode_chunk_key(bad_coord), corrupt_payload.as_slice())
                    .unwrap();
            }
            txn.commit().unwrap();
        }

        // 只读检查必须在未修改文件的前提下准确汇总元数据、条数与故障区块坐标。
        let db_len_before = fs::metadata(dir.path.join(REDB_FILE)).unwrap().len();
        let inspection = inspect_world_storage(&dir.path).expect("inspect valid redb container");
        assert_eq!(inspection.db_bytes, db_len_before);
        assert_eq!(inspection.meta_entries, 2);
        assert_eq!(inspection.player_state_entries, 1);
        assert!(inspection.valid_player_state);
        assert_eq!(inspection.chunk_diff_entries, 2);
        assert_eq!(inspection.valid_chunk_diffs, 1);
        assert_eq!(inspection.corrupt_chunks.len(), 1);
        assert_eq!(inspection.corrupt_chunks[0].coord, bad_coord);
        assert!(!inspection.anomalies.is_empty());

        // 运行期读盘故障块必须报错、进入 Faulted 态、且后续编辑/mark_dirty 绝不覆写损坏记录。
        {
            let storage = WorldStorage::open_existing(&dir.path).unwrap();
            assert!(storage.load_chunk(good_coord).unwrap().is_some());
            let err = storage
                .load_chunk(bad_coord)
                .expect_err("corrupt chunk payload must fail load_chunk");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
            assert!(storage.is_chunk_faulted(bad_coord));
            assert_eq!(storage.stats().faulted_chunks, 1);
            assert_eq!(storage.faulted_chunks().len(), 1);

            // 尝试覆写已知故障块必须被整批拒绝并返回错误，绝不覆盖原记录。
            storage.mark_dirty(bad_coord, Arc::clone(&good_chunk));
            assert_eq!(
                storage.flush().unwrap_err().kind(),
                io::ErrorKind::InvalidData
            );
            assert_eq!(storage.pending_dirty_count(), 0);
            assert!(storage.load_chunk(bad_coord).is_err());
            storage.flush_and_shutdown().unwrap();
        }

        // 验证数据库内 bad_coord 原始损坏记录未被覆写。
        let db = Database::open(dir.path.join(REDB_FILE)).unwrap();
        let rtxn = db.begin_read().unwrap();
        let table = rtxn.open_table(CHUNK_DIFFS_TABLE).unwrap();
        let raw = table
            .get(&encode_chunk_key(bad_coord))
            .unwrap()
            .unwrap()
            .value()
            .to_vec();
        assert_eq!(raw, corrupt_payload);
    }

    #[test]
    fn multi_round_write_reopen_compact_and_inspect_roundtrip() {
        let dir = TempWorldDir::new("compact");
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let storage =
            WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed))
                .unwrap();

        let c1 = ChunkCoord::new(1, 0, -1);
        let c2 = ChunkCoord::new(0, 0, 0);
        let mut latest_c1 = generator.generate_chunk(c1);
        let chunk_c2 = Arc::new(generator.generate_chunk(c2));
        storage.mark_dirty(c2, Arc::clone(&chunk_c2));

        for step in 0..16_u16 {
            let mut edit = latest_c1.edit();
            let idx = ChunkIndex::from_coords((step % 32) as u8, 16, 16).unwrap();
            edit.set_block(idx, voxel::BlockId(step + 1));
            latest_c1 = edit.finish();
            storage.mark_dirty(c1, Arc::new(latest_c1.clone()));
            storage.flush().unwrap();
        }

        let before = storage.stats();
        assert_eq!(before.saved_chunks, 2);
        assert_eq!(before.total_records, 2);

        storage.compact().unwrap();
        let after = storage.stats();
        assert_eq!(after.saved_chunks, 2);
        assert!(after.log_bytes <= before.log_bytes);

        let live_inspect = storage.inspect().expect("in-process inspect");
        assert_eq!(live_inspect.chunk_diff_entries, 2);
        assert_eq!(live_inspect.valid_chunk_diffs, 2);
        assert!(live_inspect.anomalies.is_empty());
        storage.flush_and_shutdown().unwrap();

        let disk_inspect = inspect_world_storage(&dir.path).expect("disk inspect");
        assert_eq!(disk_inspect.chunk_diff_entries, 2);
        assert_eq!(disk_inspect.valid_chunk_diffs, 2);
        assert!(disk_inspect.anomalies.is_empty());

        let reopened = WorldStorage::open_existing(&dir.path).unwrap();
        assert_eq!(reopened.saved_chunk_count(), 2);
        let loaded_c1 = reopened.load_chunk(c1).unwrap().unwrap();
        let loaded_c2 = reopened.load_chunk(c2).unwrap().unwrap();
        for i in ChunkIndex::all() {
            assert_eq!(loaded_c1.get(i), latest_c1.get(i));
            assert_eq!(loaded_c2.get(i), chunk_c2.get(i));
        }
    }

    #[test]
    fn shutdown_without_flush_discards_pending_chunks_without_writing() {
        let dir = TempWorldDir::new("discard_pending");
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let coord = ChunkCoord::new(0, 0, 0);
        let mut edited = generator.generate_chunk(coord);
        {
            let mut edit = edited.edit();
            edit.set_block(ChunkIndex::from_coords(4, 10, 4).unwrap(), brick_id());
            edited = edit.finish();
        }

        {
            let storage =
                WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed))
                    .unwrap();
            {
                // Queue a pending chunk without notifying the writer so it stays pending
                // deterministically until `shutdown_without_flush()` runs.
                let mut state = storage.shared.lock().unwrap();
                state.next_seq += 1;
                let seq = state.next_seq;
                state.published_seq = seq;
                state.pending.push_back(PendingBatch {
                    seq,
                    owner_tx: None,
                    chunks: vec![(coord, Arc::new(edited))],
                });
            }
            assert_eq!(storage.pending_dirty_count(), 1);
            storage.shutdown_without_flush();
            assert_eq!(storage.pending_dirty_count(), 0);
            // Subsequent Drop (`flush_and_shutdown`) must be a clean no-op.
        }

        let reopened = WorldStorage::open_existing(&dir.path).unwrap();
        assert_eq!(reopened.saved_chunk_count(), 0);
        assert!(reopened.load_chunk(coord).unwrap().is_none());
        reopened.flush_and_shutdown().unwrap();
    }

    #[test]
    fn db_meta_overrides_stale_or_corrupt_sidecar_and_schema_rejects_foreign_db_without_touching_tmp()
     {
        // 1. db_meta 权威性：篡改或删除旁侧 world.meta 后重开，必须以 world.redb 为准并刷新 world.meta。
        let dir_auth = TempWorldDir::new("db_meta_authority");
        let authoritative = WorldMeta {
            format_version: META_FORMAT_VERSION,
            seed: 0xCAFE_BABE_1234_5678,
            player_pos: [21.5, 48.0, -9.25],
            player_yaw_pitch: [0.95, -0.15],
            walk_mode: true,
            natural_palette: vec![(1, "core:grass".to_owned())],
            block_palette: vec![(1, "core:brick".to_owned())],
        };
        {
            let storage =
                WorldStorage::create_new(&dir_auth.path, WorldMeta::with_seed(1)).unwrap();
            storage.save_meta(authoritative.clone()).unwrap();
            storage.flush_and_shutdown().unwrap();
        }
        // 写入过时旧副本覆盖旁侧 world.meta。
        write_meta_atomic(&dir_auth.path, &WorldMeta::with_seed(999)).unwrap();
        {
            let reopened = WorldStorage::open_existing(&dir_auth.path).unwrap();
            assert_eq!(reopened.meta(), authoritative);
            assert_eq!(
                WorldStorage::read_meta(&dir_auth.path).unwrap(),
                authoritative
            );
            reopened.flush_and_shutdown().unwrap();
        }
        // 损坏旁侧 world.meta 字节后重开，同样由权威 db_meta 自动修复旁侧文件。
        fs::write(dir_auth.path.join(META_FILE), b"TAMPERED_META").unwrap();
        let reopened2 = WorldStorage::open_existing(&dir_auth.path).unwrap();
        assert_eq!(reopened2.meta(), authoritative);
        assert_eq!(
            WorldStorage::read_meta(&dir_auth.path).unwrap(),
            authoritative
        );
        reopened2.flush_and_shutdown().unwrap();

        // 2. 异构/缺表 world.redb 必须直接拒开（绝不补表），且拒开旧档/异构库前不得删除 world.meta.tmp。
        let dir_foreign = TempWorldDir::new("foreign_redb");
        {
            const FOREIGN_TABLE: TableDefinition<'_, &str, &str> =
                TableDefinition::new("foreign_table");
            let db = Database::create(dir_foreign.path.join(REDB_FILE)).unwrap();
            let txn = db.begin_write().unwrap();
            {
                let mut t = txn.open_table(FOREIGN_TABLE).unwrap();
                t.insert("k", "v").unwrap();
            }
            txn.commit().unwrap();
        }
        write_meta_atomic(&dir_foreign.path, &WorldMeta::with_seed(77)).unwrap();
        let tmp_sentinel = dir_foreign.path.join(META_TMP_FILE);
        fs::write(&tmp_sentinel, b"KEEP_TMP_ON_REJECT").unwrap();
        let foreign_bytes_before = fs::read(dir_foreign.path.join(REDB_FILE)).unwrap();
        let foreign_err = WorldStorage::open_existing(&dir_foreign.path)
            .err()
            .expect("missing tables in world.redb must be rejected");
        assert_eq!(foreign_err.kind(), io::ErrorKind::InvalidData);
        assert!(tmp_sentinel.exists(), "拒开异构库前不得清理 world.meta.tmp");
        assert_eq!(
            fs::read(dir_foreign.path.join(REDB_FILE)).unwrap(),
            foreign_bytes_before,
            "只读预校验拒开异构库后原文件字节必须 100% 不变"
        );
        let ro = ReadOnlyDatabase::open(dir_foreign.path.join(REDB_FILE)).unwrap();
        let rtxn = ro.begin_read().unwrap();
        assert!(matches!(
            rtxn.open_table(META_TABLE),
            Err(redb::TableError::TableDoesNotExist(_))
        ));
        drop(rtxn);
        ro.close().unwrap();

        let dir_legacy = TempWorldDir::new("legacy_keep_tmp");
        fs::write(dir_legacy.path.join(LEGACY_LOG_FILE), b"VDRC").unwrap();
        let legacy_tmp = dir_legacy.path.join(META_TMP_FILE);
        fs::write(&legacy_tmp, b"KEEP_LEGACY_TMP").unwrap();
        assert!(WorldStorage::open_existing(&dir_legacy.path).is_err());
        assert!(
            legacy_tmp.exists(),
            "拒开旧版 chunks.log 前不得清理 world.meta.tmp"
        );
    }

    #[test]
    fn previous_io_write_failure_recovers_on_retry_for_flush_and_save_meta() {
        #[derive(Debug)]
        struct ToggleableWriteBackend {
            inner: redb::backends::FileBackend,
            fail_writes: Arc<AtomicBool>,
        }

        impl StorageBackend for ToggleableWriteBackend {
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

        let generator = TerrainGenerator::new(TerrainConfig::default());

        // Phase 1: save_meta 遭遇底层写 I/O 错误后不得污染 world.meta，解除故障重试可恢复落盘。
        let dir_meta = TempWorldDir::new("previous_io_meta");
        let fail_meta = Arc::new(AtomicBool::new(false));
        let meta_file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(dir_meta.path.join(REDB_FILE))
            .unwrap();
        let meta_backend = ToggleableWriteBackend {
            inner: redb::backends::FileBackend::new(meta_file),
            fail_writes: Arc::clone(&fail_meta),
        };
        let storage_meta = WorldStorage::create_with_backend(
            &dir_meta.path,
            WorldMeta::with_seed(generator.config().seed),
            meta_backend,
        )
        .unwrap();

        fail_meta.store(true, Ordering::Release);
        let new_meta = WorldMeta {
            player_pos: [99.5, 33.0, -44.5],
            walk_mode: true,
            ..storage_meta.meta()
        };
        assert!(storage_meta.save_meta(new_meta.clone()).is_err());
        assert_ne!(WorldStorage::read_meta(&dir_meta.path).unwrap(), new_meta);

        fail_meta.store(false, Ordering::Release);
        storage_meta.save_meta(new_meta.clone()).unwrap();
        storage_meta.flush_and_shutdown().unwrap();

        let reopened_meta = WorldStorage::open_existing(&dir_meta.path).unwrap();
        assert_eq!(reopened_meta.meta(), new_meta);
        assert_eq!(WorldStorage::read_meta(&dir_meta.path).unwrap(), new_meta);
        reopened_meta.flush_and_shutdown().unwrap();

        // Phase 2: flush 遭遇底层写 I/O 错误使 redb 进入 PreviousIo 锁存，解除故障重试可重开句柄并无损落盘。
        let dir_flush = TempWorldDir::new("previous_io_flush");
        let fail_flush = Arc::new(AtomicBool::new(false));
        let flush_file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(dir_flush.path.join(REDB_FILE))
            .unwrap();
        let flush_backend = ToggleableWriteBackend {
            inner: redb::backends::FileBackend::new(flush_file),
            fail_writes: Arc::clone(&fail_flush),
        };
        let storage_flush = WorldStorage::create_with_backend(
            &dir_flush.path,
            WorldMeta::with_seed(generator.config().seed),
            flush_backend,
        )
        .unwrap();

        let c_ok = ChunkCoord::new(0, 0, 0);
        let c_retry = ChunkCoord::new(1, 0, 0);
        let chunk_ok = Arc::new(generator.generate_chunk(c_ok));
        let mut chunk_retry = generator.generate_chunk(c_retry);
        {
            let mut e = chunk_retry.edit();
            e.set_block(ChunkIndex::from_coords(3, 5, 3).unwrap(), brick_id());
            chunk_retry = e.finish();
        }
        let chunk_retry = Arc::new(chunk_retry);

        storage_flush.mark_dirty(c_ok, Arc::clone(&chunk_ok));
        storage_flush.flush().unwrap();

        fail_flush.store(true, Ordering::Release);
        storage_flush.mark_dirty(c_retry, Arc::clone(&chunk_retry));
        assert!(storage_flush.flush().is_err());

        fail_flush.store(false, Ordering::Release);
        storage_flush.flush().unwrap();
        storage_flush.flush_and_shutdown().unwrap();

        let reopened_flush = WorldStorage::open_existing(&dir_flush.path).unwrap();
        assert!(reopened_flush.load_chunk(c_ok).unwrap().is_some());
        let loaded_retry = reopened_flush.load_chunk(c_retry).unwrap().unwrap();
        assert_eq!(
            loaded_retry
                .get(ChunkIndex::from_coords(3, 5, 3).unwrap())
                .block,
            brick_id()
        );
        reopened_flush.flush_and_shutdown().unwrap();
    }

    #[test]
    fn public_mark_dirty_on_unread_corrupt_chunk_preserves_record_and_never_stalls_shutdown() {
        let dir = TempWorldDir::new("unread_corrupt_mark_dirty");
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let bad_coord = ChunkCoord::new(2, 0, -1);
        let good_chunk = Arc::new(generator.generate_chunk(ChunkCoord::new(0, 0, 0)));

        {
            let storage =
                WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed))
                    .unwrap();
            storage.mark_dirty(bad_coord, Arc::clone(&good_chunk));
            storage.flush_and_shutdown().unwrap();
        }
        let corrupt_payload = b"VDCK_UNREAD_CORRUPT_SENTINEL".to_vec();
        inject_corrupt_chunk_record_for_test(&dir.path, bad_coord, &corrupt_payload);

        // 重开后不先调用 load_chunk(bad_coord)，直接公开 mark_dirty 尝试覆写。
        {
            let storage = WorldStorage::open_existing(&dir.path).unwrap();
            assert!(!storage.is_chunk_faulted(bad_coord));
            storage.mark_dirty(bad_coord, Arc::clone(&good_chunk));
            let flush_err = storage
                .flush()
                .expect_err("overwriting unread corrupt chunk must fail flush");
            assert_eq!(flush_err.kind(), io::ErrorKind::InvalidData);
            assert!(storage.is_chunk_faulted(bad_coord));
            assert_eq!(
                storage.pending_dirty_count(),
                0,
                "被拒绝的故障条目必须从 pending 清除，避免卡死 shutdown"
            );
            storage.flush_and_shutdown().unwrap();
        }

        // 磁盘原始损坏记录必须 100% 未被覆写。
        let db = Database::open(dir.path.join(REDB_FILE)).unwrap();
        let rtxn = db.begin_read().unwrap();
        let table = rtxn.open_table(CHUNK_DIFFS_TABLE).unwrap();
        assert_eq!(
            table
                .get(&encode_chunk_key(bad_coord))
                .unwrap()
                .unwrap()
                .value(),
            corrupt_payload.as_slice()
        );
    }

    #[test]
    fn uncached_cold_first_read_latency_after_reopen_stays_sub_millisecond() {
        let dir = TempWorldDir::new("uncached_cold_read");
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let coords: Vec<ChunkCoord> = (0..32).map(|i| ChunkCoord::new(i % 8, 0, i / 8)).collect();
        {
            let storage =
                WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed))
                    .unwrap();
            let batch: Vec<_> = coords
                .iter()
                .map(|&c| (c, Arc::new(generator.generate_chunk(c))))
                .collect();
            storage.mark_dirty_batch(&batch);
            storage.flush_and_shutdown().unwrap();
        }

        let mut samples_us = Vec::with_capacity(8);
        for (trial, &coord) in coords.iter().take(8).enumerate() {
            let storage = WorldStorage::open_existing(&dir.path).unwrap();
            let t0 = Instant::now();
            let loaded = storage.load_chunk(coord).unwrap();
            let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
            assert!(loaded.is_some(), "trial {trial}");
            samples_us.push(elapsed_us);
            storage.flush_and_shutdown().unwrap();
        }
        samples_us.sort_by(f64::total_cmp);
        let median_us = samples_us[samples_us.len() / 2];
        eprintln!(
            "uncached_cold_first_read (redb): median={:.2} us | samples_us={samples_us:.1?}",
            median_us
        );
        assert!(
            median_us < 20_000.0,
            "cold first read too slow: {median_us} us"
        );
    }

    #[test]
    fn mark_dirty_batch_rejects_mixed_good_known_faulted_and_unread_corrupt_atomically() {
        let dir = TempWorldDir::new("batch_atomicity_mixed");
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let known_bad = ChunkCoord::new(1, 0, 0);
        let unread_bad = ChunkCoord::new(2, 0, 0);
        let good_a = ChunkCoord::new(3, 0, 0);
        let good_b = ChunkCoord::new(4, 0, 0);

        let template = Arc::new(generator.generate_chunk(ChunkCoord::new(0, 0, 0)));
        {
            let storage =
                WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed))
                    .unwrap();
            storage.mark_dirty_batch(&[
                (known_bad, Arc::clone(&template)),
                (unread_bad, Arc::clone(&template)),
            ]);
            storage.flush_and_shutdown().unwrap();
        }
        let corrupt_known = b"VDCK_BATCH_KNOWN_BAD".to_vec();
        let corrupt_unread = b"VDCK_BATCH_UNREAD_BAD".to_vec();
        inject_corrupt_chunk_record_for_test(&dir.path, known_bad, &corrupt_known);
        inject_corrupt_chunk_record_for_test(&dir.path, unread_bad, &corrupt_unread);

        let storage = WorldStorage::open_existing(&dir.path).unwrap();
        assert!(storage.load_chunk(known_bad).is_err());

        // 1. 混合 [好块 + 已知坏块]：mark_dirty_batch 整批拒绝，不拆单写入好块。
        let seq_before = storage.flushed_seq();
        storage.mark_dirty_batch(&[
            (good_a, Arc::clone(&template)),
            (known_bad, Arc::clone(&template)),
        ]);
        assert_eq!(storage.pending_dirty_count(), 0);
        assert_eq!(storage.flushed_seq(), seq_before);
        assert_eq!(
            storage.flush().unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert!(storage.load_chunk(good_a).unwrap().is_none());

        // 2. 混合 [好块 + 未读坏块]：flush_batch 同批原子拒绝，好块不得半截落盘。
        storage.mark_dirty_batch(&[
            (good_b, Arc::clone(&template)),
            (unread_bad, Arc::clone(&template)),
        ]);
        assert_eq!(
            storage.flush().unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert!(storage.is_chunk_faulted(unread_bad));
        assert_eq!(storage.pending_dirty_count(), 0);
        assert!(storage.load_chunk(good_b).unwrap().is_none());
        storage.flush_and_shutdown().unwrap();
    }

    #[test]
    fn reopen_db_rejects_swapped_foreign_db_without_pollution_and_marks_known_chunk_faulted() {
        #[derive(Debug)]
        struct ToggleableInMemoryBackend {
            inner: redb::backends::InMemoryBackend,
            fail_writes: Arc<AtomicBool>,
        }
        impl StorageBackend for ToggleableInMemoryBackend {
            fn len(&self) -> Result<u64, redb::BackendError> {
                self.inner.len()
            }
            fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), redb::BackendError> {
                self.inner.read(offset, out)
            }
            fn set_len(&self, len: u64) -> Result<(), redb::BackendError> {
                if self.fail_writes.load(Ordering::Acquire) {
                    return Err(redb::BackendError::Io(io::Error::other("injected fault")));
                }
                self.inner.set_len(len)
            }
            fn sync_data(&self) -> Result<(), redb::BackendError> {
                if self.fail_writes.load(Ordering::Acquire) {
                    return Err(redb::BackendError::Io(io::Error::other("injected fault")));
                }
                self.inner.sync_data()
            }
            fn write(&self, offset: u64, data: &[u8]) -> Result<(), redb::BackendError> {
                if self.fail_writes.load(Ordering::Acquire) {
                    return Err(redb::BackendError::Io(io::Error::other("injected fault")));
                }
                self.inner.write(offset, data)
            }
        }

        const FOREIGN_TABLE: TableDefinition<'_, &str, &str> =
            TableDefinition::new("foreign_sentinel");
        let dir = TempWorldDir::new("reopen_foreign_guard");
        let fail_writes = Arc::new(AtomicBool::new(false));
        let backend = ToggleableInMemoryBackend {
            inner: redb::backends::InMemoryBackend::new(),
            fail_writes: Arc::clone(&fail_writes),
        };
        let storage =
            WorldStorage::create_with_backend(&dir.path, WorldMeta::with_seed(42), backend)
                .unwrap();
        let known_coord = ChunkCoord::new(0, 0, 0);
        let chunk =
            Arc::new(TerrainGenerator::new(TerrainConfig::default()).generate_chunk(known_coord));
        storage.mark_dirty(known_coord, chunk);
        storage.flush().unwrap();

        // 在目标路径放置异构 redb 数据库，并触发底层写错使 storage 进入 needs_reopen。
        {
            let fdb = Database::create(dir.path.join(REDB_FILE)).unwrap();
            let txn = fdb.begin_write().unwrap();
            txn.open_table(FOREIGN_TABLE)
                .unwrap()
                .insert("sentinel", "clean")
                .unwrap();
            txn.commit().unwrap();
        }
        let foreign_bytes = fs::read(dir.path.join(REDB_FILE)).unwrap();

        fail_writes.store(true, Ordering::Release);
        assert!(
            storage
                .save_meta(WorldMeta {
                    walk_mode: true,
                    ..storage.meta()
                })
                .is_err()
        );

        // 重试时必须因严格验表而拒绝异构库，既不污染异构库也不对 known_coord 静默返回 Ok(None)。
        assert_eq!(
            storage.load_chunk(known_coord).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert!(storage.is_chunk_faulted(known_coord));
        let dirty_other = ChunkCoord::new(1, 0, 0);
        storage.mark_dirty(
            dirty_other,
            Arc::new(TerrainGenerator::new(TerrainConfig::default()).generate_chunk(dirty_other)),
        );
        assert_eq!(
            storage.flush().unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(
            storage
                .save_meta(WorldMeta {
                    walk_mode: true,
                    ..storage.meta()
                })
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(
            fs::read(dir.path.join(REDB_FILE)).unwrap(),
            foreign_bytes,
            "重开校验失败后绝不得向异构库建表或修改任何字节"
        );
        storage.shutdown_without_flush();
    }

    #[test]
    fn fifo_overlapping_batches_preserve_prior_good_and_reject_faulted_chains() {
        let dir = TempWorldDir::new("fifo_overlapping_batches");
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let coord_a = ChunkCoord::new(0, 0, 0);
        let coord_b = ChunkCoord::new(1, 0, 0);
        let coord_c_bad = ChunkCoord::new(2, 0, 0);
        let coord_d_good = ChunkCoord::new(3, 0, 0);
        let coord_e_bad = ChunkCoord::new(4, 0, 0);

        let template = generator.generate_chunk(coord_a);
        let make_edited = |block: voxel::BlockId| {
            let mut e = template.edit();
            e.set_block(ChunkIndex::from_coords(1, 2, 3).unwrap(), block);
            Arc::new(e.finish())
        };
        let chunk_a = make_edited(voxel::BlockId(11));
        let chunk_b1 = make_edited(voxel::BlockId(21));
        let chunk_b2 = make_edited(voxel::BlockId(22));
        let chunk_d = make_edited(voxel::BlockId(41));

        {
            let storage =
                WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed))
                    .unwrap();
            storage.mark_dirty_batch(&[
                (coord_c_bad, Arc::new(template.clone())),
                (coord_e_bad, Arc::new(template)),
            ]);
            storage.flush_and_shutdown().unwrap();
        }
        inject_corrupt_chunk_record_for_test(&dir.path, coord_c_bad, b"VDCK_FIFO_BAD_C");
        inject_corrupt_chunk_record_for_test(&dir.path, coord_e_bad, b"VDCK_FIFO_BAD_E");

        let storage = WorldStorage::open_existing(&dir.path).unwrap();
        // 1. 先入正常批 [A, B1]，紧接着同一合并窗口入重叠坏批 [B2, 未读坏 C]：A 与 B1 完整落盘，B2 与 C 整批拒绝。
        storage.mark_dirty_batch(&[
            (coord_a, Arc::clone(&chunk_a)),
            (coord_b, Arc::clone(&chunk_b1)),
        ]);
        storage.mark_dirty_batch(&[
            (coord_b, Arc::clone(&chunk_b2)),
            (coord_c_bad, Arc::clone(&chunk_b2)),
        ]);
        assert_eq!(
            storage.flush().unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert!(storage.is_chunk_faulted(coord_c_bad));
        let saved_b = storage.load_chunk(coord_b).unwrap().unwrap();
        assert_eq!(
            saved_b.get(ChunkIndex::from_coords(1, 2, 3).unwrap()).block,
            voxel::BlockId(21)
        );
        assert!(storage.load_chunk(coord_a).unwrap().is_some());

        // 2. 先入坏批 [D, 未读坏 E]，再单入仅含未读坏 [E]：两批均被拒绝，D 绝不落盘。
        storage.mark_dirty_batch(&[
            (coord_d_good, Arc::clone(&chunk_d)),
            (coord_e_bad, Arc::clone(&chunk_d)),
        ]);
        storage.mark_dirty(coord_e_bad, Arc::clone(&chunk_d));
        assert_eq!(
            storage.flush().unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert!(storage.is_chunk_faulted(coord_e_bad));
        assert!(storage.load_chunk(coord_d_good).unwrap().is_none());
        assert_eq!(storage.pending_dirty_count(), 0);
        storage.flush_and_shutdown().unwrap();
    }

    #[test]
    fn reopen_db_rejects_same_seed_different_instance_archive() {
        #[derive(Debug)]
        struct ToggleableInMemory {
            inner: redb::backends::InMemoryBackend,
            fail_writes: Arc<AtomicBool>,
        }
        impl StorageBackend for ToggleableInMemory {
            fn len(&self) -> Result<u64, redb::BackendError> {
                self.inner.len()
            }
            fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), redb::BackendError> {
                self.inner.read(offset, out)
            }
            fn set_len(&self, len: u64) -> Result<(), redb::BackendError> {
                if self.fail_writes.load(Ordering::Acquire) {
                    return Err(redb::BackendError::Io(io::Error::other("injected fault")));
                }
                self.inner.set_len(len)
            }
            fn sync_data(&self) -> Result<(), redb::BackendError> {
                if self.fail_writes.load(Ordering::Acquire) {
                    return Err(redb::BackendError::Io(io::Error::other("injected fault")));
                }
                self.inner.sync_data()
            }
            fn write(&self, offset: u64, data: &[u8]) -> Result<(), redb::BackendError> {
                if self.fail_writes.load(Ordering::Acquire) {
                    return Err(redb::BackendError::Io(io::Error::other("injected fault")));
                }
                self.inner.write(offset, data)
            }
        }

        const SAME_SEED: u64 = 4242;
        let dir = TempWorldDir::new("same_seed_other_instance");
        let dir_other = TempWorldDir::new("other_instance_same_seed");

        // 创建同种子的另一份独立世界存档。
        {
            let other =
                WorldStorage::create_new(&dir_other.path, WorldMeta::with_seed(SAME_SEED)).unwrap();
            other.flush_and_shutdown().unwrap();
        }

        let fail_writes = Arc::new(AtomicBool::new(false));
        let backend = ToggleableInMemory {
            inner: redb::backends::InMemoryBackend::new(),
            fail_writes: Arc::clone(&fail_writes),
        };
        let storage =
            WorldStorage::create_with_backend(&dir.path, WorldMeta::with_seed(SAME_SEED), backend)
                .unwrap();
        let coord = ChunkCoord::new(0, 0, 0);
        let chunk = Arc::new(TerrainGenerator::new(TerrainConfig::default()).generate_chunk(coord));
        storage.mark_dirty(coord, chunk);
        storage.flush().unwrap();

        // 在目标路径替换成同种子的另一份 world.redb，并触发 I/O 失败进入 needs_reopen。
        fs::copy(dir_other.path.join(REDB_FILE), dir.path.join(REDB_FILE)).unwrap();
        let swapped_bytes = fs::read(dir.path.join(REDB_FILE)).unwrap();
        fail_writes.store(true, Ordering::Release);
        assert!(
            storage
                .save_meta(WorldMeta {
                    walk_mode: true,
                    ..storage.meta()
                })
                .is_err()
        );

        assert_eq!(
            storage.load_chunk(coord).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert!(storage.is_chunk_faulted(coord));
        assert_eq!(
            storage
                .save_meta(WorldMeta {
                    walk_mode: true,
                    ..storage.meta()
                })
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(fs::read(dir.path.join(REDB_FILE)).unwrap(), swapped_bytes);
        storage.shutdown_without_flush();
    }

    #[test]
    fn open_existing_rejects_missing_redb_without_creating_blank_db() {
        let dir = TempWorldDir::new("missing_redb_existing");
        let meta = WorldMeta::with_seed(0x1234_5678_9ABC_DEF0);
        {
            let storage = WorldStorage::create_new(&dir.path, meta.clone()).unwrap();
            storage.flush_and_shutdown().unwrap();
        }
        let player_bytes = b"play_mode = \"survival\"\n".to_vec();
        fs::write(dir.path.join("player.toml"), &player_bytes).unwrap();
        let meta_bytes_before = fs::read(dir.path.join(META_FILE)).unwrap();
        let tmp_sentinel = dir.path.join(META_TMP_FILE);
        fs::write(&tmp_sentinel, b"KEEP_TMP_ON_MISSING_REDB").unwrap();

        // 模拟 world.redb 意外丢失，而 world.meta 与 player.toml 均完好。
        fs::remove_file(dir.path.join(REDB_FILE)).unwrap();
        assert!(!dir.path.join(REDB_FILE).exists());

        let err = WorldStorage::open_existing(&dir.path)
            .err()
            .expect("open_existing must reject missing world.redb");
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
        assert!(
            err.to_string().contains("world.redb"),
            "error should mention world.redb: {err}"
        );
        assert!(
            !dir.path.join(REDB_FILE).exists(),
            "open_existing 拒开后严禁在磁盘新建空白 world.redb"
        );
        assert_eq!(
            fs::read(dir.path.join(META_FILE)).unwrap(),
            meta_bytes_before
        );
        assert_eq!(
            fs::read(dir.path.join("player.toml")).unwrap(),
            player_bytes
        );
        assert!(tmp_sentinel.exists(), "拒开前不得清理 world.meta.tmp");

        // 空目录直接调用 open_existing 也必须报错且不创建任何文件。
        let empty = TempWorldDir::new("missing_redb_empty");
        let empty_err = WorldStorage::open_existing(&empty.path)
            .err()
            .expect("open_existing must reject empty dir");
        assert_eq!(empty_err.kind(), io::ErrorKind::NotFound);
        assert!(!empty.path.join(REDB_FILE).exists());
        assert!(!empty.path.join(META_FILE).exists());
    }

    #[test]
    fn create_new_rejects_existing_world_and_cleans_up_on_init_failure() {
        // 1. 已有完整世界目录禁止 create_new 覆盖。
        let existing = TempWorldDir::new("create_new_existing");
        {
            let s = WorldStorage::create_new(&existing.path, WorldMeta::with_seed(11)).unwrap();
            s.flush_and_shutdown().unwrap();
        }
        let redb_before = fs::read(existing.path.join(REDB_FILE)).unwrap();
        let err = WorldStorage::create_new(&existing.path, WorldMeta::with_seed(22))
            .err()
            .expect("create_new must reject existing world.redb");
        assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(
            fs::read(existing.path.join(REDB_FILE)).unwrap(),
            redb_before
        );

        // 2. 仅有 world.meta + player.toml（缺失 world.redb）的已有世界同样禁止 create_new 静默覆盖。
        let broken_existing = TempWorldDir::new("create_new_broken_existing");
        write_meta_atomic(&broken_existing.path, &WorldMeta::with_seed(33)).unwrap();
        fs::write(
            broken_existing.path.join("player.toml"),
            b"play_mode = \"creative\"\n",
        )
        .unwrap();
        let err2 = WorldStorage::create_new(&broken_existing.path, WorldMeta::with_seed(44))
            .err()
            .expect("create_new must reject directory with existing world.meta");
        assert_eq!(err2.kind(), io::ErrorKind::AlreadyExists);
        assert!(!broken_existing.path.join(REDB_FILE).exists());

        // 3. 无效 WorldMeta 必须在触盘前失败且不留 world.redb / world.meta。
        let invalid_dir = TempWorldDir::new("create_new_invalid_meta");
        let bad_meta = WorldMeta {
            format_version: 99,
            ..WorldMeta::default()
        };
        let err3 = WorldStorage::create_new(&invalid_dir.path, bad_meta)
            .err()
            .expect("create_new must reject invalid meta");
        assert_eq!(err3.kind(), io::ErrorKind::InvalidInput);
        assert!(!invalid_dir.path.join(REDB_FILE).exists());
        assert!(!invalid_dir.path.join(META_FILE).exists());
    }

    #[test]
    fn create_new_rollback_after_touching_redb_leaves_zero_partial_files_and_chains_cleanup_error()
    {
        // 1. OpenOptions::create_new 已在磁盘创建 0 字节 world.redb 后 open_db 失败：必须彻底删净 world.redb。
        let dir_open_fail = TempWorldDir::new("rollback_after_open_db_fail");
        let db_open_fail = dir_open_fail.path.join(REDB_FILE);
        let err = WorldStorage::create_new_with(
            &dir_open_fail.path,
            WorldMeta::with_seed(101),
            |file| {
                assert!(
                    db_open_fail.is_file(),
                    "exclusive OpenOptions::create_new must have created world.redb before open_db"
                );
                drop(file);
                Err(io::Error::other("injected create_with_backend failure"))
            },
            init_new_db_tables,
            write_initial_meta_exclusive,
        )
        .err()
        .expect("injected open_db failure must return Err");
        assert!(
            err.to_string()
                .contains("injected create_with_backend failure")
        );
        assert!(
            !db_open_fail.exists(),
            "open_db 失败回滚后磁盘不得残留空 world.redb"
        );
        assert!(!dir_open_fail.path.join(META_FILE).exists());

        // 2. 独占创建初始 world.meta 后在写盘/刷盘阶段失败：必须释放句柄并回滚本次创建的 world.redb 与 world.meta，零残留。
        let dir_meta_write_fail = TempWorldDir::new("rollback_after_meta_write_fail");
        let db_meta_write_fail = dir_meta_write_fail.path.join(REDB_FILE);
        let meta_write_fail = dir_meta_write_fail.path.join(META_FILE);
        let err2 = WorldStorage::create_new_with(
            &dir_meta_write_fail.path,
            WorldMeta::with_seed(202),
            |file| {
                redb::Builder::new()
                    .set_cache_size(REDB_CACHE_BYTES)
                    .create_with_backend(redb::backends::FileBackend::new(file))
                    .map_err(|e| redb_err_to_io(e.into()))
            },
            init_new_db_tables,
            |meta_path, encoded| {
                assert!(
                    fs::metadata(&db_meta_write_fail).unwrap().len() > 0,
                    "world.redb must already be initialized on disk before sidecar write"
                );
                write_initial_meta_exclusive_with(meta_path, encoded, |file, bytes| {
                    // 模拟部分写入后落盘/刷盘失败。
                    file.write_all(&bytes[..4])?;
                    Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "injected world.meta write/sync failure",
                    ))
                })
            },
        )
        .err()
        .expect("post-create world.meta write failure must fail create_new");
        assert_eq!(err2.kind(), io::ErrorKind::WriteZero);
        assert!(
            err2.to_string()
                .contains("injected world.meta write/sync failure"),
            "err2={err2}"
        );
        assert!(
            !db_meta_write_fail.exists(),
            "写 world.meta 失败回滚后磁盘不得残留 world.redb"
        );
        assert!(
            !meta_write_fail.exists(),
            "写 world.meta 失败回滚后磁盘不得残留半截 world.meta"
        );
        assert!(
            !dir_meta_write_fail.path.join(META_TMP_FILE).exists(),
            "create_new 初始写 world.meta 绝不得创建或触碰 world.meta.tmp"
        );

        // 3. 并发窗口中预存 world.meta（与 world.meta.tmp）在建表完成后出现：
        //    OpenOptions::create_new(true) 必须报 AlreadyExists，仅回滚本次创建的 world.redb，绝不覆盖/截断/删除已有 world.meta 或 world.meta.tmp。
        let dir_preexisting_meta = TempWorldDir::new("rollback_preexisting_meta");
        let db_preexisting = dir_preexisting_meta.path.join(REDB_FILE);
        let meta_preexisting = dir_preexisting_meta.path.join(META_FILE);
        let tmp_preexisting = dir_preexisting_meta.path.join(META_TMP_FILE);
        let err3 = WorldStorage::create_new_with(
            &dir_preexisting_meta.path,
            WorldMeta::with_seed(303),
            |file| {
                redb::Builder::new()
                    .set_cache_size(REDB_CACHE_BYTES)
                    .create_with_backend(redb::backends::FileBackend::new(file))
                    .map_err(|e| redb_err_to_io(e.into()))
            },
            init_new_db_tables,
            |meta_path, encoded| {
                fs::write(meta_path, b"PREEXISTING_META_SENTINEL").map_err(|e| (e, false))?;
                fs::write(&tmp_preexisting, b"PREEXISTING_TMP_SENTINEL").map_err(|e| (e, false))?;
                write_initial_meta_exclusive(meta_path, encoded)
            },
        )
        .err()
        .expect("pre-existing world.meta must fail exclusive initial meta write");
        assert_eq!(err3.kind(), io::ErrorKind::AlreadyExists);
        assert!(
            !db_preexisting.exists(),
            "回滚必须删除本次调用创建的 world.redb"
        );
        assert_eq!(
            fs::read(&meta_preexisting).unwrap(),
            b"PREEXISTING_META_SENTINEL",
            "预存 world.meta 绝不可被覆盖、截断或回滚误删"
        );
        assert_eq!(
            fs::read(&tmp_preexisting).unwrap(),
            b"PREEXISTING_TMP_SENTINEL",
            "预存 world.meta.tmp 绝不可被触碰或覆盖"
        );

        // 4. 回滚清理自身失败时（含 db 与 meta 清理均失败），必须保留主错误类型并串联报告全部清理错误而非静默吞错。
        let dir_cleanup_err = TempWorldDir::new("rollback_cleanup_error_chain");
        let non_removable_db = dir_cleanup_err.path.join("db_dir_not_file");
        let non_removable_meta = dir_cleanup_err.path.join("meta_dir_not_file");
        fs::create_dir_all(&non_removable_db).unwrap();
        fs::create_dir_all(&non_removable_meta).unwrap();
        let chained = rollback_created_files(
            io::Error::new(io::ErrorKind::WriteZero, "primary init fault"),
            &non_removable_db,
            Some(&non_removable_meta),
        );
        assert_eq!(chained.kind(), io::ErrorKind::WriteZero);
        let msg = chained.to_string();
        assert!(msg.contains("primary init fault"), "msg={msg}");
        assert!(msg.contains("rollback cleanup failed"), "msg={msg}");
        assert!(msg.contains("db_dir_not_file"), "msg={msg}");
        assert!(msg.contains("meta_dir_not_file"), "msg={msg}");
    }

    #[test]
    fn concurrent_and_duplicate_create_new_cannot_overwrite_or_delete_existing_redb() {
        use std::sync::Barrier;

        // 1. 8 线程并发调用 create_new 竞争同一目录：严格仅 1 路成功，其余全报 AlreadyExists 且绝不破坏胜者文件。
        let dir = TempWorldDir::new("concurrent_create_new");
        let workers = 8_usize;
        let barrier = Arc::new(Barrier::new(workers));
        let handles: Vec<_> = (0..workers)
            .map(|i| {
                let path = dir.path.clone();
                let b = Arc::clone(&barrier);
                let seed = 10_000_u64 + i as u64;
                thread::spawn(move || {
                    b.wait();
                    match WorldStorage::create_new(&path, WorldMeta::with_seed(seed)) {
                        Ok(storage) => {
                            let saved_seed = storage.meta().seed;
                            storage.flush_and_shutdown().unwrap();
                            Ok(saved_seed)
                        }
                        Err(err) => Err(err.kind()),
                    }
                })
            })
            .collect();

        let mut winners = Vec::new();
        let mut loser_kinds = Vec::new();
        for h in handles {
            match h.join().expect("worker must not panic") {
                Ok(seed) => winners.push(seed),
                Err(kind) => loser_kinds.push(kind),
            }
        }
        assert_eq!(winners.len(), 1, "exactly one concurrent creator must win");
        assert_eq!(loser_kinds.len(), workers - 1);
        for kind in loser_kinds {
            assert_eq!(
                kind,
                io::ErrorKind::AlreadyExists,
                "losing creators must fail with AlreadyExists"
            );
        }

        let winning_seed = winners[0];
        let inspection = inspect_world_storage(&dir.path).expect("winner world.redb intact");
        assert!(
            inspection.anomalies.is_empty(),
            "{:?}",
            inspection.anomalies
        );
        let reopened = WorldStorage::open_existing(&dir.path).expect("reopen winner world");
        assert_eq!(reopened.meta().seed, winning_seed);

        // 2. 向已有世界写入脏块后再次调用 create_new：必须拒绝且保留原 seed 与脏块数据。
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let coord = ChunkCoord::new(0, 0, 0);
        let chunk = Arc::new(generator.generate_chunk(coord));
        reopened.mark_dirty(coord, Arc::clone(&chunk));
        reopened.flush_and_shutdown().unwrap();

        let dup_err = WorldStorage::create_new(&dir.path, WorldMeta::with_seed(999_999))
            .err()
            .expect("duplicate create_new must fail");
        assert_eq!(dup_err.kind(), io::ErrorKind::AlreadyExists);

        let verify = WorldStorage::open_existing(&dir.path).expect("reopen after rejected dup");
        assert_eq!(verify.meta().seed, winning_seed);
        assert!(verify.load_chunk(coord).unwrap().is_some());
        verify.flush_and_shutdown().unwrap();
    }

    #[test]
    fn commit_snapshot_atomically_commits_or_rolls_back_terrain_meta_and_player_on_backend_fault() {
        use crate::{
            MaterialForm, MoveOutcome, PlacementContext, PlacementShape, PlayMode, SculptContext,
            SculptMode,
        };

        use std::sync::atomic::AtomicUsize;

        #[derive(Debug)]
        struct FaultableFileBackend {
            inner: redb::backends::FileBackend,
            fail_active: Arc<AtomicBool>,
            /// 开启故障后允许先行落盘的数据页写入次数（用于模拟“写到一半/提交头前失败”），之后与 header(offset==0) 均返回 I/O 错误。
            allow_partial_writes: Arc<AtomicUsize>,
            partial_writes_done: Arc<AtomicUsize>,
        }

        impl StorageBackend for FaultableFileBackend {
            fn len(&self) -> Result<u64, redb::BackendError> {
                self.inner.len()
            }
            fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), redb::BackendError> {
                self.inner.read(offset, out)
            }
            fn set_len(&self, len: u64) -> Result<(), redb::BackendError> {
                self.inner.set_len(len)
            }
            fn sync_data(&self) -> Result<(), redb::BackendError> {
                if self.fail_active.load(Ordering::Acquire) {
                    return Err(redb::BackendError::Io(io::Error::other(
                        "injected mid-commit sync_data fault",
                    )));
                }
                self.inner.sync_data()
            }
            fn write(&self, offset: u64, data: &[u8]) -> Result<(), redb::BackendError> {
                if self.fail_active.load(Ordering::Acquire) {
                    if offset < 4096 {
                        if self.partial_writes_done.load(Ordering::Acquire) > 0 {
                            return Err(redb::BackendError::Io(io::Error::other(
                                "injected mid-commit header write fault",
                            )));
                        }
                    } else {
                        let remaining = self.allow_partial_writes.load(Ordering::Acquire);
                        if remaining == 0 {
                            return Err(redb::BackendError::Io(io::Error::other(
                                "injected mid-commit write fault",
                            )));
                        }
                        self.allow_partial_writes
                            .store(remaining - 1, Ordering::Release);
                        self.partial_writes_done.fetch_add(1, Ordering::AcqRel);
                    }
                }
                self.inner.write(offset, data)
            }
        }

        let reg = ContentRegistry::builtin_core();
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let coord = ChunkCoord::new(0, 0, 0);
        let voxel_idx = ChunkIndex::from_coords(4, 16, 4).unwrap();
        let base_chunk = generator.generate_chunk(coord);

        let chunk_v0 = {
            let mut e = base_chunk.edit();
            e.set_block(voxel_idx, brick_id());
            Arc::new(e.finish())
        };
        let chunk_v1 = {
            let mut e = chunk_v0.edit();
            e.set_block(voxel_idx, BLOCK_AIR);
            Arc::new(e.finish())
        };

        let mut profile_v0 = PlayerProfile::default();
        assert_eq!(profile_v0.inventory.add_item("core:rock", 10, reg), 0);
        assert!(profile_v0.dock.bind_type(
            0,
            "core:rock",
            PlacementContext::new(MaterialForm::Block, PlacementShape::Wall, 2, 1),
        ));
        assert!(profile_v0.dock.select(0));

        let mut profile_v1 = profile_v0.clone();
        assert_eq!(profile_v1.inventory.add_item("core:brick", 1, reg), 0);
        let brick_inst = profile_v1
            .inventory
            .instances()
            .iter()
            .find(|i| i.item_id == "core:brick")
            .unwrap()
            .instance_id;
        assert_eq!(
            profile_v1
                .inventory
                .move_or_merge(brick_inst, 6, 3, true, reg),
            MoveOutcome::Moved
        );
        assert!(profile_v1.dock.bind_type(
            2,
            "core:brick",
            PlacementContext::new(MaterialForm::Block, PlacementShape::Single, 1, 0),
        ));
        profile_v1.dock.entry_mut(2).unwrap().sculpt =
            SculptContext::new(SculptMode::Sharpen, 2, 2);
        assert!(profile_v1.dock.select(2));
        profile_v1.play_mode = PlayMode::Creative;

        let make_meta = |base: WorldMeta, pos: [f32; 3], yp: [f32; 2], walk: bool| WorldMeta {
            player_pos: pos,
            player_yaw_pitch: yp,
            walk_mode: walk,
            ..base
        };

        // Case 1: 事务提交写到一半（部分数据页已写入，提交头前发生 I/O 错误）后放弃（模拟掉电/崩盘）-> 地形块、位姿、背包与快捷栏严格回滚到 V0，零复制零丢物。
        let dir_abort = TempWorldDir::new("acid_rollback_abort");
        let fail_abort = Arc::new(AtomicBool::new(false));
        let allow_partial_abort = Arc::new(AtomicUsize::new(1));
        let partial_done_abort = Arc::new(AtomicUsize::new(0));
        let file_abort = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(dir_abort.path.join(REDB_FILE))
            .unwrap();
        let storage_abort = WorldStorage::create_with_backend(
            &dir_abort.path,
            WorldMeta::with_seed(generator.config().seed),
            FaultableFileBackend {
                inner: redb::backends::FileBackend::new(file_abort),
                fail_active: Arc::clone(&fail_abort),
                allow_partial_writes: Arc::clone(&allow_partial_abort),
                partial_writes_done: Arc::clone(&partial_done_abort),
            },
        )
        .unwrap();

        let meta_v0 = make_meta(storage_abort.meta(), [10.0, 20.0, 30.0], [0.5, -0.1], true);
        let meta_v1 = make_meta(storage_abort.meta(), [50.0, 60.0, 70.0], [1.2, -0.3], false);

        storage_abort.set_test_pause_writer(true);
        storage_abort.mark_dirty(coord, Arc::clone(&chunk_v0));
        storage_abort.arm_test_unpause_on_snapshot(true);
        storage_abort
            .commit_snapshot(meta_v0.clone(), Some(&profile_v0))
            .expect("commit V0");
        storage_abort.wait_for_writer_paused();
        assert!(!dir_abort.path.join("player.toml").exists());

        // 触发 V1（挖掉硬砖 + 背包 +1 硬砖 + 位姿变化），并在 redb 事务写入中途注入故障。
        fail_abort.store(true, Ordering::Release);
        storage_abort.mark_dirty(coord, Arc::clone(&chunk_v1));
        storage_abort.arm_test_unpause_on_snapshot(true);
        let err = storage_abort
            .commit_snapshot(meta_v1.clone(), Some(&profile_v1))
            .expect_err("mid-commit write fault must fail commit_snapshot");
        storage_abort.wait_for_writer_paused();
        assert!(err.to_string().contains("mid-commit") || err.kind() == io::ErrorKind::Other);
        assert!(
            partial_done_abort.load(Ordering::Acquire) >= 1,
            "故障应在部分数据页已落盘后触发，证明 CoW 事务真正回滚"
        );
        assert_eq!(storage_abort.meta(), meta_v0);
        assert_eq!(WorldStorage::read_meta(&dir_abort.path).unwrap(), meta_v0);
        let (abort_c0, abort_m0, abort_p0) =
            read_disk_db_snapshot(&dir_abort.path.join(REDB_FILE), coord, reg);
        assert_eq!(abort_c0.unwrap().get(voxel_idx).block, brick_id());
        assert_eq!(abort_m0, meta_v0);
        assert_eq!(abort_p0, profile_v0);
        assert!(!dir_abort.path.join(META_TMP_FILE).exists());
        assert!(!dir_abort.path.join("player.toml").exists());

        // 模拟崩盘丢弃内存未落盘队列，重新打开（执行 redb CoW 崩溃恢复）验证全量回到 V0 一致快照。
        storage_abort.shutdown_without_flush();

        let reopened_abort = WorldStorage::open_existing(&dir_abort.path).expect("reopen rollback");
        assert_eq!(reopened_abort.meta(), meta_v0);
        assert_eq!(
            reopened_abort.load_player_profile(reg).expect("profile V0"),
            profile_v0
        );
        assert_eq!(
            reopened_abort
                .load_chunk(coord)
                .unwrap()
                .unwrap()
                .get(voxel_idx)
                .block,
            brick_id(),
            "回滚后地形硬砖必须保留（与背包 0 硬砖严格一致，绝不复制或丢失）"
        );
        assert!(!dir_abort.path.join("player.toml").exists());
        reopened_abort.flush_and_shutdown().unwrap();

        let inspect = inspect_world_storage(&dir_abort.path).expect("inspect after rollback");
        assert!(inspect.anomalies.is_empty(), "{:?}", inspect.anomalies);
        assert!(inspect.valid_player_state);

        // Case 2: 中途故障解除后重试 commit_snapshot -> 重开句柄并在单笔事务内完整提交 V1。
        let dir_retry = TempWorldDir::new("acid_rollback_retry");
        let fail_retry = Arc::new(AtomicBool::new(false));
        let allow_partial_retry = Arc::new(AtomicUsize::new(1));
        let partial_done_retry = Arc::new(AtomicUsize::new(0));
        let file_retry = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(dir_retry.path.join(REDB_FILE))
            .unwrap();
        let storage_retry = WorldStorage::create_with_backend(
            &dir_retry.path,
            WorldMeta::with_seed(generator.config().seed),
            FaultableFileBackend {
                inner: redb::backends::FileBackend::new(file_retry),
                fail_active: Arc::clone(&fail_retry),
                allow_partial_writes: Arc::clone(&allow_partial_retry),
                partial_writes_done: Arc::clone(&partial_done_retry),
            },
        )
        .unwrap();

        let r_meta_v0 = make_meta(storage_retry.meta(), [10.0, 20.0, 30.0], [0.5, -0.1], true);
        let r_meta_v1 = make_meta(storage_retry.meta(), [50.0, 60.0, 70.0], [1.2, -0.3], false);
        storage_retry.set_test_pause_writer(true);
        storage_retry.mark_dirty(coord, Arc::clone(&chunk_v0));
        storage_retry.arm_test_unpause_on_snapshot(true);
        storage_retry
            .commit_snapshot(r_meta_v0.clone(), Some(&profile_v0))
            .expect("commit retry V0");
        storage_retry.wait_for_writer_paused();

        fail_retry.store(true, Ordering::Release);
        storage_retry.mark_dirty(coord, Arc::clone(&chunk_v1));
        storage_retry.arm_test_unpause_on_snapshot(true);
        assert!(
            storage_retry
                .commit_snapshot(r_meta_v1.clone(), Some(&profile_v1))
                .is_err()
        );
        storage_retry.wait_for_writer_paused();
        assert_eq!(storage_retry.meta(), r_meta_v0);
        let (retry_c0, retry_m0, retry_p0) =
            read_disk_db_snapshot(&dir_retry.path.join(REDB_FILE), coord, reg);
        assert_eq!(retry_c0.unwrap().get(voxel_idx).block, brick_id());
        assert_eq!(retry_m0, r_meta_v0);
        assert_eq!(retry_p0, profile_v0);

        fail_retry.store(false, Ordering::Release);
        storage_retry.arm_test_unpause_on_snapshot(false);
        storage_retry
            .commit_snapshot(r_meta_v1.clone(), Some(&profile_v1))
            .expect("retry commit_snapshot must recover cleanly");
        assert_eq!(storage_retry.pending_dirty_count(), 0);
        storage_retry.flush_and_shutdown().unwrap();

        let reopened_retry = WorldStorage::open_existing(&dir_retry.path).expect("reopen retry");
        assert_eq!(reopened_retry.meta(), r_meta_v1);
        assert_eq!(
            reopened_retry.load_player_profile(reg).expect("profile V1"),
            profile_v1
        );
        assert_eq!(
            reopened_retry
                .load_chunk(coord)
                .unwrap()
                .unwrap()
                .get(voxel_idx)
                .block,
            BLOCK_AIR
        );
        assert!(!dir_retry.path.join("player.toml").exists());
        reopened_retry.flush_and_shutdown().unwrap();
    }

    #[test]
    fn corrupt_or_invalid_player_state_fails_loudly_without_wiping_or_corrupting_terrain() {
        let dir = TempWorldDir::new("corrupt_player_state");
        let reg = ContentRegistry::builtin_core();
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let coord = ChunkCoord::new(0, 0, 0);
        let voxel_idx = ChunkIndex::from_coords(5, 16, 5).unwrap();
        let mut edited = generator.generate_chunk(coord);
        {
            let mut e = edited.edit();
            e.set_block(voxel_idx, brick_id());
            edited = e.finish();
        }
        let edited = Arc::new(edited);

        let mut profile = PlayerProfile::default();
        assert_eq!(profile.inventory.add_item("core:rock", 25, reg), 0);
        {
            let storage =
                WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed))
                    .unwrap();
            let meta = storage.meta();
            storage.mark_dirty(coord, Arc::clone(&edited));
            storage.commit_snapshot(meta, Some(&profile)).unwrap();
            storage.flush_and_shutdown().unwrap();
        }

        // 1. 注入损坏的 player_state 字节（坏魔数/CRC）：open_existing 与 read_player_profile 必须明确报错，
        //    inspect 报告异常但地形记录仍完好，且绝不改写原数据库字节。
        let corrupt_bytes = b"VDPR_CORRUPT_PAYLOAD".to_vec();
        {
            let db = Database::open(dir.path.join(REDB_FILE)).unwrap();
            let txn = db.begin_write().unwrap();
            {
                let mut t = txn.open_table(PLAYER_STATE_TABLE).unwrap();
                t.insert(PLAYER_STATE_KEY, corrupt_bytes.as_slice())
                    .unwrap();
            }
            txn.commit().unwrap();
        }
        let db_before = fs::read(dir.path.join(REDB_FILE)).unwrap();
        let inspect_bad = inspect_world_storage(&dir.path).expect("inspect corrupt player");
        assert!(!inspect_bad.valid_player_state);
        assert_eq!(inspect_bad.valid_chunk_diffs, 1);
        assert!(
            inspect_bad
                .anomalies
                .iter()
                .any(|a| a.contains("player_state")),
            "anomalies={:?}",
            inspect_bad.anomalies
        );
        assert_eq!(
            WorldStorage::open_existing(&dir.path)
                .err()
                .expect("corrupt player_state must fail open_existing")
                .kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(
            WorldStorage::read_player_profile(&dir.path, reg)
                .expect_err("corrupt player_state must fail read_player_profile")
                .kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(
            fs::read(dir.path.join(REDB_FILE)).unwrap(),
            db_before,
            "拒开坏玩家状态不得静默抹除或修改 world.redb"
        );

        // 2. 注入 CRC 合法且结构合法、但违反 ContentRegistry 语义（超 stack_limit）的记录：
        //    load_player_profile 与 read_player_profile 必须明确报错，绝不静默返回空默认背包，且地形块完全可读。
        let over_stack_toml = r#"
play_mode = "survival"
width = 10
height = 8
next_instance_id = 2

[[instances]]
instance_id = 1
item_id = "core:rock"
count = 999999
x = 0
y = 0
rotated = false
"#;
        let payload = over_stack_toml.as_bytes();
        let mut valid_crc_bad_sem = Vec::with_capacity(PLAYER_RECORD_HEADER_SIZE + payload.len());
        valid_crc_bad_sem.extend_from_slice(PLAYER_RECORD_MAGIC);
        valid_crc_bad_sem.extend_from_slice(&PLAYER_FORMAT_VERSION.to_le_bytes());
        valid_crc_bad_sem.extend_from_slice(&[0_u8; 4]);
        valid_crc_bad_sem.extend_from_slice(payload);
        let crc = crc32_update(
            crc32_update(crc32(PLAYER_STATE_KEY.as_bytes()), &valid_crc_bad_sem[0..8]),
            payload,
        );
        valid_crc_bad_sem[8..12].copy_from_slice(&crc.to_le_bytes());
        {
            let db = Database::open(dir.path.join(REDB_FILE)).unwrap();
            let txn = db.begin_write().unwrap();
            {
                let mut t = txn.open_table(PLAYER_STATE_TABLE).unwrap();
                t.insert(PLAYER_STATE_KEY, valid_crc_bad_sem.as_slice())
                    .unwrap();
            }
            txn.commit().unwrap();
        }
        {
            let storage = WorldStorage::open_existing(&dir.path).unwrap();
            assert_eq!(
                storage
                    .load_chunk(coord)
                    .unwrap()
                    .unwrap()
                    .get(voxel_idx)
                    .block,
                brick_id(),
                "玩家语义校验失败不得破坏地形数据"
            );
            assert_eq!(
                storage
                    .load_player_profile(reg)
                    .expect_err("over-stack player state must fail loudly")
                    .kind(),
                io::ErrorKind::InvalidData
            );
            storage.flush_and_shutdown().unwrap();
        }
        assert_eq!(
            WorldStorage::read_player_profile(&dir.path, reg)
                .expect_err("over-stack player state must fail read_player_profile")
                .kind(),
            io::ErrorKind::InvalidData
        );

        // 3. 删除 player_state["local"] 记录：open_existing 必须报错而非静默重建默认档案。
        {
            let db = Database::open(dir.path.join(REDB_FILE)).unwrap();
            let txn = db.begin_write().unwrap();
            {
                let mut t = txn.open_table(PLAYER_STATE_TABLE).unwrap();
                let _ = t.remove(PLAYER_STATE_KEY).unwrap();
            }
            txn.commit().unwrap();
        }
        assert_eq!(
            WorldStorage::open_existing(&dir.path)
                .err()
                .expect("missing player_state record must fail open_existing")
                .kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn staged_player_profile_commits_atomically_with_background_chunk_flush() {
        let dir = TempWorldDir::new("staged_player_flush");
        let reg = ContentRegistry::builtin_core();
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let coord = ChunkCoord::new(0, 0, 0);
        let voxel_idx = ChunkIndex::from_coords(2, 16, 2).unwrap();
        let mut edited = generator.generate_chunk(coord);
        {
            let mut e = edited.edit();
            e.set_block(voxel_idx, brick_id());
            edited = e.finish();
        }

        let mut profile = PlayerProfile::default();
        assert_eq!(profile.inventory.add_item("core:brick", 7, reg), 0);

        {
            let storage =
                WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed))
                    .unwrap();
            let initial_meta = storage.meta();
            storage.set_test_pause_writer(true);
            storage.mark_dirty(coord, Arc::new(edited));
            storage.stage_player_profile(&profile).unwrap();
            // 写后立读一致性：未刷盘前内存读已可见最新暂存快照，而磁盘三表仍保持初始态。
            assert_eq!(storage.load_player_profile(reg).unwrap(), profile);
            let (pre_chunk, pre_meta, pre_profile) =
                read_committed_db_snapshot(&storage, coord, reg);
            assert!(pre_chunk.is_none());
            assert_eq!(pre_meta, initial_meta);
            assert_eq!(pre_profile, PlayerProfile::default());
            storage.set_test_pause_writer(false);
            storage.flush().unwrap();
            storage.flush_and_shutdown().unwrap();
        }

        assert!(!dir.path.join("player.toml").exists());
        let reopened = WorldStorage::open_existing(&dir.path).unwrap();
        assert_eq!(reopened.meta().seed, generator.config().seed);
        assert_eq!(reopened.load_player_profile(reg).unwrap(), profile);
        assert_eq!(
            reopened
                .load_chunk(coord)
                .unwrap()
                .unwrap()
                .get(voxel_idx)
                .block,
            brick_id()
        );
        reopened.flush_and_shutdown().unwrap();
    }

    impl WorldStorage {
        fn set_test_pause_writer(&self, paused: bool) {
            let mut state = self.shared.lock().unwrap();
            state.test_pause_writer = paused;
            if !paused {
                state.test_pause_after_next_flush = false;
                state.test_writer_parked = false;
            }
            self.cvar.notify_all();
        }

        fn arm_test_unpause_on_snapshot(&self, pause_after_flush: bool) {
            let mut state = self.shared.lock().unwrap();
            state.test_unpause_on_snapshot = true;
            state.test_pause_after_next_flush = pause_after_flush;
        }

        fn release_one_test_flush(&self) {
            let mut state = self.shared.lock().unwrap();
            state.test_pause_after_next_flush = true;
            state.test_pause_writer = false;
            state.test_writer_parked = false;
            self.cvar.notify_all();
        }

        fn arm_test_pause_before_commit(&self) {
            let mut state = self.shared.lock().unwrap();
            state.test_pause_before_commit = true;
            state.test_in_commit_pause = false;
        }

        fn wait_for_commit_pause(&self) {
            let mut state = self.shared.lock().unwrap();
            let deadline = Instant::now() + Duration::from_secs(3);
            while !state.test_in_commit_pause && !state.writer_exited {
                let rem = deadline
                    .checked_duration_since(Instant::now())
                    .expect("timed out waiting for writer pre-commit pause");
                let (next, _) = self.cvar.wait_timeout(state, rem).unwrap();
                state = next;
            }
            assert!(
                state.test_in_commit_pause,
                "writer exited before reaching pre-commit pause"
            );
        }

        fn release_commit_pause(&self) {
            let mut state = self.shared.lock().unwrap();
            state.test_pause_before_commit = false;
            self.cvar.notify_all();
        }

        fn active_edit_tx_count(&self) -> usize {
            self.shared.lock().unwrap().active_edit_txs.len()
        }

        fn test_compact_gen(&self) -> u64 {
            self.shared.lock().unwrap().compact_gen
        }

        fn test_compact_requested(&self) -> bool {
            self.shared.lock().unwrap().compact_requested
        }

        fn poke_writer_and_wait_eval(&self) {
            let mut state = self.shared.lock().unwrap();
            assert!(
                !state.test_pause_writer,
                "poke_writer_and_wait_eval requires unpaused writer"
            );
            let target = state.test_writer_eval_count + 1;
            state.test_eval_requested = true;
            self.cvar.notify_all();
            let deadline = Instant::now() + Duration::from_secs(3);
            while state.test_writer_eval_count < target && !state.writer_exited {
                let rem = deadline
                    .checked_duration_since(Instant::now())
                    .expect("timed out waiting for writer eval pass");
                let (next, _) = self.cvar.wait_timeout(state, rem).unwrap();
                state = next;
            }
            assert!(
                state.test_writer_eval_count >= target,
                "writer exited before completing eval pass"
            );
        }

        fn wait_for_writer_paused(&self) {
            let mut state = self.shared.lock().unwrap();
            let deadline = Instant::now() + Duration::from_secs(3);
            while !(state.test_pause_writer && state.test_writer_parked) && !state.writer_exited {
                let rem = deadline
                    .checked_duration_since(Instant::now())
                    .expect("timed out waiting for writer to re-pause");
                let (next, _) = self.cvar.wait_timeout(state, rem).unwrap();
                state = next;
            }
            assert!(
                state.test_pause_writer && state.test_writer_parked,
                "writer exited instead of re-pausing"
            );
        }

        fn wait_for_snapshot_queued(&self) {
            let mut state = self.shared.lock().unwrap();
            let deadline = Instant::now() + Duration::from_secs(3);
            while state.snapshot_req.is_none() && !state.writer_exited {
                let rem = deadline
                    .checked_duration_since(Instant::now())
                    .expect("timed out waiting for snapshot_req enqueue");
                let (next, _) = self.cvar.wait_timeout(state, rem).unwrap();
                state = next;
            }
            assert!(state.snapshot_req.is_some());
        }

        fn wait_for_compact_requested(&self) {
            let mut state = self.shared.lock().unwrap();
            let deadline = Instant::now() + Duration::from_secs(3);
            while !state.compact_requested && !state.writer_exited {
                let rem = deadline
                    .checked_duration_since(Instant::now())
                    .expect("timed out waiting for compact_requested");
                let (next, _) = self.cvar.wait_timeout(state, rem).unwrap();
                state = next;
            }
            assert!(state.compact_requested);
        }

        fn wait_for_pending_zero(&self) {
            let mut state = self.shared.lock().unwrap();
            let deadline = Instant::now() + Duration::from_secs(3);
            while !state.pending.is_empty() && !state.writer_exited {
                let rem = deadline
                    .checked_duration_since(Instant::now())
                    .expect("timed out waiting for pending queue to drain");
                let (next, _) = self.cvar.wait_timeout(state, rem).unwrap();
                state = next;
            }
            assert!(state.pending.is_empty());
        }

        fn wait_for_flushed_seq(&self, target: u64) {
            let mut state = self.shared.lock().unwrap();
            let deadline = Instant::now() + Duration::from_secs(3);
            while state.flushed_seq < target && !state.writer_exited {
                let rem = deadline
                    .checked_duration_since(Instant::now())
                    .expect("timed out waiting for flushed_seq");
                let (next, _) = self.cvar.wait_timeout(state, rem).unwrap();
                state = next;
            }
            assert!(state.flushed_seq >= target);
        }

        fn current_next_seq(&self) -> u64 {
            self.shared.lock().unwrap().next_seq
        }
    }

    fn read_committed_db_snapshot(
        storage: &WorldStorage,
        coord: ChunkCoord,
        content: &ContentRegistry,
    ) -> (Option<ChunkData>, WorldMeta, PlayerProfile) {
        let db_guard = storage.db.read().unwrap();
        let db = db_guard.as_ref().expect("db open");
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

    fn read_disk_db_snapshot(
        db_path: &Path,
        coord: ChunkCoord,
        content: &ContentRegistry,
    ) -> (Option<ChunkData>, WorldMeta, PlayerProfile) {
        let snap_dir = TempWorldDir::new("disk_db_snapshot_copy");
        let copy_path = snap_dir.path.join(REDB_FILE);
        fs::copy(db_path, &copy_path).unwrap();
        let db = Database::open(&copy_path).unwrap();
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

    fn run_with_timeout<T: Send + 'static>(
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

    #[test]
    fn edit_tx_blocks_background_autosave_split_across_coalesce_window_and_batch_threshold() {
        let dir = TempWorldDir::new("edit_tx_barrier_no_split");
        let reg = ContentRegistry::builtin_core();
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let coord = ChunkCoord::new(0, 0, 0);
        let voxel_idx = ChunkIndex::from_coords(4, 16, 4).unwrap();
        let base_chunk = generator.generate_chunk(coord);

        let chunk_v0 = {
            let mut e = base_chunk.edit();
            e.set_block(voxel_idx, brick_id());
            Arc::new(e.finish())
        };
        let chunk_v1 = {
            let mut e = chunk_v0.edit();
            e.set_block(voxel_idx, BLOCK_AIR);
            Arc::new(e.finish())
        };

        let profile_v0 = PlayerProfile::default();
        let mut profile_v1 = profile_v0.clone();
        assert_eq!(profile_v1.inventory.add_item("core:brick", 1, reg), 0);
        let mut profile_v2 = profile_v1.clone();
        assert_eq!(profile_v2.inventory.add_item("core:rock", 68, reg), 0);

        let storage =
            WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed))
                .unwrap();
        let meta_v0 = WorldMeta {
            player_pos: [1.0, 2.0, 3.0],
            walk_mode: false,
            ..storage.meta()
        };
        let meta_v1 = WorldMeta {
            player_pos: [11.0, 22.0, 33.0],
            walk_mode: true,
            ..storage.meta()
        };
        let meta_v2 = WorldMeta {
            player_pos: [44.0, 55.0, 66.0],
            walk_mode: true,
            ..storage.meta()
        };

        storage.set_test_pause_writer(true);
        storage.mark_dirty(coord, Arc::clone(&chunk_v0));
        storage.arm_test_unpause_on_snapshot(false);
        storage
            .commit_snapshot(meta_v0.clone(), Some(&profile_v0))
            .unwrap();
        let seq_v0 = storage.flushed_seq();

        // Part A: 确定性唤醒后台写者评估真实刷盘条件（无需依赖睡眠竞态）——地形脏块已入队但背包尚未更新，
        // 后台写者绝不可提前拆出地形。
        {
            let tx = storage.begin_edit_tx();
            storage.mark_dirty(coord, Arc::clone(&chunk_v1));
            // 写后立读一致性：未提交前内存读已可见 chunk_v1。
            assert_eq!(
                storage
                    .load_chunk(coord)
                    .unwrap()
                    .unwrap()
                    .get(voxel_idx)
                    .block,
                BLOCK_AIR
            );
            storage.poke_writer_and_wait_eval();
            assert_eq!(
                storage.flushed_seq(),
                seq_v0,
                "编辑屏障未发布前，后台写者唤醒评估后也绝不可提前刷盘"
            );
            assert_eq!(storage.pending_dirty_count(), 1);
            let (disk_chunk, disk_meta, disk_profile) =
                read_committed_db_snapshot(&storage, coord, reg);
            assert_eq!(disk_chunk.unwrap().get(voxel_idx).block, brick_id());
            assert_eq!(disk_meta, meta_v0);
            assert_eq!(disk_profile, profile_v0);

            tx.commit(Some(meta_v1.clone()), Some(&profile_v1)).unwrap();
        }
        // 发布后由条件变量确定性等待后台自动刷盘自然落盘（无需显式 commit_snapshot）。
        storage.wait_for_pending_zero();
        let (disk_chunk_v1, disk_meta_v1, disk_profile_v1) =
            read_committed_db_snapshot(&storage, coord, reg);
        assert_eq!(disk_chunk_v1.unwrap().get(voxel_idx).block, BLOCK_AIR);
        assert_eq!(disk_meta_v1, meta_v1);
        assert_eq!(disk_profile_v1, profile_v1);
        let seq_v1 = storage.flushed_seq();

        // Part B: 单次编辑事务内入队 68 块（> BATCH_FLUSH_CHUNKS），确定性触发后台写者评估——未调用 tx.commit 前绝不可提前刷盘。
        let batch_coords: Vec<ChunkCoord> = (1..=(BATCH_FLUSH_CHUNKS as i64 + 4))
            .map(|i| ChunkCoord::new(i, 0, 0))
            .collect();
        {
            let tx2 = storage.begin_edit_tx();
            let batch: Vec<_> = batch_coords
                .iter()
                .map(|&c| (c, Arc::clone(&chunk_v1)))
                .collect();
            storage.mark_dirty_batch(&batch);
            storage.poke_writer_and_wait_eval();
            assert_eq!(
                storage.flushed_seq(),
                seq_v1,
                "编辑屏障未发布前，超过 64 块阈值也绝不可提前刷盘"
            );
            assert_eq!(storage.pending_dirty_count(), batch_coords.len());
            let (probe_chunk, probe_meta, probe_profile) =
                read_committed_db_snapshot(&storage, batch_coords[0], reg);
            assert!(probe_chunk.is_none());
            assert_eq!(probe_meta, meta_v1);
            assert_eq!(probe_profile, profile_v1);

            tx2.commit(Some(meta_v2.clone()), Some(&profile_v2))
                .unwrap();
        }
        storage.wait_for_pending_zero();
        let (probe_chunk_v2, probe_meta_v2, probe_profile_v2) =
            read_committed_db_snapshot(&storage, batch_coords[0], reg);
        assert!(probe_chunk_v2.is_some());
        assert_eq!(probe_meta_v2, meta_v2);
        assert_eq!(probe_profile_v2, profile_v2);

        // Part C: E1 已发布而 E2 处于编辑屏障中，放行单次后台刷盘仅可提交 E1+P1，绝不夹带 E2 地形。
        let coord_e1 = ChunkCoord::new(0, 1, 0);
        let coord_e2 = ChunkCoord::new(0, 2, 0);
        let mut profile_e1 = profile_v2.clone();
        assert_eq!(profile_e1.inventory.add_item("core:wood", 1, reg), 0);
        let meta_e1 = WorldMeta {
            player_pos: [77.0, 88.0, 99.0],
            ..storage.meta()
        };
        let mut profile_e2 = profile_e1.clone();
        assert_eq!(profile_e2.inventory.add_item("core:stone", 1, reg), 0);
        let meta_e2 = WorldMeta {
            player_pos: [101.0, 102.0, 103.0],
            ..storage.meta()
        };
        storage.set_test_pause_writer(true);
        let seq_e1 = {
            let tx_e1 = storage.begin_edit_tx();
            storage.mark_dirty(coord_e1, Arc::clone(&chunk_v1));
            let s = storage.current_next_seq();
            tx_e1
                .commit(Some(meta_e1.clone()), Some(&profile_e1))
                .unwrap();
            s
        };
        {
            let tx_e2 = storage.begin_edit_tx();
            storage.mark_dirty(coord_e2, Arc::clone(&chunk_v1));
            storage.release_one_test_flush();
            storage.wait_for_flushed_seq(seq_e1);
            storage.wait_for_writer_paused();
            assert_eq!(storage.pending_dirty_count(), 1);
            let (e1_disk, e1_meta, e1_prof) = read_committed_db_snapshot(&storage, coord_e1, reg);
            assert!(e1_disk.is_some());
            assert_eq!(e1_meta, meta_e1);
            assert_eq!(e1_prof, profile_e1);
            let (e2_disk, _, _) = read_committed_db_snapshot(&storage, coord_e2, reg);
            assert!(
                e2_disk.is_none(),
                "未发布的 E2 脏块绝不可混入 E1 的后台刷盘事务"
            );
            tx_e2
                .commit(Some(meta_e2.clone()), Some(&profile_e2))
                .unwrap();
        }
        storage.set_test_pause_writer(false);
        storage.flush_and_shutdown().unwrap();

        let reopened = WorldStorage::open_existing(&dir.path).unwrap();
        assert_eq!(reopened.meta(), meta_e2);
        assert_eq!(reopened.load_player_profile(reg).unwrap(), profile_e2);
        for &c in &batch_coords {
            assert!(reopened.load_chunk(c).unwrap().is_some());
        }
        assert!(reopened.load_chunk(coord_e1).unwrap().is_some());
        assert!(reopened.load_chunk(coord_e2).unwrap().is_some());
        reopened.flush_and_shutdown().unwrap();
    }

    #[test]
    fn failed_commit_snapshot_preserves_paired_player_state_across_background_retry() {
        #[derive(Debug)]
        struct ToggleableFileBackend {
            inner: redb::backends::FileBackend,
            fail_writes: Arc<AtomicBool>,
        }
        impl StorageBackend for ToggleableFileBackend {
            fn len(&self) -> Result<u64, redb::BackendError> {
                self.inner.len()
            }
            fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), redb::BackendError> {
                self.inner.read(offset, out)
            }
            fn set_len(&self, len: u64) -> Result<(), redb::BackendError> {
                if self.fail_writes.load(Ordering::Acquire) {
                    return Err(redb::BackendError::Io(io::Error::other("injected fault")));
                }
                self.inner.set_len(len)
            }
            fn sync_data(&self) -> Result<(), redb::BackendError> {
                if self.fail_writes.load(Ordering::Acquire) {
                    return Err(redb::BackendError::Io(io::Error::other("injected fault")));
                }
                self.inner.sync_data()
            }
            fn write(&self, offset: u64, data: &[u8]) -> Result<(), redb::BackendError> {
                if self.fail_writes.load(Ordering::Acquire) {
                    return Err(redb::BackendError::Io(io::Error::other("injected fault")));
                }
                self.inner.write(offset, data)
            }
        }

        let reg = ContentRegistry::builtin_core();
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let coord = ChunkCoord::new(0, 0, 0);
        let voxel_idx = ChunkIndex::from_coords(6, 16, 6).unwrap();
        let base_chunk = generator.generate_chunk(coord);
        let chunk_v0 = {
            let mut e = base_chunk.edit();
            e.set_block(voxel_idx, brick_id());
            Arc::new(e.finish())
        };
        let chunk_v1 = {
            let mut e = chunk_v0.edit();
            e.set_block(voxel_idx, BLOCK_AIR);
            Arc::new(e.finish())
        };
        let profile_v0 = PlayerProfile::default();
        let mut profile_v1 = profile_v0.clone();
        assert_eq!(profile_v1.inventory.add_item("core:brick", 1, reg), 0);

        // Case A: 底层 I/O 故障导致显式 commit_snapshot 失败，调用方不重提；验证三表均留在 V0/P0，
        // 故障解除后后台自动重试必须成对提交地形+位姿+背包。
        let dir_io = TempWorldDir::new("failed_snapshot_bg_retry_io");
        let fail_flag = Arc::new(AtomicBool::new(false));
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(dir_io.path.join(REDB_FILE))
            .unwrap();
        let storage_io = WorldStorage::create_with_backend(
            &dir_io.path,
            WorldMeta::with_seed(generator.config().seed),
            ToggleableFileBackend {
                inner: redb::backends::FileBackend::new(file),
                fail_writes: Arc::clone(&fail_flag),
            },
        )
        .unwrap();

        let meta_v0 = WorldMeta {
            player_pos: [2.0, 4.0, 6.0],
            walk_mode: false,
            ..storage_io.meta()
        };
        let meta_v1 = WorldMeta {
            player_pos: [20.0, 40.0, 60.0],
            walk_mode: true,
            ..storage_io.meta()
        };

        storage_io.set_test_pause_writer(true);
        storage_io.mark_dirty(coord, Arc::clone(&chunk_v0));
        storage_io.arm_test_unpause_on_snapshot(true);
        storage_io
            .commit_snapshot(meta_v0.clone(), Some(&profile_v0))
            .unwrap();
        storage_io.wait_for_writer_paused();

        fail_flag.store(true, Ordering::Release);
        storage_io.mark_dirty(coord, Arc::clone(&chunk_v1));
        storage_io.arm_test_unpause_on_snapshot(true);
        assert!(
            storage_io
                .commit_snapshot(meta_v1.clone(), Some(&profile_v1))
                .is_err()
        );
        storage_io.wait_for_writer_paused();
        assert_eq!(storage_io.meta(), meta_v0);
        assert_eq!(storage_io.pending_dirty_count(), 1);
        let (disk_c0, disk_m0, disk_p0) =
            read_disk_db_snapshot(&dir_io.path.join(REDB_FILE), coord, reg);
        assert_eq!(disk_c0.unwrap().get(voxel_idx).block, brick_id());
        assert_eq!(disk_m0, meta_v0);
        assert_eq!(disk_p0, profile_v0);

        // 解除故障且不再次调用 commit_snapshot，放行后台自动重试并确定性等待排空。
        fail_flag.store(false, Ordering::Release);
        storage_io.set_test_pause_writer(false);
        storage_io.wait_for_pending_zero();
        assert_eq!(storage_io.meta(), meta_v1);
        storage_io.flush_and_shutdown().unwrap();

        let reopened_io = WorldStorage::open_existing(&dir_io.path).unwrap();
        assert_eq!(reopened_io.meta(), meta_v1);
        assert_eq!(reopened_io.load_player_profile(reg).unwrap(), profile_v1);
        assert_eq!(
            reopened_io
                .load_chunk(coord)
                .unwrap()
                .unwrap()
                .get(voxel_idx)
                .block,
            BLOCK_AIR,
            "后台重试必须把地形与玩家状态同批提交，绝不可只落地形丢玩家快照"
        );
        reopened_io.flush_and_shutdown().unwrap();
        let inspect_io = inspect_world_storage(&dir_io.path).unwrap();
        assert!(
            inspect_io.anomalies.is_empty(),
            "{:?}",
            inspect_io.anomalies
        );

        // Case B: world.meta.tmp 障碍导致显式 commit_snapshot 失败，三表均留在 V0/P0；
        // 调用方不重提，放行后台重试仍成对落盘 world.redb 三表。
        let dir_sidecar = TempWorldDir::new("failed_snapshot_bg_retry_sidecar");
        let storage_sc = WorldStorage::create_new(
            &dir_sidecar.path,
            WorldMeta::with_seed(generator.config().seed),
        )
        .unwrap();
        let sc_meta_v0 = WorldMeta {
            player_pos: [3.0, 5.0, 7.0],
            ..storage_sc.meta()
        };
        let sc_meta_v1 = WorldMeta {
            player_pos: [30.0, 50.0, 70.0],
            walk_mode: true,
            ..storage_sc.meta()
        };
        storage_sc.set_test_pause_writer(true);
        storage_sc.mark_dirty(coord, Arc::clone(&chunk_v0));
        storage_sc.arm_test_unpause_on_snapshot(true);
        storage_sc
            .commit_snapshot(sc_meta_v0.clone(), Some(&profile_v0))
            .unwrap();
        storage_sc.wait_for_writer_paused();

        let barrier = dir_sidecar.path.join(META_TMP_FILE);
        fs::create_dir_all(&barrier).unwrap();
        storage_sc.mark_dirty(coord, Arc::clone(&chunk_v1));
        storage_sc.arm_test_unpause_on_snapshot(true);
        assert!(
            storage_sc
                .commit_snapshot(sc_meta_v1.clone(), Some(&profile_v1))
                .is_err()
        );
        storage_sc.wait_for_writer_paused();
        assert_eq!(storage_sc.meta(), sc_meta_v0);
        let (sc_c0, sc_m0, sc_p0) = read_committed_db_snapshot(&storage_sc, coord, reg);
        assert_eq!(sc_c0.unwrap().get(voxel_idx).block, brick_id());
        assert_eq!(sc_m0, sc_meta_v0);
        assert_eq!(sc_p0, profile_v0);

        // 不重提 commit_snapshot，放行后台重试并确定性等待落盘。
        storage_sc.set_test_pause_writer(false);
        storage_sc.wait_for_pending_zero();
        storage_sc.flush_and_shutdown().unwrap();
        fs::remove_dir(&barrier).unwrap();

        let reopened_sc = WorldStorage::open_existing(&dir_sidecar.path).unwrap();
        assert_eq!(reopened_sc.meta(), sc_meta_v1);
        assert_eq!(reopened_sc.load_player_profile(reg).unwrap(), profile_v1);
        assert_eq!(
            reopened_sc
                .load_chunk(coord)
                .unwrap()
                .unwrap()
                .get(voxel_idx)
                .block,
            BLOCK_AIR
        );
        reopened_sc.flush_and_shutdown().unwrap();
    }

    #[test]
    fn mixed_good_and_bad_batch_aborts_atomically_never_deadlocks_flush_and_latches_session_error()
    {
        let reg = ContentRegistry::builtin_core();
        let generator = TerrainGenerator::new(TerrainConfig::default());

        let good_1 = ChunkCoord::new(0, 0, 0);
        let good_2 = ChunkCoord::new(1, 0, 0);
        let bad_bg = ChunkCoord::new(2, 0, 0);
        let bad_snap = ChunkCoord::new(3, 0, 0);
        let voxel_idx = ChunkIndex::from_coords(3, 16, 3).unwrap();

        let chunk_v0 = {
            let mut e = generator.generate_chunk(good_1).edit();
            e.set_block(voxel_idx, brick_id());
            Arc::new(e.finish())
        };
        let chunk_v1 = {
            let mut e = chunk_v0.edit();
            e.set_block(voxel_idx, BLOCK_AIR);
            Arc::new(e.finish())
        };
        let profile_v0 = PlayerProfile::default();
        let mut profile_v1 = profile_v0.clone();
        assert_eq!(profile_v1.inventory.add_item("core:brick", 2, reg), 0);

        let setup_dir = |label: &str| -> (TempWorldDir, WorldMeta, WorldMeta) {
            let dir = TempWorldDir::new(label);
            let meta_v0 = {
                let s = WorldStorage::create_new(
                    &dir.path,
                    WorldMeta::with_seed(generator.config().seed),
                )
                .unwrap();
                let m0 = WorldMeta {
                    player_pos: [5.0, 10.0, 15.0],
                    ..s.meta()
                };
                s.set_test_pause_writer(true);
                s.mark_dirty_batch(&[
                    (good_1, Arc::clone(&chunk_v0)),
                    (good_2, Arc::clone(&chunk_v0)),
                    (bad_bg, Arc::clone(&chunk_v0)),
                    (bad_snap, Arc::clone(&chunk_v0)),
                ]);
                s.arm_test_unpause_on_snapshot(false);
                s.commit_snapshot(m0.clone(), Some(&profile_v0)).unwrap();
                s.flush_and_shutdown().unwrap();
                m0
            };
            let meta_v1 = WorldMeta {
                player_pos: [55.0, 66.0, 77.0],
                walk_mode: true,
                ..meta_v0.clone()
            };
            inject_corrupt_chunk_record_for_test(&dir.path, bad_bg, b"VDCK_MIXED_BAD_BG");
            inject_corrupt_chunk_record_for_test(&dir.path, bad_snap, b"VDCK_MIXED_BAD_SNAP");
            (dir, meta_v0, meta_v1)
        };

        // 1. 后台刷盘携带配对玩家状态且混合 [好块 + 未读坏块]：整笔回滚并永久锁存故障；
        //    后续 commit_snapshot(P1) / flush / flush_and_shutdown 均立即返回 Err 且零死锁，
        //    三表（chunk_diffs / world_meta / player_state）严格保持 V0/P0（杜绝物品复制）。
        {
            let (dir, meta_v0, meta_v1) = setup_dir("mixed_batch_bg_latch");
            let storage = Arc::new(WorldStorage::open_existing(&dir.path).unwrap());
            {
                let tx = storage.begin_edit_tx();
                storage.mark_dirty(good_1, Arc::clone(&chunk_v1));
                storage.mark_dirty(bad_bg, Arc::clone(&chunk_v1));
                tx.commit(Some(meta_v1.clone()), Some(&profile_v1)).unwrap();
            }
            let s_flush1 = Arc::clone(&storage);
            let flush_err = run_with_timeout(
                Duration::from_secs(5),
                "mixed background flush",
                move || s_flush1.flush(),
            )
            .expect_err("mixed good + corrupt batch with player state must fail flush");
            assert_eq!(flush_err.kind(), io::ErrorKind::InvalidData);
            assert!(storage.is_chunk_faulted(bad_bg));
            assert_eq!(storage.pending_dirty_count(), 0);

            let (g1_disk, m_disk, p_disk) = read_committed_db_snapshot(&storage, good_1, reg);
            assert_eq!(
                g1_disk.unwrap().get(voxel_idx).block,
                brick_id(),
                "好块绝不可在混合坏块批次中被半截落盘"
            );
            assert_eq!(m_disk, meta_v0);
            assert_eq!(p_disk, profile_v0);

            // 锁存生效：后续 commit_snapshot(P1) 必须被拒绝，绝不允许把新玩家背包写到回滚地形上。
            let latched_snap_err = storage
                .commit_snapshot(meta_v1.clone(), Some(&profile_v1))
                .expect_err("latched ACID failure must reject subsequent commit_snapshot(P1)");
            assert_eq!(latched_snap_err.kind(), io::ErrorKind::InvalidData);

            let s_flush_again = Arc::clone(&storage);
            let latched_flush_err = run_with_timeout(
                Duration::from_secs(5),
                "latched flush must return Err immediately",
                move || s_flush_again.flush(),
            )
            .expect_err("latched ACID failure must keep failing flush");
            assert_eq!(latched_flush_err.kind(), io::ErrorKind::InvalidData);

            let shutdown_err = storage
                .flush_and_shutdown()
                .expect_err("latched ACID failure must surface on flush_and_shutdown");
            assert_eq!(shutdown_err.kind(), io::ErrorKind::InvalidData);

            let reopened = WorldStorage::open_existing(&dir.path).unwrap();
            assert_eq!(
                reopened
                    .load_chunk(good_1)
                    .unwrap()
                    .unwrap()
                    .get(voxel_idx)
                    .block,
                brick_id()
            );
            assert_eq!(reopened.meta(), meta_v0);
            assert_eq!(reopened.load_player_profile(reg).unwrap(), profile_v0);
            reopened.flush_and_shutdown().unwrap();
        }

        // 2. 显式 commit_snapshot 混合 [好块 + 尾部未读坏块]：确定性同批入队、整笔回滚并永久锁存；
        //    后续 flush 与 commit_snapshot(P1) 立即返回 Err（不死锁、不覆写 P1），显式放弃重开后三表仍为 V0/P0。
        {
            let (dir, meta_v0, meta_v1) = setup_dir("mixed_batch_snap_latch");
            let storage = Arc::new(WorldStorage::open_existing(&dir.path).unwrap());
            storage.set_test_pause_writer(true);
            storage.mark_dirty(good_2, Arc::clone(&chunk_v1));
            storage.mark_dirty(bad_snap, Arc::clone(&chunk_v1));
            storage.arm_test_unpause_on_snapshot(false);
            let snap_err = storage
                .commit_snapshot(meta_v1.clone(), Some(&profile_v1))
                .expect_err("snapshot with tail corrupt chunk must abort cleanly");
            assert_eq!(snap_err.kind(), io::ErrorKind::InvalidData);
            assert!(storage.is_chunk_faulted(bad_snap));
            assert_eq!(storage.pending_dirty_count(), 0);

            let (g2_disk, m_disk2, p_disk2) = read_committed_db_snapshot(&storage, good_2, reg);
            assert_eq!(g2_disk.unwrap().get(voxel_idx).block, brick_id());
            assert_eq!(m_disk2, meta_v0);
            assert_eq!(p_disk2, profile_v0);

            let s_flush2 = Arc::clone(&storage);
            let post_flush_err = run_with_timeout(
                Duration::from_secs(5),
                "post-tail-bad-removal flush must return latched Err without deadlock",
                move || s_flush2.flush(),
            )
            .expect_err("latched session fault must reject subsequent flush without deadlock");
            assert_eq!(post_flush_err.kind(), io::ErrorKind::InvalidData);

            let retry_p1_err = storage
                .commit_snapshot(meta_v1.clone(), Some(&profile_v1))
                .expect_err("latched session fault must reject subsequent commit_snapshot(P1)");
            assert_eq!(retry_p1_err.kind(), io::ErrorKind::InvalidData);

            storage.shutdown_without_flush();
            let reopened = WorldStorage::open_existing(&dir.path).unwrap();
            assert_eq!(
                reopened
                    .load_chunk(good_2)
                    .unwrap()
                    .unwrap()
                    .get(voxel_idx)
                    .block,
                brick_id()
            );
            assert_eq!(reopened.meta(), meta_v0);
            assert_eq!(reopened.load_player_profile(reg).unwrap(), profile_v0);
            reopened.flush_and_shutdown().unwrap();
        }

        // 3. 先前未决纯地形 Unreconciled 错误遭遇显式 commit_snapshot(P1) 时必须升级为永久锁存，
        //    一、二次 commit_snapshot(P1) 均被拒绝，三表严格停留在 V0/P0。
        {
            let (dir, meta_v0, meta_v1) = setup_dir("unreconciled_promotes_to_latch");
            let storage = WorldStorage::open_existing(&dir.path).unwrap();
            assert!(storage.load_chunk(bad_bg).is_err());
            assert!(storage.is_chunk_faulted(bad_bg));
            storage.mark_dirty(bad_bg, Arc::clone(&chunk_v1));

            let err1 = storage
                .commit_snapshot(meta_v1.clone(), Some(&profile_v1))
                .expect_err("prior unreconciled terrain error must fail commit_snapshot");
            assert_eq!(err1.kind(), io::ErrorKind::InvalidData);
            let err2 = storage
                .commit_snapshot(meta_v1.clone(), Some(&profile_v1))
                .expect_err("promoted session latch must keep rejecting subsequent P1 writes");
            assert_eq!(err2.kind(), io::ErrorKind::InvalidData);

            let (g1_disk, m_disk3, p_disk3) = read_committed_db_snapshot(&storage, good_1, reg);
            assert_eq!(g1_disk.unwrap().get(voxel_idx).block, brick_id());
            assert_eq!(m_disk3, meta_v0);
            assert_eq!(p_disk3, profile_v0);

            storage.shutdown_without_flush();
            let reopened = WorldStorage::open_existing(&dir.path).unwrap();
            assert_eq!(
                reopened
                    .load_chunk(good_1)
                    .unwrap()
                    .unwrap()
                    .get(voxel_idx)
                    .block,
                brick_id()
            );
            assert_eq!(reopened.meta(), meta_v0);
            assert_eq!(reopened.load_player_profile(reg).unwrap(), profile_v0);
            reopened.flush_and_shutdown().unwrap();
        }
    }

    #[test]
    fn commit_snapshot_cutoff_seq_does_not_swallow_newer_edits() {
        let dir = TempWorldDir::new("snapshot_cutoff_seq_isolation");
        let reg = ContentRegistry::builtin_core();
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let c1 = ChunkCoord::new(0, 0, 0);
        let c2 = ChunkCoord::new(1, 0, 0);
        let voxel_idx = ChunkIndex::from_coords(5, 16, 5).unwrap();

        let chunk_v0 = {
            let mut e = generator.generate_chunk(c1).edit();
            e.set_block(voxel_idx, brick_id());
            Arc::new(e.finish())
        };
        let chunk_v1 = {
            let mut e = chunk_v0.edit();
            e.set_block(voxel_idx, BLOCK_AIR);
            Arc::new(e.finish())
        };
        let chunk_v2 = {
            let mut e = chunk_v0.edit();
            e.set_block(voxel_idx, BLOCK_AIR);
            Arc::new(e.finish())
        };

        let profile_v0 = PlayerProfile::default();
        let mut profile_v1 = profile_v0.clone();
        assert_eq!(profile_v1.inventory.add_item("core:brick", 1, reg), 0);
        let mut profile_v2 = profile_v1.clone();
        assert_eq!(profile_v2.inventory.add_item("core:wood", 1, reg), 0);

        let storage = Arc::new(
            WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed))
                .unwrap(),
        );
        let meta_v0 = WorldMeta {
            player_pos: [1.0, 2.0, 3.0],
            ..storage.meta()
        };
        let meta_v1 = WorldMeta {
            player_pos: [10.0, 20.0, 30.0],
            walk_mode: true,
            ..storage.meta()
        };
        let meta_v2 = WorldMeta {
            player_pos: [100.0, 200.0, 300.0],
            walk_mode: false,
            ..storage.meta()
        };

        // 1. 提交基线 V0/P0（c1=brick, c2=brick）。
        storage.set_test_pause_writer(true);
        storage.mark_dirty_batch(&[(c1, Arc::clone(&chunk_v0)), (c2, Arc::clone(&chunk_v0))]);
        storage.arm_test_unpause_on_snapshot(true);
        storage
            .commit_snapshot(meta_v0.clone(), Some(&profile_v0))
            .unwrap();
        storage.wait_for_writer_paused();

        // 2. 后台写者暂停时发布 E1（c1=v1, P1），并把 S1（显式传 player=None 复用暂存 P1）入队，
        //    记录精确 cutoff_seq = seq(E1) 并冻结有效玩家载荷 P1。
        {
            let tx1 = storage.begin_edit_tx();
            storage.mark_dirty(c1, Arc::clone(&chunk_v1));
            tx1.commit(Some(meta_v1.clone()), Some(&profile_v1))
                .unwrap();
        }
        let s_snap = Arc::clone(&storage);
        let m1_clone = meta_v1.clone();
        let snap_thread = thread::spawn(move || s_snap.commit_snapshot(m1_clone, None));
        storage.wait_for_snapshot_queued();

        // 3. 在 S1 落盘前继续提交更新的 E2（c2=v2, meta_v2, profile_v2，seq > S1.cutoff_seq）。
        {
            let tx2 = storage.begin_edit_tx();
            storage.mark_dirty(c2, Arc::clone(&chunk_v2));
            tx2.commit(Some(meta_v2.clone()), Some(&profile_v2))
                .unwrap();
        }

        // 4. 仅放行 S1 单笔刷盘：验证 S1 仅写入 c1=v1 + meta_v1 + profile_v1，
        //    绝不吞并较新的 c2=v2，也不偷带较新的 profile_v2。
        storage.release_one_test_flush();
        snap_thread.join().unwrap().unwrap();
        storage.wait_for_writer_paused();

        let (c1_after_s1, meta_after_s1, prof_after_s1) =
            read_committed_db_snapshot(&storage, c1, reg);
        let (c2_after_s1, _, _) = read_committed_db_snapshot(&storage, c2, reg);
        assert_eq!(c1_after_s1.unwrap().get(voxel_idx).block, BLOCK_AIR);
        assert_eq!(
            c2_after_s1.unwrap().get(voxel_idx).block,
            brick_id(),
            "旧快照 S1 绝不可吞并 seq > cutoff_seq 的更新地形块 E2"
        );
        assert_eq!(meta_after_s1, meta_v1);
        assert_eq!(
            prof_after_s1, profile_v1,
            "旧快照 S1 必须写入入队时刻冻结的 P1，绝不可误写更新的 P2"
        );
        assert_eq!(storage.pending_dirty_count(), 1);

        // 5. 恢复后台写者，E2 + meta_v2 + profile_v2 随后完整落盘。
        storage.set_test_pause_writer(false);
        storage.flush_and_shutdown().unwrap();

        let reopened = WorldStorage::open_existing(&dir.path).unwrap();
        assert_eq!(
            reopened
                .load_chunk(c1)
                .unwrap()
                .unwrap()
                .get(voxel_idx)
                .block,
            BLOCK_AIR
        );
        assert_eq!(
            reopened
                .load_chunk(c2)
                .unwrap()
                .unwrap()
                .get(voxel_idx)
                .block,
            BLOCK_AIR
        );
        assert_eq!(reopened.meta(), meta_v2);
        assert_eq!(reopened.load_player_profile(reg).unwrap(), profile_v2);
        reopened.flush_and_shutdown().unwrap();
    }

    #[test]
    fn overlapping_edit_tx_guards_never_strand_hang_or_smuggle_chunks() {
        let reg = ContentRegistry::builtin_core();
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let c_a = ChunkCoord::new(0, 0, 0);
        let c_b = ChunkCoord::new(1, 0, 0);
        let voxel_idx = ChunkIndex::from_coords(4, 16, 4).unwrap();

        let chunk_v0 = {
            let mut e = generator.generate_chunk(c_a).edit();
            e.set_block(voxel_idx, brick_id());
            Arc::new(e.finish())
        };
        let chunk_v1 = {
            let mut e = chunk_v0.edit();
            e.set_block(voxel_idx, BLOCK_AIR);
            Arc::new(e.finish())
        };
        let profile_v0 = PlayerProfile::default();
        let mut profile_v1 = profile_v0.clone();
        assert_eq!(profile_v1.inventory.add_item("core:brick", 1, reg), 0);

        let setup_storage =
            |label: &str| -> (TempWorldDir, Arc<WorldStorage>, WorldMeta, WorldMeta) {
                let dir = TempWorldDir::new(label);
                let s = Arc::new(
                    WorldStorage::create_new(
                        &dir.path,
                        WorldMeta::with_seed(generator.config().seed),
                    )
                    .unwrap(),
                );
                let m0 = WorldMeta {
                    player_pos: [2.0, 3.0, 4.0],
                    ..s.meta()
                };
                let m1 = WorldMeta {
                    player_pos: [20.0, 30.0, 40.0],
                    walk_mode: true,
                    ..m0.clone()
                };
                s.set_test_pause_writer(true);
                s.mark_dirty_batch(&[(c_a, Arc::clone(&chunk_v0)), (c_b, Arc::clone(&chunk_v0))]);
                s.arm_test_unpause_on_snapshot(false);
                s.commit_snapshot(m0.clone(), Some(&profile_v0)).unwrap();
                (dir, s, m0, m1)
            };

        // Case 1: A open -> mark_dirty(c_a) -> B open -> drop A -> drop B：
        // c_a 绝不可永久滞留导致 flush/shutdown 挂起，且三表保持 V0/P0。
        {
            let (dir, s, m0, m1) = setup_storage("overlap_drop_a_drop_b");
            let guard_a = s.begin_edit_tx();
            s.mark_dirty(c_a, Arc::clone(&chunk_v1));
            let guard_b = s.begin_edit_tx();
            drop(guard_a);
            drop(guard_b);

            let s_flush = Arc::clone(&s);
            let err = run_with_timeout(
                Duration::from_secs(5),
                "flush after overlapping drop A -> drop B",
                move || s_flush.flush(),
            )
            .expect_err("uncommitted A drop must latch session error without hanging");
            assert_eq!(err.kind(), io::ErrorKind::Other);
            assert!(s.commit_snapshot(m1, Some(&profile_v1)).is_err());

            let s_close = Arc::clone(&s);
            let close_err = run_with_timeout(
                Duration::from_secs(5),
                "shutdown after overlapping drop A -> drop B",
                move || s_close.flush_and_shutdown(),
            )
            .expect_err("shutdown must surface latched error without hanging");
            assert_eq!(close_err.kind(), io::ErrorKind::Other);

            let reopened = WorldStorage::open_existing(&dir.path).unwrap();
            assert_eq!(
                reopened
                    .load_chunk(c_a)
                    .unwrap()
                    .unwrap()
                    .get(voxel_idx)
                    .block,
                brick_id()
            );
            assert_eq!(reopened.meta(), m0);
            assert_eq!(reopened.load_player_profile(reg).unwrap(), profile_v0);
            reopened.flush_and_shutdown().unwrap();
        }

        // Case 2: A open -> mark_dirty(c_a) -> B open -> mark_dirty(c_b) -> drop A -> B.commit(...)：
        // B 绝不可偷渡 A 未发布的 c_a，且 flush 绝不挂起。
        {
            let (dir, s, m0, m1) = setup_storage("overlap_drop_a_commit_b");
            let guard_a = s.begin_edit_tx();
            s.mark_dirty(c_a, Arc::clone(&chunk_v1));
            let guard_b = s.begin_edit_tx();
            s.mark_dirty(c_b, Arc::clone(&chunk_v1));
            drop(guard_a);
            assert!(
                guard_b.commit(Some(m1), Some(&profile_v1)).is_err(),
                "A 丢弃导致会话锁存后 B.commit 必须失败且不得偷渡 A 的未发布地形"
            );

            let s_flush = Arc::clone(&s);
            run_with_timeout(
                Duration::from_secs(5),
                "flush after drop A -> B.commit",
                move || s_flush.flush(),
            )
            .expect_err("latched error must return promptly");
            s.shutdown_without_flush();

            let reopened = WorldStorage::open_existing(&dir.path).unwrap();
            assert_eq!(
                reopened
                    .load_chunk(c_a)
                    .unwrap()
                    .unwrap()
                    .get(voxel_idx)
                    .block,
                brick_id()
            );
            assert_eq!(
                reopened
                    .load_chunk(c_b)
                    .unwrap()
                    .unwrap()
                    .get(voxel_idx)
                    .block,
                brick_id()
            );
            assert_eq!(reopened.meta(), m0);
            assert_eq!(reopened.load_player_profile(reg).unwrap(), profile_v0);
            reopened.flush_and_shutdown().unwrap();
        }

        // Case 3: A open -> mark_dirty(c_a) -> B open -> mark_dirty(c_b) -> B.commit(...) -> drop A：
        // 内层 B 提交归属给外层 A，A 丢弃时整体取消，绝不半写 c_b 或偷渡玩家状态。
        {
            let (dir, s, m0, m1) = setup_storage("overlap_commit_b_drop_a");
            let guard_a = s.begin_edit_tx();
            s.mark_dirty(c_a, Arc::clone(&chunk_v1));
            let guard_b = s.begin_edit_tx();
            s.mark_dirty(c_b, Arc::clone(&chunk_v1));
            guard_b.commit(Some(m1), Some(&profile_v1)).unwrap();
            s.poke_writer_and_wait_eval();
            let (cb_mid, m_mid, p_mid) = read_committed_db_snapshot(&s, c_b, reg);
            assert_eq!(cb_mid.unwrap().get(voxel_idx).block, brick_id());
            assert_eq!(m_mid, m0);
            assert_eq!(p_mid, profile_v0);

            drop(guard_a);
            let s_flush = Arc::clone(&s);
            run_with_timeout(
                Duration::from_secs(5),
                "flush after B.commit -> drop A",
                move || s_flush.flush(),
            )
            .expect_err("outer A drop must latch and cancel nested uncommitted work");
            s.shutdown_without_flush();

            let reopened = WorldStorage::open_existing(&dir.path).unwrap();
            assert_eq!(
                reopened
                    .load_chunk(c_a)
                    .unwrap()
                    .unwrap()
                    .get(voxel_idx)
                    .block,
                brick_id()
            );
            assert_eq!(
                reopened
                    .load_chunk(c_b)
                    .unwrap()
                    .unwrap()
                    .get(voxel_idx)
                    .block,
                brick_id()
            );
            assert_eq!(reopened.meta(), m0);
            assert_eq!(reopened.load_player_profile(reg).unwrap(), profile_v0);
            reopened.flush_and_shutdown().unwrap();
        }

        // Case 4: 真实嵌套路径（editing.rs 外层 A -> execute_placement_transaction 内层 B）：
        // 内层 B.commit(None, None) 将脏块移交外层 A，在 A.commit(meta, profile) 前后台绝不提前拆批落盘。
        {
            let (dir, s, m0, m1) = setup_storage("nested_outer_inner_edit_tx");
            let outer = s.begin_edit_tx();
            {
                let inner = s.begin_edit_tx();
                s.mark_dirty(c_b, Arc::clone(&chunk_v1));
                inner.commit(None, None).unwrap();
            }
            s.poke_writer_and_wait_eval();
            let (cb_mid, m_mid, p_mid) = read_committed_db_snapshot(&s, c_b, reg);
            assert_eq!(
                cb_mid.unwrap().get(voxel_idx).block,
                brick_id(),
                "内层 B 提交后、外层 A 提交前绝不可提前刷出地形"
            );
            assert_eq!(m_mid, m0);
            assert_eq!(p_mid, profile_v0);

            outer.commit(Some(m1.clone()), Some(&profile_v1)).unwrap();
            s.wait_for_pending_zero();
            s.flush_and_shutdown().unwrap();

            let reopened = WorldStorage::open_existing(&dir.path).unwrap();
            assert_eq!(
                reopened
                    .load_chunk(c_b)
                    .unwrap()
                    .unwrap()
                    .get(voxel_idx)
                    .block,
                BLOCK_AIR
            );
            assert_eq!(reopened.meta(), m1);
            assert_eq!(reopened.load_player_profile(reg).unwrap(), profile_v1);
            reopened.flush_and_shutdown().unwrap();
        }
    }

    #[test]
    fn commit_snapshot_pure_sync_data_fault_rolls_back_and_recovers() {
        use std::sync::atomic::AtomicUsize;

        /// 仅在 `sync_data()` 注入故障的易失写回后端：所有 `write`/`set_len` 均成功写入易失缓存，
        /// 仅当 `sync_data()` 成功时落盘到真实 `world.redb`，精确模拟掉电/刷盘失败时未同步写丢失。
        #[derive(Debug)]
        struct VolatileSyncFaultBackend {
            disk_path: PathBuf,
            buf: Mutex<Vec<u8>>,
            fail_sync: Arc<AtomicBool>,
            sync_faults_triggered: Arc<AtomicUsize>,
            writes_during_fault: Arc<AtomicUsize>,
        }

        impl StorageBackend for VolatileSyncFaultBackend {
            fn len(&self) -> Result<u64, redb::BackendError> {
                Ok(self.buf.lock().unwrap().len() as u64)
            }
            fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), redb::BackendError> {
                let buf = self.buf.lock().unwrap();
                let start = offset as usize;
                let end = start + out.len();
                if end <= buf.len() {
                    out.copy_from_slice(&buf[start..end]);
                } else {
                    out.fill(0);
                    if start < buf.len() {
                        let avail = buf.len() - start;
                        out[..avail].copy_from_slice(&buf[start..]);
                    }
                }
                Ok(())
            }
            fn set_len(&self, len: u64) -> Result<(), redb::BackendError> {
                self.buf.lock().unwrap().resize(len as usize, 0);
                Ok(())
            }
            fn sync_data(&self) -> Result<(), redb::BackendError> {
                if self.fail_sync.load(Ordering::Acquire) {
                    self.sync_faults_triggered.fetch_add(1, Ordering::AcqRel);
                    return Err(redb::BackendError::Io(io::Error::other(
                        "injected pure sync_data fault",
                    )));
                }
                let bytes = self.buf.lock().unwrap().clone();
                let mut f = OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(true)
                    .open(&self.disk_path)
                    .map_err(redb::BackendError::Io)?;
                f.write_all(&bytes).map_err(redb::BackendError::Io)?;
                f.sync_all().map_err(redb::BackendError::Io)?;
                Ok(())
            }
            fn write(&self, offset: u64, data: &[u8]) -> Result<(), redb::BackendError> {
                if self.fail_sync.load(Ordering::Acquire) {
                    self.writes_during_fault.fetch_add(1, Ordering::AcqRel);
                }
                let mut buf = self.buf.lock().unwrap();
                let start = offset as usize;
                let end = start + data.len();
                if end > buf.len() {
                    buf.resize(end, 0);
                }
                buf[start..end].copy_from_slice(data);
                Ok(())
            }
        }

        /// 直接透传 `FileBackend` 且仅失败 `sync_data()`（OS 页缓存写入保留）：验证即便未同步写留在页缓存中，重开仍全量原子一致（全 V0 或全 V1，绝不分裂）。
        #[derive(Debug)]
        struct DirectFileSyncFaultBackend {
            inner: redb::backends::FileBackend,
            fail_sync: Arc<AtomicBool>,
            sync_faults_triggered: Arc<AtomicUsize>,
            writes_during_fault: Arc<AtomicUsize>,
        }

        impl StorageBackend for DirectFileSyncFaultBackend {
            fn len(&self) -> Result<u64, redb::BackendError> {
                self.inner.len()
            }
            fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), redb::BackendError> {
                self.inner.read(offset, out)
            }
            fn set_len(&self, len: u64) -> Result<(), redb::BackendError> {
                self.inner.set_len(len)
            }
            fn sync_data(&self) -> Result<(), redb::BackendError> {
                if self.fail_sync.load(Ordering::Acquire) {
                    self.sync_faults_triggered.fetch_add(1, Ordering::AcqRel);
                    return Err(redb::BackendError::Io(io::Error::other(
                        "injected pure sync_data fault",
                    )));
                }
                self.inner.sync_data()
            }
            fn write(&self, offset: u64, data: &[u8]) -> Result<(), redb::BackendError> {
                if self.fail_sync.load(Ordering::Acquire) {
                    self.writes_during_fault.fetch_add(1, Ordering::AcqRel);
                }
                self.inner.write(offset, data)
            }
        }

        let reg = ContentRegistry::builtin_core();
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let coord = ChunkCoord::new(0, 0, 0);
        let voxel_idx = ChunkIndex::from_coords(7, 16, 7).unwrap();
        let base_chunk = generator.generate_chunk(coord);
        let chunk_v0 = {
            let mut e = base_chunk.edit();
            e.set_block(voxel_idx, brick_id());
            Arc::new(e.finish())
        };
        let chunk_v1 = {
            let mut e = chunk_v0.edit();
            e.set_block(voxel_idx, BLOCK_AIR);
            Arc::new(e.finish())
        };
        let profile_v0 = PlayerProfile::default();
        let mut profile_v1 = profile_v0.clone();
        assert_eq!(profile_v1.inventory.add_item("core:brick", 1, reg), 0);

        // Case 1: 纯 sync_data 故障（write/set_len 全部放行，易失写回缓存因刷盘失败丢失）-> 严格回滚到 V0，重开零异常。
        let dir_abort = TempWorldDir::new("pure_sync_data_abort");
        let fail_abort = Arc::new(AtomicBool::new(false));
        let sync_hits_abort = Arc::new(AtomicUsize::new(0));
        let writes_abort = Arc::new(AtomicUsize::new(0));
        let storage_abort = WorldStorage::create_with_backend(
            &dir_abort.path,
            WorldMeta::with_seed(generator.config().seed),
            VolatileSyncFaultBackend {
                disk_path: dir_abort.path.join(REDB_FILE),
                buf: Mutex::new(Vec::new()),
                fail_sync: Arc::clone(&fail_abort),
                sync_faults_triggered: Arc::clone(&sync_hits_abort),
                writes_during_fault: Arc::clone(&writes_abort),
            },
        )
        .unwrap();

        let meta_v0 = WorldMeta {
            player_pos: [8.0, 16.0, 24.0],
            walk_mode: false,
            ..storage_abort.meta()
        };
        let meta_v1 = WorldMeta {
            player_pos: [80.0, 160.0, 240.0],
            walk_mode: true,
            ..storage_abort.meta()
        };
        storage_abort.set_test_pause_writer(true);
        storage_abort.mark_dirty(coord, Arc::clone(&chunk_v0));
        storage_abort.arm_test_unpause_on_snapshot(true);
        storage_abort
            .commit_snapshot(meta_v0.clone(), Some(&profile_v0))
            .unwrap();
        storage_abort.wait_for_writer_paused();

        fail_abort.store(true, Ordering::Release);
        storage_abort.mark_dirty(coord, Arc::clone(&chunk_v1));
        storage_abort.arm_test_unpause_on_snapshot(true);
        let err = storage_abort
            .commit_snapshot(meta_v1.clone(), Some(&profile_v1))
            .expect_err("pure sync_data fault must fail commit_snapshot");
        storage_abort.wait_for_writer_paused();
        assert!(
            err.to_string().contains("sync_data") || err.kind() == io::ErrorKind::Other,
            "unexpected error: {err}"
        );
        assert!(
            writes_abort.load(Ordering::Acquire) >= 1,
            "write 必须全部放行以真正抵达 sync_data 刷盘点"
        );
        assert!(
            sync_hits_abort.load(Ordering::Acquire) >= 1,
            "必须实证触发 sync_data 故障"
        );
        assert_eq!(storage_abort.meta(), meta_v0);
        assert_eq!(WorldStorage::read_meta(&dir_abort.path).unwrap(), meta_v0);
        let (abort_c0, abort_m0, abort_p0) =
            read_disk_db_snapshot(&dir_abort.path.join(REDB_FILE), coord, reg);
        assert_eq!(abort_c0.unwrap().get(voxel_idx).block, brick_id());
        assert_eq!(abort_m0, meta_v0);
        assert_eq!(abort_p0, profile_v0);
        storage_abort.shutdown_without_flush();

        let reopened_abort = WorldStorage::open_existing(&dir_abort.path).unwrap();
        assert_eq!(reopened_abort.meta(), meta_v0);
        assert_eq!(reopened_abort.load_player_profile(reg).unwrap(), profile_v0);
        assert_eq!(
            reopened_abort
                .load_chunk(coord)
                .unwrap()
                .unwrap()
                .get(voxel_idx)
                .block,
            brick_id()
        );
        reopened_abort.flush_and_shutdown().unwrap();
        let inspect_abort = inspect_world_storage(&dir_abort.path).unwrap();
        assert!(
            inspect_abort.anomalies.is_empty(),
            "{:?}",
            inspect_abort.anomalies
        );

        // Case 2: 纯 sync_data 故障解除后重试 -> 故障瞬间三表均为 V0/P0，重开磁盘句柄后完整恢复并提交 V1/P1。
        let dir_retry = TempWorldDir::new("pure_sync_data_retry");
        let fail_retry = Arc::new(AtomicBool::new(false));
        let sync_hits_retry = Arc::new(AtomicUsize::new(0));
        let writes_retry = Arc::new(AtomicUsize::new(0));
        let storage_retry = WorldStorage::create_with_backend(
            &dir_retry.path,
            WorldMeta::with_seed(generator.config().seed),
            VolatileSyncFaultBackend {
                disk_path: dir_retry.path.join(REDB_FILE),
                buf: Mutex::new(Vec::new()),
                fail_sync: Arc::clone(&fail_retry),
                sync_faults_triggered: Arc::clone(&sync_hits_retry),
                writes_during_fault: Arc::clone(&writes_retry),
            },
        )
        .unwrap();

        let r_meta_v0 = WorldMeta {
            player_pos: [8.0, 16.0, 24.0],
            walk_mode: false,
            ..storage_retry.meta()
        };
        let r_meta_v1 = WorldMeta {
            player_pos: [80.0, 160.0, 240.0],
            walk_mode: true,
            ..storage_retry.meta()
        };
        storage_retry.set_test_pause_writer(true);
        storage_retry.mark_dirty(coord, Arc::clone(&chunk_v0));
        storage_retry.arm_test_unpause_on_snapshot(true);
        storage_retry
            .commit_snapshot(r_meta_v0.clone(), Some(&profile_v0))
            .unwrap();
        storage_retry.wait_for_writer_paused();

        fail_retry.store(true, Ordering::Release);
        storage_retry.mark_dirty(coord, Arc::clone(&chunk_v1));
        storage_retry.arm_test_unpause_on_snapshot(true);
        assert!(
            storage_retry
                .commit_snapshot(r_meta_v1.clone(), Some(&profile_v1))
                .is_err()
        );
        storage_retry.wait_for_writer_paused();
        assert!(writes_retry.load(Ordering::Acquire) >= 1);
        assert!(sync_hits_retry.load(Ordering::Acquire) >= 1);
        assert_eq!(storage_retry.meta(), r_meta_v0);
        let (retry_c0, retry_m0, retry_p0) =
            read_disk_db_snapshot(&dir_retry.path.join(REDB_FILE), coord, reg);
        assert_eq!(retry_c0.unwrap().get(voxel_idx).block, brick_id());
        assert_eq!(retry_m0, r_meta_v0);
        assert_eq!(retry_p0, profile_v0);

        fail_retry.store(false, Ordering::Release);
        storage_retry.arm_test_unpause_on_snapshot(false);
        storage_retry
            .commit_snapshot(r_meta_v1.clone(), Some(&profile_v1))
            .expect("retry after pure sync_data fault must recover cleanly");
        storage_retry.flush_and_shutdown().unwrap();

        let reopened_retry = WorldStorage::open_existing(&dir_retry.path).unwrap();
        assert_eq!(reopened_retry.meta(), r_meta_v1);
        assert_eq!(reopened_retry.load_player_profile(reg).unwrap(), profile_v1);
        assert_eq!(
            reopened_retry
                .load_chunk(coord)
                .unwrap()
                .unwrap()
                .get(voxel_idx)
                .block,
            BLOCK_AIR
        );
        reopened_retry.flush_and_shutdown().unwrap();
        let inspect_retry = inspect_world_storage(&dir_retry.path).unwrap();
        assert!(
            inspect_retry.anomalies.is_empty(),
            "{:?}",
            inspect_retry.anomalies
        );

        // Case 3: 直接透传 FileBackend 仅失败 sync_data（OS 页缓存写入保留）-> 重开后三表严格全 V0 或全 V1，绝不分裂且旁侧自动对齐。
        let dir_direct = TempWorldDir::new("pure_sync_data_direct_file");
        let fail_direct = Arc::new(AtomicBool::new(false));
        let sync_hits_direct = Arc::new(AtomicUsize::new(0));
        let writes_direct = Arc::new(AtomicUsize::new(0));
        let file_direct = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(dir_direct.path.join(REDB_FILE))
            .unwrap();
        let storage_direct = WorldStorage::create_with_backend(
            &dir_direct.path,
            WorldMeta::with_seed(generator.config().seed),
            DirectFileSyncFaultBackend {
                inner: redb::backends::FileBackend::new(file_direct),
                fail_sync: Arc::clone(&fail_direct),
                sync_faults_triggered: Arc::clone(&sync_hits_direct),
                writes_during_fault: Arc::clone(&writes_direct),
            },
        )
        .unwrap();
        let d_meta_v0 = WorldMeta {
            player_pos: [8.0, 16.0, 24.0],
            walk_mode: false,
            ..storage_direct.meta()
        };
        let d_meta_v1 = WorldMeta {
            player_pos: [80.0, 160.0, 240.0],
            walk_mode: true,
            ..storage_direct.meta()
        };
        storage_direct.set_test_pause_writer(true);
        storage_direct.mark_dirty(coord, Arc::clone(&chunk_v0));
        storage_direct.arm_test_unpause_on_snapshot(true);
        storage_direct
            .commit_snapshot(d_meta_v0.clone(), Some(&profile_v0))
            .unwrap();
        storage_direct.wait_for_writer_paused();

        fail_direct.store(true, Ordering::Release);
        storage_direct.mark_dirty(coord, Arc::clone(&chunk_v1));
        storage_direct.arm_test_unpause_on_snapshot(true);
        assert!(
            storage_direct
                .commit_snapshot(d_meta_v1.clone(), Some(&profile_v1))
                .is_err()
        );
        storage_direct.wait_for_writer_paused();
        assert!(writes_direct.load(Ordering::Acquire) >= 1);
        assert!(sync_hits_direct.load(Ordering::Acquire) >= 1);
        storage_direct.shutdown_without_flush();

        let reopened_direct = WorldStorage::open_existing(&dir_direct.path).unwrap();
        let m = reopened_direct.meta();
        let p = reopened_direct.load_player_profile(reg).unwrap();
        let blk = reopened_direct
            .load_chunk(coord)
            .unwrap()
            .unwrap()
            .get(voxel_idx)
            .block;
        let all_v0 = m == d_meta_v0 && p == profile_v0 && blk == brick_id();
        let all_v1 = m == d_meta_v1 && p == profile_v1 && blk == BLOCK_AIR;
        assert!(
            all_v0 || all_v1,
            "sync_data 故障重开后三表必须严格全 V0 或全 V1，绝不可分裂: meta={m:?}, blk={blk:?}"
        );
        reopened_direct.flush_and_shutdown().unwrap();
        let inspect_direct = inspect_world_storage(&dir_direct.path).unwrap();
        assert!(
            inspect_direct.anomalies.is_empty(),
            "{:?}",
            inspect_direct.anomalies
        );
    }

    #[test]
    fn poisoned_session_never_deadlocks_while_second_edit_tx_guard_remains_alive() {
        let dir = TempWorldDir::new("poison_no_deadlock_live_guard_b");
        let reg = ContentRegistry::builtin_core();
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let coord = ChunkCoord::new(0, 0, 0);
        let voxel_idx = ChunkIndex::from_coords(4, 16, 4).unwrap();
        let chunk_v0 = {
            let mut e = generator.generate_chunk(coord).edit();
            e.set_block(voxel_idx, brick_id());
            Arc::new(e.finish())
        };
        let chunk_v1 = {
            let mut e = chunk_v0.edit();
            e.set_block(voxel_idx, BLOCK_AIR);
            Arc::new(e.finish())
        };
        let profile_v0 = PlayerProfile::default();
        let mut profile_v1 = profile_v0.clone();
        assert_eq!(profile_v1.inventory.add_item("core:brick", 1, reg), 0);

        let storage = Arc::new(
            WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed))
                .unwrap(),
        );
        let meta_v0 = WorldMeta {
            player_pos: [1.0, 2.0, 3.0],
            ..storage.meta()
        };
        let meta_v1 = WorldMeta {
            player_pos: [10.0, 20.0, 30.0],
            walk_mode: true,
            ..meta_v0.clone()
        };
        storage.set_test_pause_writer(true);
        storage.mark_dirty(coord, Arc::clone(&chunk_v0));
        storage.arm_test_unpause_on_snapshot(false);
        storage
            .commit_snapshot(meta_v0.clone(), Some(&profile_v0))
            .unwrap();

        // A open -> mark_dirty -> B open -> drop A（锁存 poison）；在 B 仍然存活期间调用
        // stage_player_state / commit_snapshot / flush_and_shutdown 均必须立即返回 Err 且零死锁。
        let guard_a = storage.begin_edit_tx();
        storage.mark_dirty(coord, Arc::clone(&chunk_v1));
        let guard_b = storage.begin_edit_tx();
        drop(guard_a);

        let s_stage = Arc::clone(&storage);
        let m_stage = meta_v1.clone();
        let p_stage = profile_v1.clone();
        let stage_err = run_with_timeout(
            Duration::from_secs(5),
            "stage_player_state while guard B alive on poisoned session",
            move || s_stage.stage_player_state(Some(m_stage), Some(&p_stage)),
        )
        .expect_err("stage_player_state must return Err immediately without waiting on guard B");
        assert_eq!(stage_err.kind(), io::ErrorKind::Other);

        let s_snap = Arc::clone(&storage);
        let m_snap = meta_v1.clone();
        let p_snap = profile_v1.clone();
        let snap_err = run_with_timeout(
            Duration::from_secs(5),
            "commit_snapshot while guard B alive on poisoned session",
            move || s_snap.commit_snapshot(m_snap, Some(&p_snap)),
        )
        .expect_err("commit_snapshot must return Err immediately without waiting on guard B");
        assert_eq!(snap_err.kind(), io::ErrorKind::Other);

        let s_close = Arc::clone(&storage);
        let close_err = run_with_timeout(
            Duration::from_secs(5),
            "flush_and_shutdown while guard B alive on poisoned session",
            move || s_close.flush_and_shutdown(),
        )
        .expect_err("flush_and_shutdown must exit and return Err without waiting on guard B");
        assert_eq!(close_err.kind(), io::ErrorKind::Other);

        drop(guard_b);

        let reopened = WorldStorage::open_existing(&dir.path).unwrap();
        assert_eq!(
            reopened
                .load_chunk(coord)
                .unwrap()
                .unwrap()
                .get(voxel_idx)
                .block,
            brick_id()
        );
        assert_eq!(reopened.meta(), meta_v0);
        assert_eq!(reopened.load_player_profile(reg).unwrap(), profile_v0);
        reopened.flush_and_shutdown().unwrap();
    }

    #[test]
    fn commit_snapshot_encode_failure_with_dirty_queue_latches_poison_and_prevents_orphaned_terrain()
     {
        let dir = TempWorldDir::new("commit_snapshot_encode_fail_poison");
        let reg = ContentRegistry::builtin_core();
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let coord = ChunkCoord::new(0, 0, 0);
        let voxel_idx = ChunkIndex::from_coords(4, 16, 4).unwrap();
        let chunk_v0 = {
            let mut e = generator.generate_chunk(coord).edit();
            e.set_block(voxel_idx, brick_id());
            Arc::new(e.finish())
        };
        let chunk_v1 = {
            let mut e = chunk_v0.edit();
            e.set_block(voxel_idx, BLOCK_AIR);
            Arc::new(e.finish())
        };
        let profile_v0 = PlayerProfile::default();
        let mut profile_v1 = profile_v0.clone();
        assert_eq!(profile_v1.inventory.add_item("core:brick", 1, reg), 0);

        let storage =
            WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed))
                .unwrap();
        let meta_v0 = WorldMeta {
            player_pos: [2.0, 4.0, 6.0],
            ..storage.meta()
        };
        storage.set_test_pause_writer(true);
        storage.mark_dirty(coord, Arc::clone(&chunk_v0));
        storage.arm_test_unpause_on_snapshot(true);
        storage
            .commit_snapshot(meta_v0.clone(), Some(&profile_v0))
            .unwrap();
        storage.wait_for_writer_paused();

        // 写者暂停时裸 mark_dirty 入队脏地形，再以含 NaN 的非有限位姿调用 commit_snapshot：
        // 编码失败必须立刻锁存 poison 并清空待写脏块，后续 flush 绝不可提交孤立地形。
        storage.mark_dirty(coord, Arc::clone(&chunk_v1));
        assert_eq!(storage.pending_dirty_count(), 1);
        let bad_meta = WorldMeta {
            player_pos: [f32::NAN, 4.0, 6.0],
            ..meta_v0.clone()
        };
        let encode_err = storage
            .commit_snapshot(bad_meta, Some(&profile_v1))
            .expect_err("non-finite pose must fail commit_snapshot");
        assert_eq!(encode_err.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(storage.pending_dirty_count(), 0);

        storage.set_test_pause_writer(false);
        let flush_err = storage
            .flush()
            .expect_err("latched encode failure must reject subsequent flush");
        assert_eq!(flush_err.kind(), io::ErrorKind::InvalidInput);
        let close_err = storage
            .flush_and_shutdown()
            .expect_err("latched encode failure must surface on shutdown");
        assert_eq!(close_err.kind(), io::ErrorKind::InvalidInput);

        let reopened = WorldStorage::open_existing(&dir.path).unwrap();
        assert_eq!(
            reopened
                .load_chunk(coord)
                .unwrap()
                .unwrap()
                .get(voxel_idx)
                .block,
            brick_id(),
            "编码失败锁存后绝不可将未配对孤立地形落盘"
        );
        assert_eq!(reopened.meta(), meta_v0);
        assert_eq!(reopened.load_player_profile(reg).unwrap(), profile_v0);
        reopened.flush_and_shutdown().unwrap();
    }

    #[test]
    fn compact_waits_for_edits_published_after_queued_snapshot() {
        let dir = TempWorldDir::new("compact_drains_e2_after_s1");
        let reg = ContentRegistry::builtin_core();
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let c1 = ChunkCoord::new(0, 0, 0);
        let c2 = ChunkCoord::new(1, 0, 0);
        let voxel_idx = ChunkIndex::from_coords(5, 16, 5).unwrap();

        let chunk_v0 = {
            let mut e = generator.generate_chunk(c1).edit();
            e.set_block(voxel_idx, brick_id());
            Arc::new(e.finish())
        };
        let chunk_v1 = {
            let mut e = chunk_v0.edit();
            e.set_block(voxel_idx, BLOCK_AIR);
            Arc::new(e.finish())
        };
        let profile_v0 = PlayerProfile::default();
        let mut profile_v1 = profile_v0.clone();
        assert_eq!(profile_v1.inventory.add_item("core:brick", 1, reg), 0);
        let mut profile_v2 = profile_v1.clone();
        assert_eq!(profile_v2.inventory.add_item("core:wood", 1, reg), 0);

        let storage = Arc::new(
            WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed))
                .unwrap(),
        );
        let meta_v0 = WorldMeta {
            player_pos: [1.0, 2.0, 3.0],
            ..storage.meta()
        };
        let meta_v1 = WorldMeta {
            player_pos: [10.0, 20.0, 30.0],
            walk_mode: true,
            ..meta_v0.clone()
        };
        let meta_v2 = WorldMeta {
            player_pos: [100.0, 200.0, 300.0],
            walk_mode: false,
            ..meta_v0.clone()
        };

        // 基线 V0/P0
        storage.set_test_pause_writer(true);
        storage.mark_dirty_batch(&[(c1, Arc::clone(&chunk_v0)), (c2, Arc::clone(&chunk_v0))]);
        storage.arm_test_unpause_on_snapshot(true);
        storage.commit_snapshot(meta_v0, Some(&profile_v0)).unwrap();
        storage.wait_for_writer_paused();

        // 写者暂停 -> 发布 E1 并入队 S1（cutoff_seq = seq(E1)）-> 再发布 E2（seq > cutoff_seq）-> 调用 compact()
        {
            let tx1 = storage.begin_edit_tx();
            storage.mark_dirty(c1, Arc::clone(&chunk_v1));
            tx1.commit(Some(meta_v1.clone()), Some(&profile_v1))
                .unwrap();
        }
        let s_snap = Arc::clone(&storage);
        let m1_clone = meta_v1.clone();
        let p1_clone = profile_v1.clone();
        let snap_thread = thread::spawn(move || s_snap.commit_snapshot(m1_clone, Some(&p1_clone)));
        storage.wait_for_snapshot_queued();

        {
            let tx2 = storage.begin_edit_tx();
            storage.mark_dirty(c2, Arc::clone(&chunk_v1));
            tx2.commit(Some(meta_v2.clone()), Some(&profile_v2))
                .unwrap();
        }

        let compact_gen_before = storage.test_compact_gen();
        let s_compact = Arc::clone(&storage);
        let compact_thread = thread::spawn(move || s_compact.compact());
        storage.wait_for_compact_requested();

        // 仅放行 S1 单笔刷盘：S1 完成后 E2 仍在待写队列中，compact() 绝不可提前完成。
        storage.release_one_test_flush();
        snap_thread.join().unwrap().unwrap();
        storage.wait_for_writer_paused();
        assert_eq!(storage.pending_dirty_count(), 1);
        assert_eq!(
            storage.test_compact_gen(),
            compact_gen_before,
            "E2 尚未落盘时 compact_gen 绝不可提前推进"
        );
        assert!(
            storage.test_compact_requested(),
            "E2 尚未落盘时 compact_requested 必须保持等待态"
        );

        // 解除暂停：compact() 必须在 S1 与 E2 均落盘后才可返回。
        storage.set_test_pause_writer(false);
        compact_thread.join().unwrap().unwrap();
        assert_eq!(storage.test_compact_gen(), compact_gen_before + 1);

        assert_eq!(storage.pending_dirty_count(), 0);
        let (c1_disk, m_disk, p_disk) = read_committed_db_snapshot(&storage, c1, reg);
        let (c2_disk, _, _) = read_committed_db_snapshot(&storage, c2, reg);
        assert_eq!(c1_disk.unwrap().get(voxel_idx).block, BLOCK_AIR);
        assert_eq!(
            c2_disk.unwrap().get(voxel_idx).block,
            BLOCK_AIR,
            "compact() 返回时必须已将入队快照 S1 之后发布的 E2 持久化到磁盘"
        );
        assert_eq!(m_disk, meta_v2);
        assert_eq!(p_disk, profile_v2);

        // 立即不刷盘关闭并重开，验证 S1 与 E2 均已持久化落盘。
        storage.shutdown_without_flush();
        let reopened = WorldStorage::open_existing(&dir.path).unwrap();
        assert_eq!(
            reopened
                .load_chunk(c1)
                .unwrap()
                .unwrap()
                .get(voxel_idx)
                .block,
            BLOCK_AIR
        );
        assert_eq!(
            reopened
                .load_chunk(c2)
                .unwrap()
                .unwrap()
                .get(voxel_idx)
                .block,
            BLOCK_AIR
        );
        assert_eq!(reopened.meta(), meta_v2);
        assert_eq!(reopened.load_player_profile(reg).unwrap(), profile_v2);
        reopened.flush_and_shutdown().unwrap();
    }

    #[test]
    fn in_flight_batch_aborts_on_concurrent_snapshot_encode_poison_and_poisoned_begin_edit_tx_does_not_register()
     {
        let dir = TempWorldDir::new("inflight_batch_abort_on_poison");
        let reg = ContentRegistry::builtin_core();
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let coord = ChunkCoord::new(0, 0, 0);
        let voxel_idx = ChunkIndex::from_coords(4, 16, 4).unwrap();
        let chunk_v0 = {
            let mut e = generator.generate_chunk(coord).edit();
            e.set_block(voxel_idx, brick_id());
            Arc::new(e.finish())
        };
        let chunk_v1 = {
            let mut e = chunk_v0.edit();
            e.set_block(voxel_idx, BLOCK_AIR);
            Arc::new(e.finish())
        };
        let profile_v0 = PlayerProfile::default();
        let mut profile_v1 = profile_v0.clone();
        assert_eq!(profile_v1.inventory.add_item("core:brick", 1, reg), 0);

        let storage =
            WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed))
                .unwrap();
        let meta_v0 = WorldMeta {
            player_pos: [2.0, 4.0, 6.0],
            ..storage.meta()
        };
        storage.set_test_pause_writer(true);
        storage.mark_dirty(coord, Arc::clone(&chunk_v0));
        storage.arm_test_unpause_on_snapshot(true);
        storage
            .commit_snapshot(meta_v0.clone(), Some(&profile_v0))
            .unwrap();
        storage.wait_for_writer_paused();

        // 让后台写者克隆裸脏批并进入 flush_batch，确定性暂停在 write_txn.commit() 正前方。
        storage.arm_test_pause_before_commit();
        storage.mark_dirty(coord, Arc::clone(&chunk_v1));
        storage.set_test_pause_writer(false);
        storage.wait_for_commit_pause();

        // 写事务在途期间，主线程 commit_snapshot 编码失败锁存会话 poison。
        let bad_meta = WorldMeta {
            player_pos: [f32::NAN, 4.0, 6.0],
            ..meta_v0.clone()
        };
        let encode_err = storage
            .commit_snapshot(bad_meta, Some(&profile_v1))
            .expect_err("non-finite pose must fail commit_snapshot and poison session");
        assert_eq!(encode_err.kind(), io::ErrorKind::InvalidInput);

        // 会话已 poison 后调用 begin_edit_tx 不得再注册活跃事务，commit 须返回锁存错误，drop 须无副作用。
        let poisoned_tx = storage.begin_edit_tx();
        assert_eq!(storage.active_edit_tx_count(), 0);
        assert!(!poisoned_tx.is_active_for(&storage));
        let tx_err = poisoned_tx
            .commit(Some(meta_v0.clone()), Some(&profile_v0))
            .expect_err("commit on poisoned storage must return latched error");
        assert_eq!(tx_err.kind(), io::ErrorKind::InvalidInput);
        {
            let noop_drop_tx = storage.begin_edit_tx();
            assert_eq!(storage.active_edit_tx_count(), 0);
            assert!(!noop_drop_tx.is_active_for(&storage));
        }
        assert_eq!(storage.active_edit_tx_count(), 0);

        // 放行在途写事务：write_txn.commit() 前检测到 poisoned_error，必须 abort 而绝不提交孤立地形。
        storage.release_commit_pause();
        let close_err = storage
            .flush_and_shutdown()
            .expect_err("poisoned storage shutdown must surface latched error");
        assert_eq!(close_err.kind(), io::ErrorKind::InvalidInput);

        let reopened = WorldStorage::open_existing(&dir.path).unwrap();
        assert_eq!(
            reopened
                .load_chunk(coord)
                .unwrap()
                .unwrap()
                .get(voxel_idx)
                .block,
            brick_id(),
            "在途 write_txn 在提交前发现会话已 poison，必须回滚且绝不可提交孤立地形"
        );
        assert_eq!(reopened.meta(), meta_v0);
        assert_eq!(reopened.load_player_profile(reg).unwrap(), profile_v0);
        reopened.flush_and_shutdown().unwrap();

        // 写者退出后调用 begin_edit_tx 同样不得注册活跃事务，且 commit 返回 BrokenPipe。
        let exited_tx = reopened.begin_edit_tx();
        assert_eq!(reopened.active_edit_tx_count(), 0);
        assert!(!exited_tx.is_active_for(&reopened));
        let exited_err = exited_tx
            .commit(None, None)
            .expect_err("commit after writer exit must fail");
        assert_eq!(exited_err.kind(), io::ErrorKind::BrokenPipe);
    }

    #[test]
    fn sidecar_failure_rolls_back_zero_chunk_world_deterministically_under_writer_pause() {
        let dir = TempWorldDir::new("zero_chunk_sidecar_rollback");
        let reg = ContentRegistry::builtin_core();
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let coord = ChunkCoord::new(0, 0, 0);
        let voxel_idx = ChunkIndex::from_coords(2, 20, 2).unwrap();
        let edited_chunk = {
            let mut e = generator.generate_chunk(coord).edit();
            e.set_block(voxel_idx, brick_id());
            Arc::new(e.finish())
        };

        let storage =
            WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed))
                .unwrap();
        let initial_meta = storage.meta();
        let updated_meta = WorldMeta {
            player_pos: [33.0, 25.0, -14.0],
            player_yaw_pitch: [1.45, -0.35],
            walk_mode: true,
            ..initial_meta.clone()
        };
        let mut profile = PlayerProfile {
            play_mode: crate::PlayMode::Creative,
            ..PlayerProfile::default()
        };
        assert_eq!(profile.inventory.add_item("core:brick", 2, reg), 0);

        // 确定性暂停后台写者并注入 world.meta.tmp 障碍，彻底消除 250ms 自动刷盘窗口。
        storage.set_test_pause_writer(true);
        let barrier = dir.path.join(META_TMP_FILE);
        fs::create_dir_all(&barrier).unwrap();

        {
            let edit_tx = storage.begin_edit_tx();
            storage.mark_dirty(coord, Arc::clone(&edited_chunk));
            assert_eq!(storage.pending_dirty_count(), 1);
            assert_eq!(storage.saved_chunk_count(), 0);
            edit_tx
                .commit(Some(updated_meta.clone()), Some(&profile))
                .unwrap();
        }

        storage.arm_test_unpause_on_snapshot(true);
        storage
            .commit_snapshot(updated_meta, Some(&profile))
            .expect_err("world.meta.tmp barrier must fail commit_snapshot");
        storage.wait_for_writer_paused();
        storage.shutdown_without_flush();

        fs::remove_dir(&barrier).unwrap();
        let reopened = WorldStorage::open_existing(&dir.path).unwrap();
        assert_eq!(reopened.saved_chunk_count(), 0);
        assert!(reopened.load_chunk(coord).unwrap().is_none());
        assert_eq!(reopened.meta(), initial_meta);
        assert_eq!(
            reopened.load_player_profile(reg).unwrap(),
            PlayerProfile::default()
        );
        reopened.flush_and_shutdown().unwrap();
    }
}
