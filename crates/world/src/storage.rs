use std::{
    collections::HashMap,
    fs::{self, File, OpenOptions},
    io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{Arc, Condvar, Mutex, RwLock},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use voxel::{ChunkCoord, ChunkData};

use crate::worldgen::TerrainConfig;

const META_FILE: &str = "world.meta";
const META_TMP_FILE: &str = "world.meta.tmp";
const LOG_FILE: &str = "chunks.log";
const LOG_TMP_FILE: &str = "chunks.log.tmp";

const META_MAGIC: &[u8; 4] = b"VDMT";
const PALETTE_MAGIC: &[u8; 4] = b"VDPL";
const META_FORMAT_VERSION: u32 = 1;
const META_SIZE: usize = 41;

const RECORD_MAGIC: &[u8; 4] = b"VDRC";
const RECORD_HEADER_SIZE: usize = 36;
const MAX_RECORD_PAYLOAD: u32 = 4 * 1024 * 1024;

const COALESCE_WINDOW: Duration = Duration::from_millis(250);
const BATCH_FLUSH_CHUNKS: usize = 64;
const AUTO_COMPACT_MIN_BYTES: u64 = 2 * 1024 * 1024;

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
}

#[derive(Debug, Clone, Copy)]
struct RecordLoc {
    offset: u64,
    payload_len: u32,
}

#[derive(Default)]
struct DiskState {
    index: HashMap<ChunkCoord, RecordLoc>,
    total_records: usize,
    log_bytes: u64,
}

struct PendingEntry {
    chunk: Arc<ChunkData>,
    seq: u64,
}

#[derive(Default)]
struct SharedState {
    pending: HashMap<ChunkCoord, PendingEntry>,
    next_seq: u64,
    flushed_seq: u64,
    flush_requested_seq: u64,
    compact_requested: bool,
    compact_gen: u64,
    shutdown: bool,
    discard_pending: bool,
    writer_exited: bool,
    last_error: Option<(io::ErrorKind, String)>,
}

/// 零阻塞后台单写者脏区块持久化存储（仅保存被修改过的 L0 Chunk）。
pub struct WorldStorage {
    dir: PathBuf,
    meta: Mutex<WorldMeta>,
    meta_write_lock: Mutex<()>,
    shared: Arc<Mutex<SharedState>>,
    cvar: Arc<Condvar>,
    disk: Arc<RwLock<DiskState>>,
    read_file: Arc<Mutex<Option<File>>>,
    join_handle: Mutex<Option<JoinHandle<()>>>,
}

impl WorldStorage {
    /// 打开或初始化世界存储目录（存在 `world.meta` 时以其为准；存在 `chunks.log` 时单遍扫描建立索引并自愈半写尾）。
    pub fn open(dir: impl AsRef<Path>, default_seed: u64) -> io::Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;
        cleanup_stale_tmp(&dir);

        let meta_path = dir.join(META_FILE);
        let meta = if meta_path.exists() {
            Self::read_meta(&dir)?
        } else {
            let initial = WorldMeta::with_seed(default_seed);
            write_meta_atomic(&dir, &initial)?;
            initial
        };

        let log_path = dir.join(LOG_FILE);
        let mut scan_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&log_path)?;
        let mut disk_state = scan_log(&mut scan_file)?;
        drop(scan_file);

        let read_handle = File::open(&log_path)?;
        let mut write_handle = Some(
            OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(false)
                .open(&log_path)?,
        );

        let shared = Arc::new(Mutex::new(SharedState::default()));
        let cvar = Arc::new(Condvar::new());
        let disk = Arc::new(RwLock::new(DiskState::default()));
        let read_file = Arc::new(Mutex::new(Some(read_handle)));

        if should_auto_compact(
            disk_state.total_records,
            disk_state.index.len(),
            disk_state.log_bytes,
        ) {
            *disk.write().map_err(|_| lock_poisoned())? = disk_state;
            compact_log(&dir, &disk, &read_file, &mut write_handle)?;
        } else {
            disk_state.index.shrink_to_fit();
            *disk.write().map_err(|_| lock_poisoned())? = disk_state;
        }

        let writer_dir = dir.clone();
        let writer_shared = Arc::clone(&shared);
        let writer_cvar = Arc::clone(&cvar);
        let writer_disk = Arc::clone(&disk);
        let writer_read = Arc::clone(&read_file);
        let handle = thread::Builder::new()
            .name("verdantor-storage".to_owned())
            .spawn(move || {
                writer_loop(
                    writer_dir,
                    writer_shared,
                    writer_cvar,
                    writer_disk,
                    writer_read,
                    write_handle,
                );
            })?;

        Ok(Self {
            dir,
            meta: Mutex::new(meta),
            meta_write_lock: Mutex::new(()),
            shared,
            cvar,
            disk,
            read_file,
            join_handle: Mutex::new(Some(handle)),
        })
    }

    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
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

    pub(crate) fn write_initial_meta(dir: &Path, meta: &WorldMeta) -> io::Result<()> {
        write_meta_atomic(dir, meta)
    }

    /// 原子覆盖写入 `world.meta`（`world.meta.tmp` -> `sync_all` -> 替换）。
    pub fn save_meta(&self, meta: WorldMeta) -> io::Result<()> {
        let _guard = self.meta_write_lock.lock().map_err(|_| lock_poisoned())?;
        write_meta_atomic(&self.dir, &meta)?;
        *self.meta.lock().map_err(|_| lock_poisoned())? = meta;
        Ok(())
    }

    /// 零阻塞标记 L0 脏区块（主线程仅做内存插入与唤醒后台单写者）。
    pub fn mark_dirty(&self, coord: ChunkCoord, chunk: Arc<ChunkData>) {
        if let Ok(mut state) = self.shared.lock() {
            state.next_seq += 1;
            let seq = state.next_seq;
            state.pending.insert(coord, PendingEntry { chunk, seq });
            let urgent = state.pending.len() >= BATCH_FLUSH_CHUNKS || state.shutdown;
            drop(state);
            if urgent {
                self.cvar.notify_all();
            } else {
                self.cvar.notify_one();
            }
        }
    }

    /// 写后立读一致性加载：先 O(1) 查内存未刷盘 `pending`，再查 `disk_index`；均未命中返回 `Ok(None)`。
    pub fn load_chunk(&self, coord: ChunkCoord) -> io::Result<Option<Arc<ChunkData>>> {
        {
            let state = self.shared.lock().map_err(|_| lock_poisoned())?;
            if let Some(entry) = state.pending.get(&coord) {
                return Ok(Some(Arc::clone(&entry.chunk)));
            }
        }

        let buf = {
            let disk = self.disk.read().map_err(|_| lock_poisoned())?;
            let Some(&loc) = disk.index.get(&coord) else {
                return Ok(None);
            };
            let mut read_guard = self.read_file.lock().map_err(|_| lock_poisoned())?;
            let file = read_guard
                .as_mut()
                .ok_or_else(|| io::Error::other("chunks.log read handle unavailable"))?;
            let total_len = RECORD_HEADER_SIZE + loc.payload_len as usize;
            let mut buf = vec![0_u8; total_len];
            file.seek(SeekFrom::Start(loc.offset))?;
            file.read_exact(&mut buf)?;
            buf
        };

        let header = parse_record_header(&buf[..RECORD_HEADER_SIZE])?;
        if header.coord != coord || header.payload_len as usize + RECORD_HEADER_SIZE != buf.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "chunks.log record header mismatch",
            ));
        }
        if crc32(&buf[8..]) != header.crc32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "chunks.log record CRC32 mismatch",
            ));
        }
        let chunk = ChunkData::decode_bytes(&buf[RECORD_HEADER_SIZE..])?;
        Ok(Some(Arc::new(chunk)))
    }

    #[must_use]
    pub fn saved_chunk_count(&self) -> usize {
        self.disk.read().map(|d| d.index.len()).unwrap_or(0)
    }

    #[must_use]
    pub fn pending_dirty_count(&self) -> usize {
        self.shared.lock().map(|s| s.pending.len()).unwrap_or(0)
    }

    /// 返回当前已持久化或待落盘的全部脏 L0 区块坐标集合（零负载读取）。
    #[must_use]
    pub fn dirty_coords(&self) -> Vec<ChunkCoord> {
        let mut coords: Vec<ChunkCoord> = self
            .disk
            .read()
            .map(|d| d.index.keys().copied().collect())
            .unwrap_or_default();
        if let Ok(state) = self.shared.lock()
            && !state.pending.is_empty()
        {
            coords.extend(state.pending.keys().copied());
            coords.sort_unstable();
            coords.dedup();
        }
        coords
    }

    #[must_use]
    pub fn stats(&self) -> StorageStats {
        let pending_dirty = self.pending_dirty_count();
        let disk = self
            .disk
            .read()
            .map(|d| (d.index.len(), d.log_bytes, d.total_records));
        let (saved_chunks, log_bytes, total_records) = disk.unwrap_or((0, 0, 0));
        StorageStats {
            saved_chunks,
            pending_dirty,
            log_bytes,
            total_records,
        }
    }

    /// 立即唤醒后台写者并将所有当前待写脏块落盘且 `sync_data`（保持后台线程运行）。
    pub fn flush(&self) -> io::Result<()> {
        let mut state = self.shared.lock().map_err(|_| lock_poisoned())?;
        if let Some((kind, msg)) = state.last_error.take() {
            return Err(io::Error::new(kind, msg));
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
            if let Some((kind, msg)) = state.last_error.take() {
                return Err(io::Error::new(kind, msg));
            }
            state = self.cvar.wait(state).map_err(|_| lock_poisoned())?;
        }
        if let Some((kind, msg)) = state.last_error.take() {
            return Err(io::Error::new(kind, msg));
        }
        Ok(())
    }

    /// 排空待写脏块并对 `chunks.log` 执行一次紧凑重整（消除历史覆盖产生的死记录）。
    pub fn compact(&self) -> io::Result<()> {
        let mut state = self.shared.lock().map_err(|_| lock_poisoned())?;
        if state.writer_exited {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "storage writer thread has exited",
            ));
        }
        let target_seq = state.next_seq;
        let target_gen = state.compact_gen + 1;
        state.flush_requested_seq = state.flush_requested_seq.max(target_seq);
        state.compact_requested = true;
        self.cvar.notify_all();
        while state.compact_gen < target_gen && !state.writer_exited {
            if let Some((kind, msg)) = state.last_error.take() {
                return Err(io::Error::new(kind, msg));
            }
            state = self.cvar.wait(state).map_err(|_| lock_poisoned())?;
        }
        if let Some((kind, msg)) = state.last_error.take() {
            return Err(io::Error::new(kind, msg));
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
        if let Some((kind, msg)) = state.last_error.take() {
            return Err(io::Error::new(kind, msg));
        }
        Ok(())
    }

    /// 优雅关闭：唤醒后台线程排空全部脏块、执行 `sync_data`（必要时 compact）并安全 `join` 退出（幂等）。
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

    /// 立即丢弃未刷盘脏块队列并退出后台写者线程（不刷盘、不紧凑重整），供显式“放弃并返回标题”使用。
    pub fn shutdown_without_flush(&self) {
        if let Ok(mut state) = self.shared.lock() {
            state.discard_pending = true;
            state.pending.clear();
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

struct ParsedHeader {
    crc32: u32,
    coord: ChunkCoord,
    payload_len: u32,
}

fn parse_record_header(header: &[u8]) -> io::Result<ParsedHeader> {
    if header.len() != RECORD_HEADER_SIZE || &header[0..4] != RECORD_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid chunk record magic",
        ));
    }
    let crc = u32::from_le_bytes(header[4..8].try_into().expect("4 bytes"));
    let x = i64::from_le_bytes(header[8..16].try_into().expect("8 bytes"));
    let y = i64::from_le_bytes(header[16..24].try_into().expect("8 bytes"));
    let z = i64::from_le_bytes(header[24..32].try_into().expect("8 bytes"));
    let payload_len = u32::from_le_bytes(header[32..36].try_into().expect("4 bytes"));
    if payload_len == 0 || payload_len > MAX_RECORD_PAYLOAD {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid chunk record payload_len",
        ));
    }
    Ok(ParsedHeader {
        crc32: crc,
        coord: ChunkCoord::new(x, y, z),
        payload_len,
    })
}

fn scan_log(file: &mut File) -> io::Result<DiskState> {
    let (disk, file_len) = scan_log_readonly(file)?;
    if disk.log_bytes < file_len {
        file.set_len(disk.log_bytes)?;
        file.sync_data()?;
    }
    Ok(disk)
}

fn scan_log_readonly(file: &mut File) -> io::Result<(DiskState, u64)> {
    let file_len = file.metadata()?.len();
    file.seek(SeekFrom::Start(0))?;
    let mut index = HashMap::new();
    let mut total_records = 0_usize;
    let mut offset = 0_u64;

    {
        let mut reader = BufReader::with_capacity(64 * 1024, &mut *file);
        let mut header_buf = [0_u8; RECORD_HEADER_SIZE];
        let mut payload_buf = Vec::new();

        while offset < file_len {
            let remaining = file_len - offset;
            if remaining < RECORD_HEADER_SIZE as u64 {
                break;
            }
            if reader.read_exact(&mut header_buf).is_err() {
                break;
            }
            let Ok(header) = parse_record_header(&header_buf) else {
                break;
            };
            if u64::from(header.payload_len) > remaining - RECORD_HEADER_SIZE as u64 {
                break;
            }
            payload_buf.resize(header.payload_len as usize, 0);
            if reader.read_exact(&mut payload_buf).is_err() {
                break;
            }
            let crc = crc32_update(crc32(&header_buf[8..RECORD_HEADER_SIZE]), &payload_buf);
            if crc != header.crc32 {
                break;
            }

            index.insert(
                header.coord,
                RecordLoc {
                    offset,
                    payload_len: header.payload_len,
                },
            );
            total_records += 1;
            offset += RECORD_HEADER_SIZE as u64 + u64::from(header.payload_len);
        }
    }

    Ok((
        DiskState {
            index,
            total_records,
            log_bytes: offset,
        },
        file_len,
    ))
}

const fn should_auto_compact(total_records: usize, live_records: usize, log_bytes: u64) -> bool {
    log_bytes > AUTO_COMPACT_MIN_BYTES && total_records > live_records.saturating_mul(2)
}

fn writer_loop(
    dir: PathBuf,
    shared: Arc<Mutex<SharedState>>,
    cvar: Arc<Condvar>,
    disk: Arc<RwLock<DiskState>>,
    read_file: Arc<Mutex<Option<File>>>,
    mut write_file: Option<File>,
) {
    let mut batch_buf = Vec::with_capacity(64 * 1024);
    let mut batch_meta: Vec<(ChunkCoord, u64, u32, u64)> = Vec::new();

    loop {
        let (batch, batch_max_seq, do_compact, do_shutdown) = {
            let Ok(mut state) = shared.lock() else {
                return;
            };

            while state.pending.is_empty()
                && !state.shutdown
                && !state.compact_requested
                && !state.discard_pending
            {
                let Ok(next) = cvar.wait(state) else {
                    return;
                };
                state = next;
            }

            if state.discard_pending {
                state.writer_exited = true;
                cvar.notify_all();
                return;
            }

            if !state.pending.is_empty()
                && !state.shutdown
                && !state.compact_requested
                && !state.discard_pending
                && state.flush_requested_seq <= state.flushed_seq
                && state.pending.len() < BATCH_FLUSH_CHUNKS
            {
                let deadline = Instant::now() + COALESCE_WINDOW;
                while !state.shutdown
                    && !state.compact_requested
                    && !state.discard_pending
                    && state.flush_requested_seq <= state.flushed_seq
                    && state.pending.len() < BATCH_FLUSH_CHUNKS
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
                state.writer_exited = true;
                cvar.notify_all();
                return;
            }

            let mut max_seq = state.flushed_seq;
            let batch: Vec<(ChunkCoord, Arc<ChunkData>, u64)> = state
                .pending
                .iter()
                .map(|(&coord, entry)| {
                    max_seq = max_seq.max(entry.seq);
                    (coord, Arc::clone(&entry.chunk), entry.seq)
                })
                .collect();

            (batch, max_seq, state.compact_requested, state.shutdown)
        };

        if !batch.is_empty() {
            let write_res = flush_batch(
                &mut write_file,
                &disk,
                &batch,
                &mut batch_buf,
                &mut batch_meta,
            );
            match write_res {
                Ok(()) => {
                    if let Ok(mut state) = shared.lock() {
                        if state.discard_pending {
                            state.writer_exited = true;
                            cvar.notify_all();
                            return;
                        }
                        for &(coord, _, _, seq) in &batch_meta {
                            if state
                                .pending
                                .get(&coord)
                                .is_some_and(|entry| entry.seq == seq)
                            {
                                state.pending.remove(&coord);
                            }
                        }
                        state.flushed_seq = state.flushed_seq.max(batch_max_seq);
                        cvar.notify_all();
                    }
                }
                Err(err) => {
                    if let Ok(mut state) = shared.lock() {
                        if state.discard_pending {
                            state.writer_exited = true;
                            cvar.notify_all();
                            return;
                        }
                        state.last_error = Some((err.kind(), err.to_string()));
                        if state.shutdown {
                            state.writer_exited = true;
                            cvar.notify_all();
                            return;
                        }
                        cvar.notify_all();
                        let _ = cvar.wait_timeout(state, Duration::from_millis(50));
                    }
                    continue;
                }
            }
        }

        if shared.lock().is_ok_and(|mut s| {
            if s.discard_pending {
                s.writer_exited = true;
                cvar.notify_all();
                true
            } else {
                false
            }
        }) {
            return;
        }

        if do_compact {
            let compact_res = compact_log(&dir, &disk, &read_file, &mut write_file);
            if let Ok(mut state) = shared.lock() {
                state.compact_requested = false;
                state.compact_gen += 1;
                if let Err(err) = compact_res {
                    state.last_error = Some((err.kind(), err.to_string()));
                }
                cvar.notify_all();
            }
        }

        if do_shutdown {
            let can_exit = {
                let Ok(state) = shared.lock() else {
                    return;
                };
                state.pending.is_empty()
            };
            if can_exit {
                let need_auto_compact = disk
                    .read()
                    .map(|d| should_auto_compact(d.total_records, d.index.len(), d.log_bytes))
                    .unwrap_or(false);
                if need_auto_compact
                    && let Err(err) = compact_log(&dir, &disk, &read_file, &mut write_file)
                    && let Ok(mut state) = shared.lock()
                {
                    state.last_error = Some((err.kind(), err.to_string()));
                }
                if let Ok(mut state) = shared.lock()
                    && state.pending.is_empty()
                {
                    state.writer_exited = true;
                    cvar.notify_all();
                    return;
                }
            }
        }
    }
}

fn flush_batch(
    write_file: &mut Option<File>,
    disk: &Arc<RwLock<DiskState>>,
    batch: &[(ChunkCoord, Arc<ChunkData>, u64)],
    batch_buf: &mut Vec<u8>,
    batch_meta: &mut Vec<(ChunkCoord, u64, u32, u64)>,
) -> io::Result<()> {
    let base_offset = disk.read().map_err(|_| lock_poisoned())?.log_bytes;
    batch_buf.clear();
    batch_meta.clear();
    batch_meta.reserve(batch.len());

    for &(coord, ref chunk, seq) in batch {
        let start = batch_buf.len();
        batch_buf.extend_from_slice(RECORD_MAGIC);
        batch_buf.extend_from_slice(&0_u32.to_le_bytes());
        batch_buf.extend_from_slice(&coord.x.to_le_bytes());
        batch_buf.extend_from_slice(&coord.y.to_le_bytes());
        batch_buf.extend_from_slice(&coord.z.to_le_bytes());
        batch_buf.extend_from_slice(&0_u32.to_le_bytes());
        chunk.encode_bytes(batch_buf);

        let payload_len_usize = batch_buf.len() - (start + RECORD_HEADER_SIZE);
        let payload_len = u32::try_from(payload_len_usize)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "chunk payload too large"))?;
        batch_buf[start + 32..start + 36].copy_from_slice(&payload_len.to_le_bytes());
        let crc = crc32(&batch_buf[start + 8..]);
        batch_buf[start + 4..start + 8].copy_from_slice(&crc.to_le_bytes());

        batch_meta.push((coord, base_offset + start as u64, payload_len, seq));
    }

    let file = write_file
        .as_mut()
        .ok_or_else(|| io::Error::other("chunks.log write handle unavailable"))?;
    file.seek(SeekFrom::Start(base_offset))?;
    if let Err(err) = file.write_all(batch_buf).and_then(|()| file.sync_data()) {
        let _ = file.set_len(base_offset);
        return Err(err);
    }

    let mut disk_guard = disk.write().map_err(|_| lock_poisoned())?;
    for &(coord, offset, payload_len, _) in batch_meta.iter() {
        disk_guard.index.insert(
            coord,
            RecordLoc {
                offset,
                payload_len,
            },
        );
    }
    disk_guard.total_records += batch_meta.len();
    disk_guard.log_bytes = base_offset + batch_buf.len() as u64;
    Ok(())
}

fn compact_log(
    dir: &Path,
    disk: &Arc<RwLock<DiskState>>,
    read_file: &Arc<Mutex<Option<File>>>,
    write_file: &mut Option<File>,
) -> io::Result<()> {
    let mut entries: Vec<(ChunkCoord, RecordLoc)> = {
        let guard = disk.read().map_err(|_| lock_poisoned())?;
        if guard.total_records <= guard.index.len() {
            return Ok(());
        }
        guard.index.iter().map(|(&c, &loc)| (c, loc)).collect()
    };
    entries.sort_unstable_by_key(|(_, loc)| loc.offset);

    let log_path = dir.join(LOG_FILE);
    let tmp_path = dir.join(LOG_TMP_FILE);
    let mut src = File::open(&log_path)?;
    let tmp_file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&tmp_path)?;
    let mut writer = BufWriter::with_capacity(64 * 1024, tmp_file);
    let mut buf = Vec::new();
    let mut new_index = HashMap::with_capacity(entries.len());
    let mut new_offset = 0_u64;

    for (coord, loc) in entries {
        let total_len = RECORD_HEADER_SIZE + loc.payload_len as usize;
        buf.resize(total_len, 0);
        src.seek(SeekFrom::Start(loc.offset))?;
        src.read_exact(&mut buf)?;
        let header = parse_record_header(&buf[..RECORD_HEADER_SIZE])?;
        if header.coord != coord
            || header.payload_len != loc.payload_len
            || crc32(&buf[8..]) != header.crc32
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "corrupted record encountered during compaction",
            ));
        }
        writer.write_all(&buf)?;
        new_index.insert(
            coord,
            RecordLoc {
                offset: new_offset,
                payload_len: loc.payload_len,
            },
        );
        new_offset += total_len as u64;
    }

    writer.flush()?;
    let tmp_file = writer
        .into_inner()
        .map_err(io::IntoInnerError::into_error)?;
    tmp_file.sync_all()?;
    drop(tmp_file);
    drop(src);

    let mut disk_guard = disk.write().map_err(|_| lock_poisoned())?;
    let mut read_guard = read_file.lock().map_err(|_| lock_poisoned())?;
    *read_guard = None;
    *write_file = None;

    let swap_res = replace_file(&tmp_path, &log_path);
    *read_guard = Some(File::open(&log_path)?);
    *write_file = Some(
        OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&log_path)?,
    );
    swap_res?;

    disk_guard.index = new_index;
    disk_guard.total_records = disk_guard.index.len();
    disk_guard.log_bytes = new_offset;
    Ok(())
}

pub(crate) fn write_atomic_bytes(
    dir: &Path,
    tmp_name: &str,
    dst_name: &str,
    bytes: &[u8],
) -> io::Result<()> {
    let tmp_path = dir.join(tmp_name);
    let dst_path = dir.join(dst_name);
    {
        let mut tmp = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp_path)?;
        tmp.write_all(bytes)?;
        tmp.sync_all()?;
    }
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
    let _ = fs::remove_file(dir.join(LOG_TMP_FILE));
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
        let storage = WorldStorage::open(&dir.path, custom_seed).expect("open new world");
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

        // 重开时即使传入不同默认 seed，也应优先沿用已持久化的 world.meta（含调色板）。
        let reopened = WorldStorage::open(&dir.path, 0).expect("reopen world");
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
            let storage = Arc::new(WorldStorage::open(&dir.path, seed).expect("open storage"));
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
        let storage2 = Arc::new(WorldStorage::open(&dir.path, 0).expect("reopen storage"));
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
        let storage = Arc::new(WorldStorage::open(&dir.path, generator.config().seed).unwrap());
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

        // 2. 拆除后改放新砖并强制刷盘，再卸载重载（走 chunks.log 磁盘索引路径）。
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
    fn truncated_or_corrupted_tail_is_healed_on_open() {
        let dir = TempWorldDir::new("torn_tail");
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let coords = [
            ChunkCoord::new(0, 0, 0),
            ChunkCoord::new(1, 0, -1),
            ChunkCoord::new(0, -1, 0),
        ];
        let chunks: Vec<Arc<ChunkData>> = coords
            .iter()
            .map(|&c| Arc::new(generator.generate_chunk(c)))
            .collect();

        {
            let storage = WorldStorage::open(&dir.path, generator.config().seed).unwrap();
            for (&c, chunk) in coords.iter().zip(&chunks) {
                storage.mark_dirty(c, Arc::clone(chunk));
            }
            storage.flush_and_shutdown().unwrap();
        }

        let log_path = dir.path.join(LOG_FILE);
        let valid_len = fs::metadata(&log_path).unwrap().len();
        assert!(valid_len > RECORD_HEADER_SIZE as u64);

        // 注入半写残缺记录头。
        {
            let mut f = OpenOptions::new().append(true).open(&log_path).unwrap();
            f.write_all(&[0x56, 0x44, 0x52, 0x43, 0x01, 0x02, 0x03])
                .unwrap();
        }
        {
            let storage = WorldStorage::open(&dir.path, 0).unwrap();
            assert_eq!(fs::metadata(&log_path).unwrap().len(), valid_len);
            assert_eq!(storage.saved_chunk_count(), 3);
            for (&c, orig) in coords.iter().zip(&chunks) {
                let loaded = storage.load_chunk(c).unwrap().expect("完整记录应全部保留");
                for i in ChunkIndex::all() {
                    assert_eq!(loaded.get(i), orig.get(i));
                }
            }
            storage.flush_and_shutdown().unwrap();
        }

        // 再注入完整长度但 CRC 损坏的尾记录。
        {
            let mut bad_record = vec![0_u8; RECORD_HEADER_SIZE + 13];
            bad_record[0..4].copy_from_slice(RECORD_MAGIC);
            bad_record[32..36].copy_from_slice(&13_u32.to_le_bytes());
            ChunkData::uniform(voxel::VoxelSample::AIR).encode_bytes(&mut Vec::new());
            // 故意保留错误 CRC=0。
            let mut f = OpenOptions::new().append(true).open(&log_path).unwrap();
            f.write_all(&bad_record).unwrap();
        }
        {
            let storage = WorldStorage::open(&dir.path, 0).unwrap();
            assert_eq!(fs::metadata(&log_path).unwrap().len(), valid_len);
            assert_eq!(storage.saved_chunk_count(), 3);
            // 恢复后可继续正常追加新块。
            let extra = ChunkCoord::new(5, 0, 5);
            let extra_chunk = Arc::new(generator.generate_chunk(extra));
            storage.mark_dirty(extra, Arc::clone(&extra_chunk));
            storage.flush_and_shutdown().unwrap();

            let reopened = WorldStorage::open(&dir.path, 0).unwrap();
            assert_eq!(reopened.saved_chunk_count(), 4);
            let loaded_extra = reopened.load_chunk(extra).unwrap().unwrap();
            assert_eq!(
                loaded_extra.memory_usage().total_bytes(),
                extra_chunk.memory_usage().total_bytes()
            );
        }
    }

    #[test]
    fn compact_reclaims_overwritten_dead_records() {
        let dir = TempWorldDir::new("compact");
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let storage = WorldStorage::open(&dir.path, generator.config().seed).unwrap();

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
        assert_eq!(before.total_records, 17);

        storage.compact().unwrap();
        let after = storage.stats();
        assert_eq!(after.saved_chunks, 2);
        assert_eq!(after.total_records, 2);
        assert!(after.log_bytes < before.log_bytes / 3);
        storage.flush_and_shutdown().unwrap();

        let reopened = WorldStorage::open(&dir.path, 0).unwrap();
        assert_eq!(reopened.saved_chunk_count(), 2);
        let loaded_c1 = reopened.load_chunk(c1).unwrap().unwrap();
        let loaded_c2 = reopened.load_chunk(c2).unwrap().unwrap();
        for i in ChunkIndex::all() {
            assert_eq!(loaded_c1.get(i), latest_c1.get(i));
            assert_eq!(loaded_c2.get(i), chunk_c2.get(i));
        }

        // 顺带校验 auto-compact 判定阈值逻辑。
        assert!(!should_auto_compact(100, 10, 1024));
        assert!(!should_auto_compact(100, 50, 4 * 1024 * 1024));
        assert!(should_auto_compact(101, 50, 4 * 1024 * 1024));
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
            let storage = WorldStorage::open(&dir.path, generator.config().seed).unwrap();
            {
                // Queue a pending chunk without notifying the writer so it stays pending
                // deterministically until `shutdown_without_flush()` runs.
                let mut state = storage.shared.lock().unwrap();
                state.next_seq += 1;
                let seq = state.next_seq;
                state.pending.insert(
                    coord,
                    PendingEntry {
                        chunk: Arc::new(edited),
                        seq,
                    },
                );
            }
            assert_eq!(storage.pending_dirty_count(), 1);
            storage.shutdown_without_flush();
            assert_eq!(storage.pending_dirty_count(), 0);
            // Subsequent Drop (`flush_and_shutdown`) must be a clean no-op.
        }

        let reopened = WorldStorage::open(&dir.path, 0).unwrap();
        assert_eq!(reopened.saved_chunk_count(), 0);
        assert!(reopened.load_chunk(coord).unwrap().is_none());
        reopened.flush_and_shutdown().unwrap();
    }
}
