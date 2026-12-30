use std::collections::HashSet;
use std::collections::hash_map::RandomState;
use std::fs;
use std::hash::{BuildHasher, Hasher};
use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::{
    player_state::PersistedPlayerState,
    storage::{
        DEFAULT_GENERATOR_PRESET, DEFAULT_GENERATOR_VERSION, MAX_WORLD_DISPLAY_NAME_BYTES,
        META_FILE as WORLD_META_FILE, META_FORMAT_VERSION, MetaReadOutcome, REDB_FILE,
        WORLD_ARTIFACT_FILES, WorldMeta, WorldStorage, read_meta_outcome,
    },
};

pub const MAX_WORLD_DISPLAY_NAME_CHARS: usize = 64;
const CROCKFORD_BASE32: &[u8; 32] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";
const MAX_DATE_CROCKFORD_SLOTS: usize = 1 << 20;
const DATE_CROCKFORD_SLOT_MASK: u32 = (MAX_DATE_CROCKFORD_SLOTS as u32) - 1;
const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0100_0000_01b3;
const STAGING_DIR_PREFIX: &str = ".creating-";
const CREATION_LOCK_FILE: &str = ".creating.lock";

/// 世界存档目录健康状态（列表选档阶段仅基于纯文件系统元数据检查，绝不打开 `world.redb` 或扫描区块正文）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorldHealth {
    /// `world.meta` 可读且 `world.redb` 为非空常规文件（无锁快速路径，不打开 `world.redb`）。
    Healthy { seed: u64, format_version: u32 },
    /// 旁侧展示摘要 `world.meta` 缺失或损坏，但 `world.redb` 为非空常规文件，
    /// 允许通过显式恢复入口尝试从主库重建摘要并打开。
    Recoverable { reason: String },
    /// `world.meta` 非常规文件（如目录占位）、`world.redb` 缺失/为空/非常规文件/不可访问，
    /// 或经单路径打开复核已确认主库格式/schema 故障，禁止打开。
    Faulted { reason: String },
}

/// `<saves_dir>/<world_dir>/` 下的世界目录只读摘要（供标题界面无锁展示与坏档隔离）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorldSummary {
    pub dir_name: String,
    pub display_name: String,
    pub path: PathBuf,
    pub modified_secs: u64,
    pub health: WorldHealth,
}

impl WorldSummary {
    #[must_use]
    pub const fn is_healthy(&self) -> bool {
        matches!(self.health, WorldHealth::Healthy { .. })
    }

    #[must_use]
    pub const fn is_recoverable(&self) -> bool {
        matches!(self.health, WorldHealth::Recoverable { .. })
    }

    #[must_use]
    pub const fn is_faulted(&self) -> bool {
        matches!(self.health, WorldHealth::Faulted { .. })
    }

    #[must_use]
    pub const fn seed(&self) -> Option<u64> {
        match self.health {
            WorldHealth::Healthy { seed, .. } => Some(seed),
            WorldHealth::Recoverable { .. } | WorldHealth::Faulted { .. } => None,
        }
    }

    #[must_use]
    pub fn fault_reason(&self) -> Option<&str> {
        match &self.health {
            WorldHealth::Healthy { .. } | WorldHealth::Recoverable { .. } => None,
            WorldHealth::Faulted { reason } => Some(reason.as_str()),
        }
    }

    #[must_use]
    pub fn recovery_reason(&self) -> Option<&str> {
        match &self.health {
            WorldHealth::Recoverable { reason } => Some(reason.as_str()),
            WorldHealth::Healthy { .. } | WorldHealth::Faulted { .. } => None,
        }
    }
}

/// 以与 [`list_worlds`] 相同的纯文件系统无锁快路径检查单个世界目录健康状态（绝不打开 `world.redb`）。
#[must_use]
pub fn inspect_world_health(dir: &Path) -> Option<WorldHealth> {
    inspect_world_dir(dir).map(|(_, health)| health)
}

/// 无锁快速列举 `saves_root` 下的世界目录（仅检查 `world.meta` 与文件系统元信息，绝不打开 `world.redb` 或扫描区块正文）。
///
/// 仅 `world.meta` 缺失或损坏而 `world.redb` 为非空常规文件时以 [`WorldHealth::Recoverable`] 保留；
/// `world.meta` 非常规文件或 `world.redb` 缺失/为空/不兼容时以 [`WorldHealth::Faulted`] 保留；
/// 全局文件与非世界子目录会被忽略。
#[must_use]
pub fn list_worlds(saves_root: &Path) -> Vec<WorldSummary> {
    let Ok(entries) = fs::read_dir(saves_root) else {
        return Vec::new();
    };
    let mut items: Vec<(SystemTime, WorldSummary)> = Vec::new();

    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if !file_type.is_dir() {
            continue;
        }
        let Some(dir_name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if !is_single_child_dir_name(&dir_name) || is_staging_entry(&dir_name) {
            continue;
        }
        let path = entry.path();
        let Some((modified, health, meta_display_name)) = inspect_world_entry(&path) else {
            continue;
        };
        let modified_secs = modified
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let display_name = match (&health, meta_display_name) {
            (WorldHealth::Healthy { .. }, Some(name)) if !name.trim().is_empty() => name,
            _ => dir_name.clone(),
        };
        items.push((
            modified,
            WorldSummary {
                dir_name,
                display_name,
                path,
                modified_secs,
                health,
            },
        ));
    }

    items.sort_by(|(t_a, a), (t_b, b)| t_b.cmp(t_a).then_with(|| a.dir_name.cmp(&b.dir_name)));
    items.into_iter().map(|(_, summary)| summary).collect()
}

/// 校验并规范化世界显示名：保留任意非空 UTF-8 字符（含中文、标点、系统保留词），仅裁剪前后空白并拒绝控制字符与超长输入。
pub fn normalize_world_display_name(raw: &str) -> Result<String, String> {
    if raw.chars().any(char::is_control) {
        return Err("World name cannot contain control characters".to_owned());
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("World name cannot be empty".to_owned());
    }
    if trimmed.chars().count() > MAX_WORLD_DISPLAY_NAME_CHARS {
        return Err(format!(
            "World name cannot exceed {MAX_WORLD_DISPLAY_NAME_CHARS} characters"
        ));
    }
    if trimmed.len() > MAX_WORLD_DISPLAY_NAME_BYTES {
        return Err(format!(
            "World name cannot exceed {MAX_WORLD_DISPLAY_NAME_BYTES} bytes"
        ));
    }
    Ok(trimmed.to_owned())
}

/// 校验目录名是否严格符合 `YYYY-MM-DD_XXXX`（15 字节：UTC 公历日期 + 下划线 + 4 位大写 Crockford Base32）。
#[must_use]
pub fn is_date_crockford_world_dir_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.len() != 15 || bytes[4] != b'-' || bytes[7] != b'-' || bytes[10] != b'_' {
        return false;
    }
    if !bytes[0..4].iter().all(u8::is_ascii_digit)
        || !bytes[5..7].iter().all(u8::is_ascii_digit)
        || !bytes[8..10].iter().all(u8::is_ascii_digit)
        || !bytes[11..15].iter().all(|b| CROCKFORD_BASE32.contains(b))
    {
        return false;
    }
    let year = parse_ascii_u32(&bytes[0..4]);
    let month = parse_ascii_u32(&bytes[5..7]);
    let day = parse_ascii_u32(&bytes[8..10]);
    if !(1..=12).contains(&month) {
        return false;
    }
    let max_day = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            let leap =
                (year.is_multiple_of(4) && !year.is_multiple_of(100)) || year.is_multiple_of(400);
            if leap { 29 } else { 28 }
        }
        _ => return false,
    };
    (1..=max_day).contains(&day)
}

/// 生成 `saves_root` 下按显示名（兼顾目录名）大小写不敏感避重的默认世界名称（如 `world-1`、`world-2`）。
#[must_use]
pub fn next_default_world_name(saves_root: &Path) -> String {
    let mut existing = HashSet::new();
    for summary in list_worlds(saves_root) {
        existing.insert(summary.display_name.to_ascii_lowercase());
        existing.insert(summary.dir_name.to_ascii_lowercase());
    }

    for idx in 1_u64.. {
        let candidate = format!("world-{idx}");
        if !existing.contains(&candidate) {
            return candidate;
        }
    }
    "world-1".to_owned()
}

/// 解析种子输入：空串生成非零随机种子，纯数字直接解析，任意文本经 FNV-1a 64-bit 确定性哈希。
#[must_use]
pub fn parse_seed_input(raw: &str) -> u64 {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return random_nonzero_seed();
    }
    if trimmed.bytes().all(|b| b.is_ascii_digit())
        && let Ok(parsed) = trimmed.parse::<u64>()
    {
        return parsed;
    }
    fnv1a_64(trimmed.as_bytes())
}

struct WorldCreateSpec<'a> {
    seed: u64,
    generator_preset: &'a str,
    generator_version: u32,
    natural_palette: &'a [(u16, String)],
    block_palette: &'a [(u16, String)],
    initial_player_state: Option<&'a PersistedPlayerState>,
    initial_player_pos: Option<[f32; 3]>,
}

/// 安全创建世界目录（使用默认地形预设与版本）。
pub fn create_world_dir(
    saves_root: &Path,
    name: &str,
    seed: u64,
    natural_palette: &[(u16, String)],
    block_palette: &[(u16, String)],
    initial_player_state: Option<&PersistedPlayerState>,
) -> Result<PathBuf, String> {
    create_world_dir_with_generator(
        saves_root,
        name,
        seed,
        DEFAULT_GENERATOR_PRESET,
        DEFAULT_GENERATOR_VERSION,
        natural_palette,
        block_palette,
        initial_player_state,
    )
}

/// 安全创建世界目录并显式持久化地形预设与生成器版本号：
/// 先对 `saves_root` 下单一持久锁文件 `.creating.lock` 获取 OS 内核阻塞排他锁，
/// 再在同卷暂存目录（`.creating-...`）内初始化并刷盘关闭 `world.redb` 与 `world.meta`，最后以不覆盖目标
/// 的方式原子重命名发布到最终目录；任一步失败均清理暂存目录并将清理错误一并上报。
#[expect(
    clippy::too_many_arguments,
    reason = "世界创建原语需显式传入目录、显示名、种子、预设、版本、调色板与初始玩家状态"
)]
pub fn create_world_dir_with_generator(
    saves_root: &Path,
    name: &str,
    seed: u64,
    generator_preset: &str,
    generator_version: u32,
    natural_palette: &[(u16, String)],
    block_palette: &[(u16, String)],
    initial_player_state: Option<&PersistedPlayerState>,
) -> Result<PathBuf, String> {
    create_world_dir_with_spawn(
        saves_root,
        name,
        seed,
        generator_preset,
        generator_version,
        natural_palette,
        block_palette,
        initial_player_state,
        None,
    )
}

/// 安全创建世界目录并显式持久化地形预设、生成器版本号与初始玩家出生眼位（`Some(pos)` 覆盖 `WorldMeta.player_pos`）：
/// 先对 `saves_root` 下单一持久锁文件 `.creating.lock` 获取 OS 内核阻塞排他锁，
/// 再在同卷暂存目录（`.creating-...`）内初始化并刷盘关闭 `world.redb` 与 `world.meta`，最后以不覆盖目标
/// 的方式原子重命名发布到最终目录；任一步失败均清理暂存目录并将清理错误一并上报。
#[expect(
    clippy::too_many_arguments,
    reason = "世界创建原语需显式传入目录、显示名、种子、预设、版本、调色板、初始玩家状态与出生眼位"
)]
pub fn create_world_dir_with_spawn(
    saves_root: &Path,
    name: &str,
    seed: u64,
    generator_preset: &str,
    generator_version: u32,
    natural_palette: &[(u16, String)],
    block_palette: &[(u16, String)],
    initial_player_state: Option<&PersistedPlayerState>,
    initial_player_pos: Option<[f32; 3]>,
) -> Result<PathBuf, String> {
    let spec = WorldCreateSpec {
        seed,
        generator_preset,
        generator_version,
        natural_palette,
        block_palette,
        initial_player_state,
        initial_player_pos,
    };
    let date_prefix = utc_date_prefix(SystemTime::now());
    let (start_code, step) = random_dir_suffix_params();
    create_world_dir_with_options(
        saves_root,
        name,
        &spec,
        &DateCrockfordAllocation {
            date_prefix: &date_prefix,
            start_code,
            step,
            max_slots: MAX_DATE_CROCKFORD_SLOTS,
        },
        |staging, meta, player| {
            WorldStorage::create_new_with_player(staging, meta, player)
                .and_then(|storage| storage.flush_and_shutdown())
        },
    )
}

fn create_world_dir_with_options<F>(
    saves_root: &Path,
    name: &str,
    spec: &WorldCreateSpec<'_>,
    alloc: &DateCrockfordAllocation<'_>,
    init_staging: F,
) -> Result<PathBuf, String>
where
    F: FnOnce(&Path, WorldMeta, Option<&PersistedPlayerState>) -> io::Result<()>,
{
    let display_name = normalize_world_display_name(name)?;
    if let Some(pos) = spec.initial_player_pos
        && !pos.iter().all(|v| v.is_finite())
    {
        return Err("initial_player_pos must contain only finite coordinates".to_owned());
    }
    fs::create_dir_all(saves_root).map_err(|e| {
        format!(
            "Failed to create saves root '{}': {e}",
            saves_root.display()
        )
    })?;

    // 对永不 unlink 的单一 `.creating.lock` 获取阻塞 OS 内核排他锁（退出或崩溃时自动释放）：
    // 在持锁临界区内扫描 `saves_root` 并分配未占用的 `YYYY-MM-DD_XXXX` 目录名，
    // 消除 POSIX flock+unlink inode 分裂竞态与并发创建覆盖竞争。
    let _creation_lock = CreationLockGuard::acquire(saves_root)?;
    let dir_name = find_available_world_dir_name_in(saves_root, alloc)?;
    let target = saves_root.join(&dir_name);

    let staging = create_staging_dir(saves_root, &dir_name)
        .map_err(|e| format!("Failed to create staging directory for '{dir_name}': {e}"))?;

    let mut meta =
        WorldMeta::with_seed_and_preset(spec.seed, spec.generator_preset, spec.generator_version);
    meta.display_name = display_name;
    meta.natural_palette = spec.natural_palette.to_vec();
    meta.block_palette = spec.block_palette.to_vec();
    if let Some(pos) = spec.initial_player_pos {
        meta.player_pos = pos;
    }
    if let Err(err) = init_staging(&staging, meta, spec.initial_player_state) {
        return Err(format_with_staging_cleanup(
            format!("Failed to initialize world storage for '{dir_name}': {err}"),
            &staging,
        ));
    }

    if let Err(primary) = ensure_target_absent(saves_root, &dir_name, &target) {
        return Err(format_with_staging_cleanup(primary, &staging));
    }

    if let Err(err) = fs::rename(&staging, &target) {
        let primary = if err.kind() == io::ErrorKind::AlreadyExists
            || err.kind() == io::ErrorKind::DirectoryNotEmpty
            || fs::symlink_metadata(&target).is_ok()
        {
            format!("World '{dir_name}' already exists")
        } else {
            match has_case_insensitive_entry(saves_root, &dir_name) {
                Ok(true) => format!("World '{dir_name}' already exists"),
                Ok(false) => format!("Failed to publish world directory '{dir_name}': {err}"),
                Err(scan_err) => format!(
                    "Failed to publish world directory '{dir_name}': {err} (and failed to inspect saves directory '{}': {scan_err})",
                    saves_root.display()
                ),
            }
        };
        return Err(format_with_staging_cleanup(primary, &staging));
    }

    Ok(target)
}

struct CreationLockGuard {
    file: fs::File,
}

impl CreationLockGuard {
    fn acquire(saves_root: &Path) -> Result<Self, String> {
        let path = saves_root.join(CREATION_LOCK_FILE);
        let file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .map_err(|err| {
                format!(
                    "Failed to open creation lock in '{}': {err}",
                    saves_root.display()
                )
            })?;
        file.lock().map_err(|err| {
            format!(
                "Failed to acquire creation lock in '{}': {err}",
                saves_root.display()
            )
        })?;
        Ok(Self { file })
    }
}

impl Drop for CreationLockGuard {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

struct DateCrockfordAllocation<'a> {
    date_prefix: &'a str,
    start_code: u32,
    step: u32,
    max_slots: usize,
}

const fn encode_crockford_4(code: u32) -> [u8; 4] {
    [
        CROCKFORD_BASE32[((code >> 15) & 0x1F) as usize],
        CROCKFORD_BASE32[((code >> 10) & 0x1F) as usize],
        CROCKFORD_BASE32[((code >> 5) & 0x1F) as usize],
        CROCKFORD_BASE32[(code & 0x1F) as usize],
    ]
}

const fn probe_crockford_slot_code(start_code: u32, step: u32, attempt: usize) -> u32 {
    let step = (step | 1) & DATE_CROCKFORD_SLOT_MASK;
    start_code.wrapping_add((attempt as u32).wrapping_mul(step)) & DATE_CROCKFORD_SLOT_MASK
}

fn format_crockford_world_dir_name(date_prefix: &str, code: u32) -> String {
    let [c0, c1, c2, c3] = encode_crockford_4(code);
    format!(
        "{date_prefix}_{}{}{}{}",
        c0 as char, c1 as char, c2 as char, c3 as char
    )
}

fn find_available_world_dir_name_in(
    saves_root: &Path,
    alloc: &DateCrockfordAllocation<'_>,
) -> Result<String, String> {
    let mut existing_lower = HashSet::new();
    let entries = fs::read_dir(saves_root).map_err(|err| {
        format!(
            "Failed to inspect saves directory '{}': {err}",
            saves_root.display()
        )
    })?;
    for entry in entries {
        let entry = entry.map_err(|err| {
            format!(
                "Failed to inspect saves directory '{}': {err}",
                saves_root.display()
            )
        })?;
        if let Some(name) = entry.file_name().to_str() {
            existing_lower.insert(name.to_ascii_lowercase());
        }
    }

    let limit = alloc.max_slots.min(MAX_DATE_CROCKFORD_SLOTS);
    for attempt in 0..limit {
        let code = probe_crockford_slot_code(alloc.start_code, alloc.step, attempt);
        let candidate = format_crockford_world_dir_name(alloc.date_prefix, code);
        if is_staging_entry(&candidate) || existing_lower.contains(&candidate.to_ascii_lowercase())
        {
            continue;
        }
        match fs::symlink_metadata(saves_root.join(&candidate)) {
            Ok(_) => continue,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(candidate),
            Err(err) => {
                return Err(format!(
                    "Failed to inspect target world directory '{candidate}': {err}"
                ));
            }
        }
    }

    Err(format!(
        "No available world directory slots for UTC date {}",
        alloc.date_prefix
    ))
}

const fn parse_ascii_u32(bytes: &[u8]) -> u32 {
    let mut val = 0_u32;
    let mut i = 0;
    while i < bytes.len() {
        val = val * 10 + (bytes[i] - b'0') as u32;
        i += 1;
    }
    val
}

// Howard Hinnant civil-from-days conversion (proleptic Gregorian calendar, UTC).
const fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if month <= 2 { 1 } else { 0 };
    (year, month as u32, day as u32)
}

fn utc_date_prefix(now: SystemTime) -> String {
    let days = match now.duration_since(UNIX_EPOCH) {
        Ok(d) => (d.as_secs() / 86_400).min(3_000_000) as i64,
        Err(_) => 0,
    };
    let (year, month, day) = civil_from_days(days);
    let (year, month, day) = if year > 9_999 {
        (9_999, 12, 31)
    } else {
        (year, month, day)
    };
    format!("{year:04}-{month:02}-{day:02}")
}

fn random_dir_suffix_params() -> (u32, u32) {
    static DIR_SUFFIX_SEQ: AtomicU64 = AtomicU64::new(0);
    let mut hasher = RandomState::new().build_hasher();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    hasher.write_u128(nanos);
    hasher.write_u32(std::process::id());
    hasher.write_u64(DIR_SUFFIX_SEQ.fetch_add(1, Ordering::Relaxed));
    let hash = hasher.finish();
    let start_code = ((hash ^ (hash >> 20)) as u32) & DATE_CROCKFORD_SLOT_MASK;
    let step = (((hash >> 40) as u32) | 1) & DATE_CROCKFORD_SLOT_MASK;
    (start_code, step)
}

fn ensure_target_absent(saves_root: &Path, dir_name: &str, target: &Path) -> Result<(), String> {
    if has_case_insensitive_entry(saves_root, dir_name).map_err(|err| {
        format!(
            "Failed to inspect saves directory '{}' for '{dir_name}': {err}",
            saves_root.display()
        )
    })? {
        return Err(format!("World '{dir_name}' already exists"));
    }
    match fs::symlink_metadata(target) {
        Ok(_) => Err(format!("World '{dir_name}' already exists")),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(format!(
            "Failed to inspect target world directory '{dir_name}': {err}"
        )),
    }
}

fn create_staging_dir(saves_root: &Path, dir_name: &str) -> io::Result<PathBuf> {
    static STAGING_SEQ: AtomicU64 = AtomicU64::new(1);
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        let staging_name = format!("{STAGING_DIR_PREFIX}{dir_name}-{pid}-{seq}-{nanos:x}");
        let staging = saves_root.join(staging_name);
        match fs::create_dir(&staging) {
            Ok(()) => return Ok(staging),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "failed to allocate unique world staging directory",
    ))
}

fn format_with_staging_cleanup(primary: String, staging: &Path) -> String {
    match fs::remove_dir_all(staging) {
        Ok(()) => primary,
        Err(cleanup_err) if cleanup_err.kind() == io::ErrorKind::NotFound => primary,
        Err(cleanup_err) => format!(
            "{primary} (failed to clean up staging directory '{}': {cleanup_err})",
            staging.display()
        ),
    }
}

/// 安全删除位于 `saves_root` 直接子目录的世界目录（含损坏世界目录，严防路径穿越与误删非世界目录）。
pub fn delete_world_dir(saves_root: &Path, dir_name: &str) -> Result<(), String> {
    if !is_single_child_dir_name(dir_name) || is_staging_entry(dir_name) {
        return Err(format!("Invalid world directory name '{dir_name}'"));
    }
    let canonical_root = fs::canonicalize(saves_root).map_err(|e| {
        format!(
            "Saves directory '{}' unavailable: {e}",
            saves_root.display()
        )
    })?;
    let target = saves_root.join(dir_name);
    let meta = fs::symlink_metadata(&target)
        .map_err(|e| format!("World '{dir_name}' does not exist: {e}"))?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(format!("Refusing to delete non-directory '{dir_name}'"));
    }

    let canonical_target = fs::canonicalize(&target)
        .map_err(|e| format!("Failed to resolve world '{dir_name}': {e}"))?;
    if canonical_target.parent() != Some(canonical_root.as_path()) {
        return Err(format!(
            "Refusing to delete '{dir_name}' outside saves directory"
        ));
    }
    if canonical_target
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(is_staging_entry)
    {
        return Err(format!("Invalid world directory name '{dir_name}'"));
    }
    if !is_world_dir(&canonical_target) {
        return Err(format!(
            "Refusing to delete '{dir_name}': not a world directory"
        ));
    }

    fs::remove_dir_all(&canonical_target)
        .map_err(|e| format!("Failed to delete world '{dir_name}': {e}"))
}

fn is_single_child_dir_name(name: &str) -> bool {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
        || name.contains(':')
    {
        return false;
    }
    let mut components = Path::new(name).components();
    matches!(components.next(), Some(Component::Normal(_))) && components.next().is_none()
}

fn is_staging_entry(name: &str) -> bool {
    name.eq_ignore_ascii_case(CREATION_LOCK_FILE)
        || name
            .as_bytes()
            .get(..STAGING_DIR_PREFIX.len())
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(STAGING_DIR_PREFIX.as_bytes()))
}

fn has_case_insensitive_entry(root: &Path, dir_name: &str) -> io::Result<bool> {
    let entries = fs::read_dir(root)?;
    for entry in entries {
        let entry = entry?;
        if entry
            .file_name()
            .to_str()
            .is_some_and(|n| n.eq_ignore_ascii_case(dir_name))
        {
            return Ok(true);
        }
    }
    Ok(false)
}

enum RedbPresence {
    PresentNonEmpty(SystemTime),
    Missing,
    EmptyOrInvalid,
    AccessError(io::Error),
}

fn check_redb_presence(dir: &Path) -> RedbPresence {
    let redb_path = dir.join(REDB_FILE);
    match fs::symlink_metadata(&redb_path) {
        Ok(redb_fs) => {
            if !redb_fs.is_file() || redb_fs.len() == 0 {
                RedbPresence::EmptyOrInvalid
            } else {
                let mtime = redb_fs
                    .modified()
                    .unwrap_or_else(|_| fallback_dir_mtime(dir));
                RedbPresence::PresentNonEmpty(mtime)
            }
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => RedbPresence::Missing,
        Err(err) => RedbPresence::AccessError(err),
    }
}

fn classify_missing_or_corrupt_meta(
    dir: &Path,
    base_mtime: SystemTime,
    meta_reason: String,
    meta_present: bool,
) -> (SystemTime, WorldHealth) {
    match check_redb_presence(dir) {
        RedbPresence::PresentNonEmpty(redb_mtime) => {
            let mtime = if meta_present {
                base_mtime.max(redb_mtime)
            } else {
                redb_mtime
            };
            (
                mtime,
                WorldHealth::Recoverable {
                    reason: meta_reason,
                },
            )
        }
        RedbPresence::Missing => (
            base_mtime,
            WorldHealth::Faulted {
                reason: if meta_present {
                    "Missing world.redb".to_owned()
                } else {
                    "Missing world.meta and world.redb".to_owned()
                },
            },
        ),
        RedbPresence::EmptyOrInvalid => (
            base_mtime,
            WorldHealth::Faulted {
                reason: "Empty or invalid world.redb".to_owned(),
            },
        ),
        RedbPresence::AccessError(err) => (
            base_mtime,
            WorldHealth::Faulted {
                reason: format_meta_error("Cannot access world.redb", &err),
            },
        ),
    }
}

fn inspect_world_dir(dir: &Path) -> Option<(SystemTime, WorldHealth)> {
    inspect_world_entry(dir).map(|(mtime, health, _)| (mtime, health))
}

fn inspect_world_entry(dir: &Path) -> Option<(SystemTime, WorldHealth, Option<String>)> {
    let meta_path = dir.join(WORLD_META_FILE);
    match fs::symlink_metadata(&meta_path) {
        Ok(meta_fs) => {
            let mtime = meta_fs
                .modified()
                .unwrap_or_else(|_| fallback_dir_mtime(dir));
            if !meta_fs.is_file() {
                return Some((
                    mtime,
                    WorldHealth::Faulted {
                        reason: "world.meta is not a regular file".to_owned(),
                    },
                    None,
                ));
            }
            match read_meta_outcome(dir) {
                MetaReadOutcome::Valid(meta) => {
                    let display_name =
                        (!meta.display_name.trim().is_empty()).then_some(meta.display_name);
                    match check_redb_presence(dir) {
                        RedbPresence::PresentNonEmpty(_) => Some((
                            mtime,
                            WorldHealth::Healthy {
                                seed: meta.seed,
                                format_version: meta.format_version,
                            },
                            display_name,
                        )),
                        RedbPresence::Missing => Some((
                            mtime.max(fallback_dir_mtime(dir)),
                            WorldHealth::Faulted {
                                reason: "Missing world.redb".to_owned(),
                            },
                            None,
                        )),
                        RedbPresence::EmptyOrInvalid => Some((
                            mtime,
                            WorldHealth::Faulted {
                                reason: "Empty or invalid world.redb".to_owned(),
                            },
                            None,
                        )),
                        RedbPresence::AccessError(err) => Some((
                            mtime,
                            WorldHealth::Faulted {
                                reason: format_meta_error("Cannot access world.redb", &err),
                            },
                            None,
                        )),
                    }
                }
                MetaReadOutcome::UnsupportedVersion(version) => Some((
                    mtime,
                    WorldHealth::Faulted {
                        reason: format!(
                            "Unsupported world format version v{version} (expected v{META_FORMAT_VERSION})"
                        ),
                    },
                    None,
                )),
                MetaReadOutcome::Invalid(err) => {
                    let (res_mtime, health) = classify_missing_or_corrupt_meta(
                        dir,
                        mtime,
                        format_meta_error("Invalid or unreadable world.meta", &err),
                        true,
                    );
                    Some((res_mtime, health, None))
                }
            }
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            if has_world_artifacts(dir) {
                let (res_mtime, health) = classify_missing_or_corrupt_meta(
                    dir,
                    fallback_dir_mtime(dir),
                    "Missing world.meta".to_owned(),
                    false,
                );
                Some((res_mtime, health, None))
            } else {
                None
            }
        }
        Err(err) => Some((
            fallback_dir_mtime(dir),
            WorldHealth::Faulted {
                reason: format_meta_error("Cannot access world.meta", &err),
            },
            None,
        )),
    }
}

fn has_world_artifacts(dir: &Path) -> bool {
    WORLD_ARTIFACT_FILES
        .iter()
        .any(|name| fs::symlink_metadata(dir.join(name)).is_ok_and(|m| m.is_file()))
}

fn is_world_dir(dir: &Path) -> bool {
    fs::symlink_metadata(dir.join(WORLD_META_FILE)).is_ok() || has_world_artifacts(dir)
}

fn fallback_dir_mtime(dir: &Path) -> SystemTime {
    let mut latest = UNIX_EPOCH;
    for name in WORLD_ARTIFACT_FILES {
        if let Ok(meta) = fs::metadata(dir.join(name))
            && meta.is_file()
            && let Ok(t) = meta.modified()
        {
            latest = latest.max(t);
        }
    }
    if latest == UNIX_EPOCH {
        latest = fs::metadata(dir)
            .and_then(|m| m.modified())
            .unwrap_or(UNIX_EPOCH);
    }
    latest
}

fn format_meta_error(prefix: &str, err: &io::Error) -> String {
    let msg = err.to_string();
    if msg.is_ascii() && !msg.is_empty() {
        format!("{prefix}: {msg}")
    } else {
        format!("{prefix} ({:?})", err.kind())
    }
}

fn random_nonzero_seed() -> u64 {
    static SEED_NONCE: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0x517c_c1b7_2722_0a95, |d| d.as_nanos() as u64);
    let nonce = SEED_NONCE.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
    let mut z = nanos ^ nonce.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    if z == 0 { 0x9E37_79B9_7F4A_7C15 } else { z }
}

const fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = FNV1A_OFFSET_BASIS;
    let mut i = 0;
    while i < bytes.len() {
        hash ^= bytes[i] as u64;
        hash = hash.wrapping_mul(FNV1A_PRIME);
        i += 1;
    }
    hash
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Condvar, Mutex};
    use std::thread;
    use std::time::Duration;

    use super::*;

    const BARRIER_TIMEOUT: Duration = Duration::from_secs(5);

    struct TimeoutBarrier {
        expected: usize,
        state: Mutex<(usize, bool)>,
        cvar: Condvar,
    }

    impl TimeoutBarrier {
        fn new(expected: usize) -> Self {
            Self {
                expected,
                state: Mutex::new((0, false)),
                cvar: Condvar::new(),
            }
        }

        fn wait(&self) {
            let mut guard = self.state.lock().expect("barrier lock");
            if guard.1 {
                return;
            }
            guard.0 += 1;
            if guard.0 >= self.expected {
                guard.1 = true;
                self.cvar.notify_all();
                return;
            }
            let (guard, timeout) = self
                .cvar
                .wait_timeout_while(guard, BARRIER_TIMEOUT, |s| !s.1)
                .expect("barrier wait");
            assert!(
                !timeout.timed_out() && guard.1,
                "TimeoutBarrier timed out after {BARRIER_TIMEOUT:?} waiting for sibling threads"
            );
        }
    }

    fn test_nat_palette() -> Vec<(u16, String)> {
        vec![(1, "core:grass".to_owned()), (2, "core:rock".to_owned())]
    }

    fn test_blk_palette() -> Vec<(u16, String)> {
        vec![(1, "core:brick".to_owned()), (2, "core:wood".to_owned())]
    }

    fn create_test_world(root: &Path, name: &str, seed: u64) -> Result<PathBuf, String> {
        let nat = test_nat_palette();
        let blk = test_blk_palette();
        let player = PersistedPlayerState::default();
        create_world_dir(root, name, seed, &nat, &blk, Some(&player))
    }

    struct TempSavesDir(PathBuf);

    impl TempSavesDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("verdantor_saves_{tag}_{}_{id}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempSavesDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn decode_crockford_4(bytes: [u8; 4]) -> u32 {
        let mut code = 0_u32;
        for b in bytes {
            let digit = CROCKFORD_BASE32
                .iter()
                .position(|&c| c == b)
                .expect("valid Crockford byte") as u32;
            code = (code << 5) | digit;
        }
        code
    }

    const fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
        while b != 0 {
            let t = a % b;
            a = b;
            b = t;
        }
        a
    }

    #[test]
    fn display_name_normalization_crockford_validation_and_seed_parsing() {
        assert_eq!(
            normalize_world_display_name("  My World 1! ").unwrap(),
            "My World 1!"
        );
        assert_eq!(
            normalize_world_display_name("我的世界").unwrap(),
            "我的世界"
        );
        assert_eq!(normalize_world_display_name("CON").unwrap(), "CON");
        assert_eq!(normalize_world_display_name("a/b:c").unwrap(), "a/b:c");

        for bad in [
            "",
            "   ",
            "bad\0name",
            "bad\nname",
            "bad\rname",
            &"x".repeat(MAX_WORLD_DISPLAY_NAME_CHARS + 1),
        ] {
            assert!(
                normalize_world_display_name(bad).is_err(),
                "must reject '{bad}'"
            );
        }

        for valid in [
            "2026-12-26_7K9M",
            "1970-01-01_0000",
            "2000-02-29_ZZZZ",
            "2024-02-29_A7F3",
        ] {
            assert!(
                is_date_crockford_world_dir_name(valid),
                "must accept '{valid}'"
            );
        }
        for invalid in [
            "2026-12-26_7k9m",   // 小写拒收
            "2026-12-26_7K9I",   // 排除 I
            "2026-12-26_7K9L",   // 排除 L
            "2026-12-26_7K9O",   // 排除 O
            "2026-12-26_7K9U",   // 排除 U
            "2026-12-26_7K9",    // 长度不足
            "2026-12-26_7K9M-2", // 禁止 -2 顺延后缀
            "2026-13-01_0000",   // 非法月份
            "2026-02-29_0000",   // 非闰年 2 月 29 日
            "2026/12/26_7K9M",   // 分隔符错误
            "2026-12-26-7K9M",   // 下划线位置错误
            "world-1",
        ] {
            assert!(
                !is_date_crockford_world_dir_name(invalid),
                "must reject '{invalid}'"
            );
        }

        let s1 = parse_seed_input("");
        let s2 = parse_seed_input("   ");
        assert_ne!(s1, 0);
        assert_ne!(s2, 0);
        assert_ne!(s1, s2);
        assert_eq!(parse_seed_input("42"), 42);
        assert_eq!(parse_seed_input("0"), 0);
        assert_eq!(
            parse_seed_input("verdantor"),
            parse_seed_input("  verdantor ")
        );
        assert_ne!(parse_seed_input("alpha"), parse_seed_input("beta"));
    }

    #[test]
    fn utc_civil_from_days_handles_leap_years_boundaries_and_pre_epoch_fallback() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(11_016), (2000, 2, 29));
        assert_eq!(civil_from_days(19_782), (2024, 2, 29));
        assert_eq!(civil_from_days(20_813), (2026, 12, 26));
        assert_eq!(civil_from_days(47_541), (2100, 3, 1));
        assert_eq!(civil_from_days(2_932_896), (9_999, 12, 31));
        assert_eq!(civil_from_days(2_932_897), (10_000, 1, 1));

        assert_eq!(utc_date_prefix(UNIX_EPOCH), "1970-01-01");
        assert_eq!(
            utc_date_prefix(UNIX_EPOCH - Duration::from_secs(1)),
            "1970-01-01"
        );
        assert_eq!(
            utc_date_prefix(UNIX_EPOCH + Duration::from_secs(20_813 * 86_400 + 43_200)),
            "2026-12-26"
        );
        let clamped_10000 = utc_date_prefix(UNIX_EPOCH + Duration::from_secs(2_932_897 * 86_400));
        assert_eq!(clamped_10000, "9999-12-31");
        assert!(is_date_crockford_world_dir_name(
            &format_crockford_world_dir_name(&clamped_10000, 0x7_ABCD)
        ));
    }

    #[test]
    fn list_create_and_delete_sort_by_mtime_and_prevent_overwrite_or_traversal() {
        let root = TempSavesDir::new("crud");
        let missing = root.0.join("does_not_exist");
        assert!(list_worlds(&missing).is_empty());

        assert_eq!(next_default_world_name(&root.0), "world-1");

        let dir1 = create_test_world(&root.0, "world-1", 101).unwrap();
        let dir1_name = dir1.file_name().unwrap().to_str().unwrap().to_owned();
        assert!(is_date_crockford_world_dir_name(&dir1_name));
        assert_eq!(next_default_world_name(&root.0), "world-2");
        let dir2 = create_test_world(&root.0, "world-2", 202).unwrap();
        let dir2_name = dir2.file_name().unwrap().to_str().unwrap().to_owned();
        assert!(is_date_crockford_world_dir_name(&dir2_name));
        assert_ne!(dir1_name, dir2_name);

        let dup1 = create_test_world(&root.0, "world-1", 303).unwrap();
        let dup2 = create_test_world(&root.0, "WORLD-1", 404).unwrap();
        let dup1_name = dup1.file_name().unwrap().to_str().unwrap().to_owned();
        let dup2_name = dup2.file_name().unwrap().to_str().unwrap().to_owned();
        assert!(is_date_crockford_world_dir_name(&dup1_name));
        assert!(is_date_crockford_world_dir_name(&dup2_name));
        let unique_names: HashSet<&str> = [
            dir1_name.as_str(),
            dir2_name.as_str(),
            dup1_name.as_str(),
            dup2_name.as_str(),
        ]
        .into_iter()
        .collect();
        assert_eq!(unique_names.len(), 4);
        delete_world_dir(&root.0, &dup1_name).unwrap();
        delete_world_dir(&root.0, &dup2_name).unwrap();

        let t_old = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        let t_new = UNIX_EPOCH + Duration::from_secs(1_700_000_500);
        fs::OpenOptions::new()
            .write(true)
            .open(dir2.join("world.meta"))
            .unwrap()
            .set_modified(t_old)
            .unwrap();
        fs::OpenOptions::new()
            .write(true)
            .open(dir1.join("world.meta"))
            .unwrap()
            .set_modified(t_new)
            .unwrap();

        fs::write(root.0.join("notes.txt"), "ignore\n").unwrap();
        fs::write(root.0.join("notes.txt.tmp"), "tmp").unwrap();

        let listed = list_worlds(&root.0);
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].dir_name, dir1_name);
        assert_eq!(listed[0].display_name, "world-1");
        assert_eq!(listed[0].seed(), Some(101));
        assert!(listed[0].is_healthy());
        assert_eq!(listed[0].fault_reason(), None);
        assert_eq!(listed[0].modified_secs, 1_700_000_500);
        assert_eq!(listed[1].dir_name, dir2_name);
        assert_eq!(listed[1].display_name, "world-2");
        assert_eq!(listed[1].seed(), Some(202));
        assert!(listed[1].is_healthy());
        assert_eq!(listed[1].modified_secs, 1_700_000_000);

        let outside = TempSavesDir::new("outside");
        fs::write(outside.0.join("world.meta"), b"keep").unwrap();
        let non_world = root.0.join("not_a_world");
        fs::create_dir_all(&non_world).unwrap();

        assert!(delete_world_dir(&root.0, "../outside").is_err());
        assert!(delete_world_dir(&root.0, "a/b").is_err());
        assert!(delete_world_dir(&root.0, "not_a_world").is_err());
        assert!(outside.0.exists());
        assert!(non_world.exists());

        delete_world_dir(&root.0, &dir1_name).unwrap();
        assert!(!dir1.exists());
        assert_eq!(list_worlds(&root.0).len(), 1);
    }

    #[test]
    fn list_worlds_exposes_faulted_worlds_ignores_utility_dirs_and_never_opens_redb() {
        let root = TempSavesDir::new("faults");
        assert!(list_worlds(&root.0).is_empty());

        let file_as_root = root.0.join("not_a_dir");
        fs::write(&file_as_root, b"x").unwrap();
        assert!(list_worlds(&file_as_root).is_empty());
        fs::remove_file(&file_as_root).unwrap();

        let healthy_dir = create_test_world(&root.0, "healthy-locked", 777).unwrap();
        let healthy_name = healthy_dir
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        let redb_path = healthy_dir.join("world.redb");
        assert!(redb_path.is_file() && fs::metadata(&redb_path).unwrap().len() > 0);
        #[cfg(windows)]
        let _exclusive_lock = {
            use std::os::windows::fs::OpenOptionsExt;
            fs::OpenOptions::new()
                .read(true)
                .write(true)
                .share_mode(0)
                .open(&redb_path)
                .unwrap()
        };

        let corrupt_meta_dir = root.0.join("corrupt-meta");
        fs::create_dir_all(&corrupt_meta_dir).unwrap();
        fs::write(corrupt_meta_dir.join("world.meta"), b"BAD_MAGIC_BYTES").unwrap();

        let missing_meta_redb_dir = root.0.join("missing-meta-redb");
        fs::create_dir_all(&missing_meta_redb_dir).unwrap();
        let missing_meta_redb_path = missing_meta_redb_dir.join("world.redb");
        fs::write(&missing_meta_redb_path, b"redb").unwrap();
        #[cfg(windows)]
        let _exclusive_recoverable_lock = {
            use std::os::windows::fs::OpenOptionsExt;
            fs::OpenOptions::new()
                .read(true)
                .write(true)
                .share_mode(0)
                .open(&missing_meta_redb_path)
                .unwrap()
        };

        let meta_is_dir = root.0.join("meta-is-dir");
        fs::create_dir_all(meta_is_dir.join("world.meta")).unwrap();

        let unrelated_db_dir = root.0.join("unrelated-db");
        fs::create_dir_all(&unrelated_db_dir).unwrap();
        fs::write(unrelated_db_dir.join("world.db"), b"sqlite").unwrap();

        let empty_non_world = root.0.join("empty-utility-dir");
        fs::create_dir_all(&empty_non_world).unwrap();
        let non_world_diag = root.0.join("diagnostics");
        fs::create_dir_all(&non_world_diag).unwrap();
        fs::write(non_world_diag.join("diag-123.toml"), "fps = 120\n").unwrap();
        fs::write(root.0.join("stray.toml"), "ignore = true\n").unwrap();

        let same_time = UNIX_EPOCH + Duration::from_secs(1_750_000_000);
        for dir in [
            &healthy_dir,
            &corrupt_meta_dir,
            &missing_meta_redb_dir,
            &meta_is_dir,
        ] {
            let meta = dir.join("world.meta");
            if meta.is_file() {
                fs::OpenOptions::new()
                    .write(true)
                    .open(&meta)
                    .unwrap()
                    .set_modified(same_time)
                    .unwrap();
            }
        }

        let listed = list_worlds(&root.0);
        let names: Vec<&str> = listed.iter().map(|w| w.dir_name.as_str()).collect();
        assert_eq!(names.len(), 4, "listed={names:?}");
        assert!(names.contains(&healthy_name.as_str()));
        assert!(names.contains(&"corrupt-meta"));
        assert!(names.contains(&"missing-meta-redb"));
        assert!(names.contains(&"meta-is-dir"));
        assert!(!names.contains(&"diagnostics"));
        assert!(!names.contains(&"unrelated-db"));
        assert!(!names.contains(&"empty-utility-dir"));

        let healthy = listed.iter().find(|w| w.dir_name == healthy_name).unwrap();
        assert!(healthy.is_healthy());
        assert_eq!(healthy.display_name, "healthy-locked");
        assert_eq!(healthy.seed(), Some(777));
        assert_eq!(healthy.modified_secs, 1_750_000_000);

        let recoverable_redb = listed
            .iter()
            .find(|w| w.dir_name == "missing-meta-redb")
            .unwrap();
        assert!(recoverable_redb.is_recoverable());
        assert_eq!(
            recoverable_redb.recovery_reason(),
            Some("Missing world.meta")
        );

        for fault_name in ["corrupt-meta", "meta-is-dir"] {
            let entry = listed.iter().find(|w| w.dir_name == fault_name).unwrap();
            assert!(entry.is_faulted(), "{fault_name} must be Faulted");
            assert_eq!(entry.seed(), None);
            let reason = entry.fault_reason().expect("fault reason present");
            assert!(!reason.is_empty() && reason.is_ascii(), "reason={reason}");
        }

        #[cfg(windows)]
        drop(_exclusive_recoverable_lock);
        delete_world_dir(&root.0, "corrupt-meta").unwrap();
        delete_world_dir(&root.0, "missing-meta-redb").unwrap();
        delete_world_dir(&root.0, "meta-is-dir").unwrap();
        assert!(delete_world_dir(&root.0, "diagnostics").is_err());
        assert!(delete_world_dir(&root.0, "unrelated-db").is_err());
        assert!(delete_world_dir(&root.0, "empty-utility-dir").is_err());
        assert!(non_world_diag.exists());
        assert!(unrelated_db_dir.exists());

        #[cfg(windows)]
        drop(_exclusive_lock);
        let remaining = list_worlds(&root.0);
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].dir_name, healthy_name);
    }

    #[test]
    fn diagnostics_name_is_treated_as_ordinary_world_name_without_special_casing() {
        let root = TempSavesDir::new("diag_ordinary");
        assert_eq!(
            normalize_world_display_name("diagnostics").unwrap(),
            "diagnostics"
        );
        let world_dir = create_test_world(&root.0, "diagnostics", 42).unwrap();
        let dir_name = world_dir.file_name().unwrap().to_str().unwrap().to_owned();
        assert!(is_date_crockford_world_dir_name(&dir_name));
        let listed = list_worlds(&root.0);
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].dir_name, dir_name);
        assert_eq!(listed[0].display_name, "diagnostics");
        assert!(listed[0].is_healthy());
        delete_world_dir(&root.0, &dir_name).unwrap();
        assert!(!world_dir.exists());
        assert!(list_worlds(&root.0).is_empty());
    }

    #[test]
    fn create_world_dir_initializes_meta_and_redb_healthy_and_openable() {
        let root = TempSavesDir::new("create_complete");
        let nat = test_nat_palette();
        let blk = test_blk_palette();
        let initial_player = PersistedPlayerState {
            play_mode: crate::PersistedPlayMode::Creative,
            ..PersistedPlayerState::default()
        };
        let world_dir = create_world_dir(
            &root.0,
            "fresh-world",
            0xABCD_1234,
            &nat,
            &blk,
            Some(&initial_player),
        )
        .unwrap();
        assert!(world_dir.join(WORLD_META_FILE).is_file());
        assert!(world_dir.join(REDB_FILE).is_file());
        assert!(fs::metadata(world_dir.join(REDB_FILE)).unwrap().len() > 0);

        let (_, health) = inspect_world_dir(&world_dir).expect("fresh world must be inspected");
        assert_eq!(
            health,
            WorldHealth::Healthy {
                seed: 0xABCD_1234,
                format_version: META_FORMAT_VERSION,
            }
        );

        let inspection =
            crate::storage::inspect_world_storage(&world_dir).expect("inspect fresh world.redb");
        assert!(
            inspection.anomalies.is_empty(),
            "{:?}",
            inspection.anomalies
        );
        assert!(inspection.valid_player_state);
        assert_eq!(inspection.db_meta, inspection.sidecar_meta);

        let storage = WorldStorage::open_existing(&world_dir).expect("open newly created world");
        assert_eq!(storage.meta().seed, 0xABCD_1234);
        assert_eq!(storage.meta().natural_palette, nat);
        assert_eq!(storage.meta().block_palette, blk);
        assert_eq!(
            storage.load_player_state().expect("initial player"),
            Some(initial_player)
        );
        storage.flush_and_shutdown().unwrap();
    }

    #[test]
    fn missing_redb_with_intact_meta_is_faulted_and_never_auto_recreated() {
        let root = TempSavesDir::new("missing_redb");
        let world_dir = create_test_world(&root.0, "lost-redb-world", 4242).unwrap();
        let meta_before = fs::read(world_dir.join(WORLD_META_FILE)).unwrap();

        fs::remove_file(world_dir.join(REDB_FILE)).unwrap();
        assert!(!world_dir.join(REDB_FILE).exists());

        let (_, health) = inspect_world_dir(&world_dir).expect("must classify world dir");
        assert_eq!(
            health,
            WorldHealth::Faulted {
                reason: "Missing world.redb".to_owned(),
            }
        );
        let listed = list_worlds(&root.0);
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].fault_reason(), Some("Missing world.redb"));

        let err = WorldStorage::open_existing(&world_dir)
            .err()
            .expect("open_existing must reject world missing world.redb");
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
        assert!(err.to_string().contains("world.redb"));
        assert!(!world_dir.join(REDB_FILE).exists());
        assert_eq!(
            fs::read(world_dir.join(WORLD_META_FILE)).unwrap(),
            meta_before
        );
    }

    #[test]
    fn create_world_dir_stages_in_hidden_dir_and_cleans_up_on_failure() {
        let root = TempSavesDir::new("staging_hidden");
        let nat = test_nat_palette();
        let blk = test_blk_palette();
        let spec = WorldCreateSpec {
            generator_preset: DEFAULT_GENERATOR_PRESET,
            generator_version: DEFAULT_GENERATOR_VERSION,
            seed: 1234,
            natural_palette: &nat,
            block_palette: &blk,
            initial_player_state: None,
            initial_player_pos: None,
        };

        let fixed_alloc = DateCrockfordAllocation {
            date_prefix: "2026-12-26",
            start_code: 0x1_2345,
            step: 1,
            max_slots: MAX_DATE_CROCKFORD_SLOTS,
        };
        let expected_name = format_crockford_world_dir_name("2026-12-26", 0x1_2345);
        let target_path = root.0.join(&expected_name);
        let err = create_world_dir_with_options(
            &root.0,
            "staged-fail",
            &spec,
            &fixed_alloc,
            |staging, _meta, _player| {
                assert_eq!(staging.parent(), Some(root.0.as_path()));
                let staging_name = staging.file_name().and_then(|n| n.to_str()).unwrap();
                assert!(staging_name.starts_with(STAGING_DIR_PREFIX));
                assert!(!target_path.exists());
                fs::write(staging.join(WORLD_META_FILE), b"PARTIAL_META")?;
                assert!(list_worlds(&root.0).is_empty());
                Err(io::Error::other("injected staging init failure"))
            },
        )
        .expect_err("injected staging failure must return Err");
        assert!(err.contains("injected staging init failure"), "err={err}");
        assert!(!target_path.exists());
        let after_fail_entries: Vec<String> = fs::read_dir(&root.0)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(after_fail_entries, vec![CREATION_LOCK_FILE.to_owned()]);

        let retried = create_test_world(&root.0, "staged-fail", 1234)
            .expect("retry after staging failure must succeed");
        let retried_name = retried.file_name().unwrap().to_str().unwrap().to_owned();
        assert!(is_date_crockford_world_dir_name(&retried_name));
        delete_world_dir(&root.0, &retried_name).unwrap();

        let crash_leftover = root.0.join(".creating-crashed-999-1");
        fs::create_dir_all(&crash_leftover).unwrap();
        fs::write(crash_leftover.join(WORLD_META_FILE), b"PARTIAL").unwrap();
        let lock_file = root.0.join(CREATION_LOCK_FILE);
        assert!(lock_file.is_file());

        let dot_world_dir = root.0.join(".alpha");
        {
            let mut dot_meta = WorldMeta::with_seed(5555);
            dot_meta.natural_palette = nat;
            dot_meta.block_palette = blk;
            WorldStorage::create_new(&dot_world_dir, dot_meta)
                .unwrap()
                .flush_and_shutdown()
                .unwrap();
        }
        let dot_faulted_dir = root.0.join(".beta");
        fs::create_dir_all(&dot_faulted_dir).unwrap();
        fs::write(dot_faulted_dir.join(WORLD_META_FILE), b"CORRUPT").unwrap();

        let listed = list_worlds(&root.0);
        let listed_names: Vec<&str> = listed.iter().map(|w| w.dir_name.as_str()).collect();
        assert_eq!(listed_names.len(), 2, "listed={listed_names:?}");
        assert!(listed_names.contains(&".alpha"));
        assert!(listed_names.contains(&".beta"));
        assert!(delete_world_dir(&root.0, ".creating-crashed-999-1").is_err());
        assert!(delete_world_dir(&root.0, CREATION_LOCK_FILE).is_err());
        delete_world_dir(&root.0, ".alpha").unwrap();
        delete_world_dir(&root.0, ".beta").unwrap();
        assert!(list_worlds(&root.0).is_empty());

        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;

            let locked_staging = root.0.join(".creating-locked-cleanup");
            fs::create_dir_all(&locked_staging).unwrap();
            let locked_file = locked_staging.join("lock.tmp");
            fs::write(&locked_file, b"lock").unwrap();
            let _lock = fs::OpenOptions::new()
                .read(true)
                .write(true)
                .share_mode(0)
                .open(&locked_file)
                .unwrap();
            let msg = format_with_staging_cleanup("primary error".to_owned(), &locked_staging);
            assert!(msg.contains("primary error"));
            assert!(msg.contains("failed to clean up staging directory"));
            drop(_lock);
            fs::remove_dir_all(&locked_staging).unwrap();
        }
    }

    #[test]
    fn create_world_dir_publish_is_non_overwriting_and_concurrent_safe() {
        let root = TempSavesDir::new("staging_publish");
        let nat = test_nat_palette();
        let blk = test_blk_palette();

        let first_slot = format_crockford_world_dir_name("2026-12-26", 10);
        let second_slot = format_crockford_world_dir_name("2026-12-26", 11);
        let third_slot = format_crockford_world_dir_name("2026-12-26", 12);
        let existing_empty = root.0.join(&first_slot);
        fs::create_dir(&existing_empty).unwrap();
        let existing_file = root.0.join(&second_slot);
        fs::write(&existing_file, b"KEEP_FILE").unwrap();

        let spec1 = WorldCreateSpec {
            generator_preset: DEFAULT_GENERATOR_PRESET,
            generator_version: DEFAULT_GENERATOR_VERSION,
            seed: 1,
            natural_palette: &nat,
            block_palette: &blk,
            initial_player_state: None,
            initial_player_pos: None,
        };
        let next_dir = create_world_dir_with_options(
            &root.0,
            "existing-collision",
            &spec1,
            &DateCrockfordAllocation {
                date_prefix: "2026-12-26",
                start_code: 10,
                step: 1,
                max_slots: MAX_DATE_CROCKFORD_SLOTS,
            },
            |staging, meta, player| {
                WorldStorage::create_new_with_player(staging, meta, player)
                    .and_then(|s| s.flush_and_shutdown())
            },
        )
        .unwrap();
        assert_eq!(
            next_dir.file_name().and_then(|n| n.to_str()),
            Some(third_slot.as_str())
        );
        assert!(fs::read_dir(&existing_empty).unwrap().next().is_none());
        assert_eq!(fs::read(&existing_file).unwrap(), b"KEEP_FILE");

        let race_slot = format_crockford_world_dir_name("2026-12-26", 0xBEEF);
        let race_target = root.0.join(&race_slot);
        let spec3 = WorldCreateSpec {
            generator_preset: DEFAULT_GENERATOR_PRESET,
            generator_version: DEFAULT_GENERATOR_VERSION,
            seed: 3,
            natural_palette: &nat,
            block_palette: &blk,
            initial_player_state: None,
            initial_player_pos: None,
        };
        let race_err = create_world_dir_with_options(
            &root.0,
            "raced-target",
            &spec3,
            &DateCrockfordAllocation {
                date_prefix: "2026-12-26",
                start_code: 0xBEEF,
                step: 1,
                max_slots: MAX_DATE_CROCKFORD_SLOTS,
            },
            |staging, meta, player| {
                WorldStorage::create_new_with_player(staging, meta, player)
                    .and_then(|storage| storage.flush_and_shutdown())?;
                fs::create_dir(&race_target)?;
                fs::write(race_target.join("sentinel.txt"), b"WINNER")?;
                Ok(())
            },
        )
        .expect_err("publish must refuse to overwrite newly-appeared target");
        assert!(race_err.contains("already exists"), "race_err={race_err}");
        assert_eq!(
            fs::read(race_target.join("sentinel.txt")).unwrap(),
            b"WINNER"
        );
        assert!(!race_target.join(REDB_FILE).exists());

        // 1. 6 线程并发创建同名世界（带超时门控防止子线程异常造成永久阻塞）。
        let race_root = TempSavesDir::new("staging_concurrent");
        let workers = 6_usize;
        let barrier = Arc::new(TimeoutBarrier::new(workers));
        let handles: Vec<_> = (0..workers)
            .map(|i| {
                let saves_root = race_root.0.clone();
                let b = Arc::clone(&barrier);
                let seed = 50_000_u64 + i as u64;
                thread::spawn(move || {
                    b.wait();
                    create_test_world(&saves_root, "same-world", seed).map(|path| (path, seed))
                })
            })
            .collect();

        let mut created = Vec::new();
        for h in handles {
            created.push(h.join().expect("thread must not panic").expect("create"));
        }
        assert_eq!(created.len(), workers);
        let entries: Vec<String> = fs::read_dir(&race_root.0)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries.len(), workers + 1);
        assert!(entries.iter().any(|name| name == CREATION_LOCK_FILE));
        for (path, seed) in &created {
            let storage = WorldStorage::open_existing(path).expect("open published world");
            assert_eq!(storage.meta().seed, *seed);
            assert_eq!(storage.meta().display_name, "same-world");
            storage.flush_and_shutdown().unwrap();
        }

        // 2. 确定性验证 `.creating.lock` 阻塞串行化。
        let inflight_root = TempSavesDir::new("staging_case_folded_inflight");
        let slot_0 = format_crockford_world_dir_name("2026-12-26", 100);
        let slot_1 = format_crockford_world_dir_name("2026-12-26", 101);
        let mut contender: Option<thread::JoinHandle<Result<PathBuf, String>>> = None;
        let spec_foo = WorldCreateSpec {
            generator_preset: DEFAULT_GENERATOR_PRESET,
            generator_version: DEFAULT_GENERATOR_VERSION,
            seed: 7777,
            natural_palette: &nat,
            block_palette: &blk,
            initial_player_state: None,
            initial_player_pos: None,
        };
        let published = create_world_dir_with_options(
            &inflight_root.0,
            "Foo",
            &spec_foo,
            &DateCrockfordAllocation {
                date_prefix: "2026-12-26",
                start_code: 100,
                step: 1,
                max_slots: MAX_DATE_CROCKFORD_SLOTS,
            },
            |staging, meta, player| {
                let lock_file = inflight_root.0.join(CREATION_LOCK_FILE);
                let probe = fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(&lock_file)?;
                assert!(matches!(
                    probe.try_lock(),
                    Err(fs::TryLockError::WouldBlock)
                ));
                assert!(list_worlds(&inflight_root.0).is_empty());
                let contender_root = inflight_root.0.clone();
                let nat_c = test_nat_palette();
                let blk_c = test_blk_palette();
                contender = Some(thread::spawn(move || {
                    let spec_c = WorldCreateSpec {
                        generator_preset: DEFAULT_GENERATOR_PRESET,
                        generator_version: DEFAULT_GENERATOR_VERSION,
                        seed: 8888,
                        natural_palette: &nat_c,
                        block_palette: &blk_c,
                        initial_player_state: None,
                        initial_player_pos: None,
                    };
                    create_world_dir_with_options(
                        &contender_root,
                        "foo",
                        &spec_c,
                        &DateCrockfordAllocation {
                            date_prefix: "2026-12-26",
                            start_code: 100,
                            step: 1,
                            max_slots: MAX_DATE_CROCKFORD_SLOTS,
                        },
                        |s, m, p| {
                            WorldStorage::create_new_with_player(s, m, p)
                                .and_then(|st| st.flush_and_shutdown())
                        },
                    )
                }));
                WorldStorage::create_new_with_player(staging, meta, player)
                    .and_then(|storage| storage.flush_and_shutdown())
            },
        )
        .expect("holder of creation lock must publish cleanly");
        assert_eq!(published, inflight_root.0.join(&slot_0));
        let second_path = contender
            .expect("contender spawned")
            .join()
            .expect("contender must not panic")
            .expect("serialized contender must roll to next slot");
        assert_eq!(second_path, inflight_root.0.join(&slot_1));

        // 3. 不同世界并发创建在 `.creating.lock` 上平稳串行（带超时门控）。
        let distinct_root = TempSavesDir::new("staging_distinct_concurrent");
        let distinct_names = ["WorldA", "WorldB", "WorldC"];
        let distinct_barrier = Arc::new(TimeoutBarrier::new(distinct_names.len()));
        let distinct_handles: Vec<_> = distinct_names
            .into_iter()
            .enumerate()
            .map(|(i, world_name)| {
                let saves_root = distinct_root.0.clone();
                let b = Arc::clone(&distinct_barrier);
                let seed = 70_000_u64 + i as u64;
                thread::spawn(move || {
                    b.wait();
                    create_test_world(&saves_root, world_name, seed).map(|path| (path, seed))
                })
            })
            .collect();
        for h in distinct_handles {
            let (path, seed) = h
                .join()
                .expect("distinct worker must not panic")
                .expect("distinct concurrent world creation must succeed");
            let s = WorldStorage::open_existing(&path).expect("open distinct world");
            assert_eq!(s.meta().seed, seed);
            s.flush_and_shutdown().unwrap();
        }
        assert_eq!(list_worlds(&distinct_root.0).len(), 3);

        // 4. 6 线程并发创建大小写折叠变体（带超时门控）。
        let case_root = TempSavesDir::new("staging_case_folded_concurrent");
        let variants = [
            "CaseWorld",
            "caseworld",
            "CASEWORLD",
            "cAsEwOrLd",
            "CaseWorld",
            "caseworld",
        ];
        let case_barrier = Arc::new(TimeoutBarrier::new(variants.len()));
        let case_handles: Vec<_> = variants
            .into_iter()
            .enumerate()
            .map(|(i, variant)| {
                let saves_root = case_root.0.clone();
                let b = Arc::clone(&case_barrier);
                let seed = 60_000_u64 + i as u64;
                thread::spawn(move || {
                    b.wait();
                    create_test_world(&saves_root, variant, seed).map(|path| (path, seed))
                })
            })
            .collect();
        let mut case_created = Vec::new();
        for h in case_handles {
            case_created.push(h.join().expect("thread must not panic").expect("create"));
        }
        assert_eq!(case_created.len(), 6);
        let case_non_lock_entries: Vec<String> = fs::read_dir(&case_root.0)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|name| name != CREATION_LOCK_FILE)
            .collect();
        assert_eq!(case_non_lock_entries.len(), 6);
        let lower_set: HashSet<String> = case_non_lock_entries
            .iter()
            .map(|s| s.to_ascii_lowercase())
            .collect();
        assert_eq!(lower_set.len(), 6);
        for (case_path, case_seed) in &case_created {
            let case_storage = WorldStorage::open_existing(case_path).unwrap();
            assert_eq!(case_storage.meta().seed, *case_seed);
            case_storage.flush_and_shutdown().unwrap();
        }

        // 5. 未加锁遗留 `.creating.lock` 绝不阻塞后续创建；目录枚举 I/O 错必须向上传播。
        let stale_lock_root = TempSavesDir::new("stale_lock_recovery");
        let stale_lock = stale_lock_root.0.join(CREATION_LOCK_FILE);
        fs::write(&stale_lock, b"").unwrap();
        let alpha_dir = create_test_world(&stale_lock_root.0, "Alpha", 4242).unwrap();
        let alpha_dir_name = alpha_dir.file_name().unwrap().to_str().unwrap().to_owned();
        assert!(delete_world_dir(&stale_lock_root.0, CREATION_LOCK_FILE).is_err());

        let not_a_dir = stale_lock_root.0.join("plain_file");
        fs::write(&not_a_dir, b"x").unwrap();
        assert!(has_case_insensitive_entry(&not_a_dir, &alpha_dir_name).is_err());
        assert!(
            ensure_target_absent(
                &not_a_dir,
                &alpha_dir_name,
                &not_a_dir.join(&alpha_dir_name),
            )
            .is_err()
        );
        assert!(
            find_available_world_dir_name_in(
                &not_a_dir,
                &DateCrockfordAllocation {
                    date_prefix: "2026-12-26",
                    start_code: 0,
                    step: 1,
                    max_slots: MAX_DATE_CROCKFORD_SLOTS,
                },
            )
            .is_err()
        );
    }

    #[test]
    fn decoupled_display_name_creates_crockford_dirs_and_preserves_display_name() {
        let root = TempSavesDir::new("decoupled_names");
        let dir_cn1 = create_test_world(&root.0, "我的世界", 1001).unwrap();
        let dir_cn2 = create_test_world(&root.0, "我的世界", 1002).unwrap();
        let dir_con = create_test_world(&root.0, "CON", 1003).unwrap();
        let dir_mw1 = create_test_world(&root.0, "My World 1!", 1004).unwrap();
        let dir_mw2 = create_test_world(&root.0, "My World 1!", 1005).unwrap();
        let dir_slash = create_test_world(&root.0, "a/b:c", 1006).unwrap();

        let created = [
            (&dir_cn1, "我的世界", 1001_u64),
            (&dir_cn2, "我的世界", 1002),
            (&dir_con, "CON", 1003),
            (&dir_mw1, "My World 1!", 1004),
            (&dir_mw2, "My World 1!", 1005),
            (&dir_slash, "a/b:c", 1006),
        ];
        let mut dir_names = Vec::with_capacity(created.len());
        for (path, _, _) in &created {
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap()
                .to_owned();
            assert!(is_date_crockford_world_dir_name(&name));
            dir_names.push(name);
        }
        let unique_names: HashSet<&str> = dir_names.iter().map(String::as_str).collect();
        assert_eq!(unique_names.len(), 6);

        let listed = list_worlds(&root.0);
        assert_eq!(listed.len(), 6);
        for (dir_name, (_, expected_display, expected_seed)) in dir_names.iter().zip(created.iter())
        {
            let summary = listed.iter().find(|w| w.dir_name == *dir_name).unwrap();
            assert!(summary.is_healthy());
            assert_eq!(summary.display_name, *expected_display);
            assert_eq!(summary.seed(), Some(*expected_seed));
        }

        delete_world_dir(&root.0, &dir_names[0]).unwrap();
        assert!(!dir_cn1.exists());
        assert!(dir_cn2.exists());
        let storage_cn2 = WorldStorage::open_existing(&dir_cn2).unwrap();
        assert_eq!(storage_cn2.meta().display_name, "我的世界");
        assert_eq!(storage_cn2.meta().seed, 1002);
        storage_cn2.flush_and_shutdown().unwrap();

        let recreated = create_test_world(&root.0, "我的世界", 1007).unwrap();
        let recreated_name = recreated.file_name().unwrap().to_str().unwrap();
        assert!(is_date_crockford_world_dir_name(recreated_name));
        assert_ne!(recreated_name, dir_names[1]);
    }

    #[test]
    fn crockford_collision_rerolls_without_suffix_and_errors_when_slots_exhausted() {
        let root = TempSavesDir::new("crockford_collision");
        let nat = test_nat_palette();
        let blk = test_blk_palette();

        // 1. 代数性质验证：步长经 `| 1` 强制为奇数，与 2^20 互质，因此线性同余探测在 Z_{2^20} 上构成双射；
        //    结合 32 个互异 Crockford 字符表，全周期严格覆盖 2^20 个互异且合法的 XXXX 编码。
        let unique_alphabet: HashSet<u8> = CROCKFORD_BASE32.iter().copied().collect();
        assert_eq!(unique_alphabet.len(), 32);
        for raw_step in [0_u32, 2, 0x5_4320, 0x5_4321, u32::MAX] {
            let effective_step = (raw_step | 1) & DATE_CROCKFORD_SLOT_MASK;
            assert_eq!(effective_step & 1, 1);
            assert_eq!(gcd_u32(effective_step, MAX_DATE_CROCKFORD_SLOTS as u32), 1);
        }

        let step = 0x5_4321_u32;
        let start = 0xA_BCDE_u32;
        assert_eq!(
            probe_crockford_slot_code(start, step, 0),
            probe_crockford_slot_code(start, step, MAX_DATE_CROCKFORD_SLOTS)
        );
        let effective_step = (step | 1) & DATE_CROCKFORD_SLOT_MASK;
        assert_eq!(
            probe_crockford_slot_code(start, step, MAX_DATE_CROCKFORD_SLOTS - 1),
            start.wrapping_sub(effective_step) & DATE_CROCKFORD_SLOT_MASK
        );

        // 2. 局部区间（首尾各 512 个槽位）实测编解码双射性与合法性。
        let mut sample_suffixes = HashSet::with_capacity(1024);
        for attempt in (0..512).chain(MAX_DATE_CROCKFORD_SLOTS - 512..MAX_DATE_CROCKFORD_SLOTS) {
            let code = probe_crockford_slot_code(start, step, attempt);
            let suffix = encode_crockford_4(code);
            assert!(suffix.iter().all(|b| CROCKFORD_BASE32.contains(b)));
            assert_eq!(decode_crockford_4(suffix), code);
            assert!(sample_suffixes.insert(suffix));
        }

        // 3. 预设前两个候选槽位（含大小写折叠）已占用，最大槽位集为 3：命中第 3 个槽位并在耗尽后报错。
        let start_code = 0x0_540A_u32;
        let slot_0 = format_crockford_world_dir_name("2026-12-26", start_code);
        let slot_1 = format_crockford_world_dir_name(
            "2026-12-26",
            probe_crockford_slot_code(start_code, 3, 1),
        );
        let slot_2 = format_crockford_world_dir_name(
            "2026-12-26",
            probe_crockford_slot_code(start_code, 3, 2),
        );
        assert_eq!(slot_0, "2026-12-26_0N0A");
        assert_eq!(slot_1, "2026-12-26_0N0D");
        fs::create_dir(root.0.join(&slot_0)).unwrap();
        fs::create_dir(root.0.join(slot_1.to_ascii_lowercase())).unwrap();

        let alloc = DateCrockfordAllocation {
            date_prefix: "2026-12-26",
            start_code,
            step: 3,
            max_slots: 3,
        };
        let spec77 = WorldCreateSpec {
            generator_preset: DEFAULT_GENERATOR_PRESET,
            generator_version: DEFAULT_GENERATOR_VERSION,
            seed: 77,
            natural_palette: &nat,
            block_palette: &blk,
            initial_player_state: None,
            initial_player_pos: None,
        };
        let created = create_world_dir_with_options(
            &root.0,
            "collision-test",
            &spec77,
            &alloc,
            |staging, meta, player| {
                WorldStorage::create_new_with_player(staging, meta, player)
                    .and_then(|s| s.flush_and_shutdown())
            },
        )
        .unwrap();
        let created_name = created.file_name().unwrap().to_str().unwrap();
        assert_eq!(created_name, slot_2);
        assert!(is_date_crockford_world_dir_name(created_name));
        assert!(!created_name.ends_with("-2"));

        let spec88 = WorldCreateSpec {
            generator_preset: DEFAULT_GENERATOR_PRESET,
            generator_version: DEFAULT_GENERATOR_VERSION,
            seed: 88,
            natural_palette: &nat,
            block_palette: &blk,
            initial_player_state: None,
            initial_player_pos: None,
        };
        let exhausted = create_world_dir_with_options(
            &root.0,
            "collision-test",
            &spec88,
            &alloc,
            |staging, meta, player| {
                WorldStorage::create_new_with_player(staging, meta, player)
                    .and_then(|s| s.flush_and_shutdown())
            },
        )
        .expect_err("exhausted slots must return Err instead of falling back to -2");
        assert!(exhausted.contains("No available world directory slots"));
        for entry in fs::read_dir(&root.0).unwrap().flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            assert!(!name.starts_with(STAGING_DIR_PREFIX), "leftover={name}");
        }
    }

    #[test]
    fn next_default_world_name_deduplicates_by_display_name_for_crockford_dirs() {
        let root = TempSavesDir::new("default_name_dedup");
        assert_eq!(next_default_world_name(&root.0), "world-1");
        let d1 = create_test_world(&root.0, "world-1", 1).unwrap();
        assert!(is_date_crockford_world_dir_name(
            d1.file_name().unwrap().to_str().unwrap()
        ));
        assert_eq!(next_default_world_name(&root.0), "world-2");

        let d2 = create_test_world(&root.0, "WORLD-2", 2).unwrap();
        assert!(is_date_crockford_world_dir_name(
            d2.file_name().unwrap().to_str().unwrap()
        ));
        assert_eq!(next_default_world_name(&root.0), "world-3");

        let imported = root.0.join("world-3");
        let mut imported_meta = WorldMeta::with_seed(3);
        imported_meta.display_name = "Imported World".to_owned();
        imported_meta.natural_palette = test_nat_palette();
        imported_meta.block_palette = test_blk_palette();
        WorldStorage::create_new(&imported, imported_meta)
            .unwrap()
            .flush_and_shutdown()
            .unwrap();
        assert_eq!(next_default_world_name(&root.0), "world-4");
    }

    #[test]
    fn external_custom_named_world_dir_remains_listable_openable_and_deletable() {
        let root = TempSavesDir::new("external_import");
        let created = create_test_world(&root.0, "Imported Save", 0xCAFE_0001).unwrap();
        let imported_dir = root.0.join("Custom Legacy Folder");
        fs::rename(&created, &imported_dir).unwrap();
        assert!(!is_date_crockford_world_dir_name("Custom Legacy Folder"));

        let listed = list_worlds(&root.0);
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].dir_name, "Custom Legacy Folder");
        assert_eq!(listed[0].display_name, "Imported Save");
        assert!(listed[0].is_healthy());
        assert_eq!(listed[0].seed(), Some(0xCAFE_0001));

        let storage = WorldStorage::open_existing(&imported_dir).unwrap();
        assert_eq!(storage.meta().display_name, "Imported Save");
        storage.flush_and_shutdown().unwrap();

        delete_world_dir(&root.0, "Custom Legacy Folder").unwrap();
        assert!(!imported_dir.exists());
        assert!(list_worlds(&root.0).is_empty());
    }

    #[test]
    fn world_health_three_state_distinguishes_recoverable_meta_from_redb_faults() {
        let root = TempSavesDir::new("three_state");

        let missing_meta_dir = create_test_world(&root.0, "missing-meta-ok", 0x1111_2222).unwrap();
        let missing_meta_name = missing_meta_dir
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        let redb_before_missing = fs::read(missing_meta_dir.join(REDB_FILE)).unwrap();
        fs::remove_file(missing_meta_dir.join(WORLD_META_FILE)).unwrap();

        let corrupt_meta_dir = create_test_world(&root.0, "corrupt-meta-ok", 0x3333_4444).unwrap();
        let corrupt_meta_name = corrupt_meta_dir
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        let corrupt_meta_bytes = b"CORRUPT_META_BYTES".to_vec();
        fs::write(corrupt_meta_dir.join(WORLD_META_FILE), &corrupt_meta_bytes).unwrap();
        let redb_before_corrupt = fs::read(corrupt_meta_dir.join(REDB_FILE)).unwrap();

        let meta_dir_conflict =
            create_test_world(&root.0, "meta-dir-conflict", 0x5555_6666).unwrap();
        let meta_dir_conflict_name = meta_dir_conflict
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        fs::remove_file(meta_dir_conflict.join(WORLD_META_FILE)).unwrap();
        fs::create_dir(meta_dir_conflict.join(WORLD_META_FILE)).unwrap();

        let empty_redb_dir = create_test_world(&root.0, "empty-redb", 0x6666_7777).unwrap();
        let empty_redb_name = empty_redb_dir
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        fs::remove_file(empty_redb_dir.join(WORLD_META_FILE)).unwrap();
        fs::write(empty_redb_dir.join(REDB_FILE), b"").unwrap();

        let both_corrupt = create_test_world(&root.0, "both-corrupt", 0x7777_8888).unwrap();
        let both_corrupt_name = both_corrupt
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        fs::write(both_corrupt.join(WORLD_META_FILE), b"BAD_META").unwrap();
        let mut bad_redb = fs::read(both_corrupt.join(REDB_FILE)).unwrap();
        bad_redb[0] ^= 0xFF;
        bad_redb[16] ^= 0xFF;
        fs::write(both_corrupt.join(REDB_FILE), &bad_redb).unwrap();

        let repair_dir = create_test_world(&root.0, "repair-needed", 0x9999_AAAA).unwrap();
        let repair_name = repair_dir.file_name().unwrap().to_str().unwrap().to_owned();
        fs::remove_file(repair_dir.join(WORLD_META_FILE)).unwrap();
        let repair_redb_path = repair_dir.join(REDB_FILE);
        let mut repair_bytes = fs::read(&repair_redb_path).unwrap();
        repair_bytes[9] |= 0x02;
        fs::write(&repair_redb_path, &repair_bytes).unwrap();

        let listed = list_worlds(&root.0);
        assert_eq!(listed.len(), 6);

        let missing_entry = listed
            .iter()
            .find(|w| w.dir_name == missing_meta_name)
            .unwrap();
        assert!(missing_entry.is_recoverable());
        assert!(!missing_meta_dir.join(WORLD_META_FILE).exists());
        assert_eq!(
            fs::read(missing_meta_dir.join(REDB_FILE)).unwrap(),
            redb_before_missing
        );

        let corrupt_entry = listed
            .iter()
            .find(|w| w.dir_name == corrupt_meta_name)
            .unwrap();
        assert!(corrupt_entry.is_recoverable());
        assert_eq!(
            fs::read(corrupt_meta_dir.join(WORLD_META_FILE)).unwrap(),
            corrupt_meta_bytes
        );
        assert_eq!(
            fs::read(corrupt_meta_dir.join(REDB_FILE)).unwrap(),
            redb_before_corrupt
        );

        let dir_conflict_entry = listed
            .iter()
            .find(|w| w.dir_name == meta_dir_conflict_name)
            .unwrap();
        assert!(dir_conflict_entry.is_faulted());
        assert_eq!(
            dir_conflict_entry.fault_reason(),
            Some("world.meta is not a regular file")
        );

        let empty_redb_entry = listed
            .iter()
            .find(|w| w.dir_name == empty_redb_name)
            .unwrap();
        assert!(empty_redb_entry.is_faulted());
        assert_eq!(
            empty_redb_entry.fault_reason(),
            Some("Empty or invalid world.redb")
        );

        let both_corrupt_entry = listed
            .iter()
            .find(|w| w.dir_name == both_corrupt_name)
            .unwrap();
        assert!(both_corrupt_entry.is_recoverable());
        let both_corrupt_err = WorldStorage::open_existing(&both_corrupt)
            .err()
            .expect("corrupted redb must fail open_existing");
        assert!(WorldStorage::is_confirmed_db_fault_error(&both_corrupt_err));

        let repair_entry = listed.iter().find(|w| w.dir_name == repair_name).unwrap();
        assert!(repair_entry.is_recoverable());
        assert!(!repair_dir.join(WORLD_META_FILE).exists());
        assert_eq!(fs::read(&repair_redb_path).unwrap(), repair_bytes);

        let recovered =
            WorldStorage::open_existing(&repair_dir).expect("explicit open recovers RepairAborted");
        assert_eq!(recovered.meta().seed, 0x9999_AAAA);
        recovered.flush_and_shutdown().unwrap();
        assert_eq!(
            inspect_world_health(&repair_dir),
            Some(WorldHealth::Healthy {
                seed: 0x9999_AAAA,
                format_version: META_FORMAT_VERSION,
            })
        );
    }

    #[test]
    fn v1_world_meta_and_redb_are_marked_faulted_rejected_and_deletable() {
        let root = TempSavesDir::new("v1_reject");
        let v1_dir = create_test_world(&root.0, "legacy-v1-world", 0x1234_5678).unwrap();
        let v1_dir_name = v1_dir.file_name().unwrap().to_str().unwrap().to_owned();

        let mut v1_meta = vec![0_u8; 41];
        v1_meta[0..4].copy_from_slice(b"VDMT");
        v1_meta[4..8].copy_from_slice(&1_u32.to_le_bytes());
        v1_meta[8..16].copy_from_slice(&0x1234_5678_u64.to_le_bytes());
        for (i, val) in [8.0_f32, 15.5, 8.0].iter().enumerate() {
            v1_meta[16 + i * 4..20 + i * 4].copy_from_slice(&val.to_le_bytes());
        }
        for (i, val) in [-0.25_f32, -0.22].iter().enumerate() {
            v1_meta[28 + i * 4..32 + i * 4].copy_from_slice(&val.to_le_bytes());
        }
        v1_meta[36] = 0;
        let hdr_crc = crate::storage::crc32(&v1_meta[0..37]);
        v1_meta[37..41].copy_from_slice(&hdr_crc.to_le_bytes());
        v1_meta.extend_from_slice(b"VDPL");
        v1_meta.extend_from_slice(&0_u32.to_le_bytes());
        v1_meta.extend_from_slice(&0_u32.to_le_bytes());
        let trl_crc = crate::storage::crc32(&v1_meta[41..]);
        v1_meta.extend_from_slice(&trl_crc.to_le_bytes());

        fs::write(v1_dir.join(WORLD_META_FILE), &v1_meta).unwrap();
        {
            const META_TABLE: redb::TableDefinition<'_, &str, &[u8]> =
                redb::TableDefinition::new("world_meta");
            let db = redb::Database::open(v1_dir.join(REDB_FILE)).unwrap();
            let txn = db.begin_write().unwrap();
            {
                let mut t = txn.open_table(META_TABLE).unwrap();
                t.insert("world_meta", v1_meta.as_slice()).unwrap();
            }
            txn.commit().unwrap();
        }

        let health = inspect_world_health(&v1_dir).expect("v1 dir inspected");
        assert!(matches!(health, WorldHealth::Faulted { .. }));
        if let WorldHealth::Faulted { reason } = &health {
            assert!(reason.contains("v1"), "reason={reason}");
        }
        assert!(WorldStorage::open_existing(&v1_dir).is_err());

        delete_world_dir(&root.0, &v1_dir_name).unwrap();
        assert!(list_worlds(&root.0).is_empty());
    }

    #[test]
    fn open_existing_error_classification_separates_db_faults_from_locks_and_meta_dir() {
        let root = TempSavesDir::new("open_error_classify");
        let world_dir = create_test_world(&root.0, "intact-meta-bad-id", 0x55AA_1234).unwrap();
        let world_dir_name = world_dir.file_name().unwrap().to_str().unwrap().to_owned();
        let meta_before = fs::read(world_dir.join(WORLD_META_FILE)).unwrap();

        let locked_storage = WorldStorage::open_existing(&world_dir).unwrap();
        let lock_err = WorldStorage::open_existing(&world_dir)
            .err()
            .expect("second open must fail while locked");
        assert!(!WorldStorage::is_confirmed_db_fault_error(&lock_err));
        locked_storage.flush_and_shutdown().unwrap();

        let meta_dir_only = create_test_world(&root.0, "meta-dir-intact-db", 0x1122_3344).unwrap();
        fs::remove_file(meta_dir_only.join(WORLD_META_FILE)).unwrap();
        fs::create_dir(meta_dir_only.join(WORLD_META_FILE)).unwrap();
        assert_eq!(
            inspect_world_health(&meta_dir_only),
            Some(WorldHealth::Faulted {
                reason: "world.meta is not a regular file".to_owned(),
            })
        );
        let meta_dir_err = WorldStorage::open_existing(&meta_dir_only)
            .err()
            .expect("directory at world.meta must fail sidecar write");
        assert!(!WorldStorage::is_confirmed_db_fault_error(&meta_dir_err));

        let redb_path = world_dir.join(REDB_FILE);
        {
            const META_TABLE: redb::TableDefinition<'_, &str, &[u8]> =
                redb::TableDefinition::new("world_meta");
            let db = redb::Database::open(&redb_path).unwrap();
            let txn = db.begin_write().unwrap();
            {
                let mut table = txn.open_table(META_TABLE).unwrap();
                table.insert("world_instance_id", &b"12345678"[..]).unwrap();
            }
            txn.commit().unwrap();
        }
        assert_eq!(
            fs::read(world_dir.join(WORLD_META_FILE)).unwrap(),
            meta_before
        );
        let redb_before = fs::read(&redb_path).unwrap();

        let fast_listed = list_worlds(&root.0);
        let entry = fast_listed
            .iter()
            .find(|w| w.dir_name == world_dir_name)
            .unwrap();
        assert!(entry.is_healthy());
        let bad_id_err = WorldStorage::open_existing(&world_dir)
            .err()
            .expect("invalid world_instance_id must fail open_existing");
        assert!(WorldStorage::is_confirmed_db_fault_error(&bad_id_err));
        assert!(bad_id_err.to_string().contains("world_instance_id"));
        assert_eq!(fs::read(&redb_path).unwrap(), redb_before);

        let tail_trunc_dir =
            create_test_world(&root.0, "tail-trunc-one-byte", 0x3344_5566).unwrap();
        let tail_redb = tail_trunc_dir.join(REDB_FILE);
        let mut tail_bytes = fs::read(&tail_redb).unwrap();
        tail_bytes.pop();
        fs::write(&tail_redb, &tail_bytes).unwrap();
        let tail_err = WorldStorage::open_existing(&tail_trunc_dir)
            .err()
            .expect("1-byte tail truncated redb must fail open_existing");
        assert!(WorldStorage::is_confirmed_db_fault_error(&tail_err));

        let truncated_magic = redb_before[..9].to_vec();
        fs::write(&redb_path, &truncated_magic).unwrap();
        let trunc_err = WorldStorage::open_existing(&world_dir)
            .err()
            .expect("9-byte truncated redb must fail open_existing");
        assert!(WorldStorage::is_confirmed_db_fault_error(&trunc_err));
        assert_eq!(fs::read(&redb_path).unwrap(), truncated_magic);
    }

    #[test]
    fn create_world_dir_with_spawn_persists_initial_player_pos_and_rejects_non_finite() {
        let root = TempSavesDir::new("spawn_pos");
        let nat = test_nat_palette();
        let blk = test_blk_palette();
        let custom_spawn = [124.25_f32, 68.8, -312.75];

        let spawned_dir = create_world_dir_with_spawn(
            &root.0,
            "spawn-world",
            0x9988_7766,
            DEFAULT_GENERATOR_PRESET,
            DEFAULT_GENERATOR_VERSION,
            &nat,
            &blk,
            None,
            Some(custom_spawn),
        )
        .expect("create world with explicit spawn");
        let storage = WorldStorage::open_existing(&spawned_dir).expect("open spawned world");
        assert_eq!(storage.meta().player_pos, custom_spawn);
        storage.flush_and_shutdown().unwrap();

        let default_dir = create_world_dir_with_spawn(
            &root.0,
            "default-spawn-world",
            0x1122_3344,
            DEFAULT_GENERATOR_PRESET,
            DEFAULT_GENERATOR_VERSION,
            &nat,
            &blk,
            None,
            None,
        )
        .expect("create world without explicit spawn");
        let default_storage =
            WorldStorage::open_existing(&default_dir).expect("open default spawn world");
        assert_eq!(
            default_storage.meta().player_pos,
            WorldMeta::default().player_pos
        );
        default_storage.flush_and_shutdown().unwrap();

        let bad_err = create_world_dir_with_spawn(
            &root.0,
            "bad-spawn-world",
            1,
            DEFAULT_GENERATOR_PRESET,
            DEFAULT_GENERATOR_VERSION,
            &nat,
            &blk,
            None,
            Some([0.0, f32::NAN, 0.0]),
        )
        .expect_err("non-finite spawn pos must fail cleanly");
        assert!(!bad_err.is_empty());
        for entry in fs::read_dir(&root.0).unwrap().flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            assert!(!name.starts_with(STAGING_DIR_PREFIX), "leftover={name}");
        }
    }
}
