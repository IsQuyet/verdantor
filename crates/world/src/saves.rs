use std::collections::HashSet;
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::content::ContentRegistry;
use crate::storage::{
    AuthoritativeDbProbe, LEGACY_LOG_FILE, META_FILE as WORLD_META_FILE, REDB_FILE,
    WORLD_ARTIFACT_FILES, WorldMeta, WorldStorage, probe_authoritative_db,
};

const MAX_WORLD_NAME_LEN: usize = 64;
const HASH_SUFFIX_LEN: usize = 8;
const MAX_SLUG_LEN_WITH_HASH: usize = MAX_WORLD_NAME_LEN - 1 - HASH_SUFFIX_LEN;
const NON_ASCII_FALLBACK_PREFIX: &str = "world";
const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0100_0000_01b3;
const STAGING_DIR_PREFIX: &str = ".creating-";
const CREATION_LOCK_FILE: &str = ".creating.lock";

const WINDOWS_RESERVED_NAMES: [&str; 22] = [
    "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
    "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
];

/// 世界存档目录健康状态（列表选档阶段仅基于纯文件系统元数据检查，绝不打开 `world.redb` 或扫描区块正文）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorldHealth {
    /// `world.meta` 可读且 `world.redb` 为非空常规文件（无锁快速路径，不打开 `world.redb`）。
    Healthy { seed: u64, format_version: u32 },
    /// 旁侧展示摘要 `world.meta` 缺失或损坏，但 `world.redb` 为非空常规文件，
    /// 允许通过显式恢复入口尝试从主库重建摘要并打开。
    Recoverable { reason: String },
    /// `world.meta` 非常规文件（如目录占位）、`world.redb` 缺失/为空/非常规文件/不可访问/仅为旧版 `chunks.log`，
    /// 或经单路径打开复核已确认主库格式/schema 故障，禁止打开。
    Faulted { reason: String },
}

/// `./saves/<world_dir>/` 下的世界目录只读摘要（供标题界面无锁展示与坏档隔离）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorldSummary {
    pub dir_name: String,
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

/// 单路径打开失败后的只读主库故障定性：仅对已存在的非空常规 `world.redb` 文件通过 `ReadOnlyDatabase`
/// 执行无写、不扫描区块正文的轻量表头与 schema 校验（含 16 字节 `world_instance_id`、`world_meta`、
/// `player_state` 与 `chunk_diffs`）。
///
/// 仅在确认主库内容或 schema 故障时返回 `Some(reason)`；对 `world.meta` 路径故障、缺失/0 字节 `world.redb`
/// （已由纯文件系统无锁快路径 [`list_worlds`] 实时识别），以及文件锁占用、崩溃待恢复或瞬态 I/O 受阻均返回 `None`，
/// 避免把可即时消除的路径故障或瞬态错误误缓存为主库故障。
#[must_use]
pub fn probe_world_db_fault(dir: &Path) -> Option<String> {
    if !matches!(check_redb_presence(dir), RedbPresence::PresentNonEmpty(_)) {
        return None;
    }
    match probe_authoritative_db(dir) {
        AuthoritativeDbProbe::Faulted(reason) => Some(reason),
        AuthoritativeDbProbe::Intact
        | AuthoritativeDbProbe::RepairRequired
        | AuthoritativeDbProbe::TransientError => None,
    }
}

/// 无锁快速列举 `saves_root` 下的世界目录（仅检查 `world.meta` 与文件系统元信息，绝不打开 `world.redb` 或扫描区块正文）。
///
/// 仅 `world.meta` 缺失或损坏而 `world.redb` 为非空常规文件时以 [`WorldHealth::Recoverable`] 保留；
/// `world.meta` 非常规文件或 `world.redb` 缺失/为空/不兼容时以 [`WorldHealth::Faulted`] 保留；
/// 全局文件与非世界子目录（如 `diagnostics/`）会被忽略。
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
        if !is_single_child_dir_name(&dir_name)
            || is_staging_entry(&dir_name)
            || is_reserved_utility_dir(&dir_name)
        {
            continue;
        }
        let path = entry.path();
        let Some((modified, health)) = inspect_world_dir(&path) else {
            continue;
        };
        let modified_secs = modified
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        items.push((
            modified,
            WorldSummary {
                dir_name,
                path,
                modified_secs,
                health,
            },
        ));
    }

    items.sort_by(|(t_a, a), (t_b, b)| t_b.cmp(t_a).then_with(|| a.dir_name.cmp(&b.dir_name)));
    items.into_iter().map(|(_, summary)| summary).collect()
}

/// 计算世界名称的 32-bit 确定性短哈希（由 64-bit FNV-1a 高低半区异或折叠生成，用于区分非 ASCII 世界目录名）。
const fn short_world_name_hash(raw: &str) -> u32 {
    let h = fnv1a_64(raw.as_bytes());
    ((h >> 32) ^ h) as u32
}

/// 清洗并校验世界目录名：仅输出安全 ASCII 字母/数字/`-`/`_`，空格转为 `-`，拒绝路径穿越、
/// 系统保留名、暂存前缀与内部工具目录名。
///
/// 当输入包含非 ASCII 字符（如纯中文或中英混排）时，基于原始去空白名称追加 8 位确定性十六进制
/// 32-bit FNV-1a 短哈希（`-<8hex>`），将不同非 ASCII 名称分散到 `2^32` 个桶中以消除系统性折叠冲突；
/// 极端情况下若仍发生哈希碰撞，后续建档会安全返回已存在错误，绝不覆盖或误删既有世界。常规纯 ASCII
/// 名称保持干净可读且不追加冗余哈希。
pub fn sanitize_world_name(raw: &str) -> Result<String, String> {
    if raw.contains('/') || raw.contains('\\') || raw.contains('\0') || raw.contains(':') {
        return Err("World name cannot contain path separators".to_owned());
    }
    if raw.contains("..") {
        return Err("World name cannot contain '..'".to_owned());
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "." {
        return Err("World name cannot be empty".to_owned());
    }

    let mut slug = String::with_capacity(trimmed.len().min(MAX_WORLD_NAME_LEN));
    let mut pending_space = false;
    let mut has_non_ascii = false;
    let mut has_non_ascii_alnum = false;

    for ch in trimmed.chars() {
        if !ch.is_ascii() {
            has_non_ascii = true;
            if ch.is_alphanumeric() {
                has_non_ascii_alnum = true;
            }
            if ch.is_whitespace() {
                pending_space = true;
            }
            continue;
        }
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            if slug.len() < MAX_WORLD_NAME_LEN {
                if pending_space && !slug.is_empty() && !slug.ends_with('-') {
                    slug.push('-');
                }
                pending_space = false;
                slug.push(ch);
            }
        } else if ch.is_ascii_whitespace() {
            pending_space = true;
        }
    }

    if slug.is_empty() && !has_non_ascii_alnum {
        return Err("World name must contain letters or digits".to_owned());
    }

    let out = if has_non_ascii {
        let prefix_len = slug.len().min(MAX_SLUG_LEN_WITH_HASH);
        let prefix = slug[..prefix_len].trim_matches(['-', '_']);
        let base = if prefix.is_empty() {
            NON_ASCII_FALLBACK_PREFIX
        } else {
            prefix
        };
        let hash = short_world_name_hash(trimmed);
        format!("{base}-{hash:08x}")
    } else {
        slug
    };

    if is_windows_reserved_name(&out) {
        return Err(format!("'{out}' is a reserved system name"));
    }
    if is_reserved_utility_dir(&out) {
        return Err(format!("World name '{out}' is reserved"));
    }
    if is_staging_entry(&out) {
        return Err("World name cannot use reserved staging prefix".to_owned());
    }
    Ok(out)
}

/// 生成 `saves_root` 下自动避重的默认世界名称（如 `world-1`、`world-2`）。
#[must_use]
pub fn next_default_world_name(saves_root: &Path) -> String {
    let mut existing = HashSet::new();
    if let Ok(entries) = fs::read_dir(saves_root) {
        for entry in entries.flatten() {
            if let Some(name) = entry.file_name().to_str() {
                existing.insert(name.to_ascii_lowercase());
            }
        }
    }

    for idx in 1_u64.. {
        let candidate = format!("world-{idx}");
        if !existing.contains(&candidate) && !saves_root.join(&candidate).exists() {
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

/// 安全创建世界目录：先对 `saves_root` 下单一持久锁文件 `.creating.lock` 获取 OS 内核阻塞排他锁，
/// 再在同卷暂存目录（`.creating-...`）内初始化并刷盘关闭 `world.redb` 与 `world.meta`，最后以不覆盖目标
/// 的方式原子重命名发布到最终目录；任一步失败均清理暂存目录并将清理错误一并上报。
pub fn create_world_dir(
    saves_root: &Path,
    name: &str,
    seed: u64,
    content: &ContentRegistry,
) -> Result<PathBuf, String> {
    create_world_dir_with_initializer(saves_root, name, seed, content, |staging, meta| {
        WorldStorage::create_new(staging, meta).and_then(|storage| storage.flush_and_shutdown())
    })
}

fn create_world_dir_with_initializer<F>(
    saves_root: &Path,
    name: &str,
    seed: u64,
    content: &ContentRegistry,
    init_staging: F,
) -> Result<PathBuf, String>
where
    F: FnOnce(&Path, WorldMeta) -> io::Result<()>,
{
    let dir_name = sanitize_world_name(name)?;
    fs::create_dir_all(saves_root).map_err(|e| {
        format!(
            "Failed to create saves root '{}': {e}",
            saves_root.display()
        )
    })?;

    let target = saves_root.join(&dir_name);
    ensure_target_absent(saves_root, &dir_name, &target)?;

    // 对永不 unlink 的单一 `.creating.lock` 获取阻塞 OS 内核排他锁（退出或崩溃时自动释放）：
    // 消除 POSIX flock+unlink inode 分裂竞态；不同世界并发创建按序串行且均成功，
    // 同名及大小写折叠（如 `Foo` 与 `foo`）并发创建串行后次者确定性命中已存在错误。
    let _creation_lock = CreationLockGuard::acquire(saves_root, &dir_name)?;
    ensure_target_absent(saves_root, &dir_name, &target)?;

    let staging = create_staging_dir(saves_root, &dir_name)
        .map_err(|e| format!("Failed to create staging directory for '{dir_name}': {e}"))?;

    let mut meta = WorldMeta::with_seed(seed);
    meta.natural_palette = content.natural_palette().to_vec();
    meta.block_palette = content.block_palette().to_vec();
    if let Err(err) = init_staging(&staging, meta) {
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
    fn acquire(saves_root: &Path, dir_name: &str) -> Result<Self, String> {
        let path = saves_root.join(CREATION_LOCK_FILE);
        let file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .map_err(|err| format!("Failed to open creation lock for '{dir_name}': {err}"))?;
        file.lock()
            .map_err(|err| format!("Failed to acquire creation lock for '{dir_name}': {err}"))?;
        Ok(Self { file })
    }
}

impl Drop for CreationLockGuard {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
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
    if is_reserved_utility_dir(dir_name) {
        return Err(format!(
            "Refusing to delete reserved utility directory '{dir_name}'"
        ));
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
    if canonical_target
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(is_reserved_utility_dir)
    {
        return Err(format!(
            "Refusing to delete reserved utility directory '{dir_name}'"
        ));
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

fn is_reserved_utility_dir(dir_name: &str) -> bool {
    dir_name.eq_ignore_ascii_case("diagnostics")
}

fn is_windows_reserved_name(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or(name).trim_end_matches(' ');
    WINDOWS_RESERVED_NAMES
        .iter()
        .any(|reserved| stem.eq_ignore_ascii_case(reserved))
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
    MissingLegacyLog,
    Missing,
    EmptyOrInvalid,
    AccessError(io::Error),
}

fn check_redb_presence(dir: &Path) -> RedbPresence {
    let redb_path = dir.join(REDB_FILE);
    let legacy_log_path = dir.join(LEGACY_LOG_FILE);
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
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            if fs::symlink_metadata(&legacy_log_path).is_ok_and(|m| m.is_file()) {
                RedbPresence::MissingLegacyLog
            } else {
                RedbPresence::Missing
            }
        }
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
        RedbPresence::MissingLegacyLog => (
            base_mtime.max(fallback_dir_mtime(dir)),
            WorldHealth::Faulted {
                reason: if meta_present {
                    "Unsupported legacy chunks.log format".to_owned()
                } else {
                    "Missing world.meta (unsupported legacy chunks.log format)".to_owned()
                },
            },
        ),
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
                ));
            }
            match WorldStorage::read_meta(dir) {
                Ok(meta) => match check_redb_presence(dir) {
                    RedbPresence::PresentNonEmpty(_) => Some((
                        mtime,
                        WorldHealth::Healthy {
                            seed: meta.seed,
                            format_version: meta.format_version,
                        },
                    )),
                    RedbPresence::MissingLegacyLog => Some((
                        mtime.max(fallback_dir_mtime(dir)),
                        WorldHealth::Faulted {
                            reason: "Unsupported legacy chunks.log format".to_owned(),
                        },
                    )),
                    RedbPresence::Missing => Some((
                        mtime.max(fallback_dir_mtime(dir)),
                        WorldHealth::Faulted {
                            reason: "Missing world.redb".to_owned(),
                        },
                    )),
                    RedbPresence::EmptyOrInvalid => Some((
                        mtime,
                        WorldHealth::Faulted {
                            reason: "Empty or invalid world.redb".to_owned(),
                        },
                    )),
                    RedbPresence::AccessError(err) => Some((
                        mtime,
                        WorldHealth::Faulted {
                            reason: format_meta_error("Cannot access world.redb", &err),
                        },
                    )),
                },
                Err(err) => Some(classify_missing_or_corrupt_meta(
                    dir,
                    mtime,
                    format_meta_error("Invalid or unreadable world.meta", &err),
                    true,
                )),
            }
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            if has_world_artifacts(dir) {
                Some(classify_missing_or_corrupt_meta(
                    dir,
                    fallback_dir_mtime(dir),
                    "Missing world.meta".to_owned(),
                    false,
                ))
            } else {
                None
            }
        }
        Err(err) => Some((
            fallback_dir_mtime(dir),
            WorldHealth::Faulted {
                reason: format_meta_error("Cannot access world.meta", &err),
            },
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
    use std::time::Duration;

    use super::*;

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

    #[test]
    fn sanitize_and_seed_parsing_reject_traversal_and_reserved_names() {
        assert_eq!(sanitize_world_name("  My World 1! ").unwrap(), "My-World-1");
        assert_eq!(sanitize_world_name("alpha_2-beta").unwrap(), "alpha_2-beta");
        for bad in [
            "",
            "   ",
            ".",
            "..",
            "../escape",
            r"..\escape",
            "a/b",
            r"a\b",
            "CON",
            "nul",
            "com1",
            "LPT9",
            "!!!",
        ] {
            assert!(sanitize_world_name(bad).is_err(), "must reject '{bad}'");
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
    fn list_create_and_delete_sort_by_mtime_and_prevent_overwrite_or_traversal() {
        let root = TempSavesDir::new("crud");
        let missing = root.0.join("does_not_exist");
        assert!(list_worlds(&missing).is_empty());

        let reg = ContentRegistry::builtin_core();
        assert_eq!(next_default_world_name(&root.0), "world-1");

        let dir1 = create_world_dir(&root.0, "world-1", 101, reg).unwrap();
        assert_eq!(next_default_world_name(&root.0), "world-2");
        let dir2 = create_world_dir(&root.0, "world-2", 202, reg).unwrap();

        // 防重名覆盖（含大小写碰撞）。
        assert!(create_world_dir(&root.0, "world-1", 999, reg).is_err());
        assert!(create_world_dir(&root.0, "WORLD-1", 999, reg).is_err());

        // 显式区分修改时间：让 world-1 更新于 world-2。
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

        // 顶层全局文件（如 settings.toml）与非世界子目录必须被 list_worlds 无报错静默忽略。
        fs::write(root.0.join("settings.toml"), "vsync = true\n").unwrap();
        fs::write(root.0.join("settings.toml.tmp"), "tmp").unwrap();

        let listed = list_worlds(&root.0);
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].dir_name, "world-1");
        assert_eq!(listed[0].seed(), Some(101));
        assert!(listed[0].is_healthy());
        assert_eq!(listed[0].fault_reason(), None);
        assert_eq!(listed[0].modified_secs, 1_700_000_500);
        assert_eq!(listed[1].dir_name, "world-2");
        assert_eq!(listed[1].seed(), Some(202));
        assert!(listed[1].is_healthy());
        assert_eq!(listed[1].modified_secs, 1_700_000_000);

        // 外部目录与非世界子目录绝不允许删除。
        let outside = TempSavesDir::new("outside");
        fs::write(outside.0.join("world.meta"), b"keep").unwrap();
        let non_world = root.0.join("not_a_world");
        fs::create_dir_all(&non_world).unwrap();

        assert!(delete_world_dir(&root.0, "../outside").is_err());
        assert!(delete_world_dir(&root.0, "a/b").is_err());
        assert!(delete_world_dir(&root.0, "not_a_world").is_err());
        assert!(outside.0.exists());
        assert!(non_world.exists());

        delete_world_dir(&root.0, "world-1").unwrap();
        assert!(!dir1.exists());
        assert_eq!(list_worlds(&root.0).len(), 1);
    }

    #[test]
    fn list_worlds_exposes_faulted_and_legacy_worlds_ignores_utility_dirs_and_never_opens_redb() {
        let root = TempSavesDir::new("faults");
        assert!(list_worlds(&root.0).is_empty());

        let file_as_root = root.0.join("not_a_dir");
        fs::write(&file_as_root, b"x").unwrap();
        assert!(list_worlds(&file_as_root).is_empty());
        fs::remove_file(&file_as_root).unwrap();

        let reg = ContentRegistry::builtin_core();

        // 1. 健康世界：create_world_dir 已初始化非空 world.redb，在 Windows 下独占锁住证明 list_worlds 绝不打开/扫描 world.redb。
        let healthy_dir = create_world_dir(&root.0, "healthy-locked", 777, reg).unwrap();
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

        // 2. 元数据损坏的世界目录。
        let corrupt_meta_dir = root.0.join("corrupt-meta");
        fs::create_dir_all(&corrupt_meta_dir).unwrap();
        fs::write(corrupt_meta_dir.join("world.meta"), b"BAD_MAGIC_BYTES").unwrap();

        // 3. 缺失 world.meta 但残留 chunks.log 的世界目录。
        let missing_meta_log_dir = root.0.join("missing-meta-log");
        fs::create_dir_all(&missing_meta_log_dir).unwrap();
        fs::write(missing_meta_log_dir.join("chunks.log"), b"VDRC").unwrap();

        // 4. 缺失 world.meta 但残留非空 world.redb -> 选档期绝不打开 world.redb，纯文件系统判为 Recoverable。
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

        // 4b. 合法 world.meta + 旧版 chunks.log 但无 world.redb -> 必须标记为不支持旧版格式。
        let legacy_log_dir = create_world_dir(&root.0, "legacy-chunks-log", 888, reg).unwrap();
        fs::remove_file(legacy_log_dir.join("world.redb")).unwrap();
        fs::write(legacy_log_dir.join("chunks.log"), b"VDRC_LEGACY").unwrap();

        // 5. 必须被忽略的工具目录、误命名子目录与全局文件（绝不可误报为坏档或允许删除）。
        let diag_dir = root.0.join("diagnostics");
        fs::create_dir_all(&diag_dir).unwrap();
        fs::write(diag_dir.join("diag-123.toml"), "fps = 120\n").unwrap();
        fs::write(diag_dir.join("trace-123.csv"), "frame,frame_ms\n").unwrap();
        // 即使 diagnostics/ 内误放了 world.meta 或 chunks.log，也必须无条件忽略且禁止删除。
        fs::write(diag_dir.join("world.meta"), b"BAD").unwrap();
        fs::write(diag_dir.join("chunks.log"), b"VDRC").unwrap();

        let unrelated_db_dir = root.0.join("unrelated-db");
        fs::create_dir_all(&unrelated_db_dir).unwrap();
        fs::write(unrelated_db_dir.join("world.db"), b"sqlite").unwrap();

        let subdir_named_log = root.0.join("subdir-named-log");
        fs::create_dir_all(subdir_named_log.join("chunks.log")).unwrap();

        fs::create_dir_all(root.0.join("empty-utility-dir")).unwrap();
        fs::write(root.0.join("settings.toml"), "vsync = true\n").unwrap();

        // 固定相同 mtime 测试按 dir_name 升序的确定性决胜。
        let same_time = UNIX_EPOCH + Duration::from_secs(1_750_000_000);
        for dir in [
            &healthy_dir,
            &corrupt_meta_dir,
            &missing_meta_log_dir,
            &missing_meta_redb_dir,
            &meta_is_dir,
            &legacy_log_dir,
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
            let legacy = dir.join("chunks.log");
            if legacy.is_file() {
                fs::OpenOptions::new()
                    .write(true)
                    .open(&legacy)
                    .unwrap()
                    .set_modified(same_time)
                    .unwrap();
            }
        }

        let listed = list_worlds(&root.0);
        let names: Vec<&str> = listed.iter().map(|w| w.dir_name.as_str()).collect();
        assert_eq!(names.len(), 6, "listed={names:?}");
        assert!(names.contains(&"healthy-locked"));
        assert!(names.contains(&"corrupt-meta"));
        assert!(names.contains(&"missing-meta-log"));
        assert!(names.contains(&"missing-meta-redb"));
        assert!(names.contains(&"meta-is-dir"));
        assert!(names.contains(&"legacy-chunks-log"));
        assert!(!names.contains(&"diagnostics"));
        assert!(!names.contains(&"unrelated-db"));
        assert!(!names.contains(&"subdir-named-log"));
        assert!(!names.contains(&"empty-utility-dir"));

        let healthy = listed
            .iter()
            .find(|w| w.dir_name == "healthy-locked")
            .unwrap();
        assert!(healthy.is_healthy());
        assert_eq!(healthy.seed(), Some(777));
        assert_eq!(healthy.modified_secs, 1_750_000_000);

        let recoverable_redb = listed
            .iter()
            .find(|w| w.dir_name == "missing-meta-redb")
            .unwrap();
        assert!(recoverable_redb.is_recoverable());
        assert!(!recoverable_redb.is_healthy());
        assert!(!recoverable_redb.is_faulted());
        assert_eq!(recoverable_redb.seed(), None);
        assert_eq!(recoverable_redb.fault_reason(), None);
        assert_eq!(
            recoverable_redb.recovery_reason(),
            Some("Missing world.meta")
        );

        for fault_name in [
            "corrupt-meta",
            "missing-meta-log",
            "meta-is-dir",
            "legacy-chunks-log",
        ] {
            let entry = listed.iter().find(|w| w.dir_name == fault_name).unwrap();
            assert!(entry.is_faulted(), "{fault_name} must be Faulted");
            assert_eq!(entry.seed(), None);
            let reason = entry.fault_reason().expect("fault reason present");
            assert!(!reason.is_empty() && reason.is_ascii(), "reason={reason}");
            if fault_name == "legacy-chunks-log" {
                assert!(reason.contains("Unsupported legacy"), "reason={reason}");
            }
        }

        // 坏档及旧版不兼容目录允许删除，但保留工具目录及非世界目录仍禁止删除。
        #[cfg(windows)]
        drop(_exclusive_recoverable_lock);
        delete_world_dir(&root.0, "corrupt-meta").unwrap();
        delete_world_dir(&root.0, "missing-meta-log").unwrap();
        delete_world_dir(&root.0, "missing-meta-redb").unwrap();
        delete_world_dir(&root.0, "meta-is-dir").unwrap();
        delete_world_dir(&root.0, "legacy-chunks-log").unwrap();
        assert!(delete_world_dir(&root.0, "diagnostics").is_err());
        assert!(delete_world_dir(&root.0, "Diagnostics").is_err());
        assert!(delete_world_dir(&root.0, "unrelated-db").is_err());
        assert!(delete_world_dir(&root.0, "subdir-named-log").is_err());
        assert!(delete_world_dir(&root.0, "empty-utility-dir").is_err());
        assert!(diag_dir.exists());
        assert!(unrelated_db_dir.exists());
        assert!(subdir_named_log.exists());

        #[cfg(windows)]
        drop(_exclusive_lock);
        let remaining = list_worlds(&root.0);
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].dir_name, "healthy-locked");
    }

    #[test]
    fn reserved_utility_names_cannot_be_created_or_deleted_via_aliases() {
        let root = TempSavesDir::new("reserved_diag");
        let reg = ContentRegistry::builtin_core();

        for name in ["diagnostics", "Diagnostics", "diagnostics!"] {
            assert!(sanitize_world_name(name).is_err(), "must reject '{name}'");
            assert!(
                create_world_dir(&root.0, name, 42, reg).is_err(),
                "create_world_dir must reject '{name}'"
            );
        }
        assert!(fs::read_dir(&root.0).unwrap().next().is_none());

        let diag_dir = root.0.join("diagnostics");
        fs::create_dir_all(&diag_dir).unwrap();
        fs::write(diag_dir.join("world.meta"), b"KEEP").unwrap();

        for alias in ["diagnostics", "Diagnostics", "diagnostics.", "diagnostics "] {
            assert!(
                delete_world_dir(&root.0, alias).is_err(),
                "delete_world_dir must refuse '{alias}'"
            );
        }
        assert!(diag_dir.exists());
        assert!(diag_dir.join("world.meta").is_file());
    }

    #[test]
    fn create_world_dir_initializes_meta_and_redb_healthy_and_openable() {
        let root = TempSavesDir::new("create_complete");
        let reg = ContentRegistry::builtin_core();

        let world_dir = create_world_dir(&root.0, "fresh-world", 0xABCD_1234, reg).unwrap();
        assert!(world_dir.join(WORLD_META_FILE).is_file());
        assert!(world_dir.join(REDB_FILE).is_file());
        assert!(!world_dir.join("player.toml").exists());
        assert!(fs::metadata(world_dir.join(REDB_FILE)).unwrap().len() > 0);

        let (_, health) = inspect_world_dir(&world_dir).expect("fresh world must be inspected");
        assert_eq!(
            health,
            WorldHealth::Healthy {
                seed: 0xABCD_1234,
                format_version: 1,
            }
        );

        let listed = list_worlds(&root.0);
        assert_eq!(listed.len(), 1);
        assert!(listed[0].is_healthy());
        assert_eq!(listed[0].seed(), Some(0xABCD_1234));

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
        assert_eq!(storage.meta().natural_palette, reg.natural_palette());
        assert_eq!(storage.meta().block_palette, reg.block_palette());
        assert_eq!(
            storage.load_player_profile(reg).expect("initial player"),
            crate::PlayerProfile::default()
        );
        storage.flush_and_shutdown().unwrap();
    }

    #[test]
    fn missing_redb_with_intact_meta_and_legacy_artifact_is_faulted_and_never_auto_recreated() {
        let root = TempSavesDir::new("missing_redb");
        let reg = ContentRegistry::builtin_core();

        let world_dir = create_world_dir(&root.0, "lost-redb-world", 4242, reg).unwrap();
        fs::write(world_dir.join("player.toml"), b"play_mode = \"survival\"\n")
            .expect("write legacy player.toml artifact");
        let meta_before = fs::read(world_dir.join(WORLD_META_FILE)).unwrap();
        let player_before = fs::read(world_dir.join("player.toml")).unwrap();

        // 删除 world.redb，仅保留完好的 world.meta + player.toml（无 chunks.log）。
        fs::remove_file(world_dir.join(REDB_FILE)).unwrap();
        assert!(!world_dir.join(REDB_FILE).exists());

        // 1. inspect_world_dir 与 list_worlds 必须直接标记为 Faulted。
        let (_, health) = inspect_world_dir(&world_dir).expect("must classify world dir");
        match health {
            WorldHealth::Faulted { reason } => {
                assert!(
                    reason.contains("Missing world.redb"),
                    "unexpected fault reason: {reason}"
                );
            }
            WorldHealth::Healthy { .. } | WorldHealth::Recoverable { .. } => {
                panic!(
                    "world missing world.redb must never be classified as Healthy or Recoverable"
                );
            }
        }
        let listed = list_worlds(&root.0);
        assert_eq!(listed.len(), 1);
        assert!(!listed[0].is_healthy());
        assert_eq!(listed[0].seed(), None);
        assert_eq!(listed[0].fault_reason(), Some("Missing world.redb"));

        // 2. 尝试打开必须报错，且绝不在磁盘创建新的 world.redb，原文件完好。
        let err = WorldStorage::open_existing(&world_dir)
            .err()
            .expect("open_existing must reject world missing world.redb");
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
        assert!(
            err.to_string().contains("world.redb"),
            "error must clearly mention world.redb: {err}"
        );
        assert!(
            !world_dir.join(REDB_FILE).exists(),
            "failed open must never create a new world.redb on disk"
        );
        assert_eq!(
            fs::read(world_dir.join(WORLD_META_FILE)).unwrap(),
            meta_before
        );
        assert_eq!(
            fs::read(world_dir.join("player.toml")).unwrap(),
            player_before
        );

        // 3. 仅有 world.meta（连 player.toml 也没有）同样必须判为 Faulted。
        let meta_only = create_world_dir(&root.0, "meta-only-world", 9001, reg).unwrap();
        fs::remove_file(meta_only.join(REDB_FILE)).unwrap();
        let (_, meta_only_health) = inspect_world_dir(&meta_only).unwrap();
        assert_eq!(
            meta_only_health,
            WorldHealth::Faulted {
                reason: "Missing world.redb".to_owned(),
            }
        );
    }

    #[test]
    fn create_world_dir_stages_in_hidden_dir_and_cleans_up_on_failure() {
        let root = TempSavesDir::new("staging_hidden");
        let reg = ContentRegistry::builtin_core();

        // 1. 初始化期间目标目录不可见，隐藏暂存目录在 list_worlds 中不可见；初始化失败后零残留。
        let target_path = root.0.join("staged-fail");
        let err = create_world_dir_with_initializer(
            &root.0,
            "staged-fail",
            1234,
            reg,
            |staging, meta| {
                assert_eq!(staging.parent(), Some(root.0.as_path()));
                let staging_name = staging.file_name().and_then(|n| n.to_str()).unwrap();
                assert!(
                    staging_name.starts_with(STAGING_DIR_PREFIX),
                    "staging_name={staging_name}"
                );
                assert!(
                    !target_path.exists(),
                    "final target dir must not exist before publish"
                );
                // 即使暂存目录内已有半成品文件，list_worlds 也必须完全忽略它。
                fs::write(staging.join(WORLD_META_FILE), b"PARTIAL_META")?;
                assert!(list_worlds(&root.0).is_empty());
                let _ = meta;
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
        assert_eq!(
            after_fail_entries,
            vec![CREATION_LOCK_FILE.to_owned()],
            "failed staging dir must be removed cleanly while leaving only stable .creating.lock"
        );
        // 失败后重试同名创建必须立即可用并正常发布。
        let retried = create_world_dir(&root.0, "staged-fail", 1234, reg)
            .expect("retry after staging failure must succeed");
        assert_eq!(retried, target_path);
        delete_world_dir(&root.0, "staged-fail").unwrap();

        // 2. 模拟进程崩溃遗留的 .creating-* 目录与持久 .creating.lock：list_worlds 忽略，delete_world_dir 拒绝；
        //    而非暂存前缀的点开头用户目录（如 `.alpha`）仍必须正常可见且允许删除。
        let crash_leftover = root.0.join(".creating-crashed-999-1");
        fs::create_dir_all(&crash_leftover).unwrap();
        fs::write(crash_leftover.join(WORLD_META_FILE), b"PARTIAL").unwrap();
        let lock_file = root.0.join(CREATION_LOCK_FILE);
        assert!(lock_file.is_file());

        let dot_world_dir = root.0.join(".alpha");
        {
            let mut dot_meta = WorldMeta::with_seed(5555);
            dot_meta.natural_palette = reg.natural_palette().to_vec();
            dot_meta.block_palette = reg.block_palette().to_vec();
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
        assert!(!listed_names.contains(&".creating-crashed-999-1"));
        assert!(!listed_names.contains(&CREATION_LOCK_FILE));
        assert!(
            listed
                .iter()
                .find(|w| w.dir_name == ".alpha")
                .unwrap()
                .is_healthy()
        );
        assert!(
            !listed
                .iter()
                .find(|w| w.dir_name == ".beta")
                .unwrap()
                .is_healthy()
        );

        assert!(delete_world_dir(&root.0, ".creating-crashed-999-1").is_err());
        assert!(delete_world_dir(&root.0, ".CREATING-crashed-999-1").is_err());
        assert!(delete_world_dir(&root.0, CREATION_LOCK_FILE).is_err());
        assert!(delete_world_dir(&root.0, ".CREATING.LOCK").is_err());
        assert!(crash_leftover.exists());
        assert!(lock_file.exists());

        delete_world_dir(&root.0, ".alpha").unwrap();
        delete_world_dir(&root.0, ".beta").unwrap();
        assert!(!dot_world_dir.exists());
        assert!(!dot_faulted_dir.exists());
        assert!(list_worlds(&root.0).is_empty());

        // 3. 暂存目录清理自身失败时，必须把清理错误串联进返回错误而非静默吞错。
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
            assert!(msg.contains("primary error"), "msg={msg}");
            assert!(
                msg.contains("failed to clean up staging directory"),
                "msg={msg}"
            );
            drop(_lock);
            fs::remove_dir_all(&locked_staging).unwrap();
        }
    }

    #[test]
    fn create_world_dir_publish_is_non_overwriting_and_concurrent_safe() {
        use std::sync::{Arc, Barrier};
        use std::thread;

        let root = TempSavesDir::new("staging_publish");
        let reg = ContentRegistry::builtin_core();

        // 1. 已存在的空目录与普通文件均禁止覆盖，且不得残留 .creating-* 目录。
        let existing_empty = root.0.join("existing-empty");
        fs::create_dir(&existing_empty).unwrap();
        let err_empty = create_world_dir(&root.0, "existing-empty", 1, reg).unwrap_err();
        assert!(err_empty.contains("already exists"), "err={err_empty}");
        assert!(fs::read_dir(&existing_empty).unwrap().next().is_none());

        let existing_file = root.0.join("existing-file");
        fs::write(&existing_file, b"KEEP_FILE").unwrap();
        let err_file = create_world_dir(&root.0, "existing-file", 2, reg).unwrap_err();
        assert!(err_file.contains("already exists"), "err={err_file}");
        assert_eq!(fs::read(&existing_file).unwrap(), b"KEEP_FILE");

        // 2. 模拟发布窗口竞争：目标目录在暂存初始化完成后、重命名发布前突然出现 -> 不覆盖并清理暂存目录。
        let race_target = root.0.join("raced-target");
        let race_err =
            create_world_dir_with_initializer(&root.0, "raced-target", 3, reg, |staging, meta| {
                WorldStorage::create_new(staging, meta)
                    .and_then(|storage| storage.flush_and_shutdown())?;
                fs::create_dir(&race_target)?;
                fs::write(race_target.join("sentinel.txt"), b"WINNER")?;
                Ok(())
            })
            .expect_err("publish must refuse to overwrite newly-appeared target");
        assert!(race_err.contains("already exists"), "race_err={race_err}");
        assert_eq!(
            fs::read(race_target.join("sentinel.txt")).unwrap(),
            b"WINNER"
        );
        assert!(
            !race_target.join(REDB_FILE).exists(),
            "raced publish must not overwrite destination directory"
        );

        // 3. 6 线程并发创建同名世界：严格仅 1 路发布成功，其余报 already exists，且无暂存目录残留。
        let race_root = TempSavesDir::new("staging_concurrent");
        let workers = 6_usize;
        let barrier = Arc::new(Barrier::new(workers));
        let handles: Vec<_> = (0..workers)
            .map(|i| {
                let saves_root = race_root.0.clone();
                let b = Arc::clone(&barrier);
                let seed = 50_000_u64 + i as u64;
                thread::spawn(move || {
                    b.wait();
                    create_world_dir(
                        &saves_root,
                        "same-world",
                        seed,
                        ContentRegistry::builtin_core(),
                    )
                    .map(|path| (path, seed))
                })
            })
            .collect();

        let mut winners = Vec::new();
        let mut errors = Vec::new();
        for h in handles {
            match h.join().expect("thread must not panic") {
                Ok(w) => winners.push(w),
                Err(e) => errors.push(e),
            }
        }
        assert_eq!(
            winners.len(),
            1,
            "exactly one concurrent creator must publish"
        );
        assert_eq!(errors.len(), workers - 1);
        for err in &errors {
            assert!(err.contains("already exists"), "err={err}");
        }

        // 校验根目录内仅剩最终世界目录与持久 .creating.lock，零 .creating-* 暂存目录残留。
        let mut entries: Vec<String> = fs::read_dir(&race_root.0)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        entries.sort();
        assert_eq!(
            entries,
            vec![CREATION_LOCK_FILE.to_owned(), "same-world".to_owned()]
        );

        let (winner_path, winner_seed) = &winners[0];
        let listed = list_worlds(&race_root.0);
        assert_eq!(listed.len(), 1);
        assert!(listed[0].is_healthy());
        assert_eq!(listed[0].seed(), Some(*winner_seed));

        let storage = WorldStorage::open_existing(winner_path).expect("open published world");
        assert_eq!(storage.meta().seed, *winner_seed);
        storage.flush_and_shutdown().unwrap();

        // 4. 确定性验证 `.creating.lock` 阻塞串行化：当 "Foo" 正持有锁并初始化时，
        //    独立句柄试锁必须报 WouldBlock，另一线程并发创建 "foo" 阻塞等待直至 "Foo" 发布完成，
        //    随后确定性观测到 "Foo" 已存在并报 already exists。
        let inflight_root = TempSavesDir::new("staging_case_folded_inflight");
        let mut contender: Option<thread::JoinHandle<Result<PathBuf, String>>> = None;
        let published = create_world_dir_with_initializer(
            &inflight_root.0,
            "Foo",
            7777,
            reg,
            |staging, meta| {
                let lock_file = inflight_root.0.join(CREATION_LOCK_FILE);
                assert!(
                    lock_file.is_file(),
                    "stable creation lock must exist during staging init"
                );
                let probe = fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(&lock_file)?;
                assert!(
                    matches!(probe.try_lock(), Err(fs::TryLockError::WouldBlock)),
                    ".creating.lock must be OS-locked while staging init is active"
                );
                assert!(
                    list_worlds(&inflight_root.0).is_empty(),
                    "list_worlds must ignore staging dir and .creating.lock"
                );
                let contender_root = inflight_root.0.clone();
                contender = Some(thread::spawn(move || {
                    create_world_dir(
                        &contender_root,
                        "foo",
                        8888,
                        ContentRegistry::builtin_core(),
                    )
                }));
                WorldStorage::create_new(staging, meta)
                    .and_then(|storage| storage.flush_and_shutdown())
            },
        )
        .expect("holder of creation lock must publish cleanly");
        assert_eq!(published, inflight_root.0.join("Foo"));
        let conflict = contender
            .expect("contender spawned")
            .join()
            .expect("contender must not panic")
            .expect_err("serialized case-folded contender must fail after Foo publishes");
        assert!(conflict.contains("already exists"), "conflict={conflict}");

        // 4b. 不同世界并发创建在 `.creating.lock` 上平稳串行，全部成功且均可打开。
        let distinct_root = TempSavesDir::new("staging_distinct_concurrent");
        let distinct_names = ["WorldA", "WorldB", "WorldC"];
        let distinct_barrier = Arc::new(Barrier::new(distinct_names.len()));
        let distinct_handles: Vec<_> = distinct_names
            .into_iter()
            .enumerate()
            .map(|(i, world_name)| {
                let saves_root = distinct_root.0.clone();
                let b = Arc::clone(&distinct_barrier);
                let seed = 70_000_u64 + i as u64;
                thread::spawn(move || {
                    b.wait();
                    create_world_dir(
                        &saves_root,
                        world_name,
                        seed,
                        ContentRegistry::builtin_core(),
                    )
                    .map(|path| (path, seed))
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

        // 5. 6 线程并发创建大小写折叠冲突世界（CaseWorld / caseworld / CASEWORLD 等）：
        //    跨平台严格仅 1 路发布成功，其余全报 already exists，且无 .creating-* 暂存目录残留。
        let case_root = TempSavesDir::new("staging_case_folded_concurrent");
        let variants = [
            "CaseWorld",
            "caseworld",
            "CASEWORLD",
            "cAsEwOrLd",
            "CaseWorld",
            "caseworld",
        ];
        let case_barrier = Arc::new(Barrier::new(variants.len()));
        let case_handles: Vec<_> = variants
            .into_iter()
            .enumerate()
            .map(|(i, variant)| {
                let saves_root = case_root.0.clone();
                let b = Arc::clone(&case_barrier);
                let seed = 60_000_u64 + i as u64;
                thread::spawn(move || {
                    b.wait();
                    create_world_dir(&saves_root, variant, seed, ContentRegistry::builtin_core())
                        .map(|path| (path, seed))
                })
            })
            .collect();

        let mut case_winners = Vec::new();
        let mut case_errors = Vec::new();
        for h in case_handles {
            match h.join().expect("thread must not panic") {
                Ok(w) => case_winners.push(w),
                Err(e) => case_errors.push(e),
            }
        }
        assert_eq!(
            case_winners.len(),
            1,
            "exactly one case-folded concurrent creator must publish"
        );
        assert_eq!(case_errors.len(), 5);
        for err in &case_errors {
            assert!(err.contains("already exists"), "err={err}");
        }

        let case_non_lock_entries: Vec<String> = fs::read_dir(&case_root.0)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|name| name != CREATION_LOCK_FILE)
            .collect();
        assert_eq!(
            case_non_lock_entries.len(),
            1,
            "zero staging dirs may remain: {case_non_lock_entries:?}"
        );
        assert!(case_non_lock_entries[0].eq_ignore_ascii_case("caseworld"));

        let (case_winner_path, case_winner_seed) = &case_winners[0];
        let case_storage =
            WorldStorage::open_existing(case_winner_path).expect("open case-folded winner");
        assert_eq!(case_storage.meta().seed, *case_winner_seed);
        case_storage.flush_and_shutdown().unwrap();

        // 6. 模拟崩溃/异常退出遗留的 `.creating.lock`：
        //    OS 文件锁在进程退出时自动释放，已存在的未加锁 `.creating.lock` 绝不阻塞后续创建世界，
        //    且始终被 list_worlds 忽略、被 delete_world_dir 拒绝。
        let stale_lock_root = TempSavesDir::new("stale_lock_recovery");
        let stale_lock = stale_lock_root.0.join(CREATION_LOCK_FILE);
        fs::write(&stale_lock, b"").unwrap();
        assert!(stale_lock.is_file());
        let alpha_dir = create_world_dir(&stale_lock_root.0, "Alpha", 4242, reg)
            .expect("pre-existing unlocked .creating.lock must never block creating Alpha");
        assert_eq!(alpha_dir, stale_lock_root.0.join("Alpha"));
        assert!(stale_lock.is_file(), ".creating.lock stays never-unlinked");
        assert_eq!(list_worlds(&stale_lock_root.0).len(), 1);
        assert!(delete_world_dir(&stale_lock_root.0, CREATION_LOCK_FILE).is_err());
        let alpha_storage = WorldStorage::open_existing(&alpha_dir).expect("open Alpha");
        assert_eq!(alpha_storage.meta().seed, 4242);
        alpha_storage.flush_and_shutdown().unwrap();

        // 7. 目录枚举 I/O 错误不得被吞成“无冲突”，必须向调用方传播。
        let not_a_dir = stale_lock_root.0.join("plain_file");
        fs::write(&not_a_dir, b"x").unwrap();
        assert!(
            has_case_insensitive_entry(&not_a_dir, "Alpha").is_err(),
            "read_dir error must propagate rather than returning Ok(false)"
        );
        let inspect_err = ensure_target_absent(&not_a_dir, "Alpha", &not_a_dir.join("Alpha"))
            .expect_err("ensure_target_absent must fail when saves_root cannot be enumerated");
        assert!(
            inspect_err.contains("Failed to inspect saves directory"),
            "inspect_err={inspect_err}"
        );
    }

    #[test]
    fn non_ascii_world_names_append_deterministic_hash_and_stay_isolated() {
        // 1. 纯中文名称映射到确定性且互不碰撞的安全 ASCII 目录名（`world-<8hex>`）。
        let cn_a = sanitize_world_name("世界甲").unwrap();
        let cn_b = sanitize_world_name("世界乙").unwrap();
        assert_eq!(cn_a, sanitize_world_name("  世界甲  ").unwrap());
        assert_ne!(cn_a, cn_b);
        assert!(cn_a.starts_with("world-"), "cn_a={cn_a}");
        assert!(cn_b.starts_with("world-"), "cn_b={cn_b}");
        assert_eq!(cn_a.len(), "world-".len() + HASH_SUFFIX_LEN);
        assert_eq!(cn_b.len(), "world-".len() + HASH_SUFFIX_LEN);
        assert!(cn_a.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'));
        assert!(cn_b.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'));
        assert_eq!(
            cn_a,
            format!("world-{:08x}", short_world_name_hash("世界甲"))
        );
        assert_eq!(
            cn_b,
            format!("world-{:08x}", short_world_name_hash("世界乙"))
        );

        // 2. 同 ASCII 前缀 + 不同非 ASCII 后缀互不碰撞，并保留可读 ASCII 前缀。
        let mixed_1 = sanitize_world_name("world-一").unwrap();
        let mixed_2 = sanitize_world_name("world-二").unwrap();
        assert_ne!(mixed_1, mixed_2);
        assert!(mixed_1.starts_with("world-"), "mixed_1={mixed_1}");
        assert!(mixed_2.starts_with("world-"), "mixed_2={mixed_2}");
        assert_eq!(
            mixed_1,
            format!("world-{:08x}", short_world_name_hash("world-一"))
        );
        assert_eq!(
            mixed_2,
            format!("world-{:08x}", short_world_name_hash("world-二"))
        );
        // 与纯中文名也不碰撞。
        assert_ne!(mixed_1, cn_a);
        assert_ne!(mixed_1, cn_b);

        // 3. 纯 ASCII 常规名称保持干净可读且不附加哈希；超长纯 ASCII 严格维持既有截断语义
        //    （含 63 字节 + 空格词尾边界，不与相邻名称错误折叠），长混排仍满足 MAX_WORLD_NAME_LEN 上限。
        assert_eq!(sanitize_world_name("My World").unwrap(), "My-World");
        assert_eq!(sanitize_world_name("test_1").unwrap(), "test_1");
        let long_ascii = format!("{}a", "x".repeat(MAX_WORLD_NAME_LEN));
        assert_eq!(
            sanitize_world_name(&long_ascii).unwrap(),
            "x".repeat(MAX_WORLD_NAME_LEN)
        );
        let boundary_space = format!("{} ab", "x".repeat(MAX_WORLD_NAME_LEN - 1));
        let boundary_direct = format!("{}b", "x".repeat(MAX_WORLD_NAME_LEN - 1));
        let sanitized_boundary_space = sanitize_world_name(&boundary_space).unwrap();
        let sanitized_boundary_direct = sanitize_world_name(&boundary_direct).unwrap();
        assert_eq!(
            sanitized_boundary_space,
            format!("{}-a", "x".repeat(MAX_WORLD_NAME_LEN - 1))
        );
        assert_eq!(
            sanitized_boundary_direct,
            format!("{}b", "x".repeat(MAX_WORLD_NAME_LEN - 1))
        );
        assert_ne!(sanitized_boundary_space, sanitized_boundary_direct);
        let long_mixed = format!("{}甲", "a".repeat(MAX_WORLD_NAME_LEN));
        let sanitized_long_mixed = sanitize_world_name(&long_mixed).unwrap();
        assert_eq!(sanitized_long_mixed.len(), MAX_WORLD_NAME_LEN);
        assert!(
            sanitized_long_mixed.ends_with(&format!("-{:08x}", short_world_name_hash(&long_mixed))),
            "sanitized_long_mixed={sanitized_long_mixed}"
        );

        // 4. 危险与保留名边界：非 ASCII 纯标点、路径穿越与最终结果命中 Windows 保留名仍正确拦截；
        //    清洗后输出本身安全（如 'CON.txt' -> 'CONtxt'、'.creating-foo' -> 'creating-foo'）则允许通过。
        for bad in ["。。。", "！@#￥", "aux. ", "../世界", "世界/子目录"] {
            assert!(sanitize_world_name(bad).is_err(), "must reject '{bad}'");
        }
        assert_eq!(sanitize_world_name("CON.txt").unwrap(), "CONtxt");
        assert_eq!(
            sanitize_world_name(".creating-foo").unwrap(),
            "creating-foo"
        );

        // 5. 创建、列举与删除这组中文/混排世界样本时各目录互不冲突，且删除不会波及其他世界。
        let root = TempSavesDir::new("non_ascii_crud");
        let reg = ContentRegistry::builtin_core();
        let dir_a = create_world_dir(&root.0, "世界甲", 1001, reg).unwrap();
        let dir_b = create_world_dir(&root.0, "世界乙", 2002, reg).unwrap();
        let dir_m1 = create_world_dir(&root.0, "world-一", 3003, reg).unwrap();
        let dir_m2 = create_world_dir(&root.0, "world-二", 4004, reg).unwrap();

        assert_eq!(
            dir_a.file_name().and_then(|n| n.to_str()),
            Some(cn_a.as_str())
        );
        assert_eq!(
            dir_b.file_name().and_then(|n| n.to_str()),
            Some(cn_b.as_str())
        );
        assert_eq!(
            dir_m1.file_name().and_then(|n| n.to_str()),
            Some(mixed_1.as_str())
        );
        assert_eq!(
            dir_m2.file_name().and_then(|n| n.to_str()),
            Some(mixed_2.as_str())
        );
        // 相同中文名二次创建必须拒绝防覆盖。
        assert!(create_world_dir(&root.0, "世界甲", 9999, reg).is_err());

        let listed = list_worlds(&root.0);
        assert_eq!(listed.len(), 4);
        assert_eq!(
            listed
                .iter()
                .find(|w| w.dir_name == cn_a)
                .and_then(WorldSummary::seed),
            Some(1001)
        );
        assert_eq!(
            listed
                .iter()
                .find(|w| w.dir_name == cn_b)
                .and_then(WorldSummary::seed),
            Some(2002)
        );
        assert_eq!(
            listed
                .iter()
                .find(|w| w.dir_name == mixed_1)
                .and_then(WorldSummary::seed),
            Some(3003)
        );
        assert_eq!(
            listed
                .iter()
                .find(|w| w.dir_name == mixed_2)
                .and_then(WorldSummary::seed),
            Some(4004)
        );

        // 删除“世界甲”仅移除对应目录，其余世界完好且可正常打开。
        delete_world_dir(&root.0, &cn_a).unwrap();
        assert!(!dir_a.exists());
        assert!(dir_b.exists());
        assert!(dir_m1.exists());
        assert!(dir_m2.exists());
        let after_delete = list_worlds(&root.0);
        assert_eq!(after_delete.len(), 3);
        assert!(after_delete.iter().all(|w| w.dir_name != cn_a));
        let storage_b = WorldStorage::open_existing(&dir_b).expect("world B stays intact");
        assert_eq!(storage_b.meta().seed, 2002);
        storage_b.flush_and_shutdown().unwrap();
    }

    #[test]
    fn world_health_three_state_distinguishes_recoverable_meta_from_redb_faults() {
        let root = TempSavesDir::new("three_state");
        let reg = ContentRegistry::builtin_core();

        // 1. 删除 world.meta 但 world.redb 非空 -> list_worlds 纯文件系统判为 Recoverable（绝不开库、不重建 world.meta）。
        let missing_meta_dir =
            create_world_dir(&root.0, "missing-meta-ok", 0x1111_2222, reg).unwrap();
        let redb_before_missing = fs::read(missing_meta_dir.join(REDB_FILE)).unwrap();
        fs::remove_file(missing_meta_dir.join(WORLD_META_FILE)).unwrap();

        // 2. 损坏 world.meta 但 world.redb 非空 -> Recoverable（保留损坏原文件，绝不自动覆盖）。
        let corrupt_meta_dir =
            create_world_dir(&root.0, "corrupt-meta-ok", 0x3333_4444, reg).unwrap();
        let corrupt_meta_bytes = b"CORRUPT_META_BYTES".to_vec();
        fs::write(corrupt_meta_dir.join(WORLD_META_FILE), &corrupt_meta_bytes).unwrap();
        let redb_before_corrupt = fs::read(corrupt_meta_dir.join(REDB_FILE)).unwrap();

        // 3. world.meta 被目录占用（即使 world.redb 完好）-> Faulted（无法安全原子替换目录）。
        let meta_dir_conflict =
            create_world_dir(&root.0, "meta-dir-conflict", 0x5555_6666, reg).unwrap();
        fs::remove_file(meta_dir_conflict.join(WORLD_META_FILE)).unwrap();
        fs::create_dir(meta_dir_conflict.join(WORLD_META_FILE)).unwrap();

        // 4. world.meta 缺失且 world.redb 为 0 字节 -> Faulted。
        let empty_redb_dir = create_world_dir(&root.0, "empty-redb", 0x6666_7777, reg).unwrap();
        fs::remove_file(empty_redb_dir.join(WORLD_META_FILE)).unwrap();
        fs::write(empty_redb_dir.join(REDB_FILE), b"").unwrap();

        // 5. world.meta 损坏且 world.redb 头部损坏（非空常规文件）：
        //    list_worlds 坚持不开库判为 Recoverable；单路径定性 probe_world_db_fault 才开库判为 Faulted。
        let both_corrupt = create_world_dir(&root.0, "both-corrupt", 0x7777_8888, reg).unwrap();
        fs::write(both_corrupt.join(WORLD_META_FILE), b"BAD_META").unwrap();
        let mut bad_redb = fs::read(both_corrupt.join(REDB_FILE)).unwrap();
        bad_redb[0] ^= 0xFF;
        bad_redb[16] ^= 0xFF;
        fs::write(both_corrupt.join(REDB_FILE), &bad_redb).unwrap();

        // 6. 崩溃待恢复态（redb 头部 god byte 含 RECOVERY_REQUIRED 位）且 world.meta 缺失：
        //    list_worlds 绝不开库且判为 Recoverable，显式 open_existing 后完成崩溃恢复并重建摘要。
        let repair_dir = create_world_dir(&root.0, "repair-needed", 0x9999_AAAA, reg).unwrap();
        fs::remove_file(repair_dir.join(WORLD_META_FILE)).unwrap();
        let repair_redb_path = repair_dir.join(REDB_FILE);
        let mut repair_bytes = fs::read(&repair_redb_path).unwrap();
        repair_bytes[9] |= 0x02;
        fs::write(&repair_redb_path, &repair_bytes).unwrap();

        let listed = list_worlds(&root.0);
        assert_eq!(listed.len(), 6);

        let missing_entry = listed
            .iter()
            .find(|w| w.dir_name == "missing-meta-ok")
            .unwrap();
        assert!(missing_entry.is_recoverable());
        assert!(!missing_entry.is_healthy());
        assert!(!missing_entry.is_faulted());
        assert_eq!(missing_entry.seed(), None);
        assert_eq!(missing_entry.fault_reason(), None);
        assert_eq!(missing_entry.recovery_reason(), Some("Missing world.meta"));
        assert!(
            !missing_meta_dir.join(WORLD_META_FILE).exists(),
            "list_worlds must stay read-only and never recreate world.meta"
        );
        assert_eq!(
            fs::read(missing_meta_dir.join(REDB_FILE)).unwrap(),
            redb_before_missing
        );

        let corrupt_entry = listed
            .iter()
            .find(|w| w.dir_name == "corrupt-meta-ok")
            .unwrap();
        assert!(corrupt_entry.is_recoverable());
        assert!(!corrupt_entry.is_healthy());
        assert!(!corrupt_entry.is_faulted());
        assert_eq!(corrupt_entry.seed(), None);
        assert_eq!(corrupt_entry.fault_reason(), None);
        assert!(
            corrupt_entry
                .recovery_reason()
                .is_some_and(|r| r.contains("Invalid or unreadable world.meta"))
        );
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
            .find(|w| w.dir_name == "meta-dir-conflict")
            .unwrap();
        assert!(dir_conflict_entry.is_faulted());
        assert!(!dir_conflict_entry.is_recoverable());
        assert_eq!(dir_conflict_entry.seed(), None);
        assert_eq!(
            dir_conflict_entry.fault_reason(),
            Some("world.meta is not a regular file")
        );

        let empty_redb_entry = listed.iter().find(|w| w.dir_name == "empty-redb").unwrap();
        assert!(empty_redb_entry.is_faulted());
        assert_eq!(
            empty_redb_entry.fault_reason(),
            Some("Empty or invalid world.redb")
        );

        let both_corrupt_entry = listed
            .iter()
            .find(|w| w.dir_name == "both-corrupt")
            .unwrap();
        assert!(both_corrupt_entry.is_recoverable());
        let both_corrupt_reason =
            probe_world_db_fault(&both_corrupt).expect("corrupted redb must report db fault");
        assert!(
            both_corrupt_reason.contains("Invalid or unreadable world.redb"),
            "reason={both_corrupt_reason}"
        );

        let repair_entry = listed
            .iter()
            .find(|w| w.dir_name == "repair-needed")
            .unwrap();
        assert!(repair_entry.is_recoverable());
        assert!(!repair_entry.is_faulted());
        assert_eq!(repair_entry.seed(), None);
        assert!(
            !repair_dir.join(WORLD_META_FILE).exists(),
            "list_worlds 必须保持只读，绝不重建 world.meta"
        );
        assert_eq!(
            fs::read(&repair_redb_path).unwrap(),
            repair_bytes,
            "list_worlds 必须保持只读，绝不改写 world.redb"
        );
        assert_eq!(
            probe_world_db_fault(&repair_dir),
            None,
            "probe_world_db_fault 不得将 RepairAborted 误标为主库故障"
        );
        assert_eq!(fs::read(&repair_redb_path).unwrap(), repair_bytes);

        let recovered =
            WorldStorage::open_existing(&repair_dir).expect("explicit open recovers RepairAborted");
        assert_eq!(recovered.meta().seed, 0x9999_AAAA);
        recovered.flush_and_shutdown().unwrap();

        let after_repair = inspect_world_health(&repair_dir).expect("healthy after repair");
        assert_eq!(
            after_repair,
            WorldHealth::Healthy {
                seed: 0x9999_AAAA,
                format_version: 1,
            }
        );
    }

    #[test]
    fn probe_world_db_fault_detects_schema_and_truncation_faults_without_flagging_locks_or_meta_dir()
     {
        let root = TempSavesDir::new("probe_db_fault");
        let reg = ContentRegistry::builtin_core();
        let world_dir = create_world_dir(&root.0, "intact-meta-bad-id", 0x55AA_1234, reg).unwrap();
        let meta_before = fs::read(world_dir.join(WORLD_META_FILE)).unwrap();

        // 1. 合法 world.meta + 完好主库被另一打开句柄锁占用：probe_world_db_fault 不得误判为主库故障。
        let locked_storage = WorldStorage::open_existing(&world_dir).unwrap();
        assert_eq!(probe_world_db_fault(&world_dir), None);
        locked_storage.flush_and_shutdown().unwrap();

        // 2. world.meta 被目录占用而主库完好：绝不归类为主库故障（由纯文件系统快判实时处理）。
        let meta_dir_only = create_world_dir(&root.0, "meta-dir-intact-db", 0x1122_3344, reg)
            .expect("create meta-dir test world");
        fs::remove_file(meta_dir_only.join(WORLD_META_FILE)).unwrap();
        fs::create_dir(meta_dir_only.join(WORLD_META_FILE)).unwrap();
        assert_eq!(
            inspect_world_health(&meta_dir_only),
            Some(WorldHealth::Faulted {
                reason: "world.meta is not a regular file".to_owned(),
            })
        );
        assert_eq!(
            probe_world_db_fault(&meta_dir_only),
            None,
            "world.meta 路径冲突不得被缓存为主库故障"
        );

        // 3. 缺失或 0 字节 world.redb 已由纯文件系统快判实时覆盖，不返回可缓存主库内容故障。
        let empty_db_dir =
            create_world_dir(&root.0, "empty-db-no-cache", 0x2233_4455, reg).unwrap();
        fs::write(empty_db_dir.join(REDB_FILE), b"").unwrap();
        assert_eq!(probe_world_db_fault(&empty_db_dir), None);
        fs::remove_file(empty_db_dir.join(REDB_FILE)).unwrap();
        assert_eq!(probe_world_db_fault(&empty_db_dir), None);

        // 4. 保留合法 world.meta，仅把 world_instance_id 篡改为非法 8 字节：
        //    list_worlds / inspect_world_health 保持无锁快路径 Healthy；probe_world_db_fault 必须检出故障。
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
            .find(|w| w.dir_name == "intact-meta-bad-id")
            .unwrap();
        assert!(entry.is_healthy());
        assert!(matches!(
            inspect_world_health(&world_dir),
            Some(WorldHealth::Healthy { .. })
        ));

        let reason =
            probe_world_db_fault(&world_dir).expect("invalid world_instance_id must report fault");
        assert!(
            reason.contains("world_instance_id"),
            "unexpected probe fault reason: {reason}"
        );
        assert_eq!(
            fs::read(&redb_path).unwrap(),
            redb_before,
            "probe_world_db_fault 必须严格只读，绝不修改 world.redb"
        );

        // 5. 保留合法 9 字节 redb 魔数的截断主库（触发 UnexpectedEof）：必须确认为主库故障。
        let truncated_magic = redb_before[..9].to_vec();
        fs::write(&redb_path, &truncated_magic).unwrap();
        let trunc_reason =
            probe_world_db_fault(&world_dir).expect("9-byte truncated redb must report db fault");
        assert!(
            trunc_reason.contains("Invalid or unreadable world.redb"),
            "unexpected truncated fault reason: {trunc_reason}"
        );
        assert_eq!(fs::read(&redb_path).unwrap(), truncated_magic);
    }
}
