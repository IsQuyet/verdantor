use std::collections::HashSet;
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::content::ContentRegistry;
use crate::storage::{WorldMeta, WorldStorage};

const MAX_WORLD_NAME_LEN: usize = 64;
const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0100_0000_01b3;

const WORLD_META_FILE: &str = "world.meta";
const REDB_FILE: &str = "world.redb";
const LEGACY_LOG_FILE: &str = "chunks.log";
const WORLD_ARTIFACT_FILES: [&str; 7] = [
    "world.meta.tmp",
    "chunks.log",
    "chunks.log.tmp",
    "player.toml",
    "player.toml.tmp",
    "world.redb",
    "world.redb.tmp",
];

const WINDOWS_RESERVED_NAMES: [&str; 22] = [
    "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
    "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
];

/// 世界存档目录健康状态（仅基于轻量元数据检查，绝不扫描区块正文）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorldHealth {
    Healthy { seed: u64, format_version: u32 },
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
    pub const fn seed(&self) -> Option<u64> {
        match self.health {
            WorldHealth::Healthy { seed, .. } => Some(seed),
            WorldHealth::Faulted { .. } => None,
        }
    }

    #[must_use]
    pub fn fault_reason(&self) -> Option<&str> {
        match &self.health {
            WorldHealth::Healthy { .. } => None,
            WorldHealth::Faulted { reason } => Some(reason.as_str()),
        }
    }
}

/// 无锁快速列举 `saves_root` 下的世界目录（仅读取 `world.meta` 与文件时间戳，绝不扫描区块日志）。
///
/// 缺失或损坏的坏档目录会以 [`WorldHealth::Faulted`] 保留在结果中；全局文件与非世界子目录（如 `diagnostics/`）会被忽略。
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
        if !is_single_child_dir_name(&dir_name) || is_reserved_utility_dir(&dir_name) {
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

/// 清洗并校验世界目录名：仅保留安全 ASCII 字母/数字/`-`/`_`，空格转为 `-`，拒绝路径穿越、系统保留名与内部工具目录名。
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

    let mut out = String::with_capacity(trimmed.len().min(MAX_WORLD_NAME_LEN));
    let mut pending_space = false;
    for ch in trimmed.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            if pending_space && !out.is_empty() && !out.ends_with('-') {
                out.push('-');
            }
            pending_space = false;
            out.push(ch);
            if out.len() >= MAX_WORLD_NAME_LEN {
                break;
            }
        } else if ch.is_ascii_whitespace() {
            pending_space = true;
        }
    }

    if out.is_empty() {
        return Err("World name must contain ASCII letters or digits".to_owned());
    }
    if is_windows_reserved_name(&out) {
        return Err(format!("'{out}' is a reserved system name"));
    }
    if is_reserved_utility_dir(&out) {
        return Err(format!("World name '{out}' is reserved"));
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

/// 安全创建世界目录并写入含当前内容包调色板的初始 `world.meta`（禁止重名覆盖）。
pub fn create_world_dir(
    saves_root: &Path,
    name: &str,
    seed: u64,
    content: &ContentRegistry,
) -> Result<PathBuf, String> {
    let dir_name = sanitize_world_name(name)?;
    fs::create_dir_all(saves_root).map_err(|e| {
        format!(
            "Failed to create saves root '{}': {e}",
            saves_root.display()
        )
    })?;

    if has_case_insensitive_entry(saves_root, &dir_name) {
        return Err(format!("World '{dir_name}' already exists"));
    }

    let target = saves_root.join(&dir_name);
    fs::create_dir(&target).map_err(|e| {
        if e.kind() == std::io::ErrorKind::AlreadyExists {
            format!("World '{dir_name}' already exists")
        } else {
            format!("Failed to create world directory '{dir_name}': {e}")
        }
    })?;

    let mut meta = WorldMeta::with_seed(seed);
    meta.natural_palette = content.natural_palette().to_vec();
    meta.block_palette = content.block_palette().to_vec();
    if let Err(err) = WorldStorage::write_initial_meta(&target, &meta) {
        let _ = fs::remove_dir_all(&target);
        return Err(format!(
            "Failed to write world.meta for '{dir_name}': {err}"
        ));
    }
    Ok(target)
}

/// 安全删除位于 `saves_root` 直接子目录的世界目录（含损坏世界目录，严防路径穿越与误删非世界目录）。
pub fn delete_world_dir(saves_root: &Path, dir_name: &str) -> Result<(), String> {
    if !is_single_child_dir_name(dir_name) {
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

fn is_reserved_utility_dir(dir_name: &str) -> bool {
    dir_name.eq_ignore_ascii_case("diagnostics")
}

fn is_windows_reserved_name(name: &str) -> bool {
    WINDOWS_RESERVED_NAMES
        .iter()
        .any(|reserved| name.eq_ignore_ascii_case(reserved))
}

fn has_case_insensitive_entry(root: &Path, dir_name: &str) -> bool {
    let Ok(entries) = fs::read_dir(root) else {
        return false;
    };
    entries.flatten().any(|entry| {
        entry
            .file_name()
            .to_str()
            .is_some_and(|n| n.eq_ignore_ascii_case(dir_name))
    })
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
                Ok(meta) => {
                    let redb_path = dir.join(REDB_FILE);
                    let legacy_log_path = dir.join(LEGACY_LOG_FILE);
                    match fs::symlink_metadata(&redb_path) {
                        Ok(redb_fs) => {
                            if !redb_fs.is_file() || redb_fs.len() == 0 {
                                return Some((
                                    mtime,
                                    WorldHealth::Faulted {
                                        reason: "Empty or invalid world.redb".to_owned(),
                                    },
                                ));
                            }
                        }
                        Err(err) if err.kind() == io::ErrorKind::NotFound => {
                            if fs::symlink_metadata(&legacy_log_path).is_ok_and(|m| m.is_file()) {
                                return Some((
                                    mtime.max(fallback_dir_mtime(dir)),
                                    WorldHealth::Faulted {
                                        reason: "Unsupported legacy chunks.log format".to_owned(),
                                    },
                                ));
                            }
                        }
                        Err(err) => {
                            return Some((
                                mtime,
                                WorldHealth::Faulted {
                                    reason: format_meta_error("Cannot access world.redb", &err),
                                },
                            ));
                        }
                    }
                    Some((
                        mtime,
                        WorldHealth::Healthy {
                            seed: meta.seed,
                            format_version: meta.format_version,
                        },
                    ))
                }
                Err(err) => Some((
                    mtime,
                    WorldHealth::Faulted {
                        reason: format_meta_error("Invalid or unreadable world.meta", &err),
                    },
                )),
            }
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            if has_world_artifacts(dir) {
                Some((
                    fallback_dir_mtime(dir),
                    WorldHealth::Faulted {
                        reason: "Missing world.meta".to_owned(),
                    },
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

        // 1. 健康世界：写入非空 world.redb 并在 Windows 下独占锁住，证明 list_worlds 绝不打开/扫描 world.redb。
        let healthy_dir = create_world_dir(&root.0, "healthy-locked", 777, reg).unwrap();
        let redb_path = healthy_dir.join("world.redb");
        fs::write(&redb_path, b"LOCKED_REDB_MUST_NOT_BE_OPENED_BY_LIST").unwrap();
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

        // 4. 缺失 world.meta 但残留 player.toml / world.redb / world.meta.tmp 的世界目录。
        let missing_meta_redb_dir = root.0.join("missing-meta-redb");
        fs::create_dir_all(&missing_meta_redb_dir).unwrap();
        fs::write(missing_meta_redb_dir.join("world.redb"), b"redb").unwrap();

        let meta_is_dir = root.0.join("meta-is-dir");
        fs::create_dir_all(meta_is_dir.join("world.meta")).unwrap();

        // 4b. 合法 world.meta + 旧版 chunks.log 但无 world.redb -> 必须标记为不支持旧版格式。
        let legacy_log_dir = create_world_dir(&root.0, "legacy-chunks-log", 888, reg).unwrap();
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

        for fault_name in [
            "corrupt-meta",
            "missing-meta-log",
            "missing-meta-redb",
            "meta-is-dir",
            "legacy-chunks-log",
        ] {
            let entry = listed.iter().find(|w| w.dir_name == fault_name).unwrap();
            assert!(!entry.is_healthy(), "{fault_name} must be Faulted");
            assert_eq!(entry.seed(), None);
            let reason = entry.fault_reason().expect("fault reason present");
            assert!(!reason.is_empty() && reason.is_ascii(), "reason={reason}");
            if fault_name == "legacy-chunks-log" {
                assert!(reason.contains("Unsupported legacy"), "reason={reason}");
            }
        }

        // 坏档及旧版不兼容目录允许删除，但保留工具目录及非世界目录仍禁止删除。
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
}
