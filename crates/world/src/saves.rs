use std::collections::HashSet;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::content::ContentRegistry;
use crate::storage::{WorldMeta, WorldStorage};

const MAX_WORLD_NAME_LEN: usize = 64;
const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0100_0000_01b3;

const WINDOWS_RESERVED_NAMES: [&str; 22] = [
    "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
    "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
];

/// `./saves/<world_dir>/` 下的世界目录只读摘要（供标题界面列表展示）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorldSummary {
    pub dir_name: String,
    pub path: PathBuf,
    pub seed: u64,
    pub saved_chunks: usize,
    pub modified_secs: u64,
}

/// 扫描 `saves_root` 直接子目录中包含 `world.meta` 的世界，按修改时间降序排序；目录不存在时返回空列表。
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
        if !is_single_child_dir_name(&dir_name) {
            continue;
        }
        let path = entry.path();
        let meta_path = path.join("world.meta");
        if !meta_path.is_file() {
            continue;
        }
        let Ok(meta) = WorldStorage::read_meta(&path) else {
            continue;
        };
        let saved_chunks = WorldStorage::saved_chunk_count_in_dir(&path);
        let modified = latest_world_mtime(&path, &meta_path);
        let modified_secs = modified
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        items.push((
            modified,
            WorldSummary {
                dir_name,
                path,
                seed: meta.seed,
                saved_chunks,
                modified_secs,
            },
        ));
    }

    items.sort_by(|(t_a, a), (t_b, b)| t_b.cmp(t_a).then_with(|| a.dir_name.cmp(&b.dir_name)));
    items.into_iter().map(|(_, summary)| summary).collect()
}

/// 清洗并校验世界目录名：仅保留安全 ASCII 字母/数字/`-`/`_`，空格转为 `-`，拒绝路径穿越与 Windows 保留名。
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

/// 安全删除位于 `saves_root` 直接子目录且包含 `world.meta` 的世界目录（严防路径穿越）。
pub fn delete_world_dir(saves_root: &Path, dir_name: &str) -> Result<(), String> {
    if !is_single_child_dir_name(dir_name) {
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
    if !canonical_target.join("world.meta").is_file() {
        return Err(format!(
            "Refusing to delete '{dir_name}': missing world.meta"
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

fn latest_world_mtime(dir: &Path, meta_path: &Path) -> SystemTime {
    let meta_time = fs::metadata(meta_path)
        .and_then(|m| m.modified())
        .unwrap_or(UNIX_EPOCH);
    let log_time = fs::metadata(dir.join("chunks.log"))
        .and_then(|m| m.modified())
        .unwrap_or(UNIX_EPOCH);
    meta_time.max(log_time)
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
        assert_eq!(listed[0].seed, 101);
        assert_eq!(listed[0].modified_secs, 1_700_000_500);
        assert_eq!(listed[1].dir_name, "world-2");
        assert_eq!(listed[1].seed, 202);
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
}
