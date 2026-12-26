use std::env;
use std::ffi::{OsStr, OsString};
use std::fs::{self, OpenOptions};
use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use bevy::prelude::Resource;
use world::ContentRegistry;

/// 覆盖本地游戏数据根目录的环境变量名（优先级低于 `--data-dir`，高于 OS 标准应用数据目录）。
pub const DATA_DIR_ENV: &str = "VERDANTOR_DATA_DIR";
/// 全局用户设置文件名（位于 `<data_root>/settings.toml`）。
pub const SETTINGS_FILE_NAME: &str = "settings.toml";

const SAVES_SUBDIR: &str = "saves";
const DIAGNOSTICS_SUBDIR: &str = "diagnostics";
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "为后续客户端运行日志滚动落盘预留的统一路径契约常量，当前由单测验证"
    )
)]
const LOGS_SUBDIR: &str = "logs";
const PACKS_SUBDIR: &str = "packs";
const CORE_PACK_SUBDIR: &str = "core";

static WRITE_PROBE_SEQ: AtomicU64 = AtomicU64::new(1);

/// 客户端统一本地游戏数据目录契约（开发态与发行态单一规则，零 `./saves` 隐式回退）。
///
/// 平级子结构均按需懒创建：
/// - `<root>/settings.toml`：跨存档全局用户设置
/// - `<root>/saves/`：纯粹的世界存档目录
/// - `<root>/diagnostics/`：手动 `F9`/`F10` 诊断、崩溃 `crash-*.toml` 与 `auto-freeze/` 自动冻结留证
/// - `<root>/logs/`：客户端运行日志滚动落盘预留位
/// - `<root>/packs/`：未来本地扩展包预留位（当前不做自动扫描或加载）
#[derive(Resource, Debug, Clone, PartialEq, Eq)]
pub struct LocalDataPaths {
    root: PathBuf,
}

impl LocalDataPaths {
    #[must_use]
    pub fn from_root(root: PathBuf) -> Self {
        Self { root }
    }

    /// 按启动模式解析并校验数据根目录。
    ///
    /// - 交互模式：`--data-dir` > 非空 `VERDANTOR_DATA_DIR` > OS 标准应用数据目录；
    /// - 基准模式：默认返回 `Ok(None)` 以保持对玩家默认 OS 应用数据目录读写双向隔离；
    ///   仅在显式传入 `--data-dir` 时校验该路径有效性。
    pub fn resolve_for_startup(
        is_bench: bool,
        cli_override: Option<&Path>,
    ) -> Result<Option<Self>, String> {
        let env = DataDirEnv::from_process();
        let Some(root) = resolve_startup_data_paths_with(
            is_bench,
            cli_override.map(Path::as_os_str),
            DataDirPlatform::CURRENT,
            &env,
        )?
        else {
            return Ok(None);
        };
        validate_data_root(&root)?;
        Ok(Some(Self::from_root(root)))
    }

    #[must_use]
    pub fn settings_path(&self) -> PathBuf {
        self.root.join(SETTINGS_FILE_NAME)
    }

    #[must_use]
    pub fn saves_dir(&self) -> PathBuf {
        self.root.join(SAVES_SUBDIR)
    }

    #[must_use]
    pub fn diagnostics_dir(&self) -> PathBuf {
        self.root.join(DIAGNOSTICS_SUBDIR)
    }

    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "为后续客户端运行日志滚动落盘确立的统一路径契约访问器（按需懒创建）"
        )
    )]
    #[must_use]
    pub fn logs_dir(&self) -> PathBuf {
        self.root.join(LOGS_SUBDIR)
    }

    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "为未来本地扩展包预留的统一路径契约访问器（当前不做扫描或加载）"
        )
    )]
    #[must_use]
    pub fn packs_dir(&self) -> PathBuf {
        self.root.join(PACKS_SUBDIR)
    }
}

/// 目标操作系统的数据目录约定（用于纯函数无污染单测）。
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "跨平台纯函数解析枚举，非当前宿主 OS 变体在对应平台构建与单元测试中使用"
    )
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataDirPlatform {
    Windows,
    MacOs,
    Linux,
}

impl DataDirPlatform {
    #[cfg(target_os = "windows")]
    pub const CURRENT: Self = Self::Windows;
    #[cfg(target_os = "macos")]
    pub const CURRENT: Self = Self::MacOs;
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    pub const CURRENT: Self = Self::Linux;
}

/// 参与数据目录解析的环境变量快照（纯函数注入，避免单测修改进程全局环境）。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DataDirEnv {
    pub verdantor_data_dir: Option<OsString>,
    pub local_app_data: Option<OsString>,
    pub xdg_data_home: Option<OsString>,
    pub home: Option<OsString>,
}

impl DataDirEnv {
    #[must_use]
    pub fn from_process() -> Self {
        Self {
            verdantor_data_dir: env::var_os(DATA_DIR_ENV),
            local_app_data: env::var_os("LOCALAPPDATA"),
            xdg_data_home: env::var_os("XDG_DATA_HOME"),
            home: env::var_os("HOME"),
        }
    }
}

#[inline]
pub(crate) fn is_blank_os(value: &OsStr) -> bool {
    match value.to_str() {
        Some(text) => text.trim().is_empty(),
        None => value.is_empty(),
    }
}

fn resolve_os_default_data_root_with(
    platform: DataDirPlatform,
    env: &DataDirEnv,
) -> Result<PathBuf, String> {
    match platform {
        DataDirPlatform::Windows => env
            .local_app_data
            .as_deref()
            .filter(|v| !is_blank_os(v))
            .map(|base| PathBuf::from(base).join("Verdantor"))
            .ok_or_else(|| {
                "无法解析 Windows 标准应用数据目录：环境变量 LOCALAPPDATA 未设置或为空".to_owned()
            }),
        DataDirPlatform::MacOs => env
            .home
            .as_deref()
            .filter(|v| !is_blank_os(v))
            .map(|base| {
                PathBuf::from(base)
                    .join("Library")
                    .join("Application Support")
                    .join("Verdantor")
            })
            .ok_or_else(|| {
                "无法解析 macOS 标准应用数据目录：环境变量 HOME 未设置或为空".to_owned()
            }),
        DataDirPlatform::Linux => {
            if let Some(xdg) = env.xdg_data_home.as_deref().filter(|v| !is_blank_os(v)) {
                return Ok(PathBuf::from(xdg).join("verdantor"));
            }
            env.home
                .as_deref()
                .filter(|v| !is_blank_os(v))
                .map(|base| {
                    PathBuf::from(base)
                        .join(".local")
                        .join("share")
                        .join("verdantor")
                })
                .ok_or_else(|| {
                    "无法解析 Linux 标准应用数据目录：环境变量 XDG_DATA_HOME 与 HOME 均未设置或为空"
                        .to_owned()
                })
        }
    }
}

/// 按 `--data-dir` > 非空 `VERDANTOR_DATA_DIR` > OS 标准应用数据目录 的纯函数规则解析数据根。
pub fn resolve_data_root_with(
    cli_override: Option<&OsStr>,
    platform: DataDirPlatform,
    env: &DataDirEnv,
) -> Result<PathBuf, String> {
    if let Some(raw) = cli_override {
        if is_blank_os(raw) {
            return Err("--data-dir 不能为空或纯空白路径".to_owned());
        }
        return Ok(PathBuf::from(raw));
    }

    if let Some(raw) = env.verdantor_data_dir.as_deref()
        && !is_blank_os(raw)
    {
        return Ok(PathBuf::from(raw));
    }

    resolve_os_default_data_root_with(platform, env)
}

/// 计算只读内置核心包探测必须排除的玩家可写 `<data_root>/packs` 目录集合
/// （涵盖显式 `--data-dir`、非空 `VERDANTOR_DATA_DIR` 与 OS 标准应用数据根）。
#[must_use]
pub fn excluded_player_packs_dirs(
    platform: DataDirPlatform,
    env: &DataDirEnv,
    cli_data_dir: Option<&Path>,
) -> Vec<PathBuf> {
    let mut dirs = Vec::with_capacity(3);
    let mut push_unique = |root: PathBuf| {
        let packs = root.join(PACKS_SUBDIR);
        if !dirs.iter().any(|existing| existing == &packs) {
            dirs.push(packs);
        }
    };

    if let Some(cli) = cli_data_dir
        && !is_blank_os(cli.as_os_str())
    {
        push_unique(cli.to_path_buf());
    }
    if let Some(env_dir) = env
        .verdantor_data_dir
        .as_deref()
        .filter(|v| !is_blank_os(v))
    {
        push_unique(PathBuf::from(env_dir));
    }
    if let Ok(os_default) = resolve_os_default_data_root_with(platform, env) {
        push_unique(os_default);
    }

    dirs
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(out.components().next_back(), Some(Component::Normal(_))) {
                    out.pop();
                } else {
                    out.push(component.as_os_str());
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn component_eq(a: Component<'_>, b: Component<'_>) -> bool {
    if cfg!(windows) {
        match (a, b) {
            (Component::Normal(lhs), Component::Normal(rhs)) => {
                match (lhs.to_str(), rhs.to_str()) {
                    (Some(l), Some(r)) => l.eq_ignore_ascii_case(r),
                    _ => lhs == rhs,
                }
            }
            (Component::Prefix(lhs), Component::Prefix(rhs)) => {
                match (lhs.as_os_str().to_str(), rhs.as_os_str().to_str()) {
                    (Some(l), Some(r)) => l.eq_ignore_ascii_case(r),
                    _ => lhs == rhs,
                }
            }
            _ => a == b,
        }
    } else {
        a == b
    }
}

fn normalize_for_compare(path: &Path, cwd: Option<&Path>) -> PathBuf {
    let joined = match (path.is_absolute(), cwd) {
        (false, Some(cwd_dir)) => cwd_dir.join(path),
        _ => path.to_path_buf(),
    };
    let lexical = normalize_lexical(&joined);
    // 向上寻找最近已存在祖先尽力 canonicalize 并拼回未创建尾段，
    // 兼容 packs/ 尚未创建但父目录（如 XDG_DATA_HOME）为软链接/Junction 的别名绕过。
    let mut tail: Vec<OsString> = Vec::new();
    let mut cursor = lexical.as_path();
    loop {
        if let Ok(resolved) = fs::canonicalize(cursor) {
            let mut out = resolved;
            for part in tail.into_iter().rev() {
                out.push(part);
            }
            return out;
        }
        let Some(name) = cursor.file_name() else {
            return lexical;
        };
        tail.push(name.to_os_string());
        let Some(parent) = cursor.parent() else {
            return lexical;
        };
        cursor = parent;
    }
}

fn path_is_within(candidate: &Path, base: &Path) -> bool {
    let mut cand_iter = candidate.components();
    let mut base_iter = base.components();
    loop {
        match (base_iter.next(), cand_iter.next()) {
            (None, _) => return true,
            (Some(_), None) => return false,
            (Some(b), Some(c)) if component_eq(c, b) => {}
            (Some(_), Some(_)) => return false,
        }
    }
}

/// 区分交互模式与基准模式解析启动期数据根（基准模式默认返回 `Ok(None)`，隔离玩家 OS 目录）。
pub fn resolve_startup_data_paths_with(
    is_bench: bool,
    cli_override: Option<&OsStr>,
    platform: DataDirPlatform,
    env: &DataDirEnv,
) -> Result<Option<PathBuf>, String> {
    if is_bench {
        return match cli_override {
            Some(raw) if is_blank_os(raw) => Err("--data-dir 不能为空或纯空白路径".to_owned()),
            Some(raw) => Ok(Some(PathBuf::from(raw))),
            None => Ok(None),
        };
    }
    resolve_data_root_with(cli_override, platform, env).map(Some)
}

/// 校验数据根目录合法且可写（仅创建数据根目录本身并用临时探针校验可写性，绝不提前创建子目录）。
pub fn validate_data_root(root: &Path) -> Result<(), String> {
    if is_blank_os(root.as_os_str()) {
        return Err("数据目录路径不能为空或纯空白".to_owned());
    }

    match fs::symlink_metadata(root) {
        Ok(meta) if meta.file_type().is_symlink() => {
            let target = fs::metadata(root).map_err(|err| {
                format!(
                    "数据目录符号链接 '{}' 无效或目标不可访问: {err}",
                    root.display()
                )
            })?;
            if !target.is_dir() {
                return Err(format!("数据目录路径 '{}' 指向的不是目录", root.display()));
            }
        }
        Ok(meta) if !meta.is_dir() => {
            return Err(format!(
                "数据目录路径 '{}' 已存在且不是目录",
                root.display()
            ));
        }
        Ok(_) => {}
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(format!("无法访问数据目录路径 '{}': {err}", root.display()));
        }
    }

    fs::create_dir_all(root)
        .map_err(|err| format!("无法创建数据目录 '{}': {err}", root.display()))?;

    verify_dir_writable(root)
}

fn verify_dir_writable(dir: &Path) -> Result<(), String> {
    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    for _ in 0..16 {
        let seq = WRITE_PROBE_SEQ.fetch_add(1, Ordering::Relaxed);
        let probe = dir.join(format!(".verdantor-write-probe-{pid}-{seq}-{nanos:x}"));
        match OpenOptions::new().write(true).create_new(true).open(&probe) {
            Ok(file) => {
                drop(file);
                return fs::remove_file(&probe)
                    .map_err(|err| format!("无法清理数据目录写探针 '{}': {err}", probe.display()));
            }
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(format!("数据目录 '{}' 不可写: {err}", dir.display()));
            }
        }
    }
    Err(format!(
        "数据目录 '{}' 写探针创建失败（文件名重复冲突）",
        dir.display()
    ))
}

/// 若 `exe_dir` 恰好位于 Cargo `target` 目录之下 1–2 层（`target/{debug,release}` 或
/// `target/<triple>/{debug,release}`），返回该 `target` 目录的父目录（仓库根）。
fn cargo_target_workspace_root(exe_dir: &Path) -> Option<&Path> {
    let parent = exe_dir.parent()?;
    if parent.file_name() == Some(OsStr::new("target")) {
        return parent.parent();
    }
    let grandparent = parent.parent()?;
    if grandparent.file_name() == Some(OsStr::new("target")) {
        return grandparent.parent();
    }
    None
}

/// 按发行布局 -> 精确 Cargo `target/` 开发布局 -> 当前工作目录兜底顺序枚举只读内置核心包候选路径，
/// 并排除任何等于或位于玩家可写 `<data_root>/packs` 目录内的候选。
#[must_use]
pub fn core_pack_candidates(
    exe_path: Option<&Path>,
    cwd: Option<&Path>,
    excluded_packs_dirs: &[PathBuf],
) -> Vec<PathBuf> {
    let mut candidates = Vec::with_capacity(5);
    let excluded_norm: Vec<PathBuf> = excluded_packs_dirs
        .iter()
        .map(|excluded| normalize_for_compare(excluded, cwd))
        .collect();
    let push_candidate = |list: &mut Vec<PathBuf>, path: PathBuf| {
        let cand_norm = normalize_for_compare(&path, cwd);
        if excluded_norm
            .iter()
            .any(|excluded| path_is_within(&cand_norm, excluded))
        {
            return;
        }
        if !list.contains(&path) {
            list.push(path);
        }
    };

    if let Some(exe_dir) = exe_path.and_then(Path::parent) {
        // 发行安装布局候选。
        push_candidate(
            &mut candidates,
            exe_dir.join(PACKS_SUBDIR).join(CORE_PACK_SUBDIR),
        );
        if let Some(parent) = exe_dir.parent() {
            push_candidate(
                &mut candidates,
                parent
                    .join("Resources")
                    .join(PACKS_SUBDIR)
                    .join(CORE_PACK_SUBDIR),
            );
            push_candidate(
                &mut candidates,
                parent
                    .join("share")
                    .join("verdantor")
                    .join(PACKS_SUBDIR)
                    .join(CORE_PACK_SUBDIR),
            );
        }
        // 开发构建布局候选：仅精确识别位于 `target/` 下 1-2 层的构建产物目录，绝不上溯探测 `target/packs/core` 或非 `target` 祖先。
        if let Some(workspace_root) = cargo_target_workspace_root(exe_dir) {
            push_candidate(
                &mut candidates,
                workspace_root.join(PACKS_SUBDIR).join(CORE_PACK_SUBDIR),
            );
        }
    }

    // 兜底：从仓库根启动且二进制位于自定义外部路径（如自定义 CARGO_TARGET_DIR）。
    if let Some(cwd_dir) = cwd {
        push_candidate(
            &mut candidates,
            cwd_dir.join(PACKS_SUBDIR).join(CORE_PACK_SUBDIR),
        );
    }

    candidates
}

/// 探测首个实际存在的外部 `packs/core` 候选路径（存在即返回，交由加载器严格报错，绝不静默跳过）。
pub fn locate_core_pack_from(
    exe_path: Option<&Path>,
    cwd: Option<&Path>,
    excluded_packs_dirs: &[PathBuf],
) -> Result<Option<PathBuf>, String> {
    for candidate in core_pack_candidates(exe_path, cwd, excluded_packs_dirs) {
        match fs::symlink_metadata(&candidate) {
            Ok(_) => return Ok(Some(candidate)),
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
                ) => {}
            Err(err) => {
                return Err(format!(
                    "无法访问核心内容包候选路径 '{}': {err}",
                    candidate.display()
                ));
            }
        }
    }
    Ok(None)
}

/// 加载基础只读核心内容包：显式 `--pack` 优先；否则脱离 CWD 按可执行文件探测。
///
/// - 显式 `--pack` 为空、缺失或损坏时直接报错退出（不依赖 `current_exe()`）；
/// - 未传 `--pack` 且 `exe_path` 获取失败时明确报错退出，绝不静默回退内嵌包；
/// - 自动探测到外部 `packs/core` 路径存在但缺失清单或损坏时直接报错退出；
/// - 仅在所有有效候选路径确实均不存在时，返回明确告警并回退编译期内嵌核心包。
pub fn load_base_content_from(
    pack_dir: Option<&Path>,
    exe_path: Result<&Path, &str>,
    cwd: Option<&Path>,
    excluded_packs_dirs: &[PathBuf],
) -> Result<(ContentRegistry, Option<String>), String> {
    if let Some(explicit) = pack_dir {
        if is_blank_os(explicit.as_os_str()) {
            return Err("--pack 不能为空或纯空白路径".to_owned());
        }
        return ContentRegistry::load_from_dir(explicit).map(|reg| (reg, None));
    }

    let resolved_exe = exe_path
        .map_err(|err| format!("无法获取当前可执行文件路径以定位内置核心包 packs/core: {err}"))?;
    match locate_core_pack_from(Some(resolved_exe), cwd, excluded_packs_dirs)? {
        Some(found) => ContentRegistry::load_from_dir(&found).map(|reg| (reg, None)),
        None => Ok((
            ContentRegistry::builtin_core().clone(),
            Some(
                "未找到外部 packs/core 内容包目录，已回退至编译期内嵌核心包（无磁盘 PBR 贴图）"
                    .to_owned(),
            ),
        )),
    }
}

/// 使用当前进程可执行文件路径与工作目录加载只读基础核心内容包（排除玩家可写 `<data_root>/packs`）。
pub fn load_base_content(
    pack_dir: Option<&Path>,
    cli_data_dir: Option<&Path>,
) -> Result<(ContentRegistry, Option<String>), String> {
    if pack_dir.is_some() {
        return load_base_content_from(pack_dir, Err("unused"), None, &[]);
    }
    let exe_res = env::current_exe().map_err(|err| err.to_string());
    let cwd = env::current_dir().ok();
    let env = DataDirEnv::from_process();
    let excluded = excluded_player_packs_dirs(DataDirPlatform::CURRENT, &env, cli_data_dir);
    load_base_content_from(
        None,
        exe_res.as_deref().map_err(String::as_str),
        cwd.as_deref(),
        &excluded,
    )
}

#[cfg(test)]
mod tests {
    use image::{ImageBuffer, Luma, Rgb};

    use crate::pbr_atlas::{DEFAULT_MAX_TEXTURE_SIZE, build_pbr_atlas};

    use super::*;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "verdantor_data_paths_{tag}_{}_{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp dir");
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn write_minimal_textured_pack(pack_dir: &Path) {
        fs::create_dir_all(pack_dir.join("textures")).expect("create textures dir");
        fs::write(
            pack_dir.join("pack.toml"),
            "id = \"core\"\nname = \"Core\"\nversion = \"0.1.0\"\n",
        )
        .expect("write pack.toml");
        fs::write(
            pack_dir.join("materials.toml"),
            r#"
[[materials]]
id = "core:rock"
display_name = "Rock"
forms = ["natural", "block"]
hardness = 2.0
base_color = [0.3, 0.3, 0.3]
roughness = 0.80
uv_scale = 0.5
albedo = "textures/rock_albedo.png"
normal = "textures/rock_normal.png"
roughness_map = "textures/rock_rough.png"
ao_map = "textures/rock_ao.png"
"#,
        )
        .expect("write materials.toml");
        let rgba: ImageBuffer<Rgb<u8>, Vec<u8>> =
            ImageBuffer::from_pixel(4, 4, Rgb([120, 130, 140]));
        rgba.save(pack_dir.join("textures/rock_albedo.png"))
            .expect("save albedo");
        let normal: ImageBuffer<Rgb<u8>, Vec<u8>> =
            ImageBuffer::from_pixel(4, 4, Rgb([128, 128, 255]));
        normal
            .save(pack_dir.join("textures/rock_normal.png"))
            .expect("save normal");
        let gray: ImageBuffer<Luma<u8>, Vec<u8>> = ImageBuffer::from_pixel(4, 4, Luma([200]));
        gray.save(pack_dir.join("textures/rock_rough.png"))
            .expect("save rough");
        gray.save(pack_dir.join("textures/rock_ao.png"))
            .expect("save ao");
    }

    #[test]
    fn data_root_resolution_follows_priority_and_fails_honestly_without_saves_fallback() {
        let full_env = DataDirEnv {
            verdantor_data_dir: Some(OsString::from("env_root")),
            local_app_data: Some(OsString::from("win_local")),
            xdg_data_home: Some(OsString::from("linux_xdg")),
            home: Some(OsString::from("unix_home")),
        };

        // 1. CLI --data-dir 优先级最高。
        assert_eq!(
            resolve_data_root_with(
                Some(OsStr::new("cli_root")),
                DataDirPlatform::Windows,
                &full_env
            )
            .unwrap(),
            PathBuf::from("cli_root")
        );

        // 2. 非空 VERDANTOR_DATA_DIR 优先于 OS 默认。
        assert_eq!(
            resolve_data_root_with(None, DataDirPlatform::Windows, &full_env).unwrap(),
            PathBuf::from("env_root")
        );

        // 3. 空或纯空白 VERDANTOR_DATA_DIR 视为未覆盖，回落各平台标准应用数据目录。
        for blank in [OsString::from(""), OsString::from("   \t ")] {
            let env_blank = DataDirEnv {
                verdantor_data_dir: Some(blank),
                ..full_env.clone()
            };
            assert_eq!(
                resolve_data_root_with(None, DataDirPlatform::Windows, &env_blank).unwrap(),
                PathBuf::from("win_local").join("Verdantor")
            );
            assert_eq!(
                resolve_data_root_with(None, DataDirPlatform::MacOs, &env_blank).unwrap(),
                PathBuf::from("unix_home")
                    .join("Library")
                    .join("Application Support")
                    .join("Verdantor")
            );
            assert_eq!(
                resolve_data_root_with(None, DataDirPlatform::Linux, &env_blank).unwrap(),
                PathBuf::from("linux_xdg").join("verdantor")
            );
        }

        // 4. Linux XDG_DATA_HOME 为空/空白时回落 $HOME/.local/share/verdantor。
        let linux_no_xdg = DataDirEnv {
            xdg_data_home: Some(OsString::from("  ")),
            home: Some(OsString::from("unix_home")),
            ..DataDirEnv::default()
        };
        assert_eq!(
            resolve_data_root_with(None, DataDirPlatform::Linux, &linux_no_xdg).unwrap(),
            PathBuf::from("unix_home")
                .join(".local")
                .join("share")
                .join("verdantor")
        );

        // 5. 显式空/纯空白 --data-dir 直接报错退出，绝不回退环境变量或 OS 默认或 ./saves。
        for blank in ["", "   "] {
            assert!(
                resolve_data_root_with(
                    Some(OsStr::new(blank)),
                    DataDirPlatform::Windows,
                    &full_env
                )
                .is_err()
            );
        }

        // 6. 无法解析 OS 默认目录时诚实失败，绝不静默回退 ./saves。
        let empty_env = DataDirEnv::default();
        assert!(resolve_data_root_with(None, DataDirPlatform::Windows, &empty_env).is_err());
        assert!(resolve_data_root_with(None, DataDirPlatform::MacOs, &empty_env).is_err());
        assert!(resolve_data_root_with(None, DataDirPlatform::Linux, &empty_env).is_err());

        let blank_os_env = DataDirEnv {
            local_app_data: Some(OsString::from(" ")),
            xdg_data_home: Some(OsString::from("")),
            home: Some(OsString::from("\t")),
            verdantor_data_dir: None,
        };
        assert!(resolve_data_root_with(None, DataDirPlatform::Windows, &blank_os_env).is_err());
        assert!(resolve_data_root_with(None, DataDirPlatform::MacOs, &blank_os_env).is_err());
        assert!(resolve_data_root_with(None, DataDirPlatform::Linux, &blank_os_env).is_err());
    }

    #[test]
    fn sibling_subpaths_are_flat_and_validate_data_root_is_lazy_and_rejects_regular_files() {
        let temp = TempDir::new("validate");
        let root = temp.0.join("app_data");
        validate_data_root(&root).expect("fresh data root must validate");
        assert!(root.is_dir());

        let paths = LocalDataPaths::from_root(root.clone());
        assert_eq!(paths.settings_path(), root.join("settings.toml"));
        assert_eq!(paths.saves_dir(), root.join("saves"));
        assert_eq!(paths.diagnostics_dir(), root.join("diagnostics"));
        assert_eq!(paths.logs_dir(), root.join("logs"));
        assert_eq!(paths.packs_dir(), root.join("packs"));

        // 校验过程绝不提前创建任何子项或残留写探针。
        assert!(!paths.settings_path().exists());
        assert!(!paths.saves_dir().exists());
        assert!(!paths.diagnostics_dir().exists());
        assert!(!paths.logs_dir().exists());
        assert!(!paths.packs_dir().exists());
        assert!(fs::read_dir(&root).unwrap().next().is_none());

        // 已有常规文件与常规文件下的子路径均须报错拒绝。
        let regular_file = temp.0.join("not_a_dir");
        fs::write(&regular_file, b"occupied").expect("write file");
        assert!(validate_data_root(&regular_file).is_err());
        assert!(validate_data_root(&regular_file.join("child")).is_err());
        assert!(validate_data_root(Path::new("")).is_err());
        assert!(validate_data_root(Path::new("   ")).is_err());
    }

    #[test]
    fn bench_mode_isolates_from_env_and_os_default_data_dirs_bidirectionally() {
        let env = DataDirEnv {
            verdantor_data_dir: Some(OsString::from("player_env_data")),
            local_app_data: Some(OsString::from("player_local_app_data")),
            xdg_data_home: Some(OsString::from("player_xdg")),
            home: Some(OsString::from("player_home")),
        };

        // 基准模式未传 --data-dir 时完全忽略 VERDANTOR_DATA_DIR 与 OS 默认目录。
        assert_eq!(
            resolve_startup_data_paths_with(true, None, DataDirPlatform::Windows, &env).unwrap(),
            None
        );
        // 即使环境完全缺少 OS 变量，基准模式仍可无依赖运行。
        assert_eq!(
            resolve_startup_data_paths_with(
                true,
                None,
                DataDirPlatform::Windows,
                &DataDirEnv::default()
            )
            .unwrap(),
            None
        );
        // 基准模式若显式传空 --data-dir 仍必须诚实报错。
        assert!(
            resolve_startup_data_paths_with(
                true,
                Some(OsStr::new("  ")),
                DataDirPlatform::Windows,
                &env
            )
            .is_err()
        );
        // 交互模式正常遵守三级回落。
        assert_eq!(
            resolve_startup_data_paths_with(false, None, DataDirPlatform::Windows, &env).unwrap(),
            Some(PathBuf::from("player_env_data"))
        );
    }

    #[test]
    fn core_pack_discovery_works_independent_of_cwd_and_rejects_corrupt_packs() {
        let temp = TempDir::new("pack_discovery");
        let empty_cwd = temp.0.join("empty_cwd");
        fs::create_dir_all(&empty_cwd).unwrap();

        // 1. 模拟发行布局：<dist>/verdantor.exe + <dist>/packs/core
        let dist_dir = temp.0.join("dist");
        let dist_exe = dist_dir.join("verdantor.exe");
        let dist_pack = dist_dir.join("packs").join("core");
        write_minimal_textured_pack(&dist_pack);
        let (reg, warning) = load_base_content_from(None, Ok(&dist_exe), Some(&empty_cwd), &[])
            .expect("load dist core pack independent of cwd");
        assert!(warning.is_none());
        assert_eq!(reg.pack_dir(), Some(dist_pack.as_path()));
        let atlas = build_pbr_atlas(&reg, DEFAULT_MAX_TEXTURE_SIZE, None);
        assert!(atlas.stats.from_pack_dir);
        assert_eq!(atlas.stats.loaded_maps, 4);
        assert_eq!(atlas.stats.expected_maps, 4);

        // 2. 模拟 Linux FHS 发行布局：<prefix>/bin/verdantor + <prefix>/share/verdantor/packs/core
        let fhs_prefix = temp.0.join("fhs");
        let fhs_exe = fhs_prefix.join("bin").join("verdantor");
        let fhs_pack = fhs_prefix
            .join("share")
            .join("verdantor")
            .join("packs")
            .join("core");
        write_minimal_textured_pack(&fhs_pack);
        let (reg, warning) = load_base_content_from(None, Ok(&fhs_exe), Some(&empty_cwd), &[])
            .expect("load fhs core pack");
        assert!(warning.is_none());
        assert_eq!(reg.pack_dir(), Some(fhs_pack.as_path()));

        // 3. 模拟 macOS App Bundle 布局：<app>/Contents/MacOS/verdantor + <app>/Contents/Resources/packs/core
        let mac_contents = temp.0.join("Verdantor.app").join("Contents");
        let mac_exe = mac_contents.join("MacOS").join("verdantor");
        let mac_pack = mac_contents.join("Resources").join("packs").join("core");
        write_minimal_textured_pack(&mac_pack);
        let (reg, warning) = load_base_content_from(None, Ok(&mac_exe), Some(&empty_cwd), &[])
            .expect("load macOS bundle core pack");
        assert!(warning.is_none());
        assert_eq!(reg.pack_dir(), Some(mac_pack.as_path()));

        // 4. 模拟 Cargo 开发布局：<repo>/target/release/verdantor.exe + <repo>/packs/core
        //    即使存在 <repo>/target/packs/core 干扰目录也绝不得误选。
        let dev_repo = temp.0.join("dev_repo");
        let dev_exe = dev_repo
            .join("target")
            .join("release")
            .join("verdantor.exe");
        let dev_pack = dev_repo.join("packs").join("core");
        let target_decoy = dev_repo.join("target").join("packs").join("core");
        write_minimal_textured_pack(&dev_pack);
        fs::create_dir_all(&target_decoy).unwrap();
        fs::write(target_decoy.join("pack.toml"), "broken = [decoy").unwrap();
        let (reg, warning) = load_base_content_from(None, Ok(&dev_exe), Some(&empty_cwd), &[])
            .expect("load dev target/release core pack independent of cwd");
        assert!(warning.is_none());
        assert_eq!(reg.pack_dir(), Some(dev_pack.as_path()));
        let atlas = build_pbr_atlas(&reg, DEFAULT_MAX_TEXTURE_SIZE, None);
        assert!(atlas.stats.from_pack_dir);
        assert_eq!(atlas.stats.loaded_maps, 4);
        assert_eq!(atlas.stats.expected_maps, 4);

        // 4b. 模拟交叉目标构建布局：<repo>/target/<triple>/release/verdantor.exe
        let triple_exe = dev_repo
            .join("target")
            .join("x86_64-pc-windows-msvc")
            .join("release")
            .join("verdantor.exe");
        let (reg, warning) = load_base_content_from(None, Ok(&triple_exe), Some(&empty_cwd), &[])
            .expect("load target/<triple>/release core pack independent of cwd");
        assert!(warning.is_none());
        assert_eq!(reg.pack_dir(), Some(dev_pack.as_path()));

        // 5. 外部目录不存在时发出明确告警并回退内嵌核心包。
        let orphan_exe = temp.0.join("orphan").join("bin").join("verdantor.exe");
        let (builtin, warning) =
            load_base_content_from(None, Ok(&orphan_exe), Some(&empty_cwd), &[])
                .expect("missing external pack should warn and fall back to builtin");
        assert!(warning.is_some());
        assert_eq!(builtin.pack_dir(), None);

        // 6. CWD 兜底：二进制在外部路径但用户从包含 packs/core 的仓库根启动。
        let (cwd_reg, cwd_warning) =
            load_base_content_from(None, Ok(&orphan_exe), Some(&dev_repo), &[])
                .expect("cwd fallback should locate packs/core");
        assert!(cwd_warning.is_none());
        assert_eq!(cwd_reg.pack_dir(), Some(dev_pack.as_path()));

        // 7. 探测到的外部核心包目录存在但损坏时必须明确报错退出，绝不静默回退内嵌包。
        let corrupt_repo = temp.0.join("corrupt_repo");
        let corrupt_exe = corrupt_repo
            .join("target")
            .join("release")
            .join("verdantor.exe");
        let corrupt_pack = corrupt_repo.join("packs").join("core");
        fs::create_dir_all(&corrupt_pack).unwrap();
        fs::write(corrupt_pack.join("pack.toml"), "broken = [toml").unwrap();
        let err = load_base_content_from(None, Ok(&corrupt_exe), Some(&dev_repo), &[])
            .expect_err("corrupt discovered pack must fail instead of falling back");
        assert!(!err.is_empty());

        // 8. 显式 --pack 为空/空白/缺失/损坏均直接报错，绝不静默回退（且不依赖 current_exe）。
        assert!(load_base_content_from(Some(Path::new("")), Err("no exe"), None, &[]).is_err());
        assert!(load_base_content_from(Some(Path::new("   ")), Err("no exe"), None, &[]).is_err());
        assert!(
            load_base_content_from(Some(&temp.0.join("missing_pack")), Err("no exe"), None, &[])
                .is_err()
        );
        assert!(load_base_content_from(Some(&corrupt_pack), Err("no exe"), None, &[]).is_err());
        let (explicit_reg, explicit_warn) =
            load_base_content_from(Some(&dev_pack), Err("no exe"), None, &[])
                .expect("explicit --pack must succeed even when current_exe fails");
        assert!(explicit_warn.is_none());
        assert_eq!(explicit_reg.pack_dir(), Some(dev_pack.as_path()));

        // 9. 未传 --pack 且 current_exe() 失败时必须明确报错退出，绝不静默回退内嵌包。
        let exe_err = load_base_content_from(
            None,
            Err("simulated current_exe failure"),
            Some(&dev_repo),
            &[],
        )
        .expect_err("current_exe failure must propagate as error");
        assert!(exe_err.contains("simulated current_exe failure"));
    }

    #[test]
    fn core_pack_discovery_excludes_player_data_root_and_avoids_non_target_ancestor_walk() {
        let temp = TempDir::new("pack_scope_guard");
        let empty_cwd = temp.0.join("empty_cwd");
        fs::create_dir_all(&empty_cwd).unwrap();

        // 1. Linux $HOME/.local/bin/verdantor 不得把玩家可写 $HOME/.local/share/verdantor/packs/core 误作只读内置包。
        let fake_home = temp.0.join("home");
        let local_bin_exe = fake_home.join(".local").join("bin").join("verdantor");
        let player_data_root = fake_home.join(".local").join("share").join("verdantor");
        let player_packs_dir = player_data_root.join("packs");
        let player_core_pack = player_packs_dir.join("core");
        write_minimal_textured_pack(&player_core_pack);
        let linux_env = DataDirEnv {
            home: Some(fake_home.as_os_str().to_os_string()),
            ..DataDirEnv::default()
        };
        let excluded_linux = excluded_player_packs_dirs(DataDirPlatform::Linux, &linux_env, None);
        assert!(excluded_linux.contains(&player_packs_dir));
        let candidates = core_pack_candidates(
            Some(&local_bin_exe),
            Some(&player_core_pack),
            &excluded_linux,
        );
        assert!(
            !candidates
                .iter()
                .any(|c| path_is_within(c, &player_packs_dir)),
            "candidates must exclude player data root packs/: {candidates:?}"
        );
        // 即使玩家可写数据根内存在 packs/core，自动探测也必须跳过并回落内嵌包（绝不误读）。
        let (builtin, warning) = load_base_content_from(
            None,
            Ok(&local_bin_exe),
            Some(&player_data_root),
            &excluded_linux,
        )
        .expect("player data root packs/core must be excluded rather than loaded");
        assert!(warning.is_some());
        assert_eq!(builtin.pack_dir(), None);

        // 2. 非 Cargo `target/` 目录布局不得无条件上溯祖先目录，而应正确回落 <cwd>/packs/core。
        let custom_root = temp.0.join("workspace_like");
        let unrelated_ancestor_pack = custom_root.join("packs").join("core");
        write_minimal_textured_pack(&unrelated_ancestor_pack);
        let nested_non_target_exe = custom_root
            .join("custom_out")
            .join("bin")
            .join("verdantor.exe");
        let cwd_repo = temp.0.join("cwd_repo");
        let cwd_pack = cwd_repo.join("packs").join("core");
        write_minimal_textured_pack(&cwd_pack);
        let (reg, warning) =
            load_base_content_from(None, Ok(&nested_non_target_exe), Some(&cwd_repo), &[])
                .expect("non-target exe layout must fall back to cwd/packs/core");
        assert!(warning.is_none());
        assert_eq!(reg.pack_dir(), Some(cwd_pack.as_path()));

        // 若 CWD 为空且不在 `target/` 下，也不得误命中任意上层祖先里的 packs/core。
        let (builtin_non_target, non_target_warn) =
            load_base_content_from(None, Ok(&nested_non_target_exe), Some(&empty_cwd), &[])
                .expect("non-target exe layout with empty cwd must not walk arbitrary ancestors");
        assert!(non_target_warn.is_some());
        assert_eq!(builtin_non_target.pack_dir(), None);

        // 3. 相对路径 `--data-dir .` 以玩家数据根作为 cwd 启动外置无包程序时，同样必须排除玩家 packs/core。
        let orphan_exe = temp.0.join("orphan_rel").join("bin").join("verdantor.exe");
        let excluded_rel = excluded_player_packs_dirs(
            DataDirPlatform::Linux,
            &DataDirEnv::default(),
            Some(Path::new(".")),
        );
        let (builtin_rel, rel_warn) = load_base_content_from(
            None,
            Ok(&orphan_exe),
            Some(&player_data_root),
            &excluded_rel,
        )
        .expect("relative --data-dir . must exclude player data root packs/core");
        assert!(rel_warn.is_some());
        assert_eq!(builtin_rel.pack_dir(), None);

        // 4. 目录软链接/Junction 别名（含 packs/ 尚未创建时父目录为软链接）均不得绕过排除判定。
        let real_data_root = temp.0.join("real_player_root");
        let real_pack = real_data_root.join("packs").join("core");
        write_minimal_textured_pack(&real_pack);
        let link_data_root = temp.0.join("link_player_root");
        #[cfg(windows)]
        let linked = std::process::Command::new("cmd")
            .args([
                "/C",
                "mklink",
                "/J",
                link_data_root.to_str().unwrap(),
                real_data_root.to_str().unwrap(),
            ])
            .output()
            .expect("spawn cmd mklink /J")
            .status
            .success();
        #[cfg(unix)]
        let linked = std::os::unix::fs::symlink(&real_data_root, &link_data_root).is_ok();
        #[cfg(not(any(windows, unix)))]
        let linked = false;

        if linked {
            // 双向测试：排除表放软链接路径 vs 候选经软链接路径访问。
            let excluded_via_link = vec![link_data_root.join("packs")];
            let (builtin_via_link, warn_via_link) = load_base_content_from(
                None,
                Ok(&orphan_exe),
                Some(&real_data_root),
                &excluded_via_link,
            )
            .expect("symlinked excluded root must block real packs/core");
            assert!(warn_via_link.is_some());
            assert_eq!(builtin_via_link.pack_dir(), None);

            let excluded_via_real = vec![real_data_root.join("packs")];
            let (builtin_from_link, warn_from_link) = load_base_content_from(
                None,
                Ok(&orphan_exe),
                Some(&link_data_root),
                &excluded_via_real,
            )
            .expect("real excluded root must block symlinked packs/core");
            assert!(warn_from_link.is_some());
            assert_eq!(builtin_from_link.pack_dir(), None);

            // 验证 packs/ 尚未创建时，指向父目录的软链接与真实父目录仍归一化到同一路径。
            let uncreated_real = temp.0.join("real_empty_xdg");
            let uncreated_link = temp.0.join("link_empty_xdg");
            fs::create_dir_all(&uncreated_real).unwrap();
            #[cfg(windows)]
            let parent_linked = std::process::Command::new("cmd")
                .args([
                    "/C",
                    "mklink",
                    "/J",
                    uncreated_link.to_str().unwrap(),
                    uncreated_real.to_str().unwrap(),
                ])
                .output()
                .expect("spawn cmd mklink /J")
                .status
                .success();
            #[cfg(unix)]
            let parent_linked =
                std::os::unix::fs::symlink(&uncreated_real, &uncreated_link).is_ok();
            #[cfg(not(any(windows, unix)))]
            let parent_linked = false;
            if parent_linked {
                let norm_real =
                    normalize_for_compare(&uncreated_real.join("verdantor").join("packs"), None);
                let norm_link = normalize_for_compare(
                    &uncreated_link.join("verdantor").join("packs").join("core"),
                    None,
                );
                assert!(path_is_within(&norm_link, &norm_real));
                #[cfg(windows)]
                let _ = fs::remove_dir(&uncreated_link);
                #[cfg(unix)]
                let _ = fs::remove_file(&uncreated_link);
            }

            #[cfg(windows)]
            let _ = fs::remove_dir(&link_data_root);
            #[cfg(unix)]
            let _ = fs::remove_file(&link_data_root);
        }
    }
}
