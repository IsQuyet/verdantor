use std::env;
use std::ffi::{OsStr, OsString};
use std::fs::{self, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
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
const DEFAULT_XDG_DATA_DIRS: &str = "/usr/local/share:/usr/share";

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

/// 目标操作系统的数据目录与核心包约定（用于纯函数无污染单测）。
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

/// 参与玩家可写数据目录解析的环境变量快照（纯函数注入，避免单测修改进程全局环境）。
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

/// 参与只读内置核心包探测的运行时环境变量快照（严禁编译期 `env!()` 泄露本机路径）。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CorePackEnv {
    pub cargo_manifest_dir: Option<OsString>,
    pub xdg_data_dirs: Option<OsString>,
}

impl CorePackEnv {
    #[must_use]
    pub fn from_process() -> Self {
        Self {
            cargo_manifest_dir: env::var_os("CARGO_MANIFEST_DIR"),
            xdg_data_dirs: env::var_os("XDG_DATA_DIRS"),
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

fn push_unique(list: &mut Vec<PathBuf>, path: PathBuf) {
    if !list.contains(&path) {
        list.push(path);
    }
}

fn cargo_manifest_pack_candidates(env: &CorePackEnv) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(manifest) = env
        .cargo_manifest_dir
        .as_deref()
        .filter(|v| !is_blank_os(v))
    {
        let manifest_dir = PathBuf::from(manifest);
        push_unique(
            &mut candidates,
            manifest_dir.join(PACKS_SUBDIR).join(CORE_PACK_SUBDIR),
        );
        if let Some(repo_root) = manifest_dir.parent().and_then(Path::parent) {
            push_unique(
                &mut candidates,
                repo_root.join(PACKS_SUBDIR).join(CORE_PACK_SUBDIR),
            );
        }
    }
    candidates
}

fn is_absolute_for_platform(path: &Path, platform: DataDirPlatform) -> bool {
    match platform {
        DataDirPlatform::Linux | DataDirPlatform::MacOs => {
            path.as_os_str()
                .to_str()
                .is_some_and(|s| s.starts_with('/'))
                || path.is_absolute()
        }
        DataDirPlatform::Windows => path.is_absolute(),
    }
}

fn parse_xdg_data_dirs(raw: Option<&OsStr>) -> Vec<PathBuf> {
    let source = raw
        .filter(|v| !is_blank_os(v))
        .unwrap_or_else(|| OsStr::new(DEFAULT_XDG_DATA_DIRS));
    let mut dirs = Vec::new();

    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        for part in source.as_bytes().split(|&b| b == b':') {
            if part.is_empty() {
                continue;
            }
            let path = Path::new(OsStr::from_bytes(part));
            if is_absolute_for_platform(path, DataDirPlatform::Linux) {
                push_unique(&mut dirs, path.to_path_buf());
            }
        }
    }
    #[cfg(not(unix))]
    if let Some(text) = source.to_str() {
        for part in text.split(':') {
            if part.is_empty() {
                continue;
            }
            let path = Path::new(part);
            if is_absolute_for_platform(path, DataDirPlatform::Linux) {
                push_unique(&mut dirs, path.to_path_buf());
            }
        }
    }

    dirs
}

fn release_and_system_pack_candidates(
    platform: DataDirPlatform,
    exe_path: Option<&Path>,
    env: &CorePackEnv,
) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(exe_dir) = exe_path.and_then(Path::parent) {
        // Bevy 默认自包含发行布局（Windows / Linux Steam / tar.gz / AppImage）。
        push_unique(
            &mut candidates,
            exe_dir.join(PACKS_SUBDIR).join(CORE_PACK_SUBDIR),
        );
        // macOS App Bundle 布局：<app>/Contents/MacOS/<bin> -> <app>/Contents/Resources/packs/core。
        if platform == DataDirPlatform::MacOs
            && let Some(parent) = exe_dir.parent()
        {
            push_unique(
                &mut candidates,
                parent
                    .join("Resources")
                    .join(PACKS_SUBDIR)
                    .join(CORE_PACK_SUBDIR),
            );
        }
    }

    // Linux freedesktop.org XDG 系统级只读资产目录。
    if platform == DataDirPlatform::Linux {
        for base in parse_xdg_data_dirs(env.xdg_data_dirs.as_deref()) {
            push_unique(
                &mut candidates,
                base.join("verdantor")
                    .join(PACKS_SUBDIR)
                    .join(CORE_PACK_SUBDIR),
            );
        }
    }

    candidates
}

/// 按 Bevy + XDG 标准顺序枚举只读内置核心包候选路径（不含 `--pack`）：
/// 1. 运行时 `CARGO_MANIFEST_DIR`（开发期 `cargo run` / `cargo test`）；
/// 2. `<exe_dir>/packs/core`（macOS 追加 `<exe_dir>/../Resources/packs/core`）；
/// 3. Linux `XDG_DATA_DIRS`（默认 `/usr/local/share:/usr/share`，仅绝对路径）下 `<dir>/verdantor/packs/core`。
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "统一导出只读核心包标准候选枚举，当前由纯函数单测直接核验顺序"
    )
)]
#[must_use]
pub fn core_pack_candidates(
    platform: DataDirPlatform,
    exe_path: Option<&Path>,
    env: &CorePackEnv,
) -> Vec<PathBuf> {
    let mut candidates = cargo_manifest_pack_candidates(env);
    for candidate in release_and_system_pack_candidates(platform, exe_path, env) {
        push_unique(&mut candidates, candidate);
    }
    candidates
}

fn probe_first_existing(candidates: &[PathBuf]) -> Result<Option<PathBuf>, String> {
    for candidate in candidates {
        match fs::symlink_metadata(candidate) {
            Ok(_) => return Ok(Some(candidate.clone())),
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

/// 加载基础只读核心内容包（严格遵循 `--pack` > 运行时 `CARGO_MANIFEST_DIR` > 发行目录 > Linux `XDG_DATA_DIRS`）：
///
/// - 显式 `--pack` 为空、缺失或损坏时直接报错退出（不依赖 `current_exe()`）；
/// - 未命中 `CARGO_MANIFEST_DIR` 且 `current_exe()` 失败时明确报错退出，绝不静默回退内嵌包；
/// - 任意候选路径实际存在但损坏/非目录/缺清单时直接报错退出，绝不静默跳过或回退内嵌包；
/// - 仅在所有候选路径确实均不存在时，返回明确告警并回退编译期内嵌核心包。
pub fn load_base_content_from(
    pack_dir: Option<&Path>,
    platform: DataDirPlatform,
    exe_path: Result<&Path, &str>,
    env: &CorePackEnv,
) -> Result<(ContentRegistry, Option<String>), String> {
    if let Some(explicit) = pack_dir {
        if is_blank_os(explicit.as_os_str()) {
            return Err("--pack 不能为空或纯空白路径".to_owned());
        }
        return ContentRegistry::load_from_dir(explicit).map(|reg| (reg, None));
    }

    if let Some(found) = probe_first_existing(&cargo_manifest_pack_candidates(env))? {
        return ContentRegistry::load_from_dir(&found).map(|reg| (reg, None));
    }

    let resolved_exe = exe_path
        .map_err(|err| format!("无法获取当前可执行文件路径以定位内置核心包 packs/core: {err}"))?;
    let system_candidates = release_and_system_pack_candidates(platform, Some(resolved_exe), env);
    match probe_first_existing(&system_candidates)? {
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

/// 使用当前进程运行时环境加载只读基础核心内容包。
pub fn load_base_content(
    pack_dir: Option<&Path>,
) -> Result<(ContentRegistry, Option<String>), String> {
    if pack_dir.is_some() {
        return load_base_content_from(
            pack_dir,
            DataDirPlatform::CURRENT,
            Err("unused"),
            &CorePackEnv::default(),
        );
    }
    let pack_env = CorePackEnv::from_process();
    let exe_res = env::current_exe().map_err(|err| err.to_string());
    load_base_content_from(
        None,
        DataDirPlatform::CURRENT,
        exe_res.as_deref().map_err(String::as_str),
        &pack_env,
    )
}

#[cfg(test)]
mod tests {
    use image::{ImageBuffer, Luma, Rgb};

    use renderer::pbr_atlas::{DEFAULT_MAX_TEXTURE_SIZE, build_pbr_atlas};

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

        assert_eq!(
            resolve_data_root_with(
                Some(OsStr::new("cli_root")),
                DataDirPlatform::Windows,
                &full_env
            )
            .unwrap(),
            PathBuf::from("cli_root")
        );
        assert_eq!(
            resolve_data_root_with(None, DataDirPlatform::Windows, &full_env).unwrap(),
            PathBuf::from("env_root")
        );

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

        assert!(!paths.settings_path().exists());
        assert!(!paths.saves_dir().exists());
        assert!(!paths.diagnostics_dir().exists());
        assert!(!paths.logs_dir().exists());
        assert!(!paths.packs_dir().exists());
        assert!(fs::read_dir(&root).unwrap().next().is_none());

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

        assert_eq!(
            resolve_startup_data_paths_with(true, None, DataDirPlatform::Windows, &env).unwrap(),
            None
        );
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
        assert!(
            resolve_startup_data_paths_with(
                true,
                Some(OsStr::new("  ")),
                DataDirPlatform::Windows,
                &env
            )
            .is_err()
        );
        assert_eq!(
            resolve_startup_data_paths_with(false, None, DataDirPlatform::Windows, &env).unwrap(),
            Some(PathBuf::from("player_env_data"))
        );
    }

    #[test]
    fn core_pack_discovery_follows_bevy_and_xdg_standards_strictly() {
        let temp = TempDir::new("pack_standard");
        let empty_env = CorePackEnv::default();

        // 1. 发行自包含目录：<exe_dir>/packs/core（Windows / Linux 通用）。
        let dist_dir = temp.0.join("dist");
        let dist_exe = dist_dir.join("verdantor.exe");
        let dist_pack = dist_dir.join("packs").join("core");
        write_minimal_textured_pack(&dist_pack);
        let (reg, warning) =
            load_base_content_from(None, DataDirPlatform::Windows, Ok(&dist_exe), &empty_env)
                .expect("load dist core pack");
        assert!(warning.is_none());
        assert_eq!(reg.pack_dir(), Some(dist_pack.as_path()));
        let atlas = build_pbr_atlas(&reg, DEFAULT_MAX_TEXTURE_SIZE, None);
        assert!(atlas.stats.from_pack_dir);
        assert_eq!(atlas.stats.loaded_maps, 4);
        assert_eq!(atlas.stats.expected_maps, 4);

        // 2. macOS App Bundle 布局：<app>/Contents/MacOS/verdantor -> <app>/Contents/Resources/packs/core。
        let mac_contents = temp.0.join("Verdantor.app").join("Contents");
        let mac_exe = mac_contents.join("MacOS").join("verdantor");
        let mac_pack = mac_contents.join("Resources").join("packs").join("core");
        write_minimal_textured_pack(&mac_pack);
        let (reg, warning) =
            load_base_content_from(None, DataDirPlatform::MacOs, Ok(&mac_exe), &empty_env)
                .expect("load macOS bundle core pack");
        assert!(warning.is_none());
        assert_eq!(reg.pack_dir(), Some(mac_pack.as_path()));

        // 3. 开发期 Cargo 运行时环境：CARGO_MANIFEST_DIR 定位 <manifest>/packs/core 与 <manifest>/../../packs/core。
        let repo = temp.0.join("repo");
        let crate_dir = repo.join("crates").join("client");
        fs::create_dir_all(&crate_dir).unwrap();
        let repo_pack = repo.join("packs").join("core");
        write_minimal_textured_pack(&repo_pack);
        let dev_env = CorePackEnv {
            cargo_manifest_dir: Some(crate_dir.as_os_str().to_os_string()),
            xdg_data_dirs: None,
        };
        let (reg, warning) = load_base_content_from(
            None,
            DataDirPlatform::Windows,
            Err("unused when CARGO_MANIFEST_DIR hits"),
            &dev_env,
        )
        .expect(
            "CARGO_MANIFEST_DIR must locate workspace packs/core without relying on current_exe",
        );
        assert!(warning.is_none());
        assert_eq!(reg.pack_dir(), Some(repo_pack.as_path()));

        // <manifest>/packs/core 优先于 <manifest>/../../packs/core。
        let local_pack = crate_dir.join("packs").join("core");
        write_minimal_textured_pack(&local_pack);
        let (reg_local, warning) =
            load_base_content_from(None, DataDirPlatform::Windows, Err("unused"), &dev_env)
                .expect("manifest-local packs/core takes precedence");
        assert!(warning.is_none());
        assert_eq!(reg_local.pack_dir(), Some(local_pack.as_path()));

        // 4. Linux XDG_DATA_DIRS 默认与自定义（按 `:` 切分并按 XDG 规范过滤相对/空项）。
        let linux_exe = Path::new("/opt/verdantor/verdantor");
        let default_linux =
            core_pack_candidates(DataDirPlatform::Linux, Some(linux_exe), &empty_env);
        assert_eq!(
            default_linux,
            vec![
                PathBuf::from("/opt/verdantor/packs/core"),
                PathBuf::from("/usr/local/share/verdantor/packs/core"),
                PathBuf::from("/usr/share/verdantor/packs/core"),
            ]
        );
        let custom_xdg_env = CorePackEnv {
            cargo_manifest_dir: None,
            xdg_data_dirs: Some(OsString::from("relative/share::/opt/share:/srv/share/")),
        };
        let custom_linux =
            core_pack_candidates(DataDirPlatform::Linux, Some(linux_exe), &custom_xdg_env);
        assert_eq!(
            custom_linux,
            vec![
                PathBuf::from("/opt/verdantor/packs/core"),
                PathBuf::from("/opt/share/verdantor/packs/core"),
                PathBuf::from("/srv/share/verdantor/packs/core"),
            ]
        );
        let only_relative_env = CorePackEnv {
            cargo_manifest_dir: None,
            xdg_data_dirs: Some(OsString::from("rel1:./rel2::")),
        };
        let rel_filtered =
            core_pack_candidates(DataDirPlatform::Linux, Some(linux_exe), &only_relative_env);
        assert_eq!(
            rel_filtered,
            vec![PathBuf::from("/opt/verdantor/packs/core")]
        );

        // 非 Linux 平台不读取 XDG_DATA_DIRS，且不附加 macOS Resources 之外的推测路径。
        let win_candidates =
            core_pack_candidates(DataDirPlatform::Windows, Some(linux_exe), &custom_xdg_env);
        assert_eq!(
            win_candidates,
            vec![PathBuf::from("/opt/verdantor/packs/core")]
        );
        let mac_candidates =
            core_pack_candidates(DataDirPlatform::MacOs, Some(linux_exe), &custom_xdg_env);
        assert_eq!(
            mac_candidates,
            vec![
                PathBuf::from("/opt/verdantor/packs/core"),
                PathBuf::from("/opt/Resources/packs/core"),
            ]
        );

        #[cfg(unix)]
        {
            let xdg_a = temp.0.join("xdg_a");
            let xdg_pack = xdg_a.join("verdantor").join("packs").join("core");
            write_minimal_textured_pack(&xdg_pack);
            let env_unix = CorePackEnv {
                cargo_manifest_dir: None,
                xdg_data_dirs: Some(OsString::from(format!(
                    "rel/ignored::{}",
                    xdg_a.to_str().unwrap()
                ))),
            };
            let orphan_exe = temp.0.join("orphan").join("verdantor");
            let (xdg_reg, xdg_warn) =
                load_base_content_from(None, DataDirPlatform::Linux, Ok(&orphan_exe), &env_unix)
                    .expect("load core pack from XDG_DATA_DIRS");
            assert!(xdg_warn.is_none());
            assert_eq!(xdg_reg.pack_dir(), Some(xdg_pack.as_path()));
        }

        // 5. 全部候选缺失时输出清晰告警并回退内嵌核心包。
        let orphan_exe = temp.0.join("orphan").join("bin").join("verdantor.exe");
        let (builtin, warning) =
            load_base_content_from(None, DataDirPlatform::Windows, Ok(&orphan_exe), &empty_env)
                .expect("missing external pack should warn and fall back to builtin");
        assert!(warning.is_some());
        assert_eq!(builtin.pack_dir(), None);

        // 6. 命中已存在但损坏的外部核心包目录时明确报错退出，绝不静默跳过或回退内嵌包。
        let corrupt_dir = temp.0.join("corrupt_dist");
        let corrupt_exe = corrupt_dir.join("verdantor.exe");
        let corrupt_pack = corrupt_dir.join("packs").join("core");
        fs::create_dir_all(&corrupt_pack).unwrap();
        fs::write(corrupt_pack.join("pack.toml"), "broken = [toml").unwrap();
        let err =
            load_base_content_from(None, DataDirPlatform::Windows, Ok(&corrupt_exe), &empty_env)
                .expect_err("corrupt discovered pack must fail instead of falling back");
        assert!(!err.is_empty());

        // 7. 显式 --pack 为空/空白/缺失/损坏均直接报错，且不依赖 current_exe。
        assert!(
            load_base_content_from(
                Some(Path::new("")),
                DataDirPlatform::Windows,
                Err("no exe"),
                &empty_env
            )
            .is_err()
        );
        assert!(
            load_base_content_from(
                Some(Path::new("   ")),
                DataDirPlatform::Windows,
                Err("no exe"),
                &empty_env
            )
            .is_err()
        );
        assert!(
            load_base_content_from(
                Some(&temp.0.join("missing_pack")),
                DataDirPlatform::Windows,
                Err("no exe"),
                &empty_env
            )
            .is_err()
        );
        assert!(
            load_base_content_from(
                Some(&corrupt_pack),
                DataDirPlatform::Windows,
                Err("no exe"),
                &empty_env
            )
            .is_err()
        );
        let (explicit_reg, explicit_warn) = load_base_content_from(
            Some(&dist_pack),
            DataDirPlatform::Windows,
            Err("no exe"),
            &empty_env,
        )
        .expect("explicit --pack must succeed even when current_exe fails");
        assert!(explicit_warn.is_none());
        assert_eq!(explicit_reg.pack_dir(), Some(dist_pack.as_path()));

        // 8. 未传 --pack、未命中 CARGO_MANIFEST_DIR 且 current_exe() 失败时必须明确报错退出。
        let exe_err = load_base_content_from(
            None,
            DataDirPlatform::Windows,
            Err("simulated current_exe failure"),
            &empty_env,
        )
        .expect_err("current_exe failure must propagate as error");
        assert!(exe_err.contains("simulated current_exe failure"));
    }
}
