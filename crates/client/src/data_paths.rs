use std::env;
use std::ffi::{OsStr, OsString};
use std::fs::{self, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use bevy::prelude::Resource;
pub use renderer::core_pack::{OsPlatform as DataDirPlatform, is_blank_os, load_base_content};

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

#[cfg(test)]
mod tests {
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
}
