use std::env;
use std::ffi::{OsStr, OsString};
use std::fs::{self, File, OpenOptions};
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
const LOGS_SUBDIR: &str = "logs";
const PACKS_SUBDIR: &str = "packs";

static WRITE_PROBE_SEQ: AtomicU64 = AtomicU64::new(1);

/// 客户端统一本地游戏数据目录契约（开发态与发行态单一规则，零 `./saves` 隐式回退）。
///
/// 平级子结构均按需懒创建：
/// - `<root>/settings.toml`：跨存档全局用户设置
/// - `<root>/saves/`：纯粹的世界存档目录
/// - `<root>/diagnostics/`：手动 `F9`/`F10` 诊断、崩溃 `crash-*.toml` 与 `auto-freeze/` 自动冻结留证
/// - `<root>/logs/`：客户端运行日志目录（启动轮转 `latest.log` 与 `verdantor.1..5.log`）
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

    /// 解析并校验玩家客户端本地数据根目录（`--data-dir` > 非空 `VERDANTOR_DATA_DIR` > OS 标准应用数据目录）。
    pub fn resolve_for_startup(cli_override: Option<&Path>) -> Result<Self, String> {
        let env = DataDirEnv::from_process();
        let root = resolve_data_root_with(
            cli_override.map(Path::as_os_str),
            DataDirPlatform::CURRENT,
            &env,
        )?;
        validate_data_root(&root)?;
        Ok(Self::from_root(root))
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

    #[must_use]
    pub fn logs_dir(&self) -> PathBuf {
        self.root.join(LOGS_SUBDIR)
    }

    /// 获取数据根目录的进程级排他锁；文件句柄存活期间锁由操作系统持有。
    pub fn lock_instance(&self) -> Result<File, String> {
        let lock_path = self.root.join(".instance.lock");
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|err| format!("无法打开客户端实例锁文件: {err}"))?;
        file.try_lock().map_err(|err| match err {
            std::fs::TryLockError::WouldBlock => {
                "此数据目录已被另一个 Verdantor 客户端使用；请使用独立的 --data-dir 启动第二个客户端".to_owned()
            }
            std::fs::TryLockError::Error(err) => format!("无法取得客户端实例锁: {err}"),
        })?;
        Ok(file)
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
    fn instance_lock_excludes_same_root_allows_other_roots_and_releases_after_process_exit() {
        const CHILD_ROOT_ENV: &str = "VERDANTOR_TEST_INSTANCE_LOCK_CHILD_ROOT";
        const CHILD_OTHER_ROOT_ENV: &str = "VERDANTOR_TEST_INSTANCE_LOCK_CHILD_OTHER_ROOT";
        const CHILD_READY_ENV: &str = "VERDANTOR_TEST_INSTANCE_LOCK_CHILD_READY";
        const CHILD_RELEASE_ENV: &str = "VERDANTOR_TEST_INSTANCE_LOCK_CHILD_RELEASE";
        if let Some(root) = env::var_os(CHILD_ROOT_ENV) {
            let root = LocalDataPaths::from_root(PathBuf::from(root));
            let root_error = root
                .lock_instance()
                .expect_err("different process must be excluded from held root");
            assert!(
                root_error.contains("--data-dir"),
                "unexpected error: {root_error}"
            );

            let other_root = LocalDataPaths::from_root(PathBuf::from(
                env::var_os(CHILD_OTHER_ROOT_ENV).expect("child other root"),
            ));
            let _other_lock = other_root
                .lock_instance()
                .expect("different process may lock an independent root");
            let ready = PathBuf::from(env::var_os(CHILD_READY_ENV).expect("child ready path"));
            fs::write(&ready, b"child acquired independent root")
                .expect("publish child lock evidence");
            println!("INSTANCE_LOCK_CHILD_EXECUTED: same-root rejected; independent-root acquired");
            use std::io::Write as _;
            std::io::stdout().flush().expect("flush child evidence");

            let release =
                PathBuf::from(env::var_os(CHILD_RELEASE_ENV).expect("child release path"));
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while !release.exists() {
                assert!(
                    std::time::Instant::now() < deadline,
                    "parent did not release child"
                );
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            // 模拟异常退出，不运行析构；由进程终止关闭内核锁句柄。
            std::process::exit(0);
        }

        let temp = TempDir::new("instance_lock");
        let first_root = temp.0.join("first");
        let second_root = temp.0.join("second");
        fs::create_dir_all(&first_root).expect("create first root");
        fs::create_dir_all(&second_root).expect("create second root");
        let first_paths = LocalDataPaths::from_root(first_root.clone());
        let second_paths = LocalDataPaths::from_root(second_root.clone());
        let first_lock = first_paths
            .lock_instance()
            .expect("parent locks first root");

        let ready = temp.0.join("child.ready");
        let release = temp.0.join("child.release");
        let child_test_name = "data_paths::tests::instance_lock_excludes_same_root_allows_other_roots_and_releases_after_process_exit";
        let mut child =
            std::process::Command::new(std::env::current_exe().expect("test executable"))
                .arg("--exact")
                .arg(child_test_name)
                .arg("--nocapture")
                .env(CHILD_ROOT_ENV, &first_root)
                .env(CHILD_OTHER_ROOT_ENV, &second_root)
                .env(CHILD_READY_ENV, &ready)
                .env(CHILD_RELEASE_ENV, &release)
                .stdout(std::process::Stdio::piped())
                .spawn()
                .expect("launch lock contender process");

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !ready.exists() {
            if let Some(status) = child.try_wait().expect("check child status") {
                panic!("child exited before publishing evidence: {status}");
            }
            assert!(
                std::time::Instant::now() < deadline,
                "child did not publish readiness evidence"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(
            second_paths.lock_instance().is_err(),
            "parent must be excluded while child holds independent root"
        );
        fs::write(&release, b"release").expect("release child process");
        let output = child
            .wait_with_output()
            .expect("wait for lock contender process");
        assert!(
            output.status.success(),
            "child process failed: {}",
            output.status
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            stdout.contains(
                "INSTANCE_LOCK_CHILD_EXECUTED: same-root rejected; independent-root acquired"
            ),
            "child execution evidence missing; stdout was: {stdout}"
        );
        print!("{stdout}");
        assert!(
            first_root.join(".instance.lock").exists(),
            "lock file remains after child exit"
        );

        drop(first_lock);
        let first_reopened = first_paths
            .lock_instance()
            .expect("parent can reacquire first root after holder release");
        drop(first_reopened);
        let second_reopened = second_paths
            .lock_instance()
            .expect("parent can reacquire second root after child exits without destructors");
        drop(second_reopened);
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
}
