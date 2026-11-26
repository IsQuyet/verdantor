use std::{
    fs,
    path::{Path, PathBuf},
    process::{Child, Command, Output},
    sync::{Mutex, MutexGuard, OnceLock},
    time::Duration,
};

use serde_json::Value;

use crate::support::process_watchdog;

struct CompiledFixture {
    _directory: tempfile::TempDir,
    executable: PathBuf,
}

pub(super) fn fixture_executable() -> &'static Path {
    static FIXTURE: OnceLock<CompiledFixture> = OnceLock::new();
    &FIXTURE
        .get_or_init(|| {
            let directory = tempfile::tempdir().unwrap();
            let executable = directory
                .path()
                .join(format!("fixture{}", std::env::consts::EXE_SUFFIX));
            let status = Command::new("rustc")
                .arg("--edition=2024")
                .arg("-Cdebuginfo=0")
                .arg(
                    Path::new(env!("CARGO_MANIFEST_DIR"))
                        .join("tests/fixtures/profiling_process.rs"),
                )
                .arg("-o")
                .arg(&executable)
                .status()
                .unwrap();
            assert!(status.success(), "标准库子进程夹具应独立编译成功");
            CompiledFixture {
                _directory: directory,
                executable,
            }
        })
        .executable
}

pub(super) struct Fixture {
    pub(super) directory: tempfile::TempDir,
    pub(super) tools: PathBuf,
    pub(super) output: PathBuf,
}

pub(super) struct ExistingApplication(pub(super) Child);

impl Drop for ExistingApplication {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

// 工作流包含多个真实OS进程；串行夹具避免调度拥塞干扰一秒级超时场景。
pub(super) fn workflow_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl Fixture {
    pub(super) fn new(mode: &str) -> Self {
        let directory = tempfile::tempdir().unwrap();
        let tools = directory.path().join("tools");
        fs::create_dir_all(tools.join("sys/tracy/common")).unwrap();
        fs::create_dir_all(tools.join("bevy")).unwrap();
        fs::create_dir_all(tools.join("client")).unwrap();
        fs::write(tools.join("mode"), mode).unwrap();
        fs::write(tools.join("client/source.rs"), "source A").unwrap();
        fs::write(tools.join("sys/Cargo.toml"), "").unwrap();
        fs::write(
            tools.join("sys/tracy/common/TracyVersion.hpp"),
            "constexpr int Major = 2;\nconstexpr int Minor = 3;\nconstexpr int Patch = 4;",
        )
        .unwrap();
        fs::write(
            tools.join("bevy/Cargo.toml"),
            "[features]\ntrace = ['bevy_new?/trace']",
        )
        .unwrap();
        for name in ["cargo", "rustc", "git", "app", "capture", "export"] {
            fs::copy(fixture_executable(), executable(&tools, name)).unwrap();
        }
        let output = directory.path().join("capture-output");
        Self {
            directory,
            tools,
            output,
        }
    }

    pub(super) fn run(&self, extra: &[&str]) -> Output {
        self.run_with_log_filter(extra, None)
    }

    pub(super) fn run_with_log_filter(&self, extra: &[&str], filter: Option<&str>) -> Output {
        let _guard = workflow_lock();
        let mut paths = vec![self.tools.clone()];
        paths.extend(std::env::split_paths(
            &std::env::var_os("PATH").unwrap_or_default(),
        ));
        let mut command = Command::new(env!("CARGO_BIN_EXE_xtask"));
        command.env_remove("RUST_LOG").env(
            "XTASK_FIXTURE_UNRELATED_SECRET",
            "do-not-archive-this-fixture-secret",
        );
        if let Some(filter) = filter {
            command.env("RUST_LOG", filter);
        }
        command
            .env("PATH", std::env::join_paths(paths).unwrap())
            .args(["profile", "run", "--output"])
            .arg(&self.output)
            .arg("--capture-tool")
            .arg(executable(&self.tools, "capture"))
            .arg("--csvexport-tool")
            .arg(executable(&self.tools, "export"))
            .args([
                "--connect-seconds",
                "1",
                "--run-seconds",
                "1",
                "--finish-seconds",
                "1",
                "--build-seconds",
                "5",
                "--min-free-bytes",
                "1",
            ])
            .args(extra);
        process_watchdog::Running::spawn(&mut command, "xtask profile run")
            .unwrap_or_else(|error| panic!("failed to start profiling CLI watchdog: {error}"))
            .finish(Duration::from_mins(2))
            .unwrap_or_else(|error| panic!("profiling CLI watchdog failed: {error}"))
    }

    pub(super) fn report(&self) -> Value {
        serde_json::from_slice(&fs::read(self.output.join("report.json")).unwrap()).unwrap()
    }

    pub(super) fn assert_logs(&self) {
        assert!(self.output.join("collector.stdout.log").is_file());
        assert!(self.output.join("collector.stderr.log").is_file());
        assert!(self.output.join("application.stdout.log").is_file());
        assert!(self.output.join("application.stderr.log").is_file());
    }
}

pub(super) fn executable(root: &Path, name: &str) -> PathBuf {
    root.join(format!("{name}{}", std::env::consts::EXE_SUFFIX))
}
