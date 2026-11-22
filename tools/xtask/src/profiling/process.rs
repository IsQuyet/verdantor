use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Command, ExitStatus, Stdio},
    thread,
    time::{Duration, Instant},
};

use process_wrap::std::{ChildWrapper, CommandWrap};
use serde::Serialize;

use crate::error::TaskError;

use super::{cli::Options, limits};

#[derive(Clone, Serialize)]
pub(super) struct Budget {
    root: PathBuf,
    max_bytes: u64,
    min_free_bytes: u64,
}

impl Budget {
    pub fn new(root: &Path, options: &Options) -> Self {
        Self {
            root: root.into(),
            max_bytes: options.max_bytes,
            min_free_bytes: options.min_free_bytes,
        }
    }

    pub fn check(&self) -> Result<(), TaskError> {
        let used = directory_bytes(&self.root)?;
        if used > self.max_bytes {
            return Err(TaskError::Profiling(format!(
                "产物容量 {used} 超过 --max-bytes {}",
                self.max_bytes
            )));
        }
        let free = fs2::available_space(&self.root).map_err(TaskError::Io)?;
        if free < self.min_free_bytes {
            return Err(TaskError::Profiling(format!(
                "磁盘剩余 {free} 低于 --min-free-bytes {}",
                self.min_free_bytes
            )));
        }
        Ok(())
    }
}

fn directory_bytes(root: &Path) -> Result<u64, TaskError> {
    let mut bytes = 0_u64;
    for entry in fs::read_dir(root).map_err(TaskError::Io)? {
        let entry = entry.map_err(TaskError::Io)?;
        let metadata = entry.metadata().map_err(TaskError::Io)?;
        let size = if metadata.is_dir() {
            directory_bytes(&entry.path())?
        } else {
            metadata.len()
        };
        bytes = bytes
            .checked_add(size)
            .ok_or_else(|| TaskError::Profiling("产物容量计数溢出".into()))?;
    }
    Ok(bytes)
}

pub(super) struct ManagedChild {
    child: Box<dyn ChildWrapper>,
    label: String,
    status: Option<ExitStatus>,
}

impl ManagedChild {
    pub fn spawn(command: &mut Command, root: &Path, label: &str) -> Result<Self, TaskError> {
        let stdout = create(&root.join(format!("{label}.stdout.log")))?;
        let stderr = create(&root.join(format!("{label}.stderr.log")))?;
        write_json(
            &root.join(format!("{label}.command.json")),
            &CommandRecord::new(command),
        )?;
        // 直接连接文件描述符，OS 持续排空两条输出通道，避免等待退出时管道背压。
        command.stdin(Stdio::null()).stdout(stdout).stderr(stderr);
        let program = command.get_program().to_owned();
        let owned = std::mem::replace(command, Command::new(&program));
        let mut wrapped = CommandWrap::from(owned);
        // 由安全平台适配器控制整棵进程树，超时时连同 Cargo 启动的 rustc 一起清理。
        #[cfg(windows)]
        wrapped.wrap(process_wrap::std::JobObject);
        #[cfg(unix)]
        wrapped.wrap(process_wrap::std::ProcessGroup::leader());
        let child = wrapped
            .spawn()
            .map_err(|source| TaskError::StartCommand { program, source })?;
        Ok(Self {
            child,
            label: label.into(),
            status: None,
        })
    }

    pub fn id(&self) -> u32 {
        self.child.id()
    }

    pub fn poll(&mut self) -> Result<Option<ExitStatus>, TaskError> {
        if self.status.is_none() {
            self.status = self.child.try_wait().map_err(TaskError::Io)?;
        }
        Ok(self.status)
    }

    pub fn wait(&mut self, timeout: Duration, budget: &Budget) -> Result<ExitStatus, TaskError> {
        let started = Instant::now();
        loop {
            budget.check()?;
            if let Some(status) = self.poll()? {
                self.stop()?;
                return Ok(status);
            }
            if started.elapsed() >= timeout {
                self.stop()?;
                return Err(TaskError::Profiling(format!(
                    "{} 超时（{}秒），已终止并回收本次子进程",
                    self.label,
                    timeout.as_secs()
                )));
            }
            thread::sleep(limits::POLL);
        }
    }

    pub fn stop(&mut self) -> Result<(), TaskError> {
        let status = self.poll()?;
        // 根进程结束后仍可能有子孙进程，清理边界是本次拥有的整棵树。
        if let Err(error) = self.child.start_kill() {
            #[cfg(unix)]
            if error.raw_os_error() == Some(libc::ESRCH) {
                self.status = Some(self.child.wait().map_err(TaskError::Io)?);
                return Ok(());
            }
            return Err(TaskError::Io(error));
        }
        let reaped = self.child.wait().map_err(TaskError::Io)?;
        self.status = Some(status.unwrap_or(reaped));
        Ok(())
    }
}

impl Drop for ManagedChild {
    fn drop(&mut self) {
        if let Err(error) = self.stop() {
            eprintln!("清理 {} 子进程失败：{error}", self.label);
        }
    }
}

#[derive(Serialize)]
struct CommandRecord {
    program: String,
    args: Vec<String>,
    cwd: Option<PathBuf>,
    environment: Vec<(String, Option<String>)>,
}

impl CommandRecord {
    fn new(command: &Command) -> Self {
        Self {
            program: command.get_program().to_string_lossy().into_owned(),
            args: command
                .get_args()
                .map(|arg| arg.to_string_lossy().into_owned())
                .collect(),
            cwd: command.get_current_dir().map(Path::to_path_buf),
            environment: command
                .get_envs()
                .map(|(key, value)| {
                    (
                        key.to_string_lossy().into_owned(),
                        value.map(|value| value.to_string_lossy().into_owned()),
                    )
                })
                .collect(),
        }
    }
}

pub(super) fn execute(
    command: &mut Command,
    root: &Path,
    label: &str,
    timeout: Duration,
    budget: &Budget,
) -> Result<ExitStatus, TaskError> {
    ManagedChild::spawn(command, root, label)?.wait(timeout, budget)
}

pub(super) fn query(
    command: &mut Command,
    root: &Path,
    label: &str,
    timeout: Duration,
    budget: &Budget,
) -> Result<String, TaskError> {
    let status = execute(command, root, label, timeout, budget)?;
    if !status.success() {
        return Err(TaskError::CommandFailed {
            command: label.into(),
            status,
        });
    }
    read_text(
        &root.join(format!("{label}.stdout.log")),
        limits::QUERY_BYTES,
    )
}

pub(super) fn read_text(path: &Path, max_bytes: u64) -> Result<String, TaskError> {
    let mut file = File::open(path).map_err(TaskError::Io)?;
    if file.metadata().map_err(TaskError::Io)?.len() > max_bytes {
        return Err(TaskError::Profiling(format!(
            "{} 超过读取上限 {max_bytes}",
            path.display()
        )));
    }
    let mut text = String::new();
    file.read_to_string(&mut text).map_err(TaskError::Io)?;
    Ok(text)
}

pub(super) fn create(path: &Path) -> Result<File, TaskError> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(TaskError::Io)
}

pub(super) fn write_json(path: &Path, value: &impl Serialize) -> Result<(), TaskError> {
    let mut file = create(path)?;
    serde_json::to_writer_pretty(&mut file, value).map_err(TaskError::Json)?;
    file.write_all(b"\n").map_err(TaskError::Io)?;
    file.sync_all().map_err(TaskError::Io)
}

pub(super) fn hash(path: &Path) -> Result<String, TaskError> {
    let mut file = File::open(path).map_err(TaskError::Io)?;
    let mut hasher = blake3::Hasher::new();
    let mut buffer = [0_u8; 16_384];
    loop {
        let count = file.read(&mut buffer).map_err(TaskError::Io)?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(hasher.finalize().to_hex().to_string())
}

#[cfg(test)]
mod tests {
    use super::super::cli;
    use super::*;

    fn fixture() -> (tempfile::TempDir, Budget) {
        let root = tempfile::tempdir().unwrap();
        let options = cli::parse(&["doctor".into()]).unwrap().unwrap();
        let budget = Budget::new(root.path(), &options);
        (root, budget)
    }

    // 超时必须回收本次子进程，之后可观察到退出状态。
    #[test]
    fn timeout_reaps_the_owned_child() {
        let (root, budget) = fixture();
        #[cfg(windows)]
        let mut command = {
            let mut command = Command::new("cmd.exe");
            command.args(["/C", "ping -n 20 127.0.0.1 >nul"]);
            command
        };
        #[cfg(not(windows))]
        let mut command = {
            let mut command = Command::new("sleep");
            command.arg("20");
            command
        };
        let mut child = ManagedChild::spawn(&mut command, root.path(), "timeout").unwrap();
        assert!(child.wait(Duration::from_millis(10), &budget).is_err());
        assert!(child.poll().unwrap().is_some());
    }

    // 已有产物保持原样，不被重用或覆写。
    #[test]
    fn files_are_created_exclusively() {
        let (root, _) = fixture();
        let path = root.path().join("existing");
        fs::write(&path, b"original").unwrap();
        assert!(create(&path).is_err());
        assert_eq!(fs::read(path).unwrap(), b"original");
    }

    // 容量与磁盘保留量具有独立的失败判断。
    #[test]
    fn capacity_and_free_disk_budgets_are_independent() {
        let (root, mut budget) = fixture();
        fs::write(root.path().join("large"), [0; 32]).unwrap();
        budget.max_bytes = 16;
        assert!(budget.check().unwrap_err().to_string().contains("产物容量"));
        budget.max_bytes = 1024;
        budget.min_free_bytes = u64::MAX;
        assert!(budget.check().unwrap_err().to_string().contains("磁盘剩余"));
    }
}
