use std::{
    fs::{self, File},
    io,
    process::{Command, ExitStatus, Output, Stdio},
    thread,
    time::{Duration, Instant},
};

use process_wrap::std::{ChildWrapper, CommandWrap};

const CLEANUP_TIMEOUT: Duration = Duration::from_secs(10);
const POLL_INTERVAL: Duration = Duration::from_millis(10);

pub(crate) struct Running {
    child: Box<dyn ChildWrapper>,
    command: String,
    stage: String,
    directory: tempfile::TempDir,
    finished: bool,
}

impl Running {
    pub(crate) fn spawn(command: &mut Command, stage: impl Into<String>) -> io::Result<Self> {
        let directory = tempfile::tempdir()?;
        let stdout = File::create(directory.path().join("stdout"))?;
        let stderr = File::create(directory.path().join("stderr"))?;
        command.stdin(Stdio::null()).stdout(stdout).stderr(stderr);
        let description = format!("{command:?}");
        let program = command.get_program().to_owned();
        let owned = std::mem::replace(command, Command::new(program));
        let mut wrapped = CommandWrap::from(owned);
        #[cfg(windows)]
        wrapped.wrap(process_wrap::std::JobObject);
        #[cfg(unix)]
        wrapped.wrap(process_wrap::std::ProcessGroup::leader());
        let child = wrapped.spawn()?;
        Ok(Self {
            child,
            command: description,
            stage: stage.into(),
            directory,
            finished: false,
        })
    }

    pub(crate) fn finish(mut self, timeout: Duration) -> Result<Output, String> {
        let deadline = Instant::now() + timeout;
        let status = loop {
            if let Some(status) = self.try_wait().map_err(|error| self.failure(&error))? {
                break status;
            }
            if Instant::now() >= deadline {
                let cleanup = self.stop_tree();
                let (stdout, stderr) = self.read_output();
                let cleanup_message = match cleanup {
                    Ok(()) => {
                        self.finished = true;
                        "owned process tree stopped".to_owned()
                    }
                    Err(error) => format!("owned process tree cleanup failed: {error}"),
                };
                return Err(format!(
                    "{} timed out after {timeout:?}; command: {}; stdout: {}; stderr: {}; cleanup: {cleanup_message}",
                    self.stage,
                    self.command,
                    String::from_utf8_lossy(&stdout),
                    String::from_utf8_lossy(&stderr)
                ));
            }
            thread::sleep(POLL_INTERVAL);
        };

        let cleanup = self.stop_tree();
        let output = self.output(status);
        cleanup.map_err(|error| {
            format!(
                "{} could not clean up owned process tree; command: {}; stdout: {}; stderr: {}; error: {error}",
                self.stage,
                self.command,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            )
        })?;
        self.finished = true;
        Ok(output)
    }

    pub(crate) fn terminate_root(&mut self, timeout: Duration) -> Result<ExitStatus, String> {
        if let Some(status) = self.try_wait().map_err(|error| self.failure(&error))? {
            return Ok(status);
        }
        // 测试要模拟父 CLI 中断后外部发送继续完成；仅终止根进程，保留外层整树所有权供 finish/Drop 回收。
        if let Err(error) = self.child.inner_mut().start_kill() {
            if let Some(status) = self
                .try_wait()
                .map_err(|wait_error| self.failure(&wait_error))?
            {
                return Ok(status);
            }
            return Err(self.failure(&error));
        }
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(status) = self.try_wait().map_err(|error| self.failure(&error))? {
                return Ok(status);
            }
            if Instant::now() >= deadline {
                let (stdout, stderr) = self.read_output();
                return Err(format!(
                    "{} root did not exit within {timeout:?}; command: {}; stdout: {}; stderr: {}",
                    self.stage,
                    self.command,
                    String::from_utf8_lossy(&stdout),
                    String::from_utf8_lossy(&stderr)
                ));
            }
            thread::sleep(POLL_INTERVAL);
        }
    }

    fn output(&self, status: ExitStatus) -> Output {
        let (stdout, stderr) = self.read_output();
        Output {
            status,
            stdout,
            stderr,
        }
    }

    fn read_output(&self) -> (Vec<u8>, Vec<u8>) {
        let stdout = fs::read(self.directory.path().join("stdout"))
            .expect("watchdog stdout capture file must remain readable");
        let stderr = fs::read(self.directory.path().join("stderr"))
            .expect("watchdog stderr capture file must remain readable");
        (stdout, stderr)
    }

    fn try_wait(&mut self) -> io::Result<Option<ExitStatus>> {
        #[cfg(windows)]
        {
            self.child.inner_mut().try_wait()
        }
        #[cfg(not(windows))]
        {
            self.child.try_wait()
        }
    }

    fn stop_tree(&mut self) -> io::Result<()> {
        let stopped = self.child.start_kill();
        #[cfg(unix)]
        if stopped
            .as_ref()
            .is_err_and(|error| error.raw_os_error() == Some(libc::ESRCH))
        {
            return self
                .try_wait()?
                .map(|_| ())
                .ok_or_else(|| io::Error::other("owned process exited before reaping"));
        }
        stopped?;
        let deadline = Instant::now() + CLEANUP_TIMEOUT;
        loop {
            if self.try_wait()?.is_some() {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    format!("owned process root did not exit within {CLEANUP_TIMEOUT:?}"),
                ));
            }
            thread::sleep(POLL_INTERVAL);
        }
    }

    fn failure(&self, error: &io::Error) -> String {
        let (stdout, stderr) = self.read_output();
        format!(
            "{} failed while waiting; command: {}; stdout: {}; stderr: {}; error: {error}",
            self.stage,
            self.command,
            String::from_utf8_lossy(&stdout),
            String::from_utf8_lossy(&stderr)
        )
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        if !self.finished
            && let Err(error) = self.stop_tree()
        {
            eprintln!(
                "{} cleanup failed for owned process tree; command: {}; error: {error}",
                self.stage, self.command
            );
        }
    }
}
