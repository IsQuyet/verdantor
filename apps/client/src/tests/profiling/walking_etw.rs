//! 仅剖析夹具使用的 F8 录制握手和时间对齐标记。测试进程始终以普通权限运行。

use std::{
    env, fs, io,
    path::PathBuf,
    time::{Duration, SystemTime},
};

use bevy::prelude::App;

use super::walking::FrameClock;

const WINDOW_DIR: &str = "VERDANTOR_F8_ETW_WINDOW_DIR";
const RECORDING_WAIT: Duration = Duration::from_secs(90);

pub(super) struct CaptureWindow(PathBuf);

impl CaptureWindow {
    pub(super) fn request(
        app: &mut App,
        clock: &mut FrameClock,
        frame_hz: u32,
    ) -> Result<Option<Self>, String> {
        let Some(path) = env::var_os(WINDOW_DIR) else {
            return Ok(None);
        };
        let window = Self(PathBuf::from(path));
        window.arm().map_err(|error| error.to_string())?;
        clock.until(
            app,
            frame_hz,
            RECORDING_WAIT,
            "Windows ETW 开始录制",
            |_| match window.0.join("recording").try_exists() {
                Ok(false) => None,
                Ok(true) => Some(Ok(())),
                Err(error) => Some(Err(error.to_string())),
            },
        )??;
        Ok(Some(window))
    }

    fn arm(&self) -> io::Result<()> {
        if !self.0.is_absolute() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "ETW 握手需要绝对目录",
            ));
        }
        for name in ["recording", "done"] {
            if self.0.join(name).try_exists()? {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "ETW 录制需要本轮独占的空握手目录",
                ));
            }
        }
        // 原子排他创建，防止重用上一次的录制请求。
        fs::File::create_new(self.0.join("armed"))?;
        Ok(())
    }

    pub(super) fn finish(&self) -> Result<(), String> {
        anchor("playable")?;
        fs::File::create_new(self.0.join("done"))
            .map(|_| ())
            .map_err(|error| format!("通知 ETW 停止失败：{error}"))
    }
}

pub(super) fn anchor(phase: &'static str) -> Result<(), String> {
    // 系统时钟读取发生在两个 Tracy 事件之间，宽度界定单点映射的时间误差。
    tracing::info!(target: "verdantor::profiling", phase, pid = std::process::id(), "profiling.walk.etw_anchor_before");
    let utc = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_err(|error| error.to_string())?;
    let utc_ns = u64::try_from(utc.as_nanos()).map_err(|error| error.to_string())?;
    tracing::info!(target: "verdantor::profiling", phase, utc_ns, "profiling.walk.etw_anchor_after");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // 上次残留确认不能冒充新录制，已发出的请求也不能复用。
    #[test]
    fn capture_window_rejects_reused_signals() {
        let directory = tempfile::tempdir().unwrap();
        let window = CaptureWindow(directory.path().to_path_buf());
        let recording = directory.path().join("recording");
        fs::File::create_new(&recording).unwrap();
        assert_eq!(
            window.arm().unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );
        assert!(!window.0.join("armed").exists());
        fs::remove_file(recording).unwrap();
        window.arm().unwrap();
        assert_eq!(
            window.arm().unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );
    }
}
