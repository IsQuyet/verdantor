use std::time::{Duration, Instant};

use bevy::prelude::{Resource, SystemSet};

use super::model::FrameId;

/// 仅承载源帧身份与单调时间，上下文单独保存在观测记录中。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FrameStamp {
    pub id: FrameId,
    pub at: Duration,
}

/// 诊断身份的唯一写入方。Bevy 自带 `FrameCount` 在 Last 改变，不能分别在 First
/// 与 extraction 读取它后直接当作同一帧，因此诊断在 First 固定自己的源帧身份。
#[derive(Resource)]
pub(crate) struct FrameClock {
    origin: Instant,
    next: Option<u64>,
    current: Option<FrameStamp>,
}

impl Default for FrameClock {
    fn default() -> Self {
        Self {
            origin: Instant::now(),
            next: Some(0),
            current: None,
        }
    }
}

impl FrameClock {
    pub(crate) fn begin_frame(&mut self) -> Option<FrameStamp> {
        let Some(id) = self.next else {
            self.current = None;
            return None;
        };
        self.next = id.checked_add(1);
        let stamp = FrameStamp {
            id: FrameId(id),
            at: self.origin.elapsed(),
        };
        self.current = Some(stamp);
        Some(stamp)
    }

    pub(crate) const fn current(&self) -> Option<FrameStamp> {
        self.current
    }

    #[cfg(feature = "telemetry")]
    pub(crate) const fn origin(&self) -> Instant {
        self.origin
    }

    pub(crate) fn elapsed(&self) -> Duration {
        self.origin.elapsed()
    }
}

/// 常量开销的主帧计时可以保留，设备查询和操作系统 I/O 由此开关控制。
#[derive(Debug, Default, Resource)]
pub(crate) struct DiagnosticsControl {
    pub console: bool,
    pub recording: bool,
    pub workspace_requested: bool,
}

impl DiagnosticsControl {
    /// 采集开关只从实际消费者推导，不另存一份需要同步的 enabled 状态。
    pub(crate) const fn enabled(&self) -> bool {
        self.console || self.recording || self.workspace_requested
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, SystemSet)]
pub(crate) enum DiagnosticsSet {
    BeginFrame,
    Collect,
    EndFrame,
    Publish,
}

#[cfg(test)]
mod tests {
    use super::*;

    // 身份在 First 固定，读取和异步提取均不会推进编号。
    #[test]
    fn source_frame_is_stable_until_the_next_begin() {
        let mut clock = FrameClock::default();
        assert!(clock.current().is_none());
        assert_eq!(clock.begin_frame().unwrap().id, FrameId(0));
        assert_eq!(clock.current().unwrap().id, FrameId(0));
        assert_eq!(clock.current().unwrap().id, FrameId(0));
        assert_eq!(clock.begin_frame().unwrap().id, FrameId(1));
    }

    // 即使触及计数器边界，也不能绕回旧身份或继续返回上一帧。
    #[test]
    fn exhausted_frame_clock_does_not_reuse_an_identity() {
        let mut clock = FrameClock {
            next: Some(u64::MAX),
            ..FrameClock::default()
        };
        assert_eq!(clock.begin_frame().unwrap().id, FrameId(u64::MAX));
        assert!(clock.begin_frame().is_none());
    }
}
