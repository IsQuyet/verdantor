use std::time::Duration;

/// 单次恢复从观察到断开至新确认显示交接的绝对期限。
pub(crate) const RECOVERY_TIMEOUT: Duration = Duration::from_mins(2);

/// 一次恢复回合最多成功接纳的新会话数；Full 背压不占次数。
pub(crate) const MAX_RECOVERY_ACCEPTS: usize = 3;

/// 自动剖析场景等待本机采集器连接的最大时长，单位为毫秒。
pub(crate) const PROFILING_MAX_CONNECT_WAIT_MS: u64 = 60_000;
