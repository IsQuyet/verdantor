use std::time::Duration;

pub(super) const POLL: Duration = Duration::from_millis(50);
pub(super) const TEARDOWN_GRACE: Duration = Duration::from_secs(5);
pub(super) const CONNECT_SECONDS: u64 = 30;
pub(super) const RUN_SECONDS: u64 = 300;
pub(super) const FINISH_SECONDS: u64 = 30;
pub(super) const BUILD_SECONDS: u64 = 1800;
pub(super) const CAPTURE_SECONDS: u64 = 60;
pub(super) const MAX_BYTES: u64 = 8 * 1024 * 1024 * 1024;
pub(super) const MIN_FREE_BYTES: u64 = 1024 * 1024 * 1024;
pub(super) const MEMORY_PERCENT: u8 = 25;
pub(super) const QUERY_BYTES: u64 = 64 * 1024 * 1024;
