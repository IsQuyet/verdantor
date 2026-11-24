use std::{
    collections::VecDeque,
    fmt::Debug,
    panic::Location,
    time::{Duration, Instant},
};

const HISTORY_CAPACITY: usize = 16;
const SAMPLE_INTERVAL: Duration = Duration::from_secs(2);

pub(super) enum WaitState {
    Pending,
    Ready,
    Failed(String),
}

/// 业务状态由调用者判定；护栏只限制本次等待，并保留有界的低频观察。
pub(super) struct WaitGuard<S> {
    label: &'static str,
    origin: &'static Location<'static>,
    started: Instant,
    limit: Duration,
    sampled_at: Option<Duration>,
    history: VecDeque<(Duration, S)>,
}

impl<S: Debug> WaitGuard<S> {
    #[track_caller]
    pub(super) fn new(label: &'static str, limit: Duration) -> Self {
        Self::starting_at(label, Instant::now(), limit)
    }

    #[track_caller]
    fn starting_at(label: &'static str, started: Instant, limit: Duration) -> Self {
        Self {
            label,
            origin: Location::caller(),
            started,
            limit,
            sampled_at: None,
            history: VecDeque::with_capacity(HISTORY_CAPACITY),
        }
    }

    #[track_caller]
    pub(super) fn check(
        &mut self,
        now: Instant,
        state: WaitState,
        snapshot: impl FnOnce() -> S,
    ) -> bool {
        let elapsed = now.saturating_duration_since(self.started);
        match state {
            WaitState::Ready => {
                eprintln!(
                    "{}等待完成：origin={} elapsed={elapsed:?}",
                    self.label, self.origin,
                );
                true
            }
            WaitState::Failed(fault) => panic!(
                "{}等待遇到终态：origin={} elapsed={elapsed:?} fault={fault} snapshot={:?} history={:?}",
                self.label,
                self.origin,
                snapshot(),
                self.history,
            ),
            WaitState::Pending => {
                assert!(
                    elapsed < self.limit,
                    "{}等待护栏超限：origin={} elapsed={elapsed:?} limit={:?} snapshot={:?} history={:?}",
                    self.label,
                    self.origin,
                    self.limit,
                    snapshot(),
                    self.history,
                );
                if self
                    .sampled_at
                    .is_none_or(|at| elapsed.saturating_sub(at) >= SAMPLE_INTERVAL)
                {
                    if self.history.len() == HISTORY_CAPACITY {
                        self.history.pop_front();
                    }
                    self.history.push_back((elapsed, snapshot()));
                    self.sampled_at = Some(elapsed);
                }
                false
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{any::Any, panic::AssertUnwindSafe};

    use super::*;

    fn panic_text(payload: Box<dyn Any + Send>) -> String {
        *payload.downcast::<String>().unwrap()
    }

    // 业务已经完成时立即成功，护栏不额外规定功能必须完成的耗时。
    #[test]
    fn completed_state_succeeds_without_sampling_or_requiring_time_remaining() {
        let now = Instant::now();
        let mut wait = WaitGuard::<u8>::starting_at("完成", now, Duration::from_secs(1));
        assert!(
            wait.check(now + Duration::from_secs(2), WaitState::Ready, || {
                panic!("完成路径无需采样")
            })
        );
        assert!(wait.history.is_empty());
    }

    // 明确终态立即失败，诊断保留故障及当前现场，无需等到护栏。
    #[test]
    fn terminal_state_reports_the_fault_before_the_guard_expires() {
        let now = Instant::now();
        let mut wait = WaitGuard::starting_at("终态", now, Duration::from_secs(30));
        let panic = std::panic::catch_unwind(AssertUnwindSafe(|| {
            wait.check(now, WaitState::Failed("连接故障".to_owned()), || 17)
        }));
        let text = panic_text(panic.unwrap_err());
        assert!(text.contains("终态等待遇到终态"));
        assert!(text.contains("连接故障"));
        assert!(text.contains("snapshot=17"));
    }

    // 未完成状态在截止前继续等待，持续进度不推迟同一次等待的绝对护栏。
    #[test]
    fn pending_progress_preserves_the_absolute_guard_and_reports_the_last_snapshot() {
        let now = Instant::now();
        let limit = Duration::from_secs(10);
        let mut wait = WaitGuard::starting_at("进度", now, limit);
        assert!(!wait.check(now, WaitState::Pending, || 1));
        assert!(!wait.check(
            (now + limit).checked_sub(Duration::from_nanos(1)).unwrap(),
            WaitState::Pending,
            || 2,
        ));
        let panic = std::panic::catch_unwind(AssertUnwindSafe(|| {
            wait.check(now + limit, WaitState::Pending, || 3)
        }));
        let text = panic_text(panic.unwrap_err());
        assert!(text.contains("进度等待护栏超限"));
        assert!(text.contains("snapshot=3"));
        assert!(text.contains("history=[(0ns, 1), (9.999999999s, 2)]"));
    }

    // 同一采样间隔只保留一次观察，历史达到容量后只保留最新尾部。
    #[test]
    fn observations_are_rate_limited_and_keep_only_the_bounded_tail() {
        let now = Instant::now();
        let mut wait = WaitGuard::starting_at("历史", now, Duration::from_mins(2));
        for index in 0..32 {
            let at = now + SAMPLE_INTERVAL * index;
            assert!(!wait.check(at, WaitState::Pending, || index));
            assert!(!wait.check(at, WaitState::Pending, || panic!("重复采样")));
        }
        assert_eq!(wait.history.len(), HISTORY_CAPACITY);
        assert_eq!(wait.history.front(), Some(&(Duration::from_secs(32), 16)));
        assert_eq!(wait.history.back(), Some(&(Duration::from_secs(62), 31)));
    }
}
