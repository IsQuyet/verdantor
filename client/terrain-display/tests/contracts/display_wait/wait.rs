//! 显示测试等待与有界状态诊断机制。

use std::{
    collections::VecDeque,
    panic::Location,
    thread,
    time::{Duration, Instant},
};

use space::ChunkKey;
use terrain_display::{DisplayBudget, DisplayStats, NaturalDisplay};

const HISTORY_LIMIT: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WaitDecision {
    Ready,
    Fault,
    TimedOut,
    Continue,
}

fn decision(ready: bool, faulted: bool, elapsed: Duration, timeout: Duration) -> WaitDecision {
    if faulted {
        WaitDecision::Fault
    } else if ready {
        WaitDecision::Ready
    } else if elapsed >= timeout {
        WaitDecision::TimedOut
    } else {
        WaitDecision::Continue
    }
}

struct Observation {
    elapsed: Duration,
    stats: DisplayStats,
    issues: Vec<(ChunkKey, Option<terrain_display::DisplayIssue>)>,
    fault: Option<String>,
}

impl std::fmt::Debug for Observation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Observation")
            .field("elapsed", &self.elapsed)
            .field("stats", &self.stats)
            .field("issues", &self.issues)
            .field("fault", &self.fault)
            .finish()
    }
}

impl Observation {
    fn capture(display: &NaturalDisplay, targets: &[ChunkKey], elapsed: Duration) -> Self {
        Self {
            elapsed,
            stats: display.stats(),
            issues: targets
                .iter()
                .copied()
                .map(|target| (target, display.issue(target)))
                .collect(),
            fault: display.fault().map(|fault| format!("{fault:?}")),
        }
    }
}

/// 按调用者的原预算和业务条件推进真实显示，故障优先失败，护栏独立限制执行。
#[track_caller]
pub(crate) fn await_display(
    display: &mut NaturalDisplay,
    targets: &[ChunkKey],
    timeout: Duration,
    budget: DisplayBudget,
    mut ready: impl FnMut(&NaturalDisplay) -> bool,
) {
    let started = Instant::now();
    let origin = Location::caller();
    let mut history = VecDeque::with_capacity(HISTORY_LIMIT);
    let sample_interval =
        (timeout / u32::try_from(HISTORY_LIMIT).unwrap()).max(Duration::from_nanos(1));
    loop {
        if let Err(error) = display.advance(budget) {
            fail(
                display,
                targets,
                timeout,
                started,
                origin,
                &history,
                &format!("推进显示域失败：{error:?}"),
            );
        }
        let elapsed = started.elapsed();
        match decision(ready(display), display.fault().is_some(), elapsed, timeout) {
            WaitDecision::Ready => return,
            WaitDecision::Fault => fail(
                display,
                targets,
                timeout,
                started,
                origin,
                &history,
                "显示域已故障",
            ),
            WaitDecision::TimedOut => fail(
                display,
                targets,
                timeout,
                started,
                origin,
                &history,
                "等待护栏超限",
            ),
            WaitDecision::Continue => {}
        }
        if sample_due(
            history.back().map(|last: &Observation| last.elapsed),
            elapsed,
            sample_interval,
        ) {
            if history.len() == HISTORY_LIMIT {
                history.pop_front();
            }
            history.push_back(Observation::capture(display, targets, elapsed));
        }
        thread::sleep(Duration::from_millis(1));
    }
}

fn sample_due(previous: Option<Duration>, elapsed: Duration, interval: Duration) -> bool {
    previous.is_none_or(|at| elapsed.saturating_sub(at) >= interval)
}

fn fail(
    display: &NaturalDisplay,
    targets: &[ChunkKey],
    timeout: Duration,
    started: Instant,
    origin: &Location<'_>,
    history: &VecDeque<Observation>,
    reason: &str,
) -> ! {
    let current = Observation::capture(display, targets, started.elapsed());
    panic!(
        "{reason}：site={origin}, targets={targets:?}, timeout={timeout:?}, current={current:?}, history={history:?}"
    );
}

#[cfg(test)]
mod tests {
    use super::{WaitDecision, decision, sample_due};
    use std::time::Duration;

    // 故障优先失败；业务已完成时通过；未完成时在绝对护栏边界结束。
    #[test]
    fn wait_decision_covers_success_fault_and_timeout_boundaries() {
        let timeout = Duration::from_secs(10);
        assert_eq!(
            decision(true, false, Duration::ZERO, timeout),
            WaitDecision::Ready
        );
        assert_eq!(
            decision(true, true, Duration::ZERO, timeout),
            WaitDecision::Fault
        );
        assert_eq!(
            decision(false, true, Duration::ZERO, timeout),
            WaitDecision::Fault
        );
        assert_eq!(
            decision(
                false,
                false,
                timeout.checked_sub(Duration::from_nanos(1)).unwrap(),
                timeout
            ),
            WaitDecision::Continue,
        );
        assert_eq!(
            decision(false, false, timeout, timeout),
            WaitDecision::TimedOut
        );
        assert_eq!(
            decision(true, false, timeout * 2, timeout),
            WaitDecision::Ready
        );
    }

    // 低频采样覆盖等待过程，密集轮询不会挤掉此前阶段的观察。
    #[test]
    fn sampling_uses_elapsed_intervals_instead_of_poll_count() {
        let interval = Duration::from_secs(1);
        assert!(sample_due(None, Duration::ZERO, interval));
        assert!(!sample_due(Some(Duration::ZERO), Duration::ZERO, interval));
        assert!(!sample_due(
            Some(Duration::ZERO),
            interval.checked_sub(Duration::from_nanos(1)).unwrap(),
            interval
        ));
        assert!(sample_due(Some(Duration::ZERO), interval, interval));
    }
}
