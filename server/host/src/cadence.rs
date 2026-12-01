use std::time::{Duration, Instant};

/// 将连续的权威 tick 排到单调时间轴上，最多连续补一次尚未跨过完整周期的迟到。
pub(super) struct TickCadence {
    period: Duration,
    deadline: Instant,
    catching_up: bool,
}

impl TickCadence {
    pub(super) fn new(first: Instant, period: Duration) -> Self {
        debug_assert!(!period.is_zero());
        Self {
            period,
            deadline: first,
            catching_up: false,
        }
    }

    pub(super) fn deadline(&self) -> Instant {
        self.deadline
    }

    /// 当前 tick 完成后安排下一步，返回本轮原时间表上的下一个截止时刻。
    /// 重锚只放弃已经无法追回的现实时间，权威 tick 仍按实际执行逐个编号。
    pub(super) fn complete(&mut self, finished: Instant) -> Option<Instant> {
        let nominal = self.deadline.checked_add(self.period)?;
        if finished <= nominal {
            self.deadline = nominal;
            self.catching_up = false;
        } else if !self.catching_up && finished.duration_since(nominal) < self.period {
            self.deadline = nominal;
            self.catching_up = true;
        } else {
            self.deadline = finished.checked_add(self.period)?;
            self.catching_up = false;
        }
        Some(nominal)
    }
}

#[cfg(test)]
mod tests {
    use super::TickCadence;
    use std::time::{Duration, Instant};

    const STEP: Duration = Duration::from_millis(20);

    fn at(origin: Instant, millis: u64) -> Instant {
        origin.checked_add(Duration::from_millis(millis)).unwrap()
    }

    // 只要赶得上，独立的短时超期会回到同一时间轴，也会重新获得补跑额度。
    #[test]
    fn isolated_late_ticks_keep_the_original_phase() {
        let origin = Instant::now();
        let mut cadence = TickCadence::new(origin, STEP);
        assert_eq!(cadence.deadline(), origin);
        for (finish, due) in [(27, 20), (34, 40), (62, 60), (80, 80), (101, 100)] {
            assert_eq!(cadence.complete(at(origin, finish)), Some(at(origin, due)));
            assert_eq!(cadence.deadline(), at(origin, due));
        }
    }

    // 第二次连续超期后必须让出一个周期，持续过载也不能在循环中无界补跑。
    #[test]
    fn continuous_overload_reanchors_after_one_extra_tick() {
        let origin = Instant::now();
        let mut cadence = TickCadence::new(origin, STEP);
        assert_eq!(cadence.complete(at(origin, 25)), Some(at(origin, 20)));
        assert_eq!(cadence.deadline(), at(origin, 20));
        assert_eq!(cadence.complete(at(origin, 50)), Some(at(origin, 40)));
        assert_eq!(cadence.deadline(), at(origin, 70));
        assert_eq!(cadence.complete(at(origin, 95)), Some(at(origin, 90)));
        assert_eq!(cadence.deadline(), at(origin, 90));
    }

    // 过期一个周期即跳过现实时间欠账；下一步仍存在并在新的期限执行。
    #[test]
    fn a_full_period_of_debt_reanchors_without_an_immediate_tick() {
        let origin = Instant::now();
        let mut cadence = TickCadence::new(origin, STEP);
        assert_eq!(cadence.complete(at(origin, 40)), Some(at(origin, 20)));
        assert_eq!(cadence.deadline(), at(origin, 60));
        assert_eq!(cadence.complete(at(origin, 66)), Some(at(origin, 80)));
        assert_eq!(cadence.deadline(), at(origin, 80));
        assert_eq!(cadence.complete(at(origin, 1_000)), Some(at(origin, 100)));
        assert_eq!(cadence.deadline(), at(origin, 1_020));
    }
}
