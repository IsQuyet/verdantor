//! 将呈现帧采到的按键意图量化为有界的宿主固定步。

use std::{num::NonZeroU64, time::Duration};

use character::WalkIntent;

use crate::walk;

// 客户端读到处理水位后，允许一个 tick 留给传输及宿主接收。
const FIRST_OFFSET: u64 = 2;

#[derive(Clone, Copy, Default)]
pub(super) struct Sample {
    pub held: Option<WalkIntent>,
    pub tap: Option<WalkIntent>,
    pub jump: bool,
}

#[derive(Default)]
pub(super) struct InputSteps {
    elapsed: Duration,
    was_held: bool,
    pulse: Option<(WalkIntent, Duration)>,
    jump_age: Option<Duration>,
    last: Option<NonZeroU64>,
}

impl InputSteps {
    #[cfg(test)]
    pub(super) const fn latest_target(&self) -> Option<NonZeroU64> {
        self.last
    }

    pub(super) fn skip_sampling(&mut self) {
        self.elapsed = Duration::ZERO;
        self.was_held = false;
        self.pulse = None;
        self.jump_age = None;
    }

    pub(super) fn queue<E>(
        &mut self,
        through: NonZeroU64,
        window: NonZeroU64,
        delta: Duration,
        sample: Sample,
        mut enqueue: impl FnMut(NonZeroU64, WalkIntent) -> Result<(), E>,
    ) -> Result<(), E> {
        let capacity = u64::try_from(walk::INPUT_WINDOW.get()).unwrap_or(u64::MAX);
        let window = window.get().min(capacity);
        // 跨过完整输入窗口的帧不再代表连续采样，恢复时只从当前输入产生一步。
        let sample_limit = walk::STEP.saturating_mul(u32::try_from(window).unwrap_or(u32::MAX));
        let advance_age = |age: Duration| {
            let age = age.saturating_add(delta);
            (age < sample_limit).then_some(age)
        };
        self.pulse = self
            .pulse
            .and_then(|(intent, age)| advance_age(age).map(|age| (intent, age)));
        self.jump_age = if sample.jump {
            Some(Duration::ZERO)
        } else {
            self.jump_age.and_then(advance_age)
        };
        if let Some(pulse) = sample.tap.or(sample.held.filter(|_| !self.was_held)) {
            self.pulse = Some((pulse, Duration::ZERO));
        }
        self.was_held = sample.held.is_some();
        if delta >= sample_limit {
            self.elapsed = walk::STEP;
        } else {
            self.elapsed += delta;
        }

        let horizon = through.saturating_add(window);
        let mut frontier = self
            .last
            .unwrap_or(through)
            .max(through.saturating_add(FIRST_OFFSET.min(window) - 1));
        while self.elapsed >= walk::STEP {
            self.elapsed -= walk::STEP;
            let movement = self.pulse.map(|(intent, _)| intent).or(sample.held);
            let intent = if self.jump_age.is_some() {
                movement.unwrap_or(WalkIntent::IDLE).with_jump()
            } else if let Some(intent) = movement {
                intent
            } else {
                continue;
            };
            let Some(target) = frontier.checked_add(1).filter(|target| *target <= horizon) else {
                continue;
            };
            enqueue(target, intent)?;
            #[cfg(feature = "profiling")]
            if self.jump_age.is_some() {
                tracing::info!(target: "verdantor::profiling", target_tick = target.get(), through_tick = through.get(), "app.motion.jump_queued");
            }
            self.pulse = None;
            self.jump_age = None;
            self.last = Some(target);
            frontier = target;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tick(value: u64) -> NonZeroU64 {
        NonZeroU64::new(value).unwrap()
    }

    fn collect(
        steps: &mut InputSteps,
        through: u64,
        delta: Duration,
        sample: Sample,
    ) -> Vec<(u64, WalkIntent)> {
        let mut entries = Vec::new();
        steps
            .queue(tick(through), tick(8), delta, sample, |target, intent| {
                entries.push((target.get(), intent));
                Ok::<_, std::convert::Infallible>(())
            })
            .unwrap();
        entries
    }

    // 在立即交付的固定节拍模型中，只改变采样帧率和初相，检查可采用的主动槽数。
    #[test]
    fn held_input_covers_the_same_number_of_host_ticks_at_different_frame_rates() {
        let intent = WalkIntent::new([1.0, 0.0]).unwrap();
        let held = Sample {
            held: Some(intent),
            ..Sample::default()
        };
        let duration = Duration::from_secs(1);
        let expected = usize::try_from(duration.as_nanos() / walk::STEP.as_nanos()).unwrap();
        let phase_count = u64::try_from(walk::STEP.as_millis()).unwrap();
        for hz in [30, 60, 500] {
            for phase_ms in 0..phase_count {
                let phase = Duration::from_millis(phase_ms);
                let mut steps = InputSteps::default();
                let mut previous = Duration::ZERO;
                let mut ticks = Vec::new();
                for frame in 1..=hz {
                    let now = duration * frame / hz;
                    let through = 10
                        + u64::try_from((now + phase).as_nanos() / walk::STEP.as_nanos()).unwrap();
                    let delta = now.checked_sub(previous).unwrap();
                    let batch = collect(&mut steps, through, delta, held);
                    assert!(
                        batch
                            .iter()
                            .all(|&(target, sample)| target > through && sample == intent)
                    );
                    ticks.extend(batch.into_iter().map(|(tick, _)| tick));
                    previous = now;
                }
                assert_eq!(ticks.len(), expected, "{hz} FPS，相位 {phase:?}");
                assert!(ticks.windows(2).all(|pair| pair[0] < pair[1]));
            }
        }
    }

    // 两个固定步可在一次应用更新中产生；卡顿后只产生新步，之后的松键不续排输入。
    #[test]
    fn fixed_steps_batch_without_replaying_time_spent_in_a_stall() {
        let mut steps = InputSteps::default();
        let forward = WalkIntent::new([1.0, 0.0]).unwrap();
        let held = Sample {
            held: Some(forward),
            ..Sample::default()
        };
        assert_eq!(
            collect(&mut steps, 10, walk::STEP * 2, held),
            [(12, forward), (13, forward)]
        );
        assert_eq!(collect(&mut steps, 11, walk::STEP, held), [(14, forward)]);
        assert_eq!(
            collect(&mut steps, 60, Duration::from_secs(1), held),
            [(62, forward)]
        );
        assert!(collect(&mut steps, 61, walk::STEP * 2, Sample::default()).is_empty());
    }

    // 发生在一个固定步间隔内的按下和松开只产生一个意图；采样暂停会清除旧按键。
    #[test]
    fn a_short_tap_is_sampled_once_or_cleared_if_controls_stop() {
        let mut steps = InputSteps::default();
        let forward = WalkIntent::new([1.0, 0.0]).unwrap();
        let pulse = Sample {
            tap: Some(forward),
            ..Sample::default()
        };
        assert!(collect(&mut steps, 10, walk::STEP / 2, pulse).is_empty());
        assert_eq!(
            collect(&mut steps, 11, walk::STEP * 2, Sample::default()),
            [(13, forward)]
        );
        assert!(collect(&mut steps, 12, Duration::ZERO, pulse).is_empty());
        steps.skip_sampling();
        assert!(collect(&mut steps, 13, walk::STEP, Sample::default()).is_empty());
    }

    // 起跳可以独立排队或搭载水平输入，同帧生成多槽时只写入第一个槽。
    #[test]
    fn jump_pulse_joins_only_the_first_available_step() {
        let mut steps = InputSteps::default();
        let forward = WalkIntent::new([1.0, 0.0]).unwrap();
        let jump = Sample {
            jump: true,
            ..Sample::default()
        };
        assert!(collect(&mut steps, 10, walk::STEP / 2, jump).is_empty());
        assert_eq!(
            collect(&mut steps, 10, walk::STEP / 2, Sample::default()),
            [(12, WalkIntent::IDLE.with_jump())]
        );
        let moving_jump = Sample {
            held: Some(forward),
            ..jump
        };
        assert_eq!(
            collect(&mut steps, 12, walk::STEP * 2, moving_jump),
            [(14, forward.with_jump()), (15, forward)]
        );
    }

    // 暂停或超过输入窗口都清去未排队的按沿，恢复后不补跳。
    #[test]
    fn jump_pulse_does_not_survive_a_pause_or_an_expired_window() {
        let jump = Sample {
            jump: true,
            ..Sample::default()
        };
        for pause in [false, true] {
            let mut steps = InputSteps::default();
            assert!(collect(&mut steps, 10, Duration::ZERO, jump).is_empty());
            let elapsed = if pause {
                steps.skip_sampling();
                walk::STEP
            } else {
                walk::STEP * 4
            };
            assert!(collect(&mut steps, 10, elapsed, Sample::default()).is_empty());
        }
    }
}
