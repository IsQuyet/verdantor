use std::{
    num::NonZeroU32,
    time::{Duration, Instant},
};

use terrain_display::NaturalView;

use crate::config::{MESHERS, SmokeScenario};

const FLIGHT_STEPS: u32 = 120;
// 固定 60 Hz 的输入轨迹，每步 48 / 60 米，不依赖本机帧率或 Time 的截断。
const FLIGHT_STEP_METERS: f32 = 0.8;
// 每阶段都有独立上限。它是终止故障运行的边界，不是可接受帧时或加载时间。
const PHASE_TIMEOUT: Duration = Duration::from_mins(2);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Settling,
    Flying,
    AfterFlight,
    Holding,
    Capturing,
}

/// 使用正式需求与显示链路的有限输入脚本，不替代世界或直接安装测试网格。
pub(crate) struct SmokeRun {
    scenario: SmokeScenario,
    frames: NonZeroU32,
    phase: Phase,
    phase_started: Option<Instant>,
    mode: NaturalView,
    leg: usize,
    flight_step: u32,
    ready_frames: u32,
    phase_changed: bool,
}

impl SmokeRun {
    pub(crate) fn new(scenario: SmokeScenario, frames: NonZeroU32, mode: NaturalView) -> Self {
        Self {
            scenario,
            frames,
            phase: Phase::Settling,
            phase_started: None,
            mode,
            leg: 0,
            flight_step: 0,
            ready_frames: 0,
            phase_changed: false,
        }
    }

    pub(crate) fn scripted(&self) -> bool {
        self.scenario == SmokeScenario::FlySwitch
    }

    pub(crate) const fn mode(&self) -> NaturalView {
        self.mode
    }

    pub(crate) fn completed_frames(&self) -> bool {
        self.ready_frames >= self.frames.get()
    }

    pub(crate) fn take_phase_changed(&mut self) -> bool {
        std::mem::take(&mut self.phase_changed)
    }

    pub(crate) fn navigation_step(&mut self, now: Instant) -> Option<[f32; 3]> {
        if self.phase != Phase::Flying {
            return None;
        }
        self.flight_step += 1;
        let offset = match self.leg {
            0 => [FLIGHT_STEP_METERS, 0.0, 0.0],
            1 => [0.0, 0.0, FLIGHT_STEP_METERS],
            _ => [-FLIGHT_STEP_METERS, 0.0, 0.0],
        };
        if self.flight_step == FLIGHT_STEPS {
            self.transition(Phase::AfterFlight, now);
        }
        Some(offset)
    }

    /// 返回 true 时请求一次 GPU 回读。完整追平与回读成功是独立条件。
    pub(crate) fn advance(&mut self, ready: bool, now: Instant) -> Result<bool, String> {
        let started = *self.phase_started.get_or_insert(now);
        if now.saturating_duration_since(started) >= PHASE_TIMEOUT {
            return Err(format!(
                "图形冒烟阶段 {:?} 在 {} 秒内未完成，mode={:?} leg={} ready_frames={}，这不是性能验收通过",
                self.phase,
                PHASE_TIMEOUT.as_secs(),
                self.mode,
                self.leg,
                self.ready_frames,
            ));
        }
        match self.phase {
            Phase::Settling if ready => {
                if self.scripted() && self.leg < MESHERS.len() {
                    self.flight_step = 0;
                    self.transition(Phase::Flying, now);
                } else {
                    self.transition(Phase::Holding, now);
                }
            }
            Phase::AfterFlight if ready => {
                let index = MESHERS
                    .iter()
                    .position(|choice| choice.mode == self.mode)
                    .ok_or_else(|| "冒烟模式不在客户端选择契约中".to_owned())?;
                self.transition(Phase::Settling, now);
                self.leg += 1;
                let previous = self.mode;
                self.mode = MESHERS[(index + 1) % MESHERS.len()].mode;
                println!(
                    "M5_SMOKE mode={previous:?}->{:?} leg={}",
                    self.mode, self.leg
                );
            }
            Phase::Holding => {
                if ready {
                    self.ready_frames = self.ready_frames.saturating_add(1);
                } else {
                    self.ready_frames = 0;
                }
                if self.completed_frames() {
                    self.transition(Phase::Capturing, now);
                    return Ok(true);
                }
            }
            _ => {}
        }
        Ok(false)
    }

    fn transition(&mut self, phase: Phase, now: Instant) {
        let elapsed = self
            .phase_started
            .map_or(Duration::ZERO, |start| now.saturating_duration_since(start));
        println!(
            "M5_SMOKE phase={:?}->{phase:?} mode={:?} leg={} elapsed_ns={} ready_frames={} flight_step={}",
            self.phase,
            self.mode,
            self.leg,
            elapsed.as_nanos(),
            self.ready_frames,
            self.flight_step,
        );
        self.phase = phase;
        self.phase_started = Some(now);
        self.phase_changed = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 静止测量只计连续完整追平帧，并且只请求一次回读。
    #[test]
    fn stationary_counts_consecutive_ready_frames_and_requests_one_capture() {
        let now = Instant::now();
        let mut smoke = SmokeRun::new(
            SmokeScenario::Stationary,
            NonZeroU32::new(2).unwrap(),
            NaturalView::default(),
        );
        assert!(!smoke.advance(false, now).unwrap());
        assert!(!smoke.advance(true, now).unwrap());
        assert!(!smoke.advance(true, now).unwrap());
        assert!(!smoke.advance(false, now).unwrap());
        assert!(!smoke.completed_frames());
        assert!(!smoke.advance(true, now).unwrap());
        assert!(smoke.advance(true, now).unwrap());
        assert!(smoke.completed_frames());
        assert!(!smoke.advance(true, now).unwrap());
    }

    // 三种模式各飞固定步数并追平，返回初始模式后才计完成帧。
    #[test]
    fn script_flies_each_mode_before_returning_to_initial_mode() {
        let now = Instant::now();
        let initial = MESHERS[0].mode;
        let mut smoke = SmokeRun::new(SmokeScenario::FlySwitch, NonZeroU32::MIN, initial);
        for choice in MESHERS {
            assert_eq!(smoke.mode(), choice.mode);
            assert!(!smoke.advance(false, now).unwrap());
            assert!(smoke.navigation_step(now).is_none());
            smoke.advance(true, now).unwrap();
            for _ in 0..FLIGHT_STEPS {
                assert!(smoke.navigation_step(now).is_some());
            }
            assert!(smoke.navigation_step(now).is_none());
            assert!(!smoke.advance(false, now).unwrap());
            smoke.advance(true, now).unwrap();
        }
        assert_eq!(smoke.mode(), initial);
        assert!(!smoke.completed_frames());
        assert!(!smoke.advance(true, now).unwrap());
        assert!(smoke.advance(true, now).unwrap());
    }

    // 加载和回读各自受阶段超时约束，未完成时明确失败。
    #[test]
    fn incomplete_load_or_capture_times_out_per_phase() {
        let now = Instant::now();
        let mut smoke = SmokeRun::new(
            SmokeScenario::Stationary,
            NonZeroU32::MIN,
            NaturalView::default(),
        );
        smoke.advance(false, now).unwrap();
        let error = smoke.advance(false, now + PHASE_TIMEOUT).unwrap_err();
        assert!(error.contains("Settling") && error.contains("120"));

        let mut capture = SmokeRun::new(
            SmokeScenario::Stationary,
            NonZeroU32::MIN,
            NaturalView::default(),
        );
        assert!(!capture.advance(true, now).unwrap());
        assert!(capture.advance(true, now).unwrap());
        let error = capture.advance(true, now + PHASE_TIMEOUT).unwrap_err();
        assert!(error.contains("Capturing") && error.contains("120"));
    }
}
