use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, MutexGuard},
    time::Duration,
};

use bevy::{
    app::AppExit,
    ecs::{
        message::MessageReader,
        system::{Res, ResMut},
    },
    prelude::Resource,
};

use super::super::{
    clock::{DiagnosticsControl, FrameStamp},
    model::{
        CpuMetric, FRAME_HISTORY, GpuFrame, GpuSampling, GpuScope, Reading, Telemetry, Unavailable,
    },
};

pub(super) const SLOT_COUNT: usize = 4;
const CPU_BRIDGE_CAPACITY: usize = FRAME_HISTORY * CpuMetric::ALL.len();

#[derive(Clone, Copy)]
pub(super) struct RenderFrame {
    pub stamp: FrameStamp,
    pub render_frame: u64,
}

impl RenderFrame {
    pub fn gpu(self, device_epoch: u64, reason: Unavailable) -> GpuFrame {
        GpuFrame {
            id: self.stamp.id,
            render_frame: self.render_frame,
            device_epoch,
            at: self.stamp.at,
            scope: GpuScope::RenderGraphQueueElapsed,
            draw_commands: Reading::Unavailable(reason.clone()),
            render_graph: Reading::Unavailable(reason),
        }
    }
}

/// 在录制开始时固定，映射完成与接收时刻不能改变它。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct FrameToken {
    pub source: super::super::model::FrameId,
    pub at: Duration,
    pub render_frame: u64,
    pub device_epoch: u64,
    pub slot: usize,
    pub generation: u64,
}

impl FrameToken {
    pub fn gpu(self, reason: Unavailable) -> GpuFrame {
        GpuFrame {
            id: self.source,
            render_frame: self.render_frame,
            device_epoch: self.device_epoch,
            at: self.at,
            scope: GpuScope::RenderGraphQueueElapsed,
            draw_commands: Reading::Unavailable(reason.clone()),
            render_graph: Reading::Unavailable(reason),
        }
    }
}

struct CpuObservation {
    frame: super::super::model::FrameId,
    metric: CpuMetric,
    elapsed: Duration,
}

struct BridgeState {
    has_render_app: bool,
    closed: bool,
    cpu: VecDeque<CpuObservation>,
    gpu: VecDeque<GpuFrame>,
    active: [Option<FrameToken>; SLOT_COUNT],
    status: Reading<()>,
    sampling: GpuSampling,
}

impl Default for BridgeState {
    fn default() -> Self {
        Self {
            has_render_app: false,
            closed: false,
            cpu: VecDeque::with_capacity(CPU_BRIDGE_CAPACITY),
            gpu: VecDeque::with_capacity(FRAME_HISTORY),
            active: [None; SLOT_COUNT],
            status: Reading::default(),
            sampling: GpuSampling::default(),
        }
    }
}

impl BridgeState {
    fn enqueue_gpu(&mut self, frame: GpuFrame) {
        if let Some(existing) = self.gpu.iter_mut().find(|old| {
            old.id == frame.id
                && old.render_frame == frame.render_frame
                && old.device_epoch == frame.device_epoch
        }) {
            *existing = frame;
            return;
        }
        if self.gpu.len() == FRAME_HISTORY {
            self.gpu.pop_front();
            self.sampling.dropped = self.sampling.dropped.saturating_add(1);
        }
        self.gpu.push_back(frame);
    }

    fn update_pending(&mut self) {
        self.sampling.pending = self.active.iter().filter(|token| token.is_some()).count();
    }

    fn finish_gpu(&mut self, token: FrameToken, frame: GpuFrame) {
        if self.active.get(token.slot).copied().flatten() != Some(token) {
            return;
        }
        self.active[token.slot] = None;
        self.update_pending();
        // measured 表示两个约定区间均成功，缺少任一边界的样本不混入成功计数。
        match (&frame.draw_commands, &frame.render_graph) {
            (Reading::Value(_), Reading::Value(_)) => {
                self.sampling.measured = self.sampling.measured.saturating_add(1);
                self.status = Reading::Value(());
            }
            (Reading::Unavailable(reason), _) | (_, Reading::Unavailable(reason)) => {
                self.sampling.failed = self.sampling.failed.saturating_add(1);
                self.status = Reading::Unavailable(reason.clone());
            }
        }
        self.enqueue_gpu(frame);
    }

    fn close(&mut self) {
        if self.closed {
            return;
        }
        self.closed = true;
        for slot in 0..SLOT_COUNT {
            if let Some(token) = self.active[slot] {
                self.finish_gpu(token, token.gpu(Unavailable::PendingAtShutdown));
            }
        }
    }
}

/// 仅跨线程传输有界数值。GPU callback 不访问此锁，只更新自己 slot 的原子完成标记。
#[derive(Clone, Default, Resource)]
pub(super) struct RenderBridge(Arc<Mutex<BridgeState>>);

impl RenderBridge {
    fn lock(&self) -> MutexGuard<'_, BridgeState> {
        // 渲染线程异常退出时仍需让主世界报告未完成项，不在关闭路径二次 panic。
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub fn render_app_available(&self) {
        self.lock().has_render_app = true;
    }

    pub fn no_render_device(&self) {
        self.lock().status = Reading::Unavailable(Unavailable::NoRenderDevice);
    }

    pub fn status(&self, reason: Unavailable) {
        let mut state = self.lock();
        if !state.closed {
            state.status = Reading::Unavailable(reason);
        }
    }

    pub fn cpu(&self, stamp: FrameStamp, metric: CpuMetric, elapsed: Duration) {
        let mut state = self.lock();
        if state.closed {
            return;
        }
        if let Some(existing) = state
            .cpu
            .iter_mut()
            .find(|old| old.frame == stamp.id && old.metric == metric)
        {
            existing.elapsed = elapsed;
            return;
        }
        if state.cpu.len() == CPU_BRIDGE_CAPACITY {
            state.cpu.pop_front();
        }
        state.cpu.push_back(CpuObservation {
            frame: stamp.id,
            metric,
            elapsed,
        });
    }

    pub fn missing(&self, frame: RenderFrame, epoch: u64, reason: Unavailable, attempted: bool) {
        let mut state = self.lock();
        if state.closed {
            return;
        }
        if attempted {
            state.sampling.attempted = state.sampling.attempted.saturating_add(1);
        }
        if matches!(reason, Unavailable::PoolBusy) {
            state.sampling.skipped_busy = state.sampling.skipped_busy.saturating_add(1);
        } else if matches!(
            reason,
            Unavailable::Failed(_) | Unavailable::MapFailed | Unavailable::InvalidTimestampOrder
        ) {
            state.sampling.failed = state.sampling.failed.saturating_add(1);
        }
        state.status = Reading::Unavailable(reason.clone());
        state.enqueue_gpu(frame.gpu(epoch, reason));
    }

    pub fn begin_gpu(&self, token: FrameToken) -> bool {
        let mut state = self.lock();
        if state.closed || state.active[token.slot].is_some() {
            return false;
        }
        state.active[token.slot] = Some(token);
        state.update_pending();
        state.sampling.attempted = state.sampling.attempted.saturating_add(1);
        state.status = Reading::Unavailable(Unavailable::Pending);
        state.enqueue_gpu(token.gpu(Unavailable::Pending));
        true
    }

    pub fn finish_gpu(&self, token: FrameToken, frame: GpuFrame) {
        self.lock().finish_gpu(token, frame);
    }

    fn drain(&self, telemetry: &mut Telemetry, enabled: bool) {
        let mut state = self.lock();
        let count = state.cpu.len();
        for _ in 0..count {
            let Some(observation) = state.cpu.pop_front() else {
                break;
            };
            if let Some(frame) = telemetry
                .cpu
                .iter_mut()
                .find(|frame| frame.id == observation.frame)
            {
                frame.spans[observation.metric.index()] = Some(observation.elapsed);
            } else if telemetry
                .cpu
                .back()
                .is_none_or(|last| last.id.0 < observation.frame.0)
            {
                // 主世界尚未发布这帧时保留，不能造一条空主帧再被主采集器覆盖。
                state.cpu.push_back(observation);
            }
        }
        while let Some(frame) = state.gpu.pop_front() {
            if telemetry
                .cpu
                .front()
                .is_some_and(|oldest| frame.id.0 < oldest.id.0)
            {
                state.sampling.orphaned = state.sampling.orphaned.saturating_add(1);
            } else {
                telemetry.push_gpu(frame);
            }
        }
        telemetry.gpu_status = if !state.has_render_app {
            Reading::Unavailable(Unavailable::NoRenderDevice)
        } else if !enabled && !state.closed {
            Reading::Unavailable(Unavailable::Disabled)
        } else {
            state.status.clone()
        };
        telemetry.gpu_sampling = state.sampling.clone();
    }
}

pub(super) fn drain_main_world(
    bridge: Res<RenderBridge>,
    control: Option<Res<DiagnosticsControl>>,
    mut telemetry: ResMut<Telemetry>,
) {
    let bridge = bridge.into_inner();
    bridge.drain(
        &mut telemetry,
        control.is_some_and(|control| control.enabled),
    );
}

pub(super) fn drain_at_exit(
    bridge: Res<RenderBridge>,
    control: Option<Res<DiagnosticsControl>>,
    mut telemetry: ResMut<Telemetry>,
    mut exits: MessageReader<AppExit>,
) {
    let bridge = bridge.into_inner();
    if exits.read().count() > 0 {
        bridge.lock().close();
    }
    bridge.drain(
        &mut telemetry,
        control.is_some_and(|control| control.enabled),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::developer_tools::model::{CpuFrame, FrameId};

    fn token(source: u64, generation: u64) -> FrameToken {
        FrameToken {
            source: FrameId(source),
            at: Duration::from_millis(source),
            render_frame: source,
            device_epoch: 1,
            slot: 0,
            generation,
        }
    }

    #[test]
    fn completion_keeps_its_source_frame_and_rejects_old_generation() {
        let bridge = RenderBridge::default();
        let first = token(2, 0);
        assert!(bridge.begin_gpu(first));
        bridge.finish_gpu(first, first.gpu(Unavailable::MapFailed));
        let second = token(7, 1);
        assert!(bridge.begin_gpu(second));
        bridge.finish_gpu(first, first.gpu(Unavailable::MapFailed));
        let state = bridge.lock();
        assert_eq!(state.active[0], Some(second));
        assert_eq!(state.sampling.pending, 1);
        assert_eq!(state.gpu.back().unwrap().id, FrameId(7));
    }

    #[test]
    fn cpu_merge_does_not_create_or_overwrite_a_main_frame() {
        let bridge = RenderBridge::default();
        let stamp = FrameStamp {
            id: FrameId(3),
            at: Duration::ZERO,
        };
        bridge.cpu(stamp, CpuMetric::RenderExtract, Duration::from_millis(2));
        let mut telemetry = Telemetry::default();
        bridge.drain(&mut telemetry, true);
        assert!(telemetry.cpu.is_empty());
        let mut frame = CpuFrame::empty(stamp.id, stamp.at);
        frame.spans[CpuMetric::MainSchedule.index()] = Some(Duration::from_millis(4));
        telemetry.push_cpu(frame);
        bridge.drain(&mut telemetry, true);
        assert_eq!(
            telemetry.cpu[0].spans[CpuMetric::MainSchedule.index()],
            Some(Duration::from_millis(4))
        );
        assert_eq!(
            telemetry.cpu[0].spans[CpuMetric::RenderExtract.index()],
            Some(Duration::from_millis(2))
        );
    }

    #[test]
    fn bridges_keep_fixed_capacity_and_close_pending_once() {
        let bridge = RenderBridge::default();
        for source in 0..1_000 {
            let token = token(source, 0);
            bridge.missing(
                RenderFrame {
                    stamp: FrameStamp {
                        id: token.source,
                        at: token.at,
                    },
                    render_frame: source,
                },
                1,
                Unavailable::PoolBusy,
                true,
            );
        }
        assert_eq!(bridge.lock().gpu.len(), FRAME_HISTORY);
        assert_eq!(bridge.lock().sampling.dropped, 400);
        assert!(bridge.begin_gpu(token(1_001, 1)));
        bridge.lock().close();
        bridge.lock().close();
        let state = bridge.lock();
        assert_eq!(state.sampling.pending, 0);
        assert_eq!(state.sampling.failed, 1);
        assert!(matches!(
            state.gpu.back().unwrap().render_graph,
            Reading::Unavailable(Unavailable::PendingAtShutdown)
        ));
        drop(state);
        assert!(!bridge.begin_gpu(token(1_002, 2)));
    }
}
