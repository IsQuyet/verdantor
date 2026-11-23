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
        CpuMetric, FRAME_HISTORY, FrameContext, GpuFrame, GpuSampling, GpuScope, Reading,
        Telemetry, Unavailable,
    },
};

pub(super) const SLOT_COUNT: usize = 4;
const CPU_BRIDGE_CAPACITY: usize = FRAME_HISTORY * CpuMetric::ALL.len();

#[derive(Clone, Copy)]
pub(super) struct RenderFrame {
    pub stamp: FrameStamp,
    pub context: FrameContext,
    pub sequence: u64,
}

impl RenderFrame {
    pub fn gpu_source(self, device_epoch: u64, slot: usize, generation: u64) -> GpuSource {
        GpuSource {
            token: FrameToken {
                source: self.stamp.id,
                at: self.stamp.at,
                render_frame: self.sequence,
                device_epoch,
                slot,
                generation,
            },
            context: self.context,
        }
    }

    pub fn gpu(self, device_epoch: u64, reason: Unavailable) -> GpuFrame {
        GpuFrame {
            id: self.stamp.id,
            render_frame: self.sequence,
            device_epoch,
            at: self.stamp.at,
            context: self.context,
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

/// 查询身份保持 Eq，上下文独立随槽位存活，不参与代际匹配。
#[derive(Debug, Clone, Copy)]
pub(super) struct GpuSource {
    pub token: FrameToken,
    pub context: FrameContext,
}

impl GpuSource {
    pub fn gpu(self, reason: Unavailable) -> GpuFrame {
        GpuFrame {
            id: self.token.source,
            render_frame: self.token.render_frame,
            device_epoch: self.token.device_epoch,
            at: self.token.at,
            context: self.context,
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
    active: [Option<GpuSource>; SLOT_COUNT],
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

    fn finish_gpu(&mut self, token: FrameToken, mut frame: GpuFrame) {
        let Some(source) = self
            .active
            .get(token.slot)
            .copied()
            .flatten()
            .filter(|source| source.token == token)
        else {
            return;
        };
        // 槽位持有录制开始时的权威上下文，结果到达时不引入另一帧的环境。
        frame.context = source.context;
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
            if let Some(source) = self.active[slot] {
                self.finish_gpu(source.token, source.gpu(Unavailable::PendingAtShutdown));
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

    pub fn begin_gpu(&self, source: GpuSource) -> bool {
        let mut state = self.lock();
        let slot = source.token.slot;
        if state.closed || state.active[slot].is_some() {
            return false;
        }
        state.active[slot] = Some(source);
        state.update_pending();
        state.sampling.attempted = state.sampling.attempted.saturating_add(1);
        state.status = Reading::Unavailable(Unavailable::Pending);
        state.enqueue_gpu(source.gpu(Unavailable::Pending));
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
        control.is_some_and(|control| control.enabled()),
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
        control.is_some_and(|control| control.enabled()),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::developer_tools::model::{
        ContextFact, CpuFrame, FrameId, GameCameraContext, UiState, WindowContext,
    };

    fn source(frame: u64, generation: u64) -> GpuSource {
        RenderFrame {
            stamp: FrameStamp {
                id: FrameId(frame),
                at: Duration::from_millis(frame),
            },
            context: FrameContext {
                window: ContextFact::Value(WindowContext {
                    physical_size: [1280, 720],
                    scale_factor: 1.5,
                    focused: true,
                }),
                game_camera: ContextFact::Value(GameCameraContext {
                    is_active: true,
                    viewport: None,
                }),
                ui: UiState::Open,
            },
            sequence: frame,
        }
        .gpu_source(1, 0, generation)
    }

    // GPU 完成回报保留自身来源帧及上下文，旧代回报保持新代槽位有效。
    #[test]
    fn completion_keeps_its_source_frame_and_rejects_old_generation() {
        let bridge = RenderBridge::default();
        let first = source(2, 0);
        assert!(bridge.begin_gpu(first));
        bridge.finish_gpu(first.token, first.gpu(Unavailable::MapFailed));
        let mut second = source(7, 1);
        second.context.ui = UiState::Closed;
        assert!(bridge.begin_gpu(second));
        bridge.finish_gpu(first.token, first.gpu(Unavailable::MapFailed));
        let state = bridge.lock();
        assert_eq!(
            state.active[0].map(|source| source.token),
            Some(second.token)
        );
        assert_eq!(state.sampling.pending, 1);
        assert_eq!(state.gpu.back().unwrap().id, FrameId(7));
        assert_eq!(state.gpu.front().unwrap().context, first.context);
        assert_eq!(state.gpu.back().unwrap().context, second.context);
    }

    // 待回读、完成和关闭记录均保留槽位冻结的来源上下文。
    #[test]
    fn pending_completion_and_shutdown_retain_the_slot_source_context() {
        let bridge = RenderBridge::default();
        let first = source(3, 0);
        assert!(bridge.begin_gpu(first));
        assert_eq!(bridge.lock().gpu.back().unwrap().context, first.context);
        let mut completed = first.gpu(Unavailable::MapFailed);
        completed.context.ui = UiState::Closed;
        bridge.finish_gpu(first.token, completed);
        assert_eq!(bridge.lock().gpu.back().unwrap().context, first.context);
        let mut second = source(4, 1);
        second.context.ui = UiState::Unavailable;
        assert!(bridge.begin_gpu(second));
        bridge.lock().close();
        let state = bridge.lock();
        assert_eq!(state.gpu.back().unwrap().context, second.context);
        assert!(matches!(
            state.gpu.back().unwrap().render_graph,
            Reading::Unavailable(Unavailable::PendingAtShutdown)
        ));
    }

    // 各种 GPU 缺样原因均携带原渲染来源的帧号、时间和上下文。
    #[test]
    fn every_missing_gpu_record_carries_the_render_source_context() {
        let bridge = RenderBridge::default();
        let sample = source(9, 0);
        let frame = RenderFrame {
            stamp: FrameStamp {
                id: sample.token.source,
                at: sample.token.at,
            },
            context: sample.context,
            sequence: sample.token.render_frame,
        };
        for reason in [
            Unavailable::Disabled,
            Unavailable::NoRenderDevice,
            Unavailable::NotRendered,
            Unavailable::PoolBusy,
            Unavailable::MapFailed,
            Unavailable::InvalidTimestampOrder,
            Unavailable::DeviceRecreated,
            Unavailable::Unsupported("test device".to_owned()),
            Unavailable::Failed("test failure".to_owned()),
        ] {
            bridge.missing(frame, sample.token.device_epoch, reason, true);
            let state = bridge.lock();
            let gpu = state.gpu.back().unwrap();
            assert_eq!(gpu.id, sample.token.source);
            assert_eq!(gpu.at, sample.token.at);
            assert_eq!(gpu.context, sample.context);
        }
    }

    // CPU 合并仅补入已有主帧的渲染耗时，并保留主调度读数。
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

    // 桥接记录受固定容量约束，重复关闭只终结一次待回读槽位并拒绝新采样。
    #[test]
    fn bridges_keep_fixed_capacity_and_close_pending_once() {
        let bridge = RenderBridge::default();
        for frame in 0..1_000 {
            let sample = source(frame, 0);
            bridge.missing(
                RenderFrame {
                    stamp: FrameStamp {
                        id: sample.token.source,
                        at: sample.token.at,
                    },
                    context: sample.context,
                    sequence: frame,
                },
                1,
                Unavailable::PoolBusy,
                true,
            );
        }
        assert_eq!(bridge.lock().gpu.len(), FRAME_HISTORY);
        assert_eq!(bridge.lock().sampling.dropped, 400);
        let pending = source(1_001, 1);
        assert!(bridge.begin_gpu(pending));
        bridge.lock().close();
        bridge.lock().close();
        let state = bridge.lock();
        assert_eq!(state.sampling.pending, 0);
        assert_eq!(state.sampling.failed, 1);
        assert!(matches!(
            state.gpu.back().unwrap().render_graph,
            Reading::Unavailable(Unavailable::PendingAtShutdown)
        ));
        assert_eq!(state.gpu.back().unwrap().context, pending.context);
        drop(state);
        assert!(!bridge.begin_gpu(source(1_002, 2)));
    }
}
