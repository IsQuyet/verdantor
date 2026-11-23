use std::time::Instant;

use bevy::{
    app::{App, SubApp},
    ecs::{
        schedule::{IntoScheduleConfigs, Schedule, ScheduleLabel},
        system::{Res, ResMut},
        world::World,
    },
    prelude::Resource,
    render::{
        Render, RenderSystems,
        pipelined_rendering::RenderExtractApp,
        renderer::{RenderGraph, RenderGraphSystems},
        view::window::prepare_windows,
    },
};

use super::super::{
    clock::{DiagnosticsControl, FrameClock},
    model::{CpuMetric, Unavailable},
    observation::{FrameObservations, SourceFrame},
};
use super::{
    bridge::{RenderBridge, RenderFrame},
    gpu,
};

/// 即使没有源帧也覆盖旧值，不能将先前的 `FrameStamp` 挪给本轮提取。
#[derive(Clone, Copy, Default, Resource)]
pub(super) struct ExtractedFrame {
    pub source: Option<SourceFrame>,
    pub enabled: bool,
}

#[derive(Resource)]
pub(super) struct RenderTimingState {
    next_render_frame: Option<u64>,
    next_device_epoch: Option<u64>,
    pub active: Option<RenderFrame>,
    pub enabled: bool,
    pub graph_seen: bool,
    window_started: Option<Instant>,
    submit_started: Option<Instant>,
}

impl Default for RenderTimingState {
    fn default() -> Self {
        Self {
            next_render_frame: Some(0),
            next_device_epoch: Some(1),
            active: None,
            enabled: false,
            graph_seen: false,
            window_started: None,
            submit_started: None,
        }
    }
}

impl RenderTimingState {
    fn begin_update(&mut self, extracted: ExtractedFrame) {
        self.active = None;
        self.enabled = extracted.enabled;
        self.graph_seen = false;
        self.window_started = None;
        self.submit_started = None;
        if let (Some(source), Some(render_frame)) = (extracted.source, self.next_render_frame) {
            self.next_render_frame = render_frame.checked_add(1);
            self.active = Some(RenderFrame {
                stamp: source.stamp,
                context: source.context,
                sequence: render_frame,
            });
        }
    }

    pub fn take_device_epoch(&mut self) -> Option<u64> {
        let epoch = self.next_device_epoch?;
        self.next_device_epoch = epoch.checked_add(1);
        Some(epoch)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, ScheduleLabel)]
struct TimedRenderUpdate;

fn extracted_frame(main: &World) -> ExtractedFrame {
    ExtractedFrame {
        source: main
            .get_resource::<FrameClock>()
            .and_then(FrameClock::current)
            .and_then(|stamp| main.get_resource::<FrameObservations>()?.current(stamp))
            .map(|observation| observation.source),
        enabled: main
            .get_resource::<DiagnosticsControl>()
            .is_some_and(DiagnosticsControl::enabled),
    }
}

pub(super) fn install_render_wrappers(render_app: &mut SubApp, bridge: &RenderBridge) {
    if let Some(mut original) = render_app.take_extract() {
        let bridge = bridge.clone();
        render_app.set_extract(move |main, render| {
            let extracted = extracted_frame(main);
            render.insert_resource(extracted);
            let started = Instant::now();
            original(main, render);
            let elapsed = started.elapsed();
            if let Some(source) = extracted.source.filter(|_| extracted.enabled) {
                bridge.cpu(source.stamp, CpuMetric::RenderExtract, elapsed);
            }
        });
    } else {
        bridge.status(Unavailable::Failed(
            "RenderApp has no extraction callback".to_owned(),
        ));
    }

    if let Some(original_label) = render_app.update_schedule {
        let mut wrapper = Schedule::new(TimedRenderUpdate);
        wrapper.add_systems(move |world: &mut World| {
            let extracted = *world.resource::<ExtractedFrame>();
            world
                .resource_mut::<RenderTimingState>()
                .begin_update(extracted);
            let started = Instant::now();
            // 保留原恢复状态机、调度顺序与调用次数，不复制其内部运行逻辑。
            world.run_schedule(original_label);
            let elapsed = started.elapsed();
            if let Some(source) = extracted.source.filter(|_| extracted.enabled) {
                world.resource::<RenderBridge>().cpu(
                    source.stamp,
                    CpuMetric::RenderSchedule,
                    elapsed,
                );
            }
            gpu::finish_without_graph(world);
        });
        render_app.add_schedule(wrapper);
        render_app.update_schedule = Some(TimedRenderUpdate.intern());
    } else {
        bridge.status(Unavailable::Failed(
            "RenderApp has no default update schedule".to_owned(),
        ));
    }

    render_app
        .add_systems(
            Render,
            (
                begin_window_preparation.before(prepare_windows),
                end_window_preparation.after(prepare_windows),
            )
                .in_set(RenderSystems::PrepareViews),
        )
        .add_systems(
            RenderGraph,
            (
                begin_submit_phase
                    .after(RenderGraphSystems::Render)
                    .after(gpu::DrawTimestampEnd)
                    .before(RenderGraphSystems::Submit),
                end_submit_phase
                    .after(RenderGraphSystems::Submit)
                    .before(RenderGraphSystems::Finish),
            ),
        );
}

pub(super) fn install_sync_wrapper(app: &mut App, bridge: &RenderBridge) {
    let Some(extract_app) = app.get_sub_app_mut(RenderExtractApp) else {
        return;
    };
    let Some(mut original) = extract_app.take_extract() else {
        return;
    };
    let bridge = bridge.clone();
    extract_app.set_extract(move |main, extract| {
        let extracted = extracted_frame(main);
        let started = Instant::now();
        original(main, extract);
        let elapsed = started.elapsed();
        if let Some(source) = extracted.source.filter(|_| extracted.enabled) {
            // 包括等 render world 返回、实际提取与发送，不命名为纯等待或 GPU wait。
            bridge.cpu(source.stamp, CpuMetric::RenderSyncDispatch, elapsed);
        }
    });
}

fn begin_window_preparation(mut state: ResMut<RenderTimingState>) {
    state.window_started = (state.enabled && state.active.is_some()).then(Instant::now);
}

fn end_window_preparation(mut state: ResMut<RenderTimingState>, bridge: Res<RenderBridge>) {
    let bridge = bridge.into_inner();
    if let (Some(frame), Some(started)) = (state.active, state.window_started.take()) {
        bridge.cpu(frame.stamp, CpuMetric::WindowPreparation, started.elapsed());
    }
}

fn begin_submit_phase(mut state: ResMut<RenderTimingState>) {
    state.submit_started = (state.enabled && state.active.is_some()).then(Instant::now);
}

fn end_submit_phase(mut state: ResMut<RenderTimingState>, bridge: Res<RenderBridge>) {
    let bridge = bridge.into_inner();
    if let (Some(frame), Some(started)) = (state.active, state.submit_started.take()) {
        bridge.cpu(frame.stamp, CpuMetric::SubmitPhase, started.elapsed());
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::developer_tools::{
        clock::FrameStamp,
        model::{FrameContext, FrameId},
    };

    fn source(id: u64) -> SourceFrame {
        SourceFrame {
            stamp: FrameStamp {
                id: FrameId(id),
                at: Duration::ZERO,
            },
            context: FrameContext::unobserved(),
        }
    }

    // 当前来源帧缺失时清除上一轮渲染身份。
    #[test]
    fn missing_source_frame_clears_the_previous_render_identity() {
        let mut state = RenderTimingState::default();
        state.begin_update(ExtractedFrame {
            source: Some(source(5)),
            enabled: true,
        });
        assert_eq!(state.active.unwrap().stamp.id, FrameId(5));
        state.begin_update(ExtractedFrame {
            source: None,
            enabled: true,
        });
        assert!(state.active.is_none());
    }

    // 渲染与设备计数器到达最大值后停止分配，保持身份唯一性。
    #[test]
    fn render_and_device_counters_do_not_wrap() {
        let mut state = RenderTimingState {
            next_render_frame: Some(u64::MAX),
            next_device_epoch: Some(u64::MAX),
            ..RenderTimingState::default()
        };
        let extracted = ExtractedFrame {
            source: Some(source(1)),
            enabled: true,
        };
        state.begin_update(extracted);
        assert_eq!(state.active.unwrap().sequence, u64::MAX);
        state.begin_update(extracted);
        assert!(state.active.is_none());
        assert_eq!(state.take_device_epoch(), Some(u64::MAX));
        assert_eq!(state.take_device_epoch(), None);
    }

    // 默认调度包装每轮恰好调用一次原始调度。
    #[test]
    fn default_schedule_wrapper_calls_the_original_once() {
        use bevy::ecs::schedule::SingleThreadedExecutor;

        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, ScheduleLabel)]
        struct OriginalUpdate;
        #[derive(Default, Resource)]
        struct Calls(usize);
        let bridge = RenderBridge::default();
        let mut render = SubApp::new();
        render.insert_resource(bridge.clone());
        render.init_resource::<Calls>();
        render.init_resource::<RenderTimingState>();
        render.insert_resource(ExtractedFrame {
            source: Some(source(8)),
            enabled: true,
        });
        let mut original = Schedule::new(OriginalUpdate);
        original.set_executor(SingleThreadedExecutor::new());
        original.add_systems(|mut calls: ResMut<Calls>| calls.0 += 1);
        render.add_schedule(original);
        render.update_schedule = Some(OriginalUpdate.intern());
        install_render_wrappers(&mut render, &bridge);
        render
            .get_schedule_mut(TimedRenderUpdate)
            .unwrap()
            .set_executor(SingleThreadedExecutor::new());
        render.run_default_schedule();
        assert_eq!(render.world().resource::<Calls>().0, 1);
        render.run_default_schedule();
        assert_eq!(render.world().resource::<Calls>().0, 2);
    }

    // 提取包装每轮调用原逻辑一次，仅复制当前完整匹配的来源观察。
    #[test]
    fn extraction_wrapper_calls_the_original_once_and_copies_no_stale_frame() {
        use bevy::ecs::system::RunSystemOnce;

        #[derive(Default, Resource)]
        struct Calls(usize);
        let bridge = RenderBridge::default();
        let mut render = SubApp::new();
        render.init_resource::<Calls>();
        render.set_extract(|_, render| render.resource_mut::<Calls>().0 += 1);
        install_render_wrappers(&mut render, &bridge);
        let mut main = World::new();
        main.init_resource::<FrameClock>();
        main.init_resource::<FrameObservations>();
        main.insert_resource(DiagnosticsControl {
            workspace_requested: true,
            console: false,
            recording: false,
        });
        render.extract(&mut main);
        assert_eq!(render.world().resource::<Calls>().0, 1);
        assert!(render.world().resource::<ExtractedFrame>().source.is_none());
        let stamp = main.resource_mut::<FrameClock>().begin_frame().unwrap();
        main.run_system_once(crate::developer_tools::observation::collect_source_frame)
            .unwrap();
        render.extract(&mut main);
        assert_eq!(render.world().resource::<Calls>().0, 2);
        let extracted = render.world().resource::<ExtractedFrame>().source.unwrap();
        let observed = main.resource::<FrameObservations>().current(stamp).unwrap();
        assert_eq!(extracted.stamp, stamp);
        assert_eq!(extracted.context, observed.source.context);
        // 身份已推进而上下文尚未固定时，旧上下文不能挪给新帧。
        main.resource_mut::<FrameClock>().begin_frame().unwrap();
        render.extract(&mut main);
        assert_eq!(render.world().resource::<Calls>().0, 3);
        assert!(render.world().resource::<ExtractedFrame>().source.is_none());
    }
}
