use bevy::prelude::*;

use super::{
    clock::{DiagnosticsControl, DiagnosticsSet, FrameClock},
    collect,
    model::{CpuMetric, Telemetry},
    observation::{self, FrameObservations},
};
use crate::runtime::ClientRuntime;

/// 无窗口客户端与图形客户端共用同一个时钟、CPU 帧和低频库存采集器。
pub(crate) fn install_core(app: &mut App, console: bool) {
    app.init_resource::<FrameClock>()
        .init_resource::<FrameObservations>()
        .init_resource::<Telemetry>()
        .insert_resource(DiagnosticsControl {
            workspace_requested: false,
            console,
            recording: false,
        })
        .configure_sets(
            Last,
            (
                DiagnosticsSet::Collect,
                DiagnosticsSet::EndFrame,
                DiagnosticsSet::Publish,
            )
                .chain(),
        )
        .add_systems(First, begin_frame.in_set(DiagnosticsSet::BeginFrame))
        .add_systems(
            Last,
            (
                collect::collect_snapshots,
                observation::collect_source_frame,
            )
                .chain()
                .in_set(DiagnosticsSet::Collect),
        )
        .add_systems(Last, publish_cpu.in_set(DiagnosticsSet::Publish));
    #[cfg(feature = "devtools")]
    app.add_systems(
        Last,
        super::report::export_requested.after(DiagnosticsSet::Publish),
    );
}

/// 图形扩展仅在 `DefaultPlugins` 后安装，不使无头流水依赖窗口或 `RenderDevice`。
pub(crate) fn install_graphics(app: &mut App, initially_open: bool, interactive: bool) {
    #[cfg(feature = "telemetry")]
    super::render_timing::install(app);
    #[cfg(feature = "devtools")]
    if interactive {
        super::ui::install(app, initially_open);
    }
    #[cfg(not(feature = "devtools"))]
    let _ = (app, initially_open, interactive);
}

fn begin_frame(mut clock: ResMut<'_, FrameClock>) {
    clock.begin_frame();
}

fn publish_cpu(
    clock: Res<'_, FrameClock>,
    runtime: Res<'_, ClientRuntime>,
    observations: Res<'_, FrameObservations>,
    mut telemetry: ResMut<'_, Telemetry>,
) {
    let clock = clock.into_inner();
    let runtime = runtime.into_inner();
    telemetry.at = clock.elapsed();
    if let Some(stamp) = clock.current()
        && let Some(observation) = observations.into_inner().current(stamp)
        && let Some(diagnostics) = runtime.diagnostics()
    {
        let mut frame = diagnostics.cpu_frame(stamp);
        frame.context = observation.source.context;
        frame.spans[CpuMetric::DeveloperUi.index()] = observation.ui_work;
        frame.spans[CpuMetric::InventoryCollection.index()] = observation.inventory_work;
        telemetry.push_cpu(frame);
    }
}
