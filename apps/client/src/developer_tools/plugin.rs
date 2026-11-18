use bevy::prelude::*;

use super::{
    clock::{DiagnosticsControl, DiagnosticsSet, FrameClock},
    collect,
    model::{GameInputPolicy, Telemetry},
};
use crate::runtime::ClientRuntime;

/// 无窗口客户端与图形客户端共用同一个时钟、CPU 帧和低频库存采集器。
pub(crate) fn install_core(app: &mut App, console: bool) {
    app.init_resource::<FrameClock>()
        .init_resource::<Telemetry>()
        .init_resource::<GameInputPolicy>()
        .insert_resource(DiagnosticsControl {
            enabled: console,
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
            collect::collect_snapshots.in_set(DiagnosticsSet::Collect),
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
    mut telemetry: ResMut<'_, Telemetry>,
) {
    let clock = clock.into_inner();
    let runtime = runtime.into_inner();
    telemetry.at = clock.elapsed();
    if let Some(stamp) = clock.current()
        && let Some(diagnostics) = runtime.diagnostics()
    {
        telemetry.push_cpu(diagnostics.cpu_frame(stamp));
    }
}
