use bevy::{
    app::{App, First, Last, OnAppExitSystems},
    ecs::schedule::IntoScheduleConfigs,
    render::{RenderApp, RenderStartup},
};

use super::super::{
    clock::DiagnosticsSet,
    model::{Reading, Telemetry, Unavailable},
};
use super::{
    bridge::{self, RenderBridge},
    cpu, gpu,
};

/// 在 `DefaultPlugins` 之后、pipelined rendering 的 cleanup 之前安装。
pub(in crate::developer_tools) fn install(app: &mut App) {
    if app.world().contains_resource::<RenderBridge>() {
        return;
    }

    let bridge = RenderBridge::default();
    app.insert_resource(bridge.clone())
        .init_resource::<Telemetry>()
        .add_systems(
            First,
            bridge::drain_main_world.after(DiagnosticsSet::BeginFrame),
        )
        .add_systems(
            Last,
            bridge::drain_at_exit
                .in_set(OnAppExitSystems)
                .after(DiagnosticsSet::Publish),
        );

    let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
        bridge.no_render_device();
        app.world_mut().resource_mut::<Telemetry>().gpu_status =
            Reading::Unavailable(Unavailable::NoRenderDevice);
        return;
    };

    bridge.render_app_available();
    render_app
        .insert_resource(bridge.clone())
        .init_resource::<cpu::RenderTimingState>()
        .init_resource::<cpu::ExtractedFrame>()
        .add_systems(RenderStartup, gpu::initialize_pool);
    cpu::install_render_wrappers(render_app, &bridge);
    gpu::install_systems(render_app);
    cpu::install_sync_wrapper(app, &bridge);
}

#[cfg(test)]
mod tests {
    use super::*;

    // 缺少 RenderApp 时安装保持幂等，GPU 状态为无设备且采样次数为零。
    #[test]
    fn installing_without_a_render_app_never_claims_a_gpu_sample() {
        let mut app = App::new();
        install(&mut app);
        install(&mut app);
        let telemetry = app.world().resource::<Telemetry>();
        assert!(telemetry.gpu.is_empty());
        assert!(matches!(
            telemetry.gpu_status,
            Reading::Unavailable(Unavailable::NoRenderDevice)
        ));
        assert_eq!(telemetry.gpu_sampling.attempted, 0);
    }
}
