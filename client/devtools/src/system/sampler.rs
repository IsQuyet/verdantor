use std::time::Duration;

use bevy::{
    prelude::{App, IntoScheduleConfigs, Res, ResMut, Resource, Update},
    render::renderer::RenderDevice,
};

use system_memory::{Measurement, MemorySampler, SampleError, SampleMode, ShutdownHandle};

use crate::{
    clock::{DiagnosticsControl, DiagnosticsSet, FrameClock},
    model::{Observed, Reading, Telemetry, Unavailable},
};

const SAMPLE_INTERVAL: Duration = Duration::from_secs(1);

#[derive(Resource)]
struct SystemSampler(MemorySampler);

/// 为应用注册一个低频 OS 采样器，并移交 ECS 外的唯一线程关闭句柄。
///
/// 首次安装返回 Some，重复安装返回 None，不增加线程或 collect 系统。
/// 默认关闭只启动休眠线程，不连接 WMI。启用后每次查询完成至少一秒再查询，
/// 关闭界面只暂停查询，不销毁连接或重建线程。
///
/// `App::run` 会把原 World 移交 runner，调用者必须在 run 前保留返回句柄，
/// 在正常返回或捕获 panic 后调用 `ShutdownHandle::shutdown`，而不是再查空 App。
#[must_use = "请在 App::run 之前保留关闭句柄"]
pub fn install(app: &mut App) -> Option<ShutdownHandle> {
    if app.world().contains_resource::<SystemSampler>() {
        return None;
    }
    app.init_resource::<FrameClock>()
        .init_resource::<DiagnosticsControl>()
        .init_resource::<Telemetry>();
    let origin = app.world().resource::<FrameClock>().origin();
    let mut worker = MemorySampler::spawn(origin, SAMPLE_INTERVAL);
    let shutdown = worker.take_shutdown_handle();
    app.insert_resource(SystemSampler(worker))
        .add_systems(Update, collect.in_set(DiagnosticsSet::Publish));
    shutdown
}

fn collect(
    control: Res<DiagnosticsControl>,
    device: Option<Res<RenderDevice>>,
    mut sampler: ResMut<SystemSampler>,
    mut telemetry: ResMut<Telemetry>,
) {
    let control = control.into_inner();
    let device = device.map(Res::into_inner);
    if sampler.0.is_closing() {
        return;
    }
    let mode = if !control.enabled() {
        SampleMode::Paused
    } else if device.is_none() {
        SampleMode::ProcessOnly
    } else {
        SampleMode::ProcessAndGpu
    };
    if sampler.0.configure(mode) {
        telemetry.process = Reading::Unavailable(Unavailable::NotSampled);
        telemetry.gpu_process = Reading::Unavailable(Unavailable::NotSampled);
    }
    if mode == SampleMode::Paused {
        telemetry.process = Reading::Unavailable(Unavailable::Disabled);
        telemetry.gpu_process = Reading::Unavailable(if device.is_none() {
            Unavailable::NoRenderDevice
        } else {
            Unavailable::Disabled
        });
        return;
    }
    match sampler.0.latest() {
        Ok(Some(snapshot)) => {
            telemetry.process = reading(snapshot.process);
            telemetry.gpu_process = snapshot
                .gpu
                .map_or(Reading::Unavailable(Unavailable::NotSampled), reading);
        }
        Ok(None) => {}
        Err(error) => {
            let reason = unavailable(error);
            telemetry.process = Reading::Unavailable(reason.clone());
            telemetry.gpu_process = Reading::Unavailable(reason);
        }
    }
    if device.is_none() {
        telemetry.gpu_process = Reading::Unavailable(Unavailable::NoRenderDevice);
    }
}

fn reading<T>(sample: Result<Measurement<T>, SampleError>) -> Reading<Observed<T>> {
    match sample {
        Ok(Measurement { at, value }) => Reading::Value(Observed { at, value }),
        Err(error) => Reading::Unavailable(unavailable(error)),
    }
}

fn unavailable(error: SampleError) -> Unavailable {
    match error {
        SampleError::Unsupported(reason) => Unavailable::Unsupported(reason),
        SampleError::Failed(reason) => Unavailable::Failed(reason),
    }
}
