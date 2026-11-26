use std::{
    fs::OpenOptions,
    io::{self, BufWriter, Write},
    path::Path,
    time::Duration,
};

use serde::Serialize;

use super::model::{CpuMetric, FRAME_HISTORY, Telemetry};

#[derive(Serialize)]
struct CpuMetricDefinition {
    index: usize,
    metric: CpuMetric,
    label: &'static str,
    instrumented: bool,
}

/// 本地诊断报告的版本与单位只在此定义，UI 和无头验证消费同型的采集结果。
#[derive(Serialize)]
struct Report<'a> {
    schema_version: u32,
    application_version: &'static str,
    telemetry_feature: bool,
    devtools_feature: bool,
    captured_at: Duration,
    capture_scope: &'static str,
    retention: &'static str,
    time_basis: &'static str,
    duration_encoding: &'static str,
    memory_unit: &'static str,
    frame_history_capacity: usize,
    cpu_metrics: Vec<CpuMetricDefinition>,
    accounting: &'static str,
    telemetry: &'a Telemetry,
}

pub(crate) fn write_report(path: &Path, telemetry: &Telemetry, at: Duration) -> io::Result<()> {
    let report = Report {
        schema_version: 1,
        application_version: env!("CARGO_PKG_VERSION"),
        telemetry_feature: cfg!(feature = "telemetry"),
        devtools_feature: cfg!(feature = "ui"),
        captured_at: at,
        capture_scope: "bounded_snapshot",
        retention: "CPU and GPU independently retain bounded tails, which may start at different source frames; low-frequency inventories and flow retain only their latest observation; this is not a complete session trace",
        time_basis: "monotonic duration since diagnostic session start; source frame IDs are authoritative",
        duration_encoding: "Duration objects contain integer secs and nanos",
        memory_unit: "bytes",
        frame_history_capacity: FRAME_HISTORY,
        cpu_metrics: CpuMetric::ALL
            .into_iter()
            .map(|metric| CpuMetricDefinition {
                index: metric.index(),
                metric,
                label: metric.label(),
                instrumented: metric.instrumented(),
            })
            .collect(),
        accounting: "CPU wall spans may overlap. MainSchedule retains observation work inside its existing First-to-Last envelope. DeveloperUi measures only the workspace update, excluding other egui systems and GPU composition. InventoryCollection measures only the one-second main-world inventory collection, excluding flow sampling and background OS sampling. These two spans are partial observation costs, not total diagnostic overhead, and subtracting them cannot reconstruct unobserved performance. CPU and GPU contexts are copied from the same source-frame observation, never from readback-time state. GPU draw and graph intervals exclude out-of-graph upload/present and are not GPU busy. Reachable payload, process working set/private commit, WDDM per-instance memory and GPU allocator allocations are distinct, non-additive accounting scopes. Untracked CPU owners/allocator overhead are not inferred as zero.",
        telemetry,
    };
    // 失败时保留部分报告以便诊断，不覆盖历史文件，也不触碰世界持久数据。
    let file = OpenOptions::new().write(true).create_new(true).open(path)?;
    let mut output = BufWriter::new(file);
    serde_json::to_writer_pretty(&mut output, &report).map_err(io::Error::other)?;
    output.write_all(b"\n")?;
    output.flush()
}

/// 正常退出后的单次报告回执，保留在 ECS 外，不等待后台查询或 GPU 回读。
pub struct ExitReportReceipt(std::sync::mpsc::Receiver<io::Result<std::path::PathBuf>>);

impl ExitReportReceipt {
    /// 获取正常退出后写入的诊断报告路径或写入错误。
    ///
    /// # Errors
    ///
    /// 当退出报告未能生成或写入磁盘失败时返回对应的 I/O 错误。
    pub fn finish(self) -> io::Result<std::path::PathBuf> {
        self.0
            .try_recv()
            .map_err(|error| io::Error::other(format!("退出诊断报告未生成：{error}")))?
    }
}

#[derive(bevy::prelude::Resource)]
struct ExitReport {
    pending_path: Option<std::path::PathBuf>,
    completion: std::sync::mpsc::SyncSender<io::Result<std::path::PathBuf>>,
}

/// CLI 与 UI 共用 `write_report`，采集不依赖工作区是否打开。
///
/// # Errors
///
/// 当目标 `App` 已安装过退出诊断报告时返回 `AlreadyExists` 错误。
pub fn install_exit_report(
    app: &mut bevy::prelude::App,
    path: &Path,
) -> io::Result<ExitReportReceipt> {
    use bevy::prelude::*;
    if app.world().contains_resource::<ExitReport>() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "此应用已安装退出诊断报告",
        ));
    }
    let (completion, receipt) = std::sync::mpsc::sync_channel(1);
    app.init_resource::<super::clock::FrameClock>()
        .init_resource::<super::clock::DiagnosticsControl>()
        .init_resource::<Telemetry>()
        .insert_resource(ExitReport {
            pending_path: Some(path.to_owned()),
            completion,
        })
        .add_systems(
            Last,
            export_on_exit
                .after(bevy::app::OnAppExitSystems)
                .after(super::clock::DiagnosticsSet::Publish),
        );
    let mut control = app
        .world_mut()
        .resource_mut::<super::clock::DiagnosticsControl>();
    control.recording = true;
    Ok(ExitReportReceipt(receipt))
}

fn export_on_exit(
    mut output: bevy::prelude::ResMut<'_, ExitReport>,
    clock: bevy::prelude::Res<'_, super::clock::FrameClock>,
    mut telemetry: bevy::prelude::ResMut<'_, Telemetry>,
    mut exits: bevy::prelude::MessageReader<'_, '_, bevy::prelude::AppExit>,
) {
    use super::model::{Reading, Unavailable};
    let clock = clock.into_inner();
    if exits.read().next().is_none() {
        return;
    }
    let Some(path) = output.pending_path.take() else {
        return;
    };
    let result = write_report(&path, &telemetry, clock.elapsed()).map(|()| path);
    telemetry.export_status = match &result {
        Ok(path) => Reading::Value(path.display().to_string()),
        Err(error) => Reading::Unavailable(Unavailable::Failed(error.to_string())),
    };
    if output.completion.try_send(result).is_err() {
        bevy::log::warn!("退出诊断报告的等待方已离开，结果仍保留在诊断状态中");
    }
}

#[cfg(feature = "ui")]
pub(super) fn export_requested(
    actions: Option<bevy::prelude::ResMut<'_, super::state::UiActions>>,
    clock: bevy::prelude::Res<'_, super::clock::FrameClock>,
    mut telemetry: bevy::prelude::ResMut<'_, Telemetry>,
) {
    use super::model::{Reading, Unavailable};
    let clock = clock.into_inner();
    let Some(mut actions) = actions else { return };
    if !actions.take_export_report_request() {
        return;
    }
    let outcome = (|| {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(io::Error::other)?;
        let path = std::env::current_dir()?.join(format!(
            "verdantor-diagnostics-{}-{}.json",
            now.as_secs(),
            now.subsec_nanos(),
        ));
        write_report(&path, &telemetry, clock.elapsed())?;
        Ok::<_, io::Error>(path)
    })();
    telemetry.export_status = match outcome {
        Ok(path) => {
            bevy::log::info!("诊断报告已保存：{}", path.display());
            Reading::Value(path.display().to_string())
        }
        Err(error) => {
            bevy::log::error!("诊断报告保存失败：{error}");
            Reading::Unavailable(Unavailable::Failed(error.to_string()))
        }
    };
}

#[cfg(test)]
mod tests {
    use super::super::model::{
        CpuFrame, FrameContext, FrameId, GpuFrame, GpuScope, Reading, Unavailable,
    };
    use super::*;

    fn report_app() -> bevy::prelude::App {
        use bevy::ecs::schedule::{Schedules, SingleThreadedExecutor};
        let mut app = bevy::prelude::App::new();
        for (_, schedule) in app.world_mut().resource_mut::<Schedules>().iter_mut() {
            schedule.set_executor(SingleThreadedExecutor::new());
        }
        app
    }

    // 退出报告独立录制有界遥测快照，重复退出仅完成一次写入。
    #[test]
    fn exit_report_records_without_ui_and_completes_only_once() {
        use bevy::prelude::AppExit;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("exit.json");
        let mut app = report_app();
        let receipt = install_exit_report(&mut app, &path).unwrap();
        assert!(install_exit_report(&mut app, &dir.path().join("second.json")).is_err());
        assert!(
            app.world()
                .resource::<super::super::clock::DiagnosticsControl>()
                .enabled()
        );
        assert!(
            app.world()
                .resource::<super::super::clock::DiagnosticsControl>()
                .recording
        );
        assert!(!path.exists());
        app.world_mut()
            .resource_mut::<Telemetry>()
            .push_cpu(CpuFrame::empty(FrameId(17), Duration::from_secs(1)));
        app.world_mut().write_message(AppExit::Success);
        app.update();
        let first = std::fs::read(&path).unwrap();
        assert_eq!(receipt.finish().unwrap(), path);
        let json: serde_json::Value = serde_json::from_slice(&first).unwrap();
        assert_eq!(json["telemetry"]["cpu"][0]["id"], 17);
        assert_eq!(json["capture_scope"], "bounded_snapshot");
        assert!(
            json["retention"]
                .as_str()
                .unwrap()
                .contains("not a complete session trace")
        );
        app.world_mut().write_message(AppExit::Success);
        app.update();
        assert_eq!(std::fs::read(&path).unwrap(), first);
    }

    // 退出报告遇已有文件时返回写入失败，并保留已有证据。
    #[test]
    fn exit_report_returns_write_failure_and_preserves_the_existing_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("previous.json");
        std::fs::write(&path, b"previous evidence").unwrap();
        let mut app = report_app();
        let receipt = install_exit_report(&mut app, &path).unwrap();
        app.world_mut()
            .write_message(bevy::prelude::AppExit::Success);
        app.update();
        assert_eq!(
            receipt.finish().unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );
        assert_eq!(std::fs::read(&path).unwrap(), b"previous evidence");
        assert!(matches!(
            app.world().resource::<Telemetry>().export_status,
            Reading::Unavailable(Unavailable::Failed(_))
        ));
    }

    // 报告保留来源帧、缺样原因、真实零值及明确单位和时间精度。
    #[test]
    fn report_preserves_source_frames_missing_values_and_exact_units() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("report.json");
        let mut telemetry = Telemetry::default();
        telemetry.push_cpu(CpuFrame::empty(FrameId(7), Duration::from_secs(1)));
        telemetry.push_gpu(GpuFrame {
            id: FrameId(4),
            render_frame: 5,
            device_epoch: 2,
            at: Duration::from_millis(9),
            context: FrameContext::unobserved(),
            scope: GpuScope::RenderGraphQueueElapsed,
            draw_commands: Reading::Value(Duration::ZERO),
            render_graph: Reading::Unavailable(Unavailable::MapFailed),
        });
        write_report(&path, &telemetry, Duration::from_nanos(11)).unwrap();
        let json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(json["schema_version"], 1);
        assert_eq!(json["memory_unit"], "bytes");
        assert_eq!(
            json["cpu_metrics"][0]["index"],
            CpuMetric::MainSchedule.index()
        );
        assert_eq!(json["cpu_metrics"][0]["metric"], "MainSchedule");
        assert_eq!(json["frame_history_capacity"], FRAME_HISTORY);
        assert_eq!(json["captured_at"]["nanos"], 11);
        assert_eq!(json["telemetry"]["cpu"][0]["id"], 7);
        assert_eq!(json["telemetry"]["gpu"][0]["id"], 4);
        assert_eq!(
            json["telemetry"]["gpu"][0]["draw_commands"]["Value"]["secs"],
            0
        );
        assert_eq!(
            json["telemetry"]["gpu"][0]["render_graph"]["Unavailable"],
            "MapFailed"
        );
    }

    // 报告保留 CPU/GPU 来源上下文，并明确各部分观察耗时及未插桩状态。
    #[test]
    fn report_preserves_context_and_names_partial_observation_costs() {
        use super::super::model::{ContextFact, GameCameraContext, UiState, WindowContext};

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("context.json");
        let context = FrameContext {
            window: ContextFact::Value(WindowContext {
                physical_size: [1600, 900],
                scale_factor: 1.5,
                focused: false,
            }),
            game_camera: ContextFact::Value(GameCameraContext {
                is_active: false,
                viewport: None,
            }),
            ui: UiState::Unavailable,
        };
        let mut cpu = CpuFrame::empty(FrameId(9), Duration::from_secs(1));
        cpu.context = context;
        cpu.spans[CpuMetric::MainSchedule.index()] = Some(Duration::from_millis(10));
        cpu.spans[CpuMetric::DeveloperUi.index()] = Some(Duration::from_millis(2));
        cpu.spans[CpuMetric::InventoryCollection.index()] = Some(Duration::from_millis(3));
        let mut telemetry = Telemetry::default();
        telemetry.push_gpu(GpuFrame {
            id: cpu.id,
            render_frame: 7,
            device_epoch: 1,
            at: cpu.at,
            context,
            scope: GpuScope::RenderGraphQueueElapsed,
            draw_commands: Reading::Unavailable(Unavailable::PendingAtShutdown),
            render_graph: Reading::Unavailable(Unavailable::PendingAtShutdown),
        });
        telemetry.push_cpu(cpu);
        write_report(&path, &telemetry, Duration::from_secs(2)).unwrap();
        let json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let cpu = &json["telemetry"]["cpu"][0];
        let gpu = &json["telemetry"]["gpu"][0];
        assert_eq!(cpu["context"], serde_json::to_value(context).unwrap());
        assert_eq!(gpu["context"], cpu["context"]);
        assert_eq!(json["telemetry_feature"], cfg!(feature = "telemetry"));
        assert_eq!(json["devtools_feature"], cfg!(feature = "ui"));
        assert_eq!(
            json["cpu_metrics"][CpuMetric::Present.index()]["instrumented"],
            false
        );
        assert_eq!(
            json["telemetry"]["gpu_passes"]["Unavailable"],
            "NotInstrumented"
        );
        for (metric, nanos) in [
            (CpuMetric::MainSchedule, 10_000_000),
            (CpuMetric::DeveloperUi, 2_000_000),
            (CpuMetric::InventoryCollection, 3_000_000),
        ] {
            assert_eq!(cpu["spans"][metric.index()]["nanos"], nanos);
            assert_eq!(json["cpu_metrics"][metric.index()]["label"], metric.label());
        }
        let accounting = json["accounting"].as_str().unwrap();
        assert!(accounting.contains("partial observation costs"));
        assert!(accounting.contains("cannot reconstruct unobserved performance"));
    }

    // 报告写入遇已有目标时返回 AlreadyExists，原证据字节保持完整。
    #[test]
    fn report_refuses_to_overwrite_previous_evidence() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("report.json");
        std::fs::write(&path, b"previous evidence").unwrap();
        let error = write_report(&path, &Telemetry::default(), Duration::ZERO).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(std::fs::read(path).unwrap(), b"previous evidence");
    }
}
