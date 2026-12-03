use std::io::{self, Write};

use bevy::{
    app::OnAppExitSystems,
    diagnostic::{DiagnosticMeasurement, DiagnosticPath, DiagnosticsStore},
    platform::time::Instant,
    prelude::*,
    render::{
        diagnostic::RenderDiagnosticsPlugin,
        render_resource::WgpuFeatures,
        renderer::{RenderAdapterInfo, RenderDevice},
    },
};

use crate::runtime::ClientRuntime;

const SAMPLE_CAPACITY: usize = 256;
const REPORT_FRAMES: u64 = 240;
static PATHS: [DiagnosticPath; 8] = [
    DiagnosticPath::const_new("render/main_opaque_pass_3d/elapsed_gpu"),
    DiagnosticPath::const_new("render/main_opaque_pass_3d/elapsed_cpu"),
    DiagnosticPath::const_new("render/per_view_shadow_pass/elapsed_gpu"),
    DiagnosticPath::const_new("render/per_view_shadow_pass/elapsed_cpu"),
    DiagnosticPath::const_new("render/tonemapping/elapsed_gpu"),
    DiagnosticPath::const_new("render/tonemapping/elapsed_cpu"),
    DiagnosticPath::const_new("render/upscaling/elapsed_gpu"),
    DiagnosticPath::const_new("render/upscaling/elapsed_cpu"),
];

/// 在 `DefaultPlugins` 之后按显式诊断开关接入，不修改设备请求的 features。
pub(crate) fn install(app: &mut App) {
    if app.world().contains_resource::<RenderSpanDiagnostics>() {
        return;
    }
    if !app.is_plugin_added::<RenderDiagnosticsPlugin>() {
        app.add_plugins(RenderDiagnosticsPlugin);
    }
    app.init_resource::<DiagnosticsStore>();
    app.init_resource::<RenderSpanDiagnostics>();
    app.add_systems(Startup, report_adapter);
    // PreUpdate 同步原始回读。窗口 X 在 Last 的 ExitSystems 才发 AppExit，
    // 因此消费和报告一起放在正式退出屏障，避免 runner 结束后再无下一帧。
    app.add_systems(Last, collect_and_report.in_set(OnAppExitSystems));
}

struct RecentSamples {
    values: [f64; SAMPLE_CAPACITY],
    len: usize,
    next: usize,
}

impl Default for RecentSamples {
    fn default() -> Self {
        Self {
            values: [0.0; SAMPLE_CAPACITY],
            len: 0,
            next: 0,
        }
    }
}

#[derive(Debug)]
struct MillisecondSummary {
    mean: f64,
    p50: f64,
    p95: f64,
    p99: f64,
    max: f64,
}

impl RecentSamples {
    fn push(&mut self, value: f64) {
        self.values[self.next] = value;
        self.next = (self.next + 1) % SAMPLE_CAPACITY;
        self.len = (self.len + 1).min(SAMPLE_CAPACITY);
    }

    fn summary(&self) -> Option<MillisecondSummary> {
        if self.len == 0 {
            return None;
        }
        let mut sorted = self.values;
        let sorted = &mut sorted[..self.len];
        sorted.sort_unstable_by(f64::total_cmp);
        let percentile = |percent: usize| sorted[(self.len * percent).div_ceil(100) - 1];
        // 对非负有限样本递推均值，避免先求和导致有限输入的和溢出。
        let mean_ms = (1_u16..)
            .zip(sorted.iter())
            .fold(0.0, |mean, (count, value)| {
                mean + (value - mean) / f64::from(count)
            });
        Some(MillisecondSummary {
            mean: mean_ms,
            p50: percentile(50),
            p95: percentile(95),
            p99: percentile(99),
            max: sorted[self.len - 1],
        })
    }

    fn clear(&mut self) {
        self.len = 0;
        self.next = 0;
    }
}

#[derive(Default)]
struct PathMeasurements {
    cursor: Option<Instant>,
    observed: bool,
    recent: RecentSamples,
    recent_total: u64,
    recent_invalid: u64,
    total: u64,
    invalid_total: u64,
}

impl PathMeasurements {
    fn consume<'a>(&mut self, measurements: impl IntoIterator<Item = &'a DiagnosticMeasurement>) {
        self.observed = true;
        let previous_cursor = self.cursor;
        let mut maximum_time = previous_cursor;
        for measurement in measurements {
            // 同一次 Bevy sync 的所有测量共享时间，同名 shadow span 也必须全部接纳。
            if previous_cursor.is_some_and(|previous| measurement.time <= previous) {
                continue;
            }
            maximum_time =
                Some(maximum_time.map_or(measurement.time, |old| old.max(measurement.time)));
            self.recent_total = self.recent_total.saturating_add(1);
            self.total = self.total.saturating_add(1);
            let value = measurement.value;
            if value.is_finite() && value >= 0.0 {
                self.recent.push(value);
            } else {
                self.recent_invalid = self.recent_invalid.saturating_add(1);
                self.invalid_total = self.invalid_total.saturating_add(1);
            }
        }
        // 只在遍历结束后推进，不能用本轮已见时间过滤同一时间戳的其余样本。
        self.cursor = maximum_time;
    }

    fn clear_recent(&mut self) {
        self.recent.clear();
        self.recent_total = 0;
        self.recent_invalid = 0;
        // cursor、observed 与生命周期计数不会随报告窗口清空。
    }
}

#[derive(Resource)]
struct RenderSpanDiagnostics {
    paths: [PathMeasurements; PATHS.len()],
    frames: u64,
    final_reported: bool,
}

impl Default for RenderSpanDiagnostics {
    fn default() -> Self {
        Self {
            paths: std::array::from_fn(|_| PathMeasurements::default()),
            frames: 0,
            final_reported: false,
        }
    }
}

impl RenderSpanDiagnostics {
    fn collect(&mut self, store: &DiagnosticsStore) {
        for (path, samples) in PATHS.iter().zip(&mut self.paths) {
            if let Some(diagnostic) = store.get(path) {
                samples.consume(diagnostic.measurements());
            }
        }
    }

    fn finish_frame(&mut self, exiting: bool) -> io::Result<()> {
        self.finish_frame_to(exiting, &mut io::stdout().lock())
    }

    fn finish_frame_to(&mut self, exiting: bool, output: &mut impl Write) -> io::Result<()> {
        if self.final_reported {
            return Ok(());
        }
        self.frames = self.frames.saturating_add(1);
        let reason = if exiting {
            Some("app_exit")
        } else if self.frames.is_multiple_of(REPORT_FRAMES) {
            Some("periodic")
        } else {
            None
        };
        if let Some(reason) = reason {
            self.flush_to(reason, output)?;
            self.final_reported = exiting;
        }
        Ok(())
    }

    fn flush_to(&mut self, reason: &str, output: &mut impl Write) -> io::Result<()> {
        writeln!(
            output,
            "M5_RENDER_DIAG reason={reason} main_frames={} scope=individual_named_span source=Bevy_RenderDiagnostics raw_unit=ms sample_capacity={SAMPLE_CAPACITY} report_frames={REPORT_FRAMES} whole_frame=false upload=false aggregate_cross_spans=false total_includes_invalid=true asynchronous_readback=true",
            self.frames,
        )?;
        for (path, samples) in PATHS.iter().zip(&self.paths) {
            write!(
                output,
                "M5_RENDER_DIAG path={path} scope=individual_named_span raw_unit=ms observed={} recent_retained_count={} recent_total={} recent_invalid={} total={} invalid_total={} metrics=",
                samples.observed,
                samples.recent.len,
                samples.recent_total,
                samples.recent_invalid,
                samples.total,
                samples.invalid_total,
            )?;
            if let Some(summary) = samples.recent.summary() {
                writeln!(
                    output,
                    "mean_ms={} p50_ms={} p95_ms={} p99_ms={} max_ms={}",
                    summary.mean, summary.p50, summary.p95, summary.p99, summary.max,
                )?;
            } else {
                writeln!(output, "N/A")?;
            }
        }
        for samples in &mut self.paths {
            samples.clear_recent();
        }
        Ok(())
    }
}

fn report_adapter(
    adapter: Option<Res<'_, RenderAdapterInfo>>,
    device: Option<Res<'_, RenderDevice>>,
    mut runtime: ResMut<'_, ClientRuntime>,
) {
    let adapter = adapter.map(Res::into_inner);
    let device = device.map(Res::into_inner);
    let result = write_adapter(&mut io::stdout().lock(), adapter, device);
    if let Err(error) = result {
        runtime.fail(format!("渲染诊断设备信息输出失败：{error}"));
    }
}

fn write_adapter(
    output: &mut impl Write,
    adapter: Option<&RenderAdapterInfo>,
    device: Option<&RenderDevice>,
) -> io::Result<()> {
    if let Some(adapter) = adapter {
        writeln!(
            output,
            "M5_RENDER_DIAG adapter_name={:?} backend={:?} device_type={:?} driver={:?} driver_info={:?} vendor={} device={}",
            adapter.name,
            adapter.backend,
            adapter.device_type,
            adapter.driver,
            adapter.driver_info,
            adapter.vendor,
            adapter.device,
        )?;
    } else {
        writeln!(output, "M5_RENDER_DIAG adapter=N/A")?;
    }
    if let Some(device) = device {
        let features = device.features();
        writeln!(
            output,
            "M5_RENDER_DIAG features_source=enabled_RenderDevice timestamp_query={} timestamp_query_inside_passes={} timestamp_query_inside_encoders={} forced_features=false",
            features.contains(WgpuFeatures::TIMESTAMP_QUERY),
            features.contains(WgpuFeatures::TIMESTAMP_QUERY_INSIDE_PASSES),
            features.contains(WgpuFeatures::TIMESTAMP_QUERY_INSIDE_ENCODERS),
        )?;
    } else {
        writeln!(
            output,
            "M5_RENDER_DIAG enabled_device_features=N/A forced_features=false"
        )?;
    }
    Ok(())
}

fn collect_and_report(
    store: Res<'_, DiagnosticsStore>,
    mut diagnostics: ResMut<'_, RenderSpanDiagnostics>,
    mut exits: MessageReader<'_, '_, AppExit>,
    mut runtime: ResMut<'_, ClientRuntime>,
) {
    if diagnostics.final_reported {
        return;
    }
    diagnostics.collect(store.into_inner());
    let exiting = exits.read().count() > 0;
    if let Err(error) = diagnostics.finish_frame(exiting) {
        runtime.fail(format!("渲染诊断样本输出失败：{error}"));
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use bevy::diagnostic::Diagnostic;

    use super::*;

    fn measurement(time: Instant, value: f64) -> DiagnosticMeasurement {
        DiagnosticMeasurement { time, value }
    }

    // 同次同步的同时间戳样本全部接收，重读原始历史不重复计数。
    #[test]
    fn accepts_all_samples_with_same_timestamp_without_recounting() {
        let time = Instant::now();
        let batch = [1.0, 2.0, 3.0].map(|value| measurement(time, value));
        let mut samples = PathMeasurements::default();
        samples.consume(&batch);
        assert_eq!(samples.total, 3);
        assert_eq!(samples.recent.len, 3);
        assert_eq!(samples.cursor, Some(time));
        samples.consume(&batch);
        assert_eq!(samples.total, 3);
        assert_eq!(samples.recent.len, 3);
    }

    // 整批读取固定使用旧游标，不受本批顺序或重复时间戳影响。
    #[test]
    fn freezes_cursor_for_entire_batch() {
        let time = Instant::now();
        let later = time + Duration::from_millis(1);
        let batch = [
            measurement(later, 3.0),
            measurement(time, 1.0),
            measurement(later, 2.0),
        ];
        let mut samples = PathMeasurements::default();
        samples.consume(&batch);
        assert_eq!(samples.total, 3);
        assert_eq!(samples.cursor, Some(later));
    }

    // 汇总只清报告窗口，保留各路径游标与生命周期计数。
    #[test]
    fn flush_preserves_path_cursors_and_lifetime_counts() {
        let time = Instant::now();
        let mut store = DiagnosticsStore::default();
        let mut diagnostic = Diagnostic::new(PATHS[0].clone());
        diagnostic.add_measurement(measurement(time, 4.0));
        store.add(diagnostic);
        let mut consumer = RenderSpanDiagnostics::default();
        consumer.collect(&store);
        consumer.flush_to("test", &mut Vec::new()).unwrap();
        assert_eq!(consumer.paths[0].cursor, Some(time));
        assert_eq!(consumer.paths[0].total, 1);
        assert_eq!(consumer.paths[0].recent.len, 0);
        consumer.collect(&store);
        assert_eq!(consumer.paths[0].total, 1);
        assert_eq!(consumer.paths[0].recent.len, 0);
        assert!(consumer.paths[0].observed);
    }

    // 无原始样本输出 N/A，不捏造零毫秒。
    #[test]
    fn missing_samples_report_na_instead_of_zero() {
        let mut consumer = RenderSpanDiagnostics::default();
        let mut output = Vec::new();
        consumer.flush_to("empty", &mut output).unwrap();
        let output = String::from_utf8(output).unwrap();
        assert_eq!(output.matches("metrics=N/A").count(), PATHS.len());
        assert_eq!(output.matches("observed=false").count(), PATHS.len());
        assert!(!output.contains("mean_ms="));

        let mut store = DiagnosticsStore::default();
        store.add(Diagnostic::new(PATHS[0].clone()));
        consumer.collect(&store);
        assert!(consumer.paths[0].observed);
        assert!(consumer.paths[0].recent.summary().is_none());
        assert_eq!(consumer.paths[0].total, 0);
    }

    // 容量有界，分位数只针对环中实际保留的原始毫秒样本。
    #[test]
    fn retention_is_bounded_and_percentiles_use_retained_raw_ms() {
        let time = Instant::now();
        let batch: Vec<_> = (1..=1024)
            .map(|value| measurement(time, f64::from(value)))
            .collect();
        let mut samples = PathMeasurements::default();
        samples.consume(&batch);
        assert_eq!(samples.total, 1024);
        assert_eq!(samples.recent.len, SAMPLE_CAPACITY);
        let summary = samples.recent.summary().unwrap();
        assert_eq!(summary.mean.to_bits(), 896.5_f64.to_bits());
        assert_eq!(summary.p50.to_bits(), 896.0_f64.to_bits());
        assert_eq!(summary.p95.to_bits(), 1012.0_f64.to_bits());
        assert_eq!(summary.p99.to_bits(), 1022.0_f64.to_bits());
        assert_eq!(summary.max.to_bits(), 1024.0_f64.to_bits());
    }

    // 负数和非有限值计为异常，真实测得的零仍然有效。
    #[test]
    fn invalid_values_are_counted_and_zero_remains_valid() {
        let time = Instant::now();
        let batch = [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, 1.0]
            .map(|value| measurement(time, value));
        let mut samples = PathMeasurements::default();
        samples.consume(&batch);
        assert_eq!(samples.total, 6);
        assert_eq!(samples.invalid_total, 4);
        assert_eq!(samples.recent_invalid, 4);
        assert_eq!(samples.recent.len, 2);
        assert_eq!(
            samples.recent.summary().unwrap().mean.to_bits(),
            0.5_f64.to_bits()
        );
        samples.consume(&batch);
        assert_eq!(samples.invalid_total, 4);
    }

    // 各路径独立观察和推进，不跨 CPU/GPU 或渲染遍次合并。
    #[test]
    fn paths_keep_independent_cpu_gpu_histories() {
        let time = Instant::now();
        let mut store = DiagnosticsStore::default();
        for (path, value) in [(PATHS[0].clone(), 2.0), (PATHS[1].clone(), 3.0)] {
            let mut diagnostic = Diagnostic::new(path);
            diagnostic.add_measurement(measurement(time, value));
            store.add(diagnostic);
        }
        let mut consumer = RenderSpanDiagnostics::default();
        consumer.collect(&store);
        assert_eq!(consumer.paths[0].total, 1);
        assert_eq!(consumer.paths[1].total, 1);
        assert_eq!(consumer.paths[2].total, 0);
        assert!(!consumer.paths[2].observed);
        store
            .get_mut(&PATHS[0])
            .unwrap()
            .add_measurement(measurement(time + Duration::from_millis(1), 5.0));
        consumer.collect(&store);
        assert_eq!(consumer.paths[0].total, 2);
        assert_eq!(consumer.paths[1].total, 1);
        assert_eq!(
            consumer.paths[0].recent.summary().unwrap().mean.to_bits(),
            3.5_f64.to_bits()
        );
        assert_eq!(
            consumer.paths[1].recent.summary().unwrap().mean.to_bits(),
            3.0_f64.to_bits()
        );
    }

    // 输出失败不清窗口或游标，重试也不重复计入历史样本。
    #[test]
    fn output_failure_preserves_window_and_cursor_for_retry() {
        let time = Instant::now();
        let mut consumer = RenderSpanDiagnostics::default();
        let batch = [measurement(time, 1.0)];
        consumer.paths[0].consume(&batch);
        let mut storage = [0_u8; 0];
        let error = consumer
            .flush_to("failure", &mut io::Cursor::new(storage.as_mut_slice()))
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::WriteZero);
        assert_eq!(consumer.paths[0].recent.len, 1);
        assert_eq!(consumer.paths[0].cursor, Some(time));
        consumer.flush_to("retry", &mut Vec::new()).unwrap();
        consumer.paths[0].consume(&batch);
        assert_eq!(consumer.paths[0].recent.len, 0);
        assert_eq!(consumer.paths[0].total, 1);
    }

    // 退出时即使不足报告窗口也汇总，并且只完成一次。
    #[test]
    fn app_exit_flushes_partial_window_once() {
        let time = Instant::now();
        let mut consumer = RenderSpanDiagnostics::default();
        consumer.paths[0].consume(&[measurement(time, 1.5)]);
        let mut output = Vec::new();
        for _ in 0..16 {
            consumer.finish_frame_to(false, &mut output).unwrap();
        }
        assert!(output.is_empty());
        assert_eq!(consumer.paths[0].recent.len, 1);
        consumer.finish_frame_to(true, &mut output).unwrap();
        assert!(consumer.final_reported);
        assert_eq!(consumer.frames, 17);
        assert_eq!(consumer.paths[0].recent.len, 0);
        assert_eq!(consumer.paths[0].cursor, Some(time));
        let report = String::from_utf8(output.clone()).unwrap();
        assert!(report.contains("reason=app_exit main_frames=17"));
        assert!(report.contains("mean_ms=1.5"));
        let length = output.len();
        consumer.finish_frame_to(true, &mut output).unwrap();
        assert_eq!(output.len(), length);
    }

    // 真实 WindowPlugin 先标记、下一帧关闭，最终 Last 退出屏障必须汇总尾部。
    #[test]
    fn window_close_flushes_tail_at_last_exit_barrier() {
        use std::{num::NonZeroUsize, sync::Arc};

        use bevy::{
            ecs::schedule::SingleThreadedExecutor,
            window::{ClosingWindow, WindowCloseRequested, WindowPlugin},
        };
        use rayon::ThreadPoolBuilder;
        use terrain_display::{DisplayLimits, NaturalDisplay};
        use world_state::{RunEpoch, WorldId, WorldRun};

        let display = NaturalDisplay::new(
            WorldRun {
                world: WorldId::new(uuid::Uuid::from_u128(1)),
                epoch: RunEpoch::FIRST,
            },
            Arc::new(ThreadPoolBuilder::new().num_threads(1).build().unwrap()),
            DisplayLimits {
                max_targets: NonZeroUsize::MIN,
                max_in_flight: NonZeroUsize::MIN,
                max_input_bytes: NonZeroUsize::MIN,
                max_build_bytes: NonZeroUsize::MIN,
                max_meshes: NonZeroUsize::MIN,
                max_mesh_bytes: NonZeroUsize::MIN,
            },
        );
        let options = crate::config::Options::parse([]).unwrap().unwrap();
        let (runtime, completed) = ClientRuntime::new(display, &options);
        let mut app = App::new();
        app.insert_resource(runtime);
        app.add_plugins(WindowPlugin::default());
        install(&mut app);
        app.edit_schedule(Last, |schedule| {
            schedule.set_executor(SingleThreadedExecutor::new());
        });
        let mut windows = app.world_mut().query_filtered::<Entity, With<Window>>();
        let window = windows.single(app.world()).unwrap();
        let time = Instant::now();
        let mut diagnostic = Diagnostic::new(PATHS[0].clone());
        diagnostic.add_measurement(measurement(time, 2.5));
        app.world_mut()
            .resource_mut::<DiagnosticsStore>()
            .add(diagnostic);

        // 直接运行单线程 Last，不调用 App.update，不懒初始化全局 Bevy 工作池。
        app.world_mut().run_schedule(Last);
        let diagnostics = app.world().resource::<RenderSpanDiagnostics>();
        assert_eq!(diagnostics.frames, 1);
        assert_eq!(diagnostics.paths[0].recent.len, 1);
        assert!(!diagnostics.final_reported);
        assert!(
            app.world_mut()
                .write_message(WindowCloseRequested { window })
                .is_some()
        );
        app.world_mut().run_schedule(Last);
        assert!(app.world().get::<ClosingWindow>(window).is_some());
        let diagnostics = app.world().resource::<RenderSpanDiagnostics>();
        assert_eq!(diagnostics.frames, 2);
        assert!(!diagnostics.final_reported);
        assert_eq!(diagnostics.paths[0].recent.len, 1);

        // WindowPlugin 下一帧才真正 despawn，随后同一 Last 的退出屏障必须汇总。
        app.world_mut().run_schedule(Last);
        assert!(app.world().get_entity(window).is_err());
        let diagnostics = app.world().resource::<RenderSpanDiagnostics>();
        assert!(
            diagnostics.final_reported,
            "真实窗口关闭必须在同一次 Last 中汇总"
        );
        assert_eq!(diagnostics.frames, 3);
        assert_eq!(diagnostics.paths[0].total, 1);
        assert_eq!(diagnostics.paths[0].recent.len, 0);
        assert_eq!(diagnostics.paths[0].cursor, Some(time));
        drop(app);
        let report = completed.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(report.fault.is_none(), "{:?}", report.fault);
        let shutdown = report.display_shutdown.unwrap();
        assert!(shutdown.wait().unwrap().fault.is_none());
    }

    // 重复安装不能重复注册 Bevy 渲染诊断插件。
    #[test]
    fn install_does_not_duplicate_render_diagnostics_plugin() {
        let mut app = App::new();
        install(&mut app);
        install(&mut app);
        assert!(app.is_plugin_added::<RenderDiagnosticsPlugin>());
        assert!(app.world().contains_resource::<RenderSpanDiagnostics>());
    }
}
