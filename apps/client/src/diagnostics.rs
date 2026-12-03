use std::{
    io::{self, Write},
    time::{Duration, Instant},
};

use render::{SceneProgress, SceneStats};
use replica::ReplicaStats;
use terrain_display::{DisplayProgress, DisplayStats};

const SAMPLE_CAPACITY: usize = 256;
const REPORT_FRAMES: u64 = 240;

#[derive(Debug, Clone, Copy)]
pub(crate) enum CpuStage {
    Receive,
    Adopt,
    MeshAdvance,
    SceneAdvance,
    MainApp,
    FrameInterval,
}

impl CpuStage {
    const ALL: [Self; 6] = [
        Self::Receive,
        Self::Adopt,
        Self::MeshAdvance,
        Self::SceneAdvance,
        Self::MainApp,
        Self::FrameInterval,
    ];

    const fn name(self) -> &'static str {
        match self {
            Self::Receive => "generated_data_receive_cpu_wall",
            Self::Adopt => "confirmed_adopt_cpu_wall",
            Self::MeshAdvance => "mesh_results_and_requests_cpu_wall",
            Self::SceneAdvance => "scene_prepare_install_cpu_wall",
            Self::MainApp => "main_app_first_last_cpu_wall",
            Self::FrameInterval => "main_frame_interval_wall",
        }
    }
}

struct Samples {
    values: [u64; SAMPLE_CAPACITY],
    len: usize,
    next: usize,
    total_count: u64,
    total_nanos: u128,
    maximum: u64,
}

impl Default for Samples {
    fn default() -> Self {
        Self {
            values: [0; SAMPLE_CAPACITY],
            len: 0,
            next: 0,
            total_count: 0,
            total_nanos: 0,
            maximum: 0,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Summary {
    samples: usize,
    mean_ns: u64,
    p50_ns: u64,
    p95_ns: u64,
    p99_ns: u64,
    max_ns: u64,
}

impl Samples {
    fn record(&mut self, duration: Duration) {
        let nanos = u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX);
        self.values[self.next] = nanos;
        self.next = (self.next + 1) % SAMPLE_CAPACITY;
        self.len = (self.len + 1).min(SAMPLE_CAPACITY);
        self.total_count = self.total_count.saturating_add(1);
        self.total_nanos = self.total_nanos.saturating_add(u128::from(nanos));
        self.maximum = self.maximum.max(nanos);
    }

    fn summary(&self) -> Option<Summary> {
        if self.len == 0 {
            return None;
        }
        let mut sorted = self.values;
        let sorted = &mut sorted[..self.len];
        sorted.sort_unstable();
        let percentile = |percent: usize| sorted[(self.len * percent).div_ceil(100) - 1];
        let mean = sorted.iter().map(|&value| u128::from(value)).sum::<u128>() / self.len as u128;
        Some(Summary {
            samples: self.len,
            mean_ns: u64::try_from(mean).unwrap_or(u64::MAX),
            p50_ns: percentile(50),
            p95_ns: percentile(95),
            p99_ns: percentile(99),
            max_ns: sorted[self.len - 1],
        })
    }

    fn clear_window(&mut self) {
        self.len = 0;
        self.next = 0;
    }
}

#[derive(Debug, Default)]
struct WorkCounters {
    adopted_batches: usize,
    mesh_installed: usize,
    mesh_stale: usize,
    mesh_submitted: usize,
    scene_prepared: usize,
    scene_installed: usize,
    scene_removed: usize,
    scene_asset_submit_logical_bytes: usize,
}

#[derive(Debug, Default)]
struct LogicalMemory {
    replica_staged: usize,
    confirmed_payload: usize,
    display_inputs: usize,
    display_outputs: usize,
    scene_assets: usize,
    content_assets: usize,
}

impl LogicalMemory {
    fn retain_maximum(&mut self, current: &Self) {
        self.replica_staged = self.replica_staged.max(current.replica_staged);
        self.confirmed_payload = self.confirmed_payload.max(current.confirmed_payload);
        self.display_inputs = self.display_inputs.max(current.display_inputs);
        self.display_outputs = self.display_outputs.max(current.display_outputs);
        self.scene_assets = self.scene_assets.max(current.scene_assets);
        self.content_assets = self.content_assets.max(current.content_assets);
    }
}

/// 固定容量的 CPU 墙钟样本及逻辑载荷计数，不持有或推断 GPU timestamp。
pub(crate) struct RunDiagnostics {
    samples: [Samples; CpuStage::ALL.len()],
    current_spans: [Option<Duration>; CpuStage::ALL.len()],
    console: bool,
    last_frame: Option<Instant>,
    frame_started: Option<Instant>,
    receive_started: Option<Instant>,
    frames: u64,
    work: WorkCounters,
    current: LogicalMemory,
    peak: LogicalMemory,
    display: Option<DisplayStats>,
    scene: Option<SceneStats>,
    replica: Option<ReplicaStats>,
}

impl RunDiagnostics {
    #[cfg(test)]
    pub(crate) fn new() -> Self {
        Self::with_console(true)
    }

    pub(crate) fn with_console(console: bool) -> Self {
        if console {
            println!(
                "M5_DIAG semantics=cpu_wall_and_logical_payload sample_capacity={SAMPLE_CAPACITY} report_frames={REPORT_FRAMES} gpu_timestamps=separate_render_diagnostics gpu_upload=unavailable server_generation_cpu=unavailable physical_vram=unavailable process_rss=unavailable main_app_excludes_render_subapp=true receive_timer_scope=ClientSet_Receive_schedule_envelope progress_scope=successful_advance_only scene_bytes_scope=per_mesh_groups_excludes_shared_content"
            );
        }
        Self {
            samples: std::array::from_fn(|_| Samples::default()),
            current_spans: [None; CpuStage::ALL.len()],
            console,
            last_frame: None,
            frame_started: None,
            receive_started: None,
            frames: 0,
            work: WorkCounters::default(),
            current: LogicalMemory::default(),
            peak: LogicalMemory::default(),
            display: None,
            scene: None,
            replica: None,
        }
    }

    pub(crate) const fn console_enabled(&self) -> bool {
        self.console
    }

    pub(crate) fn cpu_frame(&self, stamp: devtools::FrameStamp) -> devtools::CpuFrame {
        use devtools::{CpuFrame, CpuMetric};
        let mut frame = CpuFrame::empty(stamp.id, stamp.at);
        frame.interval = self.current_spans[CpuStage::FrameInterval as usize];
        for (stage, metric) in [
            (CpuStage::MainApp, CpuMetric::MainSchedule),
            (CpuStage::Receive, CpuMetric::Receive),
            (CpuStage::Adopt, CpuMetric::Adopt),
            (CpuStage::MeshAdvance, CpuMetric::MeshAdvance),
            (CpuStage::SceneAdvance, CpuMetric::ScenePrepare),
        ] {
            frame.spans[metric.index()] = self.current_spans[stage as usize];
        }
        frame
    }

    pub(crate) fn work_totals(&self) -> devtools::WorkTotals {
        devtools::WorkTotals {
            adopted: self.work.adopted_batches as u64,
            mesh_submitted: self.work.mesh_submitted as u64,
            mesh_installed: self.work.mesh_installed as u64,
            mesh_stale: self.work.mesh_stale as u64,
            scene_prepared: self.work.scene_prepared as u64,
            scene_installed: self.work.scene_installed as u64,
            scene_removed: self.work.scene_removed as u64,
            scene_submitted_bytes: self.work.scene_asset_submit_logical_bytes as u64,
        }
    }

    pub(crate) fn record(&mut self, stage: CpuStage, elapsed: Duration) {
        self.current_spans[stage as usize] = Some(elapsed);
        if self.console {
            self.samples[stage as usize].record(elapsed);
        }
    }

    pub(crate) fn begin_frame(&mut self) {
        self.current_spans.fill(None);
        let now = Instant::now();
        if let Some(previous) = self.last_frame.replace(now) {
            self.record(CpuStage::FrameInterval, now.duration_since(previous));
        }
        self.frame_started = Some(now);
    }

    pub(crate) fn end_frame(&mut self, phase_changed: bool) -> io::Result<()> {
        if let Some(started) = self.frame_started.take() {
            self.record(CpuStage::MainApp, started.elapsed());
            self.frames = self.frames.saturating_add(1);
        }
        if self.console && (phase_changed || self.frames.is_multiple_of(REPORT_FRAMES)) {
            self.flush(if phase_changed {
                "smoke_phase"
            } else {
                "periodic"
            })?;
        }
        Ok(())
    }

    pub(crate) fn begin_receive(&mut self) {
        self.receive_started = Some(Instant::now());
    }

    pub(crate) fn end_receive(&mut self) {
        if let Some(started) = self.receive_started.take() {
            self.record(CpuStage::Receive, started.elapsed());
        }
    }

    pub(crate) fn adopted(&mut self, count: usize, confirmed_bytes: Option<usize>) {
        self.work.adopted_batches = self.work.adopted_batches.saturating_add(count);
        if let Some(bytes) = confirmed_bytes {
            self.current.confirmed_payload = bytes;
            self.peak.retain_maximum(&self.current);
        }
    }

    pub(crate) fn mesh_progress(&mut self, progress: DisplayProgress, stats: Option<DisplayStats>) {
        self.work.mesh_installed = self.work.mesh_installed.saturating_add(progress.installed);
        self.work.mesh_stale = self.work.mesh_stale.saturating_add(progress.stale);
        self.work.mesh_submitted = self.work.mesh_submitted.saturating_add(progress.submitted);
        if let Some(stats) = stats {
            self.current.display_inputs = stats.input_bytes;
            self.current.display_outputs = stats.mesh_bytes;
            self.peak.retain_maximum(&self.current);
            self.display = Some(stats);
        }
    }

    pub(crate) fn scene_progress(
        &mut self,
        progress: SceneProgress,
        stats: SceneStats,
        content_bytes: usize,
    ) {
        self.work.scene_prepared = self.work.scene_prepared.saturating_add(progress.prepared);
        self.work.scene_installed = self.work.scene_installed.saturating_add(progress.installed);
        self.work.scene_removed = self.work.scene_removed.saturating_add(progress.removed);
        self.work.scene_asset_submit_logical_bytes = self
            .work
            .scene_asset_submit_logical_bytes
            .saturating_add(progress.uploaded_bytes);
        self.current.scene_assets = stats.asset_bytes;
        self.current.content_assets = content_bytes;
        self.peak.retain_maximum(&self.current);
        self.scene = Some(stats);
    }

    pub(crate) fn replica_stats(&mut self, stats: ReplicaStats) {
        self.current.replica_staged = stats.staged_bytes;
        self.peak.retain_maximum(&self.current);
        self.replica = Some(stats);
    }

    pub(crate) fn flush(&mut self, reason: &str) -> io::Result<()> {
        if self.console {
            self.flush_to(reason, &mut io::stdout().lock())
        } else {
            Ok(())
        }
    }

    fn flush_to(&mut self, reason: &str, output: &mut impl Write) -> io::Result<()> {
        writeln!(
            output,
            "M5_DIAG reason={reason} frames={} cumulative_work={:?}",
            self.frames, self.work
        )?;
        for stage in CpuStage::ALL {
            let samples = &self.samples[stage as usize];
            if let Some(summary) = samples.summary() {
                writeln!(
                    output,
                    "M5_DIAG metric={} recent_window={summary:?} lifetime_samples={} lifetime_ns={} lifetime_max_ns={}",
                    stage.name(),
                    samples.total_count,
                    samples.total_nanos,
                    samples.maximum,
                )?;
            }
        }
        writeln!(
            output,
            "M5_DIAG logical_bytes_current={:?} logical_bytes_observed_peak={:?} display={:?} scene={:?} replica={:?}",
            self.current, self.peak, self.display, self.scene, self.replica,
        )?;
        for samples in &mut self.samples {
            samples.clear_window();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 静默采集发布当前帧耗时，新帧清除旧区间且保留帧间隔测量。
    #[test]
    fn silent_collection_publishes_current_frame_without_stale_spans_or_logs() {
        use devtools::{CpuMetric, FrameStamp};
        let mut diagnostics = RunDiagnostics::with_console(false);
        diagnostics.begin_frame();
        diagnostics.record(CpuStage::SceneAdvance, Duration::from_millis(7));
        diagnostics.end_frame(true).unwrap();
        let stamp = FrameStamp {
            id: devtools::FrameId(17),
            at: Duration::from_secs(1),
        };
        let frame = diagnostics.cpu_frame(stamp);
        assert_eq!(frame.id, stamp.id);
        assert_eq!(
            frame.spans[CpuMetric::ScenePrepare.index()],
            Some(Duration::from_millis(7))
        );
        assert!(frame.interval.is_none());
        assert_eq!(
            diagnostics.samples[CpuStage::MainApp as usize].total_count,
            0
        );
        diagnostics.begin_frame();
        let next = diagnostics.cpu_frame(stamp);
        assert!(next.spans[CpuMetric::ScenePrepare.index()].is_none());
        assert!(next.interval.is_some());
    }

    // 输出失败保留窗口并返回错误，不能在关闭路径触发二次异常。
    #[test]
    fn diagnostic_output_failure_preserves_window_and_returns_error() {
        let mut diagnostics = RunDiagnostics::new();
        diagnostics.record(CpuStage::MainApp, Duration::from_nanos(10));
        let mut storage = [0_u8; 0];
        let mut closed = io::Cursor::new(storage.as_mut_slice());
        let error = diagnostics.flush_to("failure", &mut closed).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::WriteZero);
        assert!(
            diagnostics.samples[CpuStage::MainApp as usize]
                .summary()
                .is_some()
        );
        let mut output = Vec::new();
        diagnostics.flush_to("retry", &mut output).unwrap();
        assert!(output.starts_with(b"M5_DIAG reason=retry"));
        assert!(
            diagnostics.samples[CpuStage::MainApp as usize]
                .summary()
                .is_none()
        );
    }

    // 固定容量只保留最新样本，生命周期总量不随窗口清空而丢失。
    #[test]
    fn sample_window_is_bounded_and_preserves_lifetime_totals() {
        let mut samples = Samples::default();
        for value in 1..=300 {
            samples.record(Duration::from_nanos(value));
        }
        let summary = samples.summary().unwrap();
        assert_eq!(summary.samples, SAMPLE_CAPACITY);
        assert_eq!(summary.p50_ns, 172);
        assert_eq!(summary.p95_ns, 288);
        assert_eq!(summary.p99_ns, 298);
        assert_eq!(summary.max_ns, 300);
        assert_eq!(samples.total_count, 300);
        assert_eq!(samples.total_nanos, 45150);
        samples.clear_window();
        assert!(samples.summary().is_none());
        assert_eq!(samples.total_count, 300);
    }

    // 只累加本次实际交给资源系统的逻辑字节，不使用预算或驻留差值代替。
    #[test]
    fn scene_submit_bytes_count_actual_progress() {
        let mut diagnostics = RunDiagnostics::new();
        let scene = SceneStats {
            visible_meshes: 1,
            meshes: 1,
            asset_bytes: 100,
            retired: 0,
            pending: false,
            packing: 0,
            packing_reports: 0,
            prepared: 0,
            preparation_bytes: 0,
            blocked: 0,
        };
        for bytes in [100, 0, 25] {
            diagnostics.scene_progress(
                SceneProgress {
                    uploaded_bytes: bytes,
                    ..SceneProgress::default()
                },
                scene,
                80,
            );
        }
        assert_eq!(diagnostics.work.scene_asset_submit_logical_bytes, 125);
        assert_eq!(diagnostics.current.scene_assets, 100);
        assert_eq!(diagnostics.current.content_assets, 80);
    }

    // 逻辑分项峰值保留已回收载荷的记录，但不合成为物理内存。
    #[test]
    fn logical_peaks_survive_reclamation_without_claiming_physical_memory() {
        let mut peak = LogicalMemory::default();
        peak.retain_maximum(&LogicalMemory {
            scene_assets: 100,
            ..LogicalMemory::default()
        });
        peak.retain_maximum(&LogicalMemory {
            scene_assets: 20,
            ..LogicalMemory::default()
        });
        assert_eq!(peak.scene_assets, 100);
        assert_eq!(peak.content_assets, 0);
    }
}
