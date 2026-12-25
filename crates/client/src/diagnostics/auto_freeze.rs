use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use bevy::app::AppExit;
use bevy::prelude::{MessageReader, ResMut};
use world::toml;

use super::{
    AUTO_COALESCED_MAX_EVENTS, AUTO_FREEZE_SUBDIR, AUTO_RENDER_ACK_WAIT_FRAMES,
    AUTO_RENDER_ACK_WAIT_MS, AUTO_SHUTDOWN_DRAIN_TIMEOUT, AutoFreezeLimits, CaptureSection,
    CoalescedStallSummary, DebugViewMode, DiagnosticSnapshot, DiagnosticSources, ExportStamp,
    FrameDiagnostics, FreezeSeverity, LocalDataPaths, TraceRow, allocate_unique_export_stamp,
    build_diagnostic_snapshot, format_csv_rows,
};

pub(super) struct ActiveFreezeCapture {
    pub(super) stamp: ExportStamp,
    pub(super) severity: FreezeSeverity,
    pub(super) world_epoch: u64,
    pub(super) diag_dir: PathBuf,
    pub(super) pre_rows: Vec<TraceRow>,
    pub(super) event_row: TraceRow,
    pub(super) post_rows: Vec<TraceRow>,
    pub(super) snapshot: DiagnosticSnapshot,
    pub(super) coalesced_stalls: usize,
    pub(super) max_stall_ms: f32,
    pub(super) coalesced_events: Vec<CoalescedStallSummary>,
    pub(super) ack_wait_frames: u32,
    pub(super) ack_wait_started_mono_ms: Option<f64>,
}

pub(super) struct FreezeWriteJob {
    diag_dir: PathBuf,
    toml_name: String,
    csv_name: String,
    severity: FreezeSeverity,
    snapshot: DiagnosticSnapshot,
    pre_rows: Vec<TraceRow>,
    event_row: TraceRow,
    post_rows: Vec<TraceRow>,
    limits: AutoFreezeLimits,
}

#[derive(Debug, Clone, Default)]
pub(super) struct AsyncWriterStats {
    pub(super) completed_writes: u64,
    pub(super) failed_writes: u64,
    pub(super) dropped_queue_full: u64,
    pub(super) dropped_disk_cap: u64,
}

#[derive(Default)]
struct WriteQueueState {
    queue: VecDeque<FreezeWriteJob>,
    closed: bool,
    in_flight: bool,
    stats: AsyncWriterStats,
    #[cfg(test)]
    pause_worker: bool,
}

/// 懒启动的有界异步后台诊断落盘器：常态零线程零开销，首次冻结落盘才拉起唯一后台线程。
pub(super) struct AsyncFreezeWriter {
    shared: Arc<(Mutex<WriteQueueState>, Condvar)>,
    worker: Option<JoinHandle<()>>,
}

impl Default for AsyncFreezeWriter {
    fn default() -> Self {
        Self {
            shared: Arc::new((Mutex::new(WriteQueueState::default()), Condvar::new())),
            worker: None,
        }
    }
}

impl AsyncFreezeWriter {
    fn ensure_worker_started(&mut self) {
        if self.worker.is_some() {
            return;
        }
        let shared = Arc::clone(&self.shared);
        if let Ok(handle) = thread::Builder::new()
            .name("verdantor-diag-writer".to_owned())
            .spawn(move || run_freeze_writer_loop(shared))
        {
            self.worker = Some(handle);
        }
    }

    pub(super) fn try_submit(&mut self, job: FreezeWriteJob) {
        let cap = job.limits.write_queue_cap.max(1);
        let enqueued = {
            let (lock, _) = &*self.shared;
            let Ok(mut state) = lock.lock() else {
                return;
            };
            if state.closed {
                return;
            }
            if state.queue.len() >= cap {
                if job.severity == FreezeSeverity::PriorityFreeze
                    && let Some(pos) = state
                        .queue
                        .iter()
                        .position(|q| q.severity == FreezeSeverity::AutoPreserve)
                {
                    state.queue.remove(pos);
                    state.stats.dropped_queue_full += 1;
                    state.queue.push_back(job);
                    true
                } else {
                    state.stats.dropped_queue_full += 1;
                    false
                }
            } else {
                state.queue.push_back(job);
                true
            }
        };
        if enqueued {
            self.ensure_worker_started();
            self.shared.1.notify_one();
        }
    }

    pub(super) fn stats(&self) -> AsyncWriterStats {
        let (lock, _) = &*self.shared;
        lock.lock()
            .map_or_else(|_| AsyncWriterStats::default(), |s| s.stats.clone())
    }

    #[cfg(test)]
    pub(super) fn set_worker_paused(&self, paused: bool) {
        let (lock, cv) = &*self.shared;
        if let Ok(mut state) = lock.lock() {
            state.pause_worker = paused;
            cv.notify_all();
        }
    }

    #[cfg(test)]
    pub(super) fn wait_until_idle(&self, timeout: Duration) -> bool {
        let (lock, cv) = &*self.shared;
        let deadline = Instant::now() + timeout;
        let Ok(mut state) = lock.lock() else {
            return false;
        };
        while !state.queue.is_empty() || state.in_flight {
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                return false;
            };
            if rem.is_zero() {
                return false;
            }
            let Ok((guard, _)) = cv.wait_timeout(state, rem) else {
                return false;
            };
            state = guard;
        }
        true
    }

    pub(super) fn drain_and_shutdown(&mut self, timeout: Duration) {
        let (lock, cv) = &*self.shared;
        let deadline = Instant::now() + timeout;
        if let Ok(mut state) = lock.lock() {
            #[cfg(test)]
            {
                state.pause_worker = false;
            }
            state.closed = true;
            cv.notify_all();
            while !state.queue.is_empty() || state.in_flight {
                let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                    break;
                };
                if rem.is_zero() {
                    break;
                }
                let Ok((guard, _)) = cv.wait_timeout(state, rem) else {
                    break;
                };
                state = guard;
            }
        }
        if let Some(handle) = self.worker.take() {
            let idle = lock
                .lock()
                .is_ok_and(|s| s.queue.is_empty() && !s.in_flight);
            if idle {
                let _ = handle.join();
            }
        }
    }
}

impl Drop for AsyncFreezeWriter {
    fn drop(&mut self) {
        if self.worker.is_some() {
            self.drain_and_shutdown(Duration::from_millis(500));
        }
    }
}

fn run_freeze_writer_loop(shared: Arc<(Mutex<WriteQueueState>, Condvar)>) {
    let (lock, cv) = &*shared;
    loop {
        let job = {
            let Ok(mut state) = lock.lock() else {
                return;
            };
            loop {
                #[cfg(test)]
                if state.pause_worker && !state.closed {
                    let Ok(guard) = cv.wait(state) else {
                        return;
                    };
                    state = guard;
                    continue;
                }
                if let Some(job) = state.queue.pop_front() {
                    state.in_flight = true;
                    break Some(job);
                }
                if state.closed {
                    break None;
                }
                let Ok(guard) = cv.wait(state) else {
                    return;
                };
                state = guard;
            }
        };

        let Some(job) = job else {
            return;
        };

        let outcome = execute_freeze_write_job(job);
        if let Ok(mut state) = lock.lock() {
            state.in_flight = false;
            match outcome {
                FreezeWriteOutcome::Written => {
                    state.stats.completed_writes += 1;
                }
                FreezeWriteOutcome::DroppedDiskCap => {
                    state.stats.dropped_disk_cap += 1;
                }
                FreezeWriteOutcome::Failed(err) => {
                    state.stats.failed_writes += 1;
                    eprintln!(
                        "[Verdantor] Auto-freeze diagnostic write failed (world saves unaffected): {err}"
                    );
                }
            }
            cv.notify_all();
        }
    }
}

enum FreezeWriteOutcome {
    Written,
    DroppedDiskCap,
    Failed(String),
}

#[inline]
pub(super) fn auto_freeze_dir(diag_dir: &Path) -> PathBuf {
    diag_dir.join(AUTO_FREEZE_SUBDIR)
}

fn is_symlink_or_reparse(meta: &fs::Metadata) -> bool {
    if meta.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
    }
    #[cfg(not(windows))]
    {
        false
    }
}

pub(super) fn validate_existing_auto_freeze_dir(dir: &Path) -> Result<(), String> {
    let meta = fs::symlink_metadata(dir)
        .map_err(|err| format!("auto-freeze symlink_metadata failed: {err}"))?;
    if is_symlink_or_reparse(&meta) {
        return Err(format!(
            "auto-freeze directory {} is a symlink or reparse point",
            dir.display()
        ));
    }
    if !meta.is_dir() {
        return Err(format!(
            "auto-freeze path {} is not a directory",
            dir.display()
        ));
    }
    Ok(())
}

pub(super) fn ensure_safe_auto_freeze_dir(dir: &Path) -> Result<(), String> {
    match fs::symlink_metadata(dir) {
        Ok(meta) => {
            if is_symlink_or_reparse(&meta) {
                return Err(format!(
                    "auto-freeze directory {} is a symlink or reparse point",
                    dir.display()
                ));
            }
            if !meta.is_dir() {
                return Err(format!(
                    "auto-freeze path {} is not a directory",
                    dir.display()
                ));
            }
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            fs::create_dir_all(dir).map_err(|e| format!("create_dir_all failed: {e}"))?;
            validate_existing_auto_freeze_dir(dir)
        }
        Err(err) => Err(format!("auto-freeze symlink_metadata failed: {err}")),
    }
}

fn execute_freeze_write_job(job: FreezeWriteJob) -> FreezeWriteOutcome {
    let dir = auto_freeze_dir(&job.diag_dir);
    if let Err(err) = ensure_safe_auto_freeze_dir(&dir) {
        return FreezeWriteOutcome::Failed(err);
    }
    let toml_body = match toml::to_string_pretty(&job.snapshot) {
        Ok(body) => body,
        Err(err) => return FreezeWriteOutcome::Failed(format!("toml serialize failed: {err}")),
    };
    let total_rows = job.pre_rows.len() + 1 + job.post_rows.len();
    let csv_body = format_csv_rows(
        total_rows,
        job.pre_rows
            .iter()
            .map(|r| (r, "pre"))
            .chain(std::iter::once((&job.event_row, "event")))
            .chain(job.post_rows.iter().map(|r| (r, "post"))),
    );
    let needed_bytes = (toml_body.len() + csv_body.len()) as u64;
    match enforce_freeze_disk_budget(&dir, job.severity, needed_bytes, job.limits) {
        FreezeBudgetOutcome::Admitted => {}
        FreezeBudgetOutcome::QuotaExceeded => return FreezeWriteOutcome::DroppedDiskCap,
        FreezeBudgetOutcome::RejectedUnsafeOrIncomplete(err) => {
            return FreezeWriteOutcome::Failed(err);
        }
    }

    let csv_path = dir.join(&job.csv_name);
    if let Err(err) = fs::write(&csv_path, csv_body) {
        return FreezeWriteOutcome::Failed(format!("write freeze csv failed: {err}"));
    }
    let toml_path = dir.join(&job.toml_name);
    if let Err(err) = fs::write(&toml_path, toml_body) {
        let _ = fs::remove_file(&csv_path);
        return FreezeWriteOutcome::Failed(format!("write freeze toml failed: {err}"));
    }
    eprintln!(
        "[Verdantor] Auto-freeze capture saved ({}, {} pre + {} post): {}",
        job.severity.as_str(),
        job.pre_rows.len(),
        job.post_rows.len(),
        toml_path.display()
    );
    FreezeWriteOutcome::Written
}

struct FreezeBundleEntry {
    is_priority: bool,
    files: Vec<(PathBuf, u64)>,
}

pub(super) struct ScannedEntryMeta {
    pub(super) is_file: bool,
    pub(super) len: u64,
}

pub(super) struct ScannedFreezeEntry {
    pub(super) path: PathBuf,
    pub(super) file_name: String,
    pub(super) metadata: std::io::Result<ScannedEntryMeta>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum FreezeBudgetOutcome {
    Admitted,
    QuotaExceeded,
    RejectedUnsafeOrIncomplete(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct FreezeBudgetReport {
    pub(super) outcome: FreezeBudgetOutcome,
    #[cfg(test)]
    pub(super) remaining_bytes: u64,
    #[cfg(test)]
    pub(super) remaining_files: usize,
    #[cfg(test)]
    pub(super) evicted_files: usize,
    #[cfg(test)]
    pub(super) failed_removals: usize,
}

impl FreezeBudgetReport {
    fn new(
        outcome: FreezeBudgetOutcome,
        #[cfg(test)] remaining_bytes: u64,
        #[cfg(test)] remaining_files: usize,
        #[cfg(test)] evicted_files: usize,
        #[cfg(test)] failed_removals: usize,
    ) -> Self {
        Self {
            outcome,
            #[cfg(test)]
            remaining_bytes,
            #[cfg(test)]
            remaining_files,
            #[cfg(test)]
            evicted_files,
            #[cfg(test)]
            failed_removals,
        }
    }
}

impl FrameDiagnostics {
    pub(super) fn finalize_active_capture(&mut self, post_gap_reason: Option<String>) {
        let Some(mut cap) = self.active_capture.take() else {
            return;
        };
        let post_covered_ms = compute_post_covered_ms(&cap.event_row, &cap.post_rows);
        let render_ack_status = if cap.event_row.render_cpu_ms.is_some() {
            "acked"
        } else if self.max_render_acked_seq > 0 {
            "missing_timeout"
        } else {
            "unavailable"
        };
        let stem = format!("freeze-{}-{}", cap.stamp.tag(), cap.severity.file_code());
        let toml_name = format!("{stem}.toml");
        let csv_name = format!("{stem}.csv");

        cap.snapshot.capture.trigger = cap.severity.as_str().to_owned();
        cap.snapshot.capture.severity = cap.severity.as_str().to_owned();
        cap.snapshot.capture.post_frames = cap.post_rows.len();
        cap.snapshot.capture.post_covered_ms = post_covered_ms;
        cap.snapshot.capture.post_gap_reason = post_gap_reason;
        cap.snapshot.capture.render_ack_status = render_ack_status.to_owned();
        cap.snapshot.capture.timeline_csv = csv_name.clone();
        cap.snapshot.capture.coalesced_stalls = cap.coalesced_stalls;
        cap.snapshot.capture.max_stall_ms = cap.max_stall_ms;
        cap.snapshot.capture.dropped_burst_captures = self.total_dropped_captures();
        cap.snapshot.capture.expected_pauses = self.expected_pauses;
        cap.snapshot.capture.coalesced_events = cap.coalesced_events;
        cap.snapshot.perf.render_cpu_ms = cap.event_row.render_cpu_ms;
        cap.snapshot.perf.gpu_pass_ms = cap.event_row.gpu_pass_ms;

        let job = FreezeWriteJob {
            diag_dir: cap.diag_dir,
            toml_name,
            csv_name,
            severity: cap.severity,
            snapshot: cap.snapshot,
            pre_rows: cap.pre_rows,
            event_row: cap.event_row,
            post_rows: cap.post_rows,
            limits: self.auto_limits,
        };
        self.auto_writer.try_submit(job);
    }

    pub(super) fn finalize_and_shutdown(&mut self, timeout: Duration) {
        if self.active_capture.is_some() {
            self.finalize_active_capture(Some("app_exit".to_owned()));
        }
        self.auto_writer.drain_and_shutdown(timeout);
    }
}

/// 仅管理 `diagnostics/auto-freeze/` 专属子目录中 `freeze-*` 自动留证文件的磁盘与数量硬上限，
/// 绝不扫描、迁移或删除父目录中的手动 `diag-*`/`ring-*`/`trace-*`/`crash-*`、历史旧文件或世界存档；
/// 对符号链接/重解析点目录与不完整目录扫描均采用 fail-closed 拒绝，单文件 `metadata()` 失败保守计为 1 个文件；
/// 淘汰时仅在 `fs::remove_file` 实际返回 `Ok(())` 后扣减字节与文件计数，删除失败的文件不重复重试以免死循环。
pub(super) fn enforce_freeze_disk_budget(
    dir: &Path,
    incoming_severity: FreezeSeverity,
    needed_bytes: u64,
    limits: AutoFreezeLimits,
) -> FreezeBudgetOutcome {
    enforce_freeze_disk_budget_with(dir, incoming_severity, needed_bytes, limits, |p| {
        fs::remove_file(p)
    })
    .outcome
}

pub(super) fn enforce_freeze_disk_budget_with(
    dir: &Path,
    incoming_severity: FreezeSeverity,
    needed_bytes: u64,
    limits: AutoFreezeLimits,
    remove_file: impl FnMut(&Path) -> std::io::Result<()>,
) -> FreezeBudgetReport {
    enforce_freeze_disk_budget_with_reader(
        dir,
        incoming_severity,
        needed_bytes,
        limits,
        |p| {
            fs::read_dir(p).map(|entries| {
                entries.map(|entry_res| {
                    let entry = entry_res?;
                    let path = entry.path();
                    let file_name = entry.file_name().to_str().unwrap_or_default().to_owned();
                    let metadata = fs::symlink_metadata(&path).map(|meta| ScannedEntryMeta {
                        is_file: meta.is_file() && !is_symlink_or_reparse(&meta),
                        len: meta.len(),
                    });
                    Ok(ScannedFreezeEntry {
                        path,
                        file_name,
                        metadata,
                    })
                })
            })
        },
        remove_file,
    )
}

pub(super) fn enforce_freeze_disk_budget_with_reader<I>(
    dir: &Path,
    incoming_severity: FreezeSeverity,
    needed_bytes: u64,
    limits: AutoFreezeLimits,
    open_dir: impl FnOnce(&Path) -> std::io::Result<I>,
    remove_file: impl FnMut(&Path) -> std::io::Result<()>,
) -> FreezeBudgetReport
where
    I: IntoIterator<Item = std::io::Result<ScannedFreezeEntry>>,
{
    if needed_bytes > limits.disk_budget_bytes || limits.disk_max_files < 2 {
        return FreezeBudgetReport::new(
            FreezeBudgetOutcome::QuotaExceeded,
            #[cfg(test)]
            0,
            #[cfg(test)]
            0,
            #[cfg(test)]
            0,
            #[cfg(test)]
            0,
        );
    }
    if let Err(err) = validate_existing_auto_freeze_dir(dir) {
        return FreezeBudgetReport::new(
            FreezeBudgetOutcome::RejectedUnsafeOrIncomplete(err),
            #[cfg(test)]
            0,
            #[cfg(test)]
            0,
            #[cfg(test)]
            0,
            #[cfg(test)]
            0,
        );
    }
    let scanned = match open_dir(dir) {
        Ok(scanned) => scanned,
        Err(err) => {
            return FreezeBudgetReport::new(
                FreezeBudgetOutcome::RejectedUnsafeOrIncomplete(format!(
                    "read_dir failed on {}: {err}",
                    dir.display()
                )),
                #[cfg(test)]
                0,
                #[cfg(test)]
                0,
                #[cfg(test)]
                0,
                #[cfg(test)]
                0,
            );
        }
    };

    enforce_freeze_disk_budget_from_entries(
        scanned,
        incoming_severity,
        needed_bytes,
        limits,
        remove_file,
    )
}

pub(super) fn enforce_freeze_disk_budget_from_entries(
    entries: impl IntoIterator<Item = std::io::Result<ScannedFreezeEntry>>,
    incoming_severity: FreezeSeverity,
    needed_bytes: u64,
    limits: AutoFreezeLimits,
    mut remove_file: impl FnMut(&Path) -> std::io::Result<()>,
) -> FreezeBudgetReport {
    if needed_bytes > limits.disk_budget_bytes || limits.disk_max_files < 2 {
        return FreezeBudgetReport::new(
            FreezeBudgetOutcome::QuotaExceeded,
            #[cfg(test)]
            0,
            #[cfg(test)]
            0,
            #[cfg(test)]
            0,
            #[cfg(test)]
            0,
        );
    }

    let mut bundles: BTreeMap<String, FreezeBundleEntry> = BTreeMap::new();
    let mut total_bytes = 0_u64;
    let mut total_files = 0_usize;

    for entry_res in entries {
        let entry = match entry_res {
            Ok(entry) => entry,
            Err(err) => {
                return FreezeBudgetReport::new(
                    FreezeBudgetOutcome::RejectedUnsafeOrIncomplete(format!(
                        "read_dir entry error during quota scan: {err}"
                    )),
                    #[cfg(test)]
                    total_bytes,
                    #[cfg(test)]
                    total_files,
                    #[cfg(test)]
                    0,
                    #[cfg(test)]
                    0,
                );
            }
        };
        let Some(stem) = entry
            .file_name
            .strip_suffix(".toml")
            .or_else(|| entry.file_name.strip_suffix(".csv"))
        else {
            continue;
        };
        if !stem.starts_with("freeze-") {
            continue;
        }
        let size = match entry.metadata {
            Ok(meta) => {
                if !meta.is_file {
                    continue;
                }
                meta.len
            }
            Err(_) => {
                // 单文件 metadata() 失败时保守计为至少 1 个受管文件，绝不按 0 丢弃。
                0
            }
        };
        let is_priority = stem.ends_with("-p");
        let slot = bundles
            .entry(stem.to_owned())
            .or_insert_with(|| FreezeBundleEntry {
                is_priority,
                files: Vec::new(),
            });
        slot.files.push((entry.path, size));
        total_bytes = total_bytes.saturating_add(size);
        total_files = total_files.saturating_add(1);
    }

    #[cfg(test)]
    let mut evicted_files = 0_usize;
    #[cfg(test)]
    let mut failed_removals = 0_usize;

    while total_bytes.saturating_add(needed_bytes) > limits.disk_budget_bytes
        || total_files.saturating_add(2) > limits.disk_max_files
    {
        let victim_key = bundles
            .iter()
            .find(|(_, b)| !b.is_priority)
            .map(|(k, _)| k.clone())
            .or_else(|| {
                (incoming_severity == FreezeSeverity::PriorityFreeze)
                    .then(|| bundles.keys().next().cloned())
                    .flatten()
            });
        let Some(key) = victim_key else {
            return FreezeBudgetReport::new(
                FreezeBudgetOutcome::QuotaExceeded,
                #[cfg(test)]
                total_bytes,
                #[cfg(test)]
                total_files,
                #[cfg(test)]
                evicted_files,
                #[cfg(test)]
                failed_removals,
            );
        };
        if let Some(bundle) = bundles.remove(&key) {
            for (path, size) in bundle.files {
                match remove_file(&path) {
                    Ok(()) => {
                        total_bytes = total_bytes.saturating_sub(size);
                        total_files = total_files.saturating_sub(1);
                        #[cfg(test)]
                        {
                            evicted_files += 1;
                        }
                    }
                    Err(err) => {
                        #[cfg(test)]
                        {
                            failed_removals += 1;
                        }
                        eprintln!(
                            "[Verdantor] Auto-freeze quota eviction failed to remove {}: {err}",
                            path.display()
                        );
                    }
                }
            }
        }
    }
    FreezeBudgetReport::new(
        FreezeBudgetOutcome::Admitted,
        #[cfg(test)]
        total_bytes,
        #[cfg(test)]
        total_files,
        #[cfg(test)]
        evicted_files,
        #[cfg(test)]
        failed_removals,
    )
}

pub(super) fn compute_post_covered_ms(event_row: &TraceRow, post_rows: &[TraceRow]) -> f64 {
    let Some(last) = post_rows.last() else {
        return 0.0;
    };
    let span = last.mono_ms - event_row.mono_ms;
    if span.is_finite() && span > 0.0 {
        span
    } else {
        post_rows.iter().map(|r| f64::from(r.frame_ms)).sum()
    }
}

pub(super) fn step_auto_freeze_capture(
    sources: &DiagnosticSources,
    debug_view: DebugViewMode,
    diag: &mut FrameDiagnostics,
    cur_world_epoch: u64,
    latest_row: Option<TraceRow>,
) {
    // 1. 若已有在途冻结尾段收集：优先检查切世界边界，随后追加尾段帧并在达标/触顶时交后台线程落盘。
    if let Some(cap) = diag.active_capture.as_mut() {
        if cur_world_epoch != cap.world_epoch {
            diag.finalize_active_capture(Some("world_switch".to_owned()));
            return;
        }
        let Some(row) = latest_row else {
            return;
        };
        if row.world_epoch != cap.world_epoch {
            diag.finalize_active_capture(Some("world_switch".to_owned()));
            return;
        }
        if cap.post_rows.len() < diag.auto_limits.post_max_rows {
            cap.post_rows.push(row);
        }
        if row.context.is_active_play_or_bench()
            && let Some(sev) = FreezeSeverity::from_frame_ms(row.frame_ms)
        {
            cap.coalesced_stalls += 1;
            cap.max_stall_ms = cap.max_stall_ms.max(row.frame_ms);
            if sev > cap.severity {
                cap.severity = sev;
            }
            if cap.coalesced_events.len() < AUTO_COALESCED_MAX_EVENTS {
                cap.coalesced_events.push(CoalescedStallSummary {
                    frame_seq: row.frame,
                    mono_ms: row.mono_ms,
                    frame_ms: row.frame_ms,
                    severity: sev.as_str().to_owned(),
                });
            }
        }
        let post_covered_ms = compute_post_covered_ms(&cap.event_row, &cap.post_rows);
        let target_ms = diag.auto_limits.post_target_secs * 1000.0;
        let tail_time_met = post_covered_ms + 1e-3 >= target_ms;
        let tail_cap_hit = cap.post_rows.len() >= diag.auto_limits.post_max_rows;
        if tail_time_met || tail_cap_hit {
            if cap.event_row.render_cpu_ms.is_none() && diag.max_render_acked_seq > 0 {
                let wait_start = *cap.ack_wait_started_mono_ms.get_or_insert(row.mono_ms);
                let extra_wait_ms = (row.mono_ms - wait_start).max(0.0);
                cap.ack_wait_frames += 1;
                if cap.ack_wait_frames <= AUTO_RENDER_ACK_WAIT_FRAMES
                    && extra_wait_ms < AUTO_RENDER_ACK_WAIT_MS
                {
                    return;
                }
            }
            let gap = if tail_time_met {
                None
            } else {
                Some("post_buffer_capacity_capped".to_owned())
            };
            diag.finalize_active_capture(gap);
        }
        return;
    }

    // 2. 常态快速路径（零堆分配、零锁、零 I/O）：仅活跃游玩/基准且帧间隔 >= 100 ms 时触发。
    let Some(event_row) = latest_row else {
        return;
    };
    if !event_row.context.is_active_play_or_bench() {
        return;
    }
    let Some(severity) = FreezeSeverity::from_frame_ms(event_row.frame_ms) else {
        return;
    };
    let Some(diag_dir) = sources
        .data_paths
        .as_deref()
        .map(LocalDataPaths::diagnostics_dir)
    else {
        return;
    };
    if !diag.admit_burst_window(event_row.mono_ms, severity) {
        return;
    }

    let (pre_rows, pre_covered_ms, pre_gap_reason) = diag.snapshot_pre_history_for_event(event_row);
    let suffix = format!("-{}.toml", severity.file_code());
    let freeze_dir = auto_freeze_dir(&diag_dir);
    let stamp = allocate_unique_export_stamp(&freeze_dir, "freeze", &suffix);
    let stem = format!("freeze-{}-{}", stamp.tag(), severity.file_code());
    let event_id = format!("freeze-{}", stamp.tag());
    let capture = CaptureSection {
        event_id,
        trigger: severity.as_str().to_owned(),
        severity: severity.as_str().to_owned(),
        event_frame_seq: event_row.frame,
        event_mono_ms: event_row.mono_ms,
        event_frame_ms: event_row.frame_ms,
        event_context: event_row.context.as_str().to_owned(),
        pre_target_secs: diag.auto_limits.pre_target_secs,
        post_target_secs: diag.auto_limits.post_target_secs,
        pre_frames: pre_rows.len(),
        post_frames: 0,
        pre_covered_ms,
        post_covered_ms: 0.0,
        pre_gap_reason,
        post_gap_reason: None,
        render_ack_status: if event_row.render_cpu_ms.is_some() {
            "acked".to_owned()
        } else {
            "pending".to_owned()
        },
        timeline_csv: format!("{stem}.csv"),
        coalesced_stalls: 0,
        max_stall_ms: event_row.frame_ms,
        dropped_burst_captures: diag.total_dropped_captures(),
        expected_pauses: diag.expected_pauses(),
        coalesced_events: Vec::new(),
    };
    let snapshot = build_diagnostic_snapshot(
        sources,
        diag,
        debug_view,
        stamp,
        event_row,
        capture,
        "freeze_recovery_snapshot",
    );

    diag.active_capture = Some(ActiveFreezeCapture {
        stamp,
        severity,
        world_epoch: event_row.world_epoch,
        diag_dir,
        pre_rows,
        event_row,
        post_rows: Vec::with_capacity(diag.auto_limits.post_max_rows.min(256)),
        snapshot,
        coalesced_stalls: 0,
        max_stall_ms: event_row.frame_ms,
        coalesced_events: Vec::new(),
        ack_wait_frames: 0,
        ack_wait_started_mono_ms: None,
    });
}

pub(super) fn finalize_auto_freeze_on_exit(
    mut exits: MessageReader<AppExit>,
    mut diag: ResMut<FrameDiagnostics>,
) {
    if diag.exit_finalized || exits.read().next().is_none() {
        return;
    }
    diag.exit_finalized = true;
    diag.finalize_and_shutdown(AUTO_SHUTDOWN_DRAIN_TIMEOUT);
}
