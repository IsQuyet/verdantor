use std::borrow::Cow;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bevy::log::tracing::Metadata;
use bevy::log::tracing_subscriber;
#[cfg(feature = "profile-tracy")]
use bevy::log::tracing_subscriber::Layer as _;
use bevy::log::tracing_subscriber::fmt::MakeWriter;
use bevy::log::{BoxedLayer, Level};
use bevy::prelude::{App, Resource};

use crate::data_paths::{LocalDataPaths, is_blank_os};

/// 当前活动日志文件名（位于 `<data_root>/logs/latest.log`）。
pub(crate) const ACTIVE_LOG_FILE_NAME: &str = "latest.log";
/// 运行期单份日志文件的默认体积上限（4 MiB）。
pub(crate) const DEFAULT_MAX_FILE_BYTES: u64 = 4 * 1024 * 1024;
/// 默认保留的最近历史归档日志份数。
pub(crate) const DEFAULT_MAX_ARCHIVED_FILES: usize = 5;
/// `<logs_dir>` 内本引擎日志文件的默认总体积配额（24 MiB = 4 MiB 活动日志 + 5 × 4 MiB 归档）。
pub(crate) const DEFAULT_MAX_TOTAL_BYTES: u64 = 24 * 1024 * 1024;

const ARCHIVE_PREFIX: &str = "verdantor-";
const ARCHIVE_SUFFIX: &str = ".log";
const TRUNCATION_SUFFIX: &[u8] = b"...[truncated]\n";
const ERROR_REPORT_COOLDOWN: Duration = Duration::from_secs(30);
const REOPEN_RETRY_COOLDOWN: Duration = Duration::from_secs(5);
const MAX_ARCHIVE_SEQ: u64 = 9_999;

/// 本地滚动文件日志的体积与保留配额配置。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RollingLogConfig {
    pub(crate) max_file_bytes: u64,
    pub(crate) max_archived_files: usize,
    pub(crate) max_total_bytes: u64,
}

impl Default for RollingLogConfig {
    fn default() -> Self {
        Self {
            max_file_bytes: DEFAULT_MAX_FILE_BYTES,
            max_archived_files: DEFAULT_MAX_ARCHIVED_FILES,
            max_total_bytes: DEFAULT_MAX_TOTAL_BYTES,
        }
    }
}

/// 进程退出时用于兜底刷盘的资源守卫（确保 `DEBUG`/`TRACE` 等缓冲尾部不丢失）。
#[derive(Resource)]
struct FileLogFlushGuard(RollingLogWriter);

impl Drop for FileLogFlushGuard {
    fn drop(&mut self) {
        self.0.flush();
    }
}

/// `LogPlugin::custom_layer` 回调：基于已挂载的 `LocalDataPaths::logs_dir()` 构建纯文本滚动文件日志层。
///
/// 若 `LocalDataPaths` 未注入或日志目录创建/打开失败，仅向 `stderr` 输出清晰告警并返回 `None`，
/// 优雅降级为仅终端日志输出，绝不阻塞或导致启动崩溃。
pub(crate) fn build_log_layer(app: &mut App) -> Option<BoxedLayer> {
    let logs_dir = app.world().get_resource::<LocalDataPaths>()?.logs_dir();
    match build_layer_for_dir(&logs_dir, RollingLogConfig::default()) {
        Ok((layer, writer)) => {
            app.insert_resource(FileLogFlushGuard(writer));
            Some(layer)
        }
        Err(err) => {
            let _ = writeln!(
                io::stderr(),
                "verdantor: warning: 无法初始化本地文件日志 '{}': {err}；已降级为仅终端输出",
                logs_dir.display()
            );
            None
        }
    }
}

/// 为指定日志目录构建无 ANSI 转义码的 `tracing_subscriber::fmt::Layer` 与底层滚动写入器。
pub(crate) fn build_layer_for_dir(
    logs_dir: &Path,
    config: RollingLogConfig,
) -> Result<(BoxedLayer, RollingLogWriter), String> {
    let writer = RollingLogWriter::open(logs_dir, config)?;
    let layer = tracing_subscriber::fmt::Layer::default()
        .with_ansi(false)
        .with_writer(writer.clone());

    #[cfg(feature = "profile-tracy")]
    let layer = layer.with_filter(tracing_subscriber::filter::FilterFn::new(|meta| {
        meta.fields().field("tracy.frame_mark").is_none()
    }));

    Ok((Box::new(layer), writer))
}

/// 线程安全的本地滚动文件日志写入器，实现 `tracing_subscriber::fmt::MakeWriter`。
#[derive(Clone)]
pub(crate) struct RollingLogWriter {
    inner: Arc<Mutex<RollingLogState>>,
}

impl RollingLogWriter {
    /// 打开指定日志目录：按需创建目录、轮转已有非空 `latest.log` 并清理超限旧归档。
    pub(crate) fn open(logs_dir: &Path, config: RollingLogConfig) -> Result<Self, String> {
        Self::open_with_time(logs_dir, config, SystemTime::now)
    }

    fn open_with_time(
        logs_dir: &Path,
        config: RollingLogConfig,
        clock: fn() -> SystemTime,
    ) -> Result<Self, String> {
        ensure_logs_dir(logs_dir)?;
        let latest_path = logs_dir.join(ACTIVE_LOG_FILE_NAME);
        let mut last_archive_stamp: Option<(u64, u64)> = None;

        if let Some(existing_len) =
            ensure_regular_latest_path(&latest_path, true).map_err(|err| err.to_string())?
            && existing_len > 0
        {
            let stamp = archive_latest_file(logs_dir, &latest_path, clock(), None)?;
            last_archive_stamp = Some(stamp);
        }

        ensure_regular_latest_path(&latest_path, true).map_err(|err| err.to_string())?;
        let file = open_fresh_latest(&latest_path)
            .map_err(|err| format!("无法创建或打开日志文件 '{}': {err}", latest_path.display()))?;
        prune_archives(logs_dir, config, 0)?;

        Ok(Self {
            inner: Arc::new(Mutex::new(RollingLogState {
                logs_dir: logs_dir.to_path_buf(),
                latest_path,
                config,
                writer: Some(BufWriter::new(file)),
                current_bytes: 0,
                last_archive_stamp,
                last_error_report: None,
                suppressed_errors: 0,
                last_reopen_attempt: None,
                clock,
            })),
        })
    }

    /// 主动将缓冲区内容刷新到底层文件。
    pub(crate) fn flush(&self) {
        if let Ok(mut state) = self.inner.lock() {
            let _ = state.flush_writer();
        }
    }

    #[cfg(test)]
    pub(crate) fn write_record(&self, bytes: &[u8], flush_now: bool) -> io::Result<()> {
        let mut state = self
            .inner
            .lock()
            .map_err(|_| io::Error::other("rolling log mutex poisoned"))?;
        state.write_bytes(bytes, flush_now)
    }
}

impl<'a> MakeWriter<'a> for RollingLogWriter {
    type Writer = RollingEventGuard<'a>;

    fn make_writer(&'a self) -> Self::Writer {
        RollingEventGuard {
            writer: self,
            flush_immediately: true,
        }
    }

    fn make_writer_for(&'a self, meta: &Metadata<'_>) -> Self::Writer {
        // 对 INFO/WARN/ERROR（含 startup_warnings 与崩溃/关窗前告警错误）立即 flush，
        // 保证日志实时可见且意外退出时不丢失关键记录；DEBUG/TRACE 走 BufWriter 批量缓冲。
        let flush_immediately = *meta.level() <= Level::INFO;
        RollingEventGuard {
            writer: self,
            flush_immediately,
        }
    }
}

pub(crate) struct RollingEventGuard<'a> {
    writer: &'a RollingLogWriter,
    flush_immediately: bool,
}

impl Write for RollingEventGuard<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let Ok(mut state) = self.writer.inner.lock() else {
            return Err(io::Error::other("rolling log mutex poisoned"));
        };
        if let Err(err) = state.write_bytes(buf, self.flush_immediately) {
            state.report_runtime_error(&err);
            return Err(err);
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        let Ok(mut state) = self.writer.inner.lock() else {
            return Err(io::Error::other("rolling log mutex poisoned"));
        };
        if let Err(err) = state.flush_writer() {
            state.report_runtime_error(&err);
            return Err(err);
        }
        Ok(())
    }
}

struct RollingLogState {
    logs_dir: PathBuf,
    latest_path: PathBuf,
    config: RollingLogConfig,
    writer: Option<BufWriter<File>>,
    current_bytes: u64,
    last_archive_stamp: Option<(u64, u64)>,
    last_error_report: Option<Instant>,
    suppressed_errors: u64,
    last_reopen_attempt: Option<Instant>,
    clock: fn() -> SystemTime,
}

impl RollingLogState {
    fn effective_single_file_cap(&self) -> u64 {
        if self.config.max_total_bytes > 0 {
            self.config.max_file_bytes.min(self.config.max_total_bytes)
        } else {
            self.config.max_file_bytes
        }
    }

    fn flush_writer(&mut self) -> io::Result<()> {
        if let Some(writer) = self.writer.as_mut() {
            writer.flush()?;
        }
        Ok(())
    }

    fn write_bytes(&mut self, bytes: &[u8], flush_now: bool) -> io::Result<()> {
        if self.writer.is_none() {
            self.try_reopen_append()?;
        }

        let single_cap = self.effective_single_file_cap();
        let payload = if single_cap > 0 {
            let cap_usize = usize::try_from(single_cap).unwrap_or(usize::MAX);
            truncate_log_record_utf8(bytes, cap_usize)
        } else {
            Cow::Borrowed(bytes)
        };
        let incoming = payload.len() as u64;

        if single_cap > 0
            && self.current_bytes > 0
            && (self.current_bytes >= single_cap
                || self.current_bytes.saturating_add(incoming) > single_cap)
        {
            self.rotate_runtime()?;
        }

        let Some(writer) = self.writer.as_mut() else {
            return Err(io::Error::other("log file writer unavailable"));
        };
        writer.write_all(&payload)?;
        self.current_bytes = self.current_bytes.saturating_add(incoming);
        if flush_now {
            writer.flush()?;
        }
        Ok(())
    }

    fn rotate_runtime(&mut self) -> io::Result<()> {
        if let Some(mut writer) = self.writer.take() {
            let flush_res = writer.flush();
            drop(writer);
            if let Err(err) = flush_res {
                self.last_reopen_attempt = Some(Instant::now());
                return Err(err);
            }
        }

        let existing_len = match ensure_regular_latest_path(&self.latest_path, true) {
            Ok(len) => len,
            Err(err) => {
                self.last_reopen_attempt = Some(Instant::now());
                return Err(err);
            }
        };

        if existing_len.is_some_and(|len| len > 0) {
            match archive_latest_file(
                &self.logs_dir,
                &self.latest_path,
                (self.clock)(),
                self.last_archive_stamp,
            ) {
                Ok(stamp) => {
                    self.last_archive_stamp = Some(stamp);
                }
                Err(err) => {
                    self.last_reopen_attempt = Some(Instant::now());
                    return Err(io::Error::other(err));
                }
            }
        }

        if let Err(err) = prune_archives(&self.logs_dir, self.config, 0) {
            self.last_reopen_attempt = Some(Instant::now());
            return Err(io::Error::other(err));
        }

        if let Err(err) = ensure_regular_latest_path(&self.latest_path, true) {
            self.last_reopen_attempt = Some(Instant::now());
            return Err(err);
        }

        match open_fresh_latest(&self.latest_path) {
            Ok(file) => {
                self.writer = Some(BufWriter::new(file));
                self.current_bytes = 0;
                Ok(())
            }
            Err(err) => {
                self.current_bytes = 0;
                self.last_reopen_attempt = Some(Instant::now());
                Err(err)
            }
        }
    }

    fn try_reopen_append(&mut self) -> io::Result<()> {
        let now = Instant::now();
        if let Some(last) = self.last_reopen_attempt
            && now.duration_since(last) < REOPEN_RETRY_COOLDOWN
        {
            return Err(io::Error::other("log writer degraded; awaiting retry"));
        }
        self.last_reopen_attempt = Some(now);
        self.reopen_append_now()
    }

    fn reopen_append_now(&mut self) -> io::Result<()> {
        ensure_logs_dir(&self.logs_dir).map_err(io::Error::other)?;
        ensure_regular_latest_path(&self.latest_path, true)?;
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.latest_path)?;
        self.current_bytes = file.metadata().map(|m| m.len()).unwrap_or(0);
        self.writer = Some(BufWriter::new(file));
        Ok(())
    }

    fn report_runtime_error(&mut self, err: &io::Error) {
        let now = Instant::now();
        if let Some(last) = self.last_error_report
            && now.duration_since(last) < ERROR_REPORT_COOLDOWN
        {
            self.suppressed_errors = self.suppressed_errors.saturating_add(1);
            return;
        }
        let suppressed = self.suppressed_errors;
        self.suppressed_errors = 0;
        self.last_error_report = Some(now);
        if suppressed > 0 {
            let _ = writeln!(
                io::stderr(),
                "verdantor: warning: 运行期写入日志文件 '{}' 失败（此前已合并 {suppressed} 次同类错误）: {err}",
                self.latest_path.display()
            );
        } else {
            let _ = writeln!(
                io::stderr(),
                "verdantor: warning: 运行期写入日志文件 '{}' 失败: {err}",
                self.latest_path.display()
            );
        }
    }
}

fn truncate_log_record_utf8(bytes: &[u8], max_bytes: usize) -> Cow<'_, [u8]> {
    if bytes.len() <= max_bytes {
        return Cow::Borrowed(bytes);
    }
    if max_bytes == 0 {
        return Cow::Owned(Vec::new());
    }
    if max_bytes <= TRUNCATION_SUFFIX.len() {
        return Cow::Owned(TRUNCATION_SUFFIX[..max_bytes].to_vec());
    }

    let prefix_budget = max_bytes - TRUNCATION_SUFFIX.len();
    let prefix_end = match std::str::from_utf8(bytes) {
        Ok(text) => floor_utf8_boundary(text, prefix_budget),
        Err(err) => {
            let valid_up_to = err.valid_up_to();
            if valid_up_to >= prefix_budget {
                let valid_str = std::str::from_utf8(&bytes[..valid_up_to]).unwrap_or_default();
                floor_utf8_boundary(valid_str, prefix_budget)
            } else {
                prefix_budget
            }
        }
    };

    let mut out = Vec::with_capacity(prefix_end + TRUNCATION_SUFFIX.len());
    out.extend_from_slice(&bytes[..prefix_end]);
    out.extend_from_slice(TRUNCATION_SUFFIX);
    Cow::Owned(out)
}

fn floor_utf8_boundary(text: &str, max_bytes: usize) -> usize {
    let mut end = max_bytes.min(text.len());
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    end
}

fn ensure_logs_dir(logs_dir: &Path) -> Result<(), String> {
    if is_blank_os(logs_dir.as_os_str()) {
        return Err("日志目录路径不能为空或纯空白".to_owned());
    }
    match fs::symlink_metadata(logs_dir) {
        Ok(meta) if is_symlink_or_reparse(&meta) => {
            let target = fs::metadata(logs_dir).map_err(|err| {
                format!(
                    "日志目录符号链接 '{}' 无效或目标不可访问: {err}",
                    logs_dir.display()
                )
            })?;
            if !target.is_dir() {
                return Err(format!(
                    "日志目录路径 '{}' 指向的不是目录",
                    logs_dir.display()
                ));
            }
            Ok(())
        }
        Ok(meta) if meta.is_dir() => Ok(()),
        Ok(_) => Err(format!(
            "日志目录路径 '{}' 已存在且不是目录",
            logs_dir.display()
        )),
        Err(err) if err.kind() == io::ErrorKind::NotFound => fs::create_dir_all(logs_dir)
            .map_err(|e| format!("无法创建日志目录 '{}': {e}", logs_dir.display())),
        Err(err) => Err(format!(
            "无法访问日志目录路径 '{}': {err}",
            logs_dir.display()
        )),
    }
}

fn ensure_regular_latest_path(latest_path: &Path, allow_missing: bool) -> io::Result<Option<u64>> {
    match fs::symlink_metadata(latest_path) {
        Ok(meta) => {
            if is_symlink_or_reparse(&meta) || !meta.is_file() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("日志文件 '{}' 已存在且不是常规文件", latest_path.display()),
                ));
            }
            Ok(Some(meta.len()))
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound && allow_missing => Ok(None),
        Err(err) => Err(err),
    }
}

fn open_fresh_latest(latest_path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(latest_path)
}

fn archive_latest_file(
    logs_dir: &Path,
    latest_path: &Path,
    now: SystemTime,
    last_stamp: Option<(u64, u64)>,
) -> Result<(u64, u64), String> {
    ensure_regular_latest_path(latest_path, false)
        .map_err(|err| format!("归档前核验日志文件 '{}' 失败: {err}", latest_path.display()))?;

    let time_key = utc_compact_stamp_key(now);
    let mut seq = existing_max_seq_for_time_key(logs_dir, time_key)?
        .saturating_add(1)
        .max(1);
    if let Some((prev_key, prev_seq)) = last_stamp
        && prev_key == time_key
    {
        seq = seq.max(prev_seq.saturating_add(1));
    }

    while seq <= MAX_ARCHIVE_SEQ {
        let name = format_archive_file_name(time_key, seq);
        let target = logs_dir.join(&name);
        match fs::symlink_metadata(&target) {
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                fs::rename(latest_path, &target).map_err(|err| {
                    format!(
                        "归档日志文件 '{}' -> '{}' 失败: {err}",
                        latest_path.display(),
                        target.display()
                    )
                })?;
                return Ok((time_key, seq));
            }
            Ok(_) => {
                seq = seq.saturating_add(1);
            }
            Err(err) => {
                return Err(format!("探测归档路径 '{}' 失败: {err}", target.display()));
            }
        }
    }

    Err(format!(
        "无法在 '{}' 下为日志归档分配不冲突的 4 位序号",
        logs_dir.display()
    ))
}

fn existing_max_seq_for_time_key(logs_dir: &Path, time_key: u64) -> Result<u64, String> {
    let entries = fs::read_dir(logs_dir)
        .map_err(|err| format!("列举日志目录 '{}' 失败: {err}", logs_dir.display()))?;
    let mut max_seq = 0_u64;
    for entry_res in entries {
        let entry = entry_res
            .map_err(|err| format!("读取日志目录 '{}' 条目失败: {err}", logs_dir.display()))?;
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if let Some((entry_key, seq)) = parse_engine_archive_name(&name)
            && entry_key == time_key
        {
            max_seq = max_seq.max(seq);
        }
    }
    Ok(max_seq)
}

#[derive(Debug, Clone)]
struct ArchivedLogEntry {
    path: PathBuf,
    key: (u64, u64),
    len: u64,
}

fn prune_archives(
    logs_dir: &Path,
    config: RollingLogConfig,
    current_latest_bytes: u64,
) -> Result<(), String> {
    let entries = fs::read_dir(logs_dir).map_err(|err| {
        format!(
            "列举日志目录 '{}' 以执行配额清理失败: {err}",
            logs_dir.display()
        )
    })?;

    let mut archives = Vec::new();
    for entry_res in entries {
        let entry = entry_res.map_err(|err| {
            format!(
                "读取日志目录 '{}' 条目以执行配额清理失败: {err}",
                logs_dir.display()
            )
        })?;
        let Some(file_name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        let Some(key) = parse_engine_archive_name(&file_name) else {
            continue;
        };
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if is_symlink_or_reparse(&meta) || !meta.is_file() {
            continue;
        }
        archives.push(ArchivedLogEntry {
            path,
            key,
            len: meta.len(),
        });
    }

    // 按时间戳与同秒序号升序排列，确保淘汰顺序从最老归档开始且不依赖粗糙文件系统 mtime。
    archives.sort_by_key(|a| a.key);

    let archive_budget = config
        .max_total_bytes
        .saturating_sub(config.max_file_bytes.max(current_latest_bytes));
    let mut remaining_count = archives.len();
    let mut total_archive_bytes: u64 = archives.iter().map(|a| a.len).sum();

    for entry in &archives {
        if remaining_count <= config.max_archived_files && total_archive_bytes <= archive_budget {
            break;
        }
        if fs::remove_file(&entry.path).is_ok() {
            remaining_count = remaining_count.saturating_sub(1);
            total_archive_bytes = total_archive_bytes.saturating_sub(entry.len);
        }
    }

    Ok(())
}

fn utc_compact_stamp_key(now: SystemTime) -> u64 {
    let secs = now.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let (year, month, day, hour, minute, second) = civil_utc_from_unix_secs(secs);
    let y = year.clamp(0, 9999) as u64;
    y * 10_000_000_000
        + month * 100_000_000
        + day * 1_000_000
        + hour * 10_000
        + minute * 100
        + second
}

fn format_archive_file_name(time_key: u64, seq: u64) -> String {
    let date = time_key / 1_000_000;
    let time = time_key % 1_000_000;
    format!("{ARCHIVE_PREFIX}{date:08}-{time:06}-{seq:04}{ARCHIVE_SUFFIX}")
}

/// 解析本引擎归档日志文件名 `verdantor-YYYYMMDD-HHMMSS-NNNN.log`，
/// 严格校验真实公历日期（含闰年各月天数）、合法时间与恰好 4 位序号，绝不匹配 `latest.log` 或无关文件。
fn parse_engine_archive_name(name: &str) -> Option<(u64, u64)> {
    let body = name
        .strip_prefix(ARCHIVE_PREFIX)?
        .strip_suffix(ARCHIVE_SUFFIX)?;
    let (date_str, rest) = body.split_once('-')?;
    let (time_str, seq_str) = rest.split_once('-')?;

    if date_str.len() != 8
        || time_str.len() != 6
        || seq_str.len() != 4
        || !date_str.bytes().all(|b| b.is_ascii_digit())
        || !time_str.bytes().all(|b| b.is_ascii_digit())
        || !seq_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }

    let date: u64 = date_str.parse().ok()?;
    let time: u64 = time_str.parse().ok()?;
    let year = date / 10_000;
    let month = (date / 100) % 100;
    let day = date % 100;
    let max_day = days_in_month(year, month)?;
    if !(1970..=9999).contains(&year) || !(1..=max_day).contains(&day) {
        return None;
    }

    let hour = time / 10_000;
    let minute = (time / 100) % 100;
    let second = time % 100;
    if hour > 23 || minute > 59 || second > 59 {
        return None;
    }

    let seq: u64 = seq_str.parse().ok()?;
    if seq == 0 {
        return None;
    }
    Some((date * 1_000_000 + time, seq))
}

fn days_in_month(year: u64, month: u64) -> Option<u64> {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => Some(31),
        4 | 6 | 9 | 11 => Some(30),
        2 => {
            let is_leap =
                (year.is_multiple_of(4) && !year.is_multiple_of(100)) || year.is_multiple_of(400);
            Some(if is_leap { 29 } else { 28 })
        }
        _ => None,
    }
}

fn civil_utc_from_unix_secs(unix_secs: u64) -> (i64, u64, u64, u64, u64, u64) {
    let days = (unix_secs / 86_400) as i64;
    let rem = unix_secs % 86_400;
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;

    // Howard Hinnant civil-from-days 算法（UTC 公历年/月/日纯算术转换）。
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let mut year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u64;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u64;
    if month <= 2 {
        year += 1;
    }
    (year, month, day, hour, minute, second)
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

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use bevy::log::tracing_subscriber::prelude::*;
    use bevy::log::tracing_subscriber::{EnvFilter, Registry};
    use bevy::log::{self, tracing};

    use super::*;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "verdantor_file_log_{tag}_{}_{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp dir");
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn fixed_clock_zero() -> SystemTime {
        UNIX_EPOCH + Duration::from_secs(1_798_274_483) // 2026-12-26T08:41:23Z
    }

    fn archive_names(logs_dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(logs_dir)
            .expect("read logs dir")
            .flatten()
            .filter_map(|e| e.file_name().to_str().map(str::to_owned))
            .filter(|name| parse_engine_archive_name(name).is_some())
            .collect();
        names.sort_by_key(|name| parse_engine_archive_name(name).expect("valid key"));
        names
    }

    fn managed_total_bytes(logs_dir: &Path) -> u64 {
        fs::read_dir(logs_dir)
            .expect("read logs dir")
            .flatten()
            .filter_map(|entry| {
                let name = entry.file_name().to_str().map(str::to_owned)?;
                if name == ACTIVE_LOG_FILE_NAME || parse_engine_archive_name(&name).is_some() {
                    Some(fs::metadata(entry.path()).ok()?.len())
                } else {
                    None
                }
            })
            .sum()
    }

    #[test]
    fn utc_stamp_and_archive_name_parser_validate_strictly() {
        assert_eq!(civil_utc_from_unix_secs(0), (1970, 1, 1, 0, 0, 0));
        assert_eq!(
            civil_utc_from_unix_secs(1_709_164_800),
            (2024, 2, 29, 0, 0, 0)
        );
        assert_eq!(
            utc_compact_stamp_key(fixed_clock_zero()),
            20_261_226_084_123
        );

        let valid = format_archive_file_name(20_261_226_084_123, 1);
        assert_eq!(valid, "verdantor-20261226-084123-0001.log");
        assert_eq!(
            parse_engine_archive_name(&valid),
            Some((20_261_226_084_123, 1))
        );
        assert_eq!(
            parse_engine_archive_name("verdantor-20240229-000000-9999.log"),
            Some((20_240_229_000_000, 9999))
        );
        assert_eq!(
            parse_engine_archive_name("verdantor-20000229-235959-0001.log"),
            Some((20_000_229_235_959, 1))
        );

        for invalid in [
            "latest.log",
            "notes.txt",
            "verdantor-manual.log",
            "verdantor-20261226-084123.log",
            "verdantor-20261226-084123-0000.log",
            "verdantor-20261226-084123-001.log",
            "verdantor-20261226-084123-00001.log",
            "verdantor-20261226-084123-10000.log",
            "verdantor-19691231-235959-0001.log",
            "verdantor-20260015-084123-0001.log",
            "verdantor-20260100-084123-0001.log",
            "verdantor-20261326-084123-0001.log",
            "verdantor-20260229-084123-0001.log",
            "verdantor-20260231-084123-0001.log",
            "verdantor-21000229-084123-0001.log",
            "verdantor-20260431-084123-0001.log",
            "verdantor-20261226-240000-0001.log",
            "verdantor-20261226-086000-0001.log",
            "verdantor-20261226-084160-0001.log",
            "verdantor-20261226-084123-0001.txt",
        ] {
            assert_eq!(
                parse_engine_archive_name(invalid),
                None,
                "must reject non-archive or invalid calendar/seq filename: {invalid}"
            );
        }
    }

    #[test]
    fn startup_creates_latest_log_without_ansi_and_flushes_info_warn_error() {
        let temp = TempDir::new("basic_write");
        let data_paths = LocalDataPaths::from_root(temp.0.clone());
        let logs_dir = data_paths.logs_dir();
        assert!(!logs_dir.exists());

        let (file_layer, _writer) = build_layer_for_dir(&logs_dir, RollingLogConfig::default())
            .expect("init file log layer");
        // 模拟 LogPlugin 组合：custom_layer 在 EnvFilter 之前挂载，同时保留带 ANSI 的终端层。
        let terminal_sink = Arc::new(Mutex::new(Vec::<u8>::new()));
        let terminal_layer = tracing_subscriber::fmt::Layer::default()
            .with_ansi(true)
            .with_writer({
                let sink = Arc::clone(&terminal_sink);
                move || {
                    struct VecWriter(Arc<Mutex<Vec<u8>>>);
                    impl Write for VecWriter {
                        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                            self.0.lock().unwrap().extend_from_slice(buf);
                            Ok(buf.len())
                        }
                        fn flush(&mut self) -> io::Result<()> {
                            Ok(())
                        }
                    }
                    VecWriter(Arc::clone(&sink))
                }
            });

        let subscriber = Registry::default()
            .with(file_layer)
            .with(EnvFilter::new("info"))
            .with(terminal_layer);

        tracing::subscriber::with_default(subscriber, || {
            log::info!("startup info visible");
            log::warn!("startup_warning: fallback core pack");
            log::error!("critical failure simulated");
            log::debug!("filtered debug message");
        });

        let latest_path = logs_dir.join(ACTIVE_LOG_FILE_NAME);
        assert!(latest_path.is_file());
        // 不 drop subscriber 即可直接从磁盘读到已 flush 的 INFO/WARN/ERROR 内容。
        let content = fs::read_to_string(&latest_path).expect("read latest.log");
        assert!(
            !content.contains('\x1b'),
            "latest.log 不得包含 ANSI 转义码: {content}"
        );
        assert!(content.contains("INFO"));
        assert!(content.contains("startup info visible"));
        assert!(content.contains("WARN"));
        assert!(content.contains("startup_warning: fallback core pack"));
        assert!(content.contains("ERROR"));
        assert!(content.contains("critical failure simulated"));
        assert!(!content.contains("filtered debug message"));

        // 验证终端层同样正常输出且未受影响。
        let terminal_text = String::from_utf8(terminal_sink.lock().unwrap().clone()).unwrap();
        assert!(terminal_text.contains("startup info visible"));
        assert!(terminal_text.contains("critical failure simulated"));
    }

    #[test]
    fn startup_rotation_preserves_recent_n_without_collision_and_ignores_unrelated_files() {
        let temp = TempDir::new("startup_rotation");
        let logs_dir = LocalDataPaths::from_root(temp.0.clone()).logs_dir();
        fs::create_dir_all(&logs_dir).unwrap();

        // 放置无关文件、看似相似的手工文件及子目录，验证绝不误删。
        let unrelated_txt = logs_dir.join("notes.txt");
        let unrelated_log = logs_dir.join("verdantor-manual.log");
        let other_log = logs_dir.join("other.log");
        let bad_date_log = logs_dir.join("verdantor-20260231-084123-0001.log");
        let five_digit_log = logs_dir.join("verdantor-20261226-084123-00001.log");
        let subdir = logs_dir.join("keep_dir");
        fs::write(&unrelated_txt, b"keep me").unwrap();
        fs::write(&unrelated_log, b"manual log").unwrap();
        fs::write(&other_log, b"third party log").unwrap();
        fs::write(&bad_date_log, b"invalid date external").unwrap();
        fs::write(&five_digit_log, b"5-digit external").unwrap();
        fs::create_dir_all(&subdir).unwrap();

        // 预先放一个 0 字节的 latest.log：启动时不应归档出空文件。
        fs::write(logs_dir.join(ACTIVE_LOG_FILE_NAME), b"").unwrap();

        let cfg = RollingLogConfig {
            max_file_bytes: 1024,
            max_archived_files: 3,
            max_total_bytes: 8192,
        };

        let first = RollingLogWriter::open_with_time(&logs_dir, cfg, fixed_clock_zero).unwrap();
        assert!(archive_names(&logs_dir).is_empty());
        first.write_record(b"run-1\n", true).unwrap();
        drop(first);

        // 同一秒连续重启 6 次：必须产生递增不冲突序号并仅保留最近 3 份归档。
        for run in 2..=7 {
            let writer =
                RollingLogWriter::open_with_time(&logs_dir, cfg, fixed_clock_zero).unwrap();
            let line = format!("run-{run}\n");
            writer.write_record(line.as_bytes(), true).unwrap();
            drop(writer);
        }

        let kept = archive_names(&logs_dir);
        assert_eq!(
            kept,
            vec![
                "verdantor-20261226-084123-0004.log",
                "verdantor-20261226-084123-0005.log",
                "verdantor-20261226-084123-0006.log",
            ]
        );
        // 即使较早的 0001..0003 已被淘汰，再次同秒重启仍应延续递增序号 0007，绝不复用 0001。
        let run8 = RollingLogWriter::open_with_time(&logs_dir, cfg, fixed_clock_zero).unwrap();
        drop(run8);
        let kept_after_8 = archive_names(&logs_dir);
        assert_eq!(
            kept_after_8,
            vec![
                "verdantor-20261226-084123-0005.log",
                "verdantor-20261226-084123-0006.log",
                "verdantor-20261226-084123-0007.log",
            ]
        );
        assert_eq!(
            fs::read_to_string(logs_dir.join("verdantor-20261226-084123-0007.log")).unwrap(),
            "run-7\n"
        );
        assert_eq!(
            fs::read_to_string(logs_dir.join(ACTIVE_LOG_FILE_NAME)).unwrap(),
            ""
        );

        // 无关与非本引擎格式文件及目录保持完整无损。
        assert_eq!(fs::read(&unrelated_txt).unwrap(), b"keep me");
        assert_eq!(fs::read(&unrelated_log).unwrap(), b"manual log");
        assert_eq!(fs::read(&other_log).unwrap(), b"third party log");
        assert_eq!(fs::read(&bad_date_log).unwrap(), b"invalid date external");
        assert_eq!(fs::read(&five_digit_log).unwrap(), b"5-digit external");
        assert!(subdir.is_dir());
    }

    #[test]
    fn runtime_rotation_enforces_single_file_cap_and_total_directory_quota() {
        let temp = TempDir::new("runtime_quota");
        let logs_dir = LocalDataPaths::from_root(temp.0.clone()).logs_dir();
        fs::create_dir_all(&logs_dir).unwrap();
        let unrelated = logs_dir.join("unrelated.log");
        fs::write(&unrelated, vec![b'x'; 2048]).unwrap();

        let cfg = RollingLogConfig {
            max_file_bytes: 200,
            max_archived_files: 5,
            // 活动文件预留 200B + 归档配额 450B = 650B 总上限。
            max_total_bytes: 650,
        };
        let writer = RollingLogWriter::open_with_time(&logs_dir, cfg, fixed_clock_zero).unwrap();

        // 连续写入多条约 80 字节的记录，触发多次运行期滚动与总体积配额裁剪。
        for i in 0..18 {
            let line = format!(
                "2026-12-26T08:41:23Z INFO client::test: event_index={i:02} payload=steady_roll\n"
            );
            assert!(line.len() < 200);
            writer.write_record(line.as_bytes(), true).unwrap();

            let active_len = fs::metadata(logs_dir.join(ACTIVE_LOG_FILE_NAME))
                .unwrap()
                .len();
            assert!(
                active_len <= cfg.max_file_bytes,
                "active latest.log ({active_len}) must stay <= max_file_bytes ({})",
                cfg.max_file_bytes
            );
            let managed_total = managed_total_bytes(&logs_dir);
            assert!(
                managed_total <= cfg.max_total_bytes,
                "managed logs total ({managed_total}) must stay <= quota ({})",
                cfg.max_total_bytes
            );
        }

        // 单条超大含多字节 UTF-8 的日志必须在字符边界安全截断且绝不突破单文件与总目录配额。
        let oversized = format!("{}尾部\n", "中文日志内容".repeat(30));
        assert!(oversized.len() as u64 > cfg.max_file_bytes);
        writer.write_record(oversized.as_bytes(), true).unwrap();
        let active_text = fs::read_to_string(logs_dir.join(ACTIVE_LOG_FILE_NAME))
            .expect("truncated log must remain valid UTF-8");
        assert!(active_text.ends_with("...[truncated]\n"));
        assert!(active_text.len() as u64 <= cfg.max_file_bytes);
        assert!(managed_total_bytes(&logs_dir) <= cfg.max_total_bytes);

        let archives = archive_names(&logs_dir);
        assert!(archives.len() >= 2, "must rotate multiple times at runtime");
        assert!(archives.len() <= cfg.max_archived_files);
        for name in &archives {
            let content = fs::read_to_string(logs_dir.join(name)).unwrap();
            assert!(content.ends_with('\n'));
            assert!(content.len() as u64 <= cfg.max_file_bytes);
        }
        // 目录内无关大文件不受配额裁剪影响。
        assert_eq!(fs::metadata(&unrelated).unwrap().len(), 2048);
    }

    #[test]
    fn graceful_degradation_when_logs_dir_or_latest_is_uncreatable_without_panic() {
        let temp = TempDir::new("degrade");
        let root = temp.0.clone();

        // 场景 1：<data_root>/logs 已被常规文件占位，无法创建日志目录。
        let occupied_logs = root.join("logs");
        fs::write(&occupied_logs, b"occupied").unwrap();
        assert!(RollingLogWriter::open(&occupied_logs, RollingLogConfig::default()).is_err());

        let mut app = App::new();
        app.insert_resource(LocalDataPaths::from_root(root.clone()));
        assert!(
            build_log_layer(&mut app).is_none(),
            "日志目录不可创建时必须返回 None 优雅降级而不 panic"
        );

        // 场景 2：logs 目录存在，但 latest.log 被子目录占位。
        let logs_dir2 = temp.0.join("logs_dir_conflict");
        fs::create_dir_all(logs_dir2.join(ACTIVE_LOG_FILE_NAME)).unwrap();
        assert!(RollingLogWriter::open(&logs_dir2, RollingLogConfig::default()).is_err());

        // 场景 3：未挂载 LocalDataPaths 时同样直接返回 None 而不触碰 OS 默认目录。
        let mut bare_app = App::new();
        assert!(build_log_layer(&mut bare_app).is_none());
    }

    #[test]
    fn runtime_rotation_rejects_dir_or_symlink_latest_and_unreadable_dir_without_unbounded_growth()
    {
        let temp = TempDir::new("runtime_path_safety");
        let logs_dir = LocalDataPaths::from_root(temp.0.clone()).logs_dir();
        let cfg = RollingLogConfig {
            max_file_bytes: 64,
            max_archived_files: 2,
            max_total_bytes: 256,
        };

        // 场景 1：运行期触发轮转前，latest.log 被替换为子目录 -> 必须拒绝改名与重开写入，走限频降级。
        let writer = RollingLogWriter::open_with_time(&logs_dir, cfg, fixed_clock_zero).unwrap();
        writer.write_record(&[b'a'; 50], true).unwrap();
        {
            let mut state = writer.inner.lock().unwrap();
            let _ = state.writer.take();
        }
        let latest_path = logs_dir.join(ACTIVE_LOG_FILE_NAME);
        fs::remove_file(&latest_path).unwrap();
        fs::create_dir_all(&latest_path).unwrap();
        assert!(writer.write_record(&[b'b'; 40], true).is_err());
        assert!(latest_path.is_dir());
        assert!(archive_names(&logs_dir).is_empty());

        // 场景 2（Unix）：latest.log 被替换为符号链接 -> 必须拒绝改名与跟随写入。
        #[cfg(unix)]
        {
            let target_file = temp.0.join("outside_target.txt");
            fs::write(&target_file, b"untouched").unwrap();
            fs::remove_dir_all(&latest_path).unwrap();
            std::os::unix::fs::symlink(&target_file, &latest_path).unwrap();
            assert!(writer.write_record(&[b'c'; 40], true).is_err());
            assert_eq!(fs::read(&target_file).unwrap(), b"untouched");
            assert!(archive_names(&logs_dir).is_empty());
        }

        // 场景 3：运行期目录消失（read_dir 不可列举）时绝不静默跳过淘汰或无界新建归档。
        let logs_dir2 = temp.0.join("missing_dir_midrun");
        let writer2 = RollingLogWriter::open_with_time(&logs_dir2, cfg, fixed_clock_zero).unwrap();
        writer2.write_record(&[b'x'; 50], true).unwrap();
        fs::remove_dir_all(&logs_dir2).unwrap();

        let subscriber = Registry::default().with(
            tracing_subscriber::fmt::Layer::default()
                .with_ansi(false)
                .with_writer(writer2.clone()),
        );
        tracing::subscriber::with_default(subscriber, || {
            log::error!("trigger runtime rotation failure 1");
            log::error!("trigger runtime rotation failure 2");
            log::error!("trigger runtime rotation failure 3");
        });

        assert!(!logs_dir2.exists());
        let state = writer2.inner.lock().unwrap();
        assert!(state.last_error_report.is_some());
        assert!(
            state.suppressed_errors >= 1,
            "30s 冷却期内连续错误应被合并限频而非刷屏"
        );
    }

    #[test]
    fn flush_guard_drop_flushes_buffered_debug_while_other_writer_clones_stay_alive() {
        let temp = TempDir::new("flush_guard_drop");
        let logs_dir = LocalDataPaths::from_root(temp.0.clone()).logs_dir();
        let cfg = RollingLogConfig {
            max_file_bytes: 4096,
            max_archived_files: 2,
            max_total_bytes: 16384,
        };

        let (layer, writer) = build_layer_for_dir(&logs_dir, cfg).expect("init file log");
        // 额外保留一份 Arc 写者引用，确保 BufWriter 不会因 subscriber 析构而被连带释放，
        // 从而真正验证是 FileLogFlushGuard::drop 触发的刷盘。
        let keep_alive_writer = writer.clone();
        let guard = FileLogFlushGuard(writer);

        let subscriber = Registry::default()
            .with(layer)
            .with(EnvFilter::new("debug"));
        tracing::subscriber::with_default(subscriber, || {
            log::debug!("buffered debug tail before clean exit");
        });

        let latest_path = logs_dir.join(ACTIVE_LOG_FILE_NAME);
        let before_drop = fs::read_to_string(&latest_path).unwrap();
        assert!(
            !before_drop.contains("buffered debug tail before clean exit"),
            "DEBUG 缓冲日志在 Guard Drop 前不应已强制刷盘"
        );

        drop(guard);
        let after_drop = fs::read_to_string(&latest_path).unwrap();
        assert!(
            after_drop.contains("buffered debug tail before clean exit"),
            "FileLogFlushGuard Drop 后必须立刻将该 DEBUG 日志刷盘"
        );

        drop(keep_alive_writer);
    }
}
