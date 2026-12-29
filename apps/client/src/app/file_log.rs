use std::fs::{self, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use bevy::log::tracing::Metadata;
use bevy::log::tracing_subscriber;
#[cfg(feature = "profile-tracy")]
use bevy::log::tracing_subscriber::Layer as _;
use bevy::log::tracing_subscriber::fmt::MakeWriter;
use bevy::log::{BoxedLayer, Level};
use bevy::prelude::{App, Resource};

use crate::app::data_paths::{LocalDataPaths, is_blank_os};

/// 当前会话活动日志文件名（位于 `<data_root>/logs/latest.log`）。
pub(crate) const ACTIVE_LOG_FILE_NAME: &str = "latest.log";
/// 启动轮转保留的历史备份上限（`verdantor.1.log` .. `verdantor.5.log`）。
pub(crate) const MAX_BACKUP_FILES: usize = 5;
/// 单次会话活动日志文件的字节上限（8 MiB）。
pub(crate) const MAX_SESSION_LOG_BYTES: u64 = 8 * 1024 * 1024;

const LIMIT_REACHED_NOTICE: &[u8] =
    b"... [log file limit reached; further logs continue on stderr]\n";

/// 进程退出时用于兜底刷盘的资源守卫（确保 `INFO`/`DEBUG`/`TRACE` 缓冲尾部不丢失）。
#[derive(Resource)]
struct FileLogFlushGuard(RollingLogWriter);

impl Drop for FileLogFlushGuard {
    fn drop(&mut self) {
        self.0.flush();
    }
}

/// `LogPlugin::custom_layer` 回调：基于 `LocalDataPaths::logs_dir()` 构建纯文本文件日志层。
pub(crate) fn build_log_layer(app: &mut App) -> Option<BoxedLayer> {
    let logs_dir = app.world().get_resource::<LocalDataPaths>()?.logs_dir();
    match build_layer_for_dir(&logs_dir, MAX_SESSION_LOG_BYTES) {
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

/// 为指定日志目录构建无 ANSI 转义码的 `tracing_subscriber::fmt::Layer` 与底层写入器。
pub(crate) fn build_layer_for_dir(
    logs_dir: &Path,
    max_bytes: u64,
) -> Result<(BoxedLayer, RollingLogWriter), String> {
    let writer = RollingLogWriter::open(logs_dir, max_bytes)?;
    let layer = tracing_subscriber::fmt::Layer::default()
        .with_ansi(false)
        .with_writer(writer.clone());
    #[cfg(feature = "profile-tracy")]
    let layer = layer.with_filter(tracing_subscriber::filter::FilterFn::new(|meta| {
        meta.fields().field("tracy.frame_mark").is_none()
    }));
    Ok((Box::new(layer), writer))
}

/// 线程安全的本地会话文件日志写入器，实现 `tracing_subscriber::fmt::MakeWriter`。
#[derive(Clone)]
pub(crate) struct RollingLogWriter {
    inner: Arc<Mutex<RollingLogState>>,
}

impl RollingLogWriter {
    /// 打开日志目录：按需创建目录、对已有非空 `latest.log` 执行一次启动顺延轮转，并截断重建活动日志。
    pub(crate) fn open(logs_dir: &Path, max_bytes: u64) -> Result<Self, String> {
        ensure_logs_dir(logs_dir)?;
        let latest_path = logs_dir.join(ACTIVE_LOG_FILE_NAME);
        rotate_on_startup(logs_dir, &latest_path)?;
        ensure_regular_file_if_exists(&latest_path)?;
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&latest_path)
            .map_err(|err| format!("无法打开日志文件 '{}': {err}", latest_path.display()))?;

        Ok(Self {
            inner: Arc::new(Mutex::new(RollingLogState {
                latest_path,
                writer: Some(BufWriter::new(Box::new(file))),
                written_bytes: 0,
                max_bytes,
                stopped: false,
            })),
        })
    }

    /// 主动将缓冲区内容刷新到底层文件。
    pub(crate) fn flush(&self) {
        if let Ok(mut state) = self.inner.lock() {
            let _ = state.flush_writer();
        }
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
        // 对 WARN/ERROR（含 startup_warnings 及关窗/崩溃前告警错误）立即 flush，
        // 常规日志走 BufWriter 缓冲并在退出时由 FileLogFlushGuard 兜底刷盘。
        RollingEventGuard {
            writer: self,
            flush_immediately: *meta.level() <= Level::WARN,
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
        state.write_bytes(buf, self.flush_immediately)?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        let Ok(mut state) = self.writer.inner.lock() else {
            return Err(io::Error::other("rolling log mutex poisoned"));
        };
        state.flush_writer()
    }
}

struct RollingLogState {
    latest_path: PathBuf,
    writer: Option<BufWriter<Box<dyn Write + Send>>>,
    written_bytes: u64,
    max_bytes: u64,
    stopped: bool,
}

impl RollingLogState {
    fn flush_writer(&mut self) -> io::Result<()> {
        if self.stopped {
            return Ok(());
        }
        let Some(writer) = self.writer.as_mut() else {
            return Ok(());
        };
        if let Err(err) = writer.flush() {
            self.fail_and_stop(&err);
            return Err(err);
        }
        Ok(())
    }

    fn write_bytes(&mut self, buf: &[u8], flush_now: bool) -> io::Result<()> {
        if self.stopped {
            return Ok(());
        }
        if let Err(err) = self.write_bytes_inner(buf, flush_now) {
            self.fail_and_stop(&err);
            return Err(err);
        }
        Ok(())
    }

    fn write_bytes_inner(&mut self, buf: &[u8], flush_now: bool) -> io::Result<()> {
        let Some(writer) = self.writer.as_mut() else {
            self.stopped = true;
            return Ok(());
        };
        let notice_len = LIMIT_REACHED_NOTICE.len() as u64;
        let has_notice_room = self.max_bytes >= notice_len;
        let body_cap = if has_notice_room {
            self.max_bytes - notice_len
        } else {
            self.max_bytes
        };

        let remaining_body = body_cap.saturating_sub(self.written_bytes);
        if (buf.len() as u64) <= remaining_body {
            writer.write_all(buf)?;
            self.written_bytes += buf.len() as u64;
            if flush_now {
                writer.flush()?;
            }
            return Ok(());
        }

        let rem = usize::try_from(remaining_body).unwrap_or(usize::MAX);
        let prefix = truncate_utf8_prefix(buf, rem);
        if !prefix.is_empty() {
            writer.write_all(prefix)?;
            self.written_bytes += prefix.len() as u64;
        }
        if has_notice_room {
            writer.write_all(LIMIT_REACHED_NOTICE)?;
            self.written_bytes += notice_len;
        }

        writer.flush()?;
        if let Some(writer) = self.writer.take() {
            let _ = writer.into_parts();
        }
        self.stopped = true;
        Ok(())
    }

    fn fail_and_stop(&mut self, err: &io::Error) {
        if let Some(writer) = self.writer.take() {
            let _ = writer.into_parts();
        }
        self.stopped = true;
        let _ = writeln!(
            io::stderr(),
            "verdantor: warning: 运行期写入日志文件 '{}' 失败: {err}；后续日志仅保留终端输出",
            self.latest_path.display()
        );
    }
}

fn ensure_logs_dir(logs_dir: &Path) -> Result<(), String> {
    if is_blank_os(logs_dir.as_os_str()) {
        return Err("日志目录路径不能为空或纯空白".to_owned());
    }
    match fs::symlink_metadata(logs_dir) {
        Ok(meta) if is_symlink_or_reparse(&meta) => {
            let target = fs::metadata(logs_dir)
                .map_err(|e| format!("日志目录符号链接 '{}' 无效: {e}", logs_dir.display()))?;
            if !target.is_dir() {
                return Err(format!("日志目录路径 '{}' 不是目录", logs_dir.display()));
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
        Err(err) => Err(format!("无法访问日志目录 '{}': {err}", logs_dir.display())),
    }
}

fn backup_file_path(logs_dir: &Path, index: usize) -> PathBuf {
    logs_dir.join(format!("verdantor.{index}.log"))
}

fn ensure_regular_file_if_exists(path: &Path) -> Result<Option<u64>, String> {
    match fs::symlink_metadata(path) {
        Ok(meta) if is_symlink_or_reparse(&meta) || !meta.is_file() => Err(format!(
            "日志路径 '{}' 已存在且不是常规文件",
            path.display()
        )),
        Ok(meta) => Ok(Some(meta.len())),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(format!("无法检查日志路径 '{}': {err}", path.display())),
    }
}

fn rotate_on_startup(logs_dir: &Path, latest_path: &Path) -> Result<(), String> {
    if ensure_regular_file_if_exists(latest_path)?.is_none_or(|len| len == 0) {
        return Ok(());
    }
    for index in 1..=MAX_BACKUP_FILES {
        ensure_regular_file_if_exists(&backup_file_path(logs_dir, index))?;
    }
    let oldest = backup_file_path(logs_dir, MAX_BACKUP_FILES);
    if fs::symlink_metadata(&oldest).is_ok() {
        fs::remove_file(&oldest)
            .map_err(|e| format!("删除最旧备份日志 '{}' 失败: {e}", oldest.display()))?;
    }
    for index in (1..MAX_BACKUP_FILES).rev() {
        rename_regular_file(
            &backup_file_path(logs_dir, index),
            &backup_file_path(logs_dir, index + 1),
        )?;
    }
    rename_regular_file(latest_path, &backup_file_path(logs_dir, 1))
}

fn rename_regular_file(src: &Path, dst: &Path) -> Result<(), String> {
    if ensure_regular_file_if_exists(src)?.is_none() {
        return Ok(());
    }
    if ensure_regular_file_if_exists(dst)?.is_some() {
        return Err(format!("备份日志目标 '{}' 意外占用", dst.display()));
    }
    fs::rename(src, dst).map_err(|e| {
        format!(
            "轮转日志 '{}' -> '{}' 失败: {e}",
            src.display(),
            dst.display()
        )
    })
}

fn truncate_utf8_prefix(bytes: &[u8], max_bytes: usize) -> &[u8] {
    let limit = max_bytes.min(bytes.len());
    let valid_end = match std::str::from_utf8(bytes) {
        Ok(s) => s.len(),
        Err(e) => e.valid_up_to(),
    };
    if valid_end < limit {
        return &bytes[..limit];
    }
    let valid = std::str::from_utf8(&bytes[..valid_end]).unwrap_or_default();
    let mut end = limit;
    while end > 0 && !valid.is_char_boundary(end) {
        end -= 1;
    }
    &bytes[..end]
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

    #[test]
    fn startup_creates_latest_log_without_ansi_and_flushes_warn_error_immediately() {
        let temp = TempDir::new("basic_write");
        let logs_dir = LocalDataPaths::from_root(temp.0.clone()).logs_dir();
        assert!(!logs_dir.exists());

        let (file_layer, writer) =
            build_layer_for_dir(&logs_dir, MAX_SESSION_LOG_BYTES).expect("init file log layer");
        let keep_alive = writer.clone();
        let guard = FileLogFlushGuard(writer);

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
            log::info!("startup info buffered");
            log::warn!("startup_warning: fallback core pack");
            log::error!("critical failure simulated");
            log::debug!("filtered debug message");
        });

        let latest_path = logs_dir.join(ACTIVE_LOG_FILE_NAME);
        assert!(latest_path.is_file());

        // 未 Drop guard 前，WARN/ERROR 必须已立即落盘。
        let before_drop = fs::read_to_string(&latest_path).expect("read latest.log");
        assert!(!before_drop.contains('\x1b'));
        assert!(before_drop.contains("WARN"));
        assert!(before_drop.contains("startup_warning: fallback core pack"));
        assert!(before_drop.contains("ERROR"));
        assert!(before_drop.contains("critical failure simulated"));
        assert!(!before_drop.contains("filtered debug message"));

        // Drop guard 后，INFO 缓冲同样刷入磁盘。
        drop(guard);
        let after_drop = fs::read_to_string(&latest_path).expect("read latest.log after drop");
        assert!(after_drop.contains("INFO"));
        assert!(after_drop.contains("startup info buffered"));
        drop(keep_alive);

        let terminal_text = String::from_utf8(terminal_sink.lock().unwrap().clone()).unwrap();
        assert!(terminal_text.contains("startup info buffered"));
        assert!(terminal_text.contains("critical failure simulated"));
    }

    #[test]
    fn startup_rotation_shifts_numbered_backups_and_preserves_empty_and_unrelated_files() {
        let temp = TempDir::new("startup_rotation");
        let logs_dir = LocalDataPaths::from_root(temp.0.clone()).logs_dir();
        fs::create_dir_all(&logs_dir).unwrap();

        let unrelated_txt = logs_dir.join("notes.txt");
        let unrelated_log = logs_dir.join("verdantor-manual.log");
        let subdir = logs_dir.join("keep_dir");
        fs::write(&unrelated_txt, b"keep me").unwrap();
        fs::write(&unrelated_log, b"manual log").unwrap();
        fs::create_dir_all(&subdir).unwrap();

        // 空 latest.log 直接复用，不应浪费备份槽位。
        fs::write(logs_dir.join(ACTIVE_LOG_FILE_NAME), b"").unwrap();
        let w1 = RollingLogWriter::open(&logs_dir, MAX_SESSION_LOG_BYTES).unwrap();
        assert!(!backup_file_path(&logs_dir, 1).exists());
        w1.make_writer().write_all(b"session-1\n").unwrap();
        drop(w1);

        // 连续启动 6 次（写满 6 份非空会话），验证顺延 .1..5 覆盖且无 .6。
        for session in 2..=7 {
            let w = RollingLogWriter::open(&logs_dir, MAX_SESSION_LOG_BYTES).unwrap();
            w.make_writer()
                .write_all(format!("session-{session}\n").as_bytes())
                .unwrap();
            drop(w);
        }

        // 第 8 次启动（不写入）使 session-7 顺延至 verdantor.1.log，session-3 至 verdantor.5.log。
        let _w8 = RollingLogWriter::open(&logs_dir, MAX_SESSION_LOG_BYTES).unwrap();
        for idx in 1..=MAX_BACKUP_FILES {
            let expected = format!("session-{}\n", 8 - idx);
            assert_eq!(
                fs::read_to_string(backup_file_path(&logs_dir, idx)).unwrap(),
                expected
            );
        }
        assert!(!backup_file_path(&logs_dir, 6).exists());
        assert_eq!(
            fs::read_to_string(logs_dir.join(ACTIVE_LOG_FILE_NAME)).unwrap(),
            ""
        );

        assert_eq!(fs::read(&unrelated_txt).unwrap(), b"keep me");
        assert_eq!(fs::read(&unrelated_log).unwrap(), b"manual log");
        assert!(subdir.is_dir());
    }

    #[test]
    fn runtime_session_cap_preserves_first_incident_truncates_safely_and_stops() {
        let temp = TempDir::new("session_cap");
        let logs_dir = LocalDataPaths::from_root(temp.0.clone()).logs_dir();
        let max_bytes = 120_u64;
        let writer = RollingLogWriter::open(&logs_dir, max_bytes).unwrap();

        writer
            .make_writer()
            .write_all(b"first incident line\n")
            .unwrap();
        let oversized = format!("{}尾部\n", "中文日志".repeat(20));
        writer
            .make_writer()
            .write_all(oversized.as_bytes())
            .unwrap();
        // 后续日志直接静默停写（文件不再增长，也不返回错误/panic）。
        writer
            .make_writer()
            .write_all(b"later line must be ignored in file\n")
            .unwrap();

        let latest_path = logs_dir.join(ACTIVE_LOG_FILE_NAME);
        let content = fs::read_to_string(&latest_path).expect("valid UTF-8 log");
        assert!(content.starts_with("first incident line\n"));
        assert!(
            content.ends_with("... [log file limit reached; further logs continue on stderr]\n")
        );
        assert!(content.len() as u64 <= max_bytes);
        assert!(!content.contains("later line must be ignored in file"));
        assert!(writer.inner.lock().unwrap().stopped);
        assert!(writer.inner.lock().unwrap().writer.is_none());

        // 另测正文预算恰满与仅余 1 字节时，下一条超额仍完整写出截断尾注且总字节 <= max_bytes。
        for prefill in [10_usize, 9_usize] {
            let edge_logs = temp.0.join(format!("edge_cap_{prefill}"));
            let edge_max = LIMIT_REACHED_NOTICE.len() as u64 + 10;
            let edge_writer = RollingLogWriter::open(&edge_logs, edge_max).unwrap();
            edge_writer
                .make_writer()
                .write_all(&vec![b'a'; prefill])
                .unwrap();
            edge_writer.make_writer().write_all(b"overflow\n").unwrap();
            let text = fs::read_to_string(edge_logs.join(ACTIVE_LOG_FILE_NAME)).unwrap();
            assert!(text.ends_with(std::str::from_utf8(LIMIT_REACHED_NOTICE).unwrap()));
            assert_eq!(text.len() as u64, edge_max);
        }

        // 另测运行期 I/O 失败：立即丢弃缓冲并置 stopped=true，绝不经 Drop 二次写盘或重开。
        let logs_err = temp.0.join("io_err_logs");
        let writer_err = RollingLogWriter::open(&logs_err, MAX_SESSION_LOG_BYTES).unwrap();
        let ro_path = temp.0.join("readonly_sink.log");
        fs::write(&ro_path, b"seed").unwrap();
        let ro_file = fs::File::open(&ro_path).unwrap();
        writer_err.inner.lock().unwrap().writer = Some(BufWriter::new(Box::new(ro_file)));
        assert!(writer_err.make_writer().write_all(b"fail flush\n").is_err());
        assert!(writer_err.inner.lock().unwrap().stopped);
        assert!(writer_err.inner.lock().unwrap().writer.is_none());
        assert!(writer_err.make_writer().write_all(b"ignored\n").is_ok());

        // 统计底层 write 调用次数：先缓冲一条不刷盘的日志，再在下次刷盘失败时验证 into_parts 阻止 Drop 二次 write。
        struct CountingFailWriter(Arc<std::sync::atomic::AtomicUsize>);
        impl Write for CountingFailWriter {
            fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Err(io::Error::other("simulated failure"))
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let write_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let count_writer =
            RollingLogWriter::open(&temp.0.join("count_err_logs"), MAX_SESSION_LOG_BYTES).unwrap();
        count_writer.inner.lock().unwrap().writer = Some(BufWriter::new(Box::new(
            CountingFailWriter(Arc::clone(&write_calls)),
        )));
        {
            let mut st = count_writer.inner.lock().unwrap();
            st.write_bytes(b"buffered debug\n", false).unwrap();
        }
        assert_eq!(write_calls.load(Ordering::Relaxed), 0);
        assert!(
            count_writer
                .make_writer()
                .write_all(b"trigger error\n")
                .is_err()
        );
        assert_eq!(
            write_calls.load(Ordering::Relaxed),
            1,
            "BufWriter::into_parts 必须丢弃未刷缓冲，防止 Drop 触发二次 write"
        );
    }

    #[test]
    fn rejects_directory_or_symlink_and_degrades_without_panic() {
        let temp = TempDir::new("degrade");

        // 1. logs 目录本身被普通文件占位。
        let root1 = temp.0.join("case1");
        fs::create_dir_all(&root1).unwrap();
        fs::write(root1.join("logs"), b"occupied").unwrap();
        let mut app = App::new();
        app.insert_resource(LocalDataPaths::from_root(root1));
        assert!(build_log_layer(&mut app).is_none());

        // 2. latest.log 被目录占位。
        let logs2 = temp.0.join("case2_logs");
        fs::create_dir_all(logs2.join(ACTIVE_LOG_FILE_NAME)).unwrap();
        assert!(RollingLogWriter::open(&logs2, MAX_SESSION_LOG_BYTES).is_err());

        // 3. 备份槽位 verdantor.5.log 或任意中间槽位 (.1) 被目录占位 -> 预检即失败，绝不误删 .5 或顺移 .2..=.4。
        let logs3 = temp.0.join("case3_logs");
        fs::create_dir_all(&logs3).unwrap();
        fs::write(logs3.join(ACTIVE_LOG_FILE_NAME), b"non-empty").unwrap();
        fs::create_dir_all(backup_file_path(&logs3, 5)).unwrap();
        assert!(RollingLogWriter::open(&logs3, MAX_SESSION_LOG_BYTES).is_err());
        assert!(backup_file_path(&logs3, 5).is_dir());
        assert_eq!(
            fs::read(logs3.join(ACTIVE_LOG_FILE_NAME)).unwrap(),
            b"non-empty"
        );

        let logs3b = temp.0.join("case3b_logs");
        fs::create_dir_all(&logs3b).unwrap();
        fs::write(logs3b.join(ACTIVE_LOG_FILE_NAME), b"current-session").unwrap();
        fs::create_dir_all(backup_file_path(&logs3b, 1)).unwrap();
        for idx in 2..=MAX_BACKUP_FILES {
            fs::write(backup_file_path(&logs3b, idx), format!("backup-{idx}")).unwrap();
        }
        assert!(RollingLogWriter::open(&logs3b, MAX_SESSION_LOG_BYTES).is_err());
        assert_eq!(
            fs::read(logs3b.join(ACTIVE_LOG_FILE_NAME)).unwrap(),
            b"current-session"
        );
        for idx in 2..=MAX_BACKUP_FILES {
            assert_eq!(
                fs::read_to_string(backup_file_path(&logs3b, idx)).unwrap(),
                format!("backup-{idx}")
            );
        }

        // 4. Unix 下 latest.log 为符号链接 -> 拒绝改名/覆写与跟随。
        #[cfg(unix)]
        {
            let logs4 = temp.0.join("case4_logs");
            fs::create_dir_all(&logs4).unwrap();
            let target = temp.0.join("outside.txt");
            fs::write(&target, b"untouched").unwrap();
            std::os::unix::fs::symlink(&target, logs4.join(ACTIVE_LOG_FILE_NAME)).unwrap();
            assert!(RollingLogWriter::open(&logs4, MAX_SESSION_LOG_BYTES).is_err());
            assert_eq!(fs::read(&target).unwrap(), b"untouched");
        }

        // 5. 未挂载 LocalDataPaths 时静默降级。
        let mut bare_app = App::new();
        assert!(build_log_layer(&mut bare_app).is_none());
    }

    #[test]
    fn flush_guard_drop_flushes_buffered_debug_while_other_writer_clones_stay_alive() {
        let temp = TempDir::new("flush_guard_drop");
        let logs_dir = LocalDataPaths::from_root(temp.0.clone()).logs_dir();

        let (layer, writer) =
            build_layer_for_dir(&logs_dir, MAX_SESSION_LOG_BYTES).expect("init file log");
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
