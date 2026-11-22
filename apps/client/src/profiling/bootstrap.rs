use bevy::{log::LogPlugin, prelude::App};

use crate::{config::Options, error::ProfilingError};

use super::CaptureSession;

#[cfg(feature = "profiling")]
static INITIALIZATION_CLAIMED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// 日志先于内容与宿主启动，后续 `DefaultPlugins` 复用此入口。
pub(crate) fn initialize(options: &Options) -> Result<(App, CaptureSession), ProfilingError> {
    #[cfg(feature = "profiling")]
    {
        initialize_profiled(options)
    }
    #[cfg(not(feature = "profiling"))]
    {
        let _ = options;
        if std::env::var_os(super::contract::CAPTURE_ID_ENV).is_some()
            || std::env::var_os(super::contract::CONNECT_WAIT_ENV).is_some()
        {
            return Err(ProfilingError::NotCompiled);
        }
        let mut app = App::new();
        app.add_plugins(LogPlugin::default());
        Ok((app, CaptureSession::disabled()))
    }
}

#[cfg(feature = "profiling")]
fn initialize_profiled(options: &Options) -> Result<(App, CaptureSession), ProfilingError> {
    use super::{contract::TARGET, settings::Settings};
    use tracing_tracy::client::Client;

    let settings = Settings::from_env()?;
    if INITIALIZATION_CLAIMED
        .compare_exchange(
            false,
            true,
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire,
        )
        .is_err()
    {
        return Err(ProfilingError::AlreadyInitialized);
    }
    let mut app = App::new();
    app.add_plugins(LogPlugin {
        custom_layer: |_app| {
            Some(Box::new(tracing_tracy::TracyLayer::new(
                LayerConfig::default(),
            )))
        },
        fmt_layer: |_app| Some(formatted_log_layer()),
        enable_tracy: false,
        ..LogPlugin::default()
    });
    let installed = tracing::dispatcher::get_default(|dispatch| {
        dispatch
            .downcast_ref::<tracing_tracy::TracyLayer<LayerConfig>>()
            .is_some()
    });
    if !installed {
        return Err(ProfilingError::SubscriberUnavailable);
    }
    if !tracing::enabled!(target: TARGET, tracing::Level::INFO) {
        return Err(ProfilingError::FilteredOut);
    }
    if let Some(wait) = settings.connect_wait {
        let started = std::time::Instant::now();
        while !Client::is_connected() {
            if started.elapsed() >= wait {
                return Err(ProfilingError::ConnectTimeout(wait));
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }
    let session = CaptureSession::begin(&settings, options);
    session.install_identity(&mut app);
    bevy::log::info!(
        "Tracy 本机按需剖析会话：capture_id={}，pid={}",
        settings.capture_id,
        std::process::id()
    );
    Ok((app, session))
}

#[cfg(feature = "profiling")]
#[derive(Default)]
struct LayerConfig {
    fields: tracing_subscriber::fmt::format::DefaultFields,
}

#[cfg(feature = "profiling")]
impl tracing_tracy::Config for LayerConfig {
    type Formatter = tracing_subscriber::fmt::format::DefaultFields;

    fn formatter(&self) -> &Self::Formatter {
        &self.fields
    }

    fn stack_depth(&self, _metadata: &tracing::Metadata<'_>) -> u16 {
        0
    }

    fn format_fields_in_zone_name(&self) -> bool {
        false
    }
}

#[cfg(feature = "profiling")]
fn formatted_log_layer() -> bevy::log::BoxedFmtLayer {
    use tracing_subscriber::Layer;
    let filter = tracing_subscriber::filter::filter_fn(|metadata| {
        metadata.target() != super::contract::TARGET
            && metadata.fields().field("tracy.frame_mark").is_none()
    });
    Box::new(
        tracing_subscriber::fmt::layer()
            .with_writer(std::io::stderr)
            .with_filter(filter),
    )
}

#[cfg(all(test, feature = "profiling"))]
mod tests {
    use std::{
        fs,
        net::TcpListener,
        process::{Command, Stdio},
        thread,
        time::{Duration, Instant},
    };

    use super::super::contract::{CAPTURE_ID_ENV, CONNECT_WAIT_ENV};
    use super::*;

    const CASE_ENV: &str = "VERDANTOR_TEST_PROFILING_ENTRY";

    // 全局入口在独立进程内初始化，手动模式无需collector，重复调用明确失败。
    #[test]
    fn global_entry_initializes_once_without_a_collector() {
        run_case("manual");
    }

    // 外部已占用的subscriber保持原样，入口明确返回安装失败。
    #[test]
    fn occupied_global_subscriber_is_rejected() {
        run_case("occupied");
    }

    // 过滤器屏蔽关键事件时明确失败，避免生成没有业务区间的成功报告。
    #[test]
    fn disabled_profiling_filter_is_rejected() {
        run_case("filtered");
    }

    // 未连接collector只等待声明时限，不启动内容、宿主或窗口。
    #[test]
    fn collector_handshake_is_bounded_before_startup() {
        run_case("timeout");
    }

    fn run_case(case: &str) {
        let directory = tempfile::tempdir().unwrap();
        let stdout = directory.path().join("stdout.log");
        let stderr = directory.path().join("stderr.log");
        let reservation = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let path = module_path!().split_once("::").unwrap().1;
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args([
                format!("{path}::isolated_entry"),
                "--exact".into(),
                "--ignored".into(),
                "--nocapture".into(),
                "--test-threads=1".into(),
            ])
            .env(CASE_ENV, case)
            .env(
                "TRACY_PORT",
                reservation.local_addr().unwrap().port().to_string(),
            )
            .env("TRACY_NO_SYS_TRACE", "1")
            .env("TRACY_NO_SAMPLING", "1")
            .env_remove("TRACY_NO_EXIT")
            .env_remove("RUST_LOG")
            .env_remove(CAPTURE_ID_ENV)
            .env_remove(CONNECT_WAIT_ENV)
            .stdin(Stdio::null())
            .stdout(fs::File::create_new(&stdout).unwrap())
            .stderr(fs::File::create_new(&stderr).unwrap());
        if case == "filtered" {
            command.env("RUST_LOG", "off");
        }
        if case == "timeout" {
            command
                .env(CAPTURE_ID_ENV, uuid::Uuid::new_v4().to_string())
                .env(CONNECT_WAIT_ENV, "1");
        }
        let mut child = command.spawn().unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        let status = loop {
            if let Some(status) = child.try_wait().unwrap() {
                break status;
            }
            if Instant::now() >= deadline {
                child.kill().unwrap();
                child.wait().unwrap();
                panic!(
                    "入口子进程 {case} 超时：{}",
                    fs::read_to_string(&stderr).unwrap()
                );
            }
            thread::sleep(Duration::from_millis(10));
        };
        assert!(
            status.success(),
            "入口子进程 {case} 失败：{}\n{}",
            fs::read_to_string(stdout).unwrap(),
            fs::read_to_string(stderr).unwrap()
        );
    }

    // 子进程夹具只装配日志，不加载内容，不创建宿主和RenderDevice。
    #[test]
    #[ignore = "由入口测试以独立子进程调用"]
    fn isolated_entry() {
        let case = std::env::var(CASE_ENV).unwrap();
        let options = Options::parse([]).unwrap().unwrap();
        match case.as_str() {
            "manual" => {
                let (app, session) = initialize(&options).unwrap();
                assert!(app.is_plugin_added::<LogPlugin>());
                assert!(matches!(
                    initialize(&options),
                    Err(ProfilingError::AlreadyInitialized)
                ));
                drop(app);
                session.finish(true);
            }
            "occupied" => {
                tracing::subscriber::set_global_default(tracing_subscriber::registry()).unwrap();
                assert!(matches!(
                    initialize(&options),
                    Err(ProfilingError::SubscriberUnavailable)
                ));
            }
            "filtered" => assert!(matches!(
                initialize(&options),
                Err(ProfilingError::FilteredOut)
            )),
            "timeout" => assert!(matches!(
                initialize(&options),
                Err(ProfilingError::ConnectTimeout(_))
            )),
            _ => panic!("未知入口测试场景：{case}"),
        }
    }
}
