#[cfg(feature = "profiling")]
use super::{
    contract::{CAPTURE_BEGIN, CAPTURE_END, TARGET},
    settings::Settings,
};
#[cfg(feature = "profiling")]
use crate::config::Options;

/// 由入口持有至宿主和计算域退出；全局 subscriber 的生命周期仍属于进程。
pub(crate) struct CaptureSession {
    #[cfg(feature = "profiling")]
    id: uuid::Uuid,
    #[cfg(feature = "profiling")]
    started: std::time::Instant,
    #[cfg(feature = "profiling")]
    finished: bool,
}

impl CaptureSession {
    #[cfg(not(feature = "profiling"))]
    pub(super) const fn disabled() -> Self {
        Self {}
    }

    #[cfg(feature = "profiling")]
    pub(super) fn begin(settings: &Settings, options: &Options) -> Self {
        tracing::info!(target: TARGET, message = CAPTURE_BEGIN,
            capture_id = %settings.capture_id, pid = std::process::id(),
            view_meters = options.view_distance.meters(), mesher = ?options.mesher,
            memory = cfg!(feature = "profiling-memory"), detailed = cfg!(feature = "profiling-detailed"));
        Self {
            id: settings.capture_id,
            started: std::time::Instant::now(),
            finished: false,
        }
    }

    pub(crate) fn finish(self, succeeded: bool) {
        #[cfg(feature = "profiling")]
        self.finish_enabled(succeeded);
        #[cfg(not(feature = "profiling"))]
        let _ = (self, succeeded);
    }

    /// 为共用本采集会话的应用实例安装进程身份心跳。
    #[cfg(feature = "profiling")]
    pub(crate) fn install_identity(&self, app: &mut bevy::prelude::App) {
        app.insert_resource(IdentityHeartbeat {
            id: self.id,
            previous: None,
        });
        app.add_systems(bevy::prelude::Last, publish_identity);
    }

    #[cfg(feature = "profiling")]
    fn finish_enabled(mut self, succeeded: bool) {
        let outcome = if succeeded { "succeeded" } else { "failed" };
        tracing::info!(target: TARGET, message = CAPTURE_END, capture_id = %self.id,
            outcome, elapsed_ms = self.started.elapsed().as_secs_f64() * 1000.0);
        self.finished = true;
    }
}

#[cfg(feature = "profiling")]
#[derive(bevy::prelude::Resource)]
struct IdentityHeartbeat {
    id: uuid::Uuid,
    previous: Option<std::time::Instant>,
}

#[cfg(feature = "profiling")]
impl IdentityHeartbeat {
    fn publish_at(&mut self, now: std::time::Instant) {
        if self.previous.is_some_and(|previous| {
            now.duration_since(previous)
                < std::time::Duration::from_millis(super::contract::IDENTITY_INTERVAL_MS)
        }) {
            return;
        }
        self.previous = Some(now);
        tracing::info!(target: TARGET, message = super::contract::CAPTURE_IDENTITY,
            capture_id = %self.id, pid = std::process::id());
    }
}

#[cfg(feature = "profiling")]
fn publish_identity(mut heartbeat: bevy::prelude::ResMut<'_, IdentityHeartbeat>) {
    heartbeat.publish_at(std::time::Instant::now());
}

#[cfg(feature = "profiling")]
impl Drop for CaptureSession {
    fn drop(&mut self) {
        if !self.finished {
            tracing::info!(target: TARGET, message = CAPTURE_END, capture_id = %self.id,
                outcome = "aborted", elapsed_ms = self.started.elapsed().as_secs_f64() * 1000.0);
        }
    }
}

#[cfg(all(test, feature = "profiling"))]
mod tests {
    use std::{
        collections::BTreeMap,
        sync::{Arc, Mutex},
        time::{Duration, Instant},
    };

    use super::*;
    use tracing::{
        Event, Subscriber,
        field::{Field, Visit},
    };
    use tracing_subscriber::{Layer, layer::Context, prelude::*};

    type Fields = BTreeMap<String, String>;

    #[derive(Clone)]
    struct Events {
        records: Arc<Mutex<Vec<Fields>>>,
        _registration_guard: tracing::Dispatch,
    }

    impl Default for Events {
        fn default() -> Self {
            Self {
                records: Arc::default(),
                // scoped 订阅器与无订阅线程并存时，让 callsite 合并活跃 dispatcher 的兴趣。
                // 单 dispatcher 快路径依赖注册线程的当前订阅器，不适用于这种测试装配。
                _registration_guard: tracing::Dispatch::new(
                    tracing::subscriber::NoSubscriber::default(),
                ),
            }
        }
    }

    struct Values(Fields);

    impl Visit for Values {
        fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
            self.0.insert(field.name().to_owned(), format!("{value:?}"));
        }

        fn record_str(&mut self, field: &Field, value: &str) {
            self.0.insert(field.name().to_owned(), value.to_owned());
        }
    }

    impl<S: Subscriber> Layer<S> for Events {
        fn on_event(&self, event: &Event<'_>, _context: Context<'_, S>) {
            let mut fields = Values(Fields::new());
            event.record(&mut fields);
            self.records.lock().unwrap().push(fields.0);
        }
    }

    fn settings() -> Settings {
        Settings {
            capture_id: uuid::Uuid::from_u128(17),
            connect_wait: None,
        }
    }

    fn registration_probe() {
        tracing::info!(target: TARGET, message = "profiling.fixture.registration");
    }

    // 无订阅线程先注册同一callsite后，scoped采集仍能观测其事件。
    #[test]
    fn scoped_capture_observes_callsites_registered_without_a_subscriber() {
        let events = Events::default();
        let dispatch = tracing::Dispatch::new(tracing_subscriber::registry().with(events.clone()));
        std::thread::spawn(registration_probe).join().unwrap();
        tracing::dispatcher::with_default(&dispatch, registration_probe);
        let records = events.records.lock().unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0]["message"], "profiling.fixture.registration");
    }

    // 正常和失败结束都使用原会话身份，并且显式结束后析构不重复发出末尾。
    #[test]
    fn explicit_finish_emits_one_end_with_the_original_identity() {
        for (succeeded, expected) in [(true, "succeeded"), (false, "failed")] {
            let events = Events::default();
            tracing::subscriber::with_default(
                tracing_subscriber::registry().with(events.clone()),
                || {
                    let options = Options::parse([]).unwrap().unwrap();
                    CaptureSession::begin(&settings(), &options).finish(succeeded);
                },
            );
            let records = events.records.lock().unwrap();
            assert_eq!(records.len(), 2);
            assert_eq!(records[0]["message"], CAPTURE_BEGIN);
            assert_eq!(records[1]["message"], CAPTURE_END);
            assert_eq!(records[1]["outcome"], expected);
            assert_eq!(records[0]["capture_id"], settings().capture_id.to_string());
            assert_eq!(records[0]["capture_id"], records[1]["capture_id"]);
        }
    }

    // 未显式结束的早退保留aborted结果，供工具判断采集生命周期是否完整。
    #[test]
    fn unfinished_capture_reports_aborted_on_drop() {
        let events = Events::default();
        tracing::subscriber::with_default(
            tracing_subscriber::registry().with(events.clone()),
            || {
                let options = Options::parse([]).unwrap().unwrap();
                drop(CaptureSession::begin(&settings(), &options));
            },
        );
        let records = events.records.lock().unwrap();
        assert_eq!(records.len(), 2);
        assert_eq!(records[1]["outcome"], "aborted");
    }

    // 首次心跳立即发布；重复调用和期限前调用保持原起点，恰到期限发布，长暂停后不追赶补发。
    #[test]
    fn identity_heartbeat_is_periodic_and_independent_of_business_resources() {
        let events = Events::default();
        tracing::subscriber::with_default(
            tracing_subscriber::registry().with(events.clone()),
            || {
                let options = Options::parse([]).unwrap().unwrap();
                let capture = CaptureSession::begin(&settings(), &options);
                let mut app = bevy::prelude::App::new();
                capture.install_identity(&mut app);
                let now = Instant::now();
                let interval = Duration::from_millis(super::super::contract::IDENTITY_INTERVAL_MS);
                let before = interval.checked_sub(Duration::from_nanos(1)).unwrap();
                let mut heartbeat = app.world_mut().resource_mut::<IdentityHeartbeat>();
                heartbeat.publish_at(now);
                heartbeat.publish_at(now);
                heartbeat.publish_at(now + before);
                assert_eq!(heartbeat.previous, Some(now));
                heartbeat.publish_at(now + interval);
                assert_eq!(heartbeat.previous, Some(now + interval));
                let after_pause = now + interval * 30;
                heartbeat.publish_at(after_pause);
                heartbeat.publish_at(after_pause + before);
                assert_eq!(heartbeat.previous, Some(after_pause));
                heartbeat.publish_at(after_pause + interval);
                capture.finish(true);
            },
        );
        let records = events.records.lock().unwrap();
        let identities: Vec<_> = records
            .iter()
            .filter(|record| {
                record
                    .get("message")
                    .is_some_and(|message| message == super::super::contract::CAPTURE_IDENTITY)
            })
            .collect();
        assert_eq!(identities.len(), 4);
        for identity in identities {
            assert_eq!(identity["capture_id"], settings().capture_id.to_string());
            assert_eq!(identity["pid"], std::process::id().to_string());
        }
    }

    // 正式系统从真实时钟取得时刻，首次更新无需业务资源即可发布会话身份。
    #[test]
    fn identity_system_publishes_first_heartbeat_without_business_resources() {
        let events = Events::default();
        tracing::subscriber::with_default(
            tracing_subscriber::registry().with(events.clone()),
            || {
                let options = Options::parse([]).unwrap().unwrap();
                let capture = CaptureSession::begin(&settings(), &options);
                let mut app = bevy::prelude::App::new();
                capture.install_identity(&mut app);
                app.world_mut().run_system_cached(publish_identity).unwrap();
                assert!(
                    app.world()
                        .resource::<IdentityHeartbeat>()
                        .previous
                        .is_some()
                );
                capture.finish(true);
            },
        );
        let records = events.records.lock().unwrap();
        assert_eq!(
            records
                .iter()
                .filter(|record| record
                    .get("message")
                    .is_some_and(|message| { message == super::super::contract::CAPTURE_IDENTITY }))
                .count(),
            1,
        );
    }
}
