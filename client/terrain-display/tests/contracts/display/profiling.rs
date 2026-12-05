use std::{
    fmt::Write,
    sync::{Arc, Mutex},
    thread,
    time::{Duration, Instant},
};

use terrain_display::{
    DisplayBudget, DisplayGroupId, DisplayIssue, DisplayLimits, NaturalDisplay, NaturalView,
};
use tracing::{
    Event, Subscriber,
    field::{Field, Visit},
    span::{Attributes, Id},
};
use tracing_subscriber::{
    Layer,
    layer::{Context, SubscriberExt},
};
use voxel::Lookup;

use super::fixtures::{await_mesh, budget, count, key, limits, pool, record, run, view};

#[derive(Clone, Default)]
struct Capture(Arc<Mutex<String>>);

struct Fields(String);

impl Visit for Fields {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        write!(self.0, " {}={value:?}", field.name()).unwrap();
    }
}

impl<S: Subscriber> Layer<S> for Capture {
    fn on_new_span(&self, attrs: &Attributes<'_>, _: &Id, _: Context<'_, S>) {
        let mut fields = Fields(attrs.metadata().name().to_owned());
        attrs.record(&mut fields);
        writeln!(self.0.lock().unwrap(), "{}", fields.0).unwrap();
    }

    fn on_event(&self, event: &Event<'_>, _: Context<'_, S>) {
        let mut fields = Fields(String::new());
        event.record(&mut fields);
        writeln!(self.0.lock().unwrap(), "{}", fields.0).unwrap();
    }
}

impl Capture {
    fn subscriber(&self) -> impl Subscriber + Send + Sync + 'static {
        tracing_subscriber::registry().with(self.clone())
    }

    fn text(&self) -> String {
        self.0.lock().unwrap().clone()
    }
}

// scoped dispatcher 穿过真实 worker，业务采用保留同一 key/ticket/mode 与空结果。
#[test]
fn worker_and_adoption_keep_identity_and_empty_result() {
    // tracing-core 0.1.36 需合并活跃 dispatcher，避免其他无订阅测试线程首次注册时缓存 never。
    let _unscoped_interest = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let capture = Capture::default();
    let input = view(run(), None, 0, 1, true, 0);
    tracing::subscriber::with_default(capture.subscriber(), || {
        let mut display = NaturalDisplay::new(run(), pool(), limits());
        display
            .set_targets(DisplayGroupId(0), key(0), &[key(0)], input)
            .unwrap();
        await_mesh(&mut display, key(0));
        assert_eq!(record(&display, key(0)).ticket().value(), 1);
        assert!(
            record(&display, key(0))
                .payload()
                .unwrap()
                .mesh()
                .surface()
                .unwrap()
                .geometry()
                .indices()
                .is_empty()
        );
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    });
    let text = capture.text();
    for message in ["render.mesh.built", "render.display.installed"] {
        let line = text
            .lines()
            .find(|line| line.contains(message))
            .unwrap_or_else(|| panic!("缺少 {message}: {text}"));
        assert!(line.contains(&format!("key={:?}", key(0))), "{line}");
        assert!(
            line.split_whitespace().any(|field| field == "ticket=1")
                && line.contains("mode=Surface(SurfaceNets)")
                && line.contains("empty=true"),
            "{line}"
        );
    }
    for stage in [
        "render.mesh.gather",
        "render.mesh.finish",
        "render.display.validate",
        "render.display.adopt",
    ] {
        assert!(text.contains(stage), "缺少 {stage}: {text}");
    }
    assert!(
        text.contains("queue_wait_ms") && text.contains("report_wait_ms"),
        "缺少实际等待字段: {text}"
    );
}

// 模式改变后的物理回报保留 stale 结果，超限回报进入构建阻塞且不伪装采用。
#[test]
fn stale_and_oversize_reports_keep_business_outcomes() {
    // tracing-core 0.1.36 需合并活跃 dispatcher，避免其他无订阅测试线程首次注册时缓存 never。
    let _unscoped_interest = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let capture = Capture::default();
    let input = view(run(), Some(8), 1, 1, true, 0);
    tracing::subscriber::with_default(capture.subscriber(), || {
        let mut display = NaturalDisplay::new(run(), pool(), limits());
        display
            .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&input))
            .unwrap();
        assert_eq!(
            display
                .advance(DisplayBudget {
                    requests: 1,
                    results: 0
                })
                .unwrap()
                .submitted,
            1
        );
        display.set_mode(NaturalView::RawCubes).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut stale = 0;
        while display.stats().in_flight != 0 {
            stale += display
                .advance(DisplayBudget {
                    requests: 0,
                    results: 1,
                })
                .unwrap()
                .stale;
            assert!(Instant::now() < deadline);
            thread::yield_now();
        }
        assert_eq!(stale, 1);
        assert!(matches!(display.displayed(key(0)), Lookup::NotResident));
        assert!(display.shutdown().wait().unwrap().fault.is_none());
        let mut display = NaturalDisplay::new(
            run(),
            pool(),
            DisplayLimits {
                max_build_bytes: count(1),
                ..limits()
            },
        );
        display
            .set_targets(DisplayGroupId(0), key(0), &[key(0)], input)
            .unwrap();
        while display.stats().blocked == 0 {
            display.advance(budget()).unwrap();
            assert!(Instant::now() < deadline);
            thread::yield_now();
        }
        assert!(matches!(
            display.issue(key(0)),
            Some(DisplayIssue::BuildBytes { limit: 1, .. })
        ));
        assert!(matches!(display.displayed(key(0)), Lookup::NotResident));
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    });
    let text = capture.text();
    for result in ["stale_mode", "render.mesh.oversize", "blocked_build"] {
        assert!(text.contains(result), "缺少 {result}: {text}");
    }
    assert!(
        !text.contains("render.display.installed"),
        "过期或超限回报被误报采用: {text}"
    );
}
