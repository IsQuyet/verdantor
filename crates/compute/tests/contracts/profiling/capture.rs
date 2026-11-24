use std::{
    collections::{BTreeMap, HashMap},
    fmt,
    sync::{Arc, Mutex, mpsc},
    thread::{self, ThreadId},
    time::Instant,
};

use compute::ComputeTask;
use tracing::{Dispatch, Event, Id, Subscriber, field::Visit, span};
use tracing_subscriber::{Layer, Registry, layer::Context, prelude::*, registry::LookupSpan};

use super::super::support::COMPLETION_TIMEOUT as TIMEOUT;

const TARGET: &str = "verdantor::profiling";

#[derive(Default)]
pub(super) struct Fields(pub(super) BTreeMap<String, String>);

impl Visit for Fields {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn fmt::Debug) {
        self.0.insert(field.name().to_owned(), format!("{value:?}"));
    }

    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        self.0.insert(field.name().to_owned(), value.to_owned());
    }
}

pub(super) struct RecordedSpan {
    pub(super) name: &'static str,
    target: &'static str,
    pub(super) parent: Option<u64>,
    pub(super) fields: Fields,
}

pub(super) struct RecordedEvent {
    pub(super) name: &'static str,
    pub(super) parent: Option<u64>,
    pub(super) fields: Fields,
}

#[derive(Default)]
pub(super) struct Records {
    pub(super) spans: BTreeMap<u64, RecordedSpan>,
    pub(super) events: Vec<RecordedEvent>,
    pub(super) entries: Vec<(u64, ThreadId, bool)>,
}

impl Records {
    pub(super) fn named(&self, name: &str) -> Vec<&RecordedSpan> {
        self.spans
            .values()
            .filter(|span| span.name == name)
            .collect()
    }

    pub(super) fn one(&self, name: &str) -> &RecordedSpan {
        let spans = self.named(name);
        assert_eq!(spans.len(), 1, "{name} 的记录数");
        spans[0]
    }

    pub(super) fn assert_thread_local_zones(&self) {
        let mut stacks: HashMap<ThreadId, Vec<u64>> = HashMap::new();
        for &(id, thread, entered) in &self.entries {
            let stack = stacks.entry(thread).or_default();
            if entered {
                stack.push(id);
            } else {
                assert_eq!(stack.pop(), Some(id), "区间必须在原线程按嵌套顺序退出");
            }
        }
        assert!(stacks.values().all(Vec::is_empty));
        for &(id, _, _) in &self.entries {
            assert!(!matches!(
                self.spans[&id].name,
                "compute.task" | "compute.shutdown"
            ));
        }
        assert!(
            self.spans
                .values()
                .all(|span| { !span.name.starts_with("compute.") || span.target == TARGET })
        );
        for event in &self.events {
            assert_eq!(event.fields.0["message"], event.name);
            if let Some(id) = event.fields.0.get("task_span_id") {
                assert_eq!(self.spans[&id.parse::<u64>().unwrap()].name, "compute.task");
            }
            let field = match event.name {
                "compute.callback_result" => Some("callback_outcome"),
                "compute.submit_result" | "compute.worker_result" | "compute.shutdown_result" => {
                    Some("outcome")
                }
                _ => None,
            };
            if let Some(field) = field {
                assert_eq!(
                    event.fields.0[field],
                    self.spans[&event.parent.unwrap()].fields.0[field]
                );
            }
        }
    }
}

#[derive(Clone, Default)]
pub(super) struct Capture(pub(super) Arc<Mutex<Records>>);

impl Capture {
    pub(super) fn dispatch(&self) -> Dispatch {
        Dispatch::new(Registry::default().with(self.clone()))
    }

    #[track_caller]
    pub(super) fn wait_for_enqueues(&self, count: usize) {
        let started = Instant::now();
        loop {
            let actual = self
                .0
                .lock()
                .unwrap()
                .events
                .iter()
                .filter(|event| event.name == "compute.report_enqueue")
                .count();
            if actual >= count {
                return;
            }
            assert!(
                started.elapsed() < TIMEOUT,
                "回报入队事件护栏超限：site={} elapsed={:?} expected={count} actual={actual} events={:?}",
                std::panic::Location::caller(),
                started.elapsed(),
                self.0
                    .lock()
                    .unwrap()
                    .events
                    .iter()
                    .map(|event| event.name)
                    .collect::<Vec<_>>(),
            );
            thread::yield_now();
        }
    }
}

impl<S: Subscriber + for<'a> LookupSpan<'a>> Layer<S> for Capture {
    fn on_new_span(&self, attrs: &span::Attributes<'_>, id: &Id, context: Context<'_, S>) {
        let parent = context
            .span(id)
            .unwrap()
            .parent()
            .map(|span| span.id().into_u64());
        let mut fields = Fields::default();
        attrs.record(&mut fields);
        self.0.lock().unwrap().spans.insert(
            id.into_u64(),
            RecordedSpan {
                name: attrs.metadata().name(),
                target: attrs.metadata().target(),
                parent,
                fields,
            },
        );
    }

    fn on_record(&self, id: &Id, values: &span::Record<'_>, _context: Context<'_, S>) {
        values.record(
            &mut self
                .0
                .lock()
                .unwrap()
                .spans
                .get_mut(&id.into_u64())
                .unwrap()
                .fields,
        );
    }

    fn on_event(&self, event: &Event<'_>, context: Context<'_, S>) {
        assert_eq!(event.metadata().target(), TARGET);
        let mut fields = Fields::default();
        event.record(&mut fields);
        let parent = context.event_span(event).map(|span| span.id().into_u64());
        self.0.lock().unwrap().events.push(RecordedEvent {
            name: event.metadata().name(),
            parent,
            fields,
        });
    }

    fn on_enter(&self, id: &Id, _context: Context<'_, S>) {
        self.0
            .lock()
            .unwrap()
            .entries
            .push((id.into_u64(), thread::current().id(), true));
    }

    fn on_exit(&self, id: &Id, _context: Context<'_, S>) {
        self.0
            .lock()
            .unwrap()
            .entries
            .push((id.into_u64(), thread::current().id(), false));
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Job {
    Normal,
    BusinessFailure,
    ExecutePanic,
    CancelPanic,
}

impl ComputeTask for Job {
    type Scratch = ();
    type Output = Result<(), &'static str>;

    fn execute(self, (): &mut ()) -> Self::Output {
        tracing::event!(
            name: "compute.test_callback",
            target: "verdantor::profiling",
            tracing::Level::INFO,
            "compute.test_callback"
        );
        assert!(self != Self::ExecutePanic, "执行故障");
        if self == Self::BusinessFailure {
            Err("业务失败")
        } else {
            Ok(())
        }
    }

    fn cancel(self) -> Self::Output {
        assert!(self != Self::CancelPanic, "取消故障");
        Err("已取消")
    }
}

pub(super) fn block_worker(pool: &rayon::ThreadPool) -> mpsc::Sender<()> {
    let (ready, started) = mpsc::channel();
    let (release, wait) = mpsc::channel();
    pool.spawn(move || {
        ready.send(()).unwrap();
        wait.recv_timeout(TIMEOUT).unwrap();
    });
    started.recv_timeout(TIMEOUT).unwrap();
    release
}
