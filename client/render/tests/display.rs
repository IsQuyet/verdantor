//! 使用公开确认副本构造真实输入，核对显示票号、渐进采用、容量与取消。

mod support;

use std::{
    num::{NonZeroU64, NonZeroUsize},
    sync::{Arc, mpsc},
    thread,
    time::{Duration, Instant},
};

use content::{CompiledContent, ContentChunk, PackSource, compile};
use mesh::NaturalMethod;
use net::{
    BatchChange, BatchId, BatchManifest, ChunkResult, ServerControl, SessionId, SubscriptionId,
};
use rayon::{ThreadPool, ThreadPoolBuilder};
use render::{
    DisplayBudget, DisplayError, DisplayGroupId, DisplayIssue, DisplayLimits, NaturalDisplay,
    NaturalView,
};
use replica::{ConfirmedView, Replica, ReplicaLimits, ViewChangeScope};
use space::{ChunkKey, SpaceId};
use voxel::{
    BrickIndex, BrickPosition, ChunkData, ChunkIndex, Lookup, NaturalId, NaturalSample, VoxelSample,
};
use world_state::{
    ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, ContextStatus, GenerationId, RunEpoch,
    WorldId, WorldRun,
};

use support::{approval, column_changes};

const MODES: [NaturalView; 3] = [
    NaturalView::Surface(NaturalMethod::SurfaceNets),
    NaturalView::Surface(NaturalMethod::MarchingCubes),
    NaturalView::RawCubes,
];

// 同一确认输入可切换三种显示且相同模式不触发重建。
#[test]
fn confirmed_input_supports_all_modes_and_repeated_mode_keeps_the_mesh() {
    let input = view(run(), Some(8), 1, 1, true, 0);
    let mut display = NaturalDisplay::new(run(), pool(), limits());
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&input))
        .unwrap();
    assert_eq!(display.mode(), NaturalView::default());
    await_mesh(&mut display, key(0));
    let first = record(&display, key(0)).clone();
    let mut previous_ticket = first.ticket();
    for mode in [MODES[0], MODES[1], MODES[2], MODES[0]] {
        let changed = display.mode() != mode;
        display.set_mode(mode).unwrap();
        if changed {
            assert!(matches!(display.displayed(key(0)), Lookup::NotResident));
            assert_eq!((display.stats().meshes, display.stats().mesh_bytes), (0, 0));
            await_mesh(&mut display, key(0));
            assert!(record(&display, key(0)).ticket().value() > previous_ticket.value());
        }
        let current = record(&display, key(0)).clone();
        assert_eq!(current.mesh().mode(), mode);
        assert_eq!(current.mesh().key(), key(0));
        assert!(current.mesh().sources().matches(|key| input.snapshot(key)));
        match mode {
            NaturalView::Surface(method) => {
                assert_eq!(current.mesh().surface().unwrap().method(), method);
                assert!(current.mesh().raw_cubes().is_none());
            }
            NaturalView::RawCubes => {
                assert!(current.mesh().surface().is_none());
                let raw = current.mesh().raw_cubes().unwrap();
                assert!(!raw.geometry().indices().is_empty());
                // y<8 的根块占据仅触及 -Y，不读取 +Y，其余四个面和根块都有实读。
                let unread = key(0).checked_offset([0, 1, 0]).unwrap();
                assert!(raw.sources().matches(|source| if source == unread {
                    Lookup::NotResident
                } else {
                    input.snapshot(source)
                }));
                for required in face_keys().into_iter().filter(|&source| source != unread) {
                    assert!(!raw.sources().matches(|source| if source == required {
                        Lookup::NotResident
                    } else {
                        input.snapshot(source)
                    }));
                }
            }
        }
        display.set_mode(mode).unwrap();
        assert_eq!(display.advance(budget()).unwrap().submitted, 0);
        let unchanged = record(&display, key(0));
        assert_eq!(unchanged.ticket(), current.ticket());
        assert!(Arc::ptr_eq(unchanged.mesh(), current.mesh()));
        previous_ticket = current.ticket();
    }
    assert_eq!(first.mesh().mode(), MODES[0]);
    assert!(first.mesh().sources().matches(|key| input.snapshot(key)));
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}

// 任意两种模式切换都保留在途预算并拒收迟到结果。
#[test]
fn mode_changes_keep_in_flight_charges_and_reject_late_results() {
    let input = view(run(), Some(8), 1, 1, true, 0);
    for [old_mode, new_mode] in [
        [MODES[0], MODES[1]],
        [MODES[0], MODES[2]],
        [MODES[1], MODES[0]],
        [MODES[1], MODES[2]],
        [MODES[2], MODES[0]],
        [MODES[2], MODES[1]],
    ] {
        let shared = pool();
        let (entered_tx, entered_rx) = mpsc::sync_channel(1);
        let (release_tx, release_rx) = mpsc::sync_channel(1);
        shared.spawn(move || {
            let _ = entered_tx.send(());
            let _ = release_rx.recv_timeout(Duration::from_secs(10));
        });
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let mut display = NaturalDisplay::new(run(), shared, limits());
        display.set_mode(old_mode).unwrap();
        display
            .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&input))
            .unwrap();
        let first = display
            .advance(DisplayBudget {
                results: 0,
                requests: 1,
            })
            .unwrap();
        assert_eq!(first.submitted, 1);
        let bytes = display.stats().input_bytes;
        assert!(bytes > 0);
        display.set_mode(new_mode).unwrap();
        assert_eq!(display.stats().in_flight, 1);
        assert_eq!(display.stats().input_bytes, bytes);
        assert_eq!(
            display
                .advance(DisplayBudget {
                    results: 0,
                    requests: 8,
                })
                .unwrap()
                .submitted,
            0
        );
        release_tx.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut stale = 0;
        while display.stats().in_flight != 0 {
            let progress = display
                .advance(DisplayBudget {
                    results: 8,
                    requests: 0,
                })
                .unwrap();
            assert_eq!(progress.installed, 0);
            stale += progress.stale;
            assert!(Instant::now() < deadline, "{old_mode:?} 到 {new_mode:?}");
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(stale, 1);
        assert_eq!(display.stats().input_bytes, 0);
        assert!(matches!(display.displayed(key(0)), Lookup::NotResident));
        await_mesh(&mut display, key(0));
        let current = record(&display, key(0));
        assert_eq!(current.mesh().mode(), new_mode);
        assert!(current.ticket().value() > 1);
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}

// 切回原模式仍拒绝已经失效的旧票号，并以新票号安装当前结果。
#[test]
fn returning_to_the_original_mode_rejects_invalidated_tickets() {
    let input = view(run(), Some(8), 1, 1, true, 0);
    for [original, intermediate] in [
        [MODES[0], MODES[2]],
        [MODES[1], MODES[0]],
        [MODES[2], MODES[1]],
    ] {
        let shared = pool();
        let (entered_tx, entered_rx) = mpsc::sync_channel(1);
        let (release_tx, release_rx) = mpsc::sync_channel(1);
        shared.spawn(move || {
            let _ = entered_tx.send(());
            let _ = release_rx.recv_timeout(Duration::from_secs(10));
        });
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let mut display = NaturalDisplay::new(run(), shared, limits());
        display.set_mode(original).unwrap();
        display
            .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&input))
            .unwrap();
        assert_eq!(
            display
                .advance(DisplayBudget {
                    results: 0,
                    requests: 1,
                })
                .unwrap()
                .submitted,
            1
        );
        display.set_mode(intermediate).unwrap();
        display.set_mode(original).unwrap();
        release_tx.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut stale = 0;
        while display.stats().in_flight != 0 {
            let progress = display
                .advance(DisplayBudget {
                    results: 8,
                    requests: 0,
                })
                .unwrap();
            assert_eq!(progress.installed, 0);
            stale += progress.stale;
            assert!(Instant::now() < deadline);
            thread::yield_now();
        }
        assert_eq!(stale, 1);
        assert!(matches!(display.displayed(key(0)), Lookup::NotResident));
        await_mesh(&mut display, key(0));
        assert_eq!(record(&display, key(0)).mesh().mode(), original);
        assert!(record(&display, key(0)).ticket().value() > 1);
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}

fn count(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).unwrap()
}
fn run() -> WorldRun {
    WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    }
}
fn key(x: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap()
}
fn pool() -> Arc<ThreadPool> {
    Arc::new(ThreadPoolBuilder::new().num_threads(1).build().unwrap())
}
fn limits() -> DisplayLimits {
    DisplayLimits {
        max_targets: count(8),
        max_in_flight: count(1),
        max_input_bytes: count(1_000_000),
        max_meshes: count(8),
        max_mesh_bytes: count(2_000_000),
        max_build_bytes: count(2_000_000),
    }
}
fn view(
    run: WorldRun,
    height: Option<u8>,
    seq: u64,
    generation: u8,
    full: bool,
    block_version: u64,
) -> Arc<ConfirmedView> {
    let mut keys = Vec::new();
    if full {
        for z in -1..=2 {
            for y in -1..=2 {
                for x in -1..=2 {
                    keys.push(ChunkKey::new(SpaceId(1), [x, y, z]).unwrap());
                }
            }
        }
    } else {
        keys.push(key(0));
    }
    view_with_keys(run, height, seq, generation, keys, block_version)
}
fn face_keys() -> Vec<ChunkKey> {
    [
        [0, 0, 0],
        [-1, 0, 0],
        [1, 0, 0],
        [0, -1, 0],
        [0, 1, 0],
        [0, 0, -1],
        [0, 0, 1],
    ]
    .map(|offset| key(0).checked_offset(offset).unwrap())
    .to_vec()
}
fn view_with_keys(
    run: WorldRun,
    height: Option<u8>,
    seq: u64,
    generation: u8,
    keys: Vec<ChunkKey>,
    block_version: u64,
) -> Arc<ConfirmedView> {
    let pack = PackSource::parse(
        r#"{"format_version":4,"id":"test","dependencies":[]}"#,
        r#"[{"operation":"define","id":"test:rock","definition":{"kind":"natural"}}]"#,
    )
    .unwrap();
    let content = Arc::new(compile(&[pack]).unwrap());
    let subscription =
        SubscriptionId::new(SessionId::new(uuid::Uuid::from_u128(2)), NonZeroU64::MIN);
    let batch = BatchId::new(subscription, NonZeroU64::MIN);
    let mut replica = Replica::new(
        run,
        Arc::clone(&content),
        subscription,
        ReplicaLimits {
            pending_batches: count(4),
            chunks_per_batch: count(64),
            staged_chunks: count(64),
            staged_bytes: count(2_000_000),
            rebuild_bytes: count(2_000_000),
            confirmed_chunks: count(64),
            confirmed_bytes: count(2_000_000),
            max_wait: Duration::from_secs(20),
        },
    );
    let now = Instant::now();
    let at = CommitPoint::new(run, CommitSeq::new(seq));
    replica
        .receive_control(
            ServerControl::Manifest(
                BatchManifest::new(
                    batch,
                    BatchChange::Snapshot { at },
                    approval(subscription, key(0)),
                    keys.clone(),
                )
                .unwrap(),
            ),
            now,
        )
        .unwrap();
    for key in keys {
        let data = if key == crate::key(0) && height.is_some() {
            ChunkData::from_fn(|index| {
                let raw = 128
                    + 32 * (2 * i32::from(index.coords()[1]) + 1 - 2 * i32::from(height.unwrap()));
                VoxelSample {
                    natural: NaturalSample::from_density(
                        u8::try_from(raw.clamp(0, 255)).unwrap(),
                        std::num::NonZeroU16::MIN,
                    ),
                    ..VoxelSample::AIR
                }
            })
        } else {
            ChunkData::uniform(VoxelSample::AIR)
        };
        let versions = if key == crate::key(0) {
            [
                ColumnVersion::from_commit(CommitSeq::new(seq)),
                ColumnVersion::from_commit(CommitSeq::new(block_version)),
                ColumnVersion::BASELINE,
            ]
        } else {
            [ColumnVersion::BASELINE; 3]
        };
        let snapshot = ChunkSnapshot::new(
            key,
            GenerationId::from_hash(blake3::hash(&[generation])),
            ContentChunk::new(Arc::clone(&content), data).unwrap(),
            versions,
            if key == crate::key(0) {
                at
            } else {
                CommitPoint::baseline(run)
            },
            column_changes(versions),
        )
        .unwrap();
        replica
            .receive_chunk(
                ChunkResult {
                    batch,
                    update: world_state::ChunkUpdate::full(snapshot),
                },
                now,
            )
            .unwrap();
    }
    let ready = replica.prepare(now).unwrap().unwrap();
    replica.adopt(ready, now).unwrap();
    Arc::clone(replica.confirmed())
}
fn data_view(
    root: ChunkKey,
    data: &ChunkData,
    content: &Arc<CompiledContent>,
    seq: u64,
) -> Arc<ConfirmedView> {
    let subscription =
        SubscriptionId::new(SessionId::new(uuid::Uuid::from_u128(3)), NonZeroU64::MIN);
    let batch = BatchId::new(subscription, NonZeroU64::MIN);
    let mut replica = Replica::new(
        run(),
        Arc::clone(content),
        subscription,
        ReplicaLimits {
            pending_batches: count(2),
            chunks_per_batch: count(27),
            staged_chunks: count(27),
            staged_bytes: count(2_000_000),
            rebuild_bytes: count(2_000_000),
            confirmed_chunks: count(27),
            confirmed_bytes: count(2_000_000),
            max_wait: Duration::from_secs(20),
        },
    );
    let mut keys = Vec::new();
    for z in -1..=1 {
        for y in -1..=1 {
            for x in -1..=1 {
                keys.push(root.checked_offset([x, y, z]).unwrap());
            }
        }
    }
    let now = Instant::now();
    let point = CommitPoint::new(run(), CommitSeq::new(seq));
    replica
        .receive_control(
            ServerControl::Manifest(
                BatchManifest::new(
                    batch,
                    BatchChange::Snapshot { at: point },
                    approval(subscription, root),
                    keys.clone(),
                )
                .unwrap(),
            ),
            now,
        )
        .unwrap();
    for key in keys {
        let snapshot = ChunkSnapshot::new(
            key,
            GenerationId::from_hash(blake3::hash(b"budget-view")),
            ContentChunk::new(
                Arc::clone(content),
                if key == root {
                    data.clone()
                } else {
                    ChunkData::uniform(VoxelSample::AIR)
                },
            )
            .unwrap(),
            if key == root {
                [
                    ColumnVersion::from_commit(CommitSeq::new(seq)),
                    ColumnVersion::BASELINE,
                    ColumnVersion::BASELINE,
                ]
            } else {
                [ColumnVersion::BASELINE; 3]
            },
            if key == root {
                point
            } else {
                CommitPoint::baseline(run())
            },
            column_changes(if key == root {
                [
                    ColumnVersion::from_commit(CommitSeq::new(seq)),
                    ColumnVersion::BASELINE,
                    ColumnVersion::BASELINE,
                ]
            } else {
                [ColumnVersion::BASELINE; 3]
            }),
        )
        .unwrap();
        replica
            .receive_chunk(
                ChunkResult {
                    batch,
                    update: world_state::ChunkUpdate::full(snapshot),
                },
                now,
            )
            .unwrap();
    }
    let ready = replica.prepare(now).unwrap().unwrap();
    replica.adopt(ready, now).unwrap();
    Arc::clone(replica.confirmed())
}
fn input_requirement(view: &Arc<ConfirmedView>, mode: NaturalView) -> usize {
    let mut probe = NaturalDisplay::new(
        run(),
        pool(),
        DisplayLimits {
            max_input_bytes: count(1),
            ..limits()
        },
    );
    probe.set_mode(mode).unwrap();
    probe
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(view))
        .unwrap();
    probe.advance(budget()).unwrap();
    let Some(DisplayIssue::InputBytes {
        required: Some(required),
        ..
    }) = probe.issue(key(0))
    else {
        panic!("输入计费诊断");
    };
    required
}
fn mesh_requirement(key: ChunkKey, view: &Arc<ConfirmedView>, mode: NaturalView) -> usize {
    let mut probe = NaturalDisplay::new(run(), pool(), limits());
    probe.set_mode(mode).unwrap();
    probe
        .set_targets(DisplayGroupId(0), key, &[key], Arc::clone(view))
        .unwrap();
    await_mesh(&mut probe, key);
    record(&probe, key).memory_usage().total_bytes()
}

#[cfg(feature = "profiling")]
mod profiling {
    use super::*;
    use std::{fmt::Write, sync::Mutex};
    use tracing::{
        Event, Subscriber,
        field::{Field, Visit},
        span::{Attributes, Id},
    };
    use tracing_subscriber::{
        Layer,
        layer::{Context, SubscriberExt},
    };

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
        let _unscoped_interest =
            tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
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
        let _unscoped_interest =
            tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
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
}

fn budget() -> DisplayBudget {
    DisplayBudget {
        results: 8,
        requests: 8,
    }
}
fn await_mesh(display: &mut NaturalDisplay, key: ChunkKey) {
    await_mesh_with_timeout(display, key, Duration::from_secs(10));
}

fn await_mesh_with_timeout(display: &mut NaturalDisplay, key: ChunkKey, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    loop {
        display.advance(budget()).unwrap();
        if matches!(display.displayed(key), Lookup::Known(_)) {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "显示结果未及时准备：timeout={timeout:?}, stats={:?}, issue={:?}, fault={:?}",
            display.stats(),
            display.issue(key),
            display.fault(),
        );
        thread::sleep(Duration::from_millis(1));
    }
}
fn record(display: &NaturalDisplay, key: ChunkKey) -> &render::DisplayRecord {
    let Lookup::Known(record) = display.displayed(key) else {
        panic!("已安装显示");
    };
    record
}

// 输入整理缩小但自然版本未变时也能解除字节阻塞。
#[test]
fn compacted_input_releases_byte_blocking_without_a_natural_version_change() {
    let pack = PackSource::parse(r#"{"format_version":4,"id":"test","dependencies":[]}"#, r#"[{"operation":"define","id":"test:rock","definition":{"kind":"natural"}},{"operation":"define","id":"test:sand","definition":{"kind":"natural"}}]"#).unwrap();
    let content = Arc::new(compile(&[pack]).unwrap());
    let original = ChunkData::from_fn(|index| VoxelSample {
        natural: NaturalSample::saturated(NaturalId(u16::try_from(index.linear() % 3).unwrap())),
        ..VoxelSample::AIR
    });
    let mut editor = original.edit();
    for position in BrickPosition::all() {
        let edits = BrickIndex::all()
            .filter_map(|local| {
                (original
                    .get(ChunkIndex::from_brick(position, local))
                    .natural
                    .material()
                    == NaturalId(2))
                .then_some((local, NaturalSample::saturated(NaturalId(1))))
            })
            .collect::<Vec<_>>();
        editor.edit_natural_brick(position, &edits);
    }
    let large = editor.finish();
    let compact = large.compacted([u64::MAX; 3]);
    assert!(compact.memory_usage().total_bytes() < large.memory_usage().total_bytes());
    assert!(ChunkIndex::all().all(|index| large.get(index) == compact.get(index)));
    let before = data_view(key(0), &large, &content, 0);
    let after = data_view(key(0), &compact, &content, 0);
    let old_charge = input_requirement(&before, NaturalView::default());
    let new_charge = input_requirement(&after, NaturalView::default());
    assert!(new_charge < old_charge - 1);
    let mut display = NaturalDisplay::new(
        run(),
        pool(),
        DisplayLimits {
            max_input_bytes: count(old_charge - 1),
            max_mesh_bytes: count(16_000_000),
            max_build_bytes: count(16_000_000),
            ..limits()
        },
    );
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&before))
        .unwrap();
    display.advance(budget()).unwrap();
    assert!(matches!(
        display.issue(key(0)),
        Some(DisplayIssue::InputBytes { .. })
    ));
    display
        .apply_view_changes(
            DisplayGroupId(0),
            &after,
            &ViewChangeScope::Keys([key(0)].into()),
        )
        .unwrap();
    assert_eq!(
        display
            .advance(DisplayBudget {
                results: 0,
                requests: 1
            })
            .unwrap()
            .submitted,
        1
    );
    // 完整混材区块重建在并行负载下实测约需10.8秒，使用有界护栏容纳机器调度差异。
    await_mesh_with_timeout(&mut display, key(0), Duration::from_mins(1));
}

// 网格变小但槽位仍满时不唤醒网格数量阻塞项。
#[test]
fn smaller_mesh_keeps_mesh_count_blocking_when_the_slot_is_full() {
    let large = view(run(), Some(24), 0, 1, true, 0);
    let smaller = view(run(), Some(8), 1, 1, true, 0);
    let mut display = NaturalDisplay::new(
        run(),
        pool(),
        DisplayLimits {
            max_meshes: count(1),
            ..limits()
        },
    );
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&large))
        .unwrap();
    display
        .set_targets(DisplayGroupId(1), key(0), &[key(1)], Arc::clone(&large))
        .unwrap();
    await_mesh(&mut display, key(0));
    let deadline = Instant::now() + Duration::from_secs(10);
    while display.stats().blocked == 0 {
        display.advance(budget()).unwrap();
        assert!(Instant::now() < deadline);
        thread::yield_now();
    }
    assert_eq!(display.issue(key(1)), Some(DisplayIssue::MeshCount));
    let old = record(&display, key(0)).ticket();
    let old_bytes = record(&display, key(0)).memory_usage().total_bytes();
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&smaller))
        .unwrap();
    display
        .advance(DisplayBudget {
            results: 0,
            requests: 1,
        })
        .unwrap();
    loop {
        let progress = display.advance(budget()).unwrap();
        if record(&display, key(0)).ticket() != old {
            assert!(record(&display, key(0)).memory_usage().total_bytes() < old_bytes);
            assert_eq!(progress.submitted, 0);
            break;
        }
        assert!(Instant::now() < deadline);
        thread::yield_now();
    }
    assert_eq!(display.issue(key(1)), Some(DisplayIssue::MeshCount));
    for _ in 0..4 {
        assert_eq!(display.advance(budget()).unwrap().submitted, 0);
    }
}

// 释放字节仍不足时不重算已经知道无法安装的网格。
#[test]
fn insufficient_released_bytes_keep_known_uninstallable_meshes_blocked() {
    let large = view(run(), Some(24), 0, 1, true, 0);
    let smaller = view(run(), Some(23), 1, 1, true, 0);
    let root_b = ChunkKey::new(SpaceId(2), [0; 3]).unwrap();
    let Lookup::Known(data) = large.snapshot(key(0)) else {
        panic!("原输入");
    };
    let other = data_view(root_b, data.data().data(), data.data().content(), 0);
    let old_bytes = mesh_requirement(key(0), &large, NaturalView::default());
    let small_bytes = mesh_requirement(key(0), &smaller, NaturalView::default());
    let other_bytes = mesh_requirement(root_b, &other, NaturalView::default());
    assert!(small_bytes < old_bytes);
    let available = small_bytes + other_bytes - 1;
    assert!(available >= old_bytes);
    let mut display = NaturalDisplay::new(
        run(),
        pool(),
        DisplayLimits {
            max_mesh_bytes: count(available),
            max_build_bytes: count(available),
            ..limits()
        },
    );
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&large))
        .unwrap();
    display
        .set_targets(DisplayGroupId(1), key(0), &[root_b], Arc::clone(&other))
        .unwrap();
    await_mesh(&mut display, key(0));
    let deadline = Instant::now() + Duration::from_secs(10);
    while display.stats().blocked == 0 {
        display.advance(budget()).unwrap();
        assert!(Instant::now() < deadline);
        thread::yield_now();
    }
    assert!(matches!(
        display.issue(root_b),
        Some(DisplayIssue::MeshBytes { .. })
    ));
    let old = record(&display, key(0)).ticket();
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&smaller))
        .unwrap();
    display
        .advance(DisplayBudget {
            results: 0,
            requests: 1,
        })
        .unwrap();
    loop {
        let progress = display.advance(budget()).unwrap();
        if record(&display, key(0)).ticket() != old {
            assert_eq!(progress.submitted, 0);
            break;
        }
        assert!(Instant::now() < deadline);
        thread::yield_now();
    }
    assert!(matches!(
        display.issue(root_b),
        Some(DisplayIssue::MeshBytes { .. })
    ));
}

// 缺全部对角仍可从同一确认输入构建原始格盒而曲面继续等待。
#[test]
fn raw_cubes_build_without_diagonal_neighbors_while_surfaces_wait() {
    let keys = face_keys();
    let input = view_with_keys(run(), Some(8), 1, 1, keys.clone(), 0);
    let mut display = NaturalDisplay::new(run(), pool(), limits());
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&input))
        .unwrap();
    for mode in MODES {
        display.set_mode(mode).unwrap();
        match mode {
            NaturalView::Surface(_) => {
                assert_eq!(display.advance(budget()).unwrap().submitted, 0);
                let Some(DisplayIssue::MissingInput { key: missing }) = display.issue(key(0))
                else {
                    panic!("曲面必须等待对角输入");
                };
                assert!(!keys.contains(&missing));
                assert_eq!(display.stats().waiting, 1);
                assert!(matches!(display.displayed(key(0)), Lookup::NotResident));
            }
            NaturalView::RawCubes => {
                await_mesh(&mut display, key(0));
                let current = record(&display, key(0));
                let raw = current.mesh().raw_cubes().unwrap();
                assert!(!raw.geometry().indices().is_empty());
                let unread = key(0).checked_offset([0, 1, 0]).unwrap();
                assert!(raw.sources().matches(|source| if source == unread {
                    Lookup::NotResident
                } else {
                    input.snapshot(source)
                }));
                for &required in keys.iter().filter(|&&source| source != unread) {
                    assert!(!raw.sources().matches(|source| if source == required {
                        Lookup::NotResident
                    } else {
                        input.snapshot(source)
                    }));
                }
                assert!(current.mesh().sources().matches(|key| input.snapshot(key)));
                assert_eq!(display.stats().waiting, 0);
                assert_eq!(display.issue(key(0)), None);
            }
        }
    }
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}

// 原始格盒缺任一合法面邻居都等待而不把缺块当空气。
#[test]
fn raw_cubes_wait_for_each_missing_legal_face_neighbor() {
    let complete = face_keys();
    for &missing in &complete[1..] {
        let keys = complete
            .iter()
            .copied()
            .filter(|&key| key != missing)
            .collect();
        let partial = view_with_keys(run(), Some(8), 1, 1, keys, 0);
        let mut display = NaturalDisplay::new(run(), pool(), limits());
        display.set_mode(NaturalView::RawCubes).unwrap();
        display
            .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&partial))
            .unwrap();
        assert_eq!(display.advance(budget()).unwrap().submitted, 0);
        assert_eq!(
            display.issue(key(0)),
            Some(DisplayIssue::MissingInput { key: missing })
        );
        assert_eq!(display.stats().waiting, 1);
        assert_eq!(
            (display.stats().meshes, display.stats().input_bytes),
            (0, 0)
        );
        assert!(matches!(display.displayed(key(0)), Lookup::NotResident));
        for _ in 0..4 {
            assert_eq!(display.advance(budget()).unwrap().submitted, 0);
        }
        let full = view_with_keys(run(), Some(8), 1, 1, complete.clone(), 0);
        display
            .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&full))
            .unwrap();
        await_mesh(&mut display, key(0));
        assert!(
            !record(&display, key(0))
                .mesh()
                .raw_cubes()
                .unwrap()
                .geometry()
                .indices()
                .is_empty()
        );
        assert_eq!(display.issue(key(0)), None);
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}

// 原始格盒输入只计费实际七块且切换模式解除曲面预算阻塞。
#[test]
fn raw_cube_input_charges_seven_chunks_and_mode_change_releases_surface_blocking() {
    let input = view(run(), Some(8), 1, 1, true, 0);
    let raw_bytes = input_requirement(&input, NaturalView::RawCubes);
    let surface_bytes = input_requirement(&input, NaturalView::default());
    assert!(raw_bytes < surface_bytes);
    let mut display = NaturalDisplay::new(
        run(),
        pool(),
        DisplayLimits {
            max_input_bytes: count(raw_bytes),
            ..limits()
        },
    );
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&input))
        .unwrap();
    display.advance(budget()).unwrap();
    assert_eq!(
        display.issue(key(0)),
        Some(DisplayIssue::InputBytes {
            required: Some(surface_bytes),
            limit: raw_bytes,
        })
    );
    display.set_mode(NaturalView::RawCubes).unwrap();
    assert_eq!(
        display
            .advance(DisplayBudget {
                results: 0,
                requests: 1,
            })
            .unwrap()
            .submitted,
        1
    );
    assert_eq!(display.stats().input_bytes, raw_bytes);
    await_mesh(&mut display, key(0));
    assert_eq!(
        record(&display, key(0)).mesh().mode(),
        NaturalView::RawCubes
    );
    assert_eq!(display.stats().input_bytes, 0);
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}

// 原始格盒结果按真实载荷计费且超限不重算撤销后释放所有者预算。
#[test]
fn raw_cube_results_charge_actual_payload_and_release_owner_budget_on_removal() {
    let input = view(run(), Some(8), 1, 1, true, 0);
    let required = mesh_requirement(key(0), &input, NaturalView::RawCubes);
    let mut limited = NaturalDisplay::new(
        run(),
        pool(),
        DisplayLimits {
            max_mesh_bytes: count(required - 1),
            max_build_bytes: count(required - 1),
            ..limits()
        },
    );
    limited.set_mode(NaturalView::RawCubes).unwrap();
    limited
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&input))
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while limited.stats().blocked == 0 {
        limited.advance(budget()).unwrap();
        assert!(Instant::now() < deadline);
        thread::yield_now();
    }
    assert_eq!(
        limited.issue(key(0)),
        Some(DisplayIssue::MeshBytes {
            required,
            available: required - 1,
        })
    );
    assert_eq!((limited.stats().meshes, limited.stats().mesh_bytes), (0, 0));
    assert!(matches!(limited.displayed(key(0)), Lookup::NotResident));
    for _ in 0..4 {
        assert_eq!(limited.advance(budget()).unwrap().submitted, 0);
    }
    assert!(limited.shutdown().wait().unwrap().fault.is_none());

    let mut display = NaturalDisplay::new(
        run(),
        pool(),
        DisplayLimits {
            max_mesh_bytes: count(required),
            max_build_bytes: count(required),
            ..limits()
        },
    );
    display.set_mode(NaturalView::RawCubes).unwrap();
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&input))
        .unwrap();
    await_mesh(&mut display, key(0));
    let held = record(&display, key(0)).clone();
    let raw = held.mesh().raw_cubes().unwrap();
    assert_eq!(
        held.mesh().memory_usage().total_bytes(),
        size_of::<render::DisplayMesh>() + raw.memory_usage().heap_bytes
    );
    assert_eq!(held.materials().len(), raw.materials().len());
    for (vertex, &material) in raw.materials().iter().enumerate() {
        let influences = held
            .materials()
            .vertex(u32::try_from(vertex).unwrap())
            .unwrap();
        assert_eq!(influences.len(), 1);
        assert_eq!(influences[0].material(), material);
        assert_eq!(influences[0].weight().to_bits(), 1.0_f32.to_bits());
    }
    assert_eq!(
        held.memory_usage().total_bytes(),
        size_of::<render::DisplayRecord>()
            + size_of::<[usize; 8]>()
            + held.mesh().memory_usage().total_bytes()
            + held.materials().memory_usage().total_bytes()
            + held.blocks().memory_usage().total_bytes()
            + held.sources().memory_usage().total_bytes()
    );
    assert_eq!(
        (display.stats().meshes, display.stats().mesh_bytes),
        (1, required)
    );
    display.remove_group(DisplayGroupId(0)).unwrap();
    assert_eq!((display.stats().meshes, display.stats().mesh_bytes), (0, 0));
    assert!(
        !held
            .mesh()
            .raw_cubes()
            .unwrap()
            .geometry()
            .indices()
            .is_empty()
    );
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}

// 单任务超限保留旧显示且聚合容量空闲也不重算直到来源变化。
#[test]
fn build_byte_limit_keeps_old_display_and_blocks_until_sources_change() {
    let empty = view(run(), None, 0, 1, true, 0);
    let large = view(run(), Some(8), 1, 1, true, 0);
    let smaller = view(run(), None, 2, 1, true, 0);
    let mode = NaturalView::RawCubes;
    let required = mesh_requirement(key(0), &large, mode);
    let limit = required - 1;
    assert!(mesh_requirement(key(0), &empty, mode) < limit);
    assert!(limits().max_mesh_bytes.get() > required);
    let mut display = NaturalDisplay::new(
        run(),
        pool(),
        DisplayLimits {
            max_build_bytes: count(limit),
            ..limits()
        },
    );
    display.set_mode(mode).unwrap();
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&empty))
        .unwrap();
    await_mesh(&mut display, key(0));
    let old = record(&display, key(0)).clone();
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&large))
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while display.stats().blocked == 0 {
        display.advance(budget()).unwrap();
        assert!(Instant::now() < deadline);
        thread::yield_now();
    }
    assert_eq!(
        display.issue(key(0)),
        Some(DisplayIssue::BuildBytes { required, limit })
    );
    assert_eq!(record(&display, key(0)).ticket(), old.ticket());
    assert!(Arc::ptr_eq(record(&display, key(0)).mesh(), old.mesh()));
    assert_eq!(display.stats().mesh_bytes, old.memory_usage().total_bytes());
    for _ in 0..4 {
        display
            .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&large))
            .unwrap();
        let progress = display.advance(budget()).unwrap();
        assert_eq!((progress.submitted, progress.installed), (0, 0));
        assert_eq!(
            display.issue(key(0)),
            Some(DisplayIssue::BuildBytes { required, limit })
        );
    }
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&smaller))
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while record(&display, key(0)).ticket() == old.ticket() {
        display.advance(budget()).unwrap();
        assert!(Instant::now() < deadline);
        thread::yield_now();
    }
    assert!(
        record(&display, key(0))
            .mesh()
            .raw_cubes()
            .unwrap()
            .geometry()
            .indices()
            .is_empty()
    );
    assert_eq!(display.issue(key(0)), None);
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}

// 旧任务超限回报作为过期结果丢弃，已更新且可构建的输入继续构建和安装。
#[test]
fn stale_oversize_results_leave_new_buildable_input_unblocked() {
    let large = view(run(), Some(8), 1, 1, true, 0);
    let smaller = view(run(), None, 2, 1, true, 0);
    let required = mesh_requirement(key(0), &large, NaturalView::RawCubes);
    for build_limited in [true, false] {
        let shared = pool();
        let (entered_tx, entered_rx) = mpsc::sync_channel(1);
        let (release_tx, release_rx) = mpsc::sync_channel(1);
        shared.spawn(move || {
            let _ = entered_tx.send(());
            let _ = release_rx.recv_timeout(Duration::from_secs(10));
        });
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let mut configuration = limits();
        if build_limited {
            configuration.max_build_bytes = count(required - 1);
        } else {
            configuration.max_mesh_bytes = count(required - 1);
        }
        let mut display = NaturalDisplay::new(run(), shared, configuration);
        display.set_mode(NaturalView::RawCubes).unwrap();
        display
            .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&large))
            .unwrap();
        assert_eq!(
            display
                .advance(DisplayBudget {
                    results: 0,
                    requests: 1
                })
                .unwrap()
                .submitted,
            1
        );
        display
            .apply_view_changes(
                DisplayGroupId(0),
                &smaller,
                &ViewChangeScope::Keys([key(0)].into()),
            )
            .unwrap();
        release_tx.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut stale = 0;
        while display.stats().in_flight != 0 {
            stale += display
                .advance(DisplayBudget {
                    results: 1,
                    requests: 0,
                })
                .unwrap()
                .stale;
            assert!(Instant::now() < deadline);
            thread::yield_now();
        }
        assert_eq!(display.issue(key(0)), None, "build_limited={build_limited}");
        assert_eq!(stale, 1);
        await_mesh(&mut display, key(0));
        assert!(
            record(&display, key(0))
                .mesh()
                .raw_cubes()
                .unwrap()
                .geometry()
                .indices()
                .is_empty()
        );
        assert!(
            record(&display, key(0))
                .sources()
                .matches(|key| smaller.snapshot(key))
        );
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}

// 旧成功结果安装容量不足时仍须派发可安装的新输入。
#[test]
fn uninstallable_stale_success_still_allows_new_installable_input() {
    let large = view(run(), Some(8), 1, 1, true, 0);
    let smaller = view(run(), None, 2, 1, true, 0);
    let Lookup::Known(root) = large.snapshot(key(0)) else {
        panic!("完整根块")
    };
    let other = data_view(
        key(10),
        &ChunkData::uniform(VoxelSample::AIR),
        root.data().content(),
        1,
    );
    let required = mesh_requirement(key(0), &large, NaturalView::RawCubes);
    let other_bytes = mesh_requirement(key(10), &other, NaturalView::RawCubes);
    let shared = pool();
    let mut display = NaturalDisplay::new(
        run(),
        Arc::clone(&shared),
        DisplayLimits {
            max_mesh_bytes: count(required + other_bytes - 1),
            ..limits()
        },
    );
    display.set_mode(NaturalView::RawCubes).unwrap();
    display
        .set_targets(DisplayGroupId(1), key(0), &[key(10)], Arc::clone(&other))
        .unwrap();
    await_mesh(&mut display, key(10));
    let (entered_tx, entered_rx) = mpsc::sync_channel(1);
    let (release_tx, release_rx) = mpsc::sync_channel(1);
    shared.spawn(move || {
        let _ = entered_tx.send(());
        let _ = release_rx.recv_timeout(Duration::from_secs(10));
    });
    entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&large))
        .unwrap();
    assert_eq!(
        display
            .advance(DisplayBudget {
                results: 0,
                requests: 1
            })
            .unwrap()
            .submitted,
        1
    );
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&smaller))
        .unwrap();
    release_tx.send(()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut stale = 0;
    while display.stats().in_flight != 0 {
        stale += display
            .advance(DisplayBudget {
                results: 1,
                requests: 0,
            })
            .unwrap()
            .stale;
        assert!(Instant::now() < deadline);
        thread::yield_now();
    }
    assert_eq!(stale, 1);
    assert_eq!(display.issue(key(0)), None);
    assert_eq!(display.stats().meshes, 1);
    await_mesh(&mut display, key(0));
    assert!(
        record(&display, key(0))
            .sources()
            .matches(|key| smaller.snapshot(key))
    );
    assert_eq!(display.stats().meshes, 2);
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}

// 未知输入明确等待视图变化，输入补齐后才构建并安装已知空网格。
#[test]
fn unknown_input_waits_for_view_changes_before_building() {
    let partial = view(run(), None, 0, 1, false, 0);
    let mut display = NaturalDisplay::new(run(), pool(), limits());
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&partial))
        .unwrap();
    assert_eq!(display.advance(budget()).unwrap().submitted, 0);
    assert!(matches!(display.displayed(key(0)), Lookup::NotResident));
    assert!(matches!(
        display.issue(key(0)),
        Some(DisplayIssue::MissingInput { .. })
    ));
    assert_eq!(display.stats().waiting, 1);
    for _ in 0..4 {
        assert_eq!(display.advance(budget()).unwrap().submitted, 0);
    }
    let full = view(run(), None, 0, 1, true, 0);
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&full))
        .unwrap();
    await_mesh(&mut display, key(0));
    assert!(
        record(&display, key(0))
            .mesh()
            .surface()
            .unwrap()
            .geometry()
            .indices()
            .is_empty()
    );
    assert_eq!(display.stats().meshes, 1);
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}

// 确认自然输入可异步产生带原解释上下文的曲面。
#[test]
fn confirmed_input_builds_a_surface_with_its_original_context_asynchronously() {
    let full = view(run(), Some(16), 0, 1, true, 0);
    let mut display = NaturalDisplay::new(run(), pool(), limits());
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&full))
        .unwrap();
    await_mesh(&mut display, key(0));
    let current = record(&display, key(0));
    assert!(
        !current
            .mesh()
            .surface()
            .unwrap()
            .geometry()
            .indices()
            .is_empty()
    );
    assert!(current.mesh().sources().matches(|key| full.snapshot(key)));
    assert_eq!(current.mesh().surface().unwrap().geometry().key(), key(0));
    assert_eq!(current.mesh().sources().run_id(), run());
    let ticket = current.ticket();
    display
        .set_targets(DisplayGroupId(0), key(1), &[key(0)], Arc::clone(&full))
        .unwrap();
    assert_eq!(display.advance(budget()).unwrap().submitted, 0);
    assert_eq!(record(&display, key(0)).ticket(), ticket);
}

// 落后最新列版本但更新于当前显示的结果先采用再补建最新。
#[test]
fn compatible_intermediate_result_installs_before_catching_up_to_latest_columns() {
    let old = view(run(), Some(16), 0, 1, true, 0);
    let latest = view(run(), Some(20), 1, 1, true, 0);
    let mut display = NaturalDisplay::new(run(), pool(), limits());
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&old))
        .unwrap();
    assert_eq!(
        display
            .advance(DisplayBudget {
                results: 0,
                requests: 1
            })
            .unwrap()
            .submitted,
        1
    );
    display
        .apply_view_changes(
            DisplayGroupId(0),
            &latest,
            &ViewChangeScope::Keys([key(0)].into()),
        )
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let progress = display
            .advance(DisplayBudget {
                results: 1,
                requests: 0,
            })
            .unwrap();
        if progress.installed == 1 {
            break;
        }
        assert!(Instant::now() < deadline);
        thread::yield_now();
    }
    let first = record(&display, key(0));
    assert_eq!(
        first
            .mesh()
            .sources()
            .context_status(|key| latest.snapshot(key)),
        ContextStatus::Compatible
    );
    assert!(!first.mesh().sources().matches(|key| latest.snapshot(key)));
    let first_ticket = first.ticket();
    assert_eq!(
        display
            .advance(DisplayBudget {
                results: 0,
                requests: 1
            })
            .unwrap()
            .submitted,
        1
    );
    loop {
        display
            .advance(DisplayBudget {
                results: 1,
                requests: 0,
            })
            .unwrap();
        if record(&display, key(0)).ticket() != first_ticket {
            break;
        }
        assert!(Instant::now() < deadline);
        thread::yield_now();
    }
    assert!(record(&display, key(0)).ticket().value() > first_ticket.value());
    assert!(
        record(&display, key(0))
            .mesh()
            .sources()
            .matches(|key| latest.snapshot(key))
    );
    assert_eq!(display.advance(budget()).unwrap().submitted, 0);
}

// 生成上下文变化会立即撤下旧显示并拒绝旧在途结果。
#[test]
fn generation_context_changes_retire_old_display_and_reject_in_flight_results() {
    let first = view(run(), Some(16), 0, 1, true, 0);
    let next = view(run(), Some(18), 1, 1, true, 0);
    let redefined = view(run(), Some(20), 2, 2, true, 0);
    let mut display = NaturalDisplay::new(run(), pool(), limits());
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&first))
        .unwrap();
    await_mesh(&mut display, key(0));
    let held = record(&display, key(0)).clone();
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&next))
        .unwrap();
    assert_eq!(
        display
            .advance(DisplayBudget {
                results: 0,
                requests: 1
            })
            .unwrap()
            .submitted,
        1
    );
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&redefined))
        .unwrap();
    assert!(matches!(display.displayed(key(0)), Lookup::NotResident));
    let deadline = Instant::now() + Duration::from_secs(10);
    while display.stats().in_flight != 0 {
        display
            .advance(DisplayBudget {
                results: 1,
                requests: 0,
            })
            .unwrap();
        assert!(Instant::now() < deadline);
        thread::yield_now();
    }
    assert!(matches!(display.displayed(key(0)), Lookup::NotResident));
    await_mesh(&mut display, key(0));
    assert!(
        record(&display, key(0))
            .mesh()
            .sources()
            .matches(|key| redefined.snapshot(key))
    );
    assert!(
        !held
            .mesh()
            .surface()
            .unwrap()
            .geometry()
            .indices()
            .is_empty()
    );
}

// 取消不提前释放物理容量且重订阅同区不接纳旧票号。
#[test]
fn cancellation_keeps_physical_charges_and_resubscription_rejects_old_tickets() {
    let shared = pool();
    let (started, ready) = mpsc::channel();
    let (release, released) = mpsc::channel();
    shared.spawn(move || {
        let _ = started.send(());
        let _ = released.recv_timeout(Duration::from_secs(5));
    });
    ready.recv_timeout(Duration::from_secs(5)).unwrap();
    let full = view(run(), Some(16), 0, 1, true, 0);
    let mut display = NaturalDisplay::new(run(), shared, limits());
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&full))
        .unwrap();
    display
        .advance(DisplayBudget {
            results: 0,
            requests: 1,
        })
        .unwrap();
    display.remove_group(DisplayGroupId(0)).unwrap();
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&full))
        .unwrap();
    assert_eq!(display.stats().in_flight, 1);
    assert_eq!(
        display
            .advance(DisplayBudget {
                results: 0,
                requests: 1
            })
            .unwrap()
            .submitted,
        0
    );
    release.send(()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut stale = 0;
    while display.stats().in_flight != 0 {
        stale += display
            .advance(DisplayBudget {
                results: 1,
                requests: 0,
            })
            .unwrap()
            .stale;
        assert!(Instant::now() < deadline);
        thread::yield_now();
    }
    assert_eq!(stale, 1);
    assert!(matches!(display.displayed(key(0)), Lookup::NotResident));
    await_mesh(&mut display, key(0));
    assert!(record(&display, key(0)).ticket().value() > 1);
}

// 结果容量不足保留旧显示且目标卸载后恢复阻塞任务。
#[test]
fn result_capacity_keeps_old_display_until_unloading_resumes_blocked_work() {
    let full = view(run(), Some(16), 0, 1, true, 0);
    let config = DisplayLimits {
        max_meshes: count(1),
        ..limits()
    };
    let mut display = NaturalDisplay::new(run(), pool(), config);
    display
        .set_targets(
            DisplayGroupId(0),
            key(0),
            &[key(0), key(1)],
            Arc::clone(&full),
        )
        .unwrap();
    await_mesh(&mut display, key(0));
    let held = record(&display, key(0)).clone();
    let deadline = Instant::now() + Duration::from_secs(10);
    while display.stats().blocked == 0 {
        display.advance(budget()).unwrap();
        assert!(Instant::now() < deadline);
        thread::yield_now();
    }
    assert_eq!(display.issue(key(1)), Some(DisplayIssue::MeshCount));
    assert_eq!(display.stats().meshes, 1);
    display
        .set_targets(DisplayGroupId(0), key(1), &[key(1)], Arc::clone(&full))
        .unwrap();
    await_mesh(&mut display, key(1));
    assert!(
        record(&display, key(1))
            .mesh()
            .surface()
            .unwrap()
            .geometry()
            .indices()
            .is_empty()
    );
    assert!(
        !held
            .mesh()
            .surface()
            .unwrap()
            .geometry()
            .indices()
            .is_empty()
    );
    assert!(display.stats().mesh_bytes <= config.max_mesh_bytes.get());
}

// 输入与输出字节超限都有明确原因且不会无限重建。
#[test]
fn input_and_output_byte_limits_report_reasons_and_keep_work_blocked() {
    let full = view(run(), Some(16), 0, 1, true, 0);
    let mut input_limited = NaturalDisplay::new(
        run(),
        pool(),
        DisplayLimits {
            max_input_bytes: count(1),
            ..limits()
        },
    );
    input_limited
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&full))
        .unwrap();
    input_limited.advance(budget()).unwrap();
    assert!(
        matches!(input_limited.issue(key(0)), Some(DisplayIssue::InputBytes { required: Some(required), limit: 1 }) if required > 1)
    );
    assert_eq!(input_limited.stats().in_flight, 0);
    let mut output_limited = NaturalDisplay::new(
        run(),
        pool(),
        DisplayLimits {
            max_mesh_bytes: count(1),
            max_build_bytes: count(1),
            ..limits()
        },
    );
    output_limited
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&full))
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while output_limited.stats().blocked == 0 {
        output_limited.advance(budget()).unwrap();
        assert!(Instant::now() < deadline);
        thread::yield_now();
    }
    assert!(
        matches!(output_limited.issue(key(0)), Some(DisplayIssue::MeshBytes { required, available: 1 }) if required > 1)
    );
    for _ in 0..4 {
        assert_eq!(output_limited.advance(budget()).unwrap().submitted, 0);
    }
    assert!(matches!(
        output_limited.displayed(key(0)),
        Lookup::NotResident
    ));
}

// 无效目标预检失败不改变已有需求或显示。
#[test]
fn invalid_target_preflight_preserves_existing_demand_and_display() {
    let full = view(run(), None, 0, 1, true, 0);
    let foreign_run = WorldRun {
        epoch: run().epoch.next().unwrap(),
        ..run()
    };
    let foreign = view(foreign_run, None, 0, 1, true, 0);
    let mut display = NaturalDisplay::new(run(), pool(), limits());
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&full))
        .unwrap();
    await_mesh(&mut display, key(0));
    let before = display.stats();
    assert!(matches!(
        display.set_targets(DisplayGroupId(0), key(1), &[key(1)], Arc::clone(&foreign)),
        Err(DisplayError::WrongRun { .. })
    ));
    assert_eq!(display.stats(), before);
    assert!(matches!(
        display.set_targets(
            DisplayGroupId(0),
            key(0),
            &[key(0), key(0)],
            Arc::clone(&full)
        ),
        Err(DisplayError::DuplicateTarget { .. })
    ));
    assert_eq!(display.stats(), before);
    let targets = (0..9).map(key).collect::<Vec<_>>();
    assert!(matches!(
        display.set_targets(DisplayGroupId(0), key(0), &targets, Arc::clone(&full)),
        Err(DisplayError::TargetLimit { limit: 8 })
    ));
    assert_eq!(display.stats(), before);
    assert!(
        record(&display, key(0))
            .mesh()
            .surface()
            .unwrap()
            .geometry()
            .indices()
            .is_empty()
    );
}

fn view_with_brick_change(
    baseline: &Arc<ConfirmedView>,
    changed_key: ChunkKey,
    column: voxel::ColumnKind,
    position: BrickPosition,
) -> Arc<ConfirmedView> {
    let keys = (-1..=1)
        .flat_map(|z| (-1..=1).flat_map(move |y| (-1..=1).map(move |x| [x, y, z])))
        .map(|offset| key(0).checked_offset(offset).unwrap())
        .collect::<Vec<_>>();
    let Lookup::Known(root) = baseline.snapshot(key(0)) else {
        panic!("根块已知")
    };
    let subscription =
        SubscriptionId::new(SessionId::new(uuid::Uuid::from_u128(909)), NonZeroU64::MIN);
    let batch = BatchId::new(subscription, NonZeroU64::MIN);
    let mut replica = Replica::new(
        run(),
        Arc::clone(root.data().content()),
        subscription,
        ReplicaLimits {
            pending_batches: count(2),
            chunks_per_batch: count(27),
            staged_chunks: count(27),
            staged_bytes: count(8_000_000),
            rebuild_bytes: count(8_000_000),
            confirmed_chunks: count(27),
            confirmed_bytes: count(8_000_000),
            max_wait: Duration::from_secs(20),
        },
    );
    let now = Instant::now();
    let sequence = CommitSeq::new(2);
    let at = CommitPoint::new(run(), sequence);
    replica
        .receive_control(
            ServerControl::Manifest(
                BatchManifest::new(
                    batch,
                    BatchChange::Snapshot { at },
                    approval(subscription, key(0)),
                    keys.clone(),
                )
                .unwrap(),
            ),
            now,
        )
        .unwrap();
    for requested in keys {
        let Lookup::Known(original) = baseline.snapshot(requested) else {
            panic!("完整输入")
        };
        let snapshot = if requested == changed_key {
            let mut masks = [0; 3];
            masks[column.index()] = 1 << position.linear();
            let mut columns = original.column_versions();
            columns[column.index()] = ColumnVersion::from_commit(sequence);
            ChunkSnapshot::new(
                requested,
                original.generation(),
                original.data().clone(),
                columns,
                at,
                original.brick_changes().advanced(sequence, masks).unwrap(),
            )
            .unwrap()
        } else {
            original.clone()
        };
        replica
            .receive_chunk(
                ChunkResult {
                    batch,
                    update: world_state::ChunkUpdate::full(snapshot),
                },
                now,
            )
            .unwrap();
    }
    let ready = replica.prepare(now).unwrap().unwrap();
    replica.adopt(ready, now).unwrap();
    Arc::clone(replica.confirmed())
}

// 连续缺失通过 gather 前缀和首次缺失键逐次唤醒，每次重试发现后续缺失。
#[test]
fn incremental_waiting_recovers_each_successive_missing_input() {
    let mut keys = vec![key(0)];
    let mut current = view_with_keys(run(), Some(8), 1, 1, keys.clone(), 0);
    let mut display = NaturalDisplay::new(run(), pool(), limits());
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&current))
        .unwrap();
    let mut missing_count = 0;
    loop {
        let progress = display
            .advance(DisplayBudget {
                results: 0,
                requests: 1,
            })
            .unwrap();
        if progress.submitted == 1 {
            break;
        }
        let Some(DisplayIssue::MissingInput { key: missing }) = display.issue(key(0)) else {
            panic!("每次停下都必须指出当前首次缺失");
        };
        assert!(!keys.contains(&missing));
        keys.push(missing);
        missing_count += 1;
        assert!(missing_count <= 26);
        current = view_with_keys(run(), Some(8), 1, 1, keys.clone(), 0);
        display
            .apply_view_changes(
                DisplayGroupId(0),
                &current,
                &ViewChangeScope::Keys([missing].into()),
            )
            .unwrap();
    }
    assert!(missing_count > 1);
    await_mesh(&mut display, key(0));
    assert!(
        record(&display, key(0))
            .sources()
            .matches(|key| current.snapshot(key))
    );
    assert_eq!(display.issue(key(0)), None);
}

// 多组各自重绑定和更新来源，重复、归属冲突、总预算及运行错误均保留全部原状态。
#[test]
fn groups_isolate_changes_and_reject_invalid_rebinds_atomically() {
    let original = view(run(), Some(8), 1, 1, true, 0);
    let changed = view(run(), Some(12), 2, 1, true, 0);
    let mut display = NaturalDisplay::new(run(), pool(), limits());
    for (group, root) in [(DisplayGroupId(0), key(0)), (DisplayGroupId(1), key(1))] {
        display
            .set_targets(group, key(0), &[root], Arc::clone(&original))
            .unwrap();
        await_mesh(&mut display, root);
    }
    let second = record(&display, key(1)).clone();
    let before = display.stats();
    for result in [
        display.set_targets(
            DisplayGroupId(0),
            key(7),
            &[key(2), key(2)],
            Arc::clone(&changed),
        ),
        display.set_targets(
            DisplayGroupId(0),
            key(7),
            &[key(2), key(1)],
            Arc::clone(&changed),
        ),
        display.set_targets(
            DisplayGroupId(2),
            key(7),
            &(2..9).map(key).collect::<Vec<_>>(),
            Arc::clone(&changed),
        ),
    ] {
        assert!(result.is_err());
    }
    assert_eq!(display.stats(), before);
    assert_eq!(record(&display, key(1)).ticket(), second.ticket());
    assert!(matches!(
        display.apply_view_changes(DisplayGroupId(9), &changed, &ViewChangeScope::Reset),
        Err(DisplayError::UnknownGroup {
            group: DisplayGroupId(9)
        })
    ));
    display
        .apply_view_changes(
            DisplayGroupId(0),
            &changed,
            &ViewChangeScope::Keys([key(0)].into()),
        )
        .unwrap();
    assert_eq!(
        display
            .advance(DisplayBudget {
                results: 0,
                requests: 8
            })
            .unwrap()
            .submitted,
        1
    );
    assert_eq!(record(&display, key(1)).ticket(), second.ticket());
    assert!(Arc::ptr_eq(record(&display, key(1)).mesh(), second.mesh()));
    display
        .set_targets(DisplayGroupId(0), key(0), &[], Arc::clone(&original))
        .unwrap();
    assert!(matches!(
        display.apply_view_changes(DisplayGroupId(0), &changed, &ViewChangeScope::Reset),
        Err(DisplayError::UnknownGroup { .. })
    ));
    display.remove_group(DisplayGroupId(0)).unwrap();
    assert_eq!(display.stats().targets, 1);
}

// 纯切点只替换组视图；随后扩大模式依赖必须从最新图读取新出现的对角输入。
#[test]
fn mode_expansion_gathers_from_latest_view_after_empty_change() {
    let partial = view_with_keys(run(), Some(8), 1, 1, face_keys(), 0);
    let full = view(run(), Some(8), 1, 1, true, 0);
    let mut display = NaturalDisplay::new(run(), pool(), limits());
    display.set_mode(NaturalView::RawCubes).unwrap();
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], partial)
        .unwrap();
    await_mesh(&mut display, key(0));
    display
        .apply_view_changes(
            DisplayGroupId(0),
            &full,
            &ViewChangeScope::Keys(std::collections::HashSet::new()),
        )
        .unwrap();
    display.set_mode(NaturalView::default()).unwrap();
    assert_eq!(
        display
            .advance(DisplayBudget {
                results: 0,
                requests: 1
            })
            .unwrap()
            .submitted,
        1
    );
    await_mesh(&mut display, key(0));
    assert!(
        record(&display, key(0))
            .sources()
            .matches(|key| full.snapshot(key))
    );
}

// 已安装来源暂缺后按同一来源补齐，可直接恢复 Fresh，票号与旧显示均保持原样。
#[test]
fn waiting_reuses_display_when_identical_sources_return() {
    let full = view(run(), Some(8), 1, 1, true, 0);
    let partial = view(run(), Some(8), 1, 1, false, 0);
    let mut display = NaturalDisplay::new(run(), pool(), limits());
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&full))
        .unwrap();
    await_mesh(&mut display, key(0));
    let original = record(&display, key(0)).clone();
    display
        .apply_view_changes(DisplayGroupId(0), &partial, &ViewChangeScope::Reset)
        .unwrap();
    assert_eq!(display.advance(budget()).unwrap().submitted, 0);
    assert_eq!(display.stats().waiting, 1);
    let Some(DisplayIssue::MissingInput { key: missing }) = display.issue(key(0)) else {
        panic!("已移除边带应等待");
    };
    display
        .apply_view_changes(
            DisplayGroupId(0),
            &full,
            &ViewChangeScope::Keys([missing].into()),
        )
        .unwrap();
    assert_eq!(display.advance(budget()).unwrap().submitted, 0);
    assert_eq!(display.issue(key(0)), None);
    assert_eq!(record(&display, key(0)).ticket(), original.ticket());
    assert!(Arc::ptr_eq(
        record(&display, key(0)).mesh(),
        original.mesh()
    ));
}

// 显示直接复用同一实际读集：邻块内部变化不重建，边带或根块变化会补建。
#[test]
fn display_rebuilds_only_when_actual_brick_dependencies_change() {
    let baseline = view(run(), Some(8), 1, 1, true, 0);
    let neighbor = key(0).checked_offset([1, 0, 0]).unwrap();
    for method in [NaturalMethod::SurfaceNets, NaturalMethod::MarchingCubes] {
        for (changed_key, column, position, rebuild) in [
            (neighbor, voxel::ColumnKind::Natural, [1; 3], false),
            (neighbor, voxel::ColumnKind::Natural, [0, 1, 1], true),
            (key(0), voxel::ColumnKind::Natural, [1; 3], true),
            (key(0), voxel::ColumnKind::Liquid, [1; 3], false),
        ] {
            let mut display = NaturalDisplay::new(run(), pool(), limits());
            display.set_mode(NaturalView::Surface(method)).unwrap();
            display
                .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&baseline))
                .unwrap();
            await_mesh(&mut display, key(0));
            let first = record(&display, key(0)).clone();
            let changed = view_with_brick_change(
                &baseline,
                changed_key,
                column,
                BrickPosition::from_coords(position).unwrap(),
            );
            assert_eq!(
                first
                    .sources()
                    .matches(|requested| changed.snapshot(requested)),
                !rebuild
            );
            display
                .apply_view_changes(
                    DisplayGroupId(0),
                    &changed,
                    &ViewChangeScope::Keys([changed_key].into()),
                )
                .unwrap();
            assert_eq!(
                display.advance(budget()).unwrap().submitted,
                usize::from(rebuild),
                "{method:?} {changed_key:?} {column:?} {position:?}"
            );
            if !rebuild {
                assert_eq!(record(&display, key(0)).ticket(), first.ticket());
                assert!(Arc::ptr_eq(record(&display, key(0)).mesh(), first.mesh()));
            }
            assert!(display.shutdown().wait().unwrap().fault.is_none());
        }
    }
}
