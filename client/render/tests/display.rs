//! 使用公开确认副本构造真实输入，核对显示票号、渐进采用、容量与取消。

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
    DisplayBudget, DisplayError, DisplayIssue, DisplayLimits, DisplayTarget, NaturalDisplay,
};
use replica::{ConfirmedView, Replica, ReplicaLimits};
use space::{ChunkKey, SpaceId};
use voxel::{
    BrickIndex, BrickPosition, ChunkData, ChunkIndex, Lookup, NaturalId, NaturalSample, VoxelSample,
};
use world_state::{
    ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, ContextStatus, GenerationId, RunEpoch,
    WorldId, WorldRun,
};

#[test]
fn 同一确认输入切换提取方式且相同方式不触发重建() {
    let input = view(run(), Some(8), 1, 1, true, 0);
    let mut display = NaturalDisplay::new(run(), pool(), limits());
    display
        .set_targets(key(0), &[target(key(0), &input)])
        .unwrap();
    await_mesh(&mut display, key(0));
    let Lookup::Known(first) = display.displayed(key(0)) else {
        panic!("首个显示");
    };
    let first = first.clone();
    assert_eq!(display.method(), NaturalMethod::default());
    display.set_method(display.method()).unwrap();
    assert_eq!(display.advance(budget()).unwrap().submitted, 0);
    let Lookup::Known(unchanged) = display.displayed(key(0)) else {
        panic!("保持显示");
    };
    assert_eq!(unchanged.ticket(), first.ticket());
    assert!(Arc::ptr_eq(unchanged.mesh(), first.mesh()));
    display.set_method(NaturalMethod::MarchingCubes).unwrap();
    assert!(matches!(display.displayed(key(0)), Lookup::NotResident));
    await_mesh(&mut display, key(0));
    let Lookup::Known(second) = display.displayed(key(0)) else {
        panic!("MC 显示");
    };
    assert_eq!(second.mesh().method(), NaturalMethod::MarchingCubes);
    assert!(second.ticket().value() > first.ticket().value());
    assert!(first.mesh().sources().matches(|key| input.snapshot(key)));
    assert!(second.mesh().sources().matches(|key| input.snapshot(key)));
    display.set_method(NaturalMethod::SurfaceNets).unwrap();
    await_mesh(&mut display, key(0));
    let Lookup::Known(third) = display.displayed(key(0)) else {
        panic!("切回 SN");
    };
    assert_eq!(third.mesh().method(), NaturalMethod::SurfaceNets);
    assert!(third.ticket().value() > first.ticket().value());
    assert_eq!(first.mesh().method(), NaturalMethod::SurfaceNets);
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}

#[test]
fn 切换方式不提前释放在途预算且旧方式迟到结果不被采用() {
    let shared = pool();
    let (entered_tx, entered_rx) = mpsc::sync_channel(1);
    let (release_tx, release_rx) = mpsc::sync_channel(1);
    shared.spawn(move || {
        let _ = entered_tx.send(());
        let _ = release_rx.recv();
    });
    entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    let input = view(run(), Some(8), 1, 1, true, 0);
    let mut display = NaturalDisplay::new(run(), shared, limits());
    display
        .set_targets(key(0), &[target(key(0), &input)])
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
    display.set_method(NaturalMethod::MarchingCubes).unwrap();
    assert_eq!(display.stats().in_flight, 1);
    assert_eq!(display.stats().input_bytes, bytes);
    assert_eq!(
        display
            .advance(DisplayBudget {
                results: 0,
                requests: 8
            })
            .unwrap()
            .submitted,
        0
    );
    release_tx.send(()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut stale = 0;
    while display.stats().in_flight != 0 {
        stale += display
            .advance(DisplayBudget {
                results: 8,
                requests: 0,
            })
            .unwrap()
            .stale;
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(stale, 1);
    assert_eq!(display.stats().input_bytes, 0);
    assert!(matches!(display.displayed(key(0)), Lookup::NotResident));
    await_mesh(&mut display, key(0));
    let Lookup::Known(record) = display.displayed(key(0)) else {
        panic!("新方式显示");
    };
    assert_eq!(record.mesh().method(), NaturalMethod::MarchingCubes);
    assert!(display.shutdown().wait().unwrap().fault.is_none());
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
    }
}
fn target(key: ChunkKey, view: &Arc<ConfirmedView>) -> DisplayTarget {
    DisplayTarget {
        key,
        view: Arc::clone(view),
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
    let pack = PackSource::parse(
        r#"{"format_version":1,"id":"test","dependencies":[]}"#,
        r#"[{"operation":"define","id":"test:rock","definition":{"kind":"natural"}}]"#,
    )
    .unwrap();
    let content = Arc::new(compile(&[pack]).unwrap());
    let subscription =
        SubscriptionId::new(SessionId::new(uuid::Uuid::from_u128(2)), NonZeroU64::MIN);
    let batch = BatchId::new(subscription, NonZeroU64::MIN);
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
    let mut replica = Replica::new(
        run,
        Arc::clone(&content),
        subscription,
        ReplicaLimits {
            pending_batches: count(4),
            chunks_per_batch: count(64),
            staged_chunks: count(64),
            staged_bytes: count(2_000_000),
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
                BatchManifest::new(batch, BatchChange::Snapshot { at }, keys.clone()).unwrap(),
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
        )
        .unwrap();
        replica
            .receive_chunk(ChunkResult { batch, snapshot }, now)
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
                BatchManifest::new(batch, BatchChange::Snapshot { at: point }, keys.clone())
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
        )
        .unwrap();
        replica
            .receive_chunk(ChunkResult { batch, snapshot }, now)
            .unwrap();
    }
    let ready = replica.prepare(now).unwrap().unwrap();
    replica.adopt(ready, now).unwrap();
    Arc::clone(replica.confirmed())
}
fn input_requirement(view: &Arc<ConfirmedView>) -> usize {
    let mut probe = NaturalDisplay::new(
        run(),
        pool(),
        DisplayLimits {
            max_input_bytes: count(1),
            ..limits()
        },
    );
    probe.set_targets(key(0), &[target(key(0), view)]).unwrap();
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
fn mesh_requirement(key: ChunkKey, view: &Arc<ConfirmedView>) -> usize {
    let mut probe = NaturalDisplay::new(run(), pool(), limits());
    probe.set_targets(key, &[target(key, view)]).unwrap();
    await_mesh(&mut probe, key);
    record(&probe, key).mesh().memory_usage().total_bytes()
}

fn budget() -> DisplayBudget {
    DisplayBudget {
        results: 8,
        requests: 8,
    }
}
fn await_mesh(display: &mut NaturalDisplay, key: ChunkKey) {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        display.advance(budget()).unwrap();
        if matches!(display.displayed(key), Lookup::Known(_)) {
            return;
        }
        assert!(Instant::now() < deadline, "显示结果未及时准备");
        thread::sleep(Duration::from_millis(1));
    }
}
fn record(display: &NaturalDisplay, key: ChunkKey) -> &render::DisplayRecord {
    let Lookup::Known(record) = display.displayed(key) else {
        panic!("已安装显示");
    };
    record
}

#[test]
fn 输入整理缩小但自然版本未变时也能解除字节阻塞() {
    let pack = PackSource::parse(r#"{"format_version":1,"id":"test","dependencies":[]}"#, r#"[{"operation":"define","id":"test:rock","definition":{"kind":"natural"}},{"operation":"define","id":"test:sand","definition":{"kind":"natural"}}]"#).unwrap();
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
    let old_charge = input_requirement(&before);
    let new_charge = input_requirement(&after);
    assert!(new_charge < old_charge - 1);
    let mut display = NaturalDisplay::new(
        run(),
        pool(),
        DisplayLimits {
            max_input_bytes: count(old_charge - 1),
            max_mesh_bytes: count(16_000_000),
            ..limits()
        },
    );
    display
        .set_targets(key(0), &[target(key(0), &before)])
        .unwrap();
    display.advance(budget()).unwrap();
    assert!(matches!(
        display.issue(key(0)),
        Some(DisplayIssue::InputBytes { .. })
    ));
    display
        .set_targets(key(0), &[target(key(0), &after)])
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
    await_mesh(&mut display, key(0));
}

#[test]
fn 网格变小但槽位仍满时不唤醒网格数量阻塞项() {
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
        .set_targets(key(0), &[target(key(0), &large), target(key(1), &large)])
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
    let old_bytes = record(&display, key(0)).mesh().memory_usage().total_bytes();
    display
        .set_targets(key(0), &[target(key(0), &smaller), target(key(1), &large)])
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
            assert!(record(&display, key(0)).mesh().memory_usage().total_bytes() < old_bytes);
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

#[test]
fn 释放字节仍不足时不重算已经知道无法安装的网格() {
    let large = view(run(), Some(24), 0, 1, true, 0);
    let smaller = view(run(), Some(23), 1, 1, true, 0);
    let root_b = ChunkKey::new(SpaceId(2), [0; 3]).unwrap();
    let Lookup::Known(data) = large.snapshot(key(0)) else {
        panic!("原输入");
    };
    let other = data_view(root_b, data.data().data(), data.data().content(), 0);
    let old_bytes = mesh_requirement(key(0), &large);
    let small_bytes = mesh_requirement(key(0), &smaller);
    let other_bytes = mesh_requirement(root_b, &other);
    assert!(small_bytes < old_bytes);
    let available = small_bytes + other_bytes - 1;
    assert!(available >= old_bytes);
    let mut display = NaturalDisplay::new(
        run(),
        pool(),
        DisplayLimits {
            max_mesh_bytes: count(available),
            ..limits()
        },
    );
    display
        .set_targets(key(0), &[target(key(0), &large), target(root_b, &other)])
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
        .set_targets(key(0), &[target(key(0), &smaller), target(root_b, &other)])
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

#[test]
fn 未知输入明确等待视图变化而不是输出空网格或不断重试() {
    let partial = view(run(), None, 0, 1, false, 0);
    let mut display = NaturalDisplay::new(run(), pool(), limits());
    display
        .set_targets(key(0), &[target(key(0), &partial)])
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
        .set_targets(key(0), &[target(key(0), &full)])
        .unwrap();
    await_mesh(&mut display, key(0));
    assert!(
        record(&display, key(0))
            .mesh()
            .geometry()
            .indices()
            .is_empty()
    );
    assert_eq!(display.stats().meshes, 1);
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}

#[test]
fn 确认自然输入可异步产生带原解释上下文的曲面() {
    let full = view(run(), Some(16), 0, 1, true, 0);
    let mut display = NaturalDisplay::new(run(), pool(), limits());
    display
        .set_targets(key(0), &[target(key(0), &full)])
        .unwrap();
    await_mesh(&mut display, key(0));
    let current = record(&display, key(0));
    assert!(!current.mesh().geometry().indices().is_empty());
    assert!(current.mesh().sources().matches(|key| full.snapshot(key)));
    assert_eq!(current.mesh().geometry().key(), key(0));
    assert_eq!(current.mesh().sources().run_id(), run());
    let ticket = current.ticket();
    display
        .set_targets(key(1), &[target(key(0), &full)])
        .unwrap();
    assert_eq!(display.advance(budget()).unwrap().submitted, 0);
    assert_eq!(record(&display, key(0)).ticket(), ticket);
}

#[test]
fn 落后最新列版本但更新于当前显示的结果先采用再补建最新() {
    let old = view(run(), Some(16), 0, 1, true, 0);
    let latest = view(run(), Some(20), 1, 1, true, 0);
    let mut display = NaturalDisplay::new(run(), pool(), limits());
    display
        .set_targets(key(0), &[target(key(0), &old)])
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
        .set_targets(key(0), &[target(key(0), &latest)])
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

#[test]
fn 生成上下文变化会立即撤下旧显示并拒绝旧在途结果() {
    let first = view(run(), Some(16), 0, 1, true, 0);
    let next = view(run(), Some(18), 1, 1, true, 0);
    let redefined = view(run(), Some(20), 2, 2, true, 0);
    let mut display = NaturalDisplay::new(run(), pool(), limits());
    display
        .set_targets(key(0), &[target(key(0), &first)])
        .unwrap();
    await_mesh(&mut display, key(0));
    let held = record(&display, key(0)).clone();
    display
        .set_targets(key(0), &[target(key(0), &next)])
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
        .set_targets(key(0), &[target(key(0), &redefined)])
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
    assert!(!held.mesh().geometry().indices().is_empty());
}

#[test]
fn 取消不提前释放物理容量且重订阅同区不接纳旧票号() {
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
        .set_targets(key(0), &[target(key(0), &full)])
        .unwrap();
    display
        .advance(DisplayBudget {
            results: 0,
            requests: 1,
        })
        .unwrap();
    display.set_targets(key(0), &[]).unwrap();
    display
        .set_targets(key(0), &[target(key(0), &full)])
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

#[test]
fn 结果容量不足保留旧显示且目标卸载后恢复阻塞任务() {
    let full = view(run(), Some(16), 0, 1, true, 0);
    let config = DisplayLimits {
        max_meshes: count(1),
        ..limits()
    };
    let mut display = NaturalDisplay::new(run(), pool(), config);
    display
        .set_targets(key(0), &[target(key(0), &full), target(key(1), &full)])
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
        .set_targets(key(1), &[target(key(1), &full)])
        .unwrap();
    await_mesh(&mut display, key(1));
    assert!(
        record(&display, key(1))
            .mesh()
            .geometry()
            .indices()
            .is_empty()
    );
    assert!(!held.mesh().geometry().indices().is_empty());
    assert!(display.stats().mesh_bytes <= config.max_mesh_bytes.get());
}

#[test]
fn 输入与输出字节超限都有明确原因且不会无限重建() {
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
        .set_targets(key(0), &[target(key(0), &full)])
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
            ..limits()
        },
    );
    output_limited
        .set_targets(key(0), &[target(key(0), &full)])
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

#[test]
fn 无效目标预检失败不改变已有需求或显示() {
    let full = view(run(), None, 0, 1, true, 0);
    let foreign_run = WorldRun {
        epoch: run().epoch.next().unwrap(),
        ..run()
    };
    let foreign = view(foreign_run, None, 0, 1, true, 0);
    let mut display = NaturalDisplay::new(run(), pool(), limits());
    display
        .set_targets(key(0), &[target(key(0), &full)])
        .unwrap();
    await_mesh(&mut display, key(0));
    let before = display.stats();
    assert!(matches!(
        display.set_targets(key(1), &[target(key(1), &foreign)]),
        Err(DisplayError::WrongRun { .. })
    ));
    assert_eq!(display.stats(), before);
    assert!(matches!(
        display.set_targets(key(0), &[target(key(0), &full), target(key(0), &full)]),
        Err(DisplayError::DuplicateTarget { .. })
    ));
    assert_eq!(display.stats(), before);
    let targets = (0..9).map(|x| target(key(x), &full)).collect::<Vec<_>>();
    assert!(matches!(
        display.set_targets(key(0), &targets),
        Err(DisplayError::TargetLimit { limit: 8 })
    ));
    assert_eq!(display.stats(), before);
    assert!(
        record(&display, key(0))
            .mesh()
            .geometry()
            .indices()
            .is_empty()
    );
}
