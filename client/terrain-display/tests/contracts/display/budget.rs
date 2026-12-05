use std::{
    sync::{Arc, mpsc},
    thread,
    time::{Duration, Instant},
};

use content::{PackSource, compile};
use replica::ViewChangeScope;
use space::{ChunkKey, SpaceId};
use terrain_display::{
    DisplayBudget, DisplayGroupId, DisplayIssue, DisplayLimits, NaturalDisplay, NaturalView,
};
use voxel::{
    BrickIndex, BrickPosition, ChunkData, ChunkIndex, Lookup, NaturalId, NaturalSample, VoxelSample,
};

use super::fixtures::{
    await_mesh, await_mesh_with_timeout, budget, count, data_view, input_requirement, key, limits,
    mesh_requirement, pool, record, run, view,
};

// 输入整理缩小但自然版本未变时也能解除字节阻塞。
#[test]
fn compacted_input_releases_byte_blocking_without_a_natural_version_change() {
    let pack = PackSource::parse(
        r#"{"format_version":4,"id":"test","dependencies":[]}"#,
        r#"[{"operation":"define","id":"test:rock","definition":{"kind":"natural"}},{"operation":"define","id":"test:sand","definition":{"kind":"natural"}}]"#,
    )
    .unwrap();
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
    let smaller = view(run(), Some(8), 1, 1, true, 0);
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
    assert!(Arc::ptr_eq(
        record(&display, key(0)).payload().unwrap(),
        old.payload().unwrap()
    ));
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
            .payload()
            .unwrap()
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
                .payload()
                .unwrap()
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
