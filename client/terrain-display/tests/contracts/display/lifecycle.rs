use std::{
    sync::{Arc, mpsc},
    thread,
    time::{Duration, Instant},
};

use replica::ViewChangeScope;
use terrain_display::{
    DisplayBudget, DisplayError, DisplayGroupId, DisplayIssue, DisplayLimits, NaturalDisplay,
};
use voxel::Lookup;
use world_state::{ContextStatus, WorldRun};

use super::fixtures::{await_mesh, budget, count, key, limits, pool, record, run, view};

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
            .payload()
            .unwrap()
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

// 移交关闭凭证时不释放缓存；池内拒收仍保留同一份待退役的所有权。
#[test]
fn display_cache_survives_handoff_until_shutdown_finishes_outside_the_pool() {
    let shared = pool();
    let mut display = NaturalDisplay::new(run(), Arc::clone(&shared), limits());
    let full = view(run(), Some(16), 0, 1, true, 0);
    let cached_view = Arc::downgrade(&full);
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], full)
        .unwrap();
    await_mesh(&mut display, key(0));
    let cached_mesh = Arc::downgrade(record(&display, key(0)).payload().unwrap());

    let receipt = display.shutdown();
    assert!(cached_view.upgrade().is_some());
    assert!(cached_mesh.upgrade().is_some());
    let receipt = shared.install(move || receipt.wait()).unwrap_err();
    assert!(cached_view.upgrade().is_some());
    assert!(cached_mesh.upgrade().is_some());
    assert!(receipt.wait().unwrap().fault.is_none());
    assert!(cached_view.upgrade().is_none());
    assert!(cached_mesh.upgrade().is_none());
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
            .payload()
            .unwrap()
            .mesh()
            .surface()
            .unwrap()
            .geometry()
            .indices()
            .is_empty()
    );
    assert!(
        current
            .payload()
            .unwrap()
            .mesh()
            .sources()
            .matches(|key| full.snapshot(key))
    );
    assert_eq!(
        current
            .payload()
            .unwrap()
            .mesh()
            .surface()
            .unwrap()
            .geometry()
            .key(),
        key(0)
    );
    assert_eq!(current.payload().unwrap().mesh().sources().run_id(), run());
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
            .payload()
            .unwrap()
            .mesh()
            .sources()
            .context_status(|key| latest.snapshot(key)),
        ContextStatus::Compatible
    );
    assert!(
        !first
            .payload()
            .unwrap()
            .mesh()
            .sources()
            .matches(|key| latest.snapshot(key))
    );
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
            .payload()
            .unwrap()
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
            .payload()
            .unwrap()
            .mesh()
            .sources()
            .matches(|key| redefined.snapshot(key))
    );
    assert!(
        !held
            .payload()
            .unwrap()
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
            .payload()
            .unwrap()
            .mesh()
            .surface()
            .unwrap()
            .geometry()
            .indices()
            .is_empty()
    );
    assert!(
        !held
            .payload()
            .unwrap()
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
            .payload()
            .unwrap()
            .mesh()
            .surface()
            .unwrap()
            .geometry()
            .indices()
            .is_empty()
    );
}
