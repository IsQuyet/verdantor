use std::{
    collections::VecDeque,
    hint::black_box,
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
    time::{Duration, Instant},
};

use space::{ChunkKey, SpaceId};

use crate::{
    DisplayBudget, DisplayGroupId, DisplayIssue, NaturalView,
    display::{
        group::WorkState,
        record::DisplayTicket,
        state::{InFlight, ReadyTarget},
        tests::{
            harness::{assert_index, assert_wait_guard, owner},
            support::{confirmed, record},
        },
    },
};

// 已收齐回报的状态优先于执行护栏，调度暂停不会改变完成事实。
#[test]
fn completed_reports_pass_even_after_the_guard_expires() {
    let display = owner();
    let timeout = Duration::from_secs(10);
    let started = Instant::now().checked_sub(timeout * 2).unwrap();
    assert_wait_guard(
        &display,
        ChunkKey::new(SpaceId(1), [0; 3]).unwrap(),
        "completed_reports",
        started,
        timeout,
        &mut VecDeque::new(),
    );
}

// Missing 与临时输入不足都消耗前 B 项尝试，跨组排序在中心重绑定后立即精确更新。
#[test]
fn ready_snapshot_preserves_attempt_budget_and_rebinds_group_priority() {
    let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let middle = root.checked_offset([10, 0, 0]).unwrap();
    let far = root.checked_offset([20, 0, 0]).unwrap();
    let keys: Vec<_> = (-1..=1)
        .flat_map(|z| {
            (-1..=1)
                .flat_map(move |y| (-1..=1).map(move |x| far.checked_offset([x, y, z]).unwrap()))
        })
        .collect();
    let missing = confirmed(&[root], 1);
    let mut display = owner();
    display
        .set_targets(
            DisplayGroupId(0),
            root,
            &[root, middle],
            Arc::clone(&missing),
        )
        .unwrap();
    display
        .set_targets(DisplayGroupId(1), far, &[far], confirmed(&keys, 1))
        .unwrap();
    assert_index(&display);
    let ticket = DisplayTicket(NonZeroU64::MIN);
    display.insert_in_flight(
        ticket,
        InFlight {
            key: root,
            mode: display.mode(),
            input_bytes: display.limits.max_input_bytes.get(),
            speculative: false,
        },
    );
    let progress = display
        .advance(DisplayBudget {
            results: 0,
            requests: 2,
        })
        .unwrap();
    assert_eq!(progress.submitted, 0);
    assert_eq!(display.dispatch_attempts, [root, far]);
    assert_eq!(display.stats().waiting, 1);
    assert!(matches!(display.cache.entries[&far].work, WorkState::Idle));
    assert!(matches!(
        display.cache.entries[&middle].work,
        WorkState::Idle
    ));
    assert_index(&display);
    display
        .set_targets(DisplayGroupId(0), middle, &[root, middle], missing)
        .unwrap();
    assert_index(&display);
    display.dispatch_attempts.clear();
    display
        .advance(DisplayBudget {
            results: 0,
            requests: 2,
        })
        .unwrap();
    assert_eq!(display.dispatch_attempts, [middle, far]);
    assert!(matches!(display.cache.entries[&root].work, WorkState::Idle));
    assert_index(&display);
    display.remove_in_flight(ticket).unwrap();
    display.set_mode(NaturalView::RawCubes).unwrap();
    assert_index(&display);
    display.remove_group(DisplayGroupId(0)).unwrap();
    assert_index(&display);
}

// 容量增减刷新全部相关 issue，聚合容量相同时只复核 required 或旧显示费用变化的目标。
#[test]
fn capacity_retries_follow_usage_and_local_conditions_without_idle_scans() {
    let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let keys: Vec<_> = (0..4)
        .map(|x| root.checked_offset([x, 0, 0]).unwrap())
        .collect();
    let old = record(NaturalView::RawCubes, false);
    let bytes = old.memory_usage().total_bytes();
    let mut display = owner();
    display.limits.max_mesh_bytes = NonZeroUsize::new(bytes * 3).unwrap();
    display
        .set_targets(DisplayGroupId(0), root, &keys, confirmed(&keys, 1))
        .unwrap();
    display.update_entry(keys[2], |entry, _| entry.displayed = Some(old.clone()));
    for &key in &keys[..2] {
        display.update_entry(key, |entry, _| {
            entry.work = WorkState::BlockedMesh {
                sources: old.shared_sources(),
                speculative: false,
                required: Some(bytes * 4),
                issue: DisplayIssue::MeshCount,
            }
        });
    }
    display.update_entry(keys[3], |entry, _| {
        entry.work = WorkState::BlockedMesh {
            sources: old.shared_sources(),
            speculative: false,
            required: Some(bytes * 4),
            issue: DisplayIssue::BuildBytes {
                required: bytes * 4,
                limit: bytes * 3,
            },
        }
    });
    assert_index(&display);
    display.retry_capacity();
    assert_eq!(display.capacity_checks, 2);
    assert_eq!(
        display.issue(root),
        Some(DisplayIssue::MeshBytes {
            required: bytes * 4,
            available: bytes * 2
        })
    );
    display.retry_capacity();
    assert_eq!(display.capacity_checks, 2);
    display.update_entry(root, |entry, _| {
        if let WorkState::BlockedMesh { required, .. } = &mut entry.work {
            *required = Some(bytes * 5);
        }
    });
    display.retry_capacity();
    assert_eq!(display.capacity_checks, 3);
    display.update_entry(keys[2], |entry, _| entry.displayed = None);
    display.update_entry(root, |entry, _| entry.displayed = Some(old.clone()));
    display.retry_capacity();
    assert_eq!(display.capacity_checks, 4);
    assert_eq!(
        display.issue(root),
        Some(DisplayIssue::MeshBytes {
            required: bytes * 5,
            available: bytes * 3
        })
    );
    display.update_entry(keys[2], |entry, _| entry.displayed = Some(old.clone()));
    display.retry_capacity();
    assert_eq!(display.capacity_checks, 6);
    assert_eq!(
        display.issue(root),
        Some(DisplayIssue::MeshBytes {
            required: bytes * 5,
            available: bytes * 2
        })
    );
    display.update_entry(keys[2], |entry, _| entry.displayed = None);
    display.retry_capacity();
    assert_eq!(display.capacity_checks, 8);
    assert_eq!(
        display.issue(root),
        Some(DisplayIssue::MeshBytes {
            required: bytes * 5,
            available: bytes * 3
        })
    );
    display.retry_capacity();
    assert_eq!(display.capacity_checks, 8);
    assert_index(&display);
}

// 无变化且没有 Idle 的推进保持零容量复核，目录增大不增加候选扫描工作。
#[test]
#[ignore = "使用优化构建单独采集稳定调度成本"]
fn indexed_scheduling_local_measurement() {
    let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let old = record(NaturalView::RawCubes, false);
    for count in [8, 4913] {
        let keys: Vec<_> = (0..count)
            .map(|x| root.checked_offset([i64::from(x), 0, 0]).unwrap())
            .collect();
        let mut display = owner();
        display.limits.max_targets = NonZeroUsize::new(keys.len()).unwrap();
        display
            .set_targets(DisplayGroupId(0), root, &keys, confirmed(&[root], 1))
            .unwrap();
        for (i, &key) in keys.iter().enumerate() {
            display.update_entry(key, |entry, _| {
                entry.displayed = Some(old.clone());
                entry.work = if i % 4 == 0 {
                    WorkState::BlockedMesh {
                        sources: old.shared_sources(),
                        speculative: false,
                        required: Some(usize::MAX),
                        issue: DisplayIssue::MeshCount,
                    }
                } else {
                    WorkState::Fresh
                };
            });
        }
        display.retry_capacity();
        assert_index(&display);
        let checks = display.capacity_checks;
        for sample in 0..7 {
            let start = Instant::now();
            for _ in 0..100_000 {
                black_box(
                    black_box(&mut display)
                        .advance(DisplayBudget {
                            results: 0,
                            requests: 4,
                        })
                        .unwrap(),
                );
            }
            let indexed = start.elapsed().as_secs_f64() * 10_000.0;
            let start = Instant::now();
            for _ in 0..1000 {
                black_box(
                    black_box(&display)
                        .cache
                        .entries
                        .values()
                        .filter(|entry| matches!(entry.work, WorkState::Idle))
                        .count(),
                );
            }
            let scan = start.elapsed().as_secs_f64() * 1_000_000.0;
            eprintln!(
                "scheduling targets={count} sample={sample} unchanged_advance_ns={indexed:.2} full_idle_scan_ns={scan:.2} ready={} capacity_blocked={} blocked_capacity={} dirty_capacity={} ready_item_bytes={}",
                display.cache.ready.len(),
                display.cache.capacity_blocked.len(),
                display.cache.capacity_blocked.capacity(),
                display.cache.capacity_dirty.capacity(),
                size_of::<ReadyTarget>()
            );
        }
        assert_eq!(display.capacity_checks, checks);
        assert!(display.dispatch_attempts.is_empty());
    }
}
