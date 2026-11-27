use std::{
    collections::VecDeque,
    hint::black_box,
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
    time::{Duration, Instant},
};

use space::{ChunkKey, SpaceId};

use crate::{
    DisplayBudget, DisplayError, DisplayGroupId, NaturalView,
    display::{
        group::{EntryContribution, WorkState},
        record::DisplayTicket,
        state::InFlight,
        tests::{
            harness::{
                accounting_work_states, advance_wait_step, assert_index, assert_wait_guard, owner,
                recompute_stats,
            },
            support::{confirmed, record},
        },
    },
};

// 每种工作状态与有无旧显示的组合，统计和槽位始终等于权威目录的完整重算。
#[test]
fn incremental_contributions_match_every_work_state_and_display_combination() {
    let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let other = root.checked_offset([1, 0, 0]).unwrap();
    let first = DisplayGroupId(0);
    let second = DisplayGroupId(1);
    let view = confirmed(&[root, other], 1);
    let old = record(NaturalView::RawCubes, false);
    let mut display = owner();
    display
        .set_targets(first, root, &[root], Arc::clone(&view))
        .unwrap();
    assert_index(&display);
    display
        .set_targets(second, other, &[other], Arc::clone(&view))
        .unwrap();
    assert_index(&display);
    display.update_entry(other, |entry, _| {
        entry.displayed = Some(old.clone());
        entry.work = WorkState::Fresh;
    });
    assert_index(&display);
    for installed in [None, Some(old.clone())] {
        for work in accounting_work_states(root, other, &old) {
            display.update_entry(root, |entry, _| {
                entry.work = work;
                entry.displayed = installed.clone();
            });
            assert_index(&display);
        }
    }
    let before = display.stats();
    assert!(
        display
            .set_targets(first, root, &[root, root], Arc::clone(&view))
            .is_err()
    );
    assert_eq!(display.stats(), before);
    assert_index(&display);
    assert!(
        display
            .set_targets(first, root, &[other], Arc::clone(&view))
            .is_err()
    );
    assert_eq!(display.stats(), before);
    assert_index(&display);
    display
        .set_targets(first, other, &[root], Arc::clone(&view))
        .unwrap();
    assert_index(&display);
    display.remove_group(first).unwrap();
    assert_index(&display);
    display.set_targets(second, root, &[], view).unwrap();
    assert_index(&display);
    assert_eq!(display.output_usage(), (0, 0));
}

// 物理输入只由票号接纳和消费计费，未知或重复消费保持总量，故障冻结仍保留剩余费用。
#[test]
fn physical_input_contributions_are_released_once_per_ticket() {
    let mut display = owner();
    let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let first = DisplayTicket(NonZeroU64::MIN);
    let second = DisplayTicket(NonZeroU64::new(2).unwrap());
    let unknown = DisplayTicket(NonZeroU64::new(3).unwrap());
    for (ticket, bytes) in [(first, 20), (second, 30)] {
        display.insert_in_flight(
            ticket,
            InFlight {
                key: root,
                mode: display.mode(),
                input_bytes: bytes,
                speculative: false,
            },
        );
        assert_index(&display);
    }
    assert_eq!(display.stats().input_bytes, 50);
    assert!(display.remove_in_flight(unknown).is_none());
    assert_index(&display);
    assert_eq!(display.remove_in_flight(first).unwrap().input_bytes, 20);
    assert_index(&display);
    assert!(display.remove_in_flight(first).is_none());
    assert_index(&display);
    display.fault = Some(DisplayError::TicketExhausted);
    assert!(
        display
            .advance(DisplayBudget {
                results: 1,
                requests: 1
            })
            .is_err()
    );
    assert_eq!(display.stats().input_bytes, 30);
    assert_index(&display);
    assert_eq!(display.remove_in_flight(second).unwrap().input_bytes, 30);
    assert_index(&display);
}

// 目标移除、重订阅和换模式只撤逻辑槽位，真实旧任务的费用在迟到回报消费时释放。
#[test]
fn target_and_mode_changes_keep_physical_input_until_late_report() {
    let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let other = root.checked_offset([10, 0, 0]).unwrap();
    let keys: Vec<_> = (-1..=1)
        .flat_map(|z| {
            (-1..=1)
                .flat_map(move |y| (-1..=1).map(move |x| root.checked_offset([x, y, z]).unwrap()))
        })
        .collect();
    let view = confirmed(&keys, 1);
    let mut display = owner();
    let group = DisplayGroupId(0);
    display
        .set_targets(group, root, &[root], Arc::clone(&view))
        .unwrap();
    assert_index(&display);
    display.update_entry(root, |entry, _| {
        entry.displayed = Some(record(NaturalView::RawCubes, false));
    });
    assert_index(&display);
    display
        .advance(DisplayBudget {
            results: 0,
            requests: 1,
        })
        .unwrap();
    assert_index(&display);
    assert_eq!(display.output_usage().0, 1);
    let bytes = display.stats().input_bytes;
    assert!(bytes > 0);
    display
        .set_targets(group, other, &[other], Arc::clone(&view))
        .unwrap();
    assert_index(&display);
    assert_eq!(display.output_usage(), (0, 0));
    assert_eq!(display.stats().input_bytes, bytes);
    display.set_mode(NaturalView::RawCubes).unwrap();
    assert_index(&display);
    display.remove_group(group).unwrap();
    assert_index(&display);
    display.set_targets(group, root, &[root], view).unwrap();
    assert_index(&display);
    assert_eq!(display.stats().input_bytes, bytes);
    let timeout = Duration::from_secs(10);
    let started = Instant::now();
    let site = "target_and_mode_changes_keep_physical_input_until_late_report";
    let mut stale = 0;
    let mut history = VecDeque::with_capacity(8);
    while display.stats().in_flight != 0 {
        let progress = advance_wait_step(&mut display, root, site, started, &history);
        stale += progress.stale;
        assert_index(&display);
        assert_wait_guard(&display, root, site, started, timeout, &mut history);
        std::thread::yield_now();
    }
    assert_eq!(stale, 1);
    assert_eq!(display.stats().input_bytes, 0);
    assert_eq!(display.output_usage(), (0, 0));
}

// 在固定目录上重复比较统计读取与完整重算，构造和验证均放在计时区间外。
#[test]
#[ignore = "使用优化构建单独采集局部统计成本"]
fn incremental_accounting_local_measurement() {
    let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let record = record(NaturalView::RawCubes, false);
    for targets in [8, 4913] {
        let keys: Vec<_> = (0..targets)
            .map(|x| root.checked_offset([i64::from(x), 0, 0]).unwrap())
            .collect();
        let mut display = owner();
        display.limits.max_targets = NonZeroUsize::new(keys.len()).unwrap();
        display
            .set_targets(DisplayGroupId(0), root, &keys, confirmed(&[root], 1))
            .unwrap();
        for &key in &keys {
            display.update_entry(key, |entry, _| {
                entry.displayed = Some(record.clone());
                entry.work = WorkState::Fresh;
            });
        }
        display.insert_in_flight(
            DisplayTicket(NonZeroU64::MIN),
            InFlight {
                key: root,
                mode: display.mode(),
                input_bytes: 1234,
                speculative: false,
            },
        );
        assert_index(&display);
        for sample in 0..7 {
            let start = Instant::now();
            for _ in 0..1_000_000 {
                black_box(black_box(&display).stats());
                black_box(black_box(&display).output_usage());
                black_box(black_box(&display).input_bytes());
            }
            let incremental = start.elapsed().as_secs_f64() * 1000.0;
            let start = Instant::now();
            for _ in 0..1000 {
                black_box(recompute_stats(black_box(&display)));
            }
            let full = start.elapsed().as_secs_f64() * 1_000_000.0;
            eprintln!(
                "accounting targets={targets} physical_tasks=1 sample={sample} incremental_ns={incremental:.2} full_stats_ns={full:.2} fixed_summary_bytes={}",
                size_of::<EntryContribution>() + size_of::<usize>()
            );
        }
    }
}
