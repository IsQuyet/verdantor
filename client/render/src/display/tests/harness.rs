use std::{
    collections::{HashMap, HashSet, VecDeque},
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
    time::{Duration, Instant},
};

use space::ChunkKey;
use world_state::{RunEpoch, WorldId, WorldRun};

use crate::{
    DisplayBudget, DisplayIssue, DisplayLimits, DisplayProgress, DisplayRecord, DisplayStats,
    NaturalDisplay,
    display::{group::WorkState, record::DisplayTicket},
};

pub(super) fn owner() -> NaturalDisplay {
    let count = |value| NonZeroUsize::new(value).unwrap();
    NaturalDisplay::new(
        WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: RunEpoch::FIRST,
        },
        Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap(),
        ),
        DisplayLimits {
            max_targets: count(8),
            max_in_flight: count(1),
            max_input_bytes: count(8_000_000),
            max_meshes: count(8),
            max_mesh_bytes: count(8_000_000),
            max_build_bytes: count(8_000_000),
        },
    )
}

pub(super) fn recompute_stats(display: &NaturalDisplay) -> DisplayStats {
    DisplayStats {
        targets: display.cache.entries.len(),
        in_flight: display.cache.in_flight.len(),
        meshes: display
            .cache
            .entries
            .values()
            .filter(|entry| entry.displayed.is_some())
            .count(),
        input_bytes: display
            .cache
            .in_flight
            .values()
            .map(|task| task.input_bytes)
            .sum(),
        mesh_bytes: display
            .cache
            .entries
            .values()
            .filter_map(|entry| entry.displayed.as_ref())
            .map(|record| record.memory_usage().total_bytes())
            .sum(),
        waiting: display
            .cache
            .entries
            .values()
            .filter(|entry| matches!(entry.work, WorkState::Waiting { .. }))
            .count(),
        blocked: display
            .cache
            .entries
            .values()
            .filter(|entry| {
                matches!(
                    entry.work,
                    WorkState::BlockedInput { .. } | WorkState::BlockedMesh { .. }
                )
            })
            .count(),
    }
}

pub(super) fn assert_index(display: &NaturalDisplay) {
    let expected = recompute_stats(display);
    assert_eq!(display.stats(), expected);
    let slots = display
        .cache
        .entries
        .values()
        .filter(|entry| {
            entry.displayed.is_some() || matches!(entry.work, WorkState::Loading { .. })
        })
        .count();
    assert_eq!(display.output_usage(), (slots, expected.mesh_bytes));
    let mut expected_ready: Vec<_> = display
        .cache
        .entries
        .iter()
        .filter(|(_, entry)| matches!(entry.work, WorkState::Idle))
        .map(|(&key, _)| (display.priority(key), key))
        .collect();
    expected_ready.sort_unstable_by_key(|(priority, _)| *priority);
    let actual_ready: Vec<_> = display
        .cache
        .ready
        .iter()
        .map(|target| (target.priority(), target.key))
        .collect();
    assert_eq!(actual_ready, expected_ready);
    let expected_blocked: HashSet<_> = display
        .cache
        .entries
        .iter()
        .filter_map(|(&key, entry)| {
            matches!(entry.work, WorkState::BlockedMesh { issue, .. }
            if !matches!(issue, DisplayIssue::BuildBytes { .. }))
            .then_some(key)
        })
        .collect();
    assert_eq!(display.cache.capacity_blocked, expected_blocked);
    assert!(display.cache.capacity_dirty.is_subset(&expected_blocked));
    for (&id, group) in &display.cache.groups {
        assert!(!group.keys.is_empty());
        let mut expected: HashMap<ChunkKey, HashSet<ChunkKey>> = HashMap::new();
        for &target in &group.keys {
            let entry = &display.cache.entries[&target];
            assert_eq!(entry.group, id);
            for source in entry.dependencies() {
                expected.entry(source).or_default().insert(target);
            }
        }
        assert_eq!(group.dependents, expected);
    }
    assert!(display.cache.groups.len() <= display.cache.entries.len());
    assert!(display.cache.entries.len() <= display.limits.max_targets.get());
}

pub(super) fn advance_wait_step(
    display: &mut NaturalDisplay,
    key: ChunkKey,
    site: &str,
    started: Instant,
    history: &VecDeque<(Duration, String)>,
) -> DisplayProgress {
    display
        .advance(DisplayBudget {
            results: 1,
            requests: 0,
        })
        .unwrap_or_else(|error| {
            panic!(
                "等待显示回报时推进失败：site={site}, target={key:?}, elapsed={:?}, stats={:?}, issue={:?}, fault={:?}, error={error:?}, history={history:?}",
                started.elapsed(),
                display.stats(),
                display.issue(key),
                display.fault(),
            )
        })
}

#[track_caller]
pub(super) fn assert_wait_guard(
    display: &NaturalDisplay,
    key: ChunkKey,
    site: &str,
    started: Instant,
    timeout: Duration,
    history: &mut VecDeque<(Duration, String)>,
) {
    let elapsed = started.elapsed();
    assert!(
        display.fault().is_none(),
        "显示域已故障：site={site}, caller={}, target={key:?}, elapsed={elapsed:?}, fault={:?}, history={history:?}",
        std::panic::Location::caller(),
        display.fault(),
    );
    if display.stats().in_flight == 0 {
        return;
    }
    assert!(
        elapsed < timeout,
        "显示回报未及时完成：site={site}, caller={}, target={key:?}, elapsed={elapsed:?}, timeout={timeout:?}, stats={:?}, issue={:?}, history={history:?}",
        std::panic::Location::caller(),
        display.stats(),
        display.issue(key),
    );
    if history
        .back()
        .is_none_or(|(at, _)| elapsed.saturating_sub(*at) >= timeout / 8)
    {
        if history.len() == 8 {
            history.pop_front();
        }
        history.push_back((
            elapsed,
            format!(
                "stats={:?}, issue={:?}",
                display.stats(),
                display.issue(key),
            ),
        ));
    }
}

pub(super) fn accounting_work_states(
    root: ChunkKey,
    other: ChunkKey,
    old: &DisplayRecord,
) -> [WorkState; 8] {
    [
        WorkState::Idle,
        WorkState::Fresh,
        WorkState::Loading {
            ticket: DisplayTicket(NonZeroU64::MIN),
            keys: HashSet::from([root]),
        },
        WorkState::Waiting {
            key: other,
            keys: HashSet::from([root, other]),
        },
        WorkState::BlockedInput {
            keys: HashSet::from([root]),
            issue: DisplayIssue::InputBytes {
                required: None,
                limit: 1,
            },
        },
        WorkState::BlockedMesh {
            sources: old.shared_sources(),
            speculative: false,
            required: None,
            issue: DisplayIssue::MeshCount,
        },
        WorkState::BlockedMesh {
            sources: old.shared_sources(),
            speculative: false,
            required: Some(20),
            issue: DisplayIssue::MeshBytes {
                required: 20,
                available: 10,
            },
        },
        WorkState::BlockedMesh {
            sources: old.shared_sources(),
            speculative: false,
            required: Some(20),
            issue: DisplayIssue::BuildBytes {
                required: 20,
                limit: 10,
            },
        },
    ]
}
