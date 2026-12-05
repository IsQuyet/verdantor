use std::{
    collections::{HashSet, VecDeque},
    num::NonZeroUsize,
    sync::Arc,
    time::{Duration, Instant},
};

use content::ContentChunk;
use replica::ViewChangeScope;
use space::{ChunkKey, SpaceId};
use voxel::{ChunkData, Lookup, VoxelSample};
use world_state::{ChunkSnapshot, ContextStatus, GenerationId};

use crate::{
    DisplayBudget, DisplayGroupId, DisplayIssue, NaturalView,
    display::{
        group::WorkState,
        tests::{
            harness::{advance_wait_step, assert_index, assert_wait_guard, owner},
            support::{confirmed, confirmed_snapshots, record, record_sample_data},
        },
    },
    task::MeshTask,
};

// 无关来源与纯切点都不执行 refresh，多来源候选命中只复核同一目标一次。
#[test]
fn indexed_changes_skip_unrelated_keys_and_deduplicate_refreshes() {
    let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let keys: Vec<_> = (-1..=1)
        .flat_map(|z| {
            (-1..=1)
                .flat_map(move |y| (-1..=1).map(move |x| root.checked_offset([x, y, z]).unwrap()))
        })
        .collect();
    let first = confirmed(&keys, 1);
    let latest = confirmed(&keys, 1);
    let mut display = owner();
    display
        .set_targets(DisplayGroupId(0), root, &[root], first)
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
    assert_index(&display);
    let before = display.refresh_count;
    display
        .apply_view_changes(
            DisplayGroupId(0),
            &latest,
            &ViewChangeScope::Keys([root.checked_offset([10, 0, 0]).unwrap()].into()),
        )
        .unwrap();
    assert_eq!(display.refresh_count, before);
    display
        .apply_view_changes(
            DisplayGroupId(0),
            &latest,
            &ViewChangeScope::Keys(HashSet::new()),
        )
        .unwrap();
    assert_eq!(display.refresh_count, before);
    assert!(Arc::ptr_eq(
        display.cache.groups[&DisplayGroupId(0)].view.confirmed(),
        &latest
    ));
    display
        .apply_view_changes(
            DisplayGroupId(0),
            &latest,
            &ViewChangeScope::Keys(keys.iter().copied().collect()),
        )
        .unwrap();
    assert_eq!(display.refresh_count, before + 1);
    assert_index(&display);
    display.remove_group(DisplayGroupId(0)).unwrap();
    assert!(display.cache.groups.is_empty());
    assert!(display.cache.entries.is_empty());
    assert_eq!(display.stats().in_flight, 1);
}

// 旧显示来源与正在等待的新输入保持并集，旧独有来源变化仍可撤下显示。
#[test]
fn index_keeps_old_display_sources_and_current_work_until_they_retire() {
    let mut display = owner();
    let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let record = record(NaturalView::RawCubes, true);
    let old_sources: HashSet<_> = record.sources().chunk_keys().collect();
    let run = display.run;
    let content = Arc::clone(record.sources().content());
    let original = |key| {
        ChunkSnapshot::baseline(
            run,
            key,
            GenerationId::from_hash(blake3::hash(b"memory-breakdown")),
            ContentChunk::new(Arc::clone(&content), ChunkData::uniform(VoxelSample::AIR)).unwrap(),
        )
    };
    let current = confirmed_snapshots(&[original(root)]);
    display
        .set_targets(DisplayGroupId(0), root, &[root], current)
        .unwrap();
    display.update_entry(root, |entry, _| entry.displayed = Some(record.clone()));
    display
        .advance(DisplayBudget {
            results: 0,
            requests: 1,
        })
        .unwrap();
    let WorkState::Waiting { key: missing, keys } = &display.cache.entries[&root].work else {
        panic!("新输入缺失应等待");
    };
    let missing = *missing;
    let work = keys.clone();
    let old_only = old_sources.difference(&work).copied().next().unwrap();
    let expected: HashSet<_> = old_sources.union(&work).copied().collect();
    assert_eq!(display.cache.entries[&root].dependencies(), expected);
    assert_index(&display);
    let mut snapshots: Vec<_> = old_sources.iter().copied().map(original).collect();
    let initial = confirmed_snapshots(&snapshots);
    assert_eq!(
        record.sources().context_status(|key| initial.snapshot(key)),
        ContextStatus::Compatible
    );
    let snapshot = snapshots
        .iter_mut()
        .find(|snapshot| snapshot.key() == old_only)
        .unwrap();
    *snapshot = ChunkSnapshot::baseline(
        snapshot.changed_at().run(),
        old_only,
        GenerationId::from_hash(blake3::hash(b"changed-only-old-source")),
        snapshot.data().clone(),
    );
    let changed = confirmed_snapshots(&snapshots);
    display
        .apply_view_changes(
            DisplayGroupId(0),
            &changed,
            &ViewChangeScope::Keys([old_only].into()),
        )
        .unwrap();
    assert!(display.cache.entries[&root].displayed.is_none());
    assert!(matches!(display.cache.entries[&root].work, WorkState::Idle));
    assert_index(&display);
    assert!(
        display.cache.groups[&DisplayGroupId(0)]
            .dependents
            .is_empty()
    );
    assert_ne!(missing, root);
}

// 预测覆盖退出后，即使正式来源占用同一序号，也要依据实际 Brick 载荷撤下旧网格。
#[test]
fn speculative_mesh_retires_when_its_numbers_collide_with_confirmed_sources() {
    let mut display = owner();
    let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let mut old = record(NaturalView::RawCubes, true);
    old.speculative = true;
    let snapshots: Vec<_> = old
        .sources()
        .chunk_keys()
        .map(|key| {
            ChunkSnapshot::baseline(
                display.run,
                key,
                GenerationId::from_hash(blake3::hash(b"memory-breakdown")),
                ContentChunk::new(
                    Arc::clone(old.sources().content()),
                    ChunkData::uniform(VoxelSample::AIR),
                )
                .unwrap(),
            )
        })
        .collect();
    let current = confirmed_snapshots(&snapshots);
    assert!(old.sources().matches(|key| current.snapshot(key)));
    let group = DisplayGroupId(0);
    display
        .set_targets(group, root, &[root], Arc::clone(&current))
        .unwrap();
    display.update_entry(root, |entry, _| entry.displayed = Some(old));
    display
        .apply_view_changes(group, &current, &ViewChangeScope::Reset)
        .unwrap();
    assert!(matches!(display.displayed(root), Lookup::NotResident));
    assert!(matches!(display.cache.entries[&root].work, WorkState::Idle));
    assert_index(&display);
}

// 确认载荷独立分配混合 Brick 时，实读样本一致即可更新来源，不换票号或网格。
#[test]
fn equal_mixed_bricks_rebind_speculative_mesh_without_replacing_it() {
    let mut display = owner();
    let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let mut old = record(NaturalView::RawCubes, true);
    old.speculative = true;
    let snapshots: Vec<_> = old
        .sources()
        .chunk_keys()
        .map(|key| {
            let content = old.sources().content();
            ChunkSnapshot::baseline(
                display.run,
                key,
                GenerationId::from_hash(blake3::hash(b"memory-breakdown")),
                ContentChunk::new(
                    Arc::clone(content),
                    record_sample_data(content, key == root),
                )
                .unwrap(),
            )
        })
        .collect();
    let confirmed = confirmed_snapshots(&snapshots);
    assert!(!old.sources().matches_payload(|key| confirmed.snapshot(key)));
    let group = DisplayGroupId(0);
    let retained = old.clone();
    display
        .set_targets(group, root, &[root], Arc::clone(&confirmed))
        .unwrap();
    display.update_entry(root, |entry, _| entry.displayed = Some(old));
    display
        .apply_view_changes(group, &confirmed, &ViewChangeScope::Reset)
        .unwrap();
    let Lookup::Known(current) = display.displayed(root) else {
        panic!("应继续持有原网格");
    };
    assert_eq!(current.ticket(), retained.ticket());
    assert!(Arc::ptr_eq(
        current.payload().unwrap(),
        retained.payload().unwrap()
    ));
    assert!(!current.speculative);
    assert!(
        current
            .sources()
            .matches_payload(|key| confirmed.snapshot(key))
    );
    assert_eq!(
        current.memory_breakdown().memory_usage(),
        current.memory_usage()
    );
    assert_index(&display);
}

// 空切点先安装同一 Arc 后，Reset 或补交相关 Keys 仍履行缺失重试义务。
#[test]
fn reset_and_same_arc_obligations_wake_waiting_inputs() {
    let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    for reset in [false, true] {
        let mut display = owner();
        let initial = confirmed(&[root], 1);
        display
            .set_targets(DisplayGroupId(0), root, &[root], initial)
            .unwrap();
        display
            .advance(DisplayBudget {
                results: 0,
                requests: 1,
            })
            .unwrap();
        let Some(DisplayIssue::MissingInput { key: missing }) = display.issue(root) else {
            panic!("应缺失边带");
        };
        let latest = confirmed(&[root, missing], 1);
        display
            .apply_view_changes(
                DisplayGroupId(0),
                &latest,
                &ViewChangeScope::Keys(HashSet::new()),
            )
            .unwrap();
        assert_eq!(display.stats().waiting, 1);
        let scope = if reset {
            ViewChangeScope::Reset
        } else {
            ViewChangeScope::Keys([missing].into())
        };
        display
            .apply_view_changes(DisplayGroupId(0), &latest, &scope)
            .unwrap();
        assert_eq!(display.stats().waiting, 0);
        display
            .advance(DisplayBudget {
                results: 0,
                requests: 1,
            })
            .unwrap();
        assert!(
            matches!(display.issue(root), Some(DisplayIssue::MissingInput { key }) if key != missing)
        );
        assert_index(&display);
    }
}

// gather 的完整轨迹用于输入阻塞和在途，完成后收敛为实际 manifest；模式切换清空贡献。
#[test]
fn work_index_tracks_gather_then_actual_sources_and_clears_on_mode_change() {
    let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let keys: Vec<_> = (-1..=1)
        .flat_map(|z| {
            (-1..=1)
                .flat_map(move |y| (-1..=1).map(move |x| root.checked_offset([x, y, z]).unwrap()))
        })
        .collect();
    let view = confirmed(&keys, 1);
    let mut requested = HashSet::new();
    let _input = MeshTask::gather(root, NaturalView::default(), usize::MAX, |key| {
        requested.insert(key);
        match view.snapshot(key) {
            Lookup::Known(snapshot) => Lookup::Known(snapshot.clone()),
            Lookup::NotResident => Lookup::NotResident,
        }
    })
    .unwrap();
    let mut display = owner();
    display.limits.max_input_bytes = NonZeroUsize::MIN;
    display
        .set_targets(DisplayGroupId(0), root, &[root], Arc::clone(&view))
        .unwrap();
    display
        .advance(DisplayBudget {
            results: 0,
            requests: 1,
        })
        .unwrap();
    let WorkState::BlockedInput { keys: blocked, .. } = &display.cache.entries[&root].work else {
        panic!("输入预算必须阻塞");
    };
    assert_eq!(blocked, &requested);
    assert_index(&display);
    display.limits.max_input_bytes = NonZeroUsize::new(8_000_000).unwrap();
    display
        .apply_view_changes(
            DisplayGroupId(0),
            &view,
            &ViewChangeScope::Keys([root].into()),
        )
        .unwrap();
    display
        .advance(DisplayBudget {
            results: 0,
            requests: 1,
        })
        .unwrap();
    let WorkState::Loading { keys: loading, .. } = &display.cache.entries[&root].work else {
        panic!("必须提交物理任务");
    };
    assert_eq!(loading, &requested);
    assert_index(&display);
    let timeout = Duration::from_secs(10);
    let started = Instant::now();
    let site = "work_index_tracks_gather_then_actual_sources_and_clears_on_mode_change";
    let mut history = VecDeque::with_capacity(8);
    while display.stats().in_flight != 0 {
        advance_wait_step(&mut display, root, site, started, &history);
        assert_index(&display);
        assert_wait_guard(&display, root, site, started, timeout, &mut history);
        std::thread::yield_now();
    }
    assert!(matches!(
        display.cache.entries[&root].work,
        WorkState::Fresh
    ));
    let actual = display.cache.entries[&root]
        .displayed
        .as_ref()
        .unwrap()
        .sources()
        .chunk_keys()
        .collect();
    assert_eq!(display.cache.entries[&root].dependencies(), actual);
    assert_index(&display);
    display.set_mode(NaturalView::RawCubes).unwrap();
    assert!(
        display.cache.groups[&DisplayGroupId(0)]
            .dependents
            .is_empty()
    );
    assert_index(&display);
    display
        .set_targets(DisplayGroupId(0), root, &[], view)
        .unwrap();
    assert!(display.cache.groups.is_empty());
}

// 已知容量阻塞的工作贡献来自其 sources，容量唤醒回到 Idle 后同步移除旧贡献。
#[test]
fn blocked_mesh_dependencies_retire_when_capacity_wakes_the_target() {
    let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let view = confirmed(&[root], 1);
    let record = record(NaturalView::RawCubes, false);
    let sources = record.shared_sources();
    let expected: HashSet<_> = sources.chunk_keys().collect();
    let mut display = owner();
    display
        .set_targets(DisplayGroupId(0), root, &[root], view)
        .unwrap();
    display.update_entry(root, |entry, _| {
        entry.work = WorkState::BlockedMesh {
            sources,
            speculative: false,
            required: Some(1),
            issue: DisplayIssue::MeshCount,
        }
    });
    assert_eq!(display.cache.entries[&root].dependencies(), expected);
    assert_index(&display);
    display.retry_capacity();
    assert!(matches!(display.cache.entries[&root].work, WorkState::Idle));
    assert!(
        display.cache.groups[&DisplayGroupId(0)]
            .dependents
            .is_empty()
    );
    assert_index(&display);
}
