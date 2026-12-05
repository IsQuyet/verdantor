use std::{
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
    time::Duration,
};

use replica::{PresentationView, ViewChangeScope};
use space::{ChunkKey, SpaceId};

use crate::{
    DisplayBudget, DisplayError, DisplayGroupId, NaturalView,
    display::{
        group::WorkState,
        tests::{
            harness::{assert_index, owner},
            support::{confirmed, record},
        },
    },
};

#[test]
fn changing_targets_refreshes_only_dependents_and_moves_the_ready_order() {
    let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let keep = root.checked_offset([8, 0, 0]).unwrap();
    let removed = root.checked_offset([-8, 0, 0]).unwrap();
    let added = root.checked_offset([9, 0, 0]).unwrap();
    let group = DisplayGroupId(0);
    let mut display = owner();
    display
        .set_targets(group, root, &[root, keep, removed], confirmed(&[root], 1))
        .unwrap();
    display
        .advance(DisplayBudget {
            results: 0,
            requests: 1,
        })
        .unwrap();
    let WorkState::Waiting { key: missing, .. } = display.cache.entries[&root].work else {
        panic!("最近目标应等待缺失邻块");
    };
    assert_ne!(missing, root);
    let latest = confirmed(&[root, missing], 1);
    let before = display.refresh_count;
    display
        .set_presentation_targets_with_changes(
            group,
            keep,
            &[root, keep, added],
            PresentationView::from_confirmed(Arc::clone(&latest)),
            &ViewChangeScope::Keys([root, missing].into()),
        )
        .unwrap();
    assert_eq!(display.refresh_count, before + 1);
    assert!(matches!(display.cache.entries[&root].work, WorkState::Idle));
    assert!(!display.cache.entries.contains_key(&removed));
    assert!(Arc::ptr_eq(
        display.cache.groups[&group].view.confirmed(),
        &latest
    ));
    assert_eq!(
        display
            .cache
            .ready
            .iter()
            .map(|target| target.key)
            .collect::<Vec<_>>(),
        [keep, added, root]
    );
    assert_index(&display);
}

#[test]
fn resetting_retained_targets_retries_waiting_work_after_an_empty_change_scope() {
    let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let next = root.checked_offset([8, 0, 0]).unwrap();
    let group = DisplayGroupId(0);
    let mut display = owner();
    display
        .set_targets(group, root, &[root], confirmed(&[root], 1))
        .unwrap();
    display
        .advance(DisplayBudget {
            results: 0,
            requests: 1,
        })
        .unwrap();
    assert!(matches!(
        display.cache.entries[&root].work,
        WorkState::Waiting { .. }
    ));
    let latest = confirmed(&[root], 1);
    let before = display.refresh_count;
    display
        .set_presentation_targets_with_changes(
            group,
            next,
            &[root, next],
            PresentationView::from_confirmed(Arc::clone(&latest)),
            &ViewChangeScope::Keys(Default::default()),
        )
        .unwrap();
    assert_eq!(display.refresh_count, before);
    assert!(Arc::ptr_eq(
        display.cache.groups[&group].view.confirmed(),
        &latest
    ));
    assert!(matches!(
        display.cache.entries[&root].work,
        WorkState::Waiting { .. }
    ));
    display
        .set_presentation_targets_with_changes(
            group,
            next,
            &[root, next],
            PresentationView::from_confirmed(latest),
            &ViewChangeScope::Reset,
        )
        .unwrap();
    assert_eq!(display.refresh_count, before + 2);
    assert!(matches!(display.cache.entries[&root].work, WorkState::Idle));
    assert_index(&display);
}

// 多组依次占满剩余额度后缩至一项，来源外表容量随当前贡献收敛，空图通过真实 Waiting 建索引。
#[test]
fn membership_shrink_reclaims_group_index_high_watermarks() {
    let mut display = owner();
    let total = 32;
    display.limits.max_targets = NonZeroUsize::new(total).unwrap();
    let content = Arc::new(content::compile(&[]).unwrap());
    let subscription = net::SubscriptionId::new(
        net::SessionId::new(uuid::Uuid::from_u128(77)),
        NonZeroU64::MIN,
    );
    let replica = replica::Replica::new(
        display.run,
        content,
        subscription,
        replica::ReplicaLimits {
            pending_batches: NonZeroUsize::MIN,
            chunks_per_batch: NonZeroUsize::new(total).unwrap(),
            staged_chunks: NonZeroUsize::new(total).unwrap(),
            staged_bytes: NonZeroUsize::new(8_000_000).unwrap(),
            rebuild_bytes: NonZeroUsize::new(8_000_000).unwrap(),
            confirmed_chunks: NonZeroUsize::new(total).unwrap(),
            confirmed_bytes: NonZeroUsize::new(8_000_000).unwrap(),
            max_wait: Duration::from_secs(20),
        },
    );
    let empty = Arc::clone(replica.confirmed());
    let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    for i in 0..total {
        let keys: Vec<_> = (0..(total - i))
            .map(|offset| {
                root.checked_offset([i64::try_from(i * total + offset).unwrap(), 0, 0])
                    .unwrap()
            })
            .collect();
        let group = DisplayGroupId(u64::try_from(i).unwrap());
        display
            .set_targets(group, root, &keys, Arc::clone(&empty))
            .unwrap();
        display
            .advance(DisplayBudget {
                results: 0,
                requests: total,
            })
            .unwrap();
        assert_eq!(display.stats().waiting, total);
        display
            .set_targets(group, root, &keys[..1], Arc::clone(&empty))
            .unwrap();
        display
            .advance(DisplayBudget {
                results: 0,
                requests: total,
            })
            .unwrap();
        assert_index(&display);
    }
    let capacity: usize = display
        .cache
        .groups
        .values()
        .map(|group| group.dependents.capacity())
        .sum();
    let len: usize = display
        .cache
        .groups
        .values()
        .map(|group| group.dependents.len())
        .sum();
    assert!(
        capacity <= len * 4 + display.cache.groups.len() * 3,
        "依赖表容量 {capacity}，当前来源 {len}"
    );
    assert!(
        display
            .cache
            .groups
            .values()
            .all(|group| group.keys.capacity() <= group.keys.len() * 4 + 3)
    );
}

// 完整 gather 让同一来源拥有多个目标订阅，成员收缩回收仍非空的内层集合历史容量。
#[test]
fn membership_shrink_reclaims_shared_source_bucket_high_watermarks() {
    let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let keys: Vec<_> = (-1..=1)
        .flat_map(|z| {
            (-1..=1)
                .flat_map(move |y| (-1..=1).map(move |x| root.checked_offset([x, y, z]).unwrap()))
        })
        .collect();
    let inputs: Vec<_> = (-2..=2)
        .flat_map(|z| {
            (-2..=2)
                .flat_map(move |y| (-2..=2).map(move |x| root.checked_offset([x, y, z]).unwrap()))
        })
        .collect();
    let view = confirmed(&inputs, 1);
    let mut display = owner();
    display.limits.max_targets = NonZeroUsize::new(keys.len() + 1).unwrap();
    display.limits.max_input_bytes = NonZeroUsize::MIN;
    display
        .set_targets(DisplayGroupId(0), root, &keys, Arc::clone(&view))
        .unwrap();
    display
        .advance(DisplayBudget {
            results: 0,
            requests: keys.len(),
        })
        .unwrap();
    let before = display.cache.groups[&DisplayGroupId(0)].dependents[&root].capacity();
    assert!(before > 7);
    let extra = root.checked_offset([10, 0, 0]).unwrap();
    display
        .set_targets(DisplayGroupId(1), root, &[extra], Arc::clone(&view))
        .unwrap();
    display.limits.max_meshes = NonZeroUsize::MIN;
    display.update_entry(extra, |entry, _| {
        entry.displayed = Some(record(NaturalView::RawCubes, false));
    });
    display.update_entry(root, |entry, _| entry.work = WorkState::Idle);
    display.limits.max_input_bytes = NonZeroUsize::new(8_000_000).unwrap();
    display
        .advance(DisplayBudget {
            results: 0,
            requests: 1,
        })
        .unwrap();
    assert!(matches!(
        display.cache.entries[&root].work,
        WorkState::BlockedMesh { .. }
    ));
    display
        .set_targets(DisplayGroupId(0), root, &[root], view)
        .unwrap();
    assert_index(&display);
    let group = &display.cache.groups[&DisplayGroupId(0)];
    assert!(
        group
            .dependents
            .values()
            .all(|targets| targets.capacity() <= targets.len() * 4 + 3),
        "共享来源桶容量未随成员收缩"
    );
    display
        .advance(DisplayBudget {
            results: 0,
            requests: 1,
        })
        .unwrap();
    display.set_mode(NaturalView::RawCubes).unwrap();
    assert_eq!(
        display.cache.groups[&DisplayGroupId(0)]
            .dependents
            .capacity(),
        0
    );
}

// 故障冻结所有组变更入口，重复调用未知删除也保留已有状态与索引。
#[test]
fn fault_rejects_all_group_mutations_without_changing_state() {
    let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let view = confirmed(&[root], 1);
    let mut display = owner();
    display
        .set_targets(DisplayGroupId(0), root, &[root], Arc::clone(&view))
        .unwrap();
    let fault = DisplayError::TicketExhausted;
    display.fault = Some(fault.clone());
    let before = display.stats();
    assert_eq!(
        display.set_targets(DisplayGroupId(0), root, &[], Arc::clone(&view)),
        Err(fault.clone())
    );
    assert_eq!(
        display.apply_view_changes(DisplayGroupId(0), &view, &ViewChangeScope::Reset),
        Err(fault.clone())
    );
    assert_eq!(display.remove_group(DisplayGroupId(0)), Err(fault.clone()));
    assert_eq!(display.remove_group(DisplayGroupId(9)), Err(fault));
    assert_eq!(display.stats(), before);
    assert_index(&display);
}
