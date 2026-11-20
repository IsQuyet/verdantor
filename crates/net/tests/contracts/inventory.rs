//! 持有清单的有界规范排序、分步构建、分页与停止语义。

use std::num::NonZeroU32;

use net::{
    HoldingBoundary, HoldingDigestBuilder, HoldingEntry, HoldingError, HoldingInventoryBuilder,
};
use world_state::{ChunkRevisionId, CommitPoint};

use super::fixtures::{batch, key, run};

fn builder(limit: usize) -> HoldingInventoryBuilder {
    HoldingInventoryBuilder::new(
        content::compile(&[]).unwrap().id(),
        HoldingBoundary::new(batch(1), CommitPoint::baseline(run())),
        limit,
    )
    .unwrap()
}

fn entry(x: i64) -> HoldingEntry {
    HoldingEntry {
        key: key(x),
        revision: ChunkRevisionId::from_hash(blake3::hash(b"inventory revision")),
        observed: CommitPoint::baseline(run()),
    }
}

// 无序输入分步输出同一规范摘要；零工作不消耗输入或排序项。
#[test]
fn unordered_projection_produces_the_same_digest_under_each_work_budget() {
    let entries = [entry(-1), entry(0), entry(1), entry(2)];
    let mut reference = HoldingDigestBuilder::new(
        content::compile(&[]).unwrap().id(),
        HoldingBoundary::new(batch(1), CommitPoint::baseline(run())),
    );
    for item in entries {
        reference.push(item).unwrap();
    }
    let expected = reference.finish();
    for work in 1..=entries.len() {
        let mut pending = builder(entries.len());
        assert!(pending.advance(0).unwrap());
        for item in entries.into_iter().rev() {
            pending.insert(item).unwrap();
        }
        assert!(!pending.advance(0).unwrap());
        assert!(pending.finish().is_err());
        let mut pending = builder(entries.len());
        for item in entries.into_iter().rev() {
            pending.insert(item).unwrap();
        }
        let mut calls = 0;
        loop {
            calls += 1;
            if pending.advance(work).unwrap() {
                break;
            }
        }
        assert_eq!(calls, entries.len().div_ceil(work));
        let inventory = pending.finish().unwrap();
        assert_eq!(inventory.entries(), entries);
        assert_eq!(inventory.digest(), expected);
    }
}

// 重复和超限输入不挤掉已收集条目，排序开始后明确结束输入阶段。
#[test]
fn duplicate_capacity_and_closed_input_rejections_preserve_the_inventory() {
    let mut pending = builder(2);
    pending.insert(entry(0)).unwrap();
    assert_eq!(pending.insert(entry(0)), Err(HoldingError::InvalidOrder));
    pending.insert(entry(1)).unwrap();
    assert_eq!(pending.insert(entry(2)), Err(HoldingError::Capacity));
    assert!(!pending.advance(1).unwrap());
    assert_eq!(pending.insert(entry(2)), Err(HoldingError::InputFinished));
    assert!(pending.advance(1).unwrap());
    assert_eq!(pending.finish().unwrap().entries(), [entry(0), entry(1)]);
    assert!(matches!(
        HoldingInventoryBuilder::new(
            content::compile(&[]).unwrap().id(),
            HoldingBoundary::new(batch(1), CommitPoint::baseline(run())),
            usize::MAX,
        ),
        Err(HoldingError::Capacity)
    ));
    assert!(HoldingInventoryBuilder::required_bytes(usize::MAX).is_none());
}

// 页始终借用同一冻结输出，尾页按剩余量缩短，越界和空集合不产生页。
#[test]
fn pages_follow_exact_credit_without_changing_the_digest() {
    let mut pending = builder(3);
    for x in 0..3 {
        pending.insert(entry(x)).unwrap();
    }
    assert!(pending.advance(3).unwrap());
    let inventory = pending.finish().unwrap();
    let before = inventory.digest();
    let credit = NonZeroU32::new(2).unwrap();
    assert_eq!(inventory.page(0, credit).unwrap(), [entry(0), entry(1)]);
    assert_eq!(inventory.page(2, credit).unwrap(), [entry(2)]);
    for offset in [3, u64::MAX] {
        assert_eq!(
            inventory.page(offset, credit),
            Err(HoldingError::InvalidPage)
        );
    }
    assert_eq!(inventory.digest(), before);
    let empty = builder(0).finish().unwrap();
    assert_eq!(empty.digest().count(), 0);
    assert_eq!(empty.page(0, credit), Err(HoldingError::InvalidPage));
}

// 停止后的树按指定步数释放，部分或完全退役的对象都不再发布截断清单。
#[test]
fn retiring_a_builder_cannot_publish_a_partial_inventory() {
    let mut pending = builder(3);
    for x in 0..3 {
        pending.insert(entry(x)).unwrap();
    }
    let retained = pending.retained_bytes().unwrap();
    assert!(retained <= HoldingInventoryBuilder::required_bytes(3).unwrap());
    assert!(!pending.retire_step(0));
    assert_eq!(pending.insert(entry(4)), Err(HoldingError::InputFinished));
    assert_eq!(pending.advance(1), Err(HoldingError::InputFinished));
    assert!(!pending.retire_step(2));
    assert!(pending.retained_bytes().unwrap() < retained);
    assert!(pending.retire_step(1));
    assert!(pending.finish().is_err());

    let mut mixed = builder(4);
    for x in 0..4 {
        mixed.insert(entry(x)).unwrap();
    }
    assert!(!mixed.advance(2).unwrap());
    assert!(!mixed.retire_step(3));
    assert!(mixed.retire_step(1));
    assert!(mixed.finish().is_err());
}

// 无效观察条目保留在排序树中，重复推进不丢弃失败项，随后仍可按预算完整退役。
#[test]
fn invalid_observation_preserves_the_failed_item_until_retirement() {
    let mut pending = builder(2);
    pending.insert(entry(0)).unwrap();
    pending
        .insert(HoldingEntry {
            observed: CommitPoint::new(run(), world_state::CommitSeq::new(1)),
            ..entry(1)
        })
        .unwrap();
    assert!(!pending.advance(1).unwrap());
    let before = pending.retained_bytes();
    for _ in 0..2 {
        assert_eq!(pending.advance(1), Err(HoldingError::FutureObservation));
        assert_eq!(pending.retained_bytes(), before);
    }
    assert!(!pending.retire_step(1));
    assert!(pending.retire_step(1));
    assert!(pending.finish().is_err());
}
