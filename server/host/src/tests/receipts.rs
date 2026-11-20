//! 安装回执驱动的持续供给与非法事实拒绝。

use crate::tests::support::RECEIVE_LIMITS;

use std::{num::NonZeroU64, time::Instant};

use net::{BatchChange, BatchId, ClientControl, ClientTransport, ReceiveError, ServerControl};
use voxel::Lookup;
use world::ChunkUpdate;

use super::publication::{edited_update, publication_fixture};
use crate::DisconnectReason;

// 传输接纳不等于安装，收到回执后才以该批为基底补齐等待期间的变化。
#[test]
fn receipt_unblocks_delta_from_confirmed_cut_and_duplicate_is_idempotent() {
    let (mut residency, mut session, mut client, limits) = publication_fixture();
    let now = Instant::now();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(initial) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("快照清单")
    };
    let update = client.try_receive_chunk(RECEIVE_LIMITS).unwrap().update;
    let world_state::UpdateResolution::Ready(original) = update.resolve(None).unwrap() else {
        panic!("初始完整载荷")
    };
    let at = residency
        .publish(vec![edited_update(&original, 200)])
        .unwrap()
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
    let installed = ClientControl::Installed {
        fact: NonZeroU64::MIN,
        batch: initial.id(),
        discarded: Box::new([]),
    };
    client.try_send(installed.clone()).unwrap();
    client.try_send(installed).unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 2, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(delta) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("补差清单")
    };
    assert_eq!(
        delta.change(),
        BatchChange::Delta {
            base: initial.change().target(),
            target: at
        }
    );
    assert_eq!(delta.required(), [original.key()]);
    let result = client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    assert_eq!(result.batch, delta.id());
    assert_eq!(result.update.changed_at(), at);
    assert_eq!(result.update.kind(), world_state::ChunkUpdateKind::Patch);
    assert_eq!(result.update.masks(), [1, 0, 0]);
    let Lookup::Known(target) = residency.snapshot(original.key()) else {
        panic!("真实发布目标")
    };
    let full = world_state::ChunkUpdate::full(target);
    assert!(result.update.memory_usage().total_bytes() < full.memory_usage().total_bytes());
    let world_state::UpdateResolution::Ready(snapshot) = result
        .update
        .resolve(Some((&original, initial.change().target())))
        .unwrap()
    else {
        panic!("匹配真实确认基底")
    };
    assert_eq!(
        snapshot
            .brick_changes()
            .since(initial.change().target().seq()),
        [1, 0, 0]
    );
    let Lookup::Known(current) = residency.snapshot(original.key()) else {
        panic!("驻留事实")
    };
    assert_eq!(
        snapshot
            .data()
            .data()
            .differing_bricks(current.data().data()),
        [0; 3]
    );
    // 同一旧回执不能确认下一批，也不会使它被重新发送。
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: initial.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 2, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
}

// 预算只拆开发送过程，不能把同次世界提交的多个变化区域拆成独立采用。
#[test]
fn delta_manifest_keeps_all_changed_regions_under_single_send_budget() {
    let (mut residency, mut session, mut client, limits) =
        super::publication::publication_fixture_for_chunks(2);
    let now = Instant::now();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(initial) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("快照清单")
    };
    let originals = [
        client.try_receive_chunk(RECEIVE_LIMITS).unwrap().update,
        client.try_receive_chunk(RECEIVE_LIMITS).unwrap().update,
    ];
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: initial.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 2, 8, now)
        .unwrap();
    let originals = originals.map(|update| {
        let world_state::UpdateResolution::Ready(snapshot) = update.resolve(None).unwrap() else {
            panic!("初始完整载荷")
        };
        snapshot
    });
    let updates = originals
        .iter()
        .map(|original| {
            let mut edit = original.data().data().edit();
            edit.set_natural(
                voxel::ChunkIndex::new(0).unwrap(),
                voxel::NaturalSample::new(voxel::NaturalId(0), 200).unwrap(),
            );
            ChunkUpdate {
                key: original.key(),
                base: original.changed_at(),
                data: content::ContentChunk::new(
                    std::sync::Arc::clone(original.data().content()),
                    edit.finish(),
                )
                .unwrap(),
            }
        })
        .collect();
    let at = residency.publish(updates).unwrap().unwrap();
    session.supply(&mut residency, limits, 1, now).unwrap();
    let ServerControl::Manifest(delta) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("补差清单")
    };
    assert_eq!(delta.required().len(), 2);
    assert_eq!(delta.change().target(), at);
    assert!(matches!(
        client.try_receive_chunk(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    ));
    let mut received = Vec::new();
    for _ in 0..2 {
        session.supply(&mut residency, limits, 1, now).unwrap();
        let result = client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
        assert_eq!(result.batch, delta.id());
        assert!(delta.contains(result.update.key()));
        assert_eq!(result.update.changed_at(), at);
        received.push(result.update.key());
    }
    received.sort_unstable_by_key(|key| (key.space().0, key.coords()));
    assert_eq!(received, delta.required());
}

// 待发队列包含新分配的详细历史，旧载荷预算不能静默接纳更大的权威结果。
#[test]
fn pending_delivery_budget_includes_detailed_brick_history() {
    let (mut residency, mut session, mut client, mut limits) = publication_fixture();
    let now = Instant::now();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(initial) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("快照清单")
    };
    let update = client.try_receive_chunk(RECEIVE_LIMITS).unwrap().update;
    let world_state::UpdateResolution::Ready(original) = update.resolve(None).unwrap() else {
        panic!("初始完整载荷")
    };
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: initial.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 2, 8, now)
        .unwrap();
    let mut edit = original.data().data().edit();
    edit.set_natural(
        voxel::ChunkIndex::new(0).unwrap(),
        voxel::NaturalSample::new(voxel::NaturalId(0), 200).unwrap(),
    );
    residency
        .publish(vec![ChunkUpdate {
            key: original.key(),
            base: original.changed_at(),
            data: content::ContentChunk::new(
                std::sync::Arc::clone(original.data().content()),
                edit.finish(),
            )
            .unwrap(),
        }])
        .unwrap()
        .unwrap();
    let Lookup::Known(current) = residency.snapshot(original.key()) else {
        panic!("驻留事实")
    };
    let old_charge = current.data().data().memory_usage().total_bytes();
    assert!(current.payload_bytes() > old_charge);
    limits.pending_payload_bytes = std::num::NonZeroUsize::new(old_charge).unwrap();
    assert!(matches!(
        session.supply(&mut residency, limits, 8, now),
        Err(DisconnectReason::Capacity)
    ));
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
    assert!(matches!(
        client.try_receive_chunk(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    ));
    limits.pending_payload_bytes = std::num::NonZeroUsize::new(1_000_000).unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(refill) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("足额后继续原变化责任");
    };
    assert_eq!(refill.required(), &[original.key()]);
    assert_eq!(
        client
            .try_receive_chunk(RECEIVE_LIMITS)
            .unwrap()
            .update
            .revision(),
        current.revision_id()
    );
}

// 缺基底只补齐原批冻结 C，后续发布 D 不能替换修复目标或提前解锁批次。
#[test]
fn missing_base_repairs_frozen_target_before_next_publication_can_advance() {
    let (mut residency, mut session, mut client, limits, initial, originals) =
        super::publication::acknowledged_fixture(1);
    let now = Instant::now();
    let original = &originals[0];
    let c = residency
        .publish(vec![super::publication::edited_update(original, 200)])
        .unwrap()
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(manifest) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("C 清单")
    };
    let patch = client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    assert_eq!(patch.update.kind(), world_state::ChunkUpdateKind::Patch);
    assert!(matches!(
        patch.update.resolve(None).unwrap(),
        world_state::UpdateResolution::MissingBase
    ));
    let Lookup::Known(frozen) = residency.snapshot(original.key()) else {
        panic!("C 事实")
    };
    let d = residency
        .publish(vec![super::publication::edited_update(&frozen, 201)])
        .unwrap()
        .unwrap();
    let missing = ClientControl::MissingBase {
        batch: manifest.id(),
        key: original.key(),
        target: patch.update.revision(),
    };
    client.try_send(missing.clone()).unwrap();
    client.try_send(missing.clone()).unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let repair = client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    assert_eq!(repair.batch, manifest.id());
    assert_eq!(repair.update.kind(), world_state::ChunkUpdateKind::Full);
    assert!(repair.update.same_target(&patch.update));
    let world_state::UpdateResolution::Ready(repaired) = repair.update.resolve(None).unwrap()
    else {
        panic!("完整修复")
    };
    assert_eq!(repaired.changed_at(), c);
    assert_eq!(repaired.revision_id(), frozen.revision_id());
    assert_ne!(repaired.changed_at(), d);
    client.try_send(missing.clone()).unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    assert!(matches!(
        client.try_receive_chunk(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    ));
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::new(2).unwrap(),
            batch: manifest.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(next) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("D 清单")
    };
    assert_eq!(next.change(), BatchChange::Delta { base: c, target: d });
    let next = client.try_receive_chunk(RECEIVE_LIMITS).unwrap().update;
    assert_eq!(
        next.base(),
        Some(world_state::ChunkBase::new(&repaired, c).unwrap())
    );
    assert_ne!(next.base().unwrap().observed, initial.change().target());
    // 可靠控制流中的正常修复先于 ACK，ACK 后旧请求按严格协议拒绝。
    client.try_send(missing).unwrap();
    assert!(matches!(
        session.requests(&mut residency, &mut 1, limits, 4, 8, now),
        Err(DisconnectReason::InvalidRequest)
    ));
}

// 一个 key 已报告修复时，剩余初发仍先交传输，修复未交传输前不得确认。
#[test]
fn repair_shares_ordered_delivery_and_ack_barrier_with_remaining_initial_results() {
    let (mut residency, mut session, mut client, limits, _, originals) =
        super::publication::acknowledged_fixture(2);
    let now = Instant::now();
    let updates = originals
        .iter()
        .map(|snapshot| super::publication::edited_update(snapshot, 200))
        .collect();
    residency.publish(updates).unwrap().unwrap();
    session.supply(&mut residency, limits, 2, now).unwrap();
    let ServerControl::Manifest(manifest) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("双 key 清单")
    };
    let first = client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    client
        .try_send(ClientControl::MissingBase {
            batch: manifest.id(),
            key: first.update.key(),
            target: first.update.revision(),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 1, now).unwrap();
    let second = client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    assert_ne!(second.update.key(), first.update.key());
    assert_eq!(second.update.kind(), world_state::ChunkUpdateKind::Patch);
    assert!(matches!(
        client.try_receive_chunk(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    ));
    let ack = ClientControl::Installed {
        fact: NonZeroU64::new(2).unwrap(),
        batch: manifest.id(),
        discarded: Box::new([]),
    };
    client.try_send(ack.clone()).unwrap();
    assert!(matches!(
        session.requests(&mut residency, &mut 1, limits, 4, 8, now),
        Err(DisconnectReason::InvalidRequest)
    ));
    session.supply(&mut residency, limits, 1, now).unwrap();
    let repair = client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    assert_eq!(repair.update.kind(), world_state::ChunkUpdateKind::Full);
    assert!(repair.update.same_target(&first.update));
    client.try_send(ack).unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
}

// 修复只接受当前批次原初 Patch 的精确 key 与目标，错误请求不改变在途目标。
#[test]
fn missing_base_rejects_full_initial_wrong_batch_key_and_target() {
    let (mut residency, mut session, mut client, limits) = publication_fixture();
    let now = Instant::now();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(initial) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("初始清单")
    };
    let full = client.try_receive_chunk(RECEIVE_LIMITS).unwrap().update;
    client
        .try_send(ClientControl::MissingBase {
            batch: initial.id(),
            key: full.key(),
            target: full.revision(),
        })
        .unwrap();
    assert!(matches!(
        session.requests(&mut residency, &mut 1, limits, 4, 8, now),
        Err(DisconnectReason::InvalidRequest)
    ));
    let (mut residency, mut session, mut client, limits, _, originals) =
        super::publication::acknowledged_fixture(1);
    residency
        .publish(vec![super::publication::edited_update(&originals[0], 200)])
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(manifest) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("补丁清单")
    };
    let patch = client.try_receive_chunk(RECEIVE_LIMITS).unwrap().update;
    for (batch, key, target) in [
        (initial.id(), patch.key(), patch.revision()),
        (
            manifest.id(),
            space::ChunkKey::new(space::SpaceId(1), [9, 32, 0]).unwrap(),
            patch.revision(),
        ),
        (manifest.id(), patch.key(), full.revision()),
    ] {
        client
            .try_send(ClientControl::MissingBase { batch, key, target })
            .unwrap();
        assert!(matches!(
            session.requests(&mut residency, &mut 1, limits, 4, 8, now),
            Err(DisconnectReason::InvalidRequest)
        ));
    }
}

// 重复修复请求不能重置 pending.started，初发和修复已被接纳也仍到期。
#[test]
fn repeated_missing_base_requests_do_not_extend_pending_deadline() {
    let (mut residency, mut session, mut client, limits, _, originals) =
        super::publication::acknowledged_fixture(1);
    let now = Instant::now();
    residency
        .publish(vec![super::publication::edited_update(&originals[0], 200)])
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(manifest) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("补丁清单")
    };
    let patch = client.try_receive_chunk(RECEIVE_LIMITS).unwrap().update;
    let request = ClientControl::MissingBase {
        batch: manifest.id(),
        key: patch.key(),
        target: patch.revision(),
    };
    for step in 1..=3 {
        let at = now + limits.batch_max_age / 4 * step;
        client.try_send(request.clone()).unwrap();
        session
            .requests(&mut residency, &mut 1, limits, 4, 8, at)
            .unwrap();
        session.supply(&mut residency, limits, 8, at).unwrap();
        if step == 1 {
            client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
        } else {
            assert!(matches!(
                client.try_receive_chunk(RECEIVE_LIMITS),
                Err(ReceiveError::Empty)
            ));
        }
    }
    assert!(matches!(
        session.supply(&mut residency, limits, 8, now + limits.batch_max_age),
        Err(DisconnectReason::TimedOut)
    ));
}

// 未发送期间改后改回不能被内容相同吞掉，历史掩码仍要求传输该 Brick。
#[test]
fn changing_then_restoring_before_supply_still_sends_historical_patch() {
    let (mut residency, mut session, mut client, limits, initial, originals) =
        super::publication::acknowledged_fixture(1);
    let now = Instant::now();
    let original = &originals[0];
    let changed = residency
        .publish(vec![super::publication::edited_update(original, 200)])
        .unwrap()
        .unwrap();
    let restored = residency
        .publish(vec![ChunkUpdate {
            key: original.key(),
            base: changed,
            data: original.data().clone(),
        }])
        .unwrap()
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(manifest) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("恢复补丁")
    };
    assert_eq!(manifest.required(), [original.key()]);
    assert_eq!(manifest.change().target(), restored);
    let update = client.try_receive_chunk(RECEIVE_LIMITS).unwrap().update;
    assert_eq!(update.kind(), world_state::ChunkUpdateKind::Patch);
    assert_eq!(update.masks(), [1, 0, 0]);
    let world_state::UpdateResolution::Ready(snapshot) = update
        .resolve(Some((original, initial.change().target())))
        .unwrap()
    else {
        panic!("恢复仍须通过真实基底验证")
    };
    assert_eq!(
        snapshot
            .data()
            .data()
            .differing_bricks(original.data().data()),
        [0; 3]
    );
    assert_ne!(snapshot.revision_id(), original.revision_id());
    assert_eq!(snapshot.changed_at(), restored);
}

// 队列接纳后仍未安装的批次继续受等待预算约束，不能被视作供给完成。
#[test]
fn sent_batches_without_installation_receipts_expire() {
    let (mut residency, mut session, _client, limits) = publication_fixture();
    let now = Instant::now();
    session.supply(&mut residency, limits, 8, now).unwrap();
    assert!(matches!(
        session.supply(&mut residency, limits, 8, now + limits.batch_max_age),
        Err(DisconnectReason::TimedOut)
    ));
}

// 未完成发送的批次、未来批次和事实序号缺口都不能推进已知基底。
#[test]
fn invalid_receipts_do_not_acknowledge_uninstalled_batches() {
    for (send_budget, fact, batch_serial) in [(1, 1, 1), (8, 1, 2), (8, 2, 1)] {
        let (mut residency, mut session, mut client, limits) = publication_fixture();
        let now = Instant::now();
        session
            .supply(&mut residency, limits, send_budget, now)
            .unwrap();
        let ServerControl::Manifest(manifest) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
        else {
            panic!("快照清单")
        };
        client
            .try_send(ClientControl::Installed {
                fact: NonZeroU64::new(fact).unwrap(),
                batch: BatchId::new(
                    manifest.id().subscription(),
                    NonZeroU64::new(batch_serial).unwrap(),
                ),
                discarded: Box::new([]),
            })
            .unwrap();
        assert!(matches!(
            session.requests(&mut residency, &mut 1, limits, 2, 8, now),
            Err(DisconnectReason::InvalidRequest)
        ));
    }
}
