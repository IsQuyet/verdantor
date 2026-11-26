//! 客户端丢弃事实与服务端维护、持有账的交错。

use crate::tests::support::RECEIVE_LIMITS;

use std::{num::NonZeroU64, time::Instant};

use net::{ClientControl, ClientTransport, ReceiveError, ServerControl};
use space::{ChunkKey, SpaceId};

use super::publication::publication_fixture;

fn key() -> ChunkKey {
    ChunkKey::new(SpaceId(1), [0, 32, 0]).unwrap()
}

// 丢弃维护区域后即使世界没有新提交，也只补这个区域并保持订阅及切点。
#[test]
fn discarded_maintained_region_is_refilled_without_a_new_world_commit() {
    let (mut residency, mut session, mut client, limits) = publication_fixture();
    let now = Instant::now();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(initial) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("清单")
    };
    client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: initial.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    client
        .try_send(ClientControl::Discarded {
            fact: NonZeroU64::new(2).unwrap(),
            subscription: initial.id().subscription(),
            keys: vec![key()].into_boxed_slice(),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(refill) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("补齐清单")
    };
    assert_eq!(refill.id().subscription(), initial.id().subscription());
    assert_eq!(refill.change().target(), initial.change().target());
    assert_eq!(refill.required(), [key()]);
    assert!(refill.unmaintained().is_empty());
    assert_eq!(
        client
            .try_receive_chunk(RECEIVE_LIMITS)
            .unwrap()
            .update
            .key(),
        key()
    );
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::new(3).unwrap(),
            batch: refill.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
}

// 冻结批次没有安装该区域时，后到回执不能从维护集合重新创造已丢弃的持有事实。
#[test]
fn empty_batch_acknowledgement_does_not_resurrect_a_later_discard() {
    let (mut residency, mut session, mut client, limits) = publication_fixture();
    let voxel::Lookup::Known(original) = residency.snapshot(key()) else {
        panic!("驻留区域")
    };
    let now = Instant::now();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(initial) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("清单")
    };
    client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: initial.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    // 独立构造预期空批，随后用真实另一区域发布驱动同一切点，不注入私有状态。
    let empty = net::BatchManifest::new(
        net::BatchId::new(initial.id().subscription(), NonZeroU64::new(2).unwrap()),
        net::BatchChange::Delta {
            base: initial.change().target(),
            target: world_state::CommitPoint::new(
                original.changed_at().run(),
                world_state::CommitSeq::new(1),
            ),
        },
        initial.approval(),
        Vec::new(),
    )
    .unwrap();
    // 使用真实另一区域发布，而不伪造客户端确认区域的历史。
    let other = ChunkKey::new(SpaceId(1), [1, 32, 0]).unwrap();
    let bounds =
        space::VoxelBox::new(other.origin(), space::RegionId::from(other).max_inclusive()).unwrap();
    residency
        .set_interest(
            world::InterestId(99),
            bounds,
            bounds,
            0,
            world::InterestOrder::RangeMidpoint,
        )
        .unwrap();
    for job in residency.load_requests(1).unwrap() {
        residency
            .complete(job.run(&mut worldgen::Scratch::default()))
            .unwrap();
    }
    let voxel::Lookup::Known(previous) = residency.snapshot(other) else {
        panic!("另一区域")
    };
    let mut editor = previous.data().data().edit();
    editor.set_natural(
        voxel::ChunkIndex::new(0).unwrap(),
        voxel::NaturalSample::new(voxel::NaturalId(0), 200).unwrap(),
    );
    residency
        .publish(vec![world::ChunkReplacement {
            key: other,
            base: previous.changed_at(),
            data: content::ContentChunk::new(
                std::sync::Arc::clone(previous.data().content()),
                editor.finish(),
            )
            .unwrap(),
        }])
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(delta) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("空增量")
    };
    assert_eq!(delta, empty);
    client
        .try_send(ClientControl::Discarded {
            fact: NonZeroU64::new(2).unwrap(),
            subscription: initial.id().subscription(),
            keys: vec![key()].into_boxed_slice(),
        })
        .unwrap();
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::new(3).unwrap(),
            batch: delta.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(refill) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("丢弃后补齐")
    };
    assert_eq!(refill.required(), [key()]);
    assert_eq!(refill.change().target(), delta.change().target());
}

// 已结束事实仅精确重复幂等，不能用新事实号重放旧安装以覆盖后来的丢弃。
#[test]
fn old_installation_with_new_fact_sequence_cannot_override_discard() {
    let (mut residency, mut session, mut client, limits) = publication_fixture();
    let now = Instant::now();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(initial) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("清单")
    };
    client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    for control in [
        ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: initial.id(),
            discarded: Box::new([]),
        },
        ClientControl::Discarded {
            fact: NonZeroU64::new(2).unwrap(),
            subscription: initial.id().subscription(),
            keys: vec![key()].into_boxed_slice(),
        },
        ClientControl::Installed {
            fact: NonZeroU64::new(3).unwrap(),
            batch: initial.id(),
            discarded: Box::new([]),
        },
    ] {
        client.try_send(control).unwrap();
    }
    assert!(matches!(
        session.requests(&mut residency, &mut 1, limits, 8, now),
        Err(crate::DisconnectReason::InvalidRequest)
    ));
}
