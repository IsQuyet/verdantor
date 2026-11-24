use std::{
    num::NonZeroU64,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};

use net::{
    ChunkResult, ClientControl, ClientTransport, PayloadSharing, ReceiveLimits, SendRejected,
    ServerControl, ServerTransport,
};
use space::SpaceId;
use voxel::Lookup;

use super::super::Session;
use crate::{
    DisconnectReason, SessionLimits,
    tests::{
        publication::{acknowledged_fixture, edited_update},
        support::RECEIVE_LIMITS,
    },
};

#[derive(Default)]
struct RepairTransport {
    full: Arc<AtomicUsize>,
    accepted: Arc<Mutex<Vec<ChunkResult>>>,
}

impl ServerTransport for RepairTransport {
    fn payload_sharing(&self) -> PayloadSharing {
        PayloadSharing::Shared
    }
    fn try_send_control(
        &mut self,
        _message: ServerControl,
    ) -> Result<(), SendRejected<ServerControl>> {
        Ok(())
    }
    fn try_send_chunk(&mut self, message: ChunkResult) -> Result<(), SendRejected<ChunkResult>> {
        if self
            .full
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
            .is_ok()
        {
            return Err(SendRejected::Full(message));
        }
        self.accepted.lock().unwrap().push(message);
        Ok(())
    }
    fn try_receive(&mut self, _limits: ReceiveLimits) -> Result<ClientControl, net::ReceiveError> {
        Err(net::ReceiveError::Empty)
    }
}

pub(super) type InitialPatchFixture = (
    world::Residency<worldgen::TerrainGenerator>,
    Session,
    net::LocalClient,
    SessionLimits,
    net::BatchManifest,
    Vec<world_state::ChunkSnapshot>,
    Instant,
);

pub(super) fn initial_patch_fixture() -> InitialPatchFixture {
    let (mut residency, mut session, mut client, limits, _, originals) = acknowledged_fixture(2);
    let now = Instant::now();
    residency
        .publish(
            originals
                .iter()
                .map(|snapshot| edited_update(snapshot, 200))
                .collect(),
        )
        .unwrap();
    session.supply(&mut residency, limits, 1, now).unwrap();
    let ServerControl::Manifest(manifest) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("补丁清单");
    };
    let frozen = originals
        .iter()
        .map(|original| {
            let Lookup::Known(snapshot) = residency.snapshot(original.key()) else {
                panic!("冻结事实");
            };
            snapshot
        })
        .collect();
    (residency, session, client, limits, manifest, frozen, now)
}

// MissingBase 只登记意图；初发结束且容量释放后物化一项，Queued 始终阻止提前采用。
#[test]
fn queued_repairs_wait_for_initial_release_and_materialize_one_at_a_time() {
    let (mut residency, mut session, mut client, limits, manifest, frozen, now) =
        initial_patch_fixture();
    let serial = manifest.id().subscription().serial().get();
    let retained = session.pending_payload_bytes().unwrap();
    let initial = session.subscriptions[&serial]
        .delivery
        .as_ref()
        .unwrap()
        .owned_bytes();
    for snapshot in &frozen {
        for _ in 0..2 {
            session
                .missing_base(
                    manifest.id(),
                    snapshot.key(),
                    snapshot.revision_id(),
                    limits,
                    &mut || now,
                )
                .unwrap();
        }
    }
    assert_eq!(session.pending_payload_bytes().unwrap(), retained);
    assert_eq!(
        session.subscriptions[&serial]
            .delivery
            .as_ref()
            .unwrap()
            .owned_bytes(),
        initial
    );
    let ack = ClientControl::Installed {
        fact: NonZeroU64::new(2).unwrap(),
        batch: manifest.id(),
        discarded: Box::new([]),
    };
    assert!(matches!(
        session.fact(ack.clone(), limits, &mut || now),
        Err(DisconnectReason::InvalidRequest)
    ));
    session.supply(&mut residency, limits, 2, now).unwrap();
    for _ in 0..2 {
        client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    }
    let first = session.subscriptions[&serial].delivery.as_ref().unwrap();
    assert_eq!(first.initial_items().count(), 0);
    assert_eq!(first.repair_result().unwrap().update.key(), frozen[0].key());
    let original = first.repair_result().unwrap().update.clone();
    residency
        .publish(vec![edited_update(&frozen[0], 201)])
        .unwrap();
    let full = Arc::new(AtomicUsize::new(1));
    let accepted = Arc::new(Mutex::new(Vec::new()));
    session.connection = Some(Box::new(RepairTransport {
        full,
        accepted: Arc::clone(&accepted),
    }));
    session.supply(&mut residency, limits, 8, now).unwrap();
    assert_eq!(session.pending_payload_bytes().unwrap(), retained);
    let blocked = session.subscriptions[&serial].delivery.as_ref().unwrap();
    assert_eq!(blocked.repair_result().unwrap().update, original);
    session.supply(&mut residency, limits, 1, now).unwrap();
    assert_eq!(accepted.lock().unwrap().len(), 1);
    assert_eq!(
        session.subscriptions[&serial]
            .delivery
            .as_ref()
            .unwrap()
            .repair_result()
            .unwrap()
            .update
            .key(),
        frozen[1].key()
    );
    assert!(matches!(
        session.fact(ack.clone(), limits, &mut || now),
        Err(DisconnectReason::InvalidRequest)
    ));
    session.supply(&mut residency, limits, 1, now).unwrap();
    let accepted = accepted.lock().unwrap();
    assert_eq!(accepted.len(), 2);
    assert_eq!(accepted[0].update, original);
    assert_eq!(accepted[1].update.revision(), frozen[1].revision_id());
    assert!(session.subscriptions[&serial].delivery.is_none());
    session
        .missing_base(
            manifest.id(),
            frozen[0].key(),
            frozen[0].revision_id(),
            limits,
            &mut || now,
        )
        .unwrap();
    assert!(session.subscriptions[&serial].delivery.is_none());
    session.fact(ack, limits, &mut || now).unwrap();
    assert_eq!(session.pending_payload_bytes().unwrap(), 0);
}

// 取消、重同步、超时和断连都释放冻结预留、唯一修复对象及其责任 token。
#[test]
fn subscription_and_connection_endings_release_frozen_and_queued_repair_payloads() {
    for ending in 0..4 {
        let (mut residency, mut session, mut client, limits, _, originals) =
            acknowledged_fixture(1);
        let now = Instant::now();
        residency
            .publish(vec![edited_update(&originals[0], 200)])
            .unwrap();
        session.supply(&mut residency, limits, 8, now).unwrap();
        let ServerControl::Manifest(manifest) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
        else {
            panic!("补丁清单");
        };
        let patch = client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
        session
            .missing_base(
                manifest.id(),
                patch.update.key(),
                patch.update.revision(),
                limits,
                &mut || now,
            )
            .unwrap();
        session.supply(&mut residency, limits, 0, now).unwrap();
        assert!(session.pending_payload_bytes().unwrap() > 0);
        match ending {
            0 | 1 => {
                client
                    .try_send(if ending == 0 {
                        ClientControl::Cancel(manifest.id().subscription())
                    } else {
                        ClientControl::Resync(manifest.id().subscription())
                    })
                    .unwrap();
                session
                    .requests(&mut residency, &mut 1, limits, 8, now)
                    .unwrap();
            }
            2 => {
                let reason = session
                    .supply(&mut residency, limits, 8, now + limits.batch_max_age)
                    .unwrap_err();
                assert!(matches!(reason, DisconnectReason::TimedOut));
                session.disconnect(reason, &mut residency);
            }
            _ => session.disconnect(DisconnectReason::PeerClosed, &mut residency),
        }
        assert_eq!(session.pending_payload_bytes().unwrap(), 0);
        assert!(session.subscriptions.is_empty());
    }
}

// 错误目标不登记修复意图，原批与冻结费用完整保留。
#[test]
fn invalid_repair_identity_preserves_the_original_batch_reservation() {
    let (mut residency, mut session, mut client, limits, _, originals) = acknowledged_fixture(1);
    let now = Instant::now();
    residency
        .publish(vec![edited_update(&originals[0], 200)])
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(manifest) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("补丁清单");
    };
    let patch = client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    let before = session.pending_payload_bytes().unwrap();
    assert!(matches!(
        session.missing_base(
            manifest.id(),
            space::ChunkKey::new(SpaceId(1), [99, 0, 0]).unwrap(),
            patch.update.revision(),
            limits,
            &mut || now
        ),
        Err(DisconnectReason::InvalidRequest)
    ));
    assert!(matches!(
        session.missing_base(
            manifest.id(),
            patch.update.key(),
            originals[0].revision_id(),
            limits,
            &mut || now
        ),
        Err(DisconnectReason::InvalidRequest)
    ));
    assert_eq!(session.pending_payload_bytes().unwrap(), before);
    assert!(
        session
            .subscriptions
            .values()
            .all(|subscription| subscription.delivery.is_none())
    );
}
