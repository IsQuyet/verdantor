use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};

use net::{
    ChunkResult, ClientControl, ClientTransport, PayloadSharing, ReceiveError, ReceiveLimits,
    SendRejected, ServerControl, ServerTransport,
};
use space::{ChunkKey, SpaceId, VoxelBox};

use super::super::Session;
use super::owner_repair::initial_patch_fixture;
use crate::{
    ConnectionEnd, DisconnectReason,
    admission::ConnectionResponsibility,
    tests::{
        publication::{acknowledged_fixture, edited_update},
        support::RECEIVE_LIMITS,
    },
};

// 丢失世界兴趣登记明确拒绝，切点前进也不冻结空批或吞掉确认事实。
#[test]
fn missing_world_interest_registration_rejects_supply_without_advancing_confirmed() {
    let (mut residency, mut session, mut client, limits, initial, originals) =
        acknowledged_fixture(1);
    let now = Instant::now();
    let id = initial.id().subscription();
    let interest = session.subscriptions[&id.serial().get()].interest;
    let confirmed = session.subscriptions[&id.serial().get()]
        .reconciliation
        .confirmed_position();
    assert!(residency.remove_interest(interest));
    let key = originals[0].key();
    let bounds = VoxelBox::new(key.origin(), space::RegionId::from(key).max_inclusive()).unwrap();
    residency
        .set_interest(
            world::InterestId(99),
            bounds,
            bounds,
            0,
            world::InterestOrder::RangeMidpoint,
        )
        .unwrap();
    residency
        .publish(vec![edited_update(&originals[0], 200)])
        .unwrap();
    assert!(matches!(
        session.supply(&mut residency, limits, 8, now),
        Err(DisconnectReason::InvalidRequest)
    ));
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
    assert!(matches!(
        client.try_receive_chunk(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    ));
    let subscription = &session.subscriptions[&id.serial().get()];
    assert_eq!(subscription.reconciliation.confirmed_position(), confirmed);
    assert!(!subscription.reconciliation.has_pending());
    assert!(subscription.delivery.is_none());
}

struct OversizedReceiver {
    calls: Arc<AtomicUsize>,
    seen: Arc<Mutex<Vec<ReceiveLimits>>>,
}

impl ServerTransport for OversizedReceiver {
    fn payload_sharing(&self) -> PayloadSharing {
        PayloadSharing::Encoded
    }
    fn try_send_control(
        &mut self,
        _message: ServerControl,
    ) -> Result<(), SendRejected<ServerControl>> {
        Ok(())
    }
    fn try_send_chunk(&mut self, _message: ChunkResult) -> Result<(), SendRejected<ChunkResult>> {
        Ok(())
    }
    fn try_receive(&mut self, limits: ReceiveLimits) -> Result<ClientControl, ReceiveError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.seen.lock().unwrap().push(limits);
        Err(ReceiveError::TooLarge)
    }
}

// 输入超限立即退役连接；同一调用的剩余预算和后续调用都不再接收，旧 LastFact 随退休释放。
#[test]
fn oversized_receive_stops_all_further_reads_and_retires_last_fact() {
    let (mut residency, mut session, _client, mut limits, _, _) = acknowledged_fixture(1);
    assert!(session.last_fact.is_some());
    limits.receive = ReceiveLimits {
        owned_bytes: std::num::NonZeroUsize::new(1024).unwrap(),
        construction_extra_bytes: 32,
    };
    let calls = Arc::new(AtomicUsize::new(0));
    let seen = Arc::new(Mutex::new(Vec::new()));
    session.connection = Some(Box::new(OversizedReceiver {
        calls: Arc::clone(&calls),
        seen: Arc::clone(&seen),
    }));
    let now = Instant::now();
    assert!(matches!(
        session.requests(&mut residency, &mut 1, limits, 8, now),
        Err(DisconnectReason::MessageTooLarge)
    ));
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert_eq!(seen.lock().unwrap().as_slice(), &[limits.receive]);
    assert!(session.connection.is_none());
    assert!(session.last_fact.is_none());
    assert!(session.subscriptions.is_empty());
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    assert_eq!(calls.load(Ordering::Relaxed), 1);
}

// 输入限额组合涵盖独立 LastFact 和当前输入，乘加溢出在启动前拒绝。
#[test]
fn receive_configuration_counts_last_fact_and_current_input_with_checked_arithmetic() {
    let (_, _, _, mut limits) = crate::tests::publication::publication_fixture();
    limits.receive = ReceiveLimits {
        owned_bytes: std::num::NonZeroUsize::new(1024).unwrap(),
        construction_extra_bytes: 13,
    };
    assert_eq!(
        limits.receive_combined_bytes(),
        Some(
            2 * 1024 + 13 + size_of::<Session>() - size_of::<ClientControl>()
                + ConnectionResponsibility::terminal_bytes()
        )
    );
    limits.receive.owned_bytes = std::num::NonZeroUsize::MAX;
    assert_eq!(limits.receive_combined_bytes(), None);
}

// 共同退役释放连接及冻结同步责任，宿主结束通过独立终态表达。
#[test]
fn retirement_releases_synchronization_owners_without_recording_a_connection_fault() {
    let (mut residency, mut session, mut client, limits, manifest, _, now) =
        initial_patch_fixture();
    let interest = session.subscriptions[&manifest.id().subscription().serial().get()].interest;
    assert!(session.last_fact.is_some());
    assert!(!session.interests.is_empty());
    assert!(session.pending_payload_bytes().unwrap() > 0);
    assert!(residency.stats().desired > 0);

    session.retire(&mut residency);

    assert!(session.connection.is_none());
    assert!(session.last_fact.is_none());
    assert!(session.subscriptions.is_empty());
    assert!(session.interests.is_empty());
    assert_eq!(session.cached_entries(), 0);
    assert_eq!(session.pending_payload_bytes().unwrap(), 0);
    assert!(!residency.remove_interest(interest));
    assert_eq!(residency.stats().desired, 0);
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Disconnected)
    );
    assert!(matches!(
        client.try_receive_chunk(RECEIVE_LIMITS),
        Err(ReceiveError::Disconnected)
    ));
    session.supply(&mut residency, limits, 0, now).unwrap();
    let receipt = session.receipt();
    session.finish(&mut residency);
    assert_eq!(receipt.session(), manifest.id().subscription().session());
    assert!(matches!(receipt.end(), Some(ConnectionEnd::HostEnded)));
}

// 宿主结束只撤销逻辑兴趣；真实在途凭证到完成确认时归还，原有连接终态完整保留。
#[test]
fn finishing_a_session_preserves_report_reasons_and_physical_inflight_work() {
    for disconnected in [false, true] {
        let (mut residency, mut session, _client, _, manifest, _) = acknowledged_fixture(1);
        let id = manifest.id().subscription();
        let first = ChunkKey::new(SpaceId(1), [0, 32, 0]).unwrap();
        let last = ChunkKey::new(SpaceId(1), [1, 32, 0]).unwrap();
        let bounds =
            VoxelBox::new(first.origin(), space::RegionId::from(last).max_inclusive()).unwrap();
        session.fixture_range(&mut residency, id, bounds, bounds, 0);
        let job = residency.load_requests(1).unwrap().pop().unwrap();
        assert_eq!(residency.stats().in_flight, 1);
        if disconnected {
            session.disconnect(DisconnectReason::TimedOut, &mut residency);
        }

        let receipt = session.receipt();
        session.finish(&mut residency);

        assert_eq!(receipt.session(), id.session());
        if disconnected {
            assert!(matches!(
                receipt.end(),
                Some(ConnectionEnd::Disconnected(DisconnectReason::TimedOut))
            ));
        } else {
            assert!(matches!(receipt.end(), Some(ConnectionEnd::HostEnded)));
        }
        assert_eq!(residency.stats().desired, 0);
        assert_eq!(residency.stats().in_flight, 1);
        assert_eq!(
            residency.complete(job.cancel()).unwrap(),
            world::InstallOutcome::Stale
        );
        assert_eq!(residency.stats().in_flight, 0);
    }
}
