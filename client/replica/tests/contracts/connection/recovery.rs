use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use bevy_app::App;
use content::ContentChunk;
use net::{
    BatchChange, ChunkResult, ClientControl, ClientTransport, LocalClient, PayloadSharing,
    ReceiveError, SendRejected, ServerControl, ServerTransport,
};
use replica::{
    ClientError, ClientFault, ClientSession, ConnectionStatus, GroupId, ReplicaError, SyncState,
    install_client,
};
use voxel::{ChunkData, Lookup, VoxelSample};
use world_state::{ChunkSnapshot, GenerationId, WorldRun};

use super::super::fixtures::{at, batch, content, key, receive_limits, run};
use super::fixtures::{app, connection, establish, limits, manifest, request, session};

// 错误基底只为相关组重建快照且采用前保留旧视图。
#[test]
fn base_mismatch_resnapshots_only_the_affected_group_and_preserves_view_until_adoption() {
    let (mut app, mut server) = app(limits(), 8);
    let left = establish(&mut app, &mut server, GroupId(0), 0);
    let right = establish(&mut app, &mut server, GroupId(1), 1);
    let old = Arc::clone(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .confirmed(),
    );
    server
        .try_send_control(manifest(
            left,
            2,
            BatchChange::Delta {
                base: at(7),
                target: at(8),
            },
            0,
        ))
        .unwrap();
    app.update();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Resync(left)
    );
    let ClientControl::Subscribe {
        subscription: next, ..
    } = server.try_receive(receive_limits()).unwrap()
    else {
        panic!("新完整快照需求");
    };
    let client = app.world().resource::<ClientSession>();
    assert_ne!(next, left);
    assert!(Arc::ptr_eq(
        client.replica(GroupId(0)).unwrap().confirmed(),
        &old
    ));
    assert_eq!(client.replica(GroupId(1)).unwrap().subscription(), right);
    assert_eq!(
        client.replica(GroupId(1)).unwrap().state(),
        SyncState::Following
    );
}

// 连续恢复失败按预算结束连接而不无限创建订阅。
#[test]
fn repeated_recovery_failures_end_connection_at_budget_without_unbounded_subscriptions() {
    let cfg = limits();
    let (mut app, mut server) = app(cfg, 8);
    let mut sub = request(&mut app, GroupId(0), 0);
    app.update();
    server.try_receive(receive_limits()).unwrap();
    for attempt in 0..=cfg.resync_attempts.get() {
        server
            .try_send_control(manifest(sub, 1, BatchChange::Snapshot { at: at(0) }, 0))
            .unwrap();
        app.update();
        let expired = Instant::now() + Duration::from_secs(10);
        assert!(matches!(
            app.world_mut()
                .resource_mut::<ClientSession>()
                .prepare(GroupId(0), expired),
            Err(ReplicaError::TimedOut)
        ));
        app.update();
        if attempt < cfg.resync_attempts.get() {
            assert_eq!(
                server.try_receive(receive_limits()).unwrap(),
                ClientControl::Resync(sub)
            );
            let ClientControl::Subscribe { subscription, .. } =
                server.try_receive(receive_limits()).unwrap()
            else {
                panic!("恢复请求");
            };
            sub = subscription;
        }
    }
    let client = app.world().resource::<ClientSession>();
    assert_eq!(
        client.status(),
        ConnectionStatus::Failed(ClientFault::ResyncLimit { group: GroupId(0) })
    );
    assert_eq!(client.group_count(), 1);
    assert!(client.replica(GroupId(0)).unwrap().confirmed().is_empty());
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Disconnected)
    );
}

// 非法来源明确结束连接并保留最后完整确认。
#[test]
fn invalid_sources_fail_connection_and_preserve_last_complete_confirmation() {
    let (mut app, mut server) = app(limits(), 8);
    let sub = establish(&mut app, &mut server, GroupId(0), 0);
    let old = Arc::clone(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .confirmed(),
    );
    server
        .try_send_control(manifest(
            sub,
            2,
            BatchChange::Delta {
                base: at(0),
                target: at(1),
            },
            0,
        ))
        .unwrap();
    server
        .try_send_chunk(ChunkResult {
            batch: batch(sub, 2),
            update: world_state::ChunkUpdate::full(ChunkSnapshot::baseline(
                WorldRun {
                    epoch: run().epoch.next().unwrap(),
                    ..run()
                },
                key(0),
                GenerationId::from_hash(blake3::hash(b"other")),
                ContentChunk::new(content(), ChunkData::uniform(VoxelSample::AIR)).unwrap(),
            )),
        })
        .unwrap();
    app.update();
    let mut client = app.world_mut().resource_mut::<ClientSession>();
    let expected = ConnectionStatus::Failed(ClientFault::Replica {
        group: GroupId(0),
        error: ReplicaError::SourceMismatch,
    });
    assert_eq!(client.status(), expected);
    client.disconnect();
    assert_eq!(client.status(), expected);
    assert!(Arc::ptr_eq(
        client.replica(GroupId(0)).unwrap().confirmed(),
        &old
    ));
}

// 重复安装不会覆盖现有连接或已接纳需求。
#[test]
fn repeated_installation_preserves_existing_connection_and_requests() {
    let (mut app, mut server) = app(limits(), 8);
    let first = request(&mut app, GroupId(0), 0);
    assert_eq!(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .subscription(),
        first
    );
    let (transport, _) = connection(8);
    assert_eq!(
        install_client(
            &mut app,
            ClientSession::new(run(), content(), session(), limits(), transport).unwrap()
        ),
        Err(ClientError::AlreadyInstalled)
    );
    app.update();
    assert!(
        matches!(server.try_receive(receive_limits()).unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == first)
    );
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
}

struct DisconnectOnSend {
    inner: LocalClient,
    failed: Arc<AtomicBool>,
}

impl ClientTransport for DisconnectOnSend {
    fn payload_sharing(&self) -> PayloadSharing {
        self.inner.payload_sharing()
    }

    fn try_send(&mut self, message: ClientControl) -> Result<(), SendRejected<ClientControl>> {
        if self.failed.load(Ordering::Acquire) {
            Err(SendRejected::Disconnected(message))
        } else {
            self.inner.try_send(message)
        }
    }

    fn try_receive_control(
        &mut self,
        limits: net::ReceiveLimits,
    ) -> Result<ServerControl, ReceiveError> {
        self.inner.try_receive_control(limits)
    }

    fn try_receive_chunk(
        &mut self,
        limits: net::ReceiveLimits,
    ) -> Result<ChunkResult, ReceiveError> {
        self.inner.try_receive_chunk(limits)
    }
}

// 发送时发现断开也会作废全部在途候选而非只改连接标志。
#[test]
fn disconnect_on_send_invalidates_inflight_candidates_not_only_connection_status() {
    let (transport, mut server) = connection(8);
    let failed = Arc::new(AtomicBool::new(false));
    let mut app = App::new();
    install_client(
        &mut app,
        ClientSession::new(
            run(),
            content(),
            session(),
            limits(),
            DisconnectOnSend {
                inner: transport,
                failed: Arc::clone(&failed),
            },
        )
        .unwrap(),
    )
    .unwrap();
    let sub = establish(&mut app, &mut server, GroupId(0), 0);
    let old = Arc::clone(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .confirmed(),
    );
    let next = request(&mut app, GroupId(0), 1);
    assert_eq!(next, sub);
    failed.store(true, Ordering::Release);
    app.update();
    let client = app.world().resource::<ClientSession>();
    assert_eq!(client.status(), ConnectionStatus::Disconnected);
    assert_eq!(
        client.replica(GroupId(0)).unwrap().state(),
        SyncState::NeedsResync
    );
    assert!(Arc::ptr_eq(
        client.replica(GroupId(0)).unwrap().confirmed(),
        &old
    ));
    assert!(matches!(
        client
            .replica(GroupId(0))
            .unwrap()
            .confirmed()
            .snapshot(key(0)),
        Lookup::Known(_)
    ));
}
