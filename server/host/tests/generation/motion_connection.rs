use std::{
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use character::{Config, Controller, Pose, WalkConfig, WalkIntent};
use host::{MotionConfig, ServerConfig, ServerExitReason, spawn_server_with_motion};
use net::{
    ClientControl, ClientTransport, InterestCapacity, InterestRequest, InterestVersion,
    LocalClient, MotionInput, MotionRejection, MotionResponse, MotionSnapshot, ReceiveError,
    ReceiveLimits, ServerControl, SessionId, SubscriptionId,
};
use space::{ChunkKey, Frame, SpaceId};
use world_state::CommitPoint;

use super::support::{Gate, Release, connection, pool, server_config, source};

const WAIT: Duration = Duration::from_secs(5);
const SPAWN: [f64; 3] = [12.0, 20.0, 12.0];

fn configuration() -> (ServerConfig, MotionConfig) {
    let mut config = server_config();
    let count = |n| NonZeroUsize::new(n).unwrap();
    config.tick_interval = Duration::from_millis(5);
    config.residency.max_interest_work = count(64);
    config.residency.max_resident_chunks = count(64);
    config.sessions.interest.max_input_halo = 1;
    config.sessions.held_chunks_per_subscription = count(64);
    config.sessions.audit = replication::AuditLimits::for_capacity(count(64), WAIT).unwrap();
    config.sessions.cache = replication::CacheLimits::for_capacity(count(64), WAIT).unwrap();
    let motion = MotionConfig {
        controller: Controller::new(Config {
            half_segment: 0.5,
            radius: 0.25,
            clearance: 0.02,
            step_height: 0.55,
            snap_distance: 0.1,
            max_slope: std::f64::consts::FRAC_PI_4,
        })
        .unwrap(),
        walk: WalkConfig {
            speed: 100.0,
            gravity: 10.0,
            max_fall_speed: 20.0,
            step: config.tick_interval,
        },
        spawn: Pose::new(Frame::from(root()), SPAWN).unwrap(),
        preparations_per_tick: NonZeroUsize::MIN,
    };
    (config, motion)
}

fn root() -> ChunkKey {
    ChunkKey::new(SpaceId(1), [0; 3]).unwrap()
}

fn subscribe(client: &mut LocalClient, session: SessionId) {
    client
        .try_send(ClientControl::Subscribe {
            subscription: SubscriptionId::new(session, NonZeroU64::MIN),
            request: InterestRequest::new(
                InterestVersion::new(NonZeroU64::MIN),
                root(),
                0,
                1,
                0,
                0,
                InterestCapacity::new(64, 64, 64),
            ),
        })
        .unwrap();
}

fn send(client: &mut LocalClient, seq: u64) {
    client
        .try_send(ClientControl::MoveCharacter(MotionInput {
            sequence: NonZeroU64::new(seq).unwrap(),
            intent: WalkIntent::new([1.0, 0.0]).unwrap(),
        }))
        .unwrap();
}

fn next_motion(client: &mut LocalClient, limits: ReceiveLimits) -> MotionResponse {
    let deadline = Instant::now() + WAIT;
    loop {
        match client.try_receive_control(limits) {
            Ok(ServerControl::CharacterMotion(response)) => return *response,
            Ok(_) | Err(ReceiveError::Empty) => {}
            other => panic!("权威运动回执未能交付：{other:?}"),
        }
        while client.try_receive_chunk(limits).is_ok() {}
        assert!(Instant::now() < deadline, "等待权威运动回执超时");
        thread::sleep(Duration::from_millis(1));
    }
}

fn applied(client: &mut LocalClient, limits: ReceiveLimits) -> MotionSnapshot {
    let result = next_motion(client, limits);
    let MotionResponse::Applied(snapshot) = result else {
        panic!("应采用角色步，实际为 {result:?}");
    };
    snapshot
}

// 已批准但尚未生成的地形不提前确认请求；重连以新会话角色和输入前缀从出生姿势开始。
#[test]
fn running_host_waits_for_geometry_and_reclaims_disconnected_character() {
    let (config, motion) = configuration();
    let gate = Arc::new(Gate::default());
    let release = Release(Arc::clone(&gate));
    let (generator, started) = source(Some(gate), false);
    let handle = spawn_server_with_motion(config, generator, pool(1), motion).unwrap();
    let acceptor = handle.acceptor();
    let (mut client, transport) = connection();
    let receipt = acceptor.accept(transport).unwrap();
    subscribe(&mut client, receipt.session());
    send(&mut client, 1);
    started.recv_timeout(WAIT).unwrap();
    let target_tick = handle.completed_ticks() + 3;
    let deadline = Instant::now() + WAIT;
    while handle.completed_ticks() < target_tick {
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(1));
    }
    while let Ok(message) = client.try_receive_control(config.sessions.receive) {
        assert!(
            !matches!(message, ServerControl::CharacterMotion(_)),
            "几何尚未就绪时不可确认"
        );
    }
    drop(release);

    let first = applied(&mut client, config.sessions.receive);
    assert_eq!(first.through_input, Some(NonZeroU64::MIN));
    assert_eq!(first.terrain_at, CommitPoint::baseline(config.run));
    assert!((first.pose.center()[0] - SPAWN[0] - 0.5).abs() < 1e-9);
    send(&mut client, 2);
    let second = applied(&mut client, config.sessions.receive);
    assert_eq!(second.through_input.map(NonZeroU64::get), Some(2));
    assert!(second.tick > first.tick);
    assert!((second.pose.center()[0] - SPAWN[0] - 1.0).abs() < 1e-9);
    drop(client);

    let (mut fresh, mut transport) = connection();
    let deadline = Instant::now() + WAIT;
    let new_receipt = loop {
        match acceptor.accept(transport) {
            Ok(receipt) => break receipt,
            Err(replication::AcceptRejected::Full(returned)) => transport = returned,
            Err(other) => panic!("宿主在角色断开后应继续接纳：{other:?}"),
        }
        assert!(Instant::now() < deadline, "断开的会话未释放接纳槽位");
        thread::sleep(Duration::from_millis(1));
    };
    assert_ne!(new_receipt.session(), receipt.session());
    subscribe(&mut fresh, new_receipt.session());
    send(&mut fresh, 1);
    let restarted = applied(&mut fresh, config.sessions.receive);
    assert_eq!(restarted.pose, first.pose);
    assert_eq!(restarted.through_input, first.through_input);
    assert!(matches!(
        handle.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}

// 未批准地形时明确拒绝，连接仍可建立兴趣后重送同一输入。
#[test]
fn running_host_rejects_motion_before_interest_without_consuming_input() {
    let (config, motion) = configuration();
    let (generator, _) = source(None, false);
    let handle = spawn_server_with_motion(config, generator, pool(1), motion).unwrap();
    let (mut client, transport) = connection();
    let receipt = handle.acceptor().accept(transport).unwrap();
    send(&mut client, 1);
    assert_eq!(
        next_motion(&mut client, config.sessions.receive),
        MotionResponse::Rejected {
            sequence: NonZeroU64::MIN,
            reason: MotionRejection::OutsideInterest
        }
    );
    subscribe(&mut client, receipt.session());
    send(&mut client, 1);
    assert_eq!(
        applied(&mut client, config.sessions.receive).through_input,
        Some(NonZeroU64::MIN)
    );
    assert!(matches!(
        handle.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}
