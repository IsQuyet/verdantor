//! 同一活会话内由宿主确认的自由飞行和安全落脚。

use std::{
    thread,
    time::{Duration, Instant},
};

use host::{ServerExitReason, spawn_server_with_motion};
use net::{
    ClientControl, ClientTransport, LocalClient, MotionRejection, MotionStream, MovementSwitch,
    MovementSwitchOutcome, ReceiveError, ReceiveLimits, ServerControl,
};
use replication::{ConnectionEnd, DisconnectReason};
use space::{ChunkKey, Frame, SpaceId};
use world_state::CommitPoint;

use super::motion_connection::{await_stream, configuration, subscribe};
use super::support::{connection, floor_source, pool};

const WAIT: Duration = Duration::from_secs(5);

fn await_switch(client: &mut LocalClient, limits: ReceiveLimits) -> MovementSwitchOutcome {
    let deadline = Instant::now() + WAIT;
    loop {
        match client.try_receive_control(limits) {
            Ok(ServerControl::MovementSwitched(outcome)) => return *outcome,
            Ok(_) | Err(ReceiveError::Empty) => {}
            other => panic!("宿主未交付切换回执：{other:?}"),
        }
        while client.try_receive_chunk(limits).is_ok() {}
        assert!(Instant::now() < deadline, "等待切换回执超时");
        thread::sleep(Duration::from_millis(1));
    }
}

// 拒绝超出批准范围的落脚后，同一连接可从不同于出生点的眼位附近安全站立。
#[test]
fn local_player_can_fly_reject_an_outside_landing_and_walk_again() {
    let (config, motion) = configuration();
    let (generator, _) = floor_source(None);
    let host = spawn_server_with_motion(config, generator, pool(1), motion).unwrap();
    let (mut client, transport) = connection();
    let receipt = host.acceptor().accept_local_player(transport).unwrap();
    let limits = config.sessions.receive;
    let session = receipt.session();
    subscribe(&mut client, session);
    client.try_send(ClientControl::SpawnCharacter).unwrap();
    let initial = await_stream(&mut client, limits, |update| match update {
        MotionStream::Spawned { sampled, .. } => Some(sampled),
        unexpected => panic!("地面夹具应先成功出生：{unexpected:?}"),
    });

    client
        .try_send(ClientControl::SwitchMovement(MovementSwitch::Fly))
        .unwrap();
    assert_eq!(
        await_switch(&mut client, limits),
        MovementSwitchOutcome::Flying
    );
    let outside = Frame::from(ChunkKey::new(SpaceId(1), [20, 0, 0]).unwrap());
    let mut center = initial.pose.center();
    center[0] += 3.0;
    let eye = interaction::character_eye(center);
    client
        .try_send(ClientControl::SwitchMovement(MovementSwitch::WalkNear {
            frame: outside,
            eye,
        }))
        .unwrap();
    assert_eq!(
        await_switch(&mut client, limits),
        MovementSwitchOutcome::WalkRejected(MotionRejection::OutsideInterest)
    );
    client
        .try_send(ClientControl::SwitchMovement(MovementSwitch::WalkNear {
            frame: initial.pose.frame(),
            eye,
        }))
        .unwrap();
    let MovementSwitchOutcome::Walking { sampled, .. } = await_switch(&mut client, limits) else {
        panic!("在同一地面附近应能安全恢复行走");
    };
    assert!(sampled.tick > initial.tick);
    assert_eq!(sampled.terrain_at, CommitPoint::baseline(config.run));
    assert_eq!(sampled.pose.frame(), initial.pose.frame());
    assert!((sampled.pose.center()[0] - center[0]).abs() < 1e-5);
    assert!(sampled.pose.ground_normal().is_some());
    assert_eq!(receipt.session(), session);
    assert!(receipt.end().is_none());
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}

// 常规程序化连接没有使用本地自报眼位切换的资格。
#[test]
fn programmatic_connection_cannot_request_a_local_camera_landing() {
    let (config, motion) = configuration();
    let (generator, _) = floor_source(None);
    let host = spawn_server_with_motion(config, generator, pool(1), motion).unwrap();
    let (mut client, transport) = connection();
    let receipt = host.acceptor().accept(transport).unwrap();
    let spawn = motion.spawn.unwrap();
    client
        .try_send(ClientControl::SwitchMovement(MovementSwitch::WalkNear {
            frame: spawn.frame(),
            eye: interaction::character_eye(spawn.center()),
        }))
        .unwrap();
    let deadline = Instant::now() + WAIT;
    while receipt.end().is_none() {
        assert!(
            Instant::now() < deadline,
            "宿主未拒绝普通连接的本地切换请求"
        );
        thread::sleep(Duration::from_millis(1));
    }
    assert!(matches!(
        receipt.end(),
        Some(ConnectionEnd::Disconnected(
            DisconnectReason::InvalidRequest
        ))
    ));
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}
