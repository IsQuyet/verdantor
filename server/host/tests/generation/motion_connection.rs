use std::{
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use character::{Config, Controller, Pose, WalkConfig, WalkIntent};
use edit::{EditCommand, EditContent, EditMode, EditShape, OpId, Precondition};
use host::{
    MotionConfig, ServerConfig, ServerExitReason, spawn_persistent_server_with_motion,
    spawn_server_with_motion,
};
use net::{
    ClientControl, ClientTransport, EditOutcome, InterestCapacity, InterestRequest,
    InterestVersion, LocalClient, MotionBatch, MotionRejection, MotionStream, ReceiveError,
    ReceiveLimits, ServerControl, SessionId, SubscriptionId,
};
use space::{ChunkKey, Frame, SpaceId, WorldPos};
use world_state::CommitPoint;
use worldgen::Generator;

use super::persistence::open_air_world;
use super::support::{Gate, Release, connection, floor_source, pool, server_config, source};

const WAIT: Duration = Duration::from_secs(5);
const SPAWN: [f64; 3] = [12.0, 20.0, 12.0];

pub(super) fn configuration() -> (ServerConfig, MotionConfig) {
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
            jump_speed: 0.0,
            step: config.tick_interval,
        },
        spawn: Some(Pose::new(Frame::from(root()), SPAWN).unwrap()),
        preparations_per_tick: NonZeroUsize::MIN,
    };
    (config, motion)
}

fn root() -> ChunkKey {
    ChunkKey::new(SpaceId(1), [0; 3]).unwrap()
}

pub(super) fn subscribe(client: &mut LocalClient, session: SessionId) {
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

pub(super) fn await_stream<T>(
    client: &mut LocalClient,
    limits: ReceiveLimits,
    accept: impl Fn(MotionStream) -> Option<T>,
) -> T {
    let deadline = Instant::now() + WAIT;
    loop {
        match client.try_receive_control(limits) {
            Ok(ServerControl::CharacterStream(update)) => {
                if let Some(result) = accept(*update) {
                    return result;
                }
            }
            Ok(_) | Err(ReceiveError::Empty) => {}
            other => panic!("权威运动流未能交付：{other:?}"),
        }
        while client.try_receive_chunk(limits).is_ok() {}
        assert!(Instant::now() < deadline, "等待权威运动流超时");
        thread::sleep(Duration::from_millis(1));
    }
}

fn reconnect(
    acceptor: &replication::ServerAcceptor,
) -> (LocalClient, replication::ConnectionReceipt) {
    let (fresh, mut transport) = connection();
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
    (fresh, new_receipt)
}

// 出生所需地形未生成时不发布姿势；断开后新会话从安全出生状态开始。
#[test]
fn running_host_waits_for_spawn_geometry_and_retires_disconnected_character() {
    let (config, motion) = configuration();
    let gate = Arc::new(Gate::default());
    let (generator, started) = floor_source(Some(Arc::clone(&gate)));
    let handle = spawn_server_with_motion(config, generator, pool(1), motion).unwrap();
    let release = Release(gate);
    let acceptor = handle.acceptor();
    let (mut client, transport) = connection();
    let receipt = acceptor.accept(transport).unwrap();
    subscribe(&mut client, receipt.session());
    client.try_send(ClientControl::SpawnCharacter).unwrap();
    started.recv_timeout(WAIT).unwrap();
    let target_tick = handle.completed_ticks() + 3;
    let deadline = Instant::now() + WAIT;
    while handle.completed_ticks() < target_tick {
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(1));
    }
    while let Ok(message) = client.try_receive_control(config.sessions.receive) {
        assert!(
            !matches!(message, ServerControl::CharacterStream(update) if matches!(*update, MotionStream::Spawned { .. })),
            "几何尚未就绪时不可发布出生姿势"
        );
    }
    drop(release);

    let first = await_stream(
        &mut client,
        config.sessions.receive,
        |update| match update {
            MotionStream::Spawned { sampled, .. } => Some(sampled),
            MotionStream::SpawnRejected(reason) => panic!("地形生成后应安全出生：{reason:?}"),
            MotionStream::Progress(_) => panic!("首个流回执应当是出生"),
        },
    );
    assert_eq!(first.terrain_at, CommitPoint::baseline(config.run));
    assert!((first.pose.center()[0] - SPAWN[0]).abs() < 1e-9);
    drop(client);

    let (mut fresh, new_receipt) = reconnect(&acceptor);
    assert_ne!(new_receipt.session(), receipt.session());
    subscribe(&mut fresh, new_receipt.session());
    fresh.try_send(ClientControl::SpawnCharacter).unwrap();
    let restarted = await_stream(&mut fresh, config.sessions.receive, |update| match update {
        MotionStream::Spawned { sampled, .. } => Some(sampled),
        MotionStream::SpawnRejected(reason) => panic!("新会话应能安全出生：{reason:?}"),
        MotionStream::Progress(_) => panic!("首个流回执应当是出生"),
    });
    assert_eq!(restarted.pose, first.pose);
    assert!(matches!(
        handle.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}

fn publish_spawn_obstacle(
    client: &mut LocalClient,
    limits: ReceiveLimits,
    stone: voxel::BlockId,
) -> CommitPoint {
    let obstruction = WorldPos::new(SpaceId(1), [12, 20, 12]);
    client
        .try_send(ClientControl::SubmitEdit(EditCommand {
            op_id: OpId::FIRST,
            shape: EditShape::Box {
                min: obstruction.checked_offset([-1, 0, -1]).unwrap(),
                size: [3, 1, 3],
            },
            mode: EditMode::Place(EditContent::Block(stone)),
            precondition: Precondition::None,
        }))
        .unwrap();
    let deadline = Instant::now() + WAIT;
    loop {
        match client.try_receive_control(limits) {
            Ok(ServerControl::EditOutcome {
                outcome: EditOutcome::Applied { at },
                ..
            }) => break at,
            Ok(ServerControl::EditOutcome { outcome, .. }) => {
                panic!("障碍物编辑被拒绝：{outcome:?}")
            }
            Ok(_) | Err(ReceiveError::Empty) => {}
            Err(error) => panic!("等待编辑回执：{error:?}"),
        }
        while client.try_receive_chunk(limits).is_ok() {}
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(1));
    }
}

// 方块占据旧出生胶囊后，重连应在当前世界的安全地面采用新角色，保留已生效编辑。
#[test]
fn reconnect_lands_safely_after_edit_occupies_the_preferred_spawn() {
    let (config, motion) = configuration();
    let (generator, _) = floor_source(None);
    let stone = generator
        .content()
        .block_id("verdantor:stone_cube")
        .unwrap();
    let handle = spawn_server_with_motion(config, generator, pool(1), motion).unwrap();
    let acceptor = handle.acceptor();
    let (mut client, transport) = connection();
    let receipt = acceptor.accept(transport).unwrap();
    subscribe(&mut client, receipt.session());
    // 等待地形几何准备与首个安全出生，确保后续编辑在已加载的权威区域进行。
    client.try_send(ClientControl::SpawnCharacter).unwrap();
    let _ = await_stream(
        &mut client,
        config.sessions.receive,
        |update| match update {
            MotionStream::Spawned { sampled, .. } => Some(sampled),
            MotionStream::SpawnRejected(reason) => panic!("出生应成功：{reason:?}"),
            MotionStream::Progress(_) => panic!("首个流回执应当是出生"),
        },
    );
    let edit_at = publish_spawn_obstacle(&mut client, config.sessions.receive, stone);
    let deadline = Instant::now() + WAIT;
    drop(client);
    while receipt.end().is_none() {
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(1));
    }
    let (mut fresh, receipt) = reconnect(&acceptor);
    subscribe(&mut fresh, receipt.session());
    fresh.try_send(ClientControl::SpawnCharacter).unwrap();
    let result = await_stream(&mut fresh, config.sessions.receive, |update| match update {
        MotionStream::Spawned { sampled, .. } => Some(sampled),
        MotionStream::SpawnRejected(reason) => panic!("当前地形应能安全出生：{reason:?}"),
        MotionStream::Progress(_) => panic!("首个流回执应当是出生"),
    });
    assert_eq!(result.terrain_at, edit_at);
    assert!(result.pose.ground_normal().is_some());
    assert!(result.pose.center()[1] > SPAWN[1]);
    assert!(matches!(
        handle.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}

// 两个意图在收到任何采用回执前到达，分别在所属 tick 生效；错过的输入不追赶。
#[test]
fn timed_input_is_consumed_once_in_each_target_tick() {
    let (mut config, mut motion) = configuration();
    config.tick_interval = Duration::from_millis(20);
    motion.walk.step = config.tick_interval;
    motion.walk.speed = 25.0;
    let (generator, _) = floor_source(None);
    let host = spawn_server_with_motion(config, generator, pool(1), motion).unwrap();
    let (mut client, receipt) = reconnect(&host.acceptor());
    let limits = config.sessions.receive;
    subscribe(&mut client, receipt.session());
    client.try_send(ClientControl::SpawnCharacter).unwrap();
    let (spawn, capacity) = await_stream(&mut client, limits, |update| match update {
        MotionStream::Spawned {
            sampled,
            future_ticks,
        } => Some((sampled, future_ticks)),
        MotionStream::SpawnRejected(reason) => panic!("地面夹具应成功出生：{reason:?}"),
        MotionStream::Progress(_) => panic!("首个流回执应当是出生"),
    });
    assert!(spawn.pose.ground_normal().is_some());
    let first = NonZeroU64::new(host.completed_ticks() + capacity.get() / 2).unwrap();
    let second = first.checked_add(1).unwrap();
    let forward = WalkIntent::new([1.0, 0.0]).unwrap();
    let reverse = WalkIntent::new([-1.0, 0.0]).unwrap();
    for (tick, intent) in [(first, forward), (second, forward), (second, reverse)] {
        client
            .try_send(ClientControl::MoveCharacterBatch(
                MotionBatch::new(tick, Box::new([intent])).unwrap(),
            ))
            .unwrap();
    }
    let progress = |update, tick| match update {
        MotionStream::Progress(progress) if progress.through_tick() >= tick => {
            Some(progress.sampled())
        }
        _ => None,
    };
    let stepped_once = await_stream(&mut client, limits, |update| progress(update, first));
    let stepped_twice = await_stream(&mut client, limits, |update| progress(update, second));
    assert_eq!(stepped_once.tick, first);
    assert_eq!(stepped_twice.tick, second);
    // 接触求解在格缝可能产生微小浮点位移误差；阈值应远小于半格输入。
    let tolerance = 1e-5;
    assert!((stepped_once.pose.center()[0] - spawn.pose.center()[0] - 0.5).abs() < tolerance);
    assert!(
        (stepped_twice.pose.center()[0] - spawn.pose.center()[0] - 1.0).abs() < tolerance,
        "第二条输入应在目标 tick 推进半格：{spawn:?} → {stepped_once:?} → {stepped_twice:?}"
    );

    client
        .try_send(ClientControl::MoveCharacterBatch(
            MotionBatch::new(first, Box::new([reverse])).unwrap(),
        ))
        .unwrap();
    let idle = await_stream(&mut client, limits, |update| {
        progress(update, second.checked_add(3).unwrap())
    });
    assert!((idle.pose.center()[0] - stepped_twice.pose.center()[0]).abs() < tolerance);

    // 从角色脚下移除支撑，之后不再提交任何运动输入。宿主仍按新发布地形推进重力。
    client
        .try_send(ClientControl::SubmitEdit(EditCommand {
            op_id: OpId::FIRST,
            shape: EditShape::Box {
                min: WorldPos::new(SpaceId(1), [11, 16, 10]),
                size: [5, 1, 5],
            },
            mode: EditMode::Remove(voxel::ColumnKind::Block),
            precondition: Precondition::None,
        }))
        .unwrap();
    let falling = await_stream(&mut client, limits, |update| match update {
        MotionStream::Progress(progress) => {
            let sampled = progress.sampled();
            (sampled
                .terrain_at
                .compare(idle.terrain_at)
                .is_ok_and(std::cmp::Ordering::is_gt)
                && sampled.pose.center()[1] < idle.pose.center()[1] - 0.01)
                .then_some(sampled)
        }
        _ => None,
    });
    assert!(falling.pose.ground_normal().is_none());
    assert!((falling.pose.center()[0] - idle.pose.center()[0]).abs() < tolerance);
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}

// 未批准地形时出生被拒绝；建立兴趣后同一会话可重新请求并成功出生。
#[test]
fn running_host_rejects_spawn_before_interest_and_recovers_after_subscription() {
    let (config, motion) = configuration();
    let (generator, _) = floor_source(None);
    let handle = spawn_server_with_motion(config, generator, pool(1), motion).unwrap();
    let (mut client, transport) = connection();
    let receipt = handle.acceptor().accept(transport).unwrap();
    client.try_send(ClientControl::SpawnCharacter).unwrap();
    assert_eq!(
        await_stream(
            &mut client,
            config.sessions.receive,
            |update| match update {
                MotionStream::SpawnRejected(reason) => Some(reason),
                _ => None,
            }
        ),
        MotionRejection::OutsideInterest
    );
    subscribe(&mut client, receipt.session());
    client.try_send(ClientControl::SpawnCharacter).unwrap();
    let sampled = await_stream(
        &mut client,
        config.sessions.receive,
        |update| match update {
            MotionStream::Spawned { sampled, .. } => Some(sampled),
            MotionStream::SpawnRejected(reason) => panic!("建立兴趣后应能出生：{reason:?}"),
            MotionStream::Progress(_) => panic!("应先收到出生回执"),
        },
    );
    assert_eq!(sampled.terrain_at, CommitPoint::baseline(config.run));
    assert!(matches!(
        handle.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}

// 完整地形内没有可用支撑时回报明确的出生失败，且不会创建角色进度。
#[test]
fn spawn_search_exhaustion_has_a_distinct_response() {
    let (config, motion) = configuration();
    let (generator, _) = source(None, false);
    let handle = spawn_server_with_motion(config, generator, pool(1), motion).unwrap();
    let (mut client, transport) = connection();
    let receipt = handle.acceptor().accept(transport).unwrap();
    subscribe(&mut client, receipt.session());
    client.try_send(ClientControl::SpawnCharacter).unwrap();
    assert_eq!(
        await_stream(
            &mut client,
            config.sessions.receive,
            |update| match update {
                MotionStream::SpawnRejected(reason) => Some(reason),
                _ => None,
            }
        ),
        MotionRejection::NoSafeSpawn
    );
    assert!(matches!(
        handle.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}

// 持久宿主重开后选择的是磁盘恢复的权威地形上的落点，且首次输入属于新运行。
#[test]
fn reopening_persistent_host_lands_on_the_saved_edit() {
    let (mut config, motion) = configuration();
    let (generator, _) = floor_source(None);
    let stone = generator
        .content()
        .block_id("verdantor:stone_cube")
        .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let world = config.run.world;
    let opened = open_air_world(dir.path(), world, &generator, true);
    config.run = opened.run;
    let host = spawn_persistent_server_with_motion(
        config,
        Arc::clone(&generator),
        pool(1),
        opened,
        motion,
    )
    .unwrap();
    let (mut client, receipt) = reconnect(&host.acceptor());
    subscribe(&mut client, receipt.session());
    client.try_send(ClientControl::SpawnCharacter).unwrap();
    let first = await_stream(
        &mut client,
        config.sessions.receive,
        |update| match update {
            MotionStream::Spawned { sampled, .. } => Some(sampled),
            MotionStream::SpawnRejected(reason) => panic!("出生应成功：{reason:?}"),
            MotionStream::Progress(_) => panic!("应先收到出生回执"),
        },
    );
    let edited = publish_spawn_obstacle(&mut client, config.sessions.receive, stone);
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));

    let opened = open_air_world(dir.path(), world, &generator, false);
    config.run = opened.run;
    let restored = opened.published;
    assert_eq!(restored.seq(), edited.seq());
    assert_ne!(restored.run(), edited.run());
    let host =
        spawn_persistent_server_with_motion(config, generator, pool(1), opened, motion).unwrap();
    let (mut client, reopened) = reconnect(&host.acceptor());
    subscribe(&mut client, reopened.session());
    client.try_send(ClientControl::SpawnCharacter).unwrap();
    let landing = await_stream(
        &mut client,
        config.sessions.receive,
        |update| match update {
            MotionStream::Spawned { sampled, .. } => Some(sampled),
            MotionStream::SpawnRejected(reason) => panic!("恢复地形上应能出生：{reason:?}"),
            MotionStream::Progress(_) => panic!("应先收到出生回执"),
        },
    );
    assert_ne!(reopened.session(), receipt.session());
    assert_eq!(landing.terrain_at, restored);
    assert!(landing.pose.ground_normal().is_some());
    assert!(landing.pose.center()[1] > first.pose.center()[1] + 3.0);
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}
