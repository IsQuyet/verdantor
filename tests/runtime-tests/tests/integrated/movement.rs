use std::{
    num::NonZeroU64,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use bevy_app::App;
use character::{Config, Controller, Pose, WalkConfig, WalkIntent, Walker};
use host::{MotionConfig, ServerExitReason, spawn_server_with_motion};
use mesh::{InteractionGeometry, InteractionScratch};
use net::MotionProgress;
use query::TerrainChunk;
use replica::{ClientSession, ConfirmedView, ConnectionStatus, MotionReplay};
use space::{ChunkKey, ChunkRange, Frame, SpaceId, WorldPos};
use voxel::Lookup;
use worldgen::{Generator, TerrainBindings, TerrainGenerator, TerrainParameters};

use super::fixtures::{
    ASYNC_WAIT, VIEW_GROUP, await_view, client, config, confirmed, connection, count, pool, source,
    subscription,
};

const FLOOR: i64 = 40;

fn wait_for_sample(app: &mut App, from: NonZeroU64) -> MotionProgress {
    let deadline = Instant::now() + ASYNC_WAIT;
    loop {
        app.update();
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        assert_eq!(client.status(), ConnectionStatus::Online);
        assert_eq!(client.take_motion_rejection(), None, "夹具应能安全出生");
        let progress = client.motion_stream_progress();
        if let Some(progress) = progress
            && progress.sampled().tick >= from
        {
            return progress;
        }
        assert!(
            Instant::now() < deadline,
            "tick {from} 未取得权威样本：{progress:?}"
        );
        thread::sleep(Duration::from_millis(1));
    }
}

fn flat_source() -> Arc<TerrainGenerator> {
    Arc::new(
        TerrainGenerator::new(
            Arc::clone(source(false).content()),
            TerrainParameters {
                base_height: FLOOR,
                relief: 0,
                caves: false,
                ..TerrainParameters::default()
            },
            &TerrainBindings::default(),
        )
        .unwrap(),
    )
}

fn collision_from(view: &ConfirmedView, root: ChunkKey) -> TerrainChunk {
    let geometry = InteractionGeometry::build(
        root,
        |key| match view.snapshot(key) {
            Lookup::Known(snapshot) => Lookup::Known(snapshot.clone()),
            Lookup::NotResident => Lookup::NotResident,
        },
        &mut InteractionScratch::default(),
        8 << 20,
    )
    .unwrap();
    TerrainChunk::build(Arc::new(geometry)).unwrap()
}

// 客户端先预测尚未发送的两个未来槽，真实宿主按目标步采用后收敛到相同位置。
#[test]
fn client_predicts_buffered_steps_and_converges_to_the_running_host() {
    let root = ChunkKey::containing(WorldPos::new(SpaceId(1), [0, FLOOR, 0]));
    let mut cfg = config();
    cfg.tick_interval = Duration::from_millis(20);
    let generator = flat_source();
    let controller = Controller::new(Config {
        half_segment: 0.3,
        radius: 0.2,
        clearance: 0.02,
        step_height: 0.0,
        snap_distance: 0.0,
        max_slope: 0.7,
    })
    .unwrap();
    let walk = WalkConfig {
        speed: 5.0,
        gravity: 10.0,
        max_fall_speed: 20.0,
        jump_speed: 0.0,
        step: cfg.tick_interval,
    };
    // 搜索深度含胶囊边界；起点和落点均留在已批准的根区块中。
    let spawn = Pose::new(Frame::from(root), [12.0, 16.0, 12.0]).unwrap();
    let host = spawn_server_with_motion(
        cfg,
        Arc::clone(&generator),
        pool(),
        MotionConfig {
            controller,
            walk,
            spawn: Some(spawn),
            preparations_per_tick: count(1),
        },
    )
    .unwrap();
    let (transport, server) = connection(16);
    let receipt = host.acceptor().accept(server).unwrap();
    let sub = subscription(receipt.session(), 1);
    let mut app = client(transport, Arc::clone(generator.content()), sub);
    {
        let mut session = app.world_mut().resource_mut::<ClientSession>();
        assert_eq!(session.request(VIEW_GROUP, root, 0, 1, 0, 0).unwrap(), sub);
        session
            .enable_motion_stream(Walker::new(controller, walk).unwrap(), count(8))
            .unwrap();
    }
    let keys = ChunkRange::around(root, 1).keys().collect::<Vec<_>>();
    await_view(&mut app, VIEW_GROUP, sub, &keys);
    let terrain = collision_from(confirmed(&app), root);
    let intent = WalkIntent::new([1.0, 0.0]).unwrap();
    app.world_mut()
        .resource_mut::<ClientSession>()
        .request_motion_spawn()
        .unwrap();
    let spawn = wait_for_sample(&mut app, NonZeroU64::MIN);
    let baseline = wait_for_sample(&mut app, spawn.through_tick().checked_add(2).unwrap());
    let first = baseline.through_tick().checked_add(4).unwrap();
    let last = first.checked_add(1).unwrap();
    let predicted = {
        let mut session = app.world_mut().resource_mut::<ClientSession>();
        for tick in [first, last] {
            session.queue_motion_at(tick, intent).unwrap();
        }
        let replay = session
            .replay_motion_stream(VIEW_GROUP, 0, |key| (key == root).then_some(&terrain))
            .unwrap();
        let MotionReplay::Resolved(pose) = replay else {
            panic!("已确认地形应能完成预测：{replay:?}");
        };
        let start = baseline.sampled().pose;
        let planned = 2.0 * walk.speed * walk.step.as_secs_f64();
        assert!((pose.center()[0] - start.center()[0] - planned).abs() < 1e-5);
        pose
    };
    let sampled = wait_for_sample(&mut app, last).sampled();
    assert_eq!(sampled.pose.frame(), predicted.frame());
    for (actual, expected) in sampled.pose.center().into_iter().zip(predicted.center()) {
        assert!(
            (actual - expected).abs() < 1e-5,
            "预测 {predicted:?} 与权威 {sampled:?} 未收敛"
        );
    }
    let mut session = app.world_mut().resource_mut::<ClientSession>();
    assert_eq!(
        session
            .replay_motion_stream(VIEW_GROUP, 0, |_| panic!("无有效未来输入时不应查询新几何"))
            .unwrap(),
        MotionReplay::Resolved(sampled.pose)
    );
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}
