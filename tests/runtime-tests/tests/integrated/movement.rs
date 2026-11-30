use std::{
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use bevy_app::App;
use character::{Config, Controller, Pose, WalkConfig, WalkIntent, Walker};
use host::{MotionConfig, ServerExitReason, spawn_server_with_motion};
use mesh::{InteractionGeometry, InteractionScratch};
use net::MotionSnapshot;
use query::TerrainChunk;
use replica::{ClientSession, ConnectionStatus, MotionReplay};
use space::{ChunkRange, Frame};
use voxel::Lookup;
use worldgen::Generator;

use super::fixtures::{
    ASYNC_WAIT, VIEW_GROUP, await_view, client, config, confirmed, connection, count, key, pool,
    source, subscription,
};

fn wait_for_input(app: &mut App, sequence: u64) -> MotionSnapshot {
    let deadline = Instant::now() + ASYNC_WAIT;
    loop {
        app.update();
        let client = app.world().resource::<ClientSession>();
        assert_eq!(client.status(), ConnectionStatus::Online);
        if let Some(snapshot) = client.motion_authority()
            && snapshot
                .through_input
                .is_some_and(|input| input.get() == sequence)
        {
            return snapshot;
        }
        assert!(
            Instant::now() < deadline,
            "输入 {sequence} 未取得权威确认：{:?}",
            client.motion_authority()
        );
        thread::sleep(Duration::from_millis(1));
    }
}

// 客户端先预测尚未发送的两个输入，随后由真实宿主逐个确认同一位置，无需重复位移。
#[test]
fn client_predicts_buffered_steps_and_converges_to_the_running_host() {
    let root = key(0);
    let cfg = config();
    let generator = source(false);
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
        speed: 100.0,
        gravity: 10.0,
        max_fall_speed: 20.0,
        step: cfg.tick_interval,
    };
    let spawn = Pose::new(Frame::from(root), [12.0; 3]).unwrap();
    let host = spawn_server_with_motion(
        cfg,
        Arc::clone(&generator),
        pool(),
        MotionConfig {
            controller,
            walk,
            spawn,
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
            .enable_motion(Walker::new(controller, walk).unwrap(), count(2))
            .unwrap();
    }
    let keys = ChunkRange::around(root, 1).keys().collect::<Vec<_>>();
    await_view(&mut app, VIEW_GROUP, sub, &keys);
    let view = Arc::clone(confirmed(&app));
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
    let terrain = TerrainChunk::build(Arc::new(geometry)).unwrap();
    let intent = WalkIntent::new([1.0, 0.0]).unwrap();
    app.world_mut()
        .resource_mut::<ClientSession>()
        .queue_motion(intent)
        .unwrap();
    let first = wait_for_input(&mut app, 1);
    let predicted = {
        let mut session = app.world_mut().resource_mut::<ClientSession>();
        for _ in 0..2 {
            session.queue_motion(intent).unwrap();
        }
        let replay = session
            .replay_motion(VIEW_GROUP, |key| (key == root).then_some(&terrain))
            .unwrap();
        let MotionReplay::Resolved(pose) = replay else {
            panic!("已确认地形应能完成预测：{replay:?}");
        };
        assert!((pose.center()[0] - first.pose.center()[0] - 0.2).abs() < 1e-9);
        pose
    };
    let last = wait_for_input(&mut app, 3);
    assert_eq!(last.pose, predicted);
    let mut session = app.world_mut().resource_mut::<ClientSession>();
    assert_eq!(
        session
            .replay_motion(VIEW_GROUP, |_| panic!("无待确认输入时不应查询新几何"))
            .unwrap(),
        MotionReplay::Resolved(last.pose)
    );
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}
