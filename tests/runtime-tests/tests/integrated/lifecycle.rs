use std::{
    num::NonZeroU64,
    sync::{Arc, mpsc},
    thread,
    time::{Duration, Instant},
};

use host::{ServerExitReason, StartError, spawn_server};
use net::{
    ClientControl, ClientTransport, ReceiveError, SendRejected, ServerControl, ServerTransport,
};
use rayon::ThreadPoolBuilder;
use replica::ClientSession;
use replication::{AcceptRejected, ConnectionEnd, DisconnectReason};
use space::{ChunkKey, SpaceId, WorldPos};
use voxel::{ChunkIndex, Lookup};
use worldgen::Generator;

use super::fixtures::{
    VIEW_GROUP, accept_after_retirement, await_view, client, config, confirmed, connection, count,
    interest_request, key, pool, receive_limits, source, subscribe, subscription,
};

// 负坐标与远坐标的确认载荷保留生成来源，并与服务端真实生成的采样点一致。
#[test]
fn confirmed_samples_match_generation_at_negative_and_distant_coordinates() {
    let generator = source(false);
    let (transport, server) = connection(8);
    let handle = spawn_server(config(), Arc::clone(&generator), pool()).unwrap();
    let receipt = handle.acceptor().accept(server).unwrap();
    let sub = subscription(receipt.session(), 1);
    let mut app = client(transport, Arc::clone(generator.content()), sub);
    for coords in [[-1, -1, 0], [1_i64 << 50, -1, 0]] {
        let key = ChunkKey::new(SpaceId(1), coords).unwrap();
        let requested = app
            .world_mut()
            .resource_mut::<ClientSession>()
            .request(VIEW_GROUP, key, 0, 0, 0, 0)
            .unwrap();
        assert_eq!(requested, sub);
        await_view(&mut app, VIEW_GROUP, sub, &[key]);
        let Lookup::Known(snapshot) = confirmed(&app).snapshot(key) else {
            panic!("完整区域");
        };
        assert_eq!(snapshot.generation(), generator.input_id(key.space()));
        assert!(Arc::ptr_eq(snapshot.data().content(), generator.content()));
        for linear in [0, 1023, 16_384, 32_767] {
            let index = ChunkIndex::new(linear).unwrap();
            let local = index.coords();
            let pos = WorldPos::new(
                key.space(),
                std::array::from_fn(|axis| key.origin().coords[axis] + i64::from(local[axis])),
            );
            assert_eq!(snapshot.data().data().get(index), generator.point(pos));
        }
    }
    assert!(matches!(
        handle.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}

// 停止请求唤醒长 tick 等待，使服务在等待间隔结束前完成关闭。
#[test]
fn stop_requests_wake_long_tick_waits() {
    let mut cfg = config();
    cfg.tick_interval = Duration::from_mins(1);
    let handle = spawn_server(cfg, source(false), pool()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while handle.completed_ticks() == 0 {
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(1));
    }
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        sender.send(handle.shutdown().wait().unwrap()).unwrap();
    });
    let report = receiver.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(matches!(report.reason, ServerExitReason::Stopped));
}

// 已运行宿主回收旧连接后分配新身份；旧订阅与旧批回执只终止错误连接，后续会话仍能采用。
#[test]
fn runtime_reentry_rejects_old_subscription_and_batch_messages() {
    let generator = source(false);
    let mut cfg = config();
    cfg.sessions.connections = count(1);
    let handle = spawn_server(cfg, Arc::clone(&generator), pool()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while handle.completed_ticks() < 2 {
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(1));
    }
    let (transport, server) = connection(8);
    let original = handle.acceptor().accept(server).unwrap();
    let old_sub = subscription(original.session(), 1);
    let mut previous = client(transport, Arc::clone(generator.content()), old_sub);
    subscribe(&mut previous, old_sub, 0, 0);
    await_view(&mut previous, VIEW_GROUP, old_sub, &[key(0)]);
    let old_view = Arc::clone(confirmed(&previous));
    let old_batch = old_view.holding_boundary().unwrap().batch();
    previous
        .world_mut()
        .resource_mut::<ClientSession>()
        .disconnect();

    let stale = [
        ClientControl::Cancel(old_sub),
        ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: old_batch,
            discarded: Box::new([]),
        },
    ];
    let mut last_session = original.session();
    for message in stale {
        let (mut client, server) = connection(8);
        let receipt = accept_after_retirement(&handle, server);
        assert_ne!(receipt.session(), original.session());
        assert_ne!(receipt.session(), last_session);
        last_session = receipt.session();
        let sub = subscription(receipt.session(), 1);
        client
            .try_send(ClientControl::Subscribe {
                subscription: sub,
                request: interest_request(key(4), 0, 0),
            })
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut manifest = None;
        let mut chunk = None;
        while manifest.is_none() || chunk.is_none() {
            match client.try_receive_control(receive_limits()) {
                Ok(ServerControl::Manifest(value)) => manifest = Some(value),
                Ok(ServerControl::InterestResult(_)) | Err(ReceiveError::Empty) => {}
                other => panic!("新会话清单供给失败：{other:?}"),
            }
            match client.try_receive_chunk(receive_limits()) {
                Ok(value) => chunk = Some(value),
                Err(ReceiveError::Empty) => {}
                other => panic!("新会话区块供给失败：{other:?}"),
            }
            assert!(Instant::now() < deadline, "新会话未供给完整冻结目标");
            thread::sleep(Duration::from_millis(1));
        }
        let manifest = manifest.unwrap();
        assert_eq!(manifest.id().subscription(), sub);
        assert_eq!(chunk.unwrap().batch, manifest.id());
        assert_eq!(sub.serial(), old_sub.serial());
        client.try_send(message).unwrap();
        while receipt.end().is_none() {
            assert!(Instant::now() < deadline, "旧会话消息未被新会话拒绝");
            thread::sleep(Duration::from_millis(1));
        }
        assert!(matches!(
            receipt.end(),
            Some(ConnectionEnd::Disconnected(
                DisconnectReason::InvalidRequest
            ))
        ));
        assert!(Arc::ptr_eq(&old_view, confirmed(&previous)));
        assert!(matches!(old_view.snapshot(key(0)), Lookup::Known(_)));
    }
    assert!(matches!(
        original.end(),
        Some(ConnectionEnd::Disconnected(DisconnectReason::PeerClosed))
    ));
    let (transport, server) = connection(8);
    let receipt = accept_after_retirement(&handle, server);
    assert_ne!(receipt.session(), last_session);
    let sub = subscription(receipt.session(), 1);
    let mut current = client(transport, Arc::clone(generator.content()), sub);
    subscribe(&mut current, sub, 8, 0);
    await_view(&mut current, VIEW_GROUP, sub, &[key(8)]);
    assert!(handle.completed_ticks() > 2);
    assert!(matches!(
        handle.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
    assert!(matches!(receipt.end(), Some(ConnectionEnd::HostEnded)));
}

// 宿主完成退出后永久拒绝接纳，返还原 Local 端点且由调用方决定关闭时刻。
#[test]
fn a_stopped_runtime_returns_the_live_offered_endpoint() {
    let handle = spawn_server(config(), source(false), pool()).unwrap();
    let acceptor = handle.acceptor();
    let (mut first, server) = connection(8);
    let receipt = acceptor.accept(server).unwrap();
    assert!(matches!(
        handle.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
    assert!(matches!(receipt.end(), Some(ConnectionEnd::HostEnded)));
    assert!(matches!(
        first.try_receive_control(receive_limits()),
        Err(ReceiveError::Disconnected)
    ));
    let (mut client, server) = connection(8);
    let Err(AcceptRejected::Closed(mut returned)) = acceptor.accept(server) else {
        panic!("退出后的宿主必须返还原端点");
    };
    let sub = subscription(receipt.session(), 1);
    client.try_send(ClientControl::Cancel(sub)).unwrap();
    assert!(
        matches!(returned.try_receive(receive_limits()), Ok(ClientControl::Cancel(id)) if id == sub)
    );
    drop(returned);
    assert!(matches!(
        client.try_send(ClientControl::Cancel(sub)),
        Err(SendRejected::Disconnected(_))
    ));
}

// 启动校验在创建宿主前拒绝零 tick 间隔。
#[test]
fn startup_rejects_a_zero_tick_interval() {
    let mut cfg = config();
    cfg.tick_interval = Duration::ZERO;
    assert!(matches!(
        spawn_server(cfg, source(false), pool()),
        Err(StartError::InvalidConfiguration)
    ));
}

// 共享池内关闭返回可移交的凭证，由池外线程完成等待并接受独立看门狗验证。
#[test]
fn shutdown_on_the_shared_pool_transfers_waiting_outside_the_pool() {
    const CHILD: &str = "VERDANTOR_SERVER_SHUTDOWN_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let name = std::any::type_name_of_val(
            &shutdown_on_the_shared_pool_transfers_waiting_outside_the_pool,
        );
        let name = name.split_once("::").map_or(name, |(_, path)| path);
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name])
            .env(CHILD, "1")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(status) = child.try_wait().unwrap() {
                let output = child.wait_with_output().unwrap();
                let stdout = String::from_utf8_lossy(&output.stdout);
                assert!(
                    status.success() && stdout.contains("1 passed"),
                    "{stdout}{}",
                    String::from_utf8_lossy(&output.stderr)
                );
                return;
            }
            if Instant::now() >= deadline {
                child.kill().unwrap();
                let output = child.wait_with_output().unwrap();
                panic!(
                    "服务端池内关闭死锁：{}{}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
            }
            thread::sleep(Duration::from_millis(10));
        }
    }
    let shared = Arc::new(ThreadPoolBuilder::new().num_threads(1).build().unwrap());
    let worker_pool = Arc::clone(&shared);
    let (mut client, server) = connection(8);
    let (sender, receiver) = mpsc::channel();
    shared.spawn(move || {
        let handle = spawn_server(config(), source(false), worker_pool).unwrap();
        let receipt = handle.acceptor().accept(server).unwrap();
        client
            .try_send(ClientControl::Subscribe {
                subscription: subscription(receipt.session(), 1),
                request: interest_request(key(0), 1, 0),
            })
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while handle.completed_ticks() < 2 {
            assert!(Instant::now() < deadline);
            thread::sleep(Duration::from_millis(1));
        }
        let Err(shutdown) = handle.shutdown().wait() else {
            panic!("不能在共享池内等待服务端任务域");
        };
        sender.send(shutdown).unwrap();
    });
    let report = receiver
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .wait()
        .unwrap();
    assert!(matches!(report.reason, ServerExitReason::Stopped));
}
