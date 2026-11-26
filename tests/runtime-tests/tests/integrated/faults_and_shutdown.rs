use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use host::{ServerExitReason, ServerFault, spawn_server};
use net::{ClientControl, ClientTransport, ReceiveError, SendRejected};
use replication::{ConnectionEnd, DisconnectReason};
use space::{ChunkKey, SpaceId};
use worldgen::{Generator, Scratch, TerrainBindings, TerrainGenerator, TerrainParameters};

use super::{
    fixtures::{
        ReleaseGate, VIEW_GROUP, accept_after_retirement, await_view, client, config, connection,
        count, gate, interest_keys, interest_request, key, pool, receive_limits, run, source,
        source_with, subscribe, subscription,
    },
    transports::PanickingTransport,
};

// 慢连接超期后归还责任槽，新会话能重新采用，另一连接持续服务。
#[test]
fn slow_connections_retire_within_bounds_while_other_connections_keep_progressing() {
    let generator = source(false);
    let (mut slow, slow_server) = connection(1);
    let (fast, fast_server) = connection(8);
    let mut cfg = config();
    cfg.sessions.batch_max_age = Duration::from_secs(1);
    let handle = spawn_server(cfg, Arc::clone(&generator), pool()).unwrap();
    let slow_receipt = handle.acceptor().accept(slow_server).unwrap();
    let fast_receipt = handle.acceptor().accept(fast_server).unwrap();
    let slow_sub = subscription(slow_receipt.session(), 1);
    slow.try_send(ClientControl::Subscribe {
        subscription: slow_sub,
        request: interest_request(key(0), 1, 1),
    })
    .unwrap();
    let sub = subscription(fast_receipt.session(), 1);
    let mut app = client(fast, Arc::clone(generator.content()), sub);
    subscribe(&mut app, sub, 4, 1);
    await_view(&mut app, VIEW_GROUP, sub, &interest_keys(key(4), 1));
    let before = handle.completed_ticks();
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        match slow.try_receive_control(receive_limits()) {
            Err(ReceiveError::Disconnected) => break,
            Err(ReceiveError::TooLarge) => panic!("模拟传输意外超出接收额度"),
            Ok(_) | Err(ReceiveError::Empty) => {}
        }
        assert!(Instant::now() < deadline, "慢连接未按预算退出");
        thread::sleep(Duration::from_millis(1));
    }
    assert!(handle.completed_ticks() > before);
    subscribe(&mut app, sub, 8, 1);
    await_view(&mut app, VIEW_GROUP, sub, &interest_keys(key(8), 1));
    let (transport, server) = connection(8);
    let reconnected_receipt = accept_after_retirement(&handle, server);
    assert_ne!(reconnected_receipt.session(), slow_receipt.session());
    let new_sub = subscription(reconnected_receipt.session(), 1);
    let mut reconnected = client(transport, Arc::clone(generator.content()), new_sub);
    subscribe(&mut reconnected, new_sub, 12, 0);
    await_view(&mut reconnected, VIEW_GROUP, new_sub, &[key(12)]);
    assert!(handle.completed_ticks() > before);
    let report = handle.shutdown().wait().unwrap();
    assert!(matches!(report.reason, ServerExitReason::Stopped));
    assert!(matches!(
        slow_receipt.end(),
        Some(ConnectionEnd::Disconnected(DisconnectReason::TimedOut))
    ));
    assert!(matches!(fast_receipt.end(), Some(ConnectionEnd::HostEnded)));
    assert!(matches!(
        reconnected_receipt.end(),
        Some(ConnectionEnd::HostEnded)
    ));
}

// 单连接容量故障保持世界服务，新会话复用清理后的槽位取得当前事实。
#[test]
fn delivery_capacity_failures_preserve_other_connections_and_the_world() {
    let mut generator = source(false);
    let terrain = Arc::get_mut(&mut generator).unwrap();
    terrain.base = TerrainGenerator::new(
        Arc::clone(terrain.content()),
        TerrainParameters {
            base_height: 16,
            relief: 0,
            caves: false,
            ..TerrainParameters::default()
        },
        &TerrainBindings::default(),
    )
    .unwrap();
    let surface = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let mut scratch = Scratch::default();
    let mut initial_delivery_bytes = |key: ChunkKey| {
        let snapshot = world_state::ChunkSnapshot::baseline(
            run(),
            key,
            generator.input_id(key.space()),
            generator.base.chunk(key, &mut scratch).unwrap(),
        );
        let full = size_of::<world_state::ChunkUpdate>()
            + snapshot.data().data().memory_usage().heap_bytes
            + snapshot.brick_changes().memory_usage().heap_bytes;
        // 首次交付同时持有冻结目标与待发 Full，传输接纳只释放后者。
        2 * full
    };
    let budget = initial_delivery_bytes(key(4)) + 8 * 1024;
    // 预算另含批次元数据与构造峰值余量；完整地表载荷仍超过该额度。
    assert!(initial_delivery_bytes(surface) > budget);
    let (mut large, large_server) = connection(8);
    let (fast, fast_server) = connection(8);
    let mut cfg = config();
    cfg.sessions.pending_payload_bytes = count(budget);
    let handle = spawn_server(cfg, Arc::clone(&generator), pool()).unwrap();
    let large_receipt = handle.acceptor().accept(large_server).unwrap();
    let fast_receipt = handle.acceptor().accept(fast_server).unwrap();
    large
        .try_send(ClientControl::Subscribe {
            subscription: subscription(large_receipt.session(), 1),
            request: interest_request(surface, 0, 1),
        })
        .unwrap();
    let sub = subscription(fast_receipt.session(), 1);
    let mut app = client(fast, Arc::clone(generator.content()), sub);
    subscribe(&mut app, sub, 4, 0);
    await_view(&mut app, VIEW_GROUP, sub, &[key(4)]);
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if matches!(
            large.try_receive_control(receive_limits()),
            Err(ReceiveError::Disconnected)
        ) {
            break;
        }
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(1));
    }
    let (transport, server) = connection(8);
    let reconnected_receipt = accept_after_retirement(&handle, server);
    assert_ne!(reconnected_receipt.session(), large_receipt.session());
    let new_sub = subscription(reconnected_receipt.session(), 1);
    let mut reconnected = client(transport, Arc::clone(generator.content()), new_sub);
    subscribe(&mut reconnected, new_sub, 8, 0);
    await_view(&mut reconnected, VIEW_GROUP, new_sub, &[key(8)]);
    subscribe(&mut app, sub, 12, 0);
    await_view(&mut app, VIEW_GROUP, sub, &[key(12)]);
    let report = handle.shutdown().wait().unwrap();
    assert!(matches!(report.reason, ServerExitReason::Stopped));
    assert!(matches!(
        large_receipt.end(),
        Some(ConnectionEnd::Disconnected(DisconnectReason::Capacity))
    ));
    assert!(matches!(fast_receipt.end(), Some(ConnectionEnd::HostEnded)));
    assert!(matches!(
        reconnected_receipt.end(),
        Some(ConnectionEnd::HostEnded)
    ));
}

// 生成致命故障结束服务运行，并在关闭返回前释放任务持有的生成器。
#[test]
fn fatal_generation_faults_stop_the_host_and_release_the_generator() {
    let generator = source(true);
    let (mut client, server) = connection(8);
    let handle = spawn_server(config(), Arc::clone(&generator), pool()).unwrap();
    let receipt = handle.acceptor().accept(server).unwrap();
    client
        .try_send(ClientControl::Subscribe {
            subscription: subscription(receipt.session(), 1),
            request: interest_request(key(0), 1, 0),
        })
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while !matches!(
        client.try_receive_control(receive_limits()),
        Err(ReceiveError::Disconnected)
    ) {
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(1));
    }
    let report = handle.shutdown().wait().unwrap();
    assert!(matches!(
        report.reason,
        ServerExitReason::Failed(ServerFault::Generation(_))
    ));
    assert_eq!(Arc::strong_count(&generator), 1);
}

// 工作线程直接丢弃服务句柄后及时返回，真实生成完成后才释放生成器。
#[test]
fn dropping_the_handle_on_a_worker_returns_before_generation_completes() {
    let (gate, started) = gate();
    let release = ReleaseGate(Arc::clone(&gate));
    let generator = source_with(false, Some(gate));
    let held = Arc::downgrade(&generator);
    let shared = pool();
    let (mut client, server) = connection(8);
    let handle = spawn_server(config(), generator, Arc::clone(&shared)).unwrap();
    let receipt = handle.acceptor().accept(server).unwrap();
    client
        .try_send(ClientControl::Subscribe {
            subscription: subscription(receipt.session(), 1),
            request: interest_request(key(0), 0, 0),
        })
        .unwrap();
    started.recv_timeout(Duration::from_secs(5)).unwrap();
    let (finished, receiver) = mpsc::channel();
    shared.spawn(move || {
        drop(handle);
        finished.send(()).unwrap();
    });
    receiver.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(held.strong_count() > 0);
    drop(release);
    let deadline = Instant::now() + Duration::from_secs(5);
    while held.strong_count() != 0 && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(held.strong_count(), 0);
}

// 停止服务先关闭传输，真实生成仍持有任务资源并阻止最终关闭完成。
#[test]
fn stopping_closes_connections_before_waiting_for_generation() {
    let (gate, started) = gate();
    let release = ReleaseGate(Arc::clone(&gate));
    let generator = source_with(false, Some(Arc::clone(&gate)));
    let (mut client, server) = connection(8);
    let handle = spawn_server(config(), Arc::clone(&generator), pool()).unwrap();
    let receipt = handle.acceptor().accept(server).unwrap();
    let sub = subscription(receipt.session(), 1);
    client
        .try_send(ClientControl::Subscribe {
            subscription: sub,
            request: interest_request(key(0), 0, 0),
        })
        .unwrap();
    started.recv_timeout(Duration::from_secs(5)).unwrap();
    handle.request_stop();
    let (finished, receiver) = mpsc::channel();
    let waiter = thread::spawn(move || {
        let report = handle.shutdown().wait().unwrap();
        // 断言失败会先丢弃接收端，等待方仍完成任务域回收。
        let _ = finished.send(report);
    });
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        match client.try_receive_control(receive_limits()) {
            Err(ReceiveError::Disconnected) => break,
            Ok(_) | Err(ReceiveError::Empty) => {}
            Err(error) => panic!("观察停止后的连接状态失败：{error}"),
        }
        assert!(Instant::now() < deadline, "停止服务仍等待生成才关闭连接");
        thread::yield_now();
    }
    // 门闩超时会污染锁；取得未释放的健康锁证明断开先于真实生成退出。
    assert!(!*gate.open.lock().unwrap());
    assert!(matches!(
        client.try_send(ClientControl::Cancel(sub)),
        Err(SendRejected::Disconnected(_))
    ));
    assert!(matches!(
        client.try_receive_chunk(receive_limits()),
        Err(ReceiveError::Disconnected)
    ));
    assert!(matches!(
        receiver.try_recv(),
        Err(mpsc::TryRecvError::Empty)
    ));
    assert!(Arc::strong_count(&generator) > 1);
    drop(release);
    let report = receiver.recv_timeout(Duration::from_secs(5)).unwrap();
    waiter.join().unwrap();
    assert!(matches!(report.reason, ServerExitReason::Stopped));
    assert_eq!(receipt.session(), sub.session());
    assert!(matches!(receipt.end(), Some(ConnectionEnd::HostEnded)));
    assert_eq!(Arc::strong_count(&generator), 1);
}

// 模拟故障先隔离连接，最终报告仍等待真实生成结束并保留原世界故障。
#[test]
fn simulation_failure_closes_connections_before_waiting_for_generation() {
    let (gate, started) = gate();
    let release = ReleaseGate(Arc::clone(&gate));
    let generator = source_with(false, Some(Arc::clone(&gate)));
    let panic = Arc::new(AtomicBool::new(false));
    let (triggered, occurred) = mpsc::channel();
    let (mut client, server) = connection(8);
    let transport = PanickingTransport {
        inner: server,
        panic: Arc::clone(&panic),
        triggered,
    };
    let handle = spawn_server(config(), Arc::clone(&generator), pool()).unwrap();
    let receipt = handle.acceptor().accept(transport).unwrap();
    let sub = subscription(receipt.session(), 1);
    client
        .try_send(ClientControl::Subscribe {
            subscription: sub,
            request: interest_request(key(0), 0, 0),
        })
        .unwrap();
    started.recv_timeout(Duration::from_secs(5)).unwrap();
    panic.store(true, Ordering::Release);
    occurred.recv_timeout(Duration::from_secs(5)).unwrap();
    let (finished, receiver) = mpsc::channel();
    let waiter = thread::spawn(move || {
        let report = handle.shutdown().wait().unwrap();
        // 断言失败会先丢弃接收端，等待方仍完成任务域回收。
        let _ = finished.send(report);
    });
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        match client.try_receive_control(receive_limits()) {
            Err(ReceiveError::Disconnected) => break,
            Ok(_) | Err(ReceiveError::Empty) => {}
            Err(error) => panic!("观察模拟故障后的连接状态失败：{error}"),
        }
        assert!(Instant::now() < deadline, "模拟故障仍等待生成才关闭连接");
        thread::yield_now();
    }
    assert!(!*gate.open.lock().unwrap());
    assert!(matches!(
        client.try_send(ClientControl::Cancel(sub)),
        Err(SendRejected::Disconnected(_))
    ));
    assert!(matches!(
        client.try_receive_chunk(receive_limits()),
        Err(ReceiveError::Disconnected)
    ));
    assert!(matches!(
        receiver.try_recv(),
        Err(mpsc::TryRecvError::Empty)
    ));
    assert!(Arc::strong_count(&generator) > 1);
    drop(release);
    let report = receiver.recv_timeout(Duration::from_secs(5)).unwrap();
    waiter.join().unwrap();
    assert!(
        matches!(report.reason, ServerExitReason::Failed(ServerFault::Panic(ref message)) if message.contains("模拟线程传输故障注入"))
    );
    assert_eq!(receipt.session(), sub.session());
    assert!(matches!(receipt.end(), Some(ConnectionEnd::HostEnded)));
    assert_eq!(Arc::strong_count(&generator), 1);
}
