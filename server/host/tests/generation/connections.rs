use super::support::{Gate, Release, connection, pool, request, server_config, source};
use net::{
    ChunkResult, ClientControl, ClientTransport, PayloadSharing, ReceiveError, ReceiveLimits,
    SendRejected, ServerControl, ServerTransport, SubscriptionId,
};
use space::{ChunkKey, SpaceId};
use std::{
    collections::HashSet,
    num::{NonZeroU64, NonZeroUsize},
    sync::{Arc, mpsc},
    thread,
    time::{Duration, Instant},
};

// 停止服务先断开真实连接；关闭凭证继续等待门闩内的物理任务，并保留迟到的生成故障。
#[test]
fn server_shutdown_disconnects_before_gated_work_finishes_and_collects_late_faults() {
    for panic in [false, true] {
        let gate = Arc::new(Gate::default());
        let release = Release(Arc::clone(&gate));
        let (generator, started) = source(Some(Arc::clone(&gate)), panic);
        let config = server_config();
        let queue = net::QueueLimits {
            messages: NonZeroUsize::new(8).unwrap(),
            bytes: NonZeroUsize::new(1_000_000).unwrap(),
        };
        let (mut client, server) = net::local_connection(net::LocalLimits {
            requests: queue,
            control: queue,
            chunks: queue,
        });
        let handle = host::spawn_server(config, Arc::clone(&generator), pool(1)).unwrap();
        let receipt = handle.acceptor().accept(server).unwrap();
        let session = receipt.session();
        let key = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        client
            .try_send(ClientControl::Subscribe {
                subscription: SubscriptionId::new(session, NonZeroU64::MIN),
                request: net::InterestRequest::new(
                    net::InterestVersion::new(NonZeroU64::MIN),
                    key,
                    0,
                    0,
                    0,
                    0,
                    net::InterestCapacity::new(1, 1, 1),
                ),
            })
            .unwrap();
        started.recv_timeout(Duration::from_secs(5)).unwrap();
        let (finished, receiver) = mpsc::channel();
        let waiter =
            thread::spawn(move || finished.send(handle.shutdown().wait().unwrap()).unwrap());
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            match client.try_receive_control(config.sessions.receive) {
                Err(ReceiveError::Disconnected) => break,
                Ok(_) | Err(ReceiveError::Empty) => {
                    assert!(Instant::now() < deadline, "停止服务仍等待生成才关闭连接");
                    thread::sleep(Duration::from_millis(1));
                }
                Err(ReceiveError::TooLarge) => panic!("关闭回归的控制消息超限"),
            }
        }
        assert!(matches!(
            client.try_receive_chunk(config.sessions.receive),
            Err(ReceiveError::Disconnected)
        ));
        assert!(!*gate.open.lock().unwrap());
        assert!(matches!(
            receiver.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
        assert!(Arc::strong_count(&generator) > 1);

        drop(release);
        let report = receiver.recv_timeout(Duration::from_secs(5)).unwrap();
        waiter.join().unwrap();
        if panic {
            assert!(matches!(
                report.reason,
                host::ServerExitReason::Failed(host::ServerFault::Generation(ref fault))
                    if fault.key == Some(key) && fault.message.contains("生成器故障注入")
            ));
        } else {
            assert!(matches!(report.reason, host::ServerExitReason::Stopped));
        }
        assert_eq!(receipt.session(), session);
        assert!(matches!(
            receipt.end(),
            Some(replication::ConnectionEnd::HostEnded)
        ));
        assert_eq!(Arc::strong_count(&generator), 1);
    }
}

// 同一宿主持续 tick，断开后的责任槽可反复接纳新身份，持有历史读端不阻塞服务。
#[test]
fn one_running_host_reclaims_connections_and_supplies_fresh_sessions() {
    let (generator, _) = source(None, false);
    let config = server_config();
    let handle = host::spawn_server(config, generator, pool(1)).unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while handle.completed_ticks() < 2 {
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(1));
    }
    let acceptor = handle.acceptor();
    let mut receipts = Vec::new();
    let mut identities = HashSet::new();
    let key = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    for _ in 0..16 {
        let (mut client, mut offered) = connection();
        let deadline = Instant::now() + Duration::from_secs(5);
        let receipt = loop {
            match acceptor.accept(offered) {
                Ok(receipt) => break receipt,
                Err(replication::AcceptRejected::Full(returned)) => offered = returned,
                Err(replication::AcceptRejected::Closed(_)) => panic!("宿主应继续服务"),
            }
            assert!(Instant::now() < deadline, "已结束会话的槽位未归还");
            thread::sleep(Duration::from_millis(1));
        };
        assert!(identities.insert(receipt.session()));
        let subscription = SubscriptionId::new(receipt.session(), NonZeroU64::MIN);
        client
            .try_send(ClientControl::Subscribe {
                subscription,
                request: request(key),
            })
            .unwrap();
        let mut manifest = None;
        let mut chunk = None;
        while manifest.is_none() || chunk.is_none() {
            match client.try_receive_control(config.sessions.receive) {
                Ok(ServerControl::Manifest(value)) => manifest = Some(value),
                Ok(ServerControl::InterestResult(response)) => {
                    assert_eq!(response.approved().unwrap().subscription(), subscription);
                }
                Err(ReceiveError::Empty) => {}
                other => panic!("新会话清单接收失败：{other:?}"),
            }
            match client.try_receive_chunk(config.sessions.receive) {
                Ok(value) => chunk = Some(value),
                Err(ReceiveError::Empty) => {}
                other => panic!("新会话区域接收失败：{other:?}"),
            }
            assert!(Instant::now() < deadline, "新会话未获得当前区域事实");
            thread::sleep(Duration::from_millis(1));
        }
        let manifest = manifest.unwrap();
        let chunk = chunk.unwrap();
        assert_eq!(manifest.id().subscription(), subscription);
        assert_eq!(manifest.required(), &[key]);
        assert_eq!(chunk.batch, manifest.id());
        assert_eq!(chunk.update.key(), key);
        client
            .try_send(ClientControl::Installed {
                fact: NonZeroU64::MIN,
                batch: manifest.id(),
                discarded: Box::new([]),
            })
            .unwrap();
        drop(client);
        while receipt.end().is_none() {
            assert!(Instant::now() < deadline);
            thread::sleep(Duration::from_millis(1));
        }
        assert!(matches!(
            receipt.end(),
            Some(replication::ConnectionEnd::Disconnected(
                replication::DisconnectReason::PeerClosed
            ))
        ));
        receipts.push(receipt);
    }
    assert_eq!(identities.len(), 16);
    assert!(matches!(
        handle.shutdown().wait().unwrap().reason,
        host::ServerExitReason::Stopped
    ));
    assert!(receipts.iter().all(|receipt| matches!(
        receipt.end(),
        Some(replication::ConnectionEnd::Disconnected(
            replication::DisconnectReason::PeerClosed
        ))
    )));
}

// 请求停止返回后接纳必为 Closed，退回的原端点仍可由调用方持有及关闭。
#[test]
fn stopping_rejects_new_endpoints_without_closing_the_returned_transport() {
    let (generator, _) = source(None, false);
    let handle = host::spawn_server(server_config(), generator, pool(1)).unwrap();
    let acceptor = handle.acceptor();
    let (_first_client, first_server) = connection();
    let first = acceptor.accept(first_server).unwrap();
    handle.request_stop();
    let (mut client, offered) = connection();
    let Err(replication::AcceptRejected::Closed(returned)) = acceptor.accept(offered) else {
        panic!("停止后应退回端点");
    };
    let message = ClientControl::Cancel(SubscriptionId::new(first.session(), NonZeroU64::MIN));
    client.try_send(message.clone()).unwrap();
    drop(returned);
    assert!(matches!(
        client.try_send(message),
        Err(SendRejected::Disconnected(_))
    ));
    assert!(matches!(
        handle.shutdown().wait().unwrap().reason,
        host::ServerExitReason::Stopped
    ));
    assert!(matches!(
        first.end(),
        Some(replication::ConnectionEnd::HostEnded)
    ));
}

struct PausedReceiveFault {
    inner: net::LocalServer,
    entered: mpsc::Sender<()>,
    gate: Arc<Gate>,
}

impl ServerTransport for PausedReceiveFault {
    fn payload_sharing(&self) -> PayloadSharing {
        self.inner.payload_sharing()
    }
    fn try_send_control(
        &mut self,
        message: ServerControl,
    ) -> Result<(), SendRejected<ServerControl>> {
        self.inner.try_send_control(message)
    }
    fn try_send_chunk(&mut self, message: ChunkResult) -> Result<(), SendRejected<ChunkResult>> {
        self.inner.try_send_chunk(message)
    }
    fn try_receive(&mut self, _: ReceiveLimits) -> Result<ClientControl, ReceiveError> {
        self.entered.send(()).unwrap();
        self.gate.wait();
        panic!("运行期接收故障注入");
    }
}

// 已安装端点触发模拟故障时，排队连接也被关闭，两类回执各有终态，接纳入口永久关闭。
#[test]
fn simulation_failure_finishes_installed_and_still_queued_connections() {
    let (generator, _) = source(None, false);
    let mut config = server_config();
    config.sessions.connections = NonZeroUsize::new(2).unwrap();
    let handle = host::spawn_server(config, generator, pool(1)).unwrap();
    let acceptor = handle.acceptor();
    let gate = Arc::new(Gate::default());
    let release = Release(Arc::clone(&gate));
    let (entered, installed) = mpsc::channel();
    let (mut first_client, first_server) = connection();
    let first = acceptor
        .accept(PausedReceiveFault {
            inner: first_server,
            entered,
            gate,
        })
        .unwrap();
    installed.recv_timeout(Duration::from_secs(3)).unwrap();
    let (mut second_client, second_server) = connection();
    let second = acceptor.accept(second_server).unwrap();
    assert!(first.end().is_none());
    assert!(second.end().is_none());
    drop(release);
    let deadline = Instant::now() + Duration::from_secs(3);
    while first.end().is_none() || second.end().is_none() {
        assert!(
            Instant::now() < deadline,
            "模拟故障遗漏已接纳连接的终结责任"
        );
        thread::sleep(Duration::from_millis(1));
    }
    assert!(matches!(
        first.end(),
        Some(replication::ConnectionEnd::HostEnded)
    ));
    assert!(matches!(
        second.end(),
        Some(replication::ConnectionEnd::HostEnded)
    ));
    assert_eq!(
        first_client.try_receive_control(config.sessions.receive),
        Err(ReceiveError::Disconnected)
    );
    assert_eq!(
        second_client.try_receive_control(config.sessions.receive),
        Err(ReceiveError::Disconnected)
    );
    let (_client, offered) = connection();
    assert!(matches!(
        acceptor.accept(offered),
        Err(replication::AcceptRejected::Closed(_))
    ));
    let report = handle.shutdown().wait().unwrap();
    assert!(
        matches!(report.reason, host::ServerExitReason::Failed(host::ServerFault::Panic(ref message)) if message.contains("运行期接收故障注入"))
    );
}

struct PanickingDropTransport(net::LocalServer);

impl ServerTransport for PanickingDropTransport {
    fn payload_sharing(&self) -> PayloadSharing {
        self.0.payload_sharing()
    }
    fn try_send_control(
        &mut self,
        message: ServerControl,
    ) -> Result<(), SendRejected<ServerControl>> {
        self.0.try_send_control(message)
    }
    fn try_send_chunk(&mut self, message: ChunkResult) -> Result<(), SendRejected<ChunkResult>> {
        self.0.try_send_chunk(message)
    }
    fn try_receive(&mut self, limits: ReceiveLimits) -> Result<ClientControl, ReceiveError> {
        self.0.try_receive(limits)
    }
}

impl Drop for PanickingDropTransport {
    fn drop(&mut self) {
        panic!("端点析构故障注入");
    }
}

// 外部端点析构展开仍完成回执，宿主保留真实等待责任，释放门闩后才给出故障报告。
#[test]
fn transport_drop_panics_do_not_skip_waiting_for_real_generation() {
    let gate = Arc::new(Gate::default());
    let release = Release(Arc::clone(&gate));
    let (generator, started) = source(Some(Arc::clone(&gate)), false);
    let mut config = server_config();
    config.sessions.connections = NonZeroUsize::new(2).unwrap();
    let handle = host::spawn_server(config, Arc::clone(&generator), pool(1)).unwrap();
    let (mut client, server) = connection();
    let receipt = handle
        .acceptor()
        .accept(PanickingDropTransport(server))
        .unwrap();
    client
        .try_send(ClientControl::Subscribe {
            subscription: SubscriptionId::new(receipt.session(), NonZeroU64::MIN),
            request: request(ChunkKey::new(SpaceId(1), [0; 3]).unwrap()),
        })
        .unwrap();
    started.recv_timeout(Duration::from_secs(5)).unwrap();
    let (mut second_client, second_server) = connection();
    let second = handle
        .acceptor()
        .accept(PanickingDropTransport(second_server))
        .unwrap();
    second_client
        .try_send(ClientControl::Subscribe {
            subscription: SubscriptionId::new(second.session(), NonZeroU64::MIN),
            request: request(ChunkKey::new(SpaceId(1), [0; 3]).unwrap()),
        })
        .unwrap();
    let installed_deadline = Instant::now() + Duration::from_secs(3);
    loop {
        match second_client.try_receive_control(config.sessions.receive) {
            Ok(ServerControl::InterestResult(_)) => break,
            Err(ReceiveError::Empty) => {}
            other => panic!("第二连接未安装服务：{other:?}"),
        }
        assert!(Instant::now() < installed_deadline);
        thread::sleep(Duration::from_millis(1));
    }
    let (finished, receiver) = mpsc::channel();
    let waiter = thread::spawn(move || finished.send(handle.shutdown().wait().unwrap()).unwrap());
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        match client.try_receive_control(config.sessions.receive) {
            Err(ReceiveError::Disconnected) => break,
            Ok(_) | Err(ReceiveError::Empty) => {}
            other => panic!("关闭中的接收失败：{other:?}"),
        }
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(1));
    }
    while receipt.end().is_none() || second.end().is_none() {
        assert!(Instant::now() < deadline, "展开终结凭证未发布");
        thread::sleep(Duration::from_millis(1));
    }
    assert!(!*gate.open.lock().unwrap());
    assert!(matches!(
        receiver.try_recv(),
        Err(mpsc::TryRecvError::Empty)
    ));
    assert!(Arc::strong_count(&generator) > 1);
    assert!(matches!(
        receipt.end(),
        Some(replication::ConnectionEnd::HostEnded)
    ));
    assert!(matches!(
        second.end(),
        Some(replication::ConnectionEnd::HostEnded)
    ));
    assert_eq!(
        second_client.try_receive_control(config.sessions.receive),
        Err(ReceiveError::Disconnected)
    );
    drop(release);
    let report = receiver.recv_timeout(Duration::from_secs(5)).unwrap();
    waiter.join().unwrap();
    assert!(
        matches!(report.reason, host::ServerExitReason::Failed(host::ServerFault::Panic(ref message)) if message.contains("端点析构故障注入"))
    );
    assert_eq!(Arc::strong_count(&generator), 1);
}
