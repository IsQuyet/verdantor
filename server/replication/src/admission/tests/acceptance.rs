use std::{
    num::NonZeroUsize,
    sync::{Arc, Barrier, atomic::Ordering, mpsc},
    thread,
    time::Duration,
};

use super::fixtures::ProbeTransport;
use crate::{AcceptRejected, ConnectionEnd, admission::AdmissionGuard, session::Session};

// Full 和 Closed 均原样退还具体端点，失败不会析构端点或分配连接终结责任。
#[test]
fn rejected_admission_returns_the_original_transport_without_dropping_it() {
    let guard = AdmissionGuard::new(NonZeroUsize::MIN).unwrap();
    let control = guard.control();
    let acceptor = guard.acceptor();
    let first = acceptor.accept(ProbeTransport::new()).unwrap();
    let offered = ProbeTransport::new();
    let identity = Arc::clone(&offered.identity);
    let drops = Arc::clone(&offered.drops);
    let Err(AcceptRejected::Full(returned)) = acceptor.accept(offered) else {
        panic!("排队连接占满唯一责任槽");
    };
    assert!(Arc::ptr_eq(&identity, &returned.identity));
    assert_eq!(drops.load(Ordering::Relaxed), 0);

    control.stop();
    let Err(AcceptRejected::Closed(returned)) = acceptor.accept(returned) else {
        panic!("停止返回后禁止继续接纳");
    };
    assert!(Arc::ptr_eq(&identity, &returned.identity));
    assert_eq!(drops.load(Ordering::Relaxed), 0);
    assert!(first.end().is_none());
    guard.close();
    assert!(matches!(first.end(), Some(ConnectionEnd::HostEnded)));
    drop(returned);
    assert_eq!(drops.load(Ordering::Relaxed), 1);
}

// 接纳和停止发布后通知宿主，背压退还无需唤醒；通知本身不承担连接终结。
#[test]
fn accepted_connections_and_stop_notify_the_host() {
    let guard = AdmissionGuard::new(NonZeroUsize::MIN).unwrap();
    let control = guard.control();
    let (sent, notified) = mpsc::channel();
    control.bind_wake(move || {
        let _ = sent.send(());
    });
    let acceptor = guard.acceptor();
    let receipt = acceptor.accept(ProbeTransport::new()).unwrap();
    assert!(notified.try_recv().is_ok());
    assert!(matches!(
        acceptor.accept(ProbeTransport::new()),
        Err(AcceptRejected::Full(_))
    ));
    assert_eq!(notified.try_recv(), Err(mpsc::TryRecvError::Empty));
    control.stop();
    assert!(guard.stopped());
    assert!(notified.try_recv().is_ok());
    assert!(receipt.end().is_none());
    guard.close();
    assert!(matches!(receipt.end(), Some(ConnectionEnd::HostEnded)));
}

// 保留终态读端不会占连接槽，排队项与已安装项析构都各自归还一次。
#[test]
fn receipts_outlive_slots_and_new_admissions_receive_fresh_identities() {
    let guard = AdmissionGuard::new(NonZeroUsize::MIN).unwrap();
    let control = guard.control();
    let acceptor = guard.acceptor();
    let first = acceptor.accept(ProbeTransport::new()).unwrap();
    let held = first.clone();
    let connection = control.take_connection().unwrap();
    let session = Session::new(connection);
    assert!(matches!(
        acceptor.accept(ProbeTransport::new()),
        Err(AcceptRejected::Full(_))
    ));
    drop(session);
    assert!(matches!(first.end(), Some(ConnectionEnd::HostEnded)));
    let second = acceptor.accept(ProbeTransport::new()).unwrap();
    assert_ne!(first.session(), second.session());
    assert!(matches!(held.end(), Some(ConnectionEnd::HostEnded)));
    assert!(second.end().is_none());
    drop(control.take_connection().unwrap());
    let third = acceptor.accept(ProbeTransport::new()).unwrap();
    assert_ne!(second.session(), third.session());
    guard.close();
    assert!(matches!(third.end(), Some(ConnectionEnd::HostEnded)));
}

// 正常关闭在锁外释放未安装端点，其析构可重新进入接纳入口而不会死锁。
#[test]
fn pending_transport_destruction_can_reenter_the_closed_acceptor() {
    let guard = AdmissionGuard::new(NonZeroUsize::MIN).unwrap();
    let acceptor = guard.acceptor();
    let mut transport = ProbeTransport::new();
    let drops = Arc::clone(&transport.drops);
    let reentered = Arc::clone(&transport.reentered);
    transport.on_drop = Some(acceptor.clone());
    let receipt = acceptor.accept(transport).unwrap();
    let (done, completed) = mpsc::channel();
    let worker = thread::spawn(move || {
        guard.close();
        done.send(()).unwrap();
    });
    completed.recv_timeout(Duration::from_secs(3)).unwrap();
    worker.join().unwrap();
    assert_eq!(drops.load(Ordering::Relaxed), 1);
    assert!(reentered.load(Ordering::Acquire));
    assert!(matches!(receipt.end(), Some(ConnectionEnd::HostEnded)));
}

// 展开同时终结未安装项与已安装项，关闭守卫不依赖运行时已经成功构造。
#[test]
fn unwinding_completes_pending_and_installed_receipts_exactly_once() {
    let guard = AdmissionGuard::new(NonZeroUsize::new(2).unwrap()).unwrap();
    let acceptor = guard.acceptor();
    let first_transport = ProbeTransport::new();
    let first_drops = Arc::clone(&first_transport.drops);
    let first = acceptor.accept(first_transport).unwrap();
    let second_transport = ProbeTransport::new();
    let second_drops = Arc::clone(&second_transport.drops);
    let second = acceptor.accept(second_transport).unwrap();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let guard = guard;
        let _session = Session::new(guard.control().take_connection().unwrap());
        panic!("运行时展开故障注入");
    }));
    assert!(result.is_err());
    assert!(matches!(first.end(), Some(ConnectionEnd::HostEnded)));
    assert!(matches!(second.end(), Some(ConnectionEnd::HostEnded)));
    assert_eq!(first_drops.load(Ordering::Relaxed), 1);
    assert_eq!(second_drops.load(Ordering::Relaxed), 1);
    assert!(matches!(
        acceptor.accept(ProbeTransport::new()),
        Err(AcceptRejected::Closed(_))
    ));
}

// 多个排队端点析构故障相互隔离，终态各自写入一次，不遗留其余责任。
#[test]
fn panicking_pending_transports_do_not_orphan_other_receipts() {
    let guard = AdmissionGuard::new(NonZeroUsize::new(2).unwrap()).unwrap();
    let acceptor = guard.acceptor();
    let mut transport = ProbeTransport::new();
    transport.panic_on_drop = true;
    let first_drops = Arc::clone(&transport.drops);
    let first = acceptor.accept(transport).unwrap();
    let mut next = ProbeTransport::new();
    next.panic_on_drop = true;
    let next_drops = Arc::clone(&next.drops);
    let second = acceptor.accept(next).unwrap();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| guard.close()));
    assert!(result.is_err());
    assert!(matches!(first.end(), Some(ConnectionEnd::HostEnded)));
    assert!(matches!(second.end(), Some(ConnectionEnd::HostEnded)));
    assert_eq!(first_drops.load(Ordering::Relaxed), 1);
    assert_eq!(next_drops.load(Ordering::Relaxed), 1);
    guard.close();
    assert_eq!(first_drops.load(Ordering::Relaxed), 1);
    assert_eq!(next_drops.load(Ordering::Relaxed), 1);
}

// 运行时已经展开时，多个排队端点的析构故障仍被收敛，原故障与全部终态保持完整。
#[test]
fn pending_drop_faults_during_unwind_preserve_the_original_failure_and_all_receipts() {
    let guard = AdmissionGuard::new(NonZeroUsize::new(2).unwrap()).unwrap();
    let acceptor = guard.acceptor();
    let mut first_transport = ProbeTransport::new();
    first_transport.panic_on_drop = true;
    let first = acceptor.accept(first_transport).unwrap();
    let mut second_transport = ProbeTransport::new();
    second_transport.panic_on_drop = true;
    let second = acceptor.accept(second_transport).unwrap();
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _guard = guard;
        panic!("原运行时故障");
    }));
    assert_eq!(
        outcome.unwrap_err().downcast_ref::<&str>().copied(),
        Some("原运行时故障")
    );
    assert!(matches!(first.end(), Some(ConnectionEnd::HostEnded)));
    assert!(matches!(second.end(), Some(ConnectionEnd::HostEnded)));
}

// 接纳与停止竞争只有已接纳并被终结或原样 Closed 两种结果，关闭后没有遗漏责任。
#[test]
fn concurrent_accept_and_stop_leave_no_unfinished_admission() {
    for _ in 0..64 {
        let guard = AdmissionGuard::new(NonZeroUsize::MIN).unwrap();
        let control = guard.control();
        let acceptor = guard.acceptor();
        let start = Arc::new(Barrier::new(2));
        let worker_start = Arc::clone(&start);
        let worker_acceptor = acceptor.clone();
        let worker = thread::spawn(move || {
            worker_start.wait();
            worker_acceptor.accept(ProbeTransport::new())
        });
        start.wait();
        control.stop();
        let result = worker.join().unwrap();
        guard.close();
        match result {
            Ok(receipt) => assert!(matches!(receipt.end(), Some(ConnectionEnd::HostEnded))),
            Err(AcceptRejected::Closed(_)) => {}
            Err(AcceptRejected::Full(_)) => panic!("空宿主只有一个接纳者"),
        }
        assert!(matches!(
            acceptor.accept(ProbeTransport::new()),
            Err(AcceptRejected::Closed(_))
        ));
    }
}
