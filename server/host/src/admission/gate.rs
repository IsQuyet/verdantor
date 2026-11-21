use std::{
    collections::VecDeque,
    num::NonZeroUsize,
    sync::{
        Arc, Mutex, OnceLock, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
    thread::Thread,
};

use net::ServerTransport;

use super::receipt::{AcceptedConnection, ConnectionReceipt, ConnectionResponsibility, Slots};
use crate::{AcceptRejected, StartError, identity::SessionSequence};

#[derive(Clone, Copy, PartialEq, Eq)]
enum ClosedBy {
    Stop,
    IdentityExhausted,
}

struct State {
    closed: Option<ClosedBy>,
    sequence: SessionSequence,
    queued: VecDeque<AcceptedConnection>,
}

struct Shared {
    state: Mutex<State>,
    slots: Arc<Slots>,
    stopped: AtomicBool,
    thread: OnceLock<Thread>,
}

/// 同一宿主的窄接纳能力，可跨线程克隆，不提供世界查询或停止权。
#[derive(Clone)]
pub struct ServerAcceptor {
    shared: Arc<Shared>,
}

impl ServerAcceptor {
    /// 移交一条已建立的端点，成功时宿主承担其安装或终结责任。
    ///
    /// 接纳与停止由同一临界区排序。返回的身份可以立即用于客户端装配，
    /// 已接纳但尚未安装的连接也会在宿主结束时发布终态。
    ///
    /// # Errors
    ///
    /// 槽位已满时 Full、宿主已结束接纳或身份耗尽时 Closed，均退还原始端点。
    pub fn accept<T>(&self, transport: T) -> Result<ConnectionReceipt, AcceptRejected<T>>
    where
        T: ServerTransport + Send + Sync + 'static,
    {
        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if state.closed.is_some() {
            drop(state);
            return Err(AcceptRejected::Closed(transport));
        }
        let Some(slot) = self.shared.slots.reserve() else {
            drop(state);
            return Err(AcceptRejected::Full(transport));
        };
        let Some(session) = state.sequence.next() else {
            state.closed = Some(ClosedBy::IdentityExhausted);
            self.shared.stopped.store(true, Ordering::Release);
            drop(state);
            drop(slot);
            self.wake();
            return Err(AcceptRejected::Closed(transport));
        };
        let (receipt, responsibility) = ConnectionResponsibility::new(session, slot);
        // 队列预留至槽位上限；此处只移动端点，不调用外部实现或触发其析构。
        state.queued.push_back(AcceptedConnection {
            transport: Box::new(transport),
            responsibility,
        });
        drop(state);
        self.wake();
        Ok(receipt)
    }

    pub(crate) fn stop(&self) {
        {
            let mut state = self
                .shared
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            state.closed.get_or_insert(ClosedBy::Stop);
            self.shared.stopped.store(true, Ordering::Release);
        }
        self.wake();
    }

    pub(crate) fn stopped(&self) -> bool {
        self.shared.stopped.load(Ordering::Acquire)
    }

    pub(crate) fn identity_exhausted(&self) -> bool {
        let state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        state.closed == Some(ClosedBy::IdentityExhausted)
    }

    pub(crate) fn take_connection(&self) -> Option<AcceptedConnection> {
        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if state.closed.is_some() {
            return None;
        }
        state.queued.pop_front()
    }

    pub(crate) fn bind_thread(&self, thread: Thread) {
        self.shared.thread.get_or_init(|| thread);
    }

    fn wake(&self) {
        if let Some(thread) = self.shared.thread.get() {
            thread.unpark();
        }
    }
}

/// 在运行时构造前取得的关闭所有权，展开也会关闭接纳并终结未安装项。
pub(crate) struct AdmissionGuard {
    acceptor: ServerAcceptor,
}

impl AdmissionGuard {
    pub(crate) fn new(limit: NonZeroUsize) -> Result<Self, StartError> {
        let mut queued = VecDeque::new();
        queued
            .try_reserve_exact(limit.get())
            .map_err(StartError::Allocation)?;
        Ok(Self {
            acceptor: ServerAcceptor {
                shared: Arc::new(Shared {
                    state: Mutex::new(State {
                        closed: None,
                        sequence: SessionSequence::new()?,
                        queued,
                    }),
                    slots: Slots::new(limit),
                    stopped: AtomicBool::new(false),
                    thread: OnceLock::new(),
                }),
            },
        })
    }

    pub(crate) fn acceptor(&self) -> ServerAcceptor {
        self.acceptor.clone()
    }

    pub(crate) fn close(&self) {
        self.acceptor.stop();
        let mut queued = {
            let mut state = self
                .acceptor
                .shared
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            std::mem::take(&mut state.queued)
        };
        // 每项在锁外独立终结；单个析构故障不会让其余端点在同一展开栈中再次 panic。
        let mut failure = None;
        while let Some(connection) = queued.pop_front() {
            let result =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(connection)));
            if let Err(payload) = result
                && failure.is_none()
            {
                failure = Some(payload);
            }
        }
        if let Some(payload) = failure {
            std::panic::resume_unwind(payload);
        }
    }
}

impl Drop for AdmissionGuard {
    fn drop(&mut self) {
        let unwinding = std::thread::panicking();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.close()));
        // 已有运行故障正在展开时，保留原故障；全部排队责任仍由 close 完成。
        if let Err(payload) = result
            && !unwinding
        {
            std::panic::resume_unwind(payload);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 身份耗尽原样退回端点、归还临时槽并关闭接纳，停止标志保留明确故障来源。
    #[test]
    fn exhausted_identities_close_admission_without_losing_the_transport_or_slot() {
        let guard = AdmissionGuard::new(NonZeroUsize::MIN).unwrap();
        let acceptor = guard.acceptor();
        {
            let mut state = acceptor.shared.state.lock().unwrap();
            state.sequence = SessionSequence::exhausted_fixture();
        }
        let queue = net::QueueLimits {
            messages: NonZeroUsize::MIN,
            bytes: NonZeroUsize::new(4096).unwrap(),
        };
        let (mut client, transport) = net::local_connection(net::LocalLimits {
            requests: queue,
            control: queue,
            chunks: queue,
        });
        let Err(AcceptRejected::Closed(returned)) = acceptor.accept(transport) else {
            panic!("身份耗尽必须退还端点");
        };
        assert!(acceptor.stopped());
        assert!(acceptor.identity_exhausted());
        assert!(acceptor.take_connection().is_none());
        assert!(acceptor.shared.slots.reserve().is_some());
        assert_eq!(
            net::ClientTransport::try_receive_control(
                &mut client,
                crate::tests::support::RECEIVE_LIMITS
            ),
            Err(net::ReceiveError::Empty)
        );
        drop(returned);
        assert_eq!(
            net::ClientTransport::try_receive_control(
                &mut client,
                crate::tests::support::RECEIVE_LIMITS
            ),
            Err(net::ReceiveError::Disconnected)
        );
        guard.close();
        assert!(acceptor.identity_exhausted());
    }
}
