use std::{
    collections::VecDeque,
    num::NonZeroUsize,
    sync::{
        Arc, Mutex, OnceLock, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
    thread::Thread,
};

use net::{LocalServer, ServerTransport};

use super::receipt::{AcceptedConnection, ConnectionReceipt, ConnectionResponsibility, Slots};
use crate::{AcceptRejected, AdmissionError, identity::SessionSequence};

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

impl Shared {
    fn stop(&self) {
        {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            state.closed.get_or_insert(ClosedBy::Stop);
            self.stopped.store(true, Ordering::Release);
        }
        self.wake();
    }

    fn stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }

    fn identity_exhausted(&self) -> bool {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.closed == Some(ClosedBy::IdentityExhausted)
    }

    fn take_connection(&self) -> Option<AcceptedConnection> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if state.closed.is_some() {
            return None;
        }
        state.queued.pop_front()
    }

    fn bind_thread(&self, thread: Thread) {
        self.thread.get_or_init(|| thread);
    }

    fn wake(&self) {
        if let Some(thread) = self.thread.get() {
            thread.unpark();
        }
    }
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
    /// 已接纳但尚未安装的连接也会在宿主结束时发布终态。此入口用于受信的程序化
    /// 会话，允许离散编辑命令。游戏窗口使用显式的本地玩家接纳。
    ///
    /// # Errors
    ///
    /// 槽位已满时 Full、宿主已结束接纳或身份耗尽时 Closed，均退还原始端点。
    pub fn accept<T>(&self, transport: T) -> Result<ConnectionReceipt, AcceptRejected<T>>
    where
        T: ServerTransport + Send + Sync + 'static,
    {
        self.accept_with(transport, false)
    }

    /// 接纳进程内玩家连接。地形编辑必须携带选取意图，离散命令入口保持封闭。
    ///
    /// # Errors
    ///
    /// 槽位已满或接纳已关闭时退还原始本地端点，行为与常规接纳一致。
    pub fn accept_local_player(
        &self,
        transport: LocalServer,
    ) -> Result<ConnectionReceipt, AcceptRejected<LocalServer>> {
        self.accept_with(transport, true)
    }

    fn accept_with<T>(
        &self,
        transport: T,
        local_player: bool,
    ) -> Result<ConnectionReceipt, AcceptRejected<T>>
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
            self.shared.wake();
            return Err(AcceptRejected::Closed(transport));
        };
        let (receipt, responsibility) = ConnectionResponsibility::new(session, slot);
        // 队列预留至槽位上限；此处只移动端点，不调用外部实现或触发其析构。
        state.queued.push_back(AcceptedConnection {
            transport: Box::new(transport),
            local_player,
            responsibility,
        });
        drop(state);
        self.shared.wake();
        Ok(receipt)
    }
}

/// 宿主侧的接纳控制句柄，持有停止与唤醒线程绑定权，不对外分发给连接提交方。
pub struct AdmissionControl {
    shared: Arc<Shared>,
}

impl AdmissionControl {
    /// 取得可克隆的窄接纳能力句柄，不含停止或线程绑定权。
    #[must_use]
    pub fn acceptor(&self) -> ServerAcceptor {
        ServerAcceptor {
            shared: Arc::clone(&self.shared),
        }
    }

    /// 关闭接纳入口并唤醒已绑定的模拟线程。
    pub fn stop(&self) {
        self.shared.stop();
    }

    /// 绑定工作线程句柄，接纳新连接或停止时用于及时唤醒。
    pub fn bind_thread(&self, thread: Thread) {
        self.shared.bind_thread(thread);
    }

    pub(crate) fn take_connection(&self) -> Option<AcceptedConnection> {
        self.shared.take_connection()
    }
}

/// 在运行时构造前取得的关闭所有权，展开也会关闭接纳并终结未安装项。
pub struct AdmissionGuard {
    shared: Arc<Shared>,
}

impl AdmissionGuard {
    /// 按连接上限预留有界接纳队列并分配本宿主的会话身份序列。
    ///
    /// # Errors
    ///
    /// 宿主身份序列耗尽或无法预留接纳队列时返回 [`AdmissionError`]。
    pub fn new(limit: NonZeroUsize) -> Result<Self, AdmissionError> {
        let mut queued = VecDeque::new();
        queued
            .try_reserve_exact(limit.get())
            .map_err(AdmissionError::Allocation)?;
        Ok(Self {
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
        })
    }

    /// 取得可克隆的窄接纳能力句柄，不含停止或线程绑定权。
    #[must_use]
    pub fn acceptor(&self) -> ServerAcceptor {
        ServerAcceptor {
            shared: Arc::clone(&self.shared),
        }
    }

    /// 取得仅供宿主生命周期与运行循环持有的控制句柄。
    #[must_use]
    pub fn control(&self) -> AdmissionControl {
        AdmissionControl {
            shared: Arc::clone(&self.shared),
        }
    }

    /// 接纳入口是否已停止（含正常关闭或会话身份耗尽）。
    #[must_use]
    pub fn stopped(&self) -> bool {
        self.shared.stopped()
    }

    /// 接纳入口是否因会话身份序列耗尽而关闭。
    #[must_use]
    pub fn identity_exhausted(&self) -> bool {
        self.shared.identity_exhausted()
    }

    /// 停止接纳并在锁外逐一终结尚未安装的排队连接。
    ///
    /// # Panics
    ///
    /// 若某个尚未安装的连接端点在析构时发生 panic，会在完成其余排队连接清理后继续向上传播首个 panic。
    pub fn close(&self) {
        self.shared.stop();
        let mut queued = {
            let mut state = self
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
        let control = guard.control();
        let acceptor = guard.acceptor();
        {
            let mut state = guard.shared.state.lock().unwrap();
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
        assert!(guard.stopped());
        assert!(guard.identity_exhausted());
        assert!(control.take_connection().is_none());
        assert!(guard.shared.slots.reserve().is_some());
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
        assert!(guard.identity_exhausted());
    }
}
