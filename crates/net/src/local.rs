use std::{
    num::NonZeroUsize,
    sync::{
        Arc, Weak,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use crossbeam_channel::{Receiver, Sender, TryRecvError, TrySendError, bounded};

use crate::{
    ChunkResult, ClientControl, ClientTransport, PayloadSharing, ReceiveError, SendError,
    ServerControl, ServerTransport,
};

/// 单条传输队列的条目与保守可达载荷预算。
#[derive(Debug, Clone, Copy)]
pub struct QueueLimits {
    /// 排队消息数上限。
    pub messages: NonZeroUsize,
    /// 所有排队消息计费字节之和，不跨消息扣除共享。
    ///
    /// 包含消息及其区域载荷、清单列表，不含共享内容表、通道元数据和分配器开销。
    pub bytes: NonZeroUsize,
}

/// 三条独立队列，区域慢消费不占用控制队列的预算。
#[derive(Debug, Clone, Copy)]
pub struct LocalLimits {
    /// 客户端至服务端控制队列。
    pub requests: QueueLimits,
    /// 服务端至客户端控制队列。
    pub control: QueueLimits,
    /// 服务端至客户端区域结果队列。
    pub chunks: QueueLimits,
}

trait Message {
    fn retained_bytes(&self) -> Option<usize>;
}
impl Message for ClientControl {
    fn retained_bytes(&self) -> Option<usize> {
        Some(size_of::<Self>())
    }
}
impl Message for ServerControl {
    fn retained_bytes(&self) -> Option<usize> {
        let extra = match self {
            Self::Manifest(manifest) => size_of_val(manifest.required()),
            Self::Cancelled(_) => 0,
        };
        size_of::<Self>().checked_add(extra)
    }
}
impl Message for ChunkResult {
    fn retained_bytes(&self) -> Option<usize> {
        size_of::<Self>().checked_add(self.snapshot.data().data().memory_usage().total_bytes())
    }
}

struct Budget {
    bytes: AtomicUsize,
    receiving: AtomicBool,
}
struct Charge {
    budget: Arc<Budget>,
    bytes: usize,
}
impl Drop for Charge {
    fn drop(&mut self) {
        self.budget.bytes.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}
struct Queued<M> {
    message: M,
    charge: Charge,
}
struct QueueSender<M> {
    sender: Sender<Queued<M>>,
    receiver: Weak<ReceiveState<M>>,
    budget: Arc<Budget>,
    limit: usize,
}
struct ReceiveState<M> {
    receiver: Receiver<Queued<M>>,
}
impl<M> Drop for ReceiveState<M> {
    fn drop(&mut self) {
        while self.receiver.try_recv().is_ok() {}
    }
}
struct QueueReceiver<M> {
    state: Arc<ReceiveState<M>>,
    budget: Arc<Budget>,
}
impl<M> Drop for QueueReceiver<M> {
    fn drop(&mut self) {
        self.budget.receiving.store(false, Ordering::Release);
    }
}
impl<M: Message> QueueSender<M> {
    fn try_send(&self, message: M) -> Result<(), SendError<M>> {
        // 最后一个接收状态持有者才排空队列，端点退出不会与在途发送交错留下孤立消息。
        let Some(receiving) = self.receiver.upgrade() else {
            return Err(SendError::Disconnected(message));
        };
        if !self.budget.receiving.load(Ordering::Acquire) {
            return Err(SendError::Disconnected(message));
        }
        let Some(bytes) = message
            .retained_bytes()
            .filter(|&bytes| bytes <= self.limit)
        else {
            return Err(SendError::TooLarge(message));
        };
        if self
            .budget
            .bytes
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                (bytes <= self.limit - used).then(|| used + bytes)
            })
            .is_err()
        {
            return Err(SendError::Full(message));
        }
        let queued = Queued {
            message,
            charge: Charge {
                budget: Arc::clone(&self.budget),
                bytes,
            },
        };
        let result = match self.sender.try_send(queued) {
            Ok(()) => Ok(()),
            Err(TrySendError::Full(queued)) => Err(SendError::Full(queued.message)),
            Err(TrySendError::Disconnected(queued)) => Err(SendError::Disconnected(queued.message)),
        };
        drop(receiving);
        result
    }
}
impl<M> QueueReceiver<M> {
    fn try_receive(&self) -> Result<M, ReceiveError> {
        match self.state.receiver.try_recv() {
            Ok(Queued { message, charge }) => {
                drop(charge);
                Ok(message)
            }
            Err(TryRecvError::Empty) => Err(ReceiveError::Empty),
            Err(TryRecvError::Disconnected) => Err(ReceiveError::Disconnected),
        }
    }
}
fn queue<M>(limits: QueueLimits) -> (QueueSender<M>, QueueReceiver<M>) {
    let (sender, receiver) = bounded(limits.messages.get());
    let budget = Arc::new(Budget {
        bytes: AtomicUsize::new(0),
        receiving: AtomicBool::new(true),
    });
    let state = Arc::new(ReceiveState { receiver });
    (
        QueueSender {
            sender,
            receiver: Arc::downgrade(&state),
            budget: Arc::clone(&budget),
            limit: limits.bytes.get(),
        },
        QueueReceiver { state, budget },
    )
}

/// 进程内连接的客户端端点，不能克隆控制发送端来制造独立顺序。
pub struct LocalClient {
    requests: QueueSender<ClientControl>,
    control: QueueReceiver<ServerControl>,
    chunks: QueueReceiver<ChunkResult>,
}
/// 进程内连接的服务端端点，区域对象原样交接，不重新生成或解码。
pub struct LocalServer {
    requests: QueueReceiver<ClientControl>,
    control: QueueSender<ServerControl>,
    chunks: QueueSender<ChunkResult>,
}

/// 创建两端共享协议的进程内连接，不启动线程或访问世界状态。
#[must_use]
pub fn local_connection(limits: LocalLimits) -> (LocalClient, LocalServer) {
    let (request_sender, requests) = queue(limits.requests);
    let (control_sender, control) = queue(limits.control);
    let (chunk_sender, chunks) = queue(limits.chunks);
    (
        LocalClient {
            requests: request_sender,
            control,
            chunks,
        },
        LocalServer {
            requests,
            control: control_sender,
            chunks: chunk_sender,
        },
    )
}
impl ClientTransport for LocalClient {
    fn payload_sharing(&self) -> PayloadSharing {
        PayloadSharing::Shared
    }
    fn try_send(&mut self, message: ClientControl) -> Result<(), SendError<ClientControl>> {
        self.requests.try_send(message)
    }
    fn try_receive_control(&mut self) -> Result<ServerControl, ReceiveError> {
        self.control.try_receive()
    }
    fn try_receive_chunk(&mut self) -> Result<ChunkResult, ReceiveError> {
        self.chunks.try_receive()
    }
}
impl ServerTransport for LocalServer {
    fn payload_sharing(&self) -> PayloadSharing {
        PayloadSharing::Shared
    }
    fn try_send_control(&mut self, message: ServerControl) -> Result<(), SendError<ServerControl>> {
        self.control.try_send(message)
    }
    fn try_send_chunk(&mut self, message: ChunkResult) -> Result<(), SendError<ChunkResult>> {
        self.chunks.try_send(message)
    }
    fn try_receive(&mut self) -> Result<ClientControl, ReceiveError> {
        self.requests.try_receive()
    }
}
