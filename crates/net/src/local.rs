use std::sync::{
    Arc, Weak,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use crossbeam_channel::{Receiver, Sender, TryRecvError, TrySendError, bounded};

use crate::{
    ChunkResult, ClientControl, ClientTransport, LocalLimits, PayloadSharing, QueueLimits,
    ReceiveError, ReceiveLimits, SendRejected, ServerControl, ServerTransport,
};

trait Message {
    fn retained_bytes(&self) -> Option<usize>;
}

impl Message for ClientControl {
    fn retained_bytes(&self) -> Option<usize> {
        let extra = match self {
            Self::Installed { discarded, .. } => size_of_val(discarded.as_ref()),
            Self::Discarded { keys, .. } => size_of_val(keys.as_ref()),
            Self::AuditPage { entries, .. } => size_of_val(entries.as_ref()),
            Self::CachePage { entries, .. } => size_of_val(entries.as_ref()),
            Self::SubmitPickedEdit { intent, .. } => size_of_val(intent.as_ref()),
            Self::MoveCharacterBatch(batch) => size_of_val(batch.intents()),
            Self::CacheOffer { .. }
            | Self::Subscribe { .. }
            | Self::UpdateInterest { .. }
            | Self::MissingBase { .. }
            | Self::AuditFrozen { .. }
            | Self::AuditEnded { .. }
            | Self::Cancel(_)
            | Self::Resync(_)
            | Self::SubmitEdit(_)
            | Self::SpawnCharacter
            | Self::SwitchMovement(_) => 0,
        };
        size_of::<Self>().checked_add(extra)
    }
}

impl Message for ServerControl {
    fn retained_bytes(&self) -> Option<usize> {
        let extra = match self {
            Self::Manifest(manifest) => manifest.heap_bytes(),
            Self::InterestResult(response) => size_of_val(response.as_ref()),
            Self::CharacterStream(update) => size_of_val(update.as_ref()),
            Self::MovementSwitched(outcome) => size_of_val(outcome.as_ref()),
            Self::CachedTarget { target, .. } => {
                let usage = target.memory_usage();
                usage.inline_bytes.checked_add(usage.heap_bytes)?
            }
            Self::CacheRead { .. }
            | Self::CacheReady { .. }
            | Self::Cancelled(_)
            | Self::AuditBegin { .. }
            | Self::AuditRead { .. }
            | Self::AuditFinish { .. }
            | Self::AuditClosed { .. }
            | Self::EditOutcome { .. }
            | Self::SavedWatermark(_) => 0,
        };
        size_of::<Self>().checked_add(extra)
    }
}

impl Message for ChunkResult {
    fn retained_bytes(&self) -> Option<usize> {
        // update 内联对象已含于消息，只追加其自有载荷与历史堆内存。
        size_of::<Self>().checked_add(self.update.memory_usage().heap_bytes)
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
    fn try_send(&self, message: M) -> Result<(), SendRejected<M>> {
        // 最后一个接收状态持有者才排空队列，端点退出不会与在途发送交错留下孤立消息。
        let Some(receiving) = self.receiver.upgrade() else {
            return Err(SendRejected::Disconnected(message));
        };
        if !self.budget.receiving.load(Ordering::Acquire) {
            return Err(SendRejected::Disconnected(message));
        }
        let Some(bytes) = message
            .retained_bytes()
            .filter(|&bytes| bytes <= self.limit)
        else {
            return Err(SendRejected::TooLarge(message));
        };
        if self
            .budget
            .bytes
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                (bytes <= self.limit - used).then(|| used + bytes)
            })
            .is_err()
        {
            return Err(SendRejected::Full(message));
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
            Err(TrySendError::Full(queued)) => Err(SendRejected::Full(queued.message)),
            Err(TrySendError::Disconnected(queued)) => {
                Err(SendRejected::Disconnected(queued.message))
            }
        };
        drop(receiving);
        result
    }
}

impl<M> QueueReceiver<M> {
    fn try_receive(&self, limits: ReceiveLimits) -> Result<M, ReceiveError> {
        match self.state.receiver.try_recv() {
            Ok(Queued { message, charge }) if charge.bytes <= limits.owned_bytes.get() => {
                drop(charge);
                Ok(message)
            }
            Ok(Queued { message, charge }) => {
                drop(message);
                drop(charge);
                Err(ReceiveError::TooLarge)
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
    fn try_send(&mut self, message: ClientControl) -> Result<(), SendRejected<ClientControl>> {
        self.requests.try_send(message)
    }
    fn try_receive_control(
        &mut self,
        limits: ReceiveLimits,
    ) -> Result<ServerControl, ReceiveError> {
        self.control.try_receive(limits)
    }
    fn try_receive_chunk(&mut self, limits: ReceiveLimits) -> Result<ChunkResult, ReceiveError> {
        self.chunks.try_receive(limits)
    }
}

impl ServerTransport for LocalServer {
    fn payload_sharing(&self) -> PayloadSharing {
        PayloadSharing::Shared
    }
    fn try_send_control(
        &mut self,
        message: ServerControl,
    ) -> Result<(), SendRejected<ServerControl>> {
        self.control.try_send(message)
    }
    fn try_send_chunk(&mut self, message: ChunkResult) -> Result<(), SendRejected<ChunkResult>> {
        self.chunks.try_send(message)
    }
    fn try_receive(&mut self, limits: ReceiveLimits) -> Result<ClientControl, ReceiveError> {
        self.requests.try_receive(limits)
    }
}

#[cfg(test)]
mod tests {
    use std::{
        num::NonZeroUsize,
        sync::{
            Arc,
            mpsc::{Receiver, SyncSender, sync_channel},
        },
        thread,
    };

    use super::*;

    struct DropMessage {
        started: Option<SyncSender<()>>,
        release: Option<Receiver<()>>,
    }

    impl Message for DropMessage {
        fn retained_bytes(&self) -> Option<usize> {
            Some(8)
        }
    }

    impl Drop for DropMessage {
        fn drop(&mut self) {
            if let Some(started) = &self.started {
                started.send(()).unwrap();
                self.release.take().unwrap().recv().unwrap();
            }
        }
    }

    fn message() -> DropMessage {
        DropMessage {
            started: None,
            release: None,
        }
    }

    // 超限消息析构结束前仍持有发送额度，并在析构完成后才允许新发送。
    #[test]
    fn oversized_message_keeps_its_charge_until_drop_finishes() {
        let queue_limits = QueueLimits {
            messages: NonZeroUsize::MIN,
            bytes: NonZeroUsize::new(8).unwrap(),
        };
        let (sender, receiver) = queue(queue_limits);
        let receiver = Arc::new(std::sync::Mutex::new(receiver));
        let (started, wait_for_drop) = sync_channel(0);
        let (continue_drop, release) = sync_channel(0);
        assert!(
            sender
                .try_send(DropMessage {
                    started: Some(started),
                    release: Some(release),
                })
                .is_ok()
        );

        let worker_receiver = Arc::clone(&receiver);
        let worker = thread::spawn(move || {
            worker_receiver.lock().unwrap().try_receive(ReceiveLimits {
                owned_bytes: NonZeroUsize::new(7).unwrap(),
                construction_extra_bytes: 0,
            })
        });
        wait_for_drop.recv().unwrap();
        assert!(matches!(
            sender.try_send(message()),
            Err(SendRejected::Full(_))
        ));

        continue_drop.send(()).unwrap();
        assert!(matches!(
            worker.join().unwrap(),
            Err(ReceiveError::TooLarge)
        ));
        assert!(sender.try_send(message()).is_ok());
        assert!(
            receiver
                .lock()
                .unwrap()
                .try_receive(ReceiveLimits {
                    owned_bytes: NonZeroUsize::new(8).unwrap(),
                    construction_extra_bytes: 0,
                })
                .is_ok()
        );
    }
}
