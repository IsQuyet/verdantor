use std::collections::VecDeque;

use net::{BatchId, BatchManifest, ChunkResult, SendRejected, ServerControl, ServerTransport};
use space::ChunkKey;
use world_state::{ChunkTarget, CommitPoint};

use crate::{DisconnectReason, allocation::ExactVec};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Channel {
    Control,
    Chunk,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ItemPosition {
    Initial(usize),
    Repair(ChunkKey),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DeliveryHead {
    pub(super) batch: BatchId,
    pub(super) position: ItemPosition,
    pub(super) channel: Channel,
}

pub(crate) enum InitialMessage {
    Manifest(BatchManifest),
    Cached(Box<ChunkTarget>),
    Payload(Box<ChunkResult>),
}

/// 同一冻结距离序列只有一个队首，缓存控制与区域载荷沿同一顺序交付。
pub(crate) struct DeliveryItem {
    pub(crate) message: InitialMessage,
    heap_bytes: usize,
}

impl DeliveryItem {
    pub(crate) fn manifest(manifest: BatchManifest) -> Self {
        Self {
            heap_bytes: manifest.heap_bytes(),
            message: InitialMessage::Manifest(manifest),
        }
    }

    pub(crate) fn cached(target: ChunkTarget) -> Self {
        Self {
            heap_bytes: target.memory_usage().total_bytes(),
            message: InitialMessage::Cached(Box::new(target)),
        }
    }

    pub(crate) fn payload(result: ChunkResult) -> Self {
        Self {
            heap_bytes: size_of::<ChunkResult>() + result.update.memory_usage().heap_bytes,
            message: InitialMessage::Payload(Box::new(result)),
        }
    }

    pub(super) fn distance_order(&self, center: ChunkKey) -> Option<(u128, u32, [i64; 3])> {
        let key = match &self.message {
            InitialMessage::Manifest(_) => return None,
            InitialMessage::Cached(target) => target.key(),
            InitialMessage::Payload(result) => result.update.key(),
        };
        // 合法 Chunk 编号最多 59 位，三个轴的完整距离平方和由 u128 精确容纳。
        let distance = key
            .coords()
            .into_iter()
            .zip(center.coords())
            .map(|(value, center)| {
                (i128::from(value) - i128::from(center))
                    .unsigned_abs()
                    .pow(2)
            })
            .sum();
        Some((distance, key.space().0, key.coords()))
    }

    #[cfg(test)]
    pub(super) fn item_heap_bytes(&self) -> usize {
        self.heap_bytes
    }

    const fn channel(&self) -> Channel {
        match self.message {
            InitialMessage::Manifest(_) | InitialMessage::Cached(_) => Channel::Control,
            InitialMessage::Payload(_) => Channel::Chunk,
        }
    }
}

struct RepairDelivery {
    result: Box<ChunkResult>,
    heap_bytes: usize,
}

pub(crate) struct Delivery {
    batch: BatchId,
    initial: VecDeque<DeliveryItem>,
    next_initial: usize,
    repair: Option<RepairDelivery>,
    heap_bytes: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum SendOutcome {
    Accepted {
        repair: Option<ChunkKey>,
        finished: bool,
    },
    Full,
}

impl Delivery {
    pub(crate) fn initial(
        batch: BatchId,
        mut items: ExactVec<DeliveryItem>,
        center: ChunkKey,
    ) -> Result<Self, DisconnectReason> {
        // 只在冻结构造中原地排序；manifest 的 None 排在成员之前，之后的中心变化不触碰此队列。
        items.sort_unstable_by_key(|item| item.distance_order(center));
        let heap_bytes = items.iter().try_fold(0_usize, |sum, item| {
            sum.checked_add(item.heap_bytes)
                .ok_or(DisconnectReason::DeliveryInvariant("初发堆费用溢出"))
        })?;
        Ok(Self {
            batch,
            initial: items.into_deque()?,
            next_initial: 0,
            repair: None,
            heap_bytes,
        })
    }

    pub(crate) fn repair(result: ChunkResult) -> Self {
        let batch = result.batch;
        let heap_bytes = size_of::<ChunkResult>() + result.update.memory_usage().heap_bytes;
        Self {
            batch,
            initial: VecDeque::new(),
            next_initial: 0,
            repair: Some(RepairDelivery {
                result: Box::new(result),
                heap_bytes,
            }),
            heap_bytes,
        }
    }

    pub(crate) fn owned_bytes(&self) -> usize {
        size_of::<Self>() + self.initial.capacity() * size_of::<DeliveryItem>() + self.heap_bytes
    }

    pub(super) fn manifest_target(&self) -> Option<CommitPoint> {
        match &self.initial.front()?.message {
            InitialMessage::Manifest(manifest) => Some(manifest.change().target()),
            _ => None,
        }
    }

    pub(super) fn head(&self) -> Option<DeliveryHead> {
        if let Some(item) = self.initial.front() {
            return Some(DeliveryHead {
                batch: self.batch,
                position: ItemPosition::Initial(self.next_initial),
                channel: item.channel(),
            });
        }
        self.repair.as_ref().map(|repair| DeliveryHead {
            batch: self.batch,
            position: ItemPosition::Repair(repair.result.update.key()),
            channel: Channel::Chunk,
        })
    }

    pub(super) fn send_one(
        &mut self,
        transport: &mut dyn ServerTransport,
    ) -> Result<SendOutcome, DisconnectReason> {
        #[cfg(feature = "profiling")]
        let batch = self.batch;
        #[cfg(feature = "profiling")]
        let position = self.head().map(|head| head.position);
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(
            target: "verdantor::profiling",
            "replication.sync.send",
            batch = ?batch,
            position = ?position,
        )
        .entered();
        let result = if let Some(item) = self.initial.pop_front() {
            self.send_initial(item, transport)
        } else if let Some(repair) = self.repair.take() {
            let key = repair.result.update.key();
            match transport.try_send_chunk(*repair.result) {
                Ok(()) => {
                    self.heap_bytes = 0;
                    Ok(SendOutcome::Accepted {
                        repair: Some(key),
                        finished: true,
                    })
                }
                Err(SendRejected::Full(result)) => {
                    self.repair = Some(RepairDelivery {
                        result: Box::new(result),
                        heap_bytes: repair.heap_bytes,
                    });
                    Ok(SendOutcome::Full)
                }
                Err(SendRejected::TooLarge(_)) => {
                    self.heap_bytes = 0;
                    Err(DisconnectReason::MessageTooLarge)
                }
                Err(SendRejected::Disconnected(_)) => {
                    self.heap_bytes = 0;
                    Err(DisconnectReason::PeerClosed)
                }
            }
        } else {
            Err(DisconnectReason::DeliveryInvariant("发送空交付所有者"))
        };
        #[cfg(feature = "profiling")]
        match &result {
            Ok(SendOutcome::Accepted { .. }) => tracing::info!(
                target: "verdantor::profiling",
                batch = ?batch,
                position = ?position,
                outcome = "sent",
                "replication.sync.send.result",
            ),
            Ok(SendOutcome::Full) => tracing::info!(
                target: "verdantor::profiling",
                batch = ?batch,
                position = ?position,
                outcome = "capacity_blocked",
                "replication.sync.send.result",
            ),
            Err(error) => tracing::info!(
                target: "verdantor::profiling",
                batch = ?batch,
                position = ?position,
                outcome = "failed",
                error = ?error,
                "replication.sync.send.result",
            ),
        }
        result
    }

    fn send_initial(
        &mut self,
        item: DeliveryItem,
        transport: &mut dyn ServerTransport,
    ) -> Result<SendOutcome, DisconnectReason> {
        let DeliveryItem {
            message,
            heap_bytes,
        } = item;
        let returned = match message {
            InitialMessage::Manifest(manifest) => {
                match transport.try_send_control(ServerControl::Manifest(manifest)) {
                    Ok(()) => None,
                    Err(SendRejected::Full(ServerControl::Manifest(manifest))) => {
                        Some(InitialMessage::Manifest(manifest))
                    }
                    Err(SendRejected::Full(_)) => {
                        return Err(DisconnectReason::DeliveryInvariant(
                            "传输归还错误的 manifest 类型",
                        ));
                    }
                    Err(SendRejected::TooLarge(_)) => {
                        return self.failed_item(heap_bytes, DisconnectReason::MessageTooLarge);
                    }
                    Err(SendRejected::Disconnected(_)) => {
                        return self.failed_item(heap_bytes, DisconnectReason::PeerClosed);
                    }
                }
            }
            InitialMessage::Cached(target) => {
                match transport.try_send_control(ServerControl::CachedTarget {
                    batch: self.batch,
                    target,
                }) {
                    Ok(()) => None,
                    Err(SendRejected::Full(ServerControl::CachedTarget { batch, target }))
                        if batch == self.batch =>
                    {
                        Some(InitialMessage::Cached(target))
                    }
                    Err(SendRejected::Full(_)) => {
                        return Err(DisconnectReason::DeliveryInvariant(
                            "传输归还错误的缓存目标",
                        ));
                    }
                    Err(SendRejected::TooLarge(_)) => {
                        return self.failed_item(heap_bytes, DisconnectReason::MessageTooLarge);
                    }
                    Err(SendRejected::Disconnected(_)) => {
                        return self.failed_item(heap_bytes, DisconnectReason::PeerClosed);
                    }
                }
            }
            InitialMessage::Payload(result) => match transport.try_send_chunk(*result) {
                Ok(()) => None,
                Err(SendRejected::Full(result)) => Some(InitialMessage::Payload(Box::new(result))),
                Err(SendRejected::TooLarge(_)) => {
                    return self.failed_item(heap_bytes, DisconnectReason::MessageTooLarge);
                }
                Err(SendRejected::Disconnected(_)) => {
                    return self.failed_item(heap_bytes, DisconnectReason::PeerClosed);
                }
            },
        };
        if let Some(message) = returned {
            // 此槽刚由队首移出，归还始终落回原槽且不扩大容量。
            self.initial.push_front(DeliveryItem {
                message,
                heap_bytes,
            });
            return Ok(SendOutcome::Full);
        }
        self.heap_bytes = self
            .heap_bytes
            .checked_sub(heap_bytes)
            .ok_or(DisconnectReason::DeliveryInvariant("初发费用下溢"))?;
        self.next_initial = self
            .next_initial
            .checked_add(1)
            .ok_or(DisconnectReason::DeliveryInvariant("初发条目身份耗尽"))?;
        let finished = self.initial.is_empty();
        if finished {
            // 修复阶段开始之前真正释放全部初发槽位，clear 会继续持有其容量。
            self.initial = VecDeque::new();
        }
        Ok(SendOutcome::Accepted {
            repair: None,
            finished,
        })
    }

    fn failed_item(
        &mut self,
        bytes: usize,
        reason: DisconnectReason,
    ) -> Result<SendOutcome, DisconnectReason> {
        self.heap_bytes = self
            .heap_bytes
            .checked_sub(bytes)
            .ok_or(DisconnectReason::DeliveryInvariant("失败初发费用下溢"))?;
        Err(reason)
    }

    #[cfg(test)]
    pub(crate) fn initial_capacity(&self) -> usize {
        self.initial.capacity()
    }

    #[cfg(test)]
    pub(crate) fn repair_result(&self) -> Option<&ChunkResult> {
        self.repair.as_ref().map(|repair| repair.result.as_ref())
    }

    #[cfg(test)]
    pub(crate) fn initial_items(&self) -> impl Iterator<Item = &DeliveryItem> {
        self.initial.iter()
    }

    #[cfg(test)]
    pub(super) fn total_heap_bytes(&self) -> usize {
        self.heap_bytes
    }

    #[cfg(test)]
    pub(super) fn repair_heap_bytes(&self) -> Option<usize> {
        self.repair.as_ref().map(|repair| repair.heap_bytes)
    }
}
