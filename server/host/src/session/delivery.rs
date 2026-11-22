use std::collections::VecDeque;

use net::{BatchId, BatchManifest, ChunkResult, SendRejected, ServerControl, ServerTransport};
use space::ChunkKey;
use world_state::ChunkTarget;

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

    fn distance_order(&self, center: ChunkKey) -> Option<(u128, u32, [i64; 3])> {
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
            "host.sync.send",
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
                "host.sync.send.result",
            ),
            Ok(SendOutcome::Full) => tracing::info!(
                target: "verdantor::profiling",
                batch = ?batch,
                position = ?position,
                outcome = "capacity_blocked",
                "host.sync.send.result",
            ),
            Err(error) => tracing::info!(
                target: "verdantor::profiling",
                batch = ?batch,
                position = ?position,
                outcome = "failed",
                error = ?error,
                "host.sync.send.result",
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
}

#[cfg(test)]
mod tests {
    use std::{num::NonZeroU64, sync::Arc};

    #[cfg(feature = "profiling")]
    use std::sync::Mutex;

    use content::{ContentChunk, compile};
    use net::{
        BatchChange, ClientControl, PayloadSharing, ReceiveError, SessionId, SubscriptionId,
    };
    use space::SpaceId;
    use voxel::{ChunkData, ChunkIndex, NaturalId, NaturalSample, VoxelSample};
    use world_state::{
        ChunkSnapshot, ChunkUpdate, CommitPoint, GenerationId, RunEpoch, UpdateResolution, WorldId,
        WorldRun,
    };

    use super::*;

    #[cfg(feature = "profiling")]
    #[derive(Clone)]
    struct ProfilingCapture(Arc<Mutex<Vec<String>>>);

    #[cfg(feature = "profiling")]
    impl<S> tracing_subscriber::Layer<S> for ProfilingCapture
    where
        S: tracing::Subscriber + for<'lookup> tracing_subscriber::registry::LookupSpan<'lookup>,
    {
        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            _ctx: tracing_subscriber::layer::Context<'_, S>,
        ) {
            let mut fields = ProfilingFields::default();
            event.record(&mut fields);
            self.0.lock().unwrap().push(format!(
                "{}:{}:{}",
                event.metadata().target(),
                event.metadata().name(),
                fields.0,
            ));
        }
    }

    #[cfg(feature = "profiling")]
    #[derive(Default)]
    struct ProfilingFields(String);

    #[cfg(feature = "profiling")]
    impl tracing::field::Visit for ProfilingFields {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            use std::fmt::Write as _;
            let _ = write!(self.0, "{}={value:?};", field.name());
        }
    }

    #[derive(Clone, Copy, Default)]
    enum Attempt {
        #[default]
        Accept,
        Full,
        TooLarge,
        Disconnected,
    }

    #[derive(Default)]
    struct Transport {
        controls: Vec<ServerControl>,
        chunks: Vec<ChunkResult>,
        order: Vec<(char, Option<ChunkKey>)>,
        control_attempts: VecDeque<Attempt>,
        chunk_attempts: VecDeque<Attempt>,
    }

    fn attempt<T>(attempt: Attempt, value: T) -> Result<T, SendRejected<T>> {
        match attempt {
            Attempt::Accept => Ok(value),
            Attempt::Full => Err(SendRejected::Full(value)),
            Attempt::TooLarge => Err(SendRejected::TooLarge(value)),
            Attempt::Disconnected => Err(SendRejected::Disconnected(value)),
        }
    }

    impl ServerTransport for Transport {
        fn payload_sharing(&self) -> PayloadSharing {
            PayloadSharing::Shared
        }
        fn try_send_control(
            &mut self,
            message: ServerControl,
        ) -> Result<(), SendRejected<ServerControl>> {
            let message = attempt(
                self.control_attempts.pop_front().unwrap_or_default(),
                message,
            )?;
            self.order.push(match &message {
                ServerControl::Manifest(_) => ('M', None),
                ServerControl::CachedTarget { target, .. } => ('C', Some(target.key())),
                _ => panic!("交付所有者只发送批次控制"),
            });
            self.controls.push(message);
            Ok(())
        }
        fn try_send_chunk(
            &mut self,
            message: ChunkResult,
        ) -> Result<(), SendRejected<ChunkResult>> {
            let message = attempt(self.chunk_attempts.pop_front().unwrap_or_default(), message)?;
            self.order.push(('P', Some(message.update.key())));
            self.chunks.push(message);
            Ok(())
        }
        fn try_receive(
            &mut self,
            _limits: net::ReceiveLimits,
        ) -> Result<ClientControl, ReceiveError> {
            Err(ReceiveError::Empty)
        }
    }

    fn batch() -> BatchId {
        BatchId::new(
            SubscriptionId::new(SessionId::new(uuid::Uuid::from_u128(2)), NonZeroU64::MIN),
            NonZeroU64::MIN,
        )
    }

    fn result(x: i64, mixed: bool) -> ChunkResult {
        result_at(ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap(), mixed)
    }

    fn result_at(key: ChunkKey, mixed: bool) -> ChunkResult {
        let run = WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: RunEpoch::FIRST,
        };
        let data = ChunkData::from_fn(|index| {
            if mixed && index == ChunkIndex::new(0).unwrap() {
                VoxelSample {
                    natural: NaturalSample::new(NaturalId(0), 200).unwrap(),
                    ..VoxelSample::AIR
                }
            } else {
                VoxelSample::AIR
            }
        });
        ChunkResult {
            batch: batch(),
            update: ChunkUpdate::full(ChunkSnapshot::baseline(
                run,
                key,
                GenerationId::from_hash(blake3::hash(b"delivery-accounting")),
                ContentChunk::new(Arc::new(compile(&[]).unwrap()), data).unwrap(),
            )),
        }
    }

    fn mixed_delivery() -> Delivery {
        let chunks = [result(0, true), result(1, true), result(2, false)];
        let manifest = BatchManifest::new(
            batch(),
            BatchChange::Snapshot {
                at: chunks[0].update.changed_at(),
            },
            crate::tests::support::approval((batch()).subscription()),
            chunks.iter().map(|chunk| chunk.update.key()).collect(),
        )
        .unwrap();
        let mut items = ExactVec::new(4).unwrap();
        items.push(DeliveryItem::manifest(manifest)).unwrap();
        items
            .push(DeliveryItem::payload(chunks[0].clone()))
            .unwrap();
        items
            .push(DeliveryItem::cached(chunks[1].update.target().clone()))
            .unwrap();
        items
            .push(DeliveryItem::payload(chunks[2].clone()))
            .unwrap();
        Delivery::initial(batch(), items, ChunkKey::new(SpaceId(1), [0; 3]).unwrap()).unwrap()
    }

    fn update_heap(update: &ChunkUpdate) -> usize {
        let UpdateResolution::Ready(snapshot) = update.resolve(None).unwrap() else {
            panic!("完整测试载荷");
        };
        snapshot.data().data().memory_usage().heap_bytes
            + snapshot.brick_changes().memory_usage().heap_bytes
    }

    fn assert_accounting(delivery: &Delivery) {
        let initial = delivery
            .initial
            .iter()
            .map(|item| {
                let actual = match &item.message {
                    InitialMessage::Manifest(manifest) => manifest.heap_bytes(),
                    InitialMessage::Cached(target) => {
                        size_of::<ChunkTarget>() + target.memory_usage().heap_bytes
                    }
                    InitialMessage::Payload(result) => {
                        size_of::<ChunkResult>() + update_heap(&result.update)
                    }
                };
                assert_eq!(item.heap_bytes, actual);
                actual
            })
            .sum::<usize>();
        let repair = delivery.repair.as_ref().map_or(0, |repair| {
            let actual = size_of::<ChunkResult>() + update_heap(&repair.result.update);
            assert_eq!(repair.heap_bytes, actual);
            actual
        });
        assert_eq!(delivery.heap_bytes, initial + repair);
        assert_eq!(
            delivery.owned_bytes(),
            size_of::<Delivery>()
                + delivery.initial.capacity() * size_of::<DeliveryItem>()
                + initial
                + repair
        );
    }

    // 所有编码使用同一规范序列，数据队首受阻时后面的缓存控制也保持原位。
    #[test]
    fn mixed_initial_delivery_preserves_manifest_and_cross_channel_head_order() {
        let mut delivery = mixed_delivery();
        let mut transport = Transport::default();
        assert_accounting(&delivery);
        assert!(matches!(
            delivery.send_one(&mut transport).unwrap(),
            SendOutcome::Accepted { .. }
        ));
        let head = delivery.head();
        let bytes = delivery.owned_bytes();
        transport
            .chunk_attempts
            .extend([Attempt::Full, Attempt::Full]);
        for _ in 0..2 {
            assert_eq!(
                delivery.send_one(&mut transport).unwrap(),
                SendOutcome::Full
            );
            assert_eq!(delivery.head(), head);
            assert_eq!(delivery.owned_bytes(), bytes);
            assert_eq!(transport.order, [('M', None)]);
            assert_accounting(&delivery);
        }
        for _ in 0..3 {
            delivery.send_one(&mut transport).unwrap();
        }
        let key = |x| Some(ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap());
        assert_eq!(
            transport.order,
            [('M', None), ('P', key(0)), ('C', key(1)), ('P', key(2))]
        );
        assert!(delivery.head().is_none());
        assert_eq!(delivery.initial.capacity(), 0);
        assert_accounting(&delivery);
    }

    // 缓存 Full 背压归还同一 Box，完整目标历史和队列空槽费用都继续存在。
    #[test]
    fn cached_backpressure_returns_the_original_target_and_exact_owner_cost() {
        let result = result(0, true);
        let mut items = ExactVec::new(1).unwrap();
        items
            .push(DeliveryItem::cached(result.update.target().clone()))
            .unwrap();
        let mut delivery =
            Delivery::initial(batch(), items, ChunkKey::new(SpaceId(1), [0; 3]).unwrap()).unwrap();
        let InitialMessage::Cached(target) = &delivery.initial[0].message else {
            panic!("缓存项");
        };
        let pointer = std::ptr::from_ref(target.as_ref());
        let bytes = delivery.owned_bytes();
        let mut transport = Transport::default();
        transport
            .control_attempts
            .extend([Attempt::Full, Attempt::Full]);
        for _ in 0..2 {
            assert_eq!(
                delivery.send_one(&mut transport).unwrap(),
                SendOutcome::Full
            );
            let InitialMessage::Cached(target) = &delivery.initial[0].message else {
                panic!("原缓存项");
            };
            assert!(std::ptr::eq(target.as_ref(), pointer));
            assert_eq!(delivery.owned_bytes(), bytes);
            assert_accounting(&delivery);
        }
    }

    // 修复所有者只持有单项对象，重复 Full 不复制载荷，也不改变其冻结值。
    #[test]
    fn repair_backpressure_preserves_the_single_materialized_object() {
        let result = result(0, true);
        let original = result.update.clone();
        let mut delivery = Delivery::repair(result);
        let bytes = delivery.owned_bytes();
        let mut transport = Transport::default();
        transport
            .chunk_attempts
            .extend([Attempt::Full, Attempt::Full]);
        for _ in 0..2 {
            assert_eq!(
                delivery.send_one(&mut transport).unwrap(),
                SendOutcome::Full
            );
            assert_eq!(delivery.repair.as_ref().unwrap().result.update, original);
            assert_eq!(delivery.owned_bytes(), bytes);
            assert_accounting(&delivery);
        }
        assert!(matches!(
            delivery.send_one(&mut transport).unwrap(),
            SendOutcome::Accepted {
                repair: Some(_),
                finished: true
            }
        ));
        assert!(delivery.repair.is_none());
        assert_accounting(&delivery);
    }

    // 成功、致命失败和整体取消分别释放自己拥有的项，保留其他队列费用。
    #[test]
    fn fatal_failure_and_cancellation_release_only_their_owned_payloads() {
        for failed in [Attempt::TooLarge, Attempt::Disconnected] {
            let mut delivery = mixed_delivery();
            let mut transport = Transport::default();
            delivery.send_one(&mut transport).unwrap();
            transport.chunk_attempts.push_back(failed);
            assert!(matches!(
                delivery.send_one(&mut transport),
                Err(DisconnectReason::MessageTooLarge | DisconnectReason::PeerClosed)
            ));
            assert_eq!(delivery.initial.len(), 2);
            assert_accounting(&delivery);
        }
        let result = result(0, true);
        let held = Arc::downgrade(result.update.content());
        let delivery = Delivery::repair(result);
        assert_eq!(held.strong_count(), 1);
        drop(delivery);
        assert_eq!(held.strong_count(), 0);
    }

    // 空列表与纯退出所需的单个 manifest 槽均保持精确转换，末项接纳释放全部容量。
    #[test]
    fn zero_and_single_manifest_queues_keep_exact_capacities() {
        let empty = Delivery::initial(
            batch(),
            ExactVec::new(0).unwrap(),
            ChunkKey::new(SpaceId(1), [0; 3]).unwrap(),
        )
        .unwrap();
        assert_eq!(empty.initial.capacity(), 0);
        let at = CommitPoint::baseline(WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: RunEpoch::FIRST,
        });
        let manifest = BatchManifest::range(
            batch(),
            at,
            at,
            crate::tests::support::approval((batch()).subscription()),
            Vec::new(),
            vec![result(0, false).update.key()],
        )
        .unwrap();
        let mut items = ExactVec::new(1).unwrap();
        items.push(DeliveryItem::manifest(manifest)).unwrap();
        let mut delivery =
            Delivery::initial(batch(), items, ChunkKey::new(SpaceId(1), [0; 3]).unwrap()).unwrap();
        assert_eq!(delivery.initial.capacity(), 1);
        assert_eq!(
            delivery.send_one(&mut Transport::default()).unwrap(),
            SendOutcome::Accepted {
                repair: None,
                finished: true
            }
        );
        assert_eq!(delivery.initial.capacity(), 0);
        assert_accounting(&delivery);
    }

    // 世界相反角的三轴距离平方和保持完整整数精度，Full 与缓存目标共用同一评分。
    #[test]
    fn distance_order_covers_opposite_extreme_world_corners_for_every_encoding() {
        let low = ChunkKey::containing(space::WorldPos::new(SpaceId(1), [i64::MIN; 3]));
        let high = ChunkKey::containing(space::WorldPos::new(SpaceId(1), [i64::MAX; 3]));
        let span = u128::from(high.coords()[0].abs_diff(low.coords()[0]));
        for (center, target) in [(low, high), (high, low)] {
            let result = result_at(target, false);
            let cached = DeliveryItem::cached(result.update.target().clone());
            let full = DeliveryItem::payload(result);
            let expected = Some((3 * span.pow(2), target.space().0, target.coords()));
            assert_eq!(cached.distance_order(center), expected);
            assert_eq!(full.distance_order(center), expected);
        }
    }

    // 相同距离按区域键打破平局；manifest 在任何成员前，规范 required 顺序独立保持。
    #[test]
    fn equal_distances_use_region_identity_and_keep_the_manifest_prerequisite() {
        let center = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let targets = [[1, 0, 0], [-1, 0, 0], [0, 1, 0]]
            .map(|coords| result_at(ChunkKey::new(SpaceId(1), coords).unwrap(), false));
        let manifest = BatchManifest::new(
            batch(),
            BatchChange::Snapshot {
                at: targets[0].update.changed_at(),
            },
            crate::tests::support::approval(batch().subscription()),
            targets.iter().map(|result| result.update.key()).collect(),
        )
        .unwrap();
        let canonical = manifest.required().to_vec();
        let mut items = ExactVec::new(4).unwrap();
        items
            .push(DeliveryItem::payload(targets[0].clone()))
            .unwrap();
        items
            .push(DeliveryItem::cached(targets[1].update.target().clone()))
            .unwrap();
        items.push(DeliveryItem::manifest(manifest)).unwrap();
        items
            .push(DeliveryItem::payload(targets[2].clone()))
            .unwrap();
        let mut delivery = Delivery::initial(batch(), items, center).unwrap();
        assert_accounting(&delivery);
        let mut transport = Transport::default();
        for _ in 0..4 {
            delivery.send_one(&mut transport).unwrap();
        }
        assert_eq!(
            transport.order,
            [
                ('M', None),
                ('C', Some(targets[1].update.key())),
                ('P', Some(targets[2].update.key())),
                ('P', Some(targets[0].update.key()))
            ]
        );
        let ServerControl::Manifest(sent) = &transport.controls[0] else {
            panic!("先决 manifest");
        };
        assert_eq!(sent.required(), canonical);
        assert_accounting(&delivery);
    }

    // send_one 为成功、Full 与致命传输错误各记录一次原始队首结果。
    #[cfg(feature = "profiling")]
    #[test]
    fn scoped_subscriber_records_each_send_result_once_with_call_time_head() {
        use tracing_subscriber::layer::SubscriberExt;

        let _no_subscriber = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
        let records = Arc::new(Mutex::new(Vec::new()));
        let subscriber =
            tracing_subscriber::registry().with(ProfilingCapture(Arc::clone(&records)));
        tracing::subscriber::with_default(subscriber, || {
            let mut delivery = mixed_delivery();
            let mut transport = Transport::default();
            assert!(matches!(
                delivery.send_one(&mut transport),
                Ok(SendOutcome::Accepted {
                    repair: None,
                    finished: false,
                })
            ));
            let head = delivery.head();
            let bytes = delivery.owned_bytes();
            transport
                .chunk_attempts
                .extend([Attempt::Full, Attempt::TooLarge]);
            assert!(matches!(
                delivery.send_one(&mut transport),
                Ok(SendOutcome::Full)
            ));
            assert_eq!(delivery.head(), head);
            assert_eq!(delivery.owned_bytes(), bytes);
            assert_accounting(&delivery);
            assert!(matches!(
                delivery.send_one(&mut transport),
                Err(DisconnectReason::MessageTooLarge)
            ));
            assert_eq!(delivery.initial.len(), 2);
            assert_accounting(&delivery);

            transport.control_attempts.push_back(Attempt::Disconnected);
            assert!(matches!(
                delivery.send_one(&mut transport),
                Err(DisconnectReason::PeerClosed)
            ));
            assert_eq!(delivery.initial.len(), 1);
            assert_accounting(&delivery);
        });
        let records = records.lock().unwrap();
        let events = records
            .iter()
            .filter(|record| record.contains("host.sync.send.result"))
            .collect::<Vec<_>>();
        assert_eq!(events.len(), 4);
        assert!(events[0].contains("outcome=\"sent\""));
        assert!(events[0].contains("batch="));
        assert!(events[0].contains("position=Some(Initial(0))"));
        assert!(events[1].contains("outcome=\"capacity_blocked\""));
        assert!(events[1].contains("position=Some(Initial(1))"));
        assert!(events[2].contains("outcome=\"failed\""));
        assert!(events[2].contains("error=MessageTooLarge"));
        assert!(events[2].contains("position=Some(Initial(1))"));
        assert!(events[3].contains("outcome=\"failed\""));
        assert!(events[3].contains("error=PeerClosed"));
        assert!(events[3].contains("position=Some(Initial(1))"));
    }
}
