use std::{collections::VecDeque, num::NonZeroU64, sync::Arc};

use content::{ContentChunk, compile};
use net::{
    BatchChange, BatchId, BatchManifest, ChunkResult, ClientControl, PayloadSharing, ReceiveError,
    SendRejected, ServerControl, ServerTransport, SessionId, SubscriptionId,
};
use space::{ChunkKey, SpaceId};
use voxel::{ChunkData, ChunkIndex, NaturalId, NaturalSample, VoxelSample};
use world_state::{
    ChunkSnapshot, ChunkTarget, ChunkUpdate, CommitPoint, GenerationId, RunEpoch, UpdateResolution,
    WorldId, WorldRun,
};

use super::super::delivery::{Delivery, DeliveryItem, InitialMessage, SendOutcome};
use crate::{DisconnectReason, allocation::ExactVec};

#[derive(Clone, Copy, Default)]
pub(super) enum Attempt {
    #[default]
    Accept,
    Full,
    TooLarge,
    Disconnected,
}

#[derive(Default)]
pub(super) struct Transport {
    pub(super) controls: Vec<ServerControl>,
    chunks: Vec<ChunkResult>,
    pub(super) order: Vec<(char, Option<ChunkKey>)>,
    pub(super) control_attempts: VecDeque<Attempt>,
    pub(super) chunk_attempts: VecDeque<Attempt>,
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
    fn try_send_chunk(&mut self, message: ChunkResult) -> Result<(), SendRejected<ChunkResult>> {
        let message = attempt(self.chunk_attempts.pop_front().unwrap_or_default(), message)?;
        self.order.push(('P', Some(message.update.key())));
        self.chunks.push(message);
        Ok(())
    }
    fn try_receive(&mut self, _limits: net::ReceiveLimits) -> Result<ClientControl, ReceiveError> {
        Err(ReceiveError::Empty)
    }
}

pub(super) fn batch() -> BatchId {
    BatchId::new(
        SubscriptionId::new(SessionId::new(uuid::Uuid::from_u128(2)), NonZeroU64::MIN),
        NonZeroU64::MIN,
    )
}

pub(super) fn result(x: i64, mixed: bool) -> ChunkResult {
    result_at(ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap(), mixed)
}

pub(super) fn result_at(key: ChunkKey, mixed: bool) -> ChunkResult {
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

pub(super) fn mixed_delivery() -> Delivery {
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

pub(super) fn assert_accounting(delivery: &Delivery) {
    let initial = delivery
        .initial_items()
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
            assert_eq!(item.item_heap_bytes(), actual);
            actual
        })
        .sum::<usize>();
    let repair = delivery.repair_result().map_or(0, |repair| {
        let actual = size_of::<ChunkResult>() + update_heap(&repair.update);
        assert_eq!(delivery.repair_heap_bytes(), Some(actual));
        actual
    });
    assert_eq!(delivery.total_heap_bytes(), initial + repair);
    assert_eq!(
        delivery.owned_bytes(),
        size_of::<Delivery>()
            + delivery.initial_capacity() * size_of::<DeliveryItem>()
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
    assert_eq!(delivery.initial_capacity(), 0);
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
    let InitialMessage::Cached(target) = &delivery.initial_items().next().unwrap().message else {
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
        let InitialMessage::Cached(target) = &delivery.initial_items().next().unwrap().message
        else {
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
        assert_eq!(delivery.repair_result().unwrap().update, original);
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
    assert!(delivery.repair_result().is_none());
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
        assert_eq!(delivery.initial_items().count(), 2);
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
    assert_eq!(empty.initial_capacity(), 0);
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
    assert_eq!(delivery.initial_capacity(), 1);
    assert_eq!(
        delivery.send_one(&mut Transport::default()).unwrap(),
        SendOutcome::Accepted {
            repair: None,
            finished: true
        }
    );
    assert_eq!(delivery.initial_capacity(), 0);
    assert_accounting(&delivery);
}
