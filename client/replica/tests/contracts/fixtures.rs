//! 装配与连接测试共用的身份、空内容和非零计数构造。

use std::{
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
};

use content::{CompiledContent, compile};
use net::{BatchId, SubscriptionId};
use space::{ChunkKey, SpaceId};
use world_state::{CommitPoint, CommitSeq, RunEpoch, WorldId, WorldRun};

pub(super) fn run() -> WorldRun {
    WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    }
}

pub(super) fn content() -> Arc<CompiledContent> {
    Arc::new(compile(&[]).unwrap())
}

pub(super) fn key(x: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap()
}

pub(super) fn at(seq: u64) -> CommitPoint {
    CommitPoint::new(run(), CommitSeq::new(seq))
}

pub(super) fn count(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).unwrap()
}

pub(super) fn receive_limits() -> net::ReceiveLimits {
    net::ReceiveLimits {
        owned_bytes: count(128 * 1024 * 1024),
        construction_extra_bytes: 0,
    }
}

pub(super) fn batch(sub: SubscriptionId, serial: u64) -> BatchId {
    BatchId::new(sub, NonZeroU64::new(serial).unwrap())
}
