//! 各主题共享的世界运行、区域键和生成输入夹具。

use space::{ChunkKey, SpaceId};
use uuid::Uuid;
use world_state::{GenerationId, RunEpoch, WorldId, WorldRun};

pub(super) fn run(world: u128) -> WorldRun {
    WorldRun {
        world: WorldId::new(Uuid::from_u128(world)),
        epoch: RunEpoch::FIRST,
    }
}

pub(super) fn key(x: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap()
}

pub(super) fn input(tag: &[u8]) -> GenerationId {
    GenerationId::from_hash(blake3::hash(tag))
}
