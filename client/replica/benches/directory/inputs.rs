//! 目录基准测试使用的共享输入构造、随机状态种子与规模场景定义。

use std::{
    collections::{HashMap, HashSet, hash_map::RandomState},
    sync::{Arc, OnceLock},
};

use content::{ContentChunk, compile};
use space::{CHUNK_EDGE, ChunkKey, SpaceId};
use voxel::{ChunkData, VoxelSample};
use world_state::{
    ChunkRevisionId, ChunkSnapshot, CommitPoint, GenerationId, RunEpoch, WorldId, WorldRun,
};

pub(super) const PRIMARY_RADIUS_VOXELS: i64 = 288;
const LARGE_RADIUS_VOXELS: i64 = 480;
pub(super) const SCALES: [i64; 2] = [PRIMARY_RADIUS_VOXELS, LARGE_RADIUS_VOXELS];
pub(super) const MOVES: [Move; 3] = [Move::PrimarySingle, Move::PrimaryFace, Move::LargeFace];

#[derive(Debug, Clone, Copy)]
pub(super) enum Move {
    PrimarySingle,
    PrimaryFace,
    LargeFace,
}

impl Move {
    pub(super) fn radius(self) -> i64 {
        match self {
            Self::PrimarySingle | Self::PrimaryFace => PRIMARY_RADIUS_VOXELS,
            Self::LargeFace => LARGE_RADIUS_VOXELS,
        }
    }
}

#[derive(Clone)]
pub(super) struct HeldEntry {
    pub(super) snapshot: ChunkSnapshot,
    pub(super) revision: ChunkRevisionId,
    pub(super) frozen_observed: CommitPoint,
}

pub(super) struct Inputs {
    pub(super) std_held: HashMap<ChunkKey, HeldEntry>,
    pub(super) std_maintained: HashSet<ChunkKey>,
    pub(super) persistent_held: imbl::HashMap<ChunkKey, HeldEntry>,
    pub(super) persistent_maintained: imbl::HashSet<ChunkKey>,
    pub(super) keys: Vec<ChunkKey>,
    pub(super) entering: Vec<(ChunkKey, HeldEntry)>,
    pub(super) exiting: Vec<ChunkKey>,
}

fn hasher() -> RandomState {
    static HASHER: OnceLock<RandomState> = OnceLock::new();
    HASHER.get_or_init(RandomState::new).clone()
}

fn key(x: i64, y: i64, z: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, y, z]).unwrap()
}

fn entry(key: ChunkKey, data: &ContentChunk) -> HeldEntry {
    let run = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    };
    let snapshot = ChunkSnapshot::baseline(
        run,
        key,
        GenerationId::from_hash(blake3::hash(b"replica-directory-benchmark")),
        data.clone(),
    );
    HeldEntry {
        revision: snapshot.revision_id(),
        snapshot,
        frozen_observed: CommitPoint::baseline(run),
    }
}

pub(super) fn inputs(radius_voxels: i64, single: bool) -> Inputs {
    let radius = (radius_voxels + CHUNK_EDGE - 1) / CHUNK_EDGE;
    let edge = radius * 2 + 1;
    let data = ContentChunk::new(
        Arc::new(compile(&[]).unwrap()),
        ChunkData::uniform(VoxelSample::AIR),
    )
    .unwrap();
    let mut keys = Vec::new();
    let mut entering = Vec::new();
    let mut exiting = Vec::new();
    for y in -radius..=radius {
        for z in -radius..=radius {
            if !single || (y == 0 && z == 0) {
                exiting.push(key(-radius, y, z));
                let entering_key = key(radius + 1, y, z);
                entering.push((entering_key, entry(entering_key, &data)));
            }
            for x in -radius..=radius {
                keys.push(key(x, y, z));
            }
        }
    }
    assert_eq!(i64::try_from(keys.len()).unwrap(), edge.pow(3));
    assert_eq!(
        i64::try_from(entering.len()).unwrap(),
        if single { 1 } else { edge.pow(2) }
    );
    assert_eq!(entering.len(), exiting.len());
    let mut std_held = HashMap::with_hasher(hasher());
    let mut std_maintained = HashSet::with_hasher(hasher());
    let mut persistent_held = imbl::HashMap::with_hasher(hasher());
    let mut persistent_maintained = imbl::HashSet::with_hasher(hasher());
    for &key in &keys {
        let entry = entry(key, &data);
        std_held.insert(key, entry.clone());
        persistent_held.insert(key, entry);
        std_maintained.insert(key);
        persistent_maintained.insert(key);
    }
    assert_eq!(std_held.len(), persistent_held.len());
    assert_eq!(std_maintained.len(), persistent_maintained.len());
    for &key in &keys {
        assert!(persistent_maintained.contains(&key));
        assert_eq!(std_held[&key].revision, persistent_held[&key].revision);
        assert_eq!(
            std_held[&key].snapshot.key(),
            persistent_held[&key].snapshot.key()
        );
    }
    Inputs {
        std_held,
        std_maintained,
        persistent_held,
        persistent_maintained,
        keys,
        entering,
        exiting,
    }
}
