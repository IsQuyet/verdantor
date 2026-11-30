//! 玩家编辑的视线冻结、后台权威选取与发布前复核。

use std::{collections::HashMap, sync::Arc};

use mesh::{ChunkNeighborhood, InteractionGeometry, InteractionScratch, MeshError};
use net::{EditAim, EditRejectReason, PickIntent, SessionId};
use query::{PickRay, PickResult, TerrainChunk};
use replication::PickDispatch;
use space::{ChunkKey, WorldPos};
use voxel::{ChunkIndex, Lookup, VoxelSample};
use world::Residency;
use world_state::ChunkSnapshot;
use worldgen::Generator;

use crate::motion_runtime::MotionRuntime;

const ROOT_BUILD_BYTES: usize = 4 << 20;

pub(crate) struct FrozenPick {
    ray: PickRay,
    intent: PickIntent,
    snapshots: HashMap<ChunkKey, ChunkSnapshot>,
    cached: HashMap<ChunkKey, Arc<InteractionGeometry>>,
}

impl FrozenPick {
    pub(crate) fn capture<G: Generator + 'static>(
        world: &Residency<G>,
        motion: &MotionRuntime,
        session: SessionId,
        pick: &PickDispatch<'_>,
    ) -> Result<Self, EditRejectReason> {
        #[cfg(feature = "profiling")]
        let _capture =
            tracing::info_span!(target: "verdantor::profiling", "host.edit.pick.capture", ?session)
                .entered();
        let ray = aim(motion, session, pick.intent().aim)?;
        let mut snapshots = HashMap::new();
        let mut cached = HashMap::new();
        for root in ray.required_chunks() {
            // 与几何构建共用合法源区块的定义。这里只固定不可变载荷，提取和索引在后台进行。
            ChunkNeighborhood::gather(root, |key| {
                if !pick.allows(key) {
                    return Lookup::NotResident;
                }
                if let Some(snapshot) = snapshots.get(&key) {
                    return Lookup::Known(ChunkSnapshot::clone(snapshot));
                }
                let Lookup::Known(snapshot) = world.snapshot(key) else {
                    return Lookup::NotResident;
                };
                snapshots.insert(key, snapshot.clone());
                Lookup::Known(snapshot)
            })
            .map_err(mesh_rejection)?;
            if let Some(source) = world.interaction(root) {
                cached.insert(root, Arc::clone(source));
            }
        }
        Ok(Self {
            ray,
            intent: pick.intent().clone(),
            snapshots,
            cached,
        })
    }

    pub(crate) fn payload_bytes(&self) -> usize {
        self.snapshots
            .values()
            .map(ChunkSnapshot::payload_bytes)
            .chain(self.cached.values().map(|source| source.retained_bytes()))
            .fold(0, usize::saturating_add)
    }

    pub(crate) fn verify(self) -> Result<PickProof, EditRejectReason> {
        #[cfg(feature = "profiling")]
        let _verify = tracing::info_span!(target: "verdantor::profiling", "host.edit.pick.verify", sources = self.snapshots.len(), cached_geometry = self.cached.len()).entered();
        let mut indexes = HashMap::new();
        let mut scratch = InteractionScratch::default();
        for key in self.ray.required_chunks() {
            let source = if let Some(cached) = self.cached.get(&key) {
                Arc::clone(cached)
            } else {
                Arc::new(
                    InteractionGeometry::build(
                        key,
                        |source| {
                            self.snapshots
                                .get(&source)
                                .cloned()
                                .map_or(Lookup::NotResident, Lookup::Known)
                        },
                        &mut scratch,
                        ROOT_BUILD_BYTES,
                    )
                    .map_err(mesh_rejection)?,
                )
            };
            let terrain =
                TerrainChunk::build(source).map_err(|_| EditRejectReason::InvalidContent)?;
            if !terrain.matches_confirmed(|source| {
                self.snapshots
                    .get(&source)
                    .map_or(Lookup::NotResident, Lookup::Known)
            }) {
                return Err(EditRejectReason::PreconditionFailed);
            }
            indexes.insert(key, terrain);
        }
        let mut reads = Vec::new();
        let result = self
            .ray
            .execute(
                |key| indexes.get(&key),
                |pos| {
                    let Some(snapshot) = self.snapshots.get(&ChunkKey::containing(pos)) else {
                        return Lookup::NotResident;
                    };
                    let sample = snapshot.data().data().get(ChunkIndex::containing(pos));
                    reads.push((pos, sample));
                    Lookup::Known(sample)
                },
            )
            .map_err(|_| EditRejectReason::InvalidContent)?;
        match result {
            PickResult::Picked(actual)
                if self.intent.action.matches(&self.intent.expected, &actual) =>
            {
                Ok(PickProof { indexes, reads })
            }
            PickResult::MissingGeometry(key) => Err(EditRejectReason::NotResident(key)),
            PickResult::MissingSample(missing) => Err(EditRejectReason::NotResident(
                ChunkKey::containing(missing.source),
            )),
            PickResult::Picked(_) | PickResult::NoTarget => {
                Err(EditRejectReason::PreconditionFailed)
            }
        }
    }
}

pub(crate) struct PickProof {
    indexes: HashMap<ChunkKey, TerrainChunk>,
    reads: Vec<(WorldPos, VoxelSample)>,
}

impl PickProof {
    pub(crate) fn is_current<G: Generator + 'static>(
        &self,
        world: &Residency<G>,
        allows: impl Fn(ChunkKey) -> bool,
    ) -> bool {
        #[cfg(feature = "profiling")]
        let _recheck = tracing::info_span!(target: "verdantor::profiling", "host.edit.pick.recheck", indexes = self.indexes.len()).entered();
        self.indexes.values().all(|terrain| {
            terrain.matches_confirmed(|key| {
                if allows(key) {
                    world.snapshot_ref(key)
                } else {
                    Lookup::NotResident
                }
            })
        }) && self.reads.iter().all(|&(pos, sample)| {
            allows(ChunkKey::containing(pos))
                && matches!(world.sample(pos), Lookup::Known(current) if current.sample() == sample)
        })
    }
}

fn aim(
    motion: &MotionRuntime,
    session: SessionId,
    aim: EditAim,
) -> Result<PickRay, EditRejectReason> {
    let ray = match aim {
        EditAim::Character { direction } => {
            let pose = motion
                .adopted_pose(session)
                .ok_or(EditRejectReason::PreconditionFailed)?;
            PickRay::new(
                pose.frame(),
                interaction::character_eye(pose.center()),
                direction,
            )
        }
        EditAim::LocalCamera {
            frame,
            eye,
            direction,
        } if !motion.enabled() => PickRay::new(frame, eye, direction),
        EditAim::LocalCamera { .. } => return Err(EditRejectReason::InvalidContent),
    };
    ray.map_err(|_| EditRejectReason::InvalidContent)
}

fn mesh_rejection(error: MeshError) -> EditRejectReason {
    match error {
        MeshError::MissingChunk { key } => EditRejectReason::NotResident(key),
        MeshError::MissingSample(missing) => {
            EditRejectReason::NotResident(ChunkKey::containing(missing.source))
        }
        MeshError::OutputBytes { .. } => EditRejectReason::Capacity,
        _ => EditRejectReason::InvalidContent,
    }
}
