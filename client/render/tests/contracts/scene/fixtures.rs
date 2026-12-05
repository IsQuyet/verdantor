use std::{
    num::{NonZeroU16, NonZeroU64, NonZeroUsize},
    sync::Arc,
    time::{Duration, Instant},
};

use bevy_asset::{Assets, Handle};
use bevy_ecs::{
    prelude::{Commands, Entity, World},
    world::CommandQueue,
};
use bevy_image::Image;
use bevy_mesh::{Mesh, Mesh3d};
use bevy_render::{render_resource::WgpuLimits, storage::ShaderBuffer};
use content::{CompiledContent, ContentChunk, PackSource, compile};
use mesh::NaturalMethod;
use net::{
    BatchChange, BatchId, BatchManifest, ChunkResult, ServerControl, SessionId, SubscriptionId,
};
use rayon::{ThreadPool, ThreadPoolBuilder};
use render::{
    ContentGpuAssets, ContentGpuLimits, NaturalChunk, NaturalScene, PreparedTerrainMesh,
    SceneAdvance, SceneAssets, SceneBudget, SceneError, SceneLimits, SceneProgress, ShadingMode,
    TerrainMaterial, TerrainResources, prepare_terrain_mesh,
};
use replica::{ConfirmedView, Replica, ReplicaLimits};
use space::{ChunkKey, Frame, SpaceId};
use terrain_display::{
    DisplayBudget, DisplayGroupId, DisplayLimits, DisplayRecord, NaturalDisplay, NaturalView,
};
use voxel::{ChunkData, Lookup, NaturalSample, VoxelSample};
use world_state::{
    ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, GenerationId, RunEpoch, WorldId, WorldRun,
};

use crate::{
    display_wait::await_display,
    support::{approval, column_changes},
};

pub(super) const MODES: [NaturalView; 3] = [
    NaturalView::Surface(NaturalMethod::SurfaceNets),
    NaturalView::Surface(NaturalMethod::MarchingCubes),
    NaturalView::RawCubes,
];

pub(super) fn count(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).unwrap()
}

pub(super) fn run() -> WorldRun {
    WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    }
}

pub(super) fn key(x: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap()
}

pub(super) fn display_limits() -> DisplayLimits {
    DisplayLimits {
        max_targets: count(4),
        max_in_flight: count(2),
        max_input_bytes: count(8_000_000),
        max_meshes: count(4),
        max_mesh_bytes: count(16_000_000),
        max_build_bytes: count(16_000_000),
    }
}

pub(super) fn budget() -> SceneBudget {
    SceneBudget {
        updates: 8,
        upload_bytes: usize::MAX,
        removals: 0,
    }
}

pub(super) struct Fixture {
    pub(super) content: Arc<CompiledContent>,
    pub(super) pool: Arc<ThreadPool>,
}

impl Fixture {
    pub(super) fn new() -> Self {
        let pack = PackSource::parse(
            r#"{"format_version":4,"id":"test","dependencies":[]}"#,
            r#"[{"operation":"define","id":"test:rock","definition":{"kind":"natural"}}]"#,
        )
        .unwrap();
        Self {
            content: Arc::new(compile(&[pack]).unwrap()),
            pool: Arc::new(ThreadPoolBuilder::new().num_threads(1).build().unwrap()),
        }
    }

    pub(super) fn view(&self, height: u8, seq: u64, generation: u8) -> Arc<ConfirmedView> {
        let subscription =
            SubscriptionId::new(SessionId::new(uuid::Uuid::from_u128(2)), NonZeroU64::MIN);
        let batch = BatchId::new(subscription, NonZeroU64::MIN);
        let mut keys = Vec::new();
        for z in -1..=2 {
            for y in -1..=2 {
                for x in -1..=2 {
                    keys.push(ChunkKey::new(SpaceId(1), [x, y, z]).unwrap());
                }
            }
        }
        let mut replica = Replica::new(
            run(),
            Arc::clone(&self.content),
            subscription,
            ReplicaLimits {
                pending_batches: count(2),
                chunks_per_batch: count(64),
                staged_chunks: count(64),
                staged_bytes: count(32_000_000),
                rebuild_bytes: count(32_000_000),
                confirmed_chunks: count(64),
                confirmed_bytes: count(32_000_000),
                max_wait: Duration::from_secs(20),
            },
        );
        let now = Instant::now();
        let at = CommitPoint::new(run(), CommitSeq::new(seq));
        replica
            .receive_control(
                ServerControl::Manifest(
                    BatchManifest::new(
                        batch,
                        BatchChange::Snapshot { at },
                        approval(subscription, key(0)),
                        keys.clone(),
                    )
                    .unwrap(),
                ),
                now,
            )
            .unwrap();
        let plane = ChunkData::from_fn(|index| {
            let raw = 128 + 32 * (2 * i32::from(index.coords()[1]) + 1 - 2 * i32::from(height));
            VoxelSample {
                natural: NaturalSample::from_density(
                    u8::try_from(raw.clamp(0, 255)).unwrap(),
                    NonZeroU16::MIN,
                ),
                ..VoxelSample::AIR
            }
        });
        for chunk_key in keys {
            let data = match chunk_key.coords()[1] {
                0 => plane.clone(),
                y if y < 0 => ChunkData::uniform(VoxelSample {
                    natural: NaturalSample::from_density(0, NonZeroU16::MIN),
                    ..VoxelSample::AIR
                }),
                _ => ChunkData::uniform(VoxelSample::AIR),
            };
            let snapshot = ChunkSnapshot::new(
                chunk_key,
                GenerationId::from_hash(blake3::hash(&[generation])),
                ContentChunk::new(Arc::clone(&self.content), data).unwrap(),
                [
                    ColumnVersion::from_commit(CommitSeq::new(seq)),
                    ColumnVersion::BASELINE,
                    ColumnVersion::BASELINE,
                ],
                at,
                column_changes([
                    ColumnVersion::from_commit(CommitSeq::new(seq)),
                    ColumnVersion::BASELINE,
                    ColumnVersion::BASELINE,
                ]),
            )
            .unwrap();
            replica
                .receive_chunk(
                    ChunkResult {
                        batch,
                        update: world_state::ChunkUpdate::full(snapshot),
                    },
                    now,
                )
                .unwrap();
        }
        let candidate = replica.prepare(now).unwrap().unwrap();
        replica.adopt(candidate, now).unwrap();
        Arc::clone(replica.confirmed())
    }

    pub(super) fn display(&self, view: &Arc<ConfirmedView>, roots: &[ChunkKey]) -> NaturalDisplay {
        self.display_mode(view, roots, NaturalView::default())
    }

    pub(super) fn display_mode(
        &self,
        view: &Arc<ConfirmedView>,
        roots: &[ChunkKey],
        mode: NaturalView,
    ) -> NaturalDisplay {
        let mut display = NaturalDisplay::new(run(), Arc::clone(&self.pool), display_limits());
        display.set_mode(mode).unwrap();
        display
            .set_targets(DisplayGroupId(0), roots[0], roots, Arc::clone(view))
            .unwrap();
        await_meshes(&mut display, roots);
        display
    }
}

#[track_caller]
pub(super) fn await_meshes(display: &mut NaturalDisplay, roots: &[ChunkKey]) {
    let budget = DisplayBudget {
        results: 8,
        requests: 8,
    };
    await_display(display, roots, Duration::from_secs(10), budget, |display| {
        display.stats().in_flight == 0
            && roots
                .iter()
                .all(|&key| matches!(display.displayed(key), Lookup::Known(_)))
    });
}

pub(super) fn record(display: &NaturalDisplay, key: ChunkKey) -> &DisplayRecord {
    let Lookup::Known(record) = display.displayed(key) else {
        panic!("指定区域必须已有后台自然网格");
    };
    record
}

fn gpu_limits() -> ContentGpuLimits {
    ContentGpuLimits::new(count(64_000_000), count(4), &WgpuLimits::default()).unwrap()
}

pub(super) fn prepared_geometry(record: &DisplayRecord) -> PreparedTerrainMesh {
    let mut images = Assets::<Image>::default();
    let mut buffers = Assets::<ShaderBuffer>::default();
    let shared = ContentGpuAssets::plan(
        Arc::clone(record.sources().content()),
        ShadingMode::Geometry,
        &gpu_limits(),
    )
    .unwrap()
    .install(&mut images, &mut buffers);
    prepare_terrain_mesh(record, Arc::new(shared), usize::MAX).unwrap()
}

pub(super) fn upload_bytes(display: &NaturalDisplay, key: ChunkKey) -> usize {
    prepared_geometry(record(display, key)).asset_bytes()
}

pub(super) struct SceneFixture {
    pub(super) scene: NaturalScene,
    pub(super) assets: Assets<Mesh>,
    pub(super) materials: Assets<TerrainMaterial>,
    pub(super) buffers: Assets<ShaderBuffer>,
    pub(super) images: Assets<Image>,
    pub(super) resources: TerrainResources,
    pub(super) world: World,
}

impl SceneFixture {
    pub(super) fn new(display: &NaturalDisplay, max_meshes: usize) -> Self {
        Self {
            scene: NaturalScene::new(
                display,
                ShadingMode::Geometry,
                SceneLimits {
                    max_meshes: count(max_meshes),
                    max_asset_bytes: count(256_000_000),
                    max_prepared_bytes: count(256_000_000),
                },
            ),
            assets: Assets::<Mesh>::default(),
            materials: Assets::<TerrainMaterial>::default(),
            buffers: Assets::<ShaderBuffer>::default(),
            images: Assets::<Image>::default(),
            resources: TerrainResources::new(gpu_limits()),
            world: World::new(),
        }
    }

    pub(super) fn advance(
        &mut self,
        display: &NaturalDisplay,
        frame: Frame,
        budget: SceneBudget,
    ) -> Result<SceneProgress, SceneError> {
        crate::support::advance_scene(
            self,
            budget,
            |fixture| fixture.scene.stats(),
            |fixture, frame_budget| fixture.advance_frame(display, frame, frame_budget),
        )
    }

    pub(super) fn advance_frame(
        &mut self,
        display: &NaturalDisplay,
        frame: Frame,
        budget: SceneBudget,
    ) -> Result<SceneProgress, SceneError> {
        self.advance_effects(display, frame, budget)
            .map(|advance| advance.progress())
    }

    pub(super) fn advance_effects(
        &mut self,
        display: &NaturalDisplay,
        frame: Frame,
        budget: SceneBudget,
    ) -> Result<SceneAdvance, SceneError> {
        let mut queue = CommandQueue::default();
        let result = self.scene.advance(
            display,
            frame,
            &mut SceneAssets {
                meshes: &mut self.assets,
                materials: &mut self.materials,
                buffers: &mut self.buffers,
                images: &mut self.images,
            },
            &mut self.resources,
            &mut Commands::new(&mut queue, &self.world),
            budget,
        );
        queue.apply(&mut self.world);
        result
    }

    pub(super) fn entity(&mut self, key: ChunkKey) -> Entity {
        let mut query = self.world.query::<(Entity, &NaturalChunk)>();
        query
            .iter(&self.world)
            .find_map(|(entity, chunk)| (chunk.0 == key).then_some(entity))
            .expect("目标必须已有自然场景实体")
    }

    pub(super) fn handle(&self, entity: Entity) -> Handle<Mesh> {
        self.world.get::<Mesh3d>(entity).unwrap().0.clone()
    }
}

pub(super) fn subset_view(
    fixture: &Fixture,
    source: &ConfirmedView,
    omitted: ChunkKey,
) -> Arc<ConfirmedView> {
    let subscription =
        SubscriptionId::new(SessionId::new(uuid::Uuid::from_u128(81)), NonZeroU64::MIN);
    let batch = BatchId::new(subscription, NonZeroU64::MIN);
    let snapshots: Vec<_> = source
        .chunks()
        .filter(|snapshot| snapshot.key() != omitted)
        .cloned()
        .collect();
    let mut replica = Replica::new(
        run(),
        Arc::clone(&fixture.content),
        subscription,
        ReplicaLimits {
            pending_batches: count(1),
            chunks_per_batch: count(64),
            staged_chunks: count(64),
            staged_bytes: count(32_000_000),
            rebuild_bytes: count(32_000_000),
            confirmed_chunks: count(64),
            confirmed_bytes: count(32_000_000),
            max_wait: Duration::from_secs(10),
        },
    );
    let now = Instant::now();
    let manifest = BatchManifest::new(
        batch,
        BatchChange::Snapshot {
            at: source.at().unwrap(),
        },
        approval(subscription, key(0)),
        snapshots.iter().map(ChunkSnapshot::key).collect(),
    )
    .unwrap();
    replica
        .receive_control(ServerControl::Manifest(manifest), now)
        .unwrap();
    for snapshot in snapshots {
        replica
            .receive_chunk(
                ChunkResult {
                    batch,
                    update: world_state::ChunkUpdate::full(snapshot),
                },
                now,
            )
            .unwrap();
    }
    let candidate = replica.prepare(now).unwrap().unwrap();
    replica.adopt(candidate, now).unwrap();
    Arc::clone(replica.confirmed())
}
