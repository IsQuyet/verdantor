use std::{
    num::{NonZeroU64, NonZeroUsize},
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
    ContentGpuLimits, NaturalChunk, NaturalScene, SceneAssets, SceneBudget, SceneError,
    SceneLimits, SceneProgress, ShadingMode, TerrainMaterial, TerrainResources,
};
use replica::{ConfirmedView, Replica, ReplicaLimits};
use space::{ChunkKey, Frame, SpaceId};
use terrain_display::{
    DisplayBudget, DisplayGroupId, DisplayLimits, DisplayMesh, DisplayRecord, NaturalDisplay,
    NaturalView,
};
use uuid::Uuid;
use voxel::{BlockId, ChunkData, LiquidId, Lookup, VoxelSample};
use world_state::{
    ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, GenerationId, RunEpoch, WorldId, WorldRun,
};

use crate::{
    display_wait::await_display,
    support::{approval, column_changes},
};

pub(super) const WAIT: Duration = Duration::from_secs(10);
pub(super) const MODES: [NaturalView; 3] = [
    NaturalView::Surface(NaturalMethod::SurfaceNets),
    NaturalView::Surface(NaturalMethod::MarchingCubes),
    NaturalView::RawCubes,
];
const MESH_BYTES: usize = 256_000_000;

fn count(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).unwrap()
}

fn run() -> WorldRun {
    WorldRun {
        world: WorldId::new(Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    }
}

pub(super) fn key(coords: [i64; 3]) -> ChunkKey {
    ChunkKey::new(SpaceId(1), coords).unwrap()
}

fn display_limits() -> DisplayLimits {
    DisplayLimits {
        max_targets: count(2),
        max_in_flight: count(2),
        max_input_bytes: count(128_000_000),
        max_meshes: count(2),
        max_mesh_bytes: count(MESH_BYTES),
        max_build_bytes: count(MESH_BYTES),
    }
}

fn gpu_limits() -> ContentGpuLimits {
    ContentGpuLimits::new(count(MESH_BYTES), count(4), &WgpuLimits::default()).unwrap()
}

fn content() -> Arc<CompiledContent> {
    let face_defs = [
        ("nx", [210, 32, 180, 255]),
        ("px", [240, 20, 20, 255]),
        ("ny", [240, 180, 24, 255]),
        ("py", [32, 64, 240, 255]),
        ("nz", [24, 210, 72, 255]),
        ("pz", [24, 190, 210, 255]),
    ];
    let mut definitions = vec![
        serde_json::json!({
            "operation": "define",
            "id": "test:rock",
            "definition": {"kind": "natural"}
        }),
        serde_json::json!({
            "operation": "define",
            "id": "test:water",
            "definition": {"kind": "liquid", "max_level": 2}
        }),
    ];
    for (face, color) in face_defs {
        definitions.push(serde_json::json!({
            "operation": "define",
            "id": format!("test:texture_{face}"),
            "definition": {
                "kind": "texture",
                "source": {"kind": "solid", "size": [1, 1], "color": color}
            }
        }));
        definitions.push(serde_json::json!({
            "operation": "define",
            "id": format!("test:surface_{face}"),
            "definition": {"kind": "surface", "albedo": format!("test:texture_{face}")}
        }));
    }
    definitions.push(serde_json::json!({
        "operation": "define",
        "id": "test:cube",
        "definition": {
            "kind": "cube",
            "faces": [
                "test:surface_nx", "test:surface_px", "test:surface_ny",
                "test:surface_py", "test:surface_nz", "test:surface_pz"
            ],
            "period": {"cells": 7, "repeats": 1}
        }
    }));
    let definition_text = serde_json::to_string(&definitions).unwrap();
    let source = PackSource::parse(
        r#"{"format_version":4,"id":"test","dependencies":[]}"#,
        &definition_text,
    )
    .unwrap();
    Arc::new(compile(&[source]).unwrap())
}

fn snapshot_manifest(
    batch: BatchId,
    center: ChunkKey,
    at: CommitPoint,
    keys: Vec<ChunkKey>,
) -> BatchManifest {
    BatchManifest::new(
        batch,
        BatchChange::Snapshot { at },
        approval(batch.subscription(), center),
        keys,
    )
    .unwrap()
}

pub(super) fn confirmed_view(
    root: ChunkKey,
    content: &Arc<CompiledContent>,
    sequence: u64,
    columns: [ColumnVersion; 3],
    cube_cells: &[[u8; 3]],
    liquid: LiquidId,
) -> Arc<ConfirmedView> {
    let keys = (-1..=1)
        .flat_map(|z| (-1..=1).flat_map(move |y| (-1..=1).map(move |x| [x, y, z])))
        .map(|offset| root.checked_offset(offset).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(keys.len(), 27);
    let subscription = SubscriptionId::new(SessionId::new(Uuid::from_u128(2)), NonZeroU64::MIN);
    let batch = BatchId::new(
        subscription,
        NonZeroU64::new(sequence).expect("快照序号非零"),
    );
    let mut replica = Replica::new(
        run(),
        Arc::clone(content),
        subscription,
        ReplicaLimits {
            pending_batches: count(2),
            chunks_per_batch: count(27),
            staged_chunks: count(27),
            staged_bytes: count(128_000_000),
            rebuild_bytes: count(128_000_000),
            confirmed_chunks: count(27),
            confirmed_bytes: count(128_000_000),
            max_wait: WAIT,
        },
    );
    let now = Instant::now();
    let commit = CommitPoint::new(run(), CommitSeq::new(sequence));
    replica
        .receive_control(
            ServerControl::Manifest(snapshot_manifest(batch, root, commit, keys.clone())),
            now,
        )
        .unwrap();
    let block = content.block_id("test:cube").unwrap();
    for chunk_key in keys.iter().copied() {
        let data = if chunk_key == root {
            ChunkData::from_fn(|index| {
                let coords = index.coords();
                VoxelSample {
                    block: if cube_cells.contains(&coords) {
                        block
                    } else {
                        BlockId(0)
                    },
                    liquid: if coords == [2, 20, 2] {
                        liquid
                    } else {
                        LiquidId(0)
                    },
                    ..VoxelSample::AIR
                }
            })
        } else {
            ChunkData::uniform(VoxelSample::AIR)
        };
        let snapshot = ChunkSnapshot::new(
            chunk_key,
            GenerationId::from_hash(blake3::hash(b"cube-scene-generation")),
            ContentChunk::new(Arc::clone(content), data).unwrap(),
            if chunk_key == root {
                columns
            } else {
                [ColumnVersion::BASELINE; 3]
            },
            if chunk_key == root {
                commit
            } else {
                CommitPoint::baseline(run())
            },
            column_changes(if chunk_key == root {
                columns
            } else {
                [ColumnVersion::BASELINE; 3]
            }),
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
    let candidate = replica.prepare(now).unwrap().expect("27 块确认快照完整");
    replica.adopt(candidate, now).unwrap();
    let confirmed = Arc::clone(replica.confirmed());
    assert!(
        keys.iter()
            .all(|&chunk_key| matches!(confirmed.snapshot(chunk_key), Lookup::Known(_)))
    );
    confirmed
}

pub(super) struct Fixture {
    pub(super) content: Arc<CompiledContent>,
    pool: Arc<ThreadPool>,
}

impl Fixture {
    pub(super) fn new() -> Self {
        Self {
            content: content(),
            pool: Arc::new(ThreadPoolBuilder::new().num_threads(1).build().unwrap()),
        }
    }

    pub(super) fn display(&self, root: ChunkKey, view: &Arc<ConfirmedView>) -> NaturalDisplay {
        let mut display = NaturalDisplay::new(run(), Arc::clone(&self.pool), display_limits());
        display
            .set_targets(DisplayGroupId(0), root, &[root], Arc::clone(view))
            .unwrap();
        await_record(&mut display, root, view);
        display
    }
}

#[track_caller]
pub(super) fn await_record(
    display: &mut NaturalDisplay,
    root: ChunkKey,
    view: &Arc<ConfirmedView>,
) {
    let budget = DisplayBudget {
        results: 8,
        requests: 8,
    };
    await_display(display, &[root], WAIT, budget, |display| {
        matches!(display.displayed(root), Lookup::Known(record)
                if record.sources().matches(|source| view.snapshot(source)))
    });
}

pub(super) fn record(display: &NaturalDisplay, root: ChunkKey) -> &DisplayRecord {
    let Lookup::Known(record) = display.displayed(root) else {
        panic!("目标必须有后台显示结果");
    };
    record
}

pub(super) fn assert_natural_empty(mesh: &DisplayMesh) {
    let indices = match mesh {
        DisplayMesh::Surface(mesh) => mesh.geometry().indices(),
        DisplayMesh::RawCubes(mesh) => mesh.geometry().indices(),
    };
    assert!(indices.is_empty(), "测试输入的自然列应为空");
}

pub(super) fn scene_budget() -> SceneBudget {
    SceneBudget {
        updates: 8,
        upload_bytes: usize::MAX,
        removals: 0,
    }
}

pub(super) struct SceneFixture {
    pub(super) scene: NaturalScene,
    pub(super) assets: Assets<Mesh>,
    materials: Assets<TerrainMaterial>,
    buffers: Assets<ShaderBuffer>,
    images: Assets<Image>,
    resources: TerrainResources,
    pub(super) world: World,
}

impl SceneFixture {
    pub(super) fn new(display: &NaturalDisplay) -> Self {
        Self {
            scene: NaturalScene::new(
                display,
                ShadingMode::Geometry,
                SceneLimits {
                    max_meshes: count(4),
                    max_asset_bytes: count(MESH_BYTES),
                    max_prepared_bytes: count(MESH_BYTES),
                },
            ),
            assets: Assets::default(),
            materials: Assets::default(),
            buffers: Assets::default(),
            images: Assets::default(),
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

    fn advance_frame(
        &mut self,
        display: &NaturalDisplay,
        frame: Frame,
        budget: SceneBudget,
    ) -> Result<SceneProgress, SceneError> {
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
        result.map(|advance| advance.progress())
    }

    pub(super) fn entity(&mut self, key: ChunkKey) -> Entity {
        let mut query = self.world.query::<(Entity, &NaturalChunk)>();
        query
            .iter(&self.world)
            .find_map(|(entity, chunk)| (chunk.0 == key).then_some(entity))
            .expect("Cube 场景需要实际显示实体")
    }

    pub(super) fn mesh_handle(&self, entity: Entity) -> Handle<Mesh> {
        self.world.get::<Mesh3d>(entity).unwrap().0.clone()
    }
}
