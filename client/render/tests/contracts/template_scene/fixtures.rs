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
use bevy_pbr::MeshMaterial3d;
use bevy_render::{render_resource::WgpuLimits, storage::ShaderBuffer};
use content::{
    BlockState, CompiledContent, ContentChunk, PackSource, QuarterTurn, StableName, compile,
};
use mesh::NaturalMethod;
use net::{
    BatchChange, BatchId, BatchManifest, ChunkResult, ServerControl, SessionId, SubscriptionId,
};
use rayon::{ThreadPool, ThreadPoolBuilder};
use render::{
    ContentGpuLimits, NaturalChunk, NaturalScene, SceneAssets, SceneBudget, SceneLimits,
    SceneProgress, ShadingMode, TerrainMaterial, TerrainResources,
};
use replica::{ConfirmedView, Replica, ReplicaLimits};
use space::{CHUNK_EDGE, ChunkKey, Frame, SpaceId};
use terrain_display::{
    DisplayBudget, DisplayGroupId, DisplayLimits, DisplayRecord, NaturalDisplay, NaturalView,
};
use uuid::Uuid;
use voxel::{BlockId, ChunkData, LiquidId, Lookup, NaturalSample, VoxelSample};
use world_state::{
    ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, GenerationId, RunEpoch, WorldId, WorldRun,
};

use crate::{
    display_wait::await_display,
    support::{approval, column_changes},
};

pub(super) const WAIT: Duration = Duration::from_secs(10);
pub(super) const BYTES: usize = 128_000_000;
pub(super) const CELL: [u8; 3] = [8; 3];
pub(super) const METHODS: [NaturalMethod; 2] =
    [NaturalMethod::SurfaceNets, NaturalMethod::MarchingCubes];

pub(super) fn count(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).unwrap()
}

pub(super) fn run() -> WorldRun {
    WorldRun {
        world: WorldId::new(Uuid::from_u128(53)),
        epoch: RunEpoch::FIRST,
    }
}

pub(super) fn key(coords: [i64; 3]) -> ChunkKey {
    ChunkKey::new(SpaceId(1), coords).unwrap()
}

pub(super) fn state(rotation: QuarterTurn) -> BlockState {
    BlockState {
        kind: StableName::new("test:window").unwrap(),
        rotation,
    }
}

pub(super) struct Fixture {
    pub(super) content: Arc<CompiledContent>,
    pool: Arc<ThreadPool>,
    materials: Vec<NonZeroU16>,
}

/// 单个场景的既定事实：根区域变化与外观锚点，逐 Chunk 构造快照时原样应用。
struct SceneRules {
    root: ChunkKey,
    columns: [ColumnVersion; 3],
    plane: bool,
    block: BlockId,
    liquid: LiquidId,
    at: CommitPoint,
}

impl Fixture {
    pub(super) fn new() -> Self {
        Self::with_materials(&["test:rock"])
    }

    pub(super) fn with_materials(material_names: &[&str]) -> Self {
        let mut definitions = vec![
            serde_json::json!({
                "operation": "define", "id": "test:paint",
                "definition": {"kind": "texture", "source": {
                    "kind": "solid", "size": [1, 1], "color": [90, 160, 70, 255]
                }}
            }),
            serde_json::json!({
                "operation": "define", "id": "test:water",
                "definition": {"kind": "liquid", "max_level": 1}
            }),
            serde_json::json!({
                "operation": "define", "id": "test:window_shape",
                "definition": {"kind": "shape", "boxes": [
                    {"min": [0.0, 0.0, 0.0], "max": [0.25, 1.0, 0.25]},
                    {"min": [0.75, 0.0, 0.0], "max": [1.0, 1.0, 0.25]},
                    {"min": [0.0, 0.75, 0.0], "max": [1.0, 1.0, 0.25]}
                ]}
            }),
            serde_json::json!({
                "operation": "define", "id": "test:window",
                "definition": {
                    "kind": "template", "shape": "test:window_shape",
                    "faces": ["test:surface_nx", "test:surface_px", "test:surface_ny",
                              "test:surface_py", "test:surface_nz", "test:surface_pz"],
                    "period": {"cells": 7, "repeats": 3},
                    "rotations": ["r0", "r90"],
                    "coexistence": {"natural": true, "liquid": true}
                }
            }),
        ];
        for face in ["nx", "px", "ny", "py", "nz", "pz"] {
            definitions.push(serde_json::json!({
                "operation": "define", "id": format!("test:surface_{face}"),
                "definition": {"kind": "surface", "albedo": "test:paint"}
            }));
        }
        for name in material_names {
            definitions.push(serde_json::json!({
                "operation": "define", "id": name,
                "definition": {"kind": "natural", "appearance": {
                    "sides": "test:surface_py", "period": {"cells": 7, "repeats": 3},
                    "projection_sharpness": 4.0
                }}
            }));
        }
        let source = PackSource::parse(
            r#"{"format_version":4,"id":"test","dependencies":[]}"#,
            &serde_json::to_string(&definitions).unwrap(),
        )
        .unwrap();
        let content = Arc::new(compile(&[source]).unwrap());
        let materials = material_names
            .iter()
            .map(|name| NonZeroU16::new(content.natural_id(name).unwrap().0).unwrap())
            .collect();
        Self {
            content,
            pool: Arc::new(ThreadPoolBuilder::new().num_threads(1).build().unwrap()),
            materials,
        }
    }

    /// 构造单个 Chunk 的场景快照：平地密度只落在根 Chunk，旋转方块与液体也只锚定根。
    fn scene_snapshot(&self, chunk: ChunkKey, rules: &SceneRules) -> ChunkSnapshot {
        let offset = std::array::from_fn::<_, 3, _>(|axis| {
            (chunk.coords()[axis] - rules.root.coords()[axis]) * CHUNK_EDGE
        });
        let data = ChunkData::from_fn(|index| {
            let coords = index.coords();
            // 密度取样于格心，完整边带共享 y=8.625 的真实平面，不把格索引当角点。
            let y = offset[1] + i64::from(coords[1]);
            let x = offset[0] + i64::from(coords[0]);
            let material = match x.rem_euclid(8) {
                0 => 0,
                1 => 1,
                _ => 2,
            } % self.materials.len();
            let density = u8::try_from((128 + 32 * (2 * y + 1) - 552).clamp(0, 255)).unwrap();
            VoxelSample {
                natural: if rules.plane {
                    NaturalSample::from_density(density, self.materials[material])
                } else {
                    NaturalSample::AIR
                },
                block: if chunk == rules.root && coords == CELL {
                    rules.block
                } else {
                    BlockId(0)
                },
                liquid: if chunk == rules.root && coords == [2, 20, 2] {
                    rules.liquid
                } else {
                    LiquidId(0)
                },
            }
        });
        let is_root = chunk == rules.root;
        let versions = if is_root {
            rules.columns
        } else {
            [ColumnVersion::BASELINE; 3]
        };
        ChunkSnapshot::new(
            chunk,
            GenerationId::from_hash(blake3::hash(b"template-scene-generation")),
            ContentChunk::new(Arc::clone(&self.content), data).unwrap(),
            versions,
            if is_root {
                rules.at
            } else {
                CommitPoint::baseline(run())
            },
            column_changes(versions),
        )
        .unwrap()
    }

    pub(super) fn view(
        &self,
        root: ChunkKey,
        sequence: u64,
        columns: [ColumnVersion; 3],
        rotation: Option<QuarterTurn>,
        plane: bool,
        liquid: LiquidId,
    ) -> Arc<ConfirmedView> {
        let keys = (-1..=1)
            .flat_map(|z| (-1..=1).flat_map(move |y| (-1..=1).map(move |x| [x, y, z])))
            .map(|offset| root.checked_offset(offset).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(keys.len(), 27);
        let subscription =
            SubscriptionId::new(SessionId::new(Uuid::from_u128(54)), NonZeroU64::MIN);
        let batch = BatchId::new(subscription, NonZeroU64::new(sequence).unwrap());
        let mut replica = Replica::new(
            run(),
            Arc::clone(&self.content),
            subscription,
            ReplicaLimits {
                pending_batches: count(2),
                chunks_per_batch: count(27),
                staged_chunks: count(27),
                staged_bytes: count(BYTES),
                rebuild_bytes: count(BYTES),
                confirmed_chunks: count(27),
                confirmed_bytes: count(BYTES),
                max_wait: WAIT,
            },
        );
        let now = Instant::now();
        let at = CommitPoint::new(run(), CommitSeq::new(sequence));
        replica
            .receive_control(
                ServerControl::Manifest(
                    BatchManifest::new(
                        batch,
                        BatchChange::Snapshot { at },
                        approval(subscription, root),
                        keys.clone(),
                    )
                    .unwrap(),
                ),
                now,
            )
            .unwrap();
        let block = rotation.map_or(BlockId(0), |turn| {
            self.content.block_state_id(&state(turn)).unwrap()
        });
        let rules = SceneRules {
            root,
            columns,
            plane,
            block,
            liquid,
            at,
        };
        for &chunk in &keys {
            let snapshot = self.scene_snapshot(chunk, &rules);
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
        let candidate = replica
            .prepare(now)
            .unwrap()
            .expect("27 Chunk 确认事务必须完整");
        replica.adopt(candidate, now).unwrap();
        let view = Arc::clone(replica.confirmed());
        assert!(
            keys.iter()
                .all(|&chunk| matches!(view.snapshot(chunk), Lookup::Known(_)))
        );
        view
    }

    pub(super) fn display(
        &self,
        root: ChunkKey,
        view: &Arc<ConfirmedView>,
        method: NaturalMethod,
    ) -> NaturalDisplay {
        let mut display = NaturalDisplay::new(
            run(),
            Arc::clone(&self.pool),
            DisplayLimits {
                max_targets: count(1),
                max_in_flight: count(1),
                max_input_bytes: count(BYTES),
                max_meshes: count(1),
                max_mesh_bytes: count(BYTES),
                max_build_bytes: count(BYTES),
            },
        );
        display.set_mode(NaturalView::Surface(method)).unwrap();
        display
            .set_targets(DisplayGroupId(0), root, &[root], Arc::clone(view))
            .unwrap();
        await_record(&mut display, root, view);
        display
    }
}

pub(super) fn record(display: &NaturalDisplay, root: ChunkKey) -> &DisplayRecord {
    let Lookup::Known(record) = display.displayed(root) else {
        panic!("目标必须已有真实后台显示结果");
    };
    record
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
                if record.sources().matches(|chunk| view.snapshot(chunk)))
    });
}

pub(super) fn budget() -> SceneBudget {
    SceneBudget {
        updates: 8,
        upload_bytes: usize::MAX,
        removals: 0,
    }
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
    pub(super) fn new(display: &NaturalDisplay, shading: ShadingMode) -> Self {
        Self {
            scene: NaturalScene::new(
                display,
                shading,
                SceneLimits {
                    max_meshes: count(4),
                    max_asset_bytes: count(BYTES),
                    max_prepared_bytes: count(BYTES),
                },
            ),
            assets: Assets::default(),
            materials: Assets::default(),
            buffers: Assets::default(),
            images: Assets::default(),
            resources: TerrainResources::new(
                ContentGpuLimits::new(count(BYTES), count(2), &WgpuLimits::default()).unwrap(),
            ),
            world: World::new(),
        }
    }

    pub(super) fn advance(
        &mut self,
        display: &NaturalDisplay,
        frame: Frame,
        budget: SceneBudget,
    ) -> SceneProgress {
        crate::support::advance_scene(
            self,
            budget,
            |fixture| fixture.scene.stats(),
            |fixture, frame_budget| fixture.advance_frame(display, frame, frame_budget),
        )
        .unwrap()
    }

    fn advance_frame(
        &mut self,
        display: &NaturalDisplay,
        frame: Frame,
        budget: SceneBudget,
    ) -> Result<SceneProgress, render::SceneError> {
        let mut queue = CommandQueue::default();
        let progress = self.scene.advance(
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
        progress.map(|advance| advance.progress())
    }

    pub(super) fn reclaim_one(
        &mut self,
        display: &NaturalDisplay,
        root: ChunkKey,
    ) -> SceneProgress {
        self.advance(
            display,
            Frame::from(root),
            SceneBudget {
                removals: 1,
                ..budget()
            },
        )
    }

    pub(super) fn entity(&mut self, root: ChunkKey) -> Entity {
        self.world
            .query::<(Entity, &NaturalChunk)>()
            .iter(&self.world)
            .find_map(|(entity, chunk)| (chunk.0 == root).then_some(entity))
            .expect("场景必须安装真实 Template 实体")
    }

    pub(super) fn handles(&self, entity: Entity) -> (Handle<Mesh>, Handle<TerrainMaterial>) {
        (
            self.world.get::<Mesh3d>(entity).unwrap().0.clone(),
            self.world
                .get::<MeshMaterial3d<TerrainMaterial>>(entity)
                .unwrap()
                .0
                .clone(),
        )
    }
}
