//! 通过完整确认副本验证 Cube 显示依赖、自然模式隔离与场景网格装配。

mod support;

use std::{
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
    thread,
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
use mesh::{CubeFace, NaturalMethod};
use net::{
    BatchChange, BatchId, BatchManifest, ChunkResult, ServerControl, SessionId, SubscriptionId,
};
use rayon::{ThreadPool, ThreadPoolBuilder};
use render::{
    ContentGpuLimits, DisplayBudget, DisplayGroupId, DisplayLimits, DisplayMesh, DisplayRecord,
    NaturalChunk, NaturalDisplay, NaturalScene, NaturalView, SceneAssets, SceneBudget, SceneError,
    SceneLimits, SceneProgress, ShadingMode, TerrainMaterial, TerrainResources,
};
use replica::{ConfirmedView, Replica, ReplicaLimits};
use space::{ChunkKey, Frame, SpaceId};
use uuid::Uuid;
use voxel::{BlockId, ChunkData, LiquidId, Lookup, VoxelSample};
use world_state::{
    ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, GenerationId, RunEpoch, WorldId, WorldRun,
};

use support::{approval, column_changes};

const WAIT: Duration = Duration::from_secs(10);
const MODES: [NaturalView; 3] = [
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

fn key(coords: [i64; 3]) -> ChunkKey {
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

fn confirmed_view(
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

struct Fixture {
    content: Arc<CompiledContent>,
    pool: Arc<ThreadPool>,
}

impl Fixture {
    fn new() -> Self {
        Self {
            content: content(),
            pool: Arc::new(ThreadPoolBuilder::new().num_threads(1).build().unwrap()),
        }
    }

    fn display(&self, root: ChunkKey, view: &Arc<ConfirmedView>) -> NaturalDisplay {
        let mut display = NaturalDisplay::new(run(), Arc::clone(&self.pool), display_limits());
        display
            .set_targets(DisplayGroupId(0), root, &[root], Arc::clone(view))
            .unwrap();
        await_record(&mut display, root, view);
        display
    }
}

fn await_record(display: &mut NaturalDisplay, root: ChunkKey, view: &Arc<ConfirmedView>) {
    let deadline = Instant::now() + WAIT;
    loop {
        display
            .advance(DisplayBudget {
                results: 8,
                requests: 8,
            })
            .unwrap();
        if let Lookup::Known(record) = display.displayed(root)
            && record.sources().matches(|source| view.snapshot(source))
        {
            return;
        }
        assert!(Instant::now() < deadline, "Cube 显示结果未及时构建");
        thread::sleep(Duration::from_millis(1));
    }
}

fn record(display: &NaturalDisplay, root: ChunkKey) -> &DisplayRecord {
    let Lookup::Known(record) = display.displayed(root) else {
        panic!("目标必须有后台显示结果");
    };
    record
}

fn assert_natural_empty(mesh: &DisplayMesh) {
    let indices = match mesh {
        DisplayMesh::Surface(mesh) => mesh.geometry().indices(),
        DisplayMesh::RawCubes(mesh) => mesh.geometry().indices(),
    };
    assert!(indices.is_empty(), "测试输入的自然列应为空");
}

fn scene_budget() -> SceneBudget {
    SceneBudget {
        updates: 8,
        upload_bytes: usize::MAX,
        removals: 0,
    }
}

struct SceneFixture {
    scene: NaturalScene,
    assets: Assets<Mesh>,
    materials: Assets<TerrainMaterial>,
    buffers: Assets<ShaderBuffer>,
    images: Assets<Image>,
    resources: TerrainResources,
    world: World,
}

impl SceneFixture {
    fn new(display: &NaturalDisplay) -> Self {
        Self {
            scene: NaturalScene::new(
                display,
                ShadingMode::Geometry,
                SceneLimits {
                    max_meshes: count(4),
                    max_asset_bytes: count(MESH_BYTES),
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

    fn advance(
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
        result
    }

    fn entity(&mut self, key: ChunkKey) -> Entity {
        let mut query = self.world.query::<(Entity, &NaturalChunk)>();
        query
            .iter(&self.world)
            .find_map(|(entity, chunk)| (chunk.0 == key).then_some(entity))
            .expect("Cube 场景需要实际显示实体")
    }

    fn mesh_handle(&self, entity: Entity) -> Handle<Mesh> {
        self.world.get::<Mesh3d>(entity).unwrap().0.clone()
    }
}

// 完整27块确认副本的cube_only结果跨自然模式保持几何并安装真实场景网格。
#[test]
fn cube_only_geometry_survives_natural_mode_changes_and_installs_scene_meshes() {
    let fixture = Fixture::new();
    let root = key([0; 3]);
    let view = confirmed_view(
        root,
        &fixture.content,
        1,
        [ColumnVersion::BASELINE; 3],
        &[[8, 8, 8]],
        LiquidId(0),
    );
    for z in -1..=1 {
        for y in -1..=1 {
            for x in -1..=1 {
                assert!(matches!(
                    view.snapshot(root.checked_offset([x, y, z]).unwrap()),
                    Lookup::Known(_)
                ));
            }
        }
    }

    let mut display = fixture.display(root, &view);
    let mut reference_quads = None;
    for mode in MODES {
        display.set_mode(mode).unwrap();
        await_record(&mut display, root, &view);
        let current = record(&display, root);
        assert_natural_empty(current.mesh());
        assert_eq!(current.blocks().quads().len(), 6);
        let cube = fixture
            .content
            .cube(fixture.content.block_id("test:cube").unwrap())
            .unwrap();
        for (index, (face, quad)) in CubeFace::ALL
            .into_iter()
            .zip(current.blocks().quads())
            .enumerate()
        {
            assert_eq!(quad.face(), face);
            assert_eq!(quad.surface(), cube.faces()[index]);
        }
        if let Some(reference) = &reference_quads {
            assert_eq!(current.blocks().quads(), reference);
        } else {
            reference_quads = Some(current.blocks().quads().to_vec());
        }
    }

    let mut scene = SceneFixture::new(&display);
    let progress = scene
        .advance(&display, Frame::from(root), scene_budget())
        .unwrap();
    assert_eq!((progress.prepared, progress.installed), (1, 1));
    assert_eq!(scene.scene.stats().visible_meshes, 1);
    let entity = scene.entity(root);
    let handle = scene.mesh_handle(entity);
    let gpu_mesh = scene.assets.get(&handle).unwrap();
    assert_indexed_cube(gpu_mesh, record(&display, root).blocks().quads());
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}

fn assert_indexed_cube(gpu_mesh: &Mesh, quads: &[mesh::BlockQuad]) {
    let positions = gpu_mesh
        .attribute(Mesh::ATTRIBUTE_POSITION)
        .unwrap()
        .as_float3()
        .unwrap();
    let normals = gpu_mesh
        .attribute(Mesh::ATTRIBUTE_NORMAL)
        .unwrap()
        .as_float3()
        .unwrap();
    assert_eq!(positions.len(), 24);
    let indices: Vec<_> = gpu_mesh.indices().unwrap().iter().collect();
    assert_eq!(indices.len(), 36);
    for (quad, corners) in quads.iter().zip(indices.chunks_exact(6)) {
        let [u, v] = quad.axes();
        let [width, height] = quad.size();
        for (&index, [du, dv]) in corners.iter().zip([
            [0.0, 0.0],
            [width, 0.0],
            [width, height],
            [0.0, 0.0],
            [width, height],
            [0.0, height],
        ]) {
            let mut point = quad.origin();
            point[u] += du;
            point[v] += dv;
            let expected = (bevy_math::DVec3::from_array(point) * 0.5)
                .as_vec3()
                .to_array();
            assert_eq!(
                positions[index].map(f32::to_bits),
                expected.map(f32::to_bits)
            );
            let expected = bevy_math::IVec3::from_array(quad.face().normal())
                .as_vec3()
                .to_array();
            assert_eq!(normals[index].map(f32::to_bits), expected.map(f32::to_bits));
        }
    }
}

// 方块列变化触发cube重建而液体列变化仍可复用同一结果。
#[test]
fn block_column_changes_rebuild_cubes_while_liquid_changes_reuse_results() {
    let fixture = Fixture::new();
    let root = key([0; 3]);
    let baseline = [ColumnVersion::BASELINE; 3];
    let original = confirmed_view(
        root,
        &fixture.content,
        1,
        baseline,
        &[[8, 8, 8]],
        LiquidId(0),
    );
    let mut display = fixture.display(root, &original);
    let old = record(&display, root).clone();
    let old_quads = old.blocks().quads().to_vec();

    let block_changed = confirmed_view(
        root,
        &fixture.content,
        2,
        [
            ColumnVersion::BASELINE,
            ColumnVersion::from_commit(CommitSeq::new(2)),
            ColumnVersion::BASELINE,
        ],
        &[[9, 8, 8]],
        LiquidId(0),
    );
    display
        .set_targets(DisplayGroupId(0), root, &[root], Arc::clone(&block_changed))
        .unwrap();
    await_record(&mut display, root, &block_changed);
    let changed = record(&display, root);
    assert!(changed.ticket().value() > old.ticket().value());
    assert_ne!(changed.blocks().quads(), old_quads);
    assert!(changed.sources().matches(|key| block_changed.snapshot(key)));

    let liquid_changed = confirmed_view(
        root,
        &fixture.content,
        3,
        [
            ColumnVersion::BASELINE,
            ColumnVersion::from_commit(CommitSeq::new(2)),
            ColumnVersion::from_commit(CommitSeq::new(3)),
        ],
        &[[9, 8, 8]],
        LiquidId(1),
    );
    let ticket = changed.ticket();
    let quads = changed.blocks().quads().to_vec();
    display
        .set_targets(
            DisplayGroupId(0),
            root,
            &[root],
            Arc::clone(&liquid_changed),
        )
        .unwrap();
    assert_eq!(record(&display, root).ticket(), ticket);
    display
        .advance(DisplayBudget {
            results: 8,
            requests: 8,
        })
        .unwrap();
    assert_eq!(display.stats().in_flight, 0);
    assert_eq!(record(&display, root).ticket(), ticket);
    assert_eq!(record(&display, root).blocks().quads(), quads);
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}

// 移除方块后撤销实体并按移除预算回收cube网格资产。
#[test]
fn removed_blocks_retire_entities_and_reclaim_cube_assets_within_budget() {
    let fixture = Fixture::new();
    let root = key([0; 3]);
    let original = confirmed_view(
        root,
        &fixture.content,
        1,
        [ColumnVersion::BASELINE; 3],
        &[[8, 8, 8]],
        LiquidId(0),
    );
    let mut display = fixture.display(root, &original);
    let mut scene = SceneFixture::new(&display);
    scene
        .advance(&display, Frame::from(root), scene_budget())
        .unwrap();
    let entity = scene.entity(root);
    let mesh = scene.mesh_handle(entity);
    assert!(scene.assets.get(&mesh).is_some());

    let removed = confirmed_view(
        root,
        &fixture.content,
        2,
        [
            ColumnVersion::BASELINE,
            ColumnVersion::from_commit(CommitSeq::new(2)),
            ColumnVersion::BASELINE,
        ],
        &[],
        LiquidId(0),
    );
    display
        .set_targets(DisplayGroupId(0), root, &[root], Arc::clone(&removed))
        .unwrap();
    await_record(&mut display, root, &removed);
    let progress = scene
        .advance(&display, Frame::from(root), scene_budget())
        .unwrap();
    assert_eq!(progress.installed, 1);
    assert!(scene.world.get_entity(entity).is_err());
    assert!(scene.assets.get(&mesh).is_some());
    assert_eq!(scene.scene.stats().retired, 1);
    let progress = scene
        .advance(
            &display,
            Frame::from(root),
            SceneBudget {
                removals: 1,
                ..scene_budget()
            },
        )
        .unwrap();
    assert_eq!(progress.removed, 1);
    assert!(scene.assets.get(&mesh).is_none());
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}
