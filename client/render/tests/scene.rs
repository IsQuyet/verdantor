//! 通过真实确认副本与后台自然网格，验证标准场景实体和资源的有界生命周期。

mod support;

use std::{
    num::{NonZeroU16, NonZeroU64, NonZeroUsize},
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use bevy_asset::{Assets, Handle};
use bevy_camera::primitives::Aabb;
use bevy_ecs::{
    prelude::{Commands, Entity, World},
    world::CommandQueue,
};
use bevy_image::Image;
use bevy_math::Vec3;
use bevy_mesh::{Mesh, Mesh3d};
use bevy_pbr::MeshMaterial3d;
use bevy_render::{render_resource::WgpuLimits, storage::ShaderBuffer};
use bevy_transform::components::Transform;
use content::{CompiledContent, ContentChunk, PackSource, compile};
use mesh::NaturalMethod;
use net::{
    BatchChange, BatchId, BatchManifest, ChunkResult, ServerControl, SessionId, SubscriptionId,
};
use rayon::{ThreadPool, ThreadPoolBuilder};
use render::{
    ContentGpuAssets, ContentGpuLimits, DisplayBudget, DisplayGroupId, DisplayLimits,
    DisplayRecord, NaturalChunk, NaturalDisplay, NaturalScene, NaturalView, PreparedTerrainMesh,
    SceneAssets, SceneBudget, SceneError, SceneLimits, SceneProgress, SceneStats, ShadingMode,
    TerrainMaterial, TerrainResources, chunk_translation, prepare_terrain_mesh,
};
use replica::{ConfirmedView, Replica, ReplicaLimits, ViewChangeScope};
use space::{ChunkKey, Frame, SpaceId};
use voxel::{ChunkData, Lookup, NaturalSample, VoxelSample};
use world_state::{
    ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, ContextStatus, GenerationId, RunEpoch,
    WorldId, WorldRun,
};

use support::{approval, column_changes};

const MODES: [NaturalView; 3] = [
    NaturalView::Surface(NaturalMethod::SurfaceNets),
    NaturalView::Surface(NaturalMethod::MarchingCubes),
    NaturalView::RawCubes,
];

// 三种模式切换立即撤下旧实体并丢弃旧载荷的准备结果。
#[test]
fn mode_changes_retire_old_entities_and_discard_prepared_payloads() {
    for [old_mode, new_mode] in [
        [MODES[0], MODES[1]],
        [MODES[1], MODES[2]],
        [MODES[2], MODES[0]],
    ] {
        let fixture = Fixture::new();
        let view = fixture.view(8, 1, 1);
        let roots = [key(0), key(1)];
        let mut display = fixture.display_mode(&view, &roots, old_mode);
        let mut scene = SceneFixture::new(&display, 2);
        let frame = Frame::from(key(0));
        let required = upload_bytes(&display, key(0));
        assert_eq!(upload_bytes(&display, key(1)), required);
        let first = scene
            .advance(
                &display,
                frame,
                SceneBudget {
                    upload_bytes: required,
                    ..budget()
                },
            )
            .unwrap();
        assert_eq!((first.prepared, first.installed), (2, 1));
        assert!(scene.scene.stats().pending);
        let old_entity = scene.entity(key(0));
        let old_handle = scene.handle(old_entity);
        display.set_mode(new_mode).unwrap();
        scene
            .advance(&display, frame, SceneBudget::default())
            .unwrap();
        let stats = scene.scene.stats();
        assert_eq!(stats.visible_meshes, 0);
        assert_eq!(stats.retired, 1);
        assert_eq!((stats.meshes, stats.asset_bytes), (1, required));
        assert!(!stats.pending);
        assert!(scene.world.get_entity(old_entity).is_err());
        assert!(scene.assets.get(&old_handle).is_some());
        await_meshes(&mut display, &roots);
        let installed = scene
            .advance(
                &display,
                frame,
                SceneBudget {
                    removals: 1,
                    ..budget()
                },
            )
            .unwrap();
        assert_eq!(
            (installed.removed, installed.prepared, installed.installed),
            (1, 2, 2)
        );
        assert_eq!(scene.scene.stats().visible_meshes, 2);
        assert_eq!(scene.scene.stats().retired, 0);
        assert!(!scene.scene.stats().pending);
        assert!(scene.assets.get(&old_handle).is_none());
        assert_eq!(scene.assets.len(), 2);
        for root in roots {
            let current = record(&display, root);
            assert_eq!(current.mesh().mode(), new_mode);
            let expected = prepared_geometry(current);
            let entity = scene.entity(root);
            let handle = scene.handle(entity);
            let actual = scene.assets.get(&handle).unwrap();
            assert_eq!(
                actual.attribute(Mesh::ATTRIBUTE_POSITION),
                expected.mesh().attribute(Mesh::ATTRIBUTE_POSITION)
            );
            assert_eq!(
                actual.attribute(Mesh::ATTRIBUTE_NORMAL),
                expected.mesh().attribute(Mesh::ATTRIBUTE_NORMAL)
            );
            assert_eq!(
                actual.indices().unwrap().iter().collect::<Vec<_>>(),
                expected
                    .mesh()
                    .indices()
                    .unwrap()
                    .iter()
                    .collect::<Vec<_>>()
            );
        }
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}

// 三种模式都先安装仍适用的准备结果，再追上更新的 CPU 结果。
#[test]
fn compatible_prepared_results_install_before_newer_cpu_results_in_all_modes() {
    for mode in MODES {
        let fixture = Fixture::new();
        let view = fixture.view(8, 1, 1);
        let roots = [key(0), key(1)];
        let mut display = fixture.display_mode(&view, &roots, mode);
        let old = record(&display, key(1)).clone();
        let expected_old = prepared_geometry(&old);
        let required = upload_bytes(&display, key(0));
        assert_eq!(upload_bytes(&display, key(1)), required);
        let frame = Frame::from(key(0));
        let mut scene = SceneFixture::new(&display, 2);
        let first = scene
            .advance(
                &display,
                frame,
                SceneBudget {
                    upload_bytes: required,
                    ..budget()
                },
            )
            .unwrap();
        assert_eq!((first.prepared, first.installed), (2, 1));
        assert!(scene.scene.stats().pending);
        let updated = fixture.view(12, 2, 1);
        display
            .set_targets(DisplayGroupId(0), key(0), &roots, Arc::clone(&updated))
            .unwrap();
        await_meshes(&mut display, &roots);
        let current = record(&display, key(1)).clone();
        assert!(current.ticket().value() > old.ticket().value());
        assert_eq!(
            old.mesh()
                .sources()
                .context_status(|key| updated.snapshot(key)),
            ContextStatus::Compatible
        );
        assert!(!old.mesh().sources().matches(|key| updated.snapshot(key)));
        let expected_new = prepared_geometry(&current);
        assert_ne!(
            expected_old.mesh().attribute(Mesh::ATTRIBUTE_POSITION),
            expected_new.mesh().attribute(Mesh::ATTRIBUTE_POSITION)
        );
        // GPU 还没显示过较新票号。先安装已准备的适用结果，不因 CPU 已追新而反复丢弃上传工作。
        let adopted = scene
            .advance(
                &display,
                frame,
                SceneBudget {
                    updates: 1,
                    ..budget()
                },
            )
            .unwrap();
        assert_eq!((adopted.prepared, adopted.installed), (0, 1));
        assert!(!scene.scene.stats().pending);
        let entity = scene.entity(key(1));
        let handle = scene.handle(entity);
        for attribute in [Mesh::ATTRIBUTE_POSITION, Mesh::ATTRIBUTE_NORMAL] {
            assert_eq!(
                scene.assets.get(&handle).unwrap().attribute(attribute),
                expected_old.mesh().attribute(attribute)
            );
        }
        let caught_up = scene
            .advance(
                &display,
                frame,
                SceneBudget {
                    removals: 2,
                    ..budget()
                },
            )
            .unwrap();
        assert_eq!((caught_up.prepared, caught_up.installed), (2, 2));
        let current_entity = scene.entity(key(1));
        let current_handle = scene.handle(current_entity);
        assert_ne!(current_handle, handle);
        assert!(scene.world.get_entity(entity).is_err());
        for attribute in [Mesh::ATTRIBUTE_POSITION, Mesh::ATTRIBUTE_NORMAL] {
            assert_eq!(
                scene
                    .assets
                    .get(&current_handle)
                    .unwrap()
                    .attribute(attribute),
                expected_new.mesh().attribute(attribute)
            );
        }
        assert_eq!(
            scene.advance(&display, frame, budget()).unwrap(),
            SceneProgress::default()
        );
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}

fn count(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).unwrap()
}

fn run() -> WorldRun {
    WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    }
}

fn key(x: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap()
}

fn display_limits() -> DisplayLimits {
    DisplayLimits {
        max_targets: count(4),
        max_in_flight: count(2),
        max_input_bytes: count(8_000_000),
        max_meshes: count(4),
        max_mesh_bytes: count(16_000_000),
        max_build_bytes: count(16_000_000),
    }
}

// scoped 场景诊断保留打包、上传延期、已知空结果、实际安装与退役回收的独立语义。
#[cfg(feature = "profiling")]
#[test]
fn scoped_profile_preserves_scene_asset_lifecycle() {
    use std::{io::Write, sync::Mutex};
    use tracing_subscriber::fmt::format::FmtSpan;

    #[derive(Clone, Default)]
    struct Capture(Arc<Mutex<Vec<u8>>>);
    impl Write for Capture {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    // tracing-core 0.1.36 需合并活跃 dispatcher，避免无订阅线程首次注册时缓存 never。
    let _unscoped_interest = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let capture = Capture::default();
    let writer = capture.clone();
    let subscriber = tracing_subscriber::fmt()
        .without_time()
        .with_ansi(false)
        .with_span_events(FmtSpan::NEW | FmtSpan::CLOSE)
        .with_writer(move || writer.clone())
        .finish();
    let fixture = Fixture::new();
    let input = fixture.view(8, 1, 1);
    let empty = key(0).checked_offset([0, 1, 0]).unwrap();
    let roots = [key(0), key(1), empty];
    let mut display = fixture.display(&input, &roots);
    tracing::subscriber::with_default(subscriber, || {
        let frame = Frame::from(key(0));
        let mut scene = SceneFixture::new(&display, 3);
        let required = upload_bytes(&display, key(0));
        scene
            .advance(
                &display,
                frame,
                SceneBudget {
                    upload_bytes: required,
                    ..budget()
                },
            )
            .unwrap();
        assert!(scene.scene.stats().pending);
        scene.advance(&display, frame, budget()).unwrap();
        assert_eq!(scene.scene.stats().visible_meshes, 2);
        assert_eq!(scene.assets.len(), 2);
        assert!(!scene.scene.stats().pending);
        let mut blocked = SceneFixture::new(&display, 3);
        blocked
            .advance(
                &display,
                frame,
                SceneBudget {
                    upload_bytes: 1,
                    ..budget()
                },
            )
            .unwrap();
        assert_eq!(blocked.scene.stats().blocked, 2);
        assert_eq!(blocked.assets.len(), 0);
        display.set_mode(NaturalView::RawCubes).unwrap();
        let progress = scene
            .advance(
                &display,
                frame,
                SceneBudget {
                    updates: 0,
                    removals: 2,
                    upload_bytes: 0,
                },
            )
            .unwrap();
        assert_eq!(progress.removed, 2);
        assert_eq!(scene.scene.stats().visible_meshes, 0);
        assert_eq!(scene.assets.len(), 0);
    });
    assert!(display.shutdown().wait().unwrap().fault.is_none());
    let text = String::from_utf8(capture.0.lock().unwrap().clone()).unwrap();
    for phase in [
        "render.scene.candidates",
        "render.scene.validate",
        "render.scene.pack",
        "render.scene.install",
        "waiting_upload",
        "installed_empty",
        "render.scene.oversize",
        "render.scene.stale",
        "render.scene.reclaimed",
    ] {
        assert!(text.contains(phase), "缺少 {phase}: {text}");
    }
    let line = text
        .lines()
        .find(|line| line.contains("render.scene.reclaimed"))
        .unwrap();
    assert!(
        line.contains("key=")
            && line.contains("ticket=")
            && line.contains("mode=Surface(SurfaceNets)"),
        "{line}"
    );
}

fn budget() -> SceneBudget {
    SceneBudget {
        updates: 8,
        upload_bytes: usize::MAX,
        removals: 0,
    }
}

struct Fixture {
    content: Arc<CompiledContent>,
    pool: Arc<ThreadPool>,
}

impl Fixture {
    fn new() -> Self {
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

    fn view(&self, height: u8, seq: u64, generation: u8) -> Arc<ConfirmedView> {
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
        for key in keys {
            let data = match key.coords()[1] {
                0 => plane.clone(),
                y if y < 0 => ChunkData::uniform(VoxelSample {
                    natural: NaturalSample::from_density(0, NonZeroU16::MIN),
                    ..VoxelSample::AIR
                }),
                _ => ChunkData::uniform(VoxelSample::AIR),
            };
            let snapshot = ChunkSnapshot::new(
                key,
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

    fn display(&self, view: &Arc<ConfirmedView>, roots: &[ChunkKey]) -> NaturalDisplay {
        self.display_mode(view, roots, NaturalView::default())
    }

    fn display_mode(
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

fn await_meshes(display: &mut NaturalDisplay, roots: &[ChunkKey]) {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        display
            .advance(DisplayBudget {
                results: 8,
                requests: 8,
            })
            .unwrap();
        if display.stats().in_flight == 0
            && roots
                .iter()
                .all(|&key| matches!(display.displayed(key), Lookup::Known(_)))
        {
            return;
        }
        assert!(Instant::now() < deadline, "后台自然网格未及时完成");
        thread::sleep(Duration::from_millis(1));
    }
}

fn record(display: &NaturalDisplay, key: ChunkKey) -> &DisplayRecord {
    let Lookup::Known(record) = display.displayed(key) else {
        panic!("指定区域必须已有后台自然网格");
    };
    record
}

fn gpu_limits() -> ContentGpuLimits {
    ContentGpuLimits::new(count(64_000_000), count(4), &WgpuLimits::default()).unwrap()
}

fn prepared_geometry(record: &DisplayRecord) -> PreparedTerrainMesh {
    let mut images = Assets::<Image>::default();
    let mut buffers = Assets::<ShaderBuffer>::default();
    let shared = ContentGpuAssets::plan(
        Arc::clone(record.mesh().sources().content()),
        ShadingMode::Geometry,
        &gpu_limits(),
    )
    .unwrap()
    .install(&mut images, &mut buffers);
    prepare_terrain_mesh(record, Arc::new(shared), usize::MAX).unwrap()
}

fn upload_bytes(display: &NaturalDisplay, key: ChunkKey) -> usize {
    prepared_geometry(record(display, key)).asset_bytes()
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
    fn new(display: &NaturalDisplay, max_meshes: usize) -> Self {
        Self {
            scene: NaturalScene::new(
                display,
                ShadingMode::Geometry,
                SceneLimits {
                    max_meshes: count(max_meshes),
                    max_asset_bytes: count(256_000_000),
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
            .expect("目标必须已有自然场景实体")
    }

    fn handle(&self, entity: Entity) -> Handle<Mesh> {
        self.world.get::<Mesh3d>(entity).unwrap().0.clone()
    }
}

// 来源暂时不完整时可以保留已经显示的旧资产，但不能继续安装先前准备的结果。
#[test]
fn missing_inputs_drop_pending_assets_until_the_view_is_complete() {
    for mode in MODES {
        let fixture = Fixture::new();
        let full = fixture.view(8, 1, 1);
        let roots = [key(0), key(1)];
        let mut display = fixture.display_mode(&full, &roots, mode);
        let mut scene = SceneFixture::new(&display, 2);
        let required = upload_bytes(&display, key(0));
        let first = scene
            .advance(
                &display,
                Frame::from(key(0)),
                SceneBudget {
                    updates: 2,
                    upload_bytes: required,
                    removals: 0,
                },
            )
            .unwrap();
        assert_eq!((first.prepared, first.installed), (2, 1));
        assert!(scene.scene.stats().pending);
        let original = scene.entity(key(0));
        let partial = subset_view(&fixture, &full, key(2));
        display
            .set_targets(DisplayGroupId(0), key(0), &roots, Arc::clone(&partial))
            .unwrap();
        let progress = scene
            .advance(&display, Frame::from(key(0)), budget())
            .unwrap();
        assert_eq!(progress, SceneProgress::default());
        assert!(!scene.scene.stats().pending);
        assert_eq!(scene.scene.stats().visible_meshes, 1);
        assert_eq!(scene.entity(key(0)), original);
        display
            .set_targets(DisplayGroupId(0), key(0), &roots, Arc::clone(&full))
            .unwrap();
        let restored = scene
            .advance(&display, Frame::from(key(0)), budget())
            .unwrap();
        assert_eq!((restored.prepared, restored.installed), (1, 1));
        assert_eq!(scene.scene.stats().visible_meshes, 2);
        assert_eq!(scene.entity(key(0)), original);
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}

fn subset_view(fixture: &Fixture, source: &ConfirmedView, omitted: ChunkKey) -> Arc<ConfirmedView> {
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

// 换参考系只更新标准实体变换而不改变票号和网格资源。
#[test]
fn reanchoring_updates_transforms_and_preserves_tickets_and_mesh_assets() {
    let fixture = Fixture::new();
    let view = fixture.view(8, 1, 1);
    let display = fixture.display(&view, &[key(0)]);
    let mut scene = SceneFixture::new(&display, 2);
    let original_frame = Frame::from(key(0));
    let first = scene.advance(&display, original_frame, budget()).unwrap();
    assert_eq!((first.prepared, first.installed), (1, 1));
    let entity = scene.entity(key(0));
    let handle = scene.handle(entity);
    let ticket = record(&display, key(0)).ticket();
    let before = scene.world.get::<Transform>(entity).unwrap().translation;
    let material_handle = scene
        .world
        .get::<MeshMaterial3d<TerrainMaterial>>(entity)
        .unwrap()
        .0
        .clone();
    assert!(scene.materials.get(&material_handle).is_some());

    let shifted = Frame::from(key(2));
    let progress = scene.advance(&display, shifted, budget()).unwrap();

    assert_eq!(progress, SceneProgress::default());
    assert_eq!(record(&display, key(0)).ticket(), ticket);
    assert_eq!(scene.entity(key(0)), entity);
    assert_eq!(scene.handle(entity), handle);
    assert_eq!(scene.assets.len(), 1);
    let after = scene.world.get::<Transform>(entity).unwrap().translation;
    assert_ne!(before, after);
    assert_eq!(after, chunk_translation(shifted, key(0)).unwrap());
    assert_eq!(
        scene
            .world
            .get::<MeshMaterial3d<TerrainMaterial>>(entity)
            .unwrap()
            .0,
        material_handle
    );
    assert_eq!(scene.materials.len(), 1);
    assert_eq!(scene.resources.content_count(), 1);
}

// 同区域新几何在三种模式都原子更换资产组并移除旧包围盒。
#[test]
fn new_geometry_atomically_replaces_asset_groups_and_removes_old_bounds() {
    for mode in MODES {
        let fixture = Fixture::new();
        let view = fixture.view(8, 1, 1);
        let mut display = fixture.display_mode(&view, &[key(0)], mode);
        let mut scene = SceneFixture::new(&display, 2);
        let frame = Frame::from(key(0));
        scene.advance(&display, frame, budget()).unwrap();
        let entity = scene.entity(key(0));
        let handle = scene.handle(entity);
        let ticket = record(&display, key(0)).ticket();
        let old_positions = scene
            .assets
            .get(&handle)
            .unwrap()
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .unwrap()
            .clone();
        scene
            .world
            .entity_mut(entity)
            .insert(Aabb::from_min_max(Vec3::splat(-1.0), Vec3::splat(1.0)));
        let old_material = scene
            .world
            .get::<MeshMaterial3d<TerrainMaterial>>(entity)
            .unwrap()
            .0
            .clone();
        let changed = fixture.view(12, 2, 1);
        display
            .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&changed))
            .unwrap();
        await_meshes(&mut display, &[key(0)]);

        let progress = scene.advance(&display, frame, budget()).unwrap();

        assert_eq!(record(&display, key(0)).mesh().mode(), mode);
        assert_ne!(record(&display, key(0)).ticket(), ticket);
        assert_eq!((progress.prepared, progress.installed), (1, 1));
        assert_eq!(scene.entity(key(0)), entity);
        let current_handle = scene.handle(entity);
        assert_ne!(current_handle, handle);
        assert_eq!(scene.assets.len(), 2);
        assert_eq!(scene.materials.len(), 2);
        assert_eq!(scene.buffers.len(), 5);
        assert_eq!(scene.scene.stats().retired, 1);
        assert_eq!(scene.resources.content_count(), 1);
        assert!(scene.world.get::<Aabb>(entity).is_none());
        assert_eq!(
            scene
                .assets
                .get(&handle)
                .unwrap()
                .attribute(Mesh::ATTRIBUTE_POSITION)
                .unwrap(),
            &old_positions
        );
        assert_ne!(
            scene
                .assets
                .get(&current_handle)
                .unwrap()
                .attribute(Mesh::ATTRIBUTE_POSITION)
                .unwrap(),
            &old_positions
        );
        let current_material = scene
            .world
            .get::<MeshMaterial3d<TerrainMaterial>>(entity)
            .unwrap()
            .0
            .clone();
        assert_ne!(current_material, old_material);
        assert!(scene.materials.get(&old_material).is_some());
        let reclaimed = scene
            .advance(
                &display,
                frame,
                SceneBudget {
                    removals: 1,
                    ..SceneBudget::default()
                },
            )
            .unwrap();
        assert_eq!(reclaimed.removed, 1);
        assert!(scene.assets.get(&handle).is_none());
        assert!(scene.materials.get(&old_material).is_none());
        assert!(scene.assets.get(&current_handle).is_some());
        assert!(scene.materials.get(&current_material).is_some());
        assert_eq!(scene.buffers.len(), 4);
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}

// 三种模式撤销目标都立即撤实体但资源计费直到显式释放。
#[test]
fn target_removal_retires_entities_and_charges_assets_until_reclaimed() {
    for mode in MODES {
        let fixture = Fixture::new();
        let view = fixture.view(8, 1, 1);
        let mut display = fixture.display_mode(&view, &[key(0)], mode);
        let mut scene = SceneFixture::new(&display, 1);
        let frame = Frame::from(key(0));
        scene.advance(&display, frame, budget()).unwrap();
        let entity = scene.entity(key(0));
        let handle = scene.handle(entity);
        let bytes = scene.scene.stats().asset_bytes;
        assert!(bytes > 0);
        assert_eq!(bytes, upload_bytes(&display, key(0)));
        display.remove_group(DisplayGroupId(0)).unwrap();

        let progress = scene
            .advance(&display, frame, SceneBudget::default())
            .unwrap();

        assert_eq!(progress, SceneProgress::default());
        assert!(scene.world.get_entity(entity).is_err());
        assert!(scene.assets.get(&handle).is_some());
        assert_eq!(
            scene.scene.stats(),
            SceneStats {
                visible_meshes: 0,
                meshes: 1,
                asset_bytes: bytes,
                retired: 1,
                pending: false,
                blocked: 0,
            }
        );
        let reclaimed = scene
            .advance(
                &display,
                frame,
                SceneBudget {
                    removals: 1,
                    ..SceneBudget::default()
                },
            )
            .unwrap();
        assert_eq!(reclaimed.removed, 1);
        assert!(scene.assets.get(&handle).is_none());
        assert_eq!(scene.assets.len(), 0);
        assert_eq!(
            (scene.scene.stats().meshes, scene.scene.stats().asset_bytes),
            (0, 0)
        );
        assert_eq!(scene.scene.stats().retired, 0);
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}

// 三种模式的单资源槽都只准备一次且须回收旧资源才能继续。
#[test]
fn single_asset_slot_blocks_repeated_preparation_until_old_assets_are_reclaimed() {
    for mode in MODES {
        let fixture = Fixture::new();
        let view = fixture.view(8, 1, 1);
        let mut display = fixture.display_mode(&view, &[key(0), key(1)], mode);
        let mut scene = SceneFixture::new(&display, 1);
        let frame = Frame::from(key(0));
        let first = scene.advance(&display, frame, budget()).unwrap();
        assert_eq!((first.prepared, first.installed), (2, 1));
        assert_eq!(scene.scene.stats().blocked, 1);
        let old_entity = scene.entity(key(0));
        let old_handle = scene.handle(old_entity);
        for _ in 0..4 {
            assert_eq!(
                scene.advance(&display, frame, budget()).unwrap(),
                SceneProgress::default()
            );
        }

        display
            .set_targets(DisplayGroupId(0), key(1), &[key(1)], Arc::clone(&view))
            .unwrap();
        let retired = scene.advance(&display, frame, budget()).unwrap();
        assert_eq!(retired, SceneProgress::default());
        assert!(scene.world.get_entity(old_entity).is_err());
        assert!(scene.assets.get(&old_handle).is_some());
        let stats = scene.scene.stats();
        assert_eq!(
            (
                stats.visible_meshes,
                stats.meshes,
                stats.retired,
                stats.blocked
            ),
            (0, 1, 1, 1)
        );
        for _ in 0..4 {
            assert_eq!(
                scene.advance(&display, frame, budget()).unwrap(),
                SceneProgress::default()
            );
        }
        let reclaimed = scene
            .advance(
                &display,
                frame,
                SceneBudget {
                    removals: 1,
                    ..SceneBudget::default()
                },
            )
            .unwrap();
        assert_eq!(reclaimed.removed, 1);
        assert!(scene.assets.get(&old_handle).is_none());
        assert_eq!(scene.scene.stats().meshes, 0);

        let installed = scene.advance(&display, frame, budget()).unwrap();
        assert_eq!((installed.prepared, installed.installed), (1, 1));
        let new_entity = scene.entity(key(1));
        assert!(scene.world.get::<Mesh3d>(new_entity).is_some());
        assert_eq!(scene.scene.stats().blocked, 0);
        assert_eq!(scene.assets.len(), 1);
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}

// 三种模式上传额度不足都不逐帧重算而在额度增大后继续。
#[test]
fn insufficient_upload_budget_blocks_until_the_budget_increases() {
    for mode in MODES {
        let fixture = Fixture::new();
        let view = fixture.view(8, 1, 1);
        let display = fixture.display_mode(&view, &[key(0)], mode);
        let required = upload_bytes(&display, key(0));
        assert!(required > 0);
        let mut scene = SceneFixture::new(&display, 1);
        let frame = Frame::from(key(0));
        let insufficient = SceneBudget {
            upload_bytes: required - 1,
            ..budget()
        };
        let first = scene.advance(&display, frame, insufficient).unwrap();
        assert_eq!((first.prepared, first.installed), (1, 0));
        assert_eq!(scene.scene.stats().blocked, 1);
        assert!(!scene.scene.stats().pending);
        assert_eq!(scene.assets.len(), 0);
        for _ in 0..4 {
            assert_eq!(
                scene.advance(&display, frame, insufficient).unwrap(),
                SceneProgress::default()
            );
        }

        let progress = scene
            .advance(
                &display,
                frame,
                SceneBudget {
                    upload_bytes: required,
                    ..budget()
                },
            )
            .unwrap();

        assert_eq!((progress.prepared, progress.installed), (1, 1));
        assert_eq!(progress.uploaded_bytes, required);
        assert_eq!(scene.scene.stats().asset_bytes, required);
        assert_eq!(scene.scene.stats().blocked, 0);
        assert_eq!(scene.assets.len(), 1);
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}

// 三种模式的当帧剩余额度不足都保留一个准备结果跨帧采用。
#[test]
fn remaining_frame_budget_keeps_one_prepared_result_for_the_next_frame() {
    for mode in MODES {
        let fixture = Fixture::new();
        let view = fixture.view(8, 1, 1);
        let display = fixture.display_mode(&view, &[key(0), key(1)], mode);
        let required = upload_bytes(&display, key(0));
        assert!(required > 0);
        assert_eq!(upload_bytes(&display, key(1)), required);
        let mut scene = SceneFixture::new(&display, 2);
        let frame = Frame::from(key(0));
        let one_mesh_per_frame = SceneBudget {
            upload_bytes: required,
            ..budget()
        };

        let first = scene.advance(&display, frame, one_mesh_per_frame).unwrap();

        assert_eq!((first.prepared, first.installed), (2, 1));
        assert_eq!(first.uploaded_bytes, required);
        assert!(scene.scene.stats().pending);
        assert_eq!(scene.scene.stats().blocked, 0);
        assert_eq!(scene.assets.len(), 1);
        scene
            .advance(&display, frame, SceneBudget::default())
            .unwrap();
        assert!(scene.scene.stats().pending);

        let next = scene.advance(&display, frame, one_mesh_per_frame).unwrap();

        assert_eq!((next.prepared, next.installed), (0, 1));
        assert_eq!(next.uploaded_bytes, required);
        assert!(!scene.scene.stats().pending);
        assert_eq!(scene.scene.stats().visible_meshes, 2);
        assert_eq!(scene.assets.len(), 2);
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}

// 原始格盒撤销目标会丢弃其准备结果且重订阅必须重新准备。
#[test]
fn raw_cube_target_removal_discards_preparation_and_resubscription_prepares_again() {
    let fixture = Fixture::new();
    let view = fixture.view(8, 1, 1);
    let roots = [key(0), key(1)];
    let mut display = fixture.display_mode(&view, &roots, NaturalView::RawCubes);
    let required = upload_bytes(&display, key(0));
    let mut scene = SceneFixture::new(&display, 2);
    let frame = Frame::from(key(0));
    let first = scene
        .advance(
            &display,
            frame,
            SceneBudget {
                upload_bytes: required,
                ..budget()
            },
        )
        .unwrap();
    assert_eq!((first.prepared, first.installed), (2, 1));
    assert!(scene.scene.stats().pending);
    let entity = scene.entity(key(0));
    let handle = scene.handle(entity);
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&view))
        .unwrap();

    assert_eq!(
        scene
            .advance(&display, frame, SceneBudget::default())
            .unwrap(),
        SceneProgress::default()
    );
    assert!(!scene.scene.stats().pending);
    assert_eq!(scene.scene.stats().visible_meshes, 1);
    assert_eq!(scene.scene.stats().retired, 0);
    assert_eq!(scene.assets.len(), 1);
    assert_eq!(scene.handle(entity), handle);
    display
        .set_targets(
            DisplayGroupId(0),
            key(0),
            &[key(0), key(1)],
            Arc::clone(&view),
        )
        .unwrap();
    await_meshes(&mut display, &roots);
    let next = scene.advance(&display, frame, budget()).unwrap();
    assert_eq!((next.prepared, next.installed), (1, 1));
    assert_eq!(scene.entity(key(0)), entity);
    assert_eq!(scene.scene.stats().visible_meshes, 2);
    assert_eq!(scene.assets.len(), 2);
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}

// 原始格盒生成上下文变化会撤实体并丢弃尚未上传的准备结果。
#[test]
fn raw_cube_context_changes_retire_entities_and_discard_pending_uploads() {
    let fixture = Fixture::new();
    let view = fixture.view(8, 1, 1);
    let roots = [key(0), key(1)];
    let mut display = fixture.display_mode(&view, &roots, NaturalView::RawCubes);
    let required = upload_bytes(&display, key(0));
    let mut scene = SceneFixture::new(&display, 2);
    let frame = Frame::from(key(0));
    scene
        .advance(
            &display,
            frame,
            SceneBudget {
                upload_bytes: required,
                ..budget()
            },
        )
        .unwrap();
    assert!(scene.scene.stats().pending);
    let entity = scene.entity(key(0));
    let handle = scene.handle(entity);
    let redefined = fixture.view(12, 2, 2);
    display
        .set_targets(
            DisplayGroupId(0),
            key(0),
            &[key(0), key(1)],
            Arc::clone(&redefined),
        )
        .unwrap();

    scene
        .advance(&display, frame, SceneBudget::default())
        .unwrap();

    assert!(!scene.scene.stats().pending);
    assert!(scene.world.get_entity(entity).is_err());
    assert!(scene.assets.get(&handle).is_some());
    assert_eq!(scene.scene.stats().visible_meshes, 0);
    assert_eq!(scene.scene.stats().retired, 1);
    assert_eq!(scene.scene.stats().asset_bytes, required);
    await_meshes(&mut display, &roots);
    let next = scene
        .advance(
            &display,
            frame,
            SceneBudget {
                removals: 1,
                ..budget()
            },
        )
        .unwrap();
    assert_eq!((next.removed, next.prepared, next.installed), (1, 2, 2));
    assert!(scene.assets.get(&handle).is_none());
    assert_eq!(scene.scene.stats().visible_meshes, 2);
    assert_eq!(scene.scene.stats().retired, 0);
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}

// 原始格盒场景字节容量包含待回收资源且不足时不逐帧重算。
#[test]
fn raw_cube_scene_byte_limits_include_retired_assets_and_block_repeated_work() {
    let fixture = Fixture::new();
    let view = fixture.view(8, 1, 1);
    let mut display = fixture.display_mode(&view, &[key(0), key(1)], NaturalView::RawCubes);
    let required = upload_bytes(&display, key(0));
    assert_eq!(upload_bytes(&display, key(1)), required);
    let mut scene = SceneFixture::new(&display, 2);
    scene.scene = NaturalScene::new(
        &display,
        ShadingMode::Geometry,
        SceneLimits {
            max_meshes: count(2),
            max_asset_bytes: count(required),
        },
    );
    let frame = Frame::from(key(0));
    let first = scene.advance(&display, frame, budget()).unwrap();
    assert_eq!((first.prepared, first.installed), (2, 1));
    assert_eq!(scene.scene.stats().blocked, 1);
    assert_eq!(scene.scene.stats().asset_bytes, required);
    let entity = scene.entity(key(0));
    let handle = scene.handle(entity);
    display
        .set_targets(DisplayGroupId(0), key(1), &[key(1)], Arc::clone(&view))
        .unwrap();
    scene.advance(&display, frame, budget()).unwrap();
    assert!(scene.world.get_entity(entity).is_err());
    assert!(scene.assets.get(&handle).is_some());
    assert_eq!(scene.scene.stats().asset_bytes, required);
    assert_eq!(scene.scene.stats().retired, 1);
    for _ in 0..4 {
        assert_eq!(
            scene.advance(&display, frame, budget()).unwrap(),
            SceneProgress::default()
        );
    }
    let next = scene
        .advance(
            &display,
            frame,
            SceneBudget {
                removals: 1,
                ..budget()
            },
        )
        .unwrap();
    assert_eq!((next.removed, next.prepared, next.installed), (1, 1, 1));
    assert!(scene.assets.get(&handle).is_none());
    assert_eq!(scene.scene.stats().asset_bytes, required);
    assert_eq!(scene.scene.stats().visible_meshes, 1);
    assert_eq!(scene.scene.stats().retired, 0);
    assert_eq!(scene.scene.stats().blocked, 0);
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}

// 原始格盒已知空结果不分配占位资源并按预算回收此前非空资源。
#[test]
fn known_empty_raw_cubes_retire_nonempty_assets_and_reclaim_within_budget() {
    let fixture = Fixture::new();
    let view = fixture.view(8, 1, 1);
    let mut display = fixture.display_mode(&view, &[key(0)], NaturalView::RawCubes);
    let mut scene = SceneFixture::new(&display, 1);
    let frame = Frame::from(key(0));
    scene.advance(&display, frame, budget()).unwrap();
    let entity = scene.entity(key(0));
    let handle = scene.handle(entity);
    let bytes = scene.scene.stats().asset_bytes;
    let empty = fixture.view(0, 2, 1);
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&empty))
        .unwrap();
    await_meshes(&mut display, &[key(0)]);
    assert!(
        record(&display, key(0))
            .mesh()
            .raw_cubes()
            .unwrap()
            .geometry()
            .indices()
            .is_empty()
    );
    let installed = scene.advance(&display, frame, budget()).unwrap();
    assert_eq!(
        (
            installed.prepared,
            installed.installed,
            installed.uploaded_bytes
        ),
        (1, 1, 0)
    );
    assert!(scene.world.get_entity(entity).is_err());
    assert!(scene.assets.get(&handle).is_some());
    assert_eq!(scene.assets.len(), 1);
    assert_eq!(scene.scene.stats().visible_meshes, 0);
    assert_eq!(scene.scene.stats().retired, 1);
    assert_eq!(scene.scene.stats().asset_bytes, bytes);
    assert_eq!(
        scene.advance(&display, frame, budget()).unwrap(),
        SceneProgress::default()
    );
    let reclaimed = scene
        .advance(
            &display,
            frame,
            SceneBudget {
                removals: 1,
                ..SceneBudget::default()
            },
        )
        .unwrap();
    assert_eq!(reclaimed.removed, 1);
    assert_eq!(scene.assets.len(), 0);
    assert_eq!(
        (scene.scene.stats().meshes, scene.scene.stats().asset_bytes),
        (0, 0)
    );
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}

// 列版本前进保留旧实体而生成上下文变化立即撤下旧实体。
#[test]
fn column_advances_keep_entities_and_context_changes_retire_them_immediately() {
    let fixture = Fixture::new();
    let view = fixture.view(8, 1, 1);
    let mut display = fixture.display(&view, &[key(0)]);
    let mut scene = SceneFixture::new(&display, 1);
    let frame = Frame::from(key(0));
    scene.advance(&display, frame, budget()).unwrap();
    let entity = scene.entity(key(0));
    let handle = scene.handle(entity);
    let old_record = record(&display, key(0)).clone();
    let newer_columns = fixture.view(12, 2, 1);
    assert!(
        !old_record
            .mesh()
            .sources()
            .matches(|key| newer_columns.snapshot(key))
    );
    assert_eq!(
        old_record
            .mesh()
            .sources()
            .context_status(|key| newer_columns.snapshot(key)),
        ContextStatus::Compatible
    );
    display
        .set_targets(
            DisplayGroupId(0),
            key(0),
            &[key(0)],
            Arc::clone(&newer_columns),
        )
        .unwrap();

    scene
        .advance(&display, frame, SceneBudget::default())
        .unwrap();

    assert_eq!(scene.entity(key(0)), entity);
    assert_eq!(record(&display, key(0)).ticket(), old_record.ticket());
    assert_eq!(scene.scene.stats().retired, 0);
    let new_generation = fixture.view(12, 3, 2);
    assert_eq!(
        old_record
            .mesh()
            .sources()
            .context_status(|key| new_generation.snapshot(key)),
        ContextStatus::Changed
    );
    display
        .set_targets(
            DisplayGroupId(0),
            key(0),
            &[key(0)],
            Arc::clone(&new_generation),
        )
        .unwrap();

    let progress = scene
        .advance(&display, frame, SceneBudget::default())
        .unwrap();

    assert_eq!(progress, SceneProgress::default());
    assert!(scene.world.get_entity(entity).is_err());
    assert!(scene.assets.get(&handle).is_some());
    assert_eq!(scene.scene.stats().visible_meshes, 0);
    assert_eq!(scene.scene.stats().retired, 1);
}

// scene 全扫复核自己仍持有的旧 manifest，CPU 已安装新结果后旧实体仍须及时失效。
#[test]
fn scene_rechecks_retained_sources_after_cpu_record_has_advanced() {
    let fixture = Fixture::new();
    let first = fixture.view(8, 1, 1);
    let mut display = fixture.display(&first, &[key(0)]);
    let mut scene = SceneFixture::new(&display, 1);
    let frame = Frame::from(key(0));
    scene.advance(&display, frame, budget()).unwrap();
    let entity = scene.entity(key(0));
    let first_ticket = record(&display, key(0)).ticket();
    let next = fixture.view(12, 2, 1);
    display
        .apply_view_changes(
            DisplayGroupId(0),
            &next,
            &ViewChangeScope::Keys([key(0)].into()),
        )
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while record(&display, key(0)).ticket() == first_ticket {
        display
            .advance(DisplayBudget {
                results: 8,
                requests: 8,
            })
            .unwrap();
        assert!(Instant::now() < deadline);
        thread::yield_now();
    }
    let redefined = fixture.view(12, 3, 2);
    display
        .apply_view_changes(DisplayGroupId(0), &redefined, &ViewChangeScope::Reset)
        .unwrap();
    assert!(matches!(display.displayed(key(0)), Lookup::NotResident));
    scene
        .advance(&display, frame, SceneBudget::default())
        .unwrap();
    assert!(scene.world.get_entity(entity).is_err());
    assert_eq!(scene.scene.stats().visible_meshes, 0);
    assert_eq!(scene.scene.stats().retired, 1);
}

// 场景票号生命周期归属原显示实例，同一世界运行的其他实例访问会报告 WrongDisplay 并保持已有场景。
#[test]
fn scene_rejects_another_display_instance_in_the_same_world_run() {
    let fixture = Fixture::new();
    let view = fixture.view(8, 1, 1);
    let display = fixture.display(&view, &[key(0)]);
    let other = NaturalDisplay::new(run(), Arc::clone(&fixture.pool), display_limits());
    let mut scene = SceneFixture::new(&display, 1);
    let frame = Frame::from(key(0));
    scene.advance(&display, frame, budget()).unwrap();
    let entity = scene.entity(key(0));
    let stats = scene.scene.stats();

    let result = scene.advance(&other, frame, SceneBudget::default());

    assert_eq!(result, Err(SceneError::WrongDisplay));
    assert_eq!(scene.scene.stats(), stats);
    assert!(scene.world.get_entity(entity).is_ok());
    assert_eq!(scene.assets.len(), 1);
}

// 单资产槽替换先撤旧再按预算回收且不会永久等待双份容量。
#[test]
fn single_asset_slot_replacement_retires_then_reclaims_before_installing() {
    for mode in MODES {
        let fixture = Fixture::new();
        let view = fixture.view(8, 1, 1);
        let mut display = fixture.display_mode(&view, &[key(0)], mode);
        let frame = Frame::from(key(0));
        let mut scene = SceneFixture::new(&display, 1);
        scene.advance(&display, frame, budget()).unwrap();
        let old_entity = scene.entity(key(0));
        let old_mesh = scene.handle(old_entity);
        let old_material = scene
            .world
            .get::<MeshMaterial3d<TerrainMaterial>>(old_entity)
            .unwrap()
            .0
            .clone();
        let updated = fixture.view(12, 2, 1);
        display
            .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&updated))
            .unwrap();
        await_meshes(&mut display, &[key(0)]);
        let new_bytes = upload_bytes(&display, key(0));
        let waiting = scene.advance(&display, frame, budget()).unwrap();
        assert_eq!((waiting.prepared, waiting.installed), (1, 0));
        assert!(scene.world.get_entity(old_entity).is_err());
        assert!(scene.scene.stats().pending);
        assert_eq!(
            (
                scene.scene.stats().visible_meshes,
                scene.scene.stats().meshes,
                scene.scene.stats().retired
            ),
            (0, 1, 1)
        );
        for _ in 0..3 {
            assert_eq!(
                scene.advance(&display, frame, budget()).unwrap(),
                SceneProgress::default()
            );
        }
        let installed = scene
            .advance(
                &display,
                frame,
                SceneBudget {
                    removals: 1,
                    ..budget()
                },
            )
            .unwrap();
        assert_eq!(
            (installed.prepared, installed.removed, installed.installed),
            (0, 1, 1)
        );
        assert!(!scene.scene.stats().pending);
        assert_eq!(scene.scene.stats().asset_bytes, new_bytes);
        assert!(scene.assets.get(&old_mesh).is_none());
        assert!(scene.materials.get(&old_material).is_none());
        assert_eq!(
            (
                scene.assets.len(),
                scene.materials.len(),
                scene.buffers.len(),
                scene.images.len()
            ),
            (1, 1, 4, 1)
        );
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}

// 字节容量只够一组时也能回收同key旧组后安装而不要求双份字节。
#[test]
fn single_group_byte_capacity_reclaims_the_old_group_before_installing() {
    for mode in [MODES[0], MODES[1]] {
        let fixture = Fixture::new();
        let view = fixture.view(8, 1, 1);
        let mut display = fixture.display_mode(&view, &[key(0)], mode);
        let bytes = upload_bytes(&display, key(0));
        let mut scene = SceneFixture::new(&display, 2);
        scene.scene = NaturalScene::new(
            &display,
            ShadingMode::Geometry,
            SceneLimits {
                max_meshes: count(2),
                max_asset_bytes: count(bytes),
            },
        );
        let frame = Frame::from(key(0));
        scene.advance(&display, frame, budget()).unwrap();
        let old_entity = scene.entity(key(0));
        let old = scene.handle(old_entity);
        let updated = fixture.view(12, 2, 1);
        display
            .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&updated))
            .unwrap();
        await_meshes(&mut display, &[key(0)]);
        assert_eq!(upload_bytes(&display, key(0)), bytes);
        let waiting = scene.advance(&display, frame, budget()).unwrap();
        assert_eq!((waiting.prepared, waiting.installed), (1, 0));
        assert!(scene.scene.stats().pending);
        assert_eq!(scene.scene.stats().asset_bytes, bytes);
        let installed = scene
            .advance(
                &display,
                frame,
                SceneBudget {
                    removals: 1,
                    ..budget()
                },
            )
            .unwrap();
        assert_eq!(
            (installed.prepared, installed.removed, installed.installed),
            (0, 1, 1)
        );
        assert_eq!(scene.scene.stats().asset_bytes, bytes);
        assert!(scene.assets.get(&old).is_none());
        assert_eq!(scene.scene.stats().meshes, 1);
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}

// 已撤旧的替换pending取消后整组资源及共享来源都能回收。
#[test]
fn cancelled_pending_replacement_reclaims_asset_groups_and_shared_sources() {
    let fixture = Fixture::new();
    let view = fixture.view(8, 1, 1);
    let mut display = fixture.display(&view, &[key(0)]);
    let frame = Frame::from(key(0));
    let mut scene = SceneFixture::new(&display, 1);
    scene.advance(&display, frame, budget()).unwrap();
    let updated = fixture.view(12, 2, 1);
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&updated))
        .unwrap();
    await_meshes(&mut display, &[key(0)]);
    scene.advance(&display, frame, budget()).unwrap();
    assert!(scene.scene.stats().pending);
    display.remove_group(DisplayGroupId(0)).unwrap();
    scene
        .advance(
            &display,
            frame,
            SceneBudget {
                removals: 1,
                ..SceneBudget::default()
            },
        )
        .unwrap();
    assert!(!scene.scene.stats().pending);
    assert_eq!(
        (
            scene.assets.len(),
            scene.materials.len(),
            scene.buffers.len(),
            scene.images.len()
        ),
        (0, 0, 0, 0)
    );
    assert_eq!(
        (
            scene.resources.content_count(),
            scene.resources.asset_bytes()
        ),
        (0, 0)
    );
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}

// 换参考系存在不可表达区域时不提交任何部分重定位。
#[test]
fn failed_reanchoring_preserves_all_entity_transforms() {
    let fixture = Fixture::new();
    let view = fixture.view(8, 1, 1);
    let display = fixture.display(&view, &[key(0), key(1)]);
    let before_frame = Frame::from(key(0));
    let invalid_frame = Frame::from(key((1_i64 << 26) + 1));
    for round in 0..64 {
        let mut scene = SceneFixture::new(&display, 2);
        scene.advance(&display, before_frame, budget()).unwrap();
        let entities = [scene.entity(key(0)), scene.entity(key(1))];
        let before =
            entities.map(|entity| scene.world.get::<Transform>(entity).unwrap().translation);
        let result = scene.advance(&display, invalid_frame, SceneBudget::default());
        assert_eq!(
            result,
            Err(SceneError::Space(space::SpaceError::LocalOutOfRange))
        );
        scene
            .advance(&display, before_frame, SceneBudget::default())
            .unwrap();
        for (entity, position) in entities.into_iter().zip(before) {
            assert_eq!(
                scene.world.get::<Transform>(entity).unwrap().translation,
                position,
                "第 {round} 次目录排列在失败后留下了部分新参考系变换"
            );
        }
    }
}
