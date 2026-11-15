//! 通过真实确认副本与后台自然网格，验证标准场景实体和资源的有界生命周期。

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
use bevy_math::Vec3;
use bevy_mesh::{Mesh, Mesh3d};
use bevy_pbr::{MeshMaterial3d, StandardMaterial};
use bevy_transform::components::Transform;
use content::{CompiledContent, ContentChunk, PackSource, compile};
use mesh::NaturalMethod;
use net::{
    BatchChange, BatchId, BatchManifest, ChunkResult, ServerControl, SessionId, SubscriptionId,
};
use rayon::{ThreadPool, ThreadPoolBuilder};
use render::{
    DisplayBudget, DisplayLimits, DisplayRecord, DisplayTarget, NaturalChunk, NaturalDisplay,
    NaturalScene, SceneBudget, SceneError, SceneLimits, SceneProgress, SceneStats,
    chunk_translation, prepare_natural_mesh,
};
use replica::{ConfirmedView, Replica, ReplicaLimits};
use space::{ChunkKey, Frame, SpaceId};
use voxel::{ChunkData, Lookup, NaturalSample, VoxelSample};
use world_state::{
    ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, ContextStatus, GenerationId, RunEpoch,
    WorldId, WorldRun,
};

#[test]
fn 切换方式立即撤下旧实体并丢弃旧方式的准备结果() {
    let fixture = Fixture::new();
    let view = fixture.view(8, 1, 1);
    let roots = [key(0), key(1)];
    let mut display = fixture.display(&view, &roots);
    let mut scene = SceneFixture::new(&display, 2);
    let frame = Frame::from(key(0));
    let required = upload_bytes(&display, key(0));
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
    assert_eq!(first.installed, 1);
    assert!(scene.scene.stats().pending);
    let old_entity = scene.entity(key(0));
    let old_handle = scene.handle(old_entity);
    display.set_method(NaturalMethod::MarchingCubes).unwrap();
    scene
        .advance(&display, frame, SceneBudget::default())
        .unwrap();
    let stats = scene.scene.stats();
    assert_eq!(stats.visible_meshes, 0);
    assert_eq!(stats.retired, 1);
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
    assert_eq!((installed.removed, installed.installed), (1, 2));
    assert_eq!(scene.scene.stats().visible_meshes, 2);
    assert!(scene.assets.get(&old_handle).is_none());
    for root in roots {
        let current = record(&display, root);
        assert_eq!(current.mesh().method(), NaturalMethod::MarchingCubes);
        let vertices = current.mesh().geometry().vertices().len();
        let entity = scene.entity(root);
        let handle = scene.handle(entity);
        assert_eq!(
            scene.assets.get(&handle).unwrap().count_vertices(),
            vertices
        );
    }
    assert!(display.shutdown().wait().unwrap().fault.is_none());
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
    }
}

fn target(key: ChunkKey, view: &Arc<ConfirmedView>) -> DisplayTarget {
    DisplayTarget {
        key,
        view: Arc::clone(view),
    }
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
            r#"{"format_version":1,"id":"test","dependencies":[]}"#,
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
                    BatchManifest::new(batch, BatchChange::Snapshot { at }, keys.clone()).unwrap(),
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
            )
            .unwrap();
            replica
                .receive_chunk(ChunkResult { batch, snapshot }, now)
                .unwrap();
        }
        let candidate = replica.prepare(now).unwrap().unwrap();
        replica.adopt(candidate, now).unwrap();
        Arc::clone(replica.confirmed())
    }

    fn display(&self, view: &Arc<ConfirmedView>, roots: &[ChunkKey]) -> NaturalDisplay {
        let mut display = NaturalDisplay::new(run(), Arc::clone(&self.pool), display_limits());
        let targets: Vec<_> = roots.iter().map(|&key| target(key, view)).collect();
        display.set_targets(roots[0], &targets).unwrap();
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

fn upload_bytes(display: &NaturalDisplay, key: ChunkKey) -> usize {
    let asset = prepare_natural_mesh(record(display, key).mesh().geometry()).unwrap();
    asset.mesh().get_vertex_buffer_size()
        + asset.mesh().get_index_buffer_bytes().map_or(0, <[u8]>::len)
}

struct SceneFixture {
    scene: NaturalScene<StandardMaterial>,
    assets: Assets<Mesh>,
    world: World,
}

impl SceneFixture {
    fn new(display: &NaturalDisplay, max_meshes: usize) -> Self {
        Self {
            scene: NaturalScene::new(
                display,
                Handle::<StandardMaterial>::default(),
                SceneLimits {
                    max_meshes: count(max_meshes),
                    max_mesh_bytes: count(16_000_000),
                },
            ),
            assets: Assets::<Mesh>::default(),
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
            &mut self.assets,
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

#[test]
fn 换参考系只更新标准实体变换而不改变票号和网格资源() {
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
    assert_eq!(
        scene
            .world
            .get::<MeshMaterial3d<StandardMaterial>>(entity)
            .unwrap()
            .0,
        Handle::<StandardMaterial>::default()
    );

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
}

#[test]
fn 同区域新几何复用实体和资源句柄并移除旧包围盒() {
    let fixture = Fixture::new();
    let view = fixture.view(8, 1, 1);
    let mut display = fixture.display(&view, &[key(0)]);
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
    let changed = fixture.view(12, 2, 1);
    display
        .set_targets(key(0), &[target(key(0), &changed)])
        .unwrap();
    await_meshes(&mut display, &[key(0)]);

    let progress = scene.advance(&display, frame, budget()).unwrap();

    assert_ne!(record(&display, key(0)).ticket(), ticket);
    assert_eq!((progress.prepared, progress.installed), (1, 1));
    assert_eq!(scene.entity(key(0)), entity);
    assert_eq!(scene.handle(entity), handle);
    assert_eq!(scene.assets.len(), 1);
    assert!(scene.world.get::<Aabb>(entity).is_none());
    assert_ne!(
        scene
            .assets
            .get(&handle)
            .unwrap()
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .unwrap(),
        &old_positions
    );
}

#[test]
fn 撤销目标立即撤实体但资源计入待回收容量直到显式释放() {
    let fixture = Fixture::new();
    let view = fixture.view(8, 1, 1);
    let mut display = fixture.display(&view, &[key(0)]);
    let mut scene = SceneFixture::new(&display, 1);
    let frame = Frame::from(key(0));
    scene.advance(&display, frame, budget()).unwrap();
    let entity = scene.entity(key(0));
    let handle = scene.handle(entity);
    let bytes = scene.scene.stats().mesh_bytes;
    assert!(bytes > 0);
    display.set_targets(key(0), &[]).unwrap();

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
            mesh_bytes: bytes,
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
        (scene.scene.stats().meshes, scene.scene.stats().mesh_bytes),
        (0, 0)
    );
    assert_eq!(scene.scene.stats().retired, 0);
}

#[test]
fn 单资源槽阻塞只准备一次且撤实体后仍须回收才能继续() {
    let fixture = Fixture::new();
    let view = fixture.view(8, 1, 1);
    let mut display = fixture.display(&view, &[key(0), key(1)]);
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
        .set_targets(key(1), &[target(key(1), &view)])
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
}

#[test]
fn 上传额度不足的目标不逐帧重算而在额度增大后继续() {
    let fixture = Fixture::new();
    let view = fixture.view(8, 1, 1);
    let display = fixture.display(&view, &[key(0)]);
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
    assert_eq!(scene.scene.stats().blocked, 0);
    assert_eq!(scene.assets.len(), 1);
}

#[test]
fn 当帧剩余额度不足的单个准备结果跨帧采用而不重新准备() {
    let fixture = Fixture::new();
    let view = fixture.view(8, 1, 1);
    let display = fixture.display(&view, &[key(0), key(1)]);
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
}

#[test]
fn 列版本前进保留旧实体而生成上下文变化立即撤下旧实体() {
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
        .set_targets(key(0), &[target(key(0), &newer_columns)])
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
        .set_targets(key(0), &[target(key(0), &new_generation)])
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

#[test]
fn 同一世界运行的另一个显示实例不能复用场景票号生命周期() {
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

#[test]
fn 换参考系存在不可表达区域时不提交任何部分重定位() {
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
