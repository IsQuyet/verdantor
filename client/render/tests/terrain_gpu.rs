//! 通过真实确认邻域、正式自然场景与离屏 GPU 回读验收内容材质像素。

mod support;
mod terrain_retirement;

use std::{
    collections::HashMap,
    num::{NonZeroU16, NonZeroU64, NonZeroUsize},
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use bevy::{
    app::{App, PluginGroup, PluginsState},
    asset::{Assets, Handle, RenderAssetUsages},
    camera::{Camera, Camera3d, OrthographicProjection, Projection, RenderTarget, ScalingMode},
    core_pipeline::tonemapping::{DebandDither, Tonemapping},
    ecs::{
        entity::Entity,
        prelude::{Commands, Resource},
        system::{ResMut, SystemState},
    },
    image::Image,
    math::{Vec2, Vec3},
    mesh::{Mesh, Mesh3d},
    pbr::MeshMaterial3d,
    prelude::{ClearColor, DefaultPlugins, Msaa, Transform},
    render::{
        RenderApp, RenderPlugin,
        pipelined_rendering::PipelinedRenderingPlugin,
        render_resource::{CachedPipelineState, PipelineCache, TextureFormat},
        renderer::RenderDevice,
        storage::ShaderBuffer,
        view::screenshot::{Screenshot, ScreenshotCaptured},
    },
    transform::components::GlobalTransform,
    window::{ExitCondition, WindowPlugin},
    winit::WinitPlugin,
};
use content::{CompiledContent, ContentChunk, PackSource, compile};
use mesh::NaturalMethod;
use net::{
    BatchChange, BatchId, BatchManifest, ChunkResult, ServerControl, SessionId, SubscriptionId,
};
use rayon::ThreadPoolBuilder;
use render::{
    ContentGpuLimits, DisplayBudget, DisplayGroupId, DisplayLimits, DisplayRecord, NaturalChunk,
    NaturalDisplay, NaturalScene, NaturalView, SceneAssets, SceneBudget, SceneLimits, ShadingMode,
    TerrainMaterial, TerrainResources, chunk_translation,
};
use replica::{Replica, ReplicaLimits};
use space::{CHUNK_EDGE, ChunkKey, Frame, SpaceId};
use uuid::Uuid;
use voxel::{BlockId, ChunkData, Lookup, NaturalId, NaturalSample, VoxelSample};
use world_state::{
    ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, GenerationId, RunEpoch, WorldId, WorldRun,
};

use support::{approval, column_changes};

const WIDTH: u32 = 128;
const HEIGHT: u32 = 128;
const GPU_WAIT: Duration = Duration::from_secs(45);
const TEST_MESH_BUDGET: usize = 128 * 1024 * 1024;

#[derive(Resource, Default)]
struct CapturedFrames(HashMap<u64, Result<CpuImage, String>>);

#[derive(Debug, Clone)]
struct CpuImage {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

impl CpuImage {
    fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
        let index = (usize::try_from(y).unwrap() * usize::try_from(self.width).unwrap()
            + usize::try_from(x).unwrap())
            * 4;
        self.pixels[index..index + 4].try_into().unwrap()
    }
}

#[derive(Clone, Copy)]
struct Pixel {
    x: u32,
    y: u32,
}

struct GpuHarness {
    app: App,
    target: Handle<Image>,
    camera: Entity,
    next_capture: u64,
}

fn create_camera(app: &mut App) -> (Handle<Image>, Entity) {
    let mut target_image =
        Image::new_target_texture(WIDTH, HEIGHT, TextureFormat::Rgba8UnormSrgb, None);
    target_image.asset_usage = RenderAssetUsages::RENDER_WORLD;
    let target = app
        .world_mut()
        .resource_mut::<Assets<Image>>()
        .add(target_image);
    let camera = app
        .world_mut()
        .spawn((
            Camera3d::default(),
            Camera::default(),
            RenderTarget::Image(target.clone().into()),
            Projection::Orthographic(OrthographicProjection {
                scaling_mode: ScalingMode::Fixed {
                    width: 16.0,
                    height: 16.0,
                },
                ..OrthographicProjection::default_3d()
            }),
            Tonemapping::None,
            DebandDither::Disabled,
            Msaa::Off,
            Transform::from_xyz(8.0, 10.0, 8.0).looking_at(Vec3::new(8.0, 4.0, 8.0), Vec3::Z),
        ))
        .id();
    (target, camera)
}

fn initialize_app() -> App {
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin {
                primary_window: None,
                exit_condition: ExitCondition::DontExit,
                ..Default::default()
            })
            .set(RenderPlugin {
                synchronous_pipeline_compilation: true,
                ..Default::default()
            })
            .disable::<WinitPlugin>()
            .disable::<PipelinedRenderingPlugin>(),
    );
    app.add_plugins(render::TerrainPlugin);

    let plugin_deadline = Instant::now() + GPU_WAIT;
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
        assert!(
            Instant::now() < plugin_deadline,
            "Bevy 0.20.1 GPU 插件未在 45 秒内进入 Ready"
        );
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(
        app.plugins_state(),
        PluginsState::Ready,
        "Bevy 插件未处于可 finish 的 Ready 状态"
    );
    app.finish();
    app.cleanup();
    assert!(
        app.get_sub_app(RenderApp).is_some(),
        "没有建立 RenderApp，无法执行实际 GPU 材质验收"
    );
    app
}

impl GpuHarness {
    fn new() -> Self {
        let mut app = initialize_app();

        let device_limits = app.world().resource::<RenderDevice>().limits();
        let gpu_limits =
            ContentGpuLimits::new(nonzero(256 * 1024 * 1024), nonzero(4), &device_limits)
                .unwrap_or_else(|error| panic!("当前 GPU 不满足自然材质实际绑定限制：{error}"));
        let run = test_run();
        let mut display = NaturalDisplay::new(
            run,
            Arc::new(ThreadPoolBuilder::new().num_threads(2).build().unwrap()),
            DisplayLimits {
                max_targets: nonzero(1),
                max_in_flight: nonzero(2),
                max_input_bytes: nonzero(128 * 1024 * 1024),
                max_meshes: nonzero(4),
                max_mesh_bytes: nonzero(TEST_MESH_BUDGET),
                max_build_bytes: nonzero(TEST_MESH_BUDGET),
            },
        );
        display
            .set_mode(NaturalView::Surface(NaturalMethod::SurfaceNets))
            .unwrap();
        let scene = NaturalScene::new(
            &display,
            ShadingMode::Content,
            SceneLimits {
                max_meshes: nonzero(4),
                max_asset_bytes: nonzero(TEST_MESH_BUDGET),
            },
        );
        app.world_mut().insert_resource(display);
        app.world_mut().insert_resource(scene);
        app.world_mut()
            .insert_resource(TerrainResources::new(gpu_limits));
        app.world_mut().insert_resource(CapturedFrames::default());
        app.world_mut()
            .insert_resource(ClearColor(bevy::color::Color::BLACK));

        let (target, camera) = create_camera(&mut app);

        Self {
            app,
            target,
            camera,
            next_capture: 1,
        }
    }

    fn set_camera(&mut self, position: Vec3, target: Vec3) {
        self.set_camera_with_up(position, target, Vec3::Z);
    }

    fn set_camera_with_up(&mut self, position: Vec3, target: Vec3, up: Vec3) {
        self.app
            .world_mut()
            .entity_mut(self.camera)
            .insert(Transform::from_translation(position).looking_at(target, up));
    }

    fn render_updates(&mut self, count: usize) {
        for _ in 0..count {
            self.app.update();
            self.assert_no_pipeline_errors();
        }
    }

    fn projected_pixel(&mut self, world_position: Vec3) -> Pixel {
        let (camera, transform) = {
            let world = self.app.world_mut();
            let mut query = world.query::<(&Camera, &GlobalTransform)>();
            let (camera, transform) = query.iter(world).next().expect("离屏相机必须仍存在");
            (camera.clone(), *transform)
        };
        let viewport = camera
            .world_to_viewport(&transform, world_position)
            .unwrap_or_else(|error| panic!("实际相机投影无法定位样本点：{error}"));
        let pixels = viewport
            .clamp(
                Vec2::ZERO,
                Vec2::new(
                    f32::from(u16::try_from(WIDTH - 1).unwrap()),
                    f32::from(u16::try_from(HEIGHT - 1).unwrap()),
                ),
            )
            .as_uvec2();
        Pixel {
            x: pixels.x,
            y: pixels.y,
        }
    }

    fn capture_when(
        &mut self,
        label: &str,
        mut matches: impl FnMut(&CpuImage) -> bool,
    ) -> CpuImage {
        let deadline = Instant::now() + GPU_WAIT;
        let mut completed = 0;
        loop {
            let capture_id = self.next_capture;
            self.next_capture = self.next_capture.checked_add(1).expect("截图序号耗尽");
            self.app
                .world_mut()
                .spawn(Screenshot::image(self.target.clone()))
                .observe(
                    move |event: bevy::ecs::observer::On<ScreenshotCaptured>,
                          mut frames: ResMut<CapturedFrames>| {
                        let image = &event.image;
                        let result =
                            if image.texture_descriptor.format != TextureFormat::Rgba8UnormSrgb {
                                Err(format!(
                                    "ScreenshotCaptured 返回了非 RGBA8 sRGB 格式：{:?}",
                                    image.texture_descriptor.format
                                ))
                            } else if let Some(pixels) = &image.data {
                                Ok(CpuImage {
                                    width: image.width(),
                                    height: image.height(),
                                    pixels: pixels.clone(),
                                })
                            } else {
                                Err("ScreenshotCaptured 没有 CPU 像素数据".to_owned())
                            };
                        frames.0.insert(capture_id, result);
                    },
                );

            let image = loop {
                self.app.update();
                self.assert_no_pipeline_errors();
                if let Some(result) = self
                    .app
                    .world_mut()
                    .resource_mut::<CapturedFrames>()
                    .0
                    .remove(&capture_id)
                {
                    break result.unwrap_or_else(|error| panic!("{label}：{error}"));
                }
                assert!(
                    Instant::now() < deadline,
                    "{label} 的 Screenshot::image GPU 回读在 45 秒内未完成"
                );
                thread::sleep(Duration::from_millis(1));
            };
            assert_eq!(
                (image.width, image.height),
                (WIDTH, HEIGHT),
                "{label} 的截图尺寸不符合离屏目标"
            );
            assert_eq!(
                image.pixels.len(),
                usize::try_from(WIDTH * HEIGHT * 4).unwrap(),
                "{label} 的回读像素长度不完整"
            );
            completed += 1;
            if matches(&image) {
                return image;
            }
            assert!(
                Instant::now() < deadline,
                "{label} 在 45 秒内没有得到满足像素条件的有效画面，已完成 {completed} 次回读，最后尺寸 {}×{}",
                image.width,
                image.height
            );
        }
    }

    fn install_view(
        &mut self,
        root: ChunkKey,
        view: &Arc<replica::ConfirmedView>,
    ) -> render::DisplayTicket {
        {
            let mut display = self.app.world_mut().resource_mut::<NaturalDisplay>();
            display
                .set_targets(DisplayGroupId(0), root, &[root], Arc::clone(view))
                .unwrap_or_else(|error| panic!("设置真实确认显示目标失败：{error}"));
        }
        await_display(&mut self.app, root, view);
        let ticket = display_record(&self.app, root).ticket();
        let progress = advance_scene(&mut self.app, Frame::from(root), scene_budget());
        assert_eq!(progress.installed, 1, "自然场景必须安装当前 CPU 网格");
        assert_eq!(
            self.app
                .world()
                .resource::<NaturalScene>()
                .stats()
                .visible_meshes,
            1,
            "自然场景必须保留一个真实可渲染实体"
        );
        make_active_materials_unlit(&mut self.app);
        self.render_updates(3);
        ticket
    }

    fn assert_no_pipeline_errors(&self) {
        let render_app = self
            .app
            .get_sub_app(RenderApp)
            .expect("离屏 GPU 测试必须持有 RenderApp");
        let Some(cache) = render_app.world().get_resource::<PipelineCache>() else {
            panic!("RenderApp 尚未建立 PipelineCache，不能确认材质 Shader 已准备");
        };
        let errors = cache
            .pipelines()
            .filter_map(|pipeline| match &pipeline.state {
                CachedPipelineState::Err(error) => {
                    Some(format!("{:?}: {error}", pipeline.descriptor))
                }
                CachedPipelineState::Queued
                | CachedPipelineState::Creating(_)
                | CachedPipelineState::Ok(_) => None,
            })
            .collect::<Vec<_>>();
        assert!(
            errors.is_empty(),
            "Bevy GPU 管线或 Shader 编译失败：{errors:#?}"
        );
    }
}

#[derive(Clone, Copy)]
enum Plane {
    PositiveY,
    PositiveX,
    NegativeY,
}

impl Plane {
    const fn axis(self) -> usize {
        match self {
            Self::PositiveX => 0,
            Self::PositiveY | Self::NegativeY => 1,
        }
    }

    const fn positive(self) -> bool {
        !matches!(self, Self::NegativeY)
    }
}

#[derive(Clone, Copy)]
enum InsideMaterials {
    One(NaturalId),
    ByWorldX([NaturalId; 3]),
}

impl InsideMaterials {
    fn at(self, relative: [i32; 3]) -> NaturalId {
        match self {
            Self::One(material) => material,
            Self::ByWorldX([a, b, c]) => match relative[0].rem_euclid(8) {
                0 => a,
                1 => b,
                _ => c,
            },
        }
    }
}

#[derive(Clone, Copy)]
struct ConfirmedField<'a> {
    plane: Plane,
    materials: InsideMaterials,
    cube_cells: &'a [([u8; 3], BlockId)],
}

fn nonzero(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).unwrap()
}

fn test_run() -> WorldRun {
    WorldRun {
        world: WorldId::new(Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    }
}

fn key(coords: [i64; 3]) -> ChunkKey {
    ChunkKey::new(SpaceId(1), coords).unwrap()
}

fn scene_budget() -> SceneBudget {
    SceneBudget {
        updates: 8,
        upload_bytes: usize::MAX,
        removals: 8,
    }
}

fn await_display(app: &mut App, root: ChunkKey, view: &Arc<replica::ConfirmedView>) {
    let deadline = Instant::now() + GPU_WAIT;
    loop {
        {
            let mut display = app.world_mut().resource_mut::<NaturalDisplay>();
            display
                .advance(DisplayBudget {
                    results: 8,
                    requests: 8,
                })
                .unwrap_or_else(|error| panic!("推进 CPU 自然网格失败：{error}"));
            if let Lookup::Known(record) = display.displayed(root)
                && record
                    .mesh()
                    .sources()
                    .matches(|source| view.snapshot(source))
            {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "45 秒内未从完整 27 Chunk 确认邻域得到 SurfaceNets 结果，issue={:?}, stats={:?}",
                display.issue(root),
                display.stats()
            );
        }
        thread::sleep(Duration::from_millis(1));
    }
}

fn display_record(app: &App, root: ChunkKey) -> &DisplayRecord {
    let Lookup::Known(record) = app.world().resource::<NaturalDisplay>().displayed(root) else {
        panic!("确认输入已经完成 CPU 网格构建");
    };
    record
}

fn advance_scene(app: &mut App, frame: Frame, budget: SceneBudget) -> render::SceneProgress {
    let world = app.world_mut();
    let mut state = SystemState::<(
        Commands,
        ResMut<NaturalDisplay>,
        ResMut<NaturalScene>,
        ResMut<TerrainResources>,
        ResMut<Assets<Mesh>>,
        ResMut<Assets<TerrainMaterial>>,
        ResMut<Assets<ShaderBuffer>>,
        ResMut<Assets<Image>>,
    )>::new(world);
    let result = {
        let (
            mut commands,
            display,
            mut scene,
            mut resources,
            mut meshes,
            mut materials,
            mut buffers,
            mut images,
        ) = state
            .get_mut(world)
            .unwrap_or_else(|error| panic!("自然场景 SystemParam 无法取得：{error}"));
        scene.advance(
            &display,
            frame,
            &mut SceneAssets {
                meshes: &mut meshes,
                materials: &mut materials,
                buffers: &mut buffers,
                images: &mut images,
            },
            &mut resources,
            &mut commands,
            budget,
        )
    };
    state.apply(world);
    result.unwrap_or_else(|error| panic!("自然场景 GPU 资产组推进失败：{error}"))
}

fn make_active_materials_unlit(app: &mut App) {
    let handles = {
        let world = app.world_mut();
        let mut query = world.query::<(&NaturalChunk, &MeshMaterial3d<TerrainMaterial>)>();
        query
            .iter(world)
            .map(|(_, material)| material.0.clone())
            .collect::<Vec<_>>()
    };
    let world = app.world_mut();
    let mut materials = world.resource_mut::<Assets<TerrainMaterial>>();
    for handle in handles {
        let needs_update = materials
            .get(&handle)
            .is_some_and(|material| !material.base.unlit);
        if needs_update {
            materials
                .get_mut(&handle)
                .expect("自然场景实体必须引用已安装材质")
                .base
                .unlit = true;
        }
    }
}

fn active_assets(app: &mut App, root: ChunkKey) -> (Entity, Handle<Mesh>, Handle<TerrainMaterial>) {
    let world = app.world_mut();
    let mut query = world.query::<(
        Entity,
        &NaturalChunk,
        &Mesh3d,
        &MeshMaterial3d<TerrainMaterial>,
    )>();
    query
        .iter(world)
        .find_map(|(entity, chunk, mesh, material)| {
            (chunk.0 == root).then(|| (entity, mesh.0.clone(), material.0.clone()))
        })
        .expect("指定 root 必须有真实 NaturalChunk、Mesh3d 和 TerrainMaterial")
}

fn confirmed_view(
    root: ChunkKey,
    content: &Arc<CompiledContent>,
    generation: u8,
    sequence: u64,
    plane: Plane,
    materials: InsideMaterials,
    cube_cells: &[([u8; 3], BlockId)],
) -> Arc<replica::ConfirmedView> {
    let mut keys = Vec::with_capacity(27);
    for z in -1..=1 {
        for y in -1..=1 {
            for x in -1..=1 {
                keys.push(root.checked_offset([x, y, z]).unwrap());
            }
        }
    }
    let subscription = SubscriptionId::new(SessionId::new(Uuid::from_u128(2)), NonZeroU64::MIN);
    let batch = BatchId::new(
        subscription,
        NonZeroU64::new(sequence).expect("快照提交序号必须非零"),
    );
    let mut replica = Replica::new(
        test_run(),
        Arc::clone(content),
        subscription,
        ReplicaLimits {
            pending_batches: nonzero(2),
            chunks_per_batch: nonzero(27),
            staged_chunks: nonzero(27),
            staged_bytes: nonzero(128 * 1024 * 1024),
            rebuild_bytes: nonzero(128 * 1024 * 1024),
            confirmed_chunks: nonzero(27),
            confirmed_bytes: nonzero(128 * 1024 * 1024),
            max_wait: GPU_WAIT,
        },
    );
    let now = Instant::now();
    let commit = CommitPoint::new(test_run(), CommitSeq::new(sequence));
    replica
        .receive_control(
            ServerControl::Manifest(
                BatchManifest::new(
                    batch,
                    BatchChange::Snapshot { at: commit },
                    approval(subscription, root),
                    keys.clone(),
                )
                .unwrap(),
            ),
            now,
        )
        .unwrap();

    let field = ConfirmedField {
        plane,
        materials,
        cube_cells,
    };
    for chunk_key in keys.iter().copied() {
        let snapshot = confirmed_snapshot(root, chunk_key, generation, sequence, content, field);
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

    let candidate = replica.prepare(now).unwrap().expect("27 块快照必须完整");
    replica.adopt(candidate, now).unwrap();
    let confirmed = Arc::clone(replica.confirmed());
    assert!(
        keys.iter()
            .all(|&chunk_key| matches!(confirmed.snapshot(chunk_key), Lookup::Known(_))),
        "曲面自然邻域的 27 块都必须来自已确认快照，Unknown 不能补空气"
    );
    confirmed
}

fn confirmed_snapshot(
    root: ChunkKey,
    chunk_key: ChunkKey,
    generation: u8,
    sequence: u64,
    content: &Arc<CompiledContent>,
    field: ConfirmedField<'_>,
) -> ChunkSnapshot {
    let chunk_origin: [i32; 3] = std::array::from_fn(|axis| {
        i32::try_from(chunk_key.coords()[axis] - root.coords()[axis]).unwrap()
            * i32::try_from(CHUNK_EDGE).unwrap()
    });
    let data = ChunkData::from_fn(|index| {
        let local = index.coords().map(i32::from);
        let relative = std::array::from_fn(|axis| chunk_origin[axis] + local[axis]);
        let signed_distance = 2 * relative[field.plane.axis()] + 1 - 2 * 8;
        let raw_density = if field.plane.positive() {
            128 + 32 * signed_distance
        } else {
            128 - 32 * signed_distance
        };
        let density = u8::try_from(raw_density.clamp(0, 255)).unwrap();
        let inside_material = field.materials.at(relative);
        let block = if chunk_key == root {
            field
                .cube_cells
                .iter()
                .find_map(|&(cell, block)| {
                    (cell == local.map(|value| u8::try_from(value).unwrap())).then_some(block)
                })
                .unwrap_or(BlockId(0))
        } else {
            BlockId(0)
        };
        VoxelSample {
            natural: NaturalSample::from_density(
                density,
                NonZeroU16::new(inside_material.0).expect("自然材料字段不能使用空气编号"),
            ),
            block,
            ..VoxelSample::AIR
        }
    });
    let mut generation_bytes = vec![generation];
    for coord in chunk_key.coords() {
        generation_bytes.extend_from_slice(&coord.to_le_bytes());
    }
    ChunkSnapshot::new(
        chunk_key,
        GenerationId::from_hash(blake3::hash(&generation_bytes)),
        ContentChunk::new(Arc::clone(content), data).unwrap(),
        if chunk_key == root {
            [
                ColumnVersion::from_commit(CommitSeq::new(sequence)),
                ColumnVersion::BASELINE,
                ColumnVersion::BASELINE,
            ]
        } else {
            [ColumnVersion::BASELINE; 3]
        },
        if chunk_key == root {
            CommitPoint::new(test_run(), CommitSeq::new(sequence))
        } else {
            CommitPoint::baseline(test_run())
        },
        column_changes(if chunk_key == root {
            [
                ColumnVersion::from_commit(CommitSeq::new(sequence)),
                ColumnVersion::BASELINE,
                ColumnVersion::BASELINE,
            ]
        } else {
            [ColumnVersion::BASELINE; 3]
        }),
    )
    .unwrap()
}

fn texture_definition(id: &str, size: [u16; 2], color: [u8; 4]) -> serde_json::Value {
    serde_json::json!({
        "operation": "define",
        "id": id,
        "definition": {
            "kind": "texture",
            "source": {"kind": "solid", "size": size, "color": color}
        }
    })
}

fn surface_definition(id: &str, texture: &str) -> serde_json::Value {
    serde_json::json!({
        "operation": "define",
        "id": id,
        "definition": {"kind": "surface", "albedo": texture}
    })
}

fn natural_definition(
    id: &str,
    sides: &str,
    top: Option<&str>,
    bottom: Option<&str>,
    cells: u32,
) -> serde_json::Value {
    let mut appearance = serde_json::json!({
        "sides": sides,
        "period": {"cells": cells, "repeats": 1},
        "projection_sharpness": 4.0
    });
    if let Some(top) = top {
        appearance["top"] = serde_json::Value::String(top.to_owned());
    }
    if let Some(bottom) = bottom {
        appearance["bottom"] = serde_json::Value::String(bottom.to_owned());
    }
    serde_json::json!({
        "operation": "define",
        "id": id,
        "definition": {"kind": "natural", "appearance": appearance}
    })
}

fn compile_content(definitions: &[serde_json::Value]) -> Arc<CompiledContent> {
    let definition_text = serde_json::to_string(definitions).unwrap();
    let source = PackSource::parse(
        r#"{"format_version":4,"id":"test","dependencies":[]}"#,
        &definition_text,
    )
    .unwrap();
    Arc::new(compile(&[source]).unwrap())
}

fn tri_material_content(hard_ab: bool) -> Arc<CompiledContent> {
    let mut definitions = vec![
        natural_definition("test:c", "test:blue_surface", None, None, 32),
        texture_definition("test:red_texture", [3, 5], [255, 0, 0, 255]),
        surface_definition("test:green_surface", "test:green_texture"),
        natural_definition("test:a", "test:red_surface", None, None, 32),
        texture_definition("test:blue_texture", [1, 1], [0, 0, 255, 255]),
        surface_definition("test:red_surface", "test:red_texture"),
        natural_definition("test:b", "test:green_surface", None, None, 32),
        texture_definition("test:green_texture", [7, 2], [0, 255, 0, 255]),
        surface_definition("test:blue_surface", "test:blue_texture"),
    ];
    if hard_ab {
        definitions.push(serde_json::json!({
            "operation": "define",
            "id": "test:ab_hard",
            "definition": {
                "kind": "transition",
                "materials": ["test:a", "test:b"],
                "mode": "hard"
            }
        }));
    }
    compile_content(&definitions)
}

fn face_material_content() -> Arc<CompiledContent> {
    compile_content(&[
        natural_definition(
            "test:a",
            "test:red_surface",
            Some("test:green_surface"),
            Some("test:blue_surface"),
            32,
        ),
        texture_definition("test:blue_texture", [1, 1], [0, 0, 255, 255]),
        surface_definition("test:red_surface", "test:red_texture"),
        texture_definition("test:green_texture", [7, 2], [0, 255, 0, 255]),
        surface_definition("test:blue_surface", "test:blue_texture"),
        texture_definition("test:red_texture", [3, 5], [255, 0, 0, 255]),
        surface_definition("test:green_surface", "test:green_texture"),
    ])
}

fn cube_face_content() -> (Arc<CompiledContent>, BlockId) {
    let faces = [
        ("nx", [210, 32, 180, 255]),
        ("px", [240, 20, 20, 255]),
        ("ny", [240, 180, 24, 255]),
        ("py", [32, 64, 240, 255]),
        ("nz", [24, 210, 72, 255]),
        ("pz", [24, 190, 210, 255]),
    ];
    let mut definitions = Vec::with_capacity(13);
    for (face, color) in faces {
        definitions.push(texture_definition(
            &format!("test:texture_{face}"),
            [1, 1],
            color,
        ));
        definitions.push(surface_definition(
            &format!("test:surface_{face}"),
            &format!("test:texture_{face}"),
        ));
    }
    definitions.push(natural_definition(
        "test:rock",
        "test:surface_py",
        None,
        None,
        32,
    ));
    let face_names = faces.map(|(face, _)| format!("test:surface_{face}"));
    definitions.push(serde_json::json!({
        "operation":"define",
        "id":"test:cube",
        "definition":{
            "kind":"cube",
            "faces":face_names,
            "period":{"cells":7,"repeats":1}
        }
    }));
    let content = compile_content(&definitions);
    let block = content.block_id("test:cube").unwrap();
    (content, block)
}

fn cube_checker_content() -> (Arc<CompiledContent>, BlockId) {
    let content = compile_content(&[
        serde_json::json!({
            "operation":"define",
            "id":"test:checker_texture",
            "definition":{
                "kind":"texture",
                "source":{
                    "kind":"checker",
                    "size":[8,8],
                    "cell_size":2,
                    "colors":[[16,32,240,255],[250,220,8,255]]
                }
            }
        }),
        surface_definition("test:checker_surface", "test:checker_texture"),
        natural_definition("test:rock", "test:checker_surface", None, None, 32),
        serde_json::json!({
            "operation":"define",
            "id":"test:cube",
            "definition":{
                "kind":"cube",
                "faces":vec!["test:checker_surface"; 6],
                "period":{"cells":2,"repeats":1}
            }
        }),
    ]);
    let block = content.block_id("test:cube").unwrap();
    (content, block)
}

fn checker_content() -> Arc<CompiledContent> {
    compile_content(&[
        natural_definition("test:rock", "test:checker_surface", None, None, 7),
        surface_definition("test:checker_surface", "test:checker_texture"),
        serde_json::json!({
            "operation": "define",
            "id": "test:checker_texture",
            "definition": {
                "kind": "texture",
                "source": {
                    "kind": "checker",
                    "size": [14, 14],
                    "cell_size": 2,
                    "colors": [[16, 32, 240, 255], [250, 220, 8, 255]]
                }
            }
        }),
    ])
}

fn assert_native_texture_mapping(
    content: &CompiledContent,
    natural_name: &str,
    surface_name: &str,
    texture_name: &str,
    size: [u32; 2],
    rgba: [u8; 4],
) {
    let natural = content.natural_id(natural_name).expect("typed NaturalId");
    let appearance = content
        .natural_appearance(natural)
        .expect("natural appearance");
    let surface_id = content.surface_id(surface_name).expect("typed SurfaceId");
    assert_eq!(appearance.sides(), surface_id);
    let surface = content.surface(surface_id).expect("surface lookup");
    let texture_id = content.texture_id(texture_name).expect("typed TextureId");
    assert_eq!(surface.albedo(), texture_id);
    let texture = content.texture(texture_id).expect("texture lookup");
    let array = &content.texture_arrays()[texture.array().index()];
    assert_eq!([array.width(), array.height()], size);
    let layer = &array.layers()[usize::try_from(texture.layer()).unwrap()];
    assert!(
        layer
            .mips()
            .iter()
            .all(|mip| { mip.rgba().chunks_exact(4).all(|pixel| pixel == rgba) }),
        "{texture_name} 的原生 mip 颜色应由实际 TextureId→数组层引用"
    );
}

fn assert_tri_texture_mappings(content: &CompiledContent) {
    assert_native_texture_mapping(
        content,
        "test:a",
        "test:red_surface",
        "test:red_texture",
        [3, 5],
        [255, 0, 0, 255],
    );
    assert_native_texture_mapping(
        content,
        "test:b",
        "test:green_surface",
        "test:green_texture",
        [7, 2],
        [0, 255, 0, 255],
    );
    assert_native_texture_mapping(
        content,
        "test:c",
        "test:blue_surface",
        "test:blue_texture",
        [1, 1],
        [0, 0, 255, 255],
    );
}

fn tri_materials(content: &CompiledContent) -> [NaturalId; 3] {
    [
        content.natural_id("test:a").unwrap(),
        content.natural_id("test:b").unwrap(),
        content.natural_id("test:c").unwrap(),
    ]
}

fn find_pixel(
    image: &CpuImage,
    center: Pixel,
    radius: i32,
    condition: impl Fn([u8; 4]) -> bool,
) -> Option<[u8; 4]> {
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            let x = i64::from(center.x) + i64::from(dx);
            let y = i64::from(center.y) + i64::from(dy);
            if x < 0 || y < 0 || x >= i64::from(image.width) || y >= i64::from(image.height) {
                continue;
            }
            let pixel = image.pixel(u32::try_from(x).unwrap(), u32::try_from(y).unwrap());
            if condition(pixel) {
                return Some(pixel);
            }
        }
    }
    None
}

fn run_blend_acceptance(harness: &mut GpuHarness, root: ChunkKey) {
    let smooth_content = tri_material_content(false);
    assert_tri_texture_mappings(&smooth_content);
    let smooth_view = confirmed_view(
        root,
        &smooth_content,
        1,
        1,
        Plane::PositiveY,
        InsideMaterials::ByWorldX(tri_materials(&smooth_content)),
        &[],
    );
    harness.install_view(root, &smooth_view);
    harness.set_camera(Vec3::new(8.0, 10.0, 8.0), Vec3::new(8.0, 4.0, 8.0));
    harness.render_updates(2);
    let blend_point = harness.projected_pixel(Vec3::new(1.0, 4.0, 8.0));
    let smooth = harness.capture_when("Smooth 三材料像素混合", |image| {
        find_pixel(image, blend_point, 2, |[red, green, blue, _]| {
            red > 24 && green > 24 && blue > 24
        })
        .is_some()
    });
    let smooth_rgb = find_pixel(&smooth, blend_point, 2, |[red, green, blue, _]| {
        red > 24 && green > 24 && blue > 24
    })
    .expect("Smooth 像素必须同时包含 A/B/C 三个正颜色分量");
    assert!(
        smooth_rgb[0] > 24 && smooth_rgb[1] > 24 && smooth_rgb[2] > 24,
        "Smooth 混合必须在同一实际像素包含红绿蓝正权重：{smooth_rgb:?}"
    );

    let hard_content = tri_material_content(true);
    assert_tri_texture_mappings(&hard_content);
    let hard_view = confirmed_view(
        root,
        &hard_content,
        2,
        2,
        Plane::PositiveY,
        InsideMaterials::ByWorldX(tri_materials(&hard_content)),
        &[],
    );
    harness.install_view(root, &hard_view);
    harness.set_camera(Vec3::new(8.0, 10.0, 8.0), Vec3::new(8.0, 4.0, 8.0));
    harness.render_updates(2);
    let hard_point = harness.projected_pixel(Vec3::new(1.0, 4.0, 8.0));
    let hard = harness.capture_when("Hard(A,B) 独立竞争像素", |image| {
        find_pixel(image, hard_point, 2, |[red, green, blue, _]| {
            red <= 8 && green > 24 && blue > 24
        })
        .is_some()
    });
    let hard_rgb = find_pixel(&hard, hard_point, 2, |[red, green, blue, _]| {
        red <= 8 && green > 24 && blue > 24
    })
    .expect("Hard(A,B) 必须消除红色 A，同时保留绿色 B 与蓝色 C");
    assert!(
        hard_rgb[0] <= 8 && hard_rgb[1] > 24 && hard_rgb[2] > 24,
        "Hard(A,B) 竞争结果不符合实际像素预期：{hard_rgb:?}"
    );
}

fn run_face_orientation_acceptance(harness: &mut GpuHarness, root: ChunkKey) {
    let content = face_material_content();
    let material = content.natural_id("test:a").unwrap();
    for (generation, sequence, plane, camera, point, channel) in [
        (
            3,
            3,
            Plane::PositiveY,
            (Vec3::new(8.0, 10.0, 8.0), Vec3::new(8.0, 4.0, 8.0)),
            Vec3::new(8.0, 4.0, 8.0),
            1,
        ),
        (
            4,
            4,
            Plane::PositiveX,
            (Vec3::new(10.0, 8.0, 8.0), Vec3::new(4.0, 8.0, 8.0)),
            Vec3::new(4.0, 8.0, 8.0),
            0,
        ),
        (
            5,
            5,
            Plane::NegativeY,
            (Vec3::new(8.0, -2.25, 8.0), Vec3::new(8.0, 3.75, 8.0)),
            Vec3::new(8.0, 3.75, 8.0),
            2,
        ),
    ] {
        let view = confirmed_view(
            root,
            &content,
            generation,
            sequence,
            plane,
            InsideMaterials::One(material),
            &[],
        );
        harness.install_view(root, &view);
        harness.set_camera(camera.0, camera.1);
        harness.render_updates(2);
        let pixel = harness.projected_pixel(point);
        let image = harness.capture_when("自然表面朝向贴图", |image| {
            find_pixel(image, pixel, 1, |rgba| {
                rgba[channel] > 180
                    && (0..3)
                        .filter(|&component| component != channel)
                        .all(|component| rgba[component] < 64)
            })
            .is_some()
        });
        let rgba = find_pixel(&image, pixel, 1, |rgba| {
            rgba[channel] > 180
                && (0..3)
                    .filter(|&component| component != channel)
                    .all(|component| rgba[component] < 64)
        })
        .expect("自然材质像素应由 +Y top、侧面 sides、-Y bottom 选择");
        assert!(
            rgba[channel] > 180,
            "表面朝向选择了错误颜色：channel={channel}, rgba={rgba:?}"
        );
    }
}

fn projected_roi(harness: &mut GpuHarness, offset_x: f32) -> (u32, u32, u32, u32) {
    let corners = [
        Vec3::new(3.0 + offset_x, 4.0, 3.0),
        Vec3::new(3.0 + offset_x, 4.0, 13.0),
        Vec3::new(13.0 + offset_x, 4.0, 3.0),
        Vec3::new(13.0 + offset_x, 4.0, 13.0),
    ]
    .map(|position| harness.projected_pixel(position));
    let min_x = corners.iter().map(|pixel| pixel.x).min().unwrap() + 1;
    let max_x = corners.iter().map(|pixel| pixel.x).max().unwrap() - 1;
    let min_y = corners.iter().map(|pixel| pixel.y).min().unwrap() + 1;
    let max_y = corners.iter().map(|pixel| pixel.y).max().unwrap() - 1;
    (min_x, min_y, max_x, max_y)
}

fn images_match_roi(a: &CpuImage, b: &CpuImage, roi: (u32, u32, u32, u32), tolerance: u8) -> bool {
    if (a.width, a.height) != (b.width, b.height) {
        return false;
    }
    let (min_x, min_y, max_x, max_y) = roi;
    (min_y..=max_y).all(|y| {
        (min_x..=max_x).all(|x| {
            let left = a.pixel(x, y);
            let right = b.pixel(x, y);
            (0..3).all(|channel| left[channel].abs_diff(right[channel]) <= tolerance)
        })
    })
}

fn checker_pixels(harness: &mut GpuHarness, x_offset: f32) -> [Pixel; 2] {
    let first = harness.projected_pixel(Vec3::new(2.125 + x_offset, 4.0, 8.125));
    let second = harness.projected_pixel(Vec3::new(2.625 + x_offset, 4.0, 8.125));
    [first, second]
}

fn checker_is_nonuniform(image: &CpuImage, samples: [Pixel; 2]) -> bool {
    let a = image.pixel(samples[0].x, samples[0].y);
    let b = image.pixel(samples[1].x, samples[1].y);
    (0..3)
        .map(|channel| a[channel].abs_diff(b[channel]))
        .max()
        .unwrap_or(0)
        > 60
}

struct CheckerReference {
    image: CpuImage,
    roi: (u32, u32, u32, u32),
    ticket: render::DisplayTicket,
    entity: Entity,
    mesh: Handle<Mesh>,
    material: Handle<TerrainMaterial>,
}

fn run_checker_reference_acceptance(harness: &mut GpuHarness, root: ChunkKey) {
    let content = checker_content();
    let material = content.natural_id("test:rock").unwrap();
    let origin_view = confirmed_view(
        root,
        &content,
        6,
        6,
        Plane::PositiveY,
        InsideMaterials::One(material),
        &[],
    );
    harness.install_view(root, &origin_view);
    harness.set_camera(Vec3::new(8.0, 10.0, 8.0), Vec3::new(8.0, 4.0, 8.0));
    harness.render_updates(2);
    let origin_pixels = checker_pixels(harness, 0.0);
    let image = harness.capture_when("原点 checker 参考图案", |image| {
        checker_is_nonuniform(image, origin_pixels)
    });
    assert!(
        checker_is_nonuniform(&image, origin_pixels),
        "周期 7 的 Checker 必须在原点图像中保留非均匀像素"
    );
    let (entity, mesh, material_handle) = active_assets(&mut harness.app, root);
    let reference = CheckerReference {
        image,
        roi: projected_roi(harness, 0.0),
        ticket: display_record(&harness.app, root).ticket(),
        entity,
        mesh,
        material: material_handle,
    };
    assert_checker_reanchor(harness, root, &reference);
    assert_far_checker(harness, &content, material, &reference);
}

fn assert_checker_reanchor(harness: &mut GpuHarness, root: ChunkKey, reference: &CheckerReference) {
    let adjacent = root.checked_offset([1, 0, 0]).unwrap();
    let progress = advance_scene(&mut harness.app, Frame::from(adjacent), scene_budget());
    assert_eq!(progress.installed, 0, "仅换锚点不能重新安装 CPU 网格");
    assert_eq!(
        display_record(&harness.app, root).ticket(),
        reference.ticket,
        "重锚到相邻 Chunk 不得重新生成 CPU 票号"
    );
    let (entity, mesh, material) = active_assets(&mut harness.app, root);
    assert_eq!(entity, reference.entity);
    assert_eq!(mesh, reference.mesh);
    assert_eq!(material, reference.material);
    let position = chunk_translation(Frame::from(adjacent), root).unwrap();
    assert_eq!(position, Vec3::new(-16.0, 0.0, 0.0));
    harness.set_camera(Vec3::new(-8.0, 10.0, 8.0), Vec3::new(-8.0, 4.0, 8.0));
    harness.render_updates(2);
    let pixels = checker_pixels(harness, -16.0);
    let image = harness.capture_when("相邻 Chunk 锚点 checker 图案", |image| {
        images_match_roi(&reference.image, image, reference.roi, 2)
            && checker_is_nonuniform(image, pixels)
    });
    assert!(
        images_match_roi(&reference.image, &image, reference.roi, 2),
        "相机与 Frame 同量移动后内部 Checker 像素应保持，允许每通道至多 2/255"
    );
}

fn assert_far_checker(
    harness: &mut GpuHarness,
    content: &Arc<CompiledContent>,
    material: NaturalId,
    reference: &CheckerReference,
) {
    let far_root = key([7 * (1_i64 << 50), 0, 0]);
    let far_view = confirmed_view(
        far_root,
        content,
        7,
        7,
        Plane::PositiveY,
        InsideMaterials::One(material),
        &[],
    );
    harness.install_view(far_root, &far_view);
    assert!(
        harness.app.world().get_entity(reference.entity).is_err(),
        "切换远处 root 必须撤销旧 NaturalChunk 实体"
    );
    assert!(
        harness
            .app
            .world()
            .resource::<Assets<Mesh>>()
            .get(&reference.mesh)
            .is_none(),
        "切换远处 root 后旧 Mesh 资产必须由场景预算实际回收"
    );
    assert!(
        harness
            .app
            .world()
            .resource::<Assets<TerrainMaterial>>()
            .get(&reference.material)
            .is_none(),
        "切换远处 root 后旧材质资产必须由场景预算实际回收"
    );
    assert_eq!(
        harness
            .app
            .world()
            .resource::<NaturalScene>()
            .stats()
            .retired,
        0,
        "远处新组安装后旧组必须已回收，不依赖全局当前注册表解释"
    );
    harness.set_camera(Vec3::new(8.0, 10.0, 8.0), Vec3::new(8.0, 4.0, 8.0));
    harness.render_updates(2);
    let pixels = checker_pixels(harness, 0.0);
    let image = harness.capture_when("远坐标 checker 参考图案", |image| {
        images_match_roi(&reference.image, image, reference.roi, 2)
            && checker_is_nonuniform(image, pixels)
    });
    assert!(
        images_match_roi(&reference.image, &image, reference.roi, 2),
        "root.x=7*(1<<50) 时内部 Checker 必须保持原点图案，允许每通道至多 2/255"
    );
    assert!(
        checker_is_nonuniform(&image, pixels),
        "远坐标的周期 7 Checker 不得塌成常色"
    );
}

fn cube_pixel_matches(pixel: [u8; 4], expected: [u8; 3]) -> bool {
    pixel[..3]
        .iter()
        .zip(expected)
        .all(|(&actual, expected)| actual.abs_diff(expected) <= 8)
}

fn assert_cube_face_pixels(
    harness: &mut GpuHarness,
    face: &str,
    camera: Vec3,
    target: Vec3,
    sample: Vec3,
    up: Vec3,
    expected: [u8; 3],
) {
    harness.set_camera_with_up(camera, target, up);
    harness.render_updates(2);
    let pixel = harness.projected_pixel(sample);
    let image = harness.capture_when(face, |image| {
        find_pixel(image, pixel, 1, |actual| {
            cube_pixel_matches(actual, expected)
        })
        .is_some()
    });
    let actual = find_pixel(&image, pixel, 1, |actual| {
        cube_pixel_matches(actual, expected)
    })
    .unwrap_or_else(|| panic!("{face} Cube 面没有使用预期逐面 Surface，期望 {expected:?}"));
    assert!(cube_pixel_matches(actual, expected));
}

fn run_cube_face_acceptance(harness: &mut GpuHarness, root: ChunkKey) {
    let (content, cube) = cube_face_content();
    let natural = content.natural_id("test:rock").unwrap();
    let cell = [8, 12, 8];
    let view = confirmed_view(
        root,
        &content,
        8,
        8,
        Plane::PositiveY,
        InsideMaterials::One(natural),
        &[(cell, cube)],
    );
    harness.install_view(root, &view);
    let center = Vec3::new(4.25, 6.25, 4.25);
    assert_cube_face_pixels(
        harness,
        "Cube 正Y面",
        Vec3::new(4.25, 12.0, 4.25),
        Vec3::new(4.25, 6.5, 4.25),
        Vec3::new(4.25, 6.5, 4.25),
        Vec3::Z,
        [32, 64, 240],
    );
    assert_cube_face_pixels(
        harness,
        "Cube 正X面",
        Vec3::new(10.0, center.y, center.z),
        Vec3::new(4.5, center.y, center.z),
        Vec3::new(4.5, center.y, center.z),
        Vec3::Z,
        [240, 20, 20],
    );
    assert_cube_face_pixels(
        harness,
        "Cube 负X面",
        Vec3::new(-1.0, center.y, center.z),
        Vec3::new(4.0, center.y, center.z),
        Vec3::new(4.0, center.y, center.z),
        Vec3::Z,
        [210, 32, 180],
    );
    assert_cube_face_pixels(
        harness,
        "Cube 负Z面",
        Vec3::new(center.x, center.y, -1.0),
        Vec3::new(center.x, center.y, 4.0),
        Vec3::new(center.x, center.y, 4.0),
        Vec3::Y,
        [24, 210, 72],
    );
    assert_cube_face_pixels(
        harness,
        "Cube 正Z面",
        Vec3::new(center.x, center.y, 10.0),
        Vec3::new(center.x, center.y, 4.5),
        Vec3::new(center.x, center.y, 4.5),
        Vec3::Y,
        [24, 190, 210],
    );

    let cell = [8, 4, 8];
    let underside = confirmed_view(
        root,
        &content,
        9,
        9,
        Plane::NegativeY,
        InsideMaterials::One(natural),
        &[(cell, cube)],
    );
    harness.install_view(root, &underside);
    assert_cube_face_pixels(
        harness,
        "Cube 负Y面",
        Vec3::new(4.25, -1.0, 4.25),
        Vec3::new(4.25, 2.0, 4.25),
        Vec3::new(4.25, 2.0, 4.25),
        Vec3::Z,
        [240, 180, 24],
    );
}

fn cube_checker_pixels(harness: &mut GpuHarness, frame_offset: f32) -> [Pixel; 2] {
    [
        harness.projected_pixel(Vec3::new(4.125 + frame_offset, 6.5, 4.125)),
        harness.projected_pixel(Vec3::new(4.375 + frame_offset, 6.5, 4.125)),
    ]
}

fn cube_checker_is_nonuniform(image: &CpuImage, pixels: [Pixel; 2]) -> bool {
    let first = image.pixel(pixels[0].x, pixels[0].y);
    let second = image.pixel(pixels[1].x, pixels[1].y);
    (0..3)
        .map(|channel| first[channel].abs_diff(second[channel]))
        .max()
        .unwrap_or(0)
        > 60
}

fn run_cube_period_acceptance(harness: &mut GpuHarness, root: ChunkKey) {
    let (content, cube) = cube_checker_content();
    let natural = content.natural_id("test:rock").unwrap();
    let cells = [
        ([8, 12, 8], cube),
        ([9, 12, 8], cube),
        ([8, 12, 9], cube),
        ([9, 12, 9], cube),
    ];
    let origin = confirmed_view(
        root,
        &content,
        10,
        10,
        Plane::PositiveY,
        InsideMaterials::One(natural),
        &cells,
    );
    harness.install_view(root, &origin);
    harness.set_camera_with_up(
        Vec3::new(4.25, 12.0, 4.25),
        Vec3::new(4.25, 6.5, 4.25),
        Vec3::Z,
    );
    harness.render_updates(2);
    let origin_pixels = cube_checker_pixels(harness, 0.0);
    let origin_image = harness.capture_when("Cube 合并矩形 checker 周期", |image| {
        cube_checker_is_nonuniform(image, origin_pixels)
    });
    assert!(
        cube_checker_is_nonuniform(&origin_image, origin_pixels),
        "Cube 面的完整纹理周期必须在合并矩形上重复显示"
    );

    // 远 root 的全局原点偏移是 32*7*2^50 格，严格为 period=2 的整数倍。
    let far_root = key([7 * (1_i64 << 50), 0, 0]);
    let far = confirmed_view(
        far_root,
        &content,
        11,
        11,
        Plane::PositiveY,
        InsideMaterials::One(natural),
        &cells,
    );
    harness.install_view(far_root, &far);
    harness.set_camera_with_up(
        Vec3::new(4.25, 12.0, 4.25),
        Vec3::new(4.25, 6.5, 4.25),
        Vec3::Z,
    );
    harness.render_updates(2);
    let far_pixels = cube_checker_pixels(harness, 0.0);
    let far_image = harness.capture_when("远坐标 Cube checker 周期", |image| {
        cube_checker_is_nonuniform(image, far_pixels) && image.pixels == origin_image.pixels
    });
    assert_eq!(far_image.pixels, origin_image.pixels);
    assert!(cube_checker_is_nonuniform(&far_image, far_pixels));
}

fn template_content() -> Arc<CompiledContent> {
    compile_content(&[
        texture_definition("test:template_texture", [1, 1], [240, 20, 20, 255]),
        surface_definition("test:template_surface", "test:template_texture"),
        natural_definition("test:rock", "test:template_surface", None, None, 32),
        serde_json::json!({
            "operation":"define",
            "id":"test:frame_shape",
            "definition":{
                "kind":"shape",
                "boxes":[
                    {"min":[0.0,0.0,0.4375],"max":[0.125,1.0,0.5625]},
                    {"min":[0.875,0.0,0.4375],"max":[1.0,1.0,0.5625]},
                    {"min":[0.0,0.0,0.4375],"max":[1.0,0.125,0.5625]},
                    {"min":[0.0,0.875,0.4375],"max":[1.0,1.0,0.5625]}
                ]
            }
        }),
        serde_json::json!({
            "operation":"define",
            "id":"test:frame",
            "definition":{
                "kind":"template",
                "shape":"test:frame_shape",
                "faces":vec!["test:template_surface";6],
                "period":{"cells":1,"repeats":1},
                "rotations":["r0","r90","r180","r270"],
                "coexistence":{"natural":true,"liquid":true}
            }
        }),
    ])
}

fn run_template_opening_acceptance(harness: &mut GpuHarness, root: ChunkKey) {
    let content = template_content();
    let natural = content.natural_id("test:rock").unwrap();
    harness
        .app
        .world_mut()
        .entity_mut(harness.camera)
        .insert(Projection::Orthographic(OrthographicProjection {
            scaling_mode: ScalingMode::Fixed {
                width: 4.0,
                height: 4.0,
            },
            ..OrthographicProjection::default_3d()
        }));
    for (serial, rotation, camera, target, beam) in [
        (
            12,
            content::QuarterTurn::R0,
            Vec3::new(4.25, 6.25, 10.0),
            Vec3::new(4.25, 6.25, 4.25),
            Vec3::new(4.46875, 6.25, 4.28125),
        ),
        (
            13,
            content::QuarterTurn::R90,
            Vec3::new(10.0, 6.25, 4.25),
            Vec3::new(4.25, 6.25, 4.25),
            Vec3::new(4.28125, 6.25, 4.46875),
        ),
    ] {
        let block = content
            .block_state_id(&content::BlockState {
                kind: content::StableName::new("test:frame").unwrap(),
                rotation,
            })
            .unwrap();
        let view = confirmed_view(
            root,
            &content,
            u8::try_from(serial).unwrap(),
            serial,
            Plane::PositiveY,
            InsideMaterials::One(natural),
            &[([8, 12, 8], block)],
        );
        harness.install_view(root, &view);
        harness.set_camera_with_up(camera, target, Vec3::Y);
        harness.render_updates(2);
        let beam_pixel = harness.projected_pixel(beam);
        let opening_pixel = harness.projected_pixel(target);
        let image = harness.capture_when("Template 窗框旋转后的实体与开口", |image| {
            cube_pixel_matches(image.pixel(beam_pixel.x, beam_pixel.y), [240, 20, 20])
                && image.pixel(opening_pixel.x, opening_pixel.y)[..3] == [0; 3]
        });
        assert!(cube_pixel_matches(
            image.pixel(beam_pixel.x, beam_pixel.y),
            [240, 20, 20]
        ));
        assert_eq!(image.pixel(opening_pixel.x, opening_pixel.y)[..3], [0; 3]);
    }
}

// 生产材质的离屏像素满足混合、面朝向、棋盘参照、Cube 面与周期以及旋转 Template 开口的验收条件。
#[test]
#[ignore = "需要实际 GPU，显式执行材质验收"]
fn production_voxel_materials_render_expected_pixels_offscreen() {
    let mut harness = GpuHarness::new();
    let root = key([0, 0, 0]);
    run_blend_acceptance(&mut harness, root);
    run_face_orientation_acceptance(&mut harness, root);
    run_checker_reference_acceptance(&mut harness, root);
    run_cube_face_acceptance(&mut harness, root);
    run_cube_period_acceptance(&mut harness, root);
    run_template_opening_acceptance(&mut harness, root);
}
