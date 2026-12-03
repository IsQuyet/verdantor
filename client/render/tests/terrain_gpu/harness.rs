use std::{
    collections::HashMap,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use bevy::{
    app::{App, PluginGroup, PluginsState},
    asset::{Assets, Handle, RenderAssetUsages},
    camera::{Camera, Camera3d, OrthographicProjection, Projection, RenderTarget, ScalingMode},
    core_pipeline::tonemapping::{DebandDither, Tonemapping},
    ecs::{entity::Entity, prelude::Resource, system::ResMut},
    image::Image,
    math::{Vec2, Vec3},
    prelude::{ClearColor, DefaultPlugins, Msaa, Transform},
    render::{
        RenderApp, RenderPlugin,
        pipelined_rendering::PipelinedRenderingPlugin,
        render_resource::{CachedPipelineState, PipelineCache, TextureFormat},
        renderer::RenderDevice,
        view::screenshot::{Screenshot, ScreenshotCaptured},
    },
    transform::components::GlobalTransform,
    window::{ExitCondition, WindowPlugin},
    winit::WinitPlugin,
};
use mesh::NaturalMethod;
use rayon::ThreadPoolBuilder;
use render::{ContentGpuLimits, NaturalScene, SceneLimits, ShadingMode, TerrainResources};
use space::{ChunkKey, Frame};
use terrain_display::{DisplayGroupId, DisplayLimits, DisplayTicket, NaturalDisplay, NaturalView};

use super::view::{
    advance_scene, await_display, display_record, make_active_materials_unlit, nonzero,
    scene_budget, test_run,
};

pub(super) const WIDTH: u32 = 128;
pub(super) const HEIGHT: u32 = 128;
pub(super) const GPU_WAIT: Duration = Duration::from_secs(45);
pub(super) const TEST_MESH_BUDGET: usize = 128 * 1024 * 1024;

#[derive(Resource, Default)]
struct CapturedFrames(HashMap<u64, Result<CpuImage, String>>);

#[derive(Debug, Clone)]
pub(super) struct CpuImage {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) pixels: Vec<u8>,
}

impl CpuImage {
    pub(super) fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
        let index = (usize::try_from(y).unwrap() * usize::try_from(self.width).unwrap()
            + usize::try_from(x).unwrap())
            * 4;
        self.pixels[index..index + 4].try_into().unwrap()
    }
}

#[derive(Clone, Copy)]
pub(super) struct Pixel {
    pub(super) x: u32,
    pub(super) y: u32,
}

pub(super) struct GpuHarness {
    pub(super) app: App,
    target: Handle<Image>,
    pub(super) camera: Entity,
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
    pub(super) fn new() -> Self {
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
                max_prepared_bytes: nonzero(TEST_MESH_BUDGET),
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

    pub(super) fn set_camera(&mut self, position: Vec3, target: Vec3) {
        self.set_camera_with_up(position, target, Vec3::Z);
    }

    pub(super) fn set_camera_with_up(&mut self, position: Vec3, target: Vec3, up: Vec3) {
        self.app
            .world_mut()
            .entity_mut(self.camera)
            .insert(Transform::from_translation(position).looking_at(target, up));
    }

    pub(super) fn render_updates(&mut self, count: usize) {
        for _ in 0..count {
            self.app.update();
            self.assert_no_pipeline_errors();
        }
    }

    pub(super) fn projected_pixel(&mut self, world_position: Vec3) -> Pixel {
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

    pub(super) fn capture_when(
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

    pub(super) fn install_view(
        &mut self,
        root: ChunkKey,
        view: &Arc<replica::ConfirmedView>,
    ) -> DisplayTicket {
        {
            let mut display = self.app.world_mut().resource_mut::<NaturalDisplay>();
            display
                .set_targets(DisplayGroupId(0), root, &[root], Arc::clone(view))
                .unwrap_or_else(|error| panic!("设置真实确认显示目标失败：{error}"));
        }
        await_display(&mut self.app, root, view);
        let ticket = display_record(&self.app, root).ticket();
        let deadline = Instant::now() + GPU_WAIT;
        let progress = loop {
            let progress = advance_scene(&mut self.app, Frame::from(root), scene_budget());
            if progress.installed != 0 {
                break progress;
            }
            let stats = self.app.world().resource::<NaturalScene>().stats();
            assert!(
                Instant::now() < deadline,
                "自然场景打包或安装超时：{stats:?}"
            );
            thread::sleep(Duration::from_millis(1));
        };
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

    pub(super) fn assert_no_pipeline_errors(&self) {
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

pub(super) fn find_pixel(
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
