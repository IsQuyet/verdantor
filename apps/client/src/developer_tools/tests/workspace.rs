//! 直接驱动正式 UI 与 GPU 合成，不创建 OS 窗口、不请求前台，也不从图片读取性能数值。

use std::{
    path::Path,
    thread,
    time::{Duration, Instant},
};

use bevy::{
    app::PluginsState,
    camera::RenderTarget,
    core_pipeline::tonemapping::{DebandDither, Tonemapping},
    prelude::*,
    render::{
        RenderPlugin,
        render_resource::TextureFormat,
        view::screenshot::{Screenshot, ScreenshotCaptured},
    },
    window::{ExitCondition, PrimaryWindow, WindowResolution},
    winit::WinitPlugin,
};
use bevy_egui::{
    EguiContext, EguiFullOutput, EguiInput, EguiPostUpdateSet, EguiPreUpdateSet,
    PrimaryEguiContext, egui,
};

use super::super::{
    clock::FrameClock,
    model::{ContextFact, UiState},
    observation::{FrameObservations, collect_source_frame},
    state::{ToolTab, WorkspaceState},
    ui,
};
use crate::input::GameInputPolicy;

const TIMEOUT: Duration = Duration::from_secs(45);

#[derive(Default, Resource)]
struct InputStep {
    events: Vec<egui::Event>,
    keys: Vec<(KeyCode, bool)>,
    pointer: Option<bool>,
    look: Option<bool>,
    scale: f32,
}

#[derive(Default, Resource)]
struct UiObservation {
    labels: Vec<(String, egui::Rect)>,
    captured: Option<Image>,
}

struct WorkspaceFixture {
    app: App,
    target: Handle<Image>,
    window: Entity,
    game: Entity,
}

impl WorkspaceFixture {
    fn new() -> Self {
        let mut app = App::new();
        app.add_plugins(
            DefaultPlugins
                .set(bevy::app::TaskPoolPlugin {
                    task_pool_options: bevy::app::TaskPoolOptions::with_num_threads(
                        crate::config::ThreadBudget::from_parallelism(
                            thread::available_parallelism().unwrap(),
                        )
                        .bevy,
                    ),
                })
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        resolution: WindowResolution::new(1280, 720),
                        ..default()
                    }),
                    exit_condition: ExitCondition::DontExit,
                    ..default()
                })
                .set(RenderPlugin {
                    synchronous_pipeline_compilation: true,
                    ..default()
                })
                .disable::<WinitPlugin>(),
        );
        app.insert_resource(InputStep {
            scale: 1.0,
            ..default()
        })
        .init_resource::<UiObservation>()
        .init_resource::<FrameClock>()
        .init_resource::<FrameObservations>()
        .add_systems(First, |mut clock: ResMut<FrameClock>| {
            clock.begin_frame();
        })
        .add_systems(Last, collect_source_frame)
        .add_systems(
            PreUpdate,
            inject_input
                .after(EguiPreUpdateSet::ProcessInput)
                .before(EguiPreUpdateSet::BeginPass),
        )
        .add_systems(
            PostUpdate,
            observe_output.before(EguiPostUpdateSet::EndPass),
        );
        crate::input::install(&mut app);
        ui::install(&mut app, true);
        let target =
            app.world_mut()
                .resource_mut::<Assets<Image>>()
                .add(Image::new_target_texture(
                    1280,
                    720,
                    TextureFormat::Rgba8UnormSrgb,
                    None,
                ));
        let game = app
            .world_mut()
            .spawn((
                crate::camera::FlyCamera,
                Camera3d::default(),
                RenderTarget::Image(target.clone().into()),
                Camera {
                    clear_color: ClearColorConfig::Custom(Color::srgb(0.12, 0.32, 0.52)),
                    ..default()
                },
                Tonemapping::None,
                DebandDither::Disabled,
                Transform::from_xyz(3.0, 2.0, 3.0).looking_at(Vec3::ZERO, Vec3::Y),
            ))
            .id();
        app.add_systems(Startup, redirect_ui_target);
        app.insert_resource(UiImageTarget(target.clone()));
        let deadline = Instant::now() + TIMEOUT;
        while app.plugins_state() == PluginsState::Adding {
            bevy::tasks::tick_global_task_pools_on_main_thread();
            assert!(Instant::now() < deadline, "离屏 UI 设备初始化超时");
            thread::sleep(Duration::from_millis(1));
        }
        app.finish();
        app.cleanup();
        let window = app
            .world_mut()
            .query_filtered::<Entity, With<PrimaryWindow>>()
            .single(app.world())
            .unwrap();
        let mut fixture = Self {
            app,
            target,
            window,
            game,
        };
        fixture.settle();
        fixture
    }

    fn step(&mut self) {
        self.app.update();
        bevy::tasks::tick_global_task_pools_on_main_thread();
        thread::sleep(Duration::from_millis(2));
    }

    fn settle(&mut self) {
        for _ in 0..8 {
            self.step();
        }
    }

    fn label(&self, text: &str) -> egui::Rect {
        self.app
            .world()
            .resource::<UiObservation>()
            .labels
            .iter()
            .rev()
            .find_map(|(label, rect)| (label == text).then_some(*rect))
            .unwrap_or_else(|| panic!("当前正式 UI 未绘制标签 {text:?}"))
    }

    fn click_label(&mut self, label: &str) {
        self.click(self.label(label).center());
    }

    fn click(&mut self, position: egui::Pos2) {
        self.pointer(position, None);
        self.pointer(position, Some(true));
        self.pointer(position, Some(false));
        self.settle();
    }

    fn pointer(&mut self, position: egui::Pos2, pressed: Option<bool>) {
        let mut input = self.app.world_mut().resource_mut::<InputStep>();
        input.events.push(egui::Event::PointerMoved(position));
        if let Some(pressed) = pressed {
            input.events.push(egui::Event::PointerButton {
                pos: position,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            });
            input.pointer = Some(pressed);
        }
        self.step();
    }

    fn look(&mut self, position: egui::Pos2, pressed: bool) {
        let mut input = self.app.world_mut().resource_mut::<InputStep>();
        input.events.extend([
            egui::Event::PointerMoved(position),
            egui::Event::PointerButton {
                pos: position,
                button: egui::PointerButton::Secondary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            },
        ]);
        input.look = Some(pressed);
        self.step();
    }

    fn key(&mut self, key: KeyCode, egui_key: egui::Key) {
        for pressed in [true, false] {
            let mut input = self.app.world_mut().resource_mut::<InputStep>();
            input.keys.push((key, pressed));
            input.events.push(egui::Event::Key {
                key: egui_key,
                physical_key: Some(egui_key),
                pressed,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            });
            self.step();
        }
        self.settle();
    }

    fn capture(&mut self, path: &Path) -> Image {
        self.app
            .world_mut()
            .resource_mut::<UiObservation>()
            .captured = None;
        self.app
            .world_mut()
            .spawn(Screenshot::image(self.target.clone()))
            .observe(
                |event: On<ScreenshotCaptured>, mut observation: ResMut<UiObservation>| {
                    observation.captured = Some(event.image.clone());
                },
            );
        let deadline = Instant::now() + TIMEOUT;
        while self
            .app
            .world()
            .resource::<UiObservation>()
            .captured
            .is_none()
        {
            self.step();
            assert!(Instant::now() < deadline, "离屏 UI 图片 GPU 回读超时");
        }
        let image = self
            .app
            .world_mut()
            .resource_mut::<UiObservation>()
            .captured
            .take()
            .unwrap();
        crate::capture::save_png(&image, path).unwrap();
        println!("DEVTOOLS_UI_IMAGE {}", path.display());
        image
    }

    fn resize(&mut self, size: UVec2, scale: f32) {
        let mut window = self.app.world_mut().get_mut::<Window>(self.window).unwrap();
        window.resolution.set_scale_factor_override(Some(scale));
        window.resolution.set_physical_resolution(size.x, size.y);
        self.app.world_mut().resource_mut::<InputStep>().scale = scale;
        self.app
            .world_mut()
            .resource_mut::<Assets<Image>>()
            .get_mut(&self.target)
            .unwrap()
            .resize(bevy::render::render_resource::Extent3d {
                width: size.x,
                height: size.y,
                depth_or_array_layers: 1,
            });
        self.settle();
    }
}

#[derive(Resource)]
struct UiImageTarget(Handle<Image>);

fn redirect_ui_target(
    target: Res<UiImageTarget>,
    mut commands: Commands,
    cameras: Query<Entity, With<PrimaryEguiContext>>,
) {
    let target = target.into_inner();
    for camera in &cameras {
        commands
            .entity(camera)
            .insert(RenderTarget::Image(target.0.clone().into()));
    }
}

fn inject_input(
    mut pending: ResMut<InputStep>,
    mut inputs: Query<&mut EguiInput>,
    mut keys: ResMut<ButtonInput<KeyCode>>,
    mut buttons: ResMut<ButtonInput<MouseButton>>,
    windows: Query<&Window, With<PrimaryWindow>>,
) {
    for (key, pressed) in pending.keys.drain(..) {
        if pressed {
            keys.press(key);
        } else {
            keys.release(key);
        }
    }
    for (button, pressed) in [
        (MouseButton::Left, pending.pointer.take()),
        (MouseButton::Right, pending.look.take()),
    ] {
        if let Some(pressed) = pressed {
            if pressed {
                buttons.press(button);
            } else {
                buttons.release(button);
            }
        }
    }
    for mut input in &mut inputs {
        input.events.append(&mut pending.events);
        input
            .viewports
            .entry(egui::ViewportId::ROOT)
            .or_default()
            .native_pixels_per_point = Some(pending.scale);
        input.focused = windows.single().is_ok_and(|window| window.focused);
    }
}

fn observe_output(outputs: Query<&EguiFullOutput>, mut observation: ResMut<UiObservation>) {
    observation.labels.clear();
    for output in &outputs {
        if let Some(output) = output.as_ref() {
            for clipped in &output.shapes {
                collect_text(&clipped.shape, &mut observation.labels);
            }
        }
    }
}

fn collect_text(shape: &egui::epaint::Shape, labels: &mut Vec<(String, egui::Rect)>) {
    match shape {
        egui::epaint::Shape::Text(text) => {
            labels.push((text.galley.text().to_owned(), shape.visual_bounding_rect()));
        }
        egui::epaint::Shape::Vec(shapes) => {
            for shape in shapes {
                collect_text(shape, labels);
            }
        }
        _ => {}
    }
}

fn pixel(image: &Image, at: UVec2) -> &[u8] {
    assert_eq!(
        image.texture_descriptor.format,
        TextureFormat::Rgba8UnormSrgb
    );
    assert!(at.x < image.width() && at.y < image.height());
    let index = (usize::try_from(at.y).unwrap() * usize::try_from(image.width()).unwrap()
        + usize::try_from(at.x).unwrap())
        * 4;
    &image.data.as_ref().unwrap()[index..index + 4]
}

fn assert_source_presentation(fixture: &WorkspaceFixture, expected_ui: UiState) {
    let world = fixture.app.world();
    let stamp = world.resource::<FrameClock>().current().unwrap();
    let observation = world
        .resource::<FrameObservations>()
        .current(stamp)
        .unwrap();
    assert_eq!(observation.source.context.ui, expected_ui);
    assert!(
        observation.ui_work.is_some(),
        "工作区正常与提前返回都必须记录实际工作"
    );
    let ContextFact::Value(window_context) = observation.source.context.window else {
        panic!("测试主窗口没有被正式采集器观测");
    };
    let window = world.get::<Window>(fixture.window).unwrap();
    assert_eq!(
        window_context.physical_size,
        [window.physical_width(), window.physical_height()]
    );
    assert_eq!(
        window_context.scale_factor.to_bits(),
        window.scale_factor().to_bits()
    );
    assert_eq!(window_context.focused, window.focused);
    let ContextFact::Value(camera_context) = observation.source.context.game_camera else {
        panic!("Game 相机没有被正式采集器观测");
    };
    let camera = world.get::<Camera>(fixture.game).unwrap();
    assert_eq!(camera_context.is_active, camera.is_active);
    assert_eq!(
        camera_context
            .viewport
            .map(|viewport| (viewport.physical_position, viewport.physical_size)),
        camera.viewport.as_ref().map(|viewport| (
            viewport.physical_position.to_array(),
            viewport.physical_size.to_array()
        ))
    );
}

fn assert_open_composition(fixture: &WorkspaceFixture, image: &Image) {
    assert_source_presentation(fixture, UiState::Open);
    let camera = fixture.app.world().get::<Camera>(fixture.game).unwrap();
    let viewport = camera.viewport.as_ref().unwrap();
    let game_pixel = pixel(image, viewport.physical_position + UVec2::splat(12));
    assert!(
        game_pixel[2] > 100 && game_pixel[0] < 80,
        "UI 不能覆盖 Game 的蓝色渲染输出：{game_pixel:?}"
    );
    let menu_pixel = pixel(image, UVec2::new(image.width() - 12, 8));
    assert!(
        menu_pixel[..3].iter().all(|channel| *channel < 80),
        "UI 菜单必须实际绘制到共享输出：{menu_pixel:?}"
    );
}

fn verify_input_routing(fixture: &mut WorkspaceFixture) {
    let game = fixture
        .app
        .world()
        .resource::<WorkspaceState>()
        .game_rect
        .unwrap()
        .center();
    let tools = fixture.label("Performance").center();
    fixture.pointer(game, None);
    assert!(fixture.app.world().resource::<GameInputPolicy>().movement);
    fixture.pointer(tools, None);
    assert!(
        fixture.app.world().resource::<GameInputPolicy>().movement,
        "普通悬停不夺取键盘"
    );
    fixture.look(game, true);
    fixture.pointer(tools, None);
    assert!(
        fixture.app.world().resource::<GameInputPolicy>().look,
        "Game 起始的右键手势应越界延续"
    );
    fixture.look(tools, false);
    assert!(!fixture.app.world().resource::<GameInputPolicy>().look);
    fixture.look(tools, true);
    fixture.pointer(game, None);
    assert!(
        !fixture.app.world().resource::<GameInputPolicy>().look,
        "工具区起始的右键不能漏给 Game"
    );
    fixture.look(game, false);
    fixture
        .app
        .world_mut()
        .get_mut::<Window>(fixture.window)
        .unwrap()
        .focused = false;
    fixture.step();
    let policy = fixture.app.world().resource::<GameInputPolicy>();
    assert!(!policy.window_focused() && !policy.movement && !policy.look && !policy.shortcuts);
    fixture
        .app
        .world_mut()
        .get_mut::<Window>(fixture.window)
        .unwrap()
        .focused = true;
    fixture.step();
    assert!(fixture.app.world().resource::<GameInputPolicy>().movement);
    fixture.click_label("Panels");
    assert!(!fixture.app.world().resource::<GameInputPolicy>().shortcuts);
    fixture.key(KeyCode::Escape, egui::Key::Escape);
    assert!(
        fixture.app.world().resource::<WorkspaceState>().open,
        "Esc 应先关闭菜单而不是工作区"
    );
    let mut contexts = fixture
        .app
        .world_mut()
        .query_filtered::<&mut EguiContext, With<PrimaryEguiContext>>();
    assert!(!egui::Popup::is_any_open(
        contexts
            .single_mut(fixture.app.world_mut())
            .unwrap()
            .get_mut()
    ));
    fixture.click_label("Panels");
    fixture.click_label("Performance");
}

fn verify_unavailable_ui_restores_game_and_does_not_consume_exit(fixture: &mut WorkspaceFixture) {
    fixture.key(KeyCode::F3, egui::Key::F3);
    assert!(
        fixture
            .app
            .world()
            .get::<Camera>(fixture.game)
            .unwrap()
            .viewport
            .is_some()
    );
    let ui = fixture
        .app
        .world_mut()
        .query_filtered::<Entity, With<PrimaryEguiContext>>()
        .single(fixture.app.world())
        .unwrap();
    fixture.app.world_mut().despawn(ui);
    fixture.step();
    assert_source_presentation(fixture, UiState::Unavailable);
    assert!(
        fixture
            .app
            .world()
            .get::<Camera>(fixture.game)
            .unwrap()
            .viewport
            .is_none()
    );
    assert!(
        fixture
            .app
            .world()
            .resource::<crate::input::UiInputRouting>()
            .0
            .is_none()
    );
    assert!(fixture.app.world().resource::<GameInputPolicy>().movement);
    fixture
        .app
        .world_mut()
        .resource_mut::<InputStep>()
        .keys
        .push((KeyCode::Escape, true));
    fixture.step();
    assert!(
        fixture
            .app
            .world()
            .resource::<ButtonInput<KeyCode>>()
            .just_pressed(KeyCode::Escape)
    );
    assert!(
        fixture
            .app
            .world()
            .resource::<GameInputPolicy>()
            .window_focused()
    );
}

fn verify_tabs_and_docking(fixture: &mut WorkspaceFixture) {
    fixture.click_label("CPU Memory");
    fixture.label("Process memory");
    let tab = fixture.label("CPU Memory");
    fixture.click(egui::pos2(tab.max.x + 12.0, tab.center().y));
    assert!(
        fixture
            .app
            .world()
            .resource::<WorkspaceState>()
            .dock
            .find_tab(&ToolTab::CpuMemory)
            .is_none()
    );
    fixture.click_label("Panels");
    fixture.click_label("CPU Memory");
    assert!(
        fixture
            .app
            .world()
            .resource::<WorkspaceState>()
            .dock
            .find_tab(&ToolTab::CpuMemory)
            .is_some()
    );
    let original = fixture
        .app
        .world()
        .resource::<WorkspaceState>()
        .dock
        .find_tab(&ToolTab::CpuMemory)
        .unwrap();
    let source = fixture.label("CPU Memory").center();
    let game_rect = fixture
        .app
        .world()
        .resource::<WorkspaceState>()
        .game_rect
        .unwrap();
    let overlay = {
        let mut query = fixture
            .app
            .world_mut()
            .query_filtered::<&mut EguiContext, With<PrimaryEguiContext>>();
        let mut context = query.single_mut(fixture.app.world_mut()).unwrap();
        egui_dock::Style::from_egui(&context.get_mut().global_style()).overlay
    };
    // 默认停靠交互使用中央方向按钮，不把鼠标落在分区边缘误当作完成停靠。
    let destination =
        game_rect.center() + egui::vec2(0.0, overlay.max_button_size + overlay.button_spacing);
    fixture.pointer(source, None);
    fixture.pointer(source, Some(true));
    for step in 1..=12_u16 {
        fixture.pointer(source.lerp(destination, f32::from(step) / 12.0), None);
    }
    fixture.pointer(destination, None);
    fixture.pointer(destination, None);
    fixture.pointer(destination, Some(false));
    fixture.settle();
    let state = fixture.app.world().resource::<WorkspaceState>();
    let game = state.dock.find_tab(&ToolTab::Game).unwrap();
    let memory = state.dock.find_tab(&ToolTab::CpuMemory).unwrap();
    assert_ne!(original.node, memory.node, "标签必须实际离开原停靠分区");
    assert!(
        state.game_rect.unwrap().height() < game_rect.height(),
        "下方停靠必须重新划分 Game 的区域"
    );
    assert_ne!(game, memory);
    assert_ne!(
        game.node, memory.node,
        "拖动应创建另一个停靠分区，不只是激活标签"
    );
}

// 真实离屏工作区验证输入路由、停靠、缩放与透明合成，并在关闭时恢复游戏输出。
#[test]
#[ignore = "真实 GPU 的调试工作区交互与离屏合成，不创建 OS 窗口或置前，不作为性能基准"]
fn offscreen_workspace_input_resize_and_composition() {
    let evidence = tempfile::Builder::new()
        .prefix("devtools-ui-offscreen-")
        .tempdir()
        .unwrap()
        .keep();
    let mut fixture = WorkspaceFixture::new();
    let image = fixture.capture(&evidence.join("open.png"));
    assert_open_composition(&fixture, &image);
    verify_input_routing(&mut fixture);
    verify_tabs_and_docking(&mut fixture);
    fixture.capture(&evidence.join("docked.png"));
    fixture.click_label("Workspace");
    fixture.click_label("Reset layout");
    assert_eq!(
        fixture
            .app
            .world()
            .resource::<WorkspaceState>()
            .dock
            .iter_all_tabs()
            .count(),
        ToolTab::ALL.len()
    );
    fixture.key(KeyCode::F3, egui::Key::F3);
    assert!(!fixture.app.world().resource::<WorkspaceState>().open);
    assert!(
        fixture
            .app
            .world()
            .get::<Camera>(fixture.game)
            .unwrap()
            .viewport
            .is_none()
    );
    let image = fixture.capture(&evidence.join("closed.png"));
    assert_source_presentation(&fixture, UiState::Closed);
    assert!(
        pixel(&image, UVec2::new(image.width() - 12, 8))[2] > 100,
        "关闭 UI 后应恢复整张 Game 输出"
    );
    fixture.key(KeyCode::F3, egui::Key::F3);
    assert!(fixture.app.world().resource::<WorkspaceState>().open);
    fixture.resize(UVec2::new(1000, 700), 1.5);
    let viewport = fixture
        .app
        .world()
        .get::<Camera>(fixture.game)
        .unwrap()
        .viewport
        .as_ref()
        .unwrap();
    assert!(viewport.physical_position.x + viewport.physical_size.x <= 1000);
    assert!(viewport.physical_position.y + viewport.physical_size.y <= 700);
    assert!(viewport.physical_size.x > 100 && viewport.physical_size.y > 100);
    let image = fixture.capture(&evidence.join("resize-150-percent.png"));
    assert_open_composition(&fixture, &image);
    fixture.resize(UVec2::new(1440, 900), 2.0);
    let image = fixture.capture(&evidence.join("resize-200-percent.png"));
    assert_open_composition(&fixture, &image);
    fixture.key(KeyCode::Escape, egui::Key::Escape);
    assert!(!fixture.app.world().resource::<WorkspaceState>().open);
    verify_unavailable_ui_restores_game_and_does_not_consume_exit(&mut fixture);
    println!(
        "DEVTOOLS_UI_RESULT PASS os_windows=0 foreground_requests=0 evidence={}",
        evidence.display()
    );
}
