//! 开发工作区离屏测试夹具，独立驱动 UI 合成并验证焦点投影结果。

use std::{
    fs::OpenOptions,
    io::{Cursor, Write},
    path::Path,
    thread,
    time::{Duration, Instant},
};

use bevy::{
    app::PluginsState,
    camera::RenderTarget,
    core_pipeline::tonemapping::{DebandDither, Tonemapping},
    input::InputSystems,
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
    EguiFullOutput, EguiInput, EguiPostUpdateSet, EguiPreUpdateSet, PrimaryEguiContext, egui,
};

use super::super::{
    clock::FrameClock,
    contract::{PrimaryGameCamera, ProjectGameInput, UiInputRouting},
    observation::{FrameObservations, collect_source_frame},
    ui,
};

const TIMEOUT: Duration = Duration::from_secs(45);

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum PrimaryInputFocus {
    #[default]
    Unavailable,
    Unfocused,
    Focused,
}

#[derive(Debug, Clone, Copy, Default, Resource)]
pub(super) struct ProjectedGameInput {
    pub focus: PrimaryInputFocus,
    pub movement: bool,
    pub look: bool,
    pub shortcuts: bool,
}

impl ProjectedGameInput {
    pub(super) fn window_focused(self) -> bool {
        self.focus == PrimaryInputFocus::Focused
    }
}

#[derive(Default, Resource)]
pub(super) struct InputStep {
    pub events: Vec<egui::Event>,
    pub keys: Vec<(KeyCode, bool)>,
    pub pointer: Option<bool>,
    pub look: Option<bool>,
    pub scale: f32,
}

#[derive(Default, Resource)]
struct UiObservation {
    labels: Vec<(String, egui::Rect)>,
    captured: Option<Image>,
}

pub(super) struct WorkspaceFixture {
    pub app: App,
    pub target: Handle<Image>,
    pub window: Entity,
    pub game: Entity,
}

impl WorkspaceFixture {
    pub fn new() -> Self {
        let mut app = App::new();
        let threads = thread::available_parallelism().map_or(1, |n| n.get().clamp(1, 4));
        app.add_plugins(
            DefaultPlugins
                .set(bevy::app::TaskPoolPlugin {
                    task_pool_options: bevy::app::TaskPoolOptions::with_num_threads(threads),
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
        .init_resource::<ProjectedGameInput>()
        .add_systems(First, |mut clock: ResMut<FrameClock>| {
            clock.begin_frame();
        })
        .add_systems(Last, collect_source_frame)
        .add_systems(
            PreUpdate,
            (
                inject_input
                    .after(EguiPreUpdateSet::ProcessInput)
                    .before(EguiPreUpdateSet::BeginPass),
                project_game_input
                    .in_set(ProjectGameInput)
                    .after(InputSystems),
            ),
        )
        .add_systems(
            PostUpdate,
            observe_output.before(EguiPostUpdateSet::EndPass),
        );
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
                PrimaryGameCamera,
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

    pub fn step(&mut self) {
        self.app.update();
        bevy::tasks::tick_global_task_pools_on_main_thread();
        thread::sleep(Duration::from_millis(2));
    }

    pub fn settle(&mut self) {
        for _ in 0..8 {
            self.step();
        }
    }

    pub fn label(&self, text: &str) -> egui::Rect {
        self.app
            .world()
            .resource::<UiObservation>()
            .labels
            .iter()
            .rev()
            .find_map(|(label, rect)| (label == text).then_some(*rect))
            .unwrap_or_else(|| panic!("当前正式 UI 未绘制标签 {text:?}"))
    }

    pub fn click_label(&mut self, label: &str) {
        self.click(self.label(label).center());
    }

    pub fn click(&mut self, position: egui::Pos2) {
        self.pointer(position, None);
        self.pointer(position, Some(true));
        self.pointer(position, Some(false));
        self.settle();
    }

    pub fn pointer(&mut self, position: egui::Pos2, pressed: Option<bool>) {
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

    pub fn look(&mut self, position: egui::Pos2, pressed: bool) {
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

    pub fn key(&mut self, key: KeyCode, egui_key: egui::Key) {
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

    pub fn capture(&mut self, path: &Path) -> Image {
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
        save_png(&image, path).unwrap();
        println!("DEVTOOLS_UI_IMAGE {}", path.display());
        image
    }

    pub fn resize(&mut self, size: UVec2, scale: f32) {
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

fn save_png(image: &Image, path: &Path) -> Result<(), String> {
    let dynamic = image
        .clone()
        .try_into_dynamic()
        .map_err(|error| format!("GPU 截图不能转换为 PNG 像素：{error}"))?;
    let mut encoded = Cursor::new(Vec::new());
    dynamic
        .write_to(&mut encoded, image::ImageFormat::Png)
        .map_err(|error| format!("GPU 截图 PNG 编码失败：{error}"))?;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| format!("不能新建诊断 PNG {}：{error}", path.display()))?;
    file.write_all(encoded.get_ref())
        .and_then(|()| file.flush())
        .map_err(|error| format!("诊断 PNG {} 写入失败：{error}", path.display()))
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

fn project_game_input(
    windows: Query<&Window, With<PrimaryWindow>>,
    routing: Res<UiInputRouting>,
    mut policy: ResMut<ProjectedGameInput>,
) {
    let focus = windows
        .single()
        .map_or(PrimaryInputFocus::Unavailable, |window| {
            if window.focused {
                PrimaryInputFocus::Focused
            } else {
                PrimaryInputFocus::Unfocused
            }
        });
    *policy = if focus != PrimaryInputFocus::Focused {
        ProjectedGameInput { focus, ..default() }
    } else if let Some(capture) = routing.into_inner().0 {
        ProjectedGameInput {
            focus,
            movement: capture.game_view_visible && !capture.keyboard_captured,
            look: capture.game_view_visible && capture.look_allowed,
            shortcuts: !capture.keyboard_captured,
        }
    } else {
        ProjectedGameInput {
            focus,
            movement: true,
            look: true,
            shortcuts: true,
        }
    };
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

pub(super) fn pixel(image: &Image, at: UVec2) -> &[u8] {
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
