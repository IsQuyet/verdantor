use std::num::NonZero;
use std::time::{Duration, Instant};

use bevy::camera::visibility::VisibilitySystems;
use bevy::ecs::system::SystemParam;
use bevy::input::ButtonState;
use bevy::input::keyboard::KeyboardInput;
use bevy::input::mouse::MouseButtonInput;
use bevy::prelude::*;
use bevy::window::{PrimaryWindow, WindowMoved, WindowResized};
use bevy::winit::{UpdateMode, WinitSettings};

use crate::camera::FlyCamera;

pub(crate) const UNFOCUSED_UPDATE_INTERVAL: Duration = Duration::from_millis(50);
pub(crate) const DRAG_UPDATE_INTERVAL: Duration = Duration::from_millis(50);
pub(crate) const DRAG_COOLDOWN: Duration = Duration::from_millis(200);
pub(crate) const DRAG_MODAL_YIELD_INTERVAL: Duration = Duration::from_millis(6);
pub(crate) const RESIZE_GRACE: Duration = Duration::from_millis(120);

#[inline]
pub(crate) const fn unfocused_reactive_mode() -> UpdateMode {
    UpdateMode::Reactive {
        wait: UNFOCUSED_UPDATE_INTERVAL,
        react_to_device_events: false,
        react_to_user_events: true,
        // 失焦期间禁止 CursorMoved 等窗口事件唤醒帧循环，防止鼠标划过将 ~20 FPS 拉高至 100+ FPS；
        // 重新聚焦时 bevy_winit 会在进入 should_update 前同步更新 Window::focused，仍可立即恢复 Continuous。
        react_to_window_events: false,
    }
}

#[inline]
pub(crate) const fn drag_reactive_mode() -> UpdateMode {
    UpdateMode::Reactive {
        wait: DRAG_UPDATE_INTERVAL,
        react_to_device_events: false,
        react_to_user_events: true,
        react_to_window_events: false,
    }
}

pub(crate) fn winit_settings_for_mode(is_bench: bool) -> WinitSettings {
    if is_bench {
        WinitSettings::continuous()
    } else {
        WinitSettings {
            focused_mode: UpdateMode::Continuous,
            unfocused_mode: unfocused_reactive_mode(),
        }
    }
}

#[inline]
pub(crate) const fn interactive_frame_latency(is_bench: bool) -> Option<NonZero<u32>> {
    if is_bench { None } else { NonZero::new(1) }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct DragControls {
    pub focused: bool,
    pub moved_this_frame: bool,
    pub resized: bool,
    pub user_input_pressed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct DragOutput {
    pub dragging: bool,
    pub camera_active: bool,
    pub focused_mode: UpdateMode,
}

#[derive(Resource, Debug, Default)]
pub(crate) struct WindowDragState {
    last_position: Option<IVec2>,
    drag_until: Option<Instant>,
    resize_grace_until: Option<Instant>,
    last_modal_yield_at: Option<Instant>,
}

impl WindowDragState {
    /// 记录窗口坐标并在真实位移时刷新拖拽冷却截止时刻；首次坐标仅用于建立基线。
    pub(crate) fn observe_move(&mut self, now: Instant, position: IVec2) -> bool {
        let changed = self.last_position.is_some_and(|prev| prev != position);
        self.last_position = Some(position);
        if changed {
            self.drag_until = Some(now + DRAG_COOLDOWN);
        }
        changed
    }

    /// 计算本帧窗口拖拽降载状态：移动期暂停 3D 渲染与交换链提交释放 DWM，停止后 200ms 自动恢复。
    pub(crate) fn resolve_state(&mut self, now: Instant, controls: DragControls) -> DragOutput {
        if controls.resized {
            self.drag_until = None;
            self.resize_grace_until = Some(now + RESIZE_GRACE);
        }

        if !controls.focused {
            self.drag_until = None;
            self.resize_grace_until = None;
            self.last_modal_yield_at = None;
            return DragOutput {
                dragging: false,
                camera_active: true,
                focused_mode: UpdateMode::Continuous,
            };
        }

        if !controls.moved_this_frame && controls.user_input_pressed {
            self.drag_until = None;
        }

        let in_resize_grace = self.resize_grace_until.is_some_and(|until| now < until);
        if !in_resize_grace {
            self.resize_grace_until = None;
        }

        let dragging = !in_resize_grace && self.drag_until.is_some_and(|until| now < until);
        if !dragging {
            self.drag_until = None;
            self.last_modal_yield_at = None;
        }

        DragOutput {
            dragging,
            camera_active: !dragging,
            focused_mode: if dragging {
                drag_reactive_mode()
            } else {
                UpdateMode::Continuous
            },
        }
    }

    /// Win32 模态拖拽循环下 `RedrawRequested` 仍会被连续触发；对高频空转步进做轻量让出以避免 CPU 满载自旋。
    pub(crate) fn compute_modal_yield(
        &mut self,
        now: Instant,
        focused: bool,
        camera_active: bool,
    ) -> Option<Duration> {
        if !focused || camera_active {
            self.last_modal_yield_at = None;
            return None;
        }
        let Some(prev) = self.last_modal_yield_at else {
            self.last_modal_yield_at = Some(now);
            return None;
        };
        let elapsed = now.saturating_duration_since(prev);
        if elapsed < DRAG_MODAL_YIELD_INTERVAL {
            Some(DRAG_MODAL_YIELD_INTERVAL - elapsed)
        } else {
            self.last_modal_yield_at = Some(now);
            None
        }
    }

    pub(crate) fn finish_modal_yield(&mut self, after_sleep: Instant) {
        self.last_modal_yield_at = Some(after_sleep);
    }
}

pub(crate) struct WindowThrottlePlugin;

impl Plugin for WindowThrottlePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<WindowDragState>()
            .add_systems(
                PostUpdate,
                update_window_drag_throttle.before(VisibilitySystems::CheckVisibility),
            )
            .add_systems(Last, pace_modal_drag_loop);
    }
}

#[derive(SystemParam)]
struct DragEvents<'w, 's> {
    moved: MessageReader<'w, 's, WindowMoved>,
    resized: MessageReader<'w, 's, WindowResized>,
    mouse_buttons: MessageReader<'w, 's, MouseButtonInput>,
    keyboard: MessageReader<'w, 's, KeyboardInput>,
}

fn update_window_drag_throttle(
    mut events: DragEvents,
    primary: Query<(Entity, &Window), With<PrimaryWindow>>,
    mut cameras: Query<&mut Camera, With<FlyCamera>>,
    mut winit_settings: ResMut<WinitSettings>,
    mut drag_state: ResMut<WindowDragState>,
) {
    let Ok((window_entity, window)) = primary.single() else {
        events.moved.clear();
        events.resized.clear();
        events.mouse_buttons.clear();
        events.keyboard.clear();
        return;
    };

    let now = Instant::now();
    let mut moved_this_frame = false;
    for ev in events.moved.read() {
        if ev.window == window_entity && drag_state.observe_move(now, ev.position) {
            moved_this_frame = true;
        }
    }
    let resized = events.resized.read().any(|ev| ev.window == window_entity);
    let user_input_pressed = events
        .mouse_buttons
        .read()
        .any(|ev| ev.window == window_entity && ev.state == ButtonState::Pressed)
        || events
            .keyboard
            .read()
            .any(|ev| ev.window == window_entity && ev.state == ButtonState::Pressed);

    let output = drag_state.resolve_state(
        now,
        DragControls {
            focused: window.focused,
            moved_this_frame,
            resized,
            user_input_pressed,
        },
    );

    if winit_settings.focused_mode != output.focused_mode {
        winit_settings.focused_mode = output.focused_mode;
    }

    if let Ok(mut camera) = cameras.single_mut()
        && camera.is_active != output.camera_active
    {
        camera.is_active = output.camera_active;
    }
}

fn pace_modal_drag_loop(
    primary: Query<&Window, With<PrimaryWindow>>,
    cameras: Query<&Camera, With<FlyCamera>>,
    exit_events: MessageReader<AppExit>,
    mut drag_state: ResMut<WindowDragState>,
) {
    if !exit_events.is_empty() {
        return;
    }
    let Ok(window) = primary.single() else {
        return;
    };
    let Ok(camera) = cameras.single() else {
        return;
    };

    if let Some(delay) =
        drag_state.compute_modal_yield(Instant::now(), window.focused, camera.is_active)
    {
        std::thread::sleep(delay);
        drag_state.finish_modal_yield(Instant::now());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unfocused_reactive_mode_ignores_window_and_device_events() {
        let interactive = winit_settings_for_mode(false);
        assert_eq!(interactive.focused_mode, UpdateMode::Continuous);
        assert_eq!(
            interactive.unfocused_mode,
            UpdateMode::Reactive {
                wait: Duration::from_millis(50),
                react_to_device_events: false,
                react_to_user_events: true,
                react_to_window_events: false,
            }
        );

        let bench = winit_settings_for_mode(true);
        assert_eq!(bench.focused_mode, UpdateMode::Continuous);
        assert_eq!(bench.unfocused_mode, UpdateMode::Continuous);

        assert_eq!(interactive_frame_latency(false), NonZero::new(1));
        assert_eq!(interactive_frame_latency(true), None);
    }

    #[test]
    fn drag_state_ignores_initial_position_throttles_move_and_recovers_after_cooldown() {
        let mut state = WindowDragState::default();
        let t0 = Instant::now();

        // 首次收到 WindowMoved 仅记录初始窗口位置，不误触发拖拽降载。
        assert!(!state.observe_move(t0, IVec2::new(100, 100)));
        let init_out = state.resolve_state(
            t0,
            DragControls {
                focused: true,
                moved_this_frame: false,
                resized: false,
                user_input_pressed: false,
            },
        );
        assert_eq!(
            init_out,
            DragOutput {
                dragging: false,
                camera_active: true,
                focused_mode: UpdateMode::Continuous,
            }
        );

        // 重复相同坐标不触发拖拽。
        assert!(!state.observe_move(t0 + Duration::from_millis(10), IVec2::new(100, 100)));

        // 真实拖拽位移：进入拖拽降载并暂停重场景渲染。
        let t1 = t0 + Duration::from_millis(20);
        assert!(state.observe_move(t1, IVec2::new(128, 104)));
        let drag_out = state.resolve_state(
            t1,
            DragControls {
                focused: true,
                moved_this_frame: true,
                resized: false,
                user_input_pressed: false,
            },
        );
        assert_eq!(
            drag_out,
            DragOutput {
                dragging: true,
                camera_active: false,
                focused_mode: drag_reactive_mode(),
            }
        );

        // 冷却未到期保持降载；到期（200ms）后立即恢复 Continuous 与渲染。
        let still_cooling = state.resolve_state(
            t1 + Duration::from_millis(150),
            DragControls {
                focused: true,
                moved_this_frame: false,
                resized: false,
                user_input_pressed: false,
            },
        );
        assert!(still_cooling.dragging);
        assert!(!still_cooling.camera_active);

        let recovered = state.resolve_state(
            t1 + DRAG_COOLDOWN,
            DragControls {
                focused: true,
                moved_this_frame: false,
                resized: false,
                user_input_pressed: false,
            },
        );
        assert_eq!(
            recovered,
            DragOutput {
                dragging: false,
                camera_active: true,
                focused_mode: UpdateMode::Continuous,
            }
        );
    }

    #[test]
    fn drag_state_handles_modal_yield_resize_input_and_focus_loss() {
        let mut state = WindowDragState::default();
        let t0 = Instant::now();
        state.observe_move(t0, IVec2::new(0, 0));
        let t1 = t0 + Duration::from_millis(5);
        assert!(state.observe_move(t1, IVec2::new(10, 10)));
        let drag_out = state.resolve_state(
            t1,
            DragControls {
                focused: true,
                moved_this_frame: true,
                resized: false,
                user_input_pressed: false,
            },
        );
        assert!(!drag_out.camera_active);

        // 模态循环内连续重绘触发轻量让出；间隔超过 DRAG_MODAL_YIELD_INTERVAL（如正常 50ms Reactive）不睡眠。
        assert_eq!(state.compute_modal_yield(t1, true, false), None);
        assert_eq!(
            state.compute_modal_yield(t1 + Duration::from_millis(1), true, false),
            Some(Duration::from_millis(5))
        );
        state.finish_modal_yield(t1 + Duration::from_millis(6));
        assert_eq!(
            state.compute_modal_yield(t1 + Duration::from_millis(56), true, false),
            None
        );

        // 客户区点击/按键立即提前结束拖拽冷却。
        let cancel_by_input = state.resolve_state(
            t1 + Duration::from_millis(60),
            DragControls {
                focused: true,
                moved_this_frame: false,
                resized: false,
                user_input_pressed: true,
            },
        );
        assert_eq!(
            cancel_by_input,
            DragOutput {
                dragging: false,
                camera_active: true,
                focused_mode: UpdateMode::Continuous,
            }
        );

        // 边框拉伸/贴靠伴随 Resize 时保持相机激活以便交换链即时重绘，且不进入静默冻结。
        let t2 = t1 + Duration::from_millis(80);
        assert!(state.observe_move(t2, IVec2::new(20, 20)));
        let resize_out = state.resolve_state(
            t2,
            DragControls {
                focused: true,
                moved_this_frame: true,
                resized: true,
                user_input_pressed: false,
            },
        );
        assert_eq!(
            resize_out,
            DragOutput {
                dragging: false,
                camera_active: true,
                focused_mode: UpdateMode::Continuous,
            }
        );

        // 拖拽中失焦清空状态，保证重获焦点后直接恢复 Continuous。
        let t3 = t2 + Duration::from_millis(150);
        assert!(state.observe_move(t3, IVec2::new(40, 40)));
        assert!(
            state
                .resolve_state(
                    t3,
                    DragControls {
                        focused: true,
                        moved_this_frame: true,
                        resized: false,
                        user_input_pressed: false,
                    }
                )
                .dragging
        );
        let unfocused = state.resolve_state(
            t3 + Duration::from_millis(10),
            DragControls {
                focused: false,
                moved_this_frame: false,
                resized: false,
                user_input_pressed: false,
            },
        );
        assert_eq!(
            unfocused,
            DragOutput {
                dragging: false,
                camera_active: true,
                focused_mode: UpdateMode::Continuous,
            }
        );
        let refocused = state.resolve_state(
            t3 + Duration::from_millis(20),
            DragControls {
                focused: true,
                moved_this_frame: false,
                resized: false,
                user_input_pressed: false,
            },
        );
        assert_eq!(
            refocused,
            DragOutput {
                dragging: false,
                camera_active: true,
                focused_mode: UpdateMode::Continuous,
            }
        );
    }

    #[test]
    fn throttle_plugin_updates_camera_and_winit_settings_in_ecs() {
        let mut app = App::new();
        app.add_message::<WindowMoved>()
            .add_message::<WindowResized>()
            .add_message::<MouseButtonInput>()
            .add_message::<KeyboardInput>()
            .add_message::<AppExit>()
            .insert_resource(winit_settings_for_mode(false))
            .add_plugins(WindowThrottlePlugin);

        let window_entity = app
            .world_mut()
            .spawn((
                PrimaryWindow,
                Window {
                    focused: true,
                    ..default()
                },
            ))
            .id();
        let camera_entity = app.world_mut().spawn((FlyCamera, Camera::default())).id();

        // 第 1 帧初始坐标建立基线，保持相机激活与 Continuous。
        app.world_mut().write_message(WindowMoved {
            window: window_entity,
            position: IVec2::new(120, 80),
        });
        app.update();
        assert!(
            app.world()
                .entity(camera_entity)
                .get::<Camera>()
                .unwrap()
                .is_active
        );
        assert_eq!(
            app.world().resource::<WinitSettings>().focused_mode,
            UpdateMode::Continuous
        );

        // 发生真实位移：立即暂停相机渲染并切为拖拽 Reactive。
        app.world_mut().write_message(WindowMoved {
            window: window_entity,
            position: IVec2::new(200, 140),
        });
        app.update();
        assert!(
            !app.world()
                .entity(camera_entity)
                .get::<Camera>()
                .unwrap()
                .is_active
        );
        assert_eq!(
            app.world().resource::<WinitSettings>().focused_mode,
            drag_reactive_mode()
        );

        // 客户区点击立即结束拖拽保护，恢复渲染与 Continuous。
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Pressed,
            window: window_entity,
        });
        app.update();
        assert!(
            app.world()
                .entity(camera_entity)
                .get::<Camera>()
                .unwrap()
                .is_active
        );
        assert_eq!(
            app.world().resource::<WinitSettings>().focused_mode,
            UpdateMode::Continuous
        );
    }
}
