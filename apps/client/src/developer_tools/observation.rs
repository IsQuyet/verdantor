use std::time::Duration;
#[cfg(any(feature = "devtools", test))]
use std::time::Instant;

use bevy::{ecs::query::QuerySingleError, prelude::*, window::PrimaryWindow};

use super::{
    clock::{FrameClock, FrameStamp},
    model::{
        ContextFact, FrameContext, GameCameraContext, UiState, ViewportContext, WindowContext,
    },
};
use crate::camera::FlyCamera;

/// 身份与上下文一起复制，但浮点上下文不参与身份相等判断。
#[derive(Debug, Clone, Copy)]
pub(super) struct SourceFrame {
    pub stamp: FrameStamp,
    pub context: FrameContext,
}

#[derive(Clone, Copy)]
struct FrameSpan {
    stamp: FrameStamp,
    elapsed: Duration,
}

#[derive(Clone, Copy)]
pub(super) struct MainFrameObservation {
    pub source: SourceFrame,
    pub ui_work: Option<Duration>,
    pub inventory_work: Option<Duration>,
}

/// 只保留当前主帧与最近一次库存计时，最终历史仍由 `Telemetry` 的固定容量管理。
#[derive(Default, Resource)]
pub(super) struct FrameObservations {
    current: Option<MainFrameObservation>,
    inventory: Option<FrameSpan>,
}

impl FrameObservations {
    pub fn current(&self, stamp: FrameStamp) -> Option<&MainFrameObservation> {
        self.current
            .as_ref()
            .filter(|observation| observation.source.stamp == stamp)
    }

    pub fn record_inventory(&mut self, stamp: FrameStamp, elapsed: Duration) {
        self.inventory = Some(FrameSpan { stamp, elapsed });
    }
}

#[derive(Clone, Copy)]
struct UiFrame {
    work: FrameSpan,
    open: Option<bool>,
}

/// 仅 UI 安装时创建。缺少资源表示未安装，缺少同帧记录表示已安装但本帧不可用。
#[derive(Default, Resource)]
pub(super) struct UiObservation {
    current: Option<UiFrame>,
}

impl UiObservation {
    /// 在 workspace 更新入口创建 guard，所有正常与提前返回路径都计入同一源帧。
    #[cfg(any(feature = "devtools", test))]
    pub fn begin(&mut self, stamp: Option<FrameStamp>) -> UiWork<'_> {
        UiWork {
            observation: self,
            stamp,
            started: Instant::now(),
            open: None,
        }
    }

    fn read(&self, stamp: FrameStamp) -> (UiState, Option<Duration>) {
        let Some(frame) = self.current.filter(|frame| frame.work.stamp == stamp) else {
            return (UiState::Unavailable, None);
        };
        let state = match frame.open {
            Some(true) => UiState::Open,
            Some(false) => UiState::Closed,
            None => UiState::Unavailable,
        };
        (state, Some(frame.work.elapsed))
    }
}

/// 只记录 UI 自身工作，不持有 Telemetry、相机或窗口，不控制输入与采集开关。
#[cfg(any(feature = "devtools", test))]
#[must_use]
pub(super) struct UiWork<'a> {
    observation: &'a mut UiObservation,
    stamp: Option<FrameStamp>,
    started: Instant,
    open: Option<bool>,
}

#[cfg(any(feature = "devtools", test))]
impl UiWork<'_> {
    /// UI 本帧已完成有效更新时提交最终开闭状态。未调用则保留不可用状态。
    pub fn set_open(&mut self, open: bool) {
        self.open = Some(open);
    }
}

#[cfg(any(feature = "devtools", test))]
impl Drop for UiWork<'_> {
    fn drop(&mut self) {
        self.observation.current = self.stamp.map(|stamp| UiFrame {
            work: FrameSpan {
                stamp,
                elapsed: self.started.elapsed(),
            },
            open: self.open,
        });
    }
}

/// 在现有 Collect 末尾固定本帧事实，先于 `MainSchedule` 结束计时和 CPU 发布。
/// UI 缺失或失败不阻止普通窗口与实际 `FlyCamera` 的独立观测。
pub(super) fn collect_source_frame(
    clock: Res<'_, FrameClock>,
    windows: Query<'_, '_, &Window, With<PrimaryWindow>>,
    cameras: Query<'_, '_, &Camera, With<FlyCamera>>,
    ui: Option<Res<'_, UiObservation>>,
    mut observations: ResMut<'_, FrameObservations>,
) {
    let Some(stamp) = clock.into_inner().current() else {
        observations.current = None;
        return;
    };
    let window = unique_fact(windows.single().map(|window| WindowContext {
        physical_size: [window.physical_width(), window.physical_height()],
        scale_factor: window.scale_factor(),
        focused: window.focused,
    }));
    let game_camera = unique_fact(cameras.single().map(|camera| GameCameraContext {
        is_active: camera.is_active,
        viewport: camera.viewport.as_ref().map(|viewport| ViewportContext {
            physical_position: viewport.physical_position.to_array(),
            physical_size: viewport.physical_size.to_array(),
            depth: [viewport.depth.start, viewport.depth.end],
        }),
    }));
    let (ui, ui_work) = ui.map_or((UiState::NotInstalled, None), |ui| ui.read(stamp));
    let inventory_work = observations
        .inventory
        .filter(|span| span.stamp == stamp)
        .map(|span| span.elapsed);
    observations.current = Some(MainFrameObservation {
        source: SourceFrame {
            stamp,
            context: FrameContext {
                window,
                game_camera,
                ui,
            },
        },
        ui_work,
        inventory_work,
    });
}

fn unique_fact<T>(result: Result<T, QuerySingleError>) -> ContextFact<T> {
    match result {
        Ok(value) => ContextFact::Value(value),
        Err(QuerySingleError::NoEntities(_)) => ContextFact::Missing,
        Err(QuerySingleError::MultipleEntities(_)) => ContextFact::Multiple,
    }
}

#[cfg(test)]
mod tests {
    use bevy::{camera::Viewport, ecs::system::RunSystemOnce, window::WindowResolution};

    use super::*;
    use crate::developer_tools::model::FrameId;

    fn world() -> World {
        let mut world = World::new();
        world.init_resource::<FrameClock>();
        world.init_resource::<FrameObservations>();
        world
    }

    fn begin(world: &mut World) -> FrameStamp {
        world.resource_mut::<FrameClock>().begin_frame().unwrap()
    }

    // 未安装 UI 时仍保留真实窗口属性和停用游戏相机的视口事实。
    #[test]
    fn no_ui_preserves_real_window_and_inactive_game_camera_facts() {
        let mut world = world();
        let stamp = begin(&mut world);
        let mut resolution = WindowResolution::new(1600, 900);
        resolution.set_scale_factor_override(Some(1.5));
        world.spawn((
            PrimaryWindow,
            Window {
                resolution,
                focused: false,
                ..default()
            },
        ));
        world.spawn((
            FlyCamera,
            Camera {
                is_active: false,
                viewport: Some(Viewport {
                    physical_position: UVec2::new(20, 30),
                    physical_size: UVec2::new(640, 360),
                    depth: 0.2..0.8,
                }),
                ..default()
            },
        ));
        world.run_system_once(collect_source_frame).unwrap();
        let observation = world
            .resource::<FrameObservations>()
            .current(stamp)
            .unwrap();
        assert_eq!(
            observation.source.context,
            FrameContext {
                window: ContextFact::Value(WindowContext {
                    physical_size: [1600, 900],
                    scale_factor: 1.5,
                    focused: false,
                }),
                game_camera: ContextFact::Value(GameCameraContext {
                    is_active: false,
                    viewport: Some(ViewportContext {
                        physical_position: [20, 30],
                        physical_size: [640, 360],
                        depth: [0.2, 0.8],
                    }),
                }),
                ui: UiState::NotInstalled,
            }
        );
        assert!(observation.ui_work.is_none());
    }

    // 窗口与相机来源缺失或重复时，分别保留 Missing 和 Multiple 状态。
    #[test]
    fn missing_and_multiple_sources_never_become_default_window_or_camera_facts() {
        let mut world = world();
        let stamp = begin(&mut world);
        world.run_system_once(collect_source_frame).unwrap();
        let context = world
            .resource::<FrameObservations>()
            .current(stamp)
            .unwrap()
            .source
            .context;
        assert_eq!(context.window, ContextFact::Missing);
        assert_eq!(context.game_camera, ContextFact::Missing);
        for _ in 0..2 {
            world.spawn((PrimaryWindow, Window::default()));
            world.spawn((FlyCamera, Camera::default()));
        }
        world.run_system_once(collect_source_frame).unwrap();
        let context = world
            .resource::<FrameObservations>()
            .current(stamp)
            .unwrap()
            .source
            .context;
        assert_eq!(context.window, ContextFact::Multiple);
        assert_eq!(context.game_camera, ContextFact::Multiple);
    }

    // UI 工作守卫在提前返回时记录耗时，并保持未观察、关闭和打开状态的区别。
    #[test]
    fn ui_guard_records_work_on_early_return_without_inventing_closed_state() {
        let stamp = FrameStamp {
            id: FrameId(7),
            at: Duration::from_secs(2),
        };
        let mut ui = UiObservation::default();
        assert_eq!(ui.read(stamp), (UiState::Unavailable, None));
        drop(ui.begin(Some(stamp)));
        let (state, elapsed) = ui.read(stamp);
        assert_eq!(state, UiState::Unavailable);
        assert!(elapsed.is_some());
        {
            let mut work = ui.begin(Some(stamp));
            work.set_open(false);
        }
        assert_eq!(ui.read(stamp).0, UiState::Closed);
        {
            let mut work = ui.begin(Some(stamp));
            work.set_open(true);
        }
        assert_eq!(ui.read(stamp).0, UiState::Open);
        let next = FrameStamp {
            id: FrameId(8),
            ..stamp
        };
        assert_eq!(ui.read(next), (UiState::Unavailable, None));
        drop(ui.begin(None));
        assert_eq!(ui.read(stamp), (UiState::Unavailable, None));
    }

    // 工作耗时仅归入完全匹配的来源帧戳，新帧清除上一帧的工作记录。
    #[test]
    fn work_spans_project_only_into_the_exact_source_stamp() {
        let mut world = world();
        world.init_resource::<UiObservation>();
        let stamp = begin(&mut world);
        let inventory = Duration::from_millis(3);
        world
            .resource_mut::<FrameObservations>()
            .record_inventory(stamp, inventory);
        {
            let mut ui = world.resource_mut::<UiObservation>();
            let mut work = ui.begin(Some(stamp));
            work.set_open(true);
        }
        world.run_system_once(collect_source_frame).unwrap();
        let observations = world.resource::<FrameObservations>();
        let observation = observations.current(stamp).unwrap();
        assert_eq!(observation.inventory_work, Some(inventory));
        assert!(observation.ui_work.is_some());
        assert_eq!(observation.source.context.ui, UiState::Open);
        let different_time = FrameStamp {
            at: stamp.at + Duration::from_nanos(1),
            ..stamp
        };
        assert!(observations.current(different_time).is_none());
        let next = begin(&mut world);
        world.run_system_once(collect_source_frame).unwrap();
        let observation = world.resource::<FrameObservations>().current(next).unwrap();
        assert!(observation.inventory_work.is_none());
        assert!(observation.ui_work.is_none());
        assert_eq!(observation.source.context.ui, UiState::Unavailable);
    }

    // 已捕获的来源上下文保持快照值，后续窗口和相机变化仅进入后续观察。
    #[test]
    fn captured_source_context_does_not_follow_later_window_changes() {
        let mut world = world();
        let stamp = begin(&mut world);
        let window = world
            .spawn((
                PrimaryWindow,
                Window {
                    resolution: WindowResolution::new(800, 600),
                    focused: true,
                    ..default()
                },
            ))
            .id();
        let camera = world.spawn((FlyCamera, Camera::default())).id();
        world.run_system_once(collect_source_frame).unwrap();
        let source = world
            .resource::<FrameObservations>()
            .current(stamp)
            .unwrap()
            .source;
        world.get_mut::<Window>(window).unwrap().focused = false;
        world
            .get_mut::<Window>(window)
            .unwrap()
            .resolution
            .set_physical_resolution(1920, 1080);
        world.get_mut::<Camera>(camera).unwrap().is_active = false;
        let next = begin(&mut world);
        world.run_system_once(collect_source_frame).unwrap();
        let next_source = world
            .resource::<FrameObservations>()
            .current(next)
            .unwrap()
            .source;
        assert_eq!(source.stamp, stamp);
        assert_eq!(
            source.context.window,
            ContextFact::Value(WindowContext {
                physical_size: [800, 600],
                scale_factor: 1.0,
                focused: true,
            })
        );
        assert_eq!(
            source.context.game_camera,
            ContextFact::Value(GameCameraContext {
                is_active: true,
                viewport: None,
            })
        );
        assert_ne!(source.context, next_source.context);
    }
}
