use std::{
    borrow::Cow,
    num::{NonZeroUsize, TryFromIntError},
    time::{Duration, Instant},
};

use bevy::{
    prelude::*,
    window::{ClosingWindow, PrimaryWindow, WindowCloseRequested, close_when_requested},
};
use devtools::ProjectGameInput;
use render::{NaturalScene, SceneLimits, SceneRetirement, ShadingMode, TerrainResources};
use replica::ClientSession;
use terrain_display::{NaturalDisplay, NaturalView};

use crate::{
    config::{Options, SCENE_ASSET_BYTES},
    connection::ConnectedClient,
    controls::Action,
    input::GameInputPolicy,
    limits::{RESTART_LOAD_TIMEOUT, SCENE_RETIREMENT_BUDGET},
    runtime::{ClientRuntime, SceneAssetResources},
    world_owner::{WorldClient, WorldOwner},
    world_switch_notice,
};

#[derive(Clone, Copy, Resource)]
pub(crate) struct WorldScene {
    shading: ShadingMode,
    limits: SceneLimits,
}

impl WorldScene {
    pub(crate) fn new(options: &Options) -> Result<Self, TryFromIntError> {
        Ok(Self {
            shading: options.shading,
            limits: SceneLimits {
                max_meshes: NonZeroUsize::try_from(options.view_distance.display_chunks())?,
                max_asset_bytes: NonZeroUsize::try_from(SCENE_ASSET_BYTES)?,
                max_prepared_bytes: NonZeroUsize::try_from(crate::config::UPLOAD_BYTES)?,
            },
        })
    }

    pub(crate) fn create(self, display: &NaturalDisplay) -> NaturalScene {
        NaturalScene::new(display, self.shading, self.limits)
    }
}

/// 重开交互意图；由世界切换流程判断当前可执行的操作。
#[derive(Clone, Copy, PartialEq, Eq, Message)]
pub(crate) enum RestartRequest {
    Open,
    Confirm,
    Cancel,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum FlushIntent {
    Restart,
    Exit,
    ExitError,
}

#[derive(Resource)]
pub(crate) enum WorldSwitch {
    Active,
    Confirming,
    Flushing(FlushIntent),
    Retiring(RetiringWorld),
    Retired(NaturalView),
    Starting,
    Loading {
        started: Instant,
    },
    Failed {
        reason: String,
        // 失去释放证据的场景留在原渲染器，由窗口退出收尾。
        _scene: Option<SceneRetirement>,
    },
}

impl WorldSwitch {
    pub(crate) fn notice(&self, persistent: bool) -> Option<Cow<'_, str>> {
        let notice = match self {
            Self::Active => return None,
            Self::Confirming => return Some(world_switch_notice::confirmation(persistent)),
            Self::Flushing(FlushIntent::Restart) => "正在保存并重开存档 — 请稍候",
            Self::Flushing(FlushIntent::Exit) => "正在保存并退出 — 请稍候",
            Self::Flushing(FlushIntent::ExitError) => {
                "客户端故障，正在保存已生效修改后退出 — 请稍候"
            }
            Self::Retiring(retiring) => match &retiring.outcome {
                Ok(_) => return Some(world_switch_notice::exit("正在关闭旧世界")),
                Err(reason) => return Some(world_switch_notice::failure(reason)),
            },
            Self::Retired(_) | Self::Starting => {
                return Some(world_switch_notice::exit("正在启动新世界"));
            }
            Self::Loading { .. } => return Some(world_switch_notice::exit("正在加载新世界")),
            Self::Failed { reason, .. } => return Some(world_switch_notice::failure(reason)),
        };
        Some(Cow::Borrowed(notice))
    }
}

pub(crate) struct RetiringWorld {
    scene: Option<SceneRetirement>,
    waiting_cpu: bool,
    outcome: Result<NaturalView, String>,
}

pub(crate) fn allows_world_controls(phase: Option<&WorldSwitch>) -> bool {
    matches!(phase, None | Some(WorldSwitch::Active))
}

pub(crate) fn world_controls(phase: Option<Res<WorldSwitch>>) -> bool {
    allows_world_controls(phase.map(Res::into_inner))
}

pub(crate) fn install(app: &mut App, owner: WorldOwner, scene: WorldScene) {
    app.insert_non_send(owner)
        .insert_resource(scene)
        .insert_resource(WorldSwitch::Active)
        .add_message::<RestartRequest>()
        .add_message::<WindowCloseRequested>()
        .add_systems(PreUpdate, transition.after(ProjectGameInput))
        .add_systems(
            Last,
            advance
                .before(close_when_requested)
                .run_if(retiring)
                .run_if(retirement_can_advance),
        );
}

fn retiring(phase: Res<WorldSwitch>) -> bool {
    matches!(phase.into_inner(), WorldSwitch::Retiring(_))
}

fn window_exit_requested(world: &World) -> bool {
    if !world.resource::<Messages<AppExit>>().is_empty() {
        return true;
    }
    primary_close_requested(
        world.resource::<Messages<WindowCloseRequested>>(),
        |entity| world.get::<PrimaryWindow>(entity).is_some(),
    ) || world
        .try_query_filtered::<Entity, (With<PrimaryWindow>, With<ClosingWindow>)>()
        .is_some_and(|query| !query.query_manual(world).is_empty())
}

fn primary_close_requested(
    close: &Messages<WindowCloseRequested>,
    is_primary: impl Fn(Entity) -> bool,
) -> bool {
    close
        .get_cursor()
        .read(close)
        .any(|event| is_primary(event.window))
}

fn transition(world: &mut World) {
    if crate::persistent_close::step_persistent_close(world) {
        // 丢弃同帧确认，确保关闭请求或排空期不会在后续帧意外进入重开。
        world.resource_mut::<Messages<RestartRequest>>().clear();
        return;
    }
    let (open, confirmed, cancelled) = world
        .resource_mut::<Messages<RestartRequest>>()
        .drain()
        .fold(
            (false, false, false),
            |(open, confirm, cancel), request| match request {
                RestartRequest::Open => (true, confirm, cancel),
                RestartRequest::Confirm => (open, true, cancel),
                RestartRequest::Cancel => (open, confirm, true),
            },
        );
    let phase = world.resource::<WorldSwitch>();
    let policy = *world.resource::<GameInputPolicy>();
    let keys = world.resource::<ButtonInput<KeyCode>>();
    let open = open || (policy.shortcuts && Action::Restart.key_pressed(keys));
    if matches!(phase, WorldSwitch::Active) && !confirmed && !open {
        return;
    }
    if window_exit_requested(world) {
        return;
    }
    if cancelled || (policy.window_focused() && Action::Menu.key_pressed(keys)) {
        if matches!(phase, WorldSwitch::Confirming) {
            Action::Menu.clear_key_press(&mut world.resource_mut::<ButtonInput<KeyCode>>());
            *world.resource_mut::<WorldSwitch>() = WorldSwitch::Active;
        }
        return;
    }
    let next = match phase {
        WorldSwitch::Active | WorldSwitch::Confirming if confirmed => begin_confirmed(world),
        WorldSwitch::Active if open && !world.resource::<ClientRuntime>().smoke_active() => {
            Some(WorldSwitch::Confirming)
        }
        WorldSwitch::Confirming if policy.shortcuts && Action::Confirm.key_pressed(keys) => {
            begin_confirmed(world)
        }
        WorldSwitch::Retired(mode) => {
            let owner = world.non_send::<WorldOwner>();
            Some(match owner.begin_launch(*mode) {
                Ok(()) => {
                    #[cfg(feature = "profiling")]
                    tracing::info!(target: "verdantor::profiling", "app.world_switch.launch_requested");
                    WorldSwitch::Starting
                }
                Err(reason) => failed(owner, reason.to_owned()),
            })
        }
        WorldSwitch::Starting => attach_launched_world(world),
        WorldSwitch::Loading { started } => finish_loading(world, *started, Instant::now()),
        _ => None,
    };
    if let Some(next) = next {
        *world.resource_mut::<WorldSwitch>() = next;
    }
}

fn begin_confirmed(world: &mut World) -> Option<WorldSwitch> {
    let persistent = world
        .get_non_send::<WorldOwner>()
        .is_some_and(WorldOwner::is_persistent);
    if let Some(fault) = world
        .get_non_send::<WorldOwner>()
        .and_then(WorldOwner::storage_status)
        .and_then(|status| status.fault)
    {
        if let Some(mut edit) =
            world.get_resource_mut::<crate::edit_interaction::EditInteractionState>()
        {
            edit.record_save_fault(fault.to_string(), false);
            edit.set_status(format!(
                "存在未落盘保存故障，请先按 {} 重试保存",
                Action::RetrySave.hint()
            ));
        }
        return Some(WorldSwitch::Active);
    }
    let runtime = world.resource::<ClientRuntime>();
    if runtime.smoke_active() || !world.contains_resource::<ClientSession>() {
        return None;
    }
    if persistent {
        if world.non_send::<WorldOwner>().begin_drain() {
            #[cfg(feature = "profiling")]
            tracing::info!(target: "verdantor::profiling", "app.world_switch.drain_requested");
            return Some(WorldSwitch::Flushing(FlushIntent::Restart));
        }
        return None;
    }
    let mode = runtime.display()?.mode();
    Some(retire_world(world, Ok(mode)))
}

fn finish_loading(world: &mut World, started: Instant, now: Instant) -> Option<WorldSwitch> {
    let mut runtime = world.resource_mut::<ClientRuntime>();
    let outcome = loading_outcome(
        runtime.take_fault(),
        runtime.has_scene_result(),
        now.duration_since(started),
    )?;
    Some(match outcome {
        Ok(()) => {
            #[cfg(feature = "profiling")]
            tracing::info!(target: "verdantor::profiling", "app.world_switch.controls_open");
            WorldSwitch::Active
        }
        Err(reason) => retire_world(world, Err(reason)),
    })
}

fn loading_outcome(
    fault: Option<String>,
    has_scene_result: bool,
    elapsed: Duration,
) -> Option<Result<(), String>> {
    if let Some(reason) = fault {
        Some(Err(reason))
    } else if has_scene_result {
        Some(Ok(()))
    } else if elapsed >= RESTART_LOAD_TIMEOUT {
        Some(Err(format!(
            "{} 秒内未获得新世界的首个确认场景结果",
            RESTART_LOAD_TIMEOUT.as_secs()
        )))
    } else {
        None
    }
}

pub(crate) fn retire_world(
    world: &mut World,
    mut outcome: Result<NaturalView, String>,
) -> WorldSwitch {
    #[cfg(feature = "profiling")]
    let _retire =
        tracing::info_span!(target: "verdantor::profiling", "app.world_switch.retire_main")
            .entered();
    let session = {
        #[cfg(feature = "profiling")]
        let _remove =
            tracing::info_span!(target: "verdantor::profiling", "app.world_switch.remove_session")
                .entered();
        world.remove_resource::<ClientSession>()
    };
    {
        #[cfg(feature = "profiling")]
        let _drop =
            tracing::info_span!(target: "verdantor::profiling", "app.world_switch.drop_session")
                .entered();
        drop(session);
    }
    let scene = {
        #[cfg(feature = "profiling")]
        let _hide =
            tracing::info_span!(target: "verdantor::profiling", "app.world_switch.hide_scene")
                .entered();
        world
            .remove_resource::<NaturalScene>()
            .map(|scene| scene.begin_retirement(&mut world.commands()))
    };
    {
        #[cfg(feature = "profiling")]
        let _flush =
            tracing::info_span!(target: "verdantor::profiling", "app.world_switch.flush_scene")
                .entered();
        // 当帧的世界调度与渲染提取都只看到已经隐藏的旧场景。
        world.flush();
    }
    let owner = world.non_send::<WorldOwner>().clone();
    if let Err(reason) = &outcome {
        owner.fail(reason.clone());
    }
    let cpu = {
        #[cfg(feature = "profiling")]
        let _handoff =
            tracing::info_span!(target: "verdantor::profiling", "app.world_switch.retire_handoff")
                .entered();
        owner.begin_retirement(&mut world.resource_mut::<ClientRuntime>())
    };
    let waiting_cpu = match cpu {
        Ok(()) => true,
        Err(reason) => {
            record_failure(&owner, &mut outcome, reason.to_owned());
            false
        }
    };
    if scene.is_none() {
        record_failure(&owner, &mut outcome, "在位世界缺少场景".to_owned());
    }
    WorldSwitch::Retiring(RetiringWorld {
        scene,
        waiting_cpu,
        outcome,
    })
}

fn attach_launched_world(world: &mut World) -> Option<WorldSwitch> {
    let owner = world.non_send::<WorldOwner>();
    if world.contains_resource::<ClientSession>()
        || world.contains_resource::<NaturalScene>()
        || world.resource::<ClientRuntime>().display().is_some()
    {
        return Some(failed(owner, "新世界装配时旧世界资源仍在位".to_owned()));
    }
    let WorldClient {
        connection,
        connector,
        display,
    } = match owner.poll_launch() {
        Ok(Some(client)) => client,
        Ok(None) => return None,
        Err(reason) => return Some(failed(owner, reason)),
    };
    #[cfg(feature = "profiling")]
    let _attach =
        tracing::info_span!(target: "verdantor::profiling", "app.world_switch.attach_main")
            .entered();
    let ConnectedClient { session, receipt } = connection;
    let new_run = session.run();
    let scene = world.resource::<WorldScene>().create(&display);
    // 收发与采用系统只装一次；这里在帧边界安装它们消费的新资源。
    world
        .resource_mut::<ClientRuntime>()
        .attach_world(display, connector, receipt);
    world.insert_resource(scene);
    world.insert_resource(session);
    if let Some(mut edit_state) =
        world.get_resource_mut::<crate::edit_interaction::EditInteractionState>()
    {
        edit_state.reset_for_world(new_run);
    }
    crate::camera::reset_for_new_world(world);
    Some(WorldSwitch::Loading {
        started: Instant::now(),
    })
}

fn failed(owner: &WorldOwner, reason: String) -> WorldSwitch {
    owner.fail(reason.clone());
    WorldSwitch::Failed {
        reason,
        _scene: None,
    }
}

fn record_failure(owner: &WorldOwner, outcome: &mut Result<NaturalView, String>, reason: String) {
    if outcome.is_ok() {
        *outcome = Err(reason.clone());
    }
    owner.fail(reason);
}

fn retirement_can_advance(
    exit: Res<Messages<AppExit>>,
    close: Res<Messages<WindowCloseRequested>>,
    primary: Query<(), With<PrimaryWindow>>,
    closing: Query<(), (With<PrimaryWindow>, With<ClosingWindow>)>,
) -> bool {
    exit.into_inner().is_empty()
        && closing.is_empty()
        && !primary_close_requested(close.into_inner(), |entity| primary.contains(entity))
}

fn advance(
    mut phase: ResMut<WorldSwitch>,
    owner: NonSendMut<WorldOwner>,
    mut assets: SceneAssetResources<'_>,
    mut terrain: ResMut<TerrainResources>,
    mut commands: Commands,
) {
    let WorldSwitch::Retiring(RetiringWorld {
        scene,
        waiting_cpu,
        outcome,
    }) = phase.as_mut()
    else {
        return;
    };
    let owner = owner.into_inner();
    if *waiting_cpu && let Some(failures) = owner.poll_retirement() {
        *waiting_cpu = false;
        #[cfg(feature = "profiling")]
        tracing::info!(target: "verdantor::profiling", "app.world_switch.cpu_released");
        if !failures.is_empty() {
            record_failure(owner, outcome, failures.join("\n"));
        }
    }
    if let Some(scene_retirement) = scene {
        let reclaimed = {
            #[cfg(feature = "profiling")]
            let _step = tracing::info_span!(target: "verdantor::profiling", "app.world_switch.release_scene_step").entered();
            scene_retirement.advance(
                &mut assets.assets(),
                &mut terrain,
                &mut commands,
                SCENE_RETIREMENT_BUDGET,
            )
        };
        match reclaimed {
            Ok(true) => {
                *scene = None;
                #[cfg(feature = "profiling")]
                tracing::info!(target: "verdantor::profiling", "app.world_switch.scene_released");
            }
            Ok(false) => {}
            Err(error) => {
                let reason = error.to_string();
                owner.fail(reason.clone());
                *phase = WorldSwitch::Failed {
                    reason,
                    _scene: scene.take(),
                };
                return;
            }
        }
    }
    if scene.is_none() && !*waiting_cpu {
        *phase = match outcome {
            Ok(mode) => WorldSwitch::Retired(*mode),
            Err(reason) => WorldSwitch::Failed {
                reason: std::mem::take(reason),
                _scene: None,
            },
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 确认中的 Esc 先于同帧 Enter 生效，退出路径看不到已消费的 Esc。
    #[test]
    fn escape_cancels_confirmation_before_enter_without_a_world() {
        use bevy::ecs::schedule::SingleThreadedExecutor;

        let mut app = App::new();
        crate::input::install(&mut app);
        app.add_message::<RestartRequest>()
            .add_message::<WindowCloseRequested>()
            .init_resource::<ButtonInput<KeyCode>>()
            .insert_resource(WorldSwitch::Confirming)
            .add_systems(PreUpdate, transition.after(ProjectGameInput))
            .edit_schedule(PreUpdate, |schedule| {
                schedule.set_executor(SingleThreadedExecutor::new());
            });
        app.world_mut().spawn((
            Window {
                focused: true,
                ..default()
            },
            PrimaryWindow,
        ));
        {
            let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            keys.press(KeyCode::Escape);
            keys.press(KeyCode::Enter);
        }
        app.update();
        assert!(matches!(
            app.world().resource::<WorldSwitch>(),
            WorldSwitch::Active
        ));
        assert!(
            !app.world()
                .resource::<ButtonInput<KeyCode>>()
                .just_pressed(KeyCode::Escape)
        );
    }

    // 未取得场景结果时允许等到期限前，达到期限即产生明确的终止原因。
    #[test]
    fn loading_without_a_result_fails_at_the_deadline() {
        let before = RESTART_LOAD_TIMEOUT
            .checked_sub(Duration::from_nanos(1))
            .unwrap();
        assert_eq!(loading_outcome(None, false, before), None);
        assert!(matches!(
            loading_outcome(None, false, RESTART_LOAD_TIMEOUT),
            Some(Err(reason)) if reason.contains("未获得新世界的首个确认场景结果")
        ));
    }

    // 同时观察到完成与到期时采用已完成结果，实际故障则优先交回原原因。
    #[test]
    fn loading_applies_fault_result_and_deadline_in_order() {
        assert_eq!(
            loading_outcome(None, true, RESTART_LOAD_TIMEOUT),
            Some(Ok(()))
        );
        assert_eq!(
            loading_outcome(Some("场景故障".into()), true, RESTART_LOAD_TIMEOUT),
            Some(Err("场景故障".into()))
        );
    }
}
