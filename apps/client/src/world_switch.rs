use std::num::{NonZeroUsize, TryFromIntError};

use bevy::{
    prelude::*,
    window::{ClosingWindow, PrimaryWindow, WindowCloseRequested, close_when_requested},
};
use render::{
    NaturalDisplay, NaturalScene, NaturalView, SceneLimits, SceneRetirement, ShadingMode,
    TerrainResources,
};
use replica::ClientSession;

use crate::{
    config::{Options, SCENE_ASSET_BYTES},
    input::{GameInputPolicy, ProjectGameInput},
    limits::SCENE_RETIREMENT_BUDGET,
    runtime::{ClientRuntime, SceneAssetResources},
    startup::ConnectedClient,
    world_owner::{WorldClient, WorldOwner},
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
            },
        })
    }

    pub(crate) fn create(self, display: &NaturalDisplay) -> NaturalScene {
        NaturalScene::new(display, self.shading, self.limits)
    }
}

/// 仅承接已确认的请求；确认交互由外层输入路径负责。
#[derive(Message)]
pub(crate) struct RestartConfirmed;

#[derive(Resource)]
pub(crate) enum WorldSwitch {
    Active,
    Retiring(RetiringWorld),
    Retired(NaturalView),
    Starting,
    Failed {
        // 失去释放证据的场景留在原渲染器，由窗口退出收尾。
        _scene: Option<SceneRetirement>,
    },
}

pub(crate) struct RetiringWorld {
    scene: Option<SceneRetirement>,
    cpu: CpuProgress,
    mode: NaturalView,
}

#[derive(PartialEq, Eq)]
enum CpuProgress {
    Waiting,
    Finished,
    Failed,
}

pub(crate) fn install(app: &mut App, owner: WorldOwner, scene: WorldScene) {
    app.insert_non_send(owner)
        .insert_resource(scene)
        .insert_resource(WorldSwitch::Active)
        .add_message::<RestartConfirmed>()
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

fn exit_requested(world: &World) -> bool {
    if !world.resource::<Messages<AppExit>>().is_empty() {
        return true;
    }
    if primary_close_requested(
        world.resource::<Messages<WindowCloseRequested>>(),
        |entity| world.get::<PrimaryWindow>(entity).is_some(),
    ) || world
        .try_query_filtered::<Entity, (With<PrimaryWindow>, With<ClosingWindow>)>()
        .is_some_and(|query| !query.query_manual(world).is_empty())
    {
        return true;
    }
    world.resource::<GameInputPolicy>().window_focused()
        && world
            .resource::<ButtonInput<KeyCode>>()
            .just_pressed(KeyCode::Escape)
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
    let confirmed = world
        .resource_mut::<Messages<RestartConfirmed>>()
        .drain()
        .next()
        .is_some();
    let next = match world.resource::<WorldSwitch>() {
        WorldSwitch::Active if confirmed && !exit_requested(world) => begin_confirmed(world),
        WorldSwitch::Retired(mode) if !exit_requested(world) => {
            let owner = world.non_send::<WorldOwner>();
            Some(match owner.begin_launch(*mode) {
                Ok(()) => WorldSwitch::Starting,
                Err(reason) => failed(owner, reason.to_owned()),
            })
        }
        WorldSwitch::Starting if !exit_requested(world) => attach_launched_world(world),
        _ => None,
    };
    if let Some(next) = next {
        *world.resource_mut::<WorldSwitch>() = next;
    }
}

fn begin_confirmed(world: &mut World) -> Option<WorldSwitch> {
    let runtime = world.resource::<ClientRuntime>();
    if runtime.smoke_active() || !world.contains_resource::<ClientSession>() {
        return None;
    }
    let mode = runtime.display()?.mode();
    drop(world.remove_resource::<ClientSession>());
    let scene = world
        .remove_resource::<NaturalScene>()
        .map(|scene| scene.begin_retirement(&mut world.commands()));
    // 当帧的世界调度与渲染提取都只看到已经隐藏的旧场景。
    world.flush();
    let owner = world.non_send::<WorldOwner>().clone();
    let cpu = match owner.begin_retirement(&mut world.resource_mut::<ClientRuntime>()) {
        Ok(()) => CpuProgress::Waiting,
        Err(reason) => {
            owner.fail(reason.to_owned());
            CpuProgress::Failed
        }
    };
    Some(if scene.is_some() {
        WorldSwitch::Retiring(RetiringWorld { scene, cpu, mode })
    } else {
        failed(&owner, "在位世界缺少场景".to_owned())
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
    let ConnectedClient { session, receipt } = connection;
    let scene = world.resource::<WorldScene>().create(&display);
    // 收发与采用系统只装一次；这里在帧边界安装它们消费的新资源。
    world
        .resource_mut::<ClientRuntime>()
        .attach_world(display, connector, receipt);
    world.insert_resource(scene);
    world.insert_resource(session);
    Some(WorldSwitch::Active)
}

fn failed(owner: &WorldOwner, reason: String) -> WorldSwitch {
    owner.fail(reason);
    WorldSwitch::Failed { _scene: None }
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
    let WorldSwitch::Retiring(RetiringWorld { scene, cpu, mode }) = phase.as_mut() else {
        return;
    };
    let owner = owner.into_inner();
    if *cpu == CpuProgress::Waiting
        && let Some(failures) = owner.poll_retirement()
    {
        *cpu = if failures.is_empty() {
            CpuProgress::Finished
        } else {
            owner.fail(failures.join("\n"));
            CpuProgress::Failed
        };
    }
    if let Some(scene_retirement) = scene {
        match scene_retirement.advance(
            &mut assets.assets(),
            &mut terrain,
            &mut commands,
            SCENE_RETIREMENT_BUDGET,
        ) {
            Ok(true) => *scene = None,
            Ok(false) => {}
            Err(error) => {
                owner.fail(error.to_string());
                *phase = WorldSwitch::Failed {
                    _scene: scene.take(),
                };
                return;
            }
        }
    }
    if scene.is_none() {
        match cpu {
            CpuProgress::Waiting => {}
            CpuProgress::Finished => *phase = WorldSwitch::Retired(*mode),
            CpuProgress::Failed => *phase = WorldSwitch::Failed { _scene: None },
        }
    }
}
