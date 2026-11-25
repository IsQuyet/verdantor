use std::{cell::RefCell, rc::Rc};

use bevy::{
    prelude::*,
    window::{PrimaryWindow, WindowCloseRequested},
};
use host::ServerHandle;
use render::{DisplayShutdown, NaturalScene, SceneRetirement, TerrainResources};
use replica::ClientSession;

use crate::{
    input::{GameInputPolicy, ProjectGameInput},
    limits::SCENE_RETIREMENT_BUDGET,
    retirement::{CpuRetirement, RetirementWorker},
    runtime::{ClientRuntime, SceneAssetResources},
};

/// 进程外层和窗口调度共享 CPU 关闭责任；窗口析构不移除外层的所有权。
/// 只在主线程取得此句柄，实际等待仍由独立的池外线程执行。
#[derive(Clone)]
pub(crate) struct WorldOwner(Rc<RefCell<Option<CpuWorldOwner>>>);

struct CpuWorldOwner {
    slot: CpuSlot,
    worker: RetirementWorker,
    failures: Vec<String>,
}

enum CpuSlot {
    Active(ServerHandle),
    Empty,
    Rejected(CpuRetirement),
}

impl WorldOwner {
    pub(crate) fn new(host: ServerHandle, worker: RetirementWorker) -> Self {
        Self(Rc::new(RefCell::new(Some(CpuWorldOwner {
            slot: CpuSlot::Active(host),
            worker,
            failures: Vec::new(),
        }))))
    }

    pub(crate) fn stop_active(&self) {
        if let Some(CpuWorldOwner {
            slot: CpuSlot::Active(host),
            ..
        }) = self.0.borrow().as_ref()
        {
            host.request_stop();
        }
    }

    fn begin(&self, runtime: &mut ClientRuntime) -> Result<(), &'static str> {
        let mut shared = self.0.borrow_mut();
        let owner = shared.as_mut().ok_or("世界 CPU 关闭责任已被收取")?;
        let host = match std::mem::replace(&mut owner.slot, CpuSlot::Empty) {
            CpuSlot::Active(host) => host,
            other => {
                owner.slot = other;
                return Err("退役时缺少在位宿主");
            }
        };
        let receipts = CpuRetirement {
            host: host.shutdown(),
            display: runtime.retire_world(),
        };
        owner.worker.begin(receipts).map_err(|rejected| {
            owner.slot = CpuSlot::Rejected(rejected.receipts);
            rejected.reason
        })
    }

    fn poll(&self) -> Option<Vec<String>> {
        self.0.borrow_mut().as_mut()?.worker.poll()
    }

    fn fail(&self, message: String) {
        error!("临时世界退役失败：{message}");
        if let Some(owner) = self.0.borrow_mut().as_mut() {
            owner.failures.push(message);
        }
    }

    /// App 已返回或展开。此时只排空 CPU，GPU 随窗口渲染器结束。
    pub(crate) fn finish(self, display: Option<DisplayShutdown>) -> Vec<String> {
        let owner = self.0.borrow_mut().take();
        let mut failures = Vec::new();
        let mut display = display;
        if let Some(owner) = owner {
            failures.extend(owner.failures);
            let retirement = match owner.slot {
                CpuSlot::Active(host) => Some(CpuRetirement {
                    host: host.shutdown(),
                    display: display.take(),
                }),
                CpuSlot::Empty => None,
                CpuSlot::Rejected(receipts) => Some(receipts),
            };
            failures.extend(owner.worker.finish(retirement));
        } else {
            failures.push("世界 CPU 关闭责任已被收取".to_owned());
        }
        if let Some(display) = display {
            failures.push("退出时仍有未与在位宿主配对的显示关闭凭证".to_owned());
            match display.wait() {
                Ok(end) => failures.extend(end.fault.map(|fault| fault.to_string())),
                Err(_) => failures.push("当前线程不能等待显示任务域关闭".to_owned()),
            }
        }
        failures
    }
}

/// 仅承接已确认的请求；确认交互由外层输入路径负责。
#[derive(Message)]
pub(crate) struct RestartConfirmed;

#[derive(Resource)]
pub(crate) enum WorldSwitch {
    Active,
    Retiring(RetiringWorld),
    Retired,
    Failed {
        // 失去释放证据的场景留在原渲染器，由窗口退出收尾。
        _scene: Option<SceneRetirement>,
    },
}

pub(crate) struct RetiringWorld {
    scene: Option<SceneRetirement>,
    cpu: CpuProgress,
}

#[derive(PartialEq, Eq)]
enum CpuProgress {
    Waiting,
    Finished,
    Failed,
}

pub(crate) fn install(app: &mut App, owner: WorldOwner) {
    app.insert_non_send(owner)
        .insert_resource(WorldSwitch::Active)
        .add_message::<RestartConfirmed>()
        .add_message::<WindowCloseRequested>()
        .add_systems(PreUpdate, begin_confirmed.after(ProjectGameInput))
        .add_systems(Last, advance.run_if(retiring));
}

fn retiring(phase: Res<WorldSwitch>) -> bool {
    matches!(phase.into_inner(), WorldSwitch::Retiring(_))
}

fn exit_requested(world: &World) -> bool {
    if !world.resource::<Messages<AppExit>>().is_empty() {
        return true;
    }
    let close = world.resource::<Messages<WindowCloseRequested>>();
    if close
        .get_cursor()
        .read(close)
        .any(|event| world.get::<PrimaryWindow>(event.window).is_some())
    {
        return true;
    }
    world.resource::<GameInputPolicy>().window_focused()
        && world
            .resource::<ButtonInput<KeyCode>>()
            .just_pressed(KeyCode::Escape)
}

fn begin_confirmed(world: &mut World) {
    let requested = world
        .resource_mut::<Messages<RestartConfirmed>>()
        .drain()
        .next()
        .is_some();
    if !requested
        || exit_requested(world)
        || !matches!(*world.resource::<WorldSwitch>(), WorldSwitch::Active)
    {
        return;
    }
    let runtime = world.resource::<ClientRuntime>();
    if runtime.smoke_active()
        || runtime.display().is_none()
        || !world.contains_resource::<ClientSession>()
    {
        return;
    }
    drop(world.remove_resource::<ClientSession>());
    let scene = world
        .remove_resource::<NaturalScene>()
        .map(|scene| scene.begin_retirement(&mut world.commands()));
    // 当帧的世界调度与渲染提取都只看到已经隐藏的旧场景。
    world.flush();
    let owner = world.non_send::<WorldOwner>().clone();
    let cpu = match owner.begin(&mut world.resource_mut::<ClientRuntime>()) {
        Ok(()) => CpuProgress::Waiting,
        Err(reason) => {
            owner.fail(reason.to_owned());
            CpuProgress::Failed
        }
    };
    *world.resource_mut::<WorldSwitch>() = if scene.is_some() {
        WorldSwitch::Retiring(RetiringWorld { scene, cpu })
    } else {
        owner.fail("在位世界缺少场景".to_owned());
        WorldSwitch::Failed { _scene: None }
    };
}

fn advance(
    mut phase: ResMut<WorldSwitch>,
    owner: NonSendMut<WorldOwner>,
    mut assets: SceneAssetResources<'_>,
    mut terrain: ResMut<TerrainResources>,
    mut commands: Commands,
    exit: Res<Messages<AppExit>>,
) {
    if !exit.into_inner().is_empty() {
        return;
    }
    let WorldSwitch::Retiring(RetiringWorld { scene, cpu }) = phase.as_mut() else {
        return;
    };
    let owner = owner.into_inner();
    if *cpu == CpuProgress::Waiting
        && let Some(failures) = owner.poll()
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
            CpuProgress::Finished => *phase = WorldSwitch::Retired,
            CpuProgress::Failed => *phase = WorldSwitch::Failed { _scene: None },
        }
    }
}
