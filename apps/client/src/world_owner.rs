use std::{cell::RefCell, rc::Rc, sync::Arc};

use bevy::log::error;
use host::ServerHandle;
use terrain_display::{DisplayShutdown, NaturalDisplay, NaturalView};

use crate::{
    connection::{ClientConnector, ConnectedClient},
    retirement::{CpuRetirement, PendingLaunch, RetirementWorker, uninstalled_world},
    runtime::ClientRuntime,
    startup::{Integrated, WorldFactory},
};

/// 进程外层和窗口调度共享 CPU 任务域的所有权；runner 结束后仍可收尾。
/// 只在主线程取得此句柄，装配和等待在池外线程进行。
#[derive(Clone)]
pub(crate) struct WorldOwner(Rc<RefCell<Option<CpuWorldOwner>>>);

struct CpuWorldOwner {
    slot: CpuSlot,
    factory: Arc<WorldFactory>,
    worker: RetirementWorker,
    failures: Vec<String>,
}

enum CpuSlot {
    Active(ServerHandle),
    Empty,
    Rejected(CpuRetirement),
    Starting(PendingLaunch),
}

pub(crate) struct WorldClient {
    pub connection: ConnectedClient,
    pub connector: ClientConnector,
    pub display: NaturalDisplay,
}

impl WorldOwner {
    pub(crate) fn new(host: ServerHandle, factory: WorldFactory, worker: RetirementWorker) -> Self {
        Self(Rc::new(RefCell::new(Some(CpuWorldOwner {
            slot: CpuSlot::Active(host),
            factory: Arc::new(factory),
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

    pub(crate) fn is_persistent(&self) -> bool {
        self.0
            .borrow()
            .as_ref()
            .is_some_and(|owner| owner.factory.is_persistent())
    }

    pub(crate) fn storage_status(&self) -> Option<storage::SaveStatus> {
        let shared = self.0.borrow();
        let CpuWorldOwner {
            slot: CpuSlot::Active(host),
            ..
        } = shared.as_ref()?
        else {
            return None;
        };
        host.storage_status()
    }

    pub(crate) fn retry_save(&self) -> bool {
        let shared = self.0.borrow();
        let Some(CpuWorldOwner {
            slot: CpuSlot::Active(host),
            ..
        }) = shared.as_ref()
        else {
            return false;
        };
        host.retry_save()
    }

    pub(crate) fn begin_drain(&self) -> bool {
        let shared = self.0.borrow();
        let Some(CpuWorldOwner {
            slot: CpuSlot::Active(host),
            ..
        }) = shared.as_ref()
        else {
            return false;
        };
        host.begin_drain();
        true
    }

    pub(crate) fn cancel_drain(&self) {
        let shared = self.0.borrow();
        if let Some(CpuWorldOwner {
            slot: CpuSlot::Active(host),
            ..
        }) = shared.as_ref()
        {
            host.cancel_drain();
        }
    }

    pub(crate) fn drain_status(&self) -> host::DrainStatus {
        let shared = self.0.borrow();
        let Some(CpuWorldOwner {
            slot: CpuSlot::Active(host),
            ..
        }) = shared.as_ref()
        else {
            return host::DrainStatus::Drained;
        };
        host.drain_status()
    }

    pub(crate) fn begin_retirement(&self, runtime: &mut ClientRuntime) -> Result<(), &'static str> {
        let mut shared = self.0.borrow_mut();
        let owner = shared.as_mut().ok_or("世界 CPU 关闭责任已被收取")?;
        let host = match std::mem::replace(&mut owner.slot, CpuSlot::Empty) {
            CpuSlot::Active(host) => host,
            other => {
                owner.slot = other;
                return Err("退役时缺少在位宿主");
            }
        };
        let host = {
            #[cfg(feature = "profiling")]
            let _stop = tracing::info_span!(target: "verdantor::profiling", "app.world_switch.request_host_stop").entered();
            host.shutdown()
        };
        let receipts = CpuRetirement {
            host,
            display: runtime.retire_world(),
        };
        #[cfg(feature = "profiling")]
        let _enqueue =
            tracing::info_span!(target: "verdantor::profiling", "app.world_switch.enqueue_retire")
                .entered();
        owner.worker.begin(receipts).map_err(|rejected| {
            owner.slot = CpuSlot::Rejected(rejected.receipts);
            rejected.reason
        })
    }

    pub(crate) fn poll_retirement(&self) -> Option<Vec<String>> {
        self.0.borrow_mut().as_mut()?.worker.poll()
    }

    pub(crate) fn begin_launch(&self, mode: NaturalView) -> Result<(), &'static str> {
        let mut shared = self.0.borrow_mut();
        let owner = shared.as_mut().ok_or("世界 CPU 关闭责任已被收取")?;
        if !matches!(owner.slot, CpuSlot::Empty) {
            return Err("新世界装配需要空的宿主槽位");
        }
        let launch = owner
            .worker
            .begin_launch(Arc::clone(&owner.factory), mode)?;
        owner.slot = CpuSlot::Starting(launch);
        Ok(())
    }

    pub(crate) fn poll_launch(&self) -> Result<Option<WorldClient>, String> {
        let mut shared = self.0.borrow_mut();
        let owner = shared
            .as_mut()
            .ok_or_else(|| "世界 CPU 关闭责任已被收取".to_owned())?;
        let CpuSlot::Starting(launch) = &owner.slot else {
            return Err("缺少在途新世界装配".to_owned());
        };
        let Some(result) = launch.poll() else {
            return Ok(None);
        };
        owner.slot = CpuSlot::Empty;
        let Integrated {
            host,
            connection,
            connector,
            display,
            ..
        } = result?;
        // 交给窗口的只有客户端资源；宿主始终受外层关闭责任保护。
        owner.slot = CpuSlot::Active(host);
        Ok(Some(WorldClient {
            connection,
            connector,
            display,
        }))
    }

    #[cfg(test)]
    pub(crate) fn wait_through_queued_work(&self) {
        self.0
            .borrow()
            .as_ref()
            .unwrap()
            .worker
            .wait_through_queued_work();
    }

    pub(crate) fn fail(&self, message: String) {
        error!("临时世界切换失败：{message}");
        if let Some(owner) = self.0.borrow_mut().as_mut() {
            owner.failures.push(message);
        }
    }

    /// App 已返回或展开。待装配的运行结果也须收齐；GPU 随窗口渲染器结束。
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
                CpuSlot::Starting(launch) => match launch.wait() {
                    Ok(world) => Some(uninstalled_world(world)),
                    Err(reason) => {
                        failures.push(reason);
                        None
                    }
                },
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
