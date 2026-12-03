use std::{
    io,
    sync::{Arc, mpsc},
    thread::{self, JoinHandle},
};

use host::{ServerExitReason, ServerShutdown};
use terrain_display::{DisplayShutdown, NaturalView};

use crate::startup::{Integrated, WorldFactory};

/// 一个世界的 CPU 关闭凭证。GPU 场景由渲染调度单独退役。
pub(crate) struct CpuRetirement {
    pub host: ServerShutdown,
    pub display: Option<DisplayShutdown>,
}

impl CpuRetirement {
    fn wait(self) -> Vec<String> {
        let mut failures = Vec::new();
        if let Some(display) = self.display {
            #[cfg(feature = "profiling")]
            let _wait = tracing::info_span!(target: "verdantor::profiling", "app.world_switch.wait_display_cpu").entered();
            match display.wait() {
                Ok(end) => {
                    if let Some(fault) = end.fault {
                        failures.push(format!("显示任务域关闭失败：{fault}"));
                    }
                }
                Err(_receipt) => failures.push("当前线程不能等待显示任务域关闭".to_owned()),
            }
        }
        let host = {
            #[cfg(feature = "profiling")]
            let _wait = tracing::info_span!(target: "verdantor::profiling", "app.world_switch.wait_host_cpu").entered();
            self.host.wait()
        };
        match host {
            Ok(end) => {
                if let ServerExitReason::Failed(fault) = end.reason {
                    failures.push(format!("服务端运行失败：{fault}"));
                }
            }
            Err(_receipt) => failures.push("当前线程不能等待服务端关闭".to_owned()),
        }
        failures
    }
}

type LaunchResult = Result<Integrated, String>;

pub(crate) struct PendingLaunch(mpsc::Receiver<LaunchResult>);

impl PendingLaunch {
    pub(crate) fn poll(&self) -> Option<LaunchResult> {
        match self.0.try_recv() {
            Ok(result) => Some(result),
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => Some(Err(missing_launch_result())),
        }
    }

    pub(crate) fn wait(self) -> LaunchResult {
        self.0
            .recv()
            .unwrap_or_else(|_| Err(missing_launch_result()))
    }
}

fn missing_launch_result() -> String {
    "未取得新世界装配结果".to_owned()
}

enum WorkerRequest {
    Retire {
        receipts: CpuRetirement,
        complete: mpsc::SyncSender<Vec<String>>,
    },
    Launch {
        factory: Arc<WorldFactory>,
        mode: NaturalView,
        complete: mpsc::SyncSender<LaunchResult>,
    },
    #[cfg(test)]
    Barrier(mpsc::Sender<()>),
}

struct WorkerThread {
    input: mpsc::SyncSender<WorkerRequest>,
    handle: JoinHandle<()>,
}

pub(crate) struct RetirementRejected {
    pub receipts: CpuRetirement,
    pub reason: &'static str,
}

/// 在启动任何世界任务前建立池外回收线程。外层持有唯一的待收结果；
/// 一轮退役终态被收取后才可提交下一轮，窗口退出时也可继续等待。
pub(crate) struct RetirementWorker {
    thread: Option<WorkerThread>,
    pending: Option<mpsc::Receiver<Vec<String>>>,
}

impl RetirementWorker {
    pub(crate) fn start() -> io::Result<Self> {
        Self::spawn(|| {})
    }

    #[cfg(test)]
    pub(crate) fn start_paused() -> io::Result<(Self, mpsc::Sender<()>)> {
        let (release, paused) = mpsc::channel();
        let worker = Self::spawn(move || {
            let _ = paused.recv();
        })?;
        Ok((worker, release))
    }

    fn spawn(before_work: impl FnOnce() + Send + 'static) -> io::Result<Self> {
        let (input, tasks) = mpsc::sync_channel(1);
        let handle = thread::Builder::new()
            .name("verdantor-world-retirement".to_owned())
            .spawn(move || {
                before_work();
                retire_worlds(tasks);
            })?;
        Ok(Self {
            thread: Some(WorkerThread { input, handle }),
            pending: None,
        })
    }

    pub(crate) fn begin(&mut self, receipts: CpuRetirement) -> Result<(), RetirementRejected> {
        if self.pending.is_some() {
            return Err(RetirementRejected {
                receipts,
                reason: "上一轮世界退役终态尚未收取",
            });
        }
        let Some(thread) = &self.thread else {
            return Err(RetirementRejected {
                receipts,
                reason: "世界退役线程已经关闭",
            });
        };
        let (complete, result) = mpsc::sync_channel(1);
        if let Err(error) = thread
            .input
            .try_send(WorkerRequest::Retire { receipts, complete })
        {
            let (request, reason) = match error {
                mpsc::TrySendError::Full(request) => (request, "世界退役线程的移交槽已占用"),
                mpsc::TrySendError::Disconnected(request) => {
                    (request, "世界退役线程未接收关闭凭证")
                }
            };
            let WorkerRequest::Retire { receipts, .. } = request else {
                unreachable!("try_send 原样退回提交的退役请求");
            };
            return Err(RetirementRejected { receipts, reason });
        }
        self.pending = Some(result);
        Ok(())
    }

    pub(crate) fn begin_launch(
        &self,
        factory: Arc<WorldFactory>,
        mode: NaturalView,
    ) -> Result<PendingLaunch, &'static str> {
        if self.pending.is_some() {
            return Err("上一轮世界退役终态尚未收取");
        }
        let thread = self.thread.as_ref().ok_or("世界任务线程已经关闭")?;
        let (complete, result) = mpsc::sync_channel(1);
        thread
            .input
            .try_send(WorkerRequest::Launch {
                factory,
                mode,
                complete,
            })
            .map_err(|error| match error {
                mpsc::TrySendError::Full(_) => "世界任务线程的移交槽已占用",
                mpsc::TrySendError::Disconnected(_) => "世界任务线程未接收启动请求",
            })?;
        Ok(PendingLaunch(result))
    }

    #[cfg(test)]
    pub(crate) fn wait_through_queued_work(&self) {
        let (signal, ready) = mpsc::channel();
        if self
            .thread
            .as_ref()
            .unwrap()
            .input
            .send(WorkerRequest::Barrier(signal))
            .is_err()
        {
            panic!("池外线程已结束，未接收测试屏障");
        }
        ready
            .recv_timeout(std::time::Duration::from_secs(30))
            .unwrap();
    }

    pub(crate) fn poll(&mut self) -> Option<Vec<String>> {
        match self.pending.as_ref()?.try_recv() {
            Err(mpsc::TryRecvError::Empty) => None,
            result => {
                self.pending = None;
                Some(result.unwrap_or_else(|_| missing_report()))
            }
        }
    }

    fn wait(&mut self) -> Vec<String> {
        if let Some(report) = self.poll() {
            return report;
        }
        self.pending.take().map_or_else(missing_report, |result| {
            result.recv().unwrap_or_else(|_| missing_report())
        })
    }

    /// 退出时在应用外层收齐待处理轮次，再移交仍在位世界的关闭凭证。
    pub(crate) fn finish(mut self, retirement: Option<CpuRetirement>) -> Vec<String> {
        let mut failures = Vec::new();
        if self.pending.is_some() {
            failures.extend(self.wait());
        }
        if let Some(retirement) = retirement {
            match self.begin(retirement) {
                Ok(()) => failures.extend(self.wait()),
                Err(rejected) => {
                    failures.push(rejected.reason.to_owned());
                    // 应用外层本身在池外；拒收的原凭证仍可在此回收。
                    failures.extend(rejected.receipts.wait());
                }
            }
        }
        if self.join().is_err() {
            failures.push("世界退役线程异常退出".to_owned());
        }
        failures
    }

    fn join(&mut self) -> thread::Result<()> {
        if let Some(WorkerThread { input, handle }) = self.thread.take() {
            drop(input);
            handle.join()?;
        }
        Ok(())
    }
}

impl Drop for RetirementWorker {
    fn drop(&mut self) {
        let _ = self.join();
    }
}

fn retire_worlds(requests: mpsc::Receiver<WorkerRequest>) {
    for request in requests {
        // 每一轮独享一个结果槽；接收方即使正在退出，发送也无需等待取件。
        match request {
            WorkerRequest::Retire { receipts, complete } => {
                #[cfg(feature = "profiling")]
                let _retire = tracing::info_span!(target: "verdantor::profiling", "app.world_switch.retire_worker").entered();
                let _ = complete.send(receipts.wait());
            }
            WorkerRequest::Launch {
                factory,
                mode,
                complete,
            } => {
                let result = {
                    #[cfg(feature = "profiling")]
                    let _launch = tracing::info_span!(target: "verdantor::profiling", "app.world_switch.launch_worker").entered();
                    factory.launch(mode).map_err(|error| error.to_string())
                };
                if let Err(mpsc::SendError(Ok(world))) = complete.send(result) {
                    let _ = uninstalled_world(world).wait();
                }
            }
            #[cfg(test)]
            WorkerRequest::Barrier(ready) => {
                let _ = ready.send(());
            }
        }
    }
}

pub(crate) fn uninstalled_world(world: Integrated) -> CpuRetirement {
    drop(world.connection);
    CpuRetirement {
        host: world.host.shutdown(),
        display: Some(world.display.shutdown()),
    }
}

fn missing_report() -> Vec<String> {
    vec!["未取得世界退役终态".to_owned()]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        config::{ContentInput, Options, ViewDistance},
        startup::{Integrated, start},
    };

    fn receipts(integrated: Integrated) -> CpuRetirement {
        drop(integrated.connection);
        CpuRetirement {
            host: integrated.host.shutdown(),
            display: Some(integrated.display.shutdown()),
        }
    }

    // 在途轮询立即返回，拒收保留原凭证，外层退出时仍按顺序收齐两轮终态。
    #[test]
    fn a_pending_retirement_keeps_its_slot_and_exit_drains_the_next_round() {
        let options = Options {
            content: ContentInput::Packs(vec![
                std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("../../content/verdantor.base"),
            ]),
            view_distance: ViewDistance::new(16.0).unwrap(),
            ..Options::parse([]).unwrap().unwrap()
        };
        let (factory, first) = start(&options).unwrap();
        let second = factory.launch(options.mesher).unwrap();
        let (input, requests) = mpsc::sync_channel(1);
        let (release, ready) = mpsc::sync_channel(1);
        let handle = thread::spawn(move || {
            let _ = ready.recv();
            retire_worlds(requests);
        });
        let mut worker = RetirementWorker {
            thread: Some(WorkerThread { input, handle }),
            pending: None,
        };

        let first = worker.begin(receipts(first));
        let polled = worker.poll();
        let second = worker.begin(receipts(second));
        release.send(()).unwrap();
        assert!(first.is_ok());
        assert!(polled.is_none());
        let Err(rejected) = second else {
            panic!("上一轮尚未收取，应退还第二轮关闭凭证");
        };
        assert_eq!(rejected.reason, "上一轮世界退役终态尚未收取");
        assert!(worker.finish(Some(rejected.receipts)).is_empty());
    }
}
