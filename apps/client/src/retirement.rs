use std::{
    io,
    sync::mpsc,
    thread::{self, JoinHandle},
};

use host::{ServerExitReason, ServerShutdown};
use render::DisplayShutdown;

/// 一个世界的 CPU 关闭凭证。GPU 场景由渲染调度单独退役。
pub(crate) struct CpuRetirement {
    pub host: ServerShutdown,
    pub display: Option<DisplayShutdown>,
}

impl CpuRetirement {
    fn wait(self) -> Vec<String> {
        let mut failures = Vec::new();
        if let Some(display) = self.display {
            match display.wait() {
                Ok(end) => {
                    if let Some(fault) = end.fault {
                        failures.push(format!("显示任务域关闭失败：{fault}"));
                    }
                }
                Err(_receipt) => failures.push("当前线程不能等待显示任务域关闭".to_owned()),
            }
        }
        match self.host.wait() {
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

/// 在启动任何世界任务前建好池外线程，避免线程创建失败时遗失关闭凭证。
/// 一次任务的终态由线程句柄持有，窗口结束后仍可等待。
pub(crate) struct RetirementWorker {
    input: Option<mpsc::SyncSender<CpuRetirement>>,
    thread: Option<JoinHandle<Option<Vec<String>>>>,
}

impl RetirementWorker {
    pub(crate) fn start() -> io::Result<Self> {
        let (input, tasks) = mpsc::sync_channel::<CpuRetirement>(1);
        let thread = thread::Builder::new()
            .name("verdantor-world-retirement".to_owned())
            .spawn(move || tasks.recv().ok().map(CpuRetirement::wait))?;
        Ok(Self {
            input: Some(input),
            thread: Some(thread),
        })
    }

    /// 从应用外层移交并等候退出；发送失败时原地回收仍由外层持有的凭证。
    pub(crate) fn finish(mut self, retirement: CpuRetirement) -> Vec<String> {
        let mut failures = Vec::new();
        if let Some(input) = self.input.take() {
            if let Err(mpsc::SendError(retirement)) = input.send(retirement) {
                failures.push("世界退役线程未接收关闭凭证".to_owned());
                failures.extend(retirement.wait());
            }
        } else {
            failures.push("世界退役线程缺少移交入口".to_owned());
            failures.extend(retirement.wait());
        }
        match self.thread.take().map(JoinHandle::join) {
            Some(Ok(Some(report))) => failures.extend(report),
            Some(Ok(None)) | None => failures.push("未取得世界退役终态".to_owned()),
            Some(Err(_)) => failures.push("世界退役线程异常退出".to_owned()),
        }
        failures
    }
}

impl Drop for RetirementWorker {
    fn drop(&mut self) {
        // 启动或装配提前失败时，关闭空输入并回收池外线程。
        drop(self.input.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
