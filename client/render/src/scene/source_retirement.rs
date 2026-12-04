//! 在场景调度之外回收已经撤下的区块来源。

use std::{
    sync::Arc,
    thread::{self, JoinHandle},
};

use crossbeam_channel::{Receiver, Sender, TryRecvError, bounded};
use world_state::SourceManifest;

use super::SceneError;

type Batch = Vec<Arc<SourceManifest>>;

pub(super) struct Reclaimer {
    input: Option<Sender<Batch>>,
    completed: Receiver<()>,
    thread: Option<JoinHandle<()>>,
    pending: bool,
    // 移交失败时由仍在位的退役场景持有这批来源，随故障场景退出收尾。
    rejected: Option<Batch>,
    failed: bool,
}

impl Reclaimer {
    pub(super) fn start() -> Result<Self, SceneError> {
        Self::spawn(|| {})
    }

    fn spawn(before_work: impl FnOnce() + Send + 'static) -> Result<Self, SceneError> {
        let (input, batches) = bounded::<Batch>(1);
        let (complete, completed) = bounded(1);
        let thread = thread::Builder::new()
            .name("verdantor-scene-sources".to_owned())
            .spawn(move || {
                before_work();
                for batch in batches {
                    {
                        #[cfg(feature = "profiling-detailed")]
                        let _span = tracing::info_span!(
                            target: "verdantor::profiling",
                            "render.scene.retire_source_batch",
                            entries = batch.len()
                        )
                        .entered();
                        drop(batch);
                    }
                    // 主线程收取上一批的回报之后才提交下一批，回报槽始终有空间。
                    if complete.send(()).is_err() {
                        break;
                    }
                }
            })
            .map_err(|error| failure(error.to_string()))?;
        Ok(Self {
            input: Some(input),
            completed,
            thread: Some(thread),
            pending: false,
            rejected: None,
            failed: false,
        })
    }

    pub(super) fn ready(&mut self) -> Result<bool, SceneError> {
        if self.rejected.is_some() || self.input.is_none() {
            return Err(unavailable());
        }
        if self.pending {
            match self.completed.try_recv() {
                Ok(()) => self.pending = false,
                Err(TryRecvError::Empty) => return Ok(false),
                Err(TryRecvError::Disconnected) => return Err(unavailable()),
            }
        }
        Ok(true)
    }

    pub(super) fn submit(&mut self, batch: Batch) -> Result<(), SceneError> {
        let Some(input) = self.input.as_ref().filter(|_| !self.pending) else {
            self.rejected = Some(batch);
            return Err(unavailable());
        };
        if let Err(returned) = input.try_send(batch) {
            self.rejected = Some(returned.into_inner());
            return Err(unavailable());
        }
        self.pending = true;
        Ok(())
    }

    pub(super) fn finish(&mut self) -> Result<bool, SceneError> {
        self.input.take();
        if self
            .thread
            .as_ref()
            .is_some_and(|thread| !thread.is_finished())
        {
            return Ok(false);
        }
        if let Some(thread) = self.thread.take() {
            self.failed = thread.join().is_err();
        }
        if self.failed || self.rejected.is_some() {
            return Err(unavailable());
        }
        Ok(true)
    }
}

impl Drop for Reclaimer {
    fn drop(&mut self) {
        // 正常重开只轮询已退出的线程；窗口退出时收齐已提交批次。
        self.input.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn failure(message: String) -> SceneError {
    SceneError::SourceRetirement { message }
}

fn unavailable() -> SceneError {
    failure("未取得场景来源回收结果".to_owned())
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use world_state::{RunEpoch, WorldId, WorldRun};

    use super::*;

    fn manifest() -> Arc<SourceManifest> {
        Arc::new(SourceManifest::new(
            WorldRun {
                world: WorldId::new(uuid::Uuid::nil()),
                epoch: RunEpoch::FIRST,
            },
            Arc::new(content::compile(&[]).unwrap()),
        ))
    }

    // 上一批仍被后台持有时，主线程既不接纳新批次，也不报告退役完成。
    #[test]
    fn pending_sources_hold_the_slot_and_retirement_receipt() {
        let (signal, gate) = bounded(1);
        let mut reclaimer = Reclaimer::spawn(move || {
            let _ = gate.recv_timeout(Duration::from_secs(10));
        })
        .unwrap();
        // 断言失败时先断开门闩，再销毁正在等待的回收者。
        let resume = signal;
        let source = manifest();
        let weak = Arc::downgrade(&source);
        assert!(reclaimer.ready().unwrap());
        reclaimer.submit(vec![source]).unwrap();
        assert!(!reclaimer.ready().unwrap());
        assert!(!reclaimer.finish().unwrap());
        assert_eq!(weak.strong_count(), 1);
        resume.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while !reclaimer.finish().unwrap() {
            assert!(Instant::now() < deadline, "后台没有完成场景来源回收");
            thread::yield_now();
        }
        assert_eq!(weak.strong_count(), 0);
    }

    // 后台失联时保留未接纳的来源，退役不能误报完成。
    #[test]
    fn disconnected_reclaimer_retains_rejected_sources() {
        let mut reclaimer = Reclaimer::spawn(|| panic!("模拟回收线程故障")).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while !reclaimer.thread.as_ref().unwrap().is_finished() {
            assert!(Instant::now() < deadline, "模拟故障的线程没有退出");
            thread::yield_now();
        }
        let source = manifest();
        let weak = Arc::downgrade(&source);
        assert!(reclaimer.submit(vec![source]).is_err());
        assert_eq!(weak.strong_count(), 1);
        assert!(matches!(
            reclaimer.finish(),
            Err(SceneError::SourceRetirement { .. })
        ));
    }

    // 退出销毁回收者时，已接纳的来源须在返回前全部回收。
    #[test]
    fn dropping_reclaimer_drains_the_submitted_batch() {
        let mut reclaimer = Reclaimer::start().unwrap();
        let source = manifest();
        let weak = Arc::downgrade(&source);
        reclaimer.submit(vec![source]).unwrap();
        drop(reclaimer);
        assert_eq!(weak.strong_count(), 0);
    }
}
