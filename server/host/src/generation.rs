use std::{fmt, num::NonZeroUsize, sync::Arc};

use compute::{
    ComputeExecutor, ComputeShutdown, ComputeTask, SubmitRejected as ComputeSubmitRejected,
    TaskEvent, TaskInput,
};
use crossbeam_channel::TryRecvError;
use rayon::ThreadPool;
use space::ChunkKey;
use storage::ChunkLoader;
use world::{GenerationCompletion, GenerationJob};
use world_state::WorldRun;
use worldgen::Generator;

/// 后台生成执行器的致命故障，宿主必须结束关联世界运行而非继续发布回报。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerationFault {
    /// 发生故障的世界与启动世代。
    pub run: WorldRun,
    /// 具体任务的区域，任务域缓存清理故障没有区域键。
    pub key: Option<ChunkKey>,
    /// 后台异常或缓冲交接失败的原因。
    pub message: String,
}
impl fmt::Display for GenerationFault {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(key) = self.key {
            write!(
                formatter,
                "世界运行 {:?} 中区域 {key:?} 的后台生成失败：{}",
                self.run, self.message
            )
        } else {
            write!(
                formatter,
                "世界运行 {:?} 的生成任务域清理失败：{}",
                self.run, self.message
            )
        }
    }
}
impl std::error::Error for GenerationFault {}

/// 宿主从执行器取得的明确结果。
#[derive(Debug)]
#[must_use = "宿主必须安装或拒绝完成结果，遇到致命故障则结束关联世界运行"]
pub enum GenerationEvent {
    /// 正常或显式取消的完成结果，交还原驻留所有者。
    Completed(GenerationCompletion),
    /// 执行器已失败，不能继续当前世界运行。
    Failed(GenerationFault),
}

/// 非阻塞任务接纳被拒绝，始终归还原请求，便于发送取消确认。
#[derive(Debug)]
pub enum SubmitRejected<G: Generator> {
    /// 执行中、排队和未消费回报的总数已达容量。
    Full(GenerationJob<G>),
    /// 执行器发生致命故障，停止接纳。
    Failed(GenerationJob<G>),
    /// 任务不属于此执行器绑定的世界运行。
    WrongRun(GenerationJob<G>),
}
impl<G: Generator> SubmitRejected<G> {
    /// 取回尚未执行的请求，调用方可取消并归还其驻留容量。
    pub fn into_job(self) -> GenerationJob<G> {
        match self {
            Self::Full(job) | Self::Failed(job) | Self::WrongRun(job) => job,
        }
    }
}

#[derive(Clone, Copy)]
struct GenerationKey {
    run: WorldRun,
    key: ChunkKey,
}
struct GenerationWork<G: Generator> {
    job: GenerationJob<G>,
    loader: Option<ChunkLoader>,
}
impl<G: Generator + 'static> ComputeTask for GenerationWork<G>
where
    G::Scratch: Send,
{
    type Scratch = G::Scratch;
    type Output = GenerationCompletion;

    fn execute(self, scratch: &mut Self::Scratch) -> Self::Output {
        match self.loader {
            Some(loader) => self.job.run_with(scratch, |key, generation, baseline| {
                match loader.load(key, generation, baseline) {
                    Ok(snapshot) => Ok(world::LoadOutcome::Ready(snapshot)),
                    Err(storage::StorageError::UnconfirmedRead) => Ok(world::LoadOutcome::Deferred),
                    Err(error) => Err(error),
                }
            }),
            None => self.job.run(scratch),
        }
    }
    fn cancel(self) -> Self::Output {
        self.job.cancel()
    }
}

/// 校验生成运行来源并将通用计算回报解释为生成事件，不让共享层决定世界故障策略。
///
/// 注入的 Rayon 池仍显式可见。接纳、缓冲和非阻塞关闭只由 compute 维护一份实现。
pub struct GenerationExecutor<G: Generator + 'static>
where
    G::Scratch: Send,
{
    run: WorldRun,
    loader: Option<ChunkLoader>,
    executor: ComputeExecutor<GenerationKey, GenerationWork<G>>,
}
impl<G: Generator + 'static> GenerationExecutor<G>
where
    G::Scratch: Send,
{
    /// 绑定本次生成任务域，计算容量不改变宿主共用的 CPU 线程预算。
    #[must_use]
    pub fn new(run: WorldRun, pool: Arc<ThreadPool>, capacity: NonZeroUsize) -> Self {
        Self {
            run,
            loader: None,
            executor: ComputeExecutor::new(pool, capacity),
        }
    }

    /// 绑定本次生成任务域及只读存档恢复器，计算线程生成基线后直接叠加已存差异。
    #[must_use]
    pub fn with_loader(
        run: WorldRun,
        pool: Arc<ThreadPool>,
        capacity: NonZeroUsize,
        loader: ChunkLoader,
    ) -> Self {
        Self {
            run,
            loader: Some(loader),
            executor: ComputeExecutor::new(pool, capacity),
        }
    }

    /// 绑定的世界与启动世代，其他运行的任务不能消耗本执行器容量。
    #[must_use]
    pub const fn run_id(&self) -> WorldRun {
        self.run
    }

    /// 先校验领域运行来源，再非阻塞接纳，拒绝时保留原驻留凭证。
    ///
    /// # Errors
    ///
    /// 运行不符、容量不足或执行器已失败时归还原请求，调用方仍须确认取消。
    pub fn try_submit(&self, job: GenerationJob<G>) -> Result<(), SubmitRejected<G>> {
        let run = job.run_id();
        #[cfg(feature = "profiling")]
        let profile_chunk = job.key();
        #[cfg(feature = "profiling")]
        let profile_input = job.input_id();
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(
            target: "verdantor::profiling",
            "host.generation.submit",
            world_run = ?run,
            chunk = ?job.key(),
            generation_input = ?job.input_id(),
        )
        .entered();
        if run != self.run {
            #[cfg(feature = "profiling")]
            tracing::info!(target: "verdantor::profiling", world_run = ?run, chunk = ?profile_chunk, generation_input = ?profile_input, outcome = "wrong_run", "host.generation.submit.result");
            return Err(SubmitRejected::WrongRun(job));
        }
        let key = GenerationKey {
            run,
            key: job.key(),
        };
        let work = GenerationWork {
            job,
            loader: self.loader.clone(),
        };
        match self.executor.try_submit(TaskInput::new(key, work)) {
            Ok(()) => {
                #[cfg(feature = "profiling")]
                tracing::info!(target: "verdantor::profiling", world_run = ?run, chunk = ?profile_chunk, generation_input = ?profile_input, outcome = "accepted", "host.generation.submit.result");
                Ok(())
            }
            Err(ComputeSubmitRejected::Full(input)) => {
                #[cfg(feature = "profiling")]
                tracing::info!(target: "verdantor::profiling", world_run = ?run, chunk = ?profile_chunk, generation_input = ?profile_input, outcome = "capacity_full", "host.generation.submit.result");
                Err(SubmitRejected::Full(input.into_task().job))
            }
            Err(ComputeSubmitRejected::Failed(input)) => {
                #[cfg(feature = "profiling")]
                tracing::info!(target: "verdantor::profiling", world_run = ?run, chunk = ?profile_chunk, generation_input = ?profile_input, outcome = "executor_failed", "host.generation.submit.result");
                Err(SubmitRejected::Failed(input.into_task().job))
            }
        }
    }

    /// 取走一次生成回报，只归还计算容量，驻留容量仍由领域完成确认归还。
    ///
    /// # Errors
    ///
    /// 当前无回报或计算域已排空退出。
    pub fn try_receive(&self) -> Result<GenerationEvent, TryRecvError> {
        self.executor
            .try_receive()
            .map(|event| generation_event(self.run, event))
    }

    /// 请求停止并移交可在池外等待的凭证，不在析构中等待计算。
    pub fn shutdown(self) -> GenerationShutdown {
        GenerationShutdown {
            run: self.run,
            inner: self.executor.shutdown(),
        }
    }
    /// 已接纳且尚未消费回报的任务数。
    #[must_use]
    pub fn accepted(&self) -> usize {
        self.executor.accepted()
    }
    /// 当前可接纳的任务数，故障后为零。
    #[must_use]
    pub fn remaining(&self) -> usize {
        self.executor.remaining()
    }
    /// 是否发生必须结束关联世界运行的计算故障。
    #[must_use]
    pub fn is_failed(&self) -> bool {
        self.executor.is_failed()
    }
}

/// 一个已经停止接纳的生成域，移交后在共享池外等待全部结果。
#[derive(Debug)]
#[must_use = "有序关闭需要在计算池外等待该凭证，并处理交回的结果"]
pub struct GenerationShutdown {
    run: WorldRun,
    inner: ComputeShutdown<GenerationKey, GenerationCompletion>,
}
impl GenerationShutdown {
    /// 等待后将全部通用计算回报映射为本运行的生成事件。
    ///
    /// # Errors
    ///
    /// 在本共享池工作线程调用时归还原凭证，不等待自身。
    pub fn wait(self) -> Result<Vec<GenerationEvent>, Self> {
        match self.inner.wait() {
            Ok(events) => Ok(events
                .into_iter()
                .map(|event| generation_event(self.run, event))
                .collect()),
            Err(inner) => Err(Self {
                run: self.run,
                inner,
            }),
        }
    }
}

fn generation_event(
    run: WorldRun,
    event: TaskEvent<GenerationKey, GenerationCompletion>,
) -> GenerationEvent {
    match event {
        TaskEvent::Completed { output, .. } => GenerationEvent::Completed(output),
        TaskEvent::Failed { key, message } => {
            let (run, key) = key.map_or((run, None), |source| (source.run, Some(source.key)));
            GenerationEvent::Failed(GenerationFault { run, key, message })
        }
    }
}

#[cfg(test)]
mod tests {
    use world_state::{RunEpoch, WorldId};

    use super::*;

    // 无区域标识的任务域故障保留所属世界运行，并以空区域标识报告。
    #[test]
    fn unkeyed_task_faults_preserve_the_world_run_without_inventing_a_region() {
        let run = WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(23)),
            epoch: RunEpoch::FIRST,
        };
        let event = generation_event(
            run,
            TaskEvent::Failed {
                key: None,
                message: "缓存清理故障".to_owned(),
            },
        );
        let GenerationEvent::Failed(fault) = event else {
            panic!("任务域故障");
        };
        assert_eq!(fault.run, run);
        assert_eq!(fault.key, None);
        assert!(fault.to_string().contains("任务域清理失败"));
    }
}
