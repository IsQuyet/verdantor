use std::{
    any::Any,
    fmt,
    num::NonZeroUsize,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use crossbeam_channel::{Receiver, Sender, TryRecvError, bounded};
use rayon::ThreadPool;
use space::ChunkKey;
use world::{GenerationCompletion, GenerationJob};
use worldgen::Generator;

/// 后台生成执行器的致命故障，宿主必须结束关联世界运行而非继续发布回报。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerationFault {
    /// 发生故障的任务区域。
    pub key: ChunkKey,
    /// 后台异常或缓冲交接失败的原因。
    pub message: String,
}
impl fmt::Display for GenerationFault {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "区域 {:?} 的后台生成失败：{}",
            self.key, self.message
        )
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

/// 非阻塞任务接纳失败，始终归还原请求，便于发送取消确认。
#[derive(Debug)]
pub enum SubmitError<G: Generator> {
    /// 执行中、排队和未消费回报的总数已达容量。
    Full(GenerationJob<G>),
    /// 执行器发生致命故障，停止接纳。
    Failed(GenerationJob<G>),
}
impl<G: Generator> SubmitError<G> {
    /// 取回尚未执行的请求，调用方可取消并归还其驻留容量。
    pub fn into_job(self) -> GenerationJob<G> {
        match self {
            Self::Full(job) | Self::Failed(job) => job,
        }
    }
}

struct State {
    accepted: AtomicUsize,
    failed: AtomicBool,
}
struct Permit(Arc<State>);
impl Drop for Permit {
    fn drop(&mut self) {
        self.0.accepted.fetch_sub(1, Ordering::AcqRel);
    }
}
struct Finished {
    event: GenerationEvent,
    permit: Permit,
}

/// 使用宿主注入的共享 Rayon 线程池，不自行创建另一组全核工作线程。
///
/// 容量覆盖已接纳的排队任务、执行任务和未取走的回报。每个接纳项持有一个凭证，
/// 工作完成不会提前归还容量。工作缓冲按该容量保守配备并复用。
///
/// 丢弃执行器会排空回报并等待本执行器接纳的任务退出，用于结束关联世界运行。
/// 单个未提交任务应通过返回的请求发送取消确认，不以丢弃执行器代替。
pub struct GenerationExecutor<G: Generator + 'static>
where
    G::Scratch: Send,
{
    pool: Arc<ThreadPool>,
    capacity: NonZeroUsize,
    state: Arc<State>,
    scratch: Arc<Mutex<Vec<G::Scratch>>>,
    sender: Option<Sender<Finished>>,
    receiver: Option<Receiver<Finished>>,
}

impl<G: Generator + 'static> GenerationExecutor<G>
where
    G::Scratch: Send,
{
    /// 将生成任务接入现有计算池，线程数及跨用途 CPU 预算由宿主统一配置。
    #[must_use]
    pub fn new(pool: Arc<ThreadPool>, capacity: NonZeroUsize) -> Self {
        let (sender, receiver) = bounded(capacity.get());
        Self {
            pool,
            capacity,
            state: Arc::new(State {
                accepted: AtomicUsize::new(0),
                failed: AtomicBool::new(false),
            }),
            scratch: Arc::new(Mutex::new(
                (0..capacity.get()).map(|_| G::Scratch::default()).collect(),
            )),
            sender: Some(sender),
            receiver: Some(receiver),
        }
    }

    /// 非阻塞接纳一次任务，不等待工作线程或回报消费者。
    ///
    /// # Errors
    ///
    /// 容量不足或执行器已失败时归还原请求，不隐式丢弃其驻留凭证。
    pub fn try_submit(&self, job: GenerationJob<G>) -> Result<(), SubmitError<G>> {
        if self.is_failed() {
            return Err(SubmitError::Failed(job));
        }
        let Some(sender) = &self.sender else {
            return Err(SubmitError::Failed(job));
        };
        if self
            .state
            .accepted
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                (count < self.capacity.get()).then(|| count + 1)
            })
            .is_err()
        {
            return Err(SubmitError::Full(job));
        }
        let permit = Permit(Arc::clone(&self.state));
        let state = Arc::clone(&self.state);
        let scratch = Arc::clone(&self.scratch);
        let sender = sender.clone();
        self.pool.spawn(move || {
            let key = job.key();
            let event = if state.failed.load(Ordering::Acquire) {
                GenerationEvent::Completed(job.cancel())
            } else {
                // 捕获范围不含世界写入。异常中的工作缓冲会被丢弃，不会重新放回复用池。
                let output = catch_unwind(AssertUnwindSafe(|| -> Result<_, &'static str> {
                    let mut buffer = {
                        let mut available = scratch.lock().map_err(|_| "工作缓冲池锁中毒")?;
                        available.pop().ok_or("工作缓冲与接纳容量不一致")?
                    };
                    let completion = job.run(&mut buffer);
                    scratch.lock().map_err(|_| "工作缓冲归还失败")?.push(buffer);
                    Ok(completion)
                }));
                match output {
                    Ok(Ok(completion)) => GenerationEvent::Completed(completion),
                    Ok(Err(message)) => GenerationEvent::Failed(GenerationFault {
                        key,
                        message: message.to_owned(),
                    }),
                    Err(payload) => GenerationEvent::Failed(GenerationFault {
                        key,
                        message: panic_message(payload),
                    }),
                }
            };
            if matches!(event, GenerationEvent::Failed(_)) {
                state.failed.store(true, Ordering::Release);
            }
            // 每个未消费回报仍持有接纳凭证，因此回报容量足以容纳所有已接纳任务。
            // 关闭期间仍由宿主排空回报，工作线程归还最后一个发送端即表示任务域结束。
            let _ = sender.send(Finished { event, permit });
        });
        Ok(())
    }

    /// 非阻塞取得一次回报，取走时归还执行器容量，驻留容量另由完成确认归还。
    ///
    /// # Errors
    ///
    /// 暂无回报时返回 Empty，回报端已关闭时返回 Disconnected。
    pub fn try_receive(&self) -> Result<GenerationEvent, TryRecvError> {
        let receiver = self.receiver.as_ref().ok_or(TryRecvError::Disconnected)?;
        let Finished { event, permit } = receiver.try_recv()?;
        drop(permit);
        Ok(event)
    }

    /// 已接纳但尚未取走回报的任务数。
    #[must_use]
    pub fn accepted(&self) -> usize {
        self.state.accepted.load(Ordering::Acquire)
    }

    /// 当前还能接纳的任务数，失败后恒为零。
    #[must_use]
    pub fn remaining(&self) -> usize {
        if self.is_failed() {
            0
        } else {
            self.capacity.get() - self.accepted()
        }
    }

    /// 是否发生必须结束关联世界运行的后台故障。
    #[must_use]
    pub fn is_failed(&self) -> bool {
        self.state.failed.load(Ordering::Acquire)
    }
}

impl<G: Generator + 'static> Drop for GenerationExecutor<G>
where
    G::Scratch: Send,
{
    fn drop(&mut self) {
        // 仅工作任务继续持有发送端，回报通道断开即证明所有已接纳任务退出。
        drop(self.sender.take());
        if let Some(receiver) = self.receiver.take() {
            for result in receiver {
                drop(result);
            }
        }
    }
}

fn panic_message(payload: Box<dyn Any + Send>) -> String {
    match payload.downcast::<String>() {
        Ok(message) => *message,
        Err(payload) => match payload.downcast::<&'static str>() {
            Ok(message) => (*message).to_owned(),
            Err(_) => "生成任务发生非字符串 panic".to_owned(),
        },
    }
}
