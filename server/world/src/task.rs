use std::{fmt, sync::Arc};

use content::{ContentChunk, ContentRuleError};
use space::ChunkKey;
use voxel::ChunkIndex;
use world_state::{ChunkSnapshot, GenerationId, WorldRun};
use worldgen::Generator;

#[cfg(feature = "profiling")]
use crate::identity::GenerationOwnerId;

#[derive(Debug)]
pub(crate) struct RunScope {
    pub(crate) run: WorldRun,
    #[cfg(feature = "profiling")]
    pub(crate) diagnostic_id: Option<GenerationOwnerId>,
}

impl RunScope {
    pub(crate) fn new(run: WorldRun) -> Self {
        Self {
            run,
            #[cfg(feature = "profiling")]
            diagnostic_id: GenerationOwnerId::allocate(),
        }
    }
}

/// 外部只读恢复器对单块基线的处理结果。
#[derive(Debug, Clone)]
pub enum LoadOutcome {
    /// 已取得与当前运行、内容及生成输入一致的快照。
    Ready(ChunkSnapshot),
    /// 存储读取遇到暂态未确认切点，延后重试而非视为致命加载故障。
    Deferred,
}

/// 从驻留所有者移交给任务池的一次生成请求，不含可变世界引用。
///
/// 凭证绑定本次驻留实例与请求生命周期，只用于本进程任务交接，不充当网络或持久身份。
#[derive(Debug)]
#[must_use = "生成请求必须执行或取消，并将完成结果交还驻留所有者"]
pub struct GenerationJob<G: Generator> {
    pub(crate) generator: Arc<G>,
    pub(crate) owner: Arc<RunScope>,
    pub(crate) serial: u64,
    pub(crate) key: ChunkKey,
    pub(crate) input: GenerationId,
}

impl<G: Generator> GenerationJob<G> {
    /// 任务要求的精确基础 Chunk。
    #[must_use]
    pub const fn key(&self) -> ChunkKey {
        self.key
    }

    /// 本次任务所属的世界与启动世代。
    #[must_use]
    pub fn run_id(&self) -> WorldRun {
        self.owner.run
    }

    /// 派发时绑定的完整生成输入身份。
    #[must_use]
    pub const fn input_id(&self) -> GenerationId {
        self.input
    }

    /// 在调用方选择的计算线程上执行，不读取或修改驻留目录。
    pub fn run(self, scratch: &mut G::Scratch) -> GenerationCompletion {
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(
            target: "verdantor::profiling",
            "world.generation.execute",
            world_run = ?self.owner.run,
            generation_owner_id = ?self.owner.diagnostic_id,
            generation_serial = self.serial,
            chunk = ?self.key,
        )
        .entered();
        let result = self.generator.chunk(self.key, scratch);
        #[cfg(feature = "profiling")]
        tracing::info!(
            target: "verdantor::profiling",
            world_run = ?self.owner.run, generation_owner_id = ?self.owner.diagnostic_id,
            generation_serial = self.serial, chunk = ?self.key, outcome = if result.is_ok() { "generated" } else { "generation_failed" },
            "world.generation.execute.result",
        );
        GenerationCompletion {
            owner: self.owner,
            serial: self.serial,
            key: self.key,
            input: self.input,
            result: JobOutput::Generated(result),
        }
    }

    /// 在计算线程上生成基线后，再经外部只读恢复器叠加已存差异。
    ///
    /// 生成或恢复失败均原样封装在完成结果中，由驻留所有者显式拒绝而非静默回退；
    /// 外部恢复器返回 [`LoadOutcome::Deferred`] 时转为可重试阻塞而非致命失败。
    pub fn run_with<E, F>(self, scratch: &mut G::Scratch, restore: F) -> GenerationCompletion
    where
        E: fmt::Display,
        F: FnOnce(ChunkKey, GenerationId, ContentChunk) -> Result<LoadOutcome, E>,
    {
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(
            target: "verdantor::profiling",
            "world.generation.execute",
            world_run = ?self.owner.run,
            generation_owner_id = ?self.owner.diagnostic_id,
            generation_serial = self.serial,
            chunk = ?self.key,
        )
        .entered();
        let output = match self.generator.chunk(self.key, scratch) {
            Ok(baseline) => match restore(self.key, self.input, baseline) {
                Ok(LoadOutcome::Ready(snapshot)) => JobOutput::Restored(Ok(snapshot)),
                Ok(LoadOutcome::Deferred) => JobOutput::Deferred,
                Err(error) => JobOutput::Restored(Err(error.to_string())),
            },
            Err(error) => JobOutput::Generated(Err(error)),
        };
        #[cfg(feature = "profiling")]
        tracing::info!(
            target: "verdantor::profiling",
            world_run = ?self.owner.run,
            generation_owner_id = ?self.owner.diagnostic_id,
            generation_serial = self.serial,
            chunk = ?self.key,
            outcome = match &output {
                JobOutput::Restored(Ok(_)) => "restored",
                JobOutput::Restored(Err(_)) => "load_failed",
                JobOutput::Deferred => "deferred",
                JobOutput::Generated(_) => "generation_failed",
                JobOutput::Cancelled => "cancelled",
            },
            "world.generation.execute.result",
        );
        GenerationCompletion {
            owner: self.owner,
            serial: self.serial,
            key: self.key,
            input: self.input,
            result: output,
        }
    }

    /// 任务尚未执行时取消，用于任务队列拒绝接纳等情况。
    ///
    /// 返回值仍须交给驻留所有者，才能归还在途容量。
    pub fn cancel(self) -> GenerationCompletion {
        #[cfg(feature = "profiling")]
        {
            let _span = tracing::info_span!(
                target: "verdantor::profiling",
                "world.generation.cancel",
                world_run = ?self.owner.run,
                generation_owner_id = ?self.owner.diagnostic_id,
                generation_serial = self.serial,
                chunk = ?self.key,
            )
            .entered();
            tracing::info!(
                target: "verdantor::profiling",
                world_run = ?self.owner.run,
                generation_owner_id = ?self.owner.diagnostic_id,
                generation_serial = self.serial,
                chunk = ?self.key,
                outcome = "cancelled",
                "world.generation.cancel.result",
            );
        }
        GenerationCompletion {
            owner: self.owner,
            serial: self.serial,
            key: self.key,
            input: self.input,
            result: JobOutput::Cancelled,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) enum JobOutput {
    Generated(Result<ContentChunk, (ChunkIndex, ContentRuleError)>),
    Restored(Result<ChunkSnapshot, String>),
    Deferred,
    Cancelled,
}

/// 尚未安装的生成结果，只有原驻留所有者可以接纳。
///
/// 克隆可用于有界交付重试，重复完成不会重复安装或释放另一任务的容量。
#[derive(Debug, Clone)]
#[must_use = "完成结果必须交回驻留所有者，才能归还任务容量"]
pub struct GenerationCompletion {
    pub(crate) owner: Arc<RunScope>,
    pub(crate) serial: u64,
    pub(crate) key: ChunkKey,
    pub(crate) input: GenerationId,
    pub(crate) result: JobOutput,
}
impl GenerationCompletion {
    /// 结果所属的 Chunk。
    #[must_use]
    pub const fn key(&self) -> ChunkKey {
        self.key
    }
}
