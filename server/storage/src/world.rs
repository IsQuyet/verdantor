use std::{
    path::{Path, PathBuf},
    sync::{Arc, PoisonError},
    thread::JoinHandle,
};

use content::{CompiledContent, ContentChunk};
use space::{ChunkKey, SpaceId};
use world_state::{ChunkSnapshot, CommitPoint, GenerationId, SavedWatermark, WorldRun};

use crate::{
    BaselineProvider, GeneratorSpec, NewWorld, SaveHandle, SaveLimits, SaveProbe, SavedSpace,
    StorageError,
    db::{self, Numbers},
    identity::Source,
    save::{self, Shared, Writer},
};

/// 一个打开的世界存档及本世代的读写入口。持有 `store` 保证后台任务的生命周期。
pub struct OpenedWorld {
    /// 存储任务所有者，用于确认优雅关闭。
    pub store: WorldStore,
    /// 区域已存差异的只读还原入口。
    pub load: ChunkLoader,
    /// 发布前预留与后台保存通知入口。
    pub save: SaveHandle,
    /// 本次打开分配的运行身份。
    pub run: WorldRun,
    /// 模拟线程启动时的已发布切点。下一次提交紧跟该序号。
    pub published: CommitPoint,
    /// 模拟线程启动时已经确认的耐久前缀。
    pub saved: SavedWatermark,
}

impl OpenedWorld {
    /// 创建后保存的世界级生成规格。
    #[must_use]
    pub fn generator(&self) -> &GeneratorSpec {
        &self.load.source.generator
    }

    /// 已登记空间及其单独保存的参数。
    #[must_use]
    pub fn spaces(&self) -> &[SavedSpace] {
        &self.load.source.spaces
    }
}

/// 持有一个世界的独占存储运行。存档位于对应世界目录的 `world.store`。
pub struct WorldStore {
    shared: Arc<Shared>,
    writer: Option<JoinHandle<()>>,
}

impl WorldStore {
    /// 打开已有世界或在提供 `creation` 时创建新世界。
    ///
    /// `bind` 用从库读取的生成规格和当前编译内容构造基线提供方。首次打开启用第一世代；
    /// 之后每次打开先耐久推进世代，继承上次耐久序号。创建配置只用于新世界，对已有世界
    /// 仅核对其中的 `WorldId`。生成规格与空间清单保持创建时登记的值。
    ///
    /// # Errors
    ///
    /// 世界正被另一写入者持有、格式不认识、已有内容状态不可解释、生成基线不兼容、
    /// 持久化或启动后台任务失败时返回错误。
    pub fn open_or_create<P: BaselineProvider>(
        directory: &Path,
        creation: Option<NewWorld>,
        content: Arc<CompiledContent>,
        limits: SaveLimits,
        bind: impl FnOnce(
            &GeneratorSpec,
            &[SavedSpace],
            &Arc<CompiledContent>,
        ) -> Result<P, StorageError>,
    ) -> Result<OpenedWorld, StorageError> {
        Self::open(directory, creation, content, limits, bind, None)
    }

    /// 与 `open_or_create` 相同，同时绑定一个显式保存诊断探针。
    ///
    /// # Errors
    ///
    /// 与 `open_or_create` 的打开失败条件相同。
    pub fn open_with_probe<P: BaselineProvider>(
        directory: &Path,
        creation: Option<NewWorld>,
        content: Arc<CompiledContent>,
        limits: SaveLimits,
        bind: impl FnOnce(
            &GeneratorSpec,
            &[SavedSpace],
            &Arc<CompiledContent>,
        ) -> Result<P, StorageError>,
        probe: Arc<dyn SaveProbe>,
    ) -> Result<OpenedWorld, StorageError> {
        Self::open(directory, creation, content, limits, bind, Some(probe))
    }

    fn open<P: BaselineProvider>(
        directory: &Path,
        creation: Option<NewWorld>,
        content: Arc<CompiledContent>,
        limits: SaveLimits,
        bind: impl FnOnce(
            &GeneratorSpec,
            &[SavedSpace],
            &Arc<CompiledContent>,
        ) -> Result<P, StorageError>,
        probe: Option<Arc<dyn SaveProbe>>,
    ) -> Result<OpenedWorld, StorageError> {
        let (owner, path, mut connection, fresh) = db::open_writer(directory, creation.is_some())?;
        let (saved, source, numbers, provider) =
            db::initialize(&mut connection, fresh, creation, content, bind)?;
        let shared = Arc::new(Shared::new(limits, saved)?);
        let source = Arc::new(source);
        let numbers = Arc::new(numbers);
        let published = saved.point();
        let run = published.run();
        let writer = save::spawn(
            Writer {
                owner,
                connection,
                source: Arc::clone(&source),
                numbers: Arc::clone(&numbers),
                provider,
                probe,
            },
            Arc::clone(&shared),
        )?;
        let store = Self {
            shared: Arc::clone(&shared),
            writer: Some(writer),
        };
        let load = ChunkLoader {
            path,
            source,
            numbers,
            shared: Arc::clone(&shared),
            run,
        };
        Ok(OpenedWorld {
            store,
            load,
            save: SaveHandle(shared),
            run,
            published,
            saved,
        })
    }

    /// 停止签发新票，耐久写完全部已移交包，截断 WAL，等待后台任务关闭。
    ///
    /// # Errors
    ///
    /// 仍有未移交的容量票时保留服务，处理后可再次调用。遇到保存故障时已接收的原包仍留在
    /// 服务中，先请求 `SaveHandle::retry`。由外部读事务占用 WAL 时释放读事务后再调用。
    pub fn shutdown(&mut self) -> Result<(), StorageError> {
        self.shared.close()?;
        if let Some(writer) = self.writer.take() {
            writer
                .join()
                .map_err(|_| StorageError::Invalid("存储线程异常退出"))?;
        }
        Ok(())
    }
}

impl Drop for WorldStore {
    fn drop(&mut self) {
        if let Some(writer) = self.writer.take() {
            self.shared.abandon();
            if writer.thread().id() != std::thread::current().id() {
                let _ = writer.join();
            }
        }
    }
}

/// 在一个一致的耐久切点读取 Chunk 的状态与规范差异。
#[derive(Clone)]
pub struct ChunkLoader {
    path: PathBuf,
    source: Arc<Source>,
    numbers: Arc<Numbers>,
    shared: Arc<Shared>,
    run: WorldRun,
}

impl ChunkLoader {
    /// 返回此运行已绑定的空间生成身份，供调用方核对基线工作。
    ///
    /// # Errors
    ///
    /// 未登记的空间返回错误。
    pub fn generation(&self, space: SpaceId) -> Result<GenerationId, StorageError> {
        self.source.generation(space)
    }

    /// 将持久覆盖叠加到调用方提供的同源生成基线上，保留列版本和最近变化切点。
    /// 同一运行世代恢复逐 Brick 历史；旧世代以该 Chunk 的最近耐久变化为共同锚点。
    /// 没有状态记录时返回基线快照。已存记录还核对由持久编号和密度计算的基线签名。
    ///
    /// # Errors
    ///
    /// 来源不符、存档不合法、故障下可见切点未确认、I/O 失败或服务已关闭时拒绝加载。
    pub fn load(
        &self,
        key: ChunkKey,
        generation: GenerationId,
        baseline: ContentChunk,
    ) -> Result<ChunkSnapshot, StorageError> {
        let gate = self
            .shared
            .read_gate
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        if !*gate {
            return Err(StorageError::Closed);
        }
        let mut conn = db::open_reader(&self.path)?;
        let tx = conn.transaction()?;
        let point = db::read_point(&tx)?;
        if point.run() != self.run {
            return Err(StorageError::Closed);
        }
        if !self.shared.saved().covers(point)? {
            return Err(StorageError::UnconfirmedRead);
        }
        let snapshot = db::load(
            &tx,
            &self.source,
            &self.numbers,
            key,
            generation,
            baseline,
            point,
        )?;
        tx.commit()?;
        Ok(snapshot)
    }
}
