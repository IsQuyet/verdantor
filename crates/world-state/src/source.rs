use std::sync::Arc;

use content::CompiledContent;
use space::ChunkKey;
use voxel::{BrickPosition, ColumnKind, Lookup, MemoryUsage};

use crate::{ChunkSnapshot, StateError, WorldRun};

#[derive(Debug, Clone)]
struct ChunkSource {
    snapshot: ChunkSnapshot,
    bricks: [u64; 3],
}

impl ChunkSource {
    fn agrees(&self, snapshot: &ChunkSnapshot, additional: [u64; 3]) -> bool {
        self.snapshot.generation() == snapshot.generation()
            && [ColumnKind::Natural, ColumnKind::Block, ColumnKind::Liquid]
                .into_iter()
                .all(|column| {
                    let mask = self.bricks[column.index()] | additional[column.index()];
                    BrickPosition::all().all(|position| {
                        mask & (1 << position.linear()) == 0
                            || self.snapshot.brick_changes().at(column, position)
                                == snapshot.brick_changes().at(column, position)
                    })
                })
    }
}

/// 已登记来源的运行与解释上下文是否仍可用于派生结果。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContextStatus {
    /// 已登记区域都可查询，运行、生成和内容解释仍相同，不代表 Brick 内容最新。
    Compatible,
    /// 至少一个来源当前不可查询，且没有已确认的上下文变化。
    Missing,
    /// 已确认至少一个来源的区域、运行、生成或内容解释不再匹配。
    Changed,
}

/// 一次派生计算实际读取的空间 Brick 及其冻结来源，不把列版本或发布切点当成 Brick 版本。
///
/// 空气和默认采样也形成依赖。每个区域强持有一份能够证明全部已读 Brick 来源的冻结快照，
/// 通过最后逻辑变化号复核，不依赖 Arc 身份或当前编码。调用方仍须先绑定原子不可变输入组。
#[derive(Debug, Clone)]
pub struct SourceManifest {
    run: WorldRun,
    content: Arc<CompiledContent>,
    chunks: Vec<ChunkSource>,
}

impl SourceManifest {
    /// 建立已绑定运行与不可变内容解释的空读取清单。
    #[must_use]
    pub const fn new(run: WorldRun, content: Arc<CompiledContent>) -> Self {
        Self {
            run,
            content,
            chunks: Vec::new(),
        }
    }

    /// 建立仅绑定本清单与活借用冻结输入的读取会话，重复采样不重复核对历史。
    pub fn read_session<'input>(&mut self) -> SourceReadSession<'_, 'input> {
        SourceReadSession {
            manifest: self,
            chunks: Vec::new(),
            recorded: 0,
        }
    }

    /// 登记一个实际完整读取的列，等价于登记该列全部空间 Brick。
    ///
    /// # Errors
    ///
    /// 运行、内容、生成或已登记 Brick 的冻结来源冲突时拒绝，保留原清单。
    pub fn record(
        &mut self,
        snapshot: &ChunkSnapshot,
        column: ColumnKind,
    ) -> Result<(), StateError> {
        let mut bricks = [0; 3];
        bricks[column.index()] = u64::MAX;
        self.record_mask(snapshot, bricks)
    }

    /// 登记实际读取的列和空间 Brick，重复读取同一来源不增加依赖。
    ///
    /// # Errors
    ///
    /// 运行、内容、生成或已登记 Brick 的冻结来源冲突时拒绝，保留原清单。
    pub fn record_brick(
        &mut self,
        snapshot: &ChunkSnapshot,
        column: ColumnKind,
        position: BrickPosition,
    ) -> Result<(), StateError> {
        let mut bricks = [0; 3];
        bricks[column.index()] = 1 << position.linear();
        self.record_mask(snapshot, bricks)
    }

    fn record_mask(
        &mut self,
        snapshot: &ChunkSnapshot,
        bricks: [u64; 3],
    ) -> Result<(), StateError> {
        self.check_context(snapshot)?;
        if let Some(source) = self
            .chunks
            .iter_mut()
            .find(|source| source.snapshot.key() == snapshot.key())
        {
            if !source.agrees(snapshot, bricks) {
                return Err(StateError::SourceConflict);
            }
            for (current, incoming) in source.bricks.iter_mut().zip(bricks) {
                *current |= incoming;
            }
        } else {
            self.chunks.push(ChunkSource {
                snapshot: snapshot.clone(),
                bricks,
            });
        }
        Ok(())
    }

    fn check_context(&self, snapshot: &ChunkSnapshot) -> Result<(), StateError> {
        if snapshot.changed_at().run() != self.run {
            return Err(StateError::RunMismatch);
        }
        if snapshot.data().content().id() != self.content.id() {
            return Err(StateError::ContentMismatch);
        }
        Ok(())
    }

    /// 合并同一冻结输入组中不同派生部分实际读取的 Brick。
    ///
    /// # Errors
    ///
    /// 运行、内容、生成或合并读集中任一 Brick 的冻结来源冲突时拒绝，原清单保持不变。
    pub fn merge(&mut self, other: &Self) -> Result<(), StateError> {
        if self.run != other.run {
            return Err(StateError::RunMismatch);
        }
        if self.content.id() != other.content.id() {
            return Err(StateError::ContentMismatch);
        }
        for incoming in &other.chunks {
            if let Some(current) = self
                .chunks
                .iter()
                .find(|entry| entry.snapshot.key() == incoming.snapshot.key())
                && !current.agrees(&incoming.snapshot, incoming.bricks)
            {
                return Err(StateError::SourceConflict);
            }
        }
        for incoming in &other.chunks {
            if let Some(current) = self
                .chunks
                .iter_mut()
                .find(|entry| entry.snapshot.key() == incoming.snapshot.key())
            {
                for (column, value) in current.bricks.iter_mut().zip(incoming.bricks) {
                    *column |= value;
                }
            } else {
                self.chunks.push(incoming.clone());
            }
        }
        Ok(())
    }

    /// 判断全部已读 Brick 在当前事实中是否仍相同，缺失输入不是相同来源。
    #[must_use]
    pub fn matches<'a>(
        &self,
        mut lookup: impl FnMut(ChunkKey) -> Lookup<&'a ChunkSnapshot>,
    ) -> bool {
        self.chunks.iter().all(|source| {
            let Lookup::Known(current) = lookup(source.snapshot.key()) else {
                return false;
            };
            self.same_context(source, current) && source.agrees(current, [0; 3])
        })
    }

    /// 将私有候选的实际读取重绑定到已分配正式序号的同一批快照。
    ///
    /// 以共享 Brick 引用或均匀值作为证明，不信任候选中的临时变化号；任一实读槽
    /// 无法证明相同或来源上下文改变时返回 `None`。原清单保持不变。
    #[must_use]
    pub fn rebound<'a>(
        &self,
        lookup: impl FnMut(ChunkKey) -> Lookup<&'a ChunkSnapshot>,
    ) -> Option<Self> {
        self.rebound_using(lookup, shared_bricks)
    }

    /// 以共享 Brick 引用或均匀值检查实读载荷，无需重建来源清单。
    #[must_use]
    pub fn matches_payload<'a>(
        &self,
        mut lookup: impl FnMut(ChunkKey) -> Lookup<&'a ChunkSnapshot>,
    ) -> bool {
        self.chunks.iter().all(|source| {
            let Lookup::Known(current) = lookup(source.snapshot.key()) else {
                return false;
            };
            self.same_context(source, current)
                && shared_bricks(&source.snapshot, current, source.bricks)
        })
    }

    /// 在同一解释上下文中，按派生算法实际依赖的等价关系重绑定实读范围。
    ///
    /// `equivalent` 接收旧、新快照与自然、方块、液体三列的实读掩码。调用方必须对
    /// 自身算法读取的所有信息证明等价；允许忽略不参与该派生计算的字段。需证明完整
    /// Brick 载荷一致的调用使用 [`Self::rebound`]。
    #[must_use]
    pub fn rebound_using<'a>(
        &self,
        mut lookup: impl FnMut(ChunkKey) -> Lookup<&'a ChunkSnapshot>,
        mut equivalent: impl FnMut(&ChunkSnapshot, &ChunkSnapshot, [u64; 3]) -> bool,
    ) -> Option<Self> {
        let mut chunks = Vec::with_capacity(self.chunks.len());
        for source in &self.chunks {
            let Lookup::Known(current) = lookup(source.snapshot.key()) else {
                return None;
            };
            if !self.same_context(source, current)
                || !equivalent(&source.snapshot, current, source.bricks)
            {
                return None;
            }
            chunks.push(ChunkSource {
                snapshot: current.clone(),
                bricks: source.bricks,
            });
        }
        Some(Self {
            run: self.run,
            content: Arc::clone(&self.content),
            chunks,
        })
    }

    /// 单独核对解释上下文，不因 Brick 已变化就把可渐进更新的显示结果判为不可解释。
    ///
    /// Missing 不等于 Changed，已确认变化优先于其他来源暂时缺失。
    /// 本方法不能代替权威或交互成果所需的完整 Brick 来源复核。
    #[must_use]
    pub fn context_status<'a>(
        &self,
        mut lookup: impl FnMut(ChunkKey) -> Lookup<&'a ChunkSnapshot>,
    ) -> ContextStatus {
        let mut missing = false;
        for source in &self.chunks {
            match lookup(source.snapshot.key()) {
                Lookup::Known(current) if self.same_context(source, current) => {}
                Lookup::Known(_) => return ContextStatus::Changed,
                Lookup::NotResident => missing = true,
            }
        }
        if missing {
            ContextStatus::Missing
        } else {
            ContextStatus::Compatible
        }
    }

    fn same_context(&self, source: &ChunkSource, current: &ChunkSnapshot) -> bool {
        current.key() == source.snapshot.key()
            && current.changed_at().run() == self.run
            && current.data().content().id() == self.content.id()
            && current.generation() == source.snapshot.generation()
    }

    /// 整次计算绑定的世界运行。
    #[must_use]
    pub const fn run_id(&self) -> WorldRun {
        self.run
    }

    /// 解释结果中的内容编号，不能在任务中途替换为当前全局表。
    #[must_use]
    pub const fn content(&self) -> &Arc<CompiledContent> {
        &self.content
    }

    /// 遍历具有实际 Brick 依赖的区域键，每个区域恰好返回一次。
    ///
    /// 用于建立派生结果的反向依赖索引，遍历本身不扩大实际读取清单。
    pub fn chunk_keys(&self) -> impl Iterator<Item = ChunkKey> + '_ {
        self.chunks.iter().map(|source| source.snapshot.key())
    }

    /// 具有实际 Brick 依赖的区域数。
    #[must_use]
    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    /// 是否没有空间 Brick 依赖。
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    /// 盘点清单实际强持有的体素堆载荷，包含所在区块中未被读取的 Brick。
    ///
    /// 来访者可跳过已访问子项；具体字节和身份沿用体素层口径。清单容器、
    /// 变更历史和内容解释表另行计量。
    #[cfg(feature = "memory-inventory")]
    pub fn visit_payload_allocations<'a>(
        &'a self,
        mut visit: impl FnMut(voxel::PayloadAllocation<'a>) -> bool,
    ) {
        for source in &self.chunks {
            source
                .snapshot
                .data()
                .data()
                .visit_payload_allocations(&mut visit);
        }
    }

    /// 清单容器和强持有冻结来源的可达载荷，不跨快照扣除共享，不包含共享内容表。
    #[must_use]
    pub fn memory_usage(&self) -> MemoryUsage {
        MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes: self.chunks.capacity() * size_of::<ChunkSource>()
                + self
                    .chunks
                    .iter()
                    .map(|source| {
                        // 快照内联句柄已计入容器，payload_bytes 还包含 ChunkData 句柄。
                        source.snapshot.payload_bytes() - size_of::<voxel::ChunkData>()
                    })
                    .sum::<usize>(),
        }
    }
}

fn shared_bricks(previous: &ChunkSnapshot, current: &ChunkSnapshot, masks: [u64; 3]) -> bool {
    previous
        .data()
        .data()
        .first_unshared_brick(current.data().data(), masks)
        .is_none()
}

#[derive(Debug)]
struct ReadChunk<'input> {
    snapshot: &'input ChunkSnapshot,
    bricks: [u64; 3],
}

/// 一个实际计算阶段的来源登记会话，借用清单与冻结输入，不跨两者缓存身份。
///
/// 首次读取某个活快照的 Brick 时执行严格来源核对。之后同一活引用的同一 Brick
/// 只检查本地位图，不能把相同区域但不同冻结快照的读取视作已核对。
#[derive(Debug)]
pub struct SourceReadSession<'manifest, 'input> {
    manifest: &'manifest mut SourceManifest,
    chunks: Vec<ReadChunk<'input>>,
    recorded: usize,
}

impl<'input> SourceReadSession<'_, 'input> {
    /// 给定冻结快照数的缓存容量计费，分配前由有界调用方核算。
    #[must_use]
    pub const fn reserved_memory_usage(chunks: usize) -> MemoryUsage {
        MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes: chunks.saturating_mul(size_of::<ReadChunk<'_>>()),
        }
    }

    /// 一次预留固定输入组的缓存，调用方先核算计划容量，再按实际容量复核。
    pub fn reserve_inputs(&mut self, chunks: usize) {
        self.chunks
            .reserve_exact(chunks.saturating_sub(self.chunks.len()));
    }

    /// 登记实际读取的冻结 Brick，同一会话重复读取不会重复遍历历史。
    ///
    /// # Errors
    ///
    /// 与直接登记相同，运行、内容、生成或冻结来源冲突时拒绝，不缓存失败记录。
    pub fn record_brick(
        &mut self,
        snapshot: &'input ChunkSnapshot,
        column: ColumnKind,
        position: BrickPosition,
    ) -> Result<(), StateError> {
        let mask = 1 << position.linear();
        if let Some(current) = self
            .chunks
            .iter_mut()
            .find(|entry| std::ptr::eq(entry.snapshot, snapshot))
        {
            if current.bricks[column.index()] & mask != 0 {
                return Ok(());
            }
            self.manifest.record_brick(snapshot, column, position)?;
            current.bricks[column.index()] |= mask;
        } else {
            self.manifest.record_brick(snapshot, column, position)?;
            let mut bricks = [0; 3];
            bricks[column.index()] = mask;
            self.chunks.push(ReadChunk { snapshot, bricks });
        }
        self.recorded += 1;
        Ok(())
    }

    /// 会话已经严格登记的唯一冻结 Brick 数，用于识别读集是否增长。
    #[must_use]
    pub const fn recorded_bricks(&self) -> usize {
        self.recorded
    }

    /// 会话缓存自身的容量，不重复计费已由清单和调用方持有的冻结输入。
    #[must_use]
    pub fn memory_usage(&self) -> MemoryUsage {
        MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes: self.chunks.capacity() * size_of::<ReadChunk<'_>>(),
        }
    }

    /// 当前已成功登记的实际读集，借用期间不能绕过会话修改清单。
    #[must_use]
    pub const fn manifest(&self) -> &SourceManifest {
        self.manifest
    }
}
