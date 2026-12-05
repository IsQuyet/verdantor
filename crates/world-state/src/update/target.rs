use std::sync::Arc;

use content::{CompiledContent, ContentChunk, VerifiedChunkPayload};
use space::ChunkKey;
use voxel::{BrickPosition, ChunkData, ColumnKind, MemoryUsage};

use super::resolve::{ChunkResolvePlan, ResolveInput};
use crate::{
    BrickChanges, ChunkContentId, ChunkRevisionId, ChunkSnapshot, ColumnVersion, CommitPoint,
    GenerationId, StateError, UpdateError, fingerprint::chunk_revision_id,
};

/// 接收方实际确认持有的区域版本及其世界观察切点。
///
/// 观察切点可以晚于区域最近变化，不参与区域版本身份。公开字段便于协议显式映射，
/// 使用方仍须在解析补丁时核对真实快照，不能将声明当作已验证的基底。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkBase {
    /// 已经确认观察到该区域状态的世界切点。
    pub observed: CommitPoint,
    /// 在该切点持有的完整区域版本身份。
    pub revision: ChunkRevisionId,
}

impl ChunkBase {
    /// 从真实快照与已确认观察切点构造基底声明。
    ///
    /// # Errors
    ///
    /// 观察切点与快照运行不同，或早于快照最近变化时拒绝。
    pub fn new(snapshot: &ChunkSnapshot, observed: CommitPoint) -> Result<Self, UpdateError> {
        if snapshot.changed_at().run() != observed.run() {
            return Err(StateError::RunMismatch.into());
        }
        if snapshot.changed_at().seq().value() > observed.seq().value() {
            return Err(UpdateError::ObservationBeforeChange);
        }
        Ok(Self {
            observed,
            revision: snapshot.revision_id(),
        })
    }
}

/// 一个冻结区域目标的完整描述符，不持有逻辑载荷。
///
/// 字段由更新构造入口统一取得。相等性核对全部来源、内容身份与历史，
/// 不代表尚未解析的更新载荷已经验证。解析后可单独保留本描述符用于目标去重，
/// 不必同时保留原始 Full 更新及其完整载荷。
#[derive(Debug, Clone)]
pub struct ChunkTarget {
    pub(super) content: Arc<CompiledContent>,
    pub(super) key: ChunkKey,
    pub(super) generation: GenerationId,
    pub(super) columns: [ColumnVersion; 3],
    pub(super) bricks: BrickChanges,
    pub(super) changed: CommitPoint,
    pub(super) content_id: ChunkContentId,
    pub(super) revision: ChunkRevisionId,
}

impl ChunkTarget {
    /// 目标区域的精确空间身份。
    #[must_use]
    pub const fn key(&self) -> ChunkKey {
        self.key
    }

    /// 目标最近持久变化，不是传输批次观察切点。
    #[must_use]
    pub const fn changed_at(&self) -> CommitPoint {
        self.changed
    }

    /// 冻结时计算的完整目标版本身份，不重新扫描逻辑载荷。
    #[must_use]
    pub const fn revision(&self) -> ChunkRevisionId {
        self.revision
    }

    /// 冻结时计算的规范目标内容身份，不重新扫描逻辑载荷。
    #[must_use]
    pub const fn content_id(&self) -> ChunkContentId {
        self.content_id
    }

    /// 目标载荷绑定的不可变内容解释上下文。
    #[must_use]
    pub const fn content(&self) -> &Arc<CompiledContent> {
        &self.content
    }

    /// 预检缓存载荷与冻结目标的来源关系，供后续受检构造使用。
    ///
    /// 缓存须属于同一世界、区域和内容解释上下文，可以来自其他启动世代。目标的
    /// 生成来源、列版本、Brick 历史与最近变化仍由本描述符决定。
    ///
    /// # Errors
    ///
    /// 目标元数据无效，或缓存定位、世界及内容上下文不匹配时返回错误。
    pub fn plan_rebind_cached<'a>(
        &'a self,
        cached: &'a ChunkSnapshot,
    ) -> Result<ChunkResolvePlan<'a>, UpdateError> {
        self.validate()?;
        if self.changed.run().world != cached.changed_at().run().world
            || self.key != cached.key()
            || self.content.id() != cached.data().content().id()
        {
            return Err(UpdateError::SourceMismatch);
        }
        ChunkResolvePlan::new(
            self,
            ResolveInput::Cached {
                data: cached.data().data(),
            },
        )
    }

    /// 校验缓存的逻辑载荷，并绑定到本冻结目标的来源与历史。
    ///
    /// 缓存须属于同一世界、区域和内容解释上下文，可以来自其他启动世代。
    /// 新快照的生成来源、列版本、Brick 历史与最近变化全部取自本目标，
    /// 载荷经内容规则和完整目标身份验证后仅成为候选，由上层按完整批次采用。
    ///
    /// # Errors
    ///
    /// 目标元数据无效、缓存定位或内容解释不符、载荷违反内容规则，或重建后的
    /// 内容与版本身份不符时返回对应更新错误，保留原缓存及目标不变。
    pub fn rebind_cached(&self, cached: &ChunkSnapshot) -> Result<ChunkSnapshot, UpdateError> {
        self.plan_rebind_cached(cached)?
            .prepare(usize::MAX)?
            .finish(usize::MAX)
    }

    /// 预测从快照构造此目标描述符的内存，不构造描述符或重新计算内容身份。
    ///
    /// 快照必须是已验证的现有状态。描述符内联布局与历史堆内存使用和
    /// [`Self::memory_usage`] 相同的公式。返回值表示目标描述符最终保留的内存，不含
    /// 构造期间的临时峰值；峰值预算由调用层另行安排。
    #[must_use]
    pub fn snapshot_memory_usage(snapshot: &ChunkSnapshot) -> MemoryUsage {
        Self::memory_usage_for(snapshot.brick_changes())
    }

    /// 描述符内联对象及详细 Brick 历史堆内存，不含载荷与共享内容表。
    ///
    /// 不跨描述符扣除 Arc 共享，不含分配器开销。作为其他内联对象的字段计费时，
    /// 只追加本对象的堆内存，避免重复计算内联大小。
    #[must_use]
    pub fn memory_usage(&self) -> MemoryUsage {
        Self::memory_usage_for(&self.bricks)
    }

    fn memory_usage_for(bricks: &BrickChanges) -> MemoryUsage {
        MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes: bricks.memory_usage().heap_bytes,
        }
    }

    pub(super) fn from_snapshot_ids(
        snapshot: &ChunkSnapshot,
        content_id: ChunkContentId,
        revision: ChunkRevisionId,
    ) -> Self {
        Self {
            content: Arc::clone(snapshot.data().content()),
            key: snapshot.key(),
            generation: snapshot.generation(),
            columns: snapshot.column_versions(),
            bricks: snapshot.brick_changes().clone(),
            changed: snapshot.changed_at(),
            content_id,
            revision,
        }
    }

    /// 核对描述符的列版本、Brick 历史与声明版本身份。
    ///
    /// 接收方即使尚无缓存载荷，也可先检查冻结目标再决定是否请求 Full。
    /// 逻辑载荷仍由更新解析或缓存重绑定验证后，才能成为可采用候选。
    ///
    /// # Errors
    ///
    /// 列版本或 Brick 历史来自目标变化之后，或元数据与声明版本身份不符时拒绝。
    pub fn validate(&self) -> Result<(), UpdateError> {
        if self
            .columns
            .iter()
            .any(|column| column.value() > self.changed.seq().value())
        {
            return Err(StateError::ColumnFromFuture.into());
        }
        if self.bricks.latest().value() > self.changed.seq().value() {
            return Err(StateError::BrickFromFuture.into());
        }
        if chunk_revision_id(
            self.key,
            self.generation,
            self.changed,
            self.columns,
            &self.bricks,
            self.content_id,
        ) != self.revision
        {
            return Err(UpdateError::RevisionMismatch);
        }
        Ok(())
    }

    pub(super) fn validate_base_run(&self, base: ChunkBase) -> Result<(), UpdateError> {
        if self.changed.run() != base.observed.run() {
            return Err(StateError::RunMismatch.into());
        }
        Ok(())
    }

    pub(super) fn validate_history(
        &self,
        base: &ChunkSnapshot,
        expected: ChunkBase,
    ) -> Result<(), UpdateError> {
        if self.key != base.key()
            || self.generation != base.generation()
            || self.content.id() != base.data().content().id()
        {
            return Err(UpdateError::SourceMismatch);
        }
        // 观察切点以前只可能是已确认的同一事实，不能由新描述符追改。
        if self.changed.seq().value() <= expected.observed.seq().value()
            && self.revision != expected.revision
        {
            return Err(UpdateError::ChangeConflict);
        }
        for column in [ColumnKind::Natural, ColumnKind::Block, ColumnKind::Liquid] {
            for position in BrickPosition::all() {
                let after = self.bricks.at(column, position);
                if after.value() <= expected.observed.seq().value()
                    && after != base.brick_changes().at(column, position)
                {
                    return Err(UpdateError::HistoryConflict { column, position });
                }
            }
        }
        Ok(())
    }

    // Full 的目标身份与规则证明同源；恢复内容绑定时再次核对内容解释身份。
    pub(super) fn rebuild_full(
        &self,
        payload: VerifiedChunkPayload,
    ) -> Result<ChunkSnapshot, UpdateError> {
        let data = payload
            .bind(&self.content)
            .ok_or(UpdateError::SourceMismatch)?;
        self.snapshot_from_bound_content(data)
    }

    fn snapshot_from_bound_content(
        &self,
        data: ContentChunk,
    ) -> Result<ChunkSnapshot, UpdateError> {
        #[cfg(feature = "profiling-detailed")]
        let _span =
            tracing::info_span!(target: "verdantor::profiling", "world_state.update.snapshot")
                .entered();
        Ok(ChunkSnapshot::new(
            self.key,
            self.generation,
            data,
            self.columns,
            self.changed,
            self.bricks.clone(),
        )?)
    }

    pub(super) fn rebuild(&self, data: ChunkData) -> Result<ChunkSnapshot, UpdateError> {
        let data = ContentChunk::new(Arc::clone(&self.content), data)
            .map_err(|(index, source)| UpdateError::InvalidContent { index, source })?;
        let snapshot = self.snapshot_from_bound_content(data)?;
        let content_id = {
            #[cfg(feature = "profiling-detailed")]
            let _span = tracing::info_span!(target: "verdantor::profiling", "world_state.update.content_id").entered();
            snapshot.content_id()
        };
        if content_id != self.content_id {
            return Err(UpdateError::ContentMismatch);
        }
        let revision = {
            #[cfg(feature = "profiling-detailed")]
            let _span = tracing::info_span!(target: "verdantor::profiling", "world_state.update.revision_id").entered();
            snapshot.revision_with_content_id(content_id)
        };
        if revision != self.revision {
            return Err(UpdateError::RevisionMismatch);
        }
        Ok(snapshot)
    }
}

impl PartialEq for ChunkTarget {
    fn eq(&self, other: &Self) -> bool {
        self.content.id() == other.content.id()
            && self.key == other.key
            && self.generation == other.generation
            && self.columns == other.columns
            && self.bricks == other.bricks
            && self.changed == other.changed
            && self.content_id == other.content_id
            && self.revision == other.revision
    }
}

impl Eq for ChunkTarget {}
