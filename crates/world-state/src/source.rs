use std::sync::Arc;

use content::CompiledContent;
use space::ChunkKey;
use voxel::{ColumnKind, Lookup, MemoryUsage};

use crate::{ChunkSnapshot, ColumnVersion, GenerationId, StateError, WorldRun};

#[derive(Debug, Clone)]
struct ChunkSource {
    key: ChunkKey,
    generation: GenerationId,
    columns: [Option<ColumnVersion>; 3],
}

/// 已登记来源的运行与解释上下文是否仍可用于派生结果。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContextStatus {
    /// 已登记区域都可查询，运行、生成和内容解释仍相同，不代表列版本最新。
    Compatible,
    /// 至少一个来源当前不可查询，且没有已确认的上下文变化。
    Missing,
    /// 已确认至少一个来源的区域、运行、生成或内容解释不再匹配。
    Changed,
}

/// 一次派生计算实际读取的区域列及其解释上下文，不把发布切点当成内容版本。
///
/// 未读取的列不形成依赖。来源复核只判等，不根据列标记的数值大小猜测新旧。
/// 本清单不证明任务跨多个区域读取时已经取得同一发布切点，运行层仍须先绑定不可变输入组。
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

    /// 登记一个区域中实际读取的列，相同来源重复登记不增加条目。
    ///
    /// # Errors
    ///
    /// 运行或内容上下文不符，或同一区域混入不同生成来源、同列不同版本时拒绝，保留原清单。
    pub fn record(
        &mut self,
        snapshot: &ChunkSnapshot,
        column: ColumnKind,
    ) -> Result<(), StateError> {
        if snapshot.changed_at().run() != self.run {
            return Err(StateError::RunMismatch);
        }
        if snapshot.data().content().id() != self.content.id() {
            return Err(StateError::ContentMismatch);
        }
        let version = snapshot.column_versions()[column.index()];
        if let Some(source) = self
            .chunks
            .iter_mut()
            .find(|source| source.key == snapshot.key())
        {
            if source.generation != snapshot.generation()
                || source.columns[column.index()].is_some_and(|previous| previous != version)
            {
                return Err(StateError::SourceConflict);
            }
            source.columns[column.index()] = Some(version);
        } else {
            let mut columns = [None; 3];
            columns[column.index()] = Some(version);
            self.chunks.push(ChunkSource {
                key: snapshot.key(),
                generation: snapshot.generation(),
                columns,
            });
        }
        Ok(())
    }

    /// 合并同一冻结输入组中不同派生部分的实际列依赖。
    ///
    /// # Errors
    ///
    /// 运行、内容解释、生成来源或同列版本冲突时拒绝，原清单保持不变。
    pub fn merge(&mut self, other: &Self) -> Result<(), StateError> {
        if self.run != other.run {
            return Err(StateError::RunMismatch);
        }
        if self.content.id() != other.content.id() {
            return Err(StateError::ContentMismatch);
        }
        for incoming in &other.chunks {
            if let Some(current) = self.chunks.iter().find(|entry| entry.key == incoming.key)
                && (current.generation != incoming.generation
                    || current
                        .columns
                        .iter()
                        .zip(incoming.columns)
                        .any(|(a, b)| matches!((a, b), (Some(a), Some(b)) if *a != b)))
            {
                return Err(StateError::SourceConflict);
            }
        }
        for incoming in &other.chunks {
            if let Some(current) = self
                .chunks
                .iter_mut()
                .find(|entry| entry.key == incoming.key)
            {
                for (column, value) in current.columns.iter_mut().zip(incoming.columns) {
                    if value.is_some() {
                        *column = value;
                    }
                }
            } else {
                self.chunks.push(incoming.clone());
            }
        }
        Ok(())
    }

    /// 判断所有已读取来源在当前事实中是否仍然相同，缺失输入不是相同来源。
    #[must_use]
    pub fn matches<'a>(
        &self,
        mut lookup: impl FnMut(ChunkKey) -> Lookup<&'a ChunkSnapshot>,
    ) -> bool {
        self.chunks.iter().all(|source| {
            let Lookup::Known(current) = lookup(source.key) else {
                return false;
            };
            self.same_context(source, current)
                && source
                    .columns
                    .iter()
                    .zip(current.column_versions())
                    .all(|(expected, actual)| expected.is_none_or(|expected| expected == actual))
        })
    }

    /// 单独核对解释上下文，不因列版本已前进就把可渐进更新的显示结果判为不可解释。
    ///
    /// Missing 不等于 Changed，已确认变化优先于其他来源暂时缺失。
    /// 本方法不能代替权威或交互成果所需的完整列来源复核。
    #[must_use]
    pub fn context_status<'a>(
        &self,
        mut lookup: impl FnMut(ChunkKey) -> Lookup<&'a ChunkSnapshot>,
    ) -> ContextStatus {
        let mut missing = false;
        for source in &self.chunks {
            match lookup(source.key) {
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
        current.key() == source.key
            && current.changed_at().run() == self.run
            && current.data().content().id() == self.content.id()
            && current.generation() == source.generation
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

    /// 具有实际列依赖的区域数。
    #[must_use]
    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    /// 是否没有区域列依赖。
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    /// 读取清单自身的内存计费，不包含共享内容表或其已有 Arc 分配。
    #[must_use]
    pub fn memory_usage(&self) -> MemoryUsage {
        MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes: self.chunks.capacity() * size_of::<ChunkSource>(),
        }
    }
}
