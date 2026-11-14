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
            current.key() == source.key
                && current.changed_at().run() == self.run
                && current.data().content().id() == self.content.id()
                && current.generation() == source.generation
                && source
                    .columns
                    .iter()
                    .zip(current.column_versions())
                    .all(|(expected, actual)| expected.is_none_or(|expected| expected == actual))
        })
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
