use std::sync::Arc;

use voxel::{ChunkData, ChunkIndex};

use crate::ContentRuleError;

use super::CompiledContent;

/// 不可分地交接载荷与解释它的不可变内容快照。
#[derive(Debug, Clone)]
pub struct ContentChunk {
    content: Arc<CompiledContent>,
    data: ChunkData,
}
impl ContentChunk {
    /// 用明确快照校验并绑定 Chunk，不使用当前全局注册表重新解释编号。
    ///
    /// # Errors
    ///
    /// 任一采样不符合编号与共存规则时返回位置与原因。
    pub fn new(
        content: Arc<CompiledContent>,
        data: ChunkData,
    ) -> Result<Self, (ChunkIndex, ContentRuleError)> {
        data.validate_content(content.as_ref())?;
        Ok(Self { content, data })
    }

    /// 绑定的解释上下文。
    #[must_use]
    pub const fn content(&self) -> &Arc<CompiledContent> {
        &self.content
    }

    /// 在绑定快照中解释的三列载荷。
    #[must_use]
    pub const fn data(&self) -> &ChunkData {
        &self.data
    }
}
