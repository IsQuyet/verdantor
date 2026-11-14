use std::{fmt, sync::Arc};

use content::{CompiledContent, ContentChunk, ContentRuleError};
use space::{ChunkKey, RegionId, SpaceId, WorldPos};
use voxel::{ChunkIndex, VoxelSample};

/// 基础生成输入的规范身份，包含空间、种子、参数、生成版本与内容来源。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GenerationId([u8; 32]);
impl GenerationId {
    /// 由生成器实现按自身版本、参数、空间和内容来源派生的规范摘要构造。
    ///
    /// 外部生成器实现与内置生成器使用同一身份类型，不借用其他实现的输入身份。
    #[must_use]
    pub fn from_hash(hash: blake3::Hash) -> Self {
        Self(*hash.as_bytes())
    }

    /// 完整的输入摘要。
    #[must_use]
    pub const fn bytes(self) -> [u8; 32] {
        self.0
    }
}
impl fmt::Display for GenerationId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in self.0 {
            write!(formatter, "{byte:02x}")?;
        }
        Ok(())
    }
}

/// 一个区域所有合法格心密度的包含界。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DensityBounds {
    /// 区域中密度不小于此值。
    pub min: u8,
    /// 区域中密度不大于此值。
    pub max: u8,
}

/// 基础层生成器的纯输入输出合同，工作缓冲不构成世界状态。
///
/// 粗层的输入与签名仍待 Q18 确定，不在这里放入可被误用的占位方法。
pub trait Generator: Send + Sync {
    /// 由具体生成器定义的可复用工作内存，不固定为某一地形算法的布局。
    type Scratch: Default;

    /// 解释所有生成编号的不可变内容快照。
    fn content(&self) -> &Arc<CompiledContent>;
    /// 求指定空间下的完整生成输入身份。
    fn input_id(&self, space: SpaceId) -> GenerationId;
    /// 求一个合法格心的三列采样。
    fn point(&self, pos: WorldPos) -> VoxelSample;
    /// 不逐点求值的密度区间界。
    fn bounds(&self, region: RegionId) -> DensityBounds;
    /// 生成完整 Chunk，并绑定与校验其内容解释上下文。
    ///
    /// # Errors
    ///
    /// 产物不满足绑定内容的编号或共存规则时返回位置与诊断。
    fn chunk(
        &self,
        key: ChunkKey,
        scratch: &mut Self::Scratch,
    ) -> Result<ContentChunk, (ChunkIndex, ContentRuleError)>;
}
