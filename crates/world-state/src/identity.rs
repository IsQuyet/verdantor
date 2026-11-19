use std::{fmt, num::NonZeroU64};

use uuid::Uuid;

use crate::StateError;

/// 世界存档的稳定 UUID，不包含空间或运行时实体编号。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WorldId(Uuid);

impl WorldId {
    /// 由存档或宿主已经取得的 UUID 构造，本层不产生随机数或访问文件。
    #[must_use]
    pub const fn new(uuid: Uuid) -> Self {
        Self(uuid)
    }

    /// 用于显式格式映射的 UUID 值。
    #[must_use]
    pub const fn uuid(self) -> Uuid {
        self.0
    }
}

impl fmt::Display for WorldId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

/// 一次有效启动的非零世代，不与世界提交号混用。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RunEpoch(NonZeroU64);

impl RunEpoch {
    /// 新世界第一次启动的世代。
    pub const FIRST: Self = Self(NonZeroU64::MIN);

    /// 从已经校验为非零的启动世代构造。
    #[must_use]
    pub const fn new(value: NonZeroU64) -> Self {
        Self(value)
    }

    /// 显式格式映射与诊断使用的数值。
    #[must_use]
    pub const fn value(self) -> u64 {
        self.0.get()
    }

    /// 分配下一次启动世代。
    ///
    /// # Errors
    ///
    /// 世代耗尽时返回错误，不与旧运行重复。
    pub fn next(self) -> Result<Self, StateError> {
        self.0
            .checked_add(1)
            .map(Self)
            .ok_or(StateError::CounterExhausted)
    }
}

/// 限定提交、任务与副本来源的世界及启动世代。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WorldRun {
    /// 稳定世界身份。
    pub world: WorldId,
    /// 当前有效启动世代。
    pub epoch: RunEpoch,
}

/// 绑定内容解释上下文的三列逻辑载荷摘要，可跨运行核对区域内容。
///
/// 不包含区域键、世界、生成来源、提交号或编辑历史，不能独自充当缓存键。
/// 由 [`crate::ChunkSnapshot::content_id`] 按版本化规范计算，不代表压缩编码身份。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChunkContentId([u8; 32]);

impl ChunkContentId {
    /// 显式映射已取得的完整摘要，不验证外部摘要与载荷是否相符。
    ///
    /// 接收缓存或协议记录后仍须用快照计算结果核对，不能据此绕过内容验证。
    #[must_use]
    pub fn from_hash(hash: blake3::Hash) -> Self {
        Self(*hash.as_bytes())
    }

    /// 完整的 256 位内容摘要。
    #[must_use]
    pub const fn bytes(self) -> [u8; 32] {
        self.0
    }
}

/// 一个区域的完整不可变版本身份，绑定来源、逻辑内容及全部历史元数据。
///
/// 与可跨运行复用的 [`ChunkContentId`] 分开，不包含快照组的观察切点。
/// 由 [`crate::ChunkSnapshot::revision_id`] 按版本化规范计算，不代表压缩编码身份。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChunkRevisionId([u8; 32]);

impl ChunkRevisionId {
    /// 显式映射已取得的完整摘要，不验证外部摘要与区域事实是否相符。
    #[must_use]
    pub fn from_hash(hash: blake3::Hash) -> Self {
        Self(*hash.as_bytes())
    }

    /// 完整的 256 位版本摘要。
    #[must_use]
    pub const fn bytes(self) -> [u8; 32] {
        self.0
    }
}

/// 完整程序化生成输入的规范身份，不要求消费方依赖生成算法 crate。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GenerationId([u8; 32]);

impl GenerationId {
    /// 由生成器按自身版本、参数、空间和内容来源派生的摘要构造。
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
