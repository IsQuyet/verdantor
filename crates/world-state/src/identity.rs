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
