use std::num::NonZeroU64;

use crate::EditError;

/// 客户端会话内唯一标识一次编辑请求的操作号。
///
/// 操作号只用于关联发起方的生效与耐久确认，不替代服务端分配的世界提交号。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OpId(NonZeroU64);

impl OpId {
    /// 会话内的首个有效操作号。
    pub const FIRST: Self = Self(NonZeroU64::MIN);

    /// 从已经校验为非零的编号构造操作号。
    #[must_use]
    pub const fn new(value: NonZeroU64) -> Self {
        Self(value)
    }

    /// 显式协议映射与诊断使用的原始数值。
    #[must_use]
    pub const fn value(self) -> u64 {
        self.0.get()
    }

    /// 分配下一个递增操作号。
    ///
    /// # Errors
    ///
    /// 计数耗尽时返回 [`EditError::CounterExhausted`]，不回绕复写旧编号。
    pub fn next(self) -> Result<Self, EditError> {
        self.0
            .checked_add(1)
            .map(Self)
            .ok_or(EditError::CounterExhausted)
    }
}
