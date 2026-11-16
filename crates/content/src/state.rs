use std::{fmt, num::NonZeroU8};

use voxel::{BlockId, LiquidId, NaturalId};

use crate::StableName;

/// 液体类型展开后的形态与等级，等级不能为零。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LiquidForm {
    /// 无限液体源。
    Source,
    /// 由无限源推导的流动状态。
    Flowing(NonZeroU8),
    /// 有限液体状态。
    Finite(NonZeroU8),
}

/// 液体运行时编号所指向的稳定状态。
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LiquidState {
    /// 液体类型的稳定身份。
    pub kind: StableName,
    /// 该类型中的形态与等级。
    pub form: LiquidForm,
}

/// 三列编号或同格组合不符合关联内容快照。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContentRuleError {
    /// 自然材料编号在此快照中不存在。
    UnknownNatural(NaturalId),
    /// 方块状态编号在此快照中不存在。
    UnknownBlock(BlockId),
    /// 液体状态编号在此快照中不存在。
    UnknownLiquid(LiquidId),
    /// 自然材料与液体不允许同格。
    NaturalWithLiquid,
    /// 完整独占一格的方块与非空自然材料不允许同格。
    BlockWithNatural,
    /// 完整独占一格的方块与液体不允许同格。
    BlockWithLiquid,
}
impl fmt::Display for ContentRuleError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownNatural(id) => write!(formatter, "未知自然材料编号 {}", id.0),
            Self::UnknownBlock(id) => write!(formatter, "未知方块状态编号 {}", id.0),
            Self::UnknownLiquid(id) => write!(formatter, "未知液体状态编号 {}", id.0),
            Self::NaturalWithLiquid => formatter.write_str("自然材料与液体不能同格"),
            Self::BlockWithNatural => formatter.write_str("完整独占一格的方块与自然材料不能同格"),
            Self::BlockWithLiquid => formatter.write_str("完整独占一格的方块与液体不能同格"),
        }
    }
}
impl std::error::Error for ContentRuleError {}
