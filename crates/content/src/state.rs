use std::{fmt, num::NonZeroU8};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use voxel::{BlockId, LiquidId, NaturalId};

use crate::{QuarterTurn, StableName};

/// 可持久解释的方块状态，运行时 `BlockId` 只在关联内容快照内有效。
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(deny_unknown_fields)]
pub struct BlockState {
    /// 方块类型的稳定身份。
    pub kind: StableName,
    /// 该类型明确声明的绕 Y 朝向，Cube 只有 R0。
    pub rotation: QuarterTurn,
}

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
    /// 方块声明禁止与内部自然材料同格。
    BlockWithNatural,
    /// 方块声明禁止与液体同格。
    BlockWithLiquid,
}
impl fmt::Display for ContentRuleError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownNatural(id) => write!(formatter, "未知自然材料编号 {}", id.0),
            Self::UnknownBlock(id) => write!(formatter, "未知方块状态编号 {}", id.0),
            Self::UnknownLiquid(id) => write!(formatter, "未知液体状态编号 {}", id.0),
            Self::NaturalWithLiquid => formatter.write_str("自然材料与液体不能同格"),
            Self::BlockWithNatural => formatter.write_str("方块的声明不允许与自然材料同格"),
            Self::BlockWithLiquid => formatter.write_str("方块的声明不允许与液体同格"),
        }
    }
}
impl std::error::Error for ContentRuleError {}
