//! 内容校验与随机轨迹共用的测试内容规则。

use voxel::{BlockId, SampleRules, VoxelSample};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RuleError {
    UnknownId,
    Conflict,
}

pub(super) struct TestContent;

impl SampleRules for TestContent {
    type Error = RuleError;
    fn validate(&self, sample: VoxelSample) -> Result<(), RuleError> {
        if sample.natural.material().0 > 2 || sample.block.0 > 2 || sample.liquid.0 > 2 {
            return Err(RuleError::UnknownId);
        }
        if (sample.natural.is_inside() && sample.liquid.0 != 0)
            || (sample.block == BlockId(1) && (sample.natural.is_inside() || sample.liquid.0 != 0))
        {
            return Err(RuleError::Conflict);
        }
        Ok(())
    }
}

impl std::fmt::Display for RuleError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::UnknownId => "测试内容编号不存在",
            Self::Conflict => "测试内容不能同格共存",
        })
    }
}

impl std::error::Error for RuleError {}
