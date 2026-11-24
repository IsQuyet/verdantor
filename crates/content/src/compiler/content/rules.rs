use voxel::{SampleRules, VoxelSample};

use crate::{Coexistence, ContentRuleError};

use super::{super::model::CompiledBlock, CompiledContent};

impl SampleRules for CompiledContent {
    type Error = ContentRuleError;

    fn validate(&self, sample: VoxelSample) -> Result<(), Self::Error> {
        if sample.natural.material().0 != 0
            && self.natural_name(sample.natural.material()).is_none()
        {
            return Err(ContentRuleError::UnknownNatural(sample.natural.material()));
        }
        if sample.block.0 != 0 && self.block(sample.block).is_none() {
            return Err(ContentRuleError::UnknownBlock(sample.block));
        }
        if sample.liquid.0 != 0 && self.liquid_state(sample.liquid).is_none() {
            return Err(ContentRuleError::UnknownLiquid(sample.liquid));
        }
        if let Some(block) = self.block(sample.block) {
            let coexistence = match block {
                CompiledBlock::Cube(_) => Coexistence {
                    natural: false,
                    liquid: false,
                },
                CompiledBlock::Template(value) => value.coexistence(),
            };
            if sample.natural.is_inside() && !coexistence.natural {
                return Err(ContentRuleError::BlockWithNatural);
            }
            if sample.liquid.0 != 0 && !coexistence.liquid {
                return Err(ContentRuleError::BlockWithLiquid);
            }
        }
        if sample.natural.is_inside() && sample.liquid.0 != 0 {
            return Err(ContentRuleError::NaturalWithLiquid);
        }
        Ok(())
    }
}
