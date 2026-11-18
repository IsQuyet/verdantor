//! 内容解释上下文的编号与共存校验。

use voxel::{BlockId, ChunkData, ChunkIndex, LiquidId, NaturalId, NaturalSample, VoxelSample};

use super::support::{RuleError, TestContent};

// 内容规则由明确的解释上下文检查且不会修正非法组合。
#[test]
fn content_context_validates_without_repairing_invalid_combinations() {
    let air = ChunkData::uniform(VoxelSample::AIR);
    assert!(air.validate_content(&TestContent).is_ok());
    let index = ChunkIndex::new(32767).unwrap();
    let mut editor = air.edit();
    editor.set_block(index, BlockId(3));
    let unknown = editor.finish();
    assert_eq!(
        unknown.validate_content(&TestContent),
        Err((index, RuleError::UnknownId))
    );
    let mut editor = air.edit();
    editor.set_natural(index, NaturalSample::saturated(NaturalId(1)));
    editor.set_liquid(index, LiquidId(1));
    let conflict = editor.finish();
    assert_eq!(
        conflict.validate_content(&TestContent),
        Err((index, RuleError::Conflict))
    );
    assert_eq!(conflict.get(index).liquid, LiquidId(1));
}
