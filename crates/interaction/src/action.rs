use edit::{
    EditCommand, EditContent, EditError, EditMode, EditShape, OpId, Precondition, SphereBrush,
};
use query::{PickedContent, VoxelPick};
use space::WorldPos;
use voxel::{BlockId, ColumnKind, NaturalId};

/// 玩家平滑笔刷的半径，以 L0 格为单位。
pub const SMOOTH_RADIUS: f32 = 5.0;

/// 相对于一次视线选取的玩家工具意图。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    /// 移除命中格中实际命中的列。
    RemoveCell,
    /// 在命中面的外侧空格放置指定方块。
    PlaceBlock(BlockId),
    /// 在命中格心挖出平滑球形空间。
    Carve,
    /// 从外侧空格格心用指定自然材料填充平滑球形体积。
    Fill(NaturalId),
}

impl Action {
    /// 返回操作预览与实际命令共用的参考格；放置和填充要求存在外侧空格。
    #[must_use]
    pub const fn anchor(self, pick: &VoxelPick) -> Option<WorldPos> {
        match self {
            Self::RemoveCell | Self::Carve => Some(pick.target),
            Self::PlaceBlock(_) | Self::Fill(_) => pick.place,
        }
    }

    /// 核对原点击与重算结果是否仍指向相同的内容和操作位置。
    ///
    /// 向内工具只关心命中身份；外侧空格的变化只影响放置或填充。
    #[must_use]
    pub fn matches(self, expected: &VoxelPick, actual: &VoxelPick) -> bool {
        expected.target == actual.target
            && expected.content == actual.content
            && self
                .anchor(actual)
                .is_some_and(|pos| self.anchor(expected) == Some(pos))
    }

    /// 将选取与工具意图解析成命令；需要外侧空格但没有候选时返回 `None`。
    ///
    /// # Errors
    ///
    /// 工具参数非法或编辑范围无法表示时返回编辑错误。区域权限与内容共存规则仍由编辑执行方验证。
    pub fn command(self, op: OpId, pick: &VoxelPick) -> Result<Option<EditCommand>, EditError> {
        let Some(pos) = self.anchor(pick) else {
            return Ok(None);
        };
        let command = match self {
            Self::RemoveCell => {
                let (column, content) = match pick.content {
                    PickedContent::Natural(sample) => {
                        (ColumnKind::Natural, EditContent::Natural(sample.material()))
                    }
                    PickedContent::Block(id) => (ColumnKind::Block, EditContent::Block(id)),
                };
                EditCommand::remove_voxel(op, pos, column, Precondition::Expect { pos, content })
            }
            Self::PlaceBlock(block) => EditCommand::place_voxel(
                op,
                pos,
                EditContent::Block(block),
                Precondition::Expect {
                    pos,
                    content: EditContent::Block(BlockId(0)),
                },
            ),
            Self::Carve | Self::Fill(_) => {
                let mode = if let Self::Fill(material) = self {
                    EditMode::FillSmooth(material)
                } else {
                    EditMode::CarveSmooth
                };
                EditCommand {
                    op_id: op,
                    shape: EditShape::Sphere(SphereBrush::new(pos, [0.5; 3], SMOOTH_RADIUS)?),
                    mode,
                    precondition: Precondition::None,
                }
            }
        };
        command.scope()?;
        Ok(Some(command))
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use space::SpaceId;
    use voxel::NaturalSample;

    use super::*;

    const OP: OpId = OpId::new(NonZeroU64::MIN);
    const TARGET: WorldPos = WorldPos::new(SpaceId(1), [31, 9, 12]);
    const OUTSIDE: WorldPos = WorldPos::new(SpaceId(1), [32, 9, 12]);

    fn selection(content: PickedContent) -> VoxelPick {
        VoxelPick {
            target: TARGET,
            content,
            place: Some(OUTSIDE),
        }
    }

    // 命中列决定单格移除的目标；同格另一列不会改变操作。
    #[test]
    fn single_cell_removal_uses_the_actual_hit_column() {
        let material = NaturalId(1);
        let natural = selection(PickedContent::Natural(
            NaturalSample::new(material, 32).unwrap(),
        ));
        let hard = selection(PickedContent::Block(BlockId(2)));
        for (pick, content) in [
            (natural, EditContent::Natural(material)),
            (hard, EditContent::Block(BlockId(2))),
        ] {
            let command = Action::RemoveCell.command(OP, &pick).unwrap().unwrap();
            assert_eq!(command.shape, EditShape::Voxel(TARGET));
            assert_eq!(command.mode, EditMode::Remove(content.column()));
            assert_eq!(
                command.precondition,
                Precondition::Expect {
                    pos: TARGET,
                    content
                }
            );
        }
    }

    // 高亮参考格与实际球心/放置格相同，外侧格缺失时两个向外工具都没有目标。
    #[test]
    fn operation_anchor_is_shared_by_preview_and_command() {
        let pick = selection(PickedContent::Block(BlockId(2)));
        for (action, anchor) in [
            (Action::Carve, TARGET),
            (Action::Fill(NaturalId(1)), OUTSIDE),
            (Action::PlaceBlock(BlockId(2)), OUTSIDE),
        ] {
            assert_eq!(action.anchor(&pick), Some(anchor));
            let command = action.command(OP, &pick).unwrap().unwrap();
            assert_eq!(command.shape.anchor(), anchor);
            if let EditShape::Sphere(brush) = command.shape {
                assert_eq!(brush.radius().to_bits(), SMOOTH_RADIUS.to_bits());
                assert_eq!(brush.offset().map(f32::to_bits), [0.5_f32.to_bits(); 3]);
            }
        }
        let blocked = VoxelPick {
            place: None,
            ..pick
        };
        for action in [Action::Fill(NaturalId(1)), Action::PlaceBlock(BlockId(2))] {
            assert_eq!(action.command(OP, &blocked).unwrap(), None);
        }
    }

    // 同格材料或密度变化使旧点击失效，只有向外操作依赖放置候选。
    #[test]
    fn matching_checks_the_hit_and_only_the_relevant_anchor() {
        let material = NaturalId(1);
        let expected = selection(PickedContent::Natural(
            NaturalSample::new(material, 32).unwrap(),
        ));
        let changed = selection(PickedContent::Natural(
            NaturalSample::new(material, 48).unwrap(),
        ));
        assert!(!Action::RemoveCell.matches(&expected, &changed));
        let blocked = VoxelPick {
            place: None,
            ..expected
        };
        assert!(Action::RemoveCell.matches(&expected, &blocked));
        assert!(!Action::PlaceBlock(BlockId(2)).matches(&expected, &blocked));
    }
}
