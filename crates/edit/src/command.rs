use space::{ChunkKey, ChunkRange, SpaceError, WorldPos};
use voxel::{BlockId, ColumnKind, LiquidId, NaturalId, VoxelSample};

use crate::{EditError, OpId};

/// 编辑命令作用的几何范围。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditShape {
    /// 单个世界格。
    Voxel(WorldPos),
}

impl EditShape {
    /// 形状的参考格，可作距离预检；多格范围另按笔刷足迹检查。
    #[must_use]
    pub const fn anchor(self) -> WorldPos {
        match self {
            Self::Voxel(pos) => pos,
        }
    }
}

/// 指向某一具体列的内容值，用于放置目标与前置条件比对。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EditContent {
    /// 自然材料编号；放置时按饱和内部密度构造，0 表示外部空气。
    Natural(NaturalId),
    /// 方块状态编号，0 表示无方块。
    Block(BlockId),
    /// 液体状态编号，0 表示无液体。
    Liquid(LiquidId),
}

impl EditContent {
    /// 该内容所属的列。
    #[must_use]
    pub const fn column(self) -> ColumnKind {
        match self {
            Self::Natural(_) => ColumnKind::Natural,
            Self::Block(_) => ColumnKind::Block,
            Self::Liquid(_) => ColumnKind::Liquid,
        }
    }

    /// 是否为空编号。
    #[must_use]
    pub const fn is_empty(self) -> bool {
        match self {
            Self::Natural(id) => id.0 == 0,
            Self::Block(id) => id.0 == 0,
            Self::Liquid(id) => id.0 == 0,
        }
    }

    pub(crate) const fn matches_sample(self, sample: VoxelSample) -> bool {
        match self {
            Self::Natural(id) => sample.natural.material().0 == id.0,
            Self::Block(id) => sample.block.0 == id.0,
            Self::Liquid(id) => sample.liquid.0 == id.0,
        }
    }
}

/// 编辑操作模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditMode {
    /// 仅向对应列增加非空内容；同列已占用或共存规则不满足时整条命令失败。
    ///
    /// 放置固体时移除同格不共存的液体，允许共存的液体保持原状。
    Place(EditContent),
    /// 仅移除目标列内容，同格其余两列保持不变。
    Remove(ColumnKind),
}

/// 编辑生效前须满足的世界状态前置条件。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precondition {
    /// 无显式前置条件，按服务端提交顺序判定。
    None,
    /// 要求指定世界格的对应列当前等于预期内容。
    Expect {
        /// 被检查的世界坐标。
        pos: WorldPos,
        /// 预期存在于对应列的内容值（允许为 0 表示预期为空）。
        content: EditContent,
    },
}

/// 客户端或玩法提交的一条离散编辑命令。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EditCommand {
    /// 会话内操作标识。
    pub op_id: OpId,
    /// 受影响的几何范围。
    pub shape: EditShape,
    /// 具体编辑模式。
    pub mode: EditMode,
    /// 可选的前置状态断言。
    pub precondition: Precondition,
}

/// 执行前可确定的体素区域访问范围，包含显式前置条件的读取。
#[derive(Debug, Clone)]
pub struct EditScope {
    targets: Option<ChunkRange>,
    precondition: Option<ChunkKey>,
}

impl EditScope {
    /// 枚举读取或可能改动的全部区域，重复的前置条件区域只返回一次。
    pub fn chunks(&self) -> impl Iterator<Item = ChunkKey> + '_ {
        self.targets
            .iter()
            .flat_map(ChunkRange::keys)
            .chain(self.precondition.filter(|&key| {
                self.targets
                    .as_ref()
                    .is_none_or(|range| !range.contains(key))
            }))
    }
}

impl EditCommand {
    pub(crate) fn condition_chunk(&self) -> Result<Option<ChunkKey>, EditError> {
        match self.precondition {
            Precondition::None => Ok(None),
            Precondition::Expect { pos, .. } if pos.space == self.shape.anchor().space => {
                Ok(Some(ChunkKey::containing(pos)))
            }
            Precondition::Expect { .. } => Err(EditError::Space(SpaceError::SpaceMismatch)),
        }
    }

    /// 获取可用于驻留与权限预检的区域访问范围，不读取世界内容。
    ///
    /// # Errors
    ///
    /// 显式前置坐标不属于目标空间时拒绝。
    pub fn scope(&self) -> Result<EditScope, EditError> {
        Ok(EditScope {
            targets: Some(ChunkRange::around(
                ChunkKey::containing(self.shape.anchor()),
                0,
            )),
            precondition: self.condition_chunk()?,
        })
    }

    /// 构造单格放置命令。
    #[must_use]
    pub const fn place_voxel(
        op_id: OpId,
        pos: WorldPos,
        content: EditContent,
        precondition: Precondition,
    ) -> Self {
        Self {
            op_id,
            shape: EditShape::Voxel(pos),
            mode: EditMode::Place(content),
            precondition,
        }
    }

    /// 构造单格移除命令。
    #[must_use]
    pub const fn remove_voxel(
        op_id: OpId,
        pos: WorldPos,
        column: ColumnKind,
        precondition: Precondition,
    ) -> Self {
        Self {
            op_id,
            shape: EditShape::Voxel(pos),
            mode: EditMode::Remove(column),
            precondition,
        }
    }
}
