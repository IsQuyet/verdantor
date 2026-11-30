use parry3d_f64::math::Vector;

use space::{CELL_EDGE_METERS, ChunkKey, Frame, WorldPos};
use voxel::{BlockId, Lookup, MissingSample, NaturalSample, VoxelSample};

use crate::{Contact, Hit, Query, QueryError, QueryResult, Surface, TerrainChunk};

/// 玩家体素选取视线的长度，单位为米。
pub const PICK_REACH_METERS: f64 = 12.0;

/// 命中列的冻结值，包含用于识别自然面材料与密度变化的实际格心样本。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PickedContent {
    /// 自然面内侧的样本。
    Natural(NaturalSample),
    /// 被命中硬形状的方块状态。
    Block(BlockId),
}

/// 一条玩家视线选中的体素和同侧放置位置。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoxelPick {
    /// 被命中几何所指向的世界格。
    pub target: WorldPos,
    /// 被选中的列及其内容；共存的其他列不参与选取。
    pub content: PickedContent,
    /// 自然面外侧端点或硬面法线指向的相邻空格。
    pub place: Option<WorldPos>,
}

/// 玩家视线选取的结果。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PickResult {
    /// 视线内没有可选表面，或起点已与硬形状相交。
    NoTarget,
    /// 已取得足以同时用于提示与构造编辑的选取结果。
    Picked(VoxelPick),
    /// 缺少可能改变最近命中的交互几何。
    MissingGeometry(ChunkKey),
    /// 解释命中时缺少所需的格心样本。
    MissingSample(MissingSample),
}

/// 体素选取使用固定长度的视线，客户端与权威执行方共用构造与目标解释。
#[derive(Debug, Clone, Copy)]
pub struct PickRay(Query);

impl PickRay {
    /// 使用参考系内以 L0 格为单位的眼位及任意非零方向构造视线。
    ///
    /// # Errors
    ///
    /// 方向无法归一化，或有界射线无法在该参考系表示时返回错误。
    pub fn new(frame: Frame, eye: [f64; 3], direction: [f64; 3]) -> Result<Self, QueryError> {
        let direction = Vector::from(direction)
            .try_normalize()
            .ok_or(QueryError::InvalidInput)?;
        let displacement = (direction * (PICK_REACH_METERS / CELL_EDGE_METERS)).to_array();
        Ok(Self(Query::ray(frame, eye, displacement)?))
    }

    /// 返回视线保守覆盖需要的全部交互几何归属区块。
    pub fn required_chunks(&self) -> impl Iterator<Item = ChunkKey> + '_ {
        self.0.required_chunks()
    }

    /// 在同一冻结视图的几何和体素样本中解释最近命中。
    ///
    /// # Errors
    ///
    /// 求交失败，或样本与交互几何记录的来源不一致时返回错误。
    pub fn execute<'a>(
        &self,
        terrain: impl FnMut(ChunkKey) -> Option<&'a TerrainChunk>,
        mut sample: impl FnMut(WorldPos) -> Lookup<VoxelSample>,
    ) -> Result<PickResult, QueryError> {
        match self.0.execute(terrain)? {
            QueryResult::Hit(hit) => pick(hit, &mut sample),
            QueryResult::Clear => Ok(PickResult::NoTarget),
            QueryResult::NotReady { key } => Ok(PickResult::MissingGeometry(key)),
        }
    }
}

fn pick(
    hit: Hit,
    sample: &mut impl FnMut(WorldPos) -> Lookup<VoxelSample>,
) -> Result<PickResult, QueryError> {
    let Contact::Boundary { normal, .. } = hit.contact else {
        return Ok(PickResult::NoTarget);
    };
    let error = || QueryError::UnreliableCast { key: hit.owner };
    let (target, content, neighbor) = match hit.surface {
        Surface::Natural => {
            let [inside, outside] = hit.natural_face_samples().ok_or_else(error)?;
            let Lookup::Known(voxel) = sample(inside) else {
                return Ok(missing(inside));
            };
            if !voxel.natural.is_inside() {
                return Err(error());
            }
            (inside, PickedContent::Natural(voxel.natural), Some(outside))
        }
        Surface::Block { cell, id } => {
            // 编译后的硬形状由轴对齐盒组成；法线对应盒的一个面，包括模板内部的面。
            let axis = normal
                .iter()
                .position(|value| value.abs() > 0.5)
                .ok_or_else(error)?;
            let mut offset = [0; 3];
            offset[axis] = if normal[axis].is_sign_positive() {
                1
            } else {
                -1
            };
            let target = hit
                .owner
                .origin()
                .checked_offset(cell.coords().map(i64::from))?;
            let Lookup::Known(voxel) = sample(target) else {
                return Ok(missing(target));
            };
            if voxel.block != id {
                return Err(error());
            }
            (
                target,
                PickedContent::Block(id),
                target.checked_offset(offset).ok(),
            )
        }
    };
    let place = if let Some(pos) = neighbor {
        let Lookup::Known(voxel) = sample(pos) else {
            return Ok(missing(pos));
        };
        if hit.surface == Surface::Natural && voxel.natural.is_inside() {
            return Err(error());
        }
        (voxel.block == BlockId(0) && !voxel.natural.is_inside()).then_some(pos)
    } else {
        None
    };
    Ok(PickResult::Picked(VoxelPick {
        target,
        content,
        place,
    }))
}

const fn missing(source: WorldPos) -> PickResult {
    PickResult::MissingSample(MissingSample { source })
}
