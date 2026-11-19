use std::sync::Arc;

use content::{CompiledShape, ShapeBox};
use space::{ChunkKey, SpaceError};
use voxel::{BlockId, BrickView, ChunkIndex, ColumnKind, Lookup};
use world_state::{ChunkSnapshot, SourceManifest};

use crate::{CubeNeighborhood, MeshError, neighborhood::read_snapshot};

const OFFSETS: [i64; 3] = [-1, 0, 1];
const SOURCE_COUNT: usize = 27;

/// 冻结方块列与内容解释，支持一格全轴边带，不读取当前世界。
///
/// `gather` 绑定根块与 26 个合法邻块，`gather_faces` 仅绑定六个面邻块。
/// 世界外没有实体，合法但未绑定的邻居不能作为空气使用。
#[derive(Debug, Clone)]
pub struct BlockNeighborhood {
    root: ChunkSnapshot,
    neighbors: [Option<ChunkSnapshot>; SOURCE_COUNT],
    sources: SourceManifest,
}

impl BlockNeighborhood {
    /// 从同一不可变输入组冻结根块和全部合法邻居，每块只查询一次。
    ///
    /// # Errors
    ///
    /// 合法输入缺失、区域不符、运行或内容来源不一致时拒绝整个邻域。
    pub fn gather(
        key: ChunkKey,
        lookup: impl FnMut(ChunkKey) -> Lookup<ChunkSnapshot>,
    ) -> Result<Self, MeshError> {
        Self::gather_with(key, lookup, false)
    }

    /// 仅冻结根块和合法面邻居，适用于不需要角边带的方块网格及原始自然参考视图。
    ///
    /// 合法但未绑定的 edge、corner 查询仍返回 `MissingChunk`。
    ///
    /// # Errors
    ///
    /// 必要面输入缺失、区域不符、运行或内容来源不一致时拒绝整个邻域。
    pub fn gather_faces(
        key: ChunkKey,
        lookup: impl FnMut(ChunkKey) -> Lookup<ChunkSnapshot>,
    ) -> Result<Self, MeshError> {
        Self::gather_with(key, lookup, true)
    }

    fn gather_with(
        key: ChunkKey,
        mut lookup: impl FnMut(ChunkKey) -> Lookup<ChunkSnapshot>,
        faces_only: bool,
    ) -> Result<Self, MeshError> {
        let root = read_snapshot(key, &mut lookup)?;
        let mut sources =
            SourceManifest::new(root.changed_at().run(), Arc::clone(root.data().content()));
        sources
            .record(&root, ColumnKind::Block)
            .map_err(|error| MeshError::Source { key, error })?;
        let mut neighbors = std::array::from_fn(|_| None);
        for dz in OFFSETS {
            for dy in OFFSETS {
                for dx in OFFSETS {
                    let offset = [dx, dy, dz];
                    let nonzero = offset.into_iter().filter(|&value| value != 0).count();
                    if nonzero == 0 || (faces_only && nonzero != 1) {
                        continue;
                    }
                    let neighbor = match key.checked_offset(offset) {
                        Ok(neighbor) => neighbor,
                        Err(SpaceError::RegionOutsideWorld) => continue,
                        Err(error) => return Err(MeshError::Space(error)),
                    };
                    let snapshot = read_snapshot(neighbor, &mut lookup)?;
                    sources
                        .record(&snapshot, ColumnKind::Block)
                        .map_err(|error| MeshError::Source {
                            key: neighbor,
                            error,
                        })?;
                    neighbors[slot(offset)] = Some(snapshot);
                }
            }
        }
        Ok(Self {
            root,
            neighbors,
            sources,
        })
    }

    /// 本次面片的所有者与局部坐标原点。
    #[must_use]
    pub const fn key(&self) -> ChunkKey {
        self.root.key()
    }

    /// 已冻结的合法方块列与唯一内容解释，不登记其他列或世界外区域。
    #[must_use]
    pub const fn sources(&self) -> &SourceManifest {
        &self.sources
    }

    /// 完整持有的 `ChunkData` 载荷之和，不跨快照共享扣重，不含内容表和对象元数据。
    ///
    /// None 表示计费溢出，不能按零字节接纳。
    #[must_use]
    pub fn payload_bytes(&self) -> Option<usize> {
        std::iter::once(&self.root)
            .chain(self.neighbors.iter().flatten())
            .try_fold(0_usize, |used, snapshot| {
                used.checked_add(snapshot.data().data().memory_usage().total_bytes())
            })
    }

    /// 读取相对根块的实际方块身份，全轴索引均允许闭区间 [-1, 32]。
    ///
    /// Some(BlockId(0)) 是合法空气，只有世界外返回 None。
    ///
    /// # Errors
    ///
    /// 超出一格边带返回 `OutsideStencil`，合法但未冻结的区域返回 `MissingChunk`。
    pub fn block(&self, index: [i32; 3]) -> Result<Option<BlockId>, MeshError> {
        if index.into_iter().any(|value| !(-1..=32).contains(&value)) {
            return Err(MeshError::OutsideStencil { index });
        }
        let pos = match self.key().origin().checked_offset(index.map(i64::from)) {
            Ok(pos) => pos,
            Err(SpaceError::CoordinateOverflow) => return Ok(None),
            Err(error) => return Err(MeshError::Space(error)),
        };
        let key = ChunkKey::containing(pos);
        let snapshot = self.snapshot(key).ok_or(MeshError::MissingChunk { key })?;
        let (position, local) = ChunkIndex::containing(pos).split();
        let block = match snapshot.data().data().block_brick(position) {
            BrickView::Uniform(block) => block,
            BrickView::Mixed(brick) => brick.get(local),
        };
        Ok(Some(block))
    }

    /// 取得该格的实际旋转后实体，空气和世界外返回 None。
    ///
    /// 形状坐标仍在格内 0..=1，调用方加上 index 后才是根块相对坐标。
    ///
    /// # Errors
    ///
    /// 采样失败，或非零方块不能由冻结内容解释时拒绝。
    pub fn shape(&self, index: [i32; 3]) -> Result<Option<&CompiledShape>, MeshError> {
        let Some(block) = self.block(index)?.filter(|block| block.0 != 0) else {
            return Ok(None);
        };
        self.sources
            .content()
            .block_shape(block)
            .map(Some)
            .ok_or(MeshError::UnsupportedBlock { block })
    }

    /// 取得该格实际旋转后实体的规范盒，用于几何接触，不把 Template 当作完整一格。
    ///
    /// 空气和世界外返回 None，盒坐标相对该格。
    ///
    /// # Errors
    ///
    /// 与 `shape` 相同，不绕过冻结边带和内容校验。
    pub fn shape_boxes(&self, index: [i32; 3]) -> Result<Option<&[ShapeBox]>, MeshError> {
        Ok(self.shape(index)?.map(CompiledShape::boxes))
    }

    pub(super) fn cubes(&self) -> Result<CubeNeighborhood, MeshError> {
        // 闭包只投影已经绑定的快照，不捕获世界读取器。
        CubeNeighborhood::gather(self.key(), |key| {
            self.snapshot(key)
                .cloned()
                .map_or(Lookup::NotResident, Lookup::Known)
        })
    }

    fn snapshot(&self, key: ChunkKey) -> Option<&ChunkSnapshot> {
        if key == self.key() {
            return Some(&self.root);
        }
        if key.space() != self.key().space() {
            return None;
        }
        let offset = std::array::from_fn(|axis| key.coords()[axis] - self.key().coords()[axis]);
        if offset.into_iter().any(|value| !(-1..=1).contains(&value)) {
            return None;
        }
        self.neighbors[slot(offset)].as_ref()
    }
}

fn slot(offset: [i64; 3]) -> usize {
    let index = offset.map(|value| match value {
        -1 => 0,
        0 => 1,
        1 => 2,
        _ => unreachable!("调用方已验证冻结邻域偏移"),
    });
    index[0] + 3 * (index[1] + 3 * index[2])
}
