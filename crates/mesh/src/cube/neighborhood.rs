use std::sync::Arc;

use space::{ChunkKey, SpaceError};
use voxel::{BlockId, BrickView, ChunkIndex, ColumnKind, Lookup};
use world_state::{ChunkSnapshot, SourceManifest};

use crate::{MeshError, neighborhood::read_snapshot};

use super::{CubeFace, conventions::CHUNK};

/// 冻结本块与六个合法面邻块，仅把方块列登记为网格依赖。
///
/// 合法未知拒绝装配，世界外没有方块，不借用自然场的世界边界延拓。
#[derive(Debug, Clone)]
pub struct CubeNeighborhood {
    root: ChunkSnapshot,
    neighbors: [Option<ChunkSnapshot>; CubeFace::ALL.len()],
    sources: SourceManifest,
}

impl CubeNeighborhood {
    /// 从调用方绑定的同一不可变输入组取得本块与面邻块，每块只查询一次。
    ///
    /// 不查询角邻块，不保留闭包。后续采样与内容解释只能来自这份冻结输入。
    ///
    /// # Errors
    ///
    /// 合法依赖缺失、返回错误区域，或运行、内容解释与列来源不符时拒绝整个输入。
    pub fn gather(
        key: ChunkKey,
        mut lookup: impl FnMut(ChunkKey) -> Lookup<ChunkSnapshot>,
    ) -> Result<Self, MeshError> {
        let root = read_snapshot(key, &mut lookup)?;
        let mut sources =
            SourceManifest::new(root.changed_at().run(), Arc::clone(root.data().content()));
        sources
            .record(&root, ColumnKind::Block)
            .map_err(|error| MeshError::Source { key, error })?;
        let mut neighbors = std::array::from_fn(|_| None);
        for face in CubeFace::ALL {
            let neighbor = match key.checked_offset(face.normal().map(i64::from)) {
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
            neighbors[face.slot()] = Some(snapshot);
        }
        Ok(Self {
            root,
            neighbors,
            sources,
        })
    }

    /// 本次输出及占据格所属的 Chunk。
    #[must_use]
    pub const fn key(&self) -> ChunkKey {
        self.root.key()
    }

    /// 所有合法输入的方块列及唯一内容解释，不登记其他列或世界外区域。
    #[must_use]
    pub const fn sources(&self) -> &SourceManifest {
        &self.sources
    }

    /// 完整持有的 `ChunkData` 载荷之和，不跨快照共享扣重，不含内容表与对象元数据。
    ///
    /// None 表示计费溢出，不能当作零字节接纳。
    #[must_use]
    pub fn payload_bytes(&self) -> Option<usize> {
        std::iter::once(&self.root)
            .chain(self.neighbors.iter().flatten())
            .try_fold(0_usize, |used, snapshot| {
                used.checked_add(snapshot.data().data().memory_usage().total_bytes())
            })
    }

    /// 读取本块或六向一格面边带的实际方块身份。
    ///
    /// Some(BlockId(0)) 是合法空气，只有世界外不存在的格子返回 None。
    ///
    /// # Errors
    ///
    /// 对角位置与超过一格的边带返回 OutsideStencil，不夹回合法范围。
    /// 合法依赖未绑定或其他空间运算失败时拒绝。
    pub fn block(&self, index: [i32; 3]) -> Result<Option<BlockId>, MeshError> {
        let inside = |value| (0..i32::from(CHUNK)).contains(&value);
        let face = if index.into_iter().all(inside) {
            None
        } else {
            Some(
                CubeFace::ALL
                    .into_iter()
                    .find(|&face| {
                        index[face.axis()] == face.boundary_index()
                            && (0..3)
                                .filter(|&axis| axis != face.axis())
                                .all(|axis| inside(index[axis]))
                    })
                    .ok_or(MeshError::OutsideStencil { index })?,
            )
        };
        let pos = match self.key().origin().checked_offset(index.map(i64::from)) {
            Ok(pos) => pos,
            Err(SpaceError::CoordinateOverflow) if face.is_some() => return Ok(None),
            Err(error) => return Err(MeshError::Space(error)),
        };
        let snapshot = match face {
            None => &self.root,
            Some(face) => self.neighbors[face.slot()]
                .as_ref()
                .ok_or(MeshError::MissingChunk {
                    key: ChunkKey::containing(pos),
                })?,
        };
        Ok(Some(read_block(snapshot, ChunkIndex::containing(pos))))
    }

    pub(super) fn decode_root(&self, output: &mut Vec<BlockId>) {
        output.clear();
        output.extend(ChunkIndex::all().map(|index| read_block(&self.root, index)));
    }
}

fn read_block(snapshot: &ChunkSnapshot, index: ChunkIndex) -> BlockId {
    let (position, index) = index.split();
    match snapshot.data().data().block_brick(position) {
        BrickView::Uniform(block) => block,
        BrickView::Mixed(brick) => brick.get(index),
    }
}
