use std::sync::Arc;

use content::CompiledContent;
use space::{ChunkKey, SpaceError};
use voxel::{
    BRICK_VOLUME, BlockId, BrickIndex, BrickPosition, BrickView, ChunkIndex, ColumnKind, Lookup,
};
use world_state::{ChunkSnapshot, SourceManifest, SourceReadSession};

use crate::{
    MeshError,
    neighborhood::{check_snapshot_context, read_snapshot},
};

use super::{CubeFace, conventions::CHUNK};

/// 冻结本块与六个合法面邻块，实际采样才登记方块 Brick 依赖。
///
/// 合法未知拒绝装配，世界外没有方块，不借用自然场的世界边界延拓。
#[derive(Debug, Clone)]
pub struct CubeNeighborhood {
    root: ChunkSnapshot,
    neighbors: [Option<ChunkSnapshot>; CubeFace::ALL.len()],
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
        let mut neighbors = std::array::from_fn(|_| None);
        for face in CubeFace::ALL {
            let neighbor = match key.checked_offset(face.normal().map(i64::from)) {
                Ok(neighbor) => neighbor,
                Err(SpaceError::RegionOutsideWorld) => continue,
                Err(error) => return Err(MeshError::Space(error)),
            };
            let snapshot = read_snapshot(neighbor, &mut lookup)?;
            check_snapshot_context(&root, &snapshot)?;
            neighbors[face.slot()] = Some(snapshot);
        }
        Ok(Self { root, neighbors })
    }

    /// 本次输出及占据格所属的 Chunk。
    #[must_use]
    pub const fn key(&self) -> ChunkKey {
        self.root.key()
    }

    /// 建立绑定本次解释上下文的空清单，采样时显式登记实际读取。
    #[must_use]
    pub fn new_sources(&self) -> SourceManifest {
        SourceManifest::new(
            self.root.changed_at().run(),
            Arc::clone(self.root.data().content()),
        )
    }

    /// 本次冻结输入的唯一内容解释上下文。
    #[must_use]
    pub const fn content(&self) -> &Arc<CompiledContent> {
        self.root.data().content()
    }

    /// 完整持有的区域数据与 Brick 历史载荷之和，不跨快照共享扣重，不含内容表与对象元数据。
    ///
    /// None 表示计费溢出，不能当作零字节接纳。
    #[must_use]
    pub fn payload_bytes(&self) -> Option<usize> {
        std::iter::once(&self.root)
            .chain(self.neighbors.iter().flatten())
            .try_fold(0_usize, |used, snapshot| {
                used.checked_add(snapshot.payload_bytes())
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
    pub fn block(
        &self,
        index: [i32; 3],
        sources: &mut SourceManifest,
    ) -> Result<Option<BlockId>, MeshError> {
        self.block_with(index, &mut sources.read_session())
    }

    pub(crate) fn block_with<'input>(
        &'input self,
        index: [i32; 3],
        sources: &mut SourceReadSession<'_, 'input>,
    ) -> Result<Option<BlockId>, MeshError> {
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
        let index = ChunkIndex::containing(pos);
        sources
            .record_brick(snapshot, ColumnKind::Block, index.split().0)
            .map_err(|error| MeshError::Source {
                key: snapshot.key(),
                error,
            })?;
        Ok(Some(read_block(snapshot, index)))
    }

    /// 先无副作用证明原 Cube 读域全空，再按原首次触及顺序登记同一读集。
    pub(crate) fn record_air_domain(
        &self,
        sources: &mut SourceManifest,
    ) -> Result<bool, MeshError> {
        if !self.visit_read_bricks(|snapshot, position| {
            Ok(crate::block_air::brick_is_air(
                &snapshot.data().data().block_brick(position),
            ))
        })? {
            return Ok(false);
        }
        let mut reads = sources.read_session();
        self.visit_read_bricks(|snapshot, position| {
            reads
                .record_brick(snapshot, ColumnKind::Block, position)
                .map_err(|error| MeshError::Source {
                    key: snapshot.key(),
                    error,
                })?;
            Ok(true)
        })
    }

    fn visit_read_bricks<'input>(
        &'input self,
        mut visit: impl FnMut(&'input ChunkSnapshot, BrickPosition) -> Result<bool, MeshError>,
    ) -> Result<bool, MeshError> {
        for position in BrickPosition::all() {
            if !visit(&self.root, position)? {
                return Ok(false);
            }
        }
        let side = space::CHUNK_EDGE_U8 / voxel::BRICK_EDGE;
        for face in CubeFace::ALL {
            let Some(snapshot) = &self.neighbors[face.slot()] else {
                // gather 已核实合法面邻居，缺位仅对应开放世界边界。
                continue;
            };
            let axis = face.axis();
            let b_axis = (axis + 1) % 3;
            let c_axis = (axis + 2) % 3;
            for c in 0..side {
                for b in 0..side {
                    let mut coords = [0; 3];
                    coords[axis] = if face.positive() { 0 } else { side - 1 };
                    coords[b_axis] = b;
                    coords[c_axis] = c;
                    let position = BrickPosition::from_coords(coords).map_err(|_| {
                        MeshError::OutsideStencil {
                            index: coords
                                .map(|value| i32::from(value) * i32::from(voxel::BRICK_EDGE)),
                        }
                    })?;
                    if !visit(snapshot, position)? {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
    }

    pub(super) fn decode_root<'input>(
        &'input self,
        output: &mut Vec<BlockId>,
        sources: &mut SourceReadSession<'_, 'input>,
    ) -> Result<(), MeshError> {
        output.clear();
        output.resize(space::CHUNK_EDGE_USIZE.pow(3), BlockId(0));
        let mut decoded = [BlockId(0); BRICK_VOLUME];
        for position in BrickPosition::all() {
            sources
                .record_brick(&self.root, ColumnKind::Block, position)
                .map_err(|error| MeshError::Source {
                    key: self.key(),
                    error,
                })?;
            match self.root.data().data().block_brick(position) {
                BrickView::Uniform(block) => decoded.fill(block),
                BrickView::Mixed(brick) => brick.decode_into(&mut decoded),
            }
            for index in BrickIndex::all() {
                output[ChunkIndex::from_brick(position, index).linear()] = decoded[index.linear()];
            }
        }
        Ok(())
    }
}

fn read_block(snapshot: &ChunkSnapshot, index: ChunkIndex) -> BlockId {
    let (position, index) = index.split();
    match snapshot.data().data().block_brick(position) {
        BrickView::Uniform(block) => block,
        BrickView::Mixed(brick) => brick.get(index),
    }
}
