use std::sync::Arc;

use content::CompiledContent;
use space::{ChunkKey, SpaceError};
use voxel::{
    BRICK_VOLUME, BrickIndex, BrickPosition, BrickView, ChunkIndex, ColumnKind, Lookup, NaturalId,
    NaturalSample,
};
use world_state::{ChunkSnapshot, SourceManifest, SourceReadSession};

use crate::{
    MeshError,
    neighborhood::{check_snapshot_context, read_snapshot},
};

use super::conventions::{CHUNK, Face};

/// 原始格盒的不可变输入，冻结本块和六个合法面邻块，采样时登记自然 Brick 来源。
///
/// 空气仍是合法体素的零材料，世界外没有体素。缺失的合法邻块不能当作两者中的任何一种。
#[derive(Debug, Clone)]
pub struct RawNeighborhood {
    root: ChunkSnapshot,
    neighbors: [Option<ChunkSnapshot>; Face::ALL.len()],
}

impl RawNeighborhood {
    /// 从调用方绑定的同一不可变输入组取得本块和合法面邻块，每块只查询一次。
    ///
    /// 不读取对角邻块，不保留查询闭包，也不使用自然场的世界边界延拓。
    ///
    /// # Errors
    ///
    /// 合法邻块缺失、查询返回其他区域，或运行、内容解释及列来源不符时拒绝整个输入。
    pub fn gather(
        key: ChunkKey,
        mut lookup: impl FnMut(ChunkKey) -> Lookup<ChunkSnapshot>,
    ) -> Result<Self, MeshError> {
        let root = read_snapshot(key, &mut lookup)?;
        let mut neighbors = std::array::from_fn(|_| None);
        for face in Face::ALL {
            let neighbor = match key.checked_offset(face.offset().map(i64::from)) {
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

    /// 占据格及输出几何所属的 Chunk。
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

    /// 为尚未开始读取的阻塞任务建立保守唤醒订阅，不作为成功结果的实际读集。
    ///
    /// # Errors
    ///
    /// 运行或内容解释冲突时拒绝。
    pub fn wake_sources(&self) -> Result<SourceManifest, MeshError> {
        let mut sources = self.new_sources();
        for snapshot in std::iter::once(&self.root).chain(self.neighbors.iter().flatten()) {
            sources
                .record(snapshot, ColumnKind::Natural)
                .map_err(|error| MeshError::Source {
                    key: snapshot.key(),
                    error,
                })?;
        }
        Ok(sources)
    }

    /// 本次冻结输入的唯一内容解释上下文。
    #[must_use]
    pub const fn content(&self) -> &Arc<CompiledContent> {
        self.root.data().content()
    }

    /// 完整持有的区域数据与 Brick 历史载荷之和，不只统计自然列，不跨快照共享扣重。
    ///
    /// 不含内容表及本对象元数据。None 表示计费溢出，不能作为零字节接纳。
    #[must_use]
    pub fn payload_bytes(&self) -> Option<usize> {
        std::iter::once(&self.root)
            .chain(self.neighbors.iter().flatten())
            .try_fold(0_usize, |used, snapshot| {
                used.checked_add(snapshot.payload_bytes())
            })
    }

    /// 读取本块或六向一格面边带的实际自然材料。
    ///
    /// `Some(NaturalId(0))` 表示合法空气，只有世界外不存在的体素返回 None。
    /// 不把外部位置夹回世界内，也不按密度插值推断原始材料。
    ///
    /// # Errors
    ///
    /// 对角位置、超过一格的边带返回 `OutsideStencil`。合法依赖未绑定或其他空间运算失败时拒绝。
    pub fn material(
        &self,
        index: [i32; 3],
        sources: &mut SourceManifest,
    ) -> Result<Option<NaturalId>, MeshError> {
        self.material_with(index, &mut sources.read_session())
    }

    pub(crate) fn material_with<'input>(
        &'input self,
        index: [i32; 3],
        sources: &mut SourceReadSession<'_, 'input>,
    ) -> Result<Option<NaturalId>, MeshError> {
        let inside = |value| (0..i32::from(CHUNK)).contains(&value);
        let face = if index.into_iter().all(inside) {
            None
        } else {
            Some(
                Face::ALL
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
        let (position, local) = ChunkIndex::containing(pos).split();
        sources
            .record_brick(snapshot, ColumnKind::Natural, position)
            .map_err(|error| MeshError::Source {
                key: snapshot.key(),
                error,
            })?;
        let sample = match snapshot.data().data().natural_brick(position) {
            BrickView::Uniform(sample) => sample,
            BrickView::Mixed(brick) => brick.get(local),
        };
        Ok(Some(sample.material()))
    }

    pub(super) fn decode_root<'input>(
        &'input self,
        output: &mut Vec<NaturalId>,
        sources: &mut SourceReadSession<'_, 'input>,
    ) -> Result<(), MeshError> {
        output.clear();
        output.resize(space::CHUNK_EDGE_USIZE.pow(3), NaturalId(0));
        let mut decoded = [NaturalSample::AIR; BRICK_VOLUME];
        for position in BrickPosition::all() {
            sources
                .record_brick(&self.root, ColumnKind::Natural, position)
                .map_err(|error| MeshError::Source {
                    key: self.key(),
                    error,
                })?;
            match self.root.data().data().natural_brick(position) {
                BrickView::Uniform(sample) => decoded.fill(sample),
                BrickView::Mixed(brick) => brick.decode_into(&mut decoded),
            }
            for index in BrickIndex::all() {
                output[ChunkIndex::from_brick(position, index).linear()] =
                    decoded[index.linear()].material();
            }
        }
        Ok(())
    }
}
