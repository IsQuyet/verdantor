use std::sync::Arc;

use space::{ChunkKey, SpaceError};
use voxel::{ChunkIndex, ColumnKind, Lookup, NaturalId};
use world_state::{ChunkSnapshot, SourceManifest};

use crate::{MeshError, neighborhood::read_snapshot};

use super::conventions::{CHUNK, Face};

/// 原始格盒的不可变输入，只绑定本块和六个合法面邻块的自然列来源。
///
/// 空气仍是合法体素的零材料，世界外没有体素。缺失的合法邻块不能当作两者中的任何一种。
#[derive(Debug, Clone)]
pub struct RawNeighborhood {
    root: ChunkSnapshot,
    neighbors: [Option<ChunkSnapshot>; Face::ALL.len()],
    sources: SourceManifest,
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
        let mut sources =
            SourceManifest::new(root.changed_at().run(), Arc::clone(root.data().content()));
        sources
            .record(&root, ColumnKind::Natural)
            .map_err(|error| MeshError::Source { key, error })?;
        let mut neighbors = std::array::from_fn(|_| None);
        for face in Face::ALL {
            let neighbor = match key.checked_offset(face.offset().map(i64::from)) {
                Ok(neighbor) => neighbor,
                Err(SpaceError::RegionOutsideWorld) => continue,
                Err(error) => return Err(MeshError::Space(error)),
            };
            let snapshot = read_snapshot(neighbor, &mut lookup)?;
            sources
                .record(&snapshot, ColumnKind::Natural)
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

    /// 占据格及输出几何所属的 Chunk。
    #[must_use]
    pub const fn key(&self) -> ChunkKey {
        self.root.key()
    }

    /// 已绑定合法区域的自然列来源，不登记方块列、液体列或世界外区域。
    #[must_use]
    pub const fn sources(&self) -> &SourceManifest {
        &self.sources
    }

    /// 完整持有的 `ChunkData` 载荷之和，不只统计自然列，不跨快照共享扣重。
    ///
    /// 不含内容表及本对象元数据。None 表示计费溢出，不能作为零字节接纳。
    #[must_use]
    pub fn payload_bytes(&self) -> Option<usize> {
        std::iter::once(&self.root)
            .chain(self.neighbors.iter().flatten())
            .try_fold(0_usize, |used, snapshot| {
                used.checked_add(snapshot.data().data().memory_usage().total_bytes())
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
    pub fn material(&self, index: [i32; 3]) -> Result<Option<NaturalId>, MeshError> {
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
        Ok(Some(
            snapshot
                .data()
                .data()
                .get(ChunkIndex::containing(pos))
                .natural
                .material(),
        ))
    }

    pub(super) fn decode_root(&self, output: &mut Vec<NaturalId>) {
        output.clear();
        output.extend(
            ChunkIndex::all().map(|index| self.root.data().data().get(index).natural.material()),
        );
    }
}
