use std::sync::Arc;

use content::{CompiledContent, CompiledShape, ShapeBox};
use space::{ChunkKey, SpaceError};
use voxel::{BlockId, BrickView, ChunkIndex, ColumnKind, Lookup};
use world_state::{ChunkSnapshot, SourceManifest, SourceReadSession};

use crate::{
    CubeNeighborhood, MeshError,
    neighborhood::{check_snapshot_context, read_snapshot},
};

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
                    check_snapshot_context(&root, &snapshot)?;
                    neighbors[slot(offset)] = Some(snapshot);
                }
            }
        }
        Ok(Self { root, neighbors })
    }

    /// 本次面片的所有者与局部坐标原点。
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
                .record(snapshot, ColumnKind::Block)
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

    /// 完整持有的区域数据与 Brick 历史载荷之和，不跨快照共享扣重，不含内容表和对象元数据。
    ///
    /// None 表示计费溢出，不能按零字节接纳。
    #[must_use]
    pub fn payload_bytes(&self) -> Option<usize> {
        std::iter::once(&self.root)
            .chain(self.neighbors.iter().flatten())
            .try_fold(0_usize, |used, snapshot| {
                used.checked_add(snapshot.payload_bytes())
            })
    }

    /// 读取相对根块的实际方块身份，全轴索引均允许闭区间 [-1, 32]。
    ///
    /// Some(BlockId(0)) 是合法空气，只有世界外返回 None。
    ///
    /// # Errors
    ///
    /// 超出一格边带返回 `OutsideStencil`，合法但未冻结的区域返回 `MissingChunk`。
    pub fn block(
        &self,
        index: [i32; 3],
        sources: &mut SourceManifest,
    ) -> Result<Option<BlockId>, MeshError> {
        if index.into_iter().any(|value| !(-1..=32).contains(&value)) {
            return Err(MeshError::OutsideStencil { index });
        }
        self.block_with(index, &mut sources.read_session())
    }

    pub(crate) fn block_with<'input>(
        &'input self,
        index: [i32; 3],
        sources: &mut SourceReadSession<'_, 'input>,
    ) -> Result<Option<BlockId>, MeshError> {
        let pos = match self.key().origin().checked_offset(index.map(i64::from)) {
            Ok(pos) => pos,
            Err(SpaceError::CoordinateOverflow) => return Ok(None),
            Err(error) => return Err(MeshError::Space(error)),
        };
        let key = ChunkKey::containing(pos);
        let snapshot = self.snapshot(key).ok_or(MeshError::MissingChunk { key })?;
        let (position, local) = ChunkIndex::containing(pos).split();
        sources
            .record_brick(snapshot, ColumnKind::Block, position)
            .map_err(|error| MeshError::Source { key, error })?;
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
    pub fn shape(
        &self,
        index: [i32; 3],
        sources: &mut SourceManifest,
    ) -> Result<Option<&CompiledShape>, MeshError> {
        self.shape_with(index, &mut sources.read_session())
    }

    pub(crate) fn shape_with<'input>(
        &'input self,
        index: [i32; 3],
        sources: &mut SourceReadSession<'_, 'input>,
    ) -> Result<Option<&'input CompiledShape>, MeshError> {
        let Some(block) = self
            .block_with(index, sources)?
            .filter(|block| block.0 != 0)
        else {
            return Ok(None);
        };
        self.content()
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
    pub fn shape_boxes(
        &self,
        index: [i32; 3],
        sources: &mut SourceManifest,
    ) -> Result<Option<&[ShapeBox]>, MeshError> {
        Ok(self.shape(index, sources)?.map(CompiledShape::boxes))
    }

    pub(crate) fn shape_boxes_with<'input>(
        &'input self,
        index: [i32; 3],
        sources: &mut SourceReadSession<'_, 'input>,
    ) -> Result<Option<&'input [ShapeBox]>, MeshError> {
        Ok(self.shape_with(index, sources)?.map(CompiledShape::boxes))
    }

    /// 探测仅覆盖候选闭盒触及的 Brick，任何未绑定或越界情形均留给原查询诊断。
    pub(crate) fn proves_air_box(
        &self,
        lower: [i32; 3],
        upper: [i32; 3],
        mut visit: impl FnMut(),
    ) -> bool {
        if (0..3).any(|axis| {
            lower[axis] < -1 || upper[axis] > space::CHUNK_EDGE_I32 || lower[axis] > upper[axis]
        }) {
            return false;
        }
        crate::block_air::brick_cells(lower, upper).all(|index| {
            let Ok(pos) = self.key().origin().checked_offset(index.map(i64::from)) else {
                return false;
            };
            let Some(snapshot) = self.snapshot(ChunkKey::containing(pos)) else {
                return false;
            };
            visit();
            crate::block_air::brick_is_air(
                &snapshot
                    .data()
                    .data()
                    .block_brick(ChunkIndex::containing(pos).split().0),
            )
        })
    }

    pub(crate) fn snapshot_count(&self) -> usize {
        1 + self.neighbors.iter().flatten().count()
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
