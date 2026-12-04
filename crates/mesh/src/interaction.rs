use std::sync::Arc;

use content::CompiledShape;
use space::ChunkKey;
use voxel::{BlockId, BrickIndex, BrickView, ChunkIndex, ColumnKind, Lookup, NaturalSample};
use world_state::ChunkSnapshot;

use crate::{
    BlockNeighborhood, ChunkNeighborhood, ContactScratch, MeshError, SurfaceMesh, SurfaceScratch,
    contact::contact_surface_with_faces, geometry::NaturalFaceSource, neighborhood::read_snapshot,
    surface_nets::surface_nets_with_faces,
};

/// 一次交互几何准备可复用的私有缓冲，供权威和预测调用同一构建规则。
#[derive(Debug, Default)]
pub struct InteractionScratch {
    surface: SurfaceScratch,
    contact: ContactScratch,
}

/// 一个归属 Chunk 的自然接触面与实际硬形状来源。
///
/// 硬形状按需从冻结的方块列和编译内容取得。同一 Cube 或 Template 的格实例共享
/// 编译形状，保留各自的状态编号，不为每格展开盒或渲染网格。
#[derive(Debug, Clone)]
pub struct InteractionGeometry {
    natural: SurfaceMesh,
    faces: Arc<Vec<NaturalFaceSource>>,
    hard: ChunkSnapshot,
}

impl InteractionGeometry {
    /// 自然接触面在归属区块格盒每一侧可越出的最大格数。
    ///
    /// Surface Nets 使用最小格心索引位于 `-1..=31` 的插值单元，顶点留在这些
    /// 单元的格心凸包内；接触裁剪只取原三角形的子集。该边带用于在形状尚未
    /// 准备时保守确定可能参与查询的归属区块。
    pub const MAX_OVERHANG: f64 = 0.5;

    /// 从一个不可变区域组构建接触面，根区块同时提供硬形状查询。
    ///
    /// `max_bytes` 包含保留的硬来源和接触裁剪的结果及工作缓冲。先运行固定单块
    /// 范围的 Surface Nets 提取，它的临时载荷另受 Chunk 尺寸约束。
    ///
    /// # Errors
    ///
    /// 缺少合法邻域、来源不一致、提取失败或结果与裁剪缓冲超出预算时不交付结果。
    pub fn build(
        key: ChunkKey,
        mut lookup: impl FnMut(ChunkKey) -> Lookup<ChunkSnapshot>,
        scratch: &mut InteractionScratch,
        max_bytes: usize,
    ) -> Result<Self, MeshError> {
        let hard = read_snapshot(key, &mut lookup)?;
        let hard_bytes = hard.memory_usage().total_bytes();
        let _ = remaining_budget(max_bytes, hard_bytes)?;
        let mut lookup = |source| {
            if source == key {
                Lookup::Known(hard.clone())
            } else {
                lookup(source)
            }
        };
        let natural = ChunkNeighborhood::gather(key, &mut lookup)?;
        // 从已冻结的自然邻域重用整组输入，让裁剪与提取始终读取同一版方块和自然列。
        let blocks = BlockNeighborhood::gather(key, |source| {
            natural
                .snapshot(source)
                .cloned()
                .map_or(Lookup::NotResident, Lookup::Known)
        })?;
        let (surface, faces) = surface_nets_with_faces(&natural, &mut scratch.surface)?;
        // 裁剪期间输入与新输出的来源数组可以同时在位；输出容量由裁剪构建器计入。
        let fixed_bytes = hard_bytes.saturating_add(face_bytes(faces.capacity()));
        let contact_budget = remaining_budget(max_bytes, fixed_bytes)?;
        let (natural, clipped_faces) = contact_surface_with_faces(
            &natural,
            &blocks,
            &surface,
            &faces,
            &mut scratch.contact,
            contact_budget,
        )
        .map_err(|error| match error {
            MeshError::OutputBytes { required, .. } => MeshError::OutputBytes {
                required: required.saturating_add(fixed_bytes),
                limit: max_bytes,
            },
            error => error,
        })?;
        Ok(Self {
            natural: natural.into_surface(),
            faces: Arc::new(clipped_faces.unwrap_or(faces)),
            hard,
        })
    }

    /// 在采用屏障重绑定正式快照，沿用已准备的接触几何载荷。
    ///
    /// 除自然面实读来源外，还核对用于选取的根区块完整方块列。任一来源缺失、
    /// 不同或无法证明一致时返回 `None`，不返回部分绑定的几何。
    #[must_use]
    pub fn rebound<'a>(
        &self,
        lookup: impl FnMut(ChunkKey) -> Lookup<&'a ChunkSnapshot>,
    ) -> Option<Self> {
        self.rebind(lookup, |previous, current, masks| {
            previous
                .data()
                .data()
                .first_unshared_brick(current.data().data(), masks)
                .is_none()
        })
    }

    /// 新输入仍有相同几何时共享曲面载荷，并让硬形状查询返回新快照中的状态。
    ///
    /// 自然面依赖密度，接触裁剪依赖编译后的硬形状。按实读 Brick 核对这些值，
    /// 同时检查根区块完整硬列；材质和同形方块编号变化仍绑定新输入。
    #[must_use]
    pub fn reuse_shape<'a>(
        &self,
        lookup: impl FnMut(ChunkKey) -> Lookup<&'a ChunkSnapshot>,
    ) -> Option<Self> {
        self.rebind(lookup, same_shape)
    }

    fn rebind<'a>(
        &self,
        mut lookup: impl FnMut(ChunkKey) -> Lookup<&'a ChunkSnapshot>,
        mut equivalent: impl FnMut(&ChunkSnapshot, &ChunkSnapshot, [u64; 3]) -> bool,
    ) -> Option<Self> {
        let Lookup::Known(hard) = lookup(self.hard.key()) else {
            return None;
        };
        if hard.key() != self.hard.key()
            || hard.generation() != self.hard.generation()
            || hard.changed_at().run() != self.hard.changed_at().run()
            || hard.data().content().id() != self.hard.data().content().id()
            || !equivalent(&self.hard, hard, [0, u64::MAX, 0])
        {
            return None;
        }
        let sources = self.natural.sources().rebound_using(
            |key| {
                if key == hard.key() {
                    Lookup::Known(hard)
                } else {
                    lookup(key)
                }
            },
            equivalent,
        )?;
        Some(Self {
            natural: self.natural.with_sources(sources),
            faces: Arc::clone(&self.faces),
            hard: hard.clone(),
        })
    }

    /// 归属区块局部坐标下的已裁剪自然曲面及其实际读取清单。
    #[must_use]
    pub const fn natural(&self) -> &SurfaceMesh {
        &self.natural
    }

    /// 取得裁剪后索引数组中指定三角面序号的跨阈值采样边。
    ///
    /// 碎片继承原面的采样边；序号越界时返回 `None`。
    #[must_use]
    pub fn natural_face(&self, triangle: u32) -> Option<NaturalFaceSource> {
        self.faces.get(usize::try_from(triangle).ok()?).copied()
    }

    /// 冻结的硬形状来源，查询只使用其中的方块列以及它绑定的内容解释。
    #[must_use]
    pub const fn hard_source(&self) -> &ChunkSnapshot {
        &self.hard
    }

    /// 根区块中该格的实际状态编号，保留形状相同但状态不同的方块身份。
    #[must_use]
    pub fn block(&self, index: ChunkIndex) -> BlockId {
        let (position, index) = index.split();
        match self.hard.data().data().block_brick(position) {
            voxel::BrickView::Uniform(id) => id,
            voxel::BrickView::Mixed(brick) => brick.get(index),
        }
    }

    /// 该格旋转后实际硬形状，坐标相对该格；空格没有形状。
    #[must_use]
    pub fn hard_shape(&self, index: ChunkIndex) -> Option<&CompiledShape> {
        self.hard.data().content().block_shape(self.block(index))
    }

    /// 单份结果可达的载荷字节数，保守地按独立来源计费。
    #[must_use]
    pub fn retained_bytes(&self) -> usize {
        self.natural
            .memory_usage()
            .total_bytes()
            .saturating_add(self.hard.memory_usage().total_bytes())
            .saturating_add(face_bytes(self.faces.capacity()))
    }
}

fn remaining_budget(limit: usize, used: usize) -> Result<usize, MeshError> {
    limit.checked_sub(used).ok_or(MeshError::OutputBytes {
        required: used,
        limit,
    })
}

fn face_bytes(capacity: usize) -> usize {
    size_of::<Vec<NaturalFaceSource>>()
        + 2 * size_of::<usize>()
        + capacity * size_of::<NaturalFaceSource>()
}

fn same_shape(previous: &ChunkSnapshot, current: &ChunkSnapshot, mut masks: [u64; 3]) -> bool {
    let left = previous.data().data();
    let right = current.data().data();
    // 共享槽不需解码；变化的槽才比较决定几何的样本，请求范围不扩大。
    while let Some((column, position)) = left.first_unshared_brick(right, masks) {
        let identical = match column {
            ColumnKind::Natural => brick_equivalent(
                &left.natural_brick(position),
                &right.natural_brick(position),
                voxel::NaturalBrick::get,
                |a: NaturalSample, b| a.density() == b.density(),
            ),
            ColumnKind::Block => {
                let content = current.data().content();
                brick_equivalent(
                    &left.block_brick(position),
                    &right.block_brick(position),
                    voxel::PaletteBrick::get,
                    |a, b| a == b || content.block_shape(a) == content.block_shape(b),
                )
            }
            ColumnKind::Liquid => false,
        };
        if !identical {
            return false;
        }
        masks[column.index()] &= !(1 << position.linear());
    }
    true
}

fn brick_equivalent<T: Copy, B>(
    left: &BrickView<'_, T, B>,
    right: &BrickView<'_, T, B>,
    get: fn(&B, BrickIndex) -> T,
    equal: impl Fn(T, T) -> bool,
) -> bool {
    fn cell<T: Copy, B>(
        view: &BrickView<'_, T, B>,
        index: BrickIndex,
        get: fn(&B, BrickIndex) -> T,
    ) -> T {
        match view {
            BrickView::Uniform(value) => *value,
            BrickView::Mixed(brick) => get(brick, index),
        }
    }
    if let (BrickView::Uniform(a), BrickView::Uniform(b)) = (left, right) {
        return equal(*a, *b);
    }
    BrickIndex::all().all(|index| equal(cell(left, index, get), cell(right, index, get)))
}
