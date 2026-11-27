use content::CompiledShape;
use space::ChunkKey;
use voxel::{BlockId, ChunkIndex, Lookup};
use world_state::ChunkSnapshot;

use crate::{
    BlockNeighborhood, ChunkNeighborhood, ContactScratch, MeshError, NaturalMesh, SurfaceScratch,
    contact_surface, neighborhood::read_snapshot, surface_nets,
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
    natural: NaturalMesh,
    hard: ChunkSnapshot,
}

impl InteractionGeometry {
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
        let contact_budget = max_bytes
            .checked_sub(hard_bytes)
            .ok_or(MeshError::OutputBytes {
                required: hard_bytes,
                limit: max_bytes,
            })?;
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
        let surface = surface_nets(&natural, &mut scratch.surface)?;
        let natural = contact_surface(
            &natural,
            &blocks,
            &surface,
            &mut scratch.contact,
            contact_budget,
        )
        .map_err(|error| match error {
            MeshError::OutputBytes { required, .. } => MeshError::OutputBytes {
                required: required.saturating_add(hard_bytes),
                limit: max_bytes,
            },
            error => error,
        })?;
        Ok(Self { natural, hard })
    }

    /// 在采用屏障重绑定正式快照，沿用已准备的接触几何载荷。
    ///
    /// 除自然面实读来源外，还核对用于选取的根区块完整方块列。任一来源缺失、
    /// 不同或无法证明一致时返回 `None`，不返回部分绑定的几何。
    #[must_use]
    pub fn rebound<'a>(
        &self,
        mut lookup: impl FnMut(ChunkKey) -> Lookup<&'a ChunkSnapshot>,
    ) -> Option<Self> {
        let Lookup::Known(hard) = lookup(self.hard.key()) else {
            return None;
        };
        if hard.key() != self.hard.key()
            || hard.generation() != self.hard.generation()
            || hard.changed_at().run() != self.hard.changed_at().run()
            || hard.data().content().id() != self.hard.data().content().id()
            || self
                .hard
                .data()
                .data()
                .first_unshared_brick(hard.data().data(), [0, u64::MAX, 0])
                .is_some()
        {
            return None;
        }
        let sources = self.natural.sources().rebound(|key| {
            if key == hard.key() {
                Lookup::Known(hard)
            } else {
                lookup(key)
            }
        })?;
        Some(Self {
            natural: self.natural.with_sources(sources),
            hard: hard.clone(),
        })
    }

    /// 归属区块局部坐标下的已裁剪自然曲面及其实际读取清单。
    #[must_use]
    pub const fn natural(&self) -> &NaturalMesh {
        &self.natural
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
    }
}
