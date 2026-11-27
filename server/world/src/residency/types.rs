use std::{num::NonZeroUsize, sync::Arc};

use content::CompiledContent;
use voxel::VoxelSample;
use world_state::ChunkSnapshot;

/// 驻留与任务接纳的有界预算。
#[derive(Debug, Clone, Copy)]
pub struct ResidencyLimits {
    /// 所有兴趣的加载成员数量上限，重叠兴趣按各自工作量保守计费。
    ///
    /// 每个兴趣的待检查集合是当前加载成员的子集，其条目数量也由此预算约束。
    /// 此预算约束工作项数量，`HashSet` 的容量与分配器开销由容器管理。
    pub max_interest_work: NonZeroUsize,
    /// 尚未交回结果的物理任务上限，取消需求不会提前释放此容量。
    pub max_in_flight: NonZeroUsize,
    /// 必须加载或保留的去重 Chunk 并集上限，同时约束实际驻留与物理在途任务总数。
    ///
    /// 接纳并集包含全部活动加载成员、任一滞回内的现有驻留，以及当前加载器无法恢复的
    /// 现有驻留；实际退休前的额外基线驻留继续占用调度槽位。
    pub max_resident_chunks: NonZeroUsize,
    /// 按每个 `ChunkData` 可达内存之和计费的载荷预算。
    ///
    /// 不跨 Chunk 扣除共享，也不包含共享内容快照、目录元数据和外部持有的旧快照。
    pub max_resident_bytes: NonZeroUsize,
}

/// 一次完成结果的明确处置。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstallOutcome {
    /// 结果通过来源与容量检查，成为当前驻留数据。
    Installed,
    /// 请求或所属实例已失效，结果未修改当前状态。
    Stale,
    /// 尚未执行的任务被取消，当前仍需要时保留排队需求。
    Cancelled,
    /// 外部恢复因暂态未确认读推迟，槽位进入暂缓状态并等待水位推进或故障恢复后重试。
    Deferred,
}

/// 从目录事实派生的只读统计。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidencyStats {
    /// 去重后期望载入的 Chunk 数。
    pub desired: usize,
    /// 等待派发的 Chunk 数。
    pub queued: usize,
    /// 物理在途任务数，包括已经取消需求但尚未交回的任务。
    pub in_flight: usize,
    /// 当前驻留 Chunk 数。
    pub resident: usize,
    /// 当前驻留载荷的保守计费字节数。
    pub resident_bytes: usize,
    /// 生成或来源校验失败、等待显式重试的 Chunk 数。
    pub failed: usize,
    /// 因驻留容量不足而等待的 Chunk 数。
    pub blocked: usize,
}

/// 一次借用查询中的合法采样及其内容解释上下文。
#[derive(Debug, Clone, Copy)]
pub struct SampleRef<'a> {
    sample: VoxelSample,
    source: &'a ChunkSnapshot,
}

impl<'a> SampleRef<'a> {
    pub(super) const fn new(sample: VoxelSample, source: &'a ChunkSnapshot) -> Self {
        Self { sample, source }
    }

    /// 单格三列值。
    #[must_use]
    pub const fn sample(&self) -> VoxelSample {
        self.sample
    }

    /// 解释这份采样编号的不可变内容快照。
    #[must_use]
    pub const fn content(&self) -> &Arc<CompiledContent> {
        self.source.data().content()
    }

    /// 运行、区域、生成来源和列版本均来自这份不可变事实。
    #[must_use]
    pub const fn source(&self) -> &ChunkSnapshot {
        self.source
    }
}
