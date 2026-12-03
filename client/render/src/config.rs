use std::{num::NonZeroUsize, sync::Arc};

use rayon::ThreadPool;

/// 下游打包复用的计算池和现有额度。下游独立记账，不从显示任务扣减槽位。
pub(crate) struct DownstreamWork {
    /// 与网格重建共用的池，调用者负责自己任务域的关闭。
    pub pool: Arc<ThreadPool>,
    /// 下游任务域同时承接的最多任务数。
    pub max_in_flight: NonZeroUsize,
    /// 下游最多强持有的原始显示记录总字节数，含共享载荷的保守计费。
    pub max_input_bytes: NonZeroUsize,
}

/// 单个显示几何所有者的有界目录、任务与载荷预算。
#[derive(Debug, Clone, Copy)]
pub struct DisplayLimits {
    /// 仍然需要的 Chunk 数，包括尚无数据的目标。
    pub max_targets: NonZeroUsize,
    /// 物理在途任务数，兴趣取消不提前归还此容量。
    pub max_in_flight: NonZeroUsize,
    /// 所有在途任务固定的区域输入保守字节之和，不扣除共享。
    ///
    /// 不含共享内容表、计算缓冲、输出回报及外部确认视图。这些还分别受任务数、
    /// 固定 L0 算法规模、已安装载荷预算和调用方副本预算约束，不是进程 RSS 上限。
    pub max_input_bytes: NonZeroUsize,
    /// 最多安装的显示结果数，已确认没有自然三角形的结果也计数。
    pub max_meshes: NonZeroUsize,
    /// 当前安装的网格可达 Rust 载荷之和，不跨结果扣除共享，不含外部旧结果。
    pub max_mesh_bytes: NonZeroUsize,
    /// 单任务可交回的几何载荷上限，也限制自然接触裁剪的动态工作集与结果之和。
    ///
    /// 与聚合安装预算分开，避免扩大视距后每个在途任务都可申请聚合容量。
    /// 固定自然算法缓冲与独立受限的方块提取工作缓冲不含在此值内。
    pub max_build_bytes: NonZeroUsize,
}

/// 每次客户端更新的有限推进量，零预算可只推进另一阶段。
#[derive(Debug, Clone, Copy)]
pub struct DisplayBudget {
    /// 最多消费的完成回报数。
    pub results: usize,
    /// 最多尝试准备的目标数，也限制当次派发量。
    pub requests: usize,
}
