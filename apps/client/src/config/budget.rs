use std::num::NonZeroUsize;

/// CPU 显示结果的显式逻辑载荷上限，不预先分配对应内存。
pub(crate) const DISPLAY_MESH_BYTES: usize = 4 * 1024 * 1024 * 1024;
/// 单个在途构建的载荷与 contact 动态工作集上限，与已安装总量分开。
pub(crate) const DISPLAY_BUILD_BYTES: usize = 128 * 1024 * 1024;
/// 场景独占网格资产组的显式逻辑上限，不是驱动物理显存保证。
pub(crate) const SCENE_ASSET_BYTES: usize = 2 * 1024 * 1024 * 1024;
/// 大订阅的有界协议等待，不表示可接受的加载或帧时间。
pub(crate) const MAX_WAIT: std::time::Duration = std::time::Duration::from_mins(2);

pub(crate) const CONTENT_GPU_BYTES: usize = 64 * 1024 * 1024;
pub(crate) const CONTENT_GPU_VERSIONS: usize = 2;
pub(crate) const UPLOAD_BYTES: usize = 80 * 1024 * 1024;

/// 两个 CPU 工作池的预算，不是全进程线程上限。
///
/// 为 Bevy 的三个任务池各预留一个工作线程。低核设备因此可能超配，主线程、
/// 模拟线程及图形驱动线程也不计入这里的预算。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ThreadBudget {
    pub shared: usize,
    pub bevy: usize,
}

impl ThreadBudget {
    pub(crate) fn from_parallelism(parallelism: NonZeroUsize) -> Self {
        let available = parallelism.get();
        let bevy = available.saturating_sub(1).clamp(3, 4);
        let shared = available.saturating_sub(bevy).clamp(1, 8);
        Self { shared, bevy }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 单核预算仍为三个 Bevy 任务池及共享池保留有限工作线程。
    #[test]
    fn single_core_budgets_keep_bounded_workers_for_each_pool() {
        let budget = ThreadBudget::from_parallelism(NonZeroUsize::MIN);
        assert_eq!(budget, ThreadBudget { shared: 1, bevy: 3 });
    }

    // 四核预算分配三个 Bevy 工作线程和一个共享线程。
    #[test]
    fn four_core_budgets_allocate_three_bevy_and_one_shared_worker() {
        let budget = ThreadBudget::from_parallelism(NonZeroUsize::new(4).unwrap());
        assert_eq!(budget, ThreadBudget { shared: 1, bevy: 3 });
    }

    // 八核预算由 Bevy 和共享池各分配四个工作线程。
    #[test]
    fn eight_core_budgets_split_workers_between_bevy_and_shared_pools() {
        let budget = ThreadBudget::from_parallelism(NonZeroUsize::new(8).unwrap());
        assert_eq!(budget, ThreadBudget { shared: 4, bevy: 4 });
    }

    // 极高并行度下两个工作池仍遵守各自线程上限。
    #[test]
    fn high_parallelism_keeps_both_worker_pools_bounded() {
        let budget = ThreadBudget::from_parallelism(NonZeroUsize::new(usize::MAX).unwrap());
        assert_eq!(budget, ThreadBudget { shared: 8, bevy: 4 });
    }

    // 各核数预算遵守池边界，四核以上的总工作线程数至多等于核数。
    #[test]
    fn worker_budgets_respect_pool_bounds_and_available_cores() {
        for cores in 1..=256 {
            let budget = ThreadBudget::from_parallelism(NonZeroUsize::new(cores).unwrap());
            assert!((3..=4).contains(&budget.bevy));
            assert!((1..=8).contains(&budget.shared));
            if cores >= 4 {
                assert!(budget.shared + budget.bevy <= cores);
            }
        }
    }
}
