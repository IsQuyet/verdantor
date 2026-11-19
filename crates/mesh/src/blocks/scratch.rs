use voxel::MemoryUsage;

use crate::{CubeScratch, MeshError};

#[derive(Debug, Clone, Copy)]
pub(super) struct Rect {
    pub min: [f64; 2],
    pub max: [f64; 2],
}

impl Rect {
    pub fn intersection(self, other: Self) -> Option<Self> {
        let min = std::array::from_fn(|axis| self.min[axis].max(other.min[axis]));
        let max = std::array::from_fn(|axis| self.max[axis].min(other.max[axis]));
        (0..2)
            .all(|axis| min[axis] < max[axis])
            .then_some(Self { min, max })
    }
}

/// 可复用的 Cube 贪心缓冲与二维覆盖扫描缓冲，不保留已交付输出。
///
/// 所有容量共同受 `block_mesh` 的工作缓冲预算约束，包含复用时保留的未用容量。
/// 覆盖扫描只保存输入矩形、u 边界和当前条带的 v 区间，不累积输出碎片。
#[derive(Debug, Default)]
pub struct BlockScratch {
    pub(super) cubes: CubeScratch,
    pub(super) difference: DifferenceScratch,
}

impl BlockScratch {
    /// 创建空缓冲，按实际输入和显式工作预算扩容并可跨任务复用。
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// 缓冲实际保有的 Rust 容量，不包含输入、输出、内容表或分配器元数据。
    #[must_use]
    pub fn memory_usage(&self) -> MemoryUsage {
        MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes: self.cubes.memory_usage().heap_bytes + self.difference.heap_bytes(),
        }
    }

    pub(super) fn prepare(&mut self, limit: usize) -> Result<ScratchBudget, MeshError> {
        let planned = size_of::<Self>()
            .checked_add(self.cubes.planned_heap_bytes())
            .and_then(|bytes| bytes.checked_add(self.difference.heap_bytes()))
            .ok_or(MeshError::ScratchBytes {
                required: usize::MAX,
                limit,
            })?;
        if planned > limit {
            return Err(MeshError::ScratchBytes {
                required: planned,
                limit,
            });
        }
        // Cube 的三个固定缓冲先统一核算，后续 prepare 不再触发隐式扩容。
        self.cubes.reserve_storage();
        let actual = self.memory_usage().total_bytes();
        if actual > limit {
            self.cubes = CubeScratch::default();
            return Err(MeshError::ScratchBytes {
                required: actual,
                limit,
            });
        }
        Ok(ScratchBudget {
            fixed_bytes: size_of::<Self>() + self.cubes.memory_usage().heap_bytes,
            limit,
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ScratchBudget {
    fixed_bytes: usize,
    limit: usize,
}

#[derive(Debug, Default)]
pub(super) struct DifferenceScratch {
    pub occluders: Vec<Rect>,
    pub cuts: Vec<f64>,
    pub intervals: Vec<[f64; 2]>,
}

impl DifferenceScratch {
    fn heap_bytes(&self) -> usize {
        self.occluders.capacity() * size_of::<Rect>()
            + self.cuts.capacity() * size_of::<f64>()
            + self.intervals.capacity() * size_of::<[f64; 2]>()
    }

    pub fn push_occluder(&mut self, cover: Rect, budget: ScratchBudget) -> Result<(), MeshError> {
        let other_bytes = self.heap_bytes() - self.occluders.capacity() * size_of::<Rect>();
        reserve_next(&mut self.occluders, other_bytes, budget)?;
        self.occluders.push(cover);
        Ok(())
    }

    pub fn push_cut(&mut self, cut: f64, budget: ScratchBudget) -> Result<(), MeshError> {
        let other_bytes = self.heap_bytes() - self.cuts.capacity() * size_of::<f64>();
        reserve_next(&mut self.cuts, other_bytes, budget)?;
        self.cuts.push(cut);
        Ok(())
    }

    pub fn push_interval(
        &mut self,
        interval: [f64; 2],
        budget: ScratchBudget,
    ) -> Result<(), MeshError> {
        let other_bytes = self.heap_bytes() - self.intervals.capacity() * size_of::<[f64; 2]>();
        reserve_next(&mut self.intervals, other_bytes, budget)?;
        self.intervals.push(interval);
        Ok(())
    }
}

fn reserve_next<T>(
    buffer: &mut Vec<T>,
    other_heap_bytes: usize,
    budget: ScratchBudget,
) -> Result<(), MeshError> {
    if buffer.len() < buffer.capacity() {
        return Ok(());
    }
    let overflow = MeshError::ScratchBytes {
        required: usize::MAX,
        limit: budget.limit,
    };
    let other_bytes = budget
        .fixed_bytes
        .checked_add(other_heap_bytes)
        .ok_or(overflow)?;
    let needed = buffer.len().checked_add(1).ok_or(overflow)?;
    let required = needed
        .checked_mul(size_of::<T>())
        .and_then(|bytes| other_bytes.checked_add(bytes))
        .ok_or(overflow)?;
    if required > budget.limit {
        return Err(MeshError::ScratchBytes {
            required,
            limit: budget.limit,
        });
    }
    let max_capacity = (budget.limit - other_bytes) / size_of::<T>();
    let target = buffer
        .capacity()
        .saturating_mul(2)
        .max(needed)
        .min(max_capacity);
    // 几何增长不得挤占其他缓冲或越过总预算，不能依赖 push 的默认倍增。
    buffer.reserve_exact(target - buffer.len());
    let actual = buffer
        .capacity()
        .checked_mul(size_of::<T>())
        .and_then(|bytes| other_bytes.checked_add(bytes))
        .ok_or(overflow)?;
    if actual > budget.limit {
        // reserve_exact 不主动倍增，但仍按返回的实际容量复核并释放超限分配。
        *buffer = Vec::new();
        return Err(MeshError::ScratchBytes {
            required: actual,
            limit: budget.limit,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{DifferenceScratch, Rect, ScratchBudget};
    use crate::MeshError;

    // 三种覆盖缓冲共同计费并在扩容前拒绝。
    #[test]
    fn coverage_buffers_share_budget_and_reject_before_growing() {
        let budget = ScratchBudget {
            fixed_bytes: 0,
            limit: 64,
        };
        let mut scratch = DifferenceScratch::default();
        scratch
            .push_occluder(
                Rect {
                    min: [0.0; 2],
                    max: [1.0; 2],
                },
                budget,
            )
            .unwrap();
        scratch.push_cut(0.0, budget).unwrap();
        scratch.push_cut(1.0, budget).unwrap();
        scratch.push_interval([0.0, 1.0], budget).unwrap();
        assert_eq!(scratch.heap_bytes(), 64);
        for (result, required) in [
            (
                scratch.push_occluder(
                    Rect {
                        min: [0.0; 2],
                        max: [1.0; 2],
                    },
                    budget,
                ),
                96,
            ),
            (scratch.push_cut(0.5, budget), 72),
            (scratch.push_interval([0.25, 0.75], budget), 80),
        ] {
            assert_eq!(
                result,
                Err(MeshError::ScratchBytes {
                    required,
                    limit: 64
                })
            );
            assert_eq!(scratch.heap_bytes(), 64);
        }
    }

    // 倍增超过剩余预算时只预留预算内实际可用容量。
    #[test]
    fn buffer_growth_reserves_only_capacity_available_within_budget() {
        let budget = ScratchBudget {
            fixed_bytes: 0,
            limit: 3 * size_of::<f64>(),
        };
        let mut scratch = DifferenceScratch::default();
        for cut in [0.0, 0.5, 1.0] {
            scratch.push_cut(cut, budget).unwrap();
        }
        assert_eq!(scratch.cuts.capacity(), 3);
        assert_eq!(
            scratch.push_cut(2.0, budget),
            Err(MeshError::ScratchBytes {
                required: 32,
                limit: 24
            })
        );
        assert_eq!(scratch.cuts.capacity(), 3);
    }
}
