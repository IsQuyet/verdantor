use voxel::MemoryUsage;

use crate::MeshError;

use super::clip::{SolidBox, Triangle};

/// 接触裁剪复用的候选盒与三角碎片缓冲，不固定内容表或旧结果。
///
/// 动态缓冲与输出共用入口提供的字节预算。已有历史缓存导致首次超限时，
/// 入口会释放失败计算的私有输出与全部缓存后完整重试一次。正常成功继续复用容量，
/// 不把历史容量当成本次不可避免的工作集。逐半空间的凸多边形使用固定九顶点栈缓冲。
#[derive(Debug, Default)]
pub struct ContactScratch {
    pub(super) boxes: Vec<SolidBox>,
    pub(super) fragments: Vec<Triangle>,
    pub(super) next: Vec<Triangle>,
    pub(super) vertices: Vec<Option<u32>>,
}

impl ContactScratch {
    /// 当前保留的 Rust 缓冲载荷，不含输入与输出，也不含分配器元数据。
    #[must_use]
    pub fn memory_usage(&self) -> MemoryUsage {
        MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes: self.boxes.capacity() * size_of::<SolidBox>()
                + (self.fragments.capacity() + self.next.capacity()) * size_of::<Triangle>()
                + self.vertices.capacity() * size_of::<Option<u32>>(),
        }
    }

    /// 每次 attempt 自行持有私有输出，返回错误前已析构，回收后只允许再完整执行一次。
    pub(super) fn reclaim_on_budget<T>(
        &mut self,
        mut attempt: impl FnMut(&mut Self) -> Result<T, MeshError>,
    ) -> Result<T, MeshError> {
        let had_history = self.memory_usage().heap_bytes > 0;
        match attempt(self) {
            Err(MeshError::OutputBytes { .. }) if had_history => {
                *self = Self::default();
                attempt(self)
            }
            result => result,
        }
    }

    pub(super) fn reset(&mut self, available: usize) {
        self.boxes.clear();
        self.fragments.clear();
        self.next.clear();
        self.vertices.clear();
        if self.memory_usage().total_bytes() > available {
            *self = Self::default();
        }
    }
}

pub(super) fn check_bytes(required: usize, limit: usize) -> Result<(), MeshError> {
    if required > limit {
        Err(MeshError::OutputBytes { required, limit })
    } else {
        Ok(())
    }
}

/// used 已含缓冲当前容量。先核算下一个元素，再预留，拒绝后不留下截断结果。
pub(super) fn push_bounded<T>(
    buffer: &mut Vec<T>,
    value: T,
    used: usize,
    limit: usize,
) -> Result<(), MeshError> {
    if buffer.len() == buffer.capacity() {
        check_bytes(used.saturating_add(size_of::<T>()), limit)?;
        let previous = buffer.capacity();
        buffer.reserve_exact(1);
        check_bytes(
            used.saturating_add((buffer.capacity() - previous) * size_of::<T>()),
            limit,
        )?;
    }
    buffer.push(value);
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;
    use crate::contact::clip::Point;

    fn historical_scratch() -> ContactScratch {
        let triangle = [Point {
            position: [0.0; 3],
            weights: [1.0, 0.0, 0.0],
            original: None,
        }; 3];
        ContactScratch {
            boxes: vec![SolidBox {
                min: [0.0; 3],
                max: [1.0; 3],
            }],
            fragments: vec![triangle],
            next: vec![triangle],
            vertices: vec![Some(0)],
        }
    }

    // 历史超限至多重试一次且先析构失败输出和释放全部容量。
    #[test]
    fn historical_budget_overflow_retries_once_after_dropping_output_and_capacity() {
        struct PrivateOutput<'a>(&'a Cell<usize>);
        impl Drop for PrivateOutput<'_> {
            fn drop(&mut self) {
                self.0.set(self.0.get() + 1);
            }
        }
        let mut scratch = historical_scratch();
        let dropped = Cell::new(0);
        let mut calls = 0;
        let result = scratch.reclaim_on_budget::<()>(|scratch| {
            calls += 1;
            if calls == 2 {
                assert_eq!(dropped.get(), 1);
                assert_eq!(scratch.memory_usage().heap_bytes, 0);
            }
            let _private_output = PrivateOutput(&dropped);
            Err(MeshError::OutputBytes {
                required: 100 + calls,
                limit: 100,
            })
        });
        assert_eq!(calls, 2);
        assert_eq!(dropped.get(), 2);
        assert_eq!(
            result,
            Err(MeshError::OutputBytes {
                required: 102,
                limit: 100
            })
        );
    }

    // 空缓存的本次增长超限不因新建工作集反复重试。
    #[test]
    fn fresh_scratch_budget_overflow_does_not_retry() {
        let mut scratch = ContactScratch::default();
        let mut calls = 0;
        let result = scratch.reclaim_on_budget::<()>(|scratch| {
            calls += 1;
            scratch.boxes.push(SolidBox {
                min: [0.0; 3],
                max: [1.0; 3],
            });
            Err(MeshError::OutputBytes {
                required: 101,
                limit: 100,
            })
        });
        assert_eq!(calls, 1);
        assert_eq!(
            result,
            Err(MeshError::OutputBytes {
                required: 101,
                limit: 100
            })
        );
    }

    // 正常成功保留历史容量且不重复计算。
    #[test]
    fn successful_attempt_preserves_capacity_without_recomputing() {
        let mut scratch = historical_scratch();
        let heap_bytes = scratch.memory_usage().heap_bytes;
        let mut calls = 0;
        let result = scratch.reclaim_on_budget(|_| {
            calls += 1;
            Ok(17)
        });
        assert_eq!(result, Ok(17));
        assert_eq!(calls, 1);
        assert_eq!(scratch.memory_usage().heap_bytes, heap_bytes);
    }

    // 非预算错误不重试也不清空历史容量。
    #[test]
    fn non_budget_failure_preserves_capacity_without_retrying() {
        let mut scratch = historical_scratch();
        let heap_bytes = scratch.memory_usage().heap_bytes;
        let mut calls = 0;
        let result = scratch.reclaim_on_budget::<()>(|_| {
            calls += 1;
            Err(MeshError::OutsideStencil { index: [34; 3] })
        });
        assert_eq!(result, Err(MeshError::OutsideStencil { index: [34; 3] }));
        assert_eq!(calls, 1);
        assert_eq!(scratch.memory_usage().heap_bytes, heap_bytes);
    }

    // 候选盒在超预算时不增长缓冲。
    #[test]
    fn candidate_box_rejection_does_not_grow_buffer() {
        let mut boxes = Vec::new();
        let required = size_of::<SolidBox>();
        let limit = required - 1;
        assert_eq!(
            push_bounded(
                &mut boxes,
                SolidBox {
                    min: [0.0; 3],
                    max: [1.0; 3]
                },
                0,
                limit
            ),
            Err(MeshError::OutputBytes { required, limit })
        );
        assert_eq!(boxes.capacity(), 0);
        assert!(boxes.is_empty());
    }

    // 碎片和已用输出共同核算且拒绝前不分配。
    #[test]
    fn fragment_budget_includes_output_and_rejects_before_allocating() {
        let mut fragments = Vec::new();
        let used = 1024;
        let required = used + size_of::<Triangle>();
        let limit = required - 1;
        let triangle = [Point {
            position: [0.0; 3],
            weights: [1.0, 0.0, 0.0],
            original: None,
        }; 3];
        assert_eq!(
            push_bounded(&mut fragments, triangle, used, limit),
            Err(MeshError::OutputBytes { required, limit })
        );
        assert_eq!(fragments.capacity(), 0);
        assert!(fragments.is_empty());
    }
}
