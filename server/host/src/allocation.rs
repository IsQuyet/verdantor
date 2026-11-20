use std::{
    alloc::Layout,
    collections::VecDeque,
    ops::{Deref, DerefMut},
};

use crate::DisconnectReason;

/// 空 Vec 的一次 exact 预留由 build.rs 固定的已核定标准库保证，后续 push 禁止增长。
pub(crate) struct ExactVec<T> {
    values: Vec<T>,
}

impl<T> ExactVec<T> {
    pub(crate) fn bytes(capacity: usize) -> Result<usize, DisconnectReason> {
        Layout::array::<T>(capacity)
            .map(|layout| layout.size())
            .map_err(|_| DisconnectReason::DeliveryInvariant("精确列表布局溢出"))
    }

    pub(crate) fn new(capacity: usize) -> Result<Self, DisconnectReason> {
        Self::bytes(capacity)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(capacity)
            .map_err(|_| DisconnectReason::AllocationFailed)?;
        if size_of::<T>() == 0 || values.capacity() != capacity {
            return Err(DisconnectReason::DeliveryInvariant("精确 Vec 容量合同漂移"));
        }
        Ok(Self { values })
    }

    pub(crate) fn push(&mut self, value: T) -> Result<(), DisconnectReason> {
        if self.values.len() == self.values.capacity() {
            return Err(DisconnectReason::DeliveryInvariant("精确列表发生隐式增长"));
        }
        self.values.push(value);
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn capacity(&self) -> usize {
        self.values.capacity()
    }

    pub(crate) fn into_box(self) -> Result<Box<[T]>, DisconnectReason> {
        if self.values.len() != self.values.capacity() {
            return Err(DisconnectReason::DeliveryInvariant("Box 转换要求满长列表"));
        }
        let len = self.values.len();
        let values = self.values.into_boxed_slice();
        if values.len() != len {
            return Err(DisconnectReason::DeliveryInvariant("Box 转换改变目录长度"));
        }
        Ok(values)
    }

    pub(crate) fn into_deque(self) -> Result<VecDeque<T>, DisconnectReason> {
        if self.values.len() != self.values.capacity() {
            return Err(DisconnectReason::DeliveryInvariant(
                "Deque 转换要求满长列表",
            ));
        }
        let capacity = self.values.capacity();
        let values = VecDeque::from(self.values);
        if values.capacity() != capacity {
            return Err(DisconnectReason::DeliveryInvariant("Deque 转换改变容量"));
        }
        Ok(values)
    }
}

impl<T> Deref for ExactVec<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        &self.values
    }
}

impl<T> DerefMut for ExactVec<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.values
    }
}

impl<T> IntoIterator for ExactVec<T> {
    type Item = T;
    type IntoIter = std::vec::IntoIter<T>;

    fn into_iter(self) -> Self::IntoIter {
        self.values.into_iter()
    }
}

/// 同步准备调用独占剩余连接额度，W 升级为包含自身的 B 时只增加差额。
pub(crate) struct PreparationReservation {
    bytes: usize,
    limit: usize,
}

impl PreparationReservation {
    pub(crate) fn new(bytes: usize, limit: usize) -> Option<Self> {
        (bytes <= limit).then_some(Self { bytes, limit })
    }

    pub(crate) fn upgrade(&mut self, bytes: usize) -> Result<bool, DisconnectReason> {
        if bytes < self.bytes {
            return Err(DisconnectReason::DeliveryInvariant(
                "批次预留遗漏仍存活工作区",
            ));
        }
        if bytes > self.limit {
            return Ok(false);
        }
        self.bytes = bytes;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 已核定工具链从空 Vec 一次 exact 预留，满长转换保持实际容量和分配地址。
    #[test]
    fn exact_allocation_and_full_conversions_preserve_capacity_and_storage() {
        for count in [0, 1, 3, 8, 65] {
            let mut values = ExactVec::new(count).unwrap();
            assert_eq!(values.capacity(), count);
            for value in 0..count {
                values.push(value).unwrap();
            }
            let pointer = values.as_ptr();
            let boxed = values.into_box().unwrap();
            assert_eq!(boxed.as_ptr(), pointer);
            let mut values = ExactVec::new(count).unwrap();
            for value in 0..count {
                values.push(value).unwrap();
            }
            let pointer = values.as_ptr();
            let deque = values.into_deque().unwrap();
            assert_eq!(deque.capacity(), count);
            if count > 0 {
                assert_eq!(deque.as_slices().0.as_ptr(), pointer);
            }
        }
    }

    // 不满列表的收缩转换和满列表上的增长都在实际操作之前报告合同故障。
    #[test]
    fn exact_lists_reject_implicit_growth_and_shrinking_conversions() {
        let mut values = ExactVec::new(1).unwrap();
        values.push(7_u64).unwrap();
        assert!(matches!(
            values.push(8),
            Err(DisconnectReason::DeliveryInvariant(_))
        ));
        assert_eq!(&*values, &[7]);
        assert!(matches!(
            ExactVec::<u64>::new(2).unwrap().into_box(),
            Err(DisconnectReason::DeliveryInvariant(_))
        ));
        assert!(matches!(
            ExactVec::<u64>::new(2).unwrap().into_deque(),
            Err(DisconnectReason::DeliveryInvariant(_))
        ));
        assert!(ExactVec::<u64>::bytes(usize::MAX).is_err());
    }

    // W 与最终 B 使用同一额度，精确边界成功，少一字节保持原预留。
    #[test]
    fn reservation_upgrade_consumes_only_the_difference_at_exact_boundaries() {
        assert!(PreparationReservation::new(10, 9).is_none());
        let mut reservation = PreparationReservation::new(10, 20).unwrap();
        assert!(!reservation.upgrade(21).unwrap());
        assert_eq!(reservation.bytes, 10);
        assert!(reservation.upgrade(20).unwrap());
        assert_eq!(reservation.bytes, 20);
        assert!(matches!(
            reservation.upgrade(19),
            Err(DisconnectReason::DeliveryInvariant(_))
        ));
    }
}
