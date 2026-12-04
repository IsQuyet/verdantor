use std::{mem::size_of, sync::Arc};

#[cfg(feature = "memory-inventory")]
use crate::PayloadAllocation;
use crate::{
    BRICKS_PER_CHUNK, BrickIndex, BrickPosition, ColumnId, NaturalBrick, NaturalSample,
    PaletteBrick,
};

pub(crate) trait Brick: Clone + std::fmt::Debug {
    type Value: Copy + Eq + std::fmt::Debug;

    fn uniform(value: Self::Value) -> Self;
    fn get(&self, index: BrickIndex) -> Self::Value;
    fn edited(&self, edits: &[(BrickIndex, Self::Value)]) -> Self;
    fn compacted(&self) -> Self;
    fn uniform_value(&self) -> Option<Self::Value>;
    fn occupied(&self) -> u16;
    fn heap_bytes(&self) -> usize;
    fn clone_heap_bytes(&self) -> usize;
    fn uniform_heap_bytes(value: Self::Value) -> usize;
    fn value_occupied(value: Self::Value) -> bool;
}

impl<Id: ColumnId> Brick for PaletteBrick<Id> {
    type Value = Id;
    fn uniform(value: Id) -> Self {
        Self::uniform(value)
    }
    fn get(&self, index: BrickIndex) -> Id {
        self.get(index)
    }
    fn edited(&self, edits: &[(BrickIndex, Id)]) -> Self {
        self.edited(edits)
    }
    fn compacted(&self) -> Self {
        self.compacted()
    }
    fn uniform_value(&self) -> Option<Id> {
        self.uniform_value()
    }
    fn occupied(&self) -> u16 {
        self.mask().count()
    }
    fn heap_bytes(&self) -> usize {
        self.heap_bytes()
    }
    fn clone_heap_bytes(&self) -> usize {
        self.clone_heap_bytes()
    }
    fn uniform_heap_bytes(_: Id) -> usize {
        0
    }
    fn value_occupied(value: Id) -> bool {
        value != Id::NONE
    }
}

impl Brick for NaturalBrick {
    type Value = NaturalSample;
    fn uniform(value: NaturalSample) -> Self {
        Self::uniform(value)
    }
    fn get(&self, index: BrickIndex) -> NaturalSample {
        self.get(index)
    }
    fn edited(&self, edits: &[(BrickIndex, NaturalSample)]) -> Self {
        self.edited(edits)
    }
    fn compacted(&self) -> Self {
        self.compacted()
    }
    fn uniform_value(&self) -> Option<NaturalSample> {
        self.uniform_value()
    }
    fn occupied(&self) -> u16 {
        self.mask().count()
    }
    fn heap_bytes(&self) -> usize {
        self.heap_bytes()
    }
    fn clone_heap_bytes(&self) -> usize {
        self.clone_heap_bytes()
    }
    fn uniform_heap_bytes(_: NaturalSample) -> usize {
        0
    }
    fn value_occupied(value: NaturalSample) -> bool {
        value.is_inside()
    }
}

/// 不可变 Brick 槽位的借用视图。均匀槽位无需分配一个 Brick。
#[derive(Debug, Clone, Copy)]
pub enum BrickView<'a, Value, B> {
    /// 整个 Brick 使用同一值。
    Uniform(Value),
    /// 借用混合 Brick，生命周期受所属 Chunk 约束。
    Mixed(&'a B),
}

#[derive(Debug, Clone)]
pub(crate) enum Slot<B: Brick> {
    Uniform(B::Value),
    Shared(Arc<B>),
}

impl<B: Brick> Slot<B> {
    fn view(&self) -> BrickView<'_, B::Value, B> {
        match self {
            Self::Uniform(value) => BrickView::Uniform(*value),
            Self::Shared(brick) => BrickView::Mixed(brick),
        }
    }
    fn get(&self, index: BrickIndex) -> B::Value {
        match self {
            Self::Uniform(value) => *value,
            Self::Shared(brick) => brick.get(index),
        }
    }

    pub(crate) const SHARED_OWNER_BYTES: usize = 2 * size_of::<usize>() + size_of::<B>();

    pub(crate) fn heap_bytes(&self) -> usize {
        match self {
            Self::Uniform(_) => 0,
            Self::Shared(brick) => Self::SHARED_OWNER_BYTES + brick.heap_bytes(),
        }
    }

    fn from_brick(brick: B) -> Self {
        if let Some(value) = brick.uniform_value() {
            Self::Uniform(value)
        } else {
            Self::Shared(Arc::new(brick))
        }
    }
}

/// 仅存不同于默认采样的槽位，bitmap 的 rank 给出紧凑数组下标。
#[derive(Debug, Clone)]
pub(crate) struct Column<B: Brick> {
    pub(crate) default: B::Value,
    pub(crate) present: u64,
    pub(crate) slots: Arc<Vec<Slot<B>>>,
}

impl<B: Brick> Column<B> {
    pub(crate) fn uniform(value: B::Value) -> Self {
        Self {
            default: value,
            present: 0,
            slots: Arc::new(Vec::new()),
        }
    }

    pub(crate) fn uniform_value(&self) -> Option<B::Value> {
        (self.present == 0).then_some(self.default)
    }

    pub(crate) fn rank(&self, position: BrickPosition) -> usize {
        (self.present & ((1_u64 << position.linear()) - 1)).count_ones() as usize
    }

    pub(crate) fn view(&self, position: BrickPosition) -> BrickView<'_, B::Value, B> {
        if self.present & (1 << position.linear()) == 0 {
            BrickView::Uniform(self.default)
        } else {
            self.slots[self.rank(position)].view()
        }
    }

    pub(crate) fn get(&self, position: BrickPosition, index: BrickIndex) -> B::Value {
        if self.present & (1 << position.linear()) == 0 {
            self.default
        } else {
            self.slots[self.rank(position)].get(index)
        }
    }

    /// 调用方先将同 Brick 的修改合批，且只在值实际变化时走 COW 路径。
    pub(crate) fn edit(&mut self, position: BrickPosition, edits: &[(BrickIndex, B::Value)]) {
        if edits
            .iter()
            .all(|&(index, value)| self.get(position, index) == value)
        {
            return;
        }
        let rank = self.rank(position);
        let bit = 1 << position.linear();
        if self.present & bit == 0 {
            let brick = B::uniform(self.default).edited(edits);
            Arc::make_mut(&mut self.slots).insert(rank, Slot::from_brick(brick));
            self.present |= bit;
        } else {
            let previous = match &self.slots[rank] {
                Slot::Uniform(value) => B::uniform(*value).edited(edits),
                Slot::Shared(brick) => brick.edited(edits),
            };
            Arc::make_mut(&mut self.slots)[rank] = Slot::from_brick(previous);
        }
    }

    pub(crate) fn replace(&mut self, position: BrickPosition, brick: B) {
        self.replace_slot(position, Slot::from_brick(brick));
    }

    pub(crate) fn overlay(&mut self, source: &Self, mask: u64) {
        if mask == u64::MAX {
            self.clone_from(source);
        } else {
            for position in BrickPosition::all().filter(|pos| mask & (1 << pos.linear()) != 0) {
                let slot = if source.present & (1 << position.linear()) == 0 {
                    Slot::Uniform(source.default)
                } else {
                    source.slots[source.rank(position)].clone()
                };
                self.replace_slot(position, slot);
            }
        }
    }

    fn replace_slot(&mut self, position: BrickPosition, slot: Slot<B>) {
        let rank = self.rank(position);
        let bit = 1 << position.linear();
        let is_default = matches!(&slot, Slot::Uniform(value) if *value == self.default);
        if self.present & bit != 0 {
            if is_default {
                Arc::make_mut(&mut self.slots).remove(rank);
                self.present &= !bit;
            } else {
                Arc::make_mut(&mut self.slots)[rank] = slot;
            }
        } else if !is_default {
            Arc::make_mut(&mut self.slots).insert(rank, slot);
            self.present |= bit;
        }
    }

    /// 整理仅遍历本列存在的槽位，不触碰其他列。
    pub(crate) fn compact(&mut self, positions: u64) {
        for position in BrickPosition::all() {
            if positions & self.present & (1 << position.linear()) == 0 {
                continue;
            }
            let rank = self.rank(position);
            if let Slot::Shared(brick) = &self.slots[rank] {
                self.replace(position, brick.compacted());
            } else if matches!(self.slots[rank], Slot::Uniform(value) if value == self.default) {
                Arc::make_mut(&mut self.slots).remove(rank);
                self.present &= !(1 << position.linear());
            }
        }
        let mut first = None;
        for position in BrickPosition::all() {
            let BrickView::Uniform(value) = self.view(position) else {
                return;
            };
            if first.is_some_and(|first| first != value) {
                return;
            }
            first = Some(value);
        }
        if let Some(value) = first {
            self.default = value;
            self.present = 0;
            if !self.slots.is_empty() {
                self.slots = Arc::new(Vec::new());
            }
        }
    }

    pub(crate) fn same_storage(&self, other: &Self) -> bool {
        self.default == other.default
            && self.present == other.present
            && (self.present == 0 || Arc::ptr_eq(&self.slots, &other.slots))
    }

    pub(crate) fn summary(&self) -> (u64, u32) {
        let mut bricks = 0;
        let mut count = 0;
        for position in BrickPosition::all() {
            let occupied = match self.view(position) {
                BrickView::Uniform(value) => {
                    if B::value_occupied(value) {
                        1 << (3 * space::BRICK_LEVEL)
                    } else {
                        0
                    }
                }
                BrickView::Mixed(brick) => brick.occupied(),
            };
            if occupied != 0 {
                bricks |= 1 << position.linear();
            }
            count += u32::from(occupied);
        }
        (bricks, count)
    }

    // std::sync::Arc 的两个计数器另计，不估计分配器头与对齐取整。
    pub(crate) const DIRECTORY_OWNER_BYTES: usize =
        2 * size_of::<usize>() + size_of::<Vec<Slot<B>>>();

    fn directory_heap_bytes(&self) -> usize {
        Self::DIRECTORY_OWNER_BYTES + self.slots.capacity() * size_of::<Slot<B>>()
    }

    pub(crate) fn heap_bytes(&self) -> usize {
        self.directory_heap_bytes() + self.slots.iter().map(Slot::heap_bytes).sum::<usize>()
    }

    #[cfg(feature = "memory-inventory")]
    pub(crate) fn visit_payload_allocations<'a>(
        &'a self,
        visit: &mut impl FnMut(PayloadAllocation<'a>) -> bool,
    ) {
        if visit(PayloadAllocation::of(
            &self.slots,
            self.directory_heap_bytes(),
        )) {
            for slot in self.slots.iter() {
                if let Slot::Shared(brick) = slot {
                    visit(PayloadAllocation::of(brick, slot.heap_bytes()));
                }
            }
        }
    }
}

const _: () = assert!(BRICKS_PER_CHUNK == 64);
