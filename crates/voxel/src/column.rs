use std::{collections::HashSet, io, mem::size_of, sync::Arc};

use crate::{
    BRICK_VOLUME, BRICKS_PER_CHUNK, BrickIndex, BrickVoxel, NaturalBrick, NaturalSample,
    PaletteBrick,
    codec::{BrickId, ByteReader, invalid_data, write_natural_sample, write_u16, write_u64},
};

pub(crate) trait Brick: Clone + std::fmt::Debug {
    type Value: Copy + Eq + std::fmt::Debug;

    fn uniform(value: Self::Value) -> Self;
    fn get(&self, voxel: BrickVoxel) -> Self::Value;
    fn edited(&self, edits: &[(BrickVoxel, Self::Value)]) -> Self;
    fn compacted(&self) -> Self;
    fn uniform_value(&self) -> Option<Self::Value>;
    fn occupied(&self) -> u16;
    fn heap_bytes(&self) -> usize;
    fn value_occupied(value: Self::Value) -> bool;
    fn encode_value(value: Self::Value, out: &mut Vec<u8>);
    fn decode_value(reader: &mut ByteReader<'_>) -> io::Result<Self::Value>;
    fn encode_slot(slot: &Slot<Self>, out: &mut Vec<u8>);
    fn decode_slot(reader: &mut ByteReader<'_>) -> io::Result<Slot<Self>>;
}

impl<Id: BrickId + std::fmt::Debug> Brick for PaletteBrick<Id> {
    type Value = Id;

    fn uniform(value: Id) -> Self {
        Self::uniform(value)
    }

    fn get(&self, voxel: BrickVoxel) -> Id {
        self.get(voxel)
    }

    fn edited(&self, edits: &[(BrickVoxel, Id)]) -> Self {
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

    fn value_occupied(value: Id) -> bool {
        value != Id::default()
    }

    fn encode_value(value: Id, out: &mut Vec<u8>) {
        write_u16(out, value.to_u16());
    }

    fn decode_value(reader: &mut ByteReader<'_>) -> io::Result<Id> {
        Ok(Id::from_u16(reader.read_u16()?))
    }

    fn encode_slot(slot: &Slot<Self>, out: &mut Vec<u8>) {
        match slot {
            Slot::Uniform(value) => {
                out.push(0);
                write_u16(out, value.to_u16());
            }
            Slot::Shared(brick) => brick.encode_tagged(out, Id::to_u16),
        }
    }

    fn decode_slot(reader: &mut ByteReader<'_>) -> io::Result<Slot<Self>> {
        let tag = reader.read_u8()?;
        if tag == 0 {
            Ok(Slot::Uniform(Id::from_u16(reader.read_u16()?)))
        } else {
            Ok(Slot::Shared(Arc::new(Self::decode_with_tag(
                tag,
                reader,
                Id::from_u16,
            )?)))
        }
    }
}

impl Brick for NaturalBrick {
    type Value = NaturalSample;

    fn uniform(value: NaturalSample) -> Self {
        Self::uniform(value)
    }

    fn get(&self, voxel: BrickVoxel) -> NaturalSample {
        self.get(voxel)
    }

    fn edited(&self, edits: &[(BrickVoxel, NaturalSample)]) -> Self {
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

    fn value_occupied(value: NaturalSample) -> bool {
        value.is_inside()
    }

    fn encode_value(value: NaturalSample, out: &mut Vec<u8>) {
        write_natural_sample(out, value);
    }

    fn decode_value(reader: &mut ByteReader<'_>) -> io::Result<NaturalSample> {
        reader.read_natural_sample()
    }

    fn encode_slot(slot: &Slot<Self>, out: &mut Vec<u8>) {
        match slot {
            Slot::Uniform(value) => {
                out.push(0);
                write_natural_sample(out, *value);
            }
            Slot::Shared(brick) => {
                out.push(1);
                brick.encode_bytes(out);
            }
        }
    }

    fn decode_slot(reader: &mut ByteReader<'_>) -> io::Result<Slot<Self>> {
        match reader.read_u8()? {
            0 => Ok(Slot::Uniform(reader.read_natural_sample()?)),
            1 => Ok(Slot::Shared(Arc::new(Self::decode_bytes(reader)?))),
            _ => Err(invalid_data("invalid natural slot tag")),
        }
    }
}

/// 不可变 Brick 槽位的借用视图（均匀槽位不分配 Brick）。
#[derive(Debug)]
pub enum BrickView<'a, Value, B> {
    Uniform(Value),
    Mixed(&'a B),
}

impl<Value: Copy, B> Clone for BrickView<'_, Value, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Value: Copy, B> Copy for BrickView<'_, Value, B> {}

impl<Id: Copy + Eq + Default> BrickView<'_, Id, PaletteBrick<Id>> {
    #[must_use]
    pub fn get(self, voxel: BrickVoxel) -> Id {
        match self {
            Self::Uniform(value) => value,
            Self::Mixed(brick) => brick.get(voxel),
        }
    }

    pub fn decode_into(self, output: &mut [Id; BRICK_VOLUME]) {
        match self {
            Self::Uniform(value) => output.fill(value),
            Self::Mixed(brick) => brick.decode_into(output),
        }
    }
}

impl BrickView<'_, NaturalSample, NaturalBrick> {
    #[must_use]
    pub fn get(self, voxel: BrickVoxel) -> NaturalSample {
        match self {
            Self::Uniform(value) => value,
            Self::Mixed(brick) => brick.get(voxel),
        }
    }

    pub fn decode_into(self, output: &mut [NaturalSample; BRICK_VOLUME]) {
        match self {
            Self::Uniform(value) => output.fill(value),
            Self::Mixed(brick) => brick.decode_into(output),
        }
    }

    pub fn decode_densities_into(self, output: &mut [u8; BRICK_VOLUME]) {
        match self {
            Self::Uniform(value) => output.fill(value.density()),
            Self::Mixed(brick) => brick.decode_densities_into(output),
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) enum Slot<B: Brick> {
    Uniform(B::Value),
    Shared(Arc<B>),
}

impl<B: Brick> Slot<B> {
    const SHARED_OWNER_BYTES: usize = 2 * size_of::<usize>() + size_of::<B>();

    fn view(&self) -> BrickView<'_, B::Value, B> {
        match self {
            Self::Uniform(value) => BrickView::Uniform(*value),
            Self::Shared(brick) => BrickView::Mixed(brick),
        }
    }

    fn get(&self, voxel: BrickVoxel) -> B::Value {
        match self {
            Self::Uniform(value) => *value,
            Self::Shared(brick) => brick.get(voxel),
        }
    }

    fn heap_bytes(&self) -> usize {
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

/// 稀疏 Brick 列目录：只存不同于默认采样的槽位，`present` bitmap rank 即下标。
#[derive(Debug, Clone)]
pub(crate) struct Column<B: Brick> {
    default: B::Value,
    present: u64,
    slots: Option<Arc<Vec<Slot<B>>>>,
}

impl<B: Brick> Column<B> {
    const DIRECTORY_OWNER_BYTES: usize = 2 * size_of::<usize>() + size_of::<Vec<Slot<B>>>();

    pub(crate) const fn uniform(value: B::Value) -> Self {
        Self {
            default: value,
            present: 0,
            slots: None,
        }
    }

    pub(crate) const fn uniform_value(&self) -> Option<B::Value> {
        if self.present == 0 {
            Some(self.default)
        } else {
            None
        }
    }

    fn rank(&self, brick: BrickIndex) -> usize {
        (self.present & ((1_u64 << brick.linear()) - 1)).count_ones() as usize
    }

    pub(crate) fn view(&self, brick: BrickIndex) -> BrickView<'_, B::Value, B> {
        let bit = 1_u64 << brick.linear();
        if self.present & bit == 0 {
            BrickView::Uniform(self.default)
        } else {
            let slots = self
                .slots
                .as_ref()
                .expect("present 置位时稀疏槽位目录必然存在");
            slots[self.rank(brick)].view()
        }
    }

    pub(crate) fn get(&self, brick: BrickIndex, voxel: BrickVoxel) -> B::Value {
        let bit = 1_u64 << brick.linear();
        if self.present & bit == 0 {
            self.default
        } else {
            let slots = self
                .slots
                .as_ref()
                .expect("present 置位时稀疏槽位目录必然存在");
            slots[self.rank(brick)].get(voxel)
        }
    }

    pub(crate) fn edit(&mut self, brick: BrickIndex, edits: &[(BrickVoxel, B::Value)]) {
        if edits
            .iter()
            .all(|&(voxel, value)| self.get(brick, voxel) == value)
        {
            return;
        }
        let bit = 1_u64 << brick.linear();
        let rank = self.rank(brick);
        if self.present & bit == 0 {
            let edited = B::uniform(self.default).edited(edits);
            let vec = Arc::make_mut(self.slots.get_or_insert_with(|| Arc::new(Vec::new())));
            vec.insert(rank, Slot::from_brick(edited));
            self.present |= bit;
        } else {
            let slots = self
                .slots
                .as_mut()
                .expect("present 置位时稀疏槽位目录必然存在");
            let edited = match &slots[rank] {
                Slot::Uniform(value) => B::uniform(*value).edited(edits),
                Slot::Shared(existing) => existing.edited(edits),
            };
            self.replace_slot(brick, Slot::from_brick(edited));
        }
    }

    pub(crate) fn replace(&mut self, brick: BrickIndex, value: B) {
        self.replace_slot(brick, Slot::from_brick(value));
    }

    fn replace_slot(&mut self, brick: BrickIndex, slot: Slot<B>) {
        let rank = self.rank(brick);
        let bit = 1_u64 << brick.linear();
        let is_default = matches!(&slot, Slot::Uniform(value) if *value == self.default);
        if self.present & bit != 0 {
            let vec = Arc::make_mut(
                self.slots
                    .as_mut()
                    .expect("present 置位时稀疏槽位目录必然存在"),
            );
            if is_default {
                vec.remove(rank);
                self.present &= !bit;
                if self.present == 0 {
                    self.slots = None;
                }
            } else {
                vec[rank] = slot;
            }
        } else if !is_default {
            let vec = Arc::make_mut(self.slots.get_or_insert_with(|| Arc::new(Vec::new())));
            vec.insert(rank, slot);
            self.present |= bit;
        }
    }

    pub(crate) fn compact(&mut self) {
        self.compact_touched(u64::MAX);
    }

    pub(crate) fn compact_touched(&mut self, touched_mask: u64) {
        let mut mask = self.present & touched_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as u8;
            mask &= mask - 1;
            let brick = BrickIndex::new(idx).expect("idx < 64");
            let bit = 1_u64 << idx;
            let rank = self.rank(brick);
            let slots = self
                .slots
                .as_ref()
                .expect("present 置位时稀疏槽位目录必然存在");
            if let Slot::Shared(existing) = &slots[rank] {
                let compacted = existing.compacted();
                self.replace(brick, compacted);
            } else if matches!(slots[rank], Slot::Uniform(value) if value == self.default) {
                let vec = Arc::make_mut(
                    self.slots
                        .as_mut()
                        .expect("present 置位时稀疏槽位目录必然存在"),
                );
                vec.remove(rank);
                self.present &= !bit;
                if self.present == 0 {
                    self.slots = None;
                }
            }
        }
        if let Some(slots) = self.slots.as_mut()
            && slots.capacity() > slots.len()
        {
            Arc::make_mut(slots).shrink_to_fit();
        }
        if self.present != u64::MAX {
            return;
        }
        let Some(first) = (match self.view(BrickIndex::new(0).expect("0 < 64")) {
            BrickView::Uniform(value) => Some(value),
            BrickView::Mixed(_) => None,
        }) else {
            return;
        };
        for brick in BrickIndex::all().skip(1) {
            if !matches!(self.view(brick), BrickView::Uniform(v) if v == first) {
                return;
            }
        }
        self.default = first;
        self.present = 0;
        self.slots = None;
    }

    pub(crate) fn same_storage(&self, other: &Self) -> bool {
        self.default == other.default
            && self.present == other.present
            && match (&self.slots, &other.slots) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                _ => false,
            }
    }

    pub(crate) fn summary(&self) -> (u64, u32) {
        let mut bricks = 0;
        let mut count = 0;
        for brick in BrickIndex::all() {
            let occupied = match self.view(brick) {
                BrickView::Uniform(value) => {
                    if B::value_occupied(value) {
                        BRICK_VOLUME as u16
                    } else {
                        0
                    }
                }
                BrickView::Mixed(mixed) => mixed.occupied(),
            };
            if occupied != 0 {
                bricks |= 1_u64 << brick.linear();
            }
            count += u32::from(occupied);
        }
        (bricks, count)
    }

    pub(crate) fn memory_breakdown_dedup(
        &self,
        seen_ptrs: &mut HashSet<usize>,
    ) -> (usize, usize, usize) {
        match &self.slots {
            None => (0, 0, 0),
            Some(slots) => {
                if !seen_ptrs.insert(Arc::as_ptr(slots) as usize) {
                    return (0, 0, 0);
                }
                let dir_bytes =
                    Self::DIRECTORY_OWNER_BYTES + slots.capacity() * size_of::<Slot<B>>();
                let mut brick_bytes = 0;
                let mut shared_bricks = 0;
                for slot in slots.iter() {
                    if let Slot::Shared(brick) = slot
                        && seen_ptrs.insert(Arc::as_ptr(brick) as usize)
                    {
                        brick_bytes += slot.heap_bytes();
                        shared_bricks += 1;
                    }
                }
                (dir_bytes, brick_bytes, shared_bricks)
            }
        }
    }

    pub(crate) fn memory_breakdown(&self) -> (usize, usize, usize) {
        match &self.slots {
            None => (0, 0, 0),
            Some(slots) => {
                let dir_bytes =
                    Self::DIRECTORY_OWNER_BYTES + slots.capacity() * size_of::<Slot<B>>();
                let mut brick_bytes = 0;
                let mut shared_bricks = 0;
                for slot in slots.iter() {
                    let b = slot.heap_bytes();
                    if b > 0 {
                        brick_bytes += b;
                        shared_bricks += 1;
                    }
                }
                (dir_bytes, brick_bytes, shared_bricks)
            }
        }
    }

    pub(crate) fn heap_bytes(&self) -> usize {
        let (dir_bytes, brick_bytes, _) = self.memory_breakdown();
        dir_bytes + brick_bytes
    }

    pub(crate) fn encode_bytes(&self, out: &mut Vec<u8>) {
        B::encode_value(self.default, out);
        write_u64(out, self.present);
        if let Some(slots) = &self.slots {
            debug_assert_eq!(slots.len(), self.present.count_ones() as usize);
            for slot in slots.iter() {
                B::encode_slot(slot, out);
            }
        }
    }

    pub(crate) fn decode_bytes(reader: &mut ByteReader<'_>) -> io::Result<Self> {
        let default = B::decode_value(reader)?;
        let present = reader.read_u64()?;
        if present == 0 {
            return Ok(Self {
                default,
                present: 0,
                slots: None,
            });
        }
        let count = present.count_ones() as usize;
        let mut slots = Vec::with_capacity(count);
        for _ in 0..count {
            slots.push(B::decode_slot(reader)?);
        }
        Ok(Self {
            default,
            present,
            slots: Some(Arc::new(slots)),
        })
    }
}

const _: () = assert!(BRICKS_PER_CHUNK == 64);
