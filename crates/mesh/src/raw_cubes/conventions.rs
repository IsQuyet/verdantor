use space::CHUNK_LEVEL;
use voxel::ChunkIndex;

pub(super) const CHUNK: u8 = 1 << CHUNK_LEVEL;

// 每轴先负后正，轴、邻接偏移、法线与四角绕序都由这个面身份派生。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(super) enum Face {
    NegativeX,
    PositiveX,
    NegativeY,
    PositiveY,
    NegativeZ,
    PositiveZ,
}
impl Face {
    pub(super) const ALL: [Self; 6] = [
        Self::NegativeX,
        Self::PositiveX,
        Self::NegativeY,
        Self::PositiveY,
        Self::NegativeZ,
        Self::PositiveZ,
    ];

    pub(super) fn slot(self) -> usize {
        usize::from(self as u8)
    }

    pub(super) fn axis(self) -> usize {
        self.slot() / 2
    }

    fn positive(self) -> bool {
        !self.slot().is_multiple_of(2)
    }

    pub(super) fn offset(self) -> [i32; 3] {
        let mut offset = [0; 3];
        offset[self.axis()] = if self.positive() { 1 } else { -1 };
        offset
    }

    pub(super) fn normal(self) -> [f64; 3] {
        self.offset().map(f64::from)
    }

    pub(super) fn boundary_index(self) -> i32 {
        if self.positive() {
            i32::from(CHUNK)
        } else {
            -1
        }
    }

    pub(super) fn neighbor_index(self, cell: [u8; 3]) -> [i32; 3] {
        let offset = self.offset();
        std::array::from_fn(|axis| i32::from(cell[axis]) + offset[axis])
    }

    pub(super) fn inside_neighbor(self, cell: [u8; 3]) -> Option<ChunkIndex> {
        let axis = self.axis();
        let mut neighbor = cell;
        neighbor[axis] = if self.positive() {
            neighbor[axis].checked_add(1)?
        } else {
            neighbor[axis].checked_sub(1)?
        };
        ChunkIndex::from_coords(neighbor).ok()
    }

    pub(super) fn corners(self, cell: [u8; 3]) -> [[u8; 3]; 4] {
        let axis = self.axis();
        let b = (axis + 1) % 3;
        let c = (axis + 2) % 3;
        let mut a = cell;
        a[axis] += u8::from(self.positive());
        let mut along_b = a;
        along_b[b] += 1;
        let mut along_c = a;
        along_c[c] += 1;
        let mut diagonal = along_b;
        diagonal[c] += 1;
        // 循环轴序使 b × c 指向正 axis，负面反转同一四角环。
        if self.positive() {
            [a, along_b, diagonal, along_c]
        } else {
            [a, along_c, diagonal, along_b]
        }
    }
}
