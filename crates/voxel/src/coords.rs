use std::mem::size_of;

pub const BRICK_SHIFT: u8 = 3;
pub const BRICK_EDGE: u8 = 1 << BRICK_SHIFT;
pub const BRICK_VOLUME: usize = 1 << (3 * BRICK_SHIFT);

pub const CHUNK_SHIFT: u8 = 5;
pub const CHUNK_EDGE: u8 = 1 << CHUNK_SHIFT;
pub const CHUNK_EDGE_USIZE: usize = CHUNK_EDGE as usize;
pub const CHUNK_VOLUME: usize = 1 << (3 * CHUNK_SHIFT);

pub const BRICKS_PER_AXIS: u8 = CHUNK_EDGE / BRICK_EDGE;
pub const BRICKS_PER_CHUNK: usize = 1 << (3 * (CHUNK_SHIFT - BRICK_SHIFT));

/// 单个体素边长（米，32³ Chunk 精确对应 16 米立方）。
pub const VOXEL_SIZE_METERS: f32 = 0.5;
/// 单个 L0 Chunk 边长（米）。
pub const CHUNK_SIZE_METERS: f32 = CHUNK_EDGE as f32 * VOXEL_SIZE_METERS;

/// 世界中的 Chunk 坐标（固定 24 字节）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct ChunkCoord {
    pub x: i64,
    pub y: i64,
    pub z: i64,
}

const _: () = assert!(size_of::<ChunkCoord>() == 24);

impl ChunkCoord {
    #[must_use]
    pub const fn new(x: i64, y: i64, z: i64) -> Self {
        Self { x, y, z }
    }

    /// 求包含指定世界格坐标的 Chunk，负坐标按向下取整划分。
    #[must_use]
    pub const fn from_world_voxel(x: i64, y: i64, z: i64) -> Self {
        let edge = CHUNK_EDGE as i64;
        Self {
            x: x.div_euclid(edge),
            y: y.div_euclid(edge),
            z: z.div_euclid(edge),
        }
    }

    /// Chunk 原点对应的世界格坐标（可能溢出时返回 `None`）。
    #[must_use]
    pub const fn origin_voxel(self) -> Option<[i64; 3]> {
        let edge = CHUNK_EDGE as i64;
        let Some(ox) = self.x.checked_mul(edge) else {
            return None;
        };
        let Some(oy) = self.y.checked_mul(edge) else {
            return None;
        };
        let Some(oz) = self.z.checked_mul(edge) else {
            return None;
        };
        Some([ox, oy, oz])
    }

    #[must_use]
    pub const fn offset(self, dx: i64, dy: i64, dz: i64) -> Option<Self> {
        let Some(x) = self.x.checked_add(dx) else {
            return None;
        };
        let Some(y) = self.y.checked_add(dy) else {
            return None;
        };
        let Some(z) = self.z.checked_add(dz) else {
            return None;
        };
        Some(Self { x, y, z })
    }
}

/// Chunk 内的局部格坐标（每轴 `0..32`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct LocalPos {
    pub x: u8,
    pub y: u8,
    pub z: u8,
}

impl LocalPos {
    #[must_use]
    pub const fn new(x: u8, y: u8, z: u8) -> Option<Self> {
        if x < CHUNK_EDGE && y < CHUNK_EDGE && z < CHUNK_EDGE {
            Some(Self { x, y, z })
        } else {
            None
        }
    }

    #[must_use]
    pub const fn from_world_voxel(x: i64, y: i64, z: i64) -> Self {
        let mask = (CHUNK_EDGE - 1) as i64;
        Self {
            x: (x & mask) as u8,
            y: (y & mask) as u8,
            z: (z & mask) as u8,
        }
    }

    #[must_use]
    pub const fn index(self) -> ChunkIndex {
        ChunkIndex(
            (self.x as u16)
                | ((self.y as u16) << CHUNK_SHIFT)
                | ((self.z as u16) << (2 * CHUNK_SHIFT)),
        )
    }

    #[must_use]
    pub const fn coords(self) -> [u8; 3] {
        [self.x, self.y, self.z]
    }
}

/// Chunk 内的线性格索引（`0..32768`，顺序为 `x + 32y + 1024z`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct ChunkIndex(u16);

impl ChunkIndex {
    #[must_use]
    pub const fn new(index: u16) -> Option<Self> {
        if (index as usize) < CHUNK_VOLUME {
            Some(Self(index))
        } else {
            None
        }
    }

    #[must_use]
    pub const fn from_coords(x: u8, y: u8, z: u8) -> Option<Self> {
        match LocalPos::new(x, y, z) {
            Some(pos) => Some(pos.index()),
            None => None,
        }
    }

    #[must_use]
    pub const fn from_brick(brick: BrickIndex, voxel: BrickVoxel) -> Self {
        let [bx, by, bz] = brick.coords();
        let [lx, ly, lz] = voxel.coords();
        let x = (bx << BRICK_SHIFT) | lx;
        let y = (by << BRICK_SHIFT) | ly;
        let z = (bz << BRICK_SHIFT) | lz;
        Self((x as u16) | ((y as u16) << CHUNK_SHIFT) | ((z as u16) << (2 * CHUNK_SHIFT)))
    }

    #[must_use]
    pub const fn linear(self) -> usize {
        self.0 as usize
    }

    #[must_use]
    pub const fn coords(self) -> [u8; 3] {
        let mask = (CHUNK_EDGE - 1) as u16;
        [
            (self.0 & mask) as u8,
            ((self.0 >> CHUNK_SHIFT) & mask) as u8,
            ((self.0 >> (2 * CHUNK_SHIFT)) & mask) as u8,
        ]
    }

    #[must_use]
    pub const fn local_pos(self) -> LocalPos {
        let [x, y, z] = self.coords();
        LocalPos { x, y, z }
    }

    /// 拆分为所属 Brick 槽位与 Brick 内格索引。
    #[must_use]
    pub const fn split(self) -> (BrickIndex, BrickVoxel) {
        let [x, y, z] = self.coords();
        let bx = x >> BRICK_SHIFT;
        let by = y >> BRICK_SHIFT;
        let bz = z >> BRICK_SHIFT;
        let brick = BrickIndex(bx + BRICKS_PER_AXIS * (by + BRICKS_PER_AXIS * bz));

        let bmask = BRICK_EDGE - 1;
        let lx = (x & bmask) as u16;
        let ly = (y & bmask) as u16;
        let lz = (z & bmask) as u16;
        let voxel = BrickVoxel(lx | (ly << BRICK_SHIFT) | (lz << (2 * BRICK_SHIFT)));
        (brick, voxel)
    }

    pub fn all() -> impl ExactSizeIterator<Item = Self> + DoubleEndedIterator {
        (0..CHUNK_VOLUME as u16).map(Self)
    }
}

/// Chunk 内的 Brick 槽位索引（`0..64`，顺序为 `bx + 4by + 16bz`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct BrickIndex(u8);

impl BrickIndex {
    #[must_use]
    pub const fn new(index: u8) -> Option<Self> {
        if (index as usize) < BRICKS_PER_CHUNK {
            Some(Self(index))
        } else {
            None
        }
    }

    #[must_use]
    pub const fn from_coords(bx: u8, by: u8, bz: u8) -> Option<Self> {
        if bx < BRICKS_PER_AXIS && by < BRICKS_PER_AXIS && bz < BRICKS_PER_AXIS {
            Some(Self(bx + BRICKS_PER_AXIS * (by + BRICKS_PER_AXIS * bz)))
        } else {
            None
        }
    }

    #[must_use]
    pub const fn linear(self) -> usize {
        self.0 as usize
    }

    #[must_use]
    pub const fn coords(self) -> [u8; 3] {
        let side = BRICKS_PER_AXIS;
        [
            self.0 % side,
            (self.0 / side) % side,
            self.0 / (side * side),
        ]
    }

    pub fn all() -> impl ExactSizeIterator<Item = Self> + DoubleEndedIterator {
        (0..BRICKS_PER_CHUNK as u8).map(Self)
    }
}

/// Brick 内的格索引（`0..512`，顺序为 `x + 8y + 64z`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct BrickVoxel(u16);

impl BrickVoxel {
    #[must_use]
    pub const fn new(index: u16) -> Option<Self> {
        if (index as usize) < BRICK_VOLUME {
            Some(Self(index))
        } else {
            None
        }
    }

    #[must_use]
    pub const fn from_coords(x: u8, y: u8, z: u8) -> Option<Self> {
        if x < BRICK_EDGE && y < BRICK_EDGE && z < BRICK_EDGE {
            Some(Self(
                (x as u16) | ((y as u16) << BRICK_SHIFT) | ((z as u16) << (2 * BRICK_SHIFT)),
            ))
        } else {
            None
        }
    }

    #[must_use]
    pub const fn linear(self) -> usize {
        self.0 as usize
    }

    #[must_use]
    pub const fn coords(self) -> [u8; 3] {
        let mask = (BRICK_EDGE - 1) as u16;
        [
            (self.0 & mask) as u8,
            ((self.0 >> BRICK_SHIFT) & mask) as u8,
            ((self.0 >> (2 * BRICK_SHIFT)) & mask) as u8,
        ]
    }

    pub fn all() -> impl ExactSizeIterator<Item = Self> + DoubleEndedIterator {
        (0..BRICK_VOLUME as u16).map(Self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_and_brick_indices_round_trip() {
        for index in ChunkIndex::all() {
            let [x, y, z] = index.coords();
            assert_eq!(
                index.linear(),
                x as usize + 32 * (y as usize + 32 * z as usize)
            );
            let (brick, voxel) = index.split();
            assert_eq!(ChunkIndex::from_brick(brick, voxel), index);
            assert_eq!(index.local_pos().index(), index);
        }
        assert!(ChunkIndex::new(CHUNK_VOLUME as u16).is_none());
        assert!(BrickIndex::new(BRICKS_PER_CHUNK as u8).is_none());
        assert!(BrickVoxel::new(BRICK_VOLUME as u16).is_none());
        assert!(LocalPos::new(32, 0, 0).is_none());
    }

    #[test]
    fn negative_world_voxel_uses_floor_division() {
        let coord = ChunkCoord::from_world_voxel(-1, -32, -33);
        assert_eq!(coord, ChunkCoord::new(-1, -1, -2));
        assert_eq!(coord.origin_voxel(), Some([-32, -32, -64]));
        assert_eq!(
            LocalPos::from_world_voxel(-1, -32, -33),
            LocalPos { x: 31, y: 0, z: 31 }
        );
    }
}
