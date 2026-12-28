use crate::{CHUNK_EDGE, CHUNK_SIZE_METERS, ChunkCoord};

pub const MAX_LOD_LEVEL: u8 = 4;
pub const LOD_LEVEL_COUNT: usize = 5;

/// 多级八叉树 LOD 区块坐标（`level ∈ 0..=4`，体素步长 `step = 1 << level`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct LodCoord {
    pub level: u8,
    pub coord: ChunkCoord,
}

impl LodCoord {
    #[must_use]
    pub const fn new(level: u8, coord: ChunkCoord) -> Self {
        Self { level, coord }
    }

    #[must_use]
    pub const fn l0(coord: ChunkCoord) -> Self {
        Self { level: 0, coord }
    }

    /// 体素步长（`1 << level`，单位为 L0 体素数）。
    #[must_use]
    pub const fn step(self) -> i64 {
        1_i64 << self.level
    }

    /// 单块在世界空间覆盖的边长（米，等于 `CHUNK_SIZE_METERS * step`）。
    #[must_use]
    pub const fn size_meters(self) -> f32 {
        CHUNK_SIZE_METERS * (1_u32 << self.level) as f32
    }

    /// 精确对应 2×2×2 父区块坐标（`level + 1`）。
    #[must_use]
    pub const fn parent(self) -> Self {
        Self {
            level: self.level + 1,
            coord: ChunkCoord::new(
                self.coord.x.div_euclid(2),
                self.coord.y.div_euclid(2),
                self.coord.z.div_euclid(2),
            ),
        }
    }

    /// 返回该粗区块精确覆盖的 2×2×2 = 8 个子区块坐标（`level > 0`）。
    #[must_use]
    pub const fn children(self) -> [Self; 8] {
        debug_assert!(self.level > 0);
        let child_level = self.level - 1;
        let bx = self.coord.x * 2;
        let by = self.coord.y * 2;
        let bz = self.coord.z * 2;
        [
            Self::new(child_level, ChunkCoord::new(bx, by, bz)),
            Self::new(child_level, ChunkCoord::new(bx + 1, by, bz)),
            Self::new(child_level, ChunkCoord::new(bx, by + 1, bz)),
            Self::new(child_level, ChunkCoord::new(bx + 1, by + 1, bz)),
            Self::new(child_level, ChunkCoord::new(bx, by, bz + 1)),
            Self::new(child_level, ChunkCoord::new(bx + 1, by, bz + 1)),
            Self::new(child_level, ChunkCoord::new(bx, by + 1, bz + 1)),
            Self::new(child_level, ChunkCoord::new(bx + 1, by + 1, bz + 1)),
        ]
    }

    /// 判断 `ancestor` 是否为 `self` 的同格祖先（或自身）。
    #[must_use]
    pub const fn has_ancestor(self, ancestor: Self) -> bool {
        if ancestor.level < self.level {
            return false;
        }
        let shift = ancestor.level - self.level;
        (self.coord.x >> shift) == ancestor.coord.x
            && (self.coord.y >> shift) == ancestor.coord.y
            && (self.coord.z >> shift) == ancestor.coord.z
    }

    /// 区块原点对应的 L0 世界格坐标（`coord * 32 * step`）。
    #[must_use]
    pub const fn origin_voxel(self) -> Option<[i64; 3]> {
        let span = (CHUNK_EDGE as i64) << self.level;
        let Some(ox) = self.coord.x.checked_mul(span) else {
            return None;
        };
        let Some(oy) = self.coord.y.checked_mul(span) else {
            return None;
        };
        let Some(oz) = self.coord.z.checked_mul(span) else {
            return None;
        };
        Some([ox, oy, oz])
    }
}

/// 3D 轴对齐盒 `[min_m, max_m)` 的保守单态/表面分类结果。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RegionClass {
    /// 区域内（含构网边带）保证全为均匀空气，绝无表面几何。
    AlwaysAir,
    /// 区域内（含构网边带）保证全为均匀纯水体（非实心岩，含液体活跃语义），绝无实体表面几何。
    AlwaysWater,
    /// 区域内（含构网边带）保证全为均匀实心岩体（无液体），绝无表面几何。
    AlwaysSolid,
    /// 区域内可能包含等值面、材质边界、液体表面、洞穴或玩家编辑。
    MaybeSurface,
}

impl RegionClass {
    #[inline]
    #[must_use]
    pub const fn may_have_surface(self) -> bool {
        matches!(self, Self::MaybeSurface)
    }

    #[inline]
    #[must_use]
    pub const fn is_air(self) -> bool {
        matches!(self, Self::AlwaysAir)
    }

    #[inline]
    #[must_use]
    pub const fn is_water(self) -> bool {
        matches!(self, Self::AlwaysWater)
    }

    #[inline]
    #[must_use]
    pub const fn is_solid(self) -> bool {
        matches!(self, Self::AlwaysSolid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parent_and_children_align_exactly_across_negative_and_positive_coords() {
        for level in 1..=MAX_LOD_LEVEL {
            for z in -2_i64..=2 {
                for y in -2_i64..=2 {
                    for x in -2_i64..=2 {
                        let parent = LodCoord::new(level, ChunkCoord::new(x, y, z));
                        let p_origin = parent.origin_voxel().unwrap();
                        let c_span = (CHUNK_EDGE as i64) << (level - 1);
                        let children = parent.children();
                        for (idx, &child) in children.iter().enumerate() {
                            assert_eq!(child.parent(), parent);
                            assert!(child.has_ancestor(parent));
                            let ox = ((idx & 1) as i64) * c_span;
                            let oy = (((idx >> 1) & 1) as i64) * c_span;
                            let oz = (((idx >> 2) & 1) as i64) * c_span;
                            assert_eq!(
                                child.origin_voxel().unwrap(),
                                [p_origin[0] + ox, p_origin[1] + oy, p_origin[2] + oz]
                            );
                        }
                    }
                }
            }
        }
    }
}
