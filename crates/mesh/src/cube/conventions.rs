use space::CHUNK_LEVEL;

pub(super) const CHUNK: u8 = 1 << CHUNK_LEVEL;
pub(super) const EDGE: usize = CHUNK as usize;
pub(super) const PLANE: usize = EDGE * EDGE;
const _: () = assert!(CHUNK == 32 && 34 <= u64::BITS);

/// 真实 Cube 的外向面身份，顺序与内容的六面表面数组一致。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum CubeFace {
    /// 负 X 面。
    NegativeX,
    /// 正 X 面。
    PositiveX,
    /// 负 Y 面。
    NegativeY,
    /// 正 Y 面。
    PositiveY,
    /// 负 Z 面。
    NegativeZ,
    /// 正 Z 面。
    PositiveZ,
}
impl CubeFace {
    /// 按 -X、+X、-Y、+Y、-Z、+Z 排列的六面。
    pub const ALL: [Self; 6] = [
        Self::NegativeX,
        Self::PositiveX,
        Self::NegativeY,
        Self::PositiveY,
        Self::NegativeZ,
        Self::PositiveZ,
    ];

    /// 朝方块外部的整数轴向单位法线。
    #[must_use]
    pub fn normal(self) -> [i32; 3] {
        let mut normal = [0; 3];
        normal[self.axis()] = if self.positive() { 1 } else { -1 };
        normal
    }

    /// 矩形的正向 u、v 坐标轴，正轴基向量的叉积 u × v 等于朝外法线。
    ///
    /// 两个轴均沿坐标增加方向，不含隐式镜像或负尺寸。
    #[must_use]
    pub fn axes(self) -> [usize; 2] {
        let axis = self.axis();
        let b = (axis + 1) % 3;
        let c = (axis + 2) % 3;
        if self.positive() { [b, c] } else { [c, b] }
    }

    pub(super) fn slot(self) -> usize {
        usize::from(self as u8)
    }

    pub(super) fn axis(self) -> usize {
        self.slot() / 2
    }

    pub(super) fn positive(self) -> bool {
        !self.slot().is_multiple_of(2)
    }

    pub(super) fn boundary_index(self) -> i32 {
        if self.positive() {
            i32::from(CHUNK)
        } else {
            -1
        }
    }

    pub(super) fn cell(self, depth: u8, u: u8, v: u8) -> [u8; 3] {
        let mut cell = [0; 3];
        cell[self.axis()] = depth;
        let [u_axis, v_axis] = self.axes();
        cell[u_axis] = u;
        cell[v_axis] = v;
        cell
    }
}
