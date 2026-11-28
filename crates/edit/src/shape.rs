use space::{VoxelBox, WorldPos};
use voxel::NaturalSample;

use crate::{EditError, EditShape, MAX_EDIT_VOXELS};

/// 球形笔刷的格原点、格内中心与半径，参数在构造时完成校验。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SphereBrush {
    pub(crate) center: WorldPos,
    // 保存已校验的精确值；将正负零归一，使相等与真实几何一致。
    offset_bits: [u32; 3],
    radius_bits: u32,
}

impl SphereBrush {
    /// 构造球形笔刷；偏移的每个分量采用 `[0, 1)` 格内坐标。
    ///
    /// # Errors
    ///
    /// 半径非正、非有限，或偏移不在格内时拒绝。半径过大也明确拒绝。
    pub fn new(center: WorldPos, offset: [f32; 3], radius: f32) -> Result<Self, EditError> {
        if !radius.is_finite() || radius <= 0.0 || offset.iter().any(|v| !(0.0..1.0).contains(v)) {
            return Err(EditError::InvalidShape);
        }
        // 这个上界比盒预算能容纳的球半径宽松，先排除无法安全转换的任意浮点值。
        if f64::from(radius) > f64::from(MAX_EDIT_VOXELS) {
            return Err(EditError::VolumeLimit);
        }
        Ok(Self {
            center,
            offset_bits: offset.map(|v| if v == 0.0 { 0 } else { v.to_bits() }),
            radius_bits: radius.to_bits(),
        })
    }

    /// 球心的格原点。
    #[must_use]
    pub const fn center(self) -> WorldPos {
        self.center
    }

    /// 球心在该格内的偏移。
    #[must_use]
    pub fn offset(self) -> [f32; 3] {
        self.offset_bits.map(f32::from_bits)
    }

    /// 以格为单位的半径。
    #[must_use]
    pub const fn radius(self) -> f32 {
        f32::from_bits(self.radius_bits)
    }
}

/// 有界的格心扫描范围，包含解析笔刷求值所需的局部坐标。
#[derive(Debug, Clone, Copy)]
pub(crate) struct Footprint {
    pub(crate) bounds: VoxelBox,
    pub(crate) volume: u32,
    anchor: WorldPos,
    min: [i32; 3],
    max: [i32; 3],
    brush: Brush,
}

#[derive(Debug, Clone, Copy)]
enum Brush {
    Box { half: [f64; 3] },
    Sphere { offset: [f64; 3], radius: f64 },
}

impl Footprint {
    pub(crate) fn new(shape: EditShape, smooth: bool) -> Result<Option<Self>, EditError> {
        let anchor = shape.anchor();
        let halo = if smooth {
            i32::from(NaturalSample::SATURATION_DISTANCE)
        } else {
            0
        };
        let (min, max, brush) = match shape {
            EditShape::Voxel(_) => ([-halo; 3], [halo; 3], Brush::Box { half: [0.5; 3] }),
            EditShape::Box { size, .. } => {
                if size.contains(&0) {
                    return Err(EditError::InvalidShape);
                }
                if size.into_iter().any(|edge| edge > MAX_EDIT_VOXELS) {
                    return Err(EditError::VolumeLimit);
                }
                let [Ok(x), Ok(y), Ok(z)] = size.map(i32::try_from) else {
                    return Err(EditError::VolumeLimit);
                };
                (
                    [-halo; 3],
                    [x, y, z].map(|edge| edge - 1 + halo),
                    Brush::Box {
                        half: size.map(|edge| f64::from(edge) / 2.0),
                    },
                )
            }
            EditShape::Sphere(sphere) => {
                let offset = sphere.offset().map(f64::from);
                let radius = f64::from(sphere.radius());
                let reach = radius + f64::from(halo);
                let low = offset.map(|v| v - reach - 0.5);
                let high = offset.map(|v| v + reach - 0.5);
                // 非平滑求值只访问严格内侧的格心，轴向相切面不用进入驻留范围。
                let (min, max) = if smooth {
                    (
                        low.map(|v| cell_delta(v.ceil())),
                        high.map(|v| cell_delta(v.floor())),
                    )
                } else {
                    (
                        low.map(|v| cell_delta(v.floor()) + 1),
                        high.map(|v| cell_delta(v.ceil()) - 1),
                    )
                };
                (min, max, Brush::Sphere { offset, radius })
            }
        };
        let Some(volume) = scan_volume(min, max)? else {
            return Ok(None);
        };
        let low = anchor
            .checked_offset(min.map(i64::from))
            .map_err(EditError::Space)?;
        let high = anchor
            .checked_offset(max.map(i64::from))
            .map_err(EditError::Space)?;
        let bounds = VoxelBox::new(low, high).map_err(EditError::Space)?;
        Ok(Some(Self {
            bounds,
            volume,
            anchor,
            min,
            max,
            brush,
        }))
    }

    pub(crate) fn samples(self) -> impl Iterator<Item = (WorldPos, f64)> {
        let [x, y, z] = self.min;
        let [end_x, end_y, end_z] = self.max;
        (z..=end_z).flat_map(move |z| {
            (y..=end_y).flat_map(move |y| {
                (x..=end_x).map(move |x| {
                    let cell = [x, y, z];
                    // 两个端点已整体通过世界坐标范围检查。
                    let coords = std::array::from_fn(|axis| {
                        self.anchor.coords[axis] + i64::from(cell[axis])
                    });
                    let distance = self
                        .brush
                        .distance(cell.map(|value| f64::from(value) + 0.5));
                    (WorldPos::new(self.anchor.space, coords), distance)
                })
            })
        })
    }
}

impl Brush {
    fn distance(self, cell: [f64; 3]) -> f64 {
        match self {
            Self::Sphere { offset, radius } => {
                let [x, y, z] = std::array::from_fn(|axis| cell[axis] - offset[axis]);
                (x * x + y * y + z * z).sqrt() - radius
            }
            Self::Box { half } => {
                let q: [f64; 3] =
                    std::array::from_fn(|axis| (cell[axis] - half[axis]).abs() - half[axis]);
                let [x, y, z] = q.map(|v| v.max(0.0));
                (x * x + y * y + z * z).sqrt() + q[0].max(q[1]).max(q[2]).min(0.0)
            }
        }
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "球形相对端点已取整，受受检半径和格内偏移约束在 i32 值域内"
)]
fn cell_delta(integral: f64) -> i32 {
    integral as i32
}

fn scan_volume(min: [i32; 3], max: [i32; 3]) -> Result<Option<u32>, EditError> {
    if (0..3).any(|axis| min[axis] > max[axis]) {
        return Ok(None);
    }
    let mut volume = 1_u32;
    for (min, max) in min.into_iter().zip(max) {
        let span = max.abs_diff(min) + 1;
        volume = volume
            .checked_mul(span)
            .filter(|v| *v <= MAX_EDIT_VOXELS)
            .ok_or(EditError::VolumeLimit)?;
    }
    Ok(Some(volume))
}
