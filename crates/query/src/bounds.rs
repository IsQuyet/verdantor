use parry3d_f64::math::Vector;
use space::{CHUNK_EDGE_I32, Frame, LocalChunk, SpaceError};

use crate::QueryError;

const MAX_ROOTS: i64 = 64;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Bounds {
    pub(crate) min: Vector,
    pub(crate) max: Vector,
}

impl Bounds {
    pub(crate) fn swept(origin: Vector, displacement: Vector, extent: Vector) -> Self {
        let end = origin + displacement;
        Self {
            min: origin.min(end) - extent,
            max: origin.max(end) + extent,
        }
    }

    pub(crate) fn relative_to(self, offset: Vector) -> Self {
        Self {
            min: self.min - offset,
            max: self.max - offset,
        }
    }

    pub(crate) fn overlaps(self, other: Self) -> bool {
        self.min.cmple(other.max).all() && other.min.cmple(self.max).all()
    }

    pub(crate) fn root_window(self, frame: Frame, padding: f64) -> Result<Window, QueryError> {
        let edge = f64::from(CHUNK_EDGE_I32);
        let scale = |coord: Vector| coord / edge;
        // 查询可以接触合法世界的物理端点。用闭区间覆盖，只在触及世界以外时拒绝。
        let occupied_min = grid(scale(self.min))?;
        let occupied_max = grid(scale(self.max).to_array().map(f64::next_down).into())?;
        frame.to_world_chunk(LocalChunk(occupied_min))?;
        frame.to_world_chunk(LocalChunk(std::array::from_fn(|axis| {
            occupied_max[axis].max(occupied_min[axis])
        })))?;
        let min = grid(
            scale(self.min - Vector::splat(padding))
                .to_array()
                .map(f64::next_down)
                .into(),
        )?;
        let max = grid(scale(self.max + Vector::splat(padding)))?;
        let window = Window { min, max };
        if window.count() > MAX_ROOTS {
            return Err(QueryError::CoverageBudget);
        }
        Ok(window)
    }

    pub(crate) fn hard_window(self) -> Option<Window> {
        let extent = Vector::splat(f64::from(CHUNK_EDGE_I32));
        if !self.overlaps(Self {
            min: Vector::ZERO,
            max: extent,
        }) {
            return None;
        }
        let lower = |value: f64| value.next_down().max(0.0);
        let upper = |value: f64| value.min(f64::from(CHUNK_EDGE_I32 - 1));
        Some(Window {
            min: grid(self.min.to_array().map(lower).map(upper).into()).ok()?,
            max: grid(self.max.max(Vector::ZERO).to_array().map(upper).into()).ok()?,
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Window {
    min: [i32; 3],
    max: [i32; 3],
}

impl Window {
    fn count(self) -> i64 {
        self.min
            .into_iter()
            .zip(self.max)
            .fold(1_i64, |count, (min, max)| {
                count.saturating_mul(i64::from(max) - i64::from(min) + 1)
            })
    }

    pub(crate) fn iter(self) -> impl Iterator<Item = [i32; 3]> {
        let [x0, y0, z0] = self.min;
        let [x1, y1, z1] = self.max;
        (z0..=z1).flat_map(move |z| (y0..=y1).flat_map(move |y| (x0..=x1).map(move |x| [x, y, z])))
    }
}

pub(crate) fn grid(coords: Vector) -> Result<[i32; 3], QueryError> {
    let floored = coords.floor();
    if !floored.is_finite()
        || floored.min_element() < f64::from(i32::MIN)
        || floored.max_element() > f64::from(i32::MAX)
    {
        return Err(SpaceError::LocalOutOfRange.into());
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "分量已经取整并已核对 i32 范围"
    )]
    Ok(floored.to_array().map(|value| value as i32))
}
