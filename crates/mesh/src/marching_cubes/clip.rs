use space::{CHUNK_EDGE, ChunkKey, RegionId};

/// 只裁剪可寻址世界的物理边界，不裁剪内部 Chunk 的边带几何。
pub(super) struct Domain {
    lower: [bool; 3],
    upper: [bool; 3],
}

impl Domain {
    pub(super) fn new(key: ChunkKey) -> Self {
        let min = key.origin().coords;
        let max = RegionId::from(key).max_inclusive().coords;
        Self {
            lower: min.map(|coord| coord == i64::MIN),
            upper: max.map(|coord| coord == i64::MAX),
        }
    }

    /// 世界低端的外侧半格由虚拟单元补齐，不构造世界外的采样身份。
    pub(super) fn starts(&self) -> [i32; 3] {
        self.lower.map(|boundary| if boundary { -1 } else { 0 })
    }

    pub(super) fn clips(&self, cell: [i32; 3]) -> bool {
        (0..3).any(|axis| {
            self.lower[axis] && cell[axis] == -1
                || self.upper[axis] && i64::from(cell[axis]) == CHUNK_EDGE - 1
        })
    }

    /// 坐标始终是原插值单元的小数，裁剪产生的新点仍使用同一组材料与梯度输入。
    pub(super) fn triangle(&self, cell: [i32; 3], triangle: [[f64; 3]; 3]) -> Vec<[f64; 3]> {
        let mut polygon = triangle.to_vec();
        for (axis, coordinate) in cell.into_iter().enumerate() {
            if self.lower[axis] && coordinate == -1 {
                polygon = clip(polygon, axis, true);
            }
            if self.upper[axis] && i64::from(coordinate) == CHUNK_EDGE - 1 {
                polygon = clip(polygon, axis, false);
            }
        }
        polygon
    }
}

fn clip(polygon: Vec<[f64; 3]>, axis: usize, keep_upper: bool) -> Vec<[f64; 3]> {
    let Some(&last) = polygon.last() else {
        return polygon;
    };
    let inside = |point: [f64; 3]| {
        if keep_upper {
            point[axis] >= 0.5
        } else {
            point[axis] <= 0.5
        }
    };
    let mut result = Vec::with_capacity(polygon.len() + 1);
    let mut previous = last;
    for point in polygon {
        if inside(previous) != inside(point) {
            append(&mut result, intersection(previous, point, axis));
        }
        if inside(point) {
            append(&mut result, point);
        }
        previous = point;
    }
    if result.len() > 1
        && result.first().map(|point| point.map(f64::to_bits))
            == result.last().map(|point| point.map(f64::to_bits))
    {
        result.pop();
    }
    result
}

fn append(polygon: &mut Vec<[f64; 3]>, point: [f64; 3]) {
    if polygon
        .last()
        .is_none_or(|last| last.map(f64::to_bits) != point.map(f64::to_bits))
    {
        polygon.push(point);
    }
}

fn intersection(mut lower: [f64; 3], mut upper: [f64; 3], axis: usize) -> [f64; 3] {
    // 同一边反向遍历也使用相同插值顺序，避免裁剪后的相邻三角形产生不同舍入。
    if lower[axis] > upper[axis] {
        std::mem::swap(&mut lower, &mut upper);
    }
    let t = (0.5 - lower[axis]) / (upper[axis] - lower[axis]);
    let mut point =
        std::array::from_fn(|dimension| (1.0 - t) * lower[dimension] + t * upper[dimension]);
    point[axis] = 0.5;
    point
}

#[cfg(test)]
mod tests {
    use space::{SpaceId, WorldPos};

    use super::*;

    fn key(coordinate: i64) -> ChunkKey {
        ChunkKey::containing(WorldPos::new(SpaceId(1), [coordinate; 3]))
    }

    fn area(polygon: &[[f64; 3]]) -> f64 {
        (1..polygon.len().saturating_sub(1))
            .map(|index| {
                let [a, b, c] = [polygon[0], polygon[index], polygon[index + 1]];
                ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) * 0.5
            })
            .sum()
    }

    // 内部区域不裁剪本地几何也不增加虚拟单元。
    #[test]
    fn interior_regions_preserve_geometry_without_virtual_cells() {
        let domain = Domain::new(key(0));
        let triangle = [[0.0; 3], [1.0, 0.0, 0.0], [1.0; 3]];
        assert_eq!(domain.starts(), [0; 3]);
        assert!(!domain.clips([-1; 3]));
        assert_eq!(domain.triangle([-1; 3], triangle), triangle);
    }

    // 世界低端裁剪实际交线而不是逐顶点夹紧。
    #[test]
    fn lower_world_boundary_clips_intersections_instead_of_clamping_vertices() {
        let domain = Domain::new(key(i64::MIN));
        assert_eq!(domain.starts(), [-1; 3]);
        let cell = [-1, 0, 0];
        assert!(domain.clips(cell));
        let polygon = domain.triangle(cell, [[0.0; 3], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]);
        assert_eq!(polygon.len(), 4);
        assert_eq!(area(&polygon).to_bits(), 0.375_f64.to_bits());
        assert!(polygon.iter().all(|point| point[0] >= 0.5));
    }

    // 世界高端只保留物理范围内的三角形部分。
    #[test]
    fn upper_world_boundary_retains_only_triangles_inside_physical_domain() {
        let domain = Domain::new(key(i64::MAX));
        assert_eq!(domain.starts(), [0; 3]);
        let polygon = domain.triangle([31, 0, 0], [[0.0; 3], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]);
        assert_eq!(polygon.len(), 3);
        assert_eq!(area(&polygon).to_bits(), 0.125_f64.to_bits());
        assert!(polygon.iter().all(|point| point[0] <= 0.5));
    }

    // 三轴世界角裁剪保持原三角形平面且不留重复端点。
    #[test]
    fn world_corner_clipping_preserves_triangle_plane_without_duplicate_endpoints() {
        let domain = Domain::new(key(i64::MIN));
        let polygon = domain.triangle([-1; 3], [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]);
        assert_eq!(polygon.len(), 3);
        for point in polygon {
            assert!(point.into_iter().all(|value| (0.5..=1.0).contains(&value)));
            assert_eq!(point.into_iter().sum::<f64>().to_bits(), 2.0_f64.to_bits());
        }
    }

    // 同一裁剪边反向遍历得到逐位相同的交点。
    #[test]
    fn reversed_clip_edges_produce_bit_identical_intersections() {
        let a = [0.13, 0.19, 0.51];
        let b = [0.91, 0.77, 0.32];
        assert_eq!(
            intersection(a, b, 0).map(f64::to_bits),
            intersection(b, a, 0).map(f64::to_bits)
        );
    }
}
