use crate::LocalBounds;

// 三角形逐一经过六个半空间，每次凸裁剪至多增加一个顶点。
const MAX_POLYGON_VERTICES: usize = 3 + 6;

#[derive(Debug, Clone, Copy)]
pub(super) struct Point {
    pub(super) position: [f64; 3],
    pub(super) weights: [f64; 3],
    pub(super) original: Option<u32>,
}

impl Point {
    const ZERO: Self = Self {
        position: [0.0; 3],
        weights: [0.0; 3],
        original: None,
    };
}

pub(super) type Triangle = [Point; 3];

#[derive(Debug, Clone, Copy)]
pub(super) struct SolidBox {
    pub(super) min: [f64; 3],
    pub(super) max: [f64; 3],
}

impl SolidBox {
    pub(super) fn overlaps(self, bounds: LocalBounds) -> bool {
        (0..3).all(|axis| {
            self.min[axis] <= bounds.max()[axis] && self.max[axis] >= bounds.min()[axis]
        })
    }

    fn planes(self) -> impl Iterator<Item = Plane> {
        (0..3).flat_map(move |axis| {
            [
                Plane {
                    axis,
                    coordinate: self.min[axis],
                    positive: true,
                },
                Plane {
                    axis,
                    coordinate: self.max[axis],
                    positive: false,
                },
            ]
        })
    }

    pub(super) fn intersection(self, triangle: Triangle) -> Polygon {
        let mut polygon = Polygon::triangle(triangle);
        for plane in self.planes() {
            polygon = polygon.clip(plane, true);
            if !polygon.has_area() {
                break;
            }
        }
        polygon
    }

    /// 只把有正面积交集的三角形分解，接触一条边或一个点不会改写原三角形。
    pub(super) fn subtract(
        self,
        triangle: Triangle,
        mut emit: impl FnMut(Triangle) -> Result<(), crate::MeshError>,
    ) -> Result<(), crate::MeshError> {
        if !self.intersection(triangle).has_area() {
            return emit(triangle);
        }
        let mut remaining = Polygon::triangle(triangle);
        for plane in self.planes() {
            let outside = remaining.clip(plane, false);
            for triangle in outside.triangles() {
                emit(triangle)?;
            }
            remaining = remaining.clip(plane, true);
            if !remaining.has_area() {
                break;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Plane {
    axis: usize,
    coordinate: f64,
    positive: bool,
}

impl Plane {
    fn signed_distance(self, point: Point) -> f64 {
        let distance = point.position[self.axis] - self.coordinate;
        if self.positive { distance } else { -distance }
    }

    #[expect(
        clippy::float_cmp,
        reason = "闭体精确端点和恒定坐标必须原样保留，epsilon 会扩大硬几何并移动交线"
    )]
    fn intersection(self, mut a: Point, mut b: Point) -> Point {
        // 同一条边的相反绕序也从同一端计算，避免共享交点因方向不同出现舍入裂缝。
        if a.position[self.axis] > b.position[self.axis] {
            std::mem::swap(&mut a, &mut b);
        }
        if a.position[self.axis] == self.coordinate {
            return a;
        }
        if b.position[self.axis] == self.coordinate {
            return b;
        }
        let t = (self.coordinate - a.position[self.axis])
            / (b.position[self.axis] - a.position[self.axis]);
        let interpolate = |a: f64, b: f64| {
            if a == b { a } else { a + t * (b - a) }
        };
        let mut position =
            std::array::from_fn(|axis| interpolate(a.position[axis], b.position[axis]));
        position[self.axis] = self.coordinate;
        Point {
            position,
            weights: std::array::from_fn(|corner| {
                interpolate(a.weights[corner], b.weights[corner])
            }),
            original: None,
        }
    }
}

pub(super) struct Polygon {
    points: [Point; MAX_POLYGON_VERTICES],
    len: usize,
}

impl Polygon {
    fn triangle(triangle: Triangle) -> Self {
        let mut points = [Point::ZERO; MAX_POLYGON_VERTICES];
        points[..3].copy_from_slice(&triangle);
        Self { points, len: 3 }
    }

    fn empty() -> Self {
        Self {
            points: [Point::ZERO; MAX_POLYGON_VERTICES],
            len: 0,
        }
    }

    #[expect(
        clippy::float_cmp,
        reason = "只合并完全相同的相邻端点，不吞掉正面积薄片"
    )]
    fn append(&mut self, point: Point) {
        if self.len == 0 || self.points[self.len - 1].position != point.position {
            self.points[self.len] = point;
            self.len += 1;
        }
    }

    #[expect(
        clippy::float_cmp,
        reason = "闭环末端仅移除与首点完全相同的坐标，不能通过容差修改覆盖"
    )]
    fn clip(&self, plane: Plane, keep_inside: bool) -> Self {
        if self.len == 0 {
            return Self::empty();
        }
        // 闭体的共面正面积片归硬几何，不能因 outside 也包含边界而输出共面自然片。
        if !keep_inside
            && !self.points[..self.len]
                .iter()
                .any(|&point| plane.signed_distance(point) < 0.0)
        {
            return Self::empty();
        }
        let keep = |point| {
            let distance = plane.signed_distance(point);
            if keep_inside {
                distance >= 0.0
            } else {
                distance <= 0.0
            }
        };
        let mut output = Self::empty();
        let mut previous = self.points[self.len - 1];
        for &point in &self.points[..self.len] {
            if keep(previous) != keep(point) {
                output.append(plane.intersection(previous, point));
            }
            if keep(point) {
                output.append(point);
            }
            previous = point;
        }
        if output.len > 1 && output.points[0].position == output.points[output.len - 1].position {
            output.len -= 1;
        }
        output
    }

    pub(super) fn has_area(&self) -> bool {
        self.triangles().next().is_some()
    }

    fn triangles(&self) -> impl Iterator<Item = Triangle> + '_ {
        (1..self.len.saturating_sub(1))
            .map(|index| [self.points[0], self.points[index], self.points[index + 1]])
            .filter(|triangle| has_area(*triangle))
    }
}

pub(super) fn has_area(triangle: Triangle) -> bool {
    crate::geometry::has_triangle_area(triangle.map(|point| point.position))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(position: [f64; 3]) -> Point {
        Point {
            position,
            weights: [1.0, 0.0, 0.0],
            original: None,
        }
    }

    // 反向端点的交点逐位相同且准确落在非二进制盒面。
    #[test]
    fn reversed_edge_intersections_match_bits_on_nonbinary_box_plane() {
        let plane = Plane {
            axis: 0,
            coordinate: 0.1,
            positive: true,
        };
        let a = point([-0.4, 0.19, 0.51]);
        let b = point([0.91, 0.77, 0.32]);
        let forward = plane.intersection(a, b);
        let reverse = plane.intersection(b, a);
        assert_eq!(
            forward.position.map(f64::to_bits),
            reverse.position.map(f64::to_bits)
        );
        assert_eq!(forward.position[0].to_bits(), 0.1_f64.to_bits());
    }

    // 共面重叠片属于硬闭体但只有边接触不改写三角形。
    #[test]
    fn coplanar_overlap_belongs_to_solid_but_edge_contact_preserves_triangle() {
        let solid = SolidBox {
            min: [0.0; 3],
            max: [1.0; 3],
        };
        let triangle = [[0.0; 3], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].map(point);
        let mut output = Vec::new();
        solid
            .subtract(triangle, |triangle| {
                output.push(triangle);
                Ok(())
            })
            .unwrap();
        assert!(output.is_empty());
        let triangle = [[0.0; 3], [-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]].map(point);
        solid
            .subtract(triangle, |triangle| {
                output.push(triangle);
                Ok(())
            })
            .unwrap();
        assert_eq!(output.len(), 1);
        assert_eq!(
            output[0].map(|point| point.position),
            triangle.map(|point| point.position)
        );
    }
}
