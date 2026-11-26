use bevy_math::DVec3;
use bevy_mesh::Mesh;
use content::ShapeBox;
use mesh::{BlockQuad, SurfaceGeometry};
use space::CELL_EDGE_METERS;

pub(super) type Triangle = [[f64; 3]; 3];

pub(super) fn triangles(geometry: &SurfaceGeometry) -> impl Iterator<Item = Triangle> + '_ {
    geometry.indices().chunks_exact(3).map(|indices| {
        [indices[0], indices[1], indices[2]]
            .map(|index| geometry.vertices()[usize::try_from(index).unwrap()].position())
    })
}

pub(super) fn area(triangle: Triangle) -> f64 {
    let [a, b, c] = triangle.map(DVec3::from_array);
    (b - a).cross(c - a).length() * 0.5
}

// 独立验收 oracle：逐半空间裁出实际三角形与闭盒的交集面积，不只检查顶点或质心。
pub(super) fn overlap_area(triangle: Triangle, solid: &ShapeBox) -> f64 {
    let mut polygon = triangle.to_vec();
    for axis in 0..3 {
        for (boundary, sign) in [(solid.min[axis], 1.0), (solid.max[axis], -1.0)] {
            let mut output = Vec::new();
            for edge in 0..polygon.len() {
                let a = polygon[edge];
                let b = polygon[(edge + 1) % polygon.len()];
                let da = sign * (a[axis] - boundary);
                let db = sign * (b[axis] - boundary);
                if da >= 0.0 {
                    output.push(a);
                }
                if (da < 0.0 && db > 0.0) || (da > 0.0 && db < 0.0) {
                    let t = da / (da - db);
                    let mut point = std::array::from_fn(|i| a[i] + t * (b[i] - a[i]));
                    point[axis] = boundary;
                    output.push(point);
                }
            }
            polygon = output;
        }
    }
    (1..polygon.len().saturating_sub(1))
        .map(|i| area([polygon[0], polygon[i], polygon[i + 1]]))
        .sum()
}

pub(super) fn quad_positions(quad: &BlockQuad) -> [[f64; 3]; 6] {
    let [u, v] = quad.axes();
    let [width, height] = quad.size();
    [
        [0.0, 0.0],
        [width, 0.0],
        [width, height],
        [0.0, 0.0],
        [width, height],
        [0.0, height],
    ]
    .map(|[du, dv]| {
        let mut point = quad.origin();
        point[u] += du;
        point[v] += dv;
        point
    })
}

pub(super) fn local_meters(point: [f64; 3]) -> [f32; 3] {
    (DVec3::from_array(point) * CELL_EDGE_METERS)
        .as_vec3()
        .to_array()
}

pub(super) fn positions(mesh: &Mesh) -> &[[f32; 3]] {
    mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        .unwrap()
        .as_float3()
        .unwrap()
}
