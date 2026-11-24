use std::collections::BTreeSet;

use content::ShapeBox;
use mesh::NaturalMesh;

pub(super) type Triangle = [[f64; 3]; 3];

type TriangleBits = [[u64; 3]; 3];

pub(super) fn triangles(mesh: &NaturalMesh) -> Vec<Triangle> {
    mesh.geometry()
        .indices()
        .chunks_exact(3)
        .map(|indices| {
            std::array::from_fn(|corner| {
                mesh.geometry().vertices()[usize::try_from(indices[corner]).unwrap()].position()
            })
        })
        .collect()
}

pub(super) fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|axis| a[axis] - b[axis])
}

pub(super) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.into_iter().zip(b).map(|(a, b)| a * b).sum()
}

pub(super) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(super) fn area(triangle: Triangle) -> f64 {
    dot(
        cross(sub(triangle[1], triangle[0]), sub(triangle[2], triangle[0])),
        cross(sub(triangle[1], triangle[0]), sub(triangle[2], triangle[0])),
    )
    .sqrt()
        * 0.5
}

fn inside(point: [f64; 3], solid: &ShapeBox) -> bool {
    (0..3).all(|axis| (solid.min[axis]..=solid.max[axis]).contains(&point[axis]))
}

// 黑盒 oracle 在原三角形上逐面求闭体交集，不依赖 contact 的候选、碎片或输出顶点。
fn overlap_area(triangle: Triangle, solid: &ShapeBox) -> f64 {
    let mut polygon = triangle.to_vec();
    for axis in 0..3 {
        for (boundary, sign) in [(solid.min[axis], 1.0), (solid.max[axis], -1.0)] {
            let mut result = Vec::new();
            for edge in 0..polygon.len() {
                let a = polygon[edge];
                let b = polygon[(edge + 1) % polygon.len()];
                let da = sign * (a[axis] - boundary);
                let db = sign * (b[axis] - boundary);
                if da >= 0.0 {
                    result.push(a);
                }
                if (da < 0.0 && db > 0.0) || (da > 0.0 && db < 0.0) {
                    let t = da / (da - db);
                    let mut point = std::array::from_fn(|axis| a[axis] + t * (b[axis] - a[axis]));
                    point[axis] = boundary;
                    result.push(point);
                }
            }
            polygon = result;
        }
    }
    (1..polygon.len().saturating_sub(1))
        .map(|index| area([polygon[0], polygon[index], polygon[index + 1]]))
        .sum()
}

pub(super) fn covers(triangle: Triangle, point: [f64; 3]) -> bool {
    let edge_u = sub(triangle[1], triangle[0]);
    let edge_v = sub(triangle[2], triangle[0]);
    let delta = sub(point, triangle[0]);
    let normal = cross(edge_u, edge_v);
    if dot(delta, normal).abs() > 1e-10 * dot(normal, normal).sqrt() {
        return false;
    }
    let denominator = dot(edge_u, edge_u) * dot(edge_v, edge_v) - dot(edge_u, edge_v).powi(2);
    if denominator <= 0.0 {
        return false;
    }
    let weight_u = (dot(delta, edge_u) * dot(edge_v, edge_v)
        - dot(delta, edge_v) * dot(edge_u, edge_v))
        / denominator;
    let weight_v = (dot(delta, edge_v) * dot(edge_u, edge_u)
        - dot(delta, edge_u) * dot(edge_u, edge_v))
        / denominator;
    weight_u >= -1e-10 && weight_v >= -1e-10 && weight_u + weight_v <= 1.0 + 1e-10
}

pub(super) fn assert_surface_contract(
    before: &NaturalMesh,
    after: &NaturalMesh,
    boxes: &[ShapeBox],
    normal: [f64; 3],
) {
    assert_eq!(before.method(), after.method());
    assert_eq!(before.geometry().key(), after.geometry().key());
    let before_triangles = triangles(before);
    let after_triangles = triangles(after);
    let exact_output: BTreeSet<TriangleBits> = after_triangles
        .iter()
        .map(|triangle| triangle.map(|point| point.map(f64::to_bits)))
        .collect();
    for &triangle in &after_triangles {
        assert!(
            dot(
                cross(sub(triangle[1], triangle[0]), sub(triangle[2], triangle[0])),
                normal
            ) > 0.0,
            "外向绕序丢失：{triangle:?}"
        );
        for solid in boxes {
            assert!(
                overlap_area(triangle, solid) < 1e-12,
                "输出覆盖硬实体正面积内部：{triangle:?}, {solid:?}"
            );
        }
    }
    for triangle in before_triangles {
        if boxes
            .iter()
            .all(|solid| overlap_area(triangle, solid) == 0.0)
        {
            assert!(
                exact_output.contains(&triangle.map(|point| point.map(f64::to_bits))),
                "未相交三角形被改写：{triangle:?}"
            );
        } else {
            for a in 0..=8 {
                for b in 0..=8 - a {
                    let weights = [
                        f64::from(a) / 8.0,
                        f64::from(b) / 8.0,
                        f64::from(8 - a - b) / 8.0,
                    ];
                    let point = std::array::from_fn(|axis| {
                        (0..3)
                            .map(|corner| weights[corner] * triangle[corner][axis])
                            .sum()
                    });
                    if boxes.iter().all(|solid| !inside(point, solid)) {
                        assert!(
                            after_triangles
                                .iter()
                                .any(|&triangle| covers(triangle, point)),
                            "原三角形外部覆盖丢失：{point:?}"
                        );
                    }
                }
            }
        }
    }
    assert_vertex_geometry(before, after, boxes, normal);
}

fn assert_vertex_geometry(
    before: &NaturalMesh,
    after: &NaturalMesh,
    boxes: &[ShapeBox],
    normal: [f64; 3],
) {
    let old_positions: BTreeSet<[u64; 3]> = before
        .geometry()
        .vertices()
        .iter()
        .map(|vertex| vertex.position().map(f64::to_bits))
        .collect();
    for vertex in after.geometry().vertices() {
        let position = vertex.position();
        assert!(position.into_iter().all(f64::is_finite));
        if !old_positions.contains(&position.map(f64::to_bits)) {
            assert!(
                boxes
                    .iter()
                    .any(|solid| (0..3).any(|axis| position[axis] == solid.min[axis]
                        || position[axis] == solid.max[axis])),
                "新交点未落在实际盒面：{position:?}"
            );
            for (axis, coordinate) in position.into_iter().enumerate() {
                assert!((0.0..1.0).contains(&vertex.fraction()[axis]));
                assert!(
                    (coordinate - (f64::from(vertex.cell()[axis]) + 0.5 + vertex.fraction()[axis]))
                        .abs()
                        < 1e-14
                );
            }
        }
        if let Some(actual) = vertex.normal() {
            assert!((dot(actual, actual) - 1.0).abs() < 1e-12);
            assert!(dot(actual, normal) > 0.0);
        }
    }
}

pub(super) fn horizontal_removed_area(boxes: &[ShapeBox], height: f64) -> f64 {
    let boxes: Vec<_> = boxes
        .iter()
        .filter(|solid| (solid.min[1]..=solid.max[1]).contains(&height))
        .collect();
    let mut xs: Vec<_> = boxes
        .iter()
        .flat_map(|solid| [solid.min[0], solid.max[0]])
        .collect();
    let mut zs: Vec<_> = boxes
        .iter()
        .flat_map(|solid| [solid.min[2], solid.max[2]])
        .collect();
    xs.sort_by(f64::total_cmp);
    xs.dedup();
    zs.sort_by(f64::total_cmp);
    zs.dedup();
    let mut total = 0.0;
    for x in xs.windows(2) {
        for z in zs.windows(2) {
            if boxes
                .iter()
                .any(|solid| inside([(x[0] + x[1]) * 0.5, height, (z[0] + z[1]) * 0.5], solid))
            {
                total += (x[1] - x[0]) * (z[1] - z[0]);
            }
        }
    }
    total
}
