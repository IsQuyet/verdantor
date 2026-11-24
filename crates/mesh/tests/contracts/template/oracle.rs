use std::collections::{BTreeSet, HashMap};

use content::CompiledContent;
use mesh::{BlockMesh, CubeFace};

use super::super::fixtures::Placed;
use super::fixtures::{NORMALS, TinyFace, raw_boxes, turns};

// oracle 独立把原始盒填入 1/8 格实体，旋转与边界都不读取编译后的 patch 或网格。
pub(super) fn oracle(content: &CompiledContent, placed: &[Placed]) -> BTreeSet<TinyFace> {
    let mut occupied: HashMap<[i32; 3], [usize; 6]> = HashMap::new();
    for &placed in placed {
        let mut faces = [0_usize; 6];
        for (source, mut normal) in NORMALS.into_iter().enumerate() {
            for _ in 0..turns(placed.turn) {
                normal = [normal[2], normal[1], -normal[0]];
            }
            let world = NORMALS.iter().position(|&value| value == normal).unwrap();
            faces[world] = content
                .surface_id(&format!("test:surface_{source}"))
                .unwrap()
                .index();
        }
        for part in raw_boxes(placed.kind) {
            let min = part.min.map(eighth);
            let max = part.max.map(eighth);
            for z in min[2]..max[2] {
                for y in min[1]..max[1] {
                    for x in min[0]..max[0] {
                        let mut at = [x, y, z];
                        for _ in 0..turns(placed.turn) {
                            at = [at[2], at[1], 7 - at[0]];
                        }
                        let global = std::array::from_fn(|axis| 8 * placed.cell[axis] + at[axis]);
                        occupied.insert(global, faces);
                    }
                }
            }
        }
    }
    let mut result = BTreeSet::new();
    for (&cell, faces) in &occupied {
        if cell.into_iter().any(|value| !(0..256).contains(&value)) {
            continue;
        }
        for (slot, normal) in NORMALS.into_iter().enumerate() {
            let neighbor = std::array::from_fn(|axis| cell[axis] + normal[axis]);
            if !occupied.contains_key(&neighbor) {
                let corner = std::array::from_fn(|axis| cell[axis] + i32::from(normal[axis] > 0));
                result.insert((corner, normal, faces[slot], 3, 2));
            }
        }
    }
    result
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "测试先验证坐标是有限且可精确表示的 1/8 格"
)]
fn eighth(value: f64) -> i32 {
    let scaled = value * 8.0;
    assert!(scaled.is_finite() && (-8.0..=264.0).contains(&scaled));
    assert_eq!(scaled, scaled.round());
    scaled as i32
}

pub(super) fn expand(mesh: &BlockMesh) -> BTreeSet<TinyFace> {
    let mut result = BTreeSet::new();
    for quad in mesh.quads() {
        let origin = quad.origin().map(eighth);
        let [width, height] = quad.size().map(eighth);
        let [u, v] = quad.axes();
        let normal = quad.face().normal();
        assert!(origin.into_iter().all(|value| (0..=256).contains(&value)));
        assert!(width > 0 && height > 0);
        assert_eq!(normal[u], 0);
        assert_eq!(normal[v], 0);
        let mut u_vector = [0; 3];
        let mut v_vector = [0; 3];
        u_vector[u] = 1;
        v_vector[v] = 1;
        let cross = [
            u_vector[1] * v_vector[2] - u_vector[2] * v_vector[1],
            u_vector[2] * v_vector[0] - u_vector[0] * v_vector[2],
            u_vector[0] * v_vector[1] - u_vector[1] * v_vector[0],
        ];
        assert_eq!(cross, normal);
        for dv in 0..height {
            for du in 0..width {
                let mut at = origin;
                at[u] += du;
                at[v] += dv;
                assert!(
                    result.insert((
                        at,
                        normal,
                        quad.surface().index(),
                        quad.period().cells.get(),
                        quad.period().repeats.get(),
                    )),
                    "同一有向细分面被重复输出"
                );
            }
        }
    }
    result
}

pub(super) fn area(mesh: &BlockMesh, face: CubeFace, plane: f64) -> f64 {
    let axis = NORMALS[usize::from(face as u8)]
        .iter()
        .position(|&value| value != 0)
        .unwrap();
    mesh.quads()
        .iter()
        .filter(|quad| quad.face() == face && quad.origin()[axis] == plane)
        .map(|quad| quad.size()[0] * quad.size()[1])
        .sum()
}
