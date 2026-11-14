use voxel::NaturalSample;

use crate::{
    ChunkNeighborhood, MeshError, NATURAL_HALO, NaturalMesh, NaturalMethod, NaturalVertex,
    geometry::MeshBuilder,
};

use super::{
    SurfaceScratch,
    scratch::{CELL_EDGE, CHUNK, SAMPLE_EDGE, linear},
};

/// 从已绑定的格心采样提取自然曲面，所有输出坐标相对归属 Chunk，单位是格。
///
/// 每个跨面单元用十二条边的交点质心定位顶点，法线由八角格心的中心差分插值得到。
/// 采样边按最小端点所在 Chunk 唯一归属，邻域只用于复算共享顶点，不重复输出面。
/// 世界端点使用已准备的恒定法向延拓，虚拟边界单元质心落在合法物理边界平面，
/// 不使用外部空气封口，也不把内部 Chunk 的越界顶点静默夹回格盒。
///
/// # Errors
///
/// 输入采样缺失、顶点编号无法表示或跨面边缺少对应单元时拒绝，不返回半份网格。
pub fn surface_nets(
    neighborhood: &ChunkNeighborhood,
    scratch: &mut SurfaceScratch,
) -> Result<NaturalMesh, MeshError> {
    let may_cross = scratch.prepare(neighborhood)?;
    let mut extractor = Extractor {
        scratch,
        mesh: MeshBuilder::default(),
    };
    if may_cross {
        for z in 0..CHUNK {
            for y in 0..CHUNK {
                for x in 0..CHUNK {
                    for axis in 0..3 {
                        extractor.edge([x, y, z], axis)?;
                    }
                }
            }
        }
    }
    Ok(extractor.mesh.finish(
        neighborhood.key(),
        NaturalMethod::SurfaceNets,
        neighborhood.natural_sources().clone(),
    ))
}

struct Extractor<'a> {
    scratch: &'a mut SurfaceScratch,
    mesh: MeshBuilder,
}
impl Extractor<'_> {
    fn sample(&self, index: [usize; 3]) -> NaturalSample {
        self.scratch.samples[linear(index, SAMPLE_EDGE)]
    }

    fn edge(&mut self, min: [u8; 3], axis: usize) -> Result<(), MeshError> {
        let lower = min.map(|value| usize::from(value) + usize::from(NATURAL_HALO));
        let mut upper = lower;
        upper[axis] += 1;
        let inside = self.sample(lower).is_inside();
        if inside == self.sample(upper).is_inside() {
            return Ok(());
        }
        let b = (axis + 1) % 3;
        let c = (axis + 2) % 3;
        let upper_cell = min.map(|value| value + 1);
        let mut lower_cell = upper_cell;
        lower_cell[b] -= 1;
        lower_cell[c] -= 1;
        let mut along_b = upper_cell;
        along_b[c] -= 1;
        let mut along_c = upper_cell;
        along_c[b] -= 1;
        // b、c 使用循环轴序，b × c 指向正 axis，密度由内到外决定绕序。
        let cells = if inside {
            [lower_cell, along_b, upper_cell, along_c]
        } else {
            [lower_cell, along_c, upper_cell, along_b]
        };
        let mut face = [0; 4];
        for (target, cell) in face.iter_mut().zip(cells) {
            *target = self.vertex(cell)?;
        }
        self.mesh.quad(face)
    }

    fn vertex(&mut self, cell: [u8; 3]) -> Result<u32, MeshError> {
        let slot = linear(cell.map(usize::from), CELL_EDGE);
        if let Some(index) = self.scratch.vertices[slot] {
            return Ok(index);
        }
        let base = cell.map(|coord| usize::from(coord) + usize::from(NATURAL_HALO) - 1);
        let samples = std::array::from_fn(|corner| self.sample(corner_index(base, corner)));
        let fraction = intersections(&samples).ok_or(MeshError::IncompleteCell {
            index: cell.map(|value| i32::from(value) - 1),
        })?;
        let gradient = self.gradient(base, fraction);
        let length_squared: f64 = gradient.into_iter().map(|value| value * value).sum();
        let normal = (length_squared > 0.0).then(|| {
            let length = length_squared.sqrt();
            gradient.map(|value| value / length)
        });
        let index = cell.map(|value| i32::from(value) - 1);
        let vertex = NaturalVertex {
            fraction,
            normal,
            cell: index,
        };
        let id = self.mesh.vertex(vertex, samples)?;
        self.scratch.vertices[slot] = Some(id);
        Ok(id)
    }

    fn gradient(&self, base: [usize; 3], fraction: [f64; 3]) -> [f64; 3] {
        let mut gradient = [0.0; 3];
        for corner in 0..8 {
            let center = corner_index(base, corner);
            let weight = fraction
                .iter()
                .enumerate()
                .map(|(axis, &value)| {
                    if corner & (1 << axis) == 0 {
                        1.0 - value
                    } else {
                        value
                    }
                })
                .product::<f64>();
            for axis in 0..3 {
                let mut lower = center;
                let mut upper = center;
                lower[axis] -= 1;
                upper[axis] += 1;
                gradient[axis] += weight
                    * (f64::from(self.sample(upper).density())
                        - f64::from(self.sample(lower).density()))
                    * 0.5;
            }
        }
        gradient
    }
}

fn corner_index(base: [usize; 3], corner: usize) -> [usize; 3] {
    std::array::from_fn(|axis| base[axis] + usize::from(corner & (1 << axis) != 0))
}

fn intersections(samples: &[NaturalSample; 8]) -> Option<[f64; 3]> {
    let mut sum = [0.0; 3];
    let mut count = 0_u8;
    for corner in 0..8 {
        for axis in 0..3 {
            if corner & (1 << axis) != 0 {
                continue;
            }
            let other = corner | (1 << axis);
            let a = samples[corner];
            let b = samples[other];
            if a.is_inside() == b.is_inside() {
                continue;
            }
            let t = (f64::from(NaturalSample::SURFACE) - f64::from(a.density()))
                / (f64::from(b.density()) - f64::from(a.density()));
            for (dimension, value) in sum.iter_mut().enumerate() {
                *value += if dimension == axis {
                    t
                } else {
                    f64::from(corner & (1 << dimension) != 0)
                };
            }
            count += 1;
        }
    }
    (count != 0).then(|| sum.map(|value| value / f64::from(count)))
}
