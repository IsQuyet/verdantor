use voxel::NaturalSample;

use crate::{
    ChunkNeighborhood, MeshError, NATURAL_HALO, NaturalMesh, NaturalMethod, NaturalVertex,
    geometry::{MeshBuilder, NaturalFaceSource},
};

use super::{
    SurfaceScratch,
    scratch::{CELL_EDGE, CHUNK, linear},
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
    extract(neighborhood, scratch, MeshBuilder::default()).map(|(mesh, _)| mesh)
}

pub(crate) fn surface_nets_with_faces(
    neighborhood: &ChunkNeighborhood,
    scratch: &mut SurfaceScratch,
) -> Result<(NaturalMesh, Vec<NaturalFaceSource>), MeshError> {
    let (mesh, faces) = extract(neighborhood, scratch, MeshBuilder::with_face_sources(true))?;
    Ok((mesh, faces.ok_or(MeshError::MissingFaceSource)?))
}

fn extract(
    neighborhood: &ChunkNeighborhood,
    scratch: &mut SurfaceScratch,
    mesh: MeshBuilder,
) -> Result<(NaturalMesh, Option<Vec<NaturalFaceSource>>), MeshError> {
    #[cfg(feature = "profiling")]
    let _span = tracing::info_span!(target: "verdantor::profiling", "mesh.surface_nets", key = ?neighborhood.key()).entered();
    let mut sources = neighborhood.new_sources();
    let may_cross = {
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(target: "verdantor::profiling", "mesh.surface_nets.prepare", key = ?neighborhood.key()).entered();
        scratch.prepare(neighborhood, &mut sources)?
    };
    let mut extractor = Extractor { scratch, mesh };
    if may_cross {
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(target: "verdantor::profiling", "mesh.surface_nets.fill", key = ?neighborhood.key()).entered();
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
    let (mesh, faces) =
        extractor
            .mesh
            .finish_with_faces(neighborhood.key(), NaturalMethod::SurfaceNets, sources);
    #[cfg(feature = "profiling")]
    tracing::info!(target: "verdantor::profiling", key = ?neighborhood.key(), empty = mesh.geometry().indices().is_empty(), "mesh.surface_nets.complete");
    Ok((mesh, faces))
}

struct Extractor<'a> {
    scratch: &'a mut SurfaceScratch,
    mesh: MeshBuilder,
}

impl Extractor<'_> {
    fn edge(&mut self, min: [u8; 3], direction: u8) -> Result<(), MeshError> {
        let axis = usize::from(direction);
        let lower = min.map(|value| usize::from(value) + usize::from(NATURAL_HALO));
        let mut upper = lower;
        upper[axis] += 1;
        let inside = self.scratch.field.sample(lower).is_inside();
        if inside == self.scratch.field.sample(upper).is_inside() {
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
        self.mesh
            .quad(face, NaturalFaceSource::new(min, direction, inside))
    }

    fn vertex(&mut self, cell: [u8; 3]) -> Result<u32, MeshError> {
        let slot = linear(cell.map(usize::from), CELL_EDGE);
        if let Some(index) = self.scratch.vertices[slot] {
            return Ok(index);
        }
        let base = cell.map(|coord| usize::from(coord) + usize::from(NATURAL_HALO) - 1);
        let samples = self.scratch.field.cell(base);
        let fraction = intersections(&samples).ok_or(MeshError::IncompleteCell {
            index: cell.map(|value| i32::from(value) - 1),
        })?;
        let normal = self.scratch.field.normal(base, fraction);
        let index = cell.map(|value| i32::from(value) - 1);
        let vertex = NaturalVertex::from_cell(index, fraction, normal);
        let id = self.mesh.vertex(vertex)?;
        self.scratch.vertices[slot] = Some(id);
        Ok(id)
    }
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
