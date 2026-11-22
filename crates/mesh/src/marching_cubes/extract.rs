use space::CHUNK_EDGE_I32 as CHUNK;
use voxel::NaturalSample;

use crate::{
    ChunkNeighborhood, MeshError, NATURAL_HALO, NaturalMesh, NaturalMethod, NaturalVertex,
    geometry::MeshBuilder, natural_field::NaturalField,
};

use super::{
    MarchingScratch,
    clip::Domain,
    conventions::{CORE_CORNERS, EDGES},
    decision::triangulate,
};

/// 从同一份固定格心邻域提取 MC33 自然曲面，坐标相对归属 Chunk，单位为格。
///
/// 插值单元按最小采样索引归属 Chunk，普通顶点落在跨阈值采样边上。
/// 世界低端补齐外侧半格的虚拟单元，三角形按恒定延拓后的实际交线裁剪，
/// 不逐顶点夹紧，也不把世界外补成空气。当前顶点索引仍在各插值单元内复用。
///
/// # Errors
///
/// 输入不完整、拓扑判定与单元不一致或顶点索引溢出时拒绝，不返回半份几何。
pub fn marching_cubes(
    neighborhood: &ChunkNeighborhood,
    scratch: &mut MarchingScratch,
) -> Result<NaturalMesh, MeshError> {
    #[cfg(feature = "profiling")]
    let _span = tracing::info_span!(target: "verdantor::profiling", "mesh.marching_cubes", key = ?neighborhood.key()).entered();
    let mut mesh = MeshBuilder::default();
    let mut sources = neighborhood.new_sources();
    let may_cross = {
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(target: "verdantor::profiling", "mesh.marching_cubes.prepare", key = ?neighborhood.key()).entered();
        scratch.field.prepare(neighborhood, &mut sources)?
    };
    if may_cross {
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(target: "verdantor::profiling", "mesh.marching_cubes.fill", key = ?neighborhood.key()).entered();
        let domain = Domain::new(neighborhood.key());
        let starts = domain.starts();
        for z in starts[2]..CHUNK {
            for y in starts[1]..CHUNK {
                for x in starts[0]..CHUNK {
                    let Some(mut cell) =
                        Cell::new([x, y, z], &scratch.field, &mut scratch.triangles)?
                    else {
                        continue;
                    };
                    for &triangle in &scratch.triangles {
                        // 表绕序朝 f=128-density 增大的内部，统一反向朝自然外部。
                        let triangle = [triangle[0], triangle[2], triangle[1]];
                        cell.triangle(triangle, &domain, &scratch.field, &mut mesh)?;
                    }
                }
            }
        }
    }
    let mesh = mesh.finish(neighborhood.key(), NaturalMethod::MarchingCubes, sources);
    #[cfg(feature = "profiling")]
    tracing::info!(target: "verdantor::profiling", key = ?neighborhood.key(), empty = mesh.geometry().indices().is_empty(), "mesh.marching_cubes.complete");
    Ok(mesh)
}

struct Cell {
    index: [i32; 3],
    base: [usize; 3],
    samples: [NaturalSample; 8],
    fractions: [Option<[f64; 3]>; 13],
    vertices: [Option<u32>; 13],
}

impl Cell {
    fn new(
        index: [i32; 3],
        field: &NaturalField,
        triangles: &mut Vec<[u8; 3]>,
    ) -> Result<Option<Self>, MeshError> {
        let [x, y, z] = index.map(|value| {
            usize::try_from(value + i32::from(NATURAL_HALO))
                .map_err(|_| MeshError::OutsideStencil { index })
        });
        let base = [x?, y?, z?];
        let samples = field.cell(base);
        let densities = CORE_CORNERS.map(|corner| samples[corner].density());
        triangulate(densities, triangles).map_err(|_| MeshError::InvalidTopology {
            index,
            densities: samples.map(NaturalSample::density),
        })?;
        if triangles.is_empty() {
            return Ok(None);
        }
        Ok(Some(Self {
            index,
            base,
            samples,
            fractions: [None; 13],
            vertices: [None; 13],
        }))
    }

    fn topology_error(&self) -> MeshError {
        MeshError::InvalidTopology {
            index: self.index,
            densities: self.samples.map(NaturalSample::density),
        }
    }

    fn fraction(&mut self, reference: u8) -> Result<[f64; 3], MeshError> {
        let slot = usize::from(reference);
        if slot >= self.fractions.len() {
            return Err(self.topology_error());
        }
        if let Some(fraction) = self.fractions[slot] {
            return Ok(fraction);
        }
        let fraction = if let Some(&[a, b]) = EDGES.get(slot) {
            let mut a = CORE_CORNERS[a];
            let mut b = CORE_CORNERS[b];
            if a > b {
                std::mem::swap(&mut a, &mut b);
            }
            let lower = self.samples[a];
            let upper = self.samples[b];
            if lower.is_inside() == upper.is_inside() {
                return Err(self.topology_error());
            }
            // 先以正轴规范端点。阈值被两端夹住，正距离比与线性公式等价，且零为 +0。
            let t = f64::from(lower.density().abs_diff(NaturalSample::SURFACE))
                / f64::from(lower.density().abs_diff(upper.density()));
            std::array::from_fn(|axis| {
                if (a ^ b) & (1 << axis) == 0 {
                    f64::from(a & (1 << axis) != 0)
                } else {
                    t
                }
            })
        } else {
            center(&self.samples)
        };
        self.fractions[slot] = Some(fraction);
        Ok(fraction)
    }

    fn point(
        &self,
        fraction: [f64; 3],
        field: &NaturalField,
        mesh: &mut MeshBuilder,
    ) -> Result<u32, MeshError> {
        mesh.vertex(NaturalVertex::from_cell(
            self.index,
            fraction,
            field.normal(self.base, fraction),
        ))
    }

    fn vertex(
        &mut self,
        reference: u8,
        field: &NaturalField,
        mesh: &mut MeshBuilder,
    ) -> Result<u32, MeshError> {
        let fraction = self.fraction(reference)?;
        let slot = usize::from(reference);
        if let Some(vertex) = self.vertices[slot] {
            return Ok(vertex);
        }
        let vertex = self.point(fraction, field, mesh)?;
        self.vertices[slot] = Some(vertex);
        Ok(vertex)
    }

    fn triangle(
        &mut self,
        triangle: [u8; 3],
        domain: &Domain,
        field: &NaturalField,
        mesh: &mut MeshBuilder,
    ) -> Result<(), MeshError> {
        if domain.clips(self.index) {
            let [a, b, c] = triangle.map(|reference| self.fraction(reference));
            let polygon = domain.triangle(self.index, [a?, b?, c?]);
            if polygon.len() >= 3 {
                let first = self.point(polygon[0], field, mesh)?;
                let mut previous = self.point(polygon[1], field, mesh)?;
                for &fraction in &polygon[2..] {
                    let next = self.point(fraction, field, mesh)?;
                    mesh.triangle([first, previous, next])?;
                    previous = next;
                }
            }
        } else {
            let [a, b, c] = triangle.map(|reference| self.vertex(reference, field, mesh));
            mesh.triangle([a?, b?, c?])?;
        }
        Ok(())
    }
}

fn center(samples: &[NaturalSample; 8]) -> [f64; 3] {
    let zero = samples.map(|sample| sample.density() == NaturalSample::SURFACE);
    let has_zero = zero.contains(&true);
    let weights: [f64; 8] = std::array::from_fn(|corner| {
        if has_zero {
            f64::from(zero[corner])
        } else {
            1.0 / f64::from(samples[corner].density().abs_diff(NaturalSample::SURFACE))
        }
    });
    let total: f64 = weights.into_iter().sum();
    // 这是上游逆绝对值权重的精确零值极限，不通过 epsilon 把等值角点挪开。
    // 有零值时 total 为其数量，否则八个权重均严格为正。
    std::array::from_fn(|axis| {
        weights
            .into_iter()
            .enumerate()
            .map(|(corner, weight)| weight * f64::from(corner & (1 << axis) != 0))
            .sum::<f64>()
            / total
    })
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU16;

    use super::*;

    // 辅助点采用逆距离权重且等值角点使用精确极限。
    #[test]
    fn auxiliary_points_use_inverse_distance_weights_and_exact_isovalue_limits() {
        let samples = [NaturalSample::from_density(0, NonZeroU16::MIN); 8];
        assert_eq!(
            center(&samples).map(f64::to_bits),
            [0.5_f64; 3].map(f64::to_bits)
        );
        let mut samples = samples;
        samples[0] = NaturalSample::from_density(NaturalSample::SURFACE, NonZeroU16::MIN);
        assert_eq!(
            center(&samples).map(f64::to_bits),
            [0.0_f64; 3].map(f64::to_bits)
        );
        samples[7] = samples[0];
        assert_eq!(
            center(&samples).map(f64::to_bits),
            [0.5_f64; 3].map(f64::to_bits)
        );
    }
}
