use voxel::ChunkIndex;

use crate::MeshError;

use super::{RawNaturalMesh, RawNeighborhood, RawScratch, conventions::Face, geometry::RawBuilder};

/// 按实际自然材料非零占据输出原始格盒，几何归占据格所在 Chunk。
///
/// 任意非零自然材料都会剔除相邻接触面，包括不同材料之间的内面。
/// 每个可见面独立输出四个整数角点和两个三角形，不进行贪心合并。
/// 世界外没有体素，因此真实格盒的世界边面可见，不采用自然场延拓。
/// 完全遮挡或空气输入仍返回已知空几何，并保留输入来源。
///
/// # Errors
///
/// 合法面边带读取失败，或输出顶点编号超出 u32 范围时拒绝，不返回半份结果。
pub fn raw_natural_cubes(
    input: &RawNeighborhood,
    scratch: &mut RawScratch,
) -> Result<RawNaturalMesh, MeshError> {
    #[cfg(feature = "profiling")]
    let _span =
        tracing::info_span!(target: "verdantor::profiling", "mesh.raw_cubes", key = ?input.key())
            .entered();
    let mut sources = input.new_sources();
    let mut reads = sources.read_session();
    {
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(target: "verdantor::profiling", "mesh.raw_cubes.prepare", key = ?input.key()).entered();
        scratch.prepare(input, &mut reads)?;
    }
    #[cfg(feature = "profiling")]
    let _fill_span = tracing::info_span!(target: "verdantor::profiling", "mesh.raw_cubes.fill", key = ?input.key()).entered();
    let mut mesh = RawBuilder::default();
    for index in ChunkIndex::all() {
        let material = scratch.material(index);
        if material.0 == 0 {
            continue;
        }
        let cell = index.coords();
        for face in Face::ALL {
            let neighbor = match face.inside_neighbor(cell) {
                Some(index) => Some(scratch.material(index)),
                None => input.material_with(face.neighbor_index(cell), &mut reads)?,
            };
            if neighbor.is_some_and(|material| material.0 != 0) {
                continue;
            }
            mesh.quad(cell, face, material)?;
        }
    }
    let mesh = mesh.finish(input.key(), sources);
    #[cfg(feature = "profiling")]
    tracing::info!(target: "verdantor::profiling", key = ?input.key(), empty = mesh.geometry().indices().is_empty(), "mesh.raw_cubes.complete");
    Ok(mesh)
}
