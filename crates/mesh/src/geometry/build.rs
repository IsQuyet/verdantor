//! 有界顶点与索引构建，按共同判据剔除退化三角形。

use space::ChunkKey;
use world_state::SourceManifest;

use crate::MeshError;

use super::{
    NaturalFaceSource, NaturalMesh, NaturalMethod, NaturalVertex, SurfaceSample, SurfaceVertex,
    has_triangle_area,
};

#[derive(Default)]
pub(crate) struct MeshBuilder {
    vertices: Vec<SurfaceVertex>,
    samples: Vec<SurfaceSample>,
    indices: Vec<u32>,
    faces: Option<Vec<NaturalFaceSource>>,
}

impl MeshBuilder {
    pub(crate) fn with_face_sources(track: bool) -> Self {
        Self {
            faces: track.then(Vec::new),
            ..Self::default()
        }
    }

    /// 接触裁剪先合并核算工作集，再精确预留，后续 push 不触发几何倍增分配。
    pub(crate) fn reserve_exact(&mut self, vertices: usize, indices: usize) {
        self.vertices.reserve_exact(vertices);
        self.samples.reserve_exact(vertices);
        self.indices.reserve_exact(indices);
        if let Some(faces) = &mut self.faces {
            faces.reserve_exact(indices / 3);
        }
    }

    pub(crate) fn heap_bytes(&self) -> usize {
        self.vertices.capacity() * size_of::<SurfaceVertex>()
            + self.samples.capacity() * size_of::<SurfaceSample>()
            + self.indices.capacity() * size_of::<u32>()
            + self
                .faces
                .as_ref()
                .map_or(0, |faces| faces.capacity() * size_of::<NaturalFaceSource>())
    }

    pub(crate) fn additional_bytes(&self, vertices: usize, indices: usize) -> usize {
        (self.vertices.len() + vertices).saturating_sub(self.vertices.capacity())
            * size_of::<SurfaceVertex>()
            + (self.samples.len() + vertices).saturating_sub(self.samples.capacity())
                * size_of::<SurfaceSample>()
            + (self.indices.len() + indices).saturating_sub(self.indices.capacity())
                * size_of::<u32>()
            + self.faces.as_ref().map_or(0, |faces| {
                (faces.len() + indices / 3).saturating_sub(faces.capacity())
                    * size_of::<NaturalFaceSource>()
            })
    }

    pub(crate) fn vertex(&mut self, vertex: NaturalVertex) -> Result<u32, MeshError> {
        let id = u32::try_from(self.vertices.len()).map_err(|_| MeshError::VertexLimit)?;
        let (vertex, sample) = vertex.split();
        self.vertices.push(vertex);
        self.samples.push(sample);
        Ok(id)
    }

    pub(crate) fn quad(
        &mut self,
        [a, b, c, d]: [u32; 4],
        source: NaturalFaceSource,
    ) -> Result<(), MeshError> {
        self.triangle_from([a, b, c], Some(source))?;
        self.triangle_from([a, c, d], Some(source))
    }

    pub(crate) fn triangle(&mut self, indices: [u32; 3]) -> Result<(), MeshError> {
        self.triangle_from(indices, None)
    }

    pub(crate) fn triangle_from(
        &mut self,
        indices: [u32; 3],
        source: Option<NaturalFaceSource>,
    ) -> Result<(), MeshError> {
        let positions = indices.map(|index| {
            usize::try_from(index)
                .map(|index| self.vertices[index].position())
                .map_err(|_| MeshError::VertexLimit)
        });
        let [a, b, c] = positions;
        if has_triangle_area([a?, b?, c?]) {
            if let Some(faces) = &mut self.faces {
                let Some(source) = source else {
                    return Err(MeshError::MissingFaceSource);
                };
                faces.push(source);
            }
            self.indices.extend_from_slice(&indices);
        }
        Ok(())
    }

    pub(crate) fn finish(
        self,
        key: ChunkKey,
        method: NaturalMethod,
        sources: SourceManifest,
    ) -> NaturalMesh {
        self.finish_with_faces(key, method, sources).0
    }

    pub(crate) fn finish_with_faces(
        mut self,
        key: ChunkKey,
        method: NaturalMethod,
        sources: SourceManifest,
    ) -> (NaturalMesh, Option<Vec<NaturalFaceSource>>) {
        if self.indices.is_empty() {
            self.vertices.clear();
            self.samples.clear();
        }
        (
            NaturalMesh::from_parts(
                key,
                method,
                self.vertices,
                self.samples,
                self.indices,
                sources,
            ),
            self.faces,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use space::{ChunkKey, SpaceId};
    use voxel::MemoryUsage;
    use world_state::{RunEpoch, SourceManifest, WorldId, WorldRun};

    use super::MeshBuilder;
    use crate::{
        NaturalMesh, NaturalMeshMemoryBreakdown, NaturalMethod, NaturalVertex, SurfaceGeometry,
        SurfaceSample, SurfaceVertex,
    };

    fn sources() -> SourceManifest {
        SourceManifest::new(
            WorldRun {
                world: WorldId::new(uuid::Uuid::from_u128(1)),
                epoch: RunEpoch::FIRST,
            },
            Arc::new(content::compile(&[]).unwrap()),
        )
    }

    // 空结果仍保留来源与固定结构的准确计费。
    #[test]
    fn empty_mesh_breakdown_retains_fixed_payload() {
        let sources = sources();
        let expected_sources = sources.memory_usage().total_bytes();
        let expected_fixed = NaturalMesh::fixed_bytes(&sources);
        let mesh = MeshBuilder::default().finish(
            ChunkKey::new(SpaceId(1), [0; 3]).unwrap(),
            NaturalMethod::SurfaceNets,
            sources,
        );
        let breakdown = mesh.memory_breakdown();
        assert_eq!(
            breakdown,
            NaturalMeshMemoryBreakdown {
                inline_bytes: size_of::<NaturalMesh>(),
                vertices_bytes: 0,
                indices_bytes: 0,
                sources_bytes: expected_sources,
                structure_bytes: size_of::<SurfaceGeometry>()
                    + size_of::<Box<[SurfaceSample]>>()
                    + 6 * size_of::<usize>(),
            }
        );
        assert_eq!(breakdown.memory_usage().total_bytes(), expected_fixed);
        assert_eq!(breakdown.memory_usage(), mesh.memory_usage());
    }

    // 完整构建结果的顶点、索引与固定结构分项互不重叠。
    #[test]
    fn mesh_breakdown_separates_vertices_and_indices() {
        let mut builder = MeshBuilder::default();
        for fraction in [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            builder
                .vertex(NaturalVertex::from_cell(
                    [0; 3],
                    fraction,
                    Some([0.0, 0.0, 1.0]),
                ))
                .unwrap();
        }
        builder.triangle([0, 1, 2]).unwrap();
        let mesh = builder.finish(
            ChunkKey::new(SpaceId(1), [0; 3]).unwrap(),
            NaturalMethod::MarchingCubes,
            sources(),
        );
        let breakdown = mesh.memory_breakdown();
        assert_eq!(
            breakdown.vertices_bytes,
            3 * (size_of::<SurfaceVertex>() + size_of::<SurfaceSample>())
        );
        assert_eq!(breakdown.indices_bytes, 3 * size_of::<u32>());
        assert_eq!(
            breakdown.memory_usage(),
            MemoryUsage {
                inline_bytes: size_of::<NaturalMesh>(),
                heap_bytes: size_of::<SurfaceGeometry>()
                    + size_of::<Box<[SurfaceSample]>>()
                    + 6 * size_of::<usize>()
                    + size_of_val(mesh.samples())
                    + size_of_val(mesh.geometry().vertices())
                    + size_of_val(mesh.geometry().indices())
                    + mesh.sources().memory_usage().total_bytes(),
            }
        );
        let clone = mesh.clone();
        assert!(Arc::ptr_eq(mesh.geometry(), clone.geometry()));
        assert_eq!(clone.memory_breakdown(), breakdown);
        let surface = mesh.into_surface();
        assert!(Arc::ptr_eq(surface.geometry(), clone.geometry()));
        assert!(std::ptr::eq(surface.sources(), clone.sources()));
        let published = surface.memory_breakdown();
        assert_eq!(published.vertices_bytes, 3 * size_of::<SurfaceVertex>());
        assert_eq!(published.indices_bytes, breakdown.indices_bytes);
    }
}
