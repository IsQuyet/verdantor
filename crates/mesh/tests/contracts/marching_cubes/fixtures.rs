use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroU16,
    sync::Arc,
};

use content::ContentChunk;
use mesh::{ChunkNeighborhood, NaturalMesh, NaturalMethod};
use space::{ChunkKey, WorldPos};
use voxel::{ChunkData, ChunkIndex, Lookup, NaturalId, NaturalSample, VoxelSample};
use world_state::{ChunkSnapshot, GenerationId};

use super::super::fixtures::{natural_content as content, run};

pub(super) type PositionBits = [u64; 3];

pub(super) type NormalBits = Option<[u64; 3]>;

fn neighborhood(
    root: ChunkKey,
    generation: GenerationId,
    mut data: impl FnMut(ChunkKey) -> ChunkData,
) -> ChunkNeighborhood {
    let content = content();
    ChunkNeighborhood::gather(root, |key| {
        Lookup::Known(ChunkSnapshot::baseline(
            run(),
            key,
            generation,
            ContentChunk::new(Arc::clone(&content), data(key)).unwrap(),
        ))
    })
    .unwrap()
}

pub(super) fn uniform(root: ChunkKey, sample: NaturalSample) -> ChunkNeighborhood {
    let mut hash = blake3::Hasher::new();
    hash.update(b"mc-test-uniform\0");
    hash.update(&sample.material().0.to_le_bytes());
    hash.update(&[sample.density()]);
    neighborhood(root, GenerationId::from_hash(hash.finalize()), |_| {
        ChunkData::uniform(VoxelSample {
            natural: sample,
            ..VoxelSample::AIR
        })
    })
}

pub(super) fn plane(
    root: ChunkKey,
    anchor: WorldPos,
    weights: [i64; 3],
    offset: i64,
    material: NonZeroU16,
) -> ChunkNeighborhood {
    let mut hash = blake3::Hasher::new();
    hash.update(b"mc-test-plane\0");
    for value in anchor.coords.into_iter().chain(weights).chain([offset]) {
        hash.update(&value.to_le_bytes());
    }
    hash.update(&material.get().to_le_bytes());
    let raw = |pos: WorldPos| {
        let delta = pos.checked_delta_from(anchor).unwrap();
        128 + (0..3)
            .map(|axis| weights[axis] * (2 * delta[axis] + 1))
            .sum::<i64>()
            - offset
    };
    neighborhood(root, GenerationId::from_hash(hash.finalize()), |key| {
        let extrema: [i64; 8] = std::array::from_fn(|corner| {
            let index = std::array::from_fn(|axis| if corner & (1 << axis) == 0 { 0 } else { 31 });
            raw(key.origin().checked_offset(index).unwrap())
        });
        if extrema.into_iter().all(|value| value >= 255) {
            ChunkData::uniform(VoxelSample::AIR)
        } else if extrema.into_iter().all(|value| value <= 0) {
            ChunkData::uniform(VoxelSample {
                natural: NaturalSample::saturated(NaturalId(material.get())),
                ..VoxelSample::AIR
            })
        } else {
            ChunkData::from_fn(|index| {
                let pos = key
                    .origin()
                    .checked_offset(index.coords().map(i64::from))
                    .unwrap();
                VoxelSample {
                    natural: NaturalSample::from_density(
                        u8::try_from(raw(pos).clamp(0, 255)).unwrap(),
                        material,
                    ),
                    ..VoxelSample::AIR
                }
            })
        }
    })
}

pub(super) fn sparse(root: ChunkKey, start: [u8; 3], densities: &[u8; 64]) -> ChunkNeighborhood {
    let mut editor = ChunkData::uniform(VoxelSample::AIR).edit();
    for z in 0_u8..4 {
        for y in 0_u8..4 {
            for x in 0_u8..4 {
                let index =
                    ChunkIndex::from_coords([start[0] + x, start[1] + y, start[2] + z]).unwrap();
                let density = densities[usize::from(x) + 4 * (usize::from(y) + 4 * usize::from(z))];
                editor.set_natural(index, NaturalSample::from_density(density, NonZeroU16::MIN));
            }
        }
    }
    let data = editor.finish();
    let mut hash = blake3::Hasher::new();
    hash.update(b"mc-test-sparse\0");
    for coord in root.origin().coords {
        hash.update(&coord.to_le_bytes());
    }
    hash.update(&start);
    hash.update(densities);
    neighborhood(root, GenerationId::from_hash(hash.finalize()), |key| {
        if key == root {
            data.clone()
        } else {
            ChunkData::uniform(VoxelSample::AIR)
        }
    })
}

pub(super) fn coverage(key: ChunkKey) -> ([f64; 3], [f64; 3]) {
    let min = key
        .origin()
        .coords
        .map(|coord| if coord == i64::MIN { 0.0 } else { 0.5 });
    let max = key
        .origin()
        .coords
        .map(|coord| if coord == i64::MAX - 31 { 32.0 } else { 32.5 });
    (min, max)
}

pub(super) fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|axis| a[axis] - b[axis])
}

pub(super) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(super) fn triangle_positions(mesh: &NaturalMesh, triangle: &[u32]) -> [[f64; 3]; 3] {
    std::array::from_fn(|i| {
        mesh.geometry().vertices()[usize::try_from(triangle[i]).unwrap()].position()
    })
}

pub(super) fn assert_valid(mesh: &NaturalMesh, input: &ChunkNeighborhood) {
    let geometry = mesh.geometry();
    assert_eq!(mesh.method(), NaturalMethod::MarchingCubes);
    assert_eq!(geometry.key(), input.key());
    assert_eq!(geometry.indices().len() % 3, 0);
    let source_count = (-1..=1)
        .flat_map(|z| (-1..=1).flat_map(move |y| (-1..=1).map(move |x| [x, y, z])))
        .filter(|&offset| input.key().checked_offset(offset).is_ok())
        .count();
    assert_eq!(mesh.sources().len(), source_count);
    assert_eq!(mesh.sources().run_id(), run());
    assert!(Arc::ptr_eq(mesh.sources().content(), input.content(),));
    let (min, max) = coverage(input.key());
    for vertex in geometry.vertices() {
        let position = vertex.position();
        assert!(position.into_iter().all(f64::is_finite));
        assert!(
            vertex
                .fraction()
                .into_iter()
                .all(|v| (0.0..=1.0).contains(&v))
        );
        for axis in 0..3 {
            assert!(
                (min[axis]..=max[axis]).contains(&position[axis]),
                "key={:?}, vertex={vertex:?}, position={position:?}",
                input.key(),
            );
            let first_cell = if min[axis] == 0.0 { -1 } else { 0 };
            assert!((first_cell..=31).contains(&vertex.cell()[axis]));
        }
        if let Some(normal) = vertex.normal() {
            assert!(normal.into_iter().all(f64::is_finite));
            let length_squared = normal.into_iter().map(|v| v * v).sum::<f64>();
            assert!((length_squared - 1.0).abs() < 1e-12);
        }
    }
    for &index in geometry.indices() {
        assert!(usize::try_from(index).unwrap() < geometry.vertices().len());
    }
    for triangle in geometry.indices().chunks_exact(3) {
        let [a, b, c] = triangle_positions(mesh, triangle);
        let area = cross(sub(b, a), sub(c, a));
        assert!(area.into_iter().map(|v| v * v).sum::<f64>() > 0.0);
    }
    if let Some(bounds) = geometry.bounds() {
        assert!(!geometry.indices().is_empty());
        for vertex in geometry.vertices() {
            for axis in 0..3 {
                assert!(
                    (bounds.min()[axis]..=bounds.max()[axis]).contains(&vertex.position()[axis])
                );
            }
        }
    } else {
        assert!(geometry.vertices().is_empty());
        assert!(geometry.indices().is_empty());
    }
}

pub(super) fn seam_vertices(
    mesh: &NaturalMesh,
    axis: usize,
    face: f64,
    shift: [f64; 3],
) -> BTreeMap<PositionBits, NormalBits> {
    let mut vertices = BTreeMap::new();
    for vertex in mesh.geometry().vertices() {
        if vertex.position()[axis].to_bits() != face.to_bits() {
            continue;
        }
        let position: [f64; 3] = std::array::from_fn(|i| vertex.position()[i] + shift[i]);
        let normal = vertex.normal().map(|v| v.map(f64::to_bits));
        if let Some(previous) = vertices.insert(position.map(f64::to_bits), normal) {
            assert_eq!(previous, normal, "同一共享面交点的法线不一致：{position:?}");
        }
    }
    vertices
}

pub(super) fn triangles(mesh: &NaturalMesh, shift: [f64; 3]) -> BTreeSet<[PositionBits; 3]> {
    mesh.geometry()
        .indices()
        .chunks_exact(3)
        .map(|triangle| {
            let mut points = triangle_positions(mesh, triangle).map(|position| {
                std::array::from_fn(|axis| (position[axis] + shift[axis]).to_bits())
            });
            points.sort_unstable();
            points
        })
        .collect()
}
