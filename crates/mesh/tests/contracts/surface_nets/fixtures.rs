use std::{num::NonZeroU16, sync::Arc};

use content::ContentChunk;
use mesh::{ChunkNeighborhood, NaturalMesh};
use space::{ChunkKey, WorldPos};
use voxel::{ChunkData, ChunkIndex, Lookup, NaturalId, NaturalSample, VoxelSample};
use world_state::{ChunkSnapshot, GenerationId};

use super::super::fixtures::{natural_content as content, run};

pub(super) fn uniform(root: ChunkKey, natural: NaturalSample) -> ChunkNeighborhood {
    let content = content();
    ChunkNeighborhood::gather(root, |key| {
        Lookup::Known(ChunkSnapshot::baseline(
            run(),
            key,
            GenerationId::from_hash(blake3::hash(b"uniform")),
            ContentChunk::new(
                Arc::clone(&content),
                ChunkData::uniform(VoxelSample {
                    natural,
                    ..VoxelSample::AIR
                }),
            )
            .unwrap(),
        ))
    })
    .unwrap()
}

pub(super) fn plane(
    root: ChunkKey,
    anchor: WorldPos,
    weights: [i64; 3],
    offset: i64,
    material: NonZeroU16,
) -> ChunkNeighborhood {
    let content = content();
    let mut hash = blake3::Hasher::new();
    hash.update(b"mesh-test-plane\0");
    for coord in anchor.coords {
        hash.update(&coord.to_le_bytes());
    }
    for weight in weights {
        hash.update(&weight.to_le_bytes());
    }
    hash.update(&offset.to_le_bytes());
    hash.update(&material.get().to_le_bytes());
    let generation = GenerationId::from_hash(hash.finalize());
    let raw = |pos: WorldPos| {
        let delta = pos.checked_delta_from(anchor).unwrap();
        128 + (0..3)
            .map(|axis| weights[axis] * (2 * delta[axis] + 1))
            .sum::<i64>()
            - offset
    };
    ChunkNeighborhood::gather(root, |key| {
        let extrema: Vec<_> = (0..8)
            .map(|corner| {
                let index =
                    std::array::from_fn(|axis| if corner & (1 << axis) == 0 { 0 } else { 31 });
                raw(key.origin().checked_offset(index).unwrap())
            })
            .collect();
        let data = if extrema.iter().all(|&value| value >= 255) {
            ChunkData::uniform(VoxelSample::AIR)
        } else if extrema.iter().all(|&value| value <= 0) {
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
                let density = u8::try_from(raw(pos).clamp(0, 255)).unwrap();
                VoxelSample {
                    natural: NaturalSample::from_density(density, material),
                    ..VoxelSample::AIR
                }
            })
        };
        Lookup::Known(ChunkSnapshot::baseline(
            run(),
            key,
            generation,
            ContentChunk::new(Arc::clone(&content), data).unwrap(),
        ))
    })
    .unwrap()
}

pub(super) fn sparse(root: ChunkKey, start: u8, densities: &[u8; 64]) -> ChunkNeighborhood {
    let content = content();
    let mut editor = ChunkData::uniform(VoxelSample::AIR).edit();
    for z in 0_u8..4 {
        for y in 0_u8..4 {
            for x in 0_u8..4 {
                let index = ChunkIndex::from_coords([start + x, start + y, start + z]).unwrap();
                let density = densities[usize::from(x) + 4 * (usize::from(y) + 4 * usize::from(z))];
                editor.set_natural(index, NaturalSample::from_density(density, NonZeroU16::MIN));
            }
        }
    }
    let data = editor.finish();
    ChunkNeighborhood::gather(root, |key| {
        Lookup::Known(ChunkSnapshot::baseline(
            run(),
            key,
            GenerationId::from_hash(blake3::hash(b"sparse")),
            ContentChunk::new(
                Arc::clone(&content),
                if key == root {
                    data.clone()
                } else {
                    ChunkData::uniform(VoxelSample::AIR)
                },
            )
            .unwrap(),
        ))
    })
    .unwrap()
}

pub(super) fn assert_valid(mesh: &NaturalMesh) {
    let geometry = mesh.geometry();
    assert_eq!(geometry.indices().len() % 3, 0);
    for vertex in geometry.vertices() {
        assert!(vertex.position().into_iter().all(f64::is_finite));
        assert!(
            vertex
                .fraction()
                .into_iter()
                .all(|value| (0.0..=1.0).contains(&value))
        );
        if let Some(normal) = vertex.normal() {
            assert!(normal.into_iter().all(f64::is_finite));
            assert!(
                (normal.into_iter().map(|value| value * value).sum::<f64>() - 1.0).abs() < 1e-12
            );
        }
    }
    for triangle in geometry.indices().chunks_exact(3) {
        let [a, b, c] = std::array::from_fn(|i| {
            geometry.vertices()[usize::try_from(triangle[i]).unwrap()].position()
        });
        let area = cross(sub(b, a), sub(c, a));
        assert!(area.into_iter().map(|value| value * value).sum::<f64>() > 0.0);
    }
    if let Some(bounds) = geometry.bounds() {
        for vertex in geometry.vertices() {
            for axis in 0..3 {
                assert!(
                    (bounds.min()[axis]..=bounds.max()[axis]).contains(&vertex.position()[axis])
                );
            }
        }
    } else {
        assert!(geometry.indices().is_empty());
    }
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
