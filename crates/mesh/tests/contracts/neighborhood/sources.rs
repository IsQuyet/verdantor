use std::{collections::HashMap, sync::Arc};

use content::{ContentChunk, compile};
use mesh::ChunkNeighborhood;
use proptest::prelude::*;
use space::{ChunkKey, SpaceId, WorldPos};
use voxel::{ChunkData, ColumnKind, Lookup, NaturalId, NaturalSample, VoxelSample};
use world_state::{ChunkSnapshot, GenerationId};

use super::super::fixtures::{natural_content, root as key, run};
use super::fixtures::{changed_brick, content, expected_source, extract_both, marker, snapshot};

fn check_distant_coordinates_and_arbitrary_stencil_indices_preserve_exact_legal_sources(
    coords: [i64; 3],
    index: [i32; 3],
) -> proptest::test_runner::TestCaseResult {
    let root = ChunkKey::containing(WorldPos::new(SpaceId(7), coords));
    let content = content();
    let neighborhood =
        ChunkNeighborhood::gather(root, |key| Lookup::Known(snapshot(key, &content))).unwrap();
    let actual = neighborhood
        .natural(index, &mut neighborhood.new_sources())
        .unwrap();
    let expected = expected_source(root, index);
    prop_assert_eq!(actual.source, expected);
    prop_assert_eq!(actual.sample, marker(ChunkKey::containing(expected)));
    prop_assert!(neighborhood.new_sources().len() <= 27);
    Ok(())
}

proptest! {
    // 远坐标与任意边带位置都保留精确合法采样来源。
    #[test]
    fn distant_coordinates_and_arbitrary_stencil_indices_preserve_exact_legal_sources(
        coords in any::<[i64; 3]>(),
        index in prop::array::uniform3(-2_i32..=33),
    ) {
        check_distant_coordinates_and_arbitrary_stencil_indices_preserve_exact_legal_sources(coords, index)?;
    }
}

// 完整自然解码读取根块和两格边带，不读取邻块内部，也不依赖液体。
#[test]
fn natural_meshes_track_actual_halo_and_root_bricks_but_not_neighbor_interiors_or_liquids() {
    let content = natural_content();
    let mut frozen = HashMap::new();
    let input = ChunkNeighborhood::gather(key(), |requested| {
        let data = ChunkData::from_fn(|index| {
            let y = requested.coords()[1] * space::CHUNK_EDGE + i64::from(index.coords()[1]);
            VoxelSample {
                natural: if y < 16 {
                    NaturalSample::saturated(NaturalId(1))
                } else {
                    NaturalSample::AIR
                },
                ..VoxelSample::AIR
            }
        });
        let snapshot = ChunkSnapshot::baseline(
            run(),
            requested,
            GenerationId::from_hash(blake3::hash(b"read-set")),
            ContentChunk::new(Arc::clone(&content), data).unwrap(),
        );
        frozen.insert(requested, snapshot.clone());
        Lookup::Known(snapshot)
    })
    .unwrap();
    let neighbor = key().checked_offset([1, 0, 0]).unwrap();
    for mesh in extract_both(&input) {
        assert!(!mesh.geometry().indices().is_empty());
        for (chunk, column, position, matches) in [
            (neighbor, ColumnKind::Natural, [1, 1, 1], true),
            (neighbor, ColumnKind::Natural, [0, 1, 1], false),
            (key(), ColumnKind::Natural, [1, 1, 1], false),
            (key(), ColumnKind::Liquid, [1, 1, 1], true),
        ] {
            let changed = changed_brick(
                &frozen[&chunk],
                column,
                voxel::BrickPosition::from_coords(position).unwrap(),
            );
            assert_eq!(
                mesh.sources()
                    .matches(|requested| Lookup::Known(if requested == chunk {
                        &changed
                    } else {
                        &frozen[&requested]
                    })),
                matches,
                "{:?} {chunk:?} {column:?} {position:?}",
                mesh.method()
            );
        }
        let original = &frozen[&key()];
        let reinterpreted = ChunkSnapshot::baseline(
            run(),
            key(),
            original.generation(),
            ContentChunk::new(
                Arc::new(compile(&[]).unwrap()),
                ChunkData::uniform(VoxelSample::AIR),
            )
            .unwrap(),
        );
        assert!(
            !mesh
                .sources()
                .matches(|requested| Lookup::Known(if requested == key() {
                    &reinterpreted
                } else {
                    &frozen[&requested]
                }))
        );
        assert!(!mesh.sources().matches(|_| Lookup::NotResident));
    }
}

// 空几何仍依赖解码过的空气和世界端点实际延拓到的合法 Brick。
#[test]
fn empty_natural_results_keep_air_and_world_endpoint_dependencies() {
    let content = content();
    for root in [
        key(),
        ChunkKey::containing(WorldPos::new(SpaceId(1), [i64::MIN; 3])),
        ChunkKey::containing(WorldPos::new(SpaceId(1), [i64::MAX; 3])),
    ] {
        let mut frozen = HashMap::new();
        let input = ChunkNeighborhood::gather(root, |requested| {
            let snapshot = ChunkSnapshot::baseline(
                run(),
                requested,
                GenerationId::from_hash(blake3::hash(b"air-read-set")),
                ContentChunk::new(Arc::clone(&content), ChunkData::uniform(VoxelSample::AIR))
                    .unwrap(),
            );
            frozen.insert(requested, snapshot.clone());
            Lookup::Known(snapshot)
        })
        .unwrap();
        for mesh in extract_both(&input) {
            assert!(mesh.geometry().indices().is_empty());
            assert_eq!(mesh.sources().len(), frozen.len());
            let changed = changed_brick(
                &frozen[&root],
                ColumnKind::Natural,
                voxel::BrickPosition::from_coords([1; 3]).unwrap(),
            );
            assert!(
                !mesh
                    .sources()
                    .matches(|requested| Lookup::Known(if requested == root {
                        &changed
                    } else {
                        &frozen[&requested]
                    }))
            );
        }
    }
}
