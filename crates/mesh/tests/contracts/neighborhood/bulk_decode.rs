use std::{collections::HashMap, sync::Arc};

use content::{ContentChunk, compile};
use mesh::{ChunkNeighborhood, MeshError};
use proptest::prelude::*;
use space::{ChunkKey, SpaceId, WorldPos};
use voxel::{ChunkData, ColumnKind, Lookup, NaturalId, NaturalSample, VoxelSample};
use world_state::{ChunkSnapshot, GenerationId, SourceManifest, StateError};

use super::super::fixtures::{natural_content, root as key, run};
use super::fixtures::{changed_brick, content, expected_source, source_manifests_match_exactly};

// 均匀自然 Brick 批量填充时仍保留空气材料的详细密度。
#[test]
fn bulk_decode_preserves_detailed_density_in_uniform_air_bricks() {
    let content = content();
    let root = key();
    let sample = NaturalSample::new(NaturalId(0), 177).unwrap();
    assert_eq!(sample.material(), NaturalId(0));
    assert_eq!(sample.density(), 177);
    assert_ne!(sample, NaturalSample::AIR);
    let input = ChunkNeighborhood::gather(root, |key| {
        Lookup::Known(ChunkSnapshot::baseline(
            run(),
            key,
            GenerationId::from_hash(blake3::hash(b"uniform-air-detail")),
            ContentChunk::new(
                Arc::clone(&content),
                ChunkData::uniform(VoxelSample {
                    natural: sample,
                    ..VoxelSample::AIR
                }),
            )
            .unwrap(),
        ))
    })
    .unwrap();
    let mut actual = Vec::new();
    let mut sources = input.new_sources();
    assert!(!input.decode_natural(&mut actual, &mut sources).unwrap());
    let edge = space::CHUNK_EDGE_USIZE + 2 * usize::from(mesh::NATURAL_HALO);
    assert_eq!(actual, vec![sample; edge.pow(3)]);
    assert!(!sources.is_empty());
}

// 来源上下文冲突清空预分配输出，换用合法清单后可完整重试。
#[test]
fn failed_bulk_decode_clears_output_and_allows_a_complete_retry() {
    let content = natural_content();
    let input = ChunkNeighborhood::gather(key(), |requested| {
        Lookup::Known(ChunkSnapshot::baseline(
            run(),
            requested,
            GenerationId::from_hash(blake3::hash(b"decode-retry")),
            ContentChunk::new(
                Arc::clone(&content),
                ChunkData::uniform(VoxelSample {
                    natural: NaturalSample::saturated(NaturalId(1)),
                    ..VoxelSample::AIR
                }),
            )
            .unwrap(),
        ))
    })
    .unwrap();
    let mut output = vec![NaturalSample::AIR];
    let mut conflicting = SourceManifest::new(run(), Arc::new(compile(&[]).unwrap()));
    assert!(matches!(
        input.decode_natural(&mut output, &mut conflicting),
        Err(MeshError::Source {
            error: StateError::ContentMismatch,
            ..
        })
    ));
    assert!(output.is_empty());

    let mut valid_sources = input.new_sources();
    assert!(
        !input
            .decode_natural(&mut output, &mut valid_sources)
            .unwrap()
    );
    let edge = space::CHUNK_EDGE_USIZE + 2 * usize::from(mesh::NATURAL_HALO);
    assert_eq!(
        output,
        vec![NaturalSample::saturated(NaturalId(1)); edge.pow(3)]
    );
}

// 公共批量解码在世界端点保留逐点采样、详细密度与精确 Brick 来源。
#[test]
fn bulk_decode_matches_scalar_sampling_and_exact_sources_at_world_endpoints() {
    let content = natural_content();
    let root = ChunkKey::containing(WorldPos::new(SpaceId(7), [i64::MAX, -17, i64::MIN]));
    let mut frozen = HashMap::new();
    let input = ChunkNeighborhood::gather(root, |key| {
        let data = ChunkData::from_fn(|index| {
            let pos = key
                .origin()
                .checked_offset(index.coords().map(i64::from))
                .unwrap();
            let [x, y, z] = pos.coords.map(|coord| coord.to_le_bytes()[0]);
            let density = x
                .wrapping_mul(13)
                .wrapping_add(y.wrapping_mul(37))
                .wrapping_add(z.wrapping_mul(71));
            VoxelSample {
                natural: NaturalSample::from_density(density, std::num::NonZeroU16::MIN),
                ..VoxelSample::AIR
            }
        });
        let snapshot = ChunkSnapshot::baseline(
            run(),
            key,
            GenerationId::from_hash(blake3::hash(b"bulk-contract")),
            ContentChunk::new(Arc::clone(&content), data).unwrap(),
        );
        frozen.insert(key, snapshot.clone());
        Lookup::Known(snapshot)
    })
    .unwrap();
    let mut actual = Vec::new();
    let mut actual_sources = input.new_sources();
    let may_cross = input
        .decode_natural(&mut actual, &mut actual_sources)
        .unwrap();
    let mut expected = Vec::new();
    let mut expected_sources = input.new_sources();
    let min = -i32::from(mesh::NATURAL_HALO);
    let max = space::CHUNK_EDGE_I32 + i32::from(mesh::NATURAL_HALO) - 1;
    for z in min..=max {
        for y in min..=max {
            for x in min..=max {
                expected.push(
                    input
                        .natural([x, y, z], &mut expected_sources)
                        .unwrap()
                        .sample,
                );
            }
        }
    }
    assert_eq!(actual, expected);
    assert_eq!(
        may_cross,
        expected.iter().any(|sample| sample.is_inside())
            && expected.iter().any(|sample| !sample.is_inside())
    );
    assert!(actual.iter().any(|sample| sample.density() != 0));
    for baseline in frozen.values() {
        for position in voxel::BrickPosition::all() {
            let changed = changed_brick(baseline, ColumnKind::Natural, position);
            let matches = |sources: &world_state::SourceManifest| {
                sources.matches(|key| {
                    Lookup::Known(if key == changed.key() {
                        &changed
                    } else {
                        &frozen[&key]
                    })
                })
            };
            assert_eq!(matches(&actual_sources), matches(&expected_sources));
        }
    }
}

fn seeded_mixed_data(key: ChunkKey, seed: u64) -> ChunkData {
    let mut prefix = blake3::Hasher::new();
    prefix.update(&seed.to_le_bytes());
    for coordinate in key.coords() {
        prefix.update(&coordinate.to_le_bytes());
    }
    ChunkData::from_fn(|index| {
        let density = match index.linear() {
            0 => 127,
            1 => 128,
            2 => 177,
            _ => {
                let mut hash = prefix.clone();
                hash.update(&index.linear().to_le_bytes());
                hash.finalize().as_bytes()[0]
            }
        };
        VoxelSample {
            natural: NaturalSample::from_density(density, std::num::NonZeroU16::MIN),
            ..VoxelSample::AIR
        }
    })
}

fn check_bulk_decode_randomized_root_and_seed_match_the_scalar_oracle(
    coords: [i64; 3],
    seed: u64,
) -> proptest::test_runner::TestCaseResult {
    let content = natural_content();
    let root = ChunkKey::containing(WorldPos::new(SpaceId(7), coords));
    let uniform_air = NaturalSample::new(NaturalId(0), 177).unwrap();
    let mut frozen = HashMap::new();
    let input = ChunkNeighborhood::gather(root, |requested| {
        let data = if requested == root {
            seeded_mixed_data(requested, seed)
        } else {
            ChunkData::uniform(VoxelSample {
                natural: uniform_air,
                ..VoxelSample::AIR
            })
        };
        let snapshot = ChunkSnapshot::baseline(
            run(),
            requested,
            GenerationId::from_hash(blake3::hash(b"randomized-bulk-contract")),
            ContentChunk::new(Arc::clone(&content), data).unwrap(),
        );
        frozen.insert(requested, snapshot.clone());
        Lookup::Known(snapshot)
    })
    .unwrap();
    let root_brick = frozen[&root]
        .data()
        .data()
        .natural_brick(voxel::BrickPosition::from_coords([0; 3]).unwrap());
    prop_assert!(matches!(root_brick, voxel::BrickView::Mixed(_)));
    let neighbor = frozen
        .keys()
        .copied()
        .find(|&requested| requested != root)
        .unwrap();
    let neighbor_brick = frozen[&neighbor]
        .data()
        .data()
        .natural_brick(voxel::BrickPosition::from_coords([0; 3]).unwrap());
    prop_assert!(
        matches!(neighbor_brick, voxel::BrickView::Uniform(sample) if sample == uniform_air)
    );

    let mut actual = Vec::new();
    let mut actual_sources = input.new_sources();
    let may_cross = input
        .decode_natural(&mut actual, &mut actual_sources)
        .unwrap();
    let mut expected = Vec::new();
    let mut expected_sources = input.new_sources();
    let min = -i32::from(mesh::NATURAL_HALO);
    let max = space::CHUNK_EDGE_I32 + i32::from(mesh::NATURAL_HALO) - 1;
    for z in min..=max {
        for y in min..=max {
            for x in min..=max {
                let sampled = input.natural([x, y, z], &mut expected_sources).unwrap();
                prop_assert_eq!(sampled.source, expected_source(root, [x, y, z]));
                expected.push(sampled.sample);
            }
        }
    }
    prop_assert_eq!(&actual, &expected);
    prop_assert_eq!(
        may_cross,
        expected.iter().any(|sample| sample.is_inside())
            && expected.iter().any(|sample| !sample.is_inside())
    );
    prop_assert!(expected.iter().any(|sample| sample.density() == 127));
    prop_assert!(expected.iter().any(|sample| sample.density() == 128));
    prop_assert!(
        expected
            .iter()
            .any(|sample| { sample.material() == NaturalId(0) && sample.density() == 177 }),
        "随机夹具须包含密度为 177 的详细空气采样"
    );
    prop_assert!(source_manifests_match_exactly(
        &frozen,
        &actual_sources,
        &expected_sources
    ));
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    // 随机坐标与编码种子下，Brick 分组批量解码逐位匹配标量 oracle。
    #[test]
    fn randomized_bulk_decode_matches_scalar_oracle_and_exact_sources(
        coords in prop::array::uniform3(-1_000_000_i64..=1_000_000),
        seed in any::<u64>(),
    ) {
        check_bulk_decode_randomized_root_and_seed_match_the_scalar_oracle(coords, seed)?;
    }
}
