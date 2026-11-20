//! 只用公共接口验证不可变几何邻域、合法边带及按列来源复核。

use std::{collections::HashMap, sync::Arc};

use content::{CompiledContent, ContentChunk, PackSource, SOURCE_FORMAT_VERSION, compile};
use mesh::{ChunkNeighborhood, MeshError};
use proptest::prelude::*;
use space::{ChunkKey, SpaceId, WorldPos};
use voxel::{ChunkData, ChunkIndex, ColumnKind, Lookup, NaturalId, NaturalSample, VoxelSample};
use world_state::{
    ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, GenerationId, SourceManifest, StateError,
    WorldRun,
};

use super::fixtures::{root as key, run};

fn content() -> Arc<CompiledContent> {
    Arc::new(compile(&[]).unwrap())
}

fn marker(key: ChunkKey) -> NaturalSample {
    let [x, y, z] = key.coords().map(|coord| coord.rem_euclid(128));
    let offset = u8::try_from((x + 3 * y + 9 * z).rem_euclid(128)).unwrap();
    NaturalSample::new(NaturalId(0), 128 + offset).unwrap()
}

fn snapshot(key: ChunkKey, content: &Arc<CompiledContent>) -> ChunkSnapshot {
    ChunkSnapshot::baseline(
        run(),
        key,
        GenerationId::from_hash(blake3::hash(b"mesh-test")),
        ContentChunk::new(
            Arc::clone(content),
            ChunkData::uniform(VoxelSample {
                natural: marker(key),
                ..VoxelSample::AIR
            }),
        )
        .unwrap(),
    )
}

fn expected_source(key: ChunkKey, index: [i32; 3]) -> WorldPos {
    let coords = std::array::from_fn(|axis| {
        let coord = i128::from(key.origin().coords[axis]) + i128::from(index[axis]);
        i64::try_from(coord.clamp(i128::from(i64::MIN), i128::from(i64::MAX))).unwrap()
    });
    WorldPos::new(key.space(), coords)
}

// 一次取得所有合法输入后采样不再查询运行时且来源逐列绑定。
#[test]
fn gathering_freezes_every_legal_input_once_and_binds_sources_per_column() {
    let content = content();
    let mut calls = HashMap::new();
    let neighborhood = ChunkNeighborhood::gather(key(), |key| {
        *calls.entry(key).or_insert(0) += 1;
        Lookup::Known(snapshot(key, &content))
    })
    .unwrap();
    assert_eq!(calls.len(), 27);
    assert!(calls.values().all(|&count| count == 1));
    assert_eq!(neighborhood.key(), key());
    assert!(neighborhood.new_sources().is_empty());
    assert!(Arc::ptr_eq(neighborhood.content(), &content));
    assert_eq!(neighborhood.new_sources().run_id(), run());
    let charge = ChunkData::uniform(VoxelSample::AIR)
        .memory_usage()
        .total_bytes();
    assert_eq!(neighborhood.payload_bytes(), Some(charge * 27));
    for index in [[-2; 3], [0; 3], [31; 3], [33; 3], [-1, 32, 15]] {
        let sampled = neighborhood
            .natural(index, &mut neighborhood.new_sources())
            .unwrap();
        let source = expected_source(key(), index);
        assert_eq!(sampled.source, source);
        assert_eq!(sampled.sample, marker(ChunkKey::containing(source)));
    }
    assert_eq!(calls.len(), 27);
}

// 均匀空气所属区域也不能跳过缺失的合法邻居。
#[test]
fn uniform_air_roots_do_not_skip_missing_legal_neighbors() {
    let content = content();
    let missing = key().checked_offset([1, 0, 0]).unwrap();
    let result = ChunkNeighborhood::gather(key(), |requested| {
        if requested == missing {
            Lookup::NotResident
        } else {
            Lookup::Known(snapshot(requested, &content))
        }
    });
    assert!(matches!(result, Err(MeshError::MissingChunk { key }) if key == missing));
}

// 世界两端的几何延拓只固定合法依赖而不创建世界外区域。
#[test]
fn world_edge_extension_freezes_only_legal_dependencies_without_outside_chunks() {
    let content = content();
    for coord in [i64::MIN, i64::MAX] {
        let root = ChunkKey::containing(WorldPos::new(SpaceId(1), [coord; 3]));
        let mut calls = HashMap::new();
        let neighborhood = ChunkNeighborhood::gather(root, |key| {
            calls.insert(key, true);
            Lookup::Known(snapshot(key, &content))
        })
        .unwrap();
        assert_eq!(calls.len(), 8);
        assert!(neighborhood.new_sources().is_empty());
        for index in [[-2; 3], [0; 3], [31; 3], [33; 3]] {
            let actual = neighborhood
                .natural(index, &mut neighborhood.new_sources())
                .unwrap();
            let expected = expected_source(root, index);
            assert_eq!(actual.source, expected);
            assert_eq!(actual.sample, marker(ChunkKey::containing(expected)));
        }
    }
}

// 不同区域运行和内容来源均在发布邻域前拒绝。
#[test]
fn wrong_chunks_runs_and_content_are_rejected_before_publishing_the_neighborhood() {
    let content = content();
    let wrong = key().checked_offset([-1; 3]).unwrap();
    let other = PackSource::parse(
        &format!(r#"{{"format_version":{SOURCE_FORMAT_VERSION},"id":"other","dependencies":[]}}"#),
        r#"[{"operation":"define","id":"other:rock","definition":{"kind":"natural"}}]"#,
    )
    .unwrap();
    let alternatives = [
        (
            snapshot(key(), &content),
            MeshError::WrongChunk {
                expected: wrong,
                actual: key(),
            },
        ),
        (
            ChunkSnapshot::baseline(
                WorldRun {
                    epoch: run().epoch.next().unwrap(),
                    ..run()
                },
                wrong,
                GenerationId::from_hash(blake3::hash(b"mesh-test")),
                snapshot(wrong, &content).data().clone(),
            ),
            MeshError::Source {
                key: wrong,
                error: StateError::RunMismatch,
            },
        ),
        (
            snapshot(wrong, &Arc::new(compile(&[other]).unwrap())),
            MeshError::Source {
                key: wrong,
                error: StateError::ContentMismatch,
            },
        ),
    ];
    for (alternative, expected) in alternatives {
        let result = ChunkNeighborhood::gather(key(), |key| {
            Lookup::Known(if key == wrong {
                alternative.clone()
            } else {
                snapshot(key, &content)
            })
        });
        assert!(matches!(result, Err(error) if error == expected));
    }
}

// 输入固定后外部新状态不改写采样且自然来源不依赖方块版本。
#[test]
fn frozen_samples_ignore_later_state_and_natural_sources_ignore_block_versions() {
    let content = content();
    let mut current = HashMap::new();
    let neighborhood = ChunkNeighborhood::gather(key(), |key| {
        let data = snapshot(key, &content);
        current.insert(key, data.clone());
        Lookup::Known(data)
    })
    .unwrap();
    let mut sources = neighborhood.new_sources();
    neighborhood.natural([0; 3], &mut sources).unwrap();
    let baseline = current[&key()].clone();
    current.insert(
        key(),
        ChunkSnapshot::new(
            key(),
            baseline.generation(),
            baseline.data().clone(),
            [
                ColumnVersion::BASELINE,
                ColumnVersion::from_commit(CommitSeq::new(1)),
                ColumnVersion::BASELINE,
            ],
            CommitPoint::new(run(), CommitSeq::new(1)),
            super::fixtures::column_changes([
                ColumnVersion::BASELINE,
                ColumnVersion::from_commit(CommitSeq::new(1)),
                ColumnVersion::BASELINE,
            ]),
        )
        .unwrap(),
    );
    assert!(sources.matches(|key| current.get(&key).map_or(Lookup::NotResident, Lookup::Known)));
    current.insert(
        key(),
        ChunkSnapshot::new(
            key(),
            baseline.generation(),
            baseline.data().clone(),
            [
                ColumnVersion::from_commit(CommitSeq::new(2)),
                ColumnVersion::BASELINE,
                ColumnVersion::BASELINE,
            ],
            CommitPoint::new(run(), CommitSeq::new(2)),
            super::fixtures::column_changes([
                ColumnVersion::from_commit(CommitSeq::new(2)),
                ColumnVersion::BASELINE,
                ColumnVersion::BASELINE,
            ]),
        )
        .unwrap(),
    );
    assert!(!sources.matches(|key| current.get(&key).map_or(Lookup::NotResident, Lookup::Known)));
    assert_eq!(
        neighborhood
            .natural([0; 3], &mut neighborhood.new_sources())
            .unwrap()
            .sample,
        marker(key())
    );
    assert!(baseline.same_column(&current[&key()], ColumnKind::Liquid));
}

// 超出已准备边带的索引明确失败而不是夹回合法范围。
#[test]
fn indices_outside_the_prepared_stencil_are_rejected_without_clamping() {
    let content = content();
    let neighborhood =
        ChunkNeighborhood::gather(key(), |key| Lookup::Known(snapshot(key, &content))).unwrap();
    for index in [[-3, 0, 0], [34, 0, 0], [i32::MIN, 0, 0], [i32::MAX, 0, 0]] {
        assert_eq!(
            neighborhood.natural(index, &mut neighborhood.new_sources()),
            Err(MeshError::OutsideStencil { index })
        );
    }
}

// 混合载荷逐格读取正确局部索引而非只读取区域代表值。
#[test]
fn mixed_payloads_read_each_local_index_instead_of_a_representative_sample() {
    let content = content();
    let data = ChunkData::from_fn(|index| {
        let [x, y, z] = index.coords().map(u32::from);
        let detail = u8::try_from((3 * x + 5 * y + 7 * z) % 128).unwrap();
        VoxelSample {
            natural: NaturalSample::new(NaturalId(0), 128 + detail).unwrap(),
            ..VoxelSample::AIR
        }
    });
    let root = ChunkSnapshot::baseline(
        run(),
        key(),
        GenerationId::from_hash(blake3::hash(b"mixed")),
        ContentChunk::new(Arc::clone(&content), data.clone()).unwrap(),
    );
    let neighborhood = ChunkNeighborhood::gather(key(), |requested| {
        Lookup::Known(if requested == key() {
            root.clone()
        } else {
            snapshot(requested, &content)
        })
    })
    .unwrap();
    for index in ChunkIndex::all() {
        let actual = neighborhood
            .natural(
                index.coords().map(i32::from),
                &mut neighborhood.new_sources(),
            )
            .unwrap();
        assert_eq!(actual.sample, data.get(index).natural);
    }
}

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
    let content = super::fixtures::natural_content();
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
    let content = super::fixtures::natural_content();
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
    let content = super::fixtures::natural_content();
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

fn changed_brick(
    baseline: &ChunkSnapshot,
    column: ColumnKind,
    position: voxel::BrickPosition,
) -> ChunkSnapshot {
    let mut masks = [0; 3];
    masks[column.index()] = 1 << position.linear();
    let sequence = CommitSeq::new(1);
    let mut columns = baseline.column_versions();
    columns[column.index()] = ColumnVersion::from_commit(sequence);
    ChunkSnapshot::new(
        baseline.key(),
        baseline.generation(),
        baseline.data().clone(),
        columns,
        CommitPoint::new(run(), sequence),
        baseline.brick_changes().advanced(sequence, masks).unwrap(),
    )
    .unwrap()
}

fn source_manifests_match_exactly(
    frozen: &HashMap<ChunkKey, ChunkSnapshot>,
    actual: &world_state::SourceManifest,
    expected: &world_state::SourceManifest,
) -> bool {
    frozen.values().all(|baseline| {
        voxel::BrickPosition::all().all(|position| {
            let changed = changed_brick(baseline, ColumnKind::Natural, position);
            let actual_matches = actual.matches(|key| {
                Lookup::Known(if key == changed.key() {
                    &changed
                } else {
                    &frozen[&key]
                })
            });
            let expected_matches = expected.matches(|key| {
                Lookup::Known(if key == changed.key() {
                    &changed
                } else {
                    &frozen[&key]
                })
            });
            actual_matches == expected_matches
        })
    })
}

fn extract_both(input: &ChunkNeighborhood) -> [mesh::NaturalMesh; 2] {
    [
        mesh::surface_nets(input, &mut mesh::SurfaceScratch::default()).unwrap(),
        mesh::marching_cubes(input, &mut mesh::MarchingScratch::default()).unwrap(),
    ]
}

// 完整自然解码读取根块和两格边带，不读取邻块内部，也不依赖液体。
#[test]
fn natural_meshes_track_actual_halo_and_root_bricks_but_not_neighbor_interiors_or_liquids() {
    let content = super::fixtures::natural_content();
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
