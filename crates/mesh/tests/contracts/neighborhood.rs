//! 只用公共接口验证不可变几何邻域、合法边带及按列来源复核。

use std::{collections::HashMap, sync::Arc};

use content::{CompiledContent, ContentChunk, PackSource, SOURCE_FORMAT_VERSION, compile};
use mesh::{ChunkNeighborhood, MeshError};
use proptest::prelude::*;
use space::{ChunkKey, SpaceId, WorldPos};
use voxel::{ChunkData, ChunkIndex, ColumnKind, Lookup, NaturalId, NaturalSample, VoxelSample};
use world_state::{
    ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, GenerationId, StateError, WorldRun,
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
    assert_eq!(neighborhood.natural_sources().len(), 27);
    assert!(Arc::ptr_eq(
        neighborhood.natural_sources().content(),
        &content
    ));
    assert_eq!(neighborhood.natural_sources().run_id(), run());
    let charge = ChunkData::uniform(VoxelSample::AIR)
        .memory_usage()
        .total_bytes();
    assert_eq!(neighborhood.payload_bytes(), Some(charge * 27));
    for index in [[-2; 3], [0; 3], [31; 3], [33; 3], [-1, 32, 15]] {
        let sampled = neighborhood.natural(index).unwrap();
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
        assert_eq!(neighborhood.natural_sources().len(), 8);
        for index in [[-2; 3], [0; 3], [31; 3], [33; 3]] {
            let actual = neighborhood.natural(index).unwrap();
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
            world_state::BrickChanges::uniform((CommitPoint::new(run(), CommitSeq::new(1))).seq()),
        )
        .unwrap(),
    );
    assert!(
        neighborhood
            .natural_sources()
            .matches(|key| current.get(&key).map_or(Lookup::NotResident, Lookup::Known))
    );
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
            world_state::BrickChanges::uniform((CommitPoint::new(run(), CommitSeq::new(2))).seq()),
        )
        .unwrap(),
    );
    assert!(
        !neighborhood
            .natural_sources()
            .matches(|key| current.get(&key).map_or(Lookup::NotResident, Lookup::Known))
    );
    assert_eq!(neighborhood.natural([0; 3]).unwrap().sample, marker(key()));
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
            neighborhood.natural(index),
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
        let actual = neighborhood.natural(index.coords().map(i32::from)).unwrap();
        assert_eq!(actual.sample, data.get(index).natural);
    }
}

fn check_distant_coordinates_and_arbitrary_stencil_indices_preserve_exact_legal_sources(
    coords: [i64; 3],
    index: [i32; 3],
) -> proptest::test_runner::TestCaseResult {
    let root = ChunkKey::containing(WorldPos::new(SpaceId(7), coords));
    let content = content();
    let neighborhood =
        ChunkNeighborhood::gather(root, |key| Lookup::Known(snapshot(key, &content))).unwrap();
    let actual = neighborhood.natural(index).unwrap();
    let expected = expected_source(root, index);
    prop_assert_eq!(actual.source, expected);
    prop_assert_eq!(actual.sample, marker(ChunkKey::containing(expected)));
    prop_assert!(neighborhood.natural_sources().len() <= 27);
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
