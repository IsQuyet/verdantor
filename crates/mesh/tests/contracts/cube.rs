//! 真实 Cube 的黑盒边界 oracle、绘制语义、冻结来源与绕序验证。

use std::{
    collections::{BTreeSet, HashMap},
    num::{NonZeroU16, NonZeroU32},
    sync::Arc,
};

use content::{
    CompiledContent, ContentChunk, DefinitionBody, DefinitionChange, Manifest, PackSource,
    SOURCE_FORMAT_VERSION, SurfaceParameters, TexturePeriod, TextureSource, compile,
};

use mesh::{CubeFace, CubeMesh, CubeNeighborhood, CubeScratch, MeshError, greedy_cubes};
use proptest::prelude::*;
use space::{ChunkKey, SpaceId, WorldPos};
use voxel::{BlockId, ChunkData, ChunkIndex, Lookup, NaturalSample, VoxelSample};
use world_state::{
    ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, GenerationId, StateError, WorldRun,
};

use super::fixtures::{root, run};

const NORMALS: [[i32; 3]; 6] = [
    [-1, 0, 0],
    [1, 0, 0],
    [0, -1, 0],
    [0, 1, 0],
    [0, 0, -1],
    [0, 0, 1],
];

type UnitFace = ([u8; 3], [i32; 3], usize, u32, u16);

fn period(cells: u32, repeats: u16) -> TexturePeriod {
    TexturePeriod {
        cells: NonZeroU32::new(cells).unwrap(),
        repeats: NonZeroU16::new(repeats).unwrap(),
    }
}

fn content() -> Arc<CompiledContent> {
    let define = |id: String, definition| DefinitionChange::Define { id, definition };
    let defaults = SurfaceParameters::default();
    let mut definitions = vec![
        define(
            "test:paint".into(),
            DefinitionBody::Texture {
                source: TextureSource::Solid {
                    size: [1, 1],
                    color: [128, 64, 32, 255],
                },
            },
        ),
        define(
            "test:natural".into(),
            DefinitionBody::Natural { appearance: None },
        ),
    ];
    for face in 0..6 {
        definitions.push(define(
            format!("test:surface_{face}"),
            DefinitionBody::Surface {
                albedo: "test:paint".into(),
                tint: defaults.tint(),
                roughness: defaults.roughness(),
                metallic: defaults.metallic(),
            },
        ));
    }
    for (name, faces, period) in [
        ("a", ["test:surface_0"; 6].map(str::to_owned), period(8, 3)),
        ("b", ["test:surface_0"; 6].map(str::to_owned), period(8, 3)),
        ("c", ["test:surface_1"; 6].map(str::to_owned), period(8, 3)),
        ("d", ["test:surface_0"; 6].map(str::to_owned), period(8, 2)),
        (
            "e",
            std::array::from_fn(|face| format!("test:surface_{face}")),
            period(8, 3),
        ),
        ("f", ["test:surface_0"; 6].map(str::to_owned), period(16, 6)),
    ] {
        definitions.push(define(
            format!("test:{name}"),
            DefinitionBody::Cube { faces, period },
        ));
    }
    Arc::new(
        compile(&[PackSource {
            manifest: Manifest {
                format_version: SOURCE_FORMAT_VERSION,
                id: "test".into(),
                dependencies: vec![],
            },
            definitions,
        }])
        .unwrap(),
    )
}

fn id(content: &CompiledContent, name: &str) -> BlockId {
    content.block_id(&format!("test:{name}")).unwrap()
}

fn snapshot(key: ChunkKey, content: &Arc<CompiledContent>, data: ChunkData) -> ChunkSnapshot {
    ChunkSnapshot::baseline(
        run(),
        key,
        GenerationId::from_hash(blake3::hash(b"cube-test")),
        ContentChunk::new(Arc::clone(content), data).unwrap(),
    )
}

fn cells(cells: &[([u8; 3], BlockId)]) -> ChunkData {
    let mut data = ChunkData::uniform(VoxelSample::AIR).edit();
    for &(position, block) in cells {
        data.set_block(ChunkIndex::from_coords(position).unwrap(), block);
    }
    data.finish()
}

fn uniform(block: BlockId) -> ChunkData {
    ChunkData::uniform(VoxelSample {
        block,
        ..VoxelSample::AIR
    })
}

fn neighborhood(
    key: ChunkKey,
    content: &Arc<CompiledContent>,
    chunks: &HashMap<ChunkKey, ChunkData>,
) -> CubeNeighborhood {
    CubeNeighborhood::gather(key, |key| {
        Lookup::Known(snapshot(
            key,
            content,
            chunks
                .get(&key)
                .cloned()
                .unwrap_or_else(|| uniform(BlockId(0))),
        ))
    })
    .unwrap()
}

// 朴素对象是根块占据单位盒并集的有向边界，完全不使用位行或贪心划分。
fn oracle(input: &CubeNeighborhood) -> BTreeSet<UnitFace> {
    let mut expected = BTreeSet::new();
    for index in ChunkIndex::all() {
        let cell = index.coords();
        let block = input
            .block(cell.map(i32::from), &mut input.new_sources())
            .unwrap()
            .unwrap();
        if block.0 == 0 {
            continue;
        }
        let cube = input.content().cube(block).unwrap();
        for (slot, normal) in NORMALS.into_iter().enumerate() {
            let neighbor = std::array::from_fn(|axis| i32::from(cell[axis]) + normal[axis]);
            if input
                .block(neighbor, &mut input.new_sources())
                .unwrap()
                .is_none_or(|block| block.0 == 0)
            {
                expected.insert((
                    cell,
                    normal,
                    cube.faces()[slot].index(),
                    cube.period().cells.get(),
                    cube.period().repeats.get(),
                ));
            }
        }
    }
    expected
}

fn cross(a: [i32; 3], b: [i32; 3]) -> [i32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn expand(mesh: &CubeMesh) -> BTreeSet<UnitFace> {
    let mut actual = BTreeSet::new();
    for quad in mesh.quads() {
        let origin = quad.origin();
        let normal = quad.face().normal();
        let [u_axis, v_axis] = quad.axes();
        let [width, height] = quad.size();
        assert!(origin.into_iter().all(|coord| coord <= 32));
        assert!((1..=32).contains(&width) && (1..=32).contains(&height));
        assert_ne!(u_axis, v_axis);
        assert_eq!(normal[u_axis], 0);
        assert_eq!(normal[v_axis], 0);
        let mut u = [0; 3];
        let mut v = [0; 3];
        u[u_axis] = i32::from(width);
        v[v_axis] = i32::from(height);
        let diagonal = std::array::from_fn(|axis| u[axis] + v[axis]);
        let expected = normal.map(|value| value * i32::from(width) * i32::from(height));
        // 两个三角形分别检查，不能只证明枚举名或一个面的法线。
        assert_eq!(cross(u, diagonal), expected);
        assert_eq!(cross(diagonal, v), expected);
        assert!(origin[u_axis] + width <= 32);
        assert!(origin[v_axis] + height <= 32);
        for dv in 0..height {
            for du in 0..width {
                let mut cell = origin.map(i32::from);
                cell[u_axis] += i32::from(du);
                cell[v_axis] += i32::from(dv);
                for axis in 0..3 {
                    cell[axis] -= i32::from(normal[axis] > 0);
                }
                assert!(cell.into_iter().all(|coord| (0..32).contains(&coord)));
                let cell = cell.map(|coord| u8::try_from(coord).unwrap());
                assert!(
                    actual.insert((
                        cell,
                        normal,
                        quad.surface().index(),
                        quad.period().cells.get(),
                        quad.period().repeats.get(),
                    )),
                    "同一个有向单位面被重复输出"
                );
            }
        }
    }
    actual
}

// 单格六面表面方向与两个三角形绕序逐面匹配。
#[test]
fn single_cell_faces_match_surface_directions_and_both_triangle_windings() {
    let content = content();
    let input = neighborhood(
        root(),
        &content,
        &HashMap::from([(root(), cells(&[([8, 17, 29], id(&content, "e"))]))]),
    );
    let mesh = greedy_cubes(&input, &mut CubeScratch::default()).unwrap();
    assert_eq!(mesh.key(), root());
    assert_eq!(expand(&mesh), oracle(&input));
    assert_eq!(mesh.quads().len(), 6);
    for (slot, quad) in mesh.quads().iter().enumerate() {
        assert_eq!(quad.face(), CubeFace::ALL[slot]);
        assert_eq!(
            quad.surface(),
            content.surface_id(&format!("test:surface_{slot}")).unwrap()
        );
    }
}

// 整块开放边界合并为六个完整平面且单位面不漏不重。
#[test]
fn open_uniform_chunk_merges_into_six_complete_planes_without_missing_or_duplicate_unit_faces() {
    let content = content();
    let input = neighborhood(
        root(),
        &content,
        &HashMap::from([(root(), uniform(id(&content, "a")))]),
    );
    let mesh = greedy_cubes(&input, &mut CubeScratch::default()).unwrap();
    assert_eq!(expand(&mesh), oracle(&input));
    assert_eq!(mesh.quads().len(), 6);
    assert!(mesh.quads().iter().all(|quad| quad.size() == [32, 32]));
}

// 按逐面绘制语义合并而不是按方块编号或相似纹理参数合并。
#[test]
fn merging_uses_per_face_draw_semantics_not_block_ids_or_similar_texture_parameters() {
    let content = content();
    for (other, may_merge) in [("b", true), ("c", false), ("d", false), ("f", false)] {
        let input = neighborhood(
            root(),
            &content,
            &HashMap::from([(
                root(),
                cells(&[
                    ([8; 3], id(&content, "a")),
                    ([9, 8, 8], id(&content, other)),
                ]),
            )]),
        );
        let mesh = greedy_cubes(&input, &mut CubeScratch::default()).unwrap();
        assert_eq!(expand(&mesh), oracle(&input), "绘制语义案例 {other}");
        let top: Vec<_> = mesh
            .quads()
            .iter()
            .filter(|quad| quad.face() == CubeFace::PositiveY)
            .collect();
        assert_eq!(
            top.len(),
            if may_merge { 1 } else { 2 },
            "绘制语义案例 {other}"
        );
        if may_merge {
            assert_eq!(top[0].size(), [1, 2]);
        } else {
            assert!(top.iter().all(|quad| quad.size() == [1, 1]));
        }
    }
}

// 同一方块六面可有不同表面且不同方块只在相同面语义上合并。
#[test]
fn blocks_merge_only_on_matching_face_semantics_while_allowing_distinct_surfaces_per_face() {
    let content = content();
    let input = neighborhood(
        root(),
        &content,
        &HashMap::from([(
            root(),
            cells(&[([8; 3], id(&content, "a")), ([8, 8, 9], id(&content, "e"))]),
        )]),
    );
    let mesh = greedy_cubes(&input, &mut CubeScratch::default()).unwrap();
    assert_eq!(expand(&mesh), oracle(&input));
    let negative_x: Vec<_> = mesh
        .quads()
        .iter()
        .filter(|quad| quad.face() == CubeFace::NegativeX)
        .collect();
    assert_eq!(negative_x.len(), 1);
    assert_eq!(negative_x[0].size(), [2, 1]);
    assert_eq!(
        mesh.quads()
            .iter()
            .filter(|quad| quad.face() == CubeFace::PositiveX)
            .count(),
        2
    );
}

// 六个跨块方向只输出本块所有者的非接触单位面。
#[test]
fn cross_chunk_faces_are_owned_only_by_the_root_in_all_six_directions() {
    let content = content();
    for normal in NORMALS {
        let axis = normal.iter().position(|&value| value != 0).unwrap();
        let neighbor = root().checked_offset(normal.map(i64::from)).unwrap();
        let mut here = [11; 3];
        let mut there = here;
        here[axis] = if normal[axis] > 0 { 31 } else { 0 };
        there[axis] = if normal[axis] > 0 { 0 } else { 31 };
        let chunks = HashMap::from([
            (root(), cells(&[(here, id(&content, "a"))])),
            (neighbor, cells(&[(there, id(&content, "c"))])),
        ]);
        let mut scratch = CubeScratch::default();
        for key in [root(), neighbor] {
            let input = neighborhood(key, &content, &chunks);
            let mesh = greedy_cubes(&input, &mut scratch).unwrap();
            assert_eq!(mesh.key(), key);
            let actual = expand(&mesh);
            assert_eq!(actual, oracle(&input));
            assert_eq!(actual.len(), 5);
        }
    }
}

// 只冻结七个面依赖并且对角与过宽采样明确拒绝。
#[test]
fn only_seven_face_dependencies_are_frozen_and_diagonal_or_wide_samples_are_rejected() {
    let content = content();
    let block = id(&content, "a");
    let mut calls = HashMap::new();
    let input = CubeNeighborhood::gather(root(), |key| {
        *calls.entry(key).or_insert(0) += 1;
        assert!(key.coords().into_iter().map(i64::abs).sum::<i64>() <= 1);
        Lookup::Known(snapshot(
            key,
            &content,
            uniform(if key == root() { BlockId(0) } else { block }),
        ))
    })
    .unwrap();
    assert_eq!(calls.len(), 7);
    assert!(calls.values().all(|&count| count == 1));
    assert!(input.new_sources().is_empty());
    assert_eq!(input.new_sources().run_id(), run());
    assert!(Arc::ptr_eq(input.content(), &content));
    assert_eq!(
        input.block([0; 3], &mut input.new_sources()),
        Ok(Some(BlockId(0)))
    );
    for index in [
        [-1, 0, 31],
        [32, 31, 0],
        [0, -1, 31],
        [31, 32, 0],
        [0, 31, -1],
        [31, 0, 32],
    ] {
        assert_eq!(
            input.block(index, &mut input.new_sources()),
            Ok(Some(block))
        );
    }
    for index in [
        [-1, -1, 0],
        [32, 0, 32],
        [-2, 0, 0],
        [33, 0, 0],
        [i32::MIN, 0, 0],
        [i32::MAX, 0, 0],
    ] {
        assert_eq!(
            input.block(index, &mut input.new_sources()),
            Err(MeshError::OutsideStencil { index })
        );
    }
}

// 空气根块同样拒绝未知根块和每个合法面依赖。
#[test]
fn air_roots_reject_missing_roots_and_every_legal_face_dependency() {
    let content = content();
    for missing in std::iter::once(root())
        .chain(NORMALS.map(|normal| root().checked_offset(normal.map(i64::from)).unwrap()))
    {
        let result = CubeNeighborhood::gather(root(), |key| {
            if key == missing {
                Lookup::NotResident
            } else {
                Lookup::Known(snapshot(key, &content, uniform(BlockId(0))))
            }
        });
        assert!(matches!(result, Err(MeshError::MissingChunk { key }) if key == missing));
    }
}

// 错区域错空间错运行与错内容来源均在装配时拒绝。
#[test]
fn wrong_chunks_spaces_runs_and_content_are_rejected_during_gathering() {
    let content = content();
    let requested = root().checked_offset([-1, 0, 0]).unwrap();
    let wrong_space = ChunkKey::new(SpaceId(2), requested.coords()).unwrap();
    let baseline = snapshot(requested, &content, uniform(BlockId(0)));
    for (alternative, expected) in [
        (
            snapshot(root(), &content, uniform(BlockId(0))),
            MeshError::WrongChunk {
                expected: requested,
                actual: root(),
            },
        ),
        (
            snapshot(wrong_space, &content, uniform(BlockId(0))),
            MeshError::WrongChunk {
                expected: requested,
                actual: wrong_space,
            },
        ),
        (
            ChunkSnapshot::baseline(
                WorldRun {
                    epoch: run().epoch.next().unwrap(),
                    ..run()
                },
                requested,
                baseline.generation(),
                baseline.data().clone(),
            ),
            MeshError::Source {
                key: requested,
                error: StateError::RunMismatch,
            },
        ),
        (
            snapshot(
                requested,
                &Arc::new(compile(&[]).unwrap()),
                uniform(BlockId(0)),
            ),
            MeshError::Source {
                key: requested,
                error: StateError::ContentMismatch,
            },
        ),
    ] {
        let result = CubeNeighborhood::gather(root(), |key| {
            Lookup::Known(if key == requested {
                alternative.clone()
            } else {
                snapshot(key, &content, uniform(BlockId(0)))
            })
        });
        assert!(matches!(result, Err(error) if error == expected));
    }
}

// 世界两端与混合轴端点只依赖合法面邻块并按开放边界输出。
#[test]
fn world_and_mixed_axis_endpoints_use_only_legal_face_neighbors_and_remain_open() {
    let content = content();
    for coords in [[i64::MIN; 3], [i64::MAX; 3], [i64::MIN, 0, i64::MAX]] {
        let key = ChunkKey::containing(WorldPos::new(SpaceId(1), coords));
        let input = CubeNeighborhood::gather(key, |requested| {
            Lookup::Known(snapshot(requested, &content, uniform(id(&content, "a"))))
        })
        .unwrap();
        let mesh = greedy_cubes(&input, &mut CubeScratch::default()).unwrap();
        let outside_faces = coords
            .into_iter()
            .filter(|&coord| coord == i64::MIN || coord == i64::MAX)
            .count();
        assert_eq!(mesh.sources().len(), 7 - outside_faces);
        assert_eq!(mesh.quads().len(), outside_faces);
        assert_eq!(expand(&mesh), oracle(&input));
        for axis in 0..3 {
            if coords[axis] == 0 {
                continue;
            }
            let mut index = [15; 3];
            index[axis] = if coords[axis] == i64::MIN { -1 } else { 32 };
            assert_eq!(input.block(index, &mut input.new_sources()), Ok(None));
        }
    }
}

// 来源只随方块列失效且冻结输入不会读取后来的状态。
#[test]
fn sources_depend_only_on_block_columns_and_frozen_input_ignores_later_state() {
    let content = content();
    let mut current = HashMap::new();
    let input = CubeNeighborhood::gather(root(), |key| {
        let snapshot = snapshot(
            key,
            &content,
            if key == root() {
                cells(&[([8; 3], id(&content, "a"))])
            } else {
                uniform(BlockId(0))
            },
        );
        current.insert(key, snapshot.clone());
        Lookup::Known(snapshot)
    })
    .unwrap();
    let mut scratch = CubeScratch::default();
    let old = greedy_cubes(&input, &mut scratch).unwrap();
    let baseline = current[&root()].clone();
    current.insert(
        root(),
        ChunkSnapshot::new(
            root(),
            baseline.generation(),
            baseline.data().clone(),
            [
                ColumnVersion::from_commit(CommitSeq::new(1)),
                ColumnVersion::BASELINE,
                ColumnVersion::from_commit(CommitSeq::new(1)),
            ],
            CommitPoint::new(run(), CommitSeq::new(1)),
            super::fixtures::column_changes([
                ColumnVersion::from_commit(CommitSeq::new(1)),
                ColumnVersion::BASELINE,
                ColumnVersion::from_commit(CommitSeq::new(1)),
            ]),
        )
        .unwrap(),
    );
    assert!(old.sources().matches(|key| Lookup::Known(&current[&key])));
    current.insert(
        root(),
        ChunkSnapshot::new(
            root(),
            baseline.generation(),
            ContentChunk::new(Arc::clone(&content), cells(&[([8; 3], id(&content, "c"))])).unwrap(),
            [
                ColumnVersion::from_commit(CommitSeq::new(1)),
                ColumnVersion::from_commit(CommitSeq::new(2)),
                ColumnVersion::from_commit(CommitSeq::new(1)),
            ],
            CommitPoint::new(run(), CommitSeq::new(2)),
            super::fixtures::column_changes([
                ColumnVersion::from_commit(CommitSeq::new(1)),
                ColumnVersion::from_commit(CommitSeq::new(2)),
                ColumnVersion::from_commit(CommitSeq::new(1)),
            ]),
        )
        .unwrap(),
    );
    assert!(!old.sources().matches(|key| Lookup::Known(&current[&key])));
    let updated =
        CubeNeighborhood::gather(root(), |key| Lookup::Known(current[&key].clone())).unwrap();
    let new = greedy_cubes(&updated, &mut scratch).unwrap();
    assert_eq!(expand(&old), oracle(&input));
    assert_eq!(expand(&new), oracle(&updated));
    assert_ne!(expand(&old), expand(&new));
    assert_eq!(
        input.block([8; 3], &mut input.new_sources()),
        Ok(Some(id(&content, "a")))
    );
    assert!(new.sources().matches(|key| Lookup::Known(&current[&key])));
}

// 根块自然材料完全不参与真实方块的占据或绘制语义。
#[test]
fn natural_materials_do_not_affect_real_block_occupancy_or_draw_semantics() {
    let content = content();
    let natural = content.natural_id("test:natural").unwrap();
    let input = CubeNeighborhood::gather(root(), |key| {
        Lookup::Known(snapshot(
            key,
            &content,
            ChunkData::uniform(VoxelSample {
                natural: NaturalSample::saturated(natural),
                ..VoxelSample::AIR
            }),
        ))
    })
    .unwrap();
    let mesh = greedy_cubes(&input, &mut CubeScratch::default()).unwrap();
    assert!(mesh.quads().is_empty());
    assert_eq!(expand(&mesh), oracle(&input));
}

// 计费覆盖完整持有载荷且复用缓冲不污染旧结果或已知空结果。
#[test]
fn accounting_covers_all_payloads_and_scratch_reuse_preserves_old_and_empty_results() {
    let content = content();
    let data = cells(&[([8; 3], id(&content, "a"))]);
    let input = CubeNeighborhood::gather(root(), |key| {
        Lookup::Known(snapshot(key, &content, data.clone()))
    })
    .unwrap();
    assert_eq!(
        input.payload_bytes(),
        Some(7 * data.memory_usage().total_bytes())
    );
    let mut scratch = CubeScratch::default();
    assert_eq!(scratch.memory_usage().heap_bytes, 0);
    let mesh = greedy_cubes(&input, &mut scratch).unwrap();
    let old = expand(&mesh);
    let warm = scratch.memory_usage();
    assert_eq!(warm.inline_bytes, size_of::<CubeScratch>());
    assert!(warm.heap_bytes >= 32_usize.pow(3) * size_of::<BlockId>());
    assert_eq!(mesh.memory_usage().inline_bytes, size_of::<CubeMesh>());
    assert_eq!(
        mesh.memory_usage().heap_bytes,
        4 * size_of::<usize>()
            + size_of_val(mesh.quads())
            + mesh.sources().memory_usage().total_bytes()
    );
    assert_eq!(mesh.clone().quads(), mesh.quads());
    for block in [BlockId(0), id(&content, "d")] {
        let input = CubeNeighborhood::gather(root(), |key| {
            Lookup::Known(snapshot(key, &content, uniform(block)))
        })
        .unwrap();
        let empty = greedy_cubes(&input, &mut scratch).unwrap();
        assert!(empty.quads().is_empty());
        assert_eq!(empty.sources().len(), 7);
        assert_eq!(scratch.memory_usage(), warm);
    }
    assert_eq!(expand(&mesh), old);
}

fn check_sparse_mixed_material_occupancy_matches_the_naive_unit_face_boundary(
    base: [i32; 3],
    entries: Vec<([u8; 3], usize)>,
) -> proptest::test_runner::TestCaseResult {
    let content = content();
    let blocks = [
        BlockId(0),
        id(&content, "a"),
        id(&content, "b"),
        id(&content, "c"),
        id(&content, "d"),
        id(&content, "e"),
        id(&content, "f"),
    ];
    let occupied: HashMap<[i32; 3], BlockId> = entries
        .into_iter()
        .map(|(offset, material)| {
            (
                std::array::from_fn(|axis| base[axis] + i32::from(offset[axis])),
                blocks[material],
            )
        })
        .collect();
    let input = CubeNeighborhood::gather(root(), |key| {
        let mut data = uniform(BlockId(0)).edit();
        for (&coords, &block) in &occupied {
            let pos = WorldPos::new(root().space(), coords.map(i64::from));
            if ChunkKey::containing(pos) == key {
                data.set_block(ChunkIndex::containing(pos), block);
            }
        }
        Lookup::Known(snapshot(key, &content, data.finish()))
    })
    .unwrap();
    let mesh = greedy_cubes(&input, &mut CubeScratch::default()).unwrap();
    prop_assert_eq!(expand(&mesh), oracle(&input));
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]
    // 任意稀疏异材占据展开后严格等于朴素单位面边界。
    #[test]
    fn sparse_mixed_material_occupancy_matches_the_naive_unit_face_boundary(
        base in prop::array::uniform3(prop::sample::select(vec![-1_i32, 6, 28])),
        entries in prop::collection::vec((prop::array::uniform3(0_u8..5), 0_usize..7), 0..192),
    ) {
        check_sparse_mixed_material_occupancy_matches_the_naive_unit_face_boundary(base, entries)?;
    }
}

// 棋盘满空间与多材料平面洞穴不产生遗漏重复或跨语义矩形。
#[test]
fn dense_checkerboards_and_mixed_material_planes_and_caves_preserve_every_face_semantic() {
    let content = content();
    let mut scratch = CubeScratch::default();
    for fixture in 0..3 {
        let data = ChunkData::from_fn(|index| {
            let [x, y, z] = index.coords();
            let block = match fixture {
                0 if (u16::from(x) + u16::from(y) + u16::from(z)).is_multiple_of(2) => {
                    id(&content, "e")
                }
                1 if y <= 16 && !(10..20).contains(&x) => {
                    id(&content, if x < 16 { "a" } else { "d" })
                }
                2 if x == 0 || y == 0 || z == 0 || x == 31 || y == 31 || z == 31 => {
                    id(&content, if z < 16 { "b" } else { "c" })
                }
                _ => BlockId(0),
            };
            VoxelSample {
                block,
                ..VoxelSample::AIR
            }
        });
        let input = neighborhood(root(), &content, &HashMap::from([(root(), data)]));
        let mesh = greedy_cubes(&input, &mut scratch).unwrap();
        assert_eq!(expand(&mesh), oracle(&input), "密集夹具 {fixture}");
    }
}
