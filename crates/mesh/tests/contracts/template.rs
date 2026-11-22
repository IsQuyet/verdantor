//! Template 盒并集边界、精确部分遮挡与冻结来源的黑盒验证。

#![expect(
    clippy::float_cmp,
    reason = "oracle 使用可精确表示的 1/8 格，面积与平面相等都是严格几何断言"
)]

use std::{
    collections::{BTreeSet, HashMap},
    num::{NonZeroU16, NonZeroU32},
    sync::Arc,
};

use content::{
    BlockState, Coexistence, CompiledContent, ContentChunk, DefinitionBody, DefinitionChange,
    Manifest, PackSource, QuarterTurn, SOURCE_FORMAT_VERSION, ShapeBox, StableName,
    SurfaceParameters, TexturePeriod, TextureSource, compile,
};

use mesh::{
    BlockMesh, BlockNeighborhood, BlockScratch, CubeFace, CubeNeighborhood, CubeScratch, MeshError,
    block_mesh, greedy_cubes,
};

use proptest::prelude::*;
use space::{ChunkKey, SpaceId, WorldPos};
use voxel::{BlockId, ChunkData, ChunkIndex, Lookup, VoxelSample};
use world_state::{
    ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, GenerationId, RunEpoch, StateError,
    WorldId, WorldRun,
};

use super::fixtures::{Placed, TURNS, part, root};

const NORMALS: [[i32; 3]; 6] = [
    [-1, 0, 0],
    [1, 0, 0],
    [0, -1, 0],
    [0, 1, 0],
    [0, 0, -1],
    [0, 0, 1],
];

type TinyFace = ([i32; 3], [i32; 3], usize, u32, u16);

fn run() -> WorldRun {
    WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(51)),
        epoch: RunEpoch::FIRST,
    }
}

fn period() -> TexturePeriod {
    TexturePeriod {
        cells: NonZeroU32::new(3).unwrap(),
        repeats: NonZeroU16::new(2).unwrap(),
    }
}

fn raw_boxes(kind: &str) -> Vec<ShapeBox> {
    match kind {
        "cube" => vec![part([0.0; 3], [1.0; 3])],
        "step" => vec![
            part([0.0; 3], [1.0, 0.5, 1.0]),
            part([0.5, 0.5, 0.0], [1.0; 3]),
        ],
        "wall" => vec![part([0.375, 0.0, 0.0], [0.625, 1.0, 1.0])],
        "window" => vec![
            part([0.0; 3], [1.0, 0.25, 1.0]),
            part([0.0, 0.75, 0.0], [1.0; 3]),
            part([0.0; 3], [1.0, 1.0, 0.25]),
            part([0.0, 0.0, 0.75], [1.0; 3]),
        ],
        "overlap" => vec![
            part([0.0; 3], [0.75, 1.0, 1.0]),
            part([0.25, 0.0, 0.0], [1.0; 3]),
        ],
        "slab" => vec![part([0.0; 3], [1.0, 0.5, 1.0])],
        "precision" => vec![part([0.0; 3], [f64::EPSILON / 64.0, 1.0, 1.0])],
        _ => panic!("未知测试形状"),
    }
}

fn content() -> Arc<CompiledContent> {
    let define = |id: String, definition| DefinitionChange::Define { id, definition };
    let defaults = SurfaceParameters::default();
    let mut definitions = vec![define(
        "test:paint".into(),
        DefinitionBody::Texture {
            source: TextureSource::Solid {
                size: [1, 1],
                color: [128, 64, 32, 255],
            },
        },
    )];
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
    let faces = || std::array::from_fn(|face| format!("test:surface_{face}"));
    definitions.push(define(
        "test:cube".into(),
        DefinitionBody::Cube {
            faces: faces(),
            period: period(),
        },
    ));
    for kind in ["step", "wall", "window", "overlap", "slab", "precision"] {
        definitions.push(define(
            format!("test:{kind}_shape"),
            DefinitionBody::Shape {
                boxes: raw_boxes(kind),
            },
        ));
        definitions.push(define(
            format!("test:{kind}"),
            DefinitionBody::Template {
                shape: format!("test:{kind}_shape"),
                faces: faces(),
                period: period(),
                rotations: if kind == "precision" {
                    vec![QuarterTurn::R0]
                } else {
                    TURNS.to_vec()
                },
                coexistence: Coexistence {
                    natural: true,
                    liquid: true,
                },
            },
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

fn content_with_complex_contact_cover() -> Arc<CompiledContent> {
    let mut boxes = Vec::new();
    for z in 0_u32..4 {
        for y in 0_u32..4 {
            boxes.push(part(
                [0.0, f64::from(y) / 4.0, f64::from(z) / 4.0],
                [
                    if (y + z) % 2 == 0 { 0.5 } else { 1.0 },
                    f64::from(y + 1) / 4.0,
                    f64::from(z + 1) / 4.0,
                ],
            ));
        }
    }
    let defaults = SurfaceParameters::default();
    let define = |id: &str, definition| DefinitionChange::Define {
        id: id.into(),
        definition,
    };
    Arc::new(
        compile(&[PackSource {
            manifest: Manifest {
                format_version: SOURCE_FORMAT_VERSION,
                id: "test".into(),
                dependencies: vec![],
            },
            definitions: vec![
                define(
                    "test:paint",
                    DefinitionBody::Texture {
                        source: TextureSource::Solid {
                            size: [1, 1],
                            color: [128, 64, 32, 255],
                        },
                    },
                ),
                define(
                    "test:surface",
                    DefinitionBody::Surface {
                        albedo: "test:paint".into(),
                        tint: defaults.tint(),
                        roughness: defaults.roughness(),
                        metallic: defaults.metallic(),
                    },
                ),
                define(
                    "test:cube",
                    DefinitionBody::Cube {
                        faces: ["test:surface"; 6].map(str::to_owned),
                        period: period(),
                    },
                ),
                define("test:cover", DefinitionBody::Shape { boxes }),
                define(
                    "test:complex",
                    DefinitionBody::Template {
                        shape: "test:cover".into(),
                        faces: ["test:surface"; 6].map(str::to_owned),
                        period: period(),
                        rotations: vec![QuarterTurn::R0],
                        coexistence: Coexistence {
                            natural: true,
                            liquid: true,
                        },
                    },
                ),
            ],
        }])
        .unwrap(),
    )
}

fn id(content: &CompiledContent, placed: Placed) -> BlockId {
    content
        .block_state_id(&BlockState {
            kind: StableName::new(format!("test:{}", placed.kind)).unwrap(),
            rotation: placed.turn,
        })
        .unwrap()
}

fn snapshot(key: ChunkKey, content: &Arc<CompiledContent>, data: ChunkData) -> ChunkSnapshot {
    ChunkSnapshot::baseline(
        run(),
        key,
        GenerationId::from_hash(blake3::hash(b"template-test")),
        ContentChunk::new(Arc::clone(content), data).unwrap(),
    )
}

fn data(content: &CompiledContent, placed: &[Placed], offset: [i64; 3]) -> ChunkData {
    let mut data = ChunkData::uniform(VoxelSample::AIR).edit();
    for &placed in placed {
        let local = std::array::from_fn(|axis| i64::from(placed.cell[axis]) - 32 * offset[axis]);
        if local.into_iter().all(|value| (0..32).contains(&value)) {
            let index =
                ChunkIndex::from_coords(local.map(|value| u8::try_from(value).unwrap())).unwrap();
            data.set_block(index, id(content, placed));
        }
    }
    data.finish()
}

fn neighborhood(
    key: ChunkKey,
    content: &Arc<CompiledContent>,
    placed: &[Placed],
) -> BlockNeighborhood {
    BlockNeighborhood::gather(key, |requested| {
        let offset = std::array::from_fn(|axis| requested.coords()[axis] - key.coords()[axis]);
        Lookup::Known(snapshot(requested, content, data(content, placed, offset)))
    })
    .unwrap()
}

fn turns(turn: QuarterTurn) -> usize {
    match turn {
        QuarterTurn::R0 => 0,
        QuarterTurn::R90 => 1,
        QuarterTurn::R180 => 2,
        QuarterTurn::R270 => 3,
    }
}

// oracle 独立把原始盒填入 1/8 格实体，旋转与边界都不读取编译后的 patch 或网格。
fn oracle(content: &CompiledContent, placed: &[Placed]) -> BTreeSet<TinyFace> {
    let mut occupied: HashMap<[i32; 3], [usize; 6]> = HashMap::new();
    for &placed in placed {
        let mut faces = [0_usize; 6];
        for (source, mut normal) in NORMALS.into_iter().enumerate() {
            for _ in 0..turns(placed.turn) {
                normal = [normal[2], normal[1], -normal[0]];
            }
            let world = NORMALS.iter().position(|&value| value == normal).unwrap();
            faces[world] = content
                .surface_id(&format!("test:surface_{source}"))
                .unwrap()
                .index();
        }
        for part in raw_boxes(placed.kind) {
            let min = part.min.map(eighth);
            let max = part.max.map(eighth);
            for z in min[2]..max[2] {
                for y in min[1]..max[1] {
                    for x in min[0]..max[0] {
                        let mut at = [x, y, z];
                        for _ in 0..turns(placed.turn) {
                            at = [at[2], at[1], 7 - at[0]];
                        }
                        let global = std::array::from_fn(|axis| 8 * placed.cell[axis] + at[axis]);
                        occupied.insert(global, faces);
                    }
                }
            }
        }
    }
    let mut result = BTreeSet::new();
    for (&cell, faces) in &occupied {
        if cell.into_iter().any(|value| !(0..256).contains(&value)) {
            continue;
        }
        for (slot, normal) in NORMALS.into_iter().enumerate() {
            let neighbor = std::array::from_fn(|axis| cell[axis] + normal[axis]);
            if !occupied.contains_key(&neighbor) {
                let corner = std::array::from_fn(|axis| cell[axis] + i32::from(normal[axis] > 0));
                result.insert((corner, normal, faces[slot], 3, 2));
            }
        }
    }
    result
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "测试先验证坐标是有限且可精确表示的 1/8 格"
)]
fn eighth(value: f64) -> i32 {
    let scaled = value * 8.0;
    assert!(scaled.is_finite() && (-8.0..=264.0).contains(&scaled));
    assert_eq!(scaled, scaled.round());
    scaled as i32
}

fn expand(mesh: &BlockMesh) -> BTreeSet<TinyFace> {
    let mut result = BTreeSet::new();
    for quad in mesh.quads() {
        let origin = quad.origin().map(eighth);
        let [width, height] = quad.size().map(eighth);
        let [u, v] = quad.axes();
        let normal = quad.face().normal();
        assert!(origin.into_iter().all(|value| (0..=256).contains(&value)));
        assert!(width > 0 && height > 0);
        assert_eq!(normal[u], 0);
        assert_eq!(normal[v], 0);
        let mut u_vector = [0; 3];
        let mut v_vector = [0; 3];
        u_vector[u] = 1;
        v_vector[v] = 1;
        let cross = [
            u_vector[1] * v_vector[2] - u_vector[2] * v_vector[1],
            u_vector[2] * v_vector[0] - u_vector[0] * v_vector[2],
            u_vector[0] * v_vector[1] - u_vector[1] * v_vector[0],
        ];
        assert_eq!(cross, normal);
        for dv in 0..height {
            for du in 0..width {
                let mut at = origin;
                at[u] += du;
                at[v] += dv;
                assert!(
                    result.insert((
                        at,
                        normal,
                        quad.surface().index(),
                        quad.period().cells.get(),
                        quad.period().repeats.get(),
                    )),
                    "同一有向细分面被重复输出"
                );
            }
        }
    }
    result
}

fn area(mesh: &BlockMesh, face: CubeFace, plane: f64) -> f64 {
    let axis = NORMALS[usize::from(face as u8)]
        .iter()
        .position(|&value| value != 0)
        .unwrap();
    mesh.quads()
        .iter()
        .filter(|quad| quad.face() == face && quad.origin()[axis] == plane)
        .map(|quad| quad.size()[0] * quad.size()[1])
        .sum()
}

// 四种旋转台阶的实体边界表面与绕序符合独立oracle。
#[test]
fn rotated_steps_match_the_independent_solid_boundary_surface_and_winding_oracle() {
    let content = content();
    for turn in TURNS {
        let placed = [Placed {
            cell: [8; 3],
            kind: "step",
            turn,
        }];
        let input = neighborhood(root(), &content, &placed);
        let mesh = block_mesh(&input, &mut BlockScratch::new(), usize::MAX, usize::MAX).unwrap();
        assert_eq!(expand(&mesh), oracle(&content, &placed), "旋转 {turn:?}");
    }
}

// cube与台阶和薄墙只减去实际接触覆盖。
#[test]
fn cubes_steps_and_thin_walls_remove_only_actual_contact_coverage() {
    let content = content();
    for (kind, cell, turn) in [
        ("step", [9, 8, 8], QuarterTurn::R0),
        ("step", [9, 8, 8], QuarterTurn::R90),
        ("wall", [8, 8, 9], QuarterTurn::R0),
        ("wall", [9, 8, 8], QuarterTurn::R0),
    ] {
        let placed = [Placed::new([8; 3], "cube"), Placed { cell, kind, turn }];
        let input = neighborhood(root(), &content, &placed);
        let mesh =
            block_mesh(&input, &mut BlockScratch::default(), usize::MAX, usize::MAX).unwrap();
        assert_eq!(
            expand(&mesh),
            oracle(&content, &placed),
            "接触形状 {kind} {turn:?}"
        );
    }
}

// 窗框不会把cube接触面开口填满或错误整面剔除。
#[test]
fn window_openings_do_not_fill_or_cull_entire_cube_contact_faces() {
    let content = content();
    let placed = [
        Placed::new([8; 3], "cube"),
        Placed::new([9, 8, 8], "window"),
    ];
    let input = neighborhood(root(), &content, &placed);
    let mesh = block_mesh(&input, &mut BlockScratch::default(), usize::MAX, usize::MAX).unwrap();
    assert_eq!(expand(&mesh), oracle(&content, &placed));
    assert_eq!(area(&mesh, CubeFace::PositiveX, 9.0), 0.25);
    assert_eq!(area(&mesh, CubeFace::NegativeX, 9.0), 0.0);
}

// template之间保留未覆盖面和格内台阶面。
#[test]
fn template_contacts_preserve_uncovered_faces_and_internal_step_surfaces() {
    let content = content();
    for other in ["step", "window", "wall", "slab", "cube"] {
        let placed = [Placed::new([8; 3], "step"), Placed::new([9, 8, 8], other)];
        let mesh = block_mesh(
            &neighborhood(root(), &content, &placed),
            &mut BlockScratch::default(),
            usize::MAX,
            usize::MAX,
        )
        .unwrap();
        assert_eq!(
            expand(&mesh),
            oracle(&content, &placed),
            "Template 接触 {other}"
        );
    }
    let placed = [Placed::new([8; 3], "slab"), Placed::new([8, 9, 8], "cube")];
    let mesh = block_mesh(
        &neighborhood(root(), &content, &placed),
        &mut BlockScratch::default(),
        usize::MAX,
        usize::MAX,
    )
    .unwrap();
    assert_eq!(area(&mesh, CubeFace::PositiveY, 8.5), 1.0);
    assert_eq!(expand(&mesh), oracle(&content, &placed));
}

// 重叠组件的并集不输出盒内相接或重叠面。
#[test]
fn overlapping_parts_do_not_emit_internal_contact_or_overlap_faces() {
    let content = content();
    let placed = [Placed::new([8; 3], "overlap")];
    let mesh = block_mesh(
        &neighborhood(root(), &content, &placed),
        &mut BlockScratch::default(),
        usize::MAX,
        usize::MAX,
    )
    .unwrap();
    assert_eq!(expand(&mesh), oracle(&content, &placed));
    assert_eq!(
        mesh.quads()
            .iter()
            .map(|quad| quad.size()[0] * quad.size()[1])
            .sum::<f64>(),
        6.0
    );
}

// 合并cube大面跨多个部分遮挡仍精确且不重复。
#[test]
fn merged_cube_faces_preserve_exact_nonduplicated_partial_occlusion() {
    let content = content();
    let mut placed = Vec::new();
    for z in 7..11 {
        for y in 7..11 {
            placed.push(Placed::new([8, y, z], "cube"));
            if (y + z) % 2 == 0 {
                placed.push(Placed::new([9, y, z], "window"));
            } else {
                placed.push(Placed::new([9, y, z], "slab"));
            }
        }
    }
    let mesh = block_mesh(
        &neighborhood(root(), &content, &placed),
        &mut BlockScratch::default(),
        usize::MAX,
        usize::MAX,
    )
    .unwrap();
    assert_eq!(expand(&mesh), oracle(&content, &placed));
}

// 六向跨chunk部分遮挡只输出根块所有者。
#[test]
fn partial_occlusion_across_all_chunk_faces_publishes_only_root_owned_geometry() {
    let content = content();
    for normal in NORMALS {
        let axis = normal.iter().position(|&value| value != 0).unwrap();
        let mut here = [8; 3];
        here[axis] = if normal[axis] > 0 { 31 } else { 0 };
        let there = std::array::from_fn(|axis| here[axis] + normal[axis]);
        let placed = [Placed::new(here, "window"), Placed::new(there, "step")];
        let input = neighborhood(root(), &content, &placed);
        let mesh =
            block_mesh(&input, &mut BlockScratch::default(), usize::MAX, usize::MAX).unwrap();
        assert_eq!(mesh.key(), root());
        assert_eq!(
            expand(&mesh),
            oracle(&content, &placed),
            "跨块方向 {normal:?}"
        );
    }
}

// 完整邻域只查询一次并冻结全部27块且支持corner实际形状。
#[test]
fn full_neighborhoods_freeze_all_27_chunks_once_and_expose_real_corner_shapes() {
    let content = content();
    let placed = Placed::new([0; 3], "step");
    let mut calls = HashMap::new();
    let mut expected_payload = 0_usize;
    let input = BlockNeighborhood::gather(root(), |key| {
        *calls.entry(key).or_insert(0) += 1;
        let data = ChunkData::uniform(VoxelSample {
            block: id(&content, placed),
            ..VoxelSample::AIR
        });
        expected_payload += data.memory_usage().total_bytes();
        Lookup::Known(snapshot(key, &content, data))
    })
    .unwrap();
    assert_eq!(calls.len(), 27);
    assert!(calls.values().all(|&count| count == 1));
    assert!(input.new_sources().is_empty());
    assert_eq!(input.payload_bytes(), Some(expected_payload));
    for index in [[-1; 3], [32; 3], [-1, 32, 0], [0, -1, 32], [32, 0, -1]] {
        assert_eq!(
            input.block(index, &mut input.new_sources()),
            Ok(Some(id(&content, placed)))
        );
        assert_eq!(
            input
                .shape_boxes(index, &mut input.new_sources())
                .unwrap()
                .unwrap(),
            content.block_shape(id(&content, placed)).unwrap().boxes()
        );
    }
    for index in [[-2, 0, 0], [0, 33, 0], [i32::MAX; 3]] {
        assert_eq!(
            input.block(index, &mut input.new_sources()),
            Err(MeshError::OutsideStencil { index })
        );
    }
}

// 面邻域保持七块合同且未绑定corner不是空气。
#[test]
fn face_neighborhoods_keep_seven_dependencies_and_do_not_treat_unbound_corners_as_air() {
    let content = content();
    let placed = [Placed::new([8; 3], "window")];
    let mut calls = 0;
    let input = BlockNeighborhood::gather_faces(root(), |key| {
        calls += 1;
        assert!(key.coords().into_iter().map(i64::abs).sum::<i64>() <= 1);
        Lookup::Known(snapshot(
            key,
            &content,
            data(&content, &placed, key.coords()),
        ))
    })
    .unwrap();
    assert_eq!(calls, 7);
    assert!(input.new_sources().is_empty());
    assert!(matches!(
        input.block([-1; 3], &mut input.new_sources()),
        Err(MeshError::MissingChunk { .. })
    ));
    let mesh = block_mesh(&input, &mut BlockScratch::default(), usize::MAX, usize::MAX).unwrap();
    assert_eq!(expand(&mesh), oracle(&content, &placed));
    assert_eq!(mesh.sources().len(), 7);
}

// 合法根块及全部26邻居缺失都拒绝即使根块是空气。
#[test]
fn air_roots_still_reject_missing_roots_and_every_legal_neighbor() {
    let content = content();
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let missing = root().checked_offset([dx, dy, dz]).unwrap();
                let result = BlockNeighborhood::gather(root(), |key| {
                    if key == missing {
                        Lookup::NotResident
                    } else {
                        Lookup::Known(snapshot(
                            key,
                            &content,
                            ChunkData::uniform(VoxelSample::AIR),
                        ))
                    }
                });
                assert!(matches!(result, Err(MeshError::MissingChunk { key }) if key == missing));
            }
        }
    }
}

// 对角来源的错区域运行和内容都拒绝。
#[test]
fn wrong_chunks_runs_and_content_in_corner_sources_are_rejected() {
    let content = content();
    let corner = root().checked_offset([-1; 3]).unwrap();
    let baseline = snapshot(corner, &content, ChunkData::uniform(VoxelSample::AIR));
    for (alternative, expected) in [
        (
            snapshot(root(), &content, ChunkData::uniform(VoxelSample::AIR)),
            MeshError::WrongChunk {
                expected: corner,
                actual: root(),
            },
        ),
        (
            ChunkSnapshot::baseline(
                WorldRun {
                    epoch: run().epoch.next().unwrap(),
                    ..run()
                },
                corner,
                baseline.generation(),
                baseline.data().clone(),
            ),
            MeshError::Source {
                key: corner,
                error: StateError::RunMismatch,
            },
        ),
        (
            snapshot(
                corner,
                &Arc::new(compile(&[]).unwrap()),
                ChunkData::uniform(VoxelSample::AIR),
            ),
            MeshError::Source {
                key: corner,
                error: StateError::ContentMismatch,
            },
        ),
    ] {
        let result = BlockNeighborhood::gather(root(), |key| {
            Lookup::Known(if key == corner {
                alternative.clone()
            } else {
                snapshot(key, &content, ChunkData::uniform(VoxelSample::AIR))
            })
        });
        assert!(matches!(result, Err(error) if error == expected));
    }
}

// 世界边界不伪造邻居且template边界保持开放。
#[test]
fn world_boundaries_do_not_fabricate_neighbors_and_keep_template_faces_open() {
    let content = content();
    for coords in [[i64::MIN; 3], [i64::MAX; 3], [i64::MIN, 0, i64::MAX]] {
        let key = ChunkKey::containing(WorldPos::new(SpaceId(1), coords));
        let mut cell = [8; 3];

        for axis in 0..3 {
            if coords[axis] != 0 {
                cell[axis] = if coords[axis] == i64::MIN { 0 } else { 31 };
            }
        }
        let placed = [Placed::new(cell, "window")];
        let input = neighborhood(key, &content, &placed);
        assert!(input.new_sources().is_empty());
        for axis in 0..3 {
            if coords[axis] == 0 {
                continue;
            }
            let mut index = [8; 3];
            index[axis] = if coords[axis] == i64::MIN { -1 } else { 32 };
            assert_eq!(input.block(index, &mut input.new_sources()), Ok(None));
            assert!(
                input
                    .shape_boxes(index, &mut input.new_sources())
                    .unwrap()
                    .is_none()
            );
        }
        let mesh =
            block_mesh(&input, &mut BlockScratch::default(), usize::MAX, usize::MAX).unwrap();
        assert_eq!(expand(&mesh), oracle(&content, &placed));
    }
}

// 完整邻域冻结不等于实读，对角未读方块变化不使结果失效。
#[test]
fn frozen_sources_ignore_unread_diagonal_block_changes() {
    let content = content();
    let placed = [Placed::new([8; 3], "step")];
    let mut current = HashMap::new();
    let input = BlockNeighborhood::gather(root(), |key| {
        let snapshot = snapshot(key, &content, data(&content, &placed, key.coords()));
        current.insert(key, snapshot.clone());
        Lookup::Known(snapshot)
    })
    .unwrap();
    let mut scratch = BlockScratch::default();
    let old = block_mesh(&input, &mut scratch, usize::MAX, usize::MAX).unwrap();
    let corner = root().checked_offset([1; 3]).unwrap();
    let baseline = current[&corner].clone();
    let changed = |versions| {
        ChunkSnapshot::new(
            corner,
            baseline.generation(),
            baseline.data().clone(),
            versions,
            CommitPoint::new(run(), CommitSeq::new(1)),
            super::fixtures::column_changes(versions),
        )
        .unwrap()
    };
    current.insert(
        corner,
        changed([
            ColumnVersion::from_commit(CommitSeq::new(1)),
            ColumnVersion::BASELINE,
            ColumnVersion::from_commit(CommitSeq::new(1)),
        ]),
    );
    assert!(old.sources().matches(|key| Lookup::Known(&current[&key])));
    current.insert(
        corner,
        changed([
            ColumnVersion::BASELINE,
            ColumnVersion::from_commit(CommitSeq::new(1)),
            ColumnVersion::BASELINE,
        ]),
    );
    assert!(old.sources().matches(|key| Lookup::Known(&current[&key])));
    current.insert(
        root(),
        snapshot(root(), &content, ChunkData::uniform(VoxelSample::AIR)),
    );
    let again = block_mesh(&input, &mut scratch, usize::MAX, usize::MAX).unwrap();
    assert_eq!(again.quads(), old.quads());
    assert_eq!(expand(&again), oracle(&content, &placed));
}

// 输出预算包含完整共享载荷和来源且精确边界可交付。
#[test]
fn output_budgets_include_all_shared_payloads_and_sources_and_accept_exact_limits() {
    let content = content();
    let placed = [
        Placed::new([8; 3], "cube"),
        Placed::new([9, 8, 8], "window"),
    ];
    let input = neighborhood(root(), &content, &placed);
    let mut scratch = BlockScratch::default();
    let mesh = block_mesh(&input, &mut scratch, usize::MAX, usize::MAX).unwrap();
    let required = mesh.memory_usage().total_bytes();
    assert!(required > std::mem::size_of_val(mesh.quads()));
    assert_eq!(
        block_mesh(&input, &mut scratch, required - 1, usize::MAX).unwrap_err(),
        MeshError::OutputBytes {
            required,
            limit: required - 1
        },
    );
    let exact = block_mesh(&input, &mut scratch, required, usize::MAX).unwrap();
    assert_eq!(exact.quads(), mesh.quads());
    assert_eq!(exact.memory_usage().total_bytes(), required);
    assert!(
        matches!(block_mesh(&input, &mut scratch, 0, usize::MAX), Err(MeshError::OutputBytes { required, limit: 0 }) if required > 0)
    );
    assert_eq!(expand(&mesh), oracle(&content, &placed));
}

// 空结果保留来源并且固定载荷同样受预算约束。
#[test]
fn empty_results_keep_sources_and_fixed_payloads_still_obey_output_budgets() {
    let content = content();
    let input = neighborhood(root(), &content, &[]);
    let mut scratch = BlockScratch::default();
    let mesh = block_mesh(&input, &mut scratch, usize::MAX, usize::MAX).unwrap();
    assert!(mesh.quads().is_empty());
    assert_eq!(mesh.sources().len(), 7);
    let required = mesh.memory_usage().total_bytes();
    assert_eq!(
        block_mesh(&input, &mut scratch, required - 1, usize::MAX).unwrap_err(),
        MeshError::OutputBytes {
            required,
            limit: required - 1
        }
    );
    assert_eq!(
        block_mesh(&input, &mut scratch, required, usize::MAX)
            .unwrap()
            .memory_usage()
            .total_bytes(),
        required
    );
}

// 完全遮挡的实体零输出仍保留完整来源、精确输出费与独立工作预算。
#[test]
fn fully_occluded_cubes_keep_empty_payload_sources_and_budget_checks() {
    let content = content();
    let block = content.block_id("test:cube").unwrap();
    let input = BlockNeighborhood::gather_faces(root(), |key| {
        Lookup::Known(snapshot(
            key,
            &content,
            ChunkData::uniform(VoxelSample {
                block,
                ..VoxelSample::AIR
            }),
        ))
    })
    .unwrap();
    let mut scratch = BlockScratch::default();
    let mesh = block_mesh(&input, &mut scratch, usize::MAX, usize::MAX).unwrap();
    assert!(mesh.quads().is_empty());
    assert_eq!(mesh.sources().len(), 7);
    let required = mesh.memory_usage().total_bytes();
    assert_eq!(
        block_mesh(&input, &mut scratch, required - 1, usize::MAX).unwrap_err(),
        MeshError::OutputBytes {
            required,
            limit: required - 1
        }
    );
    let exact = block_mesh(&input, &mut scratch, required, usize::MAX).unwrap();
    assert_eq!(exact.quads(), mesh.quads());
    assert_eq!(exact.memory_usage().total_bytes(), required);
    let retained = scratch.memory_usage().total_bytes();
    assert_eq!(
        block_mesh(&input, &mut scratch, required, retained - 1).unwrap_err(),
        MeshError::ScratchBytes {
            required: retained,
            limit: retained - 1
        }
    );
}

// 工作预算在分配固定cube缓冲前检查。
#[test]
fn scratch_budgets_are_checked_before_allocating_fixed_cube_buffers() {
    let content = content();
    let input = neighborhood(root(), &content, &[]);
    let mut scratch = BlockScratch::default();
    let limit = scratch.memory_usage().total_bytes();
    let result = block_mesh(&input, &mut scratch, usize::MAX, limit);
    assert!(
        matches!(result, Err(MeshError::ScratchBytes { required, limit: actual })
        if required > limit && actual == limit)
    );
    assert_eq!(scratch.memory_usage().total_bytes(), limit);
}

// 零输出复杂接触覆盖不能绕过独立工作预算且可完整重试。
#[test]
fn zero_output_complex_contacts_obey_scratch_budgets_and_can_retry_completely() {
    let content = content_with_complex_contact_cover();
    let cube = content.block_id("test:cube").unwrap();
    let complex = content.block_id("test:complex").unwrap();
    assert!(content.block_shape(complex).unwrap().boxes().len() >= 8);
    let neighbor = root().checked_offset([1, 0, 0]).unwrap();
    let input = BlockNeighborhood::gather_faces(root(), |key| {
        let block = if key == neighbor { complex } else { cube };
        Lookup::Known(snapshot(
            key,
            &content,
            ChunkData::uniform(VoxelSample {
                block,
                ..VoxelSample::AIR
            }),
        ))
    })
    .unwrap();
    let empty = BlockNeighborhood::gather_faces(root(), |key| {
        Lookup::Known(snapshot(
            key,
            &content,
            ChunkData::uniform(VoxelSample::AIR),
        ))
    })
    .unwrap();
    let mut baseline = BlockScratch::default();
    block_mesh(&empty, &mut baseline, usize::MAX, usize::MAX).unwrap();
    let output_limit = block_mesh(&input, &mut BlockScratch::default(), usize::MAX, usize::MAX)
        .unwrap()
        .memory_usage()
        .total_bytes();
    let scratch_limit = baseline.memory_usage().total_bytes() + 1024;
    let mut scratch = BlockScratch::default();
    let result = block_mesh(&input, &mut scratch, output_limit, scratch_limit);
    assert!(
        matches!(result, Err(MeshError::ScratchBytes { required, limit })
        if required > scratch_limit && limit == scratch_limit)
    );
    assert!(scratch.memory_usage().total_bytes() <= scratch_limit);

    // 32² 个相邻格反复使用同一复杂形状，接触平面完全覆盖，正确最终输出是空。
    let work_limit = 32 * 1024 * 1024;
    let complete = block_mesh(&input, &mut scratch, output_limit, work_limit).unwrap();
    assert!(complete.quads().is_empty());
    assert_eq!(complete.memory_usage().total_bytes(), output_limit);
    assert!(scratch.memory_usage().total_bytes() > scratch_limit);
    assert!(scratch.memory_usage().total_bytes() <= work_limit);
    assert_eq!(complete.sources().len(), 7);

    let retained = scratch.memory_usage().total_bytes();
    assert_eq!(
        block_mesh(&empty, &mut scratch, output_limit, retained - 1).unwrap_err(),
        MeshError::ScratchBytes {
            required: retained,
            limit: retained - 1
        },
    );
    assert_eq!(scratch.memory_usage().total_bytes(), retained);
}

// 格内合法但根块坐标下退化的薄片明确拒绝。
#[test]
fn locally_valid_thin_fragments_degenerate_at_root_coordinates_are_rejected() {
    let content = content();
    let placed = [Placed::new([8; 3], "precision")];
    let input = neighborhood(root(), &content, &placed);
    assert_eq!(
        block_mesh(&input, &mut BlockScratch::default(), usize::MAX, usize::MAX).unwrap_err(),
        MeshError::InvalidBlockGeometry {
            block: id(&content, placed[0])
        },
    );
}

fn check_random_shapes_rotations_and_neighbor_combinations_match_the_independent_solid_boundary_oracle(
    blocks: &[(u8, usize)],
) -> proptest::test_runner::TestCaseResult {
    let content = content();
    let mut placed = Vec::new();
    for (index, &(kind, turn)) in blocks.iter().enumerate() {
        if kind == 0 {
            continue;
        }
        let kind = ["cube", "step", "wall", "window", "overlap", "slab"][usize::from(kind - 1)];
        let x = i32::try_from(index % 3).unwrap();
        let y = i32::try_from((index / 3) % 3).unwrap();
        let z = i32::try_from(index / 9).unwrap();
        placed.push(Placed {
            cell: [30 + x, 30 + y, 30 + z],
            kind,
            turn: if kind == "cube" {
                QuarterTurn::R0
            } else {
                TURNS[turn]
            },
        });
    }
    let input = neighborhood(root(), &content, &placed);
    let mesh = block_mesh(&input, &mut BlockScratch::default(), usize::MAX, usize::MAX).unwrap();
    prop_assert_eq!(expand(&mesh), oracle(&content, &placed));
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]
    // 随机形状朝向与邻格组合符合独立实体边界oracle。
    #[test]
    fn random_shapes_rotations_and_neighbor_combinations_match_the_independent_solid_boundary_oracle(
        blocks in prop::collection::vec((0_u8..7, 0_usize..4), 27),
    ) {
        check_random_shapes_rotations_and_neighbor_combinations_match_the_independent_solid_boundary_oracle(&blocks)?;
    }
}

// 空证明与原逐格 Cube 路径的 Chunk/Brick 读集一致，涵盖未整理空气及开放世界边界。
#[test]
fn air_proof_preserves_reference_brick_dependencies_and_uncompacted_air() {
    let content = content();
    let cube = content.block_id("test:cube").unwrap();
    for (key, uncompacted) in [
        (root(), false),
        (root(), true),
        (
            ChunkKey::containing(WorldPos::new(SpaceId(1), [i64::MIN; 3])),
            false,
        ),
        (
            ChunkKey::containing(WorldPos::new(SpaceId(1), [i64::MAX; 3])),
            true,
        ),
    ] {
        let mut snapshots = HashMap::new();
        let mut air = ChunkData::uniform(VoxelSample::AIR);
        if uncompacted {
            let mut editor = air.edit();
            for position in voxel::BrickPosition::all() {
                let index =
                    ChunkIndex::from_brick(position, voxel::BrickIndex::all().next().unwrap());
                editor.set_block(index, cube);
                editor.set_block(index, BlockId(0));
            }
            air = editor.finish();
            assert!(matches!(
                air.block_brick(voxel::BrickPosition::all().next().unwrap()),
                voxel::BrickView::Mixed(_)
            ));
        }
        let blocks = BlockNeighborhood::gather(key, |requested| {
            let snapshot = snapshot(requested, &content, air.clone());
            snapshots.insert(requested, snapshot.clone());
            Lookup::Known(snapshot)
        })
        .unwrap();
        let cubes = CubeNeighborhood::gather(key, |requested| {
            Lookup::Known(snapshots[&requested].clone())
        })
        .unwrap();
        let reference = greedy_cubes(&cubes, &mut CubeScratch::default()).unwrap();
        let result = block_mesh(
            &blocks,
            &mut BlockScratch::default(),
            usize::MAX,
            usize::MAX,
        )
        .unwrap();
        assert!(result.quads().is_empty());
        assert!(reference.quads().is_empty());
        assert_eq!(result.sources().len(), reference.sources().len());
        assert_eq!(
            result.sources().memory_usage(),
            reference.sources().memory_usage()
        );
        for (&changed_key, baseline) in &snapshots {
            for position in voxel::BrickPosition::all() {
                let sequence = CommitSeq::new(1);
                let mut edited = baseline.data().data().edit();
                edited.set_block(
                    ChunkIndex::from_brick(position, voxel::BrickIndex::all().next().unwrap()),
                    cube,
                );
                let changed = ChunkSnapshot::new(
                    changed_key,
                    baseline.generation(),
                    ContentChunk::new(Arc::clone(&content), edited.finish()).unwrap(),
                    [
                        ColumnVersion::BASELINE,
                        ColumnVersion::from_commit(sequence),
                        ColumnVersion::BASELINE,
                    ],
                    CommitPoint::new(run(), sequence),
                    baseline
                        .brick_changes()
                        .advanced(sequence, [0, 1 << position.linear(), 0])
                        .unwrap(),
                )
                .unwrap();
                let lookup = |requested| {
                    Lookup::Known(if requested == changed_key {
                        &changed
                    } else {
                        &snapshots[&requested]
                    })
                };
                assert_eq!(
                    result.sources().matches(lookup),
                    reference.sources().matches(lookup),
                    "{key:?} changed={changed_key:?}/{position:?} uncompacted={uncompacted}"
                );
            }
        }
    }
}

// 面层 Brick 的未采样内部实体使证明回退，同时保留原空结果与同一精确来源。
#[test]
fn solid_inside_neighbor_face_brick_falls_back_without_expanding_dependencies() {
    let content = content();
    let neighbor = root().checked_offset([1, 0, 0]).unwrap();
    let placed = [Placed::new([33, 2, 2], "cube")];
    let blocks = neighborhood(root(), &content, &placed);
    let cubes = CubeNeighborhood::gather(root(), |key| {
        Lookup::Known(snapshot(
            key,
            &content,
            data(&content, &placed, key.coords()),
        ))
    })
    .unwrap();
    let reference = greedy_cubes(&cubes, &mut CubeScratch::default()).unwrap();
    let result = block_mesh(
        &blocks,
        &mut BlockScratch::default(),
        usize::MAX,
        usize::MAX,
    )
    .unwrap();
    assert!(result.quads().is_empty());
    assert!(reference.quads().is_empty());
    assert_eq!(result.sources().len(), 7);
    assert_eq!(
        result.sources().memory_usage(),
        reference.sources().memory_usage()
    );
    let baseline = snapshot(
        neighbor,
        &content,
        data(&content, &placed, neighbor.coords()),
    );
    for (coords, expected) in [([0, 0, 0], false), ([1, 0, 0], true)] {
        let position = voxel::BrickPosition::from_coords(coords).unwrap();
        let sequence = CommitSeq::new(1);
        let changed = ChunkSnapshot::new(
            neighbor,
            baseline.generation(),
            baseline.data().clone(),
            [
                ColumnVersion::BASELINE,
                ColumnVersion::from_commit(sequence),
                ColumnVersion::BASELINE,
            ],
            CommitPoint::new(run(), sequence),
            baseline
                .brick_changes()
                .advanced(sequence, [0, 1 << position.linear(), 0])
                .unwrap(),
        )
        .unwrap();
        let mut current = HashMap::new();
        BlockNeighborhood::gather(root(), |key| {
            let snapshot = if key == neighbor {
                changed.clone()
            } else {
                snapshot(key, &content, data(&content, &placed, key.coords()))
            };
            current.insert(key, snapshot.clone());
            Lookup::Known(snapshot)
        })
        .unwrap();
        let lookup = |key| Lookup::Known(&current[&key]);
        assert_eq!(result.sources().matches(lookup), expected);
        assert_eq!(
            result.sources().matches(lookup),
            reference.sources().matches(lookup)
        );
    }
}

// 独立cube接口跳过template且不把它当整格遮挡。
#[test]
fn standalone_cube_extraction_skips_templates_without_treating_them_as_full_cell_occluders() {
    let content = content();
    let placed = [Placed::new([8; 3], "cube"), Placed::new([9, 8, 8], "step")];
    let input = CubeNeighborhood::gather(root(), |key| {
        Lookup::Known(snapshot(
            key,
            &content,
            data(&content, &placed, key.coords()),
        ))
    })
    .unwrap();
    let mesh = greedy_cubes(&input, &mut CubeScratch::default()).unwrap();
    assert_eq!(mesh.quads().len(), 6);
    assert!(mesh.quads().iter().all(|quad| quad.size() == [1; 2]));
}
