//! 真实 SN/MC 三角面与编译盒并集接触的覆盖、来源和预算验证。

#![expect(
    clippy::float_cmp,
    reason = "测试精确闭体边界、未变三角形与共享端点身份，不能用 epsilon 替代这些不变量"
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
    BlockNeighborhood, ChunkNeighborhood, ContactScratch, MarchingScratch, MeshError, NaturalMesh,
    NaturalMethod, NaturalVertex, SurfaceScratch, contact_surface, marching_cubes, surface_nets,
};

use space::{ChunkKey, SpaceId, WorldPos};
use voxel::{BlockId, ChunkData, Lookup, NaturalSample, VoxelSample};
use world_state::{
    ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, GenerationId, RunEpoch,
    SourceReadSession, StateError, WorldId, WorldRun,
};

use super::fixtures::{Placed, TURNS, part, root};

const METHODS: [NaturalMethod; 2] = [NaturalMethod::SurfaceNets, NaturalMethod::MarchingCubes];

type Triangle = [[f64; 3]; 3];

type TriangleBits = [[u64; 3]; 3];

fn run() -> WorldRun {
    WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(61)),
        epoch: RunEpoch::FIRST,
    }
}

fn content() -> Arc<CompiledContent> {
    let define = |id: &str, definition| DefinitionChange::Define {
        id: id.into(),
        definition,
    };
    let defaults = SurfaceParameters::default();
    let mut definitions = vec![
        define("test:rock", DefinitionBody::Natural { appearance: None }),
        define("test:sand", DefinitionBody::Natural { appearance: None }),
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
    ];
    for (name, boxes) in [
        ("solid", vec![part([0.0; 3], [1.0; 3])]),
        ("half", vec![part([0.0; 3], [1.0, 0.5, 1.0])]),
        (
            "step",
            vec![
                part([0.0; 3], [1.0, 0.5, 1.0]),
                part([0.5, 0.5, 0.0], [1.0; 3]),
            ],
        ),
        ("wall", vec![part([0.1, 0.0, 0.0], [0.3, 1.0, 1.0])]),
        (
            "window",
            vec![
                part([0.25, 0.0, 0.0], [0.75, 0.2, 1.0]),
                part([0.25, 0.8, 0.0], [0.75, 1.0, 1.0]),
                part([0.25, 0.0, 0.0], [0.75, 1.0, 0.2]),
                part([0.25, 0.0, 0.8], [0.75, 1.0, 1.0]),
            ],
        ),
        (
            "overlap",
            vec![part([0.0; 3], [0.75; 3]), part([0.25; 3], [1.0; 3])],
        ),
        (
            "precision",
            vec![part([0.0; 3], [f64::MIN_POSITIVE, 1.0, 1.0])],
        ),
        (
            "precision_gap",
            vec![part([f64::MIN_POSITIVE, 0.0, 0.0], [1.0; 3])],
        ),
    ] {
        definitions.push(define(
            &format!("test:{name}_shape"),
            DefinitionBody::Shape { boxes },
        ));
        definitions.push(define(
            &format!("test:{name}"),
            DefinitionBody::Template {
                shape: format!("test:{name}_shape"),
                faces: ["test:surface"; 6].map(str::to_owned),
                period: TexturePeriod {
                    cells: NonZeroU32::MIN,
                    repeats: NonZeroU16::MIN,
                },
                rotations: if name.starts_with("precision") {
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

fn block_id(content: &CompiledContent, placed: Placed) -> BlockId {
    content
        .block_state_id(&BlockState {
            kind: StableName::new(format!("test:{}", placed.kind)).unwrap(),
            rotation: placed.turn,
        })
        .unwrap()
}

struct Scene {
    root: ChunkKey,
    content: Arc<CompiledContent>,
    snapshots: HashMap<ChunkKey, ChunkSnapshot>,
    placed: Vec<Placed>,
}

impl Scene {
    fn new(root: ChunkKey, weights: [i64; 3], offset: i64, placed: Vec<Placed>) -> Self {
        let content = content();
        let rock = NonZeroU16::new(content.natural_id("test:rock").unwrap().0).unwrap();
        let sand = NonZeroU16::new(content.natural_id("test:sand").unwrap().0).unwrap();
        let mut snapshots = HashMap::new();
        for z in -1..=1 {
            for y in -1..=1 {
                for x in -1..=2 {
                    let delta = [x, y, z];
                    let Ok(key) = root.checked_offset(delta) else {
                        continue;
                    };
                    let data = ChunkData::from_fn(|index| {
                        let local: [i64; 3] = std::array::from_fn(|axis| {
                            32 * delta[axis] + i64::from(index.coords()[axis])
                        });
                        let raw = 128
                            + (0..3)
                                .map(|axis| weights[axis] * (2 * local[axis] + 1))
                                .sum::<i64>()
                            - offset;
                        let density = u8::try_from(raw.clamp(0, 255)).unwrap();
                        let block = placed
                            .iter()
                            .find(|placed| placed.cell.map(i64::from) == local)
                            .map_or(BlockId(0), |&placed| block_id(&content, placed));
                        VoxelSample {
                            natural: NaturalSample::from_density(
                                density,
                                if local[0].rem_euclid(3) == 0 {
                                    sand
                                } else {
                                    rock
                                },
                            ),
                            block,
                            ..VoxelSample::AIR
                        }
                    });
                    snapshots.insert(
                        key,
                        ChunkSnapshot::baseline(
                            run(),
                            key,
                            GenerationId::from_hash(blake3::hash(b"contact-test")),
                            ContentChunk::new(Arc::clone(&content), data).unwrap(),
                        ),
                    );
                }
            }
        }
        Self {
            root,
            content,
            snapshots,
            placed,
        }
    }

    fn natural(&self, root: ChunkKey) -> ChunkNeighborhood {
        ChunkNeighborhood::gather(root, |key| {
            self.snapshots
                .get(&key)
                .cloned()
                .map_or(Lookup::NotResident, Lookup::Known)
        })
        .unwrap()
    }

    fn blocks(&self, root: ChunkKey) -> BlockNeighborhood {
        BlockNeighborhood::gather(root, |key| {
            self.snapshots
                .get(&key)
                .cloned()
                .map_or(Lookup::NotResident, Lookup::Known)
        })
        .unwrap()
    }

    fn boxes(&self) -> Vec<ShapeBox> {
        self.placed
            .iter()
            .flat_map(|&placed| {
                self.content
                    .block_shape(block_id(&self.content, placed))
                    .unwrap()
                    .boxes()
                    .iter()
                    .map(move |shape| {
                        part(
                            std::array::from_fn(|axis| {
                                f64::from(placed.cell[axis]) + shape.min[axis]
                            }),
                            std::array::from_fn(|axis| {
                                f64::from(placed.cell[axis]) + shape.max[axis]
                            }),
                        )
                    })
            })
            .collect()
    }
}

fn extract(natural: &ChunkNeighborhood, method: NaturalMethod) -> NaturalMesh {
    match method {
        NaturalMethod::SurfaceNets => {
            surface_nets(natural, &mut SurfaceScratch::default()).unwrap()
        }
        NaturalMethod::MarchingCubes => {
            marching_cubes(natural, &mut MarchingScratch::default()).unwrap()
        }
    }
}

fn triangles(mesh: &NaturalMesh) -> Vec<Triangle> {
    mesh.geometry()
        .indices()
        .chunks_exact(3)
        .map(|indices| {
            std::array::from_fn(|corner| {
                mesh.geometry().vertices()[usize::try_from(indices[corner]).unwrap()].position()
            })
        })
        .collect()
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|axis| a[axis] - b[axis])
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.into_iter().zip(b).map(|(a, b)| a * b).sum()
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn area(triangle: Triangle) -> f64 {
    dot(
        cross(sub(triangle[1], triangle[0]), sub(triangle[2], triangle[0])),
        cross(sub(triangle[1], triangle[0]), sub(triangle[2], triangle[0])),
    )
    .sqrt()
        * 0.5
}

fn inside(point: [f64; 3], solid: &ShapeBox) -> bool {
    (0..3).all(|axis| (solid.min[axis]..=solid.max[axis]).contains(&point[axis]))
}

// 黑盒 oracle 在原三角形上逐面求闭体交集，不依赖 contact 的候选、碎片或输出顶点。
fn overlap_area(triangle: Triangle, solid: &ShapeBox) -> f64 {
    let mut polygon = triangle.to_vec();
    for axis in 0..3 {
        for (boundary, sign) in [(solid.min[axis], 1.0), (solid.max[axis], -1.0)] {
            let mut result = Vec::new();
            for edge in 0..polygon.len() {
                let a = polygon[edge];
                let b = polygon[(edge + 1) % polygon.len()];
                let da = sign * (a[axis] - boundary);
                let db = sign * (b[axis] - boundary);
                if da >= 0.0 {
                    result.push(a);
                }
                if (da < 0.0 && db > 0.0) || (da > 0.0 && db < 0.0) {
                    let t = da / (da - db);
                    let mut point = std::array::from_fn(|axis| a[axis] + t * (b[axis] - a[axis]));
                    point[axis] = boundary;
                    result.push(point);
                }
            }
            polygon = result;
        }
    }
    (1..polygon.len().saturating_sub(1))
        .map(|index| area([polygon[0], polygon[index], polygon[index + 1]]))
        .sum()
}

fn covers(triangle: Triangle, point: [f64; 3]) -> bool {
    let edge_u = sub(triangle[1], triangle[0]);
    let edge_v = sub(triangle[2], triangle[0]);
    let delta = sub(point, triangle[0]);
    let normal = cross(edge_u, edge_v);
    if dot(delta, normal).abs() > 1e-10 * dot(normal, normal).sqrt() {
        return false;
    }
    let denominator = dot(edge_u, edge_u) * dot(edge_v, edge_v) - dot(edge_u, edge_v).powi(2);
    if denominator <= 0.0 {
        return false;
    }
    let weight_u = (dot(delta, edge_u) * dot(edge_v, edge_v)
        - dot(delta, edge_v) * dot(edge_u, edge_v))
        / denominator;
    let weight_v = (dot(delta, edge_v) * dot(edge_u, edge_u)
        - dot(delta, edge_u) * dot(edge_u, edge_v))
        / denominator;
    weight_u >= -1e-10 && weight_v >= -1e-10 && weight_u + weight_v <= 1.0 + 1e-10
}

fn assert_surface_contract(
    before: &NaturalMesh,
    after: &NaturalMesh,
    boxes: &[ShapeBox],
    normal: [f64; 3],
) {
    assert_eq!(before.method(), after.method());
    assert_eq!(before.geometry().key(), after.geometry().key());
    let before_triangles = triangles(before);
    let after_triangles = triangles(after);
    let exact_output: BTreeSet<TriangleBits> = after_triangles
        .iter()
        .map(|triangle| triangle.map(|point| point.map(f64::to_bits)))
        .collect();
    for &triangle in &after_triangles {
        assert!(
            dot(
                cross(sub(triangle[1], triangle[0]), sub(triangle[2], triangle[0])),
                normal
            ) > 0.0,
            "外向绕序丢失：{triangle:?}"
        );
        for solid in boxes {
            assert!(
                overlap_area(triangle, solid) < 1e-12,
                "输出覆盖硬实体正面积内部：{triangle:?}, {solid:?}"
            );
        }
    }
    for triangle in before_triangles {
        if boxes
            .iter()
            .all(|solid| overlap_area(triangle, solid) == 0.0)
        {
            assert!(
                exact_output.contains(&triangle.map(|point| point.map(f64::to_bits))),
                "未相交三角形被改写：{triangle:?}"
            );
        } else {
            for a in 0..=8 {
                for b in 0..=8 - a {
                    let weights = [
                        f64::from(a) / 8.0,
                        f64::from(b) / 8.0,
                        f64::from(8 - a - b) / 8.0,
                    ];
                    let point = std::array::from_fn(|axis| {
                        (0..3)
                            .map(|corner| weights[corner] * triangle[corner][axis])
                            .sum()
                    });
                    if boxes.iter().all(|solid| !inside(point, solid)) {
                        assert!(
                            after_triangles
                                .iter()
                                .any(|&triangle| covers(triangle, point)),
                            "原三角形外部覆盖丢失：{point:?}"
                        );
                    }
                }
            }
        }
    }
    assert_vertex_geometry(before, after, boxes, normal);
}

fn assert_vertex_geometry(
    before: &NaturalMesh,
    after: &NaturalMesh,
    boxes: &[ShapeBox],
    normal: [f64; 3],
) {
    let old_positions: BTreeSet<[u64; 3]> = before
        .geometry()
        .vertices()
        .iter()
        .map(|vertex| vertex.position().map(f64::to_bits))
        .collect();
    for vertex in after.geometry().vertices() {
        let position = vertex.position();
        assert!(position.into_iter().all(f64::is_finite));
        if !old_positions.contains(&position.map(f64::to_bits)) {
            assert!(
                boxes
                    .iter()
                    .any(|solid| (0..3).any(|axis| position[axis] == solid.min[axis]
                        || position[axis] == solid.max[axis])),
                "新交点未落在实际盒面：{position:?}"
            );
            for (axis, coordinate) in position.into_iter().enumerate() {
                assert!((0.0..1.0).contains(&vertex.fraction()[axis]));
                assert!(
                    (coordinate - (f64::from(vertex.cell()[axis]) + 0.5 + vertex.fraction()[axis]))
                        .abs()
                        < 1e-14
                );
            }
        }
        if let Some(actual) = vertex.normal() {
            assert!((dot(actual, actual) - 1.0).abs() < 1e-12);
            assert!(dot(actual, normal) > 0.0);
        }
    }
}

fn horizontal_removed_area(boxes: &[ShapeBox], height: f64) -> f64 {
    let boxes: Vec<_> = boxes
        .iter()
        .filter(|solid| (solid.min[1]..=solid.max[1]).contains(&height))
        .collect();
    let mut xs: Vec<_> = boxes
        .iter()
        .flat_map(|solid| [solid.min[0], solid.max[0]])
        .collect();
    let mut zs: Vec<_> = boxes
        .iter()
        .flat_map(|solid| [solid.min[2], solid.max[2]])
        .collect();
    xs.sort_by(f64::total_cmp);
    xs.dedup();
    zs.sort_by(f64::total_cmp);
    zs.dedup();
    let mut total = 0.0;
    for x in xs.windows(2) {
        for z in zs.windows(2) {
            if boxes
                .iter()
                .any(|solid| inside([(x[0] + x[1]) * 0.5, height, (z[0] + z[1]) * 0.5], solid))
            {
                total += (x[1] - x[0]) * (z[1] - z[0]);
            }
        }
    }
    total
}

// 平面墙脚半阶薄墙与多盒并集都只移除实际覆盖。
#[test]
fn flat_contacts_remove_only_actual_box_union_coverage() {
    for kind in ["solid", "half", "step", "wall", "overlap"] {
        let scene = Scene::new(root(), [0, 8, 0], 248, vec![Placed::new([15; 3], kind)]);
        let natural = scene.natural(root());
        let blocks = scene.blocks(root());
        let boxes = scene.boxes();
        for method in METHODS {
            let before = extract(&natural, method);
            let after = contact_surface(
                &natural,
                &blocks,
                &before,
                &mut ContactScratch::default(),
                usize::MAX,
            )
            .unwrap();
            assert_surface_contract(&before, &after, &boxes, [0.0, 1.0, 0.0]);
            let removed = triangles(&before).into_iter().map(area).sum::<f64>()
                - triangles(&after).into_iter().map(area).sum::<f64>();
            assert!(
                (removed - horizontal_removed_area(&boxes, 15.5)).abs() < 1e-9,
                "{kind:?} {method:?}: {removed}"
            );
        }
    }
}

// 斜面内外角不改原坡面且不生成封口。
#[test]
fn sloped_inner_and_outer_corners_preserve_the_original_surface_without_caps() {
    for placed in [
        vec![Placed::new([15; 3], "solid")],
        vec![
            Placed::new([15; 3], "solid"),
            Placed::new([16, 15, 15], "solid"),
            Placed::new([15, 15, 16], "solid"),
        ],
        vec![
            Placed::new([15; 3], "wall"),
            Placed {
                cell: [16, 15, 15],
                kind: "wall",
                turn: QuarterTurn::R90,
            },
        ],
    ] {
        let scene = Scene::new(root(), [4, 8, 2], 434, placed);
        let natural = scene.natural(root());
        let blocks = scene.blocks(root());
        for method in METHODS {
            let before = extract(&natural, method);
            let after = contact_surface(
                &natural,
                &blocks,
                &before,
                &mut ContactScratch::default(),
                usize::MAX,
            )
            .unwrap();
            assert_surface_contract(&before, &after, &scene.boxes(), [4.0, 8.0, 2.0]);
            for vertex in after.geometry().vertices() {
                assert!(
                    (dot(vertex.position(), [4.0, 8.0, 2.0]) - 217.0).abs() < 1e-11,
                    "接触点离开真实原坡面"
                );
            }
        }
    }
}

// 窗框开口与四种旋转始终保留自然面。
#[test]
fn window_openings_preserve_natural_surfaces_in_every_rotation() {
    for turn in TURNS {
        let scene = Scene::new(
            root(),
            [0, 8, 0],
            248,
            vec![Placed {
                cell: [15; 3],
                kind: "window",
                turn,
            }],
        );
        let natural = scene.natural(root());
        let blocks = scene.blocks(root());
        let boxes = scene.boxes();
        for method in METHODS {
            let before = extract(&natural, method);
            let after = contact_surface(
                &natural,
                &blocks,
                &before,
                &mut ContactScratch::default(),
                usize::MAX,
            )
            .unwrap();
            assert_surface_contract(&before, &after, &boxes, [0.0, 1.0, 0.0]);
            assert!(
                triangles(&after)
                    .into_iter()
                    .any(|triangle| covers(triangle, [15.5; 3]))
            );
            let removed = triangles(&before).into_iter().map(area).sum::<f64>()
                - triangles(&after).into_iter().map(area).sum::<f64>();
            assert!((removed - horizontal_removed_area(&boxes, 15.5)).abs() < 1e-9);
        }
    }
}

// 非二进制盒交线保留真实position而不从fraction回算。
#[test]
fn non_binary_box_intersections_preserve_positions_without_reconstructing_from_fractions() {
    let scene = Scene::new(
        root(),
        [0, 8, 0],
        248,
        vec![Placed::new([0, 15, 15], "wall")],
    );
    let natural = scene.natural(root());
    let blocks = scene.blocks(root());
    let before = extract(&natural, NaturalMethod::SurfaceNets);
    let after = contact_surface(
        &natural,
        &blocks,
        &before,
        &mut ContactScratch::default(),
        usize::MAX,
    )
    .unwrap();
    let cut = after
        .geometry()
        .vertices()
        .iter()
        .find(|vertex| vertex.position()[0] == 0.1)
        .unwrap();
    assert_eq!(cut.position()[0].to_bits(), 0.1_f64.to_bits());
    assert_eq!(cut.cell()[0], -1);
    assert_ne!(
        (f64::from(cut.cell()[0]) + 0.5 + cut.fraction()[0]).to_bits(),
        cut.position()[0].to_bits()
    );
    assert_eq!(size_of::<NaturalVertex>(), 96);
}

// 无实体与仅盒包围范围相交时复用原geometry同时绑定方块来源。
#[test]
fn absent_or_disjoint_solids_reuse_geometry_and_bind_block_sources() {
    for placed in [vec![], vec![Placed::new([15, 0, 15], "wall")]] {
        let scene = Scene::new(root(), [0, 8, 0], 248, placed);
        let natural = scene.natural(root());
        let blocks = scene.blocks(root());
        for method in METHODS {
            let before = extract(&natural, method);
            let after = contact_surface(
                &natural,
                &blocks,
                &before,
                &mut ContactScratch::default(),
                usize::MAX,
            )
            .unwrap();
            assert!(Arc::ptr_eq(before.geometry(), after.geometry()));
            assert!(
                after
                    .sources()
                    .matches(|key| Lookup::Known(&scene.snapshots[&key]))
            );
            let corner = root().checked_offset([1; 3]).unwrap();
            let baseline = &scene.snapshots[&corner];
            let changed = ChunkSnapshot::new(
                corner,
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
            .unwrap();
            assert!(
                after
                    .sources()
                    .matches(|key| Lookup::Known(if key == corner {
                        &changed
                    } else {
                        &scene.snapshots[&key]
                    }))
            );
            assert!(
                before
                    .sources()
                    .matches(|key| Lookup::Known(if key == corner {
                        &changed
                    } else {
                        &scene.snapshots[&key]
                    }))
            );
        }
    }
}

// 候选盒只交三角包围盒但不交实际面时仍共享几何。
#[test]
fn boxes_overlapping_only_triangle_bounds_reuse_geometry() {
    let scene = Scene::new(root(), [8, 8, 8], 760, vec![Placed::new([15; 3], "wall")]);
    let natural = scene.natural(root());
    let blocks = scene.blocks(root());
    let boxes = scene.boxes();
    for method in METHODS {
        let before = extract(&natural, method);
        assert!(
            triangles(&before)
                .iter()
                .any(|triangle| boxes.iter().any(|solid| {
                    (0..3).all(|axis| {
                        let lower = triangle
                            .iter()
                            .map(|point| point[axis])
                            .min_by(f64::total_cmp)
                            .unwrap();
                        let upper = triangle
                            .iter()
                            .map(|point| point[axis])
                            .max_by(f64::total_cmp)
                            .unwrap();
                        lower <= solid.max[axis] && upper >= solid.min[axis]
                    })
                })),
            "测试必须真正经过包围盒宽阶段：{method:?}"
        );
        let after = contact_surface(
            &natural,
            &blocks,
            &before,
            &mut ContactScratch::default(),
            usize::MAX,
        )
        .unwrap();
        assert!(Arc::ptr_eq(before.geometry(), after.geometry()));
    }
}

// 空自然输出仍受完整来源载荷预算限制。
#[test]
fn empty_natural_output_still_obeys_full_source_payload_budget() {
    let scene = Scene::new(root(), [0; 3], 0, vec![Placed::new([15; 3], "window")]);
    let natural = scene.natural(root());
    let blocks = scene.blocks(root());
    for method in METHODS {
        let before = extract(&natural, method);
        let mut scratch = ContactScratch::default();
        let after = contact_surface(&natural, &blocks, &before, &mut scratch, usize::MAX).unwrap();
        assert!(Arc::ptr_eq(before.geometry(), after.geometry()));
        assert!(after.geometry().vertices().is_empty());
        assert_eq!(after.geometry().bounds(), None);
        assert!(
            after
                .sources()
                .matches(|key| Lookup::Known(&scene.snapshots[&key]))
        );
        let required = after.memory_usage().total_bytes()
            + scratch.memory_usage().total_bytes()
            + SourceReadSession::reserved_memory_usage(0).total_bytes();
        assert_eq!(
            contact_surface(&natural, &blocks, &before, &mut scratch, required - 1).unwrap_err(),
            MeshError::OutputBytes {
                required,
                limit: required - 1
            }
        );
        assert!(contact_surface(&natural, &blocks, &before, &mut scratch, required).is_ok());
    }
}

// 输入冻结且合并来源识别两列变化而忽略液体列。
#[test]
fn frozen_input_and_combined_sources_detect_natural_and_block_changes_but_ignore_liquids() {
    let mut scene = Scene::new(root(), [0, 8, 0], 248, vec![Placed::new([15; 3], "window")]);
    let natural = scene.natural(root());
    let blocks = scene.blocks(root());
    let before = extract(&natural, NaturalMethod::SurfaceNets);
    let mut scratch = ContactScratch::default();
    let old = contact_surface(&natural, &blocks, &before, &mut scratch, usize::MAX).unwrap();
    let key = root();
    let baseline = scene.snapshots[&key].clone();
    for column in 0..3 {
        let mut versions = [ColumnVersion::BASELINE; 3];
        versions[column] = ColumnVersion::from_commit(CommitSeq::new(1));
        scene.snapshots.insert(
            key,
            ChunkSnapshot::new(
                key,
                baseline.generation(),
                baseline.data().clone(),
                versions,
                CommitPoint::new(run(), CommitSeq::new(1)),
                super::fixtures::column_changes(versions),
            )
            .unwrap(),
        );
        assert_eq!(
            old.sources()
                .matches(|key| Lookup::Known(&scene.snapshots[&key])),
            column == 2
        );
    }
    let old_root = scene.snapshots[&root()].clone();
    scene.snapshots.insert(
        root(),
        ChunkSnapshot::baseline(
            run(),
            root(),
            old_root.generation(),
            ContentChunk::new(
                Arc::clone(&scene.content),
                ChunkData::uniform(VoxelSample::AIR),
            )
            .unwrap(),
        ),
    );
    let again = contact_surface(&natural, &blocks, &before, &mut scratch, usize::MAX).unwrap();
    assert_eq!(again.geometry().vertices(), old.geometry().vertices());
    assert_eq!(again.geometry().indices(), old.geometry().indices());
}

// 根块平移到负坐标或极远坐标不改变局部几何。
#[test]
fn translating_the_root_to_negative_or_distant_coordinates_preserves_local_geometry() {
    for method in METHODS {
        let mut reference = None;
        for key in [
            root(),
            ChunkKey::new(SpaceId(1), [-71, -100, -32]).unwrap(),
            ChunkKey::new(SpaceId(1), [1_i64 << 48, -(1_i64 << 48), 1_i64 << 47]).unwrap(),
        ] {
            let scene = Scene::new(
                key,
                [4, 8, 2],
                434,
                vec![
                    Placed::new([15; 3], "window"),
                    Placed::new([16, 15, 15], "wall"),
                ],
            );
            let natural = scene.natural(key);
            let blocks = scene.blocks(key);
            let before = extract(&natural, method);
            let after = contact_surface(
                &natural,
                &blocks,
                &before,
                &mut ContactScratch::default(),
                usize::MAX,
            )
            .unwrap();
            let geometry = (
                after.geometry().vertices().to_vec(),
                after.geometry().indices().to_vec(),
            );
            if let Some(expected) = &reference {
                assert_eq!(&geometry, expected);
            } else {
                reference = Some(geometry);
            }
        }
    }
}

type PointKey = ([i128; 3], [u64; 3]);

type EdgeKey = [PointKey; 2];

fn edges(
    mesh: &NaturalMesh,
    anchor: ChunkKey,
) -> std::collections::BTreeMap<EdgeKey, [[f64; 3]; 2]> {
    let root = mesh.geometry().key();
    let shift: [i32; 3] = std::array::from_fn(|axis| {
        i32::try_from(32 * (root.coords()[axis] - anchor.coords()[axis])).unwrap()
    });
    let mut result = std::collections::BTreeMap::new();
    for indices in mesh.geometry().indices().chunks_exact(3) {
        for edge in 0..3 {
            let vertices = [indices[edge], indices[(edge + 1) % 3]]
                .map(|index| mesh.geometry().vertices()[usize::try_from(index).unwrap()]);
            let mut key = vertices.map(|vertex| {
                (
                    std::array::from_fn(|axis| {
                        i128::from(vertex.cell()[axis] + shift[axis])
                            + i128::from(vertex.fraction()[axis] == 1.0)
                    }),
                    vertex.fraction().map(|fraction| {
                        if fraction == 1.0 {
                            0.0_f64.to_bits()
                        } else {
                            fraction.to_bits()
                        }
                    }),
                )
            });
            key.sort_unstable();
            let positions = vertices.map(|vertex| {
                std::array::from_fn(|axis| vertex.position()[axis] + f64::from(shift[axis]))
            });
            result.insert(key, positions);
        }
    }
    result
}

// 相邻块共享原始边的裁剪交点在负远坐标保持一致。
#[test]
fn shared_edge_clipping_intersections_match_at_negative_distant_coordinates() {
    let key = ChunkKey::new(SpaceId(1), [-(1_i64 << 48), -93, 1_i64 << 47]).unwrap();
    let neighbor = key.checked_offset([1, 0, 0]).unwrap();
    let scene = Scene::new(
        key,
        [4, 8, 2],
        566,
        vec![
            Placed {
                cell: [31, 15, 15],
                kind: "wall",
                turn: QuarterTurn::R90,
            },
            Placed {
                cell: [32, 15, 15],
                kind: "wall",
                turn: QuarterTurn::R90,
            },
        ],
    );
    for method in METHODS {
        let natural = scene.natural(key);
        let adjacent = scene.natural(neighbor);
        let before = extract(&natural, method);
        let other_before = extract(&adjacent, method);
        let after = contact_surface(
            &natural,
            &scene.blocks(key),
            &before,
            &mut ContactScratch::default(),
            usize::MAX,
        )
        .unwrap();
        let other_after = contact_surface(
            &adjacent,
            &scene.blocks(neighbor),
            &other_before,
            &mut ContactScratch::default(),
            usize::MAX,
        )
        .unwrap();
        let left = edges(&before, key);
        let right = edges(&other_before, key);
        let mut checked = 0;
        for (edge, &[a, b]) in &left {
            if !right.contains_key(edge) {
                continue;
            }
            for solid in scene.boxes() {
                for axis in 0..3 {
                    for boundary in [solid.min[axis], solid.max[axis]] {
                        if a[axis] == b[axis] {
                            continue;
                        }
                        let t = (boundary - a[axis]) / (b[axis] - a[axis]);
                        if !(0.0..1.0).contains(&t) {
                            continue;
                        }
                        let mut point =
                            std::array::from_fn(|axis| a[axis] + t * (b[axis] - a[axis]));
                        point[axis] = boundary;
                        if (0..3).any(|axis| {
                            point[axis] < solid.min[axis] - 1e-13
                                || point[axis] > solid.max[axis] + 1e-13
                        }) {
                            continue;
                        }
                        let nearest = |mesh: &NaturalMesh, shift: f64| {
                            mesh.geometry()
                                .vertices()
                                .iter()
                                .map(|vertex| {
                                    let mut actual = vertex.position();
                                    actual[0] += shift;
                                    dot(sub(actual, point), sub(actual, point)).sqrt()
                                })
                                .min_by(f64::total_cmp)
                                .unwrap()
                        };
                        assert!(
                            nearest(&after, 0.0) < 1e-12,
                            "左块缺少共享交点：{method:?}, {point:?}"
                        );
                        assert!(
                            nearest(&other_after, 32.0) < 1e-12,
                            "右块缺少共享交点：{method:?}, {point:?}"
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 0, "测试必须实际跨块裁剪共享边：{method:?}");
    }
}

// 复用历史工作容量不应把全新缓冲可完成的未裁输入判为超限。
#[test]
fn retained_scratch_capacity_does_not_reject_unclipped_input_that_fresh_scratch_accepts() {
    let clipped_scene = Scene::new(root(), [0, 8, 0], 248, vec![Placed::new([15; 3], "window")]);
    let plain_scene = Scene::new(root(), [0, 8, 0], 248, vec![]);
    for method in METHODS {
        let mut reused = ContactScratch::default();
        let clipped_input = clipped_scene.natural(root());
        let clipped_mesh = extract(&clipped_input, method);
        contact_surface(
            &clipped_input,
            &clipped_scene.blocks(root()),
            &clipped_mesh,
            &mut reused,
            usize::MAX,
        )
        .unwrap();
        assert!(reused.memory_usage().heap_bytes > 0);
        let input = plain_scene.natural(root());
        let blocks = plain_scene.blocks(root());
        let before = extract(&input, method);
        let baseline = contact_surface(
            &input,
            &blocks,
            &before,
            &mut ContactScratch::default(),
            usize::MAX,
        )
        .unwrap();
        let limit = baseline.memory_usage().total_bytes()
            + size_of::<ContactScratch>()
            + SourceReadSession::reserved_memory_usage(27).total_bytes();
        let fresh = contact_surface(
            &input,
            &blocks,
            &before,
            &mut ContactScratch::default(),
            limit,
        )
        .unwrap();
        let after = contact_surface(&input, &blocks, &before, &mut reused, limit).unwrap();
        assert_eq!(after.memory_usage(), fresh.memory_usage());
        assert!(Arc::ptr_eq(after.geometry(), before.geometry()));
        assert_eq!(after.geometry().indices(), fresh.geometry().indices());
        assert!(after.memory_usage().total_bytes() + reused.memory_usage().total_bytes() <= limit);
    }
}

// 历史大窗框缓存不改变小实体实际裁剪在同一预算下的结果。
#[test]
fn large_historical_window_scratch_preserves_small_solid_clipping_under_the_same_budget() {
    let history = Scene::new(
        root(),
        [4, 8, 2],
        434,
        vec![
            Placed::new([15; 3], "window"),
            Placed::new([16, 15, 15], "window"),
            Placed::new([15, 15, 16], "window"),
        ],
    );
    let history_input = history.natural(root());
    let history_blocks = history.blocks(root());
    for kind in ["solid", "half"] {
        let scene = Scene::new(root(), [0, 8, 0], 248, vec![Placed::new([15; 3], kind)]);
        let input = scene.natural(root());
        let blocks = scene.blocks(root());
        for method in METHODS {
            let before = extract(&input, method);
            let mut fresh_scratch = ContactScratch::default();
            let baseline =
                contact_surface(&input, &blocks, &before, &mut fresh_scratch, usize::MAX).unwrap();
            let limit = baseline.memory_usage().total_bytes()
                + fresh_scratch.memory_usage().total_bytes()
                + SourceReadSession::reserved_memory_usage(27).total_bytes();
            let fresh = contact_surface(
                &input,
                &blocks,
                &before,
                &mut ContactScratch::default(),
                limit,
            )
            .unwrap();
            assert!(
                !Arc::ptr_eq(before.geometry(), fresh.geometry()),
                "本例必须发生实际裁剪"
            );
            let mut reused = ContactScratch::default();
            let history_mesh = extract(&history_input, method);
            contact_surface(
                &history_input,
                &history_blocks,
                &history_mesh,
                &mut reused,
                usize::MAX,
            )
            .unwrap();
            assert!(
                reused.memory_usage().heap_bytes > fresh_scratch.memory_usage().heap_bytes,
                "历史工作容量必须大于本次必要容量：{kind}, {method:?}"
            );
            let after = contact_surface(&input, &blocks, &before, &mut reused, limit).unwrap();
            assert_eq!(after.geometry().vertices(), fresh.geometry().vertices());
            assert_eq!(after.geometry().indices(), fresh.geometry().indices());
            assert_eq!(after.method(), method);
            assert_eq!(after.geometry().key(), root());
            assert!(
                after
                    .sources()
                    .matches(|key| Lookup::Known(&scene.snapshots[&key]))
            );
            assert!(
                after.memory_usage().total_bytes() + reused.memory_usage().total_bytes() <= limit
            );

            let insufficient = limit - 1;
            let fresh_error = contact_surface(
                &input,
                &blocks,
                &before,
                &mut ContactScratch::default(),
                insufficient,
            )
            .unwrap_err();
            contact_surface(
                &history_input,
                &history_blocks,
                &history_mesh,
                &mut reused,
                usize::MAX,
            )
            .unwrap();
            let reused_error =
                contact_surface(&input, &blocks, &before, &mut reused, insufficient).unwrap_err();
            assert_eq!(reused_error, fresh_error);
            assert!(
                matches!(reused_error, MeshError::OutputBytes { required, limit } if required > limit && limit == insufficient)
            );
        }
    }
}

// 缺失邻居错误归属和自然版本混用均拒绝。
#[test]
fn missing_neighbors_wrong_owners_and_mixed_natural_versions_are_rejected() {
    let scene = Scene::new(root(), [0, 8, 0], 248, vec![]);
    let missing = root().checked_offset([1; 3]).unwrap();
    assert!(matches!(BlockNeighborhood::gather(root(), |key| {
        if key == missing { Lookup::NotResident } else { Lookup::Known(scene.snapshots[&key].clone()) }
    }), Err(MeshError::MissingChunk { key }) if key == missing));
    let natural = scene.natural(root());
    let before = extract(&natural, NaturalMethod::SurfaceNets);
    let blocks = scene.blocks(root());
    let changed_input = ChunkNeighborhood::gather(root(), |key| {
        let baseline = &scene.snapshots[&key];
        Lookup::Known(
            ChunkSnapshot::new(
                key,
                baseline.generation(),
                baseline.data().clone(),
                [
                    ColumnVersion::from_commit(CommitSeq::new(1)),
                    ColumnVersion::BASELINE,
                    ColumnVersion::BASELINE,
                ],
                CommitPoint::new(run(), CommitSeq::new(1)),
                super::fixtures::column_changes([
                    ColumnVersion::from_commit(CommitSeq::new(1)),
                    ColumnVersion::BASELINE,
                    ColumnVersion::BASELINE,
                ]),
            )
            .unwrap(),
        )
    })
    .unwrap();
    assert!(matches!(
        contact_surface(
            &changed_input,
            &blocks,
            &before,
            &mut ContactScratch::default(),
            usize::MAX
        ),
        Err(MeshError::Source {
            error: StateError::SourceConflict,
            ..
        })
    ));
    let other_scene = Scene::new(
        root().checked_offset([1, 0, 0]).unwrap(),
        [0, 8, 0],
        248,
        vec![],
    );
    assert!(matches!(
        contact_surface(
            &natural,
            &other_scene.blocks(other_scene.root),
            &before,
            &mut ContactScratch::default(),
            usize::MAX
        ),
        Err(MeshError::WrongChunk { .. })
    ));
}

// 世界两端的裁剪不伪造外侧方块且保留真实范围。
#[test]
fn world_edge_clipping_preserves_real_bounds_without_fabricating_outside_blocks() {
    for coords in [[i64::MIN; 3], [i64::MAX; 3], [i64::MIN, 0, i64::MAX]] {
        let key = ChunkKey::containing(WorldPos::new(SpaceId(1), coords));
        let scene = Scene::new(
            key,
            [0, 8, 0],
            248,
            vec![
                Placed::new([0, 15, 0], "window"),
                Placed::new([31, 15, 31], "wall"),
            ],
        );
        let natural = scene.natural(key);
        let blocks = scene.blocks(key);
        for method in METHODS {
            let before = extract(&natural, method);
            let after = contact_surface(
                &natural,
                &blocks,
                &before,
                &mut ContactScratch::default(),
                usize::MAX,
            )
            .unwrap();
            assert_surface_contract(&before, &after, &scene.boxes(), [0.0, 1.0, 0.0]);
            for vertex in after.geometry().vertices() {
                for (axis, coordinate) in coords.into_iter().enumerate() {
                    if coordinate == i64::MIN {
                        assert!(vertex.position()[axis] >= 0.0);
                    }
                    if coordinate == i64::MAX {
                        assert!(vertex.position()[axis] <= 32.0);
                    }
                }
            }
        }
    }
}

// 极薄但可表示的剩余自然片不能因面积平方下溢被吞掉。
#[test]
fn representable_thin_natural_fragments_survive_squared_area_underflow() {
    let scene = Scene::new(
        root(),
        [0, 8, 0],
        248,
        vec![Placed::new([0, 15, 15], "precision_gap")],
    );
    let natural = scene.natural(root());
    let blocks = scene.blocks(root());
    let before = extract(&natural, NaturalMethod::SurfaceNets);
    let after = contact_surface(
        &natural,
        &blocks,
        &before,
        &mut ContactScratch::default(),
        usize::MAX,
    )
    .unwrap();
    assert!(
        triangles(&after).into_iter().any(|triangle| {
            triangle
                .iter()
                .all(|point| (0.0..=f64::MIN_POSITIVE).contains(&point[0]))
                && triangle.iter().any(|point| point[0] == 0.0)
                && triangle.iter().any(|point| point[0] == f64::MIN_POSITIVE)
                && cross(sub(triangle[1], triangle[0]), sub(triangle[2], triangle[0]))
                    .into_iter()
                    .any(|value| value != 0.0)
        }),
        "实际可表示的正面积薄片被丢弃"
    );
}

// 有效局部薄片在根坐标退化时明确拒绝而不是伪造零厚切面。
#[test]
fn locally_valid_fragments_degenerate_at_root_coordinates_are_rejected() {
    let scene = Scene::new(
        root(),
        [0, 8, 0],
        248,
        vec![Placed::new([15; 3], "precision")],
    );
    let natural = scene.natural(root());
    let blocks = scene.blocks(root());
    for method in METHODS {
        let before = extract(&natural, method);
        assert_eq!(
            contact_surface(
                &natural,
                &blocks,
                &before,
                &mut ContactScratch::default(),
                usize::MAX
            )
            .unwrap_err(),
            MeshError::InvalidBlockGeometry {
                block: block_id(&scene.content, scene.placed[0])
            }
        );
    }
}

// 候选碎片和输出共同受预算限制且失败不污染下次完整结果。
#[test]
fn candidate_fragments_and_output_share_the_budget_and_failure_preserves_retry_results() {
    let scene = Scene::new(
        root(),
        [4, 8, 2],
        434,
        vec![
            Placed::new([15; 3], "window"),
            Placed::new([16, 15, 15], "step"),
        ],
    );
    let natural = scene.natural(root());
    let blocks = scene.blocks(root());
    let before = extract(&natural, NaturalMethod::SurfaceNets);
    let mut scratch = ContactScratch::default();
    let complete = contact_surface(&natural, &blocks, &before, &mut scratch, usize::MAX).unwrap();
    let required = complete.memory_usage().total_bytes()
        + scratch.memory_usage().total_bytes()
        + SourceReadSession::reserved_memory_usage(27).total_bytes();
    for limit in [0, 1024, required / 4, required / 2, required - 1] {
        assert!(
            matches!(contact_surface(&natural, &blocks, &before, &mut scratch, limit), Err(MeshError::OutputBytes { required, limit: actual }) if required > limit && actual == limit)
        );
    }
    let exact = contact_surface(&natural, &blocks, &before, &mut scratch, required).unwrap();
    assert_eq!(exact.geometry().vertices(), complete.geometry().vertices());
    assert_eq!(exact.geometry().indices(), complete.geometry().indices());
    assert!(exact.memory_usage().total_bytes() + scratch.memory_usage().total_bytes() <= required);
    assert_eq!(
        before.geometry().vertices(),
        extract(&natural, NaturalMethod::SurfaceNets)
            .geometry()
            .vertices()
    );
}

// 无裁剪仍记录候选空气 Brick，邻块内部未查询 Brick 不成为方块依赖。
#[test]
fn contact_records_sampled_air_bricks_without_whole_neighbor_block_dependencies() {
    let scene = Scene::new(root(), [0, 8, 0], 248, vec![]);
    let natural = scene.natural(root());
    let blocks = scene.blocks(root());
    let neighbor = root().checked_offset([1, 0, 0]).unwrap();
    let baseline = &scene.snapshots[&neighbor];
    for method in METHODS {
        let before = extract(&natural, method);
        let after = contact_surface(
            &natural,
            &blocks,
            &before,
            &mut ContactScratch::default(),
            usize::MAX,
        )
        .unwrap();
        assert!(Arc::ptr_eq(before.geometry(), after.geometry()));
        for (position, expected) in [([0, 1, 1], false), ([1, 1, 1], true)] {
            let position = voxel::BrickPosition::from_coords(position).unwrap();
            let history = baseline
                .brick_changes()
                .advanced(CommitSeq::new(1), [0, 1 << position.linear(), 0])
                .unwrap();
            let replacement = ChunkSnapshot::new(
                neighbor,
                baseline.generation(),
                baseline.data().clone(),
                [
                    ColumnVersion::BASELINE,
                    ColumnVersion::from_commit(CommitSeq::new(1)),
                    ColumnVersion::BASELINE,
                ],
                CommitPoint::new(run(), CommitSeq::new(1)),
                history,
            )
            .unwrap();
            assert_eq!(
                after
                    .sources()
                    .matches(|requested| Lookup::Known(if requested == neighbor {
                        &replacement
                    } else {
                        &scene.snapshots[&requested]
                    })),
                expected,
                "{method:?} {position:?}"
            );
        }
    }
}
