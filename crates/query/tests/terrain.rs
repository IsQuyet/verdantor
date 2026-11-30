//! 用实际内容包和冻结邻域验证地形求交合同。

use std::{collections::HashMap, num::NonZeroU16, sync::Arc};

use content::{BlockState, ContentChunk, PackSource, QuarterTurn, StableName, compile};
use mesh::{InteractionGeometry, InteractionScratch};
use query::{
    Contact, Hit, PickRay, PickResult, PickedContent, Query, QueryError, QueryResult, Surface,
    TerrainChunk, VoxelPick,
};
use space::{CHUNK_EDGE, ChunkKey, Frame, SpaceId, WorldPos};
use voxel::{BlockId, ChunkData, ChunkIndex, Lookup, NaturalSample, VoxelSample};
use world_state::{ChunkSnapshot, GenerationId, RunEpoch, WorldId, WorldRun};

fn root() -> ChunkKey {
    ChunkKey::new(SpaceId(1), [0; 3]).unwrap()
}

fn snapshots(
    roots: &[ChunkKey],
    mut sample: impl FnMut([i64; 3]) -> VoxelSample,
) -> HashMap<ChunkKey, ChunkSnapshot> {
    let source = PackSource::parse(
        include_str!("../../../content/verdantor.base/manifest.json"),
        include_str!("../../../content/verdantor.base/definitions.json"),
    )
    .unwrap();
    let content = Arc::new(compile(&[source]).unwrap());
    let run = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    };
    let generation = GenerationId::from_hash(blake3::hash(b"query-generation"));
    let mut snapshots = HashMap::new();
    for &root in roots {
        for z in -1..=1 {
            for y in -1..=1 {
                for x in -1..=1 {
                    let Ok(key) = root.checked_offset([x, y, z]) else {
                        continue;
                    };
                    snapshots.entry(key).or_insert_with(|| {
                        let data = ChunkData::from_fn(|index| {
                            let coords = index.coords();
                            sample(std::array::from_fn(|axis| {
                                key.origin().coords[axis] + i64::from(coords[axis])
                            }))
                        });
                        ChunkSnapshot::baseline(
                            run,
                            key,
                            generation,
                            ContentChunk::new(Arc::clone(&content), data).unwrap(),
                        )
                    });
                }
            }
        }
    }
    snapshots
}

fn scene(
    roots: impl Iterator<Item = ChunkKey>,
    sample: impl FnMut([i64; 3]) -> VoxelSample,
) -> HashMap<ChunkKey, TerrainChunk> {
    let roots: Vec<_> = roots.collect();
    let snapshots = snapshots(&roots, sample);
    let mut scratch = InteractionScratch::default();
    roots
        .into_iter()
        .map(|key| {
            let geometry = InteractionGeometry::build(
                key,
                |source| {
                    snapshots
                        .get(&source)
                        .map_or(Lookup::NotResident, |value| Lookup::Known(value.clone()))
                },
                &mut scratch,
                16 << 20,
            )
            .unwrap();
            (key, TerrainChunk::build(Arc::new(geometry)).unwrap())
        })
        .collect()
}

fn hit(query: &Query, terrain: &HashMap<ChunkKey, TerrainChunk>) -> Hit {
    let QueryResult::Hit(hit) = query.execute(|key| terrain.get(&key)).unwrap() else {
        panic!("场景应产生可靠命中");
    };
    hit
}

fn window_block() -> voxel::BlockId {
    let pack = PackSource::parse(
        include_str!("../../../content/verdantor.base/manifest.json"),
        include_str!("../../../content/verdantor.base/definitions.json"),
    )
    .unwrap();
    let content = compile(&[pack]).unwrap();
    content
        .block_state_id(&BlockState {
            kind: StableName::new("verdantor:stone_window_frame").unwrap(),
            rotation: QuarterTurn::R0,
        })
        .unwrap()
}

fn window_scene(query: &Query) -> HashMap<ChunkKey, TerrainChunk> {
    let block = window_block();
    scene(query.required_chunks(), |at| VoxelSample {
        block: if at == [12; 3] {
            block
        } else {
            voxel::BlockId(0)
        },
        ..VoxelSample::AIR
    })
}

// 方块状态占格时，模板开口仍允许射线穿过。
#[test]
fn ray_through_actual_window_opening_is_clear() {
    let ray = Query::ray(Frame::from(root()), [12.5, 12.5, 10.0], [0.0, 0.0, 4.0]).unwrap();
    let terrain = window_scene(&ray);
    assert_eq!(
        ray.execute(|key| terrain.get(&key)).unwrap(),
        QueryResult::Clear
    );
}

// 射线命中的是模板真实外表面，同时保留方块格与状态身份。
#[test]
fn ray_hits_window_frame_at_its_thickness() {
    let ray = Query::ray(Frame::from(root()), [12.0625, 12.5, 10.0], [0.0, 0.0, 4.0]).unwrap();
    let hit = hit(&ray, &window_scene(&ray));
    assert_eq!(
        hit.surface,
        Surface::Block {
            cell: ChunkIndex::from_coords([12; 3]).unwrap(),
            id: window_block()
        }
    );
    assert!((hit.fraction - 0.609_375).abs() < 1e-12);
    assert_eq!(
        hit.contact,
        Contact::Boundary {
            point: [12.0625, 12.5, 12.4375],
            normal: [0.0, 0.0, -1.0]
        }
    );
}

// 使用同一条路径时，开口能否通行由胶囊实际体积决定。
#[test]
fn capsule_respects_window_aperture_width() {
    let frame = Frame::from(root());
    let center = [12.5, 12.5, 10.0];
    let displacement = [0.0, 0.0, 4.0];
    let wide = Query::sweep_capsule(frame, center, displacement, 0.1, 0.4).unwrap();
    let narrow = Query::sweep_capsule(frame, center, displacement, 0.1, 0.15).unwrap();
    let terrain = window_scene(&wide);
    let contact = hit(&wide, &terrain);
    assert!(matches!(contact.surface, Surface::Block { .. }));
    assert_eq!(
        narrow.execute(|key| terrain.get(&key)).unwrap(),
        QueryResult::Clear
    );
}

fn plane_scene(query: &Query, window: Option<[i64; 3]>) -> HashMap<ChunkKey, TerrainChunk> {
    let pack = PackSource::parse(
        include_str!("../../../content/verdantor.base/manifest.json"),
        include_str!("../../../content/verdantor.base/definitions.json"),
    )
    .unwrap();
    let content = compile(&[pack]).unwrap();
    let rock = NonZeroU16::new(content.natural_id("verdantor:rock").unwrap().0).unwrap();
    let block = window.map(|position| (position, window_block()));
    let (axis, outside) = if window.is_some() { (2, 132) } else { (0, 160) };
    scene(query.required_chunks(), |at| VoxelSample {
        natural: NaturalSample::from_density(
            if at[axis] < CHUNK_EDGE { 32 } else { outside },
            rock,
        ),
        block: block
            .filter(|(position, _)| *position == at)
            .map_or(voxel::BlockId(0), |(_, id)| id),
        ..VoxelSample::AIR
    })
}

// 即使射线全在空材料的邻格内，也必须命中越出归属格盒的自然曲面。
#[test]
fn ray_wholly_outside_the_owner_cell_box_hits_its_natural_surface() {
    // x=32 的格材料为空；格心 31.5 和 32.5 之间的插值面位于 32.25。
    let ray = Query::ray(
        Frame::from(root()),
        [32.375, 12.25, 12.125],
        [-0.25, 0.0, 0.0],
    )
    .unwrap();
    let terrain = plane_scene(&ray, None);
    let hit = hit(&ray, &terrain);
    assert_eq!(hit.owner, root());
    assert_eq!(hit.surface, Surface::Natural);
    assert!((hit.fraction - 0.5).abs() < 1e-12);
    assert_eq!(
        hit.natural_face_samples(),
        Some([[31, 12, 12], [32, 12, 12]].map(|coords| WorldPos::new(SpaceId(1), coords)))
    );
    assert_eq!(
        hit.contact,
        Contact::Boundary {
            point: [32.25, 12.25, 12.125],
            normal: [1.0, 0.0, 0.0]
        }
    );
}

// 射线穿过窗口开口后命中裁剪碎片，从同一原面取得采样边；窗框自身保留硬格身份。
#[test]
fn ray_through_window_opening_gets_clipped_natural_face_source() {
    let frame = Frame::from(root());
    let opening = Query::ray(frame, [12.5, 12.25, 33.25], [0.0, 0.0, -1.5]).unwrap();
    let frame_bar = Query::ray(frame, [12.5, 12.0625, 33.25], [0.0, 0.0, -1.5]).unwrap();
    let terrain = plane_scene(&opening, Some([12, 12, 32]));
    let natural = hit(&opening, &terrain);
    assert_eq!(natural.surface, Surface::Natural);
    assert_eq!(
        natural.natural_face_samples(),
        Some([[12, 12, 31], [12, 12, 32]].map(|coords| WorldPos::new(SpaceId(1), coords)))
    );
    let bar = hit(&frame_bar, &terrain);
    assert!(matches!(bar.surface, Surface::Block { id, .. } if id == window_block()));
    assert!(bar.natural_face_samples().is_none());
}

// 视线穿过模板开口时选中实际自然样本；窗框选的是另一个格和列。
#[test]
fn picking_distinguishes_a_window_bar_from_the_curve_in_its_opening() {
    let frame = Frame::from(root());
    let pick = |y| PickRay::new(frame, [12.5, y, 33.25], [0.0, 0.0, -1.0]).unwrap();
    let opening = pick(12.25);
    let bar = pick(12.0625);
    let window = window_block();
    let rock = NonZeroU16::new(1).unwrap();
    let inside = NaturalSample::from_density(32, rock);
    let sample = |at: [i64; 3]| VoxelSample {
        natural: if at[2] < 32 {
            inside
        } else {
            NaturalSample::from_density(132, rock)
        },
        block: if at == [12, 12, 32] {
            window
        } else {
            BlockId(0)
        },
        ..VoxelSample::AIR
    };
    let terrain = scene(opening.required_chunks(), sample);
    let execute = |ray: PickRay| {
        ray.execute(
            |key| terrain.get(&key),
            |pos| Lookup::Known(sample(pos.coords)),
        )
        .unwrap()
    };
    let pos = |z| WorldPos::new(SpaceId(1), [12, 12, z]);
    assert_eq!(
        execute(opening),
        PickResult::Picked(VoxelPick {
            target: pos(31),
            content: PickedContent::Natural(inside),
            place: None,
        })
    );
    assert_eq!(
        execute(bar),
        PickResult::Picked(VoxelPick {
            target: pos(32),
            content: PickedContent::Block(window),
            place: Some(pos(33)),
        })
    );
}

// 越出归属格的曲面依然用真实跨阈值边；任一端点缺失时报告其位置。
#[test]
fn picking_reads_both_samples_of_the_cross_chunk_surface() {
    let ray = PickRay::new(
        Frame::from(root()),
        [32.375, 12.25, 12.125],
        [-1.0, 0.0, 0.0],
    )
    .unwrap();
    let rock = NonZeroU16::new(1).unwrap();
    let sample = |at: [i64; 3]| VoxelSample {
        natural: NaturalSample::from_density(if at[0] < CHUNK_EDGE { 32 } else { 160 }, rock),
        ..VoxelSample::AIR
    };
    let terrain = scene(ray.required_chunks(), sample);
    let pos = |x| WorldPos::new(SpaceId(1), [x, 12, 12]);
    let (target, neighbor) = (pos(31), pos(32));
    assert_eq!(
        ray.execute(|key| terrain.get(&key), |p| Lookup::Known(sample(p.coords)))
            .unwrap(),
        PickResult::Picked(VoxelPick {
            target,
            content: PickedContent::Natural(sample(target.coords).natural),
            place: Some(neighbor),
        })
    );
    assert_eq!(
        ray.execute(
            |key| terrain.get(&key),
            |p| {
                if p == neighbor {
                    Lookup::NotResident
                } else {
                    Lookup::Known(sample(p.coords))
                }
            }
        )
        .unwrap(),
        PickResult::MissingSample(voxel::MissingSample { source: neighbor })
    );
}

// 起点与实心窗框重叠时不存在可靠的选取面，也不应读取编辑样本。
#[test]
fn picking_from_inside_a_hard_shape_has_no_target() {
    let ray = PickRay::new(Frame::from(root()), [12.0625, 12.5, 12.5], [0.0, 0.0, -1.0]).unwrap();
    let window = window_block();
    let terrain = scene(ray.required_chunks(), |at| VoxelSample {
        block: if at == [12; 3] { window } else { BlockId(0) },
        ..VoxelSample::AIR
    });
    assert_eq!(
        ray.execute(|key| terrain.get(&key), |_| panic!("无表面时无需采样"))
            .unwrap(),
        PickResult::NoTarget
    );
}

// 世界边缘可以选中合法的模板内缩面；外侧的放置格无法寻址。
#[test]
fn picking_an_inset_face_at_the_world_edge_has_no_placement_cell() {
    let target = WorldPos::new(SpaceId(1), [12, 12, i64::MIN]);
    let frame = Frame::from(ChunkKey::containing(target));
    let ray = PickRay::new(frame, [12.0625, 12.5, 0.25], [0.0, 0.0, 1.0]).unwrap();
    let window = window_block();
    let sample = |pos: WorldPos| VoxelSample {
        block: if pos == target { window } else { BlockId(0) },
        ..VoxelSample::AIR
    };
    let terrain = scene(ray.required_chunks(), |at| {
        sample(WorldPos::new(SpaceId(1), at))
    });
    assert_eq!(
        ray.execute(
            |key| terrain.get(&key),
            |pos| {
                assert_eq!(pos, target);
                Lookup::Known(sample(pos))
            }
        )
        .unwrap(),
        PickResult::Picked(VoxelPick {
            target,
            content: PickedContent::Block(window),
            place: None
        }),
    );
}

// 预测工作序号即使相同，硬列实际载荷变化也会使旧求交索引失配。
#[test]
fn payload_matching_rejects_an_altered_hard_column_with_the_same_versions() {
    let key = root();
    let mut inputs = snapshots(&[key], |_| VoxelSample::AIR);
    let tree = InteractionGeometry::build(
        key,
        |key| {
            inputs
                .get(&key)
                .cloned()
                .map_or(Lookup::NotResident, Lookup::Known)
        },
        &mut InteractionScratch::default(),
        16 << 20,
    )
    .unwrap();
    let terrain = TerrainChunk::build(Arc::new(tree)).unwrap();
    assert!(
        terrain.matches_payload(|key| inputs.get(&key).map_or(Lookup::NotResident, Lookup::Known))
    );
    let original = &inputs[&key];
    let mut data = original.data().data().edit();
    data.set_block(ChunkIndex::from_coords([12; 3]).unwrap(), window_block());
    let edited = ChunkSnapshot::baseline(
        original.changed_at().run(),
        key,
        original.generation(),
        ContentChunk::new(Arc::clone(original.data().content()), data.finish()).unwrap(),
    );
    inputs.insert(key, edited);
    let lookup = |key| inputs.get(&key).map_or(Lookup::NotResident, Lookup::Known);
    assert!(
        terrain.matches_confirmed(lookup),
        "预测工作序号复用了同一正式版本的数字"
    );
    assert!(!terrain.matches_payload(lookup));
}

// 胶囊只扫掠邻区块时也要考虑原归属区块的曲面边带。
#[test]
fn capsule_hits_natural_overhang_from_the_neighbor_chunk() {
    let sweep = Query::sweep_capsule(
        Frame::from(root()),
        [32.75, 12.25, 12.125],
        [-0.4, 0.0, 0.0],
        0.1,
        0.125,
    )
    .unwrap();
    let hit = hit(&sweep, &plane_scene(&sweep, None));
    assert!(hit.natural_face_samples().is_none());
    assert_eq!(hit.owner, root());
    assert_eq!(hit.surface, Surface::Natural);
    assert!((hit.fraction - 0.9375).abs() < 1e-4);
    let Contact::Boundary { normal, .. } = hit.contact else {
        panic!("从曲面外进入应有接触法线");
    };
    assert!(normal[0] > 0.99);
}

// 缺少邻侧可能越过边界的形状时，当前区块即使无命中也不能判为畅通。
#[test]
fn missing_overhang_owner_cannot_yield_clear_even_with_the_containing_chunk() {
    let ray = Query::ray(
        Frame::from(root()),
        [32.375, 12.25, 12.125],
        [-0.25, 0.0, 0.0],
    )
    .unwrap();
    let mut terrain = plane_scene(&ray, None);
    assert!(terrain.remove(&root()).is_some());
    assert_eq!(
        ray.execute(|key| terrain.get(&key)).unwrap(),
        QueryResult::NotReady { key: root() }
    );
}

// 无法计算的坐标和超预算覆盖在访问任何地形之前被拒绝。
#[test]
fn rejects_non_finite_query_or_unbounded_candidate_window() {
    let frame = Frame::from(root());
    assert!(matches!(
        Query::ray(frame, [f64::NAN, 0.0, 0.0], [1.0, 0.0, 0.0]),
        Err(QueryError::InvalidInput)
    ));
    assert!(matches!(
        Query::ray(frame, [16.0; 3], [4096.0, 0.0, 0.0]),
        Err(QueryError::CoverageBudget)
    ));
}
