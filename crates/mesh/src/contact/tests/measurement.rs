use std::{cell::Cell, collections::HashMap, hint::black_box, sync::Arc, time::Instant};

use content::{BlockState, ContentChunk, PackSource, QuarterTurn, StableName, compile};
use space::{ChunkKey, SpaceId};
use voxel::{BlockId, BrickPosition, ChunkIndex, Lookup};
use world_state::{
    ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, RunEpoch, WorldId, WorldRun,
};
use worldgen::{Generator, TerrainBindings, TerrainGenerator, TerrainParameters};

use crate::{
    BlockNeighborhood, ChunkNeighborhood, ContactScratch, NaturalMesh, SurfaceScratch, surface_nets,
};

use super::super::extract::contact_surface_with;

#[derive(Clone, Copy, Default, Debug)]
pub(in crate::contact) struct Work {
    pub collect_calls: usize,
    pub candidate_cells: usize,
    pub proof_bricks: usize,
    pub proven_domains: usize,
    pub registration_attempts: usize,
    pub new_bricks: usize,
    pub shape_cells: usize,
}

thread_local! {
    static WORK: Cell<Work> = Cell::default();
}

pub(in crate::contact) fn record(update: impl FnOnce(&mut Work)) {
    WORK.with(|state| {
        let mut value = state.get();
        update(&mut value);
        state.set(value);
    });
}

#[derive(Debug, Clone, Copy)]
enum Scenario {
    Air,
    Mixed,
    Template,
}

struct Fixture {
    natural: ChunkNeighborhood,
    blocks: BlockNeighborhood,
    mesh: NaturalMesh,
    snapshots: HashMap<ChunkKey, ChunkSnapshot>,
}

struct Candidate {
    key: ChunkKey,
    mesh: NaturalMesh,
}

fn generator() -> TerrainGenerator {
    let source = PackSource::parse(
        include_str!("../../../../../content/verdantor.base/manifest.json"),
        include_str!("../../../../../content/verdantor.base/definitions.json"),
    )
    .unwrap();
    let parameters = TerrainParameters::default();
    assert_eq!(parameters.seed, 0);
    let generator = TerrainGenerator::new(
        Arc::new(compile(&[source]).unwrap()),
        parameters,
        &TerrainBindings::default(),
    )
    .unwrap();
    println!(
        "generator,{parameters:?},{:?},source_root={}",
        generator.input_id(SpaceId(1)),
        env!("CARGO_MANIFEST_DIR")
    );
    generator
}

fn candidates(generator: &TerrainGenerator) -> (Vec<Candidate>, HashMap<ChunkKey, ChunkSnapshot>) {
    let mut snapshots = HashMap::new();
    let mut scratch = worldgen::Scratch::default();
    let mut candidates = Vec::new();
    let run = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(43)),
        epoch: RunEpoch::FIRST,
    };
    for x in [-4, 0, 4] {
        for z in [-4, 0, 4] {
            for y in [-3, -2, -1, 0, 1] {
                let key = ChunkKey::new(SpaceId(1), [x, y, z]).unwrap();
                let natural = ChunkNeighborhood::gather(key, |key| {
                    Lookup::Known(
                        snapshots
                            .entry(key)
                            .or_insert_with(|| {
                                ChunkSnapshot::baseline(
                                    run,
                                    key,
                                    generator.input_id(key.space()),
                                    generator.chunk(key, &mut scratch).unwrap(),
                                )
                            })
                            .clone(),
                    )
                })
                .unwrap();
                let mesh = surface_nets(&natural, &mut SurfaceScratch::default()).unwrap();
                println!(
                    "candidate,{x},{y},{z},{}",
                    mesh.geometry().indices().len() / 3
                );
                if !mesh.geometry().indices().is_empty() {
                    candidates.push(Candidate { key, mesh });
                }
            }
        }
    }
    (candidates, snapshots)
}

fn select(candidates: &[Candidate]) -> Vec<usize> {
    let mut selected = Vec::new();
    for deep in [true, false] {
        let mut indices = (0..candidates.len())
            .filter(|&index| (candidates[index].key.coords()[1] <= -2) == deep)
            .collect::<Vec<_>>();
        indices.sort_by_key(|&index| {
            (
                candidates[index].mesh.geometry().indices().len(),
                candidates[index].key.coords(),
            )
        });
        if indices.is_empty() {
            continue;
        }
        for rank in [
            0,
            indices.len() / 3,
            2 * indices.len() / 3,
            indices.len() - 1,
        ] {
            if !selected.contains(&indices[rank]) {
                selected.push(indices[rank]);
            }
        }
    }
    let mut rest = (0..candidates.len()).collect::<Vec<_>>();
    rest.sort_by_key(|&index| {
        (
            candidates[index].mesh.geometry().indices().len(),
            candidates[index].key.coords(),
        )
    });
    for index in rest {
        if selected.len() == 8 {
            break;
        }
        if !selected.contains(&index) {
            selected.push(index);
        }
    }
    assert_eq!(selected.len(), 8);
    selected
}

fn edited(snapshot: &ChunkSnapshot, scenario: Scenario) -> ChunkSnapshot {
    if matches!(scenario, Scenario::Air) {
        return snapshot.clone();
    }
    let content = snapshot.data().content();
    let cube = content.block_id("verdantor:stone_cube").unwrap();
    let turns = [
        QuarterTurn::R0,
        QuarterTurn::R90,
        QuarterTurn::R180,
        QuarterTurn::R270,
    ];
    let names = ["stone_stair", "stone_thin_wall", "stone_window_frame"];
    let templates: [[BlockId; 4]; 3] = std::array::from_fn(|kind| {
        std::array::from_fn(|turn| {
            content
                .block_state_id(&BlockState {
                    kind: StableName::new(format!("verdantor:{}", names[kind])).unwrap(),
                    rotation: turns[turn],
                })
                .unwrap()
        })
    });
    let mut editor = snapshot.data().data().edit();
    let mut mask = 0;
    for index in ChunkIndex::all() {
        let [x, y, z] = std::array::from_fn::<_, 3, _>(|axis| {
            snapshot.key().coords()[axis] * space::CHUNK_EDGE + i64::from(index.coords()[axis])
        });
        if (31 * x + 17 * y + 13 * z).rem_euclid(23) != 0 {
            continue;
        }
        let sample = snapshot.data().data().get(index);
        let block = match scenario {
            Scenario::Mixed if (32..=224).contains(&sample.natural.density()) => {
                if !sample.natural.is_inside() && sample.liquid.0 == 0 {
                    cube
                } else {
                    templates[0][usize::try_from((x + y + z).rem_euclid(4)).unwrap()]
                }
            }
            Scenario::Template if (32..=224).contains(&sample.natural.density()) => {
                templates[usize::try_from((x - y + z).rem_euclid(3)).unwrap()]
                    [usize::try_from((x + y + z).rem_euclid(4)).unwrap()]
            }
            _ => continue,
        };
        editor.set_block(index, block);
        mask |= 1 << index.split().0.linear();
    }
    if mask == 0 {
        return snapshot.clone();
    }
    let sequence = CommitSeq::new(1);
    ChunkSnapshot::new(
        snapshot.key(),
        snapshot.generation(),
        ContentChunk::new(Arc::clone(content), editor.finish()).unwrap(),
        [
            ColumnVersion::BASELINE,
            ColumnVersion::from_commit(sequence),
            ColumnVersion::BASELINE,
        ],
        CommitPoint::new(snapshot.changed_at().run(), sequence),
        snapshot
            .brick_changes()
            .advanced(sequence, [0, mask, 0])
            .unwrap(),
    )
    .unwrap()
}

fn fixture(
    candidate: &Candidate,
    baseline: &HashMap<ChunkKey, ChunkSnapshot>,
    scenario: Scenario,
) -> Fixture {
    let key = candidate.key;
    let mut snapshots = HashMap::new();
    let blocks = BlockNeighborhood::gather(key, |key| {
        let snapshot = edited(&baseline[&key], scenario);
        snapshots.insert(key, snapshot.clone());
        Lookup::Known(snapshot)
    })
    .unwrap();
    let natural =
        ChunkNeighborhood::gather(key, |key| Lookup::Known(snapshots[&key].clone())).unwrap();
    let rebound = surface_nets(&natural, &mut SurfaceScratch::default()).unwrap();
    assert_eq!(
        candidate.mesh.geometry().vertices(),
        rebound.geometry().vertices()
    );
    assert_eq!(
        candidate.mesh.geometry().indices(),
        rebound.geometry().indices()
    );
    let mesh = candidate.mesh.with_sources(rebound.sources().clone());
    assert!(Arc::ptr_eq(mesh.geometry(), candidate.mesh.geometry()));
    Fixture {
        natural,
        blocks,
        mesh,
        snapshots,
    }
}

#[inline(never)]
fn call<const AIR: bool, const COUNT: bool>(
    fixture: &Fixture,
    scratch: &mut ContactScratch,
) -> NaturalMesh {
    contact_surface_with::<AIR, COUNT>(
        black_box(&fixture.natural),
        black_box(&fixture.blocks),
        black_box(&fixture.mesh),
        black_box(scratch),
        usize::MAX,
    )
    .unwrap()
}

fn report_blocks(index: usize, fixture: &Fixture, scenario: Scenario) {
    let cube = fixture
        .blocks
        .content()
        .block_id("verdantor:stone_cube")
        .unwrap();
    let mut counts = [0_usize; 3];
    for snapshot in fixture.snapshots.values() {
        for cell in ChunkIndex::all() {
            let block = snapshot.data().data().get(cell).block;
            counts[if block.0 == 0 {
                0
            } else if block == cube {
                1
            } else {
                2
            }] += 1;
        }
    }
    println!(
        "blocks,{index},air={},cubes={},templates={}",
        counts[0], counts[1], counts[2]
    );
    if !matches!(scenario, Scenario::Air) {
        assert!(counts[1] + counts[2] > 0);
    }
}

fn validate(index: usize, fixture: &Fixture, scenario: Scenario) {
    report_blocks(index, fixture, scenario);
    let mut outcomes = Vec::new();
    for air in [false, true] {
        WORK.set(Work::default());
        let mut scratch = ContactScratch::default();
        let result = if air {
            call::<true, true>(fixture, &mut scratch)
        } else {
            call::<false, true>(fixture, &mut scratch)
        };
        let work = WORK.get();
        assert!(
            result
                .sources()
                .matches(|key| Lookup::Known(&fixture.snapshots[&key]))
        );
        println!(
            "work,{index},{air},{work:?},reused={},vertices={},triangles={},output_bytes={},scratch_bytes={}",
            Arc::ptr_eq(result.geometry(), fixture.mesh.geometry()),
            result.geometry().vertices().len(),
            result.geometry().indices().len() / 3,
            result.memory_usage().total_bytes(),
            scratch.memory_usage().total_bytes()
        );
        outcomes.push((result, work));
    }
    assert_eq!(
        outcomes[0].0.geometry().vertices(),
        outcomes[1].0.geometry().vertices()
    );
    assert_eq!(
        outcomes[0].0.geometry().indices(),
        outcomes[1].0.geometry().indices()
    );
    assert_eq!(outcomes[0].0.memory_usage(), outcomes[1].0.memory_usage());
    assert_eq!(outcomes[0].1.candidate_cells, outcomes[1].1.candidate_cells);
    assert_eq!(outcomes[0].1.new_bricks, outcomes[1].1.new_bricks);
    for (&key, baseline) in &fixture.snapshots {
        for position in BrickPosition::all() {
            let sequence = CommitSeq::new(2);
            let changed = ChunkSnapshot::new(
                key,
                baseline.generation(),
                baseline.data().clone(),
                [
                    ColumnVersion::BASELINE,
                    ColumnVersion::from_commit(sequence),
                    ColumnVersion::BASELINE,
                ],
                CommitPoint::new(baseline.changed_at().run(), sequence),
                baseline
                    .brick_changes()
                    .advanced(sequence, [0, 1 << position.linear(), 0])
                    .unwrap(),
            )
            .unwrap();
            let lookup = |requested| {
                Lookup::Known(if requested == key {
                    &changed
                } else {
                    &fixture.snapshots[&requested]
                })
            };
            assert_eq!(
                outcomes[0].0.sources().matches(lookup),
                outcomes[1].0.sources().matches(lookup)
            );
        }
    }
    for limit in [0, outcomes[0].0.memory_usage().total_bytes()] {
        let a = contact_surface_with::<true, false>(
            &fixture.natural,
            &fixture.blocks,
            &fixture.mesh,
            &mut ContactScratch::default(),
            limit,
        );
        let b = contact_surface_with::<false, false>(
            &fixture.natural,
            &fixture.blocks,
            &fixture.mesh,
            &mut ContactScratch::default(),
            limit,
        );
        assert_eq!(a.err(), b.err());
    }
}

fn measure(fixtures: &[Fixture]) {
    let mut scratches = fixtures
        .iter()
        .map(|fixture| {
            let mut pair = [ContactScratch::default(), ContactScratch::default()];
            for _ in 0..8 {
                drop(call::<false, false>(fixture, &mut pair[0]));
                drop(call::<true, false>(fixture, &mut pair[1]));
            }
            pair
        })
        .collect::<Vec<_>>();
    for round in 0..2 {
        for (index, fixture) in fixtures.iter().enumerate() {
            for block in 0..32 {
                let order = if (block + round) % 2 == 0 {
                    [false, true, true, false]
                } else {
                    [true, false, false, true]
                };
                for (slot, air) in order.into_iter().enumerate() {
                    let scratch = &mut scratches[index][usize::from(air)];
                    let started = Instant::now();
                    let result = if air {
                        call::<true, false>(fixture, scratch)
                    } else {
                        call::<false, false>(fixture, scratch)
                    };
                    let elapsed = started.elapsed();
                    black_box(&result);
                    println!(
                        "timing,{index},{round},{block},{slot},{air},{}",
                        elapsed.as_nanos()
                    );
                    drop(result);
                }
            }
        }
    }
}

// 同一真实自然几何和冻结事实上的完整接触单项开关，计数及装配均在计时外。
#[test]
#[ignore = "显式 release/no-default 运行真实 seed0 接触配对测量"]
fn production_terrain_contact_pairs() -> Result<(), &'static str> {
    if cfg!(feature = "profiling") {
        return Err("请关闭 profiling 与 Tracy 后运行计时");
    }
    let generator = generator();
    let (candidates, snapshots) = candidates(&generator);
    let selected = select(&candidates);
    let mut fixtures = Vec::new();
    for selected in selected {
        let candidate = &candidates[selected];
        println!(
            "selected,{:?},{}",
            candidate.key.coords(),
            candidate.mesh.geometry().indices().len() / 3
        );
        for scenario in [Scenario::Air, Scenario::Mixed, Scenario::Template] {
            let fixture = fixture(candidate, &snapshots, scenario);
            println!(
                "fixture,{},{scenario:?},{:?},{}",
                fixtures.len(),
                candidate.key.coords(),
                fixture.mesh.geometry().indices().len() / 3
            );
            validate(fixtures.len(), &fixture, scenario);
            fixtures.push(fixture);
        }
    }
    measure(&fixtures);
    Ok(())
}
