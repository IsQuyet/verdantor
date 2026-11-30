use std::{collections::HashMap, convert::Infallible};

use edit::{EditCommand, EditContent, OpId, Precondition};
use query::{Query, QueryResult, Surface, TerrainChunk};
use space::{CHUNK_EDGE, ChunkKey, Frame, RegionId, VoxelBox};
use voxel::ColumnKind;
use world::{EditPublishError, InstallOutcome, InterestId, InterestOrder, Residency};
use worldgen::Scratch;

use super::fixtures::{CountedTerrain, config, key, run, source};

fn terrain(
    authority: &mut Residency<CountedTerrain>,
    query: &Query,
) -> HashMap<ChunkKey, TerrainChunk> {
    query
        .required_chunks()
        .map(|key| {
            let geometry = authority.prepare_interaction_geometry(key).unwrap();
            (key, TerrainChunk::build(geometry).unwrap())
        })
        .collect()
}

// 越过区块接缝的扫掠只在权威发布成功后看到开口，保留的旧视图仍看到原障碍。
#[test]
fn capsule_crosses_chunk_seam_only_after_the_obstacle_removal_publishes() {
    let root = key(0);
    let neighbor = key(1);
    let mut world = Residency::new(run(), source(false), config().residency);
    let bounds = VoxelBox::new(
        root.checked_offset([-1; 3]).unwrap().origin(),
        RegionId::from(root.checked_offset([2, 1, 1]).unwrap()).max_inclusive(),
    )
    .unwrap();
    world
        .set_interest(
            InterestId(1),
            bounds,
            bounds,
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    let mut scratch = Scratch::default();
    loop {
        let jobs = world.load_requests(usize::MAX).unwrap();
        if jobs.is_empty() {
            break;
        }
        for job in jobs {
            assert_eq!(
                world.complete(job.run(&mut scratch)).unwrap(),
                InstallOutcome::Installed
            );
        }
    }
    let block = world.content().block_id("verdantor:stone_cube").unwrap();
    let target = root.origin().checked_offset([CHUNK_EDGE, 12, 12]).unwrap();
    world
        .apply_edit(
            &EditCommand::place_voxel(
                OpId::FIRST,
                target,
                EditContent::Block(block),
                Precondition::None,
            ),
            |_, _| Ok::<_, Infallible>(()),
        )
        .unwrap()
        .unwrap();
    let sweep = Query::sweep_capsule(
        Frame::from(root),
        [30.5, 12.5, 12.5],
        [4.0, 0.0, 0.0],
        0.2,
        0.25,
    )
    .unwrap();
    assert_eq!(
        sweep.required_chunks().collect::<Vec<_>>(),
        [root, neighbor]
    );
    let frozen_before = terrain(&mut world, &sweep);
    let before = sweep.execute(|key| frozen_before.get(&key)).unwrap();
    let QueryResult::Hit(hit) = before else {
        panic!("权威障碍应挡住胶囊");
    };
    assert_eq!(hit.owner, neighbor);
    assert!(matches!(hit.surface, Surface::Block { id, .. } if id == block));
    assert!((hit.fraction - 0.3125).abs() < 1e-5);

    let remove = EditCommand::remove_voxel(
        OpId::FIRST.next().unwrap(),
        target,
        ColumnKind::Block,
        Precondition::None,
    );
    let previous = world.published_at();
    assert!(matches!(
        world.apply_edit(&remove, |_, _| Err::<(), _>("保存背压")),
        Err(EditPublishError::Reservation("保存背压"))
    ));
    assert_eq!(world.published_at(), previous);
    let rejected = terrain(&mut world, &sweep);
    assert_eq!(sweep.execute(|key| rejected.get(&key)).unwrap(), before);

    let (commit, ()) = world
        .apply_edit(&remove, |_, _| Ok::<_, Infallible>(()))
        .unwrap()
        .unwrap();
    assert_eq!(world.published_at(), commit.point());
    let frozen_after = terrain(&mut world, &sweep);
    assert_eq!(
        sweep.execute(|key| frozen_after.get(&key)).unwrap(),
        QueryResult::Clear
    );
    assert_eq!(
        sweep.execute(|key| frozen_before.get(&key)).unwrap(),
        before
    );
}
