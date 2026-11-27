use std::{convert::Infallible, sync::Arc};

use edit::{EditCommand, EditContent, OpId, Precondition};
use space::{RegionId, VoxelBox};
use voxel::{ChunkIndex, Lookup};
use world::{EditPublishError, InterestId, InterestOrder, Residency};

use super::fixtures::{accounting_key, fill_residents, limits, run, shared_generator};

// 有完整边带的编辑把本块和邻块几何配套发布，预留失败时整组事实保持原状。
#[test]
fn publication_reserves_before_installing_voxels_and_adjacent_geometry() {
    let mut world = Residency::new(run(), shared_generator(false), limits(64, 64, 64, 1 << 20));
    let root = accounting_key(0);
    let neighbor = accounting_key(1);
    let bounds = VoxelBox::new(
        root.checked_offset([-1; 3]).unwrap().origin(),
        RegionId::from(root.checked_offset([2, 1, 1]).unwrap()).max_inclusive(),
    )
    .unwrap();
    let id = InterestId(1);
    world
        .set_interest(id, bounds, bounds, 0, InterestOrder::RangeMidpoint)
        .unwrap();
    fill_residents(&mut world);
    let stone = world.content().block_id("verdantor:stone_cube").unwrap();
    let place = |op_id, local| {
        EditCommand::place_voxel(
            op_id,
            root.origin().checked_offset(local).unwrap(),
            EditContent::Block(stone),
            Precondition::None,
        )
    };
    let first = place(OpId::FIRST, [31, 4, 4]);
    let baseline = world.published_at();
    assert!(matches!(
        world.apply_edit(&first, |_, _| Err::<(), _>("背压")),
        Err(EditPublishError::Reservation("背压"))
    ));
    assert_eq!(world.published_at(), baseline);
    assert!(world.interaction(root).is_none());
    assert!(world.interaction(neighbor).is_none());

    let (commit, ()) = world
        .apply_edit(&first, |_, _| Ok::<_, Infallible>(()))
        .unwrap()
        .unwrap();
    let [updated] = commit.chunks() else {
        panic!("仅写入笔刷触及的区块")
    };
    assert_eq!(updated.key(), root);
    assert_eq!(commit.interaction().len(), 2);
    for (key, part) in commit.interaction() {
        assert!(Arc::ptr_eq(part, world.interaction(*key).unwrap()));
        assert!(
            part.natural()
                .sources()
                .matches(|key| world.snapshot_ref(key))
        );
    }
    let part = world.interaction(root).unwrap();
    assert_eq!(part.hard_source().revision_id(), updated.revision_id());
    assert_eq!(
        part.block(ChunkIndex::from_coords([31, 4, 4]).unwrap()),
        stone
    );

    let old_neighbor = Arc::clone(world.interaction(neighbor).unwrap().natural().geometry());
    let second = place(OpId::FIRST.next().unwrap(), [31, 5, 4]);
    world
        .apply_edit(&second, |_, _| Ok::<_, Infallible>(()))
        .unwrap()
        .unwrap();
    assert!(Arc::ptr_eq(
        &old_neighbor,
        world.interaction(neighbor).unwrap().natural().geometry()
    ));
    assert!(world.remove_interest(id));
    assert!(world.interaction(root).is_none());
    assert!(world.interaction(neighbor).is_none());
    assert!(matches!(world.snapshot_ref(root), Lookup::Known(_)));
}
