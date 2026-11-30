use std::{convert::Infallible, sync::Arc};

use edit::{EditCommand, EditContent, EditMode, EditShape, OpId, Precondition};
use space::{ChunkKey, RegionId, SpaceId, VoxelBox, WorldPos};
use voxel::{ChunkIndex, Lookup};
use world::{EditPublishError, InterestId, InterestOrder, Residency};

use super::fixtures::{
    SharedGenerator, accounting_key, fill_residents, limits, run, shared_generator,
};

fn authority() -> Residency<SharedGenerator> {
    let mut world = Residency::new(run(), shared_generator(false), limits(64, 64, 64, 1 << 20));
    let root = accounting_key(0);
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
    world
}

// 单根输出超限和整批超限同属编辑容量，保留具体预算诊断。
#[test]
fn interaction_output_budget_is_an_edit_capacity_failure() {
    let error = world::ResidencyError::Geometry {
        key: accounting_key(0),
        error: mesh::MeshError::OutputBytes {
            required: 8192,
            limit: 4096,
        },
    };
    assert!(error.is_edit_capacity());
    assert!(world::ResidencyError::GeometryBudget.is_edit_capacity());
    assert!(
        !world::ResidencyError::NotResident {
            key: accounting_key(0)
        }
        .is_edit_capacity()
    );
}

// 有完整边带的编辑把本块和邻块几何配套发布，预留失败时整组事实保持原状。
#[test]
fn publication_reserves_before_installing_voxels_and_adjacent_geometry() {
    let mut world = authority();
    let root = accounting_key(0);
    let neighbor = accounting_key(1);
    let id = InterestId(1);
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

// 材质编辑采用新体素和来源，但共享旧曲面载荷，后台复核仍要求草稿载荷准确。
#[test]
fn material_only_edit_reuses_authoritative_surface() {
    let mut world = authority();
    let root = accounting_key(0);
    let position = root.origin().checked_offset([16; 3]).unwrap();
    let rock = world.content().natural_id("verdantor:rock").unwrap();
    let soil = world.content().natural_id("verdantor:soil").unwrap();
    let place = EditCommand::place_voxel(
        OpId::FIRST,
        position,
        EditContent::Natural(rock),
        Precondition::None,
    );
    world
        .apply_edit(&place, |_, _| Ok::<_, Infallible>(()))
        .unwrap()
        .unwrap();
    let before = Arc::clone(world.interaction(root).unwrap().natural().geometry());
    let candidate = world
        .freeze_edit(EditCommand {
            op_id: OpId::FIRST.next().unwrap(),
            shape: EditShape::Voxel(position),
            mode: EditMode::Paint(soil),
            precondition: Precondition::None,
        })
        .unwrap()
        .prepare()
        .unwrap();
    let (commit, ()) = world
        .publish_candidate(&candidate, |_, _| Ok::<_, Infallible>(()))
        .unwrap()
        .unwrap();
    let current = world.interaction(root).unwrap();
    assert!(Arc::ptr_eq(&before, current.natural().geometry()));
    assert_eq!(current.hard_source().changed_at(), commit.point());
    assert!(
        current
            .natural()
            .sources()
            .matches(|key| world.snapshot_ref(key))
    );
    assert!(
        matches!(world.sample(position), Lookup::Known(cell) if cell.sample().natural.material() == soil)
    );
}

// 后台暂定序号可与另一提交相同；实际依赖不变时采用时绑定到新的正式序号。
#[test]
fn prepared_geometry_rebinds_after_an_unrelated_publish() {
    let mut world = authority();
    let root = accounting_key(0);
    let stone = world.content().block_id("verdantor:stone_cube").unwrap();
    let frozen = world
        .freeze_edit(EditCommand::place_voxel(
            OpId::FIRST,
            root.origin().checked_offset([31, 4, 4]).unwrap(),
            EditContent::Block(stone),
            Precondition::None,
        ))
        .unwrap();
    assert!(frozen.work_upper_bound().1 >= 2);
    let candidate = std::thread::spawn(move || frozen.prepare())
        .join()
        .unwrap()
        .unwrap();
    let other = root.checked_offset([-1, -1, -1]).unwrap();
    let edit = EditCommand::place_voxel(
        OpId::FIRST.next().unwrap(),
        other.origin(),
        EditContent::Block(stone),
        Precondition::None,
    );
    world
        .apply_edit(&edit, |_, _| Ok::<_, Infallible>(()))
        .unwrap()
        .unwrap();
    let at = world.published_at().next().unwrap();
    let (commit, ()) = world
        .publish_candidate(&candidate, |_, _| Ok::<_, Infallible>(()))
        .unwrap()
        .unwrap();
    assert_eq!(commit.point(), at);
    assert_eq!(
        world.interaction(root).unwrap().hard_source().changed_at(),
        at
    );
    assert!(
        world
            .interaction(root)
            .unwrap()
            .natural()
            .sources()
            .matches(|key| world.snapshot_ref(key))
    );
}

// 同块不相交液体编辑不会让后台固体候选误报几何冲突，正式硬来源含两笔变化。
#[test]
fn prepared_geometry_can_publish_across_an_unrelated_liquid_edit_in_the_same_chunk() {
    let mut world = authority();
    let root = accounting_key(0);
    let solid = root.origin().checked_offset([3; 3]).unwrap();
    let fluid = root.origin().checked_offset([24; 3]).unwrap();
    let stone = world.content().block_id("verdantor:stone_cube").unwrap();
    let water = world
        .content()
        .liquid_id(&content::LiquidState {
            kind: content::StableName::new("verdantor:water").unwrap(),
            form: content::LiquidForm::Source,
        })
        .unwrap();
    let place =
        |pos, content| EditCommand::place_voxel(OpId::FIRST, pos, content, Precondition::None);
    let candidate = world
        .freeze_edit(place(solid, EditContent::Block(stone)))
        .unwrap()
        .prepare()
        .unwrap();
    world
        .apply_edit(&place(fluid, EditContent::Liquid(water)), |_, _| {
            Ok::<_, Infallible>(())
        })
        .unwrap()
        .unwrap();
    let next = world.published_at().next().unwrap();
    let (commit, ()) = world
        .publish_candidate(&candidate, |_, _| Ok::<_, Infallible>(()))
        .unwrap()
        .unwrap();
    assert_eq!(commit.point(), next);
    assert!(matches!(world.sample(solid), Lookup::Known(cell) if cell.sample().block == stone));
    assert!(matches!(world.sample(fluid), Lookup::Known(cell) if cell.sample().liquid == water));
    let geometry = world.interaction(root).unwrap();
    assert_eq!(
        geometry.hard_source().revision_id(),
        commit.chunks()[0].revision_id()
    );
    assert!(
        geometry
            .natural()
            .sources()
            .matches(|key| world.snapshot_ref(key))
    );
}

// 几何的额外读取独立于纯编辑读集；相邻硬形状变化使整批发布冲突。
#[test]
fn prepared_geometry_checks_reads_outside_the_edit_scope() {
    let mut world = authority();
    let root = accounting_key(0);
    let neighbor = accounting_key(1);
    let stone = world.content().block_id("verdantor:stone_cube").unwrap();
    let target = root.origin().checked_offset([31, 4, 4]).unwrap();
    let frozen = world
        .freeze_edit(EditCommand::place_voxel(
            OpId::FIRST,
            target,
            EditContent::Block(stone),
            Precondition::None,
        ))
        .unwrap();
    let candidate = frozen.prepare().unwrap();
    let edit = EditCommand::place_voxel(
        OpId::FIRST.next().unwrap(),
        neighbor.origin(),
        EditContent::Block(stone),
        Precondition::None,
    );
    world
        .apply_edit(&edit, |_, _| Ok::<_, Infallible>(()))
        .unwrap()
        .unwrap();
    let previous = world.published_at();
    assert!(
        matches!(world.publish_candidate(&candidate, |_, _| Err::<(), _>("不得预留")),
        Err(EditPublishError::Residency(world::ResidencyError::PublicationConflict { key })) if key == neighbor)
    );
    assert_eq!(world.published_at(), previous);
    assert!(matches!(world.sample(target), Lookup::Known(cell) if cell.sample().block.0 == 0));
}

// 已驻留且邻域完整的区块可在没有加载兴趣时准备并缓存交互几何。
#[test]
fn on_demand_interaction_geometry_prepares_non_desired_resident_root() {
    let mut world = authority();
    let root = accounting_key(0);
    assert!(world.remove_interest(InterestId(1)));
    let desired = world.desired_len();
    let prepared = world.prepare_interaction_geometry(root).unwrap();
    let cached = world.interaction(root).unwrap();
    assert!(Arc::ptr_eq(&prepared, cached));
    assert_eq!(world.desired_len(), desired);
    assert!(
        prepared
            .natural()
            .sources()
            .matches(|key| world.snapshot_ref(key))
    );
}

// 任一合法邻域来源未驻留时按需准备失败，且不留下部分几何缓存。
#[test]
fn on_demand_interaction_geometry_rejects_missing_neighborhood() {
    let mut world = Residency::new(run(), shared_generator(false), limits(4, 4, 4, 1 << 20));
    let root = accounting_key(0);
    let bounds = VoxelBox::new(root.origin(), RegionId::from(root).max_inclusive()).unwrap();
    world
        .set_interest(
            InterestId(1),
            bounds,
            bounds,
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    fill_residents(&mut world);

    assert!(matches!(
        world.prepare_interaction_geometry(root),
        Err(world::ResidencyError::NotResident { key }) if key != root
    ));
    assert!(world.interaction(root).is_none());
}

// 世界边界外的来源沿用几何邻域对不可寻址区块的合法延拓。
#[test]
fn on_demand_interaction_geometry_accepts_world_boundary_extension() {
    let mut world = Residency::new(run(), shared_generator(false), limits(16, 16, 16, 1 << 20));
    let root = ChunkKey::containing(WorldPos::new(SpaceId(1), [i64::MAX; 3]));
    let minimum = root.checked_offset([-1; 3]).unwrap();
    let bounds = VoxelBox::new(minimum.origin(), RegionId::from(root).max_inclusive()).unwrap();
    world
        .set_interest(
            InterestId(1),
            bounds,
            bounds,
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    fill_residents(&mut world);

    assert!(world.prepare_interaction_geometry(root).is_ok());
}

// 固体实际差异使命中来源缓存失效，邻域之外的缓存继续保持原 Arc。
#[test]
fn solid_publish_invalidates_only_affected_on_demand_geometry() {
    let mut world = authority();
    let root = accounting_key(0);
    let unaffected = accounting_key(1);
    assert!(world.remove_interest(InterestId(1)));
    let old_root = world.prepare_interaction_geometry(root).unwrap();
    let old_unaffected = world.prepare_interaction_geometry(unaffected).unwrap();
    let stone = world.content().block_id("verdantor:stone_cube").unwrap();
    let edit = EditCommand::place_voxel(
        OpId::FIRST,
        root.origin().checked_offset([16; 3]).unwrap(),
        EditContent::Block(stone),
        Precondition::None,
    );

    world
        .apply_edit(&edit, |_, _| Ok::<_, Infallible>(()))
        .unwrap()
        .unwrap();

    assert!(world.interaction(root).is_none());
    assert!(Arc::ptr_eq(
        &old_unaffected,
        world.interaction(unaffected).unwrap()
    ));
    assert!(!Arc::ptr_eq(
        &old_root,
        &world.prepare_interaction_geometry(root).unwrap()
    ));
}

// 邻块边带固体变化会失效非需求根，重新准备后来源清单绑定当前快照。
#[test]
fn adjacent_solid_publish_invalidates_non_desired_interaction_geometry() {
    let mut world = authority();
    let root = accounting_key(0);
    let neighbor = accounting_key(1);
    assert!(world.remove_interest(InterestId(1)));
    let previous = world.prepare_interaction_geometry(root).unwrap();
    let stone = world.content().block_id("verdantor:stone_cube").unwrap();
    let edit = EditCommand::place_voxel(
        OpId::FIRST,
        neighbor.origin().checked_offset([0, 16, 16]).unwrap(),
        EditContent::Block(stone),
        Precondition::None,
    );
    world
        .apply_edit(&edit, |_, _| Ok::<_, Infallible>(()))
        .unwrap()
        .unwrap();

    assert!(world.interaction(root).is_none());
    let current = world.prepare_interaction_geometry(root).unwrap();
    assert!(!Arc::ptr_eq(&previous, &current));
    assert!(
        current
            .natural()
            .sources()
            .matches(|key| world.snapshot_ref(key))
    );
}
