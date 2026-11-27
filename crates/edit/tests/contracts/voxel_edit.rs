use content::ContentRuleError;
use edit::{
    EditCommand, EditContent, EditError, EditPreparation, OpId, Precondition, evaluate_command,
};
use space::ChunkKey;
use voxel::{BlockId, ColumnKind, NaturalId, NaturalSample, VoxelSample};

use super::fixtures::{TestWorld, pos};

// 单格放置方块后再移除，只影响方块列且同格其他列保持不变。
#[test]
fn place_and_remove_block_preserves_other_columns() {
    let mut world = TestWorld::new();
    let p = pos(2, 3, 4);
    world.insert_air(ChunkKey::containing(p));
    world.set_sample(
        p,
        VoxelSample {
            natural: NaturalSample::saturated(world.rock()),
            ..VoxelSample::AIR
        },
    );

    let place = EditCommand::place_voxel(
        OpId::FIRST,
        p,
        EditContent::Block(world.stair()),
        Precondition::None,
    );
    let EditPreparation::Candidate(candidate) =
        evaluate_command(&place, &world.content, &world).expect("允许共存的模板可放入自然体素格")
    else {
        panic!("放置应产生候选");
    };
    let merged = candidate
        .verify_and_merge(&world.content, &world)
        .expect("未并发修改时复核通过");
    for item in merged {
        world.chunks.insert(item.key, item.data);
    }
    let after_place = world.sample(p);
    assert_eq!(after_place.natural, NaturalSample::saturated(world.rock()));
    assert_eq!(after_place.block, world.stair());

    let remove = EditCommand::remove_voxel(
        OpId::FIRST.next().expect("下一操作号"),
        p,
        ColumnKind::Block,
        Precondition::None,
    );
    let EditPreparation::Candidate(candidate) =
        evaluate_command(&remove, &world.content, &world).expect("移除方块列合法")
    else {
        panic!("移除已有方块应产生候选");
    };
    for item in candidate
        .verify_and_merge(&world.content, &world)
        .expect("移除复核通过")
    {
        world.chunks.insert(item.key, item.data);
    }
    let after_remove = world.sample(p);
    assert_eq!(after_remove.block, BlockId(0));
    assert_eq!(after_remove.natural, NaturalSample::saturated(world.rock()));
}

// 独占立方体不能放入自然格，同列已占用也不能隐式覆盖。
#[test]
fn placement_rejects_coexistence_conflict_and_occupied_column() {
    let mut world = TestWorld::new();
    let p_natural = pos(1, 1, 1);
    let p_block = pos(3, 1, 1);
    world.insert_air(ChunkKey::containing(p_natural));
    world.set_sample(
        p_natural,
        VoxelSample {
            natural: NaturalSample::saturated(world.rock()),
            ..VoxelSample::AIR
        },
    );
    world.set_sample(
        p_block,
        VoxelSample {
            block: world.stair(),
            ..VoxelSample::AIR
        },
    );

    let err = evaluate_command(
        &EditCommand::place_voxel(
            OpId::FIRST,
            p_natural,
            EditContent::Block(world.stone()),
            Precondition::None,
        ),
        &world.content,
        &world,
    )
    .expect_err("独占立方体不得与自然材料共存");
    assert_eq!(
        err,
        EditError::CoexistenceConflict {
            pos: p_natural,
            reason: ContentRuleError::BlockWithNatural,
        }
    );

    let err = evaluate_command(
        &EditCommand::place_voxel(
            OpId::FIRST,
            p_block,
            EditContent::Block(world.stone()),
            Precondition::None,
        ),
        &world.content,
        &world,
    )
    .expect_err("同列已有方块不得隐式覆盖");
    assert_eq!(
        err,
        EditError::TargetOccupied {
            pos: p_block,
            column: ColumnKind::Block,
        }
    );
}

// 放置只在液体不能共存时写入液体清除，冲突的新列和清除位于同一候选。
#[test]
fn placing_solid_keeps_compatible_liquid_and_clears_incompatible_liquid() {
    let mut world = TestWorld::new();
    let p = pos(3, 4, 5);
    let key = ChunkKey::containing(p);
    let water = world.water();
    world.set_sample(
        p,
        VoxelSample {
            liquid: water,
            ..VoxelSample::AIR
        },
    );

    for (target, clears) in [
        (EditContent::Block(world.stone()), true),
        (EditContent::Natural(world.rock()), true),
        (EditContent::Block(world.stair()), false),
    ] {
        let command = EditCommand::place_voxel(OpId::FIRST, p, target, Precondition::None);
        let EditPreparation::Candidate(candidate) =
            evaluate_command(&command, &world.content, &world).unwrap()
        else {
            panic!("合法放置必须生成候选");
        };
        let patch = candidate.write_patch(key).unwrap();
        assert_ne!(patch.masks()[target.column().index()], 0);
        assert_eq!(patch.masks()[ColumnKind::Liquid.index()] != 0, clears);
        let merged = candidate.verify_and_merge(&world.content, &world).unwrap();
        assert_eq!(merged.len(), 1);
        let sample = merged[0].data.data().get(voxel::ChunkIndex::containing(p));
        assert_eq!(
            sample.liquid,
            if clears { voxel::LiquidId(0) } else { water }
        );
    }
    assert_eq!(world.sample(p).liquid, water);
}

// 预检包含同空间的显式前置读取，跨空间请求不进入世界访问。
#[test]
fn edit_scope_includes_precondition_and_rejects_another_space() {
    let origin = pos(0, 0, 0);
    let remote = pos(-512, 0, 0);
    let condition = |pos| Precondition::Expect {
        pos,
        content: EditContent::Block(BlockId(0)),
    };
    let command = |precondition| {
        EditCommand::remove_voxel(OpId::FIRST, origin, ColumnKind::Block, precondition)
    };
    let scope = command(condition(remote)).scope().unwrap();
    assert_eq!(
        scope.chunks().collect::<Vec<_>>(),
        [ChunkKey::containing(origin), ChunkKey::containing(remote)]
    );
    assert_eq!(
        command(condition(origin)).scope().unwrap().chunks().count(),
        1
    );

    let cross = command(condition(space::WorldPos::new(
        space::SpaceId(1),
        remote.coords,
    )));
    let world = TestWorld::new();
    assert_eq!(
        cross.scope().unwrap_err(),
        EditError::Space(space::SpaceError::SpaceMismatch)
    );
    assert_eq!(
        evaluate_command(&cross, &world.content, &world).unwrap_err(),
        EditError::Space(space::SpaceError::SpaceMismatch)
    );
}

// 移除空列或自然外部详细密度格返回无变化，且不擦除邻域外部密度。
#[test]
fn remove_empty_or_outside_density_returns_no_change() {
    let mut world = TestWorld::new();
    let p = pos(5, 5, 5);
    world.insert_air(ChunkKey::containing(p));
    let outside = NaturalSample::new(NaturalId(0), 144).expect("外部详细密度合法");
    world.set_sample(
        p,
        VoxelSample {
            natural: outside,
            ..VoxelSample::AIR
        },
    );

    let result = evaluate_command(
        &EditCommand::remove_voxel(OpId::FIRST, p, ColumnKind::Natural, Precondition::None),
        &world.content,
        &world,
    )
    .expect("外部自然格移除不报错");
    assert!(matches!(result, EditPreparation::NoChange));
    assert_eq!(world.sample(p).natural, outside);

    let result = evaluate_command(
        &EditCommand::remove_voxel(OpId::FIRST, p, ColumnKind::Block, Precondition::None),
        &world.content,
        &world,
    )
    .expect("空方块列移除不报错");
    assert!(matches!(result, EditPreparation::NoChange));
}

// 放置空编号、未知内容编号以及未驻留区域必须显式拒绝。
#[test]
fn invalid_content_empty_placement_and_non_resident_are_rejected() {
    let world = TestWorld::new();
    let p = pos(0, 0, 0);

    let err = evaluate_command(
        &EditCommand::place_voxel(
            OpId::FIRST,
            p,
            EditContent::Block(BlockId(0)),
            Precondition::None,
        ),
        &world.content,
        &world,
    )
    .expect_err("空方块编号不得用于放置");
    assert_eq!(err, EditError::EmptyPlacement(ColumnKind::Block));

    let err = evaluate_command(
        &EditCommand::place_voxel(
            OpId::FIRST,
            p,
            EditContent::Block(BlockId(u16::MAX)),
            Precondition::None,
        ),
        &world.content,
        &world,
    )
    .expect_err("未知方块编号必须拒绝");
    assert_eq!(
        err,
        EditError::InvalidContent(ContentRuleError::UnknownBlock(BlockId(u16::MAX)))
    );

    let err = evaluate_command(
        &EditCommand::place_voxel(
            OpId::FIRST,
            p,
            EditContent::Block(world.stone()),
            Precondition::None,
        ),
        &world.content,
        &world,
    )
    .expect_err("未驻留区域必须失败");
    assert_eq!(err, EditError::NotResident(ChunkKey::containing(p)));
}
