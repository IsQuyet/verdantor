use edit::{
    EditCommand, EditContent, EditError, EditMode, EditShape, OpId, Precondition, SphereBrush,
    evaluate_command, prepare_command,
};
use space::ChunkKey;
use voxel::{ChunkIndex, ColumnKind, LiquidId, NaturalId, NaturalSample, VoxelSample};

use super::fixtures::{TestWorld, pos};

fn command(shape: EditShape, mode: EditMode) -> EditCommand {
    EditCommand {
        op_id: OpId::FIRST,
        shape,
        mode,
        precondition: Precondition::None,
    }
}

// 区域固体笔刷跨块一次计算结果，保留已有硬内容并清除实际放置格的水。
#[test]
fn box_skips_occupied_cells_and_clears_water_in_the_same_candidate() {
    let mut world = TestWorld::new();
    let occupied = pos(31, 8, 8);
    let water = pos(32, 8, 8);
    let empty = pos(33, 8, 8);
    let left = pos(30, 8, 8);
    world.set_sample(
        occupied,
        VoxelSample {
            block: world.stair(),
            ..VoxelSample::AIR
        },
    );
    world.set_sample(
        water,
        VoxelSample {
            liquid: world.water(),
            ..VoxelSample::AIR
        },
    );
    let edit = command(
        EditShape::Box {
            min: left,
            size: [4, 1, 1],
        },
        EditMode::Place(EditContent::Block(world.stone())),
    );
    let candidate = prepare_command(&edit, &world.content, &world).unwrap();
    assert_eq!(candidate.write_chunks().count(), 2);
    assert_eq!(world.sample(water).liquid, world.water());
    for item in candidate.verify_and_merge(&world.content, &world).unwrap() {
        world.chunks.insert(item.key, item.data);
    }
    assert_eq!(world.sample(occupied).block, world.stair());
    for p in [water, empty, left] {
        assert_eq!(world.sample(p).block, world.stone());
        assert_eq!(world.sample(p).liquid, LiquidId(0));
    }
}

// 球形挖除保留仍在内部的材料，保留外侧详细密度，且在很远坐标仍取正确格心。
#[test]
fn sphere_carve_uses_cell_centers_and_preserves_the_remaining_material() {
    let mut world = TestWorld::new();
    let x = (1_i64 << 60) + 16;
    let center = pos(x, 16, 16);
    let shape = EditShape::Sphere(SphereBrush::new(center, [0.5; 3], 1.5).unwrap());
    for offset in 0..=4 {
        world.set_sample(
            pos(x + offset, 16, 16),
            VoxelSample {
                natural: NaturalSample::saturated(world.rock()),
                ..VoxelSample::AIR
            },
        );
    }
    let candidate = prepare_command(
        &command(shape, EditMode::CarveSmooth),
        &world.content,
        &world,
    )
    .unwrap();
    let merged = candidate.verify_and_merge(&world.content, &world).unwrap();
    let data = merged[0].data.data();
    for (offset, density, material) in [
        (0, 224, NaturalId(0)),
        (1, 160, NaturalId(0)),
        (2, 96, world.rock()),
        (3, 32, world.rock()),
        (4, 0, world.rock()),
    ] {
        let sample = data
            .get(ChunkIndex::containing(pos(x + offset, 16, 16)))
            .natural;
        assert_eq!((sample.density(), sample.material()), (density, material));
    }
    assert_eq!(
        candidate.read_masks(ChunkKey::containing(center))[1..],
        [0, 0]
    );
}

// 冻结占用只产生读取证据；撤除原方块后，同一证据必须判断为冲突。
#[test]
fn checked_rejection_retains_the_brick_that_proved_occupancy() {
    let mut world = TestWorld::new();
    let target = pos(8, 8, 8);
    let stone = world.stone();
    world.set_sample(
        target,
        VoxelSample {
            block: stone,
            ..VoxelSample::AIR
        },
    );
    let request = EditCommand::place_voxel(
        OpId::FIRST,
        target,
        EditContent::Block(stone),
        Precondition::None,
    );
    let edit::CheckedEdit::Rejected { reason, reads } =
        edit::prepare_checked_command(&request, &world.content, &world).unwrap()
    else {
        panic!("占用必须产生带读集的拒绝");
    };
    assert!(matches!(reason, EditError::TargetOccupied { .. }));
    assert!(
        reads
            .verify_and_merge(&world.content, &world)
            .unwrap()
            .is_empty()
    );
    world.set_sample(target, VoxelSample::AIR);
    assert!(matches!(
        reads.verify_and_merge(&world.content, &world),
        Err(edit::RevalidateError::BrickConflict {
            column: ColumnKind::Block,
            ..
        })
    ));
}

// 挖除在正距离量化为 255 时仍保留负距离的有效一档贡献。
#[test]
fn carve_uses_negative_distance_before_saturation() {
    let mut world = TestWorld::new();
    let center = pos(12, 12, 12);
    let inner = pos(15, 12, 12);
    world.set_sample(
        inner,
        VoxelSample {
            natural: NaturalSample::saturated(world.rock()),
            ..VoxelSample::AIR
        },
    );
    let shape = EditShape::Sphere(SphereBrush::new(center, [0.5; 3], 65.0 / 64.0).unwrap());
    let candidate = prepare_command(
        &command(shape, EditMode::CarveSmooth),
        &world.content,
        &world,
    )
    .unwrap();
    let merged = candidate.verify_and_merge(&world.content, &world).unwrap();
    let actual = merged[0].data.data().get(ChunkIndex::containing(inner));
    assert_eq!(actual.natural, NaturalSample::new(world.rock(), 1).unwrap());
}

// 挖除先取距离负值；外侧半档边界 +1/128 格按现有量化落在等值面，并清除材料。
#[test]
fn carve_negative_half_step_encodes_the_outside_surface() {
    let mut world = TestWorld::new();
    let center = pos(12, 12, 12);
    let target = pos(13, 12, 12);
    world.set_sample(
        target,
        VoxelSample {
            natural: NaturalSample::saturated(world.rock()),
            ..VoxelSample::AIR
        },
    );
    let shape = EditShape::Sphere(SphereBrush::new(center, [0.5; 3], 127.0 / 128.0).unwrap());
    let candidate = prepare_command(
        &command(shape, EditMode::CarveSmooth),
        &world.content,
        &world,
    )
    .unwrap();
    let merged = candidate.verify_and_merge(&world.content, &world).unwrap();
    let sample = merged[0]
        .data
        .data()
        .get(ChunkIndex::containing(target))
        .natural;
    assert_eq!((sample.density(), sample.material()), (128, NaturalId(0)));
    assert!(!sample.is_inside());
}

// 极小正半径的连续端点即使舍入成球心，严格内侧仍包含该格心并产生编辑。
#[test]
fn strict_sphere_with_rounded_endpoints_contains_its_center_cell() {
    let mut world = TestWorld::new();
    let center = pos((1_i64 << 60) + 16, 8, 8);
    let key = ChunkKey::containing(center);
    world.insert_air(key);
    let shape = EditShape::Sphere(SphereBrush::new(center, [0.5; 3], 2.0_f32.powi(-56)).unwrap());
    let edit = command(shape, EditMode::Place(EditContent::Block(world.stone())));
    let scope = edit.scope().unwrap();
    assert_eq!(scope.samples(), 1);
    assert_eq!(scope.chunks().collect::<Vec<_>>(), [key]);
    let candidate = prepare_command(&edit, &world.content, &world).unwrap();
    let merged = candidate.verify_and_merge(&world.content, &world).unwrap();
    assert_eq!(
        merged[0]
            .data
            .data()
            .get(ChunkIndex::containing(center))
            .block,
        world.stone()
    );
}

// 非平滑笔刷排除轴向相切的外侧 Chunk，仍纳入紧邻的内部格。
#[test]
fn strict_sphere_scope_omits_the_axially_tangent_chunk() {
    let mut world = TestWorld::new();
    let center = pos(1, 8, 8);
    let key = ChunkKey::containing(center);
    world.insert_air(key);
    let shape = EditShape::Sphere(SphereBrush::new(center, [0.5; 3], 2.0).unwrap());
    let mode = EditMode::Place(EditContent::Block(world.stone()));
    let edit = command(shape, mode);
    assert_eq!(edit.scope().unwrap().chunks().collect::<Vec<_>>(), [key]);
    assert_eq!(edit.scope().unwrap().samples(), 27);
    let candidate = prepare_command(&edit, &world.content, &world).unwrap();
    let merged = candidate.verify_and_merge(&world.content, &world).unwrap();
    assert_eq!(
        merged[0]
            .data
            .data()
            .get(ChunkIndex::containing(pos(0, 8, 8)))
            .block,
        world.stone()
    );
}

// 平滑填充保留已有内部材料和不共存方块，只为新进入内部的采样选材并清除冲突液体。
#[test]
fn smooth_fill_updates_density_and_clears_liquid_with_the_natural_patch() {
    let mut world = TestWorld::new();
    let p = pos(10, 10, 10);
    let existing = pos(11, 10, 10);
    let blocked = pos(12, 10, 10);
    let soil = world.content.natural_id("verdantor:soil").unwrap();
    world.set_sample(
        p,
        VoxelSample {
            liquid: world.water(),
            ..VoxelSample::AIR
        },
    );
    world.set_sample(
        existing,
        VoxelSample {
            natural: NaturalSample::new(soil, 127).unwrap(),
            ..VoxelSample::AIR
        },
    );
    world.set_sample(
        blocked,
        VoxelSample {
            block: world.stone(),
            ..VoxelSample::AIR
        },
    );
    let shape = EditShape::Box {
        min: p,
        size: [3, 1, 1],
    };
    let edit = command(shape, EditMode::FillSmooth(world.rock()));
    let candidate = prepare_command(&edit, &world.content, &world).unwrap();
    let merged = candidate.verify_and_merge(&world.content, &world).unwrap();
    let sample = |at| merged[0].data.data().get(ChunkIndex::containing(at));
    assert_eq!(
        sample(p).natural,
        NaturalSample::new(world.rock(), 96).unwrap()
    );
    assert_eq!(sample(p).liquid, LiquidId(0));
    assert_eq!(
        sample(existing).natural,
        NaturalSample::new(soil, 96).unwrap()
    );
    assert_eq!(sample(blocked), world.sample(blocked));
    assert_eq!(
        sample(pos(13, 10, 10)).natural,
        NaturalSample::new(NaturalId(0), 160).unwrap()
    );
}

// 涂色只操作已有内部材料；无净变化候选仍能复核后来改变的读取。
#[test]
fn paint_preserves_density_and_no_change_retains_dependencies() {
    let mut world = TestWorld::new();
    let p = pos(2, 3, 4);
    let key = ChunkKey::containing(p);
    world.insert_air(key);
    let brush = command(
        EditShape::Box {
            min: p,
            size: [2, 1, 1],
        },
        EditMode::Paint(world.rock()),
    );
    let blank = prepare_command(&brush, &world.content, &world).unwrap();
    assert_eq!(blank.write_chunks().count(), 0);
    let soil = world.content.natural_id("verdantor:soil").unwrap();
    world.set_sample(
        p,
        VoxelSample {
            natural: NaturalSample::new(soil, 117).unwrap(),
            ..VoxelSample::AIR
        },
    );
    assert!(matches!(
        blank.verify_and_merge(&world.content, &world),
        Err(edit::RevalidateError::BrickConflict {
            column: ColumnKind::Natural,
            ..
        })
    ));
    let candidate = prepare_command(&brush, &world.content, &world).unwrap();
    let merged = candidate.verify_and_merge(&world.content, &world).unwrap();
    assert_eq!(
        merged[0].data.data().get(ChunkIndex::containing(p)).natural,
        NaturalSample::new(world.rock(), 117).unwrap()
    );
}

// 体积门禁按实际扫描范围计数、包含平滑边带，并在任何世界读取之前拒绝越界与非法几何。
#[test]
fn volume_limit_includes_smooth_halo_and_bounds_are_checked_first() {
    let origin = pos(0, 0, 0);
    let bx = |min, size, mode| command(EditShape::Box { min, size }, mode);
    let remove = EditMode::Remove(ColumnKind::Natural);
    assert_eq!(
        bx(origin, [64; 3], remove).scope().unwrap().samples(),
        edit::MAX_EDIT_VOXELS
    );
    assert_eq!(
        bx(origin, [65, 64, 64], remove).scope().unwrap_err(),
        EditError::VolumeLimit
    );
    assert_eq!(
        bx(origin, [60; 3], EditMode::CarveSmooth)
            .scope()
            .unwrap()
            .samples(),
        edit::MAX_EDIT_VOXELS
    );
    assert_eq!(
        bx(origin, [61, 60, 60], EditMode::CarveSmooth)
            .scope()
            .unwrap_err(),
        EditError::VolumeLimit
    );
    assert_eq!(
        SphereBrush::new(origin, [f32::NAN, 0.5, 0.5], 1.0),
        Err(EditError::InvalidShape)
    );
    assert_eq!(
        SphereBrush::new(origin, [0.5; 3], f32::INFINITY),
        Err(EditError::InvalidShape)
    );
    assert!(matches!(
        bx(pos(i64::MAX, 0, 0), [2, 1, 1], remove).scope(),
        Err(EditError::Space(_))
    ));
    let world = TestWorld::new();
    assert_eq!(
        evaluate_command(&bx(origin, [0, 1, 1], remove), &world.content, &world).unwrap_err(),
        EditError::InvalidShape
    );
}

// 远端依赖缺失会丢掉已经计算的近端写入，调用方得不到部分结果。
#[test]
fn missing_chunk_discards_the_entire_cross_boundary_brush() {
    let mut world = TestWorld::new();
    let left = pos(31, 4, 4);
    let right = pos(32, 4, 4);
    world.insert_air(ChunkKey::containing(left));
    let cmd = command(
        EditShape::Box {
            min: left,
            size: [2, 1, 1],
        },
        EditMode::Place(EditContent::Block(world.stone())),
    );
    assert_eq!(
        evaluate_command(&cmd, &world.content, &world).unwrap_err(),
        EditError::NotResident(ChunkKey::containing(right))
    );
    assert_eq!(world.sample(left), VoxelSample::AIR);
}
