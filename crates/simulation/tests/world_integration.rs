//! `simulation` 与 `world::VoxelWorld` 的跨冷热块集成契约测试。

use content::{ContentRegistry, MaterialForm};
use simulation::{
    NaturalPlacementMode, PlacementContext, PlacementOutcome, PlacementRequest, PlacementShape,
    PlayMode, SculptMode, SpatialInventory, break_voxel, execute_placement_transaction,
    execute_sdf_sculpt, pick_voxel, preview_placement, preview_sdf_sculpt,
    sample_placement_candidates,
};
use voxel::{ChunkCoord, VOXEL_SIZE_METERS};
use world::VoxelWorld;
use worldgen::{TerrainConfig, TerrainGenerator};

#[test]
fn cold_authoritative_preview_and_sculpt_decoupled_from_vdb_residency() {
    let reg = ContentRegistry::builtin_core();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut world = VoxelWorld::new(generator, reg.emissive_rules());
    let brick = reg.block_id_by_name("core:brick").unwrap();

    let sy = (-32..=64_i64)
        .find(|&wy| {
            let cur = world.sample_voxel([8, wy, 8]).unwrap();
            let above = world.sample_voxel([8, wy + 1, 8]).unwrap();
            cur.natural.is_inside() && !above.natural.is_inside()
        })
        .expect("默认地形在 (8, *, 8) 必须存在地表");
    let hit_m = [
        (8.0 + 0.5) * VOXEL_SIZE_METERS,
        (sy as f32 + 1.0) * VOXEL_SIZE_METERS,
        (8.0 + 0.5) * VOXEL_SIZE_METERS,
    ];

    let picked = pick_voxel(&world, hit_m, [0.0, 1.0, 0.0], false)
        .expect("顶层 pick_voxel 必须支持零预载冷取样");
    assert_eq!(picked.break_coord, [8, sy, 8]);

    let req = PlacementRequest {
        item_id: "core:brick".to_owned(),
        anchor: picked.place_coord,
        place_normal: [0.0, 1.0, 0.0],
        context: PlacementContext::default(),
    };
    let candidates = sample_placement_candidates(&world, None, reg, &req);
    assert_eq!(candidates.cost, 1);
    assert!(!preview_sdf_sculpt(&world, picked.break_coord, SculptMode::Smooth, 1, 0.6).is_empty());

    let preview = preview_placement(&world, None, reg, &req);
    assert_eq!(preview.cost, 1);
    let mut inv = SpatialInventory::default();
    assert!(matches!(
        execute_placement_transaction(&mut inv, PlayMode::Creative, &mut world, None, reg, &req),
        PlacementOutcome::Placed {
            voxels_placed: 1,
            consumed: 0,
            ..
        }
    ));
    assert_eq!(world.sample_voxel(picked.place_coord).unwrap().block, brick);
    let (brk_out, mined) = break_voxel(&mut world, picked.place_coord, reg);
    assert_eq!(brk_out.modified_voxels, 1);
    assert_eq!(mined.and_then(|m| m.block_id), Some(brick));

    assert!(
        execute_sdf_sculpt(&mut world, picked.break_coord, SculptMode::Smooth, 1, 0.6)
            .modified_voxels
            > 0
    );
}

#[test]
fn cross_chunk_slab_preview_and_transaction_keep_strict_one_to_one_cost() {
    let reg = ContentRegistry::builtin_core();
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 43,
        base_height: -64,
        relief: 0.0,
        sea_level: -64,
        caves: false,
        ..TerrainConfig::default()
    });
    let mut world = VoxelWorld::new(generator, reg.emissive_rules());
    let brick = reg.block_id_by_name("core:brick").unwrap();
    let hot_cc = ChunkCoord::new(0, 4, 0);
    let cold_cc = ChunkCoord::new(1, 4, 0);
    assert!(!world.vdb_has_chunk(hot_cc) && !world.vdb_has_chunk(cold_cc));

    let req = PlacementRequest {
        item_id: "core:brick".to_owned(),
        anchor: [31, 132, 8],
        place_normal: [0.0, 1.0, 0.0],
        context: PlacementContext {
            shape: PlacementShape::Slab,
            size: 2,
            rotation: 0,
            surface: MaterialForm::Block,
            natural_mode: NaturalPlacementMode::Adaptive,
        },
    };
    let preview = preview_placement(&world, None, reg, &req);
    assert_eq!(preview.cost, 4);

    let mut short_inv = SpatialInventory::default();
    assert_eq!(short_inv.add_item("core:brick", 3, reg), 0);
    assert!(matches!(
        execute_placement_transaction(
            &mut short_inv,
            PlayMode::Survival,
            &mut world,
            None,
            reg,
            &req
        ),
        PlacementOutcome::InsufficientResources {
            needed: 4,
            available: 3
        }
    ));

    let mut inv = SpatialInventory::default();
    assert_eq!(inv.add_item("core:brick", 4, reg), 0);
    assert!(matches!(
        execute_placement_transaction(&mut inv, PlayMode::Survival, &mut world, None, reg, &req),
        PlacementOutcome::Placed {
            voxels_placed: 4,
            consumed: 4,
            ..
        }
    ));
    assert_eq!(inv.total_count("core:brick"), 0);
    assert!(world.vdb_has_chunk(hot_cc) && world.vdb_has_chunk(cold_cc));
    for &v in &preview.effective_voxels {
        assert_eq!(world.sample_voxel(v).unwrap().block, brick);
    }
}

#[test]
fn extreme_i64_coordinates_never_overflow_in_placement_or_sculpt_preview() {
    let reg = ContentRegistry::builtin_core();
    let world = VoxelWorld::new(
        TerrainGenerator::new(TerrainConfig::default()),
        reg.emissive_rules(),
    );
    for v in [
        [i64::MAX, 16, i64::MAX],
        [i64::MIN, 16, i64::MIN],
        [i64::MAX, i64::MAX, i64::MAX],
        [i64::MIN, i64::MIN, i64::MIN],
        [i64::MAX - 1, -16, i64::MIN + 1],
    ] {
        let req = PlacementRequest {
            item_id: "core:brick".to_owned(),
            anchor: v,
            place_normal: [1.0, 0.0, 0.0],
            context: PlacementContext {
                shape: PlacementShape::Sphere,
                size: 2,
                rotation: 0,
                surface: MaterialForm::Block,
                natural_mode: NaturalPlacementMode::Adaptive,
            },
        };
        let _ = preview_placement(&world, None, reg, &req);
        let _ = preview_sdf_sculpt(&world, v, SculptMode::Smooth, 2, 0.5);
    }
}
