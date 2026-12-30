//! `VoxelWorld` + `PhysicsWorld` + `simulation` 无头权威闭环集成测试（零渲染、零线程、毫秒级）。

use content::{ContentRegistry, MaterialForm};
use physics::{CharacterInput, CharacterState, PhysicsWorld, character_sweep_aabb, step_character};
use simulation::{
    PlacementContext, PlacementOutcome, PlacementRequest, PlacementShape, PlayMode, SculptMode,
    SpatialInventory, WorldPhysicsSource, break_voxel, execute_placement_transaction,
    execute_sdf_sculpt, pick_voxel_from_hit,
};
use voxel::{BlockId, NaturalId, NaturalSample, VOXEL_SIZE_METERS, VoxelSample, WorldVoxel};
use world::VoxelWorld;
use worldgen::{TerrainConfig, TerrainGenerator, TerrainPalette};

fn terrain_generator(config: TerrainConfig, content: &ContentRegistry) -> TerrainGenerator {
    let resolve = |name: &str| -> NaturalId {
        content
            .natural_id_by_name(name)
            .filter(|id| id.0 != 0)
            .expect("内置核心包应包含地形自然材质")
    };
    let rock = resolve("core:rock");
    let palette = TerrainPalette {
        grass: resolve("core:grass"),
        soil: resolve("core:soil"),
        rock,
        sand: resolve("core:sand"),
        snow: content
            .natural_id_by_name("core:snow")
            .filter(|id| id.0 != 0)
            .unwrap_or(rock),
        glow_crystal: content
            .natural_id_by_name("core:glow_crystal")
            .filter(|id| id.0 != 0)
            .unwrap_or(rock),
        magma: content
            .natural_id_by_name("core:magma")
            .filter(|id| id.0 != 0)
            .unwrap_or(rock),
    };
    TerrainGenerator::with_palette(config, palette).expect("构造平坦测试地形生成器")
}

#[test]
fn voxel_world_physics_and_simulation_closed_loop() {
    let content = ContentRegistry::builtin_core();
    let generator = terrain_generator(
        TerrainConfig {
            seed: 42,
            base_height: 0,
            relief: 0.0,
            caves: false,
            sea_level: -64,
            ..TerrainConfig::default()
        },
        content,
    );
    let mut world = VoxelWorld::new(generator, content.emissive_rules());
    let mut physics = PhysicsWorld::new();
    let mut inventory = SpatialInventory::default();

    // 1. 胶囊下落并着陆在程序化地面上。
    let mut player = CharacterState::new([4.25, 4.0, 4.25]);
    for _ in 0..80 {
        let (min_m, max_m) = character_sweep_aabb(&player, CharacterInput::default(), 1.0 / 60.0);
        physics
            .prepare_walk_aabb(min_m, max_m, &WorldPhysicsSource(&world))
            .expect("准备近身碰撞体");
        step_character(
            &mut player,
            CharacterInput::default(),
            1.0 / 60.0,
            physics.collider(),
        );
    }
    assert!(player.grounded, "角色应稳定着陆于平坦程序化地形");

    // 2. 向下射线拾取地面并在相邻处执行多形状建造（Survival 模式消耗库存）。
    let brick_item = content
        .items()
        .iter()
        .find(|def| {
            def.place.as_ref().is_some_and(|p| {
                p.supports(MaterialForm::Block)
                    && content
                        .material(p.material_index)
                        .and_then(|m| m.block_id)
                        .is_some_and(|id| id.0 != 0)
            })
        })
        .expect("内置核心包应至少包含一种硬方块物品")
        .id
        .clone();
    let remaining = inventory.add_item(&brick_item, 16, content);
    assert_eq!(remaining, 0);
    assert_eq!(inventory.total_count(&brick_item), 16);

    let ray_origin = [8.25, 6.0, 8.25];
    let ground_hit = physics
        .raycast_aim(
            ray_origin,
            [0.0, -1.0, 0.0],
            12.0,
            &WorldPhysicsSource(&world),
        )
        .expect("射线查询")
        .expect("应命中程序化地面");
    let picked = pick_voxel_from_hit(&world, ground_hit).expect("地面格定位");
    let anchor = picked.place_coord;
    let rev_before_build = world.world_rev();

    let place_res = execute_placement_transaction(
        &mut inventory,
        PlayMode::Survival,
        &mut world,
        None,
        content,
        &PlacementRequest {
            item_id: brick_item.clone(),
            anchor,
            place_normal: ground_hit.normal,
            context: PlacementContext::new(MaterialForm::Block, PlacementShape::Wall, 2, 0),
        },
    );
    let PlacementOutcome::Placed {
        voxels_placed,
        consumed,
        ..
    } = place_res
    else {
        panic!("预期建造成功，实际为 {place_res:?}");
    };
    assert_eq!(voxels_placed, 4);
    assert_eq!(consumed, 4);
    assert!(world.world_rev() > rev_before_build);
    assert_eq!(inventory.total_count(&brick_item), 12);

    // PhysicsWorld 无需手动通知，仅凭 surface_input_rev 自动失效重建并命中新增硬方块。
    let built_hit = physics
        .raycast_aim(
            ray_origin,
            [0.0, -1.0, 0.0],
            12.0,
            &WorldPhysicsSource(&world),
        )
        .expect("建造后射线查询")
        .expect("应命中新建硬方块");
    assert!(built_hit.is_block);
    assert!(built_hit.distance < ground_hit.distance);

    // 3. 破坏刚命中的硬方块并验证射线恢复穿透。
    let break_target = pick_voxel_from_hit(&world, built_hit)
        .expect("硬方块定位")
        .break_coord;
    let (break_out, mined) = break_voxel(&mut world, break_target, content);
    assert_eq!(break_out.modified_voxels, 1);
    assert!(mined.is_some_and(|m| m.form == MaterialForm::Block));
    assert_eq!(world.sample_voxel(break_target).unwrap().block, BlockId(0));

    let after_break_hit = physics
        .raycast_aim(
            [
                (break_target[0] as f32 + 0.5) * VOXEL_SIZE_METERS,
                6.0,
                (break_target[2] as f32 + 0.5) * VOXEL_SIZE_METERS,
            ],
            [0.0, -1.0, 0.0],
            12.0,
            &WorldPhysicsSource(&world),
        )
        .expect("破坏后射线查询")
        .expect("应重新命中下方地面");
    assert!(after_break_hit.point_m[1] < built_hit.point_m[1]);

    // 4. 自然地形 SDF 塑形（保号密度演化）同步更新世界与物理射线。
    let nat_center = [
        picked.break_coord[0],
        picked.break_coord[1],
        picked.break_coord[2],
    ];
    let was_inside = world.sample_voxel(nat_center).unwrap().natural.is_inside();
    let sculpt_out = execute_sdf_sculpt(&mut world, nat_center, SculptMode::Smooth, 1, 0.6);
    assert!(sculpt_out.modified_voxels > 0);
    assert_eq!(
        world.sample_voxel(nat_center).unwrap().natural.is_inside(),
        was_inside,
        "SDF 塑形须严格保持内外符号不变"
    );
    let _ = physics
        .raycast_aim(
            [
                (nat_center[0] as f32 + 0.5) * VOXEL_SIZE_METERS,
                6.0,
                (nat_center[2] as f32 + 0.5) * VOXEL_SIZE_METERS,
            ],
            [0.0, -1.0, 0.0],
            12.0,
            &WorldPhysicsSource(&world),
        )
        .expect("塑形后射线查询")
        .expect("塑形后地面仍应存在");

    // 5. VDB 提交与撤销同步驱动 PhysicsWorld 命中/消失。
    let pillar = [20_i64, 4, 20];
    let pillar_origin = [
        (pillar[0] as f32 + 0.5) * VOXEL_SIZE_METERS,
        6.0,
        (pillar[2] as f32 + 0.5) * VOXEL_SIZE_METERS,
    ];
    let brick_id = content.block_id_by_name("core:brick").expect("core:brick");
    let (_, undo) = world
        .commit_vdb_edits(&[(
            WorldVoxel::new(pillar[0], pillar[1], pillar[2]),
            VoxelSample {
                natural: NaturalSample::AIR,
                block: brick_id,
                ..VoxelSample::AIR
            },
        )])
        .expect("提交 VDB 方块");
    let pillar_hit = physics
        .raycast_aim(
            pillar_origin,
            [0.0, -1.0, 0.0],
            10.0,
            &WorldPhysicsSource(&world),
        )
        .expect("撤销前射线")
        .expect("应命中 VDB 新方块");
    assert!(pillar_hit.is_block);
    assert_eq!(pillar_hit.hit_voxel, pillar);

    world.apply_vdb_undo(undo).expect("应用 VDB 撤销");
    let after_undo_hit = physics
        .raycast_aim(
            pillar_origin,
            [0.0, -1.0, 0.0],
            10.0,
            &WorldPhysicsSource(&world),
        )
        .expect("撤销后射线")
        .expect("撤销后应回到地面");
    assert!(!after_undo_hit.is_block);
}
