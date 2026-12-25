use std::{fs, sync::Arc, time::Duration};

use mesher::SurfaceScratch;
use voxel::{
    CHUNK_EDGE, CHUNK_VOLUME, ChunkCoord, NaturalId, RegionState, RegionSummary, SummaryFlags,
    UndoConflict, VoxelSample, WorldVoxel,
};
use world::{
    BLOCK_AIR, ContentRegistry, LodCoord, MaterialForm, NaturalPlacementMode, PlacementContext,
    PlacementOutcome, PlacementRequest, PlacementShape, PlayMode, SculptMode, SpatialInventory,
    StreamerConfig, TerrainConfig, TerrainGenerator, VOXEL_SIZE_METERS, VdbUndoError, WorldEvent,
    WorldStorage, WorldStreamer, WorldgenScratch, execute_placement_transaction,
    execute_sdf_sculpt, pick_voxel, preview_placement, preview_sdf_sculpt,
    sample_placement_candidates,
};

use super::fixtures::{
    TempWorldDir, brick_id, create_persisted_streamer, drive_with_timeout, m1_config,
    reopen_persisted_streamer, wait_idle,
};

#[test]
fn direct_cow_edits_update_shared_collider_and_raycast_immediately() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, m1_config(64, 1));
    streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
    let _ = drive_with_timeout(&mut streamer, Duration::from_secs(5));
    assert!(streamer.collider().len() > 1);
    assert_eq!(streamer.collider().built_bvh_count(), 0);

    // 1. 从空中垂直向下拾取自然地表，得到紧邻地表的放置体素。
    let first_hit = streamer
        .collider()
        .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
        .expect("应击中初始自然地形");
    assert!(!first_hit.is_block);
    let after_first_ray = streamer.collider().built_bvh_count();
    assert!(after_first_ray > 0 && after_first_ray < streamer.collider().len());

    // 放置单格硬砖后立即被 raycast 命中且 is_block == true，拆除后完全恢复原地形高度。
    let target = first_hit.place_voxel;
    let ray_x = target[0] as f32 * 0.5 + 0.25;
    let ray_z = target[2] as f32 * 0.5 + 0.25;
    let before_place = streamer
        .collider()
        .raycast([ray_x, 24.0, ray_z], [0.0, -1.0, 0.0], 32.0)
        .expect("目标列下方应存在自然地表");

    let place_out = streamer.edit_block(target, brick_id());
    assert_eq!(place_out.modified_voxels, 1);
    let mut place_ev = Vec::new();
    streamer.poll(&mut place_ev);
    assert!(place_ev.iter().any(|ev| match ev {
        WorldEvent::MeshReady { geometry, .. } => !geometry.is_empty(),
        WorldEvent::MeshSwap(b) => b.install.iter().any(|(_, g)| !g.is_empty()),
        _ => false,
    }));

    let block_hit = streamer
        .collider()
        .raycast([ray_x, 24.0, ray_z], [0.0, -1.0, 0.0], 32.0)
        .expect("放置后应立即命中硬砖");
    assert!(block_hit.is_block);
    assert_eq!(block_hit.hit_voxel, target);
    assert!(block_hit.distance < before_place.distance);

    let remove_out = streamer.edit_block(target, BLOCK_AIR);
    assert_eq!(remove_out.modified_voxels, 1);
    let after_remove = streamer
        .collider()
        .raycast([ray_x, 24.0, ray_z], [0.0, -1.0, 0.0], 32.0)
        .expect("拆除硬砖后应恢复命中下方自然地表");
    assert!(!after_remove.is_block);
    assert!((after_remove.distance - before_place.distance).abs() < 1e-4);

    // 2. 平滑球形挖坑后射线命中深度明显加深，且编辑更新经 poll() 单通道交付一次（后续 poll 不重复发射 MeshReady）。
    let mut pre_drain = Vec::new();
    streamer.poll(&mut pre_drain);

    let carve_center = [
        first_hit.point_m[0],
        first_hit.point_m[1] - 0.5,
        first_hit.point_m[2],
    ];
    let carve_out = streamer.edit_natural_sphere(carve_center, 1.5, 255, NaturalId(0));
    assert!(carve_out.modified_voxels > 0);
    let mut carve_ev = Vec::new();
    streamer.poll(&mut carve_ev);
    let carved_coords: Vec<_> = carve_ev
        .iter()
        .filter_map(|ev| match ev {
            WorldEvent::MeshReady { coord, geometry } if !geometry.is_empty() => Some(*coord),
            _ => None,
        })
        .collect();
    assert!(!carved_coords.is_empty());

    let carved_hit = streamer
        .collider()
        .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
        .expect("球形挖坑后应命中坑底");
    assert!(!carved_hit.is_block);
    assert!(carved_hit.distance > first_hit.distance + 1.0);

    let mut drained = Vec::new();
    streamer.poll(&mut drained);
    assert!(
        !drained.iter().any(|ev| matches!(
            ev,
            WorldEvent::MeshReady { coord, .. } if carved_coords.contains(coord)
        )),
        "poll() 单通道交付后，后续 poll() 不得重复发射 MeshReady"
    );
}

#[test]
fn vdb_directory_dynamic_emissive_rules_and_uniform_summaries() {
    let ocean_gen = TerrainGenerator::new(TerrainConfig {
        seed: 23,
        base_height: -80,
        relief: 8.0,
        sea_level: 80,
        caves: false,
    });
    let mut streamer = WorldStreamer::new(ocean_gen, m1_config(4, 0));
    let builtin = ContentRegistry::builtin_core();
    assert_eq!(streamer.vdb().emissive_rules(), &builtin.emissive_rules());

    // 1. 均匀纯空 / 均匀纯水 / 均匀实心岩在 RegionSummary 上严格区分语义。
    let sky = streamer.query_chunk_summary(ChunkCoord::new(0, 4, 0));
    assert!(sky.is_uniform_air() && sky.is_uniform_non_solid() && !sky.is_uniform_solid());
    assert!(!sky.flags.is_fluid_active() && !sky.flags.is_emissive());

    let water = streamer.query_chunk_summary(ChunkCoord::new(0, 0, 0));
    assert!(
        water.is_uniform_fluid_only() && water.is_uniform_non_solid() && !water.is_uniform_solid(),
        "均匀纯水摘要必须与均匀实心岩严格区分: {water:?}"
    );
    assert!(water.flags.is_fluid_active() && !water.flags.is_emissive());

    let rock = streamer.query_chunk_summary(ChunkCoord::new(0, -6, 0));
    assert!(
        rock.is_uniform_solid() && !rock.is_uniform_fluid_only() && !rock.is_uniform_non_solid(),
        "均匀深岩摘要必须识别为实心固体: {rock:?}"
    );
    assert!(!rock.flags.is_fluid_active() && !rock.flags.is_emissive());

    // 2. 通过 VDB 目录写入自发光与普通硬方块，验证 EMISSIVE 活跃位随 ContentRegistry 动态重刷。
    let glow_id = builtin
        .block_id_by_name("core:lantern_stone")
        .expect("builtin core:lantern_stone");
    let brick = brick_id();
    let sky_chunk = ChunkCoord::new(1, 4, 0);
    let sky_origin = sky_chunk.origin_voxel().unwrap();
    let (_, _undo_glow) = streamer
        .commit_vdb_edits(&[(
            WorldVoxel::new(sky_origin[0] + 2, sky_origin[1] + 2, sky_origin[2] + 2),
            VoxelSample {
                block: glow_id,
                ..VoxelSample::AIR
            },
        )])
        .unwrap();
    let glow_sum = streamer.query_chunk_summary(sky_chunk);
    assert_eq!(glow_sum.state, RegionState::Mixed);
    assert!(glow_sum.flags.is_emissive());

    let brick_chunk = ChunkCoord::new(2, 4, 0);
    let brick_origin = brick_chunk.origin_voxel().unwrap();
    let (_, _undo_brick) = streamer
        .commit_vdb_edits(&[(
            WorldVoxel::new(
                brick_origin[0] + 2,
                brick_origin[1] + 2,
                brick_origin[2] + 2,
            ),
            VoxelSample {
                block: brick,
                ..VoxelSample::AIR
            },
        )])
        .unwrap();
    assert!(
        !streamer
            .query_chunk_summary(brick_chunk)
            .flags
            .is_emissive()
    );

    // 通过自定义内容包把 core:brick 标记为自发光，with_content 必须就地重刷 VdbVolume 摘要。
    let dir = TempWorldDir::new("vdb_emissive_rebind");
    fs::write(
        dir.path().join("pack.toml"),
        include_str!("../../../../packs/core/pack.toml"),
    )
    .unwrap();
    let custom_materials = include_str!("../../../../packs/core/materials.toml").replace(
        "id = \"core:brick\"\n",
        "id = \"core:brick\"\nemissive_light = [12, 8, 4]\n",
    );
    fs::write(dir.path().join("materials.toml"), custom_materials).unwrap();
    let custom_registry = Arc::new(ContentRegistry::load_from_dir(dir.path()).unwrap());

    let streamer = streamer.with_content(custom_registry);
    assert!(
        streamer
            .query_chunk_summary(brick_chunk)
            .flags
            .is_emissive(),
        "with_content 注入新自发光规则后必须自动重刷 VdbVolume EMISSIVE 摘要"
    );
    assert!(streamer.vdb_memory_breakdown().emissive_rules_bytes > 0);
}

#[test]
fn vdb_commit_and_apply_undo_enforces_conflict_detection_and_zero_mutation() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, m1_config(8, 0));
    streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
    let _ = wait_idle(&mut streamer);

    let brick = brick_id();
    let wood = ContentRegistry::builtin_core()
        .block_id_by_name("core:wood")
        .unwrap();

    let v1 = WorldVoxel::new(4, 40, 4);
    let v2 = WorldVoxel::new(5, 40, 4);
    let before1 = streamer.sample_voxel([v1.x, v1.y, v1.z]).unwrap();
    let before2 = streamer.sample_voxel([v2.x, v2.y, v2.z]).unwrap();
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };

    // 1. 批量提交与跨卷 VolumeMismatch 拒绝。
    let (outcome, undo_conflict_test) = streamer
        .commit_vdb_edits(&[(v1, brick_sample), (v2, brick_sample)])
        .unwrap();
    assert_eq!(outcome.modified_voxels, 2);
    assert_eq!(
        streamer.sample_voxel([v1.x, v1.y, v1.z]),
        Some(brick_sample)
    );
    assert_eq!(
        streamer.sample_voxel([v2.x, v2.y, v2.z]),
        Some(brick_sample)
    );

    let mut other = WorldStreamer::new(generator, m1_config(4, 0));
    let (_, foreign_undo) = other.commit_vdb_edits(&[(v1, brick_sample)]).unwrap();
    assert!(matches!(
        streamer.apply_vdb_undo(foreign_undo),
        Err(VdbUndoError::Conflict(UndoConflict::VolumeMismatch { .. }))
    ));
    assert_eq!(
        streamer.sample_voxel([v1.x, v1.y, v1.z]),
        Some(brick_sample)
    );

    // 2. 交错常规 edit_block 修改 v1 后，旧 EditUndo 必须整批拒绝（v2 也不得被部分回滚）。
    assert_eq!(
        streamer
            .edit_block([v1.x, v1.y, v1.z], wood)
            .modified_voxels,
        1
    );
    let conflict = streamer.apply_vdb_undo(undo_conflict_test);
    assert!(
        matches!(
            conflict,
            Err(VdbUndoError::Conflict(UndoConflict::VoxelModified { world, .. }))
                if world == v1
        ),
        "被后续编辑覆写的体素必须触发 VdbUndoError::Conflict(VoxelModified): {conflict:?}"
    );
    assert_eq!(
        streamer.sample_voxel([v1.x, v1.y, v1.z]).unwrap().block,
        wood
    );
    assert_eq!(
        streamer.sample_voxel([v2.x, v2.y, v2.z]).unwrap().block,
        brick,
        "撤销冲突拒绝后整批必须保持零修改"
    );

    // 3. 无冲突 EditUndo 原子恢复。
    let (_, undo_clean) = streamer
        .commit_vdb_edits(&[(v1, before1), (v2, before2)])
        .unwrap();
    assert_eq!(streamer.sample_voxel([v1.x, v1.y, v1.z]), Some(before1));
    assert_eq!(streamer.sample_voxel([v2.x, v2.y, v2.z]), Some(before2));
    let undone = streamer
        .apply_vdb_undo(undo_clean)
        .expect("无冲突撤销必须成功");
    assert_eq!(undone.modified_voxels, 2);
    assert_eq!(
        streamer.sample_voxel([v1.x, v1.y, v1.z]).unwrap().block,
        wood
    );
    assert_eq!(
        streamer.sample_voxel([v2.x, v2.y, v2.z]).unwrap().block,
        brick
    );
}

#[test]
fn reverted_air_and_baseline_chunks_fold_summaries_and_overlay_while_keeping_persisted_index() {
    let dir = TempWorldDir::new("vdb_fold_dirty");
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 31,
        base_height: 16,
        relief: 12.0,
        sea_level: -16,
        caves: false,
    });
    let cfg = StreamerConfig {
        max_in_flight_gen: 8,
        max_in_flight_mesh: 8,
        unload_hysteresis: 0,
        max_lod: 2,
    };
    let (_storage, mut streamer) = create_persisted_streamer(dir.path(), generator, cfg);

    let glow = ContentRegistry::builtin_core()
        .block_id_by_name("core:lantern_stone")
        .unwrap();

    // A. 纯空天块：写入发光方块 -> 活跃脏覆盖 + EMISSIVE -> 恢复纯空气 -> 摘要与远景覆盖折叠，历史持久化脏索引保留。
    let sky_cc = ChunkCoord::new(0, 4, 0);
    let sky_l0 = LodCoord::l0(sky_cc);
    let sky_l1 = sky_l0.parent();
    let [sx, sy, sz] = sky_cc.origin_voxel().unwrap();
    let (_, sky_undo) = streamer
        .commit_vdb_edits(&[(
            WorldVoxel::new(sx + 3, sy + 3, sz + 3),
            VoxelSample {
                block: glow,
                ..VoxelSample::AIR
            },
        )])
        .unwrap();
    assert!(streamer.has_persisted_dirty(sky_cc));
    assert!(streamer.has_active_dirty_in_node(sky_l0));
    assert!(streamer.has_active_dirty_in_node(sky_l1));
    assert!(streamer.query_chunk_summary(sky_cc).flags.is_emissive());

    streamer
        .apply_vdb_undo(sky_undo)
        .expect("恢复空天块回纯空气不得冲突");
    assert!(
        streamer.has_persisted_dirty(sky_cc),
        "恢复纯空气后持久化历史脏索引仍需保留（已排入落盘覆写旧记录）"
    );
    assert!(
        !streamer.has_active_dirty_in_node(sky_l0) && !streamer.has_active_dirty_in_node(sky_l1),
        "空天块恢复为纯空气后必须从活跃脏覆盖与远景节点中折叠清除"
    );
    assert_eq!(streamer.query_chunk_summary(sky_cc), RegionSummary::EMPTY);

    // B. 深岩块：整块挖空为纯空气时因偏离深岩基线必须保留活跃覆盖且权威读返回 AIR；恢复为均匀深岩后一致折叠。
    let rock_cc = ChunkCoord::new(0, -6, 0);
    let rock_l0 = LodCoord::l0(rock_cc);
    let [rx, ry, rz] = rock_cc.origin_voxel().unwrap();
    let mut excavate = Vec::with_capacity(CHUNK_VOLUME);
    for dz in 0..i64::from(CHUNK_EDGE) {
        for dy in 0..i64::from(CHUNK_EDGE) {
            for dx in 0..i64::from(CHUNK_EDGE) {
                excavate.push((WorldVoxel::new(rx + dx, ry + dy, rz + dz), VoxelSample::AIR));
            }
        }
    }
    let (_, rock_undo) = streamer.commit_vdb_edits(&excavate).unwrap();
    assert!(
        streamer.has_active_dirty_in_node(rock_l0),
        "深岩块挖空为纯空气偏离基线深岩，远景与边界仍存在表面，不得提前折叠"
    );
    assert_eq!(
        streamer.sample_voxel([rx + 4, ry + 4, rz + 4]),
        Some(VoxelSample::AIR)
    );
    assert_eq!(streamer.query_chunk_summary(rock_cc), RegionSummary::EMPTY);

    streamer
        .apply_vdb_undo(rock_undo)
        .expect("深岩块恢复为均匀深岩基线不得冲突");
    assert!(
        !streamer.has_active_dirty_in_node(rock_l0),
        "深岩块恢复为与程序化基线一致的均匀深岩后必须从活跃覆盖中折叠"
    );
    assert!(streamer.query_chunk_summary(rock_cc).is_uniform_solid());
    assert_eq!(streamer.vdb_memory_breakdown().mixed_pages, 0);

    // C. 落盘并重开世界：storage.dirty_coords() 仍含历史记录，但重开后两块均折叠为无活跃未折叠表面。
    streamer.shutdown().unwrap();
    let (reopened_storage, reopened) = reopen_persisted_streamer(dir.path(), generator, cfg);
    let stored = reopened_storage.dirty_coords();
    assert!(stored.contains(&sky_cc) && stored.contains(&rock_cc));
    assert!(reopened.has_persisted_dirty(sky_cc) && reopened.has_persisted_dirty(rock_cc));
    assert!(!reopened.has_active_dirty_in_node(sky_l0));
    assert!(!reopened.has_active_dirty_in_node(sky_l1));
    assert!(!reopened.has_active_dirty_in_node(rock_l0));
    assert_eq!(reopened.query_chunk_summary(sky_cc), RegionSummary::EMPTY);
    assert!(reopened.query_chunk_summary(rock_cc).is_uniform_solid());
    reopened.shutdown().unwrap();
}

#[test]
fn cold_authoritative_preview_and_sculpt_decoupled_from_l0_write_boundary() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, m1_config(4, 0));
    let reg = ContentRegistry::builtin_core();
    assert!(streamer.chunks().is_empty());

    let mut surface_y = None;
    for wy in -32..=64_i64 {
        let cur = streamer.sample_voxel([8, wy, 8]).unwrap();
        let above = streamer.sample_voxel([8, wy + 1, 8]).unwrap();
        if cur.natural.is_inside() && !above.natural.is_inside() {
            surface_y = Some(wy);
            break;
        }
    }
    let sy = surface_y.expect("默认地形在 (8, *, 8) 必须存在地表");
    let hit_m = [
        (8.0 + 0.5) * VOXEL_SIZE_METERS,
        (sy as f32 + 1.0) * VOXEL_SIZE_METERS,
        (8.0 + 0.5) * VOXEL_SIZE_METERS,
    ];

    // 1. crate 顶层导出的 pick_voxel 与 sample_placement_candidates / preview_sdf_sculpt 均走唯一权威只读路径。
    let picked = pick_voxel(&streamer, hit_m, [0.0, 1.0, 0.0], false)
        .expect("顶层 pick_voxel 必须支持零 L0 驻留冷取样");
    assert_eq!(picked.break_coord, [8, sy, 8]);

    let req = PlacementRequest {
        item_id: "core:brick".to_owned(),
        anchor: picked.place_coord,
        place_normal: [0.0, 1.0, 0.0],
        context: PlacementContext::default(),
    };
    let candidates = sample_placement_candidates(&streamer, None, reg, &req);
    assert_eq!(
        candidates.cost, 1,
        "冷块空域上的 sample_placement_candidates 必须经权威只读路径返回有效候选"
    );
    let sculpt_candidates =
        preview_sdf_sculpt(&streamer, picked.break_coord, SculptMode::Smooth, 1, 0.6);
    assert!(
        !sculpt_candidates.is_empty(),
        "冷块地表上的 preview_sdf_sculpt 必须经权威只读路径产出有效塑形候选"
    );

    // 2. 解除编辑对 L0 渲染切分的绑定后，冷块上 preview_placement / execute_placement_transaction /
    //    execute_sdf_sculpt 均可直接写入权威 VdbVolume，且不强行拉入视觉 L0 驻留表。
    let preview = preview_placement(&streamer, None, reg, &req);
    assert_eq!(preview.cost, 1);
    assert_eq!(preview.effective_voxels, vec![picked.place_coord]);
    let mut inv = SpatialInventory::default();
    let tx = execute_placement_transaction(
        &mut inv,
        PlayMode::Creative,
        &mut streamer,
        None,
        reg,
        &req,
        None,
    );
    match tx {
        PlacementOutcome::Placed {
            voxels_placed,
            consumed,
            edit_outcome,
        } => {
            assert_eq!(voxels_placed, 1);
            assert_eq!(consumed, 0);
            assert_eq!(edit_outcome.modified_voxels, 1);
        }
        other => panic!("冷块创造模式建造事务必须成功写入权威目录: {other:?}"),
    }
    assert_eq!(
        streamer.sample_voxel(picked.place_coord).unwrap().block,
        brick_id()
    );
    assert!(
        streamer.chunks().is_empty(),
        "无视图冷块建造不得强行拉入视觉 L0 chunks"
    );
    let sculpt_out = execute_sdf_sculpt(
        &mut streamer,
        picked.break_coord,
        SculptMode::Smooth,
        1,
        0.6,
    );
    assert!(
        sculpt_out.modified_voxels > 0,
        "冷块地表上的 execute_sdf_sculpt 必须直接写入权威 VdbVolume"
    );
    assert!(
        streamer.chunks().is_empty(),
        "无视图冷块 SDF 塑形不得强行拉入视觉 L0 chunks"
    );
}

#[test]
fn cross_hot_cold_slab_preview_and_transaction_keep_strict_one_to_one_cost() {
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 43,
        base_height: -64,
        relief: 0.0,
        sea_level: -64,
        caves: false,
    });
    let mut streamer = WorldStreamer::new(generator, m1_config(4, 0));
    let reg = ContentRegistry::builtin_core();
    let hot_cc = ChunkCoord::new(0, 4, 0);
    let cold_cc = ChunkCoord::new(1, 4, 0);

    // 纯空天仅驻留热块 (0, 4, 0)，相邻块 (1, 4, 0) 保持未驻留冷态。
    streamer.update_focus(hot_cc, 0);
    let _ = wait_idle(&mut streamer);
    assert!(streamer.chunks().contains_key(&hot_cc));
    assert!(!streamer.chunks().contains_key(&cold_cc));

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

    // 1. 权威只读候选采样与可执行预览解除视觉 L0 边界限制：完整看到跨冷热块 2×2 共 4 格可放空气。
    let candidates = sample_placement_candidates(&streamer, None, reg, &req);
    assert_eq!(candidates.cost, 4);
    assert_eq!(candidates.effective_voxels.len(), 4);

    let preview = preview_placement(&streamer, None, reg, &req);
    assert_eq!(preview.cost, 4);
    assert_eq!(preview.effective_voxels, candidates.effective_voxels);

    // 2. 背包仅 3 砖时，预览与提交一致判定缺料（needed == 4, available == 3），零改世界、零扣料。
    let mut short_inv = SpatialInventory::default();
    assert_eq!(short_inv.add_item("core:brick", 3, reg), 0);
    assert!(preview.cost > short_inv.total_count("core:brick"));
    let denied = execute_placement_transaction(
        &mut short_inv,
        PlayMode::Survival,
        &mut streamer,
        None,
        reg,
        &req,
        None,
    );
    assert!(matches!(
        denied,
        PlacementOutcome::InsufficientResources {
            needed: 4,
            available: 3
        }
    ));
    assert_eq!(short_inv.total_count("core:brick"), 3);

    // 3. 背包恰好 4 砖时，预览不报缺料，事务跨热块与冷块原子落 4 格并扣 4 砖，且不强行把冷块拉入视觉 L0 chunks。
    let mut inv = SpatialInventory::default();
    assert_eq!(inv.add_item("core:brick", 4, reg), 0);
    assert!(
        preview.cost <= inv.total_count("core:brick"),
        "背包 4 砖时预览成本应为 4 且不报缺料"
    );
    let outcome = execute_placement_transaction(
        &mut inv,
        PlayMode::Survival,
        &mut streamer,
        None,
        reg,
        &req,
        None,
    );
    match outcome {
        PlacementOutcome::Placed {
            voxels_placed,
            consumed,
            edit_outcome,
        } => {
            assert_eq!(voxels_placed, preview.cost);
            assert_eq!(consumed, preview.cost);
            assert_eq!(edit_outcome.modified_voxels, preview.effective_voxels.len());
        }
        other => panic!("跨冷热块 4 砖事务应严格按预览 4 格成功落块: {other:?}"),
    }
    assert_eq!(inv.total_count("core:brick"), 0);
    assert!(
        !streamer.chunks().contains_key(&cold_cc),
        "写入冷块侧不得强行将视距外冷块拉入视觉 L0 chunks"
    );

    let brick = brick_id();
    for &v in &preview.effective_voxels {
        assert_eq!(streamer.sample_voxel(v).unwrap().block, brick);
    }
}

#[test]
fn arbitrary_coordinate_edits_work_without_view_and_persist_with_accurate_summaries() {
    let dir = TempWorldDir::new("arbitrary_persist");
    let content = ContentRegistry::builtin_core_arc();
    let brick = brick_id();
    let lantern = content.block_id_by_name("core:lantern_stone").unwrap();
    let stone = content.block_id_by_name("core:stone").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let rock_nat = generator.palette().rock;

    let sky_v = [1200, 4096, -800];
    let sky_cc = ChunkCoord::from_world_voxel(sky_v[0], sky_v[1], sky_v[2]);
    let deep_v = [-900, -512, 640];
    let deep_cc = ChunkCoord::from_world_voxel(deep_v[0], deep_v[1], deep_v[2]);
    let nat_v = [2048, 3200, 2048];
    let sphere_center_m = [
        (2100.0 + 0.5) * VOXEL_SIZE_METERS,
        (3200.0 + 0.5) * VOXEL_SIZE_METERS,
        (2100.0 + 0.5) * VOXEL_SIZE_METERS,
    ];
    let sphere_v = [2100, 3200, 2100];

    // 1. 零视图（view.is_none()）下覆盖全部编辑入口：高空放发光块/拆块、深岩改块、自然单格放置、球形填充、建造事务与 SDF 塑形。
    {
        let (storage, streamer) =
            create_persisted_streamer(dir.path(), generator, StreamerConfig::default());
        let mut streamer = streamer.with_content(Arc::clone(&content));
        assert!(streamer.chunks().is_empty());

        // 高空放发光灯笼 -> 权威目录与摘要立刻反映 Mixed + EMISSIVE。
        let sky_out = streamer.edit_block(sky_v, lantern);
        assert_eq!(sky_out.modified_voxels, 1);
        let sky_sum = streamer.query_chunk_summary(sky_cc);
        assert_eq!(sky_sum.state, RegionState::Mixed);
        assert!(sky_sum.flags.contains(SummaryFlags::EMISSIVE));

        // 破坏并重放非发光砖块验证 break_voxel 与摘要同步清除 EMISSIVE。
        let (brk_out, mined) = streamer.break_voxel(sky_v, &content);
        assert_eq!(brk_out.modified_voxels, 1);
        assert_eq!(mined.and_then(|m| m.block_id), Some(lantern));
        assert_eq!(streamer.query_chunk_summary(sky_cc), RegionSummary::EMPTY);

        let _ = streamer.edit_block(sky_v, brick);
        let sky_brick_sum = streamer.query_chunk_summary(sky_cc);
        assert_eq!(sky_brick_sum.state, RegionState::Mixed);
        assert!(!sky_brick_sum.flags.contains(SummaryFlags::EMISSIVE));

        // 深岩块修改（AlwaysSolid 区域）无需任何 L0 切分。
        let deep_out = streamer.edit_block(deep_v, stone);
        assert_eq!(deep_out.modified_voxels, 1);
        assert_eq!(streamer.sample_voxel(deep_v).unwrap().block, stone);
        assert_eq!(
            streamer.query_chunk_summary(deep_cc).state,
            RegionState::Mixed
        );

        // 自然单格放置与球形填充 + SDF 塑形。
        let nat_out = streamer.place_natural_voxel(nat_v, rock_nat);
        assert_eq!(nat_out.modified_voxels, 1);
        assert!(streamer.sample_voxel(nat_v).unwrap().natural.is_inside());

        let sph_out = streamer.edit_natural_sphere(sphere_center_m, 1.5, -255, rock_nat);
        assert!(sph_out.modified_voxels > 0);
        assert!(streamer.sample_voxel(sphere_v).unwrap().natural.is_inside());
        let sculpt_out = execute_sdf_sculpt(&mut streamer, sphere_v, SculptMode::Smooth, 2, 0.5);
        assert!(sculpt_out.modified_voxels > 0);

        // 建造预览与事务直接生效于高空冷块。
        let place_req = PlacementRequest {
            item_id: "core:brick".to_owned(),
            anchor: [sky_v[0] + 4, sky_v[1], sky_v[2]],
            place_normal: [0.0, 1.0, 0.0],
            context: PlacementContext {
                shape: PlacementShape::Slab,
                size: 2,
                rotation: 0,
                surface: MaterialForm::Block,
                natural_mode: NaturalPlacementMode::Standard,
            },
        };
        let preview = preview_placement(&streamer, None, &content, &place_req);
        assert_eq!(preview.cost, 4);
        let mut inv = SpatialInventory::default();
        let tx_guard = storage.begin_edit_tx();
        assert!(matches!(
            execute_placement_transaction(
                &mut inv,
                PlayMode::Creative,
                &mut streamer,
                None,
                &content,
                &place_req,
                Some(&tx_guard),
            ),
            PlacementOutcome::Placed {
                voxels_placed: 4,
                ..
            }
        ));
        tx_guard.commit(None, None).unwrap();

        assert!(
            streamer.chunks().is_empty(),
            "无视图任意坐标编辑绝不得强行填充视觉 L0 chunks"
        );
        streamer.shutdown().unwrap();
    }

    // 2. 冷重开持久化存档：全部任意坐标编辑与目录摘要精确留存。
    let reopened_storage = Arc::new(WorldStorage::open_existing(dir.path()).unwrap());
    let reopened = WorldStreamer::with_storage(
        generator,
        StreamerConfig::default(),
        Arc::clone(&reopened_storage),
    )
    .with_content(content);
    assert_eq!(reopened.sample_voxel(sky_v).unwrap().block, brick);
    assert_eq!(
        reopened
            .sample_voxel([sky_v[0] + 4, sky_v[1], sky_v[2]])
            .unwrap()
            .block,
        brick
    );
    assert_eq!(reopened.sample_voxel(deep_v).unwrap().block, stone);
    assert!(reopened.sample_voxel(nat_v).unwrap().natural.is_inside());
    assert!(reopened.sample_voxel(sphere_v).unwrap().natural.is_inside());
    assert_eq!(
        reopened.query_chunk_summary(sky_cc).state,
        RegionState::Mixed
    );
    reopened.shutdown().unwrap();
}

#[test]
fn extreme_i64_coordinate_edits_and_worldgen_caves_never_overflow() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = brick_id();
    let generator = TerrainGenerator::new(TerrainConfig::default()); // 默认 caves == true
    assert!(generator.config().caves);
    let mut streamer =
        WorldStreamer::new(generator, StreamerConfig::default()).with_content(Arc::clone(&content));

    let extreme_voxels = [
        [i64::MAX, 16, i64::MAX],
        [i64::MIN, 16, i64::MIN],
        [i64::MAX, i64::MAX, i64::MAX],
        [i64::MIN, i64::MIN, i64::MIN],
        [i64::MAX - 1, -16, i64::MIN + 1],
    ];
    for v in extreme_voxels {
        // 1. 程序化点查、区块生成与粗层分类在 caves=true 极值坐标下绝不溢出。
        let _ = generator.sample_l0_voxel(v[0], v[1], v[2]);
        let cc = ChunkCoord::from_world_voxel(v[0], v[1], v[2]);
        let _ = generator.classify_chunk_uniform(cc);
        let _ = generator.generate_chunk(cc);

        // 2. 编辑、读取、破坏与摘要查询全链路安全。
        let edit_out = streamer.edit_block(v, brick);
        assert_eq!(edit_out.modified_voxels, 1);
        assert_eq!(streamer.sample_voxel(v).unwrap().block, brick);
        let _ = streamer.query_box_summary(v, [4, 4, 4]);

        let (brk_out, mined) = streamer.break_voxel(v, &content);
        assert_eq!(brk_out.modified_voxels, 1);
        assert_eq!(mined.and_then(|m| m.block_id), Some(brick));

        // 3. 建造预览与 SDF 塑形预览在 i64 边界安全跳过越界格不 panic。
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
        let _ = preview_placement(&streamer, None, &content, &req);
        let _ = preview_sdf_sculpt(&streamer, v, SculptMode::Smooth, 2, 0.5);
    }

    // 4. 非有限/极大球形编辑参数安全返回空结果不溢出。
    assert_eq!(
        streamer
            .edit_natural_sphere([f32::MAX, 0.0, 0.0], 2.0, 255, NaturalId(0))
            .modified_voxels,
        0
    );
    assert_eq!(
        streamer
            .edit_natural_sphere([f32::NAN, 0.0, 0.0], 2.0, 255, NaturalId(0))
            .modified_voxels,
        0
    );

    // 5. 极值坐标的粗层 LOD halo 填充与区域分类（caves=true）安全无 panic。
    let mut gs = WorldgenScratch::default();
    let mut ms = SurfaceScratch::default();
    let max_l1 = LodCoord::new(1, ChunkCoord::new(i64::MAX >> 6, 0, i64::MAX >> 6));
    let min_l1 = LodCoord::new(1, ChunkCoord::new(i64::MIN >> 6, 0, i64::MIN >> 6));
    let _ = generator.fill_lod_halo(max_l1, &mut gs, &mut ms);
    let _ = generator.fill_lod_halo(min_l1, &mut gs, &mut ms);
    let _ = generator.classify_region([1e18, -32.0, 1e18], [1e18 + 64.0, 32.0, 1e18 + 64.0]);
}
