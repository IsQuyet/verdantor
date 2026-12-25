use super::{
    super::{transition::opposite_face, *},
    fixtures::{
        TempWorldDir, brick_id, lod_config, m1_config, seed_corrupt_chunk_storage, view_params,
        view_params_vh, wait_idle,
    },
};
use crate::{
    content::ContentRegistry,
    lod::{LOD_LEVEL_COUNT, LodCoord, MAX_LOD_LEVEL},
    lod_overlay::LodOverlayJob,
    lod_tree::{LodQuality, LodViewParams, TRANSITION_FACE_DIRS},
    worldgen::{TerrainConfig, TerrainGenerator},
};
use mesher::{SurfaceGeometry, TransitionSpec};
use std::{collections::HashMap, collections::HashSet, sync::Arc, time::Duration, time::Instant};
use voxel::{ChunkCoord, NaturalId, VoxelSample, WorldVoxel};

#[test]
fn cascaded_focus_shift_performs_atomic_parent_child_swaps_with_no_overlap_or_holes() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, lod_config(MAX_LOD_LEVEL, 16, 2));
    streamer.update_focus_with_projection(
        ChunkCoord::new(0, 0, 0),
        2,
        crate::lod_tree::DEFAULT_FOV_Y_RAD,
        90.0,
    );
    let mut live: HashSet<LodCoord> = HashSet::new();
    let mut live_non_empty_l0: HashSet<ChunkCoord> = HashSet::new();

    let apply_events = |events: Vec<WorldEvent>,
                        live: &mut HashSet<LodCoord>,
                        live_non_empty_l0: &mut HashSet<ChunkCoord>| {
        for ev in events {
            match ev {
                WorldEvent::MeshReady { coord, geometry } => {
                    live.insert(coord);
                    if coord.level == 0 {
                        if geometry.is_empty() {
                            live_non_empty_l0.remove(&coord.coord);
                        } else {
                            live_non_empty_l0.insert(coord.coord);
                        }
                    }
                }
                WorldEvent::MeshUnloaded(coord) => {
                    assert!(live.remove(&coord), "不能重复卸载不存在的 {coord:?}");
                    if coord.level == 0 {
                        live_non_empty_l0.remove(&coord.coord);
                    }
                }
                WorldEvent::MeshSwap(batch) => {
                    for (coord, geometry) in batch.install {
                        live.insert(coord);
                        if coord.level == 0 {
                            if geometry.is_empty() {
                                live_non_empty_l0.remove(&coord.coord);
                            } else {
                                live_non_empty_l0.insert(coord.coord);
                            }
                        }
                    }
                    for coord in batch.unload {
                        assert!(live.remove(&coord), "不能重复卸载不存在的 {coord:?}");
                        if coord.level == 0 {
                            live_non_empty_l0.remove(&coord.coord);
                        }
                    }
                }
                WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
            }
        }
        // 每帧轮询后都不得同时存在覆盖相同空间的已交付父子对。
        for &node in live.iter() {
            let mut p = node;
            while p.level < MAX_LOD_LEVEL {
                p = p.parent();
                assert!(
                    !live.contains(&p),
                    "帧内出现父子双层重叠: child={node:?}, parent={p:?}"
                );
            }
        }
    };

    let mut ev = Vec::new();
    while !streamer.is_idle() {
        ev.clear();
        streamer.poll(&mut ev);
        apply_events(std::mem::take(&mut ev), &mut live, &mut live_non_empty_l0);
        if !streamer.is_idle() {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    let init_stats = streamer.stats();
    assert!(init_stats.lod_chunks[0] > 0 && init_stats.lod_chunks[4] > 0);
    assert_eq!(init_stats.loaded_chunks, init_stats.lod_chunks[0]);

    // 连续步骤触发同级、细化、粗化与跨级跳转，全程校验任意时刻无父子双层重叠，并在共通 L3 盒内校验零空洞。
    let verify_no_holes = |live: &HashSet<LodCoord>, min: [i64; 3], max: [i64; 3]| {
        let mut counts: HashMap<ChunkCoord, usize> = HashMap::new();
        for &lod in live {
            let factor = 1_i64 << lod.level;
            for dz in 0..factor {
                for dy in 0..factor {
                    for dx in 0..factor {
                        let c = ChunkCoord::new(
                            lod.coord.x * factor + dx,
                            lod.coord.y * factor + dy,
                            lod.coord.z * factor + dz,
                        );
                        if c.x >= min[0]
                            && c.x <= max[0]
                            && c.y >= min[1]
                            && c.y <= max[1]
                            && c.z >= min[2]
                            && c.z <= max[2]
                        {
                            *counts.entry(c).or_insert(0) += 1;
                        }
                    }
                }
            }
        }
        for z in min[2]..=max[2] {
            for y in min[1]..=max[1] {
                for x in min[0]..=max[0] {
                    let c = ChunkCoord::new(x, y, z);
                    assert_eq!(
                        counts.get(&c).copied(),
                        Some(1),
                        "中间帧出现空洞或重叠 {c:?}"
                    );
                }
            }
        }
    };

    let common_min = [-8, -8, -8];
    let common_max = [15, 15, 15];
    streamer.update_focus_with_projection(
        ChunkCoord::new(2, 0, 0),
        2,
        crate::lod_tree::DEFAULT_FOV_Y_RAD,
        90.0,
    );
    while !streamer.is_idle() {
        ev.clear();
        streamer.poll(&mut ev);
        apply_events(std::mem::take(&mut ev), &mut live, &mut live_non_empty_l0);
        verify_no_holes(&live, common_min, common_max);
        if !streamer.is_idle() {
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    for next_focus in [ChunkCoord::new(4, 0, -2), ChunkCoord::new(40, 0, 0)] {
        streamer.update_focus_with_projection(
            next_focus,
            2,
            crate::lod_tree::DEFAULT_FOV_Y_RAD,
            90.0,
        );
        while !streamer.is_idle() {
            ev.clear();
            streamer.poll(&mut ev);
            apply_events(std::mem::take(&mut ev), &mut live, &mut live_non_empty_l0);
            if !streamer.is_idle() {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        let stats = streamer.stats();
        assert_eq!(stats.pending_gen, 0);
        assert_eq!(stats.in_flight_gen, 0);
        assert_eq!(stats.pending_mesh, 0);
        assert_eq!(stats.in_flight_mesh, 0);
        assert!(streamer.staged_meshes.is_empty());
        assert!(streamer.stale_delivered.is_empty());
        assert_eq!(live.len(), stats.lod_chunks.iter().sum::<usize>());
        assert_eq!(stats.loaded_chunks, stats.lod_chunks[0]);
        assert_eq!(streamer.collider().len(), live_non_empty_l0.len());
        assert!(
            live_non_empty_l0
                .iter()
                .all(|&c| streamer.collider().contains(c))
        );
        assert_eq!(streamer.collider().built_bvh_count(), 0);
    }
}

#[test]
fn immediate_edit_completing_refinement_delivers_single_channel_without_duplicate_mesh_ready() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer =
        WorldStreamer::new(generator, m1_config(16, 1)).with_content(Arc::clone(&content));

    let coarse_view = view_params_vh(
        [8.0, 16.0, 8.0],
        [0.0, 0.0, -1.0],
        45.0,
        1,
        LodQuality::Low,
        2,
    );
    streamer.update_view(coarse_view);
    let mut ev = wait_idle(&mut streamer);

    let anc = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
    assert!(streamer.is_delivered(anc));

    let fine_view = LodViewParams {
        camera_pos: [40.0, 16.0, 8.0],
        viewport_height_px: 1440.0,
        ..coarse_view
    };
    streamer.update_view(fine_view);
    // 预先准备子块数据并暂存 7 个子块，留出 (2,0,0) 由即时编辑完成最后一块细化。
    let target_c0 = ChunkCoord::new(2, 0, 0);
    let target_lod = LodCoord::l0(target_c0);
    streamer.clear_pending_gen();
    streamer.in_flight_gen.clear();
    streamer.needs_mesh.clear();
    streamer.ready_mesh.clear();
    streamer.l0_mesh_closures.clear();
    streamer.supply_refcounts.clear();
    streamer.l0_supply_chunks.clear();
    streamer.in_flight_mesh.clear();
    for child in anc.children() {
        let chunk = Arc::new(streamer.generator().generate_chunk(child.coord));
        streamer.insert_chunk(child.coord, chunk);
    }
    for child in anc.children() {
        if child != target_lod {
            let empty = Arc::clone(&streamer.empty_geometry);
            let stamp = streamer.authoritative_complete_stamp(child.coord).unwrap();
            streamer.install_complete_l0_slot(child.coord, &empty, stamp, true, false);
            streamer.stage_l0_mesh(child, empty);
        }
    }
    ev.clear();
    while !streamer.pending_lod.is_empty() || !streamer.in_flight_lod.is_empty() {
        streamer.poll(&mut ev);
        std::thread::sleep(Duration::from_millis(1));
    }
    streamer.poll(&mut ev);
    assert!(streamer.find_delivered_ancestor(target_lod) == Some(anc));

    let outcome = streamer.edit_block([2 * 32 + 4, 16, 4], brick);
    assert_eq!(outcome.modified_voxels, 1);
    assert!(
        outcome
            .updated_meshes
            .iter()
            .any(|(coord, _)| *coord == target_lod),
        "编辑完成细化时仍应通过 outcome.updated_meshes 返回目标网格"
    );

    ev.clear();
    streamer.poll(&mut ev);
    assert!(
        ev.iter().any(|e| match e {
            WorldEvent::MeshSwap(batch) => batch.unload.contains(&anc),
            WorldEvent::MeshUnloaded(c) => *c == anc,
            _ => false,
        }),
        "细化释放应通过原子换挡批次通知卸载粗祖先"
    );
    assert!(
        !ev.iter()
            .any(|e| matches!(e, WorldEvent::MeshReady { coord, .. } if *coord == target_lod)),
        "已完成即时交付的目标网格不得再通过 poll() 重复发射散装 MeshReady"
    );
}

#[test]
fn runtime_set_max_lod_transitions_cleanly_without_overlap_or_leaks() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, lod_config(MAX_LOD_LEVEL, 16, 2));
    streamer.update_focus_with_projection(
        ChunkCoord::new(0, 0, 0),
        2,
        crate::lod_tree::DEFAULT_FOV_Y_RAD,
        90.0,
    );
    let mut live: HashSet<LodCoord> = HashSet::new();
    let mut ev = Vec::new();

    let step_until_idle =
        |streamer: &mut WorldStreamer, live: &mut HashSet<LodCoord>, ev: &mut Vec<WorldEvent>| {
            let deadline = Instant::now() + Duration::from_secs(10);
            while !streamer.is_idle() {
                assert!(Instant::now() < deadline, "set_max_lod 流式切换未收敛");
                ev.clear();
                streamer.poll(ev);
                for event in ev.drain(..) {
                    match event {
                        WorldEvent::MeshReady { coord, .. } => {
                            live.insert(coord);
                        }
                        WorldEvent::MeshUnloaded(coord) => {
                            assert!(live.remove(&coord), "不得卸载未交付节点 {coord:?}");
                        }
                        WorldEvent::MeshSwap(batch) => {
                            for (coord, _) in batch.install {
                                live.insert(coord);
                            }
                            for coord in batch.unload {
                                assert!(live.remove(&coord), "不得卸载未交付节点 {coord:?}");
                            }
                        }
                        WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
                    }
                }
                for &node in live.iter() {
                    let mut p = node;
                    while p.level < MAX_LOD_LEVEL {
                        p = p.parent();
                        assert!(
                            !live.contains(&p),
                            "运行时切换 max_lod 期间出现父子重叠: child={node:?}, parent={p:?}"
                        );
                    }
                }
                if !streamer.is_idle() {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
        };

    step_until_idle(&mut streamer, &mut live, &mut ev);
    assert_eq!(streamer.max_lod(), 4);
    assert!(streamer.stats().lod_chunks[4] > 0);

    for target_lod in [1_u8, 4, 0, 3, 2] {
        streamer.set_max_lod(target_lod);
        assert_eq!(streamer.max_lod(), target_lod);
        step_until_idle(&mut streamer, &mut live, &mut ev);
        let stats = streamer.stats();
        assert!(streamer.staged_meshes.is_empty());
        assert!(streamer.stale_delivered.is_empty());
        assert_eq!(live.len(), stats.lod_chunks.iter().sum::<usize>());
        for lvl in ((target_lod as usize) + 1)..LOD_LEVEL_COUNT {
            assert_eq!(
                stats.lod_chunks[lvl], 0,
                "切换到 max_lod={target_lod} 后更高层级 L{lvl} 必须清空"
            );
        }
        if target_lod > 0 {
            assert!(
                stats.lod_chunks[target_lod as usize] > 0,
                "切换到 max_lod={target_lod} 后该层级应存在活跃网格"
            );
        }
    }
}

#[test]
fn dynamic_transition_face_mask_remeshes_boundary_coarse_chunks_and_isolates_cache() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, StreamerConfig::default());
    let make_view = |cam_x: f32| {
        view_params_vh(
            [cam_x, 8.0, 8.0],
            [1.0, 0.0, 0.0],
            180.0,
            2,
            LodQuality::Medium,
            2,
        )
    };

    streamer.update_view(make_view(8.0));
    let _ = wait_idle(&mut streamer);

    // 找出留在 Cut 中且在镜头移动后会发生 TransitionSpec 变化的粗地表块（L1, y=0）
    let initial_specs = streamer.delivered_coarse_specs();
    let mut target_lod = None;
    for step_x in [24.0_f32, 40.0, 56.0, 72.0] {
        streamer.update_view(make_view(step_x));
        let step_ev = wait_idle(&mut streamer);
        for (&lod, &old_spec) in &initial_specs {
            if lod.level == 1
                && lod.coord.y == 0
                && streamer.is_desired(lod)
                && let Some(new_spec) = streamer.delivered_spec(lod)
                && new_spec != old_spec
            {
                let updated = step_ev.iter().any(|e| match e {
                    WorldEvent::MeshReady { coord, .. } => *coord == lod,
                    WorldEvent::MeshSwap(batch) => {
                        batch.install.iter().any(|(coord, _)| *coord == lod)
                    }
                    _ => false,
                });
                if updated {
                    target_lod = Some((lod, old_spec, new_spec));
                    break;
                }
            }
        }
        if target_lod.is_some() {
            break;
        }
    }

    let (lod, old_spec, new_spec) =
        target_lod.expect("移动视角必须触发至少一个粗边界块的 TransitionSpec 动态重构");
    assert_ne!(old_spec, new_spec);

    // 验证 MeshLruCache 按 TransitionSpec 隔离：即使新掩码已写入缓存，查询其他掩码不得误命中。
    let mode = streamer.desired_lod_field_mode(lod);
    let cached_new = streamer.mesh_cache.get_in_mode(lod, new_spec, mode);
    assert!(cached_new.is_some(), "新 TransitionSpec 粗网格应已入缓存");
    let diff_spec = TransitionSpec::uniform(old_spec.faces ^ 0b0011_1111);
    assert!(
        streamer
            .mesh_cache
            .get_in_mode(lod, diff_spec, mode)
            .is_none(),
        "不同 TransitionSpec 不得命中错误掩码的缓存粗网格"
    );
}

#[test]
fn atomic_swap_fence_prevents_refinement_and_coarsening_seams_in_both_arrival_orders() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let make_view = |cam_x: f32| {
        view_params_vh(
            [cam_x, 8.0, 8.0],
            [1.0, 0.0, 0.0],
            180.0,
            2,
            LodQuality::Medium,
            2,
        )
    };

    // 先探测一对相变步（step_a -> step_b）中存在：
    // - `anc` (`L1`, step_a 整块 -> step_b 细化为 L0 子块)
    // - 邻接粗块 `nb` (`L1`, 全程留在 Cut 内，faces 从 `old_nb_spec` 变为 `new_nb_spec`)
    let mut probe = WorldStreamer::new(generator, StreamerConfig::default());
    probe.update_view(make_view(8.0));
    let mut ev = wait_idle(&mut probe);

    let mut scenario = None;
    let mut prev_pos = 8.0_f32;
    for next_pos in [24.0_f32, 40.0, 56.0, 72.0] {
        let prev_cut = probe.lod_tree.desired().clone();
        let prev_specs = probe.delivered_coarse_specs();
        probe.update_view(make_view(next_pos));
        ev.clear();
        probe.wait_until_idle(&mut ev);
        'find_pair: for &anc in &prev_cut {
            if anc.level != 1 || prev_cut.contains(&anc) && probe.is_desired(anc) {
                continue;
            }
            for (face, dir) in TRANSITION_FACE_DIRS {
                let Some(nb_c) = anc.coord.offset(dir[0], dir[1], dir[2]) else {
                    continue;
                };
                let nb = LodCoord::new(1, nb_c);
                let opp = opposite_face(face);
                if prev_cut.contains(&nb)
                    && probe.is_desired(nb)
                    && let Some(&old_s) = prev_specs.get(&nb)
                    && let Some(new_s) = probe.delivered_spec(nb)
                    && (old_s.faces & opp.bit()) == 0
                    && (new_s.faces & opp.bit()) != 0
                    && anc.children().into_iter().all(|c| probe.is_desired(c))
                {
                    scenario = Some((prev_pos, next_pos, anc, nb, old_s, new_s));
                    break 'find_pair;
                }
            }
        }
        if scenario.is_some() {
            break;
        }
        prev_pos = next_pos;
    }
    let (pose_coarse, pose_fine, anc, nb, old_nb_spec, new_nb_spec) =
        scenario.expect("必须能找到 L1->L0 细化且邻接 L1 粗块掩码 0->face 的确定性场景");
    assert_ne!(old_nb_spec, new_nb_spec);

    // 先采集 pose_fine 下 anc 的 8 个 L0 子块完整几何（用于预热目标 LRU 缓存），
    // 再切回 pose_coarse 获取 anc 在 pose_coarse 的精确 TransitionSpec 与网格。
    let anc_l0_geoms: Vec<(LodCoord, Arc<SurfaceGeometry>)> = anc
        .children()
        .into_iter()
        .map(|c| {
            let geom = probe
                .shared_l0_geometry(c.coord)
                .map(Arc::clone)
                .or_else(|| {
                    probe.mesh_cache.get_l0_shell(
                        c.coord,
                        crate::worldgen::TerrainFieldMode::default_macro_shell(),
                    )
                })
                .or_else(|| {
                    probe
                        .is_l0_pruned_visual(c.coord)
                        .then(|| Arc::clone(&probe.empty_geometry))
                })
                .expect("G->D 闭包下 probe L0 子块必具备有效共享/表壳/剪枝几何");
            (c, geom)
        })
        .collect();

    probe.update_view(make_view(pose_coarse));
    ev.clear();
    probe.wait_until_idle(&mut ev);
    let anc_spec = probe.lod_tree.transition_spec(anc);

    let nb_mode = probe.desired_lod_field_mode(nb);
    let anc_mode = probe.desired_lod_field_mode(anc);
    let nb_new_geom = probe
        .mesh_cache
        .get_in_mode(nb, new_nb_spec, nb_mode)
        .or_else(|| probe.mesh_cache.get(nb, new_nb_spec))
        .expect("probe nb new_spec 必在缓存");
    let nb_old_geom = probe
        .mesh_cache
        .get_in_mode(nb, old_nb_spec, nb_mode)
        .or_else(|| probe.mesh_cache.get(nb, old_nb_spec))
        .expect("probe nb old_spec 必在缓存");
    let anc_geom = probe
        .mesh_cache
        .get_in_mode(anc, anc_spec, anc_mode)
        .or_else(|| probe.mesh_cache.get(anc, anc_spec))
        .unwrap_or_else(|| Arc::clone(&probe.empty_geometry));

    let verify_step_atomic = |mut streamer: WorldStreamer,
                              next_pose: f32,
                              is_refine: bool,
                              cache_nb_new: bool,
                              cache_side_other: bool| {
        let mut live: HashSet<LodCoord> = streamer
            .delivered
            .iter()
            .enumerate()
            .flat_map(|(lvl, map)| map.keys().map(move |&c| LodCoord::new(lvl as u8, c)))
            .collect();
        streamer.mesh_cache.clear();
        if cache_nb_new {
            let target_spec = if is_refine { new_nb_spec } else { old_nb_spec };
            let target_geom = if is_refine {
                Arc::clone(&nb_new_geom)
            } else {
                Arc::clone(&nb_old_geom)
            };
            streamer
                .mesh_cache
                .insert_in_mode(nb, target_spec, nb_mode, Arc::clone(&target_geom));
            streamer.mesh_cache.insert(nb, target_spec, target_geom);
        }
        if cache_side_other {
            if is_refine {
                for (c, g) in &anc_l0_geoms {
                    let stamp = streamer.authoritative_complete_stamp(c.coord).unwrap();
                    streamer.mesh_cache.insert_l0(c.coord, stamp, Arc::clone(g));
                    streamer.mesh_cache.insert_l0_shell(
                        c.coord,
                        crate::worldgen::TerrainFieldMode::default_macro_shell(),
                        Arc::clone(g),
                    );
                }
            } else {
                streamer
                    .mesh_cache
                    .insert_in_mode(anc, anc_spec, anc_mode, Arc::clone(&anc_geom));
                streamer
                    .mesh_cache
                    .insert(anc, anc_spec, Arc::clone(&anc_geom));
            }
        }

        streamer.update_view(make_view(next_pose));
        // 刚执行 update_view（且已缓存一侧）时，若另一侧尚未完成，pending_events 不得提前泄漏单边切换。
        if !(cache_nb_new && cache_side_other) {
            assert!(
                streamer.staged_meshes.contains_key(&nb)
                    || anc
                        .children()
                        .into_iter()
                        .any(|c| streamer.staged_meshes.contains_key(&c))
                    || streamer.staged_meshes.contains_key(&anc),
                "先到达的一侧必须留在 staged_meshes 等待栅栏"
            );
            let expected_nb_spec = if is_refine { old_nb_spec } else { new_nb_spec };
            assert_eq!(
                streamer.delivered_spec(nb),
                Some(expected_nb_spec),
                "另一侧未就绪前 nb 不得提前切至新 TransitionSpec"
            );
        }

        let mut poll_ev = Vec::new();
        let mut saw_transition_frame = false;
        loop {
            poll_ev.clear();
            streamer.poll(&mut poll_ev);
            let mut emitted_nb = false;
            let mut emitted_anc_swap = false;
            for event in &poll_ev {
                match event {
                    WorldEvent::MeshReady { coord, .. } => {
                        live.insert(*coord);
                        if *coord == nb {
                            emitted_nb = true;
                        } else if !is_refine && *coord == anc {
                            emitted_anc_swap = true;
                        }
                    }
                    WorldEvent::MeshUnloaded(coord) => {
                        live.remove(coord);
                        if is_refine && *coord == anc {
                            emitted_anc_swap = true;
                        }
                    }
                    WorldEvent::MeshSwap(batch) => {
                        let mut batch_has_nb = false;
                        let mut batch_has_anc = false;
                        for (coord, _) in &batch.install {
                            live.insert(*coord);
                            if *coord == nb {
                                batch_has_nb = true;
                            } else if !is_refine && *coord == anc {
                                batch_has_anc = true;
                            }
                        }
                        for coord in &batch.unload {
                            live.remove(coord);
                            if is_refine && *coord == anc {
                                batch_has_anc = true;
                            }
                        }
                        assert_eq!(
                            batch_has_nb, batch_has_anc,
                            "anc 与邻接粗块 nb 必须封装在同一 MeshSwapBatch 内原子交接 (is_refine={is_refine})"
                        );
                        emitted_nb |= batch_has_nb;
                        emitted_anc_swap |= batch_has_anc;
                    }
                    WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
                }
            }
            assert_eq!(
                emitted_nb, emitted_anc_swap,
                "anc 与邻接粗块 nb 必须在同一 poll 批次中原子同步发布 (is_refine={is_refine})"
            );
            if emitted_nb {
                saw_transition_frame = true;
            }
            let anc_live = live.contains(&anc);
            let l0s_live = anc
                .children()
                .into_iter()
                .filter(|c| live.contains(c))
                .count();
            assert!(
                (anc_live && l0s_live == 0) || (!anc_live && l0s_live == 8),
                "任意 poll 帧内不得出现父子双层重叠或部分细化/粗化: anc_live={anc_live}, l0s_live={l0s_live}"
            );
            let expected_nb_spec = match (is_refine, anc_live) {
                (true, true) | (false, true) => old_nb_spec,
                (true, false) | (false, false) => new_nb_spec,
            };
            assert_eq!(
                streamer.delivered_spec(nb),
                Some(expected_nb_spec),
                "每帧 poll 后 nb 的已交付 TransitionSpec 必须与 anc 实时拓扑严格一致"
            );
            if streamer.is_idle() {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(saw_transition_frame, "必须观测到一次原子协同切换帧");
        assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
    };

    // 情形 1 & 2（细化 L1 -> L0）：nb 先就绪 vs L0 子块先就绪
    for (cache_nb, cache_l0) in [(true, false), (false, true)] {
        let mut s = WorldStreamer::new(generator, StreamerConfig::default());
        s.update_view(make_view(pose_coarse));
        let _ = wait_idle(&mut s);
        verify_step_atomic(s, pose_fine, true, cache_nb, cache_l0);
    }

    // 情形 3 & 4（粗化 L0 -> L1）：nb 先就绪 vs parent(anc) 先就绪
    for (cache_nb, cache_parent) in [(true, false), (false, true)] {
        let mut s = WorldStreamer::new(generator, StreamerConfig::default());
        s.update_view(make_view(pose_fine));
        let _ = wait_idle(&mut s);
        verify_step_atomic(s, pose_coarse, false, cache_nb, cache_parent);
    }
}

#[test]
fn simultaneous_refinement_and_coarsening_wave_converges_without_deadlock_or_seam() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, lod_config(2, 12, 0));
    let make_view = |cam_x: f32, cam_z: f32| {
        view_params_vh(
            [cam_x, 8.0, cam_z],
            [1.0, 0.0, 0.0],
            220.0,
            2,
            LodQuality::Medium,
            3,
        )
    };

    let mut live: HashSet<LodCoord> = HashSet::new();
    let mut frame_ev = Vec::new();
    let check_wave = |s: &mut WorldStreamer,
                      live: &mut HashSet<LodCoord>,
                      frame_ev: &mut Vec<WorldEvent>| {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            assert!(Instant::now() < deadline, "并发细化/粗化波不得死锁或超时");
            frame_ev.clear();
            s.poll(frame_ev);
            for event in frame_ev.iter() {
                match event {
                    WorldEvent::MeshReady { coord, .. } => {
                        live.insert(*coord);
                    }
                    WorldEvent::MeshUnloaded(coord) => {
                        live.remove(coord);
                    }
                    WorldEvent::MeshSwap(batch) => {
                        for (coord, _) in &batch.install {
                            live.insert(*coord);
                        }
                        for coord in &batch.unload {
                            live.remove(coord);
                        }
                    }
                    WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
                }
            }
            // 每个 poll 帧：已交付集合无父子重叠，且任意已交付粗块与其当前期望边界一致时不出现过时单边掩码。
            for &node in live.iter() {
                if node.level == 0 {
                    continue;
                }
                let mut anc = node;
                while anc.level < 2 {
                    anc = anc.parent();
                    assert!(
                        !live.contains(&anc),
                        "帧内出现父子重叠: {node:?} vs {anc:?}"
                    );
                }
                if s.is_desired(node)
                    && let Some(spec) = s.delivered_spec(node)
                {
                    for (face, dir) in TRANSITION_FACE_DIRS {
                        let Some(nb_c) = node.coord.offset(dir[0], dir[1], dir[2]) else {
                            continue;
                        };
                        let nb_same = LodCoord::new(node.level, nb_c);
                        if (spec.faces & face.bit()) != 0 {
                            assert!(
                                !live.contains(&nb_same),
                                "帧内出现单边过渡接缝：{node:?} 已激活面 {face:?}，但同级粗邻块 {nb_same:?} 尚未细化卸载"
                            );
                        }
                    }
                }
            }
            if s.is_idle() {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(s.staged_meshes.is_empty());
        assert!(s.stale_delivered.is_empty());
    };

    streamer.update_view(make_view(8.0, 8.0));
    check_wave(&mut streamer, &mut live, &mut frame_ev);

    // 大步平移 + 折返，同时在前缘触发细化、中带触发 TransitionSpec 翻转、后缘触发粗化。
    for &(cx, cz) in &[(40.0_f32, 24.0), (88.0, 8.0), (24.0, -8.0), (8.0, 8.0)] {
        streamer.update_view(make_view(cx, cz));
        check_wave(&mut streamer, &mut live, &mut frame_ev);
    }
}

#[test]
fn blocked_cluster_memoization_prevents_quadratic_flush_and_preserves_independent_releases() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, lod_config(3, 1, 0));

    let coarse_view = view_params_vh(
        [8.0, 8.0, 8.0],
        [0.0, 0.0, -1.0],
        1.0,
        3,
        LodQuality::Low,
        4,
    );
    // 直接把粗视距 Cut 标为已交付，省去测试内昂贵的后台生成。
    let content = streamer.generator.content_bounds();
    let _ = streamer
        .lod_tree
        .update(coarse_view, content, |_, min_m, max_m| {
            streamer.generator.classify_region(min_m, max_m)
        });
    streamer.view = Some(coarse_view);
    let coarse_desired: Vec<LodCoord> = streamer.lod_tree.desired().iter().copied().collect();
    for lod in coarse_desired {
        let key = streamer.desired_delivery_key(lod);
        streamer.upsert_delivered(lod, DeliveredNode::new(key, lod.level > 0));
    }

    // 切入细化视图，产生数百个新期望后代与待更新 TransitionSpec 邻块。
    let fine_view = LodViewParams {
        viewport_height_px: 720.0,
        quality: LodQuality::Medium,
        ..coarse_view
    };
    let diff = streamer
        .lod_tree
        .update(fine_view, content, |_, min_m, max_m| {
            streamer.generator.classify_region(min_m, max_m)
        });
    streamer.view = Some(fine_view);
    for lod in diff.removed {
        if streamer.is_delivered(lod) {
            streamer.insert_stale_delivered(lod);
        }
    }
    streamer.rebuild_pending_spec_updates_full();

    // 选一个 L0 新叶作为故意未就绪的末端阻塞块，其余所有新期望节点与待改面粗块全部就绪进入 staged_meshes。
    let all_desired: Vec<LodCoord> = streamer.lod_tree.desired().iter().copied().collect();
    let held_back = all_desired
        .iter()
        .copied()
        .find(|&lod| lod.level == 0 && !streamer.is_delivered(lod))
        .expect("细化视图必须包含待交付 L0 叶节点");

    for &lod in &all_desired {
        if lod == held_back {
            continue;
        }
        if !streamer.is_delivered(lod) || streamer.needs_delivered_spec_update(lod) {
            let empty = Arc::clone(&streamer.empty_geometry);
            if lod.level == 0 {
                let stamp = streamer.authoritative_complete_stamp(lod.coord).unwrap();
                streamer.cancel_l0_mesh(lod.coord);
                streamer.in_flight_mesh.remove(&lod.coord);
                streamer.install_complete_l0_slot(lod.coord, &empty, stamp, true, false);
                streamer.stage_l0_mesh(lod, empty);
            } else {
                let spec = streamer.lod_tree.transition_spec(lod);
                streamer.stage_lod_mesh(lod, spec, None, empty);
            }
        }
    }
    let initial_staged = streamer.staged_meshes.len();
    assert!(
        initial_staged > 100,
        "回归场景应具备足够规模的待释放网格，实得 {initial_staged}"
    );

    let mut events = Vec::new();
    // 首次 flush：不依赖 held_back 的独立节点必须照常释放，依赖 held_back 的巨团必须保持原子拦截。
    streamer.flush_ready_transitions(&mut events);
    assert!(
        !streamer.staged_meshes.is_empty(),
        "held_back 未就绪时，依赖它的换挡簇不得提前释放"
    );
    assert!(
        streamer.staged_meshes.len() < initial_staged,
        "与 held_back 无关的独立就绪节点不得被失败记忆化误杀"
    );
    let blocked_remaining = streamer.staged_meshes.len();

    // 连续 20 帧未就绪轮询：单帧线性记忆化应无 O(N²) 退化，且未释放节点数保持不变。
    let t0 = Instant::now();
    for _ in 0..20 {
        events.clear();
        streamer.flush_ready_transitions(&mut events);
        assert!(events.is_empty());
        assert_eq!(streamer.staged_meshes.len(), blocked_remaining);
    }
    let elapsed = t0.elapsed();
    assert!(
        elapsed < Duration::from_secs(1),
        "20 次阻塞 flush 耗时过长 ({elapsed:?})，疑似退化回 O(N²)"
    );

    // 最后 1 块 held_back 就绪后，整个阻塞簇必须一次性原子清空。
    let empty = Arc::clone(&streamer.empty_geometry);
    if held_back.level == 0 {
        let stamp = streamer
            .authoritative_complete_stamp(held_back.coord)
            .unwrap();
        streamer.cancel_l0_mesh(held_back.coord);
        streamer.in_flight_mesh.remove(&held_back.coord);
        streamer.install_complete_l0_slot(held_back.coord, &empty, stamp, true, false);
        streamer.stage_l0_mesh(held_back, empty);
    } else {
        let spec = streamer.lod_tree.transition_spec(held_back);
        streamer.stage_lod_mesh(held_back, spec, None, empty);
    }
    events.clear();
    streamer.flush_ready_transitions(&mut events);
    assert!(streamer.staged_meshes.is_empty());
    assert!(streamer.stale_delivered.is_empty());
    assert!(streamer.is_delivered(held_back));
    streamer.assert_transition_index_consistent();
}

#[test]
fn dirty_chunk_at_4096m_keeps_halo_affected_l4_root_ry15_when_camera_rises_to_4196m() {
    let mut streamer = WorldStreamer::new(
        TerrainGenerator::new(TerrainConfig::default()),
        lod_config(4, 1, 0),
    );

    // 先将相机置于 y=4100m 使 L0(0,256,0) 进入 desired_l0，再编辑该 L4(0,16,0) 底层自然块
    // cy=256 (y∈[4096, 4112)m，最底体素 wy=256*32)：
    // 该脏块落入相邻下层粗根 L4(0,15,0) (y∈[3840, 4096)m) 的 +1 块正侧构网 Halo 中。
    let edit_view = view_params(
        [8.0, 4_100.0, 8.0],
        [0.0, 0.0, -1.0],
        4,
        LodQuality::Medium,
        4,
    );
    streamer.update_view(edit_view);
    let outcome = streamer.place_natural_voxel([16, 256 * 32, 16], NaturalId(1));
    assert_eq!(outcome.modified_voxels, 1);
    let affected_root = LodCoord::new(4, ChunkCoord::new(0, 15, 0));
    assert!(
        streamer.lod_overlay.has_dirty_in_node(affected_root),
        "前置条件：cy=256 脏块必须命中下层粗根 L4(0,15,0) 的正侧 Halo"
    );

    // 相机升至 y=4196m（camera_root_y_m=[4132, 4260] 仅落在 ry=16 内，默认地表带远在视窗外），
    // 含 Halo 余量的 dirty_axis_bounds_in_range_m 必须将 cy=256 扩展至 [4080, 4144) 从而保留 ry=15 粗根。
    let view = LodViewParams {
        camera_pos: [8.0, 4_196.0, 8.0],
        ..edit_view
    };
    streamer.update_view(view);

    assert_eq!(
        streamer.lod_tree.root_y_span(),
        Some((15, 16)),
        "y=4196m (r=4) 下必须保留受 cy=256 构网 Halo 影响的 ry=15 粗根，不得仅剩 ry=16"
    );
    assert!(
        streamer
            .lod_tree
            .desired()
            .iter()
            .any(|&n| n.has_ancestor(affected_root)),
        "L4(0,15,0) 及其细化后代必须存在于 Render Cut 中以承载 cy=256 的正侧 Halo 表面"
    );
}

#[test]
fn cold_edit_and_revert_recompute_stationary_camera_render_cut() {
    let mut streamer = WorldStreamer::new(
        TerrainGenerator::new(TerrainConfig::default()),
        lod_config(4, 8, 0),
    );
    let view = view_params(
        [8.0, 4_196.0, 8.0],
        [0.0, 0.0, -1.0],
        4,
        LodQuality::Medium,
        4,
    );
    // 1. 先在静止高空视图建立 Cut：此时无任何脏块，ry=15 被裁剪掉，仅剩 ry=16。
    streamer.update_view(view);
    let mut ev = wait_idle(&mut streamer);
    assert_eq!(streamer.lod_tree.root_y_span(), Some((16, 16)));
    let affected_root = LodCoord::new(4, ChunkCoord::new(0, 15, 0));

    // 2. 静止相机下直接对原被裁掉的高空层 cy=256 执行冷编辑：必须立即重算 Cut 纳入 ry=15 并产出网格。
    let brick = brick_id();
    let (outcome, undo) = streamer
        .commit_vdb_edits(&[(
            WorldVoxel::new(16, 256 * 32, 16),
            VoxelSample {
                block: brick,
                ..VoxelSample::AIR
            },
        )])
        .unwrap();
    assert_eq!(
        streamer.lod_tree.root_y_span(),
        Some((15, 16)),
        "静止相机下冷编辑扩展脏覆盖区间必须立即重算视图 Cut 纳入 ry=15"
    );
    assert!(
        streamer
            .lod_tree
            .desired()
            .iter()
            .any(|&n| n.has_ancestor(affected_root))
    );
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    let has_non_empty_immediate = outcome.updated_meshes.iter().any(|(_, g)| !g.is_empty());
    let has_non_empty_async = ev.iter().any(|e| match e {
        WorldEvent::MeshReady { geometry, .. } => !geometry.is_empty(),
        WorldEvent::MeshSwap(b) => b.install.iter().any(|(_, g)| !g.is_empty()),
        _ => false,
    });
    assert!(
        has_non_empty_immediate || has_non_empty_async,
        "静止相机下冷写入高空建筑后必须交付非空远景/局部网格"
    );

    // 3. 静止相机下反向撤销回纯空：必须重算 Cut 重新剪除 ry=15。
    streamer.apply_vdb_undo(undo).unwrap();
    assert_eq!(
        streamer.lod_tree.root_y_span(),
        Some((16, 16)),
        "静止相机下清空高空脏块后必须立即重算 Cut 剪除 ry=15"
    );
}

#[test]
fn downgrade_fold_then_upgrade_invalidates_stale_high_lod_cache() {
    let mut streamer = WorldStreamer::new(
        TerrainGenerator::new(TerrainConfig::default()),
        lod_config(4, 16, 0),
    );
    let brick = brick_id();
    let sky_cc = ChunkCoord::new(0, 256, 0);
    let [ox, oy, oz] = sky_cc.origin_voxel().unwrap();
    let mut edits = Vec::new();
    for dz in 0..16_i64 {
        for dy in 0..16_i64 {
            for dx in 0..16_i64 {
                edits.push((
                    WorldVoxel::new(ox + dx, oy + dy, oz + dz),
                    VoxelSample {
                        block: brick,
                        ..VoxelSample::AIR
                    },
                ));
            }
        }
    }
    let (_, undo) = streamer.commit_vdb_edits(&edits).unwrap();

    // 1. max_lod=4 远景观察使高层 LOD（>= L2）将非空脏建筑写入 mesh_cache（高空无地形节点，避免 LRU 驱逐）。
    let far_view = view_params(
        [450.0, 4_150.0, 450.0],
        [-1.0, 0.0, -1.0],
        4,
        LodQuality::Low,
        3,
    );
    streamer.update_view(far_view);
    let mut ev = wait_idle(&mut streamer);
    let cached_high_lod = streamer
        .lod_tree
        .desired()
        .iter()
        .copied()
        .find(|&n| n.level >= 2 && LodCoord::l0(sky_cc).has_ancestor(n))
        .expect("远景视图下应存在包含 sky_cc 的 L2+ 节点");
    let high_spec = streamer.lod_tree.transition_spec(cached_high_lod);
    assert!(
        streamer
            .mesh_cache
            .get(cached_high_lod, high_spec)
            .is_some_and(|g| !g.is_empty()),
        "前置条件：降档前高层节点非空网格必须已进入 mesh_cache"
    );

    // 2. 降档到 max_lod=1 后撤销折叠 sky_cc 回纯空：高层缓存必须同步失效。
    streamer.set_max_lod(1);
    streamer.apply_vdb_undo(undo).unwrap();
    assert!(
        streamer
            .mesh_cache
            .get(cached_high_lod, high_spec)
            .is_none(),
        "降档期间撤销折叠必须连带失效高层 mesh_cache，不得在后续升档时复用"
    );

    // 3. 重新升档回 max_lod=4 并收敛：不得再次交付旧建筑网格。
    streamer.set_max_lod(4);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(!streamer.delivered_non_empty(cached_high_lod));
}

#[test]
fn active_pending_mesh_swap_invalidated_by_cold_neighbor_edit_never_substitutes_empty_geometry() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let make_view = |cam_x: f32| {
        view_params_vh(
            [cam_x, 8.0, 8.0],
            [1.0, 0.0, 0.0],
            180.0,
            2,
            LodQuality::Medium,
            2,
        )
    };

    // 1. 探测 L1->L0 细化相变场景 (pose_coarse -> pose_fine, anc, nb)，确保 anc 下存在非空 L0 子块 A。
    let mut probe =
        WorldStreamer::new(generator, StreamerConfig::default()).with_content(Arc::clone(&content));
    probe.update_view(make_view(8.0));
    let mut ev = wait_idle(&mut probe);

    let mut scenario = None;
    let mut prev_pos = 8.0_f32;
    for next_pos in [24.0_f32, 40.0, 56.0, 72.0] {
        let prev_cut = probe.lod_tree.desired().clone();
        let prev_specs = probe.delivered_coarse_specs();
        probe.update_view(make_view(next_pos));
        ev.clear();
        probe.wait_until_idle(&mut ev);
        'find_pair: for &anc in &prev_cut {
            if anc.level != 1 || probe.is_desired(anc) {
                continue;
            }
            for (face, dir) in TRANSITION_FACE_DIRS {
                let Some(nb_c) = anc.coord.offset(dir[0], dir[1], dir[2]) else {
                    continue;
                };
                let nb = LodCoord::new(1, nb_c);
                let opp = opposite_face(face);
                if prev_cut.contains(&nb)
                    && probe.is_desired(nb)
                    && let Some(&old_s) = prev_specs.get(&nb)
                    && let Some(new_s) = probe.delivered_spec(nb)
                    && (old_s.faces & opp.bit()) == 0
                    && (new_s.faces & opp.bit()) != 0
                    && anc.children().into_iter().all(|c| probe.is_desired(c))
                    && anc.children().into_iter().any(|c| {
                        probe
                            .shared_l0_geometry(c.coord)
                            .is_some_and(|g| !g.is_empty())
                    })
                {
                    scenario = Some((prev_pos, next_pos, anc, nb, new_s));
                    break 'find_pair;
                }
            }
        }
        if scenario.is_some() {
            break;
        }
        prev_pos = next_pos;
    }
    let (pose_coarse, pose_fine, anc, nb, new_nb_spec) =
        scenario.expect("必须能找到含非空 L0 子块的 L1->L0 细化场景");

    let desired_l0s: Vec<LodCoord> = probe
        .lod_tree
        .desired()
        .iter()
        .copied()
        .filter(|lod| lod.level == 0)
        .collect();
    let anc_l0_geoms: Vec<(LodCoord, Arc<SurfaceGeometry>)> = desired_l0s
        .into_iter()
        .filter_map(|c| {
            probe
                .shared_l0_geometry(c.coord)
                .map(Arc::clone)
                .or_else(|| {
                    probe.mesh_cache.get_l0_shell(
                        c.coord,
                        crate::worldgen::TerrainFieldMode::default_macro_shell(),
                    )
                })
                .map(|g| (c, g))
        })
        .collect();
    let delivered_specs: Vec<(LodCoord, TransitionSpec)> =
        probe.delivered_coarse_specs().into_iter().collect();
    let fine_lod_geoms: Vec<(LodCoord, TransitionSpec, Arc<SurfaceGeometry>)> = delivered_specs
        .into_iter()
        .map(|(lod, spec)| {
            let mode = probe.desired_lod_field_mode(lod);
            let geom = probe
                .mesh_cache
                .get_in_mode(lod, spec, mode)
                .or_else(|| probe.mesh_cache.get(lod, spec))
                .unwrap_or_else(|| Arc::clone(&probe.empty_geometry));
            (lod, spec, geom)
        })
        .collect();

    // 2. 在新流式器收敛至 pose_coarse，预热 pose_fine 的 L0 与粗块缓存，
    //    冻结构网后切至 pose_fine（首次 poll 前）直接获得安装非空冷块 A 并卸载父块 anc 的待发 MeshSwap。
    let mut streamer =
        WorldStreamer::new(generator, StreamerConfig::default()).with_content(Arc::clone(&content));
    streamer.update_view(make_view(pose_coarse));
    ev.clear();
    streamer.wait_until_idle(&mut ev);

    streamer.mesh_cache.clear();
    for (c, g) in &anc_l0_geoms {
        if !streamer.is_delivered(*c) {
            let stamp = streamer.authoritative_complete_stamp(c.coord).unwrap();
            streamer.mesh_cache.insert_l0(c.coord, stamp, Arc::clone(g));
            streamer.mesh_cache.insert_l0_shell(
                c.coord,
                crate::worldgen::TerrainFieldMode::default_macro_shell(),
                Arc::clone(g),
            );
        }
    }
    for (lod, spec, geom) in fine_lod_geoms {
        if !streamer.is_delivered(lod) || streamer.delivered_spec(lod) != Some(spec) {
            streamer.mesh_cache.insert_in_mode(
                lod,
                spec,
                crate::worldgen::TerrainFieldMode::default_macro_shell(),
                Arc::clone(&geom),
            );
            streamer.mesh_cache.insert(lod, spec, geom);
        }
    }

    streamer.set_in_flight_limits(1, 0);
    streamer.update_view(make_view(pose_fine));

    let (target_a, parent_p, old_a_arc) = streamer
        .pending_events
        .iter()
        .find_map(|e| {
            let batch = e.as_mesh_swap()?;
            if !batch.unload.contains(&anc) {
                return None;
            }
            batch.install.iter().find_map(|(lod, geom)| {
                if lod.level == 0
                    && !geom.is_empty()
                    && !streamer.chunks.contains_key(&lod.coord)
                    && !streamer.is_l0_collision_retained(lod.coord)
                    && lod.parent() == anc
                {
                    Some((lod.coord, anc, Arc::clone(geom)))
                } else {
                    None
                }
            })
        })
        .expect("缓存细化后首次 poll 前应存在安装非空冷 L0 块 A 且卸载父块 P 的待发 MeshSwap");
    let target_lod = LodCoord::l0(target_a);

    // 3. 维持原视图 pose_fine 与构网冻结，冷编辑 A 的相邻边界（+X 邻块 x=0 紧贴边界），使 A 失效且仍未驻留、无保活。
    let orig = target_a.origin_voxel().unwrap();
    let neighbor_border_voxel = WorldVoxel::new(orig[0] + 32, orig[1] + 28, orig[2] + 16);
    assert_ne!(
        ChunkCoord::from_world_voxel(
            neighbor_border_voxel.x,
            neighbor_border_voxel.y,
            neighbor_border_voxel.z
        ),
        target_a
    );
    let _ = streamer
        .commit_vdb_edits(&[(neighbor_border_voxel, brick_sample)])
        .unwrap();
    assert!(!streamer.chunks.contains_key(&target_a));
    assert!(!streamer.is_l0_collision_retained(target_a));

    // 4. 在构网仍冻结时 poll：绝不可发出把活跃块 A 冒充为 empty_geometry 并卸载父块 P 的 MeshSwap！
    let mut frozen_events = Vec::new();
    streamer.poll(&mut frozen_events);
    let pending_batches = streamer
        .pending_events
        .iter()
        .filter_map(|e| e.as_mesh_swap());
    let frozen_batches = frozen_events.iter().filter_map(|e| match e {
        WorldEvent::MeshSwap(b) => Some(b),
        _ => None,
    });
    for batch in frozen_batches.chain(pending_batches) {
        let has_empty_a = batch
            .install
            .iter()
            .any(|(lod, g)| *lod == target_lod && g.is_empty());
        assert!(
            !has_empty_a,
            "活跃切面中的未就绪块 A 绝不可被替换成 empty_geometry 随 MeshSwap 发出造成画面空洞"
        );
        let has_stale_a = batch
            .install
            .iter()
            .any(|(lod, g)| *lod == target_lod && Arc::ptr_eq(g, &old_a_arc));
        assert!(!has_stale_a, "失效待发 MeshSwap 中不得继续发送旧几何");
        assert!(
            !batch.unload.contains(&parent_p),
            "块 A 新几何未就绪前，粗父块 P 绝不得被提前卸载"
        );
    }
    assert!(
        streamer.is_delivered(parent_p),
        "待发 MeshSwap 回退暂存后，粗父块 P 必须保持在屏覆盖无空洞"
    );
    assert!(
        !streamer.is_delivered(target_lod),
        "构网冻结期间未就绪块 A 不得提前标记为已交付"
    );

    // 5. 解除构网冻结并收敛：A 异步重算齐备后，必须原子换挡安装有效非空新 A 并卸载粗父块 P。
    streamer.set_in_flight_limits(16, 16);
    let final_events = wait_idle(&mut streamer);

    assert!(streamer.is_idle());
    assert!(streamer.is_delivered(target_lod));
    assert!(
        !streamer.is_delivered(parent_p),
        "新几何齐备完成原子换挡后，粗父块 P 必须正常卸载"
    );
    assert_eq!(
        streamer.delivered_spec(nb),
        Some(new_nb_spec),
        "随批次一同回退的邻块 nb 在重新换挡后必须恢复至最新 TransitionSpec"
    );
    let final_shared = Arc::clone(
        streamer
            .shared_l0_geometry(target_a)
            .expect("收敛后 A 必须拥有完整有效共享几何"),
    );
    assert!(!final_shared.is_empty());
    assert!(Arc::ptr_eq(
        streamer.collider().get(target_a).unwrap().geometry(),
        &final_shared
    ));

    let saw_atomic_swap = final_events.iter().any(|e| match e {
        WorldEvent::MeshSwap(batch) => {
            batch.unload.contains(&parent_p)
                && batch
                    .install
                    .iter()
                    .any(|(lod, g)| *lod == target_lod && Arc::ptr_eq(g, &final_shared))
        }
        _ => false,
    });
    assert!(
        saw_atomic_swap,
        "异步结果齐备后必须重新发出安装最新非空 A 并卸载粗父块 P 的原子 MeshSwap"
    );
}

#[test]
fn rollback_pending_mesh_swap_preserves_l1_neighbor_edit_refresh_geometry() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let make_view = |cam_x: f32| {
        view_params_vh(
            [cam_x, 8.0, 8.0],
            [1.0, 0.0, 0.0],
            180.0,
            2,
            LodQuality::Medium,
            2,
        )
    };

    // 1. 探测 L1->L0 细化相变场景，并确定 anc 与切换 TransitionSpec 的 L1 邻块 nb 之间的接壤方向 dir。
    let mut probe =
        WorldStreamer::new(generator, StreamerConfig::default()).with_content(Arc::clone(&content));
    probe.update_view(make_view(8.0));
    let mut ev = wait_idle(&mut probe);

    let mut scenario = None;
    let mut prev_pos = 8.0_f32;
    for next_pos in [24.0_f32, 40.0, 56.0, 72.0] {
        let prev_cut = probe.lod_tree.desired().clone();
        let prev_specs = probe.delivered_coarse_specs();
        probe.update_view(make_view(next_pos));
        ev.clear();
        probe.wait_until_idle(&mut ev);
        'find_pair: for &anc in &prev_cut {
            if anc.level != 1 || probe.is_desired(anc) {
                continue;
            }
            for (face, dir) in TRANSITION_FACE_DIRS {
                let Some(nb_c) = anc.coord.offset(dir[0], dir[1], dir[2]) else {
                    continue;
                };
                let nb = LodCoord::new(1, nb_c);
                let opp = opposite_face(face);
                let has_border_child = anc.children().into_iter().any(|c| {
                    let touches_nb = (dir[0] == 0 || (c.coord.x & 1) == i64::from(dir[0] > 0))
                        && (dir[1] == 0 || (c.coord.y & 1) == i64::from(dir[1] > 0))
                        && (dir[2] == 0 || (c.coord.z & 1) == i64::from(dir[2] > 0));
                    touches_nb
                        && probe.is_desired(c)
                        && probe
                            .shared_l0_geometry(c.coord)
                            .is_some_and(|g| !g.is_empty())
                });
                if prev_cut.contains(&nb)
                    && probe.is_desired(nb)
                    && let Some(&old_s) = prev_specs.get(&nb)
                    && let Some(new_s) = probe.delivered_spec(nb)
                    && (old_s.faces & opp.bit()) == 0
                    && (new_s.faces & opp.bit()) != 0
                    && anc.children().into_iter().all(|c| probe.is_desired(c))
                    && has_border_child
                {
                    scenario = Some((prev_pos, next_pos, anc, nb, dir, old_s, new_s));
                    break 'find_pair;
                }
            }
        }
        if scenario.is_some() {
            break;
        }
        prev_pos = next_pos;
    }
    let (pose_coarse, pose_fine, anc, nb, dir, old_nb_spec, new_nb_spec) =
        scenario.expect("必须能找到含接壤冷 L0 子块的 L1->L0 细化场景");

    let desired_l0s: Vec<LodCoord> = probe
        .lod_tree
        .desired()
        .iter()
        .copied()
        .filter(|lod| lod.level == 0)
        .collect();
    let anc_l0_geoms: Vec<(LodCoord, Arc<SurfaceGeometry>)> = desired_l0s
        .into_iter()
        .filter_map(|c| {
            probe
                .shared_l0_geometry(c.coord)
                .map(Arc::clone)
                .or_else(|| {
                    probe.mesh_cache.get_l0_shell(
                        c.coord,
                        crate::worldgen::TerrainFieldMode::default_macro_shell(),
                    )
                })
                .map(|g| (c, g))
        })
        .collect();
    let delivered_specs: Vec<(LodCoord, TransitionSpec)> =
        probe.delivered_coarse_specs().into_iter().collect();
    let fine_lod_geoms: Vec<(LodCoord, TransitionSpec, Arc<SurfaceGeometry>)> = delivered_specs
        .into_iter()
        .map(|(lod, spec)| {
            let mode = probe.desired_lod_field_mode(lod);
            let geom = probe
                .mesh_cache
                .get_in_mode(lod, spec, mode)
                .or_else(|| probe.mesh_cache.get(lod, spec))
                .unwrap_or_else(|| Arc::clone(&probe.empty_geometry));
            (lod, spec, geom)
        })
        .collect();

    // 2. 在新流式器预热缓存、冻结构网并切至 pose_fine，获得同时安装冷 L0 A 与 UpdateSpec(nb) 的待发 MeshSwap。
    let mut streamer =
        WorldStreamer::new(generator, StreamerConfig::default()).with_content(Arc::clone(&content));
    streamer.update_view(make_view(pose_coarse));
    ev.clear();
    streamer.wait_until_idle(&mut ev);

    streamer.mesh_cache.clear();
    for (c, g) in &anc_l0_geoms {
        if !streamer.is_delivered(*c) {
            let stamp = streamer.authoritative_complete_stamp(c.coord).unwrap();
            streamer.mesh_cache.insert_l0(c.coord, stamp, Arc::clone(g));
            streamer.mesh_cache.insert_l0_shell(
                c.coord,
                crate::worldgen::TerrainFieldMode::default_macro_shell(),
                Arc::clone(g),
            );
        }
    }
    for (lod, spec, geom) in fine_lod_geoms {
        if !streamer.is_delivered(lod) || streamer.delivered_spec(lod) != Some(spec) {
            streamer.mesh_cache.insert_in_mode(
                lod,
                spec,
                crate::worldgen::TerrainFieldMode::default_macro_shell(),
                Arc::clone(&geom),
            );
            streamer.mesh_cache.insert(lod, spec, geom);
        }
    }

    streamer.set_in_flight_limits(1, 0);
    streamer.update_view(make_view(pose_fine));

    let (target_a, old_nb_geom) = streamer
        .pending_events
        .iter()
        .find_map(|e| {
            let batch = e.as_mesh_swap()?;
            if !batch.unload.contains(&anc) {
                return None;
            }
            let nb_geom = batch
                .install
                .iter()
                .find_map(|(lod, g)| (*lod == nb).then(|| Arc::clone(g)))?;
            let child_a = batch.install.iter().find_map(|(lod, geom)| {
                let touches_nb = (dir[0] == 0 || (lod.coord.x & 1) == i64::from(dir[0] > 0))
                    && (dir[1] == 0 || (lod.coord.y & 1) == i64::from(dir[1] > 0))
                    && (dir[2] == 0 || (lod.coord.z & 1) == i64::from(dir[2] > 0));
                if lod.level == 0
                    && touches_nb
                    && !geom.is_empty()
                    && !streamer.chunks.contains_key(&lod.coord)
                    && !streamer.is_l0_collision_retained(lod.coord)
                    && lod.parent() == anc
                {
                    Some(lod.coord)
                } else {
                    None
                }
            })?;
            Some((child_a, nb_geom))
        })
        .expect("缓存细化后应存在同时包含接壤冷 L0 子块 A 与邻块 nb UpdateSpec 的待发 MeshSwap");

    // 3. 保持 A 未就绪，在 nb 内紧贴 A 的边界放砖，并同批在 nb 内修改足以改变 nb 几何表面的体素。
    let a_orig = target_a.origin_voxel().unwrap();
    let axis_coord = |origin: i64, d: i64| -> i64 {
        if d > 0 {
            origin + 32
        } else if d < 0 {
            origin - 1
        } else {
            origin + 16
        }
    };
    let border_in_nb = WorldVoxel::new(
        axis_coord(a_orig[0], dir[0]),
        if dir[1] == 0 {
            a_orig[1] + 28
        } else {
            axis_coord(a_orig[1], dir[1])
        },
        axis_coord(a_orig[2], dir[2]),
    );
    let border_chunk = ChunkCoord::from_world_voxel(border_in_nb.x, border_in_nb.y, border_in_nb.z);
    assert_eq!(
        LodCoord::l0(border_chunk).parent(),
        nb,
        "边界编辑体素必须位于 L1 邻块 nb 内"
    );
    assert_ne!(border_chunk, target_a);

    // 同批再在 nb 中心附近放置一块 2×2×2 硬方块（L1 阈值为 1，必改变 nb 表面几何）。
    let nb_orig = nb.origin_voxel().unwrap();
    let mut edits = vec![(border_in_nb, brick_sample)];
    for dz in 0..2_i64 {
        for dy in 0..2_i64 {
            for dx in 0..2_i64 {
                let v = WorldVoxel::new(
                    nb_orig[0] + 30 + dx,
                    nb_orig[1] + 54 + dy,
                    nb_orig[2] + 30 + dz,
                );
                assert_eq!(
                    LodCoord::l0(ChunkCoord::from_world_voxel(v.x, v.y, v.z)).parent(),
                    nb
                );
                edits.push((v, brick_sample));
            }
        }
    }
    let (outcome, _undo) = streamer.commit_vdb_edits(&edits).unwrap();
    assert!(outcome.modified_voxels >= 1);
    assert!(!streamer.chunks.contains_key(&target_a));
    assert!(!streamer.is_l0_collision_retained(target_a));

    // 验证回退换批栅栏生效，且绝未把编辑前旧 nb 复活回 staged_meshes。
    assert!(
        streamer.is_delivered(anc),
        "冷子块 A 未就绪时粗父块 anc 必须保持在屏覆盖"
    );
    assert!(
        streamer.lod_overlay.has_refresh(nb),
        "受本批编辑影响的粗邻块 nb 必须保持待刷新标记"
    );
    assert!(
        !streamer.staged_meshes.contains_key(&nb),
        "rollback_pending_mesh_swap 严禁把已需刷新的旧 nb 复活回 staged_meshes"
    );
    // 回归校验：回滚后 nb 完整恢复换挡前的原在屏交付键（old_nb_spec），
    // 且增量路径、全量重建与不变量真值保持完全一致，准确标出待更新的 nb。
    assert!(streamer.is_delivered(nb));
    assert_eq!(streamer.delivered_spec(nb), Some(old_nb_spec));
    assert!(streamer.pending_spec_updates.contains(&nb));
    streamer.assert_transition_index_consistent();
    let expected_pending_before_rebuild = streamer.pending_spec_updates.clone();
    streamer.rebuild_pending_spec_updates_full();
    assert_eq!(
        streamer.pending_spec_updates, expected_pending_before_rebuild,
        "全量重建 pending_spec_updates 必须与回滚后的增量口径完全一致"
    );
    streamer.assert_transition_index_consistent();

    // 4. 解除构网冻结并收敛：验证最终交付给渲染层的 nb 几何与按新输入重建的预期几何完全一致。
    streamer.set_in_flight_limits(16, 16);
    let final_events = wait_idle(&mut streamer);

    assert!(streamer.is_idle());
    assert!(streamer.is_delivered(LodCoord::l0(target_a)));
    assert!(!streamer.is_delivered(anc));
    assert_eq!(
        streamer.delivered_spec(nb),
        Some(new_nb_spec),
        "收敛后 nb 的 TransitionSpec 必须更新为最新值"
    );

    let mut delivered_nb_geom: Option<Arc<SurfaceGeometry>> = None;
    for event in &final_events {
        match event {
            WorldEvent::MeshReady { coord, geometry } if *coord == nb => {
                delivered_nb_geom = Some(Arc::clone(geometry));
            }
            WorldEvent::MeshSwap(batch) => {
                for (coord, geometry) in &batch.install {
                    if *coord == nb {
                        delivered_nb_geom = Some(Arc::clone(geometry));
                    }
                }
            }
            _ => {}
        }
    }
    let delivered_nb =
        delivered_nb_geom.expect("收敛事件流中必须包含邻块 nb 经刷新后交付的最新表面几何");

    // 直接按最新输入与 new_nb_spec 重建预期 nb 几何，逐顶点、逐索引比对验证（不能只断言 spec）。
    let overlay_job = streamer
        .lod_overlay
        .prepare_lod_job(nb, streamer.storage.as_ref());
    assert!(
        overlay_job.is_some(),
        "nb 内存在最新编辑脏块，必须命中 LodOverlayJob"
    );
    let mut gs = WorldgenScratch::default();
    let mut ms = SurfaceScratch::default();
    let mut expected_nb = SurfaceGeometry::default();
    let faulted = LodOverlayJob::run_or_procedural(
        overlay_job,
        &generator,
        nb,
        &mut gs,
        &mut ms,
        new_nb_spec,
        &mut expected_nb,
    );
    assert!(faulted.is_empty());
    assert!(
        expected_nb.vertices != old_nb_geom.vertices || expected_nb.indices != old_nb_geom.indices,
        "测试前置校验：本批编辑必须确实改变 nb 的表面几何"
    );
    assert_eq!(
        delivered_nb.vertices, expected_nb.vertices,
        "最终交付的 nb 顶点数据必须与最新编辑输入重建结果逐顶点完全一致"
    );
    assert_eq!(
        delivered_nb.indices, expected_nb.indices,
        "最终交付的 nb 索引数据必须与最新编辑输入重建结果完全一致"
    );
    assert_eq!(
        delivered_nb.enclosed_underground,
        expected_nb.enclosed_underground
    );
}

#[test]
fn incremental_transition_flush_skips_full_scans_while_blocked_and_wakes_atomically() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, lod_config(MAX_LOD_LEVEL, 4, 2));
    let content = streamer.generator.content_bounds();

    let coarse_view = view_params_vh(
        [8.0, 16.0, 8.0],
        [1.0, 0.0, 0.0],
        180.0,
        MAX_LOD_LEVEL,
        LodQuality::Low,
        2,
    );
    let _ = streamer
        .lod_tree
        .update(coarse_view, content, |_, min_m, max_m| {
            streamer.generator.classify_region(min_m, max_m)
        });
    streamer.view = Some(coarse_view);
    for lod in streamer
        .lod_tree
        .desired()
        .iter()
        .copied()
        .collect::<Vec<_>>()
    {
        let key = streamer.desired_delivery_key(lod);
        streamer.upsert_delivered(lod, DeliveredNode::new(key, lod.level > 0));
    }

    let fine_view = LodViewParams {
        viewport_height_px: 720.0,
        quality: LodQuality::Medium,
        ..coarse_view
    };
    let diff = streamer
        .lod_tree
        .update(fine_view, content, |_, min_m, max_m| {
            streamer.generator.classify_region(min_m, max_m)
        });
    streamer.view = Some(fine_view);
    for lod in diff.removed {
        if streamer.is_delivered(lod) {
            streamer.insert_stale_delivered(lod);
        }
    }
    streamer.rebuild_pending_spec_updates_full();

    let all_desired: Vec<LodCoord> = streamer.lod_tree.desired().iter().copied().collect();
    let held_back = all_desired
        .iter()
        .copied()
        .find(|&lod| lod.level == 0 && !streamer.is_delivered(lod))
        .expect("细化视图必须包含待交付 L0 叶节点");
    for &lod in &all_desired {
        if lod == held_back {
            continue;
        }
        if !streamer.is_delivered(lod) || streamer.needs_delivered_spec_update(lod) {
            let empty = Arc::clone(&streamer.empty_geometry);
            if lod.level == 0 {
                let stamp = streamer.authoritative_complete_stamp(lod.coord).unwrap();
                streamer.cancel_l0_mesh(lod.coord);
                streamer.in_flight_mesh.remove(&lod.coord);
                streamer.install_complete_l0_slot(lod.coord, &empty, stamp, true, false);
                streamer.stage_l0_mesh(lod, empty);
            } else {
                let spec = streamer.lod_tree.transition_spec(lod);
                streamer.stage_lod_mesh(lod, spec, None, empty);
            }
        }
    }

    let mut events = Vec::new();
    streamer.flush_ready_transitions(&mut events);
    assert!(!streamer.staged_meshes.is_empty());
    let (lod_waiters, act_waiters) = streamer.transitions.waiter_entry_counts();
    assert!(
        lod_waiters > 0 || act_waiters > 0,
        "阻塞后必须挂接精确反向等待者边，而非留待每帧全表重扫"
    );
    streamer.assert_transition_index_consistent();

    // 连续 30 帧无新状态变化时，增量过渡必须执行严格 0 次动作检查、0 次规格提升扫描、0 次空祖先退场扫描。
    streamer.transitions.reset_test_counters();
    for _ in 0..30 {
        events.clear();
        streamer.flush_ready_transitions(&mut events);
        assert!(events.is_empty());
    }
    assert_eq!(streamer.transitions.flush_action_checks, 0);
    assert_eq!(streamer.transitions.flush_spec_promote_checks, 0);
    assert_eq!(streamer.transitions.flush_empty_retire_runs, 0);

    // 放行最后 1 个阻塞叶节点：等待者链精确唤醒并一次性原子收口，且清理全部等待者残留。
    let empty = Arc::clone(&streamer.empty_geometry);
    let stamp = streamer
        .authoritative_complete_stamp(held_back.coord)
        .unwrap();
    streamer.cancel_l0_mesh(held_back.coord);
    streamer.in_flight_mesh.remove(&held_back.coord);
    streamer.install_complete_l0_slot(held_back.coord, &empty, stamp, true, false);
    streamer.stage_l0_mesh(held_back, empty);
    events.clear();
    streamer.flush_ready_transitions(&mut events);

    assert!(streamer.staged_meshes.is_empty());
    assert!(streamer.stale_delivered.is_empty());
    assert!(streamer.is_delivered(held_back));
    assert_eq!(streamer.transitions.waiter_entry_counts(), (0, 0));
    streamer.assert_transition_index_consistent();
}

#[test]
fn incremental_transition_indices_stay_consistent_across_moves_turnaround_edits_and_teardown() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, lod_config(3, 8, 2));
    let brick = brick_id();
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };

    let make_view =
        |pos: [f32; 3], fwd: [f32; 3]| view_params_vh(pos, fwd, 360.0, 3, LodQuality::Medium, 2);

    let mut ev = Vec::new();
    let mut live_delivered: HashSet<LodCoord> = HashSet::new();
    let apply_events = |live: &mut HashSet<LodCoord>, events: &[WorldEvent]| {
        for event in events {
            match event {
                WorldEvent::MeshReady { coord, .. } => {
                    live.insert(*coord);
                }
                WorldEvent::MeshUnloaded(coord) => {
                    live.remove(coord);
                }
                WorldEvent::MeshSwap(batch) => {
                    for &u in &batch.unload {
                        live.remove(&u);
                    }
                    for &(c, _) in &batch.install {
                        live.insert(c);
                    }
                }
                WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
            }
        }
    };

    // 1. 增量前移 + 突然折返（负路径 1：半途换向、反向过渡、增量 Manhattan-2 spec 同步一致性）。
    let waypoints: &[([f32; 3], [f32; 3], bool)] = &[
        ([8.0, 16.0, 8.0], [1.0, 0.0, 0.0], true),
        ([32.0, 16.0, 8.0], [1.0, 0.0, 0.0], false),
        ([64.0, 20.0, 12.0], [1.0, 0.0, 0.0], false),
        ([96.0, 24.0, 24.0], [1.0, 0.0, 0.0], false),
        // 不等收敛即突然 180° 折返
        ([48.0, 18.0, 10.0], [-1.0, 0.0, 0.0], false),
        ([12.0, 16.0, 8.0], [-1.0, 0.0, 0.0], true),
    ];

    for &(pos, fwd, wait_converge) in waypoints {
        streamer.update_view(make_view(pos, fwd));
        streamer.assert_transition_index_consistent();
        if wait_converge {
            ev.clear();
            streamer.wait_until_idle(&mut ev);
            apply_events(&mut live_delivered, &ev);
            streamer.assert_transition_index_consistent();
        } else {
            for _ in 0..4 {
                ev.clear();
                streamer.poll(&mut ev);
                apply_events(&mut live_delivered, &ev);
                streamer.assert_transition_index_consistent();
                std::thread::sleep(Duration::from_millis(2));
            }
        }
    }

    // 2. 过渡中途插入编辑 + 撤销打断（负路径 2：编辑/撤销并发打断活跃换挡）。
    streamer.update_view(make_view([56.0, 16.0, 8.0], [1.0, 0.0, 0.0]));
    streamer.assert_transition_index_consistent();
    let (_, undo) = streamer
        .commit_vdb_edits(&[
            (WorldVoxel::new(32 + 4, 16, 4), brick_sample),
            (WorldVoxel::new(64 + 4, 16, 4), brick_sample),
        ])
        .unwrap();
    streamer.assert_transition_index_consistent();
    ev.clear();
    streamer.poll(&mut ev);
    apply_events(&mut live_delivered, &ev);
    streamer.assert_transition_index_consistent();

    streamer.apply_vdb_undo(undo).unwrap();
    streamer.assert_transition_index_consistent();
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    apply_events(&mut live_delivered, &ev);
    streamer.assert_transition_index_consistent();

    // 收敛后屏幕交付集合必须与期望切面严丝合缝，且无任何残留等待者或无主过期项。
    assert_eq!(live_delivered, *streamer.lod_tree.desired());
    assert!(streamer.staged_meshes.is_empty());
    assert!(streamer.stale_delivered.is_empty());
    assert!(streamer.stale_ancestor_counts.is_empty());
    assert!(streamer.pending_spec_updates.is_empty());
    assert!(streamer.empty_stale_refine_candidates.is_empty());
    assert_eq!(streamer.transitions.waiter_entry_counts(), (0, 0));

    // 3. 世界切换 / teardown 清理负路径（负路径 3：所有新增增量索引与等待者必须归零）。
    streamer.update_view(make_view([120.0, 16.0, 8.0], [1.0, 0.0, 0.0]));
    let _ = streamer.teardown_channels_and_take_storage();
    assert!(streamer.pending_lod.is_empty());
    assert!(streamer.in_flight_lod.is_empty());
    assert!(streamer.stale_ancestor_counts.is_empty());
    assert!(streamer.empty_stale_refine_candidates.is_empty());
    assert!(streamer.pending_spec_updates.is_empty());
    assert_eq!(streamer.transitions.waiter_entry_counts(), (0, 0));
}

#[test]
fn branch_blackened_refine_retains_waiter_edge_and_wakes_when_shared_neighbor_subdivides() {
    use super::super::transition::TransitionAction;

    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 11,
        base_height: 8,
        relief: 0.0,
        sea_level: 0,
        caves: false,
    });
    let mut streamer = WorldStreamer::new(generator, lod_config(1, 4, 0));
    let content = streamer.generator.content_bounds();

    // 探测真实 L1/L0 切面：存在未细分 L1 节点 P 至少在两个正交面上邻接已细分的 L1 节点 S、R，
    // 且向 P 靠近后的 view2 会细分 P，同时保持 R 与 S 仍处于 L0 细分态（R 的切面完全不变）。
    let mut found = None;
    for vh in [120.0_f32, 160.0, 200.0, 240.0, 280.0, 320.0] {
        let view1 = view_params_vh(
            [16.0, 4.0, 16.0],
            [1.0, 0.0, 0.0],
            vh,
            1,
            LodQuality::Medium,
            3,
        );
        let mut t1 = crate::lod_tree::LodTree::default();
        let _ = t1.update(view1, content, |_, min_m, max_m| {
            generator.classify_region(min_m, max_m)
        });
        for &p in t1.desired() {
            if p.level != 1 || p.coord.y != 0 {
                continue;
            }
            let spec = t1.transition_spec(p);
            if spec.faces.count_ones() < 2 {
                continue;
            }
            let mut split_nbs = Vec::new();
            for (face, dir) in TRANSITION_FACE_DIRS {
                if (spec.faces & face.bit()) != 0
                    && dir[1] == 0
                    && let Some(c) = p.coord.offset(dir[0], dir[1], dir[2])
                {
                    let nb = LodCoord::new(1, c);
                    if nb.children().into_iter().all(|ch| t1.is_desired(ch)) {
                        split_nbs.push(nb);
                    }
                }
            }
            if split_nbs.len() < 2 {
                continue;
            }
            let p_center = [
                (p.coord.x as f32 + 0.5) * 32.0,
                4.0,
                (p.coord.z as f32 + 0.5) * 32.0,
            ];
            let s = split_nbs[0];
            let r = split_nbs[1];
            let r_center = [
                (r.coord.x as f32 + 0.5) * 32.0,
                4.0,
                (r.coord.z as f32 + 0.5) * 32.0,
            ];
            let targets = [
                p_center,
                [
                    (p_center[0] + r_center[0]) * 0.5,
                    4.0,
                    (p_center[2] + r_center[2]) * 0.5,
                ],
                r_center,
            ];
            'search_v2: for target in targets {
                for alpha in [0.35_f32, 0.55, 0.75, 1.0] {
                    for vh2 in [vh, vh * 1.4, vh * 1.8] {
                        let view2 = LodViewParams {
                            camera_pos: [
                                16.0 + (target[0] - 16.0) * alpha,
                                4.0,
                                16.0 + (target[2] - 16.0) * alpha,
                            ],
                            viewport_height_px: vh2,
                            ..view1
                        };
                        let mut t2 = crate::lod_tree::LodTree::default();
                        let _ = t2.update(view2, content, |_, min_m, max_m| {
                            generator.classify_region(min_m, max_m)
                        });
                        if t2.is_desired(p) || !p.children().into_iter().all(|ch| t2.is_desired(ch))
                        {
                            continue;
                        }
                        if !r.children().into_iter().all(|ch| t2.is_desired(ch))
                            || !s.children().into_iter().all(|ch| t2.is_desired(ch))
                        {
                            continue;
                        }
                        // 保证 view2 中 R 周围不再出现新的未暂存粗邻块 UpdateSpec 阻塞（所有粗面邻块要么一并细分，要么 spec 保持不变）。
                        let r_free_of_new_spec_deps =
                            TRANSITION_FACE_DIRS.iter().all(|&(_, dir)| {
                                let Some(c) = r.coord.offset(dir[0], dir[1], dir[2]) else {
                                    return true;
                                };
                                let nb = LodCoord::new(1, c);
                                !t2.is_desired(nb)
                                    || (t1.is_desired(nb)
                                        && t1.transition_spec(nb) == t2.transition_spec(nb))
                            });
                        if r_free_of_new_spec_deps {
                            found = Some((view1, view2, p, s, r));
                            break 'search_v2;
                        }
                    }
                }
            }
            if found.is_some() {
                break;
            }
        }
        if found.is_some() {
            break;
        }
    }
    let (view1, view2, p, s, r) =
        found.expect("平地 L1 切面应存在双过渡面邻接 S/R 且前移细分 P 时 R 切面不变的几何配置");

    // 建立 view1 切面，将除 S/R 外全部期望节点设为已交付；P 持有旧 spec=NONE 且已暂存最新 spec1（UpdateSpec(P) 本地就绪）；
    // R 滞留于 stale_delivered 且全部 8 个 L0 子块已暂存就绪；S 滞留于 stale_delivered 且故意缺 1 个 L0 子块。
    let _ = streamer.lod_tree.update(view1, content, |_, min_m, max_m| {
        streamer.generator.classify_region(min_m, max_m)
    });
    streamer.view = Some(view1);
    streamer.focus_chunk = ChunkCoord::new(1, 0, 1);

    let r_children: HashSet<LodCoord> = r.children().into_iter().collect();
    let s_children: Vec<LodCoord> = s.children().into_iter().collect();
    let s_missing = s_children[0];
    let s_children_set: HashSet<LodCoord> = s_children.iter().copied().collect();

    let desired_v1: Vec<LodCoord> = streamer.lod_tree.desired().iter().copied().collect();
    for lod in desired_v1 {
        if r_children.contains(&lod) || s_children_set.contains(&lod) {
            continue;
        }
        let key = if lod == p {
            DeliveryKey::coarse(
                streamer.desired_lod_field_mode(lod),
                TransitionSpec::NONE,
                0,
            )
        } else {
            streamer.desired_delivery_key(lod)
        };
        streamer.upsert_delivered(lod, DeliveredNode::new(key, lod.level > 0));
    }
    let r_key = DeliveryKey::coarse(streamer.desired_lod_field_mode(r), TransitionSpec::NONE, 0);
    streamer.upsert_delivered(r, DeliveredNode::new(r_key, true));
    streamer.insert_stale_delivered(r);

    let s_key = DeliveryKey::coarse(streamer.desired_lod_field_mode(s), TransitionSpec::NONE, 0);
    streamer.upsert_delivered(s, DeliveredNode::new(s_key, true));
    streamer.insert_stale_delivered(s);

    streamer.rebuild_pending_spec_updates_full();
    assert!(streamer.pending_spec_updates.contains(&p));

    let empty = Arc::clone(&streamer.empty_geometry);
    let p_spec = streamer.lod_tree.transition_spec(p);
    streamer.stage_lod_mesh(p, p_spec, None, Arc::clone(&empty));

    for &ch in &r_children {
        let stamp = streamer.authoritative_complete_stamp(ch.coord).unwrap();
        streamer.install_complete_l0_slot(ch.coord, &empty, stamp, true, false);
        streamer.stage_l0_mesh(ch, Arc::clone(&empty));
    }
    for &ch in &s_children {
        if ch == s_missing {
            continue;
        }
        let stamp = streamer.authoritative_complete_stamp(ch.coord).unwrap();
        streamer.install_complete_l0_slot(ch.coord, &empty, stamp, true, false);
        streamer.stage_l0_mesh(ch, Arc::clone(&empty));
    }

    // 确认依赖图满足反例拓扑：UpdateSpec(P) 依赖 Refine(S) 与 Refine(R)，且 Refine(R) 依赖 UpdateSpec(P)。
    let mut p_deps = Vec::new();
    streamer.push_action_dependencies(TransitionAction::UpdateSpec(p), &mut |d| p_deps.push(d));
    assert!(p_deps.contains(&TransitionAction::Refine(s)));
    assert!(p_deps.contains(&TransitionAction::Refine(r)));
    let mut r_deps = Vec::new();
    streamer.push_action_dependencies(TransitionAction::Refine(r), &mut |d| r_deps.push(d));
    assert!(r_deps.contains(&TransitionAction::UpdateSpec(p)));

    // 同轮先把 Refine(R) 压底、再把 UpdateSpec(P) 压顶：LIFO 先展开 UpdateSpec(P)，访问 Refine(R) 后撞上缺子块的 Refine(S)，
    // 使 Refine(R) 在同轮随后出队时命中 known_blocked 被跳过；修复后必须保留 P -> R 等待边。
    streamer.transitions.clear();
    streamer
        .transitions
        .mark_action_dirty(TransitionAction::Refine(r));
    streamer
        .transitions
        .mark_action_dirty(TransitionAction::UpdateSpec(p));

    let mut events = Vec::new();
    streamer.flush_ready_transitions(&mut events);
    assert!(events.is_empty());
    assert!(streamer.stale_delivered.contains(&r));
    assert!(streamer.stale_delivered.contains(&s));
    streamer.assert_transition_index_consistent();

    // 触发普通增量移动至 view2：P 细分离开 desired，而 R 的 L0 切面完全不变、S 仍缺子块。
    // Refine(R) 必须通过 P -> R 等待边被立刻唤醒并释放，绝不永久滞留于 stale_delivered。
    streamer.set_in_flight_limits(0, 0);
    streamer.reconcile_view_inner(view2, false, false);

    assert!(
        !streamer.stale_delivered.contains(&r) && !streamer.is_delivered(r),
        "共享邻块 P 细分退出后，原先被连带标黑跳过的 Refine(R) 必须被立刻唤醒并卸载旧 R"
    );
    for &ch in &r_children {
        assert!(
            streamer.is_delivered(ch),
            "Refine(R) 放行后其全部 L0 子块必须已交付：{ch:?}"
        );
    }
    assert!(
        streamer.stale_delivered.contains(&s),
        "仍缺子块的 Refine(S) 必须继续保持原子拦截"
    );
    streamer.assert_transition_index_consistent();
}

#[test]
fn rollback_pending_mesh_swap_preserves_original_delivered_key_and_rejects_mismatched_mode() {
    use crate::{
        lod_overlay::LodRefreshState,
        streamer::delivery_key::{PendingSwapRollback, SwapInstallRollback, SwapUnloadRollback},
        worldgen::TerrainFieldMode,
    };

    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 42,
        base_height: -4,
        sea_level: -64,
        relief: 0.0,
        caves: true,
    });
    let mut streamer = WorldStreamer::new(generator, lod_config(2, 4, 0));
    let view = view_params_vh(
        [8.0, 8.0, 8.0],
        [1.0, 0.0, 0.0],
        360.0,
        2,
        LodQuality::Medium,
        3,
    );
    let content_bounds = streamer.generator.content_bounds();
    let _ = streamer
        .lod_tree
        .update(view, content_bounds, |_, min_m, max_m| {
            streamer.generator.classify_region(min_m, max_m)
        });
    streamer.view = Some(view);
    streamer.near_field_anchor = Some(view.camera_pos);

    let desired_coarse: Vec<LodCoord> = streamer
        .lod_tree
        .desired()
        .iter()
        .copied()
        .filter(|n| n.level == 1)
        .collect();
    assert!(
        desired_coarse.len() >= 2,
        "前置条件：切面应包含至少两个 L1 粗节点"
    );
    let nb = desired_coarse[0];
    let matching_coarse = desired_coarse[1];
    let invalid_l0 = streamer
        .lod_tree
        .desired_l0()
        .iter()
        .copied()
        .next()
        .expect("前置条件：切面应包含 L0 节点");
    let invalid_l0_lod = LodCoord::l0(invalid_l0);

    // 选一个不在 desired 内的 L1 祖先模拟被本批 MeshSwap 卸载的旧粗块。
    let anc = invalid_l0_lod.parent();
    assert!(
        !streamer.is_desired(anc),
        "前置条件：L0 子块的父块 anc 不在当前 desired 中"
    );

    let nb_target_mode = streamer.desired_lod_field_mode(nb);
    let nb_wrong_mode = if nb_target_mode == TerrainFieldMode::Full {
        TerrainFieldMode::default_macro_shell()
    } else {
        TerrainFieldMode::Full
    };
    let nb_new_spec = streamer.lod_tree.transition_spec(nb);
    let nb_old_spec = TransitionSpec::uniform(nb_new_spec.faces ^ 1);
    let anc_old_spec = TransitionSpec::uniform(0b0000_0101);
    let anc_old_mode = TerrainFieldMode::default_macro_shell();
    let anc_old_node = DeliveredNode::new(DeliveryKey::coarse(anc_old_mode, anc_old_spec, 0), true);
    let nb_old_node = DeliveredNode::new(DeliveryKey::coarse(nb_target_mode, nb_old_spec, 0), true);

    let matching_key = streamer.desired_delivery_key(matching_coarse);
    let matching_geom = Arc::clone(&streamer.empty_geometry);
    let nb_wrong_key = DeliveryKey::coarse(nb_wrong_mode, nb_new_spec, 0);
    let nb_new_geom = Arc::clone(&streamer.empty_geometry);
    let l0_geom = Arc::clone(&streamer.empty_geometry);
    let l0_key = streamer.desired_delivery_key(invalid_l0_lod);

    // 模拟这笔 MeshSwap 刚刚写入 pending_events 后的在屏状态：
    // anc 已从 delivered 卸载；nb 与 matching_coarse 已写入 delivered；invalid_l0 已写入 delivered。
    streamer.upsert_delivered(nb, DeliveredNode::new(nb_wrong_key, true));
    streamer.upsert_delivered(matching_coarse, DeliveredNode::new(matching_key, false));
    streamer.upsert_delivered(invalid_l0_lod, DeliveredNode::new(l0_key, false));
    streamer.rebuild_pending_spec_updates_full();

    let batch = MeshSwapBatch {
        unload: vec![anc],
        install: vec![
            (invalid_l0_lod, Arc::clone(&l0_geom)),
            (nb, Arc::clone(&nb_new_geom)),
            (matching_coarse, Arc::clone(&matching_geom)),
        ],
    };
    let rollback = PendingSwapRollback {
        unload: vec![(
            anc,
            SwapUnloadRollback {
                delivered: anc_old_node,
                refresh: Some(LodRefreshState {
                    rev: 77,
                    dirty_face_mask: 0b0011,
                    dirty_edge_mask: 0b0101,
                }),
            },
        )],
        install: vec![
            (
                invalid_l0_lod,
                SwapInstallRollback {
                    key: l0_key,
                    prev_delivered: None,
                },
            ),
            (
                nb,
                SwapInstallRollback {
                    key: nb_wrong_key,
                    prev_delivered: Some(SwapUnloadRollback {
                        delivered: nb_old_node,
                        refresh: None,
                    }),
                },
            ),
            (
                matching_coarse,
                SwapInstallRollback {
                    key: matching_key,
                    prev_delivered: None,
                },
            ),
        ],
    };
    streamer
        .pending_events
        .push(PendingEvent::MeshSwap { batch, rollback });

    // 通过同批失效 L0 触发真实 reconcile_pending_mesh_swaps -> rollback_pending_mesh_swap 路径。
    let mut invalidated_l0 = HashSet::new();
    invalidated_l0.insert(invalid_l0);
    let fresh_visuals = HashMap::new();
    streamer.reconcile_pending_mesh_swaps(&invalidated_l0, &fresh_visuals, None);

    assert!(streamer.pending_events.is_empty());

    // 1. 被卸载回滚的 anc 必须完整恢复原 (field_mode, spec, non_empty) 与未决 refresh 状态。
    assert_eq!(
        streamer.delivered_node(anc),
        Some(anc_old_node),
        "rollback 必须完整恢复被卸载祖先的原 DeliveryKey 与 non_empty，不得丢失 spec/field_mode"
    );
    assert!(streamer.stale_delivered.contains(&anc));
    assert_eq!(
        streamer.lod_overlay.refresh_state(anc),
        Some(LodRefreshState {
            rev: 77,
            dirty_face_mask: 0b0011,
            dirty_edge_mask: 0b0101,
        })
    );

    // 2. 被原地 UpdateSpec 覆盖的 nb 必须完整恢复换挡前的原交付键，且绝不把异模式几何复活回 staged_meshes。
    assert_eq!(
        streamer.delivered_node(nb),
        Some(nb_old_node),
        "UpdateSpec 回滚必须恢复换挡前完整原交付键而非删成缺失 spec 的半态"
    );
    assert!(streamer.pending_spec_updates.contains(&nb));
    assert!(
        !streamer.staged_meshes.contains_key(&nb),
        "原构建场模式与当前目标不匹配的粗几何绝不得被按当前目标模式推断并复活进 staged_meshes"
    );

    // 3. 原始交付键与当前目标严格匹配的 matching_coarse 应保留原键回退进 staged_meshes。
    assert_eq!(
        streamer.staged_key(matching_coarse),
        Some(matching_key),
        "原交付键与当前目标一致的粗节点应带原键回退进 staged_meshes"
    );
    assert!(!streamer.is_delivered(matching_coarse));
    streamer.assert_transition_index_consistent();
}

#[test]
fn transition_release_blocks_staged_coarse_with_stale_field_mode_for_deliver_update_spec_and_refine()
 {
    use crate::{streamer::transition::TransitionAction, worldgen::TerrainFieldMode};

    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 42,
        base_height: -4,
        sea_level: -64,
        relief: 0.0,
        caves: true,
    });
    let mut streamer = WorldStreamer::new(generator, lod_config(2, 4, 0));
    let view = view_params_vh(
        [8.0, 8.0, 8.0],
        [1.0, 0.0, 0.0],
        360.0,
        2,
        LodQuality::Medium,
        3,
    );
    let content_bounds = streamer.generator.content_bounds();
    let _ = streamer
        .lod_tree
        .update(view, content_bounds, |_, min_m, max_m| {
            streamer.generator.classify_region(min_m, max_m)
        });
    streamer.view = Some(view);
    streamer.near_field_anchor = Some(view.camera_pos);

    let flip_mode = |m: TerrainFieldMode| {
        if m == TerrainFieldMode::Full {
            TerrainFieldMode::default_macro_shell()
        } else {
            TerrainFieldMode::Full
        }
    };

    // 找到一个全部 8 个 L1 子块均处于 desired 中的 L2 祖先用于测试 Refine，
    // 再找两个不与该 L2 重叠的独立粗节点分别测试 Deliver 与 UpdateSpec。
    let mut refine_anc = None;
    for &lod in streamer.lod_tree.desired() {
        if lod.level == 1 {
            let parent = lod.parent();
            if parent
                .children()
                .into_iter()
                .all(|c| streamer.is_desired(c))
            {
                refine_anc = Some(parent);
                break;
            }
        }
    }
    let refine_anc =
        refine_anc.expect("前置条件：切面中应存在 8 个 L1 子块全部在 desired 的 L2 祖先");
    let refine_children: [LodCoord; 8] = refine_anc.children();
    let refine_children_set: HashSet<LodCoord> = refine_children.into_iter().collect();

    let extra_coarse: Vec<LodCoord> = streamer
        .lod_tree
        .desired()
        .iter()
        .copied()
        .filter(|n| n.level > 0 && !refine_children_set.contains(n))
        .collect();
    assert!(
        extra_coarse.len() >= 2,
        "前置条件：除 refine_anc 子块外还需至少 2 个独立粗节点"
    );
    let deliver_node = extra_coarse[0];
    let update_node = extra_coarse[1];

    // 将其余全部 desired 节点预标为已交付，保证三处目标动作的邻域依赖图干净独立。
    let all_desired: Vec<LodCoord> = streamer.lod_tree.desired().iter().copied().collect();
    for lod in all_desired {
        if lod == deliver_node || lod == update_node || refine_children_set.contains(&lod) {
            continue;
        }
        let key = streamer.desired_delivery_key(lod);
        streamer.upsert_delivered(lod, DeliveredNode::new(key, lod.level > 0));
    }

    let empty = Arc::clone(&streamer.empty_geometry);
    let mut events = Vec::new();

    // --- 分支 A：TransitionAction::Deliver ---
    let deliver_target = streamer.desired_delivery_key(deliver_node);
    let deliver_wrong =
        deliver_target.with_coarse_field_mode(flip_mode(deliver_target.field_mode()));
    streamer.stage_node(deliver_node, deliver_wrong, Arc::clone(&empty));
    streamer.transitions.clear();
    streamer
        .transitions
        .mark_action_dirty(TransitionAction::Deliver(deliver_node));
    streamer.flush_ready_transitions(&mut events);
    assert!(
        !streamer.is_delivered(deliver_node) && events.is_empty(),
        "Deliver 放行前必须校验粗节点 field_mode，严禁放行异模式暂存网格"
    );

    streamer.stage_node(deliver_node, deliver_target, Arc::clone(&empty));
    streamer.flush_ready_transitions(&mut events);
    assert_eq!(
        streamer.delivered_key(deliver_node),
        Some(deliver_target),
        "场模式匹配后 Deliver 必须立即放行"
    );

    // --- 分支 B：TransitionAction::UpdateSpec ---
    let update_target = streamer.desired_delivery_key(update_node);
    let update_target_spec = update_target.coarse_spec().unwrap();
    let update_old_spec = TransitionSpec::uniform(update_target_spec.faces ^ 1);
    let update_old_key = DeliveryKey::coarse(update_target.field_mode(), update_old_spec, 0);
    streamer.upsert_delivered(update_node, DeliveredNode::new(update_old_key, true));
    streamer.rebuild_pending_spec_updates_full();
    assert!(streamer.pending_spec_updates.contains(&update_node));

    let update_wrong = update_target.with_coarse_field_mode(flip_mode(update_target.field_mode()));
    streamer.stage_node(update_node, update_wrong, Arc::clone(&empty));
    events.clear();
    streamer.transitions.clear();
    streamer
        .transitions
        .mark_action_dirty(TransitionAction::UpdateSpec(update_node));
    streamer.flush_ready_transitions(&mut events);
    assert_eq!(
        streamer.delivered_spec(update_node),
        Some(update_old_spec),
        "UpdateSpec 放行前必须校验粗节点 field_mode，严禁放行异模式暂存网格"
    );
    assert!(events.is_empty());

    streamer.stage_node(update_node, update_target, Arc::clone(&empty));
    streamer.flush_ready_transitions(&mut events);
    assert_eq!(
        streamer.delivered_key(update_node),
        Some(update_target),
        "场模式与 spec 均匹配后 UpdateSpec 必须立即放行"
    );

    // --- 分支 C：TransitionAction::Refine（校验粗后代 first_unready_desired_descendant） ---
    let anc_key = DeliveryKey::coarse(
        streamer.desired_lod_field_mode(refine_anc),
        TransitionSpec::NONE,
        0,
    );
    streamer.upsert_delivered(refine_anc, DeliveredNode::new(anc_key, true));
    streamer.insert_stale_delivered(refine_anc);

    let bad_child = refine_children[0];
    for &ch in &refine_children {
        let ch_target = streamer.desired_delivery_key(ch);
        let key = if ch == bad_child {
            ch_target.with_coarse_field_mode(flip_mode(ch_target.field_mode()))
        } else {
            ch_target
        };
        streamer.stage_node(ch, key, Arc::clone(&empty));
    }
    assert_eq!(
        streamer.first_unready_desired_descendant(refine_anc),
        Some(bad_child),
        "Refine 就绪判定必须拒绝 field_mode 失配的粗后代"
    );

    events.clear();
    streamer.transitions.clear();
    streamer
        .transitions
        .mark_action_dirty(TransitionAction::Refine(refine_anc));
    streamer.flush_ready_transitions(&mut events);
    assert!(
        streamer.is_delivered(refine_anc) && streamer.stale_delivered.contains(&refine_anc),
        "存在 field_mode 失配粗后代时 Refine 严禁放行"
    );
    assert!(events.is_empty());

    let bad_child_target = streamer.desired_delivery_key(bad_child);
    streamer.stage_node(bad_child, bad_child_target, Arc::clone(&empty));
    streamer.flush_ready_transitions(&mut events);
    assert!(
        !streamer.is_delivered(refine_anc) && !streamer.stale_delivered.contains(&refine_anc),
        "全部粗后代满足统一 DeliveryKey 后 Refine 必须原子释放旧祖先"
    );
    for &ch in &refine_children {
        assert_eq!(
            streamer.delivered_key(ch),
            Some(streamer.desired_delivery_key(ch)),
            "Refine 原子放行后粗子块 {ch:?} 必须以精确目标键交付"
        );
    }
    streamer.assert_transition_index_consistent();
}

#[test]
fn staged_cleanup_never_publishes_mismatched_spec_or_mode_on_same_spec_delivered_node() {
    use crate::worldgen::TerrainFieldMode;

    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 42,
        base_height: -4,
        sea_level: -64,
        relief: 0.0,
        caves: true,
    });
    let mut streamer = WorldStreamer::new(generator, lod_config(2, 4, 0));
    let view = view_params_vh(
        [8.0, 8.0, 8.0],
        [1.0, 0.0, 0.0],
        360.0,
        2,
        LodQuality::Medium,
        3,
    );
    let content_bounds = streamer.generator.content_bounds();
    let _ = streamer
        .lod_tree
        .update(view, content_bounds, |_, min_m, max_m| {
            streamer.generator.classify_region(min_m, max_m)
        });
    streamer.view = Some(view);
    streamer.near_field_anchor = Some(view.camera_pos);

    let node = streamer
        .lod_tree
        .desired()
        .iter()
        .copied()
        .find(|n| n.level > 0)
        .expect("前置条件：切面中应存在粗节点");
    let target = streamer.desired_delivery_key(node);
    let target_spec = target.coarse_spec().unwrap();
    let target_mode = target.field_mode();
    let wrong_mode = if target_mode == TerrainFieldMode::Full {
        TerrainFieldMode::default_macro_shell()
    } else {
        TerrainFieldMode::Full
    };

    // 子用例 1：在屏节点已匹配目标键，暂存中残留旧 spec 网格 -> staged_cleanup 必须丢弃而非误发布。
    streamer.upsert_delivered(node, DeliveredNode::new(target, false));
    streamer.rebuild_pending_spec_updates_full();
    let stale_spec_key = DeliveryKey::coarse(
        target_mode,
        TransitionSpec::uniform(target_spec.faces ^ 1),
        0,
    );
    streamer.staged_meshes.insert(
        node,
        StagedNode {
            geometry: Arc::clone(&streamer.empty_geometry),
            key: stale_spec_key,
        },
    );
    streamer.transitions.clear();
    streamer.transitions.mark_staged_cleanup_dirty(node);
    let mut events = Vec::new();
    streamer.flush_ready_transitions(&mut events);
    assert!(
        events.is_empty(),
        "pop_staged_cleanup 严禁将在屏同 spec 节点的过期 spec 暂存网格误发为 MeshReady"
    );
    assert!(!streamer.staged_meshes.contains_key(&node));
    assert_eq!(streamer.delivered_key(node), Some(target));

    // 子用例 2：在屏节点 spec 相同但 field_mode 过时，暂存中残留同样过时的 wrong_mode 网格 ->
    // staged_cleanup 必须丢弃过期暂存、绝不误发布，并把节点重排回 pending_lod 补算正确模式。
    streamer.mesh_cache.clear();
    let stale_mode_key = DeliveryKey::coarse(wrong_mode, target_spec, 0);
    streamer.upsert_delivered(node, DeliveredNode::new(stale_mode_key, true));
    streamer.staged_meshes.insert(
        node,
        StagedNode {
            geometry: Arc::clone(&streamer.empty_geometry),
            key: stale_mode_key,
        },
    );
    streamer.transitions.clear();
    streamer.transitions.mark_staged_cleanup_dirty(node);
    events.clear();
    streamer.flush_ready_transitions(&mut events);
    assert!(
        events.is_empty(),
        "pop_staged_cleanup 严禁把异 field_mode 的过期暂存网格误发给渲染层"
    );
    assert!(!streamer.staged_meshes.contains_key(&node));
    assert_eq!(streamer.delivered_key(node), Some(stale_mode_key));
    assert!(
        streamer.pending_lod.contains(node),
        "丢弃异模式过期暂存且在屏键不满足当前目标时，必须重排 pending_lod 补算"
    );
}

#[test]
fn walk_prefetch_mesh_swap_binds_rollback_snapshot_and_restores_non_empty_parent_and_update_spec() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };
    let generator = TerrainGenerator::new(TerrainConfig {
        caves: false,
        ..TerrainConfig::default()
    });
    let make_view = |cam_x: f32| {
        view_params_vh(
            [cam_x, 8.0, 8.0],
            [1.0, 0.0, 0.0],
            180.0,
            2,
            LodQuality::Medium,
            2,
        )
    };

    // 1. 探测 L1->L0 细化且邻接 L1 粗块 nb 发生 TransitionSpec 切换的场景，确保 anc 非空且含非空冷子块。
    let mut probe =
        WorldStreamer::new(generator, StreamerConfig::default()).with_content(Arc::clone(&content));
    probe.update_view(make_view(8.0));
    let mut ev = wait_idle(&mut probe);

    let mut scenario = None;
    let mut prev_pos = 8.0_f32;
    for next_pos in [24.0_f32, 40.0, 56.0, 72.0] {
        let prev_cut = probe.lod_tree.desired().clone();
        let prev_specs = probe.delivered_coarse_specs();
        let prev_non_empty: HashSet<LodCoord> = prev_cut
            .iter()
            .copied()
            .filter(|&n| probe.delivered_non_empty(n))
            .collect();
        probe.update_view(make_view(next_pos));
        ev.clear();
        probe.wait_until_idle(&mut ev);
        'find_pair: for &anc in &prev_cut {
            if anc.level != 1 || probe.is_desired(anc) || !prev_non_empty.contains(&anc) {
                continue;
            }
            for (face, dir) in TRANSITION_FACE_DIRS {
                let Some(nb_c) = anc.coord.offset(dir[0], dir[1], dir[2]) else {
                    continue;
                };
                let nb = LodCoord::new(1, nb_c);
                let opp = opposite_face(face);
                let non_empty_children: Vec<LodCoord> = anc
                    .children()
                    .into_iter()
                    .filter(|&c| {
                        probe.is_desired(c)
                            && probe
                                .shared_l0_geometry(c.coord)
                                .is_some_and(|g| !g.is_empty())
                    })
                    .collect();
                if prev_cut.contains(&nb)
                    && probe.is_desired(nb)
                    && let Some(&old_s) = prev_specs.get(&nb)
                    && let Some(new_s) = probe.delivered_spec(nb)
                    && (old_s.faces & opp.bit()) == 0
                    && (new_s.faces & opp.bit()) != 0
                    && anc.children().into_iter().all(|c| probe.is_desired(c))
                    && non_empty_children.len() >= 2
                {
                    scenario = Some((
                        prev_pos,
                        next_pos,
                        anc,
                        nb,
                        old_s,
                        new_s,
                        non_empty_children[0],
                        non_empty_children[1],
                    ));
                    break 'find_pair;
                }
            }
        }
        if scenario.is_some() {
            break;
        }
        prev_pos = next_pos;
    }
    let (pose_coarse, pose_fine, anc, nb, old_nb_spec, new_nb_spec, walk_child, cold_child) =
        scenario.expect("必须能找到非空 L1->L0 细化且含 UpdateSpec 邻块的场景");
    assert_ne!(old_nb_spec, new_nb_spec);
    assert_ne!(walk_child, cold_child);

    let desired_l0s: Vec<LodCoord> = probe
        .lod_tree
        .desired()
        .iter()
        .copied()
        .filter(|lod| lod.level == 0)
        .collect();
    let fine_l0_geoms: HashMap<LodCoord, Arc<SurfaceGeometry>> = desired_l0s
        .into_iter()
        .filter_map(|c| {
            probe
                .shared_l0_geometry(c.coord)
                .map(|g| (c, Arc::clone(g)))
        })
        .collect();
    let fine_lod_geoms: Vec<(LodCoord, TransitionSpec, Arc<SurfaceGeometry>)> = probe
        .delivered_coarse_specs()
        .into_iter()
        .map(|(lod, spec)| {
            let mode = probe.desired_lod_field_mode(lod);
            let geom = probe
                .mesh_cache
                .get_in_mode(lod, spec, mode)
                .or_else(|| probe.mesh_cache.get(lod, spec))
                .unwrap_or_else(|| Arc::clone(&probe.empty_geometry));
            (lod, spec, geom)
        })
        .collect();

    // 2. 新流式器收敛至 pose_coarse，记录换挡前 anc 与 nb 的完整 DeliveredNode，并给 anc 附带原始待刷新状态。
    let mut streamer =
        WorldStreamer::new(generator, StreamerConfig::default()).with_content(Arc::clone(&content));
    streamer.update_view(make_view(pose_coarse));
    ev.clear();
    streamer.wait_until_idle(&mut ev);

    assert!(
        streamer.delivered_non_empty(anc),
        "前置条件：anc 在换挡前必须为非空在屏父块"
    );
    let anc_before_node = streamer.delivered_node(anc).unwrap();
    let nb_before_node = streamer.delivered_node(nb).unwrap();
    assert_eq!(nb_before_node.key.coarse_spec(), Some(old_nb_spec));
    let _ = streamer.lod_overlay.mark_refresh(anc, 0b0001, 0b0010);
    let anc_before_refresh = streamer.lod_overlay.refresh_state(anc).unwrap();

    // 3. 仅预热除 walk_child 外的全部子块与粗邻块缓存，冻结构网切至 pose_fine：
    //    此时 Refine(anc)+UpdateSpec(nb) 因缺 walk_child 而卡在栅栏，pending_events 中尚无卸载 anc 的 MeshSwap。
    streamer.mesh_cache.clear();
    for (&c, g) in &fine_l0_geoms {
        if c == walk_child || streamer.is_delivered(c) {
            continue;
        }
        let stamp = streamer.authoritative_complete_stamp(c.coord).unwrap();
        streamer.mesh_cache.insert_l0(c.coord, stamp, Arc::clone(g));
    }
    for (lod, spec, geom) in fine_lod_geoms {
        if !streamer.is_delivered(lod) || streamer.delivered_spec(lod) != Some(spec) {
            streamer.mesh_cache.insert(lod, spec, geom);
        }
    }

    streamer.set_in_flight_limits(1, 0);
    streamer.update_view(make_view(pose_fine));
    assert!(
        streamer.is_delivered(anc) && streamer.stale_delivered.contains(&anc),
        "前置条件：walk_child 未就绪前 anc 必须保持在屏等待栅栏"
    );
    assert!(
        !streamer
            .pending_events
            .iter()
            .any(|e| e.as_mesh_swap().is_some_and(|b| b.unload.contains(&anc))),
        "前置条件：调用步行预取前 pending_events 中尚不得产生卸载 anc 的 MeshSwap"
    );

    // 4. 将 walk_child 放入 LRU 缓存并打开 1 个构网槽，经真实步行预取入口 prepare_walk_collision_aabb
    //    触发 dispatch_pending_into -> flush_ready_transitions_into 产出包含 anc 与 UpdateSpec(nb) 的待发 MeshSwap。
    let walk_stamp = streamer
        .authoritative_complete_stamp(walk_child.coord)
        .unwrap();
    streamer.mesh_cache.insert_l0(
        walk_child.coord,
        walk_stamp,
        Arc::clone(&fine_l0_geoms[&walk_child]),
    );
    streamer.ready_mesh.insert(walk_child.coord);
    streamer.set_in_flight_limits(1, 1);

    // 找一块需要按需加载的步行扫掠包围盒（落在地表邻块上，使 retain_l0_collision_deferred 置 need_dispatch=true）。
    let trigger_coord = ChunkCoord::new(walk_child.coord.x + 8, 0, walk_child.coord.z);
    let trig_origin = trigger_coord.origin_voxel().unwrap();
    let min_m = [
        trig_origin[0] as f32 * 0.5 + 4.0,
        trig_origin[1] as f32 * 0.5 + 4.0,
        trig_origin[2] as f32 * 0.5 + 4.0,
    ];
    let max_m = [min_m[0] + 1.0, min_m[1] + 2.0, min_m[2] + 1.0];
    let _ = streamer.prepare_walk_collision_aabb(min_m, max_m);

    assert!(
        !streamer.is_delivered(anc),
        "步行预取入口命中缓存释放栅栏后 anc 应进入待发 MeshSwap 卸载态"
    );
    assert!(
        streamer.pending_events.iter().any(|e| {
            e.as_mesh_swap().is_some_and(|b| {
                b.unload.contains(&anc)
                    && b.install.iter().any(|(c, _)| *c == cold_child)
                    && b.install.iter().any(|(c, _)| *c == nb)
            })
        }),
        "步行预取入口必须在 pending_events 中产出包含 anc 卸载、cold_child 安装与 nb UpdateSpec 的 MeshSwap"
    );
    assert_eq!(streamer.delivered_spec(nb), Some(new_nb_spec));

    // 5. 首次 poll 前冻结构网并冷编辑 cold_child 邻界使其失效，触发待发 MeshSwap 完整回滚。
    streamer.set_in_flight_limits(1, 0);
    let cold_orig = cold_child.coord.origin_voxel().unwrap();
    let border_voxel = WorldVoxel::new(cold_orig[0] + 32, cold_orig[1] + 28, cold_orig[2] + 16);
    assert_ne!(
        ChunkCoord::from_world_voxel(border_voxel.x, border_voxel.y, border_voxel.z),
        cold_child.coord
    );
    let _ = streamer
        .commit_vdb_edits(&[(border_voxel, brick_sample)])
        .unwrap();

    // 验证步行预取产出的 MeshSwap 绑定了真实回滚快照，绝不走猜键 + non_empty=false 兜底：
    assert_eq!(
        streamer.delivered_node(anc),
        Some(anc_before_node),
        "回滚后原非空父块 anc 必须精确无损恢复原 DeliveredNode（含 non_empty=true 与原 DeliveryKey）"
    );
    assert!(streamer.delivered_non_empty(anc));
    assert!(streamer.stale_delivered.contains(&anc));
    let restored_anc_refresh = streamer
        .lod_overlay
        .refresh_state(anc)
        .expect("回滚后原父块 anc 必须保留其换挡前刷新义务");
    assert!(
        restored_anc_refresh.rev >= anc_before_refresh.rev
            && (restored_anc_refresh.dirty_face_mask & anc_before_refresh.dirty_face_mask)
                == anc_before_refresh.dirty_face_mask
            && (restored_anc_refresh.dirty_edge_mask & anc_before_refresh.dirty_edge_mask)
                == anc_before_refresh.dirty_edge_mask,
        "回滚后原父块 anc 必须无损恢复换挡前的刷新状态与脏掩码"
    );
    assert_eq!(
        streamer.delivered_node(nb),
        Some(nb_before_node),
        "回滚后 UpdateSpec 邻块 nb 必须精确无损恢复换挡前完整 DeliveredNode"
    );
    assert!(streamer.pending_spec_updates.contains(&nb));
    streamer.assert_transition_index_consistent();

    // 恢复构网并确认正常收敛。
    streamer.set_in_flight_limits(16, 16);
    let _ = wait_idle(&mut streamer);
    assert!(streamer.is_idle());
    streamer.assert_transition_index_consistent();
}

#[test]
fn pending_refine_swap_rollback_preserves_new_edit_refresh_on_parent_across_foldback() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };
    // 关闭洞穴以保证折返前后 anc 具有完全相同的场求值域（Full）与相同 TransitionSpec。
    let generator = TerrainGenerator::new(TerrainConfig {
        caves: false,
        ..TerrainConfig::default()
    });
    let make_view = |cam_x: f32| {
        view_params_vh(
            [cam_x, 8.0, 8.0],
            [1.0, 0.0, 0.0],
            180.0,
            2,
            LodQuality::Medium,
            2,
        )
    };

    // 1. 探测 L1->L0 细化场景，找到非空父块 anc 及其内部沿 X 轴相邻的一对 L0 子块 (edit_child, cold_child)。
    let mut probe =
        WorldStreamer::new(generator, StreamerConfig::default()).with_content(Arc::clone(&content));
    probe.update_view(make_view(8.0));
    let mut ev = wait_idle(&mut probe);

    let mut scenario = None;
    let mut prev_pos = 8.0_f32;
    for next_pos in [24.0_f32, 40.0, 56.0, 72.0] {
        let prev_cut = probe.lod_tree.desired().clone();
        let prev_non_empty: HashSet<LodCoord> = prev_cut
            .iter()
            .copied()
            .filter(|&n| probe.delivered_non_empty(n))
            .collect();
        probe.update_view(make_view(next_pos));
        ev.clear();
        probe.wait_until_idle(&mut ev);
        'find_anc: for &anc in &prev_cut {
            if anc.level != 1 || probe.is_desired(anc) || !prev_non_empty.contains(&anc) {
                continue;
            }
            let children = anc.children();
            if !children.iter().all(|&c| probe.is_desired(c)) {
                continue;
            }
            for &cold_child in &children {
                if !probe
                    .shared_l0_geometry(cold_child.coord)
                    .is_some_and(|g| !g.is_empty())
                {
                    continue;
                }
                // 选择位于同一 anc 内部、与 cold_child 沿 X 轴共享内部面的兄弟 L0 子块。
                let sibling_x = if (cold_child.coord.x & 1) == 0 {
                    cold_child.coord.x + 1
                } else {
                    cold_child.coord.x - 1
                };
                let edit_child = LodCoord::l0(ChunkCoord::new(
                    sibling_x,
                    cold_child.coord.y,
                    cold_child.coord.z,
                ));
                if edit_child.parent() == anc && children.contains(&edit_child) {
                    scenario = Some((prev_pos, next_pos, anc, edit_child, cold_child));
                    break 'find_anc;
                }
            }
        }
        if scenario.is_some() {
            break;
        }
        prev_pos = next_pos;
    }
    let (pose_coarse, pose_fine, anc, edit_child, cold_child) =
        scenario.expect("必须能找到含非空 L0 兄弟子块对的 L1->L0 细化场景");

    let fine_l0_geoms: Vec<(LodCoord, Arc<SurfaceGeometry>)> = probe
        .lod_tree
        .desired()
        .iter()
        .copied()
        .filter(|lod| lod.level == 0)
        .filter_map(|c| {
            probe
                .shared_l0_geometry(c.coord)
                .map(|g| (c, Arc::clone(g)))
        })
        .collect();
    let fine_lod_geoms: Vec<(LodCoord, TransitionSpec, Arc<SurfaceGeometry>)> = probe
        .delivered_coarse_specs()
        .into_iter()
        .map(|(lod, spec)| {
            let mode = probe.desired_lod_field_mode(lod);
            let geom = probe
                .mesh_cache
                .get_in_mode(lod, spec, mode)
                .or_else(|| probe.mesh_cache.get(lod, spec))
                .unwrap_or_else(|| Arc::clone(&probe.empty_geometry));
            (lod, spec, geom)
        })
        .collect();

    // 2. 新流式器收敛至 pose_coarse，记录旧 anc 的 spec、场模式与编辑前几何基线。
    let mut streamer =
        WorldStreamer::new(generator, StreamerConfig::default()).with_content(Arc::clone(&content));
    streamer.update_view(make_view(pose_coarse));
    ev.clear();
    streamer.wait_until_idle(&mut ev);

    let anc_coarse_spec = streamer.delivered_spec(anc).unwrap();
    let anc_coarse_mode = streamer.delivered_field_mode(anc).unwrap();
    let mut old_anc_geom = SurfaceGeometry::default();
    {
        let mut gs = WorldgenScratch::default();
        let mut ms = SurfaceScratch::default();
        let faulted = LodOverlayJob::run_or_procedural(
            None,
            &generator,
            anc,
            &mut gs,
            &mut ms,
            anc_coarse_spec,
            &mut old_anc_geom,
        );
        assert!(faulted.is_empty());
    }

    // 3. 预热 pose_fine 缓存、冻结构网并切至 pose_fine，产生卸载父块 anc 的待发细化 MeshSwap。
    streamer.mesh_cache.clear();
    for (c, g) in &fine_l0_geoms {
        if !streamer.is_delivered(*c) {
            let stamp = streamer.authoritative_complete_stamp(c.coord).unwrap();
            streamer.mesh_cache.insert_l0(c.coord, stamp, Arc::clone(g));
        }
    }
    for (lod, spec, geom) in fine_lod_geoms {
        if !streamer.is_delivered(lod) || streamer.delivered_spec(lod) != Some(spec) {
            streamer.mesh_cache.insert(lod, spec, geom);
        }
    }
    streamer.set_in_flight_limits(1, 0);
    streamer.update_view(make_view(pose_fine));

    assert!(
        !streamer.is_delivered(anc),
        "前置条件：待发细化 MeshSwap 已将父块 anc 移出 delivered"
    );
    assert!(
        streamer.is_in_pending_swap_rollback(anc),
        "前置条件：待发细化 MeshSwap 回滚快照必须持有 anc"
    );
    assert!(
        streamer.pending_events.iter().any(|e| {
            e.as_mesh_swap().is_some_and(|b| {
                b.unload.contains(&anc) && b.install.iter().any(|(c, _)| *c == cold_child)
            })
        }),
        "前置条件：pending_events 中必须存在卸载 anc 并安装冷子块 cold_child 的待发 MeshSwap"
    );
    assert!(!streamer.chunks.contains_key(&cold_child.coord));

    // 4. 首次 poll 前在 anc 内 edit_child 紧贴 cold_child 共享边界处放置砖块簇（跨 L0 边界使 cold_child 失效触发回滚）。
    let edit_orig = edit_child.coord.origin_voxel().unwrap();
    let border_local_x = if edit_child.coord.x < cold_child.coord.x {
        31_i64
    } else {
        0_i64
    };
    let mut edits = Vec::new();
    for dy in 24..30_i64 {
        for dz in 10..22_i64 {
            for dx in 0..4_i64 {
                let lx = if border_local_x == 31 { 31 - dx } else { dx };
                edits.push((
                    WorldVoxel::new(edit_orig[0] + lx, edit_orig[1] + dy, edit_orig[2] + dz),
                    brick_sample,
                ));
            }
        }
    }
    let (out, _) = streamer.commit_vdb_edits(&edits).unwrap();
    assert_eq!(out.modified_voxels, edits.len());

    // 回滚恢复 anc 后，本次新编辑登记的刷新义务必须完整保留，绝不得在回滚前被 clear_refresh 误清！
    assert!(
        streamer.is_delivered(anc) && streamer.stale_delivered.contains(&anc),
        "冷子块失效后待发细化 MeshSwap 必须回滚恢复父块 anc"
    );
    assert!(
        streamer.lod_overlay.has_refresh(anc),
        "待发 MeshSwap 卸载父块在回滚前不得被 clear_refresh 清掉新编辑刷新义务"
    );

    // 5. 立即折返回 pose_coarse（完全相同的场模式与 TransitionSpec）：
    //    anc 必须因新编辑刷新失配而被重新排入 pending_lod，绝不得误判旧网格仍满足。
    streamer.update_view(make_view(pose_coarse));
    assert!(streamer.is_desired(anc));
    assert_eq!(
        streamer.lod_tree.transition_spec(anc),
        anc_coarse_spec,
        "前置条件：折返后 anc 的 TransitionSpec 必须与编辑前一致"
    );
    assert_eq!(
        streamer.desired_lod_field_mode(anc),
        anc_coarse_mode,
        "前置条件：折返后 anc 的场求值域必须与编辑前一致"
    );
    assert!(
        !streamer.is_delivered_key_current(anc),
        "折返后 anc 已有新编辑内容代次，旧在屏网格绝不得被误判为已满足"
    );
    assert!(
        streamer.pending_lod.contains(anc),
        "折返后 anc 必须被重新排入 pending_lod 刷新几何"
    );

    // 6. 解除构网冻结并收敛：校验最终交付给渲染层的 anc 几何与按最新编辑输入的参考构网逐顶点、逐索引一致。
    streamer.set_in_flight_limits(16, 16);
    let final_events = wait_idle(&mut streamer);
    assert!(streamer.is_idle());
    assert!(!streamer.lod_overlay.has_refresh(anc));
    assert!(streamer.is_delivered_key_current(anc));
    streamer.assert_transition_index_consistent();

    let mut delivered_anc_geom: Option<Arc<SurfaceGeometry>> = None;
    for event in &final_events {
        match event {
            WorldEvent::MeshReady { coord, geometry } if *coord == anc => {
                delivered_anc_geom = Some(Arc::clone(geometry));
            }
            WorldEvent::MeshSwap(batch) => {
                for (coord, geometry) in &batch.install {
                    if *coord == anc {
                        delivered_anc_geom = Some(Arc::clone(geometry));
                    }
                }
            }
            _ => {}
        }
    }
    let delivered_anc =
        delivered_anc_geom.expect("折返收敛事件流中必须包含父块 anc 刷新后的最新几何");

    let overlay_job = streamer
        .lod_overlay
        .prepare_lod_job(anc, streamer.storage.as_ref());
    assert!(
        overlay_job.is_some(),
        "anc 内存在新编辑脏块，必须命中 LodOverlayJob"
    );
    let mut gs = WorldgenScratch::default();
    let mut ms = SurfaceScratch::default();
    let mut expected_anc = SurfaceGeometry::default();
    let faulted = LodOverlayJob::run_or_procedural(
        overlay_job,
        &generator,
        anc,
        &mut gs,
        &mut ms,
        anc_coarse_spec,
        &mut expected_anc,
    );
    assert!(faulted.is_empty());
    assert!(
        expected_anc.vertices != old_anc_geom.vertices
            || expected_anc.indices != old_anc_geom.indices,
        "测试前置校验：本批跨界编辑必须确实改变父块 anc 的表面几何"
    );
    assert_eq!(
        delivered_anc.vertices, expected_anc.vertices,
        "折返收敛后交付的父块 anc 顶点数据必须精确反映新编辑几何"
    );
    assert_eq!(
        delivered_anc.indices, expected_anc.indices,
        "折返收敛后交付的父块 anc 索引数据必须精确反映新编辑几何"
    );
}

#[test]
fn rollback_never_re_stages_older_content_rev_over_newer_delivered_coarse_node() {
    use crate::streamer::delivery_key::{
        PendingSwapRollback, SwapInstallRollback, SwapUnloadRollback,
    };

    let generator = TerrainGenerator::new(TerrainConfig {
        caves: false,
        ..TerrainConfig::default()
    });
    let mut streamer = WorldStreamer::new(generator, lod_config(2, 4, 0));
    let view = view_params_vh(
        [8.0, 8.0, 8.0],
        [1.0, 0.0, 0.0],
        360.0,
        2,
        LodQuality::Medium,
        3,
    );
    let content_bounds = streamer.generator.content_bounds();
    let _ = streamer
        .lod_tree
        .update(view, content_bounds, |_, min_m, max_m| {
            streamer.generator.classify_region(min_m, max_m)
        });
    streamer.view = Some(view);
    streamer.near_field_anchor = Some(view.camera_pos);

    let coarse_nodes: Vec<LodCoord> = streamer
        .lod_tree
        .desired()
        .iter()
        .copied()
        .filter(|n| n.level == 1)
        .collect();
    assert!(
        coarse_nodes.len() >= 2,
        "前置条件：切面应包含至少两个 L1 粗节点"
    );
    let nb_inplace = coarse_nodes[0];
    let nb_fresh_install = coarse_nodes[1];
    let invalid_l0 = streamer
        .lod_tree
        .desired_l0()
        .iter()
        .copied()
        .next()
        .expect("前置条件：切面应包含 L0 节点");
    let invalid_l0_lod = LodCoord::l0(invalid_l0);
    let anc = invalid_l0_lod.parent();
    assert!(!streamer.is_desired(anc));

    // 1. 构造旧代次（content_rev = 0）时生成的待发 MeshSwap（包含 UpdateSpec(nb_inplace) 与新安装 nb_fresh_install）。
    let nb_mode = streamer.desired_lod_field_mode(nb_inplace);
    let nb_spec = streamer.lod_tree.transition_spec(nb_inplace);
    let nb_old_spec = TransitionSpec::uniform(nb_spec.faces ^ 1);
    let nb_old_prev_key = DeliveryKey::coarse(nb_mode, nb_old_spec, 0);
    let nb_swap_old_key = DeliveryKey::coarse(nb_mode, nb_spec, 0);

    let fresh_mode = streamer.desired_lod_field_mode(nb_fresh_install);
    let fresh_spec = streamer.lod_tree.transition_spec(nb_fresh_install);
    let fresh_swap_old_key = DeliveryKey::coarse(fresh_mode, fresh_spec, 0);

    let anc_old_key = DeliveryKey::coarse(
        streamer.desired_lod_field_mode(anc),
        TransitionSpec::NONE,
        0,
    );
    let l0_key = streamer.desired_delivery_key(invalid_l0_lod);

    // 2. 模拟后继编辑推进两个粗节点的内容代次，且后继更新已完成交付并消费掉 refresh_pending（此时无待刷义务）。
    let newer_nb_rev = streamer.lod_overlay.mark_refresh(nb_inplace, 0, 0);
    let newer_nb_key = DeliveryKey::coarse(nb_mode, nb_spec, newer_nb_rev);
    streamer.upsert_delivered(nb_inplace, DeliveredNode::new(newer_nb_key, true));
    streamer
        .lod_overlay
        .complete_refresh_if_matches(nb_inplace, newer_nb_rev);
    assert!(
        !streamer.lod_overlay.has_refresh(nb_inplace),
        "前置条件：后继更新已消费 refresh_pending，当前无待刷义务"
    );

    let newer_fresh_rev = streamer.lod_overlay.mark_refresh(nb_fresh_install, 0, 0);
    let newer_fresh_key = DeliveryKey::coarse(fresh_mode, fresh_spec, newer_fresh_rev);
    streamer.upsert_delivered(nb_fresh_install, DeliveredNode::new(newer_fresh_key, true));
    streamer
        .lod_overlay
        .complete_refresh_if_matches(nb_fresh_install, newer_fresh_rev);
    assert!(!streamer.lod_overlay.has_refresh(nb_fresh_install));

    // 核心契约校验：即便当前无待刷义务，历史旧代次键也绝不得 satisfies 更新内容代次目标键。
    assert!(
        !nb_swap_old_key.satisfies(streamer.desired_delivery_key(nb_inplace)),
        "历史旧 content_rev=0 绝不得满足已消费至 content_rev={newer_nb_rev} 的当前目标键"
    );
    assert!(newer_nb_key.satisfies(streamer.desired_delivery_key(nb_inplace)));
    assert!(
        !fresh_swap_old_key.satisfies(streamer.desired_delivery_key(nb_fresh_install)),
        "历史旧 content_rev=0 绝不得满足已消费至 content_rev={newer_fresh_rev} 的当前目标键"
    );

    streamer.upsert_delivered(invalid_l0_lod, DeliveredNode::new(l0_key, false));
    streamer.rebuild_pending_spec_updates_full();

    let empty = Arc::clone(&streamer.empty_geometry);
    let batch = MeshSwapBatch {
        unload: vec![anc],
        install: vec![
            (invalid_l0_lod, Arc::clone(&empty)),
            (nb_inplace, Arc::clone(&empty)),
            (nb_fresh_install, Arc::clone(&empty)),
        ],
    };
    let rollback = PendingSwapRollback {
        unload: vec![(
            anc,
            SwapUnloadRollback {
                delivered: DeliveredNode::new(anc_old_key, true),
                refresh: None,
            },
        )],
        install: vec![
            (
                invalid_l0_lod,
                SwapInstallRollback {
                    key: l0_key,
                    prev_delivered: None,
                },
            ),
            (
                nb_inplace,
                SwapInstallRollback {
                    key: nb_swap_old_key,
                    prev_delivered: Some(SwapUnloadRollback {
                        delivered: DeliveredNode::new(nb_old_prev_key, true),
                        refresh: None,
                    }),
                },
            ),
            (
                nb_fresh_install,
                SwapInstallRollback {
                    key: fresh_swap_old_key,
                    prev_delivered: None,
                },
            ),
        ],
    };
    streamer
        .pending_events
        .push(PendingEvent::MeshSwap { batch, rollback });

    // 3. 令同批冷 L0 失效触发旧待发 MeshSwap 回滚：
    //    绝不得把旧 content_rev=0 载荷重新暂存进 staged_meshes，也不得将 delivered 倒退覆盖为旧代次。
    let mut invalidated_l0 = HashSet::new();
    invalidated_l0.insert(invalid_l0);
    let fresh_visuals = HashMap::new();
    streamer.reconcile_pending_mesh_swaps(&invalidated_l0, &fresh_visuals, None);

    assert!(streamer.pending_events.is_empty());
    assert!(
        !streamer.staged_meshes.contains_key(&nb_inplace),
        "回滚严禁将历史旧代次载荷重新暂存进 staged_meshes 覆盖已消费至新代次的 nb_inplace"
    );
    assert_eq!(
        streamer.delivered_key(nb_inplace),
        Some(newer_nb_key),
        "回滚严禁将已前进至更新内容代次的 nb_inplace 倒退覆写为旧代次"
    );
    assert!(
        !streamer.staged_meshes.contains_key(&nb_fresh_install),
        "回滚严禁将历史旧代次新安装载荷重新暂存进 staged_meshes 覆盖已消费至新代次的 nb_fresh_install"
    );
    assert_eq!(
        streamer.delivered_key(nb_fresh_install),
        Some(newer_fresh_key),
        "回滚严禁移除或倒退已前进至更新内容代次的 nb_fresh_install"
    );
    assert!(streamer.is_delivered(anc) && streamer.stale_delivered.contains(&anc));
    streamer.assert_transition_index_consistent();
}

#[test]
fn storage_fault_sync_rolls_back_pending_mesh_swap_and_preserves_nested_light_unloaded() {
    let content = ContentRegistry::builtin_core_arc();
    let generator = TerrainGenerator::new(TerrainConfig {
        caves: false,
        ..TerrainConfig::default()
    });
    let make_view = |cam_x: f32| {
        view_params_vh(
            [cam_x, 8.0, 8.0],
            [1.0, 0.0, 0.0],
            180.0,
            2,
            LodQuality::Medium,
            2,
        )
    };

    // 1. 探测 L1->L0 细化场景：找到非空父块 anc、其非空 L0 子块 cold_child，以及与之相邻但在 pose_coarse
    //    下未加载（远离 pose_coarse 的 L0 及其 26 邻域）的 L0 子块 fault_nb。
    let mut probe =
        WorldStreamer::new(generator, StreamerConfig::default()).with_content(Arc::clone(&content));
    probe.update_view(make_view(8.0));
    let mut ev = wait_idle(&mut probe);

    let mut scenario = None;
    let mut prev_pos = 8.0_f32;
    for next_pos in [24.0_f32, 40.0, 56.0, 72.0] {
        let prev_cut = probe.lod_tree.desired().clone();
        let prev_chunks: HashSet<ChunkCoord> = probe.chunks.keys().copied().collect();
        let prev_non_empty: HashSet<LodCoord> = prev_cut
            .iter()
            .copied()
            .filter(|&n| probe.delivered_non_empty(n))
            .collect();
        probe.update_view(make_view(next_pos));
        ev.clear();
        probe.wait_until_idle(&mut ev);
        'find_fault_pair: for &anc in &prev_cut {
            if anc.level != 1 || probe.is_desired(anc) || !prev_non_empty.contains(&anc) {
                continue;
            }
            let children = anc.children();
            if !children.iter().all(|&c| probe.is_desired(c)) {
                continue;
            }
            for &cold_child in &children {
                if !probe
                    .shared_l0_geometry(cold_child.coord)
                    .is_some_and(|g| !g.is_empty())
                {
                    continue;
                }
                for &cand in &children {
                    if cand == cold_child {
                        continue;
                    }
                    // 确保 fault_nb 在 pose_coarse 期间未被读盘加载，但在 pose_fine 期间驻留于 chunks 且与 cold_child 相邻。
                    let adjacent = (cand.coord.x - cold_child.coord.x).abs() <= 1
                        && (cand.coord.y - cold_child.coord.y).abs() <= 1
                        && (cand.coord.z - cold_child.coord.z).abs() <= 1;
                    let untouched_in_coarse = !prev_chunks.contains(&cand.coord)
                        && !prev_chunks.iter().any(|&c| {
                            (c.x - cand.coord.x).abs() <= 1
                                && (c.y - cand.coord.y).abs() <= 1
                                && (c.z - cand.coord.z).abs() <= 1
                        });
                    if adjacent && untouched_in_coarse && probe.chunks.contains_key(&cand.coord) {
                        scenario = Some((prev_pos, next_pos, anc, cold_child, cand.coord));
                        break 'find_fault_pair;
                    }
                }
            }
        }
        if scenario.is_some() {
            break;
        }
        prev_pos = next_pos;
    }
    let (pose_coarse, pose_fine, anc, cold_child, fault_nb) =
        scenario.expect("必须能找到带相邻未读子块 fault_nb 的 L1->L0 细化场景");

    let fine_l0_geoms: HashMap<LodCoord, Arc<SurfaceGeometry>> = probe
        .lod_tree
        .desired()
        .iter()
        .copied()
        .filter(|lod| lod.level == 0)
        .filter_map(|c| {
            probe
                .shared_l0_geometry(c.coord)
                .map(|g| (c, Arc::clone(g)))
        })
        .collect();
    let fine_lod_geoms: Vec<(LodCoord, TransitionSpec, Arc<SurfaceGeometry>)> = probe
        .delivered_coarse_specs()
        .into_iter()
        .map(|(lod, spec)| {
            let mode = probe.desired_lod_field_mode(lod);
            let geom = probe
                .mesh_cache
                .get_in_mode(lod, spec, mode)
                .or_else(|| probe.mesh_cache.get(lod, spec))
                .unwrap_or_else(|| Arc::clone(&probe.empty_geometry));
            (lod, spec, geom)
        })
        .collect();
    let fault_nb_chunk = Arc::clone(probe.chunks.get(&fault_nb).unwrap());

    let mut coarse_probe =
        WorldStreamer::new(generator, StreamerConfig::default()).with_content(Arc::clone(&content));
    coarse_probe.update_view(make_view(pose_coarse));
    ev.clear();
    coarse_probe.wait_until_idle(&mut ev);
    let coarse_lod_geoms: Vec<(LodCoord, TransitionSpec, Arc<SurfaceGeometry>)> = coarse_probe
        .delivered_coarse_specs()
        .into_iter()
        .map(|(lod, spec)| {
            let mode = coarse_probe.desired_lod_field_mode(lod);
            let geom = coarse_probe
                .mesh_cache
                .get_in_mode(lod, spec, mode)
                .or_else(|| coarse_probe.mesh_cache.get(lod, spec))
                .unwrap_or_else(|| Arc::clone(&coarse_probe.empty_geometry));
            (lod, spec, geom)
        })
        .collect();

    // 2. 用带损坏 fault_nb 记录的持久化 WorldStorage 启动新流式器并收敛至 pose_coarse
    //    （预热 pose_coarse 粗网格缓存使 pose_coarse 阶段尚未冷读盘访问 fault_nb）。
    let dir = TempWorldDir::new("fault_sync_pending_swap");
    let storage = seed_corrupt_chunk_storage(
        dir.path(),
        generator,
        fault_nb,
        b"VDCK_CORRUPT_PENDING_SWAP",
    );
    let mut streamer =
        WorldStreamer::with_storage(generator, StreamerConfig::default(), Arc::clone(&storage))
            .with_content(Arc::clone(&content));
    for (lod, spec, geom) in coarse_lod_geoms {
        streamer.mesh_cache.insert(lod, spec, geom);
    }
    streamer.update_view(make_view(pose_coarse));
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(
        !streamer.is_chunk_faulted(fault_nb),
        "前置条件：pose_coarse 阶段尚未读取 fault_nb，此时不应已触发故障"
    );
    let anc_before_node = streamer.delivered_node(anc).unwrap();

    // 3. 将 fault_nb 装入 chunks 后再预热 pose_fine 缓存，冻结构网切至 pose_fine 产出待发 MeshSwap（不 poll）。
    streamer.insert_chunk(fault_nb, fault_nb_chunk);
    streamer.mesh_cache.clear();
    for (&c, g) in &fine_l0_geoms {
        if streamer.is_delivered(c) {
            continue;
        }
        let stamp = streamer.authoritative_complete_stamp(c.coord).unwrap();
        streamer.mesh_cache.insert_l0(c.coord, stamp, Arc::clone(g));
    }
    for (lod, spec, geom) in fine_lod_geoms {
        if !streamer.is_delivered(lod) || streamer.delivered_spec(lod) != Some(spec) {
            streamer.mesh_cache.insert(lod, spec, geom);
        }
    }

    streamer.set_in_flight_limits(1, 0);
    streamer.update_view(make_view(pose_fine));
    assert!(
        streamer.chunks.contains_key(&fault_nb),
        "前置条件：切至 pose_fine 时应将供给块 fault_nb 装入 chunks，以便后续 remove_chunk 产出嵌套 LightUnloaded"
    );
    assert!(
        streamer.pending_events.iter().any(|e| {
            e.as_mesh_swap().is_some_and(|b| {
                b.unload.contains(&anc) && b.install.iter().any(|(c, _)| *c == cold_child)
            })
        }),
        "前置条件：缓存细化必须在 pending_events 中产出卸载 anc 并安装 cold_child 的待发 MeshSwap"
    );
    assert!(!streamer.is_delivered(anc));

    // 4. 在首次 poll 前经真实只读冷读盘触发 fault_nb 存储损坏报错（推进 storage.faulted_seq()），
    //    随后首次调用 poll（内部第一步执行 sync_storage_faults_into_pending）。
    assert!(
        storage.load_chunk(fault_nb).is_err(),
        "冷读盘读取损坏记录 fault_nb 必须报错并登记故障序列"
    );
    let mut poll_ev = Vec::new();
    streamer.poll(&mut poll_ev);

    // 核心断言 1：待发 MeshSwap 已被故障同步看见并完整回滚，严禁发出卸载 anc 或安装失效子块 cold_child。
    for event in &poll_ev {
        if let WorldEvent::MeshSwap(batch) = event {
            assert!(
                !batch.unload.contains(&anc),
                "故障同步必须回滚待发 MeshSwap，严禁卸载原父块 anc"
            );
            assert!(
                !batch.install.iter().any(|(c, _)| *c == cold_child),
                "故障同步必须回滚待发 MeshSwap，严禁发出受损坏邻块污染的子块 cold_child"
            );
        }
        if let WorldEvent::MeshReady { coord, .. } = event {
            assert_ne!(
                *coord, cold_child,
                "故障同步回滚后严禁经独立 MeshReady 发出失效子块 cold_child"
            );
        }
    }
    assert_eq!(
        streamer.delivered_node(anc),
        Some(anc_before_node),
        "待发 MeshSwap 回滚后旧父块 anc 必须完整保留在 delivered 中"
    );
    assert!(streamer.stale_delivered.contains(&anc));
    assert!(!streamer.is_delivered(cold_child));

    // 核心断言 2：故障同步期间嵌套 remove_chunk(fault_nb) 推入的 LightUnloaded(fault_nb) 绝不得被覆盖丢失。
    assert!(
        poll_ev
            .iter()
            .any(|e| matches!(e, WorldEvent::LightUnloaded(c) if *c == fault_nb)),
        "sync_storage_faults_into_pending 严禁覆写覆盖嵌套 remove_chunk 产出的 LightUnloaded({fault_nb:?})"
    );
    assert!(streamer.is_chunk_faulted(fault_nb));
    streamer.assert_transition_index_consistent();
}

#[test]
fn coarse_refresh_during_pending_refine_swap_never_leaks_unilateral_mesh_ready_on_rollback() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };
    let generator = TerrainGenerator::new(TerrainConfig {
        caves: false,
        ..TerrainConfig::default()
    });
    let make_view = |cam_x: f32| {
        view_params_vh(
            [cam_x, 8.0, 8.0],
            [1.0, 0.0, 0.0],
            180.0,
            2,
            LodQuality::Medium,
            2,
        )
    };

    // 1. 探测 L1->L0 细化场景：非空父块 anc 细化，邻接非空粗块 nb 发生 UpdateSpec 切换，
    //    且 anc 内存在位于远离 nb 一侧的非空 L0 子块 far_cold_child（便于后续独立令其失效而不触及 nb）。
    let mut probe =
        WorldStreamer::new(generator, StreamerConfig::default()).with_content(Arc::clone(&content));
    probe.update_view(make_view(8.0));
    let mut ev = wait_idle(&mut probe);

    let mut scenario = None;
    let mut prev_pos = 8.0_f32;
    for next_pos in [24.0_f32, 40.0, 56.0, 72.0] {
        let prev_cut = probe.lod_tree.desired().clone();
        let prev_chunks: HashSet<ChunkCoord> = probe.chunks.keys().copied().collect();
        let prev_supply: HashSet<ChunkCoord> = probe.l0_supply_chunks.keys().copied().collect();
        let prev_specs = probe.delivered_coarse_specs();
        let prev_non_empty: HashSet<LodCoord> = prev_cut
            .iter()
            .copied()
            .filter(|&n| probe.delivered_non_empty(n))
            .collect();
        probe.update_view(make_view(next_pos));
        ev.clear();
        probe.wait_until_idle(&mut ev);
        'find_pair: for &anc in &prev_cut {
            if anc.level != 1 || probe.is_desired(anc) || !prev_non_empty.contains(&anc) {
                continue;
            }
            let children = anc.children();
            if !children.iter().all(|&c| probe.is_desired(c)) {
                continue;
            }
            for (face, dir) in TRANSITION_FACE_DIRS {
                let Some(nb_c) = anc.coord.offset(dir[0], dir[1], dir[2]) else {
                    continue;
                };
                let nb = LodCoord::new(1, nb_c);
                let opp = opposite_face(face);
                let (Some(&old_s), Some(new_s)) = (prev_specs.get(&nb), probe.delivered_spec(nb))
                else {
                    continue;
                };
                if !(prev_cut.contains(&nb)
                    && prev_non_empty.contains(&nb)
                    && probe.is_desired(nb)
                    && (old_s.faces & opp.bit()) == 0
                    && (new_s.faces & opp.bit()) != 0)
                {
                    continue;
                }
                // 选择位于 anc 远离 nb 那一半、且在 pose_coarse 下既不在 chunks 也不在 l0_supply_chunks 的冷非空子块。
                let far_child = children.into_iter().find(|&c| {
                    if prev_chunks.contains(&c.coord) || prev_supply.contains(&c.coord) {
                        return false;
                    }
                    let non_empty = probe
                        .shared_l0_geometry(c.coord)
                        .is_some_and(|g| !g.is_empty());
                    if !non_empty {
                        return false;
                    }
                    (dir[0] > 0 && (c.coord.x & 1) == 0)
                        || (dir[0] < 0 && (c.coord.x & 1) == 1)
                        || (dir[1] > 0 && (c.coord.y & 1) == 0)
                        || (dir[1] < 0 && (c.coord.y & 1) == 1)
                        || (dir[2] > 0 && (c.coord.z & 1) == 0)
                        || (dir[2] < 0 && (c.coord.z & 1) == 1)
                });
                if let Some(far_cold_child) = far_child {
                    scenario = Some((
                        prev_pos,
                        next_pos,
                        anc,
                        nb,
                        old_s,
                        new_s,
                        dir,
                        far_cold_child,
                    ));
                    break 'find_pair;
                }
            }
        }
        if scenario.is_some() {
            break;
        }
        prev_pos = next_pos;
    }
    let (pose_coarse, pose_fine, anc, nb, old_nb_spec, new_nb_spec, dir, far_cold_child) =
        scenario.expect("必须能找到带远离 nb 侧非空子块的 Refine(P)+UpdateSpec(B) 场景");
    assert_ne!(old_nb_spec, new_nb_spec);

    let fine_l0_geoms: HashMap<LodCoord, Arc<SurfaceGeometry>> = probe
        .lod_tree
        .desired()
        .iter()
        .copied()
        .filter(|lod| lod.level == 0)
        .filter_map(|c| {
            probe
                .shared_l0_geometry(c.coord)
                .map(|g| (c, Arc::clone(g)))
        })
        .collect();
    let fine_lod_geoms: Vec<(LodCoord, TransitionSpec, Arc<SurfaceGeometry>)> = probe
        .delivered_coarse_specs()
        .into_iter()
        .map(|(lod, spec)| {
            let mode = probe.desired_lod_field_mode(lod);
            let geom = probe
                .mesh_cache
                .get_in_mode(lod, spec, mode)
                .or_else(|| probe.mesh_cache.get(lod, spec))
                .unwrap_or_else(|| Arc::clone(&probe.empty_geometry));
            (lod, spec, geom)
        })
        .collect();

    // 2. 新流式器收敛至 pose_coarse，预热 pose_fine 缓存，冻结构网切至 pose_fine，
    //    在 pending_events 中制造未出屏的 Refine(anc) + UpdateSpec(nb) 原子 MeshSwap。
    let mut streamer =
        WorldStreamer::new(generator, StreamerConfig::default()).with_content(Arc::clone(&content));
    streamer.update_view(make_view(pose_coarse));
    ev.clear();
    streamer.wait_until_idle(&mut ev);

    let anc_before_node = streamer.delivered_node(anc).unwrap();
    let nb_before_node = streamer.delivered_node(nb).unwrap();
    assert_eq!(nb_before_node.key.coarse_spec(), Some(old_nb_spec));

    streamer.mesh_cache.clear();
    for (&c, g) in &fine_l0_geoms {
        if streamer.is_delivered(c) {
            continue;
        }
        let stamp = streamer.authoritative_complete_stamp(c.coord).unwrap();
        streamer.mesh_cache.insert_l0(c.coord, stamp, Arc::clone(g));
    }
    for (lod, spec, geom) in fine_lod_geoms {
        if !streamer.is_delivered(lod) || streamer.delivered_spec(lod) != Some(spec) {
            streamer.mesh_cache.insert(lod, spec, geom);
        }
    }

    streamer.config.max_in_flight_gen = 0;
    streamer.config.max_in_flight_mesh = 0;
    streamer.update_view(make_view(pose_fine));
    assert!(
        streamer.pending_events.iter().any(|e| {
            e.as_mesh_swap().is_some_and(|b| {
                b.unload.contains(&anc)
                    && b.install.iter().any(|(c, _)| *c == nb)
                    && b.install.iter().any(|(c, _)| *c == far_cold_child)
            })
        }),
        "前置条件：pending_events 必须存在未出屏的 Refine(anc)+UpdateSpec(nb) MeshSwap"
    );
    let nb_geom_rev0 = streamer
        .pending_events
        .iter()
        .find_map(|e| {
            e.as_mesh_swap().and_then(|b| {
                b.install
                    .iter()
                    .find(|(c, _)| *c == nb)
                    .map(|(_, g)| Arc::clone(g))
            })
        })
        .unwrap();

    // 3. 在 nb 内部（远离 anc 共享面）编辑一批体素，仅开放构网槽让 nb 的新代次后台构网完成并收割进 pending，
    //    全程仍不调用 poll。
    let nb_inner_l0 = nb
        .children()
        .into_iter()
        .find(|&c| {
            (dir[0] > 0 && (c.coord.x & 1) == 1)
                || (dir[0] < 0 && (c.coord.x & 1) == 0)
                || (dir[1] > 0 && (c.coord.y & 1) == 1)
                || (dir[1] < 0 && (c.coord.y & 1) == 0)
                || (dir[2] > 0 && (c.coord.z & 1) == 1)
                || (dir[2] < 0 && (c.coord.z & 1) == 0)
        })
        .unwrap();
    let nb_orig = nb_inner_l0.coord.origin_voxel().unwrap();
    let mut nb_edits = Vec::new();
    for dy in 20..26 {
        for dz in 14..18 {
            for dx in 14..18 {
                nb_edits.push((
                    WorldVoxel::new(nb_orig[0] + dx, nb_orig[1] + dy, nb_orig[2] + dz),
                    brick_sample,
                ));
            }
        }
    }
    let _ = streamer.commit_vdb_edits(&nb_edits).unwrap();
    let nb_rev1 = streamer.lod_overlay.content_rev(nb);
    assert!(
        nb_rev1 > 0,
        "前置条件：编辑 nb 内部必须推进 nb 的单调内容代次"
    );
    assert!(
        streamer
            .pending_events
            .iter()
            .any(|e| { e.as_mesh_swap().is_some_and(|b| b.unload.contains(&anc)) }),
        "前置条件：仅编辑 nb 远离 anc 内部不得提前回滚 Refine(anc) 的待发 MeshSwap"
    );

    // 仅开放构网槽（保持 gen 上限为 0，确保 far_cold_child 仍维持冷态），派发并等待 nb 新代次后台构网完成，
    // 经 drain_ready_worker_results_into_pending 收割（不 poll）。
    streamer.config.max_in_flight_gen = 0;
    streamer.config.max_in_flight_mesh = 4;
    let mut emitted = Vec::new();
    let _ = streamer.dispatch_pending_into(&mut delivery_key::EventSink::Pending(&mut emitted));
    streamer.push_pending_events(&mut emitted);
    let deadline = Instant::now() + Duration::from_secs(10);
    while streamer
        .delivered_key(nb)
        .and_then(DeliveryKey::coarse_content_rev)
        != Some(nb_rev1)
    {
        assert!(Instant::now() < deadline, "等待 nb 新代次后台构网收割超时");
        streamer.drain_ready_worker_results_into_pending();
        let mut step_emitted = Vec::new();
        let _ = streamer
            .dispatch_pending_into(&mut delivery_key::EventSink::Pending(&mut step_emitted));
        streamer.push_pending_events(&mut step_emitted);
        std::thread::sleep(Duration::from_millis(2));
    }

    // 核心断言 1：收割 nb 新代次后绝不得发出脱离未出屏 MeshSwap 栅栏的独立 MeshReady(nb)，
    // 且待发 MeshSwap 中的 nb 载荷已被原地升级为新代次几何。
    assert!(
        !streamer.pending_events.iter().any(|e| {
            matches!(
                e,
                PendingEvent::Other(WorldEvent::MeshReady { coord, .. }) if *coord == nb
            )
        }),
        "后继粗网格新代次回包严禁绕开未出屏 MeshSwap 发出独立 MeshReady(nb)"
    );
    let nb_geom_merged = streamer
        .pending_events
        .iter()
        .find_map(|e| {
            e.as_mesh_swap().and_then(|b| {
                b.install
                    .iter()
                    .find(|(c, _)| *c == nb)
                    .map(|(_, g)| Arc::clone(g))
            })
        })
        .expect("未出屏 MeshSwap 必须仍包含原地升级后的 nb 安装项");
    assert!(
        nb_geom_merged.vertices != nb_geom_rev0.vertices
            || nb_geom_merged.indices != nb_geom_rev0.indices,
        "测试前置校验：nb 内部编辑后的新代次几何应已原位并回待发 MeshSwap"
    );

    // 4. 再次冻结构网与生成，在远离 nb 侧令同批冷 L0（far_cold_child）的外侧邻界编辑失效，触发该 MeshSwap 回滚。
    streamer.config.max_in_flight_gen = 0;
    streamer.config.max_in_flight_mesh = 0;
    assert!(
        !streamer.chunks.contains_key(&far_cold_child.coord),
        "前置条件：far_cold_child 必须保持冷态（未驻留 chunks），确保冷邻界编辑触发待发 MeshSwap 真实回滚"
    );
    let far_orig = far_cold_child.coord.origin_voxel().unwrap();
    let far_border_voxel = WorldVoxel::new(
        far_orig[0]
            + if dir[0] > 0 {
                -1
            } else if dir[0] < 0 {
                32
            } else {
                16
            },
        far_orig[1]
            + if dir[1] > 0 {
                -1
            } else if dir[1] < 0 {
                32
            } else {
                24
            },
        far_orig[2]
            + if dir[2] > 0 {
                -1
            } else if dir[2] < 0 {
                32
            } else {
                16
            },
    );
    assert_ne!(
        ChunkCoord::from_world_voxel(far_border_voxel.x, far_border_voxel.y, far_border_voxel.z),
        far_cold_child.coord
    );
    let _ = streamer
        .commit_vdb_edits(&[(far_border_voxel, brick_sample)])
        .unwrap();

    // 5. 在冻结态下执行首次 poll：严禁出现“旧父块 anc 留在屏上、而邻块 nb 单边切换为 new_nb_spec”的非法事件流！
    let mut frozen_ev = Vec::new();
    streamer.poll(&mut frozen_ev);
    for event in &frozen_ev {
        match event {
            WorldEvent::MeshReady { coord, .. } => {
                assert_ne!(
                    *coord, nb,
                    "ADR-0006 违背：MeshSwap 回滚保留父块 anc 期间，poll 事件流绝不得泄露脱离栅栏的单边 MeshReady(nb)"
                );
            }
            WorldEvent::MeshSwap(batch) => {
                assert!(
                    !batch.unload.contains(&anc),
                    "冻结回滚后 poll 不得卸载仍在等待栅栏的父块 anc"
                );
                assert!(
                    !batch.install.iter().any(|(c, _)| *c == nb),
                    "冻结回滚后 poll 不得在未卸载 anc 时单边安装新规格 nb"
                );
            }
            _ => {}
        }
    }
    assert_eq!(
        streamer.delivered_node(anc),
        Some(anc_before_node),
        "回滚后父块 anc 必须保持在屏"
    );
    assert!(streamer.stale_delivered.contains(&anc));
    assert_eq!(
        streamer.delivered_spec(nb),
        Some(old_nb_spec),
        "回滚后邻块 nb 在屏状态必须恢复为换挡前旧规格，与在屏父块 anc 严格匹配"
    );
    assert!(streamer.pending_spec_updates.contains(&nb));
    let staged_nb = streamer
        .staged_meshes
        .get(&nb)
        .expect("回滚后 nb 最新 rev1 几何必须安全回退至 staged_meshes 等待与 Refine(anc) 原子放行");
    assert_eq!(
        staged_nb.key,
        DeliveryKey::coarse(streamer.desired_lod_field_mode(nb), new_nb_spec, nb_rev1)
    );
    streamer.assert_transition_index_consistent();

    // 6. 解除冻结并收敛：anc 卸载与 nb 换面必须在同一个原子 MeshSwap 中释放，且 nb 几何精确反映 rev1 编辑。
    streamer.set_in_flight_limits(16, 16);
    let final_ev = wait_idle(&mut streamer);
    assert!(streamer.is_idle());
    streamer.assert_transition_index_consistent();

    let mut atomic_nb_geom: Option<Arc<SurfaceGeometry>> = None;
    for event in &final_ev {
        if let WorldEvent::MeshSwap(batch) = event
            && batch.unload.contains(&anc)
            && let Some((_, g)) = batch.install.iter().find(|(c, _)| *c == nb)
        {
            atomic_nb_geom = Some(Arc::clone(g));
        }
    }
    let delivered_nb = atomic_nb_geom
        .expect("解冻收敛后必须以单笔原子 MeshSwap 同时卸载 anc 并更新 nb 过渡面规格");

    let overlay_job = streamer
        .lod_overlay
        .prepare_lod_job(nb, streamer.storage.as_ref());
    assert!(overlay_job.is_some());
    let mut gs = WorldgenScratch::default();
    let mut ms = SurfaceScratch::default();
    let mut expected_nb = SurfaceGeometry::default();
    let faulted = LodOverlayJob::run_or_procedural(
        overlay_job,
        &generator,
        nb,
        &mut gs,
        &mut ms,
        new_nb_spec,
        &mut expected_nb,
    );
    assert!(faulted.is_empty());
    assert_eq!(delivered_nb.vertices, expected_nb.vertices);
    assert_eq!(delivered_nb.indices, expected_nb.indices);
}

#[test]
fn rollback_preserves_prior_initial_mesh_ready_before_rolled_back_mesh_swap() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };
    let generator = TerrainGenerator::new(TerrainConfig {
        caves: false,
        ..TerrainConfig::default()
    });
    let make_view = |cam_x: f32| {
        view_params_vh(
            [cam_x, 8.0, 8.0],
            [1.0, 0.0, 0.0],
            180.0,
            2,
            LodQuality::Medium,
            2,
        )
    };

    // 1. 探测 L1->L0 细化且邻接非空粗块 nb 发生 UpdateSpec 的场景，并取 anc 远离 nb 侧冷非空子块。
    let mut probe =
        WorldStreamer::new(generator, StreamerConfig::default()).with_content(Arc::clone(&content));
    probe.update_view(make_view(8.0));
    let mut ev = wait_idle(&mut probe);

    let mut scenario = None;
    let mut prev_pos = 8.0_f32;
    for next_pos in [24.0_f32, 40.0, 56.0, 72.0] {
        let prev_cut = probe.lod_tree.desired().clone();
        let prev_chunks: HashSet<ChunkCoord> = probe.chunks.keys().copied().collect();
        let prev_supply: HashSet<ChunkCoord> = probe.l0_supply_chunks.keys().copied().collect();
        let prev_specs = probe.delivered_coarse_specs();
        let prev_non_empty: HashSet<LodCoord> = prev_cut
            .iter()
            .copied()
            .filter(|&n| probe.delivered_non_empty(n))
            .collect();
        probe.update_view(make_view(next_pos));
        ev.clear();
        probe.wait_until_idle(&mut ev);
        'find_pair: for &anc in &prev_cut {
            if anc.level != 1 || probe.is_desired(anc) || !prev_non_empty.contains(&anc) {
                continue;
            }
            let children = anc.children();
            if !children.iter().all(|&c| probe.is_desired(c)) {
                continue;
            }
            for (face, dir) in TRANSITION_FACE_DIRS {
                let Some(nb_c) = anc.coord.offset(dir[0], dir[1], dir[2]) else {
                    continue;
                };
                let nb = LodCoord::new(1, nb_c);
                let opp = opposite_face(face);
                let (Some(&old_s), Some(new_s)) = (prev_specs.get(&nb), probe.delivered_spec(nb))
                else {
                    continue;
                };
                if !(prev_cut.contains(&nb)
                    && prev_non_empty.contains(&nb)
                    && probe.is_desired(nb)
                    && (old_s.faces & opp.bit()) == 0
                    && (new_s.faces & opp.bit()) != 0)
                {
                    continue;
                }
                let far_child = children.into_iter().find(|&c| {
                    if prev_chunks.contains(&c.coord) || prev_supply.contains(&c.coord) {
                        return false;
                    }
                    let non_empty = probe
                        .shared_l0_geometry(c.coord)
                        .is_some_and(|g| !g.is_empty());
                    if !non_empty {
                        return false;
                    }
                    (dir[0] > 0 && (c.coord.x & 1) == 0)
                        || (dir[0] < 0 && (c.coord.x & 1) == 1)
                        || (dir[1] > 0 && (c.coord.y & 1) == 0)
                        || (dir[1] < 0 && (c.coord.y & 1) == 1)
                        || (dir[2] > 0 && (c.coord.z & 1) == 0)
                        || (dir[2] < 0 && (c.coord.z & 1) == 1)
                });
                if let Some(far_cold_child) = far_child {
                    scenario = Some((
                        prev_pos,
                        next_pos,
                        anc,
                        nb,
                        old_s,
                        new_s,
                        dir,
                        far_cold_child,
                    ));
                    break 'find_pair;
                }
            }
        }
        if scenario.is_some() {
            break;
        }
        prev_pos = next_pos;
    }
    let (pose_coarse, pose_fine, anc, nb, old_nb_spec, new_nb_spec, dir, far_cold_child) =
        scenario.expect("必须能找到带冷非空子块的 Refine(P)+UpdateSpec(B) 场景");

    // 分别收集 pose_coarse 与 pose_fine 所需的全部粗网格与 L0 缓存几何。
    let mut coarse_probe =
        WorldStreamer::new(generator, StreamerConfig::default()).with_content(Arc::clone(&content));
    coarse_probe.update_view(make_view(pose_coarse));
    ev.clear();
    coarse_probe.wait_until_idle(&mut ev);
    let coarse_lod_geoms: Vec<(LodCoord, TransitionSpec, Arc<SurfaceGeometry>)> = coarse_probe
        .delivered_coarse_specs()
        .into_iter()
        .map(|(lod, spec)| {
            let mode = coarse_probe.desired_lod_field_mode(lod);
            let geom = coarse_probe
                .mesh_cache
                .get_in_mode(lod, spec, mode)
                .or_else(|| coarse_probe.mesh_cache.get(lod, spec))
                .unwrap_or_else(|| Arc::clone(&coarse_probe.empty_geometry));
            (lod, spec, geom)
        })
        .collect();
    let old_nb_geom = coarse_lod_geoms
        .iter()
        .find(|(lod, spec, _)| *lod == nb && *spec == old_nb_spec)
        .map(|(_, _, g)| Arc::clone(g))
        .expect("pose_coarse 必须包含 nb 的 old_nb_spec 几何");
    assert!(!old_nb_geom.is_empty());

    let fine_l0_geoms: HashMap<LodCoord, Arc<SurfaceGeometry>> = probe
        .lod_tree
        .desired()
        .iter()
        .copied()
        .filter(|lod| lod.level == 0)
        .filter_map(|c| {
            probe
                .shared_l0_geometry(c.coord)
                .map(|g| (c, Arc::clone(g)))
        })
        .collect();
    let fine_lod_geoms: Vec<(LodCoord, TransitionSpec, Arc<SurfaceGeometry>)> = probe
        .delivered_coarse_specs()
        .into_iter()
        .map(|(lod, spec)| {
            let mode = probe.desired_lod_field_mode(lod);
            let geom = probe
                .mesh_cache
                .get_in_mode(lod, spec, mode)
                .or_else(|| probe.mesh_cache.get(lod, spec))
                .unwrap_or_else(|| Arc::clone(&probe.empty_geometry));
            (lod, spec, geom)
        })
        .collect();

    // 2. 全程不 poll：新建空流式器，先用缓存首装 pose_coarse（产生 MeshReady(nb, old_nb_spec)），
    //    紧接着用缓存细化切至 pose_fine（在之后追加 Refine(anc)+UpdateSpec(nb) 的 MeshSwap）。
    let mut streamer =
        WorldStreamer::new(generator, StreamerConfig::default()).with_content(Arc::clone(&content));
    streamer.config.max_in_flight_gen = 0;
    streamer.config.max_in_flight_mesh = 0;
    for (lod, spec, geom) in &coarse_lod_geoms {
        streamer.mesh_cache.insert(*lod, *spec, Arc::clone(geom));
    }
    streamer.update_view(make_view(pose_coarse));

    let init_nb_pos = streamer
        .pending_events
        .iter()
        .position(|e| {
            matches!(
                e,
                PendingEvent::Other(WorldEvent::MeshReady { coord, .. }) if *coord == nb
            )
        })
        .expect("前置条件：缓存粗视图首装必须在 pending_events 中产生独立 MeshReady(nb, old_spec)");
    assert!(streamer.is_delivered(anc));
    assert_eq!(streamer.delivered_spec(nb), Some(old_nb_spec));

    // 预热 pose_fine 所需的全部子块与新 spec 粗网格缓存，不 poll 直接细化。
    for (&c, g) in &fine_l0_geoms {
        if streamer.is_delivered(c) {
            continue;
        }
        let stamp = streamer.authoritative_complete_stamp(c.coord).unwrap();
        streamer.mesh_cache.insert_l0(c.coord, stamp, Arc::clone(g));
    }
    for (lod, spec, geom) in fine_lod_geoms {
        if !streamer.is_delivered(lod) || streamer.delivered_spec(lod) != Some(spec) {
            streamer.mesh_cache.insert(lod, spec, geom);
        }
    }
    streamer.update_view(make_view(pose_fine));

    let swap_pos = streamer
        .pending_events
        .iter()
        .position(|e| {
            e.as_mesh_swap().is_some_and(|b| {
                b.unload.contains(&anc)
                    && b.install.iter().any(|(c, _)| *c == nb)
                    && b.install.iter().any(|(c, _)| *c == far_cold_child)
            })
        })
        .expect("前置条件：不 poll 细化必须在 MeshReady(nb) 之后追加 Refine(anc)+UpdateSpec(nb) 的 MeshSwap");
    assert!(
        init_nb_pos < swap_pos,
        "前置条件：前序首装 MeshReady(nb, old_spec) 必须严格排在待发 MeshSwap 之前"
    );

    // 3. 仍不 poll：在远离 nb 侧冷编辑 far_cold_child 外邻界，触发该待发 MeshSwap 回滚。
    assert!(!streamer.chunks.contains_key(&far_cold_child.coord));
    let far_orig = far_cold_child.coord.origin_voxel().unwrap();
    let far_border_voxel = WorldVoxel::new(
        far_orig[0]
            + if dir[0] > 0 {
                -1
            } else if dir[0] < 0 {
                32
            } else {
                16
            },
        far_orig[1]
            + if dir[1] > 0 {
                -1
            } else if dir[1] < 0 {
                32
            } else {
                24
            },
        far_orig[2]
            + if dir[2] > 0 {
                -1
            } else if dir[2] < 0 {
                32
            } else {
                16
            },
    );
    let _ = streamer
        .commit_vdb_edits(&[(far_border_voxel, brick_sample)])
        .unwrap();

    // 4. 按事件流顺序向模拟客户端重放首次 poll 事件：
    //    回滚只能撤销被回滚 MeshSwap 之后的后继事件，严禁误删排在其之前的前序首装 MeshReady(nb, old_spec)！
    let mut poll_ev = Vec::new();
    streamer.poll(&mut poll_ev);

    let mut client_live: HashMap<LodCoord, Arc<SurfaceGeometry>> = HashMap::new();
    let apply_events = |events: &[WorldEvent],
                        live: &mut HashMap<LodCoord, Arc<SurfaceGeometry>>| {
        for ev in events {
            match ev {
                WorldEvent::MeshReady { coord, geometry } => {
                    live.insert(*coord, Arc::clone(geometry));
                }
                WorldEvent::MeshUnloaded(coord) => {
                    live.remove(coord);
                }
                WorldEvent::MeshSwap(batch) => {
                    for u in &batch.unload {
                        live.remove(u);
                    }
                    for (c, g) in &batch.install {
                        live.insert(*c, Arc::clone(g));
                    }
                }
                _ => {}
            }
        }
    };
    apply_events(&poll_ev, &mut client_live);

    let client_nb = client_live
        .get(&nb)
        .expect("回滚后排在 MeshSwap 之前的前序首装 MeshReady(nb, old_spec) 必须被保留，客户端绝不得永久缺 nb");
    assert_eq!(
        client_nb.vertices, old_nb_geom.vertices,
        "客户端在 nb 上必须收到并保留换挡前首装的 old_spec 几何"
    );
    assert_eq!(client_nb.indices, old_nb_geom.indices);
    assert!(
        client_live.contains_key(&anc),
        "回滚后父块 anc 必须保留在客户端屏幕上"
    );
    assert_eq!(streamer.delivered_spec(nb), Some(old_nb_spec));
    streamer.assert_transition_index_consistent();

    // 5. 解除冻结并收敛：客户端顺序重放后应精准切换至 pose_fine（anc 卸载，nb 更新为 new_nb_spec）。
    streamer.set_in_flight_limits(16, 16);
    let final_ev = wait_idle(&mut streamer);
    apply_events(&final_ev, &mut client_live);
    assert!(!client_live.contains_key(&anc));
    assert!(client_live.contains_key(&nb));
    assert_eq!(streamer.delivered_spec(nb), Some(new_nb_spec));
    streamer.assert_transition_index_consistent();
}

#[test]
fn pending_swap_merge_stops_at_most_recent_event_touching_node_across_unload_and_reinstall() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };
    let generator = TerrainGenerator::new(TerrainConfig {
        caves: false,
        ..TerrainConfig::default()
    });
    let make_view = |cam_x: f32| {
        view_params_vh(
            [cam_x, 8.0, 8.0],
            [1.0, 0.0, 0.0],
            180.0,
            2,
            LodQuality::Medium,
            2,
        )
    };

    // 1. 探测 L1->L0 细化场景：选定在 pose_fine 下经 MeshSwap 安装的非空粗块 nb。
    let mut probe =
        WorldStreamer::new(generator, StreamerConfig::default()).with_content(Arc::clone(&content));
    probe.update_view(make_view(8.0));
    let mut ev = wait_idle(&mut probe);

    let mut scenario = None;
    let mut prev_pos = 8.0_f32;
    for next_pos in [24.0_f32, 40.0, 56.0, 72.0] {
        let prev_cut = probe.lod_tree.desired().clone();
        let prev_specs = probe.delivered_coarse_specs();
        let prev_non_empty: HashSet<LodCoord> = prev_cut
            .iter()
            .copied()
            .filter(|&n| probe.delivered_non_empty(n))
            .collect();
        probe.update_view(make_view(next_pos));
        ev.clear();
        probe.wait_until_idle(&mut ev);
        'find_pair: for &anc in &prev_cut {
            if anc.level != 1 || probe.is_desired(anc) || !prev_non_empty.contains(&anc) {
                continue;
            }
            if !anc.children().into_iter().all(|c| probe.is_desired(c)) {
                continue;
            }
            for (face, dir) in TRANSITION_FACE_DIRS {
                let Some(nb_c) = anc.coord.offset(dir[0], dir[1], dir[2]) else {
                    continue;
                };
                let nb = LodCoord::new(1, nb_c);
                let opp = opposite_face(face);
                let (Some(&old_s), Some(new_s)) = (prev_specs.get(&nb), probe.delivered_spec(nb))
                else {
                    continue;
                };
                if prev_cut.contains(&nb)
                    && prev_non_empty.contains(&nb)
                    && probe.is_desired(nb)
                    && (old_s.faces & opp.bit()) == 0
                    && (new_s.faces & opp.bit()) != 0
                {
                    scenario = Some((prev_pos, next_pos, anc, nb, old_s, new_s, dir));
                    break 'find_pair;
                }
            }
        }
        if scenario.is_some() {
            break;
        }
        prev_pos = next_pos;
    }
    let (pose_coarse, pose_fine, anc, nb, _old_nb_spec, new_nb_spec, dir) =
        scenario.expect("必须能找到带 UpdateSpec 邻块 nb 的 L1->L0 细化场景");

    let fine_l0_geoms: HashMap<LodCoord, Arc<SurfaceGeometry>> = probe
        .lod_tree
        .desired()
        .iter()
        .copied()
        .filter(|lod| lod.level == 0)
        .filter_map(|c| {
            probe
                .shared_l0_geometry(c.coord)
                .map(|g| (c, Arc::clone(g)))
        })
        .collect();
    let fine_lod_geoms: Vec<(LodCoord, TransitionSpec, Arc<SurfaceGeometry>)> = probe
        .delivered_coarse_specs()
        .into_iter()
        .map(|(lod, spec)| {
            let mode = probe.desired_lod_field_mode(lod);
            let geom = probe
                .mesh_cache
                .get_in_mode(lod, spec, mode)
                .or_else(|| probe.mesh_cache.get(lod, spec))
                .unwrap_or_else(|| Arc::clone(&probe.empty_geometry));
            (lod, spec, geom)
        })
        .collect();
    let nb_rev0_geom = fine_lod_geoms
        .iter()
        .find(|(lod, spec, _)| *lod == nb && *spec == new_nb_spec)
        .map(|(_, _, g)| Arc::clone(g))
        .expect("pose_fine 必须包含 nb 的 rev0 几何");

    // 2. 新流式器先在 pose_coarse 收敛并排空历史事件，随后全程不 poll。
    let mut streamer =
        WorldStreamer::new(generator, StreamerConfig::default()).with_content(Arc::clone(&content));
    streamer.update_view(make_view(pose_coarse));
    let mut client_live: HashMap<LodCoord, Arc<SurfaceGeometry>> = HashMap::new();
    let apply_events = |events: &[WorldEvent],
                        live: &mut HashMap<LodCoord, Arc<SurfaceGeometry>>| {
        for ev in events {
            match ev {
                WorldEvent::MeshReady { coord, geometry } => {
                    live.insert(*coord, Arc::clone(geometry));
                }
                WorldEvent::MeshUnloaded(coord) => {
                    live.remove(coord);
                }
                WorldEvent::MeshSwap(batch) => {
                    for u in &batch.unload {
                        live.remove(u);
                    }
                    for (c, g) in &batch.install {
                        live.insert(*c, Arc::clone(g));
                    }
                }
                _ => {}
            }
        }
    };
    let init_ev = wait_idle(&mut streamer);
    apply_events(&init_ev, &mut client_live);
    assert!(streamer.pending_events.is_empty());

    // 3. 预热 pose_fine 缓存，冻结生成/构网，全程不 poll 连续构造：
    //    (a) Swap 安装 nb(new_nb_spec, rev0)
    //    (b) 移远卸载 MeshUnloaded(nb)
    //    (c) 缓存折返 pose_fine 独立安装 MeshReady(nb, new_nb_spec, rev0)
    streamer.mesh_cache.clear();
    for (&c, g) in &fine_l0_geoms {
        if streamer.is_delivered(c) {
            continue;
        }
        let stamp = streamer.authoritative_complete_stamp(c.coord).unwrap();
        streamer.mesh_cache.insert_l0(c.coord, stamp, Arc::clone(g));
    }
    for (lod, spec, geom) in &fine_lod_geoms {
        streamer.mesh_cache.insert(*lod, *spec, Arc::clone(geom));
    }
    streamer.config.max_in_flight_gen = 0;
    streamer.config.max_in_flight_mesh = 0;

    // (a) Swap 安装 nb(rev0)
    streamer.update_view(make_view(pose_fine));
    let swap_idx = streamer
        .pending_events
        .iter()
        .position(|e| {
            e.as_mesh_swap()
                .is_some_and(|b| b.unload.contains(&anc) && b.install.iter().any(|(c, _)| *c == nb))
        })
        .expect("步骤 (a)：pending_events 必须产出安装 nb 的待发 MeshSwap");

    // (b) 移远至 pose_far 卸载 nb（与所有邻块彻底离开视距）
    let pose_far = pose_fine + 512.0;
    streamer.update_view(make_view(pose_far));
    assert!(
        !streamer.is_delivered(nb),
        "步骤 (b)：移远后 nb 必须从 delivered 卸载"
    );
    let unload_idx = streamer
        .pending_events
        .iter()
        .enumerate()
        .skip(swap_idx + 1)
        .find_map(|(i, e)| {
            matches!(e, PendingEvent::Other(WorldEvent::MeshUnloaded(c)) if *c == nb).then_some(i)
        })
        .expect("步骤 (b)：移远必须在 Swap 之后产生 MeshUnloaded(nb)");

    // (c) 折返回 pose_fine 命中缓存直接产生独立 MeshReady(nb, rev0)
    for (&c, g) in &fine_l0_geoms {
        let stamp = streamer.authoritative_complete_stamp(c.coord).unwrap();
        streamer.mesh_cache.insert_l0(c.coord, stamp, Arc::clone(g));
    }
    for (lod, spec, geom) in &fine_lod_geoms {
        streamer.mesh_cache.insert(*lod, *spec, Arc::clone(geom));
    }
    streamer.update_view(make_view(pose_fine));
    assert_eq!(streamer.delivered_spec(nb), Some(new_nb_spec));
    let reinstall_ready_idx = streamer
        .pending_events
        .iter()
        .enumerate()
        .skip(unload_idx + 1)
        .find_map(|(i, e)| {
            matches!(
                e,
                PendingEvent::Other(WorldEvent::MeshReady { coord, .. }) if *coord == nb
            )
            .then_some(i)
        })
        .expect("步骤 (c)：缓存折返必须在 MeshUnloaded(nb) 之后产生独立 MeshReady(nb, rev0)");
    assert!(swap_idx < unload_idx && unload_idx < reinstall_ready_idx);

    // (d) 仍不 poll：编辑 nb 内部推进内容代次至 rev1，仅开放构网槽并收割同规格 rev1 新几何。
    let nb_inner_l0 = nb
        .children()
        .into_iter()
        .find(|&c| {
            (dir[0] > 0 && (c.coord.x & 1) == 1)
                || (dir[0] < 0 && (c.coord.x & 1) == 0)
                || (dir[1] > 0 && (c.coord.y & 1) == 1)
                || (dir[1] < 0 && (c.coord.y & 1) == 0)
                || (dir[2] > 0 && (c.coord.z & 1) == 1)
                || (dir[2] < 0 && (c.coord.z & 1) == 0)
        })
        .unwrap();
    let nb_orig = nb_inner_l0.coord.origin_voxel().unwrap();
    let mut nb_edits = Vec::new();
    for dy in 20..26 {
        for dz in 14..18 {
            for dx in 14..18 {
                nb_edits.push((
                    WorldVoxel::new(nb_orig[0] + dx, nb_orig[1] + dy, nb_orig[2] + dz),
                    brick_sample,
                ));
            }
        }
    }
    let _ = streamer.commit_vdb_edits(&nb_edits).unwrap();
    let nb_rev1 = streamer.lod_overlay.content_rev(nb);
    assert!(nb_rev1 > 0);

    streamer.config.max_in_flight_gen = 0;
    streamer.config.max_in_flight_mesh = 4;
    let mut emitted = Vec::new();
    let _ = streamer.dispatch_pending_into(&mut delivery_key::EventSink::Pending(&mut emitted));
    streamer.push_pending_events(&mut emitted);
    let deadline = Instant::now() + Duration::from_secs(10);
    while streamer
        .delivered_key(nb)
        .and_then(DeliveryKey::coarse_content_rev)
        != Some(nb_rev1)
    {
        assert!(Instant::now() < deadline, "等待 nb rev1 后台构网收割超时");
        streamer.drain_ready_worker_results_into_pending();
        let mut step_emitted = Vec::new();
        let _ = streamer
            .dispatch_pending_into(&mut delivery_key::EventSink::Pending(&mut step_emitted));
        streamer.push_pending_events(&mut step_emitted);
        std::thread::sleep(Duration::from_millis(2));
    }

    // 核心断言 1：最早的 Swap #1 中 nb 载荷必须保持原 rev0（严禁越过 MeshUnloaded + MeshReady 把 rev1 吞进最早的 Swap）。
    let swap_nb_geom_after = streamer.pending_events[swap_idx]
        .as_mesh_swap()
        .and_then(|b| {
            b.install
                .iter()
                .find(|(c, _)| *c == nb)
                .map(|(_, g)| Arc::clone(g))
        })
        .expect("最早的 Swap 必须保持原状");
    assert_eq!(
        swap_nb_geom_after.vertices, nb_rev0_geom.vertices,
        "倒序并回必须在最近一次触及 nb 的 MeshReady(rev0) 处停止，严禁越界篡改更早的 Swap"
    );
    assert_eq!(swap_nb_geom_after.indices, nb_rev0_geom.indices);

    // 核心断言 2：在独立 MeshReady(nb, rev0) 之后必须追加了最新 rev1 的 MeshReady(nb)。
    assert!(
        streamer
            .pending_events
            .iter()
            .skip(reinstall_ready_idx + 1)
            .any(|e| matches!(
                e,
                PendingEvent::Other(WorldEvent::MeshReady { coord, .. }) if *coord == nb
            )),
        "停止越界合并后必须在最近独立 MeshReady(nb, rev0) 之后正常追加最新 rev1 的 MeshReady(nb)"
    );

    // 核心断言 3：按事件流顺序重放 poll 事件至客户端，客户端最终在 nb 上精确停留在 rev1 几何！
    let mut poll_ev = Vec::new();
    streamer.poll(&mut poll_ev);
    apply_events(&poll_ev, &mut client_live);

    let overlay_job = streamer
        .lod_overlay
        .prepare_lod_job(nb, streamer.storage.as_ref());
    assert!(overlay_job.is_some());
    let mut gs = WorldgenScratch::default();
    let mut ms = SurfaceScratch::default();
    let mut expected_rev1 = SurfaceGeometry::default();
    let faulted = LodOverlayJob::run_or_procedural(
        overlay_job,
        &generator,
        nb,
        &mut gs,
        &mut ms,
        new_nb_spec,
        &mut expected_rev1,
    );
    assert!(faulted.is_empty());
    assert!(
        expected_rev1.vertices != nb_rev0_geom.vertices
            || expected_rev1.indices != nb_rev0_geom.indices,
        "测试前置校验：rev1 编辑必须确实改变 nb 几何"
    );

    let client_nb_final = client_live
        .get(&nb)
        .expect("按事件流顺序播放后客户端必须持有 nb");
    assert_eq!(
        client_nb_final.vertices, expected_rev1.vertices,
        "按事件流顺序播放后客户端最终必须停留在 rev1 几何，绝不得被中间旧 MeshReady(rev0) 覆盖"
    );
    assert_eq!(client_nb_final.indices, expected_rev1.indices);
    streamer.assert_transition_index_consistent();
}

#[test]
fn coarse_mode_flip_refresh_during_pending_refine_swap_merges_and_rolls_back_atomically() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };
    // 开启洞穴并拉高视口高度，使 48m 外的 L1 邻块 nb 在未编辑时处于 MacroShell 求值域。
    let generator = TerrainGenerator::new(TerrainConfig {
        caves: true,
        ..TerrainConfig::default()
    });
    let make_view = |cam_x: f32| {
        view_params_vh(
            [cam_x, 8.0, 8.0],
            [1.0, 0.0, 0.0],
            720.0,
            3,
            LodQuality::High,
            3,
        )
    };

    // 1. 探测 L1->L0 细化且邻接 48m 外非空 MacroShell 粗块 nb 发生 UpdateSpec 的场景，
    //    并取 anc 远离 nb 侧在 pose_coarse 下未加载的冷非空子块 far_cold_child。
    let mut probe =
        WorldStreamer::new(generator, StreamerConfig::default()).with_content(Arc::clone(&content));
    probe.update_view(make_view(8.0));
    let mut ev = wait_idle(&mut probe);

    let mut scenario = None;
    let mut prev_pos = 8.0_f32;
    for next_pos in [24.0_f32, 40.0, 56.0, 72.0, 88.0] {
        let prev_cut = probe.lod_tree.desired().clone();
        let prev_chunks: HashSet<ChunkCoord> = probe.chunks.keys().copied().collect();
        let prev_supply: HashSet<ChunkCoord> = probe.l0_supply_chunks.keys().copied().collect();
        let prev_specs = probe.delivered_coarse_specs();
        let prev_non_empty: HashSet<LodCoord> = prev_cut
            .iter()
            .copied()
            .filter(|&n| probe.delivered_non_empty(n))
            .collect();
        probe.update_view(make_view(next_pos));
        ev.clear();
        probe.wait_until_idle(&mut ev);
        'find_pair: for &anc in &prev_cut {
            if anc.level != 1 || probe.is_desired(anc) || !prev_non_empty.contains(&anc) {
                continue;
            }
            let children = anc.children();
            if !children.iter().all(|&c| probe.is_desired(c)) {
                continue;
            }
            for (face, dir) in TRANSITION_FACE_DIRS {
                let Some(nb_c) = anc.coord.offset(dir[0], dir[1], dir[2]) else {
                    continue;
                };
                let nb = LodCoord::new(1, nb_c);
                let opp = opposite_face(face);
                let (Some(&old_s), Some(new_s)) = (prev_specs.get(&nb), probe.delivered_spec(nb))
                else {
                    continue;
                };
                if !(prev_cut.contains(&nb)
                    && prev_non_empty.contains(&nb)
                    && probe.is_desired(nb)
                    && probe.desired_lod_field_mode(nb) != TerrainFieldMode::Full
                    && (old_s.faces & opp.bit()) == 0
                    && (new_s.faces & opp.bit()) != 0)
                {
                    continue;
                }
                let far_child = children.into_iter().find(|&c| {
                    if prev_chunks.contains(&c.coord) || prev_supply.contains(&c.coord) {
                        return false;
                    }
                    if !probe.delivered_non_empty(c) {
                        return false;
                    }
                    (dir[0] > 0 && (c.coord.x & 1) == 0)
                        || (dir[0] < 0 && (c.coord.x & 1) == 1)
                        || (dir[1] > 0 && (c.coord.y & 1) == 0)
                        || (dir[1] < 0 && (c.coord.y & 1) == 1)
                        || (dir[2] > 0 && (c.coord.z & 1) == 0)
                        || (dir[2] < 0 && (c.coord.z & 1) == 1)
                });
                if let Some(far_cold_child) = far_child {
                    scenario = Some((
                        prev_pos,
                        next_pos,
                        anc,
                        nb,
                        old_s,
                        new_s,
                        dir,
                        far_cold_child,
                    ));
                    break 'find_pair;
                }
            }
        }
        if scenario.is_some() {
            break;
        }
        prev_pos = next_pos;
    }
    let (pose_coarse, pose_fine, anc, nb, old_nb_spec, new_nb_spec, dir, far_cold_child) = scenario
        .expect("开启洞穴时应能找到 48m 外 MacroShell 邻块 nb 参与 Refine(P)+UpdateSpec(B) 的场景");
    assert_ne!(old_nb_spec, new_nb_spec);

    let fine_l0_coords: Vec<LodCoord> = probe
        .lod_tree
        .desired()
        .iter()
        .copied()
        .filter(|lod| lod.level == 0)
        .collect();
    let fine_l0_geoms: HashMap<LodCoord, (DeliveryKey, Arc<SurfaceGeometry>)> = fine_l0_coords
        .into_iter()
        .filter_map(|c| {
            let key = probe.delivered_key(c)?;
            let geom = match key {
                DeliveryKey::L0Pruned { .. } => Arc::clone(&probe.empty_geometry),
                DeliveryKey::L0MacroShell { field_mode } => probe
                    .mesh_cache
                    .get_l0_shell(c.coord, field_mode)
                    .unwrap_or_else(|| Arc::clone(&probe.empty_geometry)),
                DeliveryKey::L0Full { .. } => probe
                    .shared_l0_geometry(c.coord)
                    .map(Arc::clone)
                    .unwrap_or_else(|| Arc::clone(&probe.empty_geometry)),
                DeliveryKey::L0FaultDegraded { .. } | DeliveryKey::Coarse { .. } => return None,
            };
            Some((c, (key, geom)))
        })
        .collect();
    let fine_lod_geoms: Vec<(
        LodCoord,
        TransitionSpec,
        TerrainFieldMode,
        Arc<SurfaceGeometry>,
    )> = probe
        .delivered_coarse_specs()
        .into_iter()
        .map(|(lod, spec)| {
            let mode = probe.desired_lod_field_mode(lod);
            let geom = probe
                .mesh_cache
                .get_in_mode(lod, spec, mode)
                .or_else(|| probe.mesh_cache.get(lod, spec))
                .unwrap_or_else(|| Arc::clone(&probe.empty_geometry));
            (lod, spec, mode, geom)
        })
        .collect();

    // 2. 新流式器收敛至 pose_coarse 并重放至模拟客户端，记录换挡前状态。
    let mut streamer =
        WorldStreamer::new(generator, StreamerConfig::default()).with_content(Arc::clone(&content));
    streamer.update_view(make_view(pose_coarse));
    let mut client_live: HashMap<LodCoord, Arc<SurfaceGeometry>> = HashMap::new();
    let apply_events = |events: &[WorldEvent],
                        live: &mut HashMap<LodCoord, Arc<SurfaceGeometry>>| {
        for ev in events {
            match ev {
                WorldEvent::MeshReady { coord, geometry } => {
                    live.insert(*coord, Arc::clone(geometry));
                }
                WorldEvent::MeshUnloaded(coord) => {
                    live.remove(coord);
                }
                WorldEvent::MeshSwap(batch) => {
                    for u in &batch.unload {
                        live.remove(u);
                    }
                    for (c, g) in &batch.install {
                        live.insert(*c, Arc::clone(g));
                    }
                }
                _ => {}
            }
        }
    };
    let init_ev = wait_idle(&mut streamer);
    apply_events(&init_ev, &mut client_live);
    let old_nb_client_geom = Arc::clone(client_live.get(&nb).expect("换挡前客户端必须持有 nb"));
    let anc_before_node = streamer.delivered_node(anc).unwrap();

    // 预热 pose_fine 缓存（含 MacroShell 模式），冻结生成/构网切至 pose_fine 产出未出屏 MeshSwap。
    streamer.mesh_cache.clear();
    for (&c, (key, g)) in &fine_l0_geoms {
        if streamer.is_delivered(c) {
            continue;
        }
        match *key {
            DeliveryKey::L0MacroShell { field_mode } => {
                streamer
                    .mesh_cache
                    .insert_l0_shell(c.coord, field_mode, Arc::clone(g));
            }
            DeliveryKey::L0Full { .. } => {
                let stamp = streamer.authoritative_complete_stamp(c.coord).unwrap();
                streamer.mesh_cache.insert_l0(c.coord, stamp, Arc::clone(g));
            }
            _ => {}
        }
    }
    for (lod, spec, mode, geom) in fine_lod_geoms {
        if !streamer.is_delivered(lod) || streamer.delivered_spec(lod) != Some(spec) {
            streamer.mesh_cache.insert_in_mode(lod, spec, mode, geom);
        }
    }

    streamer.config.max_in_flight_gen = 0;
    streamer.config.max_in_flight_mesh = 0;
    streamer.update_view(make_view(pose_fine));
    assert_ne!(
        streamer.delivered_key(nb).unwrap().field_mode(),
        TerrainFieldMode::Full,
        "前置条件：未编辑前待发 MeshSwap 中 nb 必须处于 MacroShell 求值域"
    );
    assert!(
        streamer.pending_events.iter().any(|e| {
            e.as_mesh_swap().is_some_and(|b| {
                b.unload.contains(&anc)
                    && b.install.iter().any(|(c, _)| *c == nb)
                    && b.install.iter().any(|(c, _)| *c == far_cold_child)
            })
        }),
        "前置条件：pending_events 中必须存在未出屏的 Refine(anc)+UpdateSpec(nb) MeshSwap"
    );

    // 3. 在 nb 内部远离 anc 处提交 VDB 编辑，使 nb 从 MacroShell 翻为 Full 并升级 content_rev，
    //    仅开放构网槽收割 nb(Full, new_nb_spec, rev1) 回包（全程不 poll）。
    let nb_inner_l0 = nb
        .children()
        .into_iter()
        .find(|&c| {
            (dir[0] > 0 && (c.coord.x & 1) == 1)
                || (dir[0] < 0 && (c.coord.x & 1) == 0)
                || (dir[1] > 0 && (c.coord.y & 1) == 1)
                || (dir[1] < 0 && (c.coord.y & 1) == 0)
                || (dir[2] > 0 && (c.coord.z & 1) == 1)
                || (dir[2] < 0 && (c.coord.z & 1) == 0)
        })
        .unwrap();
    let nb_orig = nb_inner_l0.coord.origin_voxel().unwrap();
    let mut nb_edits = Vec::new();
    for dy in 20..26 {
        for dz in 14..18 {
            for dx in 14..18 {
                nb_edits.push((
                    WorldVoxel::new(nb_orig[0] + dx, nb_orig[1] + dy, nb_orig[2] + dz),
                    brick_sample,
                ));
            }
        }
    }
    let _ = streamer.commit_vdb_edits(&nb_edits).unwrap();
    let nb_rev1 = streamer.lod_overlay.content_rev(nb);
    assert!(nb_rev1 > 0);
    assert_eq!(
        streamer.desired_lod_field_mode(nb),
        TerrainFieldMode::Full,
        "前置条件：内部 VDB 编辑必须使 nb 求值域由 MacroShell 切换为 Full"
    );

    streamer.config.max_in_flight_gen = 0;
    streamer.config.max_in_flight_mesh = 4;
    let mut emitted = Vec::new();
    let _ = streamer.dispatch_pending_into(&mut delivery_key::EventSink::Pending(&mut emitted));
    streamer.push_pending_events(&mut emitted);
    let expected_full_key = DeliveryKey::coarse(TerrainFieldMode::Full, new_nb_spec, nb_rev1);
    let deadline = Instant::now() + Duration::from_secs(10);
    while streamer.delivered_key(nb) != Some(expected_full_key) {
        assert!(
            Instant::now() < deadline,
            "等待 nb Full rev1 后台构网收割超时"
        );
        streamer.drain_ready_worker_results_into_pending();
        let mut step_emitted = Vec::new();
        let _ = streamer
            .dispatch_pending_into(&mut delivery_key::EventSink::Pending(&mut step_emitted));
        streamer.push_pending_events(&mut step_emitted);
        std::thread::sleep(Duration::from_millis(2));
    }

    // 核心断言 1：同 spec 异 field_mode（MacroShell -> Full）新载荷必须原地并回同一待发 MeshSwap，
    // 绝不得绕开栅栏发出独立 MeshReady(nb)。
    assert!(
        !streamer.pending_events.iter().any(|e| matches!(
            e,
            PendingEvent::Other(WorldEvent::MeshReady { coord, .. }) if *coord == nb
        )),
        "同 spec 下由 MacroShell 切为 Full 的后继回包严禁绕开未出屏 MeshSwap 发出独立 MeshReady(nb)"
    );
    let merged_meta_key = streamer
        .pending_events
        .iter()
        .find_map(|e| match e {
            PendingEvent::MeshSwap { rollback, .. } => rollback
                .install
                .iter()
                .find(|(c, _)| *c == nb)
                .map(|(_, m)| m.key),
            _ => None,
        })
        .expect("待发 MeshSwap 必须包含原地升级后的 nb 安装项");
    assert_eq!(
        merged_meta_key, expected_full_key,
        "待发 MeshSwap 中 nb 的 rollback meta.key 必须原地升级为新的完整 Full DeliveryKey"
    );

    // 4. 再次冻结生成/构网，远离 nb 侧冷编辑 far_cold_child 外邻界触发回滚，按顺序重放 poll 事件流。
    streamer.config.max_in_flight_gen = 0;
    streamer.config.max_in_flight_mesh = 0;
    assert!(!streamer.chunks.contains_key(&far_cold_child.coord));
    let far_orig = far_cold_child.coord.origin_voxel().unwrap();
    let far_border_voxel = WorldVoxel::new(
        far_orig[0]
            + if dir[0] > 0 {
                -1
            } else if dir[0] < 0 {
                32
            } else {
                16
            },
        far_orig[1]
            + if dir[1] > 0 {
                -1
            } else if dir[1] < 0 {
                32
            } else {
                24
            },
        far_orig[2]
            + if dir[2] > 0 {
                -1
            } else if dir[2] < 0 {
                32
            } else {
                16
            },
    );
    let _ = streamer
        .commit_vdb_edits(&[(far_border_voxel, brick_sample)])
        .unwrap();

    let mut frozen_ev = Vec::new();
    streamer.poll(&mut frozen_ev);
    apply_events(&frozen_ev, &mut client_live);

    // 核心断言 2：按顺序重放 poll 事件流后，客户端旧父 anc 仍在屏，且 nb 严格维持换挡前旧规格几何，
    // 绝不出现旧父保留而 nb 单边换面。
    assert!(
        client_live.contains_key(&anc),
        "回滚后客户端屏幕上旧父 anc 必须保持在屏"
    );
    let client_nb_during_freeze = client_live.get(&nb).expect("客户端必须仍持有 nb");
    assert_eq!(
        client_nb_during_freeze.vertices, old_nb_client_geom.vertices,
        "ADR-0006：旧父 anc 保留期间，客户端 nb 绝不得单边切换至新规格几何"
    );
    assert_eq!(client_nb_during_freeze.indices, old_nb_client_geom.indices);
    assert_eq!(streamer.delivered_node(anc), Some(anc_before_node));
    assert_eq!(streamer.delivered_spec(nb), Some(old_nb_spec));
    assert_eq!(
        streamer.staged_meshes.get(&nb).map(|s| s.key),
        Some(expected_full_key),
        "回滚后 nb 的最新 Full rev1 载荷必须安全暂存于 staged_meshes 等待原子重放"
    );
    streamer.assert_transition_index_consistent();

    // 5. 解冻收敛并顺序重放：anc 卸载与 nb(Full, new_nb_spec, rev1) 在同一原子 MeshSwap 中交付。
    streamer.set_in_flight_limits(16, 16);
    let final_ev = wait_idle(&mut streamer);
    apply_events(&final_ev, &mut client_live);
    assert!(!client_live.contains_key(&anc));
    let client_nb_final = client_live.get(&nb).expect("收敛后客户端必须持有 nb");

    let overlay_job = streamer
        .lod_overlay
        .prepare_lod_job(nb, streamer.storage.as_ref());
    assert!(overlay_job.is_some());
    let mut gs = WorldgenScratch::default();
    let mut ms = SurfaceScratch::default();
    let mut expected_nb = SurfaceGeometry::default();
    let faulted = LodOverlayJob::run_or_procedural(
        overlay_job,
        &generator,
        nb,
        &mut gs,
        &mut ms,
        new_nb_spec,
        &mut expected_nb,
    );
    assert!(faulted.is_empty());
    assert_eq!(client_nb_final.vertices, expected_nb.vertices);
    assert_eq!(client_nb_final.indices, expected_nb.indices);
    streamer.assert_transition_index_consistent();
}

#[test]
fn invalidated_cold_child_after_unload_and_reinstall_rolls_back_to_single_layer_cover() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };
    let generator = TerrainGenerator::new(TerrainConfig {
        caves: false,
        ..TerrainConfig::default()
    });
    let make_view = |cam_x: f32| {
        view_params_vh(
            [cam_x, 8.0, 8.0],
            [1.0, 0.0, 0.0],
            180.0,
            2,
            LodQuality::Medium,
            2,
        )
    };

    // 1. 探测 L1->L0 细化场景：找到非空父块 anc 与其在 pose_coarse 下未驻留 chunks/supply 的冷非空子块 cold_child。
    let mut probe =
        WorldStreamer::new(generator, StreamerConfig::default()).with_content(Arc::clone(&content));
    probe.update_view(make_view(8.0));
    let mut ev = wait_idle(&mut probe);

    let mut scenario = None;
    let mut prev_pos = 8.0_f32;
    for next_pos in [24.0_f32, 40.0, 56.0, 72.0] {
        let prev_cut = probe.lod_tree.desired().clone();
        let prev_chunks: HashSet<ChunkCoord> = probe.chunks.keys().copied().collect();
        let prev_supply: HashSet<ChunkCoord> = probe.l0_supply_chunks.keys().copied().collect();
        let prev_non_empty: HashSet<LodCoord> = prev_cut
            .iter()
            .copied()
            .filter(|&n| probe.delivered_non_empty(n))
            .collect();
        probe.update_view(make_view(next_pos));
        ev.clear();
        probe.wait_until_idle(&mut ev);
        'find_anc: for &anc in &prev_cut {
            if anc.level != 1 || probe.is_desired(anc) || !prev_non_empty.contains(&anc) {
                continue;
            }
            let children = anc.children();
            if !children.iter().all(|&c| probe.is_desired(c)) {
                continue;
            }
            if let Some(cold_child) = children.into_iter().find(|&c| {
                !prev_chunks.contains(&c.coord)
                    && !prev_supply.contains(&c.coord)
                    && probe
                        .shared_l0_geometry(c.coord)
                        .is_some_and(|g| !g.is_empty())
            }) {
                scenario = Some((prev_pos, next_pos, anc, cold_child));
                break 'find_anc;
            }
        }
        if scenario.is_some() {
            break;
        }
        prev_pos = next_pos;
    }
    let (pose_coarse, pose_fine, anc, cold_child) =
        scenario.expect("必须能找到带冷非空子块的 L1->L0 细化场景");
    let anc_children = anc.children();

    let fine_l0_geoms: HashMap<LodCoord, Arc<SurfaceGeometry>> = probe
        .lod_tree
        .desired()
        .iter()
        .copied()
        .filter(|lod| lod.level == 0)
        .filter_map(|c| {
            probe
                .shared_l0_geometry(c.coord)
                .map(|g| (c, Arc::clone(g)))
        })
        .collect();
    let fine_lod_geoms: Vec<(LodCoord, TransitionSpec, Arc<SurfaceGeometry>)> = probe
        .delivered_coarse_specs()
        .into_iter()
        .map(|(lod, spec)| {
            let mode = probe.desired_lod_field_mode(lod);
            let geom = probe
                .mesh_cache
                .get_in_mode(lod, spec, mode)
                .or_else(|| probe.mesh_cache.get(lod, spec))
                .unwrap_or_else(|| Arc::clone(&probe.empty_geometry));
            (lod, spec, geom)
        })
        .collect();

    // 2. 新流式器收敛至 pose_coarse 并重放至模拟客户端（此时客户端屏幕持有旧父 anc）。
    let old_cold_arc = Arc::clone(&fine_l0_geoms[&cold_child]);
    let mut streamer =
        WorldStreamer::new(generator, StreamerConfig::default()).with_content(Arc::clone(&content));
    streamer.update_view(make_view(pose_coarse));
    let mut client_live: HashMap<LodCoord, Arc<SurfaceGeometry>> = HashMap::new();
    let apply_events = |events: &[WorldEvent],
                        live: &mut HashMap<LodCoord, Arc<SurfaceGeometry>>| {
        for ev in events {
            match ev {
                WorldEvent::MeshReady { coord, geometry } => {
                    live.insert(*coord, Arc::clone(geometry));
                }
                WorldEvent::MeshUnloaded(coord) => {
                    live.remove(coord);
                }
                WorldEvent::MeshSwap(batch) => {
                    for u in &batch.unload {
                        live.remove(u);
                    }
                    for (c, g) in &batch.install {
                        live.insert(*c, Arc::clone(g));
                    }
                }
                _ => {}
            }
        }
    };
    let assert_single_layer_cover = |live: &HashMap<LodCoord, Arc<SurfaceGeometry>>,
                                     stage: &str| {
        let has_anc = live.contains_key(&anc);
        let child_count = anc_children.iter().filter(|c| live.contains_key(c)).count();
        assert!(
            (has_anc && child_count == 0) || (!has_anc && child_count == anc_children.len()),
            "ADR-0006 单层完整覆盖违背（{stage}）：has_anc={has_anc}, child_count={child_count}（只允许 P+0 或 0+8，严禁缺子白洞或 P+子块重叠）"
        );
    };
    let init_ev = wait_idle(&mut streamer);
    apply_events(&init_ev, &mut client_live);
    assert!(client_live.contains_key(&anc));
    assert_single_layer_cover(&client_live, "pose_coarse 初始态");
    assert!(streamer.pending_events.is_empty());

    // 3. 全程不 poll，冻结生成与构网，连续构造：
    //    (a) 细化 Swap #1（unload anc, install anc_children）
    //    (b) 移远至 pose_far 卸载全部子块（MeshUnloaded）
    //    (c) 缓存折返 pose_fine 独立重装全部子块（MeshReady）
    //    (d) 冷编辑 cold_child 邻界使其失效（冻结重算）
    let prime_fine_cache = |s: &mut WorldStreamer| {
        s.mesh_cache.clear();
        for (&c, g) in &fine_l0_geoms {
            if s.is_delivered(c) {
                continue;
            }
            let stamp = s.authoritative_complete_stamp(c.coord).unwrap();
            s.mesh_cache.insert_l0(c.coord, stamp, Arc::clone(g));
        }
        for (lod, spec, geom) in &fine_lod_geoms {
            if !s.is_delivered(*lod) || s.delivered_spec(*lod) != Some(*spec) {
                s.mesh_cache.insert(*lod, *spec, Arc::clone(geom));
            }
        }
    };
    streamer.config.max_in_flight_gen = 0;
    streamer.config.max_in_flight_mesh = 0;

    // (a) 细化 Swap #1
    prime_fine_cache(&mut streamer);
    streamer.update_view(make_view(pose_fine));
    let swap_idx = streamer
        .pending_events
        .iter()
        .position(|e| {
            e.as_mesh_swap().is_some_and(|b| {
                b.unload.contains(&anc) && b.install.iter().any(|(c, _)| *c == cold_child)
            })
        })
        .expect("步骤 (a)：必须产出卸载 anc 并安装 cold_child 的细化 MeshSwap");

    // (b) 移远卸载全部子块
    let pose_far = pose_fine + 512.0;
    streamer.update_view(make_view(pose_far));
    let unload_idx = streamer
        .pending_events
        .iter()
        .enumerate()
        .skip(swap_idx + 1)
        .find_map(|(i, e)| {
            matches!(e, PendingEvent::Other(WorldEvent::MeshUnloaded(c)) if *c == cold_child)
                .then_some(i)
        })
        .expect("步骤 (b)：移远必须在细化 Swap 之后产生 MeshUnloaded(cold_child)");

    // (c) 缓存折返重装全部子块
    prime_fine_cache(&mut streamer);
    streamer.update_view(make_view(pose_fine));
    let reinstall_idx = streamer
        .pending_events
        .iter()
        .enumerate()
        .skip(unload_idx + 1)
        .find_map(|(i, e)| {
            matches!(
                e,
                PendingEvent::Other(WorldEvent::MeshReady { coord, .. }) if *coord == cold_child
            )
            .then_some(i)
        })
        .expect("步骤 (c)：缓存折返必须在 MeshUnloaded 之后产生独立 MeshReady(cold_child)");
    assert!(swap_idx < unload_idx && unload_idx < reinstall_idx);

    // (d) 冻结重算下冷编辑 cold_child 朝向 anc 外部的邻界使其失效：
    //     在首次 poll 出屏前客户端仍持有 P，必须回滚卸载 P 的 Swap 并一并撤回后继折返子块重装，
    //     将未受影响的 7 个兄弟转存进 staged_meshes，绝不留下缺 cold_child 白洞或 P+子块重叠！
    assert!(!streamer.chunks.contains_key(&cold_child.coord));
    let cold_orig = cold_child.coord.origin_voxel().unwrap();
    let dx_out = if (cold_child.coord.x & 1) == 0 {
        -1
    } else {
        32
    };
    let border_voxel = WorldVoxel::new(cold_orig[0] + dx_out, cold_orig[1] + 24, cold_orig[2] + 16);
    let border_chunk = ChunkCoord::from_world_voxel(border_voxel.x, border_voxel.y, border_voxel.z);
    assert_ne!(border_chunk, cold_child.coord);
    assert!(
        !anc_children.contains(&LodCoord::l0(border_chunk)),
        "测试前置条件：编辑的外邻界块必须位于 anc 之外，仅使 cold_child 失效"
    );
    let _ = streamer
        .commit_vdb_edits(&[(border_voxel, brick_sample)])
        .unwrap();

    // 4. 按事件流顺序重放首次 poll 事件至模拟客户端：
    //    首次 poll 后必须严格保持 P+0 单层完整覆盖，且绝不发出或复用冷子 cold_child 的过期旧 Arc！
    let mut frozen_ev = Vec::new();
    streamer.poll(&mut frozen_ev);
    for ev in &frozen_ev {
        match ev {
            WorldEvent::MeshReady { coord, geometry } if *coord == cold_child => {
                assert!(
                    !Arc::ptr_eq(geometry, &old_cold_arc),
                    "冻结期间绝不得发出冷子 cold_child 的过期旧 Arc"
                );
            }
            WorldEvent::MeshSwap(batch) => {
                assert!(
                    !batch.unload.contains(&anc),
                    "cold_child 尚未补齐前绝不得卸载仍在屏保护覆盖的父块 anc"
                );
                assert!(
                    !batch
                        .install
                        .iter()
                        .any(|(c, g)| *c == cold_child && Arc::ptr_eq(g, &old_cold_arc)),
                    "绝不得在待发 MeshSwap 中复用冷子 cold_child 的过期旧 Arc"
                );
            }
            _ => {}
        }
    }
    apply_events(&frozen_ev, &mut client_live);
    assert_single_layer_cover(&client_live, "首次 poll 冻结回滚态");
    assert!(
        client_live.contains_key(&anc),
        "首次 poll 后客户端必须保持 P+0（旧父 anc 留在屏上避免缺 cold_child 白洞）"
    );
    assert!(
        anc_children.iter().all(|c| !client_live.contains_key(c)),
        "首次 poll 后所有折返兄弟子块必须已随 Swap 撤回，绝不与旧父 anc 重叠"
    );
    assert!(streamer.is_delivered(anc) && streamer.stale_delivered.contains(&anc));
    assert!(
        anc_children
            .iter()
            .filter(|&&c| c != cold_child)
            .all(|c| streamer.staged_meshes.contains_key(c)),
        "其余 7 个未受失效影响的折返兄弟必须安全转存进 staged_meshes 等待与 cold_child 原子放行"
    );
    assert!(!streamer.staged_meshes.contains_key(&cold_child));
    streamer.assert_transition_index_consistent();

    // 5. 解除冻结收敛并重放：cold_child 补齐新几何后随暂存的 7 个兄弟以单笔原子 MeshSwap 替换 anc（0+8），
    //    且最终 cold_child 绝不复用旧 Arc。
    streamer.set_in_flight_limits(16, 16);
    let final_ev = wait_idle(&mut streamer);
    assert!(
        final_ev.iter().any(|e| {
            matches!(
                e,
                WorldEvent::MeshSwap(b)
                    if b.unload.contains(&anc)
                        && anc_children.iter().all(|c| b.install.iter().any(|(ic, _)| ic == c))
            )
        }),
        "解冻补齐 cold_child 后必须以单笔原子 MeshSwap 同时卸载 anc 并安装全部 8 个子块"
    );
    for ev in &final_ev {
        apply_events(std::slice::from_ref(ev), &mut client_live);
        assert_single_layer_cover(&client_live, "解冻收敛逐事件重放");
    }
    assert!(!client_live.contains_key(&anc));
    assert!(anc_children.iter().all(|c| client_live.contains_key(c)));
    let final_cold_geom = client_live.get(&cold_child).unwrap();
    assert!(
        !Arc::ptr_eq(final_cold_geom, &old_cold_arc),
        "收敛后 cold_child 必须交付重算后的新几何，绝不复用冷编辑前的过期旧 Arc"
    );
    streamer.assert_transition_index_consistent();
}
