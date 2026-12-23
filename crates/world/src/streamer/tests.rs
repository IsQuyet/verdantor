use std::time::{Duration, Instant};

use super::*;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use mesher::{SurfaceGeometry, TransitionFace, TransitionSpec};
use voxel::{
    BlockId, CHUNK_EDGE, ChunkCoord, ChunkData, LocalPos, NaturalId, NaturalSample, RegionState,
    RegionSummary, UndoConflict, VoxelSample, WorldVoxel,
};

use super::transition::{opposite_face, transition_edge_bit};
use crate::worldgen::TerrainConfig;
use crate::{
    collision::aabb_overhang_chunk_bounds,
    content::ContentRegistry,
    edit,
    lighting::ChunkLightSummary,
    lod::{LOD_LEVEL_COUNT, LodCoord, MAX_LOD_LEVEL},
    lod_overlay::LodOverlayJob,
    lod_tree::{LodQuality, LodViewParams, TRANSITION_FACE_DIRS},
    storage::WorldStorage,
    worldgen::TerrainGenerator,
};

fn drive_with_timeout(streamer: &mut WorldStreamer, timeout: Duration) -> Vec<WorldEvent> {
    let mut events = Vec::new();
    let deadline = Instant::now() + timeout;
    while !streamer.is_idle() {
        assert!(Instant::now() < deadline, "流式调度未在超时时间内收敛");
        streamer.poll(&mut events);
        if !streamer.is_idle() {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    events
}

fn m1_config(max_in_flight: usize, unload_hysteresis: i64) -> StreamerConfig {
    StreamerConfig {
        max_in_flight_gen: max_in_flight,
        max_in_flight_mesh: max_in_flight,
        unload_hysteresis,
        max_lod: 0,
    }
}

#[test]
fn small_radius_streams_and_meshes_all_chunks_cleanly() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, m1_config(256, 2));
    streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);

    let events = drive_with_timeout(&mut streamer, Duration::from_secs(5));
    let stats = streamer.stats();
    assert_eq!(stats.loaded_chunks, 27);
    assert_eq!(stats.lod_chunks, [27, 0, 0, 0, 0]);
    assert_eq!(stats.pending_gen, 0);
    assert_eq!(stats.in_flight_gen, 0);
    assert_eq!(stats.pending_mesh, 0);
    assert_eq!(stats.in_flight_mesh, 0);

    let mut meshed = HashMap::new();
    for ev in events {
        match ev {
            WorldEvent::MeshReady { coord, geometry } => {
                assert_eq!(coord.level, 0);
                meshed.insert(coord.coord, geometry);
            }
            WorldEvent::MeshUnloaded(c) => panic!("未移动焦点不应卸载 {c:?}"),
            WorldEvent::MeshSwap(batch) => {
                assert!(batch.unload.is_empty(), "未移动焦点不应卸载");
                for (coord, geometry) in batch.install {
                    assert_eq!(coord.level, 0);
                    meshed.insert(coord.coord, geometry);
                }
            }
            WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
        }
    }
    assert_eq!(meshed.len(), 27);
    assert!(meshed.values().any(|g| !g.is_empty()));
}

#[test]
fn moving_focus_unloads_old_chunks_and_drops_stale_events() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, m1_config(8, 1));
    streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
    let _ = drive_with_timeout(&mut streamer, Duration::from_secs(5));
    let before_bytes = streamer.stats().total_chunk_bytes;
    assert_eq!(streamer.stats().loaded_chunks, 27);

    streamer.update_focus(ChunkCoord::new(100, 0, 0), 1);
    let events = drive_with_timeout(&mut streamer, Duration::from_secs(5));

    let mut unloaded = HashSet::new();
    let mut live_meshes = HashSet::new();
    for ev in events {
        match ev {
            WorldEvent::MeshUnloaded(c) => {
                unloaded.insert(c);
            }
            WorldEvent::MeshReady { coord, .. } => {
                assert!(!unloaded.contains(&coord), "不得投递已卸载区块 {coord:?}");
                live_meshes.insert(coord.coord);
            }
            WorldEvent::MeshSwap(batch) => {
                for (coord, _) in batch.install {
                    assert!(!unloaded.contains(&coord), "不得投递已卸载区块 {coord:?}");
                    live_meshes.insert(coord.coord);
                }
                for c in batch.unload {
                    unloaded.insert(c);
                }
            }
            WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
        }
    }
    assert_eq!(unloaded.len(), 27);
    assert_eq!(live_meshes.len(), 27);
    assert!(live_meshes.iter().all(|c| c.x >= 99 && c.x <= 101));

    let after = streamer.stats();
    assert_eq!(after.loaded_chunks, 27);
    assert!(after.total_chunk_bytes > 0 && before_bytes > 0);
}

#[test]
fn incremental_focus_steps_match_exact_loaded_and_meshed_sets() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    for hysteresis in [0, 1] {
        let mut streamer = WorldStreamer::new(generator, m1_config(16, hysteresis));
        let steps = [
            ChunkCoord::new(0, 0, 0),
            ChunkCoord::new(1, 0, 0),
            ChunkCoord::new(2, 0, -1),
            ChunkCoord::new(2, 1, -2),
            ChunkCoord::new(1, 0, -1),
        ];
        let mut active_meshes = HashSet::new();
        for center in steps {
            streamer.update_focus(center, 1);
            for ev in drive_with_timeout(&mut streamer, Duration::from_secs(5)) {
                match ev {
                    WorldEvent::MeshReady { coord, .. } => {
                        active_meshes.insert(coord.coord);
                    }
                    WorldEvent::MeshUnloaded(coord) => {
                        active_meshes.remove(&coord.coord);
                    }
                    WorldEvent::MeshSwap(batch) => {
                        for (coord, _) in batch.install {
                            active_meshes.insert(coord.coord);
                        }
                        for coord in batch.unload {
                            active_meshes.remove(&coord.coord);
                        }
                    }
                    WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
                }
            }
        }

        let last = *steps.last().unwrap();
        let unload_r = 1 + hysteresis;
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let coord = last.offset(dx, dy, dz).unwrap();
                    assert!(active_meshes.contains(&coord));
                    assert!(streamer.chunk(coord).is_some());
                }
            }
        }
        assert!(
            active_meshes
                .iter()
                .all(|&c| within_radius(last, unload_r, c))
        );
        assert!(
            streamer
                .chunks()
                .keys()
                .all(|&c| within_radius(last, unload_r, c))
        );
        if hysteresis == 0 {
            assert_eq!(active_meshes.len(), 27);
            assert_eq!(streamer.stats().loaded_chunks, 27);
        }
    }
}

#[test]
fn cascaded_focus_shift_performs_atomic_parent_child_swaps_with_no_overlap_or_holes() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(
        generator,
        StreamerConfig {
            max_in_flight_gen: 16,
            max_in_flight_mesh: 16,
            unload_hysteresis: 2,
            max_lod: MAX_LOD_LEVEL,
        },
    );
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

    let brick = crate::ContentRegistry::builtin_core()
        .block_id_by_name("core:brick")
        .unwrap();
    let place_out = streamer.edit_block(target, brick);
    assert_eq!(place_out.modified_voxels, 1);
    assert!(!place_out.updated_meshes.is_empty());

    let block_hit = streamer
        .collider()
        .raycast([ray_x, 24.0, ray_z], [0.0, -1.0, 0.0], 32.0)
        .expect("放置后应立即命中硬砖");
    assert!(block_hit.is_block);
    assert_eq!(block_hit.hit_voxel, target);
    assert!(block_hit.distance < before_place.distance);

    let remove_out = streamer.edit_block(target, edit::BLOCK_AIR);
    assert_eq!(remove_out.modified_voxels, 1);
    let after_remove = streamer
        .collider()
        .raycast([ray_x, 24.0, ray_z], [0.0, -1.0, 0.0], 32.0)
        .expect("拆除硬砖后应恢复命中下方自然地表");
    assert!(!after_remove.is_block);
    assert!((after_remove.distance - before_place.distance).abs() < 1e-4);

    // 2. 平滑球形挖坑后射线命中深度明显加深，且编辑更新仅通过 outcome.updated_meshes 单通道交付（poll 不重复发射 MeshReady）。
    let mut pre_drain = Vec::new();
    streamer.poll(&mut pre_drain);

    let carve_center = [
        first_hit.point_m[0],
        first_hit.point_m[1] - 0.5,
        first_hit.point_m[2],
    ];
    let carve_out = streamer.edit_natural_sphere(carve_center, 1.5, 255, NaturalId(0));
    assert!(carve_out.modified_voxels > 0);
    assert!(!carve_out.updated_meshes.is_empty());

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
            WorldEvent::MeshReady { coord, .. }
                if carve_out.updated_meshes.iter().any(|(c, _)| c == coord)
        )),
        "即时本地编辑网格只能通过 outcome.updated_meshes 单通道交付，poll() 不得重复发射 MeshReady"
    );
}

#[test]
fn immediate_edit_completing_refinement_delivers_single_channel_without_duplicate_mesh_ready() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer =
        WorldStreamer::new(generator, m1_config(16, 1)).with_content(Arc::clone(&content));

    let coarse_view = LodViewParams {
        camera_pos: [8.0, 16.0, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 45.0,
        max_lod: 1,
        quality: LodQuality::Low,
        root_radius: 2,
    };
    streamer.update_view(coarse_view);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);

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
            streamer.staged_meshes.insert(child, empty);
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
fn thread_budget_scales_without_oversubscription_across_topologies() {
    for &cpus in &[1_usize, 2, 4, 6, 8, 12, 16, 24, 32, 64] {
        let b = compute_thread_budget(cpus);
        assert!(b.bevy_io >= 1 && b.bevy_io <= 2);
        assert!(b.bevy_async_compute >= 1 && b.bevy_async_compute <= 3);
        assert!(b.bevy_compute >= 1 && b.bevy_compute <= 8);
        assert!(b.world_workers >= 1 && b.world_workers <= MAX_WORLD_WORKER_THREADS);
        if cpus >= 6 {
            let active_cpu_threads = 2 + b.bevy_async_compute + b.bevy_compute + b.world_workers;
            assert!(
                active_cpu_threads <= cpus,
                "cpus={cpus} 时活跃计算线程({active_cpu_threads})不得超额订阅"
            );
        }
    }
    assert_eq!(
        resolve_worker_threads(None, 16),
        compute_thread_budget(16).world_workers
    );
    assert_eq!(resolve_worker_threads(Some("6"), 16), 6);
    assert_eq!(
        resolve_worker_threads(Some("0"), 16),
        compute_thread_budget(16).world_workers
    );
}

#[test]
fn runtime_set_max_lod_transitions_cleanly_without_overlap_or_leaks() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(
        generator,
        StreamerConfig {
            max_in_flight_gen: 16,
            max_in_flight_mesh: 16,
            unload_hysteresis: 2,
            max_lod: MAX_LOD_LEVEL,
        },
    );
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
fn incremental_reconcile_ignores_360_rotation_and_matches_full_desired_on_move() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(
        generator,
        StreamerConfig {
            max_in_flight_gen: 16,
            max_in_flight_mesh: 16,
            unload_hysteresis: 2,
            max_lod: MAX_LOD_LEVEL,
        },
    );
    let mut view = LodViewParams {
        camera_pos: [8.0, 15.5, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: MAX_LOD_LEVEL,
        quality: LodQuality::Medium,
        root_radius: 2,
    };
    streamer.update_view(view);
    let mut live = HashSet::new();
    let mut ev = Vec::new();
    while !streamer.is_idle() {
        ev.clear();
        streamer.poll(&mut ev);
        for event in ev.drain(..) {
            match event {
                WorldEvent::MeshReady { coord, .. } => {
                    live.insert(coord);
                }
                WorldEvent::MeshUnloaded(coord) => {
                    assert!(live.remove(&coord));
                }
                WorldEvent::MeshSwap(batch) => {
                    for (coord, _) in batch.install {
                        live.insert(coord);
                    }
                    for coord in batch.unload {
                        assert!(live.remove(&coord));
                    }
                }
                WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
            }
        }
        if !streamer.is_idle() {
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    // 原地 360° 转动朝向不得产生任何流式任务或事件。
    for fwd in [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ] {
        view.camera_forward = fwd;
        streamer.update_view(view);
        assert!(streamer.is_idle());
    }

    // 连续位移增量协调，完成后已交付集合与 loaded L0 严格一致。
    for pos in [[32.0, 15.5, -24.0], [72.0, 22.0, -64.0], [16.0, 15.5, 8.0]] {
        view.camera_pos = pos;
        streamer.update_view(view);
        while !streamer.is_idle() {
            ev.clear();
            streamer.poll(&mut ev);
            for event in ev.drain(..) {
                match event {
                    WorldEvent::MeshReady { coord, .. } => {
                        live.insert(coord);
                    }
                    WorldEvent::MeshUnloaded(coord) => {
                        assert!(live.remove(&coord));
                    }
                    WorldEvent::MeshSwap(batch) => {
                        for (coord, _) in batch.install {
                            live.insert(coord);
                        }
                        for coord in batch.unload {
                            assert!(live.remove(&coord));
                        }
                    }
                    WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
                }
            }
            if !streamer.is_idle() {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        assert_eq!(live, *streamer.lod_tree.desired());
        assert_eq!(
            streamer.chunks().keys().copied().collect::<HashSet<_>>(),
            *streamer.lod_tree.desired_l0()
        );
        assert!(streamer.staged_meshes.is_empty());
        assert!(streamer.stale_delivered.is_empty());
    }
}

#[test]
fn placing_and_breaking_lantern_stone_updates_neighbor_light_tiles_without_remeshing_neighbor() {
    let content = ContentRegistry::builtin_core_arc();
    let lantern = content.block_id_by_name("core:lantern_stone").unwrap();
    let stone = content.block_id_by_name("core:stone").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer =
        WorldStreamer::new(generator, m1_config(0, 0)).with_content(Arc::clone(&content));
    streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);

    // 在 chunk (0, 1, 0) 靠近 +X 边界（vx=29，未触碰 +X 边界 31，仅光场跨块）放置灯笼石，
    // 应同帧产出邻块 (1, 1, 0) 的 RGB 光照切片更新，且不触发邻块几何重构网。
    let wall_pos = [32, 40, 16];
    let _ = streamer.edit_block(wall_pos, stone);
    let lantern_pos = [28, 40, 16];
    let place_out = streamer.edit_block(lantern_pos, lantern);
    let neighbor = ChunkCoord::new(1, 1, 0);

    assert!(
        !place_out
            .updated_meshes
            .iter()
            .any(|(lod, _)| *lod == LodCoord::l0(neighbor)),
        "纯光场跨块传播不得触发未改体素邻块的几何重构网"
    );
    assert!(
        place_out.updated_lights.iter().any(|t| t.coord == neighbor),
        "放置灯笼石应同帧产出邻块 (1, 1, 0) 的 GPU 光照切片更新"
    );
    assert!(
        streamer.light_sample_at(neighbor, [0, 4, 8]).unwrap()[0] > 0,
        "邻块 (1, 1, 0) 边界格点应获得非零暖光"
    );

    let (break_out, mined) = streamer.break_voxel(lantern_pos, &content);
    assert!(mined.is_some());
    assert!(
        break_out.updated_lights.iter().any(|t| t.coord == neighbor),
        "拆除灯笼石应同帧产出邻块光照归零切片"
    );
    let neighbor_cell = streamer.light_sample_at(neighbor, [0, 4, 8]).unwrap();
    assert_eq!(
        [neighbor_cell[0], neighbor_cell[1], neighbor_cell[2]],
        [0, 0, 0]
    );
}

#[test]
fn interactive_poll_respects_time_budget_and_emits_initial_light_tiles() {
    let content = ContentRegistry::builtin_core_arc();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer =
        WorldStreamer::new(generator, m1_config(8, 0)).with_content(Arc::clone(&content));
    for i in 0..20_i64 {
        let coord = ChunkCoord::new(i, 4, 0);
        let air = Arc::new(ChunkData::uniform(voxel::VoxelSample::AIR));
        let summary = ChunkLightSummary::extract(&air, &content);
        streamer.insert_chunk(coord, air);
        if streamer.light.upsert_summary(coord, summary) {
            streamer.pending_light_dirty.push(coord);
        }
    }
    assert_eq!(streamer.pending_light_dirty.len(), 20);
    assert_eq!(streamer.light.unpushed_tile_count(), 20);

    // 传入 0ns 墙钟预算：严格保证至少推进 1 微批（2 颗种子），且停止后剩余种子留待下帧。
    let mut ev = Vec::new();
    streamer.poll_with_budget(&mut ev, Some(Duration::ZERO));
    assert_eq!(
        streamer.pending_light_dirty.len(),
        20 - LIGHT_MICRO_BATCH_SEEDS
    );
    assert!(streamer.light.unpushed_tile_count() <= 20 - LIGHT_MICRO_BATCH_SEEDS);
    assert!(
        ev.iter()
            .filter(|e| matches!(e, WorldEvent::LightUpdated(_)))
            .count()
            >= LIGHT_MICRO_BATCH_SEEDS
    );
    assert!(!streamer.is_idle());

    // wait_until_idle 必须全量排空并清零待推送光照切片计数。
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.pending_light_dirty.is_empty());
    assert!(!streamer.light.has_unpushed_tiles());
    assert!(streamer.is_idle());
}

#[test]
fn decoupled_mesh_runs_without_waiting_for_light_and_uniform_empty_short_circuits() {
    let content = ContentRegistry::builtin_core_arc();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer =
        WorldStreamer::new(generator, m1_config(8, 0)).with_content(Arc::clone(&content));
    let origin = ChunkCoord::new(0, 8, 0);
    streamer.set_in_flight_limits(8, 0);
    streamer.update_focus(origin, 0);
    streamer.clear_pending_gen();
    streamer.in_flight_gen.clear();

    let air = Arc::new(ChunkData::uniform(voxel::VoxelSample::AIR));
    let summary = ChunkLightSummary::extract(&air, &content);
    streamer.insert_chunk(origin, air);
    assert!(streamer.light.upsert_summary(origin, summary));
    streamer.pending_light_dirty.push(origin);
    streamer.schedule_l0_mesh(origin, false);

    // 光照与几何已解耦：未算光时即可直接进入 ready_mesh，且全均匀空气块主线程 O(1) 短路不进 Rayon。
    assert!(streamer.ready_mesh.contains(&origin));
    streamer.set_in_flight_limits(8, 8);
    let mut ev = Vec::new();
    let _ = streamer.dispatch_pending(&mut ev);
    assert!(
        streamer.in_flight_mesh.is_empty(),
        "全均匀空块不得派发到 Rayon 线程池"
    );
    assert!(streamer.is_delivered(LodCoord::l0(origin)));
    assert!(
        ev.iter()
            .any(|e| matches!(e, WorldEvent::MeshReady { coord, geometry } if *coord == LodCoord::l0(origin) && geometry.is_empty()))
    );
}

#[test]
fn dirty_neighbor_during_in_flight_mesh_requeues_instead_of_dropping() {
    let content = ContentRegistry::builtin_core_arc();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer =
        WorldStreamer::new(generator, m1_config(8, 0)).with_content(Arc::clone(&content));
    let origin = ChunkCoord::new(0, 0, 0);
    streamer.update_focus(origin, 0);
    streamer.clear_pending_gen();
    streamer.in_flight_gen.clear();
    streamer.cancel_l0_mesh(origin);

    for dz in -1_i64..=1 {
        for dy in -1_i64..=1 {
            for dx in -1_i64..=1 {
                let nb = ChunkCoord::new(dx, dy, dz);
                let chunk = Arc::new(generator.generate_chunk(nb));
                if nb == origin {
                    let summary = ChunkLightSummary::extract(&chunk, &content);
                    streamer.insert_chunk(nb, chunk);
                    let _ = streamer.light.upsert_summary(nb, summary);
                    let _ = streamer.light.relight_dirty(&[nb]);
                } else {
                    streamer.l0_supply_chunks.insert(nb, chunk);
                }
            }
        }
    }

    // 模拟 origin 正在后台构网（携带旧输入版本），期间输入版本推进。
    let old_rev = streamer.surface_input_rev(origin);
    streamer.in_flight_mesh.insert(
        origin,
        InFlightL0Mesh {
            ticket: 42,
            input_rev: old_rev,
            fault_degraded: false,
            physics_producer: false,
        },
    );
    streamer.bump_surface_input_revs([origin]);

    // 过期构建完成包到达时必须由统一输入印记自动识别失效：丢弃旧几何并重新排入 ready_mesh。
    let mut ev = Vec::new();
    let _ = streamer.handle_done(
        WorkerDone::Mesh {
            coord: origin,
            ticket: 42,
            input_rev: old_rev,
            fault_degraded: false,
            geometry: None,
        },
        &mut ev,
    );
    assert!(ev.is_empty(), "过期印记的在途构网结果不得交付给渲染层");
    assert!(streamer.ready_mesh.contains(&origin));
}

#[test]
fn boundary_pacing_reuses_mesh_lru_with_zero_inflation_and_invalidates_on_edit() {
    let content = ContentRegistry::builtin_core_arc();
    let stone = content.block_id_by_name("core:stone").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer =
        WorldStreamer::new(generator, m1_config(1, 0)).with_content(Arc::clone(&content));
    let make_view = |x: f32| LodViewParams {
        camera_pos: [x, 12.0, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: 1,
        quality: LodQuality::Medium,
        root_radius: 2,
    };

    let mut ev = Vec::new();
    streamer.update_view(make_view(8.0));
    streamer.wait_until_idle(&mut ev);
    let baseline_l0 = streamer.delivered[0].clone();
    let baseline_l1 = streamer.delivered[1].clone();
    let mut live_arcs: HashMap<LodCoord, Arc<SurfaceGeometry>> = HashMap::new();
    for e in ev.drain(..) {
        match e {
            WorldEvent::MeshReady { coord, geometry } => {
                live_arcs.insert(coord, geometry);
            }
            WorldEvent::MeshUnloaded(coord) => {
                live_arcs.remove(&coord);
            }
            WorldEvent::MeshSwap(batch) => {
                for (coord, geometry) in batch.install {
                    live_arcs.insert(coord, geometry);
                }
                for coord in batch.unload {
                    live_arcs.remove(&coord);
                }
            }
            WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
        }
    }
    let baseline_arcs = live_arcs.clone();

    // 向 +X 走出 24m 使边缘 L0 合并为 L1，再退回原点：应直接命中 MeshLruCache 并复现原 Arc（0 膨胀）。
    streamer.update_view(make_view(32.0));
    streamer.wait_until_idle(&mut ev);
    ev.clear();
    let hits_before_return = streamer.mesh_cache.hits();
    streamer.update_view(make_view(8.0));
    streamer.wait_until_idle(&mut ev);

    assert_eq!(streamer.delivered[0], baseline_l0, "返回原点后 L0 不得膨胀");
    assert_eq!(streamer.delivered[1], baseline_l1, "返回原点后 L1 不得膨胀");
    assert!(
        streamer.mesh_cache.hits() > hits_before_return,
        "边界折返必须命中 CPU MeshLruCache"
    );
    let mut ptr_reused = 0_usize;
    for e in ev.drain(..) {
        match e {
            WorldEvent::MeshReady { coord, geometry } => {
                if let Some(orig) = baseline_arcs.get(&coord)
                    && !orig.is_empty()
                    && Arc::ptr_eq(orig, &geometry)
                {
                    ptr_reused += 1;
                }
            }
            WorldEvent::MeshSwap(batch) => {
                for (coord, geometry) in batch.install {
                    if let Some(orig) = baseline_arcs.get(&coord)
                        && !orig.is_empty()
                        && Arc::ptr_eq(orig, &geometry)
                    {
                        ptr_reused += 1;
                    }
                }
            }
            _ => {}
        }
    }
    assert!(
        ptr_reused > 0,
        "折返恢复的网格必须复用原 Arc<SurfaceGeometry> 以触发客户端 GPU 零上传恢复"
    );

    // 编辑原点区块后，缓存必须精确失效；走远再返回不得复现旧网格。
    let edit_coord = ChunkCoord::new(0, 0, 0);
    let pre_edit_arc = baseline_arcs
        .get(&LodCoord::l0(edit_coord))
        .cloned()
        .expect("原点 L0 应已交付");
    let edit_out = streamer.edit_block([4, 16, 4], stone);
    let expected_stamp = streamer.authoritative_complete_stamp(edit_coord).unwrap();
    assert!(
        streamer
            .mesh_cache
            .get_l0(edit_coord, expected_stamp)
            .is_none(),
        "编辑后受影响 L0 的缓存条目必须立刻失效"
    );
    let post_edit_arc = edit_out
        .updated_meshes
        .iter()
        .find(|(lod, _)| *lod == LodCoord::l0(edit_coord))
        .map(|(_, geom)| Arc::clone(geom))
        .expect("编辑后原点 L0 应有新几何");
    assert!(!Arc::ptr_eq(&pre_edit_arc, &post_edit_arc));
}

#[test]
fn shutdown_discard_stops_storage_writer_before_waiting_for_in_flight_tasks() {
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = TempDirGuard(std::env::temp_dir().join(format!(
        "verdantor_streamer_discard_{}_{nanos}",
        std::process::id()
    )));
    std::fs::create_dir_all(&dir.0).unwrap();

    let generator = TerrainGenerator::new(TerrainConfig::default());
    let storage = Arc::new(
        WorldStorage::create_new(&dir.0, crate::WorldMeta::with_seed(generator.config().seed))
            .unwrap(),
    );
    let mut streamer = WorldStreamer::with_storage(
        generator,
        StreamerConfig {
            max_in_flight_gen: 8,
            max_in_flight_mesh: 8,
            unload_hysteresis: 0,
            max_lod: 0,
        },
        Arc::clone(&storage),
    );
    streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);

    let stone = ContentRegistry::builtin_core()
        .block_id_by_name("core:stone")
        .unwrap();
    let held_done_tx = streamer.done_tx.clone();
    let out = streamer.edit_block([4, 16, 4], stone);
    assert_eq!(out.modified_voxels, 1);

    let handle = std::thread::spawn(move || streamer.shutdown_discard());

    // While `held_done_tx` keeps `teardown_channels_and_take_storage()` waiting on
    // in-flight Rayon tasks, `shutdown_discard` must have already stopped the storage
    // writer and discarded pending dirty chunks.
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    let mut writer_stopped = false;
    while std::time::Instant::now() < deadline {
        if storage.pending_dirty_count() == 0
            && storage
                .flush()
                .is_err_and(|e| e.kind() == std::io::ErrorKind::BrokenPipe)
        {
            writer_stopped = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(
        writer_stopped,
        "storage writer must stop before in-flight tasks drain"
    );
    assert!(
        !handle.is_finished(),
        "shutdown_discard should still be waiting on held_done_tx"
    );

    drop(held_done_tx);
    handle.join().unwrap();
    drop(storage);

    let reopened = WorldStorage::open_existing(&dir.0).unwrap();
    assert_eq!(reopened.saved_chunk_count(), 0);
    reopened.flush_and_shutdown().unwrap();
}

#[test]
fn faulted_chunk_does_not_fallback_to_procedural_and_blocks_edits_without_overwrite() {
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = TempDirGuard(std::env::temp_dir().join(format!(
        "verdantor_streamer_fault_{}_{nanos}",
        std::process::id()
    )));
    std::fs::create_dir_all(&dir.0).unwrap();

    let generator = TerrainGenerator::new(TerrainConfig::default());
    let bad_coord = ChunkCoord::new(1, 0, 0);
    let brick = ContentRegistry::builtin_core()
        .block_id_by_name("core:brick")
        .unwrap();
    let rock = ContentRegistry::builtin_core()
        .natural_id_by_name("core:rock")
        .unwrap();

    {
        let storage =
            WorldStorage::create_new(&dir.0, crate::WorldMeta::with_seed(generator.config().seed))
                .unwrap();
        let c = Arc::new(generator.generate_chunk(bad_coord));
        storage.mark_dirty(bad_coord, c);
        storage.flush_and_shutdown().unwrap();
    }
    crate::storage::inject_corrupt_chunk_record_for_test(
        &dir.0,
        bad_coord,
        b"VDCK_CORRUPT_IN_STREAMER",
    );

    let storage = Arc::new(WorldStorage::open_existing(&dir.0).unwrap());
    let mut streamer = WorldStreamer::with_storage(generator, m1_config(16, 0), storage);
    streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);

    assert!(streamer.is_chunk_faulted(bad_coord));
    assert!(
        streamer.chunk(bad_coord).is_none(),
        "故障块严禁回退插入程序化地形"
    );
    assert!(
        streamer
            .faulted_chunks()
            .iter()
            .any(|(c, _)| *c == bad_coord)
    );
    // 邻块必须继续正常加载构网，不能因故障邻块而死锁。
    assert!(streamer.chunk(ChunkCoord::new(0, 0, 0)).is_some());

    // 任何针对故障块或其交叉事务的编辑都必须干净失败且绝不覆写存储记录。
    let bad_origin = bad_coord.origin_voxel().unwrap();
    let bad_vox = [bad_origin[0] + 4, bad_origin[1] + 10, bad_origin[2] + 4];
    assert_eq!(streamer.edit_block(bad_vox, brick).modified_voxels, 0);
    assert_eq!(
        streamer.place_natural_voxel(bad_vox, rock).modified_voxels,
        0
    );
    let boundary_sphere_center = [
        bad_origin[0] as f32 * crate::VOXEL_SIZE_METERS,
        (bad_origin[1] + 10) as f32 * crate::VOXEL_SIZE_METERS,
        (bad_origin[2] + 10) as f32 * crate::VOXEL_SIZE_METERS,
    ];
    assert_eq!(
        streamer
            .edit_natural_sphere(boundary_sphere_center, 2.0, 255, NaturalId(0))
            .modified_voxels,
        0
    );

    streamer.shutdown().unwrap();

    let inspection = crate::storage::inspect_world_storage(&dir.0).unwrap();
    assert_eq!(inspection.corrupt_chunks.len(), 1);
    assert_eq!(inspection.corrupt_chunks[0].coord, bad_coord);
}

#[test]
fn cold_chunk_eviction_releases_resident_payload_and_reloads_from_redb() {
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = TempDirGuard(std::env::temp_dir().join(format!(
        "verdantor_cold_evict_{}_{nanos}",
        std::process::id()
    )));
    std::fs::create_dir_all(&dir.0).unwrap();

    let generator = TerrainGenerator::new(TerrainConfig::default());
    let storage = Arc::new(
        WorldStorage::create_new(&dir.0, crate::WorldMeta::with_seed(generator.config().seed))
            .unwrap(),
    );
    let mut streamer = WorldStreamer::with_storage(
        generator,
        StreamerConfig {
            max_in_flight_gen: 32,
            max_in_flight_mesh: 32,
            unload_hysteresis: 0,
            max_lod: 2,
        },
        Arc::clone(&storage),
    );

    streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);

    let brick = ContentRegistry::builtin_core()
        .block_id_by_name("core:brick")
        .unwrap();
    let hit = streamer
        .collider()
        .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
        .unwrap();
    let target = hit.place_voxel;
    let target_cc = ChunkCoord::from_world_voxel(target[0], target[1], target[2]);
    let target_lp = LocalPos::from_world_voxel(target[0], target[1], target[2]);
    assert_eq!(streamer.edit_block(target, brick).modified_voxels, 1);
    assert!(streamer.lod_overlay.cached_chunk_count() > 0);

    // 刷盘确认落盘，随后移出 L0 范围并触发远景 L1/L2 构网，验证冷块载荷从热内存彻底释放。
    streamer.flush_storage().unwrap();
    assert_eq!(storage.pending_dirty_count(), 0);
    streamer.update_focus(ChunkCoord::new(10, 0, 0), 1);
    streamer.wait_until_idle(&mut ev);

    assert!(streamer.chunk(target_cc).is_none());
    assert_eq!(storage.pending_dirty_count(), 0);
    assert_eq!(
        streamer.lod_overlay.cached_chunk_count(),
        0,
        "已落盘且卸载的冷块载荷必须从 LodOverlay 缓存释放"
    );
    assert!(storage.dirty_coords().contains(&target_cc));

    // 再移远使所有 L0 与之无关后返回原焦点，确认从 world.redb 无损重载。
    streamer.update_focus(ChunkCoord::new(80, 0, 0), 1);
    streamer.wait_until_idle(&mut ev);
    assert_eq!(streamer.lod_overlay.cached_chunk_count(), 0);

    streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
    streamer.wait_until_idle(&mut ev);
    let reloaded = streamer.chunk(target_cc).expect("返回原区域应从 redb 重载");
    assert_eq!(reloaded.get(target_lp.index()).block, brick);
}

#[test]
fn distant_lod_fault_propagates_to_l0_approach_without_stalling_neighbors() {
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = TempDirGuard(std::env::temp_dir().join(format!(
        "verdantor_lod_fault_l0_{}_{nanos}",
        std::process::id()
    )));
    std::fs::create_dir_all(&dir.0).unwrap();

    let generator = TerrainGenerator::new(TerrainConfig::default());
    let bad_coord = ChunkCoord::new(1, 0, 0);
    let brick = ContentRegistry::builtin_core()
        .block_id_by_name("core:brick")
        .unwrap();
    {
        let storage =
            WorldStorage::create_new(&dir.0, crate::WorldMeta::with_seed(generator.config().seed))
                .unwrap();
        storage.mark_dirty(bad_coord, Arc::new(generator.generate_chunk(bad_coord)));
        storage.flush_and_shutdown().unwrap();
    }
    crate::storage::inject_corrupt_chunk_record_for_test(
        &dir.0,
        bad_coord,
        b"VDCK_DISTANT_LOD_FAULT",
    );

    let storage = Arc::new(WorldStorage::open_existing(&dir.0).unwrap());
    let mut streamer = WorldStreamer::with_storage(
        generator,
        StreamerConfig {
            max_in_flight_gen: 16,
            max_in_flight_mesh: 16,
            unload_hysteresis: 0,
            max_lod: 2,
        },
        storage,
    );

    // 1. 先停留在远景（bad_coord 在 L1/L2 覆盖内、不在 L0 内）：LodOverlay 访问坏块，绝不伪造程序化远景进 mesh_cache。
    let mut ev = Vec::new();
    streamer.update_focus(ChunkCoord::new(11, 0, 0), 2);
    streamer.wait_until_idle(&mut ev);
    assert!(!streamer.lod_tree.contains_l0(bad_coord));
    assert!(streamer.is_chunk_faulted(bad_coord));
    let affected_l1 = LodCoord::l0(bad_coord).parent();
    assert!(
        streamer
            .mesh_cache
            .get(affected_l1, streamer.lod_tree.transition_spec(affected_l1))
            .is_none(),
        "含故障块的 LOD 节点不得把程序化假网格写入 mesh_cache"
    );

    // 2. 走近进入 L0 范围：邻块必须正常构网收敛（不卡在 needs_mesh），坏块不回退也不允许编辑覆写。
    ev.clear();
    streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.chunk(bad_coord).is_none());
    assert!(streamer.chunk(ChunkCoord::new(0, 0, 0)).is_some());
    assert!(streamer.is_delivered(LodCoord::l0(ChunkCoord::new(0, 0, 0))));
    assert!(streamer.needs_mesh.is_empty());

    let bad_origin = bad_coord.origin_voxel().unwrap();
    assert_eq!(
        streamer
            .edit_block(
                [bad_origin[0] + 2, bad_origin[1] + 8, bad_origin[2] + 2],
                brick
            )
            .modified_voxels,
        0
    );
    streamer.shutdown().unwrap();
}

#[test]
fn sync_edit_preempting_in_flight_fault_chunk_wakes_waiting_neighbors_and_converges() {
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = TempDirGuard(std::env::temp_dir().join(format!(
        "verdantor_sync_preempt_fault_{}_{nanos}",
        std::process::id()
    )));
    std::fs::create_dir_all(&dir.0).unwrap();

    let generator = TerrainGenerator::new(TerrainConfig::default());
    let good_coord = ChunkCoord::new(0, 0, 0);
    let bad_coord = ChunkCoord::new(1, 0, 0);
    let brick = ContentRegistry::builtin_core()
        .block_id_by_name("core:brick")
        .unwrap();
    {
        let storage =
            WorldStorage::create_new(&dir.0, crate::WorldMeta::with_seed(generator.config().seed))
                .unwrap();
        storage.mark_dirty(bad_coord, Arc::new(generator.generate_chunk(bad_coord)));
        storage.flush_and_shutdown().unwrap();
    }
    crate::storage::inject_corrupt_chunk_record_for_test(
        &dir.0,
        bad_coord,
        b"VDCK_SYNC_PREEMPT_FAULT",
    );

    let storage = Arc::new(WorldStorage::open_existing(&dir.0).unwrap());
    let mut streamer = WorldStreamer::with_storage(generator, m1_config(1, 0), storage);
    streamer.update_focus(good_coord, 1);
    streamer.clear_pending_gen();
    streamer.in_flight_gen.clear();
    for c in streamer.l0_mesh_closures.clone() {
        streamer.cancel_l0_mesh(c);
    }

    for dz in -1_i64..=1 {
        for dy in -1_i64..=1 {
            for dx in -1_i64..=1 {
                let nb = ChunkCoord::new(dx, dy, dz);
                if nb == bad_coord {
                    continue;
                }
                streamer.insert_chunk(nb, Arc::new(generator.generate_chunk(nb)));
            }
        }
    }
    // 模拟 bad_coord 正在后台加载、邻块 good_coord 因等待它而停留在 needs_mesh。
    streamer.in_flight_gen.insert(bad_coord, 999);
    streamer.schedule_l0_mesh(good_coord, false);
    assert!(streamer.needs_mesh.contains(&good_coord));
    assert!(!streamer.ready_mesh.contains(&good_coord));

    // 同步编辑抢占坏块：ensure_l0_chunk 必须通知等待邻块立刻重算就绪并进入 ready_mesh。
    let bad_origin = bad_coord.origin_voxel().unwrap();
    let outcome = streamer.edit_block(
        [bad_origin[0] + 2, bad_origin[1] + 8, bad_origin[2] + 2],
        brick,
    );
    assert_eq!(outcome.modified_voxels, 0);
    assert!(streamer.is_chunk_faulted(bad_coord));
    assert!(!streamer.in_flight_gen.contains_key(&bad_coord));
    assert!(!streamer.needs_mesh.contains(&good_coord));
    assert!(streamer.ready_mesh.contains(&good_coord));

    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.needs_mesh.is_empty());
    assert!(streamer.is_delivered(LodCoord::l0(good_coord)));
    streamer.shutdown().unwrap();
}

#[test]
fn local_collision_readiness_ignores_distant_backlog_and_blocks_on_local_remesh_or_fault() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(
        generator,
        StreamerConfig {
            max_in_flight_gen: 8,
            max_in_flight_mesh: 8,
            unload_hysteresis: 0,
            max_lod: MAX_LOD_LEVEL,
        },
    );
    let view = LodViewParams {
        camera_pos: [8.0, 12.0, 8.0],
        camera_forward: [0.0, 1.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: MAX_LOD_LEVEL,
        quality: LodQuality::Medium,
        root_radius: 8,
    };
    streamer.update_view(view);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);

    let local_min = [7.0, 1.0, 7.0];
    let local_max = [9.0, 4.0, 9.0];
    assert!(streamer.is_aabb_collision_ready(local_min, local_max));

    // 1. 远处积压大量在途与待流式任务时，局部碰撞就绪判定必须立即放行（零全局阻塞）。
    for i in 10..260_i64 {
        let far = ChunkCoord::new(i, 0, i);
        streamer
            .pending_gen
            .push((false, 1_000_000 + i128::from(i), far));
        streamer.pending_gen_set.insert(far);
        streamer.in_flight_gen.insert(far, 10_000 + i as u64);
        streamer
            .pending_lod
            .push((1_000_000, LodCoord::new(2, ChunkCoord::new(i, 0, 0))));
    }
    assert!(!streamer.is_idle());
    assert!(
        streamer.is_aabb_collision_ready(local_min, local_max),
        "远处存在大量流式积压时，局部碰撞就绪不得被阻塞"
    );

    // 2. 局部块进入构网/重算中时必须暂缓，完成后立即恢复就绪。
    let local_coord = ChunkCoord::new(0, 0, 0);
    let local_rev = streamer.surface_input_rev(local_coord);
    streamer.in_flight_mesh.insert(
        local_coord,
        InFlightL0Mesh {
            ticket: 99_999,
            input_rev: local_rev,
            fault_degraded: false,
            physics_producer: false,
        },
    );
    assert!(
        !streamer.is_aabb_collision_ready(local_min, local_max),
        "局部块在途重构网期间必须暂缓"
    );
    streamer.in_flight_mesh.remove(&local_coord);
    assert!(streamer.is_aabb_collision_ready(local_min, local_max));

    // 3. 局部块发生故障时，绝不能当作安全空空气通行。
    streamer
        .faulted_chunks
        .insert(local_coord, "injected read fault".to_owned());
    assert!(
        !streamer.is_aabb_collision_ready(local_min, local_max),
        "局部故障块不得被误判为可安全通行的碰撞空气"
    );
}

#[test]
fn open_air_above_terrain_band_is_ready_once_covering_sky_node_is_delivered() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, StreamerConfig::default());
    let view = LodViewParams {
        camera_pos: [8.0, 300.0, 8.0],
        camera_forward: [0.0, -1.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: MAX_LOD_LEVEL,
        quality: LodQuality::Medium,
        root_radius: 4,
    };
    streamer.update_view(view);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);

    assert!(
        streamer.is_aabb_collision_ready([7.4, 297.0, 7.4], [8.6, 301.8, 8.6]),
        "高空纯空气区域在对应粗节点交付且无脏块/故障后应判定就绪，允许正常下落"
    );
}

#[test]
fn high_plateau_above_default_terrain_band_never_false_positives_as_open_sky() {
    let generator = TerrainGenerator::new(TerrainConfig {
        base_height: 600,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    assert!(
        !generator.is_chunk_uniform_sky(ChunkCoord::new(0, 18, 0)),
        "base_height=600 (300m) 实心高地不得被生成器误判为纯空天"
    );
    let mut streamer = WorldStreamer::new(generator, StreamerConfig::default());
    // 1. 相机位于高空 y=600m 俯瞰 300m 高地：高地仍处于粗节点覆盖下，绝不得误判为空域放行穿地。
    streamer.update_view(LodViewParams {
        camera_pos: [8.0, 600.0, 8.0],
        camera_forward: [0.0, -1.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: MAX_LOD_LEVEL,
        quality: LodQuality::Medium,
        root_radius: 4,
    });
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);
    assert!(
        !streamer.is_aabb_collision_ready([7.4, 298.0, 7.4], [8.6, 301.8, 8.6]),
        "base_height=600 (300m) 实心高地处于粗节点时绝不得误判为空域放行穿地"
    );

    // 2. 移除 O1 硬编码海拔带后，相机落到 300m 高地表面时必须正常细化为 L0 并构建真实碰撞几何，
    //    而远处仍由粗节点覆盖的高地区域依旧严格返回未就绪（不误判为空域）。
    ev.clear();
    streamer.update_view(LodViewParams {
        camera_pos: [8.0, 300.0, 8.0],
        camera_forward: [0.0, -1.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: MAX_LOD_LEVEL,
        quality: LodQuality::Medium,
        root_radius: 4,
    });
    streamer.wait_until_idle(&mut ev);
    assert!(
        streamer.collider().contains(ChunkCoord::new(0, 18, 0)),
        "300m 高地表面应正常细化为 L0 并生成真实碰撞体"
    );
    assert!(
        !streamer.is_aabb_collision_ready([399.4, 298.0, 7.4], [400.6, 301.8, 8.6]),
        "远处粗节点覆盖的 300m 高地仍绝不得误判为空域放行穿地"
    );
}

#[test]
fn streamer_o1_sky_island_at_4000m_and_deep_mine_at_minus_1000m() {
    let brick = ContentRegistry::builtin_core()
        .block_id_by_name("core:brick")
        .unwrap();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, StreamerConfig::default());

    // 1. 浮空岛 y = +4,000m (cy = 250): 垂直根栈不得向 0m 地表膨胀，且可直接就地建造并生成碰撞体。
    let sky_view = LodViewParams {
        camera_pos: [8.0, 4_000.0, 8.0],
        camera_forward: [0.0, -1.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: MAX_LOD_LEVEL,
        quality: LodQuality::Medium,
        root_radius: 4,
    };
    streamer.update_view(sky_view);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);
    let (sky_ry_min, sky_ry_max) = streamer.lod_tree.root_y_span().unwrap();
    assert!(
        sky_ry_max - sky_ry_min < 2,
        "+4000m 浮空岛垂直根栈应仅 1-2 层，实得 {sky_ry_min}..={sky_ry_max}"
    );
    let sky_chunk = ChunkCoord::new(0, 250, 0);
    let sky_origin = sky_chunk.origin_voxel().unwrap();
    let sky_edit = streamer.edit_block(
        [sky_origin[0] + 4, sky_origin[1] + 4, sky_origin[2] + 4],
        brick,
    );
    assert_eq!(sky_edit.modified_voxels, 1);
    assert!(streamer.collider().contains(sky_chunk));

    // 2. 深地矿洞 y = -1,000m (cy = -63): 同样可直接就地建造/挖掘并保持紧凑垂直根栈。
    let deep_view = LodViewParams {
        camera_pos: [8.0, -1_000.0, 8.0],
        root_radius: 2,
        ..sky_view
    };
    ev.clear();
    streamer.update_view(deep_view);
    streamer.wait_until_idle(&mut ev);
    let (deep_ry_min, deep_ry_max) = streamer.lod_tree.root_y_span().unwrap();
    assert!(
        deep_ry_max - deep_ry_min < 2,
        "-1000m 深地垂直根栈应仅 1-2 层，实得 {deep_ry_min}..={deep_ry_max}"
    );
    let deep_chunk = ChunkCoord::new(0, -63, 0);
    let deep_origin = deep_chunk.origin_voxel().unwrap();
    let deep_edit = streamer.edit_block(
        [deep_origin[0] + 4, deep_origin[1] + 4, deep_origin[2] + 4],
        brick,
    );
    assert_eq!(deep_edit.modified_voxels, 1);
    assert!(streamer.collider().contains(deep_chunk));
}

#[test]
fn sync_edit_clears_in_flight_mesh_without_permanent_stall() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, StreamerConfig::default());
    streamer.update_view(LodViewParams {
        camera_pos: [8.0, 16.0, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: MAX_LOD_LEVEL,
        quality: LodQuality::Medium,
        root_radius: 2,
    });
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);

    let coord = ChunkCoord::new(0, 0, 0);
    let stale_rev = streamer.surface_input_rev(coord);
    streamer.in_flight_mesh.insert(
        coord,
        InFlightL0Mesh {
            ticket: 77_777,
            input_rev: stale_rev,
            fault_degraded: false,
            physics_producer: false,
        },
    );
    assert!(!streamer.is_aabb_collision_ready([7.5, 1.0, 7.5], [8.5, 12.0, 8.5]));

    let origin = coord.origin_voxel().unwrap();
    let out = streamer.edit_block([origin[0] + 8, origin[1] + 8, origin[2] + 8], BlockId(1));
    assert!(out.modified_voxels > 0);
    assert!(
        !streamer.in_flight_mesh.contains_key(&coord),
        "同步编辑必须取消旧在途构网任务"
    );
    assert!(
        streamer.is_aabb_collision_ready([7.5, 1.0, 7.5], [8.5, 12.0, 8.5]),
        "同步编辑完成后局部碰撞必须立刻恢复就绪"
    );

    // 模拟失效票据的旧后台构网包延迟返回：不得重新阻塞就绪状态。
    let _ = streamer.handle_done(
        WorkerDone::Mesh {
            coord,
            ticket: 77_777,
            input_rev: stale_rev,
            fault_degraded: false,
            geometry: None,
        },
        &mut ev,
    );
    assert!(streamer.is_aabb_collision_ready([7.5, 1.0, 7.5], [8.5, 12.0, 8.5]));
}

#[test]
fn staged_l0_refinement_shares_collider_immediately_without_premature_render_swap() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(
        generator,
        StreamerConfig {
            max_in_flight_gen: 64,
            max_in_flight_mesh: 64,
            unload_hysteresis: 0,
            max_lod: MAX_LOD_LEVEL,
        },
    );
    // 1. 先停在远景让粗祖先 L4(0, 0, 0) [0..256m] 交付（d=1144m => SSE≈6.07 < 7.0 保持 L4）。
    streamer.update_view(LodViewParams {
        camera_pos: [1400.0, 16.0, 8.0],
        camera_forward: [-1.0, 0.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: MAX_LOD_LEVEL,
        quality: LodQuality::Medium,
        root_radius: 8,
    });
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);
    let l4_anc = LodCoord::new(4, ChunkCoord::new(0, 0, 0));
    assert!(streamer.is_delivered(l4_anc));

    // 2. 切回 [8, 16, 8] 触发 L4 -> L0 细化，但限制只推进近处少数块且让远处兄弟块仍未生成。
    streamer.set_in_flight_limits(16, 16);
    streamer.update_view(LodViewParams {
        camera_pos: [8.0, 16.0, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: MAX_LOD_LEVEL,
        quality: LodQuality::Medium,
        root_radius: 6,
    });

    let local_coord = ChunkCoord::new(0, 0, 0);
    let local_l0 = LodCoord::l0(local_coord);
    let mut staged_events = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(10);
    while !streamer.staged_meshes.contains_key(&local_l0) && !streamer.is_delivered(local_l0) {
        assert!(Instant::now() < deadline, "近处 L0 未能完成构网");
        streamer.poll(&mut staged_events);
        std::thread::sleep(Duration::from_millis(1));
    }

    // 若祖先仍在等待远处子孙未释放，局部 L0 应停留在 staged_meshes 而非 delivered[0]，
    // 但碰撞器与局部碰撞就绪判定必须已经生效。
    assert!(
        !streamer.pending_gen.is_empty() || !streamer.in_flight_gen.is_empty(),
        "测试场景需保持远处子孙未全部就绪以观察暂存态"
    );
    assert!(streamer.staged_meshes.contains_key(&local_l0));
    assert!(streamer.is_delivered(l4_anc));
    assert!(!streamer.is_delivered(local_l0));
    assert!(
        !staged_events
            .iter()
            .any(|e| matches!(e, WorldEvent::MeshReady { coord, .. } if *coord == local_l0)),
        "渲染层不得在祖先释放前提前派发 L0 MeshReady 造成父子重叠"
    );
    assert!(
        streamer.collider().contains(local_coord),
        "暂存态 L0 必须立即共享 Arc<SurfaceGeometry> 给碰撞器"
    );
    assert!(
        streamer.is_aabb_collision_ready([7.5, 1.0, 7.5], [8.5, 12.0, 8.5]),
        "脚下 L0 已构网暂存时局部碰撞必须立即就绪"
    );

    // 3. 若暂存态 L0 在祖先释放前被移出期望集卸载，必须同步清理对应碰撞体。
    streamer.update_view(LodViewParams {
        camera_pos: [1400.0, 16.0, 8.0],
        camera_forward: [-1.0, 0.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: MAX_LOD_LEVEL,
        quality: LodQuality::Medium,
        root_radius: 8,
    });
    assert!(!streamer.staged_meshes.contains_key(&local_l0));
    assert!(!streamer.collider().contains(local_coord));
}

#[test]
fn high_speed_fall_slope_slide_intercepts_faulted_neighbor_via_sweep_aabb() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, StreamerConfig::default());
    streamer.update_view(LodViewParams {
        camera_pos: [15.2, 6.0, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: MAX_LOD_LEVEL,
        quality: LodQuality::Medium,
        root_radius: 2,
    });
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);

    // 将邻块 (1, 0, 0) 标记为故障块前，(0, 0, 0) 完整健康就绪；
    // 邻块故障后 (0, 0, 0) 因无法获取完整 27 邻域必须显式暴露为 Faulted，绝不伪装正常 Loading。
    assert!(streamer.is_chunk_collision_ready(ChunkCoord::new(0, 0, 0)));
    let fault_nb = ChunkCoord::new(1, 0, 0);
    streamer
        .faulted_chunks
        .insert(fault_nb, "fault neighbor".to_owned());
    assert_eq!(
        streamer.chunk_collision_readiness(ChunkCoord::new(0, 0, 0)),
        AabbCollisionReadiness::Faulted
    );

    // 角色位于 x=15.2m，以 45 m/s 纯垂直下落（dt=0.05），若命中法线 (0.8, 0.6, 0) 陡坡可切向滑入邻块 x>16.0m；
    // character_sweep_aabb 必须严格包络故障邻块并由 is_aabb_collision_ready 拦截移动。
    let state = crate::character::CharacterState {
        feet_pos: [15.2, 6.0, 8.0],
        velocity: [0.0, -45.0, 0.0],
        grounded: false,
        ground_normal: [0.0, 1.0, 0.0],
    };
    let (smin, smax) = crate::character::character_sweep_aabb(
        &state,
        crate::character::CharacterInput::default(),
        0.05,
    );
    assert!(smax[0] > 16.0);
    assert_eq!(
        streamer.aabb_collision_readiness(smin, smax),
        AabbCollisionReadiness::Faulted,
        "高速下落可能切向侧滑进入故障邻块时，局部碰撞就绪必须立即报告 Faulted"
    );
    assert!(
        !streamer.is_aabb_collision_ready(smin, smax),
        "高速下落可能切向侧滑进入故障邻块时，局部碰撞就绪必须拦截移动"
    );
}

#[test]
fn aabb_collision_readiness_distinguishes_ready_loading_and_faulted_with_fault_precedence() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, StreamerConfig::default());
    let cross_min = [15.0, 4.0, 7.5];
    let cross_max = [17.0, 6.0, 8.5];
    assert_eq!(
        streamer.aabb_collision_readiness(cross_min, cross_max),
        AabbCollisionReadiness::Loading,
        "首次 update_view 前必须处于 Loading"
    );

    streamer.update_view(LodViewParams {
        camera_pos: [16.0, 8.0, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: MAX_LOD_LEVEL,
        quality: LodQuality::Medium,
        root_radius: 2,
    });
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);

    let left = ChunkCoord::new(0, 0, 0);
    let right = ChunkCoord::new(1, 0, 0);
    assert_eq!(
        streamer.aabb_collision_readiness(cross_min, cross_max),
        AabbCollisionReadiness::Ready
    );
    assert!(streamer.is_aabb_collision_ready(cross_min, cross_max));

    // 仅左块处于构网中：报告 Loading。
    let left_rev = streamer.surface_input_rev(left);
    streamer.in_flight_mesh.insert(
        left,
        InFlightL0Mesh {
            ticket: 11,
            input_rev: left_rev,
            fault_degraded: false,
            physics_producer: false,
        },
    );
    assert_eq!(
        streamer.aabb_collision_readiness(cross_min, cross_max),
        AabbCollisionReadiness::Loading
    );
    assert!(!streamer.is_aabb_collision_ready(cross_min, cross_max));

    // 左块仍在 Loading 且右块为 Faulted：故障优先级高于正常加载，绝不被提前的 Loading 掩盖。
    streamer
        .faulted_chunks
        .insert(right, "corrupt right chunk".to_owned());
    assert_eq!(
        streamer.aabb_collision_readiness(cross_min, cross_max),
        AabbCollisionReadiness::Faulted
    );
    assert!(!streamer.is_aabb_collision_ready(cross_min, cross_max));

    // 反转顺序（左块 Faulted、右块 Loading）：同样返回 Faulted。
    streamer.faulted_chunks.remove(&right);
    streamer.in_flight_mesh.remove(&left);
    let right_rev = streamer.surface_input_rev(right);
    streamer.in_flight_mesh.insert(
        right,
        InFlightL0Mesh {
            ticket: 12,
            input_rev: right_rev,
            fault_degraded: false,
            physics_producer: false,
        },
    );
    streamer
        .faulted_chunks
        .insert(left, "corrupt left chunk".to_owned());
    assert_eq!(
        streamer.aabb_collision_readiness(cross_min, cross_max),
        AabbCollisionReadiness::Faulted
    );
}

#[test]
fn aabb_collision_readiness_reports_storage_fault_before_view_and_over_loading() {
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = TempDirGuard(std::env::temp_dir().join(format!(
        "verdantor_aabb_fault_readiness_{}_{nanos}",
        std::process::id()
    )));
    std::fs::create_dir_all(&dir.0).unwrap();

    let generator = TerrainGenerator::new(TerrainConfig::default());
    let bad_coord = ChunkCoord::new(1, 0, 0);
    {
        let storage =
            WorldStorage::create_new(&dir.0, crate::WorldMeta::with_seed(generator.config().seed))
                .unwrap();
        let c = Arc::new(generator.generate_chunk(bad_coord));
        storage.mark_dirty(bad_coord, c);
        storage.flush_and_shutdown().unwrap();
    }
    crate::storage::inject_corrupt_chunk_record_for_test(
        &dir.0,
        bad_coord,
        b"VDCK_CORRUPT_AABB_PRE_VIEW",
    );

    let storage = Arc::new(WorldStorage::open_existing(&dir.0).unwrap());
    assert!(
        storage.load_chunk(bad_coord).is_err(),
        "损坏区块记录读取必须失败并登记为存储故障块"
    );
    assert!(storage.is_chunk_faulted(bad_coord));

    let mut streamer = WorldStreamer::with_storage(generator, StreamerConfig::default(), storage);
    assert!(streamer.view.is_none());

    // 非有限坐标维持 Loading，不越界扫描。
    assert_eq!(
        streamer.aabb_collision_readiness([f32::NAN, 0.0, 0.0], [1.0, 1.0, 1.0]),
        AabbCollisionReadiness::Loading
    );
    assert_eq!(
        streamer.aabb_collision_readiness([0.0, 0.0, 0.0], [f32::INFINITY, 1.0, 1.0]),
        AabbCollisionReadiness::Loading
    );

    // view.is_none() 时，仅覆盖健康块的有限包围盒返回 Loading；覆盖已故障块的包围盒必须与单块查询一致返回 Faulted。
    // 选择与 bad_coord=(1,0,0) 无邻接的 (-1,0,0) 作为完整健康对比区；(0,0,0) 因邻接故障块而邻域不完整。
    let clean_min = [-12.0, 4.0, 7.5];
    let clean_max = [-10.0, 6.0, 8.5];
    let adjacent_min = [4.0, 4.0, 7.5];
    let adjacent_max = [6.0, 6.0, 8.5];
    let cross_min = [15.0, 4.0, 7.5];
    let cross_max = [17.0, 6.0, 8.5];
    assert_eq!(
        streamer.aabb_collision_readiness(clean_min, clean_max),
        AabbCollisionReadiness::Loading
    );
    assert_eq!(
        streamer.chunk_collision_readiness(bad_coord),
        AabbCollisionReadiness::Faulted
    );
    assert_eq!(
        streamer.aabb_collision_readiness(cross_min, cross_max),
        AabbCollisionReadiness::Faulted,
        "view.is_none() 不得掩盖存储层已标记的故障块"
    );

    // 建立视锥但尚未就绪（左块处于正常 Loading）：跨界包围盒仍以 Faulted 优先。
    streamer.set_in_flight_limits(1, 0);
    streamer.update_view(LodViewParams {
        camera_pos: [-8.0, 8.0, 8.0],
        camera_forward: [1.0, 0.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: MAX_LOD_LEVEL,
        quality: LodQuality::Medium,
        root_radius: 3,
    });
    assert_eq!(
        streamer.aabb_collision_readiness(clean_min, clean_max),
        AabbCollisionReadiness::Loading
    );
    assert_eq!(
        streamer.aabb_collision_readiness(cross_min, cross_max),
        AabbCollisionReadiness::Faulted
    );

    // 待流式器稳定后：邻域完整的健康区 (-1,0,0) Ready，紧邻故障块的 (0,0,0) 因邻域不完整不得报 Ready，
    // 涉及故障块的跨界包围盒仍恒定 Faulted。
    streamer.set_in_flight_limits(64, 64);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);
    assert_eq!(
        streamer.aabb_collision_readiness(clean_min, clean_max),
        AabbCollisionReadiness::Ready
    );
    assert_eq!(
        streamer.aabb_collision_readiness(adjacent_min, adjacent_max),
        AabbCollisionReadiness::Faulted,
        "紧邻故障块的区块因依赖故障邻居不可获取完整 27 邻域，必须显式暴露 Faulted 而非伪装正常 Loading"
    );
    assert_eq!(
        streamer.aabb_collision_readiness(cross_min, cross_max),
        AabbCollisionReadiness::Faulted
    );

    // 显式释放流式器与存储句柄后再清理临时目录。
    drop(streamer);
}

#[test]
fn mc_transvoxel_works_seamlessly_with_world_collider() {
    use mesher::{TransitionSpec, extract_mc_transvoxel_into};
    use std::num::NonZeroU16;
    use voxel::{BlockId, NaturalId, NaturalSample, VoxelSample};

    let make_chunk = |cx: i32| {
        ChunkData::from_fn(|idx| {
            let [lx, ly, lz] = idx.coords().map(i32::from);
            let wx = cx * 32 + lx;
            let h = 14.0 + 0.12 * wx as f32;
            let dist = (ly as f32 + 0.5) - h;
            let d = NaturalSample::encode_distance(f64::from(dist));
            let natural = NaturalSample::from_density(d, NonZeroU16::new(1).unwrap());
            let block = if cx == 0
                && (10..14).contains(&lx)
                && (12..18).contains(&ly)
                && (12..16).contains(&lz)
            {
                BlockId(2)
            } else {
                BlockId(0)
            };
            VoxelSample {
                natural,
                block,
                ..VoxelSample::AIR
            }
        })
    };
    let rock = ChunkData::uniform(VoxelSample {
        natural: NaturalSample::saturated(NaturalId(1)),
        ..VoxelSample::AIR
    });
    let air = ChunkData::uniform(VoxelSample::AIR);
    let c_neg = make_chunk(-1);
    let c0 = make_chunk(0);
    let c1 = make_chunk(1);
    let c2 = make_chunk(2);

    fn build_nb<'a>(
        center: &'a ChunkData,
        left: &'a ChunkData,
        right: &'a ChunkData,
        rock: &'a ChunkData,
        air: &'a ChunkData,
    ) -> ChunkNeighborhood<'a> {
        let mut nb = ChunkNeighborhood::new(center);
        for dz in -1..=1 {
            for dx in -1..=1 {
                nb.set_neighbor(dx, -1, dz, rock);
                nb.set_neighbor(dx, 1, dz, air);
                let src = match dx {
                    -1 => left,
                    0 => center,
                    _ => right,
                };
                if dx != 0 || dz != 0 {
                    nb.set_neighbor(dx, 0, dz, src);
                }
            }
        }
        nb
    }

    let mut scratch = SurfaceScratch::default();
    let mut collider = WorldCollider::new();
    for (cx, nb) in [
        (0, build_nb(&c0, &c_neg, &c1, &rock, &air)),
        (1, build_nb(&c1, &c0, &c2, &rock, &air)),
    ] {
        let mut g = SurfaceGeometry::default();
        extract_mc_transvoxel_into(&nb, &mut scratch, 0, TransitionSpec::NONE, &mut g);
        collider.upsert(ChunkCoord::new(cx, 0, 0), Arc::new(g));
    }

    // 1. 射线命中自然斜坡接缝附近 (x=16.0m, z=8.0m) 且命中硬方块 (11,17,13 -> x=5.75m, z=6.75m)。
    let nat_hit = collider
        .raycast([16.0, 14.0, 8.0], [0.0, -1.0, 0.0], 10.0)
        .expect("接缝处射线必须命中自然地形");
    assert!(!nat_hit.is_block);
    assert!(nat_hit.normal[1] > 0.8);

    let blk_hit = collider
        .raycast([5.75, 14.0, 6.75], [0.0, -1.0, 0.0], 10.0)
        .expect("射线必须命中接触硬方块顶面");
    assert!(blk_hit.is_block);

    // 2. 胶囊贴近接缝 (x=16.0m) 水平横穿应顺畅通过（无接缝卡阻），向下扫掠应可靠阻挡。
    let horiz = collider.sweep_capsule([15.0, 10.5, 4.0], [15.0, 11.5, 4.0], 0.35, [2.0, 0.0, 0.0]);
    assert!(horiz.is_none(), "跨越块接缝水平移动不应产生接缝卡阻");
    let down = collider.sweep_capsule([16.0, 10.5, 4.0], [16.0, 11.5, 4.0], 0.35, [0.0, -3.0, 0.0]);
    assert!(down.is_some(), "接缝处向下扫掠必须命中支撑面");
    let (push, _) = collider.resolve_capsule_overlaps([16.0, 8.8, 4.0], [16.0, 9.8, 4.0], 0.35);
    assert!(push[1] > 0.0, "接缝处胶囊嵌入应沿法向推出");
}

#[test]
fn character_walks_smoothly_across_1_2_lod_seam_without_snag_or_drop() {
    use crate::character::{CharacterInput, CharacterState, step_character};
    use mesher::{
        FIELD_EDGE, FIELD_EDGE2, HALO, TRANSITION_SLAB_UV_EDGE, TRANSITION_SLAB_W_LAYERS,
        TransitionFace, TransitionSpec, extract_mc_transvoxel_into, transition_slab_index,
    };
    use std::collections::BTreeMap;
    use std::num::NonZeroU16;
    use voxel::{NaturalId, NaturalSample, VoxelSample};

    // 构造跨越 x = 0.25m（1:2 粗细接缝）的 30° 倾斜自然地形：
    // x < 0.25m 为 L1 粗块 [-64, 0, 0]（PosX 激活 Transvoxel 过渡），x >= 0.25m 为 L0 细块 [0, 0, 0]。
    let slope_sdf = |wx: f32, wy: f32| -> (f32, NaturalId) {
        let h = 16.0 + 0.5 * wx;
        ((wy - h) * 0.894, NaturalId(1))
    };

    let mut scratch = SurfaceScratch::default();
    {
        let (d, m) = scratch.halo_buffers_mut();
        for fz in 0..FIELD_EDGE {
            for fy in 0..FIELD_EDGE {
                let wy = ((fy as i32 - HALO as i32) * 2) as f32 + 0.5;
                let row = FIELD_EDGE * fy + FIELD_EDGE2 * fz;
                for fx in 0..FIELD_EDGE {
                    let wx = (-64 + (fx as i32 - HALO as i32) * 2) as f32 + 0.5;
                    let (dist, mat) = slope_sdf(wx, wy);
                    let enc = NaturalSample::encode_distance(f64::from(dist / 2.0));
                    let s =
                        NaturalSample::from_density(enc, NonZeroU16::new(mat.0.max(1)).unwrap());
                    d[row + fx] = s.density();
                    m[row + fx] = s.material();
                }
            }
        }
        let (sd, sm) = scratch.transition_slab_mut(TransitionFace::PosX);
        for w in 0..TRANSITION_SLAB_W_LAYERS {
            let wx = -(w as i32 - 1) as f32 + 0.5;
            for v in 0..TRANSITION_SLAB_UV_EDGE {
                let wy = (v as i32 - 2) as f32 + 0.5;
                for u in 0..TRANSITION_SLAB_UV_EDGE {
                    let (dist, mat) = slope_sdf(wx, wy);
                    let enc = NaturalSample::encode_distance(f64::from(dist));
                    let s =
                        NaturalSample::from_density(enc, NonZeroU16::new(mat.0.max(1)).unwrap());
                    let idx = transition_slab_index(u, v, w);
                    sd[idx] = s.density();
                    sm[idx] = s.material();
                }
            }
        }
    }
    let mut l1_geom = SurfaceGeometry::default();
    scratch.extract_mc_transvoxel_decoded(
        1,
        TransitionSpec::uniform(TransitionFace::PosX.bit()),
        &mut l1_geom,
    );
    let l1_right_half = SurfaceGeometry {
        vertices: l1_geom
            .vertices
            .iter()
            .map(|v| {
                let mut nv = *v;
                nv.position = [
                    v.position[0] * 2.0 - 32.0,
                    v.position[1] * 2.0,
                    v.position[2] * 2.0,
                ];
                nv
            })
            .collect(),
        indices: l1_geom.indices,
        ..Default::default()
    };

    let make_l0 = |origin: [i32; 3]| {
        ChunkData::from_fn(|idx| {
            let [lx, ly, lz] = idx.coords().map(i32::from);
            let (dist, mat) =
                slope_sdf((origin[0] + lx) as f32 + 0.5, (origin[1] + ly) as f32 + 0.5);
            let enc = NaturalSample::encode_distance(f64::from(dist));
            let _ = lz;
            VoxelSample {
                natural: NaturalSample::from_density(enc, NonZeroU16::new(mat.0.max(1)).unwrap()),
                ..VoxelSample::AIR
            }
        })
    };
    let mut grid_l0: BTreeMap<[i32; 3], ChunkData> = BTreeMap::new();
    for cz in -1..=1 {
        for cy in -1..=1 {
            for cx in -1..=1 {
                grid_l0.insert([cx, cy, cz], make_l0([cx * 32, cy * 32, cz * 32]));
            }
        }
    }
    let center_l0 = &grid_l0[&[0, 0, 0]];
    let mut nb_l0 = ChunkNeighborhood::new(center_l0);
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                if dx != 0 || dy != 0 || dz != 0 {
                    nb_l0.set_neighbor(
                        dx,
                        dy,
                        dz,
                        &grid_l0[&[i32::from(dx), i32::from(dy), i32::from(dz)]],
                    );
                }
            }
        }
    }
    let mut l0_geom = SurfaceGeometry::default();
    extract_mc_transvoxel_into(&nb_l0, &mut scratch, 0, TransitionSpec::NONE, &mut l0_geom);

    let mut collider = WorldCollider::new();
    collider.upsert(ChunkCoord::new(-1, 0, 0), Arc::new(l1_right_half));
    collider.upsert(ChunkCoord::new(0, 0, 0), Arc::new(l0_geom));

    let mut state = CharacterState::new([-3.0, 7.0, 8.0]);
    let input_idle = CharacterInput::default();
    for _ in 0..45 {
        step_character(&mut state, input_idle, 1.0 / 60.0, &collider);
    }
    assert!(
        state.grounded,
        "角色在 L1 粗坡面必须稳定接地: feet={:?}, vel={:?}",
        state.feet_pos, state.velocity
    );

    let walk_fwd = CharacterInput {
        move_xz: [1.0, 0.0],
        sprint: false,
        jump: false,
    };
    for _ in 0..90 {
        let prev_x = state.feet_pos[0];
        step_character(&mut state, walk_fwd, 1.0 / 60.0, &collider);
        assert!(
            state.feet_pos[0] > prev_x + 0.02,
            "跨 1:2 LOD 接缝行走时不得卡住: prev={prev_x}, cur={}",
            state.feet_pos[0]
        );
        assert!(state.grounded, "跨 1:2 LOD 接缝行走过程中必须始终保持贴地");
        assert!(state.feet_pos[1] > 6.5, "不得从接缝漏掉");
    }
    assert!(
        state.feet_pos[0] > 3.0,
        "角色应顺利穿过 x=0.25m 接缝进入 L0 区域，实际 x={}",
        state.feet_pos[0]
    );
}

#[test]
fn dynamic_transition_face_mask_remeshes_boundary_coarse_chunks_and_isolates_cache() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, StreamerConfig::default());
    let make_view = |cam_x: f32| LodViewParams {
        camera_pos: [cam_x, 8.0, 8.0],
        camera_forward: [1.0, 0.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 180.0,
        max_lod: 2,
        quality: LodQuality::Medium,
        root_radius: 2,
    };

    streamer.update_view(make_view(8.0));
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);

    // 找出留在 Cut 中且在镜头移动后会发生 TransitionSpec 变化的粗地表块（L1, y=0）
    let initial_specs = streamer.delivered_lod_specs.clone();
    let mut target_lod = None;
    for step_x in [24.0_f32, 40.0, 56.0, 72.0] {
        streamer.update_view(make_view(step_x));
        let mut step_ev = Vec::new();
        streamer.wait_until_idle(&mut step_ev);
        for (&lod, &old_spec) in &initial_specs {
            if lod.level == 1
                && lod.coord.y == 0
                && streamer.is_desired(lod)
                && let Some(&new_spec) = streamer.delivered_lod_specs.get(&lod)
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
    let cached_new = streamer.mesh_cache.get(lod, new_spec);
    assert!(cached_new.is_some(), "新 TransitionSpec 粗网格应已入缓存");
    let diff_spec = TransitionSpec::uniform(old_spec.faces ^ 0b0011_1111);
    assert!(
        streamer.mesh_cache.get(lod, diff_spec).is_none(),
        "不同 TransitionSpec 不得命中错误掩码的缓存粗网格"
    );
}

#[test]
fn atomic_swap_fence_prevents_refinement_and_coarsening_seams_in_both_arrival_orders() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let make_view = |cam_x: f32| LodViewParams {
        camera_pos: [cam_x, 8.0, 8.0],
        camera_forward: [1.0, 0.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 180.0,
        max_lod: 2,
        quality: LodQuality::Medium,
        root_radius: 2,
    };

    // 先探测一对相变步（step_a -> step_b）中存在：
    // - `anc` (`L1`, step_a 整块 -> step_b 细化为 L0 子块)
    // - 邻接粗块 `nb` (`L1`, 全程留在 Cut 内，faces 从 `old_nb_spec` 变为 `new_nb_spec`)
    let mut probe = WorldStreamer::new(generator, StreamerConfig::default());
    probe.update_view(make_view(8.0));
    let mut ev = Vec::new();
    probe.wait_until_idle(&mut ev);

    let mut scenario = None;
    let mut prev_pos = 8.0_f32;
    for next_pos in [24.0_f32, 40.0, 56.0, 72.0] {
        let prev_cut = probe.lod_tree.desired().clone();
        let prev_specs = probe.delivered_lod_specs.clone();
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
                    && let Some(&new_s) = probe.delivered_lod_specs.get(&nb)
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
            let geom = Arc::clone(
                probe
                    .shared_l0_geometry(c.coord)
                    .expect("G->D 闭包下 probe L0 子块必具备完整有效共享几何"),
            );
            (c, geom)
        })
        .collect();

    probe.update_view(make_view(pose_coarse));
    ev.clear();
    probe.wait_until_idle(&mut ev);
    let anc_spec = probe.lod_tree.transition_spec(anc);

    let nb_new_geom = probe
        .mesh_cache
        .get(nb, new_nb_spec)
        .expect("probe nb new_spec 必在缓存");
    let nb_old_geom = probe
        .mesh_cache
        .get(nb, old_nb_spec)
        .expect("probe nb old_spec 必在缓存");
    let anc_geom = probe
        .mesh_cache
        .get(anc, anc_spec)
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
            .flat_map(|(lvl, set)| set.iter().map(move |&c| LodCoord::new(lvl as u8, c)))
            .collect();
        streamer.mesh_cache.clear();
        if cache_nb_new {
            let target_spec = if is_refine { new_nb_spec } else { old_nb_spec };
            let target_geom = if is_refine {
                Arc::clone(&nb_new_geom)
            } else {
                Arc::clone(&nb_old_geom)
            };
            streamer.mesh_cache.insert(nb, target_spec, target_geom);
        }
        if cache_side_other {
            if is_refine {
                for (c, g) in &anc_l0_geoms {
                    let stamp = streamer.authoritative_complete_stamp(c.coord).unwrap();
                    streamer.mesh_cache.insert_l0(c.coord, stamp, Arc::clone(g));
                }
            } else {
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
                streamer.delivered_lod_specs.get(&nb),
                Some(&expected_nb_spec),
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
                streamer.delivered_lod_specs.get(&nb),
                Some(&expected_nb_spec),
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
        let mut ev = Vec::new();
        s.wait_until_idle(&mut ev);
        verify_step_atomic(s, pose_fine, true, cache_nb, cache_l0);
    }

    // 情形 3 & 4（粗化 L0 -> L1）：nb 先就绪 vs parent(anc) 先就绪
    for (cache_nb, cache_parent) in [(true, false), (false, true)] {
        let mut s = WorldStreamer::new(generator, StreamerConfig::default());
        s.update_view(make_view(pose_fine));
        let mut ev = Vec::new();
        s.wait_until_idle(&mut ev);
        verify_step_atomic(s, pose_coarse, false, cache_nb, cache_parent);
    }
}

#[test]
fn simultaneous_refinement_and_coarsening_wave_converges_without_deadlock_or_seam() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(
        generator,
        StreamerConfig {
            max_in_flight_gen: 12,
            max_in_flight_mesh: 12,
            unload_hysteresis: 0,
            max_lod: 2,
        },
    );
    let make_view = |cam_x: f32, cam_z: f32| LodViewParams {
        camera_pos: [cam_x, 8.0, cam_z],
        camera_forward: [1.0, 0.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 220.0,
        max_lod: 2,
        quality: LodQuality::Medium,
        root_radius: 3,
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
                    && let Some(&spec) = s.delivered_lod_specs.get(&node)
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
    let mut streamer = WorldStreamer::new(
        generator,
        StreamerConfig {
            max_in_flight_gen: 1,
            max_in_flight_mesh: 1,
            unload_hysteresis: 0,
            max_lod: 3,
        },
    );

    let coarse_view = LodViewParams {
        camera_pos: [8.0, 8.0, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 1.0,
        max_lod: 3,
        quality: LodQuality::Low,
        root_radius: 4,
    };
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
        streamer.insert_delivered(lod);
        if lod.level > 0 {
            let spec = streamer.lod_tree.transition_spec(lod);
            streamer.delivered_lod_specs.insert(lod, spec);
            streamer.delivered_non_empty_lod.insert(lod);
        }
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
            streamer.stale_delivered.insert(lod);
        }
    }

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
            } else {
                streamer
                    .staged_lod_specs
                    .insert(lod, streamer.lod_tree.transition_spec(lod));
            }
            streamer.staged_meshes.insert(lod, empty);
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
    }
    streamer.staged_meshes.insert(held_back, empty);
    events.clear();
    streamer.flush_ready_transitions(&mut events);
    assert!(streamer.staged_meshes.is_empty());
    assert!(streamer.stale_delivered.is_empty());
    assert!(streamer.is_delivered(held_back));
}

#[test]
fn dirty_chunk_at_4096m_keeps_halo_affected_l4_root_ry15_when_camera_rises_to_4196m() {
    let mut streamer = WorldStreamer::new(
        TerrainGenerator::new(TerrainConfig::default()),
        StreamerConfig {
            max_in_flight_gen: 1,
            max_in_flight_mesh: 1,
            unload_hysteresis: 0,
            max_lod: 4,
        },
    );

    // 先将相机置于 y=4100m 使 L0(0,256,0) 进入 desired_l0，再编辑该 L4(0,16,0) 底层自然块
    // cy=256 (y∈[4096, 4112)m，最底体素 wy=256*32)：
    // 该脏块落入相邻下层粗根 L4(0,15,0) (y∈[3840, 4096)m) 的 +1 块正侧构网 Halo 中。
    let edit_view = LodViewParams {
        camera_pos: [8.0, 4_100.0, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: 4,
        quality: LodQuality::Medium,
        root_radius: 4,
    };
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
    let brick_id = builtin
        .block_id_by_name("core:brick")
        .expect("builtin core:brick");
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
                block: brick_id,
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
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "verdantor_vdb_emissive_rebind_{}_{nanos}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("pack.toml"),
        include_str!("../../../../packs/core/pack.toml"),
    )
    .unwrap();
    let custom_materials = include_str!("../../../../packs/core/materials.toml").replace(
        "id = \"core:brick\"\n",
        "id = \"core:brick\"\nemissive_light = [12, 8, 4]\n",
    );
    std::fs::write(dir.join("materials.toml"), custom_materials).unwrap();
    let custom_registry = Arc::new(ContentRegistry::load_from_dir(&dir).unwrap());
    let _ = std::fs::remove_dir_all(&dir);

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
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);

    let brick = ContentRegistry::builtin_core()
        .block_id_by_name("core:brick")
        .unwrap();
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
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = TempDirGuard(std::env::temp_dir().join(format!(
        "verdantor_vdb_fold_dirty_{}_{nanos}",
        std::process::id()
    )));
    std::fs::create_dir_all(&dir.0).unwrap();

    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 31,
        base_height: 16,
        relief: 12.0,
        sea_level: -16,
        caves: false,
    });
    let storage = Arc::new(
        WorldStorage::create_new(&dir.0, crate::WorldMeta::with_seed(generator.config().seed))
            .unwrap(),
    );
    let mut streamer = WorldStreamer::with_storage(
        generator,
        StreamerConfig {
            max_in_flight_gen: 8,
            max_in_flight_mesh: 8,
            unload_hysteresis: 0,
            max_lod: 2,
        },
        Arc::clone(&storage),
    );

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
    let reopened_storage = Arc::new(WorldStorage::open_existing(&dir.0).unwrap());
    let stored = reopened_storage.dirty_coords();
    assert!(stored.contains(&sky_cc) && stored.contains(&rock_cc));

    let reopened = WorldStreamer::with_storage(
        generator,
        StreamerConfig {
            max_in_flight_gen: 8,
            max_in_flight_mesh: 8,
            unload_hysteresis: 0,
            max_lod: 2,
        },
        reopened_storage,
    );
    assert!(reopened.has_persisted_dirty(sky_cc) && reopened.has_persisted_dirty(rock_cc));
    assert!(!reopened.has_active_dirty_in_node(sky_l0));
    assert!(!reopened.has_active_dirty_in_node(sky_l1));
    assert!(!reopened.has_active_dirty_in_node(rock_l0));
    assert_eq!(reopened.query_chunk_summary(sky_cc), RegionSummary::EMPTY);
    assert!(reopened.query_chunk_summary(rock_cc).is_uniform_solid());
    reopened.shutdown().unwrap();
}

#[test]
fn authoritative_read_and_pick_voxel_work_without_l0_residency_and_block_faulted_chunks() {
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = TempDirGuard(std::env::temp_dir().join(format!(
        "verdantor_auth_read_pick_{}_{nanos}",
        std::process::id()
    )));
    std::fs::create_dir_all(&dir.0).unwrap();

    let generator = TerrainGenerator::new(TerrainConfig::default());
    let brick = ContentRegistry::builtin_core()
        .block_id_by_name("core:brick")
        .unwrap();

    // 1. 零视觉 L0 驻留（view=None）时，权威只读与射线选格可直接命中程序化自然地表。
    let cold_streamer = WorldStreamer::new(generator, m1_config(4, 0));
    assert!(cold_streamer.chunks().is_empty());
    let mut surface_y = None;
    for wy in -32..=64_i64 {
        let cur = cold_streamer.sample_voxel([8, wy, 8]).unwrap();
        let above = cold_streamer.sample_voxel([8, wy + 1, 8]).unwrap();
        if cur.natural.is_inside() && !above.natural.is_inside() {
            surface_y = Some(wy);
            break;
        }
    }
    let sy = surface_y.expect("默认地形在 (8, *, 8) 必须存在地表");
    let hit_m = [
        (8.0 + 0.5) * crate::VOXEL_SIZE_METERS,
        (sy as f32 + 1.0) * crate::VOXEL_SIZE_METERS,
        (8.0 + 0.5) * crate::VOXEL_SIZE_METERS,
    ];
    let nat_pick = cold_streamer
        .pick_voxel(hit_m, [0.0, 1.0, 0.0], false)
        .expect("零 L0 驻留时自然选格必须经权威只读路径成功");
    assert_eq!(nat_pick.break_coord, [8, sy, 8]);
    assert!(!nat_pick.is_block);

    // 2. 持久化冷块（离开视觉 L0 驻留表并刷盘释压后）：权威只读与硬方块选格仍精确命中落盘方块。
    let storage = Arc::new(
        WorldStorage::create_new(&dir.0, crate::WorldMeta::with_seed(generator.config().seed))
            .unwrap(),
    );
    let mut streamer = WorldStreamer::with_storage(
        generator,
        StreamerConfig {
            max_in_flight_gen: 16,
            max_in_flight_mesh: 16,
            unload_hysteresis: 0,
            max_lod: 2,
        },
        Arc::clone(&storage),
    );
    let brick_vox = [8_i64, sy + 2, 8];
    let brick_cc = ChunkCoord::from_world_voxel(brick_vox[0], brick_vox[1], brick_vox[2]);
    let (_, _) = streamer
        .commit_vdb_edits(&[(
            WorldVoxel::new(brick_vox[0], brick_vox[1], brick_vox[2]),
            VoxelSample {
                block: brick,
                ..VoxelSample::AIR
            },
        )])
        .unwrap();
    streamer.flush_storage().unwrap();
    streamer.update_focus(ChunkCoord::new(60, 0, 0), 1);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);
    assert!(
        streamer.chunk(brick_cc).is_none(),
        "移远后 brick_cc 必须离开视觉 L0 驻留表"
    );
    assert_eq!(
        streamer.sample_voxel(brick_vox).map(|s| s.block),
        Some(brick)
    );
    let brick_top_m = [
        (brick_vox[0] as f32 + 0.5) * crate::VOXEL_SIZE_METERS,
        (brick_vox[1] as f32 + 1.0) * crate::VOXEL_SIZE_METERS,
        (brick_vox[2] as f32 + 0.5) * crate::VOXEL_SIZE_METERS,
    ];
    let picked_block = streamer
        .pick_voxel(brick_top_m, [0.0, 1.0, 0.0], true)
        .expect("冷持久化硬方块在无 L0 驻留时也必须能被 pick_voxel 命中");
    assert_eq!(picked_block.break_coord, brick_vox);
    assert_eq!(
        picked_block.place_coord,
        [brick_vox[0], brick_vox[1] + 1, brick_vox[2]]
    );
    assert!(picked_block.is_block);

    let fake_hit = crate::collision::RaycastHit {
        distance: 2.0,
        point_m: brick_top_m,
        normal: [0.0, 1.0, 0.0],
        is_block: true,
        hit_voxel: brick_vox,
        place_voxel: [brick_vox[0], brick_vox[1] + 1, brick_vox[2]],
    };
    let picked_from_hit = streamer
        .pick_voxel_from_hit(fake_hit)
        .expect("pick_voxel_from_hit 必须经权威只读路径命中冷持久化方块");
    assert_eq!(picked_from_hit.break_coord, brick_vox);
    streamer.shutdown().unwrap();

    // 3. 故障块绝不回退程序化地形：sample_voxel / read_voxel_box / pick_voxel 均拒绝伪造。
    crate::storage::inject_corrupt_chunk_record_for_test(&dir.0, brick_cc, b"VDCK_AUTH_FAULT");
    let bad_storage = Arc::new(WorldStorage::open_existing(&dir.0).unwrap());
    let bad_streamer = WorldStreamer::with_storage(generator, m1_config(4, 0), bad_storage);
    assert!(bad_streamer.sample_voxel(brick_vox).is_none());
    let mut box_buf = Vec::new();
    assert!(!bad_streamer.read_voxel_box(brick_vox, [2, 2, 2], &mut box_buf));
    assert!(box_buf.is_empty());
    assert!(
        bad_streamer
            .pick_voxel(brick_top_m, [0.0, 1.0, 0.0], true)
            .is_none()
    );
    bad_streamer.shutdown().unwrap();
}

#[test]
fn in_flight_gen_never_overwrites_vdb_edit_or_undo() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let brick = ContentRegistry::builtin_core()
        .block_id_by_name("core:brick")
        .unwrap();
    let target_cc = ChunkCoord::new(0, 4, 0);
    let [ox, oy, oz] = target_cc.origin_voxel().unwrap();
    let target_v = WorldVoxel::new(ox + 4, oy + 4, oz + 4);
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };

    // 1. 无存储下 update_focus 派发在途生成任务，poll 前执行 commit_vdb_edits：
    //    旧基线生成回传绝不得覆写 VDB 权威写入，也不得误折叠活跃脏索引。
    let mut streamer = WorldStreamer::new(generator, m1_config(16, 0));
    streamer.update_focus(target_cc, 0);
    assert!(
        streamer.in_flight_gen.contains_key(&target_cc)
            || streamer.pending_gen_set.contains(&target_cc)
    );
    // 若尚未派发则模拟在途票据，覆盖“已发出但尚未回传”的精确竞态窗口。
    if !streamer.in_flight_gen.contains_key(&target_cc) {
        streamer.pending_gen.retain(|&(_, _, c)| c != target_cc);
        streamer.pending_gen_set.remove(&target_cc);
        streamer.next_ticket += 1;
        let ticket = streamer.next_ticket;
        streamer.in_flight_gen.insert(target_cc, ticket);
        let stale_chunk = Arc::new(ChunkData::uniform(VoxelSample::AIR));
        let stale_summary = ChunkLightSummary::extract(&stale_chunk, &streamer.content);
        let _ = streamer.done_tx.send(WorkerDone::Gen {
            coord: target_cc,
            ticket,
            data: stale_chunk,
            summary: Some(stale_summary),
        });
    }
    let (_, undo) = streamer
        .commit_vdb_edits(&[(target_v, brick_sample)])
        .expect("无故障提交必须成功");
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);

    assert_eq!(
        streamer.sample_voxel([target_v.x, target_v.y, target_v.z]),
        Some(brick_sample),
        "在途旧基线生成回传绝不得覆写已提交的 VDB 编辑"
    );
    let lp = LocalPos::from_world_voxel(target_v.x, target_v.y, target_v.z);
    assert_eq!(
        streamer
            .chunk(target_cc)
            .expect("目标 L0 块必须正常收敛驻留")
            .get(lp.index()),
        brick_sample
    );
    assert!(streamer.has_active_dirty_in_node(LodCoord::l0(target_cc)));

    // 2. 再次模拟带旧编辑载荷的在途票据后执行 apply_vdb_undo：撤销回纯空必须保持生效。
    let _ = streamer.remove_chunk(target_cc);
    streamer.next_ticket += 1;
    let stale_ticket = streamer.next_ticket;
    streamer.in_flight_gen.insert(target_cc, stale_ticket);
    let stale_edited = Arc::new(streamer.vdb.get_chunk32(target_cc));
    let stale_summary = ChunkLightSummary::extract(&stale_edited, &streamer.content);
    let _ = streamer.done_tx.send(WorkerDone::Gen {
        coord: target_cc,
        ticket: stale_ticket,
        data: stale_edited,
        summary: Some(stale_summary),
    });
    streamer.apply_vdb_undo(undo).expect("无冲突撤销必须成功");
    streamer.wait_until_idle(&mut ev);
    assert_eq!(
        streamer.sample_voxel([target_v.x, target_v.y, target_v.z]),
        Some(VoxelSample::AIR),
        "在途旧生成结果绝不得覆写已生效的 VDB 撤销"
    );
    assert!(!streamer.has_active_dirty_in_node(LodCoord::l0(target_cc)));
}

#[test]
fn query_box_summary_matches_between_hot_and_cold_on_flat_rock_and_i64_max() {
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 7,
        base_height: 3,
        relief: 0.0,
        sea_level: 0,
        caves: false,
    });
    let mut streamer = WorldStreamer::new(generator, m1_config(4, 0));
    let expected_rock =
        RegionSummary::from_uniform(generator.rock_sample(), streamer.vdb().emissive_rules());

    // 1. 全冷态查询跨块 2 格饱和岩：不得因保守 classify_region 误报 Mixed 或 FLUID_ACTIVE。
    let cold_summary = streamer.query_box_summary([31, -1, 0], [2, 1, 1]);
    assert_eq!(
        cold_summary, expected_rock,
        "全冷态跨块 2 格饱和岩必须精确返回均匀实心岩且无 FLUID_ACTIVE 误报"
    );

    // 2. 半热半冷态（仅左块热加载）：摘要必须与全冷态完全一致。
    let c0 = ChunkCoord::new(0, -1, 0);
    let c1 = ChunkCoord::new(1, -1, 0);
    streamer.insert_chunk(c0, Arc::new(generator.generate_chunk(c0)));
    assert_eq!(
        streamer.query_box_summary([31, -1, 0], [2, 1, 1]),
        expected_rock,
        "半热半冷态跨块摘要必须与全冷态完全一致"
    );

    // 3. 全热态：摘要必须与冷态/半热态逐位一致。
    streamer.insert_chunk(c1, Arc::new(generator.generate_chunk(c1)));
    assert_eq!(
        streamer.query_box_summary([31, -1, 0], [2, 1, 1]),
        expected_rock
    );

    // 4. i64::MAX 边界冷盒读不得发生 origin + 32 整数溢出。
    let mut buf = Vec::new();
    assert!(streamer.read_voxel_box([i64::MAX, 0, 0], [1, 1, 1], &mut buf));
    assert_eq!(buf.len(), 1);
    assert_eq!(buf[0], generator.sample_l0_voxel(i64::MAX, 0, 0));

    assert!(streamer.read_voxel_box([i64::MAX, 0, 0], [2, 1, 1], &mut buf));
    assert_eq!(buf.len(), 2);
    assert_eq!(buf[0], generator.sample_l0_voxel(i64::MAX, 0, 0));
    assert_eq!(buf[1], VoxelSample::AIR);
}

#[test]
fn reopen_folding_matches_runtime_for_boundary_band_uniform_rock_chunk() {
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = TempDirGuard(std::env::temp_dir().join(format!(
        "verdantor_reopen_fold_rock_{}_{nanos}",
        std::process::id()
    )));
    std::fs::create_dir_all(&dir.0).unwrap();

    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 7,
        base_height: 3,
        relief: 0.0,
        sea_level: 0,
        caves: false,
    });
    let cc = ChunkCoord::new(0, -1, 0);
    // 前置核实：该块因含 Halo/normalizer 保守边界不被 classify_chunk_uniform 命中，但实生成整块为均匀岩。
    assert!(generator.classify_chunk_uniform(cc).is_none());
    assert_eq!(
        generator.generate_chunk(cc).uniform_value(),
        Some(generator.rock_sample())
    );

    let storage = Arc::new(
        WorldStorage::create_new(&dir.0, crate::WorldMeta::with_seed(generator.config().seed))
            .unwrap(),
    );
    let mut streamer = WorldStreamer::with_storage(
        generator,
        StreamerConfig {
            max_in_flight_gen: 8,
            max_in_flight_mesh: 8,
            unload_hysteresis: 0,
            max_lod: 2,
        },
        Arc::clone(&storage),
    );
    let brick = ContentRegistry::builtin_core()
        .block_id_by_name("core:brick")
        .unwrap();
    let (_, undo) = streamer
        .commit_vdb_edits(&[(
            WorldVoxel::new(4, -4, 4),
            VoxelSample {
                block: brick,
                ..VoxelSample::AIR
            },
        )])
        .unwrap();
    assert!(streamer.has_active_dirty_in_node(LodCoord::l0(cc)));
    streamer.apply_vdb_undo(undo).unwrap();
    assert!(
        !streamer.has_active_dirty_in_node(LodCoord::l0(cc)),
        "运行时撤销回均匀基线岩块后必须折叠"
    );
    streamer.shutdown().unwrap();

    // 重开世界（零视觉加载）：必须与运行时保持一致折叠，不得重新污染远景覆盖。
    let reopened_storage = Arc::new(WorldStorage::open_existing(&dir.0).unwrap());
    assert!(reopened_storage.dirty_coords().contains(&cc));
    let reopened = WorldStreamer::with_storage(
        generator,
        StreamerConfig {
            max_in_flight_gen: 8,
            max_in_flight_mesh: 8,
            unload_hysteresis: 0,
            max_lod: 2,
        },
        reopened_storage,
    );
    assert!(reopened.has_persisted_dirty(cc));
    assert!(
        !reopened.has_active_dirty_in_node(LodCoord::l0(cc))
            && !reopened.has_active_dirty_in_node(LodCoord::l0(cc).parent()),
        "重开世界对边界带均匀基线块必须与运行时一致折叠"
    );
    reopened.shutdown().unwrap();
}

#[test]
fn cold_edit_and_revert_recompute_stationary_camera_render_cut() {
    let mut streamer = WorldStreamer::new(
        TerrainGenerator::new(TerrainConfig::default()),
        StreamerConfig {
            max_in_flight_gen: 8,
            max_in_flight_mesh: 8,
            unload_hysteresis: 0,
            max_lod: 4,
        },
    );
    let view = LodViewParams {
        camera_pos: [8.0, 4_196.0, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: 4,
        quality: LodQuality::Medium,
        root_radius: 4,
    };
    // 1. 先在静止高空视图建立 Cut：此时无任何脏块，ry=15 被裁剪掉，仅剩 ry=16。
    streamer.update_view(view);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);
    assert_eq!(streamer.lod_tree.root_y_span(), Some((16, 16)));
    let affected_root = LodCoord::new(4, ChunkCoord::new(0, 15, 0));

    // 2. 静止相机下直接对原被裁掉的高空层 cy=256 执行冷编辑：必须立即重算 Cut 纳入 ry=15 并产出网格。
    let brick = ContentRegistry::builtin_core()
        .block_id_by_name("core:brick")
        .unwrap();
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
        StreamerConfig {
            max_in_flight_gen: 16,
            max_in_flight_mesh: 16,
            unload_hysteresis: 0,
            max_lod: 4,
        },
    );
    let brick = ContentRegistry::builtin_core()
        .block_id_by_name("core:brick")
        .unwrap();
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
    let far_view = LodViewParams {
        camera_pos: [450.0, 4_150.0, 450.0],
        camera_forward: [-1.0, 0.0, -1.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: 4,
        quality: LodQuality::Low,
        root_radius: 3,
    };
    streamer.update_view(far_view);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);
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
    assert!(!streamer.delivered_non_empty_lod.contains(&cached_high_lod));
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
        (8.0 + 0.5) * crate::VOXEL_SIZE_METERS,
        (sy as f32 + 1.0) * crate::VOXEL_SIZE_METERS,
        (8.0 + 0.5) * crate::VOXEL_SIZE_METERS,
    ];

    // 1. crate 顶层导出的 pick_voxel 与 sample_placement_candidates / preview_sdf_sculpt 均走唯一权威只读路径。
    let picked = crate::pick_voxel(&streamer, hit_m, [0.0, 1.0, 0.0], false)
        .expect("顶层 pick_voxel 必须支持零 L0 驻留冷取样");
    assert_eq!(picked.break_coord, [8, sy, 8]);

    let req = crate::PlacementRequest {
        item_id: "core:brick".to_owned(),
        anchor: picked.place_coord,
        place_normal: [0.0, 1.0, 0.0],
        context: crate::PlacementContext::default(),
    };
    let candidates = crate::sample_placement_candidates(&streamer, None, reg, &req);
    assert_eq!(
        candidates.cost, 1,
        "冷块空域上的 sample_placement_candidates 必须经权威只读路径返回有效候选"
    );
    let sculpt_candidates = crate::preview_sdf_sculpt(
        &streamer,
        picked.break_coord,
        crate::SculptMode::Smooth,
        1,
        0.6,
    );
    assert!(
        !sculpt_candidates.is_empty(),
        "冷块地表上的 preview_sdf_sculpt 必须经权威只读路径产出有效塑形候选"
    );

    // 2. ISQ-101 解除编辑对 L0 渲染切分的绑定后，冷块上 preview_placement / execute_placement_transaction /
    //    execute_sdf_sculpt 均可直接写入权威 VdbVolume，且不强行拉入视觉 L0 驻留表。
    let preview = crate::preview_placement(&streamer, None, reg, &req);
    assert_eq!(preview.cost, 1);
    assert_eq!(preview.effective_voxels, vec![picked.place_coord]);
    let mut inv = crate::SpatialInventory::default();
    let tx = crate::execute_placement_transaction(
        &mut inv,
        crate::PlayMode::Creative,
        &mut streamer,
        None,
        reg,
        &req,
        None,
    );
    match tx {
        crate::PlacementOutcome::Placed {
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
    let brick = reg.block_id_by_name("core:brick").unwrap();
    assert_eq!(
        streamer.sample_voxel(picked.place_coord).unwrap().block,
        brick
    );
    assert!(
        streamer.chunks().is_empty(),
        "无视图冷块建造不得强行拉入视觉 L0 chunks"
    );
    let sculpt_out = crate::execute_sdf_sculpt(
        &mut streamer,
        picked.break_coord,
        crate::SculptMode::Smooth,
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
fn vdb_commit_and_undo_return_explicit_chunk_fault_errors_without_fabrication() {
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = TempDirGuard(std::env::temp_dir().join(format!(
        "verdantor_vdb_fault_err_{}_{nanos}",
        std::process::id()
    )));
    std::fs::create_dir_all(&dir.0).unwrap();

    let generator = TerrainGenerator::new(TerrainConfig::default());
    let brick = ContentRegistry::builtin_core()
        .block_id_by_name("core:brick")
        .unwrap();
    let target_cc = ChunkCoord::new(0, 4, 0);
    let [ox, oy, oz] = target_cc.origin_voxel().unwrap();
    let target_v = WorldVoxel::new(ox + 2, oy + 2, oz + 2);
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };

    let storage = Arc::new(
        WorldStorage::create_new(&dir.0, crate::WorldMeta::with_seed(generator.config().seed))
            .unwrap(),
    );
    let mut streamer = WorldStreamer::with_storage(generator, m1_config(8, 0), storage);
    let (_, undo) = streamer
        .commit_vdb_edits(&[(target_v, brick_sample)])
        .unwrap();
    streamer.flush_storage().unwrap();
    // 令该块成为已落盘冷块并从内存 VDB 驱逐，随后模拟底层故障块。
    streamer.evict_persisted_cold_vdb();
    assert!(!streamer.vdb_present.contains(&target_cc));
    streamer
        .faulted_chunks
        .insert(target_cc, "simulated disk crc failure".to_owned());

    // 1. commit_vdb_edits 遇故障块必须返回显式 ChunkFaultError，严禁静默返回 Ok(空提交)。
    let commit_err = streamer
        .commit_vdb_edits(&[(target_v, VoxelSample::AIR)])
        .expect_err("故障块提交不得静默伪装为空提交");
    assert_eq!(commit_err.coord, target_cc);
    assert!(commit_err.reason.contains("simulated disk crc failure"));

    // 2. apply_vdb_undo 遇故障块必须返回 VdbUndoError::ChunkFaulted，严禁编造 VoxelModified。
    let undo_err = streamer
        .apply_vdb_undo(undo)
        .expect_err("故障块撤销不得伪造体素值冲突");
    assert!(
        matches!(
            undo_err,
            VdbUndoError::ChunkFaulted(ChunkFaultError { coord, ref reason })
                if coord == target_cc && reason.contains("simulated disk crc failure")
        ),
        "故障块撤销必须返回显式 VdbUndoError::ChunkFaulted: {undo_err:?}"
    );
    streamer.shutdown().unwrap();
}

#[test]
fn undo_triggered_cut_shrink_does_not_cache_stale_l0_mesh_in_lru() {
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 41,
        base_height: -64,
        relief: 0.0,
        sea_level: -64,
        caves: false,
    });
    let mut streamer = WorldStreamer::new(generator, m1_config(4, 1));
    let brick = ContentRegistry::builtin_core()
        .block_id_by_name("core:brick")
        .unwrap();
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };

    // 1. 视角置于 [8, 4167, 8]（max_lod=1, root_radius=2, 45° / 720p Medium，距 L1 盒 39m），
    // 纯空天写入 [16, 8208, 16] 处 1 块砖并收敛：脏覆盖细化至 L0 并交付砖块网格与碰撞体。
    let far_view = LodViewParams {
        camera_pos: [8.0, 4167.0, 8.0],
        camera_forward: [0.0, -1.0, 0.0],
        fov_y_rad: crate::DEFAULT_FOV_Y_RAD,
        viewport_height_px: crate::DEFAULT_SSE_VIEWPORT_HEIGHT_PX,
        max_lod: 1,
        quality: LodQuality::Medium,
        root_radius: 2,
    };
    streamer.update_view(far_view);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);

    let target_v = WorldVoxel::new(16, 8208, 16);
    let target_cc = ChunkCoord::from_world_voxel(16, 8208, 16);
    assert_eq!(target_cc, ChunkCoord::new(0, 256, 0));
    let (_, undo) = streamer
        .commit_vdb_edits(&[(target_v, brick_sample)])
        .unwrap();
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(
        streamer.delivered[0].contains(&target_cc),
        "脏块覆盖应在 39m 处细化并交付 L0"
    );
    assert!(
        streamer
            .shared_l0_geometry(target_cc)
            .is_some_and(|g| !g.is_empty()),
        "写砖后目标 L0 必须包含非空渲染网格"
    );
    assert!(
        streamer.collider().get(target_cc).is_some(),
        "写砖后目标 L0 必须具备有效碰撞体"
    );

    // 2. 原地撤销并收敛：折叠触发 Cut 收缩，退出 L0 的旧砖块几何绝不可回流至 mesh_cache LRU。
    streamer.apply_vdb_undo(undo).unwrap();
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(
        !streamer.delivered[0].contains(&target_cc),
        "原地撤销折叠后 Cut 应收缩并卸载目标 L0"
    );
    assert!(
        !streamer.mesh_cache.contains_l0(target_cc),
        "撤销触发 Cut 收缩时旧砖块 L0 几何绝不能写回 mesh_cache LRU"
    );
    assert!(
        streamer.collider().get(target_cc).is_none(),
        "卸载后碰撞体必须已同步清空"
    );

    // 3. 靠近至 [8, 4104, 8]：移除相机强制 L0 球后纯空高空应保持零多余 L0 块；
    //    再在同父 L1 兄弟块 (1, 256, 0) 放砖将 target_cc 重新拉回 L0 切面，验证绝不从 LRU 复活旧砖网格或碰撞体。
    let near_view = LodViewParams {
        camera_pos: [8.0, 4104.0, 8.0],
        ..far_view
    };
    streamer.update_view(near_view);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(
        !streamer.delivered[0].contains(&target_cc),
        "移除相机强制 L0 球后，纯空高空靠近至 [8, 4104, 8] 不应强拆多余 L0 块"
    );
    let sibling_v = WorldVoxel::new(32 + 16, 8208, 16);
    let _ = streamer
        .commit_vdb_edits(&[(sibling_v, brick_sample)])
        .unwrap();
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(
        streamer.delivered[0].contains(&target_cc),
        "同父 L1 兄弟块放砖后目标块应重新进入 L0 交付集合"
    );
    assert!(
        streamer
            .shared_l0_geometry(target_cc)
            .is_some_and(|g| g.is_empty()),
        "靠近撤销区域后绝不可复活旧砖块渲染网格"
    );
    assert!(
        !ev.iter().any(|e| matches!(
            e,
            WorldEvent::MeshReady { coord, geometry, .. }
                if *coord == LodCoord::l0(target_cc) && !geometry.is_empty()
        )),
        "靠近撤销区域后事件流中不得出现非空旧砖块 MeshReady"
    );
    assert!(
        streamer.collider().get(target_cc).is_none(),
        "靠近撤销区域后绝不可复活旧砖块碰撞体"
    );
    let ray_hit = streamer
        .collider()
        .raycast([8.25, 4106.0, 8.25], [0.0, -1.0, 0.0], 8.0);
    assert!(ray_hit.is_none(), "撤销位置射线检测必须完全落空");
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
    streamer.wait_until_idle(&mut Vec::new());
    assert!(streamer.chunks().contains_key(&hot_cc));
    assert!(!streamer.chunks().contains_key(&cold_cc));

    let req = crate::PlacementRequest {
        item_id: "core:brick".to_owned(),
        anchor: [31, 132, 8],
        place_normal: [0.0, 1.0, 0.0],
        context: crate::PlacementContext {
            shape: crate::PlacementShape::Slab,
            size: 2,
            rotation: 0,
            surface: crate::MaterialForm::Block,
            natural_mode: crate::NaturalPlacementMode::Adaptive,
        },
    };

    // 1. 权威只读候选采样与可执行预览解除视觉 L0 边界限制：完整看到跨冷热块 2×2 共 4 格可放空气。
    let candidates = crate::sample_placement_candidates(&streamer, None, reg, &req);
    assert_eq!(candidates.cost, 4);
    assert_eq!(candidates.effective_voxels.len(), 4);

    let preview = crate::preview_placement(&streamer, None, reg, &req);
    assert_eq!(preview.cost, 4);
    assert_eq!(preview.effective_voxels, candidates.effective_voxels);

    // 2. 背包仅 3 砖时，预览与提交一致判定缺料（needed == 4, available == 3），零改世界、零扣料。
    let mut short_inv = crate::SpatialInventory::default();
    assert_eq!(short_inv.add_item("core:brick", 3, reg), 0);
    assert!(preview.cost > short_inv.total_count("core:brick"));
    let denied = crate::execute_placement_transaction(
        &mut short_inv,
        crate::PlayMode::Survival,
        &mut streamer,
        None,
        reg,
        &req,
        None,
    );
    assert!(matches!(
        denied,
        crate::PlacementOutcome::InsufficientResources {
            needed: 4,
            available: 3
        }
    ));
    assert_eq!(short_inv.total_count("core:brick"), 3);

    // 3. 背包恰好 4 砖时，预览不报缺料，事务跨热块与冷块原子落 4 格并扣 4 砖，且不强行把冷块拉入视觉 L0 chunks。
    let mut inv = crate::SpatialInventory::default();
    assert_eq!(inv.add_item("core:brick", 4, reg), 0);
    assert!(
        preview.cost <= inv.total_count("core:brick"),
        "背包 4 砖时预览成本应为 4 且不报缺料"
    );
    let outcome = crate::execute_placement_transaction(
        &mut inv,
        crate::PlayMode::Survival,
        &mut streamer,
        None,
        reg,
        &req,
        None,
    );
    match outcome {
        crate::PlacementOutcome::Placed {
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

    let brick = reg.block_id_by_name("core:brick").unwrap();
    for &v in &preview.effective_voxels {
        assert_eq!(streamer.sample_voxel(v).unwrap().block, brick);
    }
}

#[test]
fn l0_edit_reentry_invalidates_self_and_border_neighbor_in_lru_while_keeping_untouched_reusable() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer =
        WorldStreamer::new(generator, m1_config(32, 0)).with_content(Arc::clone(&content));

    let center = ChunkCoord::new(0, 0, 0);
    let pos_x = ChunkCoord::new(1, 0, 0);
    let neg_x = ChunkCoord::new(-1, 0, 0);

    // root_radius = 2 使 center / pos_x / neg_x 均处于内部，具备完整 3×3×3 邻域。
    streamer.update_focus(center, 2);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);

    let center_before = Arc::clone(streamer.shared_l0_geometry(center).unwrap());
    let pos_x_before = Arc::clone(streamer.shared_l0_geometry(pos_x).unwrap());
    let neg_x_before = Arc::clone(streamer.shared_l0_geometry(neg_x).unwrap());
    assert!(!center_before.is_empty());
    assert!(!neg_x_before.is_empty());

    // 远移卸载：完整邻域的三块均进入 MeshLruCache。
    streamer.update_focus(ChunkCoord::new(100, 0, 0), 1);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.mesh_cache.contains_l0(center));
    assert!(streamer.mesh_cache.contains_l0(pos_x));
    assert!(streamer.mesh_cache.contains_l0(neg_x));

    // 缓存驻留期间编辑 center 的 +X 边界体素 (x = 31)：影响 center 与 pos_x，不影响 neg_x。
    let border_v = WorldVoxel::new(31, 28, 16);
    let (_, _undo) = streamer
        .commit_vdb_edits(&[(
            border_v,
            VoxelSample {
                block: brick,
                ..VoxelSample::AIR
            },
        )])
        .unwrap();

    // 重入原焦点：center 与 pos_x 必须失效重建，neg_x 必须直接复用原 Arc。
    streamer.update_focus(center, 2);
    ev.clear();
    streamer.wait_until_idle(&mut ev);

    let center_after = Arc::clone(streamer.shared_l0_geometry(center).unwrap());
    let pos_x_after = Arc::clone(streamer.shared_l0_geometry(pos_x).unwrap());
    let neg_x_after = Arc::clone(streamer.shared_l0_geometry(neg_x).unwrap());

    assert!(
        !Arc::ptr_eq(&center_before, &center_after),
        "编辑自身后重入不得复用旧网格"
    );
    assert!(
        !Arc::ptr_eq(&pos_x_before, &pos_x_after),
        "编辑跨块边界后受影响邻块重入不得复用旧网格"
    );
    assert!(
        Arc::ptr_eq(&neg_x_before, &neg_x_after),
        "未受边界编辑影响的邻块重入应直接复用 LRU 原 Arc"
    );
    let hit = streamer
        .collider()
        .raycast([15.75, 16.0, 8.25], [0.0, -1.0, 0.0], 8.0)
        .expect("重入后碰撞体必须命中新落下的边界砖块");
    assert!(hit.is_block);
    assert_eq!(hit.hit_voxel, [31, 28, 16]);
}

#[test]
fn hysteresis_and_stale_delivered_foldback_rebuilds_after_edit_and_reuses_unchanged() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };
    let generator = TerrainGenerator::new(TerrainConfig::default());

    // 1. max_lod=0 滞回区：未编辑折返零构网直接复用；滞回期间编辑后折返自动识别并保持 render/collider 同源。
    let mut hyst =
        WorldStreamer::new(generator, m1_config(32, 2)).with_content(Arc::clone(&content));
    let center = ChunkCoord::new(0, 0, 0);
    hyst.update_focus(center, 1);
    let mut ev = Vec::new();
    hyst.wait_until_idle(&mut ev);
    let arc_init = Arc::clone(hyst.shared_l0_geometry(center).unwrap());
    assert!(!arc_init.is_empty());

    // 移出 desired 但仍在 hysteresis_l0 内，再未编辑折返：零构网、零 MeshReady、Arc 指针完全不变。
    hyst.update_focus(ChunkCoord::new(-2, 0, 0), 1);
    assert!(hyst.hysteresis_l0.contains(&center));
    ev.clear();
    hyst.wait_until_idle(&mut ev);
    ev.clear();
    hyst.update_focus(center, 1);
    hyst.wait_until_idle(&mut ev);
    assert!(
        !ev.iter().any(
            |e| matches!(e, WorldEvent::MeshReady { coord, .. } if *coord == LodCoord::l0(center))
        ),
        "滞回区未编辑折返不得重复构网并重发 MeshReady"
    );
    assert!(Arc::ptr_eq(
        hyst.shared_l0_geometry(center).unwrap(),
        &arc_init
    ));

    // 再次退入滞回区，期间编辑 center 自身并折返：必须交付新几何且碰撞与渲染同源。
    hyst.update_focus(ChunkCoord::new(-2, 0, 0), 1);
    hyst.wait_until_idle(&mut ev);
    assert!(hyst.hysteresis_l0.contains(&center));
    let _ = hyst
        .commit_vdb_edits(&[(WorldVoxel::new(16, 28, 16), brick_sample)])
        .unwrap();
    ev.clear();
    hyst.update_focus(center, 1);
    hyst.wait_until_idle(&mut ev);
    let arc_edited = Arc::clone(hyst.shared_l0_geometry(center).unwrap());
    assert!(!Arc::ptr_eq(&arc_init, &arc_edited));
    assert!(Arc::ptr_eq(
        hyst.collider().get(center).unwrap().geometry(),
        &arc_edited
    ));
    let hit = hyst
        .collider()
        .raycast([8.25, 16.0, 8.25], [0.0, -1.0, 0.0], 8.0)
        .expect("滞回区编辑折返后必须命中新砖块");
    assert!(hit.is_block);
    assert_eq!(hit.hit_voxel, [16, 28, 16]);

    // 2. max_lod=1 待粗化滞留区（stale_delivered）：chunk 已卸载但旧网格仍滞留时编辑并折返，
    // 必须立即判失效（不可报 Ready），折返后自动重载重建而非复用旧网格。
    let mut stale_s =
        WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));
    let near_view = LodViewParams {
        camera_pos: [8.0, 12.0, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 360.0,
        max_lod: 1,
        quality: LodQuality::Low,
        root_radius: 4,
    };
    let far_view = LodViewParams {
        camera_pos: [72.0, 12.0, 8.0],
        ..near_view
    };
    stale_s.update_view(near_view);
    ev.clear();
    stale_s.wait_until_idle(&mut ev);

    // 冻结构网并切换至 far_view，挑选一个实际进入 stale_delivered 的完整非空 L0 块。
    stale_s.set_in_flight_limits(16, 0);
    stale_s.update_view(far_view);
    let candidate = stale_s
        .stale_delivered
        .iter()
        .copied()
        .filter_map(|lod| (lod.level == 0).then_some(lod.coord))
        .find(|&c| {
            stale_s
                .l0_geometries
                .get(&c)
                .is_some_and(|s| !s.geometry.is_empty())
        })
        .expect("切换至 far_view 后应存在进入 stale_delivered 的完整非空 L0 块");
    let stale_before = Arc::clone(stale_s.shared_l0_geometry(candidate).unwrap());
    assert!(!stale_s.chunks.contains_key(&candidate));

    // 滞留期间经 VDB 编辑该块：统一印记立即判失效，碰撞就绪降级为 Loading 且 shared_l0_geometry 返回 None。
    let orig = candidate.origin_voxel().unwrap();
    let _ = stale_s
        .commit_vdb_edits(&[(
            WorldVoxel::new(orig[0] + 16, orig[1] + 28, orig[2] + 16),
            brick_sample,
        )])
        .unwrap();
    assert_eq!(
        stale_s.chunk_collision_readiness(candidate),
        AabbCollisionReadiness::Loading,
        "滞留区编辑失效后不得继续以过期网格报告 Ready"
    );
    assert!(stale_s.shared_l0_geometry(candidate).is_none());

    // 恢复构网并立刻折返 near_view：必须自动重载重建，绝不复用编辑前旧 Arc，且同步补推光照切片。
    stale_s.set_in_flight_limits(16, 16);
    ev.clear();
    stale_s.update_view(near_view);
    stale_s.wait_until_idle(&mut ev);

    let stale_after = Arc::clone(stale_s.shared_l0_geometry(candidate).unwrap());
    assert!(
        !Arc::ptr_eq(&stale_before, &stale_after),
        "stale_delivered 期间编辑后折返必须自动重建新几何"
    );
    assert!(
        ev.iter()
            .any(|e| matches!(e, WorldEvent::LightUpdated(t) if t.coord == candidate)),
        "stale_delivered 折返重载后必须推送光照切片"
    );
    assert_eq!(
        stale_s.chunk_collision_readiness(candidate),
        AabbCollisionReadiness::Ready
    );
}

#[test]
fn l0_input_closure_builds_complete_edge_chunks_at_radius_1_and_allows_walking_across_border() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, m1_config(32, 0));

    let center = ChunkCoord::new(0, 0, 0);
    let edge = ChunkCoord::new(1, 0, 0);
    let outer_supply = ChunkCoord::new(2, 0, 0);

    // --radius 1 --lod-max 0：外侧非均匀邻居 outer_supply 无视觉需求，但 G->D 闭包自动供给数据，
    // 边缘目标块 edge 直接产出完整 27 邻域有效几何，绝不产残缺临时网格。
    streamer.update_focus(center, 1);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);

    assert!(streamer.chunks.contains_key(&edge));
    assert!(
        !streamer.chunks.contains_key(&outer_supply),
        "纯数据供给块不得进入视觉驻留 chunks"
    );
    assert!(
        !streamer.is_desired_l0(outer_supply),
        "纯数据供给块绝不得递归加入视觉需求"
    );
    assert!(
        !streamer.delivered[0].contains(&outer_supply),
        "纯数据供给块绝不得生成网格并交付视觉"
    );
    assert!(
        !streamer.collider().contains(outer_supply),
        "纯数据供给块绝不得生成碰撞体"
    );
    assert!(
        streamer.l0_supply_chunks.is_empty() && streamer.supply_refcounts.is_empty(),
        "收敛后纯数据供给缓存与引用计数必须全部归零回收"
    );

    let edge_at_r1 = Arc::clone(
        streamer
            .shared_l0_geometry(edge)
            .expect("radius=1 边缘块必须通过完整 27 邻域认证"),
    );
    assert!(!edge_at_r1.is_empty());
    assert_eq!(
        streamer.chunk_collision_readiness(edge),
        AabbCollisionReadiness::Ready
    );

    // 与直接把焦点放在 edge（视觉全覆盖其 27 邻域）构建的参考几何逐顶点/逐索引比对完全一致。
    let mut ref_streamer = WorldStreamer::new(generator, m1_config(32, 0));
    ref_streamer.update_focus(edge, 1);
    let mut ref_ev = Vec::new();
    ref_streamer.wait_until_idle(&mut ref_ev);
    let edge_ref = ref_streamer.shared_l0_geometry(edge).unwrap();
    assert_eq!(edge_at_r1.vertices, edge_ref.vertices);
    assert_eq!(edge_at_r1.indices, edge_ref.indices);

    // 角色在 x=15.8m（扫掠 AABB 跨越 center 与 edge 边界）必须报告 Ready 且步行跨界不冻结。
    let ground_y = streamer
        .collider()
        .raycast([15.8, 32.0, 8.0], [0.0, -1.0, 0.0], 48.0)
        .expect("x=15.8m 处必须命中有效地表")
        .point_m[1];
    let mut char_state = crate::CharacterState {
        feet_pos: [15.8, ground_y + 0.05, 8.0],
        velocity: [4.0, 0.0, 0.0],
        grounded: true,
        ground_normal: [0.0, 1.0, 0.0],
    };
    let input = crate::CharacterInput {
        move_xz: [1.0, 0.0],
        ..Default::default()
    };
    let (smin, smax) = crate::character_sweep_aabb(&char_state, input, 1.0 / 60.0);
    assert!(smin[0] < 16.0 && smax[0] > 16.0);
    assert_eq!(
        streamer.aabb_collision_readiness(smin, smax),
        AabbCollisionReadiness::Ready,
        "radius=1 lod_max=0 跨界扫掠 AABB 必须立即 Ready，不得冻结"
    );
    for _ in 0..15 {
        crate::step_character(&mut char_state, input, 1.0 / 60.0, streamer.collider());
    }
    assert!(
        char_state.feet_pos[0] > 16.05,
        "角色应顺利跨过 x=16.0m 区块边界而不冻结，实际 x={}",
        char_state.feet_pos[0]
    );

    // 远移卸载：完整边缘块与中心块均可正常回填 MeshLruCache，折返直接复用同一 Arc。
    streamer.update_focus(ChunkCoord::new(100, 0, 0), 0);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.mesh_cache.contains_l0(center));
    assert!(streamer.mesh_cache.contains_l0(edge));

    streamer.update_focus(center, 1);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(Arc::ptr_eq(
        streamer.shared_l0_geometry(edge).unwrap(),
        &edge_at_r1
    ));
}

#[test]
fn cross_consumer_physics_retention_shares_arc_across_visual_unload_and_invalidates_on_edit() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer =
        WorldStreamer::new(generator, m1_config(32, 0)).with_content(Arc::clone(&content));

    let target = ChunkCoord::new(0, 0, 0);
    streamer.update_focus(target, 2);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);
    let render_arc1 = Arc::clone(streamer.shared_l0_geometry(target).unwrap());
    assert!(!render_arc1.is_empty());

    // 1. 物理消费者保活 target：与渲染直接共享同一 Arc，并触发一次射线以懒建 BVH。
    assert_eq!(
        streamer.retain_l0_collision(target),
        AabbCollisionReadiness::Ready,
        "已完整就绪的健康块保活应立即返回 Ready 并共享几何"
    );
    let phys_arc1 = Arc::clone(streamer.shared_l0_geometry(target).unwrap());
    assert!(Arc::ptr_eq(&phys_arc1, &render_arc1));
    assert!(streamer.is_l0_collision_retained(target));
    assert!(
        streamer
            .collider()
            .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
            .is_some()
    );
    let bvh_count_before_unload = streamer.collider().built_bvh_count();
    assert!(bvh_count_before_unload >= 1);

    // 2. 视觉卸载 target，同时主动清空 LRU 缓存以证明复用来自跨消费者共享槽位而非 LRU。
    streamer.update_focus(ChunkCoord::new(100, 0, 0), 0);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    streamer.mesh_cache.clear();

    assert!(!streamer.delivered[0].contains(&target));
    assert!(streamer.is_l0_collision_retained(target));
    assert_eq!(
        streamer.chunk_collision_readiness(target),
        AabbCollisionReadiness::Ready
    );
    assert!(streamer.collider().contains(target));
    assert_eq!(
        streamer.collider().built_bvh_count(),
        1,
        "视觉卸载期间物理仍持有，碰撞体与已懒建 BVH 必须保留"
    );

    // 3. 视觉重新进入 target：零构网直接复用物理持有的同一 Arc，BVH 不被重置。
    streamer.update_focus(target, 2);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    let delivered_arc = ev
        .iter()
        .find_map(|e| match e {
            WorldEvent::MeshReady { coord, geometry } if *coord == LodCoord::l0(target) => {
                Some(Arc::clone(geometry))
            }
            WorldEvent::MeshSwap(batch) => batch
                .install
                .iter()
                .find(|(c, _)| *c == LodCoord::l0(target))
                .map(|(_, g)| Arc::clone(g)),
            _ => None,
        })
        .expect("视觉重入必须投递 target 的 MeshReady");
    assert!(
        Arc::ptr_eq(&delivered_arc, &phys_arc1),
        "视觉卸载但物理持有期间输入未变，视觉重入必须直接复用同一 Arc"
    );
    assert_eq!(streamer.collider().built_bvh_count(), 1);

    // 4. 再次视觉卸载，期间经 VDB 编辑 target：物理持有槽位自动失效并刷新碰撞体，
    // 随后视觉重入直接共享刷新后的新 Arc。
    streamer.update_focus(ChunkCoord::new(100, 0, 0), 0);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(!streamer.delivered[0].contains(&target));

    let edit_v = WorldVoxel::new(16, 28, 16);
    let _ = streamer
        .commit_vdb_edits(&[(
            edit_v,
            VoxelSample {
                block: brick,
                ..VoxelSample::AIR
            },
        )])
        .unwrap();
    let phys_arc2 = Arc::clone(streamer.shared_l0_geometry(target).unwrap());
    assert!(!Arc::ptr_eq(&phys_arc1, &phys_arc2));
    let post_edit_hit = streamer
        .collider()
        .raycast([8.25, 16.0, 8.25], [0.0, -1.0, 0.0], 8.0)
        .expect("视觉卸载期编辑后物理碰撞体必须立即命中新砖块");
    assert!(post_edit_hit.is_block);
    assert_eq!(post_edit_hit.hit_voxel, [16, 28, 16]);

    streamer.update_focus(target, 2);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(Arc::ptr_eq(
        streamer.shared_l0_geometry(target).unwrap(),
        &phys_arc2
    ));
    assert!(Arc::ptr_eq(
        streamer.collider().get(target).unwrap().geometry(),
        &phys_arc2
    ));

    // 5. 视觉卸载后释放物理保活：碰撞体回收，且完整有效的新网格自动回填至 LRU。
    streamer.update_focus(ChunkCoord::new(100, 0, 0), 0);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(!streamer.mesh_cache.contains_l0(target));
    streamer.release_l0_collision(target);
    assert!(!streamer.is_l0_collision_retained(target));
    assert!(!streamer.collider().contains(target));
    assert!(
        streamer.mesh_cache.contains_l0(target),
        "最后一位消费者释放后，完整且有效的 L0 网格应回填至 MeshLruCache"
    );
}

#[test]
fn light_tiles_push_consistently_across_cache_restore_and_hysteresis_foldback() {
    let content = ContentRegistry::builtin_core_arc();
    let lantern = content.block_id_by_name("core:lantern_stone").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer =
        WorldStreamer::new(generator, m1_config(32, 0)).with_content(Arc::clone(&content));

    // 1. 聚焦地表与深岩混合区，确保同时包含非空亮区 (0, 0, 0) 与深层纯暗实心块 (0, -3, 0)。
    let lit_chunk = ChunkCoord::new(0, 0, 0);
    let dark_chunk = ChunkCoord::new(0, -3, 0);
    streamer.update_focus(ChunkCoord::new(0, -1, 0), 2);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.shared_l0_geometry(lit_chunk).is_some());
    assert!(streamer.shared_l0_geometry(dark_chunk).is_some());

    // 在 lit_chunk 放置灯笼石产生明确 RGB 光照，再整体远移卸载使两者进入 LRU 并发出 LightUnloaded。
    let _ = streamer.edit_block([16, 26, 16], lantern);
    let lit_arc_before = Arc::clone(streamer.shared_l0_geometry(lit_chunk).unwrap());

    streamer.update_focus(ChunkCoord::new(100, 0, 0), 0);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.mesh_cache.contains_l0(lit_chunk));
    assert!(streamer.mesh_cache.contains_l0(dark_chunk));
    assert!(
        ev.iter()
            .any(|e| matches!(e, WorldEvent::LightUnloaded(c) if *c == lit_chunk))
    );
    assert!(
        ev.iter()
            .any(|e| matches!(e, WorldEvent::LightUnloaded(c) if *c == dark_chunk))
    );

    // 2. 折返触发 LRU 缓存恢复：几何零构网复用原 Arc，同时亮块与纯暗块均不得遗漏首次 LightUpdated 推送。
    streamer.update_focus(ChunkCoord::new(0, -1, 0), 2);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(
        Arc::ptr_eq(
            streamer.shared_l0_geometry(lit_chunk).unwrap(),
            &lit_arc_before
        ),
        "缓存恢复应零构网复用原 Arc"
    );
    assert!(
        ev.iter()
            .any(|e| matches!(e, WorldEvent::LightUpdated(t) if t.coord == lit_chunk)),
        "缓存恢复后发光块必须重新推送光照切片"
    );
    assert!(
        ev.iter()
            .any(|e| matches!(e, WorldEvent::LightUpdated(t) if t.coord == dark_chunk)),
        "缓存恢复后纯暗实心块同样必须推送首次光照切片以覆写环形槽位"
    );
    assert!(
        streamer.light_sample_at(lit_chunk, [8, 13, 8]).unwrap()[0] > 0,
        "缓存恢复后灯笼石 RGB 光照值必须保持一致"
    );
    assert!(!streamer.light.has_unpushed_tiles());
    assert!(streamer.is_idle());

    // 3. 真正 unload_hysteresis > 0 滞回区编辑折返光照切片推送回归：
    // 退入滞回区未编辑折返零冗余推送；滞回期间放置光源或挖通深层暗块后必须立即推送光照切片且折返保持一致。
    let mut hyst =
        WorldStreamer::new(generator, m1_config(32, 2)).with_content(Arc::clone(&content));
    hyst.update_focus(ChunkCoord::new(0, -1, 0), 2);
    ev.clear();
    hyst.wait_until_idle(&mut ev);
    assert!(hyst.chunks.contains_key(&lit_chunk));
    assert!(hyst.chunks.contains_key(&dark_chunk));

    // 移出 desired 但留在滞回区 (hysteresis_l0)：chunks 与光照仍在驻留，未编辑折返不重推。
    hyst.update_focus(ChunkCoord::new(-3, -1, 0), 2);
    ev.clear();
    hyst.wait_until_idle(&mut ev);
    assert!(hyst.hysteresis_l0.contains(&lit_chunk));
    assert!(hyst.hysteresis_l0.contains(&dark_chunk));

    ev.clear();
    hyst.update_focus(ChunkCoord::new(0, -1, 0), 2);
    hyst.wait_until_idle(&mut ev);
    assert!(
        !ev.iter()
            .any(|e| matches!(e, WorldEvent::LightUpdated(t) if t.coord == lit_chunk || t.coord == dark_chunk)),
        "滞回区未编辑折返不得重复推送光照切片"
    );

    // 再次退入滞回区，期间同时在 lit_chunk 放灯笼石、在深层纯暗块 dark_chunk 挖出空气洞改变不透明掩码。
    hyst.update_focus(ChunkCoord::new(-3, -1, 0), 2);
    ev.clear();
    hyst.wait_until_idle(&mut ev);
    assert!(hyst.hysteresis_l0.contains(&lit_chunk));
    assert!(hyst.hysteresis_l0.contains(&dark_chunk));

    let dark_orig = dark_chunk.origin_voxel().unwrap();
    let (edit_outcome, _) = hyst
        .commit_vdb_edits(&[
            (
                WorldVoxel::new(16, 26, 16),
                VoxelSample {
                    block: lantern,
                    ..VoxelSample::AIR
                },
            ),
            (
                WorldVoxel::new(dark_orig[0] + 8, dark_orig[1] + 8, dark_orig[2] + 8),
                VoxelSample::AIR,
            ),
        ])
        .unwrap();
    assert!(
        edit_outcome
            .updated_lights
            .iter()
            .any(|t| t.coord == lit_chunk),
        "滞回区放置灯笼石必须立即推送 lit_chunk 光照切片"
    );
    assert!(
        edit_outcome
            .updated_lights
            .iter()
            .any(|t| t.coord == dark_chunk),
        "滞回区深层暗块挖洞改变 opaque 掩码必须立即推送 dark_chunk 光照切片"
    );

    // 折返焦点并收敛：光源 RGB 光照保持一致，无未推送残留且达到 idle。
    ev.clear();
    hyst.update_focus(ChunkCoord::new(0, -1, 0), 2);
    hyst.wait_until_idle(&mut ev);
    assert!(
        hyst.light_sample_at(lit_chunk, [8, 13, 8]).unwrap()[0] > 0,
        "滞回区编辑折返后灯笼石 RGB 光照必须保持生效"
    );
    assert!(!hyst.light.has_unpushed_tiles());
    assert!(hyst.is_idle());
}

#[test]
fn single_flight_l0_mesh_deduplicates_queued_running_and_pending_poll_with_exact_build_count_one() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let target = ChunkCoord::new(0, 0, 0);
    let target_lod = LodCoord::l0(target);
    let collect_l0_mesh_events = |events: &[WorldEvent]| -> Vec<Arc<SurfaceGeometry>> {
        let mut out = Vec::new();
        for e in events {
            match e {
                WorldEvent::MeshReady { coord, geometry } if *coord == target_lod => {
                    out.push(Arc::clone(geometry));
                }
                WorldEvent::MeshSwap(batch) => {
                    for (c, g) in &batch.install {
                        if *c == target_lod {
                            out.push(Arc::clone(g));
                        }
                    }
                }
                _ => {}
            }
        }
        out
    };
    let drive_until = |streamer: &mut WorldStreamer,
                       ev: &mut Vec<WorldEvent>,
                       pred: &dyn Fn(&WorldStreamer) -> bool| {
        streamer.poll(ev);
        while !pred(streamer) {
            let done = streamer
                .done_rx
                .recv()
                .expect("等待后台任务推进时通道不得提前关闭");
            let mut flush = streamer.handle_done(done, ev);
            while let Ok(more) = streamer.done_rx.try_recv() {
                flush |= streamer.handle_done(more, ev);
            }
            flush |= streamer.dispatch_pending(ev);
            if flush {
                streamer.flush_ready_transitions(ev);
            }
        }
    };

    // 态 1：已排队（ready_mesh，物理保底槽已满且视觉背压）时物理申请 -> 合并等待并提升优先级，绝不另起同步构网，最终构建次数严格为 1。
    {
        let hook = L0MeshTestHook::new();
        let mut streamer = WorldStreamer::new(generator, m1_config(16, 0));
        streamer.set_mesh_test_hook(Arc::clone(&hook));
        streamer.set_in_flight_limits(16, 0);
        streamer.update_focus(target, 0);
        let mut ev = Vec::new();
        drive_until(&mut streamer, &mut ev, &|s| s.ready_mesh.contains(&target));
        assert_eq!(hook.build_count(target), 0);

        // 占满视觉背压下物理保底槽，验证 target 仍停留在 ready_mesh 合并等待且提升优先级。
        let blockers = [ChunkCoord::new(100, 0, 0), ChunkCoord::new(101, 0, 0)];
        for (idx, &b) in blockers.iter().enumerate() {
            streamer.physics_l0_demand.insert(b, PHYSICS_HOLD_MANUAL);
            streamer.in_flight_mesh.insert(
                b,
                InFlightL0Mesh {
                    ticket: 90_000 + idx as u64,
                    input_rev: 0,
                    fault_degraded: false,
                    physics_producer: true,
                },
            );
        }

        assert_eq!(
            streamer.retain_l0_collision(target),
            AabbCollisionReadiness::Loading,
            "已排队状态下物理申请必须合并进入 single-flight，绝不另起同步构网"
        );
        assert_eq!(hook.build_count(target), 0);
        assert!(streamer.priority_l0_mesh.contains(&target));

        for b in blockers {
            streamer.physics_l0_demand.remove(&b);
            streamer.in_flight_mesh.remove(&b);
        }
        streamer.set_in_flight_limits(16, 16);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert_eq!(
            hook.build_count(target),
            1,
            "已排队态合并后实际构网次数必须严格为 1"
        );
        let delivered = collect_l0_mesh_events(&ev);
        assert_eq!(delivered.len(), 1);
        let shared = Arc::clone(streamer.shared_l0_geometry(target).unwrap());
        assert!(Arc::ptr_eq(&delivered[0], &shared));
        assert!(Arc::ptr_eq(
            streamer.collider().get(target).unwrap().geometry(),
            &shared
        ));
        assert_eq!(
            streamer.chunk_collision_readiness(target),
            AabbCollisionReadiness::Ready
        );
    }

    // 态 2：正在后台执行（worker 确定性暂停在 L0MeshPauseGate 内）时物理申请 -> 合并等待同一在途任务，零死锁、零二次构网。
    {
        let hook = L0MeshTestHook::new();
        let gate = hook.install_gate(target);
        let mut streamer = WorldStreamer::new(generator, m1_config(16, 0));
        streamer.set_mesh_test_hook(Arc::clone(&hook));
        streamer.update_focus(target, 0);
        let mut ev = Vec::new();
        drive_until(&mut streamer, &mut ev, &|s| {
            s.in_flight_mesh.contains_key(&target)
        });
        gate.wait_entered();
        assert_eq!(hook.build_count(target), 0);

        assert_eq!(
            streamer.retain_l0_collision(target),
            AabbCollisionReadiness::Loading,
            "正在执行态下物理申请必须合并等待同一在途任务，不得另起构网"
        );
        assert!(streamer.is_l0_collision_retained(target));
        assert_eq!(hook.build_count(target), 0);

        gate.release();
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert_eq!(
            hook.build_count(target),
            1,
            "正在执行态合并后实际构网次数必须严格为 1"
        );
        let delivered = collect_l0_mesh_events(&ev);
        assert_eq!(delivered.len(), 1);
        let shared = Arc::clone(streamer.shared_l0_geometry(target).unwrap());
        assert!(Arc::ptr_eq(&delivered[0], &shared));
        assert!(Arc::ptr_eq(
            streamer.collider().get(target).unwrap().geometry(),
            &shared
        ));
    }

    // 态 3：已完成待 poll 接收（worker 已 send 回包进通道，主线程尚未 poll）时物理申请 -> 直接收割复用，绝不启动新构网。
    {
        let hook = L0MeshTestHook::new();
        let gate = hook.install_gate(target);
        let mut streamer = WorldStreamer::new(generator, m1_config(16, 0));
        streamer.set_mesh_test_hook(Arc::clone(&hook));
        streamer.update_focus(target, 0);
        let mut ev = Vec::new();
        drive_until(&mut streamer, &mut ev, &|s| {
            s.in_flight_mesh.contains_key(&target)
        });
        gate.wait_entered();
        gate.release();
        gate.wait_sent();
        assert_eq!(hook.build_count(target), 1);

        assert_eq!(
            streamer.retain_l0_collision(target),
            AabbCollisionReadiness::Ready,
            "已完成待 poll 态下物理申请必须直接复用已就绪结果，绝不启动第二遍构网"
        );
        let shared_immediate = Arc::clone(streamer.shared_l0_geometry(target).unwrap());
        assert!(Arc::ptr_eq(
            streamer.collider().get(target).unwrap().geometry(),
            &shared_immediate
        ));

        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert_eq!(
            hook.build_count(target),
            1,
            "已完成待 poll 态复用后实际构网次数必须严格保持为 1"
        );
        let delivered = collect_l0_mesh_events(&ev);
        assert_eq!(delivered.len(), 1);
        assert!(Arc::ptr_eq(&delivered[0], &shared_immediate));
    }
}

#[test]
fn visual_unload_during_in_flight_l0_mesh_keeps_producer_alive_for_retained_physics() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let target = ChunkCoord::new(0, 0, 0);
    let hook = L0MeshTestHook::new();
    let gate = hook.install_gate(target);

    let mut streamer = WorldStreamer::new(generator, m1_config(16, 0));
    streamer.set_mesh_test_hook(Arc::clone(&hook));
    streamer.update_focus(target, 0);
    let mut ev = Vec::new();
    streamer.poll(&mut ev);
    while !streamer.in_flight_mesh.contains_key(&target) {
        let done = streamer.done_rx.recv().unwrap();
        let mut flush = streamer.handle_done(done, &mut ev);
        while let Ok(more) = streamer.done_rx.try_recv() {
            flush |= streamer.handle_done(more, &mut ev);
        }
        flush |= streamer.dispatch_pending(&mut ev);
        if flush {
            streamer.flush_ready_transitions(&mut ev);
        }
    }
    gate.wait_entered();

    // 1. 后台构网执行期间，物理申请合并进同一个 single-flight 任务。
    assert_eq!(
        streamer.retain_l0_collision(target),
        AabbCollisionReadiness::Loading
    );
    assert!(streamer.is_l0_collision_retained(target));

    // 2. 视觉在后台构网完成前远移卸载 target：任务必须继续为物理存活，绝不可被视觉卸载取消或丢弃回包。
    streamer.update_focus(ChunkCoord::new(100, 0, 0), 0);
    assert!(!streamer.is_desired_l0(target));
    assert!(
        streamer.in_flight_mesh.contains_key(&target),
        "视觉卸载但物理仍持有时，在途单飞构网任务必须继续存活"
    );

    // 3. 放行后台任务并收敛：物理最终收到完整有效结果（绝不永久 Loading），且不向已卸载视觉错发 MeshReady。
    gate.release();
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.is_idle());
    assert_eq!(hook.build_count(target), 1);
    assert!(!streamer.delivered[0].contains(&target));
    assert!(
        !ev.iter().any(|e| matches!(
            e,
            WorldEvent::MeshReady { coord, .. } if *coord == LodCoord::l0(target)
        )),
        "视觉已卸载后不得再向视觉层错发 MeshReady"
    );
    assert_eq!(
        streamer.chunk_collision_readiness(target),
        AabbCollisionReadiness::Ready,
        "物理仍持有时最终必须收敛为 Ready，绝不可永久停在 Loading"
    );
    let phys_geom = Arc::clone(
        streamer
            .shared_l0_geometry(target)
            .expect("物理保活最终必须获得有效共享几何"),
    );
    assert!(!phys_geom.is_empty());
    assert!(Arc::ptr_eq(
        streamer.collider().get(target).unwrap().geometry(),
        &phys_geom
    ));
}

#[test]
fn cold_edit_refreshes_retained_stale_delivered_and_invalidates_queued_lru_mesh_ready() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };
    let generator = TerrainGenerator::new(TerrainConfig::default());

    // 1. stale_delivered（体素已卸、visual_held 仍在）先物理保活再冷编辑，随后粗化完成最终卸载视觉：
    // 冷编辑必须立即刷新共享几何与碰撞体；粗化卸载视觉不得移除仍保活的碰撞体。
    {
        let mut streamer =
            WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));
        let near_view = LodViewParams {
            camera_pos: [8.0, 12.0, 8.0],
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 360.0,
            max_lod: 1,
            quality: LodQuality::Low,
            root_radius: 4,
        };
        let far_view = LodViewParams {
            camera_pos: [72.0, 12.0, 8.0],
            ..near_view
        };
        streamer.update_view(near_view);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        streamer.set_in_flight_limits(16, 0);
        streamer.update_view(far_view);
        let candidate = streamer
            .stale_delivered
            .iter()
            .copied()
            .filter_map(|lod| (lod.level == 0).then_some(lod.coord))
            .find(|&c| {
                streamer
                    .l0_geometries
                    .get(&c)
                    .is_some_and(|s| !s.geometry.is_empty())
            })
            .expect("应存在进入 stale_delivered 的完整非空 L0 块");
        assert!(!streamer.chunks.contains_key(&candidate));

        assert_eq!(
            streamer.retain_l0_collision(candidate),
            AabbCollisionReadiness::Ready,
            "stale_delivered 健康完整块保活必立即 Ready"
        );
        let retained_before = Arc::clone(streamer.shared_l0_geometry(candidate).unwrap());
        assert!(streamer.l0_geometries[&candidate].visual_held);
        assert!(streamer.l0_geometries[&candidate].physics_held);

        let orig = candidate.origin_voxel().unwrap();
        let edit_v = WorldVoxel::new(orig[0] + 16, orig[1] + 28, orig[2] + 16);
        let _ = streamer
            .commit_vdb_edits(&[(edit_v, brick_sample)])
            .unwrap();

        let retained_after = Arc::clone(
            streamer
                .shared_l0_geometry(candidate)
                .expect("保活中的 stale_delivered 块冷编辑后必须立即刷新为有效完整几何"),
        );
        assert!(!Arc::ptr_eq(&retained_before, &retained_after));
        assert_eq!(
            streamer.chunk_collision_readiness(candidate),
            AabbCollisionReadiness::Ready
        );
        let ray_origin = [
            (edit_v.x as f32 + 0.5) * 0.5,
            (edit_v.y as f32 + 4.0) * 0.5,
            (edit_v.z as f32 + 0.5) * 0.5,
        ];
        let hit = streamer
            .collider()
            .raycast(ray_origin, [0.0, -1.0, 0.0], 8.0)
            .expect("冷编辑后碰撞体必须立即命中新砖块而非旧面");
        assert!(hit.is_block);
        assert_eq!(hit.hit_voxel, [edit_v.x, edit_v.y, edit_v.z]);

        // 恢复构网并让粗化完成最终卸载视觉：视觉卸载且物理保活与新碰撞体完整保留。
        streamer.set_in_flight_limits(16, 16);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(
            !streamer.delivered[0].contains(&candidate),
            "粗化完成后 stale_delivered 视觉槽位必须正常卸载而不泄漏"
        );
        assert!(streamer.is_l0_collision_retained(candidate));
        assert!(Arc::ptr_eq(
            streamer.shared_l0_geometry(candidate).unwrap(),
            &retained_after
        ));
        let hit_after_unload = streamer
            .collider()
            .raycast(ray_origin, [0.0, -1.0, 0.0], 8.0)
            .expect("粗化最终卸载视觉后仍保活的碰撞体不得被移除");
        assert!(hit_after_unload.is_block);
        assert_eq!(hit_after_unload.hit_voxel, [edit_v.x, edit_v.y, edit_v.z]);
    }

    // 2. LRU 命中后首次 poll 前冷编辑：必须使 pending_events 中已排队的旧 MeshReady 失效，
    // 绝不在 poll() 时发出编辑前旧 Arc，并最终交付新几何。
    {
        let mut streamer =
            WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));
        let target = ChunkCoord::new(0, 0, 0);
        let target_lod = LodCoord::l0(target);
        streamer.update_focus(target, 1);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);
        let arc_old = Arc::clone(streamer.shared_l0_geometry(target).unwrap());

        // 远移卸载进入 LRU。
        streamer.update_focus(ChunkCoord::new(100, 0, 0), 0);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.mesh_cache.contains_l0(target));

        // 折返命中 LRU（旧 MeshReady 已排入 pending_events，但尚未 poll 且 chunks 无 target）。
        streamer.update_focus(target, 1);
        assert!(!streamer.chunks.contains_key(&target));
        assert!(streamer.pending_events.iter().any(|e| matches!(
            e,
            WorldEvent::MeshReady { coord, geometry }
                if *coord == target_lod && Arc::ptr_eq(geometry, &arc_old)
        )));

        // 首次 poll 前经 VDB 冷编辑 target（含编辑已激活脏块从而不触发 coverage_changed 的纯冷路径）：
        let edit_v = WorldVoxel::new(16, 28, 16);
        let _ = streamer
            .commit_vdb_edits(&[(edit_v, brick_sample)])
            .unwrap();
        assert!(
            !streamer.pending_events.iter().any(|e| matches!(
                e,
                WorldEvent::MeshReady { coord, geometry }
                    if *coord == target_lod && Arc::ptr_eq(geometry, &arc_old)
            )),
            "冷编辑必须立即撤销 pending_events 中已排队的编辑前旧 MeshReady"
        );
        assert!(
            streamer
                .collider()
                .get(target)
                .is_none_or(|c| !Arc::ptr_eq(c.geometry(), &arc_old)),
            "冷编辑后碰撞体绝不得残留编辑前旧 Arc"
        );

        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(
            !ev.iter().any(|e| matches!(
                e,
                WorldEvent::MeshReady { coord, geometry }
                    if *coord == target_lod && Arc::ptr_eq(geometry, &arc_old)
            )),
            "LRU 命中后首次 poll 前冷编辑绝不得再发出编辑前旧 MeshReady"
        );
        let fresh_arc = Arc::clone(streamer.shared_l0_geometry(target).unwrap());
        assert!(!Arc::ptr_eq(&fresh_arc, &arc_old));
        let hit = streamer
            .collider()
            .raycast([8.25, 16.0, 8.25], [0.0, -1.0, 0.0], 8.0)
            .expect("收敛后碰撞体必须命中新砖块");
        assert!(hit.is_block);
        assert_eq!(hit.hit_voxel, [16, 28, 16]);

        // 再验证一次：target 命中 LRU 后仍在后台生成（不在 chunks），首次 poll 前冷编辑其 +X 邻块边界
        // (x=32，跨界影响 target 但不把 target 自身装入 chunks)：旧待发 MeshReady 与旧碰撞体必须立即失效清空。
        let mut s2 =
            WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));
        s2.update_focus(target, 1);
        ev.clear();
        s2.wait_until_idle(&mut ev);
        let arc_init = Arc::clone(s2.shared_l0_geometry(target).unwrap());

        s2.update_focus(ChunkCoord::new(100, 0, 0), 0);
        ev.clear();
        s2.wait_until_idle(&mut ev);
        assert!(s2.mesh_cache.contains_l0(target));

        s2.update_focus(target, 1);
        assert!(!s2.chunks.contains_key(&target));
        assert!(s2.pending_events.iter().any(|e| matches!(
            e,
            WorldEvent::MeshReady { coord, geometry }
                if *coord == target_lod && Arc::ptr_eq(geometry, &arc_init)
        )));

        // 在 +X 邻块 (1, 0, 0) 的 x=0 (world x=32) 放砖，跨界使 target 表面输入失效。
        let border_nb_v = WorldVoxel::new(32, 28, 16);
        let _ = s2.commit_vdb_edits(&[(border_nb_v, brick_sample)]).unwrap();
        assert!(!s2.chunks.contains_key(&target));
        assert!(s2.shared_l0_geometry(target).is_none());
        assert_eq!(
            s2.chunk_collision_readiness(target),
            AabbCollisionReadiness::Loading
        );
        assert!(!s2.collider().contains(target));
        assert!(
            !s2.pending_events.iter().any(|e| matches!(
                e,
                WorldEvent::MeshReady { coord, geometry }
                    if *coord == target_lod && Arc::ptr_eq(geometry, &arc_init)
            )),
            "跨界冷编辑后必须立即清空 pending_events 中已排队的旧 MeshReady"
        );

        ev.clear();
        s2.wait_until_idle(&mut ev);
        assert!(
            !ev.iter().any(|e| matches!(
                e,
                WorldEvent::MeshReady { coord, geometry }
                    if *coord == target_lod && Arc::ptr_eq(geometry, &arc_init)
            )),
            "后续 poll 绝不得发出编辑前旧 MeshReady"
        );
        let arc_rebuilt = Arc::clone(s2.shared_l0_geometry(target).unwrap());
        assert!(!Arc::ptr_eq(&arc_rebuilt, &arc_init));
        assert_eq!(
            s2.chunk_collision_readiness(target),
            AabbCollisionReadiness::Ready
        );
    }
}

#[test]
fn persisted_evicted_cold_neighbor_matches_resident_geometry_and_culls_seam_brick_face() {
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };
    let generator = TerrainGenerator::new(TerrainConfig::default());

    let center = ChunkCoord::new(0, 0, 0);
    let hot_a = ChunkCoord::new(1, 0, 0);
    let cold_b = ChunkCoord::new(2, 0, 0);

    // 统计 hot_a 局部体素 (31, 28, 16) 在 +X 边界（局部 x=32.0, y∈[28,29], z∈[16,17]）处朝 +X 的贴合面顶点数。
    // 注意：SurfaceGeometry 顶点坐标为局部体素单位 [0..=32]，绝非世界米。
    let count_pos_x_seam_brick_verts = |geom: &SurfaceGeometry| -> usize {
        geom.vertices
            .iter()
            .filter(|v| {
                (v.position[0] - 32.0).abs() < 1e-4
                    && v.position[1] >= 28.0 - 1e-4
                    && v.position[1] <= 29.0 + 1e-4
                    && v.position[2] >= 16.0 - 1e-4
                    && v.position[2] <= 17.0 + 1e-4
                    && v.normal[0] > 0.5
            })
            .count()
    };

    // 1. 正对照（无邻砖）：仅在 A(x=31) 放砖时，边界 x=32.0 必须存在非零朝 +X 砖面顶点。
    {
        let mut ctrl =
            WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));
        ctrl.update_focus(center, 1);
        let mut ev = Vec::new();
        ctrl.wait_until_idle(&mut ev);
        let _ = ctrl.edit_block([63, 28, 16], brick);
        let ctrl_geom = ctrl.shared_l0_geometry(hot_a).unwrap();
        assert!(
            count_pos_x_seam_brick_verts(ctrl_geom) >= 4,
            "无邻砖正对照在局部 x=32.0 处必须保留完整朝 +X 砖面（至少 4 顶点）"
        );
    }

    // 2. 常驻参考世界：A 与 B 同时驻留，B(x=0) 有邻砖、A(x=31) 有边界砖且随后编辑 A 内部体素 (48, 28, 16)。
    let resident_ref_geom = {
        let mut r =
            WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));
        r.update_focus(hot_a, 1);
        let mut ev = Vec::new();
        r.wait_until_idle(&mut ev);
        assert!(r.chunks.contains_key(&hot_a));
        assert!(r.chunks.contains_key(&cold_b));
        let _ = r
            .commit_vdb_edits(&[
                (WorldVoxel::new(64, 28, 16), brick_sample),
                (WorldVoxel::new(63, 28, 16), brick_sample),
                (WorldVoxel::new(48, 28, 16), brick_sample),
            ])
            .unwrap();
        Arc::clone(r.shared_l0_geometry(hot_a).unwrap())
    };
    assert_eq!(
        count_pos_x_seam_brick_verts(&resident_ref_geom),
        0,
        "常驻参考世界在 A(x=31) 与 B(x=0) 砖块贴合面处不得多出朝 +X 内侧面"
    );

    // 3. 持久化并淘汰冷盘编辑邻居 B，随后仅驻留 A 并编辑 A 内部：
    // 同步重构必须从冷盘读取权威 B，与 B 常驻时几何逐顶点/逐索引完全一致且贴合面精确剔除。
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = TempDirGuard(std::env::temp_dir().join(format!(
        "verdantor_cold_neighbor_seam_{}_{nanos}",
        std::process::id()
    )));
    std::fs::create_dir_all(&dir.0).unwrap();

    let storage = Arc::new(
        WorldStorage::create_new(&dir.0, crate::WorldMeta::with_seed(generator.config().seed))
            .unwrap(),
    );
    let mut streamer = WorldStreamer::with_storage(generator, m1_config(16, 0), storage)
        .with_content(Arc::clone(&content));

    // 写 B(x=0) 邻砖与 A(x=31) 边界砖并落盘。
    streamer.update_focus(hot_a, 1);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);
    let _ = streamer
        .commit_vdb_edits(&[
            (WorldVoxel::new(64, 28, 16), brick_sample),
            (WorldVoxel::new(63, 28, 16), brick_sample),
        ])
        .unwrap();
    streamer.flush_storage().unwrap();

    // 切回焦点 center(radius=1)：hot_a 保持驻留，cold_b 被彻底淘汰出 chunks 与内存 vdb。
    streamer.update_focus(center, 1);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.chunks.contains_key(&hot_a));
    assert!(!streamer.chunks.contains_key(&cold_b));
    assert!(
        !streamer.vdb_present.contains(&cold_b),
        "已落盘邻居 B 必须已从内存 VDB 淘汰进入纯冷盘状态"
    );

    // 在冷盘邻居 B 缺席内存的状态下编辑热块 A 内部 (48, 28, 16)：
    let outcome = streamer.edit_block([48, 28, 16], brick);
    assert_eq!(outcome.modified_voxels, 1);
    let rebuilt_with_cold_b = Arc::clone(
        streamer
            .shared_l0_geometry(hot_a)
            .expect("冷盘邻居重构后热块 A 必须仍为完整有效共享几何"),
    );
    assert_eq!(
        count_pos_x_seam_brick_verts(&rebuilt_with_cold_b),
        0,
        "淘汰冷盘编辑邻居 B 后再改热块 A 内部，贴合面仍必须精确剔除"
    );
    assert_eq!(
        rebuilt_with_cold_b.vertices, resident_ref_geom.vertices,
        "冷盘邻居重构后顶点数据必须与 B 常驻时逐顶点严格一致"
    );
    assert_eq!(
        rebuilt_with_cold_b.indices, resident_ref_geom.indices,
        "冷盘邻居重构后三角形索引必须与 B 常驻时严格一致"
    );

    // 4. 暂存放行校验：若 staged_meshes 中的 L0 槽位印记已因版本递增失效，
    // flush_ready_transitions 绝不得放行过期暂存网格。
    let stale_geom = Arc::clone(&rebuilt_with_cold_b);
    let edge_lod = LodCoord::l0(hot_a);
    streamer.delivered[0].remove(&hot_a);
    streamer
        .staged_meshes
        .insert(edge_lod, Arc::clone(&stale_geom));
    streamer.bump_surface_input_revs([hot_a]);
    ev.clear();
    streamer.flush_ready_transitions(&mut ev);
    assert!(
        !streamer.delivered[0].contains(&hot_a),
        "过期暂存 L0 网格绝不得被 flush_ready_transitions 放行交付"
    );
    assert!(
        !ev.iter()
            .any(|e| matches!(e, WorldEvent::MeshReady { coord, .. } if *coord == edge_lod)),
        "过期暂存 L0 网格不得发出 MeshReady"
    );
    streamer.shutdown().unwrap();
}

#[test]
fn neighbor_chunk_fault_isolates_degraded_visual_from_collider_lru_and_exposes_faulted() {
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let generator = TerrainGenerator::new(TerrainConfig::default());
    let good = ChunkCoord::new(0, 0, 0);
    let bad = ChunkCoord::new(1, 0, 0);

    // 1. 先健康保活 good，随后邻块 bad 记录故障：
    // 故障降级视觉仍允许收敛不死锁，但绝不进入 l0_geometries、collider（裸 raycast 不可命中）或 LRU，
    // 且受影响邻块显式暴露 Faulted 而非永不结束的 Loading。
    {
        let mut streamer = WorldStreamer::new(generator, m1_config(16, 0));
        streamer.update_focus(good, 1);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        assert_eq!(
            streamer.retain_l0_collision(good),
            AabbCollisionReadiness::Ready,
            "健康邻域下 good 保活应立即 Ready"
        );
        assert!(streamer.has_valid_physics_l0(good));
        assert!(
            streamer
                .collider()
                .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
                .is_some(),
            "健康时裸 raycast 应命中 good 地表"
        );
        let rev_before = streamer.surface_input_rev(good);

        streamer.record_faulted_chunk_and_refresh_neighbors(bad, "neighbor io fault".to_owned());
        ev.clear();
        streamer.wait_until_idle(&mut ev);

        assert!(
            streamer.surface_input_rev(good) > rev_before,
            "记录故障块时必须推进受影响 3×3×3 邻域的表面输入版本"
        );
        assert!(
            streamer.is_delivered(LodCoord::l0(good)),
            "邻接故障块的降级视觉仍应正常收敛交付给渲染层"
        );
        assert!(
            !streamer.l0_geometries.contains_key(&good),
            "故障降级视觉绝不得写入 l0_geometries"
        );
        assert!(
            !streamer.collider().contains(good),
            "故障降级视觉绝不得进入 WorldCollider"
        );
        assert!(
            streamer
                .collider()
                .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
                .is_none(),
            "裸 collider().raycast() 绝不得打中故障降级假面"
        );
        assert!(!streamer.has_valid_physics_l0(good));
        assert!(!streamer.is_l0_collision_retained(good));
        assert!(streamer.shared_l0_geometry(good).is_none());
        assert_eq!(
            streamer.chunk_collision_readiness(good),
            AabbCollisionReadiness::Faulted,
            "依赖故障邻居的区块必须显式暴露 Faulted，绝不伪装正常 Loading"
        );
        assert_eq!(
            streamer.retain_l0_collision(good),
            AabbCollisionReadiness::Faulted,
            "存在故障邻居时 retain_l0_collision 必须显式返回 Faulted"
        );

        // 卸载后存在故障邻居的降级视觉绝不得入 LRU。
        streamer.update_focus(ChunkCoord::new(100, 0, 0), 0);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(!streamer.mesh_cache.contains_l0(good));
    }

    // 2. 持久化冷损坏邻块 bad：物理保活 good 经异步单飞发现冷盘邻块损坏后，
    // 必须干净收敛、显式暴露 Faulted，且绝不入 collider 或 LRU。
    {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = TempDirGuard(std::env::temp_dir().join(format!(
            "verdantor_neighbor_fault_retain_{}_{nanos}",
            std::process::id()
        )));
        std::fs::create_dir_all(&dir.0).unwrap();

        {
            let storage = WorldStorage::create_new(
                &dir.0,
                crate::WorldMeta::with_seed(generator.config().seed),
            )
            .unwrap();
            storage.mark_dirty(bad, Arc::new(generator.generate_chunk(bad)));
            storage.flush_and_shutdown().unwrap();
        }
        crate::storage::inject_corrupt_chunk_record_for_test(&dir.0, bad, b"VDCK_NB_FAULT");

        let storage = Arc::new(WorldStorage::open_existing(&dir.0).unwrap());
        let mut streamer = WorldStreamer::with_storage(generator, m1_config(16, 0), storage);
        let initial = streamer.retain_l0_collision(good);
        assert_ne!(initial, AabbCollisionReadiness::Ready);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        assert!(streamer.is_chunk_faulted(bad));
        assert!(!streamer.is_l0_collision_retained(good));
        assert!(!streamer.has_valid_physics_l0(good));
        assert!(!streamer.collider().contains(good));
        assert_eq!(
            streamer.chunk_collision_readiness(good),
            AabbCollisionReadiness::Faulted,
            "冷损坏邻块暴露后 good 必须为 Faulted，绝不永久 Loading"
        );
        assert_eq!(
            streamer.retain_l0_collision(good),
            AabbCollisionReadiness::Faulted
        );
        assert!(!streamer.mesh_cache.contains_l0(good));
        streamer.shutdown().unwrap();
    }
}

#[test]
fn stale_pending_mesh_swap_after_unload_and_cold_edit_never_revives_slot_or_collider() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer =
        WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));

    let target = ChunkCoord::new(0, 0, 0);
    let target_lod = LodCoord::l0(target);
    streamer.update_focus(target, 1);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);
    let old_arc = Arc::clone(streamer.shared_l0_geometry(target).unwrap());
    assert!(!old_arc.is_empty());

    // 1. 模拟尚未 poll 消费的历史待发 MeshSwap 仍留在 pending_events 中，随后相机远移卸载 target（无物理保活）。
    streamer
        .pending_events
        .push(WorldEvent::MeshSwap(MeshSwapBatch {
            install: vec![(target_lod, Arc::clone(&old_arc))],
            unload: vec![target_lod.parent()],
        }));
    streamer.update_focus(ChunkCoord::new(100, 0, 0), 0);
    assert!(!streamer.delivered[0].contains(&target));
    assert!(!streamer.is_l0_collision_retained(target));
    assert!(!streamer.l0_geometries.contains_key(&target));
    assert!(!streamer.collider().contains(target));

    // 2. 在历史 MeshSwap 尚未 poll 前对已卸载的 target 执行冷编辑：
    // 严禁复活无视觉/物理消费者的共享几何槽位与碰撞体，同时历史 MeshSwap 中不得残留过期旧 Arc。
    let _ = streamer
        .commit_vdb_edits(&[(WorldVoxel::new(16, 28, 16), brick_sample)])
        .unwrap();
    assert!(
        !streamer.l0_geometries.contains_key(&target),
        "历史待发 MeshSwap 遇卸载后冷编辑绝不得复活共享几何槽位"
    );
    assert!(
        !streamer.collider().contains(target),
        "历史待发 MeshSwap 遇卸载后冷编辑绝不得复活幽灵碰撞体"
    );
    assert!(streamer.shared_l0_geometry(target).is_none());
    assert!(
        !streamer.pending_events.iter().any(|e| matches!(
            e,
            WorldEvent::MeshSwap(batch)
                if batch.install.iter().any(|(c, g)| *c == target_lod && Arc::ptr_eq(g, &old_arc))
        )),
        "历史待发 MeshSwap 中不得继续携带冷编辑前的过期旧 Arc"
    );

    // 3. 完整排空并收敛后，仍无任何共享槽与碰撞体泄漏。
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(!streamer.l0_geometries.contains_key(&target));
    assert!(!streamer.collider().contains(target));
}

#[test]
fn pure_liquid_edit_skips_l0_remesh_and_no_view_aabb_matches_chunk_readiness() {
    let content = ContentRegistry::builtin_core_arc();
    let generator = TerrainGenerator::new(TerrainConfig::default());

    // 1. 纯 liquid 编辑与撤销不推进表面版本、不重构 L0 几何、不替换 Arc，同时保留液体摘要语义。
    {
        let mut streamer =
            WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));
        let center = ChunkCoord::new(0, 0, 0);
        streamer.update_focus(center, 1);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        let arc_before = Arc::clone(streamer.shared_l0_geometry(center).unwrap());
        let rev_before = streamer.surface_input_rev(center);
        let _ = streamer
            .collider()
            .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0);
        let bvh_before = streamer.collider().built_bvh_count();

        let air_voxel = WorldVoxel::new(16, 30, 16);
        let orig_sample = streamer.sample_voxel([16, 30, 16]).unwrap();
        let liquid_sample = VoxelSample {
            liquid: voxel::LiquidId(1),
            ..orig_sample
        };
        assert_ne!(orig_sample.liquid, liquid_sample.liquid);

        let (outcome, undo) = streamer
            .commit_vdb_edits(&[(air_voxel, liquid_sample)])
            .unwrap();
        assert_eq!(outcome.modified_voxels, 1);
        assert!(outcome.dirty_chunks.is_empty());
        assert!(outcome.updated_meshes.is_empty());
        assert_eq!(streamer.surface_input_rev(center), rev_before);
        assert!(
            Arc::ptr_eq(streamer.shared_l0_geometry(center).unwrap(), &arc_before),
            "纯液体编辑不得触发无关 L0 几何重建与 Arc 替换"
        );
        assert_eq!(streamer.collider().built_bvh_count(), bvh_before);
        assert_eq!(
            streamer.sample_voxel([16, 30, 16]).unwrap().liquid,
            voxel::LiquidId(1)
        );
        assert!(
            streamer
                .query_box_summary([16, 30, 16], [1, 1, 1])
                .flags
                .contains(voxel::SummaryFlags::FLUID_ACTIVE)
        );

        let undo_outcome = streamer.apply_vdb_undo(undo).unwrap();
        assert!(undo_outcome.dirty_chunks.is_empty());
        assert!(undo_outcome.updated_meshes.is_empty());
        assert_eq!(streamer.surface_input_rev(center), rev_before);
        assert!(Arc::ptr_eq(
            streamer.shared_l0_geometry(center).unwrap(),
            &arc_before
        ));
        assert_eq!(
            streamer.sample_voxel([16, 30, 16]).unwrap().liquid,
            orig_sample.liquid
        );
    }

    // 2. view == None 时单块 chunk_collision_readiness 与 aabb_collision_readiness 口径严格统一。
    {
        let mut streamer =
            WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));
        assert!(streamer.view.is_none());
        let target = ChunkCoord::new(0, 0, 0);
        let inner_min = [7.0, 7.0, 7.0];
        let inner_max = [8.0, 8.0, 8.0];
        assert_eq!(
            streamer.chunk_collision_readiness(target),
            AabbCollisionReadiness::Loading
        );
        assert_eq!(
            streamer.aabb_collision_readiness(inner_min, inner_max),
            AabbCollisionReadiness::Loading
        );

        let _ = streamer.retain_l0_collision(target);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);
        assert_eq!(
            streamer.chunk_collision_readiness(target),
            AabbCollisionReadiness::Ready
        );
        assert_eq!(
            streamer.aabb_collision_readiness(inner_min, inner_max),
            AabbCollisionReadiness::Ready,
            "view=None 且包围盒完全落在已保活块内时，AABB 就绪必须与单块一致返回 Ready"
        );
        assert_eq!(
            streamer.aabb_collision_readiness([15.5, 7.0, 7.0], [16.5, 8.0, 8.0]),
            AabbCollisionReadiness::Loading,
            "view=None 且包围盒跨入未保活邻块时仍必须返回 Loading"
        );
    }
}

#[test]
fn sync_edit_with_coverage_change_builds_new_version_strictly_once() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let cfg = StreamerConfig {
        max_in_flight_gen: 16,
        max_in_flight_mesh: 1,
        unload_hysteresis: 0,
        max_lod: 1,
    };
    let mut streamer = WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
    // WorldStreamer::new 会把初始 max_in_flight_mesh 钳位到 >= 1，须通过 set_in_flight_limits 真正冻结构网。
    streamer.set_in_flight_limits(16, 0);

    let view = LodViewParams {
        camera_pos: [8.0, 12.0, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 360.0,
        max_lod: 1,
        quality: LodQuality::Low,
        root_radius: 4,
    };
    let target = ChunkCoord::new(0, 0, 0);
    let target_lod = LodCoord::l0(target);
    streamer.update_view(view);
    let mut ev = Vec::new();
    while !streamer.pending_gen.is_empty() || !streamer.in_flight_gen.is_empty() {
        ev.clear();
        streamer.poll(&mut ev);
        if !streamer.in_flight_gen.is_empty() {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    assert!(streamer.chunks.contains_key(&target));
    assert!(
        streamer.ready_mesh.contains(&target),
        "max_mesh=0 且全部 27 邻块生成完毕后，target 必须滞留在 ready_mesh 待派发"
    );
    assert!(
        !streamer.active_dirty_l0.contains(&target),
        "首次编辑前 target 尚未进入 active_dirty_l0"
    );
    // 占满视觉背压下的物理保底槽，使 retain_l0_collision(target) 在编辑前保持滞留 ready_mesh，
    // 从而精确验证随后放开并发后 edit_block 期间 reconcile_view 不会抢先派发同版本异步构网。
    let phys_blockers = [ChunkCoord::new(100, 0, 0), ChunkCoord::new(101, 0, 0)];
    for (idx, &b) in phys_blockers.iter().enumerate() {
        streamer.physics_l0_demand.insert(b, PHYSICS_HOLD_MANUAL);
        streamer.in_flight_mesh.insert(
            b,
            InFlightL0Mesh {
                ticket: 91_000 + idx as u64,
                input_rev: 0,
                fault_degraded: false,
                physics_producer: true,
            },
        );
    }
    assert_eq!(
        streamer.retain_l0_collision(target),
        AabbCollisionReadiness::Loading,
        "物理保底槽已满时物理保活 target 应保持 Loading 并维持 ready_mesh 就绪状态"
    );
    assert!(streamer.ready_mesh.contains(&target));
    assert!(streamer.is_l0_collision_retained(target));
    assert!(!streamer.in_flight_mesh.contains_key(&target));

    // 安装构网钩子与门控，随后释放占位并放开构网并发但不调用 poll：
    // 若 edit_block 期间 reconcile_view 抢先向后台派发同版本异步任务，
    // 后台 worker 将触发 gate.on_spawned / on_enter_and_wait，并在放行后造成新版本构网计数变为 2。
    let hook = L0MeshTestHook::new();
    let gate = hook.install_gate(target);
    streamer.set_mesh_test_hook(Arc::clone(&hook));
    for b in phys_blockers {
        streamer.physics_l0_demand.remove(&b);
        streamer.in_flight_mesh.remove(&b);
    }
    streamer.set_in_flight_limits(16, 16);

    // 1. 立即首次编辑 target 触发 active_dirty_l0 新增（coverage_changed = true）：
    // 同步热路径必须独占构建新版本严格 1 次，且不向后台并发派发同版本构网。
    let outcome = streamer.edit_block([16, 28, 16], brick);
    assert_eq!(outcome.modified_voxels, 1);
    assert!(
        streamer.active_dirty_l0.contains(&target),
        "首次编辑后应写入 active_dirty_l0 并触发 coverage_changed"
    );
    assert!(
        !streamer.in_flight_mesh.contains_key(&target),
        "同步编辑已完成新版本构建，严禁并发在后台启动同版本异步构网"
    );
    let shared_after_place = Arc::clone(streamer.shared_l0_geometry(target).unwrap());
    assert!(
        outcome
            .updated_meshes
            .iter()
            .any(|(lod, g)| *lod == target_lod && Arc::ptr_eq(g, &shared_after_place))
    );
    assert!(Arc::ptr_eq(
        streamer.collider().get(target).unwrap().geometry(),
        &shared_after_place
    ));

    // 放行并显式等待所有曾被 spawn 的后台 worker（含可能被删票的孤儿任务）真正结束，
    // 随后再驱动主状态机收敛，确保新版本构网计数严格为 1。
    gate.release();
    gate.wait_all_sent();
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    gate.wait_all_sent();
    assert_eq!(
        gate.spawned_count(),
        0,
        "同步编辑与覆盖变更期间绝不可向后台派发同一新版本的异步构网任务"
    );
    assert_eq!(
        hook.build_count(target),
        1,
        "所有已派发后台任务实际结束后，新版本构网计数必须严格为 1"
    );

    // 2. 再次编辑回原空气块触发 active_dirty_l0 折叠（再次 coverage_changed = true）：
    // 新版本同样必须严格只构建 1 次。
    let outcome_clear = streamer.edit_block([16, 28, 16], VoxelSample::AIR.block);
    assert_eq!(outcome_clear.modified_voxels, 1);
    assert!(!streamer.in_flight_mesh.contains_key(&target));
    gate.wait_all_sent();
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    gate.wait_all_sent();
    assert_eq!(gate.spawned_count(), 0);
    assert_eq!(hook.build_count(target), 2);
}

#[test]
fn retained_stale_delivered_cold_edit_and_immediate_foldback_emits_fresh_visual_event() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer =
        WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));

    let near_view = LodViewParams {
        camera_pos: [8.0, 12.0, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 360.0,
        max_lod: 1,
        quality: LodQuality::Low,
        root_radius: 4,
    };
    let far_view = LodViewParams {
        camera_pos: [72.0, 12.0, 8.0],
        ..near_view
    };

    streamer.update_view(near_view);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);

    // 1. 冻结构网并切远，使非空冷 L0 块进入 stale_delivered（体素已卸、视觉仍在屏等待粗化）。
    streamer.set_in_flight_limits(16, 0);
    streamer.update_view(far_view);
    ev.clear();
    streamer.poll(&mut ev);

    let candidate = streamer
        .stale_delivered
        .iter()
        .copied()
        .filter_map(|lod| (lod.level == 0).then_some(lod.coord))
        .find(|&c| {
            !streamer.chunks.contains_key(&c)
                && streamer.delivered[0].contains(&c)
                && streamer
                    .l0_geometries
                    .get(&c)
                    .is_some_and(|s| !s.geometry.is_empty())
        })
        .expect("应存在处于 stale_delivered 的非空冷 L0 块");
    let candidate_lod = LodCoord::l0(candidate);
    let old_geom = Arc::clone(streamer.shared_l0_geometry(candidate).unwrap());

    // 2. 物理保活后对该冷块执行冷编辑，随后立刻回折回 near_view 并放开构网。
    assert_eq!(
        streamer.retain_l0_collision(candidate),
        AabbCollisionReadiness::Ready
    );
    let orig = candidate.origin_voxel().unwrap();
    let edit_v = WorldVoxel::new(orig[0] + 16, orig[1] + 28, orig[2] + 16);
    let _ = streamer
        .commit_vdb_edits(&[(edit_v, brick_sample)])
        .unwrap();
    let fresh_geom = Arc::clone(streamer.shared_l0_geometry(candidate).unwrap());
    assert!(!Arc::ptr_eq(&old_geom, &fresh_geom));

    streamer.update_view(near_view);
    streamer.set_in_flight_limits(16, 16);
    let mut foldback_events = Vec::new();
    streamer.wait_until_idle(&mut foldback_events);

    // 3. 核验前端实际收到的视觉事件流：必须收到 candidate 的最新几何事件，绝不可停留在编辑前旧网格。
    let mut last_visual_geom: Option<Arc<SurfaceGeometry>> = None;
    for event in &foldback_events {
        match event {
            WorldEvent::MeshReady { coord, geometry } if *coord == candidate_lod => {
                last_visual_geom = Some(Arc::clone(geometry));
            }
            WorldEvent::MeshSwap(batch) => {
                for (coord, geometry) in &batch.install {
                    if *coord == candidate_lod {
                        last_visual_geom = Some(Arc::clone(geometry));
                    }
                }
            }
            _ => {}
        }
    }
    let emitted = last_visual_geom.expect(
        "物理保活的 stale_delivered 块冷编辑并立即回折后，必须向渲染层发出最新视觉更新事件",
    );
    assert!(
        Arc::ptr_eq(&emitted, &fresh_geom),
        "发出的视觉几何必须与冷编辑后的最新共享几何完全同源，而非旧几何"
    );
    assert!(!Arc::ptr_eq(&emitted, &old_geom));
    assert!(streamer.is_delivered(candidate_lod));
    assert!(streamer.is_idle());
}

#[test]
fn readonly_cold_sample_fault_while_pending_gen_converges_closure_and_reports_faulted() {
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let generator = TerrainGenerator::new(TerrainConfig::default());
    let center = ChunkCoord::new(0, 0, 0);
    let bad = ChunkCoord::new(1, 0, 0);

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = TempDirGuard(std::env::temp_dir().join(format!(
        "verdantor_readonly_fault_pending_{}_{nanos}",
        std::process::id()
    )));
    std::fs::create_dir_all(&dir.0).unwrap();

    {
        let storage =
            WorldStorage::create_new(&dir.0, crate::WorldMeta::with_seed(generator.config().seed))
                .unwrap();
        storage.mark_dirty(bad, Arc::new(generator.generate_chunk(bad)));
        storage.flush_and_shutdown().unwrap();
    }
    crate::storage::inject_corrupt_chunk_record_for_test(&dir.0, bad, b"VDCK_READONLY_FAULT");

    let storage = Arc::new(WorldStorage::open_existing(&dir.0).unwrap());
    let cfg = StreamerConfig {
        max_in_flight_gen: 1,
        max_in_flight_mesh: 4,
        unload_hysteresis: 0,
        max_lod: 0,
    };
    let mut streamer = WorldStreamer::with_storage(generator, cfg, storage);
    streamer.update_focus(center, 1);

    // max_gen=1 时 center(dist=0) 先占满唯一 Gen 槽，bad(dist=1) 必然仍在 pending_gen 排队。
    assert!(
        streamer.pending_gen_set.contains(&bad),
        "bad 应尚在 pending_gen 中等待加载"
    );
    assert!(
        !streamer.faulted_chunks.contains_key(&bad),
        "调用只读冷查询前 streamer 尚未感知 bad 损坏"
    );

    // 通过 &self 只读冷查询率先发现坏盘：storage 登记 faulted_chunks 并递增 faulted_seq。
    assert!(
        streamer.sample_chunk(bad).is_none(),
        "只读冷查询 bad 遇底层坏盘必须返回 None 并记录故障"
    );

    // 随后驱动收敛：不得因 pending_gen 静默跳过而导致闭包/needs_mesh 永久滞留或 wait_until_idle 卡死。
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);

    assert!(
        streamer.is_idle(),
        "只读发现坏盘后调度器必须干净收敛至 idle"
    );
    assert!(streamer.pending_gen.is_empty());
    assert!(streamer.pending_gen_set.is_empty());
    assert!(streamer.needs_mesh.is_empty());
    assert!(streamer.ready_mesh.is_empty());
    assert!(streamer.l0_mesh_closures.is_empty());
    assert!(streamer.supply_refcounts.is_empty());
    assert!(streamer.l0_supply_chunks.is_empty());
    assert!(streamer.faulted_chunks.contains_key(&bad));
    assert!(streamer.is_chunk_faulted(bad));
    assert_eq!(
        streamer.chunk_collision_readiness(bad),
        AabbCollisionReadiness::Faulted
    );
    assert_eq!(
        streamer.chunk_collision_readiness(center),
        AabbCollisionReadiness::Faulted,
        "受坏邻块影响的中心块必须显式报告 Faulted"
    );
    assert!(!streamer.collider().contains(bad));
    assert!(!streamer.collider().contains(center));
    assert!(!streamer.l0_geometries.contains_key(&center));
    assert!(
        streamer.is_delivered(LodCoord::l0(center)),
        "受坏邻块影响的中心块降级视觉应正常收敛交付"
    );
    streamer.shutdown().unwrap();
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
    let make_view = |cam_x: f32| LodViewParams {
        camera_pos: [cam_x, 8.0, 8.0],
        camera_forward: [1.0, 0.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 180.0,
        max_lod: 2,
        quality: LodQuality::Medium,
        root_radius: 2,
    };

    // 1. 探测 L1->L0 细化相变场景 (pose_coarse -> pose_fine, anc, nb)，确保 anc 下存在非空 L0 子块 A。
    let mut probe =
        WorldStreamer::new(generator, StreamerConfig::default()).with_content(Arc::clone(&content));
    probe.update_view(make_view(8.0));
    let mut ev = Vec::new();
    probe.wait_until_idle(&mut ev);

    let mut scenario = None;
    let mut prev_pos = 8.0_f32;
    for next_pos in [24.0_f32, 40.0, 56.0, 72.0] {
        let prev_cut = probe.lod_tree.desired().clone();
        let prev_specs = probe.delivered_lod_specs.clone();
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
                    && let Some(&new_s) = probe.delivered_lod_specs.get(&nb)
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

    let anc_l0_geoms: Vec<(LodCoord, Arc<SurfaceGeometry>)> = probe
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
        .delivered_lod_specs
        .iter()
        .map(|(&lod, &spec)| {
            let geom = probe
                .mesh_cache
                .get(lod, spec)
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
        }
    }
    for (lod, spec, geom) in fine_lod_geoms {
        if !streamer.is_delivered(lod) || streamer.delivered_lod_specs.get(&lod) != Some(&spec) {
            streamer.mesh_cache.insert(lod, spec, geom);
        }
    }

    streamer.set_in_flight_limits(1, 0);
    streamer.update_view(make_view(pose_fine));

    let (target_a, parent_p, old_a_arc) = streamer
        .pending_events
        .iter()
        .find_map(|e| {
            let WorldEvent::MeshSwap(batch) = e else {
                return None;
            };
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
    for event in frozen_events.iter().chain(streamer.pending_events.iter()) {
        if let WorldEvent::MeshSwap(batch) = event {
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
    let mut final_events = Vec::new();
    streamer.wait_until_idle(&mut final_events);

    assert!(streamer.is_idle());
    assert!(streamer.is_delivered(target_lod));
    assert!(
        !streamer.is_delivered(parent_p),
        "新几何齐备完成原子换挡后，粗父块 P 必须正常卸载"
    );
    assert_eq!(
        streamer.delivered_lod_specs.get(&nb),
        Some(&new_nb_spec),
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
fn sync_vdb_edit_touching_unloaded_retained_corrupt_neighbor_faults_without_panic() {
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let focus = ChunkCoord::new(0, 0, 0);
    let healthy_b = ChunkCoord::new(1, 0, 0);
    let bad_a = ChunkCoord::new(2, 0, 0);

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = TempDirGuard(std::env::temp_dir().join(format!(
        "verdantor_sync_edit_center_fault_{}_{nanos}",
        std::process::id()
    )));
    std::fs::create_dir_all(&dir.0).unwrap();

    {
        let storage =
            WorldStorage::create_new(&dir.0, crate::WorldMeta::with_seed(generator.config().seed))
                .unwrap();
        storage.mark_dirty(bad_a, Arc::new(generator.generate_chunk(bad_a)));
        storage.flush_and_shutdown().unwrap();
    }
    crate::storage::inject_corrupt_chunk_record_for_test(&dir.0, bad_a, b"VDCK_CENTER_FAULT_SYNC");

    let storage = Arc::new(WorldStorage::open_existing(&dir.0).unwrap());
    let cfg = StreamerConfig {
        max_in_flight_gen: 1,
        max_in_flight_mesh: 4,
        unload_hysteresis: 0,
        max_lod: 0,
    };
    let mut streamer =
        WorldStreamer::with_storage(generator, cfg, storage).with_content(Arc::clone(&content));
    streamer.update_focus(focus, 2);

    // 首次 poll 前唯一生成槽已被更近的 focus=(0,0,0) 占住，对视觉需求内的坏块 A 保活仍应为 Loading。
    assert!(streamer.is_desired_l0(bad_a));
    assert!(!streamer.chunks.contains_key(&bad_a));
    assert_eq!(
        streamer.retain_l0_collision(bad_a),
        AabbCollisionReadiness::Loading,
        "唯一生成槽被更近健康块占住时，首次 poll 前保活坏块 A 应处于 Loading"
    );
    assert!(!streamer.is_chunk_faulted(bad_a));

    // 立即对健康块 B=(1,0,0) 紧贴 A 的边界世界体素 (63,28,16) 经 VDB 放砖：
    // A 因保活且为边界脏块进入同步重建目标，首次读盘失败缺中心块时绝不可进入构网提取或 panic。
    let border_in_b = WorldVoxel::new(63, 28, 16);
    assert_eq!(
        ChunkCoord::from_world_voxel(border_in_b.x, border_in_b.y, border_in_b.z),
        healthy_b
    );
    let (outcome, _undo) = streamer
        .commit_vdb_edits(&[(border_in_b, brick_sample)])
        .expect("对健康块 B 写入不得报错");
    assert_eq!(outcome.modified_voxels, 1);
    assert!(
        streamer.is_chunk_faulted(bad_a),
        "同步重建首次读坏中心块 A 后必须立即登记为故障"
    );

    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);

    assert!(streamer.is_idle(), "故障后流式调度队列必须完整收敛至 idle");
    assert!(streamer.pending_gen.is_empty());
    assert!(streamer.pending_gen_set.is_empty());
    assert!(streamer.needs_mesh.is_empty());
    assert!(streamer.ready_mesh.is_empty());
    assert!(streamer.l0_mesh_closures.is_empty());
    assert!(streamer.supply_refcounts.is_empty());
    assert!(streamer.l0_supply_chunks.is_empty());
    assert_eq!(
        streamer.chunk_collision_readiness(bad_a),
        AabbCollisionReadiness::Faulted,
        "坏块 A 必须显式报告 Faulted"
    );
    assert_eq!(
        streamer.chunk_collision_readiness(healthy_b),
        AabbCollisionReadiness::Faulted,
        "邻接坏块 A 的健康块 B 必须显式报告 Faulted"
    );
    assert!(!streamer.collider().contains(bad_a));
    assert!(!streamer.collider().contains(healthy_b));
    assert!(!streamer.l0_geometries.contains_key(&bad_a));
    assert!(!streamer.l0_geometries.contains_key(&healthy_b));
    assert!(streamer.is_delivered(LodCoord::l0(bad_a)));
    assert!(streamer.is_delivered(LodCoord::l0(healthy_b)));
    streamer.shutdown().unwrap();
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
    let make_view = |cam_x: f32| LodViewParams {
        camera_pos: [cam_x, 8.0, 8.0],
        camera_forward: [1.0, 0.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 180.0,
        max_lod: 2,
        quality: LodQuality::Medium,
        root_radius: 2,
    };

    // 1. 探测 L1->L0 细化相变场景，并确定 anc 与切换 TransitionSpec 的 L1 邻块 nb 之间的接壤方向 dir。
    let mut probe =
        WorldStreamer::new(generator, StreamerConfig::default()).with_content(Arc::clone(&content));
    probe.update_view(make_view(8.0));
    let mut ev = Vec::new();
    probe.wait_until_idle(&mut ev);

    let mut scenario = None;
    let mut prev_pos = 8.0_f32;
    for next_pos in [24.0_f32, 40.0, 56.0, 72.0] {
        let prev_cut = probe.lod_tree.desired().clone();
        let prev_specs = probe.delivered_lod_specs.clone();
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
                    && let Some(&new_s) = probe.delivered_lod_specs.get(&nb)
                    && (old_s.faces & opp.bit()) == 0
                    && (new_s.faces & opp.bit()) != 0
                    && anc.children().into_iter().all(|c| probe.is_desired(c))
                    && has_border_child
                {
                    scenario = Some((prev_pos, next_pos, anc, nb, dir, new_s));
                    break 'find_pair;
                }
            }
        }
        if scenario.is_some() {
            break;
        }
        prev_pos = next_pos;
    }
    let (pose_coarse, pose_fine, anc, nb, dir, new_nb_spec) =
        scenario.expect("必须能找到含接壤冷 L0 子块的 L1->L0 细化场景");

    let anc_l0_geoms: Vec<(LodCoord, Arc<SurfaceGeometry>)> = probe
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
        .delivered_lod_specs
        .iter()
        .map(|(&lod, &spec)| {
            let geom = probe
                .mesh_cache
                .get(lod, spec)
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
        }
    }
    for (lod, spec, geom) in fine_lod_geoms {
        if !streamer.is_delivered(lod) || streamer.delivered_lod_specs.get(&lod) != Some(&spec) {
            streamer.mesh_cache.insert(lod, spec, geom);
        }
    }

    streamer.set_in_flight_limits(1, 0);
    streamer.update_view(make_view(pose_fine));

    let (target_a, old_nb_geom) = streamer
        .pending_events
        .iter()
        .find_map(|e| {
            let WorldEvent::MeshSwap(batch) = e else {
                return None;
            };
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

    // 4. 解除构网冻结并收敛：验证最终交付给渲染层的 nb 几何与按新输入重建的预期几何完全一致。
    streamer.set_in_flight_limits(16, 16);
    let mut final_events = Vec::new();
    streamer.wait_until_idle(&mut final_events);

    assert!(streamer.is_idle());
    assert!(streamer.is_delivered(LodCoord::l0(target_a)));
    assert!(!streamer.is_delivered(anc));
    assert_eq!(
        streamer.delivered_lod_specs.get(&nb),
        Some(&new_nb_spec),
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
fn pure_water_and_cleared_air_are_ready_without_freeze_while_solid_stays_distinct() {
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let ocean_gen = TerrainGenerator::new(TerrainConfig {
        seed: 19,
        base_height: -80,
        relief: 8.0,
        sea_level: 80,
        caves: false,
    });
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = TempDirGuard(std::env::temp_dir().join(format!(
        "verdantor_m8_32_water_cleared_air_{}_{nanos}",
        std::process::id()
    )));
    std::fs::create_dir_all(&dir.0).unwrap();

    let storage = Arc::new(
        WorldStorage::create_new(&dir.0, crate::WorldMeta::with_seed(ocean_gen.config().seed))
            .unwrap(),
    );
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let mut streamer = WorldStreamer::with_storage(ocean_gen, StreamerConfig::default(), storage)
        .with_content(content);

    // 1. 无视觉视锥下，纯空气与均匀纯水均直接 Ready 且零保活，均匀实心岩仍保持区分（不归入无表面快路径）。
    let sky_cc = ChunkCoord::new(0, 4, 0);
    let water_cc = ChunkCoord::new(0, 0, 0);
    let solid_cc = ChunkCoord::new(0, -6, 0);
    assert_eq!(
        streamer.chunk_collision_readiness(sky_cc),
        AabbCollisionReadiness::Ready
    );
    assert_eq!(
        streamer.chunk_collision_readiness(water_cc),
        AabbCollisionReadiness::Ready
    );
    assert_eq!(
        streamer.chunk_collision_readiness(solid_cc),
        AabbCollisionReadiness::Loading,
        "均匀实心岩不得与纯水混淆归入无表面快路径"
    );
    assert_eq!(
        streamer.prepare_walk_collision_aabb([7.0, 6.0, 7.0], [9.0, 9.0, 9.0]),
        AabbCollisionReadiness::Ready,
        "均匀纯水区步行扫掠必须立即 Ready 绝不冻结"
    );
    assert_eq!(streamer.walk_collision_retained_count(), 0);
    let water_ray = streamer.raycast_aim([8.0, 8.0, 8.0], [1.0, 0.0, 0.0], 12.0);
    assert_eq!(water_ray.readiness, AabbCollisionReadiness::Ready);
    assert!(water_ray.hit.is_none());
    assert_eq!(streamer.raycast_collision_retained_count(), 0);
    assert!(streamer.is_idle());

    // 2. 已清空空域：在空天块放置砖块产生脏表面时转为 Loading，清除回纯空气后即使保留持久化脏索引仍立即 Ready。
    let sky_orig = sky_cc.origin_voxel().unwrap();
    let brick_voxel = WorldVoxel::new(sky_orig[0] + 8, sky_orig[1] + 8, sky_orig[2] + 8);
    let (_, undo) = streamer
        .commit_vdb_edits(&[(
            brick_voxel,
            VoxelSample {
                block: brick,
                ..VoxelSample::AIR
            },
        )])
        .unwrap();
    assert!(streamer.has_persisted_dirty(sky_cc));
    assert_eq!(
        streamer.chunk_collision_readiness(sky_cc),
        AabbCollisionReadiness::Loading,
        "空天块存在未折叠脏表面时不得判为无表面 Ready"
    );

    let _ = streamer.apply_vdb_undo(undo).unwrap();
    assert!(
        streamer.has_persisted_dirty(sky_cc),
        "清空回纯空气后持久化脏索引仍保留"
    );
    assert_eq!(
        streamer.chunk_collision_readiness(sky_cc),
        AabbCollisionReadiness::Ready,
        "已清空回纯空气的空域不得因历史持久化脏索引而冻结"
    );
    assert_eq!(
        streamer.prepare_walk_collision_aabb([7.0, 68.0, 7.0], [9.0, 71.0, 9.0]),
        AabbCollisionReadiness::Ready
    );
    assert_eq!(streamer.walk_collision_retained_count(), 0);

    // 3. 故障最高优先级：邻域存在故障块时，即使本体处于纯水/纯空气也必须返回 Faulted。
    let water_nb = ChunkCoord::new(1, 0, 0);
    streamer
        .faulted_chunks
        .insert(water_nb, "injected water neighbor fault".to_owned());
    assert_eq!(
        streamer.chunk_collision_readiness(water_cc),
        AabbCollisionReadiness::Faulted
    );
    assert_eq!(
        streamer.prepare_walk_collision_aabb([7.0, 6.0, 7.0], [9.0, 9.0, 9.0]),
        AabbCollisionReadiness::Faulted
    );

    drop(streamer);
}

#[test]
fn walk_on_demand_collision_under_coarse_visual_loads_shared_l0_without_lod_split_and_releases_on_leave()
 {
    let flat_gen = TerrainGenerator::new(TerrainConfig {
        base_height: 8,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let mut streamer = WorldStreamer::new(
        flat_gen,
        StreamerConfig {
            max_in_flight_gen: 16,
            max_in_flight_mesh: 16,
            unload_hysteresis: 0,
            max_lod: MAX_LOD_LEVEL,
        },
    );

    // 视觉相机悬停在远方，确保目标地表块 (0, 0, 0) 严格处于粗视觉节点覆盖下（非 L0）。
    let target = ChunkCoord::new(0, 0, 0);
    let coarse_view = LodViewParams {
        camera_pos: [240.0, 120.0, 240.0],
        camera_forward: [-1.0, -0.5, -1.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: MAX_LOD_LEVEL,
        quality: LodQuality::Medium,
        root_radius: 4,
    };
    streamer.update_view(coarse_view);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);
    assert!(
        !streamer.is_desired_l0(target),
        "测试前置：目标地表块必须由粗视觉节点覆盖而非视觉 L0"
    );
    assert!(!streamer.collider().contains(target));
    let desired_before: Vec<LodCoord> = streamer.lod_tree.desired().iter().copied().collect();

    // 1. 步行扫掠覆盖目标地表：用 L0MeshPauseGate 确定性冻结构建期，验证返回 Loading 防止穿透。
    let sweep_min = [7.4, 3.6, 7.4];
    let sweep_max = [8.6, 6.2, 8.6];
    let hook = L0MeshTestHook::new();
    let gate = hook.install_gate(target);
    streamer.set_mesh_test_hook(Arc::clone(&hook));
    assert_eq!(
        streamer.prepare_walk_collision_aabb(sweep_min, sweep_max),
        AabbCollisionReadiness::Loading
    );
    assert!(streamer.is_l0_collision_retained(target));
    assert!(streamer.walk_collision_retained_count() >= 1);

    // 2. 放开后台构网收敛：必须写入碰撞器与共享槽，且全程不修改视觉 LodTree、不发出任何视觉网格换挡事件。
    ev.clear();
    gate.release();
    streamer.wait_until_idle(&mut ev);
    let visual_mesh_events = ev
        .iter()
        .filter(|e| {
            matches!(
                e,
                WorldEvent::MeshReady { .. }
                    | WorldEvent::MeshSwap(_)
                    | WorldEvent::MeshUnloaded(_)
            )
        })
        .count();
    assert_eq!(
        visual_mesh_events, 0,
        "按需物理 L0 供给严禁触发任何视觉网格交付/换挡/卸载事件"
    );
    let desired_after: Vec<LodCoord> = streamer.lod_tree.desired().iter().copied().collect();
    assert_eq!(
        desired_after, desired_before,
        "按需物理 L0 供给严禁修改视觉 LodTree 或触发 2:1 平衡扩散"
    );
    assert!(!streamer.is_desired_l0(target));

    assert_eq!(
        streamer.prepare_walk_collision_aabb(sweep_min, sweep_max),
        AabbCollisionReadiness::Ready
    );
    assert!(streamer.collider().contains(target));
    let shared = streamer
        .shared_l0_geometry(target)
        .expect("就绪后应写入共享 L0 几何槽");
    assert!(!shared.is_empty());

    // 真实角色胶囊步进落在 y=4.0m 地表，绝不穿透。
    let mut ch = crate::CharacterState::new([8.0, 5.2, 8.0]);
    for _ in 0..90 {
        crate::step_character(
            &mut ch,
            crate::CharacterInput::default(),
            1.0 / 60.0,
            streamer.collider(),
        );
    }
    assert!(ch.grounded, "角色应稳定站立在按需供给的 L0 碰撞地表上");
    assert!(
        (ch.feet_pos[1] - 4.0).abs() < 0.08,
        "角色不得穿透地表，feet_y={}",
        ch.feet_pos[1]
    );

    // 3. 步行扫掠移入纯空气高空离开目标块：及时释放保活与碰撞体（不演变为常驻物理球）。
    assert_eq!(
        streamer.prepare_walk_collision_aabb([7.4, 80.0, 7.4], [8.6, 82.0, 8.6]),
        AabbCollisionReadiness::Ready
    );
    assert_eq!(streamer.walk_collision_retained_count(), 0);
    assert!(!streamer.is_l0_collision_retained(target));
    assert!(
        !streamer.collider().contains(target),
        "离开查询范围且视觉未持有时必须及时释放碰撞体"
    );
}

#[test]
fn raycast_aim_truncates_on_unready_or_faulted_near_wall_supplies_on_demand_and_skips_surface_free()
{
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let flat_gen = TerrainGenerator::new(TerrainConfig {
        base_height: -64,
        relief: 0.0,
        sea_level: -128,
        caves: false,
        ..TerrainConfig::default()
    });
    let mut streamer = WorldStreamer::new(
        flat_gen,
        StreamerConfig {
            max_in_flight_gen: 16,
            max_in_flight_mesh: 16,
            unload_hysteresis: 0,
            max_lod: MAX_LOD_LEVEL,
        },
    )
    .with_content(content);

    // 在空天 y=48m 构造两堵平行的砖墙：
    // - 近墙位于 near=(0, 3, 0) 的 x=12m（voxel x=24）
    // - 后墙位于 far=(1, 3, 0) 的 x=18m（voxel x=36）
    // 射线起点 [9.0, 52.0, 8.0] 沿 +X 射程 12m（覆盖 x in [9, 21]）。
    let near = ChunkCoord::new(0, 3, 0);
    let far = ChunkCoord::new(1, 3, 0);
    let mut wall_edits = Vec::new();
    for vy in 100..=108_i64 {
        for vz in 12..=20_i64 {
            wall_edits.push((
                WorldVoxel::new(24, vy, vz),
                VoxelSample {
                    block: brick,
                    ..VoxelSample::AIR
                },
            ));
            wall_edits.push((
                WorldVoxel::new(36, vy, vz),
                VoxelSample {
                    block: brick,
                    ..VoxelSample::AIR
                },
            ));
        }
    }
    let _ = streamer.commit_vdb_edits(&wall_edits).unwrap();

    // 仅让后墙 far 就绪（手动保活），近墙 near 保持未加载且暂停构网。
    let _ = streamer.retain_l0_collision(far);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.collider().contains(far));
    assert!(!streamer.collider().contains(near));

    // 1. 射线遇到未就绪近墙：用 L0MeshPauseGate 确定性暂停近墙构网，验证截断拒绝采纳后墙命中并触发近墙按需供给。
    let hook = L0MeshTestHook::new();
    let gate = hook.install_gate(near);
    streamer.set_mesh_test_hook(Arc::clone(&hook));
    let origin = [9.0, 52.25, 8.25];
    let dir = [1.0, 0.0, 0.0];
    let blocked = streamer.raycast_aim(origin, dir, 12.0);
    assert_eq!(
        blocked.readiness,
        AabbCollisionReadiness::Loading,
        "近墙未就绪时必须返回 Loading"
    );
    assert!(
        blocked.hit.is_none(),
        "近墙未就绪时严禁穿透截断点误选已就绪后墙，实际 hit={:?}",
        blocked.hit
    );
    assert!(
        streamer.is_l0_collision_retained(near),
        "射线截断同时必须触发近墙按需 L0 碰撞供给"
    );

    // 2. 放开构网使近墙收敛：不改视觉树，再次射线准确命中近墙（x ≈ 12m）而非后墙（x ≈ 18m）。
    gate.release();
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(ev.is_empty(), "射线按需供给不应产生视觉渲染事件");
    let hit_near = streamer.raycast_aim(origin, dir, 12.0);
    assert_eq!(hit_near.readiness, AabbCollisionReadiness::Ready);
    let h = hit_near.hit.expect("近墙就绪后射线应准确命中近墙");
    assert!(
        (h.point_m[0] - 12.0).abs() < 0.2,
        "应命中近墙 x≈12m 而非后墙，实际 point={:?}",
        h.point_m
    );

    // 3. 移开视线射向纯空气高空：直接跳过无表面块返回 Ready + None，并立即释放射线保活。
    let sky_miss = streamer.raycast_aim([8.0, 120.0, 8.0], [0.0, 1.0, 0.0], 12.0);
    assert_eq!(sky_miss.readiness, AabbCollisionReadiness::Ready);
    assert!(sky_miss.hit.is_none());
    assert_eq!(streamer.raycast_collision_retained_count(), 0);
    assert!(!streamer.is_l0_collision_retained(near));
    assert!(!streamer.collider().contains(near));

    // 4. 故障近墙：即使后墙已就绪，射线遇故障近墙也必须截断并返回 Faulted，拒绝误选后墙。
    streamer
        .faulted_chunks
        .insert(near, "injected near wall fault".to_owned());
    let faulted = streamer.raycast_aim(origin, dir, 12.0);
    assert_eq!(faulted.readiness, AabbCollisionReadiness::Faulted);
    assert!(
        faulted.hit.is_none(),
        "故障近墙同样必须截断射线、拒绝采纳后墙命中"
    );
}

#[test]
fn visual_unload_preserves_walk_and_raycast_holds_independently_and_releases_when_both_clear() {
    let flat_gen = TerrainGenerator::new(TerrainConfig {
        base_height: 8,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let mut streamer = WorldStreamer::new(
        flat_gen,
        StreamerConfig {
            max_in_flight_gen: 16,
            max_in_flight_mesh: 16,
            unload_hysteresis: 0,
            max_lod: MAX_LOD_LEVEL,
        },
    );
    let target = ChunkCoord::new(0, 0, 0);

    // 1. 视觉先加载目标 L0 地表块，记录共享 Arc 指针。
    streamer.update_view(LodViewParams {
        camera_pos: [8.0, 6.0, 8.0],
        camera_forward: [0.0, -1.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: MAX_LOD_LEVEL,
        quality: LodQuality::Medium,
        root_radius: 2,
    });
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.is_desired_l0(target));
    let visual_arc = Arc::clone(streamer.shared_l0_geometry(target).unwrap());

    // 2. 步行与瞄准射线同时持有 target（零拷贝复用同一 Arc）。
    assert_eq!(
        streamer.prepare_walk_collision_aabb([7.4, 3.8, 7.4], [8.6, 5.8, 8.6]),
        AabbCollisionReadiness::Ready
    );
    let aim = streamer.raycast_aim([8.0, 7.0, 8.0], [0.0, -1.0, 0.0], 12.0);
    assert_eq!(aim.readiness, AabbCollisionReadiness::Ready);
    assert!(aim.hit.is_some());
    assert!(streamer.walk_collision_retained_count() >= 1);
    assert!(streamer.raycast_collision_retained_count() >= 1);
    assert!(Arc::ptr_eq(
        streamer.shared_l0_geometry(target).unwrap(),
        &visual_arc
    ));

    // 3. 视觉移至远处卸载 target：碰撞几何与共享 Arc 必须原位保留，不被回收。
    ev.clear();
    streamer.update_view(LodViewParams {
        camera_pos: [400.0, 120.0, 400.0],
        camera_forward: [0.0, -1.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: MAX_LOD_LEVEL,
        quality: LodQuality::Medium,
        root_radius: 2,
    });
    streamer.wait_until_idle(&mut ev);
    assert!(!streamer.is_desired_l0(target));
    assert!(
        streamer.collider().contains(target),
        "视觉卸载时物理/交互仍在持有该块，绝不得回收碰撞几何"
    );
    assert!(Arc::ptr_eq(
        streamer.shared_l0_geometry(target).unwrap(),
        &visual_arc
    ));

    // 4. 释放射线需求不得误撤步行保活（ISQ-117）；再重取射线并释放步行，射线保活同样不受误撤。
    streamer.clear_raycast_collision_demand();
    assert_eq!(streamer.raycast_collision_retained_count(), 0);
    assert!(streamer.is_l0_collision_retained(target));
    assert!(streamer.collider().contains(target));
    assert!(Arc::ptr_eq(
        streamer.shared_l0_geometry(target).unwrap(),
        &visual_arc
    ));

    let aim_again = streamer.raycast_aim([8.0, 7.0, 8.0], [0.0, -1.0, 0.0], 12.0);
    assert_eq!(aim_again.readiness, AabbCollisionReadiness::Ready);
    assert!(aim_again.hit.is_some());
    streamer.clear_walk_collision_demand();
    assert_eq!(streamer.walk_collision_retained_count(), 0);
    assert!(streamer.is_l0_collision_retained(target));
    assert!(streamer.collider().contains(target));

    // 5. 全部物理/交互消费者均释放且视觉未持有时，立即回收碰撞几何。
    streamer.clear_raycast_collision_demand();
    assert!(!streamer.is_l0_collision_retained(target));
    assert!(
        !streamer.collider().contains(target),
        "所有消费者释放后必须及时回收碰撞体避免常驻膨胀"
    );
}

#[test]
fn prepare_walk_collision_aabb_reports_faulted_when_dispatch_syncs_storage_fault() {
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = TempDirGuard(std::env::temp_dir().join(format!(
        "verdantor_m8_32_walk_dispatch_fault_{}_{nanos}",
        std::process::id()
    )));
    std::fs::create_dir_all(&dir.0).unwrap();

    let flat_gen = TerrainGenerator::new(TerrainConfig {
        base_height: 8,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let target = ChunkCoord::new(0, 0, 0);
    let bad_nb = ChunkCoord::new(1, 0, 0);
    {
        let storage =
            WorldStorage::create_new(&dir.0, crate::WorldMeta::with_seed(flat_gen.config().seed))
                .unwrap();
        let c = Arc::new(flat_gen.generate_chunk(bad_nb));
        storage.mark_dirty(bad_nb, c);
        storage.flush_and_shutdown().unwrap();
    }
    crate::storage::inject_corrupt_chunk_record_for_test(
        &dir.0,
        bad_nb,
        b"VDCK_CORRUPT_WALK_DISPATCH",
    );

    let storage = Arc::new(WorldStorage::open_existing(&dir.0).unwrap());
    let mut streamer =
        WorldStreamer::with_storage(flat_gen, StreamerConfig::default(), Arc::clone(&storage));

    // 1. 模拟初检时尚未故障、在派发同步阶段发现坏块并清空唯一 walk_l0_demand 条目的边界路径：
    //    先通过一次单块扫掠让 target 进入 walk_l0_demand（此时 bad_nb 尚未在存储层触发读错）。
    let sweep_min = [7.4, 3.6, 7.4];
    let sweep_max = [8.6, 6.2, 8.6];
    let (min_c, max_c) = aabb_overhang_chunk_bounds(sweep_min, sweep_max);
    assert_eq!(min_c, [0, 0, 0]);
    assert_eq!(max_c, [0, 0, 0]);
    assert!(!storage.is_chunk_faulted(bad_nb));

    // 触发后台存储读错发布（storage 标记 bad_nb 故障，但 streamer 尚未同步）；
    // 随后 dispatch_pending 内部同步该故障并清理唯一 walk_l0_demand 项，最终重判绝不得因空集误报 Ready。
    streamer.walk_l0_demand.insert(target);
    streamer.add_physics_hold(target, PHYSICS_HOLD_WALK);
    assert!(storage.load_chunk(bad_nb).is_err());
    assert!(storage.is_chunk_faulted(bad_nb));
    let mut pending = Vec::new();
    let _ = streamer.dispatch_pending(&mut pending);
    assert!(
        streamer.walk_l0_demand.is_empty(),
        "派发同步故障后唯一 walk_l0_demand 条目已被清理"
    );
    assert_eq!(
        streamer.evaluate_aabb_chunks_readiness_and_cleanup_faults(min_c, max_c),
        AabbCollisionReadiness::Faulted,
        "即使 walk_l0_demand 被故障清理为空，也必须按完整原始扫掠范围返回 Faulted 绝不误报 Ready"
    );

    // 2. 端到端完整路径：重新打开未读过坏块的 storage，让 prepare_walk_collision_aabb 触发后台 gen 读取坏邻块；
    //    首次返回 Loading，待后台 gen 读错落盘标记后下一次调用立即返回 Faulted（绝不返回 Ready）。
    drop(streamer);
    drop(storage);
    let storage2 = Arc::new(WorldStorage::open_existing(&dir.0).unwrap());
    let mut streamer2 =
        WorldStreamer::with_storage(flat_gen, StreamerConfig::default(), Arc::clone(&storage2));
    let first = streamer2.prepare_walk_collision_aabb(sweep_min, sweep_max);
    assert!(
        matches!(
            first,
            AabbCollisionReadiness::Loading | AabbCollisionReadiness::Faulted
        ),
        "首次遇到含坏邻块区域只允许 Loading 或 Faulted，绝不允许 Ready"
    );
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        let state = streamer2.prepare_walk_collision_aabb(sweep_min, sweep_max);
        assert_ne!(
            state,
            AabbCollisionReadiness::Ready,
            "坏邻块派发读错全过程绝不可误报 Ready"
        );
        if state == AabbCollisionReadiness::Faulted {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "等待后台存储故障暴露超时"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(streamer2.walk_l0_demand.is_empty());
    assert!(!streamer2.collider().contains(target));

    drop(streamer2);
    drop(storage2);
}

#[test]
fn visual_mesh_backpressure_allows_walk_and_raycast_on_demand_l0_without_visual_dispatch() {
    let flat_gen = TerrainGenerator::new(TerrainConfig {
        base_height: 8,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let mut streamer = WorldStreamer::new(
        flat_gen,
        StreamerConfig {
            max_in_flight_gen: 16,
            max_in_flight_mesh: 16,
            unload_hysteresis: 0,
            max_lod: MAX_LOD_LEVEL,
        },
    );
    let walk_target = ChunkCoord::new(0, 0, 0);
    let ray_target = ChunkCoord::new(2, 0, 0);

    // 视觉相机悬停远处，确保 walk_target 与 ray_target 仅由粗视觉节点覆盖。
    streamer.update_view(LodViewParams {
        camera_pos: [240.0, 120.0, 240.0],
        camera_forward: [-1.0, -0.5, -1.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: MAX_LOD_LEVEL,
        quality: LodQuality::Medium,
        root_radius: 4,
    });
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);
    assert!(!streamer.is_desired_l0(walk_target));
    assert!(!streamer.is_desired_l0(ray_target));

    // 持续施加视觉 GPU 打包/安装背压（max_mesh == 0），同时制造一笔待派发纯视觉移动队列，
    // 校验纯视觉构网被阻断，而 Walk 与瞄准射线按需 L0 仍在持续背压下正常推进就绪。
    streamer.set_in_flight_limits(16, 0);
    streamer.update_view(LodViewParams {
        camera_pos: [272.0, 20.0, 240.0],
        camera_forward: [-1.0, 0.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: MAX_LOD_LEVEL,
        quality: LodQuality::Medium,
        root_radius: 4,
    });
    let desired_under_bp: Vec<LodCoord> = streamer.lod_tree.desired().iter().copied().collect();
    assert!(!streamer.is_desired_l0(walk_target));
    assert!(!streamer.is_desired_l0(ray_target));

    // 1. 持续视觉背压下：Walk 冷地表按需推进就绪。
    let walk_min = [7.4, 3.6, 7.4];
    let walk_max = [8.6, 6.2, 8.6];
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    ev.clear();
    loop {
        let state = streamer.prepare_walk_collision_aabb(walk_min, walk_max);
        streamer.poll(&mut ev);
        if state == AabbCollisionReadiness::Ready {
            break;
        }
        assert_eq!(state, AabbCollisionReadiness::Loading);
        assert!(
            std::time::Instant::now() < deadline,
            "持续视觉背压下 Walk 冷地表不得卡死"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(streamer.collider().contains(walk_target));

    // 2. 持续视觉背压下：12m 瞄准射线对另一处冷地表按需推进就绪并精准命中 y=4.0m。
    let ray_origin = [40.0, 8.0, 8.0];
    let ray_dir = [0.0, -1.0, 0.0];
    let hit = loop {
        let out = streamer.raycast_aim(ray_origin, ray_dir, 12.0);
        streamer.poll(&mut ev);
        if out.readiness == AabbCollisionReadiness::Ready {
            break out.hit.expect("持续视觉背压下瞄准射线就绪后应命中真实地表");
        }
        assert_eq!(out.readiness, AabbCollisionReadiness::Loading);
        assert!(
            std::time::Instant::now() < deadline,
            "持续视觉背压下瞄准射线不得卡死"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    };
    assert!((hit.point_m[1] - 4.0).abs() < 0.1);
    assert!(streamer.collider().contains(ray_target));

    // 3. 验证全程未修改视觉 LodTree，且纯视觉构网确实仍处于背压暂停态（未突破 GPU 视觉背压）。
    let desired_after: Vec<LodCoord> = streamer.lod_tree.desired().iter().copied().collect();
    assert_eq!(desired_after, desired_under_bp);
    assert!(
        ev.iter().all(|e| !matches!(
            e,
            WorldEvent::MeshReady { coord, .. }
                if *coord == LodCoord::l0(walk_target) || *coord == LodCoord::l0(ray_target)
        )),
        "冷地表物理按需构网不得向视觉层发出网格事件"
    );
    assert_eq!(
        streamer.in_flight_lod.len(),
        0,
        "视觉背压 max_mesh=0 下不得派发粗视觉 LOD 构网"
    );
    assert!(
        !streamer.pending_lod.is_empty() || !streamer.ready_mesh.is_empty(),
        "视觉背压期间纯视觉待构网队列应保持受限而非被物理槽突破"
    );
}

#[test]
fn releasing_in_flight_physics_demand_preserves_single_flight_for_next_consumer() {
    let flat_gen = TerrainGenerator::new(TerrainConfig {
        base_height: 8,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let target = ChunkCoord::new(0, 0, 0);
    let orphan = ChunkCoord::new(2, 0, 0);
    let hook = L0MeshTestHook::new();
    let target_gate = hook.install_gate(target);
    let orphan_gate = hook.install_gate(orphan);

    let mut streamer = WorldStreamer::new(
        flat_gen,
        StreamerConfig {
            max_in_flight_gen: 16,
            max_in_flight_mesh: 16,
            unload_hysteresis: 0,
            max_lod: MAX_LOD_LEVEL,
        },
    );
    streamer.set_mesh_test_hook(Arc::clone(&hook));

    let drive_until = |s: &mut WorldStreamer, pred: &dyn Fn(&WorldStreamer) -> bool| {
        let mut ev = Vec::new();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !pred(s) {
            assert!(
                std::time::Instant::now() < deadline,
                "等待在途构网进入暂停门超时"
            );
            s.poll(&mut ev);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    };

    // 1. 射线消费者触发 target 后台构网并停在 L0MeshPauseGate 内。
    let first_ray = streamer.raycast_aim([8.0, 8.0, 8.0], [0.0, -1.0, 0.0], 12.0);
    assert_eq!(first_ray.readiness, AabbCollisionReadiness::Loading);
    drive_until(&mut streamer, &|s| s.in_flight_mesh.contains_key(&target));
    target_gate.wait_entered();
    let orig_ticket = streamer.in_flight_mesh[&target].ticket;
    assert_eq!(hook.build_count(target), 0);

    // 2. 射线移开释放需求：消费者持有归零，但在途单飞票据保留不被撤销。
    streamer.clear_raycast_collision_demand();
    assert!(!streamer.is_l0_collision_retained(target));
    assert!(
        streamer.in_flight_mesh.contains_key(&target),
        "释放消费者需求时不得删除已在后台运行的同输入 in_flight_mesh 票据"
    );

    // 3. 步行消费者以相同输入接手：直接重挂同一在途票据，不另起第二遍构网。
    assert_eq!(
        streamer.prepare_walk_collision_aabb([7.4, 3.6, 7.4], [8.6, 6.2, 8.6]),
        AabbCollisionReadiness::Loading
    );
    assert!(streamer.is_l0_collision_retained(target));
    assert_eq!(
        streamer.in_flight_mesh[&target].ticket, orig_ticket,
        "接手同输入任务必须复用原在途票据"
    );

    // 4. 放行暂停门并收敛：严格仅构网一次，且共享槽与碰撞体共用同一 Arc。
    target_gate.release();
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);
    assert_eq!(
        hook.build_count(target),
        1,
        "跨消费者交接同输入任务必须严格仅构建一次"
    );
    assert_eq!(
        streamer.prepare_walk_collision_aabb([7.4, 3.6, 7.4], [8.6, 6.2, 8.6]),
        AabbCollisionReadiness::Ready
    );
    let shared = Arc::clone(streamer.shared_l0_geometry(target).unwrap());
    assert!(Arc::ptr_eq(
        streamer.collider().get(target).unwrap().geometry(),
        &shared
    ));

    // 5. 孤儿在途任务场景：释放后无人接手，放行后自然收敛回填 LRU，不安装碰撞体且后续复用零二次构网。
    assert_eq!(
        streamer.retain_l0_collision(orphan),
        AabbCollisionReadiness::Loading
    );
    drive_until(&mut streamer, &|s| s.in_flight_mesh.contains_key(&orphan));
    orphan_gate.wait_entered();
    streamer.release_l0_collision(orphan);
    assert!(streamer.in_flight_mesh.contains_key(&orphan));
    orphan_gate.release();
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.is_idle());
    assert_eq!(hook.build_count(orphan), 1);
    assert!(!streamer.collider().contains(orphan));
    assert_eq!(
        streamer.retain_l0_collision(orphan),
        AabbCollisionReadiness::Ready,
        "孤儿在途回包顺带入 LRU 后，后续消费者应直接零拷贝复用"
    );
    assert_eq!(hook.build_count(orphan), 1);
}

#[test]
fn clearing_liquid_in_deep_pure_water_stays_ready_without_meshing() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let ocean_gen = TerrainGenerator::new(TerrainConfig {
        seed: 19,
        base_height: -80,
        relief: 8.0,
        sea_level: 80,
        caves: false,
    });
    let hook = L0MeshTestHook::new();
    let mut streamer =
        WorldStreamer::new(ocean_gen, StreamerConfig::default()).with_content(content);
    streamer.set_mesh_test_hook(Arc::clone(&hook));

    let water_cc = ChunkCoord::new(0, 0, 0);
    let orig = water_cc.origin_voxel().unwrap();

    // 1. 深层纯水中心整块清空液体为纯空气（周边 26 邻块仍为均匀纯水）：
    //    natural 与 block 均无固体表面变化，仅 liquid 列偏离基线。
    let mut clear_edits = Vec::with_capacity(CHUNK_VOLUME);
    for dz in 0..i64::from(CHUNK_EDGE) {
        for dy in 0..i64::from(CHUNK_EDGE) {
            for dx in 0..i64::from(CHUNK_EDGE) {
                clear_edits.push((
                    WorldVoxel::new(orig[0] + dx, orig[1] + dy, orig[2] + dz),
                    VoxelSample::AIR,
                ));
            }
        }
    }
    let (outcome, _undo) = streamer.commit_vdb_edits(&clear_edits).unwrap();
    assert_eq!(outcome.modified_voxels, CHUNK_VOLUME);
    assert!(outcome.dirty_chunks.is_empty());
    assert!(
        streamer.active_dirty_l0.contains(&water_cc),
        "整块液体变化仍应保留在 active_dirty_l0 供流体/摘要追踪"
    );
    assert!(
        !streamer.active_surface_dirty_l0.contains(&water_cc),
        "纯液体清空不得污染固体表面脏集合 active_surface_dirty_l0"
    );

    // 禁用纯视觉构网且无视觉槽时，Walk 与瞄准射线均应直接 Ready 且零构网。
    streamer.set_in_flight_limits(16, 0);
    assert_eq!(
        streamer.chunk_collision_readiness(water_cc),
        AabbCollisionReadiness::Ready
    );
    assert_eq!(
        streamer.prepare_walk_collision_aabb([7.0, 6.0, 7.0], [9.0, 9.0, 9.0]),
        AabbCollisionReadiness::Ready,
        "纯水深处清空中心块液体后 Walk 必须立即 Ready 绝不冻结"
    );
    assert_eq!(streamer.walk_collision_retained_count(), 0);
    let aim = streamer.raycast_aim([8.0, 8.0, 8.0], [1.0, 0.0, 0.0], 12.0);
    assert_eq!(aim.readiness, AabbCollisionReadiness::Ready);
    assert!(aim.hit.is_none());
    assert_eq!(streamer.raycast_collision_retained_count(), 0);
    assert_eq!(hook.build_count(water_cc), 0);
    assert!(streamer.is_idle());

    // 2. 若在已清空纯水块内真实放置一块硬砖，则立刻进入 active_surface_dirty_l0 并判为 Loading；
    //    破坏该砖块回到纯空气后再次立即恢复 Ready。
    let brick_voxel = WorldVoxel::new(orig[0] + 16, orig[1] + 16, orig[2] + 16);
    let (_, brick_undo) = streamer
        .commit_vdb_edits(&[(
            brick_voxel,
            VoxelSample {
                block: brick,
                ..VoxelSample::AIR
            },
        )])
        .unwrap();
    assert_eq!(
        streamer.chunk_collision_readiness(water_cc),
        AabbCollisionReadiness::Loading
    );
    let _ = streamer.apply_vdb_undo(brick_undo).unwrap();
    assert_eq!(
        streamer.chunk_collision_readiness(water_cc),
        AabbCollisionReadiness::Ready
    );
    assert_eq!(hook.build_count(water_cc), 0);
}

#[test]
fn reopen_with_liquid_only_mixed_neighbor_keeps_deep_water_walk_and_raycast_ready() {
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = TempDirGuard(std::env::temp_dir().join(format!(
        "verdantor_m8_32_reopen_liquid_mixed_{}_{nanos}",
        std::process::id()
    )));
    std::fs::create_dir_all(&dir.0).unwrap();

    let ocean_gen = TerrainGenerator::new(TerrainConfig {
        seed: 19,
        base_height: -80,
        relief: 8.0,
        sea_level: 80,
        caves: false,
    });
    let t_water = ChunkCoord::new(0, 0, 0);
    let n_mixed_liq = ChunkCoord::new(1, 0, 0);
    let t_cleared = ChunkCoord::new(2, 0, 0);

    // 1. 保存前：t_water 保持纯水，n_mixed_liq 仅清一格 liquid，t_cleared 整块清为空气；三者均无固体表面。
    {
        let storage = Arc::new(
            WorldStorage::create_new(&dir.0, crate::WorldMeta::with_seed(ocean_gen.config().seed))
                .unwrap(),
        );
        let mut streamer =
            WorldStreamer::with_storage(ocean_gen, StreamerConfig::default(), Arc::clone(&storage));
        let n_orig = n_mixed_liq.origin_voxel().unwrap();
        let _ = streamer
            .commit_vdb_edits(&[(
                WorldVoxel::new(n_orig[0] + 4, n_orig[1] + 4, n_orig[2] + 4),
                VoxelSample::AIR,
            )])
            .unwrap();

        let c_orig = t_cleared.origin_voxel().unwrap();
        let mut clear_all = Vec::with_capacity(CHUNK_VOLUME);
        for dz in 0..i64::from(CHUNK_EDGE) {
            for dy in 0..i64::from(CHUNK_EDGE) {
                for dx in 0..i64::from(CHUNK_EDGE) {
                    clear_all.push((
                        WorldVoxel::new(c_orig[0] + dx, c_orig[1] + dy, c_orig[2] + dz),
                        VoxelSample::AIR,
                    ));
                }
            }
        }
        let _ = streamer.commit_vdb_edits(&clear_all).unwrap();
        assert!(streamer.active_dirty_l0.contains(&n_mixed_liq));
        assert!(!streamer.active_surface_dirty_l0.contains(&n_mixed_liq));
        assert_eq!(
            streamer.prepare_walk_collision_aabb([7.0, 6.0, 7.0], [9.0, 9.0, 9.0]),
            AabbCollisionReadiness::Ready
        );
        streamer.shutdown().unwrap();
    }

    // 2. 冷重开后：无视觉槽且禁用构网，首次 Walk 与瞄准射线必须直接 Ready，不误判 Loading 或触发构网。
    let reopened_storage = Arc::new(WorldStorage::open_existing(&dir.0).unwrap());
    let hook = L0MeshTestHook::new();
    let mut reopened =
        WorldStreamer::with_storage(ocean_gen, StreamerConfig::default(), reopened_storage);
    reopened.set_mesh_test_hook(Arc::clone(&hook));
    reopened.set_in_flight_limits(16, 0);

    assert!(reopened.active_dirty_l0.contains(&n_mixed_liq));
    assert!(
        !reopened.active_surface_dirty_l0.contains(&n_mixed_liq),
        "冷重开启动窥探必须保留仅液体混合块的固体单态事实，不得误入 active_surface_dirty_l0"
    );
    assert!(!reopened.active_surface_dirty_l0.contains(&t_cleared));
    assert_eq!(
        reopened.prepare_walk_collision_aabb([7.0, 6.0, 7.0], [9.0, 9.0, 9.0]),
        AabbCollisionReadiness::Ready,
        "冷重开后紧邻仅液体混合邻块的深水块首次 Walk 必须立即 Ready"
    );
    assert_eq!(
        reopened.prepare_walk_collision_aabb([39.0, 6.0, 7.0], [41.0, 9.0, 9.0]),
        AabbCollisionReadiness::Ready,
        "冷重开后紧邻仅液体混合邻块的整块清空气深水块首次 Walk 必须立即 Ready"
    );
    let aim = reopened.raycast_aim([12.0, 8.0, 8.0], [1.0, 0.0, 0.0], 12.0);
    assert_eq!(aim.readiness, AabbCollisionReadiness::Ready);
    assert!(aim.hit.is_none());
    assert_eq!(reopened.walk_collision_retained_count(), 0);
    assert_eq!(reopened.raycast_collision_retained_count(), 0);
    assert_eq!(hook.build_count(t_water), 0);
    assert_eq!(hook.build_count(n_mixed_liq), 0);
    assert_eq!(hook.build_count(t_cleared), 0);
    assert!(reopened.is_idle());

    // 3. 验证纯物理供给到包路径同样折叠 active_surface_dirty_l0（无须等待视觉安装）。
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let mut reopened = reopened.with_content(content);
    let t_orig = t_water.origin_voxel().unwrap();
    let _ = reopened
        .commit_vdb_edits(&[(
            WorldVoxel::new(t_orig[0] + 16, t_orig[1] + 16, t_orig[2] + 16),
            VoxelSample {
                block: brick,
                ..VoxelSample::AIR
            },
        )])
        .unwrap();
    // 模拟 n_mixed_liq 曾被保守标入 active_surface_dirty_l0，通过 t_water 的纯物理供给加载 n_mixed_liq 到包后应自动折叠。
    reopened.active_surface_dirty_l0.insert(n_mixed_liq);
    let _ = reopened.retain_l0_collision(t_water);
    let mut ev = Vec::new();
    reopened.wait_until_idle(&mut ev);
    assert!(
        !reopened.active_surface_dirty_l0.contains(&n_mixed_liq),
        "纯物理供给 Gen 到包必须同步折叠固体匹配基线的仅液体混合块"
    );
    drop(reopened);
}

#[test]
fn orphan_physics_producers_remain_bounded_under_visual_backpressure_and_reattach_single_flight() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let sky_gen = TerrainGenerator::new(TerrainConfig {
        base_height: -64,
        relief: 0.0,
        sea_level: -128,
        caves: false,
        ..TerrainConfig::default()
    });
    let hook = L0MeshTestHook::new();
    let targets = [
        ChunkCoord::new(0, 3, 0),
        ChunkCoord::new(2, 3, 0),
        ChunkCoord::new(4, 3, 0),
        ChunkCoord::new(6, 3, 0),
    ];
    let gates: Vec<_> = targets.iter().map(|&c| hook.install_gate(c)).collect();

    let mut streamer = WorldStreamer::new(sky_gen, StreamerConfig::default()).with_content(content);
    streamer.set_mesh_test_hook(Arc::clone(&hook));

    // 四个互不重叠的独立砖块，其 26 邻域均为纯空气，数据闭包立即可构网。
    let mut edits = Vec::new();
    for &cc in &targets {
        let o = cc.origin_voxel().unwrap();
        edits.push((
            WorldVoxel::new(o[0] + 16, o[1] + 16, o[2] + 16),
            VoxelSample {
                block: brick,
                ..VoxelSample::AIR
            },
        ));
    }
    let _ = streamer.commit_vdb_edits(&edits).unwrap();

    // 持续视觉背压（max_mesh == 0），验证孤儿在途物理生产者不提前返还配额，在途数严格 <= 2。
    streamer.set_in_flight_limits(16, 0);

    let aim_at = |s: &mut WorldStreamer, cc: ChunkCoord| -> AimRaycastOutcome {
        let cx = cc.x as f32 * crate::collision::CHUNK_SIZE_METERS + 8.25;
        let cy = cc.y as f32 * crate::collision::CHUNK_SIZE_METERS + 11.0;
        let cz = cc.z as f32 * crate::collision::CHUNK_SIZE_METERS + 8.25;
        s.raycast_aim([cx, cy, cz], [0.0, -1.0, 0.0], 12.0)
    };

    // 1. 瞄准 t0 与 t1 并逐一移开成孤儿：两者占满 MIN_PHYSICS_MESH_IN_FLIGHT = 2。
    assert_eq!(
        aim_at(&mut streamer, targets[0]).readiness,
        AabbCollisionReadiness::Loading
    );
    gates[0].wait_entered();
    let t0_ticket = streamer.in_flight_mesh[&targets[0]].ticket;
    streamer.clear_raycast_collision_demand();
    assert!(!streamer.is_l0_collision_retained(targets[0]));
    assert!(streamer.in_flight_mesh.contains_key(&targets[0]));

    assert_eq!(
        aim_at(&mut streamer, targets[1]).readiness,
        AabbCollisionReadiness::Loading
    );
    // 兼容 RAYON_NUM_THREADS=1：t0 已占住唯一工作线程时，仅断言 t1 已同步派发并登记在途票据，
    // 不等待第二个工作线程实际进入门控（多线程下 gates[1] 仍会拦住 t1 直到统一放行）。
    assert_eq!(gates[1].spawned_count(), 1);
    assert!(streamer.in_flight_mesh.contains_key(&targets[1]));
    streamer.clear_raycast_collision_demand();
    assert!(!streamer.is_l0_collision_retained(targets[1]));
    assert_eq!(streamer.in_flight_mesh.len(), 2);

    // 2. 持续切换瞄准 t2、t3：由于孤儿 t0/t1 仍在后台运行，不得越界继续派发。
    assert_eq!(
        aim_at(&mut streamer, targets[2]).readiness,
        AabbCollisionReadiness::Loading
    );
    streamer.clear_raycast_collision_demand();
    assert_eq!(
        aim_at(&mut streamer, targets[3]).readiness,
        AabbCollisionReadiness::Loading
    );
    assert_eq!(
        streamer.in_flight_mesh.len(),
        2,
        "孤儿在途物理任务未回包前绝不得返还保底配额导致无界派发"
    );
    assert_eq!(gates[2].spawned_count(), 0);
    assert_eq!(gates[3].spawned_count(), 0);
    assert!(!streamer.in_flight_mesh.contains_key(&targets[2]));
    assert!(!streamer.in_flight_mesh.contains_key(&targets[3]));
    assert!(streamer.ready_mesh.contains(&targets[3]));

    // 3. 步行重挂同目标 t0：复用原在途票据且仍不增派。
    let t0_min = [7.4, 55.5, 7.4];
    let t0_max = [8.6, 57.5, 8.6];
    assert_eq!(
        streamer.prepare_walk_collision_aabb(t0_min, t0_max),
        AabbCollisionReadiness::Loading
    );
    assert_eq!(streamer.in_flight_mesh[&targets[0]].ticket, t0_ticket);
    assert_eq!(streamer.in_flight_mesh.len(), 2);

    // 4. 放行全部暂停门并在持续 max_mesh == 0 下收敛：t0 仅构建一次、t1 孤儿干净收敛、t3 随后获槽就绪。
    for g in &gates {
        g.release();
    }
    let mut ev = Vec::new();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !streamer.is_idle() {
        assert!(
            std::time::Instant::now() < deadline,
            "持续 max_mesh == 0 下放行后最终应全部收敛"
        );
        streamer.poll(&mut ev);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }

    assert_eq!(
        hook.build_count(targets[0]),
        1,
        "同目标重挂必须严格只构建一次"
    );
    assert_eq!(hook.build_count(targets[1]), 1);
    assert_eq!(
        hook.build_count(targets[2]),
        0,
        "未派发且已放弃的 t2 不得浪费构建"
    );
    assert_eq!(
        hook.build_count(targets[3]),
        1,
        "释放槽位后仍活跃的 t3 必须获槽收敛"
    );
    assert_eq!(
        streamer.prepare_walk_collision_aabb(t0_min, t0_max),
        AabbCollisionReadiness::Ready
    );
    let t3_hit = aim_at(&mut streamer, targets[3]);
    assert_eq!(t3_hit.readiness, AabbCollisionReadiness::Ready);
    assert!(t3_hit.hit.is_some());
    assert!(!streamer.collider().contains(targets[1]));
}

#[test]
fn arbitrary_coordinate_edits_work_without_view_and_persist_with_accurate_summaries() {
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = TempDirGuard(std::env::temp_dir().join(format!(
        "verdantor_m8_33_arbitrary_persist_{}_{nanos}",
        std::process::id()
    )));
    std::fs::create_dir_all(&dir.0).unwrap();

    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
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
        (2100.0 + 0.5) * crate::VOXEL_SIZE_METERS,
        (3200.0 + 0.5) * crate::VOXEL_SIZE_METERS,
        (2100.0 + 0.5) * crate::VOXEL_SIZE_METERS,
    ];
    let sphere_v = [2100, 3200, 2100];

    // 1. 零视图（view.is_none()）下覆盖全部编辑入口：高空放发光块/拆块、深岩改块、自然单格放置、球形填充、建造事务与 SDF 塑形。
    {
        let storage = Arc::new(
            WorldStorage::create_new(&dir.0, crate::WorldMeta::with_seed(generator.config().seed))
                .unwrap(),
        );
        let mut streamer =
            WorldStreamer::with_storage(generator, StreamerConfig::default(), Arc::clone(&storage))
                .with_content(Arc::clone(&content));
        assert!(streamer.chunks().is_empty());

        // 高空放发光灯笼 -> 权威目录与摘要立刻反映 Mixed + EMISSIVE。
        let sky_out = streamer.edit_block(sky_v, lantern);
        assert_eq!(sky_out.modified_voxels, 1);
        let sky_sum = streamer.query_chunk_summary(sky_cc);
        assert_eq!(sky_sum.state, voxel::RegionState::Mixed);
        assert!(sky_sum.flags.contains(voxel::SummaryFlags::EMISSIVE));

        // 破坏并重放非发光砖块验证 break_voxel 与摘要同步清除 EMISSIVE。
        let (brk_out, mined) = streamer.break_voxel(sky_v, &content);
        assert_eq!(brk_out.modified_voxels, 1);
        assert_eq!(mined.and_then(|m| m.block_id), Some(lantern));
        assert_eq!(
            streamer.query_chunk_summary(sky_cc),
            voxel::RegionSummary::EMPTY
        );

        let _ = streamer.edit_block(sky_v, brick);
        let sky_brick_sum = streamer.query_chunk_summary(sky_cc);
        assert_eq!(sky_brick_sum.state, voxel::RegionState::Mixed);
        assert!(!sky_brick_sum.flags.contains(voxel::SummaryFlags::EMISSIVE));

        // 深岩块修改（AlwaysSolid 区域）无需任何 L0 切分。
        let deep_out = streamer.edit_block(deep_v, stone);
        assert_eq!(deep_out.modified_voxels, 1);
        assert_eq!(streamer.sample_voxel(deep_v).unwrap().block, stone);
        assert_eq!(
            streamer.query_chunk_summary(deep_cc).state,
            voxel::RegionState::Mixed
        );

        // 自然单格放置与球形填充 + SDF 塑形。
        let nat_out = streamer.place_natural_voxel(nat_v, rock_nat);
        assert_eq!(nat_out.modified_voxels, 1);
        assert!(streamer.sample_voxel(nat_v).unwrap().natural.is_inside());

        let sph_out = streamer.edit_natural_sphere(sphere_center_m, 1.5, -255, rock_nat);
        assert!(sph_out.modified_voxels > 0);
        assert!(streamer.sample_voxel(sphere_v).unwrap().natural.is_inside());
        let sculpt_out =
            crate::execute_sdf_sculpt(&mut streamer, sphere_v, crate::SculptMode::Smooth, 2, 0.5);
        assert!(sculpt_out.modified_voxels > 0);

        // 建造预览与事务直接生效于高空冷块。
        let place_req = crate::PlacementRequest {
            item_id: "core:brick".to_owned(),
            anchor: [sky_v[0] + 4, sky_v[1], sky_v[2]],
            place_normal: [0.0, 1.0, 0.0],
            context: crate::PlacementContext {
                shape: crate::PlacementShape::Slab,
                size: 2,
                rotation: 0,
                surface: crate::MaterialForm::Block,
                natural_mode: crate::NaturalPlacementMode::Standard,
            },
        };
        let preview = crate::preview_placement(&streamer, None, &content, &place_req);
        assert_eq!(preview.cost, 4);
        let mut inv = crate::SpatialInventory::default();
        let tx_guard = storage.begin_edit_tx();
        assert!(matches!(
            crate::execute_placement_transaction(
                &mut inv,
                crate::PlayMode::Creative,
                &mut streamer,
                None,
                &content,
                &place_req,
                Some(&tx_guard),
            ),
            crate::PlacementOutcome::Placed {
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
    let reopened_storage = Arc::new(WorldStorage::open_existing(&dir.0).unwrap());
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
        voxel::RegionState::Mixed
    );
    reopened.shutdown().unwrap();
}

#[test]
fn far_ln_edit_refreshes_coarse_mesh_without_l0_split_and_revert_folds_cleanly() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 23,
        base_height: 16,
        relief: 0.0,
        sea_level: 0,
        caves: false,
    });
    let mut streamer = WorldStreamer::new(
        generator,
        StreamerConfig {
            max_in_flight_gen: 16,
            max_in_flight_mesh: 16,
            unload_hysteresis: 0,
            max_lod: MAX_LOD_LEVEL,
        },
    )
    .with_content(content);

    let view = LodViewParams {
        camera_pos: [8.0, 20.0, 8.0],
        camera_forward: [0.0, 0.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: MAX_LOD_LEVEL,
        quality: LodQuality::Medium,
        root_radius: 4,
    };
    streamer.update_view(view);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);

    // 选取一个已交付且完全在 L0 细化半径之外的远距 L2 粗节点（覆盖地表上方高空与地表）。
    let far_lod = streamer
        .lod_tree
        .desired()
        .iter()
        .copied()
        .find(|lod| {
            lod.level == 2 && streamer.is_delivered(*lod) && lod.coord.y == 0 && lod.coord.x >= 4
        })
        .expect("Medium 视距下必须存在远距已交付 L2 粗节点");
    let far_l0 = ChunkCoord::new(
        far_lod.coord.x * 4,
        far_lod.coord.y * 4 + 2,
        far_lod.coord.z * 4,
    );
    assert!(
        !streamer.is_desired_l0(far_l0),
        "前置条件：目标块必须位于远距 L2 下而非 L0"
    );
    assert!(!streamer.chunks().contains_key(&far_l0));

    // 1. 在远距 L2 节点的空域子块内建造 4×4×4 硬砖团（L2 step=4 足以稳定可见）。
    let orig = far_l0.origin_voxel().unwrap();
    let mut placed = Vec::new();
    for dz in 8..12_i64 {
        for dy in 8..12_i64 {
            for dx in 8..12_i64 {
                let v = [orig[0] + dx, orig[1] + dy, orig[2] + dz];
                placed.push(v);
                let out = streamer.edit_block(v, brick);
                assert_eq!(out.modified_voxels, 1);
            }
        }
    }
    assert!(
        !streamer.is_desired_l0(far_l0),
        "远距 Ln 内编辑绝不得强行把粗节点拆为 L0"
    );
    assert!(
        !streamer.chunks().contains_key(&far_l0),
        "远距 Ln 内编辑绝不得把目标块强行拉入视觉 L0 chunks"
    );
    assert!(streamer.is_desired(far_lod));
    assert_eq!(streamer.sample_voxel(placed[0]).unwrap().block, brick);

    ev.clear();
    streamer.wait_until_idle(&mut ev);
    let first_refresh = ev
        .iter()
        .rev()
        .find_map(|e| match e {
            WorldEvent::MeshReady { coord, geometry } if *coord == far_lod => {
                Some(Arc::clone(geometry))
            }
            _ => None,
        })
        .expect("远距 L2 节点必须收到刷新后的粗网格 MeshReady");
    assert!(!first_refresh.is_empty());

    // 2. 在同一已脏子块内二次追加第二簇 4×4×4 砖块（coverage_changed == false）：仍须立即派发刷新。
    let mut placed_second = Vec::new();
    for dz in 16..20_i64 {
        for dy in 8..12_i64 {
            for dx in 16..20_i64 {
                let v = [orig[0] + dx, orig[1] + dy, orig[2] + dz];
                placed_second.push(v);
                let out = streamer.edit_block(v, brick);
                assert_eq!(out.modified_voxels, 1);
            }
        }
    }
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    let second_refresh = ev
        .iter()
        .rev()
        .find_map(|e| match e {
            WorldEvent::MeshReady { coord, geometry } if *coord == far_lod => {
                Some(Arc::clone(geometry))
            }
            _ => None,
        })
        .expect("同块二次编辑也必须触发远距 L2 粗网格刷新");
    assert_ne!(
        second_refresh.indices.len(),
        first_refresh.indices.len(),
        "追加砖团后粗网格几何必须真实变化"
    );

    // 3. 将全部远距编辑回退为纯空气：脏块索引自动折叠，且远距 L2 粗网格刷新回无编辑基线。
    for v in placed.into_iter().chain(placed_second) {
        let out = streamer.edit_block(v, crate::BLOCK_AIR);
        assert_eq!(out.modified_voxels, 1);
    }
    assert!(
        !streamer.has_active_dirty_in_node(LodCoord::l0(far_l0)),
        "回退纯空气后活跃脏块必须干净折叠"
    );
    assert!(!streamer.vdb_cold_retained.contains(&far_l0));
    assert!(!streamer.is_desired_l0(far_l0));

    ev.clear();
    streamer.wait_until_idle(&mut ev);
    let reverted_refresh = ev
        .iter()
        .rev()
        .find_map(|e| match e {
            WorldEvent::MeshReady { coord, geometry } if *coord == far_lod => {
                Some(Arc::clone(geometry))
            }
            _ => None,
        })
        .expect("回退纯空气后远距 L2 粗节点必须再次刷新清除建筑几何");
    assert!(
        reverted_refresh.indices.len() < first_refresh.indices.len(),
        "回退后粗网格索引数应小于含砖团时: reverted={}, with_bricks={}",
        reverted_refresh.indices.len(),
        first_refresh.indices.len()
    );
}

#[test]
fn cold_start_boundary_emissive_and_deep_rock_edits_push_complete_light_tiles() {
    let content = ContentRegistry::builtin_core_arc();
    let lantern = content.block_id_by_name("core:lantern_stone").unwrap();
    let stone = content.block_id_by_name("core:stone").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 17,
        base_height: 10,
        relief: 0.0,
        sea_level: 0,
        caves: false,
    });
    let mut streamer = WorldStreamer::new(
        generator,
        StreamerConfig {
            max_in_flight_gen: 16,
            max_in_flight_mesh: 16,
            unload_hysteresis: 0,
            max_lod: MAX_LOD_LEVEL,
        },
    )
    .with_content(Arc::clone(&content));

    let view = LodViewParams::from_focus(
        ChunkCoord::new(0, 0, 0),
        2,
        std::f32::consts::FRAC_PI_4,
        720.0,
        MAX_LOD_LEVEL,
        LodQuality::Medium,
    );
    streamer.update_view(view);
    assert!(
        streamer.chunks().is_empty(),
        "冷启动首次编辑前 chunks 必须为空"
    );

    // 1. 边界发光块（x=28 毗邻 +X 邻块 (1,0,0)）：必须物化邻域并同帧推送 (0,0,0) 与 (1,0,0) 完整点光。
    let emit_out = streamer.edit_block([28, 20, 16], lantern);
    assert_eq!(emit_out.modified_voxels, 1);
    let c0 = ChunkCoord::new(0, 0, 0);
    let c1 = ChunkCoord::new(1, 0, 0);
    assert!(
        emit_out.updated_lights.iter().any(|t| t.coord == c0),
        "编辑块自身光照切片必须推送"
    );
    let nb_tile = emit_out
        .updated_lights
        .iter()
        .find(|t| t.coord == c1)
        .expect("冷启动首次放置 x=28 发光块必须同步推送 +X 邻块点光切片");
    match &nb_tile.data {
        crate::LightTileData::Dense { rgba, .. } => {
            let idx = 16 * (10 + 16 * 8);
            let px = &rgba[idx * 4..idx * 4 + 4];
            assert!(
                px[0] > 0 || px[1] > 0 || px[2] > 0,
                "+X 邻块毗邻单元必须含非零点光: {px:?}"
            );
        }
        other => panic!("+X 邻块应为 Dense 点光切片: {other:?}"),
    }
    assert!(!streamer.light.has_unpushed_tiles());

    // 2. 深岩块 (0, -3, 0)（原 AlwaysSolid 未加载）首次替换石头块：必须立即推送全暗瓦片。
    let deep = ChunkCoord::new(0, -3, 0);
    let deep_orig = deep.origin_voxel().unwrap();
    let deep_out = streamer.edit_block(
        [deep_orig[0] + 10, deep_orig[1] + 10, deep_orig[2] + 10],
        stone,
    );
    assert_eq!(deep_out.modified_voxels, 1);
    let deep_tile = deep_out
        .updated_lights
        .iter()
        .find(|t| t.coord == deep)
        .expect("深岩块首次修改必须立即推送暗瓦片以覆盖环形槽位默认天光");
    assert!(!deep_tile.has_skylight);
    assert_eq!(
        deep_tile.data,
        crate::LightTileData::Uniform {
            rgba: [0, 0, 0, 0],
            valid: 0,
        }
    );

    // 3. 在深岩块 (0, -3, 0) 内再挖空一个 2×2×2 暗洞（顶部有地表块 (0,0,0) 遮挡天光）：
    //    必须产出全暗（sky == 0）且带有效掩码的 Dense 暗瓦片。
    let mut carve_edits = Vec::new();
    for dz in 14..16_i64 {
        for dy in 14..16_i64 {
            for dx in 14..16_i64 {
                carve_edits.push((
                    WorldVoxel::new(deep_orig[0] + dx, deep_orig[1] + dy, deep_orig[2] + dz),
                    VoxelSample::AIR,
                ));
            }
        }
    }
    let (cave_out, _) = streamer.commit_vdb_edits(&carve_edits).unwrap();
    let cave_tile = cave_out
        .updated_lights
        .iter()
        .find(|t| t.coord == deep)
        .expect("深岩挖洞必须立即推送暗洞瓦片");
    assert!(!cave_tile.has_skylight);
    match &cave_tile.data {
        crate::LightTileData::Dense { rgba, .. } => {
            assert!(
                rgba.chunks_exact(4).all(|px| px[3] == 0),
                "深岩暗洞在有地表封顶时绝不得漏入天光"
            );
        }
        other => panic!("深岩挖空 1m 单元应产出 Dense 暗洞切片: {other:?}"),
    }
    assert!(!streamer.light.has_unpushed_tiles());
}

#[test]
fn cold_start_boundary_emissive_under_dy2_roof_pushes_point_light_without_sky_leak() {
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = TempDirGuard(std::env::temp_dir().join(format!(
        "verdantor_m8_33_dy2_roof_emissive_{}_{nanos}",
        std::process::id()
    )));
    std::fs::create_dir_all(&dir.0).unwrap();

    let content = ContentRegistry::builtin_core_arc();
    let lantern = content.block_id_by_name("core:lantern_stone").unwrap();
    // base_height=70：y=0/y=1 为地下岩层，y=2（64..96）含 64..70 实心岩顶封盖，距编辑块 dy=+2。
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 17,
        base_height: 70,
        relief: 0.0,
        sea_level: 0,
        caves: false,
    });

    // 1. 预置贯通 (0,0,0)/(1,0,0)/(0,1,0)/(1,1,0) 的地下洞室（y=12..64 挖空，保留 y=64..70 完整地表封顶）。
    {
        let storage = Arc::new(
            WorldStorage::create_new(&dir.0, crate::WorldMeta::with_seed(generator.config().seed))
                .unwrap(),
        );
        let mut setup =
            WorldStreamer::with_storage(generator, StreamerConfig::default(), Arc::clone(&storage))
                .with_content(Arc::clone(&content));
        let mut carve = Vec::new();
        for z in 12..20_i64 {
            for y in 12..64_i64 {
                for x in 26..38_i64 {
                    carve.push((WorldVoxel::new(x, y, z), VoxelSample::AIR));
                }
            }
        }
        let (out, _) = setup.commit_vdb_edits(&carve).unwrap();
        assert!(out.modified_voxels > 0);
        setup.shutdown().unwrap();
    }

    // 2. 冷启动空视图：chunks 为空，(0,0,0)..(1,2,0) 均为期望 L0 目标，首次在边界 x=30 放自发光方块。
    let storage = Arc::new(WorldStorage::open_existing(&dir.0).unwrap());
    let mut streamer = WorldStreamer::with_storage(
        generator,
        StreamerConfig {
            max_in_flight_gen: 16,
            max_in_flight_mesh: 16,
            unload_hysteresis: 0,
            max_lod: MAX_LOD_LEVEL,
        },
        storage,
    )
    .with_content(content);

    let view = LodViewParams::from_focus(
        ChunkCoord::new(0, 1, 0),
        3,
        std::f32::consts::FRAC_PI_4,
        720.0,
        MAX_LOD_LEVEL,
        LodQuality::High,
    );
    streamer.update_view(view);
    assert!(
        streamer.chunks().is_empty(),
        "冷启动首次编辑前 chunks 必须为空"
    );
    let c0 = ChunkCoord::new(0, 0, 0);
    let c1 = ChunkCoord::new(1, 0, 0);
    let roof1 = ChunkCoord::new(1, 2, 0);
    assert!(streamer.is_visual_l0_target(c0));
    assert!(streamer.is_visual_l0_target(c1));
    assert!(streamer.is_visual_l0_target(ChunkCoord::new(1, 1, 0)));
    assert!(streamer.is_visual_l0_target(roof1));

    let emit_out = streamer.edit_block([30, 16, 16], lantern);
    assert_eq!(emit_out.modified_voxels, 1);
    assert!(
        streamer.chunks().contains_key(&roof1),
        "新物化的非不透明邻块列必须回填 sky_cols 并在结算前物化 dy=+2 地表封顶 (1,2,0)"
    );

    let c0_tile = emit_out
        .updated_lights
        .iter()
        .find(|t| t.coord == c0)
        .expect("编辑块 (0,0,0) 必须同步推送点光切片");
    assert!(
        !c0_tile.has_skylight,
        "地下洞室 (0,0,0) 有地表封顶，绝不得漏入天光"
    );
    match &c0_tile.data {
        crate::LightTileData::Dense { rgba, .. } => {
            assert!(
                rgba.chunks_exact(4).all(|px| px[3] == 0),
                "(0,0,0) 所有单元天光分量必须为 0"
            );
            // x=28, y=16, z=16 -> 光照格 (14, 8, 8)
            let idx = 14 + 16 * (8 + 16 * 8);
            let px = &rgba[idx * 4..idx * 4 + 4];
            assert!(
                px[0] > 0 || px[1] > 0 || px[2] > 0,
                "(0,0,0) 洞室内必须含非零点光: {px:?}"
            );
        }
        other => panic!("(0,0,0) 应为 Dense 点光切片: {other:?}"),
    }

    let c1_tile = emit_out
        .updated_lights
        .iter()
        .find(|t| t.coord == c1)
        .expect("+X 邻块 (1,0,0) 必须同步推送点光切片");
    assert!(
        !c1_tile.has_skylight,
        "地下洞室 +X 邻块 (1,0,0) 在 dy=+2 地表封顶下绝不得漏入天光"
    );
    match &c1_tile.data {
        crate::LightTileData::Dense { rgba, .. } => {
            assert!(
                rgba.chunks_exact(4).all(|px| px[3] == 0),
                "+X 邻块 (1,0,0) 所有单元天光分量必须为 0（防 dy>=2 封顶漏扫）"
            );
            // x=32, y=16, z=16 -> 光照格 (0, 8, 8)
            let idx = 16 * (8 + 16 * 8);
            let px = &rgba[idx * 4..idx * 4 + 4];
            assert!(
                px[0] > 0 || px[1] > 0 || px[2] > 0,
                "+X 邻块 (1,0,0) 毗邻洞室单元必须含非零点光: {px:?}"
            );
        }
        other => panic!("+X 邻块 (1,0,0) 应为 Dense 点光切片: {other:?}"),
    }
    assert!(!streamer.light.has_unpushed_tiles());
    streamer.shutdown().unwrap();
}

#[test]
fn extreme_i64_coordinate_edits_and_worldgen_caves_never_overflow() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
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
        let req = crate::PlacementRequest {
            item_id: "core:brick".to_owned(),
            anchor: v,
            place_normal: [1.0, 0.0, 0.0],
            context: crate::PlacementContext {
                shape: crate::PlacementShape::Sphere,
                size: 2,
                rotation: 0,
                surface: crate::MaterialForm::Block,
                natural_mode: crate::NaturalPlacementMode::Adaptive,
            },
        };
        let _ = crate::preview_placement(&streamer, None, &content, &req);
        let _ = crate::preview_sdf_sculpt(&streamer, v, crate::SculptMode::Smooth, 2, 0.5);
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

#[test]
fn empty_sky_4000m_and_deep_rock_idle_have_zero_l0_and_walk_raycast_stay_responsive() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer =
        WorldStreamer::new(generator, StreamerConfig::default()).with_content(Arc::clone(&content));

    // 1. +4000m 纯空高空闲置与移动：零多余 L0 块，步行与瞄准立即 Ready 不冻结。
    let sky_view = LodViewParams {
        camera_pos: [8.0, 4_000.0, 8.0],
        camera_forward: [0.0, -1.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: MAX_LOD_LEVEL,
        quality: LodQuality::Medium,
        root_radius: 4,
    };
    let mut ev = Vec::new();
    for pos in [
        [8.0, 4_000.0, 8.0],
        [28.0, 4_012.0, -12.0],
        [8.0, 4_000.0, 8.0],
    ] {
        streamer.update_view(LodViewParams {
            camera_pos: pos,
            ..sky_view
        });
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(
            streamer.lod_tree.desired_l0().is_empty(),
            "+4000m 纯空高空不得强拆多余 L0 块"
        );
        assert!(streamer.delivered[0].is_empty());
        assert!(streamer.chunks.is_empty());
    }
    assert_eq!(
        streamer.prepare_walk_collision_aabb([7.6, 3_999.0, 7.6], [8.4, 4_001.0, 8.4]),
        AabbCollisionReadiness::Ready
    );
    let sky_aim = streamer.raycast_aim([8.0, 4_000.0, 8.0], [0.0, -1.0, 0.0], 12.0);
    assert_eq!(sky_aim.readiness, AabbCollisionReadiness::Ready);
    assert!(sky_aim.hit.is_none());
    assert!(streamer.lod_tree.desired_l0().is_empty());

    // 2. +4000m 纯空首砖：当帧原子裂开至 L0、空 L4 祖先立即退场、不滞留 staged_meshes，且碰撞/射线立即可用不穿墙。
    let sky_chunk = ChunkCoord::new(0, 250, 0);
    let sky_lod = LodCoord::l0(sky_chunk);
    let sky_origin = sky_chunk.origin_voxel().unwrap();
    let sky_edit = streamer.edit_block(
        [sky_origin[0] + 4, sky_origin[1] + 4, sky_origin[2] + 4],
        brick,
    );
    assert_eq!(sky_edit.modified_voxels, 1);
    assert!(
        sky_edit
            .updated_meshes
            .iter()
            .any(|(c, g)| *c == sky_lod && !g.is_empty()),
        "+4000m 纯空首砖必须在当帧经 updated_meshes 返回非空 L0 网格"
    );
    assert!(streamer.is_delivered(sky_lod));
    assert!(!streamer.staged_meshes.contains_key(&sky_lod));
    assert!(streamer.find_delivered_ancestor(sky_lod).is_none());
    assert!(streamer.stale_delivered.is_empty());
    assert!(streamer.collider().contains(sky_chunk));

    let hit_brick = streamer.raycast_aim([2.25, 4_006.0, 2.25], [0.0, -1.0, 0.0], 8.0);
    assert_eq!(hit_brick.readiness, AabbCollisionReadiness::Ready);
    assert!(
        hit_brick.hit.is_some(),
        "首砖放置后瞄准射线必须立刻命中不穿墙"
    );
    assert_eq!(
        streamer.prepare_walk_collision_aabb([2.0, 4_002.0, 2.0], [2.5, 4_003.5, 2.5]),
        AabbCollisionReadiness::Ready
    );
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());

    // 3. -1000m 深岩闲置与移动：零多余视觉 L0 块，步行/瞄准按需物理收敛且不冻结，首格编辑当帧交付。
    let deep_view = LodViewParams {
        camera_pos: [8.0, -1_000.0, 8.0],
        root_radius: 2,
        ..sky_view
    };
    for pos in [
        [8.0, -1_000.0, 8.0],
        [24.0, -1_004.0, 4.0],
        [8.0, -1_000.0, 8.0],
    ] {
        streamer.update_view(LodViewParams {
            camera_pos: pos,
            ..deep_view
        });
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(
            streamer.lod_tree.desired_l0().is_empty(),
            "-1000m 深岩闲置/移动不得强拆多余 L0 块"
        );
        assert!(streamer.delivered[0].is_empty());
    }
    let _ = streamer.prepare_walk_collision_aabb([7.6, -1_001.0, 7.6], [8.4, -999.0, 8.4]);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert_eq!(
        streamer.prepare_walk_collision_aabb([7.6, -1_001.0, 7.6], [8.4, -999.0, 8.4]),
        AabbCollisionReadiness::Ready
    );
    assert!(
        streamer.lod_tree.desired_l0().is_empty(),
        "深岩步行物理保活绝不得反向触发视觉 L0 细分"
    );
    streamer.clear_walk_collision_demand();
    streamer.clear_raycast_collision_demand();

    let deep_chunk = ChunkCoord::new(0, -63, 0);
    let deep_lod = LodCoord::l0(deep_chunk);
    let deep_origin = deep_chunk.origin_voxel().unwrap();
    let deep_edit = streamer.edit_block(
        [deep_origin[0] + 4, deep_origin[1] + 4, deep_origin[2] + 4],
        brick,
    );
    assert_eq!(deep_edit.modified_voxels, 1);
    assert!(
        deep_edit
            .updated_meshes
            .iter()
            .any(|(c, g)| *c == deep_lod && !g.is_empty()),
        "-1000m 深岩首格编辑同样必须在当帧交付非空 L0 网格"
    );
    assert!(streamer.is_delivered(deep_lod));
    assert!(!streamer.staged_meshes.contains_key(&deep_lod));
    assert!(streamer.stale_delivered.is_empty());
}

#[test]
fn cleared_high_altitude_many_dirty_chunks_first_brick_delivers_in_single_frame() {
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = TempDirGuard(std::env::temp_dir().join(format!(
        "verdantor_cleared_sky_many_dirty_{}_{nanos}",
        std::process::id()
    )));
    std::fs::create_dir_all(&dir.0).unwrap();

    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let storage = Arc::new(
        WorldStorage::create_new(&dir.0, crate::WorldMeta::with_seed(generator.config().seed))
            .unwrap(),
    );

    // 在 +4000m 高空批量制造 270 个（> MAX_EMPTY_SHORT_CIRCUIT_PER_DISPATCH=256）历史脏块并全部清空落盘。
    let mut brick_chunk = ChunkData::uniform(VoxelSample::AIR);
    {
        let mut ed = brick_chunk.edit();
        ed.set_block(LocalPos::new(4, 4, 4).unwrap().index(), brick);
        brick_chunk = ed.finish_compacted();
    }
    let brick_arc = Arc::new(brick_chunk);
    let air_arc = Arc::new(ChunkData::uniform(VoxelSample::AIR));
    let mut coords = Vec::with_capacity(270);
    for cz in 0..5_i64 {
        for cy in 250..256_i64 {
            for cx in 0..9_i64 {
                coords.push(ChunkCoord::new(cx, cy, cz));
            }
        }
    }
    assert_eq!(coords.len(), 270);
    let dirty_batch: Vec<_> = coords
        .iter()
        .map(|&c| (c, Arc::clone(&brick_arc)))
        .collect();
    storage.mark_dirty_batch(&dirty_batch);
    storage.flush().unwrap();
    let clear_batch: Vec<_> = coords.iter().map(|&c| (c, Arc::clone(&air_arc))).collect();
    storage.mark_dirty_batch(&clear_batch);
    storage.flush().unwrap();

    // 冷重开加载含 270 个已清空历史脏块的存档：高空应零多余 L0 块，且放首砖 1 帧同步交付无上限截断。
    let mut streamer =
        WorldStreamer::with_storage(generator, StreamerConfig::default(), Arc::clone(&storage))
            .with_content(Arc::clone(&content));
    let sky_view = LodViewParams {
        camera_pos: [8.0, 4_000.0, 8.0],
        camera_forward: [0.0, -1.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: MAX_LOD_LEVEL,
        quality: LodQuality::Medium,
        root_radius: 4,
    };
    streamer.update_view(sky_view);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);
    assert_eq!(streamer.persisted_dirty.len(), 270);
    assert!(streamer.active_dirty_l0.is_empty());
    assert!(streamer.lod_tree.desired_l0().is_empty());
    assert!(streamer.delivered[0].is_empty());

    let target_c0 = ChunkCoord::new(0, 250, 0);
    let target_lod = LodCoord::l0(target_c0);
    let orig = target_c0.origin_voxel().unwrap();
    let outcome = streamer.edit_block([orig[0] + 4, orig[1] + 4, orig[2] + 4], brick);
    assert_eq!(outcome.modified_voxels, 1);
    assert!(
        outcome
            .updated_meshes
            .iter()
            .any(|(c, g)| *c == target_lod && !g.is_empty()),
        "已清空高空 270 历史脏块后放首砖必须当帧交付，不得滞留或被粗节点上限截断"
    );
    assert!(streamer.is_delivered(target_lod));
    assert!(!streamer.staged_meshes.contains_key(&target_lod));
    assert!(streamer.stale_delivered.is_empty());
    assert!(streamer.find_delivered_ancestor(target_lod).is_none());

    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
    streamer.shutdown_discard();
    drop(storage);
}

#[test]
fn non_empty_face_and_edge_seam_and_non_empty_ancestor_defer_conservatively() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig {
        base_height: -64,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let cfg = StreamerConfig {
        max_in_flight_gen: 8,
        max_in_flight_mesh: 8,
        unload_hysteresis: 0,
        max_lod: 1,
    };

    // 子场景 A：新砖贴共享面，相邻 L1 粗节点共享面采样带存在权威砖块（即使该粗节点被模拟为粗采样空网格，
    // 也严禁拿粗采样空网格代替精细无表面判定），空祖先禁止退场，保守走异步原子换挡等待。
    {
        let mut streamer = WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
        let view = LodViewParams {
            camera_pos: [-16.0, 8_008.0, 8.0],
            camera_forward: [1.0, 0.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 180.0,
            max_lod: 1,
            quality: LodQuality::Medium,
            root_radius: 4,
        };
        streamer.update_view(view);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        // anc = L1(0, 250, 0) 距相机 16m (SSE≈13.6>7.0)，nb_face = L1(1, 250, 0) 距相机 48m (SSE≈4.53<=7.0)。
        // 编辑前两者均作为空 L1 交付；在 anc 紧贴共享面 x=63 放砖（落入 nb_face 的 NegX 采样带 [59, 72)），
        // 即使 nb_face 在屏网格为空，边界判定也必须依据权威体素而非屏幕空网格拒绝免锁。
        let nb_face = LodCoord::new(1, ChunkCoord::new(1, 250, 0));
        let anc = LodCoord::new(1, ChunkCoord::new(0, 250, 0));
        assert!(streamer.is_desired(nb_face) && streamer.is_delivered(nb_face));
        assert!(streamer.is_desired(anc) && streamer.is_delivered(anc));
        assert!(!streamer.delivered_non_empty_lod.contains(&anc));
        assert!(!streamer.delivered_non_empty_lod.contains(&nb_face));

        // 在 anc 内紧贴共享面 (x=63) 放砖，触发 anc 裂开且 nb_face 的 NegX 过渡面激活。
        let target_c0 = ChunkCoord::new(1, 500, 0);
        let target_lod = LodCoord::l0(target_c0);
        let outcome = streamer.edit_block([63, 500 * 32 + 4, 4], brick);
        assert_eq!(outcome.modified_voxels, 1);
        assert!(
            !outcome.updated_meshes.iter().any(|(c, _)| *c == target_lod),
            "贴共享面采样带首砖不得抢先交付，必须保守等待原子换挡"
        );
        assert!(
            streamer.stale_delivered.contains(&anc) && streamer.is_delivered(anc),
            "共享面权威非无表面时，空祖先 anc 严禁提前退场"
        );
        assert!(
            streamer.needs_delivered_spec_update(nb_face),
            "共享面存在权威表面时，nb_face 不得误晋升 spec"
        );
        assert!(streamer.staged_meshes.contains_key(&target_lod));

        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(
            ev.iter().any(|e| match e {
                WorldEvent::MeshSwap(b) => {
                    b.unload.contains(&anc)
                        && b.install.iter().any(|(c, _)| *c == target_lod)
                        && b.install.iter().any(|(c, _)| *c == nb_face)
                }
                _ => false,
            }),
            "保守等待收敛时必须经同一原子 MeshSwap 同步卸载 anc、安装 target_lod 并更新 nb_face"
        );
        assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
    }

    // 子场景 B：仅共享棱角（neighbor_faces 变化）的非空接缝，空祖先禁止退场并保守走原子换挡。
    {
        let mut streamer = WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
        let view = LodViewParams {
            camera_pos: [-16.0, 8_008.0, 32.0],
            camera_forward: [1.0, 0.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 180.0,
            max_lod: 1,
            quality: LodQuality::Medium,
            root_radius: 4,
        };
        streamer.update_view(view);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        // 预裂 L1(0, 250, 1)（在远离棱角的 (8, y, 120) 放砖，避免提前沾染 anc）使 nb_diag = L1(1, 250, 1) 激活 NegX 面。
        let anc = LodCoord::new(1, ChunkCoord::new(0, 250, 0));
        let nb_x = LodCoord::new(1, ChunkCoord::new(1, 250, 0));
        let nb_diag = LodCoord::new(1, ChunkCoord::new(1, 250, 1));
        let _ = streamer.edit_block([8, 500 * 32 + 4, 120], brick);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.is_desired(anc) && streamer.is_delivered(anc));
        assert!(!streamer.delivered_non_empty_lod.contains(&anc));
        assert!(streamer.is_desired(nb_x) && streamer.is_delivered(nb_x));
        assert!(streamer.is_desired(nb_diag) && streamer.is_delivered(nb_diag));
        let diag_spec_before = streamer.delivered_lod_specs[&nb_diag];
        assert_ne!(diag_spec_before.faces & TransitionFace::NegX.bit(), 0);
        assert_eq!(
            diag_spec_before.neighbor_faces[TransitionFace::NegZ.index()],
            0
        );

        // 即使 nb_diag 当前在屏网格为空，在 anc 紧贴 (PosX, PosZ) 共享棱角 (63, y, 63) 放砖，
        // 触发 anc 裂开 -> nb_x 激活 NegX -> nb_diag.neighbor_faces[NegZ] 激活 NegX，棱角采样带命中权威砖块。
        let target_c0 = ChunkCoord::new(1, 500, 1);
        let target_lod = LodCoord::l0(target_c0);
        let outcome = streamer.edit_block([63, 500 * 32 + 4, 63], brick);
        assert_eq!(outcome.modified_voxels, 1);
        assert!(
            !streamer.is_delivered_spec_update_boundary_free(nb_diag),
            "共享棱角存在权威砖块时，nb_diag 的 neighbor_faces 变化绝不可免锁"
        );
        assert!(
            !outcome.updated_meshes.iter().any(|(c, _)| *c == target_lod),
            "棱角非空接缝依赖下，首砖不得抢先交付"
        );
        assert!(
            streamer.stale_delivered.contains(&anc) && streamer.is_delivered(anc),
            "棱角接缝非无表面时，空祖先 anc 禁止退场"
        );
        assert!(streamer.staged_meshes.contains_key(&target_lod));

        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert_ne!(
            streamer.delivered_lod_specs[&nb_diag].neighbor_faces[TransitionFace::NegZ.index()]
                & TransitionFace::NegX.bit(),
            0,
            "原子换挡收敛后 nb_diag 必须更新共享棱角 neighbor_faces"
        );
        assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
    }

    // 子场景 C：旧非空粗祖先内直接编辑，严禁提前退场，保守走异步原子换挡等待。
    {
        let mut streamer = WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
        let far_view = LodViewParams {
            camera_pos: [-16.0, 8_008.0, 8.0],
            camera_forward: [1.0, 0.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 180.0,
            max_lod: 1,
            quality: LodQuality::Medium,
            root_radius: 4,
        };
        streamer.update_view(far_view);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        // 先在远距 L1(1, 250, 0) 内写入一簇砖使其成为在屏非空粗祖先。
        let anc = LodCoord::new(1, ChunkCoord::new(1, 250, 0));
        for dz in 4..8_i64 {
            for dy in 4..8_i64 {
                for dx in 4..8_i64 {
                    let _ = streamer.edit_block([64 + dx, 500 * 32 + dy, dz], brick);
                }
            }
        }
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(
            streamer.delivered_non_empty_lod.contains(&anc),
            "前置条件：anc 必须是在屏非空粗祖先"
        );

        // 移近使 anc 进入 L0 细化区（暂停派发后台任务以确定性观察编辑当帧状态），在 anc 内直接编辑。
        streamer.set_in_flight_limits(1, 1);
        let near_view = LodViewParams {
            camera_pos: [40.0, 8_008.0, 8.0],
            ..far_view
        };
        streamer.reconcile_view_inner(near_view, true, false);
        assert!(streamer.stale_delivered.contains(&anc) && streamer.is_delivered(anc));

        let target_c0 = ChunkCoord::new(2, 500, 0);
        let target_lod = LodCoord::l0(target_c0);
        let outcome = streamer.edit_block([64 + 12, 500 * 32 + 12, 12], brick);
        assert_eq!(outcome.modified_voxels, 1);
        assert!(
            !outcome.updated_meshes.iter().any(|(c, _)| *c == target_lod),
            "旧非空粗祖先内直接编辑不得抢先单块交付，避免父子重叠"
        );
        assert!(
            streamer.is_delivered(anc) && streamer.stale_delivered.contains(&anc),
            "旧非空粗祖先绝不可提前退场造成画面空洞"
        );
        assert!(streamer.staged_meshes.contains_key(&target_lod));

        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.is_delivered(target_lod) && !streamer.is_delivered(anc));
        assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
    }
}

#[test]
fn back_to_back_edits_preserve_coarse_refresh_across_spec_promotion() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig {
        base_height: -64,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let cfg = StreamerConfig {
        max_in_flight_gen: 8,
        max_in_flight_mesh: 8,
        unload_hysteresis: 0,
        max_lod: 1,
    };
    let mut streamer = WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
    let view = LodViewParams {
        camera_pos: [-16.0, 8_008.0, 8.0],
        camera_forward: [1.0, 0.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 180.0,
        max_lod: 1,
        quality: LodQuality::Medium,
        root_radius: 4,
    };
    streamer.update_view(view);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);

    let anc_a = LodCoord::new(1, ChunkCoord::new(0, 250, 0));
    let nb_b = LodCoord::new(1, ChunkCoord::new(1, 250, 0));
    assert!(streamer.is_desired(anc_a) && streamer.is_delivered(anc_a));
    assert!(streamer.is_desired(nb_b) && streamer.is_delivered(nb_b));
    assert!(!streamer.delivered_non_empty_lod.contains(&anc_a));
    assert!(!streamer.delivered_non_empty_lod.contains(&nb_b));

    // 第一笔编辑落入粗节点 B 内部且远离 NegX 边界，触发 B 派发刷新任务（暂不 poll）。
    let outcome1 = streamer.edit_block([100, 16_016, 16], brick);
    assert_eq!(outcome1.modified_voxels, 1);
    assert!(
        streamer.in_flight_lod.contains_key(&nb_b),
        "前置条件：第一笔编辑后 B 必须已派发进入 in_flight_lod"
    );
    assert!(
        streamer.lod_overlay.has_refresh(nb_b),
        "派发后台刷新任务后，未交付前不得提前消费粗节点 B 的内容刷新义务"
    );

    // 不调用 poll，连续在左邻空祖先 A 内远离共享面处放首砖：
    // A 裂开并应 1 帧交付首砖，同时 B 的 NegX 边界虽全空，但因 B 尚有未交付内容刷新义务，
    // 严禁零拷贝晋升 B 并删除其刷新任务。
    let target_a_lod = LodCoord::l0(ChunkCoord::new(0, 500, 0));
    let outcome2 = streamer.edit_block([12, 16_016, 16], brick);
    assert_eq!(outcome2.modified_voxels, 1);
    assert!(
        outcome2
            .updated_meshes
            .iter()
            .any(|(c, g)| *c == target_a_lod && !g.is_empty()),
        "A 的空域首砖仍应 1 帧原子上屏"
    );
    assert!(!streamer.is_delivered(anc_a));
    assert!(
        streamer.lod_overlay.has_refresh(nb_b),
        "第二笔编辑触发 spec 变化后，B 的第一笔内容刷新义务仍必须保留"
    );
    assert!(
        streamer.needs_delivered_spec_update(nb_b),
        "含未交付内容刷新义务的 B 严禁被零拷贝晋升抹除 spec 更新"
    );

    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(!streamer.lod_overlay.has_refresh(nb_b));
    assert_ne!(
        streamer.delivered_lod_specs[&nb_b].faces & TransitionFace::NegX.bit(),
        0,
        "收敛后 B 必须完成 NegX 过渡面更新"
    );
    assert!(
        streamer.delivered_non_empty_lod.contains(&nb_b),
        "收敛后 B 必须交付包含第一笔编辑的非空网格，严禁丢刷新变空"
    );
    let mut last_b_non_empty = false;
    for e in &ev {
        match e {
            WorldEvent::MeshReady { coord, geometry } if *coord == nb_b => {
                last_b_non_empty = !geometry.is_empty();
            }
            WorldEvent::MeshSwap(batch) => {
                for (coord, geometry) in &batch.install {
                    if *coord == nb_b {
                        last_b_non_empty = !geometry.is_empty();
                    }
                }
            }
            _ => {}
        }
    }
    assert!(
        last_b_non_empty,
        "流式事件流中 B 最终交付给渲染层的网格必须非空"
    );
    assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
}

#[test]
fn clearing_non_empty_cross_boundary_seam_under_single_slot_swaps_atomically() {
    let generator = TerrainGenerator::new(TerrainConfig {
        base_height: -64,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let cfg = StreamerConfig {
        max_in_flight_gen: 8,
        max_in_flight_mesh: 8,
        unload_hysteresis: 0,
        max_lod: 1,
    };
    let mut streamer = WorldStreamer::new(generator, cfg);
    let view = LodViewParams {
        camera_pos: [-16.0, 8_008.0, 8.0],
        camera_forward: [1.0, 0.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 180.0,
        max_lod: 1,
        quality: LodQuality::Medium,
        root_radius: 4,
    };
    streamer.update_view(view);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);

    let anc_a = LodCoord::new(1, ChunkCoord::new(0, 250, 0));
    let nb_b = LodCoord::new(1, ChunkCoord::new(1, 250, 0));
    let seam_l0 = LodCoord::l0(ChunkCoord::new(1, 500, 0));

    // 在 B 紧贴共享面 x=64..68 批量填实自然体并等稳：A 裂开（seam_l0 绘出左半边曲面），B 激活 NegX 且非空。
    let natural_solid = VoxelSample {
        natural: NaturalSample::saturated(NaturalId(1)),
        ..VoxelSample::AIR
    };
    let mut fill_edits = Vec::new();
    for z in 16..24_i64 {
        for y in 16_016..16_024_i64 {
            for x in 64..68_i64 {
                fill_edits.push((WorldVoxel::new(x, y, z), natural_solid));
            }
        }
    }
    let (_out, undo) = streamer.commit_vdb_edits(&fill_edits).unwrap();
    ev.clear();
    streamer.wait_until_idle(&mut ev);

    assert!(streamer.is_desired(seam_l0) && streamer.is_delivered(seam_l0));
    assert!(!streamer.is_delivered(anc_a));
    assert!(streamer.is_desired(nb_b) && streamer.is_delivered(nb_b));
    assert!(
        streamer.delivered_non_empty_lod.contains(&nb_b),
        "前置条件：B 必须在屏非空"
    );
    assert_ne!(
        streamer.delivered_lod_specs[&nb_b].faces & TransitionFace::NegX.bit(),
        0,
        "前置条件：B 必须已激活 NegX 过渡面"
    );

    // 切到单构网槽，整批撤销清空该自然体接缝：
    // B 严禁按编辑后全空抢先零拷贝晋升，必须与 A 的粗化换挡在同一原子 MeshSwap 中同步退场。
    streamer.set_in_flight_limits(1, 1);
    let undo_out = streamer.apply_vdb_undo(undo).unwrap();
    assert_eq!(undo_out.modified_voxels, fill_edits.len());
    assert!(
        streamer.lod_overlay.has_refresh(nb_b),
        "撤销清空旧非空接缝后，B 必须保留未交付刷新义务"
    );
    assert!(
        streamer.needs_delivered_spec_update(nb_b),
        "B 在旧非空过渡网格仍停在屏上时严禁原地改标 spec，避免将 A 粗化与 B 清空拆批"
    );

    ev.clear();
    streamer.wait_until_idle(&mut ev);

    let mut saw_atomic_joint_swap = false;
    let mut saw_split_a_or_b = false;
    for e in &ev {
        match e {
            WorldEvent::MeshSwap(batch) => {
                let unloads_seam_l0 = batch.unload.contains(&seam_l0);
                let installs_a = batch.install.iter().any(|(c, _)| *c == anc_a);
                let installs_b_empty = batch
                    .install
                    .iter()
                    .any(|(c, g)| *c == nb_b && g.is_empty());
                if unloads_seam_l0 || installs_a || installs_b_empty {
                    if unloads_seam_l0 && installs_a && installs_b_empty {
                        saw_atomic_joint_swap = true;
                    } else {
                        saw_split_a_or_b = true;
                    }
                }
            }
            WorldEvent::MeshReady { coord, .. } if *coord == anc_a || *coord == nb_b => {
                saw_split_a_or_b = true;
            }
            WorldEvent::MeshUnloaded(coord) if *coord == seam_l0 => {
                saw_split_a_or_b = true;
            }
            _ => {}
        }
    }
    assert!(
        saw_atomic_joint_swap,
        "A 粗化卸载旧 L0 残面与 B 刷新清空旧过渡面必须落在同一个原子 MeshSwap 批次"
    );
    assert!(
        !saw_split_a_or_b,
        "单构网槽下清空旧非空接缝严禁把 A 粗化与 B 刷新拆成两批产生半边残面"
    );
    assert!(streamer.is_delivered(anc_a) && !streamer.delivered_non_empty_lod.contains(&anc_a));
    assert!(streamer.is_delivered(nb_b) && !streamer.delivered_non_empty_lod.contains(&nb_b));
    assert_eq!(streamer.delivered_lod_specs[&nb_b], TransitionSpec::NONE);
    assert!(!streamer.lod_overlay.has_refresh(nb_b));
    assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
}

#[test]
fn diagonal_neighbor_unrelated_face_spec_update_does_not_block_empty_ancestor_first_brick() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig {
        base_height: -64,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let cfg = StreamerConfig {
        max_in_flight_gen: 8,
        max_in_flight_mesh: 8,
        unload_hysteresis: 0,
        max_lod: 1,
    };
    let mut streamer = WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
    let initial_view = LodViewParams {
        camera_pos: [-48.0, 8_008.0, 8.0],
        camera_forward: [1.0, 0.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 180.0,
        max_lod: 1,
        quality: LodQuality::Medium,
        root_radius: 4,
    };
    streamer.update_view(initial_view);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);

    let anc_a = LodCoord::new(1, ChunkCoord::new(0, 250, 0));
    let far_front = LodCoord::new(1, ChunkCoord::new(0, 250, 1));
    let nb_diag = LodCoord::new(1, ChunkCoord::new(1, 250, 1));

    // 远端 (63, 16016, 120) 位于 L1(0, 250, 1) 内，贴近 nb_diag 的 NegX 面远端（远离共享棱 z=64）。
    let _ = streamer.edit_block([63, 16_016, 120], brick);
    ev.clear();
    streamer.wait_until_idle(&mut ev);

    assert!(streamer.is_desired(anc_a) && streamer.is_delivered(anc_a));
    assert!(!streamer.delivered_non_empty_lod.contains(&anc_a));
    assert!(streamer.is_desired(far_front) && streamer.is_delivered(far_front));
    assert!(streamer.is_desired(nb_diag) && streamer.is_delivered(nb_diag));
    assert_eq!(streamer.delivered_lod_specs[&nb_diag], TransitionSpec::NONE);

    // 暂停视觉异步派发，把相机移至 (-1, 8008, 8)：far_front 裂开使 nb_diag 的无关 NegX 面进入待更新 spec 状态，
    // 而 A 与 nb_diag 仅共 (NegX, NegZ) 棱且该棱带完全为空。
    streamer.set_in_flight_limits(0, 0);
    let moved_view = LodViewParams {
        camera_pos: [-1.0, 8_008.0, 8.0],
        ..initial_view
    };
    streamer.update_view(moved_view);

    assert!(streamer.is_desired(anc_a) && streamer.is_delivered(anc_a));
    assert!(!streamer.is_desired(far_front));
    assert!(streamer.needs_delivered_spec_update(nb_diag));
    assert!(
        !streamer.is_delivered_spec_update_boundary_free(nb_diag),
        "前置条件：nb_diag 的 NegX 远端面因 (63,16016,120) 砖块整体非无表面"
    );

    // 在 A 内远离任何共享面与棱角的 (12, 16016, 16) 放首砖：
    // A 与 nb_diag 的共享棱带全空，A 必须顺利退场且首砖当帧同步交付，不得被 nb_diag 无关 NegX 面误拦。
    let target_lod = LodCoord::l0(ChunkCoord::new(0, 500, 0));
    let outcome = streamer.edit_block([12, 16_016, 16], brick);
    assert_eq!(outcome.modified_voxels, 1);
    assert!(
        outcome
            .updated_meshes
            .iter()
            .any(|(c, g)| *c == target_lod && !g.is_empty()),
        "对角邻居无关面的待更新 spec 不得误拦全空共棱的空祖先首砖 1 帧上屏"
    );
    assert!(streamer.is_delivered(target_lod));
    assert!(!streamer.staged_meshes.contains_key(&target_lod));
    assert!(!streamer.is_delivered(anc_a));

    // 恢复派发并等待其余远端更新收敛，验证最终零滞留且 nb_diag 完整更新 NegX 面与共享棱位。
    streamer.set_in_flight_limits(8, 8);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    let final_diag_spec = streamer.delivered_lod_specs[&nb_diag];
    assert_ne!(final_diag_spec.faces & TransitionFace::NegX.bit(), 0);
    assert_ne!(
        final_diag_spec.neighbor_faces[TransitionFace::NegZ.index()] & TransitionFace::NegX.bit(),
        0
    );
    assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
}

#[test]
fn non_seam_whole_node_refresh_does_not_block_first_brick_delivery() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig {
        base_height: -64,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let cfg = StreamerConfig {
        max_in_flight_gen: 8,
        max_in_flight_mesh: 8,
        unload_hysteresis: 0,
        max_lod: 1,
    };
    let view = LodViewParams {
        camera_pos: [24.0, 8_008.0, 8.0],
        camera_forward: [1.0, 0.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 45.0,
        max_lod: 1,
        quality: LodQuality::Low,
        root_radius: 4,
    };
    let anc_a = LodCoord::new(1, ChunkCoord::new(0, 250, 0));
    let nb_b = LodCoord::new(1, ChunkCoord::new(1, 250, 0));
    let target_lod = LodCoord::l0(ChunkCoord::new(1, 500, 0));

    // 子场景 A：稳态下 B 远端 (100,16016,16) 非空，直接于距相机 2m 的 (44,16016,16) 放首砖，
    // 虽与 B 块级邻接但旧新 B.NegX 带 x=[59,72) 全空，A 必须退场且首砖当帧同步交付。
    {
        let mut streamer = WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
        streamer.update_view(view);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        let _ = streamer.edit_block([100, 16_016, 16], brick);
        ev.clear();
        streamer.wait_until_idle(&mut ev);

        assert!(streamer.is_desired(anc_a) && streamer.is_delivered(anc_a));
        assert!(!streamer.delivered_non_empty_lod.contains(&anc_a));
        assert!(streamer.is_desired(nb_b) && streamer.is_delivered(nb_b));
        assert!(streamer.delivered_non_empty_lod.contains(&nb_b));

        let outcome = streamer.edit_block([44, 16_016, 16], brick);
        assert_eq!(outcome.modified_voxels, 1);
        assert!(
            outcome
                .updated_meshes
                .iter()
                .any(|(c, g)| *c == target_lod && !g.is_empty()),
            "旧新 B.NegX 采样带全空时，与 B 无关的首砖 (44,16016,16) 必须当帧同步交付，不得被块级粗刷误拦"
        );
        assert!(streamer.is_delivered(target_lod));
        assert!(!streamer.staged_meshes.contains_key(&target_lod));
        assert!(!streamer.is_delivered(anc_a));

        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
    }

    // 子场景 B：即便非空 B 自身确有未交付的远端内部刷新义务 (108,16016,16)，只要该刷新未触及 B.NegX，
    // 在 (44,16016,16) 放首砖仍应 1 帧上屏，且 B 自身仍保留内部刷新义务直至收敛交付第二块砖。
    {
        let mut streamer = WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
        streamer.update_view(view);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        let _ = streamer.edit_block([100, 16_016, 16], brick);
        ev.clear();
        streamer.wait_until_idle(&mut ev);

        streamer.set_in_flight_limits(1, 0);
        let _ = streamer.edit_block([108, 16_016, 16], brick);
        assert!(
            streamer.lod_overlay.has_refresh(nb_b),
            "前置条件：B 远端内部编辑必须建立内容刷新义务"
        );
        assert!(
            !streamer
                .lod_overlay
                .has_refresh_on_face(nb_b, TransitionFace::NegX.bit()),
            "远端内部编辑 (108,16016,16) 不得污染 B.NegX 接缝脏掩码"
        );

        let outcome = streamer.edit_block([44, 16_016, 16], brick);
        assert_eq!(outcome.modified_voxels, 1);
        assert!(
            outcome
                .updated_meshes
                .iter()
                .any(|(c, g)| *c == target_lod && !g.is_empty()),
            "B 仅存在未触及共享面的内部刷新义务时，首砖 (44,16016,16) 仍必须 1 帧上屏"
        );
        assert!(!streamer.is_delivered(anc_a));
        assert!(
            streamer.lod_overlay.has_refresh(nb_b),
            "首砖上屏不得误消 B 自身的内部内容刷新义务"
        );

        streamer.set_in_flight_limits(8, 8);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(!streamer.lod_overlay.has_refresh(nb_b));
        assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
    }
}

#[test]
fn stale_delivered_coarse_node_returning_to_desired_preserves_refresh_with_second_brick() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig {
        base_height: -64,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let cfg = StreamerConfig {
        max_in_flight_gen: 8,
        max_in_flight_mesh: 8,
        unload_hysteresis: 0,
        max_lod: 1,
    };
    let mut streamer = WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
    let base_view = LodViewParams {
        camera_pos: [24.0, 8_008.0, 8.0],
        camera_forward: [1.0, 0.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 45.0,
        max_lod: 1,
        quality: LodQuality::Low,
        root_radius: 4,
    };
    streamer.update_view(base_view);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);

    let anc_a = LodCoord::new(1, ChunkCoord::new(0, 250, 0));
    let nb_b = LodCoord::new(1, ChunkCoord::new(1, 250, 0));

    // 1. 稳态：仅放第一块砖 (100,16016,16)，记录单砖时 B 在屏几何基线。
    let _ = streamer.edit_block([100, 16_016, 16], brick);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.is_desired(anc_a) && streamer.is_delivered(anc_a));
    assert!(!streamer.delivered_non_empty_lod.contains(&anc_a));
    assert!(streamer.is_desired(nb_b) && streamer.is_delivered(nb_b));
    assert!(streamer.delivered_non_empty_lod.contains(&nb_b));

    let mut single_brick_geom: Option<Arc<SurfaceGeometry>> = None;
    for e in &ev {
        match e {
            WorldEvent::MeshReady { coord, geometry } if *coord == nb_b => {
                single_brick_geom = Some(Arc::clone(geometry));
            }
            WorldEvent::MeshSwap(batch) => {
                for (coord, geometry) in &batch.install {
                    if *coord == nb_b {
                        single_brick_geom = Some(Arc::clone(geometry));
                    }
                }
            }
            _ => {}
        }
    }
    let single_brick_geom = single_brick_geom.expect("第一块砖稳态必须交付 B 网格");
    let single_max_x = single_brick_geom
        .vertices
        .iter()
        .map(|v| v.position[0])
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(
        single_max_x < 20.0,
        "单砖基线 (100,16016,16) 在 B 局部粗坐标 X 应位于 [18,19]，实测 max_x={single_max_x}"
    );

    // 2. 暂停视觉派发，在 (108,16016,16) 加第二块砖，再移相机 x=32 使 B 裂分离开 desired 但仍在屏。
    streamer.set_in_flight_limits(1, 0);
    let outcome_second = streamer.edit_block([108, 16_016, 16], brick);
    assert_eq!(outcome_second.modified_voxels, 1);
    assert!(streamer.lod_overlay.has_refresh(nb_b));

    let split_b_view = LodViewParams {
        camera_pos: [32.0, 8_008.0, 8.0],
        ..base_view
    };
    streamer.update_view(split_b_view);
    assert!(!streamer.is_desired(nb_b));
    assert!(
        streamer.is_delivered(nb_b) && streamer.stale_delivered.contains(&nb_b),
        "前置条件：派发暂停时 B 离开 desired 但仍停留在屏上"
    );
    assert!(
        streamer.lod_overlay.has_refresh(nb_b),
        "仍在屏（stale_delivered）的旧 B 严禁因离开 desired 而丢失未交付内容刷新义务"
    );

    // 3. 未 poll 在 (12,16016,16) 编辑使 A 裂开并安全退场，再折回 x=24 让 B 重回 desired（新增 NegX 面）。
    let target_a_lod = LodCoord::l0(ChunkCoord::new(0, 500, 0));
    let outcome_a = streamer.edit_block([12, 16_016, 16], brick);
    assert_eq!(outcome_a.modified_voxels, 1);
    assert!(
        outcome_a
            .updated_meshes
            .iter()
            .any(|(c, g)| *c == target_a_lod && !g.is_empty()),
        "A 应裂开并当帧交付首砖"
    );
    assert!(!streamer.is_delivered(anc_a));
    assert!(streamer.lod_overlay.has_refresh(nb_b));

    streamer.update_view(base_view);
    assert!(streamer.is_desired(nb_b) && streamer.is_delivered(nb_b));
    assert!(
        streamer.lod_overlay.has_refresh(nb_b),
        "B 折返重入 desired 后必须完整保留第二块砖的未交付刷新义务"
    );
    assert!(
        streamer.needs_delivered_spec_update(nb_b),
        "含未交付内容刷新义务的 B 折返后严禁被空带零拷贝晋升撤销补算"
    );

    // 4. 恢复派发并收敛：严格核实最终交付的 B 几何包含第二块砖 (108,16016,16) 且与权威参考构网一致。
    streamer.set_in_flight_limits(8, 8);
    ev.clear();
    streamer.wait_until_idle(&mut ev);

    let final_b_spec = streamer.delivered_lod_specs[&nb_b];
    assert_ne!(final_b_spec.faces & TransitionFace::NegX.bit(), 0);
    assert!(!streamer.lod_overlay.has_refresh(nb_b));

    let mut final_b_geom: Option<Arc<SurfaceGeometry>> = None;
    for e in &ev {
        match e {
            WorldEvent::MeshReady { coord, geometry } if *coord == nb_b => {
                final_b_geom = Some(Arc::clone(geometry));
            }
            WorldEvent::MeshSwap(batch) => {
                for (coord, geometry) in &batch.install {
                    if *coord == nb_b {
                        final_b_geom = Some(Arc::clone(geometry));
                    }
                }
            }
            _ => {}
        }
    }
    let final_b_geom = final_b_geom.expect("收敛阶段必须实际交付刷新后的 B 网格");

    // 核对最终 B 网格严格匹配权威数据现算参考网格，且实际包含第二块砖 (108,16016,16) 的局部粗坐标 X∈[22,23]。
    let ref_job = streamer
        .lod_overlay
        .prepare_lod_job(nb_b, streamer.storage.as_ref());
    let mut expected_b_geom = SurfaceGeometry::default();
    let mut gs = WorldgenScratch::default();
    let mut ms = SurfaceScratch::default();
    let faulted = LodOverlayJob::run_or_procedural(
        ref_job,
        &streamer.generator,
        nb_b,
        &mut gs,
        &mut ms,
        final_b_spec,
        &mut expected_b_geom,
    );
    assert!(faulted.is_empty());
    assert_eq!(
        final_b_geom.vertices.len(),
        expected_b_geom.vertices.len(),
        "最终交付 B 的顶点数必须与包含两块砖的权威参考网格一致"
    );
    assert_eq!(
        final_b_geom.indices, expected_b_geom.indices,
        "最终交付 B 的索引必须与包含两块砖的权威参考网格一致"
    );
    assert!(
        final_b_geom.vertices.len() > single_brick_geom.vertices.len(),
        "最终交付 B 必须包含第二块砖，顶点数应显著大于单砖基线 ({} vs {})",
        final_b_geom.vertices.len(),
        single_brick_geom.vertices.len()
    );
    let final_max_x = final_b_geom
        .vertices
        .iter()
        .map(|v| v.position[0])
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(
        final_max_x >= 22.0,
        "最终交付 B 几何必须实际包含第二块砖 (108,16016,16)（局部粗坐标 X>=22），实测 max_x={final_max_x}"
    );
    assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
}

#[test]
fn downscaled_max_lod_preserves_refresh_for_still_delivered_coarse_node() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig {
        base_height: -64,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let cfg = StreamerConfig {
        max_in_flight_gen: 8,
        max_in_flight_mesh: 8,
        unload_hysteresis: 0,
        max_lod: 1,
    };
    let mut streamer = WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
    let view = LodViewParams {
        camera_pos: [24.0, 8_008.0, 8.0],
        camera_forward: [1.0, 0.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 45.0,
        max_lod: 1,
        quality: LodQuality::Low,
        root_radius: 4,
    };
    streamer.update_view(view);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);

    let anc_a = LodCoord::new(1, ChunkCoord::new(0, 250, 0));
    let nb_b = LodCoord::new(1, ChunkCoord::new(1, 250, 0));

    // 1. 单砖稳态：B 在 (100,16016,16) 非空交付，A 为空。
    let _ = streamer.edit_block([100, 16_016, 16], brick);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.is_desired(anc_a) && streamer.is_delivered(anc_a));
    assert!(!streamer.delivered_non_empty_lod.contains(&anc_a));
    assert!(streamer.is_desired(nb_b) && streamer.is_delivered(nb_b));
    assert!(streamer.delivered_non_empty_lod.contains(&nb_b));

    // 2. 暂停视觉派发并临时降档 set_max_lod(0)，使旧非空 B 离开 desired 但仍停留在屏上。
    streamer.set_in_flight_limits(1, 0);
    streamer.set_max_lod(0);
    assert!(!streamer.is_desired(nb_b));
    assert!(
        streamer.is_delivered(nb_b) && streamer.stale_delivered.contains(&nb_b),
        "前置条件：临时降档且暂停派发时旧非空 B 必须仍停留在屏上"
    );

    // 3. 在降档期间先给 B 加第二块砖 (108,16016,16)，再在 A 的 (44,16016,16) 放砖。
    let out_b2 = streamer.edit_block([108, 16_016, 16], brick);
    assert_eq!(out_b2.modified_voxels, 1);
    assert!(
        streamer.lod_overlay.has_refresh(nb_b),
        "临时降档 set_max_lod(0) 期间编辑，仍在屏的高层已交付粗块 B 必须正确登记刷新义务"
    );
    let out_a = streamer.edit_block([44, 16_016, 16], brick);
    assert_eq!(out_a.modified_voxels, 1);
    assert!(streamer.lod_overlay.has_refresh(nb_b));

    // 4. 不 poll 就升回 set_max_lod(1) 并恢复派发：B 重入 desired（新增 NegX 面）不得被空带零拷贝晋升撤销补算。
    streamer.set_max_lod(1);
    assert!(streamer.is_desired(nb_b) && streamer.is_delivered(nb_b));
    assert!(
        streamer.lod_overlay.has_refresh(nb_b),
        "切回 max_lod=1 后 B 必须继续保有第二块砖的未交付刷新义务"
    );
    assert!(
        streamer.needs_delivered_spec_update(nb_b),
        "切回 max_lod=1 后含未交付内容刷新义务的 B 严禁被空带零拷贝晋升"
    );

    streamer.set_in_flight_limits(8, 8);
    ev.clear();
    streamer.wait_until_idle(&mut ev);

    let final_b_spec = streamer.delivered_lod_specs[&nb_b];
    assert_ne!(final_b_spec.faces & TransitionFace::NegX.bit(), 0);
    assert!(!streamer.lod_overlay.has_refresh(nb_b));

    let mut final_b_geom: Option<Arc<SurfaceGeometry>> = None;
    for e in &ev {
        match e {
            WorldEvent::MeshReady { coord, geometry } if *coord == nb_b => {
                final_b_geom = Some(Arc::clone(geometry));
            }
            WorldEvent::MeshSwap(batch) => {
                for (coord, geometry) in &batch.install {
                    if *coord == nb_b {
                        final_b_geom = Some(Arc::clone(geometry));
                    }
                }
            }
            _ => {}
        }
    }
    let final_b_geom = final_b_geom.expect("恢复派发收敛阶段必须交付刷新后的 B 网格");

    let ref_job = streamer
        .lod_overlay
        .prepare_lod_job(nb_b, streamer.storage.as_ref());
    let mut expected_b_geom = SurfaceGeometry::default();
    let mut gs = WorldgenScratch::default();
    let mut ms = SurfaceScratch::default();
    let faulted = LodOverlayJob::run_or_procedural(
        ref_job,
        &streamer.generator,
        nb_b,
        &mut gs,
        &mut ms,
        final_b_spec,
        &mut expected_b_geom,
    );
    assert!(faulted.is_empty());
    assert_eq!(final_b_geom.vertices.len(), expected_b_geom.vertices.len());
    assert_eq!(final_b_geom.indices, expected_b_geom.indices);
    let final_max_x = final_b_geom
        .vertices
        .iter()
        .map(|v| v.position[0])
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(
        final_max_x >= 22.0,
        "最终交付 B 必须实际包含降档期间写入的第二块砖 (108,16016,16)（X>=22），实测 max_x={final_max_x}"
    );
    assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
}

#[test]
fn batch_size_invariant_edge_impact_does_not_block_first_brick_delivery() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };
    let generator = TerrainGenerator::new(TerrainConfig {
        base_height: -64,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let cfg = StreamerConfig {
        max_in_flight_gen: 8,
        max_in_flight_mesh: 8,
        unload_hysteresis: 0,
        max_lod: 1,
    };
    let view = LodViewParams {
        camera_pos: [-1.0, 8_008.0, 8.0],
        camera_forward: [1.0, 0.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 180.0,
        max_lod: 1,
        quality: LodQuality::Medium,
        root_radius: 4,
    };
    let anc_a = LodCoord::new(1, ChunkCoord::new(0, 250, 0));
    let nb_diag = LodCoord::new(1, ChunkCoord::new(1, 250, 1));
    let target_a_lod = LodCoord::l0(ChunkCoord::new(0, 500, 0));
    let shared_edge_bit = transition_edge_bit(TransitionFace::NegX, TransitionFace::NegZ);

    // 两列共 34 格位于同一 L0 块，分别落入 B.NegX (x=68,z=88) 与 B.NegZ (x=88,z=68)，
    // 均不触及共享棱 (NegX,NegZ) 盒 x∈[59,72) ∧ z∈[59,72)。
    let col1: Vec<(WorldVoxel, VoxelSample)> = (16_010..=16_026_i64)
        .map(|y| (WorldVoxel::new(68, y, 88), brick_sample))
        .collect();
    let col2: Vec<(WorldVoxel, VoxelSample)> = (16_010..=16_026_i64)
        .map(|y| (WorldVoxel::new(88, y, 68), brick_sample))
        .collect();
    assert_eq!(col1.len(), 17);
    assert_eq!(col2.len(), 17);

    let run_case = |split_batches: bool| -> (u8, u16) {
        let mut streamer = WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
        streamer.update_view(view);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        // 预置对角块 B 远端非空并等稳。
        let _ = streamer.edit_block([100, 16_016, 100], brick);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.is_desired(anc_a) && streamer.is_delivered(anc_a));
        assert!(!streamer.delivered_non_empty_lod.contains(&anc_a));
        assert!(streamer.is_desired(nb_diag) && streamer.is_delivered(nb_diag));
        assert!(streamer.delivered_non_empty_lod.contains(&nb_diag));

        // 暂停视觉派发，以单批 34 格或分批 17+17 格提交完全相同的体素集合。
        streamer.set_in_flight_limits(1, 0);
        if split_batches {
            let (o1, _) = streamer.commit_vdb_edits(&col1).unwrap();
            let (o2, _) = streamer.commit_vdb_edits(&col2).unwrap();
            assert_eq!(o1.modified_voxels + o2.modified_voxels, 34);
        } else {
            let mut combined = Vec::with_capacity(34);
            combined.extend_from_slice(&col1);
            combined.extend_from_slice(&col2);
            let (o, _) = streamer.commit_vdb_edits(&combined).unwrap();
            assert_eq!(o.modified_voxels, 34);
        }

        let state = streamer
            .lod_overlay
            .refresh_state(nb_diag)
            .expect("B 必须登记未交付内容刷新义务");
        assert_eq!(
            state.dirty_edge_mask & shared_edge_bit,
            0,
            "34 格编辑均未触及 (NegX,NegZ) 共棱，严禁捏造共棱脏位 (split={split_batches})"
        );

        // 在 A 内 (12,16016,16) 放首砖：无论单批 34 格还是分批 17+17 格，A 均必须退场且首砖当帧同步交付。
        let outcome = streamer.edit_block([12, 16_016, 16], brick);
        assert_eq!(outcome.modified_voxels, 1);
        assert!(
            outcome
                .updated_meshes
                .iter()
                .any(|(c, g)| *c == target_a_lod && !g.is_empty()),
            "单批 34 格与分批 17+17 格语义必须严格一致，首砖均须当帧同步交付 (split={split_batches})"
        );
        assert!(streamer.is_delivered(target_a_lod));
        assert!(!streamer.staged_meshes.contains_key(&target_a_lod));
        assert!(!streamer.is_delivered(anc_a));

        streamer.set_in_flight_limits(8, 8);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
        (state.dirty_face_mask, state.dirty_edge_mask)
    };

    let single_batch_masks = run_case(false);
    let split_batch_masks = run_case(true);
    assert_eq!(
        single_batch_masks, split_batch_masks,
        "一次性 34 格与分批 17+17 格产生的面/棱刷新掩码必须逐位完全一致"
    );
}
