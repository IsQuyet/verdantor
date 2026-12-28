use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
    time::Duration,
};

use storage::WorldStorage;
use voxel::{ChunkCoord, ChunkIndex, LocalPos, NaturalId};
use world::{
    BLOCK_AIR, ContentRegistry, LodCoord, LodQuality, MAX_LOD_LEVEL, StreamerConfig, TerrainConfig,
    TerrainGenerator, WorldEvent, WorldStreamer,
};

use super::fixtures::{
    TempWorldDir, brick_id, create_persisted_streamer, drive_with_timeout, m1_config, view_params,
    wait_idle, within_chebyshev_radius,
};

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
                .all(|&c| within_chebyshev_radius(last, unload_r, c))
        );
        assert!(
            streamer
                .chunks()
                .keys()
                .all(|&c| within_chebyshev_radius(last, unload_r, c))
        );
        if hysteresis == 0 {
            assert_eq!(active_meshes.len(), 27);
            assert_eq!(streamer.stats().loaded_chunks, 27);
        }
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
    let _ = wait_idle(&mut streamer);

    // 在 chunk (0, 1, 0) 靠近 +X 边界（vx=29，未触碰 +X 边界 31，仅光场跨块）放置灯笼石，
    // 应同帧产出邻块 (1, 1, 0) 的 RGB 光照切片更新，且不触发邻块几何重构网。
    let wall_pos = [32, 40, 16];
    let _ = streamer.edit_block(wall_pos, stone);
    let mut wall_ev = Vec::new();
    streamer.poll(&mut wall_ev);
    let lantern_pos = [28, 40, 16];
    let place_out = streamer.edit_block(lantern_pos, lantern);
    let neighbor = ChunkCoord::new(1, 1, 0);
    assert!(
        !place_out.dirty_chunks.contains(&neighbor),
        "纯光场跨块传播不得将未改体素邻块标记为几何脏块"
    );
    let mut place_ev = Vec::new();
    streamer.poll(&mut place_ev);

    assert!(
        !place_ev.iter().any(|ev| match ev {
            WorldEvent::MeshReady { coord, .. } => *coord == LodCoord::l0(neighbor),
            WorldEvent::MeshSwap(b) => b.install.iter().any(|(c, _)| *c == LodCoord::l0(neighbor)),
            _ => false,
        }),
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

    let break_out = streamer.edit_block(lantern_pos, world::BLOCK_AIR);
    assert_eq!(break_out.modified_voxels, 1);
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
fn open_air_above_terrain_band_is_ready_once_covering_sky_node_is_delivered() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, StreamerConfig::default());
    streamer.update_view(view_params(
        [8.0, 300.0, 8.0],
        MAX_LOD_LEVEL,
        LodQuality::Medium,
        4,
    ));
    let _ = wait_idle(&mut streamer);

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
    streamer.update_view(view_params(
        [8.0, 600.0, 8.0],
        MAX_LOD_LEVEL,
        LodQuality::Medium,
        4,
    ));
    let _ = wait_idle(&mut streamer);
    assert!(
        !streamer.is_aabb_collision_ready([7.4, 298.0, 7.4], [8.6, 301.8, 8.6]),
        "base_height=600 (300m) 实心高地处于粗节点时绝不得误判为空域放行穿地"
    );

    // 2. 移除 O1 硬编码海拔带后，相机落到 300m 高地表面时必须正常细化为 L0 并构建真实碰撞几何，
    //    而远处仍由粗节点覆盖的高地区域依旧严格返回未就绪（不误判为空域）。
    streamer.update_view(view_params(
        [8.0, 300.0, 8.0],
        MAX_LOD_LEVEL,
        LodQuality::Medium,
        4,
    ));
    let _ = wait_idle(&mut streamer);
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
fn edits_persist_across_restart_with_matching_voxels_mesh_raycast_and_collision() {
    let dir = TempWorldDir::new("restart");
    let generator = TerrainGenerator::new(TerrainConfig::default());

    let (edited_coords, snapshots, brick_voxel, carve_center, before_brick_dist, carved_dist) = {
        let (_storage, mut streamer) =
            create_persisted_streamer(dir.path(), generator, m1_config(64, 1));
        streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
        let _ = wait_idle(&mut streamer);

        let surface_hit = streamer
            .collider()
            .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
            .expect("初始地表命中");
        let brick_voxel = surface_hit.place_voxel;
        let brick_rx = brick_voxel[0] as f32 * 0.5 + 0.25;
        let brick_rz = brick_voxel[2] as f32 * 0.5 + 0.25;
        let before_brick = streamer
            .collider()
            .raycast([brick_rx, 24.0, brick_rz], [0.0, -1.0, 0.0], 32.0)
            .expect("放置前地表命中");

        let place_out = streamer.edit_block(brick_voxel, brick_id());
        assert_eq!(place_out.modified_voxels, 1);
        let mut place_ev = Vec::new();
        streamer.poll(&mut place_ev);
        assert!(place_ev.iter().any(|ev| match ev {
            WorldEvent::MeshReady { geometry, .. } => !geometry.is_empty(),
            WorldEvent::MeshSwap(b) => b.install.iter().any(|(_, g)| !g.is_empty()),
            _ => false,
        }));

        let carve_hit = streamer
            .collider()
            .raycast([11.25, 24.0, 11.25], [0.0, -1.0, 0.0], 32.0)
            .expect("挖坑位置地表命中");
        let carve_center = [
            carve_hit.point_m[0],
            carve_hit.point_m[1] - 0.5,
            carve_hit.point_m[2],
        ];
        let carve_out = streamer.edit_natural_sphere(carve_center, 1.5, 255, NaturalId(0));
        assert!(carve_out.modified_voxels > 0);
        let mut carve_ev = Vec::new();
        streamer.poll(&mut carve_ev);
        assert!(carve_ev.iter().any(|ev| match ev {
            WorldEvent::MeshReady { geometry, .. } => !geometry.is_empty(),
            WorldEvent::MeshSwap(b) => b.install.iter().any(|(_, g)| !g.is_empty()),
            _ => false,
        }));

        let carved_hit = streamer
            .collider()
            .raycast([11.25, 24.0, 11.25], [0.0, -1.0, 0.0], 32.0)
            .expect("挖坑后应命中坑底");
        assert!(carved_hit.distance > carve_hit.distance + 0.8);

        let brick_hit = streamer
            .collider()
            .raycast([brick_rx, 24.0, brick_rz], [0.0, -1.0, 0.0], 32.0)
            .expect("放置后应命中硬砖");
        assert!(brick_hit.is_block);
        assert!(brick_hit.distance < before_brick.distance);

        let mut coords = vec![ChunkCoord::from_world_voxel(
            brick_voxel[0],
            brick_voxel[1],
            brick_voxel[2],
        )];
        for c in carve_out.dirty_chunks {
            if !coords.contains(&c) {
                coords.push(c);
            }
        }
        let snaps: Vec<(ChunkCoord, Vec<_>)> = coords
            .iter()
            .filter_map(|&c| {
                streamer.chunk(c).map(|chunk| {
                    let voxels = ChunkIndex::all().map(|i| chunk.get(i)).collect();
                    (c, voxels)
                })
            })
            .collect();

        streamer.shutdown_storage().expect("优雅关闭落盘");
        assert_eq!(streamer.storage_stats().unwrap().pending_dirty, 0);
        (
            coords,
            snaps,
            brick_voxel,
            carve_center,
            brick_hit.distance,
            carved_hit.distance,
        )
    };

    let storage2 = Arc::new(WorldStorage::open_existing(dir.path()).expect("reopen storage"));
    assert!(storage2.saved_chunk_count() >= 1);
    assert_eq!(storage2.stats().pending_dirty, 0);

    let gen2 = TerrainGenerator::new(TerrainConfig {
        seed: storage2.meta().seed,
        ..TerrainConfig::default()
    });
    let mut streamer2 = WorldStreamer::with_storage(gen2, m1_config(64, 1), storage2);
    streamer2.update_focus(ChunkCoord::new(0, 0, 0), 1);
    let events2 = wait_idle(&mut streamer2);

    for (coord, expected_voxels) in &snapshots {
        let reloaded = streamer2.chunk(*coord).expect("脏块应被重新加载");
        for (idx, &expected) in ChunkIndex::all().zip(expected_voxels.iter()) {
            assert_eq!(reloaded.get(idx), expected, "voxel mismatch in {coord:?}");
        }
        assert!(
            events2.iter().any(|ev| matches!(
                ev,
                WorldEvent::MeshReady { coord: lod, geometry }
                    if lod.level == 0 && lod.coord == *coord && !geometry.is_empty()
            )),
            "重载区块 {coord:?} 应生成非空网格"
        );
    }

    let brick_rx = brick_voxel[0] as f32 * 0.5 + 0.25;
    let brick_rz = brick_voxel[2] as f32 * 0.5 + 0.25;
    let reloaded_brick = streamer2
        .collider()
        .raycast([brick_rx, 24.0, brick_rz], [0.0, -1.0, 0.0], 32.0)
        .expect("重启后应继续命中硬砖");
    assert!(reloaded_brick.is_block);
    assert_eq!(reloaded_brick.hit_voxel, brick_voxel);
    assert!((reloaded_brick.distance - before_brick_dist).abs() < 1e-4);

    let reloaded_carve = streamer2
        .collider()
        .raycast([11.25, 24.0, 11.25], [0.0, -1.0, 0.0], 32.0)
        .expect("重启后应继续命中坑底");
    assert!(!reloaded_carve.is_block);
    assert!((reloaded_carve.distance - carved_dist).abs() < 1e-4);

    let (push, capsule_hit) = streamer2.collider().resolve_capsule_overlaps(
        [brick_rx, reloaded_brick.point_m[1] + 0.15, brick_rz],
        [brick_rx, reloaded_brick.point_m[1] + 0.95, brick_rz],
        0.3,
    );
    assert!(capsule_hit.is_some());
    assert!(push[1] > 0.0);
    assert!(!edited_coords.is_empty());
    let _ = carve_center;
}

#[test]
fn edits_survive_immediate_unload_and_reload_before_and_after_flush() {
    let dir = TempWorldDir::new("unload_reload");
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let (_storage, mut streamer) =
        create_persisted_streamer(dir.path(), generator, m1_config(64, 0));

    streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
    let _ = wait_idle(&mut streamer);

    let hit = streamer
        .collider()
        .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
        .unwrap();
    let target = hit.place_voxel;
    let target_chunk = ChunkCoord::from_world_voxel(target[0], target[1], target[2]);
    streamer.edit_block(target, brick_id());
    streamer.update_focus(ChunkCoord::new(60, 0, 0), 1);
    let _ = wait_idle(&mut streamer);
    assert!(streamer.chunk(target_chunk).is_none());

    streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
    let _ = wait_idle(&mut streamer);
    let reloaded_fast = streamer.chunk(target_chunk).expect("快速移回后应重载");
    assert_eq!(
        reloaded_fast
            .get(LocalPos::from_world_voxel(target[0], target[1], target[2]).index())
            .block,
        brick_id()
    );

    streamer.edit_block(target, BLOCK_AIR);
    let second = [target[0], target[1] + 1, target[2]];
    streamer.edit_block(second, brick_id());
    streamer.flush_storage().expect("显式刷盘");

    streamer.update_focus(ChunkCoord::new(-60, 0, 0), 1);
    let _ = wait_idle(&mut streamer);
    assert!(streamer.chunk(target_chunk).is_none());

    streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
    let _ = wait_idle(&mut streamer);
    let reloaded_disk = streamer.chunk(target_chunk).expect("刷盘卸载后应重载");
    assert_eq!(
        reloaded_disk
            .get(LocalPos::from_world_voxel(target[0], target[1], target[2]).index())
            .block,
        BLOCK_AIR
    );
    assert_eq!(
        reloaded_disk
            .get(LocalPos::from_world_voxel(second[0], second[1], second[2]).index())
            .block,
        brick_id()
    );
}
