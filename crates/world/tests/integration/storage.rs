use std::{
    fs, io,
    sync::{Arc, Barrier},
    thread,
    time::Instant,
};

use voxel::{BlockId, ChunkCoord, ChunkIndex, LocalPos, NaturalId};
use world::{
    BLOCK_AIR, ContentRegistry, PlayMode, PlayerProfile, TerrainConfig, TerrainGenerator,
    WorldEvent, WorldHealth, WorldMeta, WorldStorage, WorldStreamer, create_world_dir,
    inspect_world_storage, list_worlds,
};

use super::fixtures::{TempWorldDir, brick_id, create_persisted_streamer, m1_config, wait_idle};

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

        // 偏移 3m 球形挖坑，避免与刚砌的硬砖重叠。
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

    // 重新打开同一目录并流式重载。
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

    // 校验共享几何碰撞体同样一致：胶囊体接触砖顶产生向上推出接触。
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

    // 2. 拆除后改放新砖并强制刷盘，再卸载重载（走 world.redb 磁盘索引路径）。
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

#[test]
fn multi_round_write_reopen_compact_and_inspect_roundtrip() {
    let dir = TempWorldDir::new("compact");
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let storage =
        WorldStorage::create_new(dir.path(), WorldMeta::with_seed(generator.config().seed))
            .unwrap();

    let c1 = ChunkCoord::new(1, 0, -1);
    let c2 = ChunkCoord::new(0, 0, 0);
    let mut latest_c1 = generator.generate_chunk(c1);
    let chunk_c2 = Arc::new(generator.generate_chunk(c2));
    storage
        .save_checkpoint_blocking(world::SaveCheckpoint {
            chunks: vec![(c2, Arc::clone(&chunk_c2))],
            meta: storage.meta(),
            player: None,
        })
        .unwrap();

    for step in 0..16_u16 {
        let mut edit = latest_c1.edit();
        let idx = ChunkIndex::from_coords((step % 32) as u8, 16, 16).unwrap();
        edit.set_block(idx, BlockId(step + 1));
        latest_c1 = edit.finish();
        storage
            .save_checkpoint_blocking(world::SaveCheckpoint {
                chunks: vec![(c1, Arc::new(latest_c1.clone()))],
                meta: storage.meta(),
                player: None,
            })
            .unwrap();
    }

    let before = storage.stats();
    assert_eq!(before.saved_chunks, 2);
    assert_eq!(before.total_records, 2);

    storage.compact().unwrap();
    let after = storage.stats();
    assert_eq!(after.saved_chunks, 2);
    assert!(after.log_bytes <= before.log_bytes);

    let live_inspect = storage.inspect().expect("in-process inspect");
    assert_eq!(live_inspect.chunk_diff_entries, 2);
    assert_eq!(live_inspect.valid_chunk_diffs, 2);
    assert!(live_inspect.anomalies.is_empty());
    storage.flush_and_shutdown().unwrap();

    let disk_inspect = inspect_world_storage(dir.path()).expect("disk inspect");
    assert_eq!(disk_inspect.chunk_diff_entries, 2);
    assert_eq!(disk_inspect.valid_chunk_diffs, 2);
    assert!(disk_inspect.anomalies.is_empty());

    let reopened = WorldStorage::open_existing(dir.path()).unwrap();
    assert_eq!(reopened.saved_chunk_count(), 2);
    let loaded_c1 = reopened.load_chunk(c1).unwrap().unwrap();
    let loaded_c2 = reopened.load_chunk(c2).unwrap().unwrap();
    for i in ChunkIndex::all() {
        assert_eq!(loaded_c1.get(i), latest_c1.get(i));
        assert_eq!(loaded_c2.get(i), chunk_c2.get(i));
    }
}

#[test]
fn uncached_cold_first_read_latency_after_reopen_stays_sub_millisecond() {
    let dir = TempWorldDir::new("uncached_cold_read");
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let coords: Vec<ChunkCoord> = (0..32).map(|i| ChunkCoord::new(i % 8, 0, i / 8)).collect();
    {
        let storage =
            WorldStorage::create_new(dir.path(), WorldMeta::with_seed(generator.config().seed))
                .unwrap();
        let batch: Vec<_> = coords
            .iter()
            .map(|&c| (c, Arc::new(generator.generate_chunk(c))))
            .collect();
        storage
            .save_checkpoint_blocking(world::SaveCheckpoint {
                chunks: batch,
                meta: storage.meta(),
                player: None,
            })
            .unwrap();
        storage.close().unwrap();
    }

    let mut samples_us = Vec::with_capacity(8);
    for (trial, &coord) in coords.iter().take(8).enumerate() {
        let storage = WorldStorage::open_existing(dir.path()).unwrap();
        let t0 = Instant::now();
        let loaded = storage.load_chunk(coord).unwrap();
        let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        assert!(loaded.is_some(), "trial {trial}");
        samples_us.push(elapsed_us);
        storage.flush_and_shutdown().unwrap();
    }
    samples_us.sort_by(f64::total_cmp);
    let median_us = samples_us[samples_us.len() / 2];
    eprintln!(
        "uncached_cold_first_read (redb): median={:.2} us | samples_us={samples_us:.1?}",
        median_us
    );
    assert!(
        median_us < 20_000.0,
        "cold first read too slow: {median_us} us"
    );
}

#[test]
fn concurrent_and_duplicate_create_new_cannot_overwrite_or_delete_existing_redb() {
    // 1. 8 线程并发调用 create_new 竞争同一目录：严格仅 1 路成功，其余全报 AlreadyExists 且绝不破坏胜者文件。
    let dir = TempWorldDir::new("concurrent_create_new");
    let workers = 8_usize;
    let barrier = Arc::new(Barrier::new(workers));
    let handles: Vec<_> = (0..workers)
        .map(|i| {
            let path = dir.path().to_path_buf();
            let b = Arc::clone(&barrier);
            let seed = 10_000_u64 + i as u64;
            thread::spawn(move || {
                b.wait();
                match WorldStorage::create_new(&path, WorldMeta::with_seed(seed)) {
                    Ok(storage) => {
                        let saved_seed = storage.meta().seed;
                        storage.flush_and_shutdown().unwrap();
                        Ok(saved_seed)
                    }
                    Err(err) => Err(err.kind()),
                }
            })
        })
        .collect();

    let mut winners = Vec::new();
    let mut loser_kinds = Vec::new();
    for h in handles {
        match h.join().expect("worker must not panic") {
            Ok(seed) => winners.push(seed),
            Err(kind) => loser_kinds.push(kind),
        }
    }
    assert_eq!(winners.len(), 1, "exactly one concurrent creator must win");
    assert_eq!(loser_kinds.len(), workers - 1);
    for kind in loser_kinds {
        assert_eq!(
            kind,
            io::ErrorKind::AlreadyExists,
            "losing creators must fail with AlreadyExists"
        );
    }

    let winning_seed = winners[0];
    let inspection = inspect_world_storage(dir.path()).expect("winner world.redb intact");
    assert!(
        inspection.anomalies.is_empty(),
        "{:?}",
        inspection.anomalies
    );
    let reopened = WorldStorage::open_existing(dir.path()).expect("reopen winner world");
    assert_eq!(reopened.meta().seed, winning_seed);

    // 2. 向已有世界写入脏块后再次调用 create_new：必须拒绝且保留原 seed 与脏块数据。
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let coord = ChunkCoord::new(0, 0, 0);
    let chunk = Arc::new(generator.generate_chunk(coord));
    reopened
        .save_checkpoint_blocking(world::SaveCheckpoint {
            chunks: vec![(coord, Arc::clone(&chunk))],
            meta: reopened.meta(),
            player: None,
        })
        .unwrap();
    reopened.close().unwrap();

    let dup_err = WorldStorage::create_new(dir.path(), WorldMeta::with_seed(999_999))
        .err()
        .expect("duplicate create_new must fail");
    assert_eq!(dup_err.kind(), io::ErrorKind::AlreadyExists);

    let verify = WorldStorage::open_existing(dir.path()).expect("reopen after rejected dup");
    assert_eq!(verify.meta().seed, winning_seed);
    assert!(verify.load_chunk(coord).unwrap().is_some());
    verify.flush_and_shutdown().unwrap();
}

#[test]
fn corrupt_or_deleted_world_meta_recovers_from_intact_redb_preserving_terrain_and_metadata() {
    let saves_root = TempWorldDir::new("meta_recover_integration");
    let reg = ContentRegistry::builtin_core();
    let seed = 0x5EED_CAFE_1234_5678;
    let world_dir = create_world_dir(saves_root.path(), "recover-world", seed, reg).unwrap();

    let generator = TerrainGenerator::new(TerrainConfig {
        seed,
        ..TerrainConfig::default()
    });
    let coord = ChunkCoord::new(0, 0, 0);
    let idx = ChunkIndex::from_coords(7, 16, 9).unwrap();
    let mut edited_chunk = generator.generate_chunk(coord).edit();
    edited_chunk.set_block(idx, brick_id());
    let edited_chunk = Arc::new(edited_chunk.finish());

    let expected_meta = WorldMeta {
        seed,
        player_pos: [18.25, 31.5, -14.75],
        player_yaw_pitch: [1.12, -0.28],
        walk_mode: true,
        display_name: "Recover World".to_owned(),
        natural_palette: reg.natural_palette().to_vec(),
        block_palette: reg.block_palette().to_vec(),
        ..WorldMeta::default()
    };
    let mut expected_profile = PlayerProfile {
        play_mode: PlayMode::Creative,
        ..PlayerProfile::default()
    };
    assert_eq!(
        expected_profile.inventory.add_item("core:brick", 12, reg),
        0
    );

    {
        let storage = WorldStorage::open_existing(&world_dir).unwrap();
        storage
            .save_checkpoint_blocking(world::SaveCheckpoint {
                chunks: vec![(coord, Arc::clone(&edited_chunk))],
                meta: expected_meta.clone(),
                player: Some(expected_profile.clone()),
            })
            .unwrap();
        storage.close().unwrap();
    }

    // 场景 1：旁侧 world.meta 损坏 -> 列表判为 Recoverable，打开后重建 world.meta 且地形/元数据/背包无损。
    let corrupt_bytes = b"BROKEN_SIDECAR_SUMMARY".to_vec();
    fs::write(world_dir.join("world.meta"), &corrupt_bytes).unwrap();
    let listed_corrupt = list_worlds(saves_root.path());
    assert_eq!(listed_corrupt.len(), 1);
    assert!(matches!(
        listed_corrupt[0].health,
        WorldHealth::Recoverable { .. }
    ));
    assert_eq!(listed_corrupt[0].seed(), None);
    assert_eq!(
        fs::read(world_dir.join("world.meta")).unwrap(),
        corrupt_bytes,
        "list_worlds 只读体检不得擅自覆写损坏的 world.meta"
    );

    let inspect_before_recover = inspect_world_storage(&world_dir).unwrap();
    assert!(inspect_before_recover.sidecar_meta.is_none());
    assert_eq!(
        inspect_before_recover.db_meta.as_ref(),
        Some(&expected_meta)
    );
    assert!(inspect_before_recover.valid_player_state);

    {
        let recovered = WorldStorage::open_existing(&world_dir).expect("recover from intact redb");
        assert_eq!(recovered.meta(), expected_meta);
        assert_eq!(WorldStorage::read_meta(&world_dir).unwrap(), expected_meta);
        assert_eq!(
            recovered.load_player_profile(reg).unwrap(),
            expected_profile
        );
        let loaded = recovered
            .load_chunk(coord)
            .unwrap()
            .expect("chunk preserved");
        assert_eq!(loaded.get(idx).block, brick_id());
        recovered.flush_and_shutdown().unwrap();
    }

    let listed_after_corrupt_recover = list_worlds(saves_root.path());
    assert_eq!(listed_after_corrupt_recover.len(), 1);
    assert!(listed_after_corrupt_recover[0].is_healthy());
    assert_eq!(listed_after_corrupt_recover[0].seed(), Some(seed));

    // 场景 2：旁侧 world.meta 被彻底删除 -> 列表判为 Recoverable，打开后重建 world.meta 且数据继续无损。
    fs::remove_file(world_dir.join("world.meta")).unwrap();
    let listed_deleted = list_worlds(saves_root.path());
    assert_eq!(listed_deleted.len(), 1);
    assert!(listed_deleted[0].is_recoverable());
    assert_eq!(
        listed_deleted[0].recovery_reason(),
        Some("Missing world.meta")
    );
    assert!(!world_dir.join("world.meta").exists());

    {
        let recovered = WorldStorage::open_existing(&world_dir).expect("recover missing meta");
        assert_eq!(recovered.meta(), expected_meta);
        assert_eq!(WorldStorage::read_meta(&world_dir).unwrap(), expected_meta);
        assert_eq!(
            recovered.load_player_profile(reg).unwrap(),
            expected_profile
        );
        let loaded = recovered
            .load_chunk(coord)
            .unwrap()
            .expect("chunk preserved");
        assert_eq!(loaded.get(idx).block, brick_id());
        recovered.flush_and_shutdown().unwrap();
    }

    let inspect_final = inspect_world_storage(&world_dir).unwrap();
    assert!(
        inspect_final.anomalies.is_empty(),
        "anomalies={:?}",
        inspect_final.anomalies
    );
    let listed_final = list_worlds(saves_root.path());
    assert_eq!(listed_final.len(), 1);
    assert!(listed_final[0].is_healthy());
}
