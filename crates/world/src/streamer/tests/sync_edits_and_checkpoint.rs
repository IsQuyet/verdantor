use std::sync::Arc;

use mesher::SurfaceGeometry;
use voxel::{BlockId, ChunkCoord, ChunkData, LocalPos, VoxelSample, WorldVoxel};

use super::{
    super::{
        StreamerConfig, WorkerDone, WorldStreamer, delivery_key::DeliveryKey,
        scheduling::InFlightL0Mesh,
    },
    fixtures::{
        TempWorldDir, brick_id, m1_config, seed_runtime_corrupt_chunk_storage, view_params,
        wait_idle,
    },
};
use crate::{
    ContentRegistry, LodCoord, LodQuality, MAX_LOD_LEVEL, TerrainConfig, TerrainGenerator,
    WorldMeta, WorldStorage, lighting::ChunkLightSummary,
};

#[test]
fn sync_edit_clears_in_flight_mesh_without_permanent_stall() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, StreamerConfig::default());
    streamer.update_view(view_params(
        [8.0, 16.0, 8.0],
        [0.0, 0.0, -1.0],
        MAX_LOD_LEVEL,
        LodQuality::Medium,
        2,
    ));
    let _ = wait_idle(&mut streamer);

    let coord = ChunkCoord::new(0, 0, 0);
    let stale_rev = streamer.surface_input_rev(coord);
    streamer.scheduling.insert_in_flight_mesh(
        coord,
        InFlightL0Mesh {
            ticket: 77_777,
            key: DeliveryKey::L0Full {
                input_rev: stale_rev,
            },
            physics_producer: false,
        },
    );
    assert!(!streamer.is_aabb_collision_ready([7.5, 1.0, 7.5], [8.5, 12.0, 8.5]));

    let origin = coord.origin_voxel().unwrap();
    let out = streamer.edit_block([origin[0] + 8, origin[1] + 8, origin[2] + 8], BlockId(1));
    assert!(out.modified_voxels > 0);
    assert!(
        !streamer.scheduling.has_in_flight_mesh(coord),
        "同步编辑必须取消旧在途构网任务"
    );
    assert!(
        streamer.is_aabb_collision_ready([7.5, 1.0, 7.5], [8.5, 12.0, 8.5]),
        "同步编辑完成后局部碰撞必须立刻恢复就绪"
    );

    streamer.handle_done(WorkerDone::Mesh {
        coord,
        ticket: 77_777,
        key: DeliveryKey::L0Full {
            input_rev: stale_rev,
        },
        geometry: None,
    });
    assert!(streamer.is_aabb_collision_ready([7.5, 1.0, 7.5], [8.5, 12.0, 8.5]));
}

#[test]
fn in_flight_gen_never_overwrites_vdb_edit_or_undo() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let brick = brick_id();
    let target_cc = ChunkCoord::new(0, 4, 0);
    let [ox, oy, oz] = target_cc.origin_voxel().unwrap();
    let target_v = WorldVoxel::new(ox + 4, oy + 4, oz + 4);
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };

    let mut streamer = WorldStreamer::new(generator, m1_config(16, 0));
    streamer.update_focus(target_cc, 0);
    assert!(
        streamer.scheduling.has_in_flight_gen(target_cc)
            || streamer.scheduling.pending_gen_set_contains(target_cc)
    );
    if !streamer.scheduling.has_in_flight_gen(target_cc) {
        streamer.scheduling.remove_pending_gen(target_cc);
        let ticket = streamer.scheduling.alloc_ticket();
        streamer.scheduling.insert_in_flight_gen(target_cc, ticket);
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
        .expect("commit must succeed");
    let mut ev = wait_idle(&mut streamer);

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

    let _ = streamer.remove_chunk(target_cc);
    let stale_ticket = streamer.scheduling.alloc_ticket();
    streamer
        .scheduling
        .insert_in_flight_gen(target_cc, stale_ticket);
    let stale_edited = streamer.residency.vdb_get_chunk_arc_or_uniform(target_cc);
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
fn persisted_evicted_cold_neighbor_matches_resident_geometry_and_culls_seam_brick_face() {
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

    let resident_ref_geom = {
        let mut r =
            WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));
        r.update_focus(hot_a, 1);
        let _ = wait_idle(&mut r);
        let _ = r
            .commit_vdb_edits(&[
                (WorldVoxel::new(64, 28, 16), brick_sample),
                (WorldVoxel::new(63, 28, 16), brick_sample),
                (WorldVoxel::new(48, 28, 16), brick_sample),
            ])
            .unwrap();
        Arc::clone(r.shared_l0_geometry(hot_a).unwrap())
    };
    assert_eq!(count_pos_x_seam_brick_verts(&resident_ref_geom), 0);

    let dir = TempWorldDir::new("cold_neighbor_seam");
    let storage = Arc::new(
        WorldStorage::create_new(dir.path(), WorldMeta::with_seed(generator.config().seed))
            .unwrap(),
    );
    let mut streamer = WorldStreamer::with_storage(generator, m1_config(16, 0), storage)
        .with_content(Arc::clone(&content));

    streamer.update_focus(hot_a, 1);
    let mut ev = wait_idle(&mut streamer);
    let _ = streamer
        .commit_vdb_edits(&[
            (WorldVoxel::new(64, 28, 16), brick_sample),
            (WorldVoxel::new(63, 28, 16), brick_sample),
        ])
        .unwrap();
    streamer.flush_storage().unwrap();

    streamer.update_focus(center, 1);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.residency.has_chunk(hot_a));
    assert!(!streamer.residency.has_chunk(cold_b));
    assert!(!streamer.residency.vdb_contains(cold_b));

    let outcome = streamer.edit_block([48, 28, 16], brick);
    assert_eq!(outcome.modified_voxels, 1);
    let rebuilt_with_cold_b = Arc::clone(streamer.shared_l0_geometry(hot_a).unwrap());
    assert_eq!(count_pos_x_seam_brick_verts(&rebuilt_with_cold_b), 0);
    assert_eq!(rebuilt_with_cold_b.vertices, resident_ref_geom.vertices);
    assert_eq!(rebuilt_with_cold_b.indices, resident_ref_geom.indices);
    streamer.shutdown().unwrap();
}

#[test]
fn checkpoint_protects_dirty_and_flushing_from_cold_eviction_and_preserves_reedited_chunk() {
    let dir = TempWorldDir::new("checkpoint_cold_evict");
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let wood = content.block_id_by_name("core:wood").unwrap();

    let storage = Arc::new(
        WorldStorage::create_new(dir.path(), WorldMeta::with_seed(generator.config().seed))
            .unwrap(),
    );
    let mut streamer =
        WorldStreamer::with_storage(generator, m1_config(16, 0), Arc::clone(&storage))
            .with_content(content);

    streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
    let mut ev = wait_idle(&mut streamer);
    let v1 = [8, 28, 8];
    let v2 = [9, 28, 8];
    let cc = ChunkCoord::from_world_voxel(v1[0], v1[1], v1[2]);
    assert_eq!(streamer.edit_block(v1, brick).modified_voxels, 1);
    assert!(streamer.residency.is_dirty_chunk(cc));

    // 1. 脏块移出视窗后严禁冷淘汰（VdbVolume 与 LodOverlay 均保留）。
    streamer.update_focus(ChunkCoord::new(60, 0, 0), 0);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(!streamer.residency.has_chunk(cc));
    assert!(streamer.residency.vdb_contains(cc));
    assert_eq!(streamer.sample_voxel(v1).unwrap().block, brick);

    // 2. 提交后台检查点进入 flushing_chunks 后，在收到旧回执前二次编辑该块（放入 dirty_chunks）：
    //    收到旧回执后，该块仍须留在 dirty_chunks 中并继续受冷淘汰保护！
    assert!(streamer.try_submit_checkpoint(storage.meta(), None));
    assert!(streamer.residency.is_flushing_chunk(cc));
    assert!(!streamer.residency.is_dirty_chunk(cc));
    assert_eq!(streamer.edit_block(v2, wood).modified_voxels, 1);
    assert!(streamer.residency.is_dirty_chunk(cc));

    let in_flight = storage
        .wait_in_flight_checkpoint()
        .expect("checkpoint result");
    assert!(in_flight.is_ok());
    let lighting = &mut streamer.lighting;
    streamer
        .residency
        .apply_checkpoint_result_for_test(in_flight, |coord, compute| {
            lighting.cache_sky_col_blocked_or_compute(coord, compute);
        });
    assert!(!streamer.residency.is_flushing_chunk(cc));
    assert!(
        streamer.residency.is_dirty_chunk(cc),
        "在途写盘期间被二次编辑的块绝不能被旧回执清掉脏标记"
    );
    assert!(
        streamer.residency.vdb_contains(cc),
        "二次编辑的块在下次 Checkpoint 前严禁冷淘汰"
    );
    assert_eq!(streamer.sample_voxel(v2).unwrap().block, wood);

    // 3. 再次同步落盘后无二次编辑：允许冷淘汰并在折返时从 world.redb 无损回读。
    streamer.save_snapshot(storage.meta(), None).unwrap();
    assert!(!streamer.residency.is_dirty_chunk(cc));
    assert!(!streamer.residency.is_flushing_chunk(cc));
    assert!(
        !streamer.residency.vdb_contains(cc),
        "落盘完成且已离开热驻留区的块应允许冷淘汰"
    );
    assert_eq!(streamer.sample_voxel(v1).unwrap().block, brick);
    assert_eq!(streamer.sample_voxel(v2).unwrap().block, wood);
    streamer.shutdown().unwrap();
}

#[test]
fn checkpoint_failure_merges_flushing_back_to_dirty_and_recovers_on_retry() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let dir = TempWorldDir::new("checkpoint_retry");
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let brick = brick_id();
    let fail_writes = Arc::new(AtomicBool::new(false));
    let fail_clone = Arc::clone(&fail_writes);
    let opener = Arc::new(move |db_path: &std::path::Path| {
        let backend =
            crate::storage::ToggleableFileBackend::open_path(db_path, Arc::clone(&fail_clone))?;
        redb::Builder::new()
            .set_cache_size(32 * 1024 * 1024)
            .set_check_integrity_on_open(true)
            .create_with_backend(backend)
            .map_err(|e| std::io::Error::other(e.to_string()))
    });
    let storage = Arc::new(
        WorldStorage::create_new_with_opener_for_test(
            dir.path(),
            WorldMeta::with_seed(generator.config().seed),
            opener,
        )
        .unwrap(),
    );
    let mut streamer =
        WorldStreamer::with_storage(generator, m1_config(16, 0), Arc::clone(&storage));
    let v = [10, 28, 10];
    let cc = ChunkCoord::from_world_voxel(v[0], v[1], v[2]);
    assert_eq!(streamer.edit_block(v, brick).modified_voxels, 1);

    fail_writes.store(true, Ordering::SeqCst);
    assert!(streamer.try_submit_checkpoint(storage.meta(), None));
    assert!(streamer.residency.is_flushing_chunk(cc));

    let failed = storage
        .wait_in_flight_checkpoint()
        .expect("checkpoint failure receipt");
    assert!(failed.is_err());
    let lighting = &mut streamer.lighting;
    streamer
        .residency
        .apply_checkpoint_result_for_test(failed, |coord, compute| {
            lighting.cache_sky_col_blocked_or_compute(coord, compute);
        });
    assert!(!streamer.residency.is_flushing_chunk(cc));
    assert!(streamer.residency.is_dirty_chunk(cc));
    assert!(!streamer.is_storage_fatal());
    assert!(streamer.last_save_error().is_some());
    assert_eq!(streamer.sample_voxel(v).unwrap().block, brick);

    fail_writes.store(false, Ordering::SeqCst);
    streamer.save_snapshot(storage.meta(), None).unwrap();
    assert!(streamer.last_save_error().is_none());
    assert_eq!(streamer.pending_dirty_chunks(), 0);
    streamer.shutdown().unwrap();

    let reopened = WorldStorage::open_existing(dir.path()).unwrap();
    let chunk = reopened.load_chunk(cc).unwrap().expect("chunk persisted");
    assert_eq!(
        chunk
            .get(LocalPos::from_world_voxel(v[0], v[1], v[2]).index())
            .block,
        brick
    );
    reopened.close().unwrap();
}

#[test]
fn fatal_corrupt_chunk_falls_back_to_baseline_and_blocks_edits() {
    let dir = TempWorldDir::new("fatal_fallback_baseline");
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let bad_cc = ChunkCoord::new(0, 0, 0);
    let storage = seed_runtime_corrupt_chunk_storage(dir.path(), generator, bad_cc);
    let mut streamer =
        WorldStreamer::with_storage(generator, m1_config(16, 0), Arc::clone(&storage));

    streamer.update_focus(bad_cc, 0);
    let _ = wait_idle(&mut streamer);

    assert!(streamer.is_storage_fatal());
    assert!(streamer.storage_fatal_reason().is_some());
    assert!(
        streamer.chunk(bad_cc).is_some(),
        "损坏记录触发 fatal_error 时应回退确定性基线地形，避免白洞与崩溃"
    );
    assert_eq!(
        streamer.edit_block([8, 28, 8], brick_id()).modified_voxels,
        0,
        "fatal_error 只读态必须拦截一切地形编辑"
    );
    assert!(
        streamer
            .commit_vdb_edits(&[(
                WorldVoxel::new(8, 28, 8),
                VoxelSample {
                    block: brick_id(),
                    ..VoxelSample::AIR
                }
            )])
            .is_err()
    );
    assert!(streamer.save_snapshot(storage.meta(), None).is_err());
    streamer.shutdown_discard();
}

#[test]
fn cold_corrupt_chunk_aborts_vdb_edits_and_undo_with_zero_mutation() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let brick = brick_id();
    let bad_cc = ChunkCoord::new(3, 0, 3);
    let target_vox = [3 * 32 + 4, 24, 3 * 32 + 4];

    // 1. 尚未锁存 fatal_error 时首次 commit_vdb_edits 命中冷坏块：
    //    在 load_cold_bases_for_vdb 触发 fatal 后必须立即中止，零 VDB 写入、零记脏。
    let edit_dir = TempWorldDir::new("cold_corrupt_commit");
    let edit_storage = seed_runtime_corrupt_chunk_storage(edit_dir.path(), generator, bad_cc);
    let mut edit_streamer =
        WorldStreamer::with_storage(generator, m1_config(16, 0), Arc::clone(&edit_storage));
    assert!(!edit_streamer.is_storage_fatal());
    assert!(!edit_streamer.residency.vdb_contains(bad_cc));
    assert!(
        edit_streamer
            .commit_vdb_edits(&[(
                WorldVoxel::new(target_vox[0], target_vox[1], target_vox[2]),
                VoxelSample {
                    block: brick,
                    ..VoxelSample::AIR
                }
            )])
            .is_err()
    );
    assert!(edit_streamer.is_storage_fatal());
    assert!(
        !edit_streamer.residency.vdb_contains(bad_cc),
        "commit_vdb_edits 取基线触发 fatal 后绝不可写入 VdbVolume"
    );
    assert_eq!(edit_streamer.pending_dirty_chunks(), 0);
    edit_streamer.shutdown_discard();

    // 2. 尚未锁存 fatal_error 时首次 apply_vdb_undo 命中冷坏块：同样必须中止且零修改、零记脏。
    let undo_dir = TempWorldDir::new("cold_corrupt_undo");
    let undo_storage = Arc::new(
        WorldStorage::create_new(
            undo_dir.path(),
            WorldMeta::with_seed(generator.config().seed),
        )
        .unwrap(),
    );
    let mut undo_streamer =
        WorldStreamer::with_storage(generator, m1_config(16, 0), Arc::clone(&undo_storage));
    let (_, undo) = undo_streamer
        .commit_vdb_edits(&[(
            WorldVoxel::new(target_vox[0], target_vox[1], target_vox[2]),
            VoxelSample {
                block: brick,
                ..VoxelSample::AIR
            },
        )])
        .unwrap();
    undo_streamer
        .save_snapshot(undo_storage.meta(), None)
        .unwrap();
    assert!(!undo_streamer.residency.vdb_contains(bad_cc));
    assert_eq!(undo_streamer.pending_dirty_chunks(), 0);
    let bad_record = crate::storage::make_valid_crc_bad_payload_chunk_record_for_test(
        bad_cc,
        b"INVALID_CHUNK_PAYLOAD",
    );
    undo_storage.corrupt_live_chunk_for_test(bad_cc, &bad_record);
    assert!(!undo_streamer.is_storage_fatal());
    assert!(matches!(
        undo_streamer.apply_vdb_undo(undo),
        Err(crate::streamer::VdbUndoError::StorageFatal(_))
    ));
    assert!(undo_streamer.is_storage_fatal());
    assert!(
        !undo_streamer.residency.vdb_contains(bad_cc),
        "apply_vdb_undo 取基线触发 fatal 后绝不可写入 VdbVolume"
    );
    assert_eq!(undo_streamer.pending_dirty_chunks(), 0);
    undo_streamer.shutdown_discard();
}

#[test]
fn flush_storage_and_shutdown_wait_in_flight_without_overwriting_newer_meta() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let brick = brick_id();

    // 1. flush_storage 等待在途检查点完成后，若无剩余脏块则不得用旧 meta 覆盖刚落盘的新位姿。
    let dir_flush = TempWorldDir::new("flush_waits_in_flight");
    let storage_flush = Arc::new(
        WorldStorage::create_new(
            dir_flush.path(),
            WorldMeta::with_seed(generator.config().seed),
        )
        .unwrap(),
    );
    let mut streamer_flush =
        WorldStreamer::with_storage(generator, m1_config(16, 0), Arc::clone(&storage_flush));
    let v = [10, 28, 10];
    let cc = ChunkCoord::from_world_voxel(v[0], v[1], v[2]);
    assert_eq!(streamer_flush.edit_block(v, brick).modified_voxels, 1);
    let mut newer_meta = storage_flush.meta();
    newer_meta.player_pos = [42.0, 31.5, -11.25];
    newer_meta.walk_mode = true;
    assert!(streamer_flush.try_submit_checkpoint(newer_meta.clone(), None));
    streamer_flush.flush_storage().unwrap();
    assert_eq!(streamer_flush.pending_dirty_chunks(), 0);
    assert_eq!(storage_flush.meta(), newer_meta);
    streamer_flush.shutdown().unwrap();

    let reopened_flush = WorldStorage::open_existing(dir_flush.path()).unwrap();
    assert_eq!(reopened_flush.meta(), newer_meta);
    assert_eq!(
        reopened_flush
            .load_chunk(cc)
            .unwrap()
            .unwrap()
            .get(LocalPos::from_world_voxel(v[0], v[1], v[2]).index())
            .block,
        brick
    );
    reopened_flush.close().unwrap();

    // 2. shutdown 同样等待在途检查点并跳过过期 meta 覆盖写。
    let dir_shutdown = TempWorldDir::new("shutdown_waits_in_flight");
    let storage_shutdown = Arc::new(
        WorldStorage::create_new(
            dir_shutdown.path(),
            WorldMeta::with_seed(generator.config().seed),
        )
        .unwrap(),
    );
    let mut streamer_shutdown =
        WorldStreamer::with_storage(generator, m1_config(16, 0), Arc::clone(&storage_shutdown));
    assert_eq!(streamer_shutdown.edit_block(v, brick).modified_voxels, 1);
    let mut shutdown_meta = storage_shutdown.meta();
    shutdown_meta.player_pos = [-18.0, 29.0, 64.5];
    assert!(streamer_shutdown.try_submit_checkpoint(shutdown_meta.clone(), None));
    streamer_shutdown.shutdown().unwrap();

    let reopened_shutdown = WorldStorage::open_existing(dir_shutdown.path()).unwrap();
    assert_eq!(reopened_shutdown.meta(), shutdown_meta);
    assert_eq!(
        reopened_shutdown
            .load_chunk(cc)
            .unwrap()
            .unwrap()
            .get(LocalPos::from_world_voxel(v[0], v[1], v[2]).index())
            .block,
        brick
    );
    reopened_shutdown.close().unwrap();
}

#[test]
fn flush_storage_and_shutdown_propagate_in_flight_failure_without_partial_write() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let generator = TerrainGenerator::new(TerrainConfig::default());
    let reg = crate::ContentRegistry::builtin_core();
    let brick = brick_id();
    let v = [10, 28, 10];
    let cc = ChunkCoord::from_world_voxel(v[0], v[1], v[2]);

    let make_failing_streamer = |name: &str| {
        let dir = TempWorldDir::new(name);
        let initial_meta = WorldMeta::with_seed(generator.config().seed);
        let fail_writes = Arc::new(AtomicBool::new(false));
        let open_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let fail_clone = Arc::clone(&fail_writes);
        let count_clone = Arc::clone(&open_count);
        let opener = Arc::new(move |db_path: &std::path::Path| {
            count_clone.fetch_add(1, Ordering::SeqCst);
            let backend =
                crate::storage::ToggleableFileBackend::open_path(db_path, Arc::clone(&fail_clone))?;
            redb::Builder::new()
                .set_cache_size(32 * 1024 * 1024)
                .set_check_integrity_on_open(true)
                .create_with_backend(backend)
                .map_err(|e| std::io::Error::other(e.to_string()))
        });
        let storage = Arc::new(
            WorldStorage::create_new_with_opener_for_test(dir.path(), initial_meta.clone(), opener)
                .unwrap(),
        );
        let streamer =
            WorldStreamer::with_storage(generator, m1_config(16, 0), Arc::clone(&storage));
        (
            dir,
            initial_meta,
            fail_writes,
            open_count,
            storage,
            streamer,
        )
    };

    // 1. 含地形 + 背包/位姿的在途 Checkpoint 失败：flush_storage 必须直接返回 Err，
    //    保留 dirty_chunks 且绝不重开补写旧 meta + None 的未配对地形。
    let (dir_terrain, initial_meta, fail_writes, open_count, storage, mut streamer) =
        make_failing_streamer("flush_propagates_terrain_fail");
    assert_eq!(streamer.edit_block(v, brick).modified_voxels, 1);
    let mut newer_meta = initial_meta.clone();
    newer_meta.player_pos = [33.0, 26.0, -9.0];
    let mut profile = crate::PlayerProfile::default();
    assert_eq!(profile.inventory.add_item("core:brick", 6, reg), 0);
    fail_writes.store(true, Ordering::SeqCst);
    assert!(streamer.try_submit_checkpoint(newer_meta, Some(&profile)));
    assert!(streamer.flush_storage().is_err());
    assert_eq!(
        open_count.load(Ordering::SeqCst),
        1,
        "flush_storage 透传在途失败后绝不得再发起重开补写地形"
    );
    assert_eq!(streamer.pending_dirty_chunks(), 1);
    assert_eq!(storage.saved_chunk_count(), 0);
    streamer.shutdown_discard();
    let reopened = WorldStorage::open_existing(dir_terrain.path()).unwrap();
    assert_eq!(reopened.meta(), initial_meta);
    assert!(reopened.load_chunk(cc).unwrap().is_none());
    assert!(
        reopened
            .load_player_profile(reg)
            .unwrap()
            .inventory
            .instances()
            .is_empty()
    );
    reopened.close().unwrap();

    // 2. 零地形 + 背包/位姿的在途 Checkpoint 失败：flush_storage 与 shutdown 均必须返回 Err，绝不误报 Ok(())。
    let (_dir_zero_flush, initial_meta2, fail_writes2, open_count2, _storage2, mut streamer2) =
        make_failing_streamer("flush_propagates_profile_only_fail");
    let mut meta2 = initial_meta2.clone();
    meta2.player_pos = [12.0, 21.0, 8.0];
    fail_writes2.store(true, Ordering::SeqCst);
    assert!(streamer2.try_submit_checkpoint(meta2.clone(), Some(&profile)));
    assert!(streamer2.flush_storage().is_err());
    assert_eq!(open_count2.load(Ordering::SeqCst), 1);
    streamer2.shutdown_discard();

    let (_dir_zero_shutdown, _initial_meta3, fail_writes3, open_count3, _storage3, mut streamer3) =
        make_failing_streamer("shutdown_propagates_profile_only_fail");
    fail_writes3.store(true, Ordering::SeqCst);
    assert!(streamer3.try_submit_checkpoint(meta2, Some(&profile)));
    assert!(streamer3.shutdown().is_err());
    assert_eq!(open_count3.load(Ordering::SeqCst), 1);

    // 3. 含地形+背包的异步检查点失败被普通 poll() 提前收割，随后故障解除：
    //    flush_storage()（连续调用）均须返回 Err 且绝不单写地形；
    //    显式 save_snapshot(meta, Some(&profile)) 成功后清除挂起失败，后续 shutdown() 返回 Ok(())。
    let (dir_polled, initial_meta4, fail_writes4, open_count4, storage4, mut streamer4) =
        make_failing_streamer("polled_failure_blocks_flush_until_snapshot");
    assert_eq!(streamer4.edit_block(v, brick).modified_voxels, 1);
    let mut meta4 = initial_meta4;
    meta4.player_pos = [51.0, 27.5, -13.0];
    fail_writes4.store(true, Ordering::SeqCst);
    assert!(streamer4.try_submit_checkpoint(meta4.clone(), Some(&profile)));
    let mut ev = Vec::new();
    while storage4.has_in_flight_checkpoint() {
        std::thread::yield_now();
        streamer4.poll(&mut ev);
    }
    assert!(!streamer4.last_checkpoint_outcome().1);
    assert_eq!(streamer4.pending_dirty_chunks(), 1);
    fail_writes4.store(false, Ordering::SeqCst);
    assert!(streamer4.flush_storage().is_err());
    assert!(streamer4.flush_storage().is_err());
    assert_eq!(
        open_count4.load(Ordering::SeqCst),
        1,
        "poll() 收割失败后即使故障解除，flush_storage 仍绝不得重开单写地形"
    );
    streamer4
        .save_snapshot(meta4.clone(), Some(&profile))
        .expect("explicit save_snapshot with full meta+profile must recover and clear failure");
    assert_eq!(open_count4.load(Ordering::SeqCst), 2);
    streamer4
        .shutdown()
        .expect("shutdown after explicit save_snapshot must succeed");
    let reopened4 = WorldStorage::open_existing(dir_polled.path()).unwrap();
    assert_eq!(reopened4.meta(), meta4);
    assert_eq!(reopened4.load_player_profile(reg).unwrap(), profile);
    assert_eq!(
        reopened4
            .load_chunk(cc)
            .unwrap()
            .unwrap()
            .get(LocalPos::from_world_voxel(v[0], v[1], v[2]).index())
            .block,
        brick
    );
    reopened4.close().unwrap();

    // 4. poll() 提前收割失败且故障解除后直接调用 shutdown()：同样必须返回 Err 且绝不单写地形。
    let (dir_polled_sd, initial_meta5, fail_writes5, open_count5, storage5, mut streamer5) =
        make_failing_streamer("polled_failure_blocks_shutdown");
    assert_eq!(streamer5.edit_block(v, brick).modified_voxels, 1);
    let mut meta5 = initial_meta5.clone();
    meta5.player_pos = [-9.0, 22.0, 41.0];
    fail_writes5.store(true, Ordering::SeqCst);
    assert!(streamer5.try_submit_checkpoint(meta5, Some(&profile)));
    while storage5.has_in_flight_checkpoint() {
        std::thread::yield_now();
        streamer5.poll(&mut ev);
    }
    fail_writes5.store(false, Ordering::SeqCst);
    assert!(streamer5.shutdown().is_err());
    assert_eq!(open_count5.load(Ordering::SeqCst), 1);
    let reopened5 = WorldStorage::open_existing(dir_polled_sd.path()).unwrap();
    assert_eq!(reopened5.meta(), initial_meta5);
    assert!(reopened5.load_chunk(cc).unwrap().is_none());
    assert!(
        reopened5
            .load_player_profile(reg)
            .unwrap()
            .inventory
            .instances()
            .is_empty()
    );
    reopened5.close().unwrap();
}

#[test]
fn vdb_and_resident_chunks_share_arc_across_insert_sculpt_and_undo_with_cow_isolation() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer =
        WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));

    streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
    let _ = wait_idle(&mut streamer);

    // 1. 选取一个已加载混合地形块，验证 insert_chunk 后 chunks 与 VdbVolume 共享同一 Arc<ChunkData>。
    let mixed_cc = streamer
        .chunks()
        .iter()
        .find_map(|(&coord, chunk)| chunk.uniform_value().is_none().then_some(coord))
        .expect("默认地形近地面必存在混合 L0 块");
    let resident_init = Arc::clone(streamer.chunk(mixed_cc).unwrap());
    let vdb_init = streamer
        .vdb()
        .get_chunk_arc(mixed_cc)
        .expect("混合驻留块必须在 VdbVolume 中物化为共享叶页");
    assert!(Arc::ptr_eq(&resident_init, &vdb_init));

    // 验证 WorldStats 内存统计口径与 chunks 一致，不双倍计入。
    let stats_init = streamer.stats();
    assert_eq!(
        stats_init.uniform_chunks + stats_init.mixed_chunks,
        stats_init.loaded_chunks
    );
    let expected_bytes_init: usize = streamer
        .chunks()
        .values()
        .map(|c| c.memory_usage().total_bytes())
        .sum();
    assert_eq!(stats_init.total_chunk_bytes, expected_bytes_init);

    // 2. 外部并发读/构网快照持有 resident_init 时执行球形雕刻，必须 COW 隔离且编辑后继续共享新 Arc。
    let [ox, oy, oz] = mixed_cc.origin_voxel().unwrap();
    let sculpt_center_m = [
        (ox as f32 + 16.0) * 0.5,
        (oy as f32 + 16.0) * 0.5,
        (oz as f32 + 16.0) * 0.5,
    ];
    let rock = generator.palette().rock;
    let sculpt_out = streamer.edit_natural_sphere(sculpt_center_m, 2.0, -255, rock);
    assert!(sculpt_out.modified_voxels > 0);

    let resident_after_sculpt = Arc::clone(streamer.chunk(mixed_cc).unwrap());
    let vdb_after_sculpt = streamer.vdb().get_chunk_arc(mixed_cc).unwrap();
    assert!(Arc::ptr_eq(&resident_after_sculpt, &vdb_after_sculpt));
    assert!(!Arc::ptr_eq(&resident_init, &resident_after_sculpt));

    // 3. VDB 原子提交编辑与撤销：chunks 与 vdb 始终共享同一 Arc，且不污染旧快照。
    let v = WorldVoxel::new(ox + 3, oy + 18, oz + 3);
    let lp = LocalPos::from_world_voxel(v.x, v.y, v.z);
    let old_sample = resident_after_sculpt.get(lp.index());
    let new_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };
    let (_, undo) = streamer
        .commit_vdb_edits(&[(v, new_sample)])
        .expect("VDB 编辑必须成功");
    let resident_after_vdb_edit = Arc::clone(streamer.chunk(mixed_cc).unwrap());
    let vdb_after_vdb_edit = streamer.vdb().get_chunk_arc(mixed_cc).unwrap();
    assert!(Arc::ptr_eq(&resident_after_vdb_edit, &vdb_after_vdb_edit));
    assert!(!Arc::ptr_eq(
        &resident_after_sculpt,
        &resident_after_vdb_edit
    ));
    assert_eq!(resident_after_sculpt.get(lp.index()), old_sample);
    assert_eq!(resident_after_vdb_edit.get(lp.index()), new_sample);

    let snap_before_undo = Arc::clone(&resident_after_vdb_edit);
    let _ = streamer.apply_vdb_undo(undo).expect("VDB 撤销必须成功");
    let resident_after_undo = Arc::clone(streamer.chunk(mixed_cc).unwrap());
    let vdb_after_undo = streamer.vdb().get_chunk_arc(mixed_cc).unwrap();
    assert!(Arc::ptr_eq(&resident_after_undo, &vdb_after_undo));
    assert!(!Arc::ptr_eq(&snap_before_undo, &resident_after_undo));
    assert_eq!(snap_before_undo.get(lp.index()), new_sample);
    assert_eq!(resident_after_undo.get(lp.index()), old_sample);

    let stats_final = streamer.stats();
    assert_eq!(
        stats_final.uniform_chunks + stats_final.mixed_chunks,
        stats_final.loaded_chunks
    );
    let expected_bytes_final: usize = streamer
        .chunks()
        .values()
        .map(|c| c.memory_usage().total_bytes())
        .sum();
    assert_eq!(stats_final.total_chunk_bytes, expected_bytes_final);
}
