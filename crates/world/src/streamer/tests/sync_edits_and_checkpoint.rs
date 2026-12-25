use std::{fs, sync::Arc};

use mesher::SurfaceGeometry;
use voxel::{BlockId, ChunkCoord, ChunkData, LocalPos, VoxelSample, WorldVoxel};

use super::{
    super::{
        StreamerConfig, WorkerDone, WorldStreamer, delivery_key::DeliveryKey,
        scheduling::InFlightL0Mesh,
    },
    fixtures::{
        TempWorldDir, brick_id, m1_config, seed_corrupt_chunk_storage, view_params, wait_idle,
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
    let stale_edited = Arc::new(streamer.residency.vdb_get_chunk32(target_cc));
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
    let dir = TempWorldDir::new("checkpoint_retry");
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let brick = brick_id();
    let storage = Arc::new(
        WorldStorage::create_new(dir.path(), WorldMeta::with_seed(generator.config().seed))
            .unwrap(),
    );
    let mut streamer =
        WorldStreamer::with_storage(generator, m1_config(16, 0), Arc::clone(&storage));
    let v = [10, 28, 10];
    let cc = ChunkCoord::from_world_voxel(v[0], v[1], v[2]);
    assert_eq!(streamer.edit_block(v, brick).modified_voxels, 1);

    let barrier = dir.path().join("world.meta.tmp");
    fs::create_dir_all(&barrier).unwrap();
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
    assert!(streamer.last_save_error().is_some());
    assert_eq!(streamer.sample_voxel(v).unwrap().block, brick);

    fs::remove_dir(&barrier).unwrap();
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
    let storage = seed_corrupt_chunk_storage(dir.path(), generator, bad_cc, b"CORRUPT_VDCK_DATA");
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
