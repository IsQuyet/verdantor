use std::{
    io::Write,
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};

use redb::TableDefinition;
use voxel::{ChunkIndex, NaturalId};

use super::{
    codec::{
        PLAYER_FORMAT_VERSION, PLAYER_RECORD_HEADER_SIZE, PLAYER_RECORD_MAGIC, crc32, crc32_update,
    },
    meta::{META_FORMAT_VERSION, META_SIZE, write_initial_meta_exclusive_with, write_meta_atomic},
    redb_io::{META_TABLE, PLAYER_STATE_KEY, PLAYER_STATE_TABLE, read_existing_meta},
    *,
};
use crate::{
    BLOCK_AIR, ContentRegistry, StreamerConfig, TerrainConfig, TerrainGenerator, WorldEvent,
    WorldStreamer,
};

fn brick_id() -> voxel::BlockId {
    ContentRegistry::builtin_core()
        .block_id_by_name("core:brick")
        .expect("core:brick")
}

struct TempWorldDir {
    path: PathBuf,
}

impl TempWorldDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("verdantor_m4_1_{label}_{pid}_{id}"));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempWorldDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn test_streamer_config(unload_hysteresis: i64) -> StreamerConfig {
    StreamerConfig {
        max_in_flight_gen: 64,
        max_in_flight_mesh: 64,
        unload_hysteresis,
        max_lod: 0,
    }
}

#[test]
fn crc32_matches_ieee_standard_vector() {
    assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
}

#[test]
fn world_meta_round_trip_and_defaults() {
    let dir = TempWorldDir::new("meta");
    let custom_seed = 0xDEAD_BEEF_CAFE_BABE;
    let storage = WorldStorage::create_new(&dir.path, WorldMeta::with_seed(custom_seed))
        .expect("create new world");
    let initial = storage.meta();
    assert_eq!(initial.format_version, META_FORMAT_VERSION);
    assert_eq!(initial.seed, custom_seed);
    assert_eq!(initial.player_pos, WorldMeta::default().player_pos);
    assert_eq!(
        initial.player_yaw_pitch,
        WorldMeta::default().player_yaw_pitch
    );
    assert!(!initial.walk_mode);

    let updated = WorldMeta {
        format_version: META_FORMAT_VERSION,
        seed: custom_seed,
        player_pos: [-12.5, 42.25, 19.75],
        player_yaw_pitch: [1.35, -0.45],
        walk_mode: true,
        natural_palette: vec![(1, "core:grass".to_owned()), (3, "core:rock".to_owned())],
        block_palette: vec![(1, "core:brick".to_owned()), (4, "core:copper".to_owned())],
    };
    storage
        .save_meta(updated.clone())
        .expect("save updated meta");
    storage.flush_and_shutdown().expect("shutdown");

    // 重开时直接从已有 world.redb 恢复完整 world.meta（含 seed 与调色板）。
    let reopened = WorldStorage::open_existing(&dir.path).expect("reopen world");
    assert_eq!(reopened.meta(), updated);
    assert_eq!(WorldStorage::read_meta(&dir.path).unwrap(), updated);

    // 缺少 VDPL 调色板段的截断 41 字节 world.meta 必须拒绝解码。
    let encoded = updated.encode().unwrap();
    let err = WorldMeta::decode(&encoded[..META_SIZE]).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
}

#[test]
fn edits_persist_across_restart_with_matching_voxels_mesh_raycast_and_collision() {
    let dir = TempWorldDir::new("restart");
    let seed = TerrainConfig::default().seed;
    let generator = TerrainGenerator::new(TerrainConfig::default());

    let (edited_coords, snapshots, brick_voxel, carve_center, before_brick_dist, carved_dist) = {
        let storage = Arc::new(
            WorldStorage::create_new(&dir.path, WorldMeta::with_seed(seed))
                .expect("create storage"),
        );
        let mut streamer = WorldStreamer::with_storage(generator, test_streamer_config(1), storage);
        streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
        let mut events = Vec::new();
        streamer.wait_until_idle(&mut events);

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
        assert!(place_out.updated_meshes.iter().any(|(_, g)| !g.is_empty()));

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
        assert!(carve_out.updated_meshes.iter().any(|(_, g)| !g.is_empty()));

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
    let storage2 = Arc::new(WorldStorage::open_existing(&dir.path).expect("reopen storage"));
    assert!(storage2.saved_chunk_count() >= 1);
    assert_eq!(storage2.pending_dirty_count(), 0);

    let gen2 = TerrainGenerator::new(TerrainConfig {
        seed: storage2.meta().seed,
        ..TerrainConfig::default()
    });
    let mut streamer2 = WorldStreamer::with_storage(gen2, test_streamer_config(1), storage2);
    streamer2.update_focus(ChunkCoord::new(0, 0, 0), 1);
    let mut events2 = Vec::new();
    streamer2.wait_until_idle(&mut events2);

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
    let storage = Arc::new(
        WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed)).unwrap(),
    );
    let mut streamer =
        WorldStreamer::with_storage(generator, test_streamer_config(0), Arc::clone(&storage));

    streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
    let mut events = Vec::new();
    streamer.wait_until_idle(&mut events);

    let hit = streamer
        .collider()
        .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
        .unwrap();
    let target = hit.place_voxel;
    let target_chunk = ChunkCoord::from_world_voxel(target[0], target[1], target[2]);
    streamer.edit_block(target, brick_id());
    streamer.update_focus(ChunkCoord::new(60, 0, 0), 1);
    streamer.wait_until_idle(&mut events);
    assert!(streamer.chunk(target_chunk).is_none());

    streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
    streamer.wait_until_idle(&mut events);
    let reloaded_fast = streamer.chunk(target_chunk).expect("快速移回后应重载");
    assert_eq!(
        reloaded_fast
            .get(voxel::LocalPos::from_world_voxel(target[0], target[1], target[2]).index())
            .block,
        brick_id()
    );

    // 2. 拆除后改放新砖并强制刷盘，再卸载重载（走 world.redb 磁盘索引路径）。
    streamer.edit_block(target, BLOCK_AIR);
    let second = [target[0], target[1] + 1, target[2]];
    streamer.edit_block(second, brick_id());
    streamer.flush_storage().expect("显式刷盘");

    streamer.update_focus(ChunkCoord::new(-60, 0, 0), 1);
    streamer.wait_until_idle(&mut events);
    assert!(streamer.chunk(target_chunk).is_none());

    streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
    streamer.wait_until_idle(&mut events);
    let reloaded_disk = streamer.chunk(target_chunk).expect("刷盘卸载后应重载");
    assert_eq!(
        reloaded_disk
            .get(voxel::LocalPos::from_world_voxel(target[0], target[1], target[2]).index())
            .block,
        BLOCK_AIR
    );
    assert_eq!(
        reloaded_disk
            .get(voxel::LocalPos::from_world_voxel(second[0], second[1], second[2]).index())
            .block,
        brick_id()
    );
}

#[test]
fn corrupted_redb_and_legacy_chunks_log_open_fail_without_truncating() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let coord = ChunkCoord::new(0, 0, 0);
    let chunk = Arc::new(generator.generate_chunk(coord));

    // 1. 建立合法 world.redb 后注入 0 字节、截断与页内字节翻转损坏，必须明确报错且绝不截断/清空原文件。
    let dir_corrupt = TempWorldDir::new("corrupt_redb");
    {
        let storage = WorldStorage::create_new(
            &dir_corrupt.path,
            WorldMeta::with_seed(generator.config().seed),
        )
        .unwrap();
        storage.mark_dirty(coord, Arc::clone(&chunk));
        storage.flush_and_shutdown().unwrap();
    }
    let db_path = dir_corrupt.path.join(REDB_FILE);
    let mut original_bytes = fs::read(&db_path).unwrap();
    assert!(original_bytes.len() > 4096);

    // 1a. 损坏数据库头魔数/校验区，触发打开失败且绝不截断/改写原文件。
    original_bytes[0] ^= 0xFF;
    original_bytes[16] ^= 0xFF;
    fs::write(&db_path, &original_bytes).unwrap();
    let before_len = fs::metadata(&db_path).unwrap().len();
    let err = WorldStorage::open_existing(&dir_corrupt.path)
        .err()
        .expect("corrupted world.redb must fail open");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    assert_eq!(fs::read(&db_path).unwrap(), original_bytes);
    assert_eq!(fs::metadata(&db_path).unwrap().len(), before_len);

    // 1b. 恢复头部但翻转 B-Tree 数据页（VDCK 载荷页），同样必须被打开期完整性校验拦截。
    original_bytes[0] ^= 0xFF;
    original_bytes[16] ^= 0xFF;
    let data_off = original_bytes
        .windows(4)
        .position(|w| w == b"VDCK")
        .expect("live chunk_diffs page present in world.redb");
    original_bytes[data_off + 1] ^= 0xFF;
    fs::write(&db_path, &original_bytes).unwrap();
    let page_err = WorldStorage::open_existing(&dir_corrupt.path)
        .err()
        .expect("corrupted B-Tree page in world.redb must fail open");
    assert_eq!(page_err.kind(), io::ErrorKind::InvalidData);
    assert_eq!(fs::read(&db_path).unwrap(), original_bytes);

    // 1b. 截断为非空垃圾前缀，绝不静默截断或覆盖重建。
    let truncated = b"GARBAGE_CORRUPTED_REDB_PREFIX".to_vec();
    fs::write(&db_path, &truncated).unwrap();
    assert!(WorldStorage::open_existing(&dir_corrupt.path).is_err());
    assert_eq!(fs::read(&db_path).unwrap(), truncated);

    // 1c. 0 字节损坏文件，绝不静默重建空库。
    fs::write(&db_path, b"").unwrap();
    let empty_err = WorldStorage::open_existing(&dir_corrupt.path)
        .err()
        .expect("0-byte world.redb must fail open");
    assert_eq!(empty_err.kind(), io::ErrorKind::InvalidData);
    assert_eq!(fs::metadata(&db_path).unwrap().len(), 0);

    // 2. 仅有旧版 chunks.log 而无 world.redb 的目录必须拒绝打开且不破坏原文件。
    let dir_legacy = TempWorldDir::new("legacy_log");
    write_meta_atomic(&dir_legacy.path, &WorldMeta::with_seed(42)).unwrap();
    let legacy_bytes = b"VDRC_LEGACY_PAYLOAD".to_vec();
    fs::write(dir_legacy.path.join(LEGACY_LOG_FILE), &legacy_bytes).unwrap();
    let legacy_err = WorldStorage::open_existing(&dir_legacy.path)
        .err()
        .expect("legacy chunks.log without world.redb must fail");
    assert_eq!(legacy_err.kind(), io::ErrorKind::InvalidData);
    assert!(!dir_legacy.path.join(REDB_FILE).exists());
    assert_eq!(
        fs::read(dir_legacy.path.join(LEGACY_LOG_FILE)).unwrap(),
        legacy_bytes
    );
    assert!(inspect_world_storage(&dir_legacy.path).is_err());
}

#[test]
fn corrupt_chunk_record_isolates_as_faulted_prevents_overwrite_and_reports_inspection() {
    let dir = TempWorldDir::new("faulted_chunk");
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let good_coord = ChunkCoord::new(0, 0, 0);
    let bad_coord = ChunkCoord::new(1, 0, 0);
    let good_chunk = Arc::new(generator.generate_chunk(good_coord));
    let bad_chunk = Arc::new(generator.generate_chunk(bad_coord));

    {
        let storage =
            WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed))
                .unwrap();
        storage.mark_dirty(good_coord, Arc::clone(&good_chunk));
        storage.mark_dirty(bad_coord, Arc::clone(&bad_chunk));
        storage.flush_and_shutdown().unwrap();
    }

    // 通过 redb 事务向 bad_coord 写入损坏的载荷字节（模拟记录级损坏而 B-Tree 页合法）。
    let corrupt_payload = b"VDCK_CORRUPT_CHUNK_RECORD".to_vec();
    {
        let db = Database::open(dir.path.join(REDB_FILE)).unwrap();
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(CHUNK_DIFFS_TABLE).unwrap();
            table
                .insert(&encode_chunk_key(bad_coord), corrupt_payload.as_slice())
                .unwrap();
        }
        txn.commit().unwrap();
    }

    // 只读检查必须在未修改文件的前提下准确汇总元数据、条数与故障区块坐标。
    let db_len_before = fs::metadata(dir.path.join(REDB_FILE)).unwrap().len();
    let inspection = inspect_world_storage(&dir.path).expect("inspect valid redb container");
    assert_eq!(inspection.db_bytes, db_len_before);
    assert_eq!(inspection.meta_entries, 2);
    assert_eq!(inspection.player_state_entries, 1);
    assert!(inspection.valid_player_state);
    assert_eq!(inspection.chunk_diff_entries, 2);
    assert_eq!(inspection.valid_chunk_diffs, 1);
    assert_eq!(inspection.corrupt_chunks.len(), 1);
    assert_eq!(inspection.corrupt_chunks[0].coord, bad_coord);
    assert!(!inspection.anomalies.is_empty());

    // 运行期读盘故障块必须报错、进入 Faulted 态、且后续编辑/mark_dirty 绝不覆写损坏记录。
    {
        let storage = WorldStorage::open_existing(&dir.path).unwrap();
        assert!(storage.load_chunk(good_coord).unwrap().is_some());
        let err = storage
            .load_chunk(bad_coord)
            .expect_err("corrupt chunk payload must fail load_chunk");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(storage.is_chunk_faulted(bad_coord));
        assert_eq!(storage.stats().faulted_chunks, 1);
        assert_eq!(storage.faulted_chunks().len(), 1);

        // 尝试覆写已知故障块必须被整批拒绝并返回错误，绝不覆盖原记录。
        storage.mark_dirty(bad_coord, Arc::clone(&good_chunk));
        assert_eq!(
            storage.flush().unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(storage.pending_dirty_count(), 0);
        assert!(storage.load_chunk(bad_coord).is_err());
        storage.flush_and_shutdown().unwrap();
    }

    // 验证数据库内 bad_coord 原始损坏记录未被覆写。
    let db = Database::open(dir.path.join(REDB_FILE)).unwrap();
    let rtxn = db.begin_read().unwrap();
    let table = rtxn.open_table(CHUNK_DIFFS_TABLE).unwrap();
    let raw = table
        .get(&encode_chunk_key(bad_coord))
        .unwrap()
        .unwrap()
        .value()
        .to_vec();
    assert_eq!(raw, corrupt_payload);
}

#[test]
fn multi_round_write_reopen_compact_and_inspect_roundtrip() {
    let dir = TempWorldDir::new("compact");
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let storage =
        WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed)).unwrap();

    let c1 = ChunkCoord::new(1, 0, -1);
    let c2 = ChunkCoord::new(0, 0, 0);
    let mut latest_c1 = generator.generate_chunk(c1);
    let chunk_c2 = Arc::new(generator.generate_chunk(c2));
    storage.mark_dirty(c2, Arc::clone(&chunk_c2));

    for step in 0..16_u16 {
        let mut edit = latest_c1.edit();
        let idx = ChunkIndex::from_coords((step % 32) as u8, 16, 16).unwrap();
        edit.set_block(idx, voxel::BlockId(step + 1));
        latest_c1 = edit.finish();
        storage.mark_dirty(c1, Arc::new(latest_c1.clone()));
        storage.flush().unwrap();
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

    let disk_inspect = inspect_world_storage(&dir.path).expect("disk inspect");
    assert_eq!(disk_inspect.chunk_diff_entries, 2);
    assert_eq!(disk_inspect.valid_chunk_diffs, 2);
    assert!(disk_inspect.anomalies.is_empty());

    let reopened = WorldStorage::open_existing(&dir.path).unwrap();
    assert_eq!(reopened.saved_chunk_count(), 2);
    let loaded_c1 = reopened.load_chunk(c1).unwrap().unwrap();
    let loaded_c2 = reopened.load_chunk(c2).unwrap().unwrap();
    for i in ChunkIndex::all() {
        assert_eq!(loaded_c1.get(i), latest_c1.get(i));
        assert_eq!(loaded_c2.get(i), chunk_c2.get(i));
    }
}

#[test]
fn shutdown_without_flush_discards_pending_chunks_without_writing() {
    let dir = TempWorldDir::new("discard_pending");
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let coord = ChunkCoord::new(0, 0, 0);
    let mut edited = generator.generate_chunk(coord);
    {
        let mut edit = edited.edit();
        edit.set_block(ChunkIndex::from_coords(4, 10, 4).unwrap(), brick_id());
        edited = edit.finish();
    }

    {
        let storage =
            WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed))
                .unwrap();
        {
            // Queue a pending chunk without notifying the writer so it stays pending
            // deterministically until `shutdown_without_flush()` runs.
            let mut state = storage.shared.lock().unwrap();
            state.next_seq += 1;
            let seq = state.next_seq;
            state.published_seq = seq;
            state.pending.push_back(PendingBatch {
                seq,
                owner_tx: None,
                chunks: vec![(coord, Arc::new(edited))],
            });
        }
        assert_eq!(storage.pending_dirty_count(), 1);
        storage.shutdown_without_flush();
        assert_eq!(storage.pending_dirty_count(), 0);
        // Subsequent Drop (`flush_and_shutdown`) must be a clean no-op.
    }

    let reopened = WorldStorage::open_existing(&dir.path).unwrap();
    assert_eq!(reopened.saved_chunk_count(), 0);
    assert!(reopened.load_chunk(coord).unwrap().is_none());
    reopened.flush_and_shutdown().unwrap();
}

#[test]
fn db_meta_overrides_stale_or_corrupt_sidecar_and_schema_rejects_foreign_db_without_touching_tmp() {
    // 1. db_meta 权威性：篡改或删除旁侧 world.meta 后重开，必须以 world.redb 为准并刷新 world.meta。
    let dir_auth = TempWorldDir::new("db_meta_authority");
    let authoritative = WorldMeta {
        format_version: META_FORMAT_VERSION,
        seed: 0xCAFE_BABE_1234_5678,
        player_pos: [21.5, 48.0, -9.25],
        player_yaw_pitch: [0.95, -0.15],
        walk_mode: true,
        natural_palette: vec![(1, "core:grass".to_owned())],
        block_palette: vec![(1, "core:brick".to_owned())],
    };
    {
        let storage = WorldStorage::create_new(&dir_auth.path, WorldMeta::with_seed(1)).unwrap();
        storage.save_meta(authoritative.clone()).unwrap();
        storage.flush_and_shutdown().unwrap();
    }
    // 写入过时旧副本覆盖旁侧 world.meta。
    write_meta_atomic(&dir_auth.path, &WorldMeta::with_seed(999)).unwrap();
    {
        let reopened = WorldStorage::open_existing(&dir_auth.path).unwrap();
        assert_eq!(reopened.meta(), authoritative);
        assert_eq!(
            WorldStorage::read_meta(&dir_auth.path).unwrap(),
            authoritative
        );
        reopened.flush_and_shutdown().unwrap();
    }
    // 损坏旁侧 world.meta 字节后重开，同样由权威 db_meta 自动修复旁侧文件。
    fs::write(dir_auth.path.join(META_FILE), b"TAMPERED_META").unwrap();
    let reopened2 = WorldStorage::open_existing(&dir_auth.path).unwrap();
    assert_eq!(reopened2.meta(), authoritative);
    assert_eq!(
        WorldStorage::read_meta(&dir_auth.path).unwrap(),
        authoritative
    );
    reopened2.flush_and_shutdown().unwrap();

    // 2. 异构/缺表 world.redb 必须直接拒开（绝不补表），且拒开旧档/异构库前不得删除 world.meta.tmp。
    let dir_foreign = TempWorldDir::new("foreign_redb");
    {
        const FOREIGN_TABLE: TableDefinition<'_, &str, &str> =
            TableDefinition::new("foreign_table");
        let db = Database::create(dir_foreign.path.join(REDB_FILE)).unwrap();
        let txn = db.begin_write().unwrap();
        {
            let mut t = txn.open_table(FOREIGN_TABLE).unwrap();
            t.insert("k", "v").unwrap();
        }
        txn.commit().unwrap();
    }
    write_meta_atomic(&dir_foreign.path, &WorldMeta::with_seed(77)).unwrap();
    let tmp_sentinel = dir_foreign.path.join(META_TMP_FILE);
    fs::write(&tmp_sentinel, b"KEEP_TMP_ON_REJECT").unwrap();
    let foreign_bytes_before = fs::read(dir_foreign.path.join(REDB_FILE)).unwrap();
    let foreign_err = WorldStorage::open_existing(&dir_foreign.path)
        .err()
        .expect("missing tables in world.redb must be rejected");
    assert_eq!(foreign_err.kind(), io::ErrorKind::InvalidData);
    assert!(tmp_sentinel.exists(), "拒开异构库前不得清理 world.meta.tmp");
    assert_eq!(
        fs::read(dir_foreign.path.join(REDB_FILE)).unwrap(),
        foreign_bytes_before,
        "只读预校验拒开异构库后原文件字节必须 100% 不变"
    );
    let ro = ReadOnlyDatabase::open(dir_foreign.path.join(REDB_FILE)).unwrap();
    let rtxn = ro.begin_read().unwrap();
    assert!(matches!(
        rtxn.open_table(META_TABLE),
        Err(redb::TableError::TableDoesNotExist(_))
    ));
    drop(rtxn);
    ro.close().unwrap();

    let dir_legacy = TempWorldDir::new("legacy_keep_tmp");
    fs::write(dir_legacy.path.join(LEGACY_LOG_FILE), b"VDRC").unwrap();
    let legacy_tmp = dir_legacy.path.join(META_TMP_FILE);
    fs::write(&legacy_tmp, b"KEEP_LEGACY_TMP").unwrap();
    assert!(WorldStorage::open_existing(&dir_legacy.path).is_err());
    assert!(
        legacy_tmp.exists(),
        "拒开旧版 chunks.log 前不得清理 world.meta.tmp"
    );
}

#[test]
fn previous_io_write_failure_recovers_on_retry_for_flush_and_save_meta() {
    #[derive(Debug)]
    struct ToggleableWriteBackend {
        inner: redb::backends::FileBackend,
        fail_writes: Arc<AtomicBool>,
    }

    impl StorageBackend for ToggleableWriteBackend {
        fn len(&self) -> Result<u64, redb::BackendError> {
            self.inner.len()
        }
        fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), redb::BackendError> {
            self.inner.read(offset, out)
        }
        fn set_len(&self, len: u64) -> Result<(), redb::BackendError> {
            if self.fail_writes.load(Ordering::Acquire) {
                return Err(redb::BackendError::Io(io::Error::other(
                    "injected set_len fault",
                )));
            }
            self.inner.set_len(len)
        }
        fn sync_data(&self) -> Result<(), redb::BackendError> {
            if self.fail_writes.load(Ordering::Acquire) {
                return Err(redb::BackendError::Io(io::Error::other(
                    "injected sync fault",
                )));
            }
            self.inner.sync_data()
        }
        fn write(&self, offset: u64, data: &[u8]) -> Result<(), redb::BackendError> {
            if self.fail_writes.load(Ordering::Acquire) {
                return Err(redb::BackendError::Io(io::Error::other(
                    "injected write fault",
                )));
            }
            self.inner.write(offset, data)
        }
    }

    let generator = TerrainGenerator::new(TerrainConfig::default());

    // Phase 1: save_meta 遭遇底层写 I/O 错误后不得污染 world.meta，解除故障重试可恢复落盘。
    let dir_meta = TempWorldDir::new("previous_io_meta");
    let fail_meta = Arc::new(AtomicBool::new(false));
    let meta_file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(dir_meta.path.join(REDB_FILE))
        .unwrap();
    let meta_backend = ToggleableWriteBackend {
        inner: redb::backends::FileBackend::new(meta_file),
        fail_writes: Arc::clone(&fail_meta),
    };
    let storage_meta = WorldStorage::create_with_backend(
        &dir_meta.path,
        WorldMeta::with_seed(generator.config().seed),
        meta_backend,
    )
    .unwrap();

    fail_meta.store(true, Ordering::Release);
    let new_meta = WorldMeta {
        player_pos: [99.5, 33.0, -44.5],
        walk_mode: true,
        ..storage_meta.meta()
    };
    assert!(storage_meta.save_meta(new_meta.clone()).is_err());
    assert_ne!(WorldStorage::read_meta(&dir_meta.path).unwrap(), new_meta);

    fail_meta.store(false, Ordering::Release);
    storage_meta.save_meta(new_meta.clone()).unwrap();
    storage_meta.flush_and_shutdown().unwrap();

    let reopened_meta = WorldStorage::open_existing(&dir_meta.path).unwrap();
    assert_eq!(reopened_meta.meta(), new_meta);
    assert_eq!(WorldStorage::read_meta(&dir_meta.path).unwrap(), new_meta);
    reopened_meta.flush_and_shutdown().unwrap();

    // Phase 2: flush 遭遇底层写 I/O 错误使 redb 进入 PreviousIo 锁存，解除故障重试可重开句柄并无损落盘。
    let dir_flush = TempWorldDir::new("previous_io_flush");
    let fail_flush = Arc::new(AtomicBool::new(false));
    let flush_file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(dir_flush.path.join(REDB_FILE))
        .unwrap();
    let flush_backend = ToggleableWriteBackend {
        inner: redb::backends::FileBackend::new(flush_file),
        fail_writes: Arc::clone(&fail_flush),
    };
    let storage_flush = WorldStorage::create_with_backend(
        &dir_flush.path,
        WorldMeta::with_seed(generator.config().seed),
        flush_backend,
    )
    .unwrap();

    let c_ok = ChunkCoord::new(0, 0, 0);
    let c_retry = ChunkCoord::new(1, 0, 0);
    let chunk_ok = Arc::new(generator.generate_chunk(c_ok));
    let mut chunk_retry = generator.generate_chunk(c_retry);
    {
        let mut e = chunk_retry.edit();
        e.set_block(ChunkIndex::from_coords(3, 5, 3).unwrap(), brick_id());
        chunk_retry = e.finish();
    }
    let chunk_retry = Arc::new(chunk_retry);

    storage_flush.mark_dirty(c_ok, Arc::clone(&chunk_ok));
    storage_flush.flush().unwrap();

    fail_flush.store(true, Ordering::Release);
    storage_flush.mark_dirty(c_retry, Arc::clone(&chunk_retry));
    assert!(storage_flush.flush().is_err());

    fail_flush.store(false, Ordering::Release);
    storage_flush.flush().unwrap();
    storage_flush.flush_and_shutdown().unwrap();

    let reopened_flush = WorldStorage::open_existing(&dir_flush.path).unwrap();
    assert!(reopened_flush.load_chunk(c_ok).unwrap().is_some());
    let loaded_retry = reopened_flush.load_chunk(c_retry).unwrap().unwrap();
    assert_eq!(
        loaded_retry
            .get(ChunkIndex::from_coords(3, 5, 3).unwrap())
            .block,
        brick_id()
    );
    reopened_flush.flush_and_shutdown().unwrap();
}

#[test]
fn public_mark_dirty_on_unread_corrupt_chunk_preserves_record_and_never_stalls_shutdown() {
    let dir = TempWorldDir::new("unread_corrupt_mark_dirty");
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let bad_coord = ChunkCoord::new(2, 0, -1);
    let good_chunk = Arc::new(generator.generate_chunk(ChunkCoord::new(0, 0, 0)));

    {
        let storage =
            WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed))
                .unwrap();
        storage.mark_dirty(bad_coord, Arc::clone(&good_chunk));
        storage.flush_and_shutdown().unwrap();
    }
    let corrupt_payload = b"VDCK_UNREAD_CORRUPT_SENTINEL".to_vec();
    inject_corrupt_chunk_record_for_test(&dir.path, bad_coord, &corrupt_payload);

    // 重开后不先调用 load_chunk(bad_coord)，直接公开 mark_dirty 尝试覆写。
    {
        let storage = WorldStorage::open_existing(&dir.path).unwrap();
        assert!(!storage.is_chunk_faulted(bad_coord));
        storage.mark_dirty(bad_coord, Arc::clone(&good_chunk));
        let flush_err = storage
            .flush()
            .expect_err("overwriting unread corrupt chunk must fail flush");
        assert_eq!(flush_err.kind(), io::ErrorKind::InvalidData);
        assert!(storage.is_chunk_faulted(bad_coord));
        assert_eq!(
            storage.pending_dirty_count(),
            0,
            "被拒绝的故障条目必须从 pending 清除，避免卡死 shutdown"
        );
        storage.flush_and_shutdown().unwrap();
    }

    // 磁盘原始损坏记录必须 100% 未被覆写。
    let db = Database::open(dir.path.join(REDB_FILE)).unwrap();
    let rtxn = db.begin_read().unwrap();
    let table = rtxn.open_table(CHUNK_DIFFS_TABLE).unwrap();
    assert_eq!(
        table
            .get(&encode_chunk_key(bad_coord))
            .unwrap()
            .unwrap()
            .value(),
        corrupt_payload.as_slice()
    );
}

#[test]
fn uncached_cold_first_read_latency_after_reopen_stays_sub_millisecond() {
    let dir = TempWorldDir::new("uncached_cold_read");
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let coords: Vec<ChunkCoord> = (0..32).map(|i| ChunkCoord::new(i % 8, 0, i / 8)).collect();
    {
        let storage =
            WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed))
                .unwrap();
        let batch: Vec<_> = coords
            .iter()
            .map(|&c| (c, Arc::new(generator.generate_chunk(c))))
            .collect();
        storage.mark_dirty_batch(&batch);
        storage.flush_and_shutdown().unwrap();
    }

    let mut samples_us = Vec::with_capacity(8);
    for (trial, &coord) in coords.iter().take(8).enumerate() {
        let storage = WorldStorage::open_existing(&dir.path).unwrap();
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
fn mark_dirty_batch_rejects_mixed_good_known_faulted_and_unread_corrupt_atomically() {
    let dir = TempWorldDir::new("batch_atomicity_mixed");
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let known_bad = ChunkCoord::new(1, 0, 0);
    let unread_bad = ChunkCoord::new(2, 0, 0);
    let good_a = ChunkCoord::new(3, 0, 0);
    let good_b = ChunkCoord::new(4, 0, 0);

    let template = Arc::new(generator.generate_chunk(ChunkCoord::new(0, 0, 0)));
    {
        let storage =
            WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed))
                .unwrap();
        storage.mark_dirty_batch(&[
            (known_bad, Arc::clone(&template)),
            (unread_bad, Arc::clone(&template)),
        ]);
        storage.flush_and_shutdown().unwrap();
    }
    let corrupt_known = b"VDCK_BATCH_KNOWN_BAD".to_vec();
    let corrupt_unread = b"VDCK_BATCH_UNREAD_BAD".to_vec();
    inject_corrupt_chunk_record_for_test(&dir.path, known_bad, &corrupt_known);
    inject_corrupt_chunk_record_for_test(&dir.path, unread_bad, &corrupt_unread);

    let storage = WorldStorage::open_existing(&dir.path).unwrap();
    assert!(storage.load_chunk(known_bad).is_err());

    // 1. 混合 [好块 + 已知坏块]：mark_dirty_batch 整批拒绝，不拆单写入好块。
    let seq_before = storage.flushed_seq();
    storage.mark_dirty_batch(&[
        (good_a, Arc::clone(&template)),
        (known_bad, Arc::clone(&template)),
    ]);
    assert_eq!(storage.pending_dirty_count(), 0);
    assert_eq!(storage.flushed_seq(), seq_before);
    assert_eq!(
        storage.flush().unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
    assert!(storage.load_chunk(good_a).unwrap().is_none());

    // 2. 混合 [好块 + 未读坏块]：flush_batch 同批原子拒绝，好块不得半截落盘。
    storage.mark_dirty_batch(&[
        (good_b, Arc::clone(&template)),
        (unread_bad, Arc::clone(&template)),
    ]);
    assert_eq!(
        storage.flush().unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
    assert!(storage.is_chunk_faulted(unread_bad));
    assert_eq!(storage.pending_dirty_count(), 0);
    assert!(storage.load_chunk(good_b).unwrap().is_none());
    storage.flush_and_shutdown().unwrap();
}

#[test]
fn reopen_db_rejects_swapped_foreign_db_without_pollution_and_marks_known_chunk_faulted() {
    #[derive(Debug)]
    struct ToggleableInMemoryBackend {
        inner: redb::backends::InMemoryBackend,
        fail_writes: Arc<AtomicBool>,
    }
    impl StorageBackend for ToggleableInMemoryBackend {
        fn len(&self) -> Result<u64, redb::BackendError> {
            self.inner.len()
        }
        fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), redb::BackendError> {
            self.inner.read(offset, out)
        }
        fn set_len(&self, len: u64) -> Result<(), redb::BackendError> {
            if self.fail_writes.load(Ordering::Acquire) {
                return Err(redb::BackendError::Io(io::Error::other("injected fault")));
            }
            self.inner.set_len(len)
        }
        fn sync_data(&self) -> Result<(), redb::BackendError> {
            if self.fail_writes.load(Ordering::Acquire) {
                return Err(redb::BackendError::Io(io::Error::other("injected fault")));
            }
            self.inner.sync_data()
        }
        fn write(&self, offset: u64, data: &[u8]) -> Result<(), redb::BackendError> {
            if self.fail_writes.load(Ordering::Acquire) {
                return Err(redb::BackendError::Io(io::Error::other("injected fault")));
            }
            self.inner.write(offset, data)
        }
    }

    const FOREIGN_TABLE: TableDefinition<'_, &str, &str> = TableDefinition::new("foreign_sentinel");
    let dir = TempWorldDir::new("reopen_foreign_guard");
    let fail_writes = Arc::new(AtomicBool::new(false));
    let backend = ToggleableInMemoryBackend {
        inner: redb::backends::InMemoryBackend::new(),
        fail_writes: Arc::clone(&fail_writes),
    };
    let storage =
        WorldStorage::create_with_backend(&dir.path, WorldMeta::with_seed(42), backend).unwrap();
    let known_coord = ChunkCoord::new(0, 0, 0);
    let chunk =
        Arc::new(TerrainGenerator::new(TerrainConfig::default()).generate_chunk(known_coord));
    storage.mark_dirty(known_coord, chunk);
    storage.flush().unwrap();

    // 在目标路径放置异构 redb 数据库，并触发底层写错使 storage 进入 needs_reopen。
    {
        let fdb = Database::create(dir.path.join(REDB_FILE)).unwrap();
        let txn = fdb.begin_write().unwrap();
        txn.open_table(FOREIGN_TABLE)
            .unwrap()
            .insert("sentinel", "clean")
            .unwrap();
        txn.commit().unwrap();
    }
    let foreign_bytes = fs::read(dir.path.join(REDB_FILE)).unwrap();

    fail_writes.store(true, Ordering::Release);
    assert!(
        storage
            .save_meta(WorldMeta {
                walk_mode: true,
                ..storage.meta()
            })
            .is_err()
    );

    // 重试时必须因严格验表而拒绝异构库，既不污染异构库也不对 known_coord 静默返回 Ok(None)。
    assert_eq!(
        storage.load_chunk(known_coord).unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
    assert!(storage.is_chunk_faulted(known_coord));
    let dirty_other = ChunkCoord::new(1, 0, 0);
    storage.mark_dirty(
        dirty_other,
        Arc::new(TerrainGenerator::new(TerrainConfig::default()).generate_chunk(dirty_other)),
    );
    assert_eq!(
        storage.flush().unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
    assert_eq!(
        storage
            .save_meta(WorldMeta {
                walk_mode: true,
                ..storage.meta()
            })
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidData
    );
    assert_eq!(
        fs::read(dir.path.join(REDB_FILE)).unwrap(),
        foreign_bytes,
        "重开校验失败后绝不得向异构库建表或修改任何字节"
    );
    storage.shutdown_without_flush();
}

#[test]
fn fifo_overlapping_batches_preserve_prior_good_and_reject_faulted_chains() {
    let dir = TempWorldDir::new("fifo_overlapping_batches");
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let coord_a = ChunkCoord::new(0, 0, 0);
    let coord_b = ChunkCoord::new(1, 0, 0);
    let coord_c_bad = ChunkCoord::new(2, 0, 0);
    let coord_d_good = ChunkCoord::new(3, 0, 0);
    let coord_e_bad = ChunkCoord::new(4, 0, 0);

    let template = generator.generate_chunk(coord_a);
    let make_edited = |block: voxel::BlockId| {
        let mut e = template.edit();
        e.set_block(ChunkIndex::from_coords(1, 2, 3).unwrap(), block);
        Arc::new(e.finish())
    };
    let chunk_a = make_edited(voxel::BlockId(11));
    let chunk_b1 = make_edited(voxel::BlockId(21));
    let chunk_b2 = make_edited(voxel::BlockId(22));
    let chunk_d = make_edited(voxel::BlockId(41));

    {
        let storage =
            WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed))
                .unwrap();
        storage.mark_dirty_batch(&[
            (coord_c_bad, Arc::new(template.clone())),
            (coord_e_bad, Arc::new(template)),
        ]);
        storage.flush_and_shutdown().unwrap();
    }
    inject_corrupt_chunk_record_for_test(&dir.path, coord_c_bad, b"VDCK_FIFO_BAD_C");
    inject_corrupt_chunk_record_for_test(&dir.path, coord_e_bad, b"VDCK_FIFO_BAD_E");

    let storage = WorldStorage::open_existing(&dir.path).unwrap();
    // 1. 先入正常批 [A, B1]，紧接着同一合并窗口入重叠坏批 [B2, 未读坏 C]：A 与 B1 完整落盘，B2 与 C 整批拒绝。
    storage.mark_dirty_batch(&[
        (coord_a, Arc::clone(&chunk_a)),
        (coord_b, Arc::clone(&chunk_b1)),
    ]);
    storage.mark_dirty_batch(&[
        (coord_b, Arc::clone(&chunk_b2)),
        (coord_c_bad, Arc::clone(&chunk_b2)),
    ]);
    assert_eq!(
        storage.flush().unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
    assert!(storage.is_chunk_faulted(coord_c_bad));
    let saved_b = storage.load_chunk(coord_b).unwrap().unwrap();
    assert_eq!(
        saved_b.get(ChunkIndex::from_coords(1, 2, 3).unwrap()).block,
        voxel::BlockId(21)
    );
    assert!(storage.load_chunk(coord_a).unwrap().is_some());

    // 2. 先入坏批 [D, 未读坏 E]，再单入仅含未读坏 [E]：两批均被拒绝，D 绝不落盘。
    storage.mark_dirty_batch(&[
        (coord_d_good, Arc::clone(&chunk_d)),
        (coord_e_bad, Arc::clone(&chunk_d)),
    ]);
    storage.mark_dirty(coord_e_bad, Arc::clone(&chunk_d));
    assert_eq!(
        storage.flush().unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
    assert!(storage.is_chunk_faulted(coord_e_bad));
    assert!(storage.load_chunk(coord_d_good).unwrap().is_none());
    assert_eq!(storage.pending_dirty_count(), 0);
    storage.flush_and_shutdown().unwrap();
}

#[test]
fn reopen_db_rejects_same_seed_different_instance_archive() {
    #[derive(Debug)]
    struct ToggleableInMemory {
        inner: redb::backends::InMemoryBackend,
        fail_writes: Arc<AtomicBool>,
    }
    impl StorageBackend for ToggleableInMemory {
        fn len(&self) -> Result<u64, redb::BackendError> {
            self.inner.len()
        }
        fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), redb::BackendError> {
            self.inner.read(offset, out)
        }
        fn set_len(&self, len: u64) -> Result<(), redb::BackendError> {
            if self.fail_writes.load(Ordering::Acquire) {
                return Err(redb::BackendError::Io(io::Error::other("injected fault")));
            }
            self.inner.set_len(len)
        }
        fn sync_data(&self) -> Result<(), redb::BackendError> {
            if self.fail_writes.load(Ordering::Acquire) {
                return Err(redb::BackendError::Io(io::Error::other("injected fault")));
            }
            self.inner.sync_data()
        }
        fn write(&self, offset: u64, data: &[u8]) -> Result<(), redb::BackendError> {
            if self.fail_writes.load(Ordering::Acquire) {
                return Err(redb::BackendError::Io(io::Error::other("injected fault")));
            }
            self.inner.write(offset, data)
        }
    }

    const SAME_SEED: u64 = 4242;
    let dir = TempWorldDir::new("same_seed_other_instance");
    let dir_other = TempWorldDir::new("other_instance_same_seed");

    // 创建同种子的另一份独立世界存档。
    {
        let other =
            WorldStorage::create_new(&dir_other.path, WorldMeta::with_seed(SAME_SEED)).unwrap();
        other.flush_and_shutdown().unwrap();
    }

    let fail_writes = Arc::new(AtomicBool::new(false));
    let backend = ToggleableInMemory {
        inner: redb::backends::InMemoryBackend::new(),
        fail_writes: Arc::clone(&fail_writes),
    };
    let storage =
        WorldStorage::create_with_backend(&dir.path, WorldMeta::with_seed(SAME_SEED), backend)
            .unwrap();
    let coord = ChunkCoord::new(0, 0, 0);
    let chunk = Arc::new(TerrainGenerator::new(TerrainConfig::default()).generate_chunk(coord));
    storage.mark_dirty(coord, chunk);
    storage.flush().unwrap();

    // 在目标路径替换成同种子的另一份 world.redb，并触发 I/O 失败进入 needs_reopen。
    fs::copy(dir_other.path.join(REDB_FILE), dir.path.join(REDB_FILE)).unwrap();
    let swapped_bytes = fs::read(dir.path.join(REDB_FILE)).unwrap();
    fail_writes.store(true, Ordering::Release);
    assert!(
        storage
            .save_meta(WorldMeta {
                walk_mode: true,
                ..storage.meta()
            })
            .is_err()
    );

    assert_eq!(
        storage.load_chunk(coord).unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
    assert!(storage.is_chunk_faulted(coord));
    assert_eq!(
        storage
            .save_meta(WorldMeta {
                walk_mode: true,
                ..storage.meta()
            })
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidData
    );
    assert_eq!(fs::read(dir.path.join(REDB_FILE)).unwrap(), swapped_bytes);
    storage.shutdown_without_flush();
}

#[test]
fn open_existing_rejects_missing_redb_without_creating_blank_db() {
    let dir = TempWorldDir::new("missing_redb_existing");
    let meta = WorldMeta::with_seed(0x1234_5678_9ABC_DEF0);
    {
        let storage = WorldStorage::create_new(&dir.path, meta.clone()).unwrap();
        storage.flush_and_shutdown().unwrap();
    }
    let player_bytes = b"play_mode = \"survival\"\n".to_vec();
    fs::write(dir.path.join("player.toml"), &player_bytes).unwrap();
    let meta_bytes_before = fs::read(dir.path.join(META_FILE)).unwrap();
    let tmp_sentinel = dir.path.join(META_TMP_FILE);
    fs::write(&tmp_sentinel, b"KEEP_TMP_ON_MISSING_REDB").unwrap();

    // 模拟 world.redb 意外丢失，而 world.meta 与 player.toml 均完好。
    fs::remove_file(dir.path.join(REDB_FILE)).unwrap();
    assert!(!dir.path.join(REDB_FILE).exists());

    let err = WorldStorage::open_existing(&dir.path)
        .err()
        .expect("open_existing must reject missing world.redb");
    assert_eq!(err.kind(), io::ErrorKind::NotFound);
    assert!(
        err.to_string().contains("world.redb"),
        "error should mention world.redb: {err}"
    );
    assert!(
        !dir.path.join(REDB_FILE).exists(),
        "open_existing 拒开后严禁在磁盘新建空白 world.redb"
    );
    assert_eq!(
        fs::read(dir.path.join(META_FILE)).unwrap(),
        meta_bytes_before
    );
    assert_eq!(
        fs::read(dir.path.join("player.toml")).unwrap(),
        player_bytes
    );
    assert!(tmp_sentinel.exists(), "拒开前不得清理 world.meta.tmp");

    // 空目录直接调用 open_existing 也必须报错且不创建任何文件。
    let empty = TempWorldDir::new("missing_redb_empty");
    let empty_err = WorldStorage::open_existing(&empty.path)
        .err()
        .expect("open_existing must reject empty dir");
    assert_eq!(empty_err.kind(), io::ErrorKind::NotFound);
    assert!(!empty.path.join(REDB_FILE).exists());
    assert!(!empty.path.join(META_FILE).exists());
}

#[test]
fn create_new_rejects_existing_world_and_cleans_up_on_init_failure() {
    // 1. 已有完整世界目录禁止 create_new 覆盖。
    let existing = TempWorldDir::new("create_new_existing");
    {
        let s = WorldStorage::create_new(&existing.path, WorldMeta::with_seed(11)).unwrap();
        s.flush_and_shutdown().unwrap();
    }
    let redb_before = fs::read(existing.path.join(REDB_FILE)).unwrap();
    let err = WorldStorage::create_new(&existing.path, WorldMeta::with_seed(22))
        .err()
        .expect("create_new must reject existing world.redb");
    assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
    assert_eq!(
        fs::read(existing.path.join(REDB_FILE)).unwrap(),
        redb_before
    );

    // 2. 仅有 world.meta + player.toml（缺失 world.redb）的已有世界同样禁止 create_new 静默覆盖。
    let broken_existing = TempWorldDir::new("create_new_broken_existing");
    write_meta_atomic(&broken_existing.path, &WorldMeta::with_seed(33)).unwrap();
    fs::write(
        broken_existing.path.join("player.toml"),
        b"play_mode = \"creative\"\n",
    )
    .unwrap();
    let err2 = WorldStorage::create_new(&broken_existing.path, WorldMeta::with_seed(44))
        .err()
        .expect("create_new must reject directory with existing world.meta");
    assert_eq!(err2.kind(), io::ErrorKind::AlreadyExists);
    assert!(!broken_existing.path.join(REDB_FILE).exists());

    // 3. 无效 WorldMeta 必须在触盘前失败且不留 world.redb / world.meta。
    let invalid_dir = TempWorldDir::new("create_new_invalid_meta");
    let bad_meta = WorldMeta {
        format_version: 99,
        ..WorldMeta::default()
    };
    let err3 = WorldStorage::create_new(&invalid_dir.path, bad_meta)
        .err()
        .expect("create_new must reject invalid meta");
    assert_eq!(err3.kind(), io::ErrorKind::InvalidInput);
    assert!(!invalid_dir.path.join(REDB_FILE).exists());
    assert!(!invalid_dir.path.join(META_FILE).exists());
}

#[test]
fn create_new_rollback_after_touching_redb_leaves_zero_partial_files_and_chains_cleanup_error() {
    // 1. OpenOptions::create_new 已在磁盘创建 0 字节 world.redb 后 open_db 失败：必须彻底删净 world.redb。
    let dir_open_fail = TempWorldDir::new("rollback_after_open_db_fail");
    let db_open_fail = dir_open_fail.path.join(REDB_FILE);
    let err = WorldStorage::create_new_with(
        &dir_open_fail.path,
        WorldMeta::with_seed(101),
        |file| {
            assert!(
                db_open_fail.is_file(),
                "exclusive OpenOptions::create_new must have created world.redb before open_db"
            );
            drop(file);
            Err(io::Error::other("injected create_with_backend failure"))
        },
        init_new_db_tables,
        write_initial_meta_exclusive,
    )
    .err()
    .expect("injected open_db failure must return Err");
    assert!(
        err.to_string()
            .contains("injected create_with_backend failure")
    );
    assert!(
        !db_open_fail.exists(),
        "open_db 失败回滚后磁盘不得残留空 world.redb"
    );
    assert!(!dir_open_fail.path.join(META_FILE).exists());

    // 2. 独占创建初始 world.meta 后在写盘/刷盘阶段失败：必须释放句柄并回滚本次创建的 world.redb 与 world.meta，零残留。
    let dir_meta_write_fail = TempWorldDir::new("rollback_after_meta_write_fail");
    let db_meta_write_fail = dir_meta_write_fail.path.join(REDB_FILE);
    let meta_write_fail = dir_meta_write_fail.path.join(META_FILE);
    let err2 = WorldStorage::create_new_with(
        &dir_meta_write_fail.path,
        WorldMeta::with_seed(202),
        |file| {
            redb::Builder::new()
                .set_cache_size(REDB_CACHE_BYTES)
                .create_with_backend(redb::backends::FileBackend::new(file))
                .map_err(|e| redb_err_to_io(e.into()))
        },
        init_new_db_tables,
        |meta_path, encoded| {
            assert!(
                fs::metadata(&db_meta_write_fail).unwrap().len() > 0,
                "world.redb must already be initialized on disk before sidecar write"
            );
            write_initial_meta_exclusive_with(meta_path, encoded, |file, bytes| {
                // 模拟部分写入后落盘/刷盘失败。
                file.write_all(&bytes[..4])?;
                Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "injected world.meta write/sync failure",
                ))
            })
        },
    )
    .err()
    .expect("post-create world.meta write failure must fail create_new");
    assert_eq!(err2.kind(), io::ErrorKind::WriteZero);
    assert!(
        err2.to_string()
            .contains("injected world.meta write/sync failure"),
        "err2={err2}"
    );
    assert!(
        !db_meta_write_fail.exists(),
        "写 world.meta 失败回滚后磁盘不得残留 world.redb"
    );
    assert!(
        !meta_write_fail.exists(),
        "写 world.meta 失败回滚后磁盘不得残留半截 world.meta"
    );
    assert!(
        !dir_meta_write_fail.path.join(META_TMP_FILE).exists(),
        "create_new 初始写 world.meta 绝不得创建或触碰 world.meta.tmp"
    );

    // 3. 并发窗口中预存 world.meta（与 world.meta.tmp）在建表完成后出现：
    //    OpenOptions::create_new(true) 必须报 AlreadyExists，仅回滚本次创建的 world.redb，绝不覆盖/截断/删除已有 world.meta 或 world.meta.tmp。
    let dir_preexisting_meta = TempWorldDir::new("rollback_preexisting_meta");
    let db_preexisting = dir_preexisting_meta.path.join(REDB_FILE);
    let meta_preexisting = dir_preexisting_meta.path.join(META_FILE);
    let tmp_preexisting = dir_preexisting_meta.path.join(META_TMP_FILE);
    let err3 = WorldStorage::create_new_with(
        &dir_preexisting_meta.path,
        WorldMeta::with_seed(303),
        |file| {
            redb::Builder::new()
                .set_cache_size(REDB_CACHE_BYTES)
                .create_with_backend(redb::backends::FileBackend::new(file))
                .map_err(|e| redb_err_to_io(e.into()))
        },
        init_new_db_tables,
        |meta_path, encoded| {
            fs::write(meta_path, b"PREEXISTING_META_SENTINEL").map_err(|e| (e, false))?;
            fs::write(&tmp_preexisting, b"PREEXISTING_TMP_SENTINEL").map_err(|e| (e, false))?;
            write_initial_meta_exclusive(meta_path, encoded)
        },
    )
    .err()
    .expect("pre-existing world.meta must fail exclusive initial meta write");
    assert_eq!(err3.kind(), io::ErrorKind::AlreadyExists);
    assert!(
        !db_preexisting.exists(),
        "回滚必须删除本次调用创建的 world.redb"
    );
    assert_eq!(
        fs::read(&meta_preexisting).unwrap(),
        b"PREEXISTING_META_SENTINEL",
        "预存 world.meta 绝不可被覆盖、截断或回滚误删"
    );
    assert_eq!(
        fs::read(&tmp_preexisting).unwrap(),
        b"PREEXISTING_TMP_SENTINEL",
        "预存 world.meta.tmp 绝不可被触碰或覆盖"
    );

    // 4. 回滚清理自身失败时（含 db 与 meta 清理均失败），必须保留主错误类型并串联报告全部清理错误而非静默吞错。
    let dir_cleanup_err = TempWorldDir::new("rollback_cleanup_error_chain");
    let non_removable_db = dir_cleanup_err.path.join("db_dir_not_file");
    let non_removable_meta = dir_cleanup_err.path.join("meta_dir_not_file");
    fs::create_dir_all(&non_removable_db).unwrap();
    fs::create_dir_all(&non_removable_meta).unwrap();
    let chained = rollback_created_files(
        io::Error::new(io::ErrorKind::WriteZero, "primary init fault"),
        &non_removable_db,
        Some(&non_removable_meta),
    );
    assert_eq!(chained.kind(), io::ErrorKind::WriteZero);
    let msg = chained.to_string();
    assert!(msg.contains("primary init fault"), "msg={msg}");
    assert!(msg.contains("rollback cleanup failed"), "msg={msg}");
    assert!(msg.contains("db_dir_not_file"), "msg={msg}");
    assert!(msg.contains("meta_dir_not_file"), "msg={msg}");
}

#[test]
fn concurrent_and_duplicate_create_new_cannot_overwrite_or_delete_existing_redb() {
    use std::sync::Barrier;

    // 1. 8 线程并发调用 create_new 竞争同一目录：严格仅 1 路成功，其余全报 AlreadyExists 且绝不破坏胜者文件。
    let dir = TempWorldDir::new("concurrent_create_new");
    let workers = 8_usize;
    let barrier = Arc::new(Barrier::new(workers));
    let handles: Vec<_> = (0..workers)
        .map(|i| {
            let path = dir.path.clone();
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
    let inspection = inspect_world_storage(&dir.path).expect("winner world.redb intact");
    assert!(
        inspection.anomalies.is_empty(),
        "{:?}",
        inspection.anomalies
    );
    let reopened = WorldStorage::open_existing(&dir.path).expect("reopen winner world");
    assert_eq!(reopened.meta().seed, winning_seed);

    // 2. 向已有世界写入脏块后再次调用 create_new：必须拒绝且保留原 seed 与脏块数据。
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let coord = ChunkCoord::new(0, 0, 0);
    let chunk = Arc::new(generator.generate_chunk(coord));
    reopened.mark_dirty(coord, Arc::clone(&chunk));
    reopened.flush_and_shutdown().unwrap();

    let dup_err = WorldStorage::create_new(&dir.path, WorldMeta::with_seed(999_999))
        .err()
        .expect("duplicate create_new must fail");
    assert_eq!(dup_err.kind(), io::ErrorKind::AlreadyExists);

    let verify = WorldStorage::open_existing(&dir.path).expect("reopen after rejected dup");
    assert_eq!(verify.meta().seed, winning_seed);
    assert!(verify.load_chunk(coord).unwrap().is_some());
    verify.flush_and_shutdown().unwrap();
}

#[test]
fn commit_snapshot_atomically_commits_or_rolls_back_terrain_meta_and_player_on_backend_fault() {
    use crate::{
        MaterialForm, MoveOutcome, PlacementContext, PlacementShape, PlayMode, SculptContext,
        SculptMode,
    };

    use std::sync::atomic::AtomicUsize;

    #[derive(Debug)]
    struct FaultableFileBackend {
        inner: redb::backends::FileBackend,
        fail_active: Arc<AtomicBool>,
        /// 开启故障后允许先行落盘的数据页写入次数（用于模拟“写到一半/提交头前失败”），之后与 header(offset==0) 均返回 I/O 错误。
        allow_partial_writes: Arc<AtomicUsize>,
        partial_writes_done: Arc<AtomicUsize>,
    }

    impl StorageBackend for FaultableFileBackend {
        fn len(&self) -> Result<u64, redb::BackendError> {
            self.inner.len()
        }
        fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), redb::BackendError> {
            self.inner.read(offset, out)
        }
        fn set_len(&self, len: u64) -> Result<(), redb::BackendError> {
            self.inner.set_len(len)
        }
        fn sync_data(&self) -> Result<(), redb::BackendError> {
            if self.fail_active.load(Ordering::Acquire) {
                return Err(redb::BackendError::Io(io::Error::other(
                    "injected mid-commit sync_data fault",
                )));
            }
            self.inner.sync_data()
        }
        fn write(&self, offset: u64, data: &[u8]) -> Result<(), redb::BackendError> {
            if self.fail_active.load(Ordering::Acquire) {
                if offset < 4096 {
                    if self.partial_writes_done.load(Ordering::Acquire) > 0 {
                        return Err(redb::BackendError::Io(io::Error::other(
                            "injected mid-commit header write fault",
                        )));
                    }
                } else {
                    let remaining = self.allow_partial_writes.load(Ordering::Acquire);
                    if remaining == 0 {
                        return Err(redb::BackendError::Io(io::Error::other(
                            "injected mid-commit write fault",
                        )));
                    }
                    self.allow_partial_writes
                        .store(remaining - 1, Ordering::Release);
                    self.partial_writes_done.fetch_add(1, Ordering::AcqRel);
                }
            }
            self.inner.write(offset, data)
        }
    }

    let reg = ContentRegistry::builtin_core();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let coord = ChunkCoord::new(0, 0, 0);
    let voxel_idx = ChunkIndex::from_coords(4, 16, 4).unwrap();
    let base_chunk = generator.generate_chunk(coord);

    let chunk_v0 = {
        let mut e = base_chunk.edit();
        e.set_block(voxel_idx, brick_id());
        Arc::new(e.finish())
    };
    let chunk_v1 = {
        let mut e = chunk_v0.edit();
        e.set_block(voxel_idx, BLOCK_AIR);
        Arc::new(e.finish())
    };

    let mut profile_v0 = PlayerProfile::default();
    assert_eq!(profile_v0.inventory.add_item("core:rock", 10, reg), 0);
    assert!(profile_v0.dock.bind_type(
        0,
        "core:rock",
        PlacementContext::new(MaterialForm::Block, PlacementShape::Wall, 2, 1),
    ));
    assert!(profile_v0.dock.select(0));

    let mut profile_v1 = profile_v0.clone();
    assert_eq!(profile_v1.inventory.add_item("core:brick", 1, reg), 0);
    let brick_inst = profile_v1
        .inventory
        .instances()
        .iter()
        .find(|i| i.item_id == "core:brick")
        .unwrap()
        .instance_id;
    assert_eq!(
        profile_v1
            .inventory
            .move_or_merge(brick_inst, 6, 3, true, reg),
        MoveOutcome::Moved
    );
    assert!(profile_v1.dock.bind_type(
        2,
        "core:brick",
        PlacementContext::new(MaterialForm::Block, PlacementShape::Single, 1, 0),
    ));
    profile_v1.dock.entry_mut(2).unwrap().sculpt = SculptContext::new(SculptMode::Sharpen, 2, 2);
    assert!(profile_v1.dock.select(2));
    profile_v1.play_mode = PlayMode::Creative;

    let make_meta = |base: WorldMeta, pos: [f32; 3], yp: [f32; 2], walk: bool| WorldMeta {
        player_pos: pos,
        player_yaw_pitch: yp,
        walk_mode: walk,
        ..base
    };

    // Case 1: 事务提交写到一半（部分数据页已写入，提交头前发生 I/O 错误）后放弃（模拟掉电/崩盘）-> 地形块、位姿、背包与快捷栏严格回滚到 V0，零复制零丢物。
    let dir_abort = TempWorldDir::new("acid_rollback_abort");
    let fail_abort = Arc::new(AtomicBool::new(false));
    let allow_partial_abort = Arc::new(AtomicUsize::new(1));
    let partial_done_abort = Arc::new(AtomicUsize::new(0));
    let file_abort = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(dir_abort.path.join(REDB_FILE))
        .unwrap();
    let storage_abort = WorldStorage::create_with_backend(
        &dir_abort.path,
        WorldMeta::with_seed(generator.config().seed),
        FaultableFileBackend {
            inner: redb::backends::FileBackend::new(file_abort),
            fail_active: Arc::clone(&fail_abort),
            allow_partial_writes: Arc::clone(&allow_partial_abort),
            partial_writes_done: Arc::clone(&partial_done_abort),
        },
    )
    .unwrap();

    let meta_v0 = make_meta(storage_abort.meta(), [10.0, 20.0, 30.0], [0.5, -0.1], true);
    let meta_v1 = make_meta(storage_abort.meta(), [50.0, 60.0, 70.0], [1.2, -0.3], false);

    storage_abort.set_test_pause_writer(true);
    storage_abort.mark_dirty(coord, Arc::clone(&chunk_v0));
    storage_abort.arm_test_unpause_on_snapshot(true);
    storage_abort
        .commit_snapshot(meta_v0.clone(), Some(&profile_v0))
        .expect("commit V0");
    storage_abort.wait_for_writer_paused();
    assert!(!dir_abort.path.join("player.toml").exists());

    // 触发 V1（挖掉硬砖 + 背包 +1 硬砖 + 位姿变化），并在 redb 事务写入中途注入故障。
    fail_abort.store(true, Ordering::Release);
    storage_abort.mark_dirty(coord, Arc::clone(&chunk_v1));
    storage_abort.arm_test_unpause_on_snapshot(true);
    let err = storage_abort
        .commit_snapshot(meta_v1.clone(), Some(&profile_v1))
        .expect_err("mid-commit write fault must fail commit_snapshot");
    storage_abort.wait_for_writer_paused();
    assert!(err.to_string().contains("mid-commit") || err.kind() == io::ErrorKind::Other);
    assert!(
        partial_done_abort.load(Ordering::Acquire) >= 1,
        "故障应在部分数据页已落盘后触发，证明 CoW 事务真正回滚"
    );
    assert_eq!(storage_abort.meta(), meta_v0);
    assert_eq!(WorldStorage::read_meta(&dir_abort.path).unwrap(), meta_v0);
    let (abort_c0, abort_m0, abort_p0) =
        read_disk_db_snapshot(&dir_abort.path.join(REDB_FILE), coord, reg);
    assert_eq!(abort_c0.unwrap().get(voxel_idx).block, brick_id());
    assert_eq!(abort_m0, meta_v0);
    assert_eq!(abort_p0, profile_v0);
    assert!(!dir_abort.path.join(META_TMP_FILE).exists());
    assert!(!dir_abort.path.join("player.toml").exists());

    // 模拟崩盘丢弃内存未落盘队列，重新打开（执行 redb CoW 崩溃恢复）验证全量回到 V0 一致快照。
    storage_abort.shutdown_without_flush();

    let reopened_abort = WorldStorage::open_existing(&dir_abort.path).expect("reopen rollback");
    assert_eq!(reopened_abort.meta(), meta_v0);
    assert_eq!(
        reopened_abort.load_player_profile(reg).expect("profile V0"),
        profile_v0
    );
    assert_eq!(
        reopened_abort
            .load_chunk(coord)
            .unwrap()
            .unwrap()
            .get(voxel_idx)
            .block,
        brick_id(),
        "回滚后地形硬砖必须保留（与背包 0 硬砖严格一致，绝不复制或丢失）"
    );
    assert!(!dir_abort.path.join("player.toml").exists());
    reopened_abort.flush_and_shutdown().unwrap();

    let inspect = inspect_world_storage(&dir_abort.path).expect("inspect after rollback");
    assert!(inspect.anomalies.is_empty(), "{:?}", inspect.anomalies);
    assert!(inspect.valid_player_state);

    // Case 2: 中途故障解除后重试 commit_snapshot -> 重开句柄并在单笔事务内完整提交 V1。
    let dir_retry = TempWorldDir::new("acid_rollback_retry");
    let fail_retry = Arc::new(AtomicBool::new(false));
    let allow_partial_retry = Arc::new(AtomicUsize::new(1));
    let partial_done_retry = Arc::new(AtomicUsize::new(0));
    let file_retry = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(dir_retry.path.join(REDB_FILE))
        .unwrap();
    let storage_retry = WorldStorage::create_with_backend(
        &dir_retry.path,
        WorldMeta::with_seed(generator.config().seed),
        FaultableFileBackend {
            inner: redb::backends::FileBackend::new(file_retry),
            fail_active: Arc::clone(&fail_retry),
            allow_partial_writes: Arc::clone(&allow_partial_retry),
            partial_writes_done: Arc::clone(&partial_done_retry),
        },
    )
    .unwrap();

    let r_meta_v0 = make_meta(storage_retry.meta(), [10.0, 20.0, 30.0], [0.5, -0.1], true);
    let r_meta_v1 = make_meta(storage_retry.meta(), [50.0, 60.0, 70.0], [1.2, -0.3], false);
    storage_retry.set_test_pause_writer(true);
    storage_retry.mark_dirty(coord, Arc::clone(&chunk_v0));
    storage_retry.arm_test_unpause_on_snapshot(true);
    storage_retry
        .commit_snapshot(r_meta_v0.clone(), Some(&profile_v0))
        .expect("commit retry V0");
    storage_retry.wait_for_writer_paused();

    fail_retry.store(true, Ordering::Release);
    storage_retry.mark_dirty(coord, Arc::clone(&chunk_v1));
    storage_retry.arm_test_unpause_on_snapshot(true);
    assert!(
        storage_retry
            .commit_snapshot(r_meta_v1.clone(), Some(&profile_v1))
            .is_err()
    );
    storage_retry.wait_for_writer_paused();
    assert_eq!(storage_retry.meta(), r_meta_v0);
    let (retry_c0, retry_m0, retry_p0) =
        read_disk_db_snapshot(&dir_retry.path.join(REDB_FILE), coord, reg);
    assert_eq!(retry_c0.unwrap().get(voxel_idx).block, brick_id());
    assert_eq!(retry_m0, r_meta_v0);
    assert_eq!(retry_p0, profile_v0);

    fail_retry.store(false, Ordering::Release);
    storage_retry.arm_test_unpause_on_snapshot(false);
    storage_retry
        .commit_snapshot(r_meta_v1.clone(), Some(&profile_v1))
        .expect("retry commit_snapshot must recover cleanly");
    assert_eq!(storage_retry.pending_dirty_count(), 0);
    storage_retry.flush_and_shutdown().unwrap();

    let reopened_retry = WorldStorage::open_existing(&dir_retry.path).expect("reopen retry");
    assert_eq!(reopened_retry.meta(), r_meta_v1);
    assert_eq!(
        reopened_retry.load_player_profile(reg).expect("profile V1"),
        profile_v1
    );
    assert_eq!(
        reopened_retry
            .load_chunk(coord)
            .unwrap()
            .unwrap()
            .get(voxel_idx)
            .block,
        BLOCK_AIR
    );
    assert!(!dir_retry.path.join("player.toml").exists());
    reopened_retry.flush_and_shutdown().unwrap();
}

#[test]
fn corrupt_or_invalid_player_state_fails_loudly_without_wiping_or_corrupting_terrain() {
    let dir = TempWorldDir::new("corrupt_player_state");
    let reg = ContentRegistry::builtin_core();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let coord = ChunkCoord::new(0, 0, 0);
    let voxel_idx = ChunkIndex::from_coords(5, 16, 5).unwrap();
    let mut edited = generator.generate_chunk(coord);
    {
        let mut e = edited.edit();
        e.set_block(voxel_idx, brick_id());
        edited = e.finish();
    }
    let edited = Arc::new(edited);

    let mut profile = PlayerProfile::default();
    assert_eq!(profile.inventory.add_item("core:rock", 25, reg), 0);
    {
        let storage =
            WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed))
                .unwrap();
        let meta = storage.meta();
        storage.mark_dirty(coord, Arc::clone(&edited));
        storage.commit_snapshot(meta, Some(&profile)).unwrap();
        storage.flush_and_shutdown().unwrap();
    }

    // 1. 注入损坏的 player_state 字节（坏魔数/CRC）：open_existing 与 read_player_profile 必须明确报错，
    //    inspect 报告异常但地形记录仍完好，且绝不改写原数据库字节。
    let corrupt_bytes = b"VDPR_CORRUPT_PAYLOAD".to_vec();
    {
        let db = Database::open(dir.path.join(REDB_FILE)).unwrap();
        let txn = db.begin_write().unwrap();
        {
            let mut t = txn.open_table(PLAYER_STATE_TABLE).unwrap();
            t.insert(PLAYER_STATE_KEY, corrupt_bytes.as_slice())
                .unwrap();
        }
        txn.commit().unwrap();
    }
    let db_before = fs::read(dir.path.join(REDB_FILE)).unwrap();
    let inspect_bad = inspect_world_storage(&dir.path).expect("inspect corrupt player");
    assert!(!inspect_bad.valid_player_state);
    assert_eq!(inspect_bad.valid_chunk_diffs, 1);
    assert!(
        inspect_bad
            .anomalies
            .iter()
            .any(|a| a.contains("player_state")),
        "anomalies={:?}",
        inspect_bad.anomalies
    );
    assert_eq!(
        WorldStorage::open_existing(&dir.path)
            .err()
            .expect("corrupt player_state must fail open_existing")
            .kind(),
        io::ErrorKind::InvalidData
    );
    assert_eq!(
        WorldStorage::read_player_profile(&dir.path, reg)
            .expect_err("corrupt player_state must fail read_player_profile")
            .kind(),
        io::ErrorKind::InvalidData
    );
    assert_eq!(
        fs::read(dir.path.join(REDB_FILE)).unwrap(),
        db_before,
        "拒开坏玩家状态不得静默抹除或修改 world.redb"
    );

    // 2. 注入 CRC 合法且结构合法、但违反 ContentRegistry 语义（超 stack_limit）的记录：
    //    load_player_profile 与 read_player_profile 必须明确报错，绝不静默返回空默认背包，且地形块完全可读。
    let over_stack_toml = r#"
play_mode = "survival"
width = 10
height = 8
next_instance_id = 2

[[instances]]
instance_id = 1
item_id = "core:rock"
count = 999999
x = 0
y = 0
rotated = false
"#;
    let payload = over_stack_toml.as_bytes();
    let mut valid_crc_bad_sem = Vec::with_capacity(PLAYER_RECORD_HEADER_SIZE + payload.len());
    valid_crc_bad_sem.extend_from_slice(PLAYER_RECORD_MAGIC);
    valid_crc_bad_sem.extend_from_slice(&PLAYER_FORMAT_VERSION.to_le_bytes());
    valid_crc_bad_sem.extend_from_slice(&[0_u8; 4]);
    valid_crc_bad_sem.extend_from_slice(payload);
    let crc = crc32_update(
        crc32_update(crc32(PLAYER_STATE_KEY.as_bytes()), &valid_crc_bad_sem[0..8]),
        payload,
    );
    valid_crc_bad_sem[8..12].copy_from_slice(&crc.to_le_bytes());
    {
        let db = Database::open(dir.path.join(REDB_FILE)).unwrap();
        let txn = db.begin_write().unwrap();
        {
            let mut t = txn.open_table(PLAYER_STATE_TABLE).unwrap();
            t.insert(PLAYER_STATE_KEY, valid_crc_bad_sem.as_slice())
                .unwrap();
        }
        txn.commit().unwrap();
    }
    {
        let storage = WorldStorage::open_existing(&dir.path).unwrap();
        assert_eq!(
            storage
                .load_chunk(coord)
                .unwrap()
                .unwrap()
                .get(voxel_idx)
                .block,
            brick_id(),
            "玩家语义校验失败不得破坏地形数据"
        );
        assert_eq!(
            storage
                .load_player_profile(reg)
                .expect_err("over-stack player state must fail loudly")
                .kind(),
            io::ErrorKind::InvalidData
        );
        storage.flush_and_shutdown().unwrap();
    }
    assert_eq!(
        WorldStorage::read_player_profile(&dir.path, reg)
            .expect_err("over-stack player state must fail read_player_profile")
            .kind(),
        io::ErrorKind::InvalidData
    );

    // 3. 删除 player_state["local"] 记录：open_existing 必须报错而非静默重建默认档案。
    {
        let db = Database::open(dir.path.join(REDB_FILE)).unwrap();
        let txn = db.begin_write().unwrap();
        {
            let mut t = txn.open_table(PLAYER_STATE_TABLE).unwrap();
            let _ = t.remove(PLAYER_STATE_KEY).unwrap();
        }
        txn.commit().unwrap();
    }
    assert_eq!(
        WorldStorage::open_existing(&dir.path)
            .err()
            .expect("missing player_state record must fail open_existing")
            .kind(),
        io::ErrorKind::InvalidData
    );
}

#[test]
fn staged_player_profile_commits_atomically_with_background_chunk_flush() {
    let dir = TempWorldDir::new("staged_player_flush");
    let reg = ContentRegistry::builtin_core();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let coord = ChunkCoord::new(0, 0, 0);
    let voxel_idx = ChunkIndex::from_coords(2, 16, 2).unwrap();
    let mut edited = generator.generate_chunk(coord);
    {
        let mut e = edited.edit();
        e.set_block(voxel_idx, brick_id());
        edited = e.finish();
    }

    let mut profile = PlayerProfile::default();
    assert_eq!(profile.inventory.add_item("core:brick", 7, reg), 0);

    {
        let storage =
            WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed))
                .unwrap();
        let initial_meta = storage.meta();
        storage.set_test_pause_writer(true);
        storage.mark_dirty(coord, Arc::new(edited));
        storage.stage_player_profile(&profile).unwrap();
        // 写后立读一致性：未刷盘前内存读已可见最新暂存快照，而磁盘三表仍保持初始态。
        assert_eq!(storage.load_player_profile(reg).unwrap(), profile);
        let (pre_chunk, pre_meta, pre_profile) = read_committed_db_snapshot(&storage, coord, reg);
        assert!(pre_chunk.is_none());
        assert_eq!(pre_meta, initial_meta);
        assert_eq!(pre_profile, PlayerProfile::default());
        storage.set_test_pause_writer(false);
        storage.flush().unwrap();
        storage.flush_and_shutdown().unwrap();
    }

    assert!(!dir.path.join("player.toml").exists());
    let reopened = WorldStorage::open_existing(&dir.path).unwrap();
    assert_eq!(reopened.meta().seed, generator.config().seed);
    assert_eq!(reopened.load_player_profile(reg).unwrap(), profile);
    assert_eq!(
        reopened
            .load_chunk(coord)
            .unwrap()
            .unwrap()
            .get(voxel_idx)
            .block,
        brick_id()
    );
    reopened.flush_and_shutdown().unwrap();
}

impl WorldStorage {
    fn set_test_pause_writer(&self, paused: bool) {
        let mut state = self.shared.lock().unwrap();
        state.test_pause_writer = paused;
        if !paused {
            state.test_pause_after_next_flush = false;
            state.test_writer_parked = false;
        }
        self.cvar.notify_all();
    }

    fn arm_test_unpause_on_snapshot(&self, pause_after_flush: bool) {
        let mut state = self.shared.lock().unwrap();
        state.test_unpause_on_snapshot = true;
        state.test_pause_after_next_flush = pause_after_flush;
    }

    fn release_one_test_flush(&self) {
        let mut state = self.shared.lock().unwrap();
        state.test_pause_after_next_flush = true;
        state.test_pause_writer = false;
        state.test_writer_parked = false;
        self.cvar.notify_all();
    }

    fn arm_test_pause_before_commit(&self) {
        let mut state = self.shared.lock().unwrap();
        state.test_pause_before_commit = true;
        state.test_in_commit_pause = false;
    }

    fn wait_for_commit_pause(&self) {
        let mut state = self.shared.lock().unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        while !state.test_in_commit_pause && !state.writer_exited {
            let rem = deadline
                .checked_duration_since(Instant::now())
                .expect("timed out waiting for writer pre-commit pause");
            let (next, _) = self.cvar.wait_timeout(state, rem).unwrap();
            state = next;
        }
        assert!(
            state.test_in_commit_pause,
            "writer exited before reaching pre-commit pause"
        );
    }

    fn release_commit_pause(&self) {
        let mut state = self.shared.lock().unwrap();
        state.test_pause_before_commit = false;
        self.cvar.notify_all();
    }

    fn active_edit_tx_count(&self) -> usize {
        self.shared.lock().unwrap().active_edit_txs.len()
    }

    fn test_compact_gen(&self) -> u64 {
        self.shared.lock().unwrap().compact_gen
    }

    fn test_compact_requested(&self) -> bool {
        self.shared.lock().unwrap().compact_requested
    }

    fn poke_writer_and_wait_eval(&self) {
        let mut state = self.shared.lock().unwrap();
        assert!(
            !state.test_pause_writer,
            "poke_writer_and_wait_eval requires unpaused writer"
        );
        let target = state.test_writer_eval_count + 1;
        state.test_eval_requested = true;
        self.cvar.notify_all();
        let deadline = Instant::now() + Duration::from_secs(3);
        while state.test_writer_eval_count < target && !state.writer_exited {
            let rem = deadline
                .checked_duration_since(Instant::now())
                .expect("timed out waiting for writer eval pass");
            let (next, _) = self.cvar.wait_timeout(state, rem).unwrap();
            state = next;
        }
        assert!(
            state.test_writer_eval_count >= target,
            "writer exited before completing eval pass"
        );
    }

    fn wait_for_writer_paused(&self) {
        let mut state = self.shared.lock().unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        while !(state.test_pause_writer && state.test_writer_parked) && !state.writer_exited {
            let rem = deadline
                .checked_duration_since(Instant::now())
                .expect("timed out waiting for writer to re-pause");
            let (next, _) = self.cvar.wait_timeout(state, rem).unwrap();
            state = next;
        }
        assert!(
            state.test_pause_writer && state.test_writer_parked,
            "writer exited instead of re-pausing"
        );
    }

    fn wait_for_snapshot_queued(&self) {
        let mut state = self.shared.lock().unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        while state.snapshot_req.is_none() && !state.writer_exited {
            let rem = deadline
                .checked_duration_since(Instant::now())
                .expect("timed out waiting for snapshot_req enqueue");
            let (next, _) = self.cvar.wait_timeout(state, rem).unwrap();
            state = next;
        }
        assert!(state.snapshot_req.is_some());
    }

    fn wait_for_compact_requested(&self) {
        let mut state = self.shared.lock().unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        while !state.compact_requested && !state.writer_exited {
            let rem = deadline
                .checked_duration_since(Instant::now())
                .expect("timed out waiting for compact_requested");
            let (next, _) = self.cvar.wait_timeout(state, rem).unwrap();
            state = next;
        }
        assert!(state.compact_requested);
    }

    fn wait_for_pending_zero(&self) {
        let mut state = self.shared.lock().unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        while !state.pending.is_empty() && !state.writer_exited {
            let rem = deadline
                .checked_duration_since(Instant::now())
                .expect("timed out waiting for pending queue to drain");
            let (next, _) = self.cvar.wait_timeout(state, rem).unwrap();
            state = next;
        }
        assert!(state.pending.is_empty());
    }

    fn wait_for_flushed_seq(&self, target: u64) {
        let mut state = self.shared.lock().unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        while state.flushed_seq < target && !state.writer_exited {
            let rem = deadline
                .checked_duration_since(Instant::now())
                .expect("timed out waiting for flushed_seq");
            let (next, _) = self.cvar.wait_timeout(state, rem).unwrap();
            state = next;
        }
        assert!(state.flushed_seq >= target);
    }

    fn current_next_seq(&self) -> u64 {
        self.shared.lock().unwrap().next_seq
    }
}

fn read_committed_db_snapshot(
    storage: &WorldStorage,
    coord: ChunkCoord,
    content: &ContentRegistry,
) -> (Option<ChunkData>, WorldMeta, PlayerProfile) {
    let db_guard = storage.db.read().unwrap();
    let db = db_guard.as_ref().expect("db open");
    let read_txn = db.begin_read().unwrap();
    let chunks_table = read_txn.open_table(CHUNK_DIFFS_TABLE).unwrap();
    let key = encode_chunk_key(coord);
    let chunk = chunks_table
        .get(&key)
        .unwrap()
        .map(|v| decode_chunk_record(coord, v.value()).unwrap());
    let (meta, _) = read_existing_meta(&read_txn).unwrap();
    let player_table = read_txn.open_table(PLAYER_STATE_TABLE).unwrap();
    let player_raw = player_table.get(PLAYER_STATE_KEY).unwrap().unwrap();
    let text = decode_player_record_toml(player_raw.value()).unwrap();
    let profile = PlayerProfile::from_toml_str(text, content).unwrap();
    (chunk, meta, profile)
}

fn read_disk_db_snapshot(
    db_path: &Path,
    coord: ChunkCoord,
    content: &ContentRegistry,
) -> (Option<ChunkData>, WorldMeta, PlayerProfile) {
    let snap_dir = TempWorldDir::new("disk_db_snapshot_copy");
    let copy_path = snap_dir.path.join(REDB_FILE);
    fs::copy(db_path, &copy_path).unwrap();
    let db = Database::open(&copy_path).unwrap();
    let read_txn = db.begin_read().unwrap();
    let chunks_table = read_txn.open_table(CHUNK_DIFFS_TABLE).unwrap();
    let key = encode_chunk_key(coord);
    let chunk = chunks_table
        .get(&key)
        .unwrap()
        .map(|v| decode_chunk_record(coord, v.value()).unwrap());
    let (meta, _) = read_existing_meta(&read_txn).unwrap();
    let player_table = read_txn.open_table(PLAYER_STATE_TABLE).unwrap();
    let player_raw = player_table.get(PLAYER_STATE_KEY).unwrap().unwrap();
    let text = decode_player_record_toml(player_raw.value()).unwrap();
    let profile = PlayerProfile::from_toml_str(text, content).unwrap();
    (chunk, meta, profile)
}

fn run_with_timeout<T: Send + 'static>(
    timeout: Duration,
    label: &str,
    f: impl FnOnce() -> T + Send + 'static,
) -> T {
    let (tx, rx) = std::sync::mpsc::channel();
    thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(timeout)
        .unwrap_or_else(|_| panic!("{label} timed out after {timeout:?} (deadlock!)"))
}

#[test]
fn edit_tx_blocks_background_autosave_split_across_coalesce_window_and_batch_threshold() {
    let dir = TempWorldDir::new("edit_tx_barrier_no_split");
    let reg = ContentRegistry::builtin_core();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let coord = ChunkCoord::new(0, 0, 0);
    let voxel_idx = ChunkIndex::from_coords(4, 16, 4).unwrap();
    let base_chunk = generator.generate_chunk(coord);

    let chunk_v0 = {
        let mut e = base_chunk.edit();
        e.set_block(voxel_idx, brick_id());
        Arc::new(e.finish())
    };
    let chunk_v1 = {
        let mut e = chunk_v0.edit();
        e.set_block(voxel_idx, BLOCK_AIR);
        Arc::new(e.finish())
    };

    let profile_v0 = PlayerProfile::default();
    let mut profile_v1 = profile_v0.clone();
    assert_eq!(profile_v1.inventory.add_item("core:brick", 1, reg), 0);
    let mut profile_v2 = profile_v1.clone();
    assert_eq!(profile_v2.inventory.add_item("core:rock", 68, reg), 0);

    let storage =
        WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed)).unwrap();
    let meta_v0 = WorldMeta {
        player_pos: [1.0, 2.0, 3.0],
        walk_mode: false,
        ..storage.meta()
    };
    let meta_v1 = WorldMeta {
        player_pos: [11.0, 22.0, 33.0],
        walk_mode: true,
        ..storage.meta()
    };
    let meta_v2 = WorldMeta {
        player_pos: [44.0, 55.0, 66.0],
        walk_mode: true,
        ..storage.meta()
    };

    storage.set_test_pause_writer(true);
    storage.mark_dirty(coord, Arc::clone(&chunk_v0));
    storage.arm_test_unpause_on_snapshot(false);
    storage
        .commit_snapshot(meta_v0.clone(), Some(&profile_v0))
        .unwrap();
    let seq_v0 = storage.flushed_seq();

    // Part A: 确定性唤醒后台写者评估真实刷盘条件（无需依赖睡眠竞态）——地形脏块已入队但背包尚未更新，
    // 后台写者绝不可提前拆出地形。
    {
        let tx = storage.begin_edit_tx();
        storage.mark_dirty(coord, Arc::clone(&chunk_v1));
        // 写后立读一致性：未提交前内存读已可见 chunk_v1。
        assert_eq!(
            storage
                .load_chunk(coord)
                .unwrap()
                .unwrap()
                .get(voxel_idx)
                .block,
            BLOCK_AIR
        );
        storage.poke_writer_and_wait_eval();
        assert_eq!(
            storage.flushed_seq(),
            seq_v0,
            "编辑屏障未发布前，后台写者唤醒评估后也绝不可提前刷盘"
        );
        assert_eq!(storage.pending_dirty_count(), 1);
        let (disk_chunk, disk_meta, disk_profile) =
            read_committed_db_snapshot(&storage, coord, reg);
        assert_eq!(disk_chunk.unwrap().get(voxel_idx).block, brick_id());
        assert_eq!(disk_meta, meta_v0);
        assert_eq!(disk_profile, profile_v0);

        tx.commit(Some(meta_v1.clone()), Some(&profile_v1)).unwrap();
    }
    // 发布后由条件变量确定性等待后台自动刷盘自然落盘（无需显式 commit_snapshot）。
    storage.wait_for_pending_zero();
    let (disk_chunk_v1, disk_meta_v1, disk_profile_v1) =
        read_committed_db_snapshot(&storage, coord, reg);
    assert_eq!(disk_chunk_v1.unwrap().get(voxel_idx).block, BLOCK_AIR);
    assert_eq!(disk_meta_v1, meta_v1);
    assert_eq!(disk_profile_v1, profile_v1);
    let seq_v1 = storage.flushed_seq();

    // Part B: 单次编辑事务内入队 68 块（> BATCH_FLUSH_CHUNKS），确定性触发后台写者评估——未调用 tx.commit 前绝不可提前刷盘。
    let batch_coords: Vec<ChunkCoord> = (1..=(BATCH_FLUSH_CHUNKS as i64 + 4))
        .map(|i| ChunkCoord::new(i, 0, 0))
        .collect();
    {
        let tx2 = storage.begin_edit_tx();
        let batch: Vec<_> = batch_coords
            .iter()
            .map(|&c| (c, Arc::clone(&chunk_v1)))
            .collect();
        storage.mark_dirty_batch(&batch);
        storage.poke_writer_and_wait_eval();
        assert_eq!(
            storage.flushed_seq(),
            seq_v1,
            "编辑屏障未发布前，超过 64 块阈值也绝不可提前刷盘"
        );
        assert_eq!(storage.pending_dirty_count(), batch_coords.len());
        let (probe_chunk, probe_meta, probe_profile) =
            read_committed_db_snapshot(&storage, batch_coords[0], reg);
        assert!(probe_chunk.is_none());
        assert_eq!(probe_meta, meta_v1);
        assert_eq!(probe_profile, profile_v1);

        tx2.commit(Some(meta_v2.clone()), Some(&profile_v2))
            .unwrap();
    }
    storage.wait_for_pending_zero();
    let (probe_chunk_v2, probe_meta_v2, probe_profile_v2) =
        read_committed_db_snapshot(&storage, batch_coords[0], reg);
    assert!(probe_chunk_v2.is_some());
    assert_eq!(probe_meta_v2, meta_v2);
    assert_eq!(probe_profile_v2, profile_v2);

    // Part C: E1 已发布而 E2 处于编辑屏障中，放行单次后台刷盘仅可提交 E1+P1，绝不夹带 E2 地形。
    let coord_e1 = ChunkCoord::new(0, 1, 0);
    let coord_e2 = ChunkCoord::new(0, 2, 0);
    let mut profile_e1 = profile_v2.clone();
    assert_eq!(profile_e1.inventory.add_item("core:wood", 1, reg), 0);
    let meta_e1 = WorldMeta {
        player_pos: [77.0, 88.0, 99.0],
        ..storage.meta()
    };
    let mut profile_e2 = profile_e1.clone();
    assert_eq!(profile_e2.inventory.add_item("core:stone", 1, reg), 0);
    let meta_e2 = WorldMeta {
        player_pos: [101.0, 102.0, 103.0],
        ..storage.meta()
    };
    storage.set_test_pause_writer(true);
    let seq_e1 = {
        let tx_e1 = storage.begin_edit_tx();
        storage.mark_dirty(coord_e1, Arc::clone(&chunk_v1));
        let s = storage.current_next_seq();
        tx_e1
            .commit(Some(meta_e1.clone()), Some(&profile_e1))
            .unwrap();
        s
    };
    {
        let tx_e2 = storage.begin_edit_tx();
        storage.mark_dirty(coord_e2, Arc::clone(&chunk_v1));
        storage.release_one_test_flush();
        storage.wait_for_flushed_seq(seq_e1);
        storage.wait_for_writer_paused();
        assert_eq!(storage.pending_dirty_count(), 1);
        let (e1_disk, e1_meta, e1_prof) = read_committed_db_snapshot(&storage, coord_e1, reg);
        assert!(e1_disk.is_some());
        assert_eq!(e1_meta, meta_e1);
        assert_eq!(e1_prof, profile_e1);
        let (e2_disk, _, _) = read_committed_db_snapshot(&storage, coord_e2, reg);
        assert!(
            e2_disk.is_none(),
            "未发布的 E2 脏块绝不可混入 E1 的后台刷盘事务"
        );
        tx_e2
            .commit(Some(meta_e2.clone()), Some(&profile_e2))
            .unwrap();
    }
    storage.set_test_pause_writer(false);
    storage.flush_and_shutdown().unwrap();

    let reopened = WorldStorage::open_existing(&dir.path).unwrap();
    assert_eq!(reopened.meta(), meta_e2);
    assert_eq!(reopened.load_player_profile(reg).unwrap(), profile_e2);
    for &c in &batch_coords {
        assert!(reopened.load_chunk(c).unwrap().is_some());
    }
    assert!(reopened.load_chunk(coord_e1).unwrap().is_some());
    assert!(reopened.load_chunk(coord_e2).unwrap().is_some());
    reopened.flush_and_shutdown().unwrap();
}

#[test]
fn failed_commit_snapshot_preserves_paired_player_state_across_background_retry() {
    #[derive(Debug)]
    struct ToggleableFileBackend {
        inner: redb::backends::FileBackend,
        fail_writes: Arc<AtomicBool>,
    }
    impl StorageBackend for ToggleableFileBackend {
        fn len(&self) -> Result<u64, redb::BackendError> {
            self.inner.len()
        }
        fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), redb::BackendError> {
            self.inner.read(offset, out)
        }
        fn set_len(&self, len: u64) -> Result<(), redb::BackendError> {
            if self.fail_writes.load(Ordering::Acquire) {
                return Err(redb::BackendError::Io(io::Error::other("injected fault")));
            }
            self.inner.set_len(len)
        }
        fn sync_data(&self) -> Result<(), redb::BackendError> {
            if self.fail_writes.load(Ordering::Acquire) {
                return Err(redb::BackendError::Io(io::Error::other("injected fault")));
            }
            self.inner.sync_data()
        }
        fn write(&self, offset: u64, data: &[u8]) -> Result<(), redb::BackendError> {
            if self.fail_writes.load(Ordering::Acquire) {
                return Err(redb::BackendError::Io(io::Error::other("injected fault")));
            }
            self.inner.write(offset, data)
        }
    }

    let reg = ContentRegistry::builtin_core();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let coord = ChunkCoord::new(0, 0, 0);
    let voxel_idx = ChunkIndex::from_coords(6, 16, 6).unwrap();
    let base_chunk = generator.generate_chunk(coord);
    let chunk_v0 = {
        let mut e = base_chunk.edit();
        e.set_block(voxel_idx, brick_id());
        Arc::new(e.finish())
    };
    let chunk_v1 = {
        let mut e = chunk_v0.edit();
        e.set_block(voxel_idx, BLOCK_AIR);
        Arc::new(e.finish())
    };
    let profile_v0 = PlayerProfile::default();
    let mut profile_v1 = profile_v0.clone();
    assert_eq!(profile_v1.inventory.add_item("core:brick", 1, reg), 0);

    // Case A: 底层 I/O 故障导致显式 commit_snapshot 失败，调用方不重提；验证三表均留在 V0/P0，
    // 故障解除后后台自动重试必须成对提交地形+位姿+背包。
    let dir_io = TempWorldDir::new("failed_snapshot_bg_retry_io");
    let fail_flag = Arc::new(AtomicBool::new(false));
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(dir_io.path.join(REDB_FILE))
        .unwrap();
    let storage_io = WorldStorage::create_with_backend(
        &dir_io.path,
        WorldMeta::with_seed(generator.config().seed),
        ToggleableFileBackend {
            inner: redb::backends::FileBackend::new(file),
            fail_writes: Arc::clone(&fail_flag),
        },
    )
    .unwrap();

    let meta_v0 = WorldMeta {
        player_pos: [2.0, 4.0, 6.0],
        walk_mode: false,
        ..storage_io.meta()
    };
    let meta_v1 = WorldMeta {
        player_pos: [20.0, 40.0, 60.0],
        walk_mode: true,
        ..storage_io.meta()
    };

    storage_io.set_test_pause_writer(true);
    storage_io.mark_dirty(coord, Arc::clone(&chunk_v0));
    storage_io.arm_test_unpause_on_snapshot(true);
    storage_io
        .commit_snapshot(meta_v0.clone(), Some(&profile_v0))
        .unwrap();
    storage_io.wait_for_writer_paused();

    fail_flag.store(true, Ordering::Release);
    storage_io.mark_dirty(coord, Arc::clone(&chunk_v1));
    storage_io.arm_test_unpause_on_snapshot(true);
    assert!(
        storage_io
            .commit_snapshot(meta_v1.clone(), Some(&profile_v1))
            .is_err()
    );
    storage_io.wait_for_writer_paused();
    assert_eq!(storage_io.meta(), meta_v0);
    assert_eq!(storage_io.pending_dirty_count(), 1);
    let (disk_c0, disk_m0, disk_p0) =
        read_disk_db_snapshot(&dir_io.path.join(REDB_FILE), coord, reg);
    assert_eq!(disk_c0.unwrap().get(voxel_idx).block, brick_id());
    assert_eq!(disk_m0, meta_v0);
    assert_eq!(disk_p0, profile_v0);

    // 解除故障且不再次调用 commit_snapshot，放行后台自动重试并确定性等待排空。
    fail_flag.store(false, Ordering::Release);
    storage_io.set_test_pause_writer(false);
    storage_io.wait_for_pending_zero();
    assert_eq!(storage_io.meta(), meta_v1);
    storage_io.flush_and_shutdown().unwrap();

    let reopened_io = WorldStorage::open_existing(&dir_io.path).unwrap();
    assert_eq!(reopened_io.meta(), meta_v1);
    assert_eq!(reopened_io.load_player_profile(reg).unwrap(), profile_v1);
    assert_eq!(
        reopened_io
            .load_chunk(coord)
            .unwrap()
            .unwrap()
            .get(voxel_idx)
            .block,
        BLOCK_AIR,
        "后台重试必须把地形与玩家状态同批提交，绝不可只落地形丢玩家快照"
    );
    reopened_io.flush_and_shutdown().unwrap();
    let inspect_io = inspect_world_storage(&dir_io.path).unwrap();
    assert!(
        inspect_io.anomalies.is_empty(),
        "{:?}",
        inspect_io.anomalies
    );

    // Case B: world.meta.tmp 障碍导致显式 commit_snapshot 失败，三表均留在 V0/P0；
    // 调用方不重提，放行后台重试仍成对落盘 world.redb 三表。
    let dir_sidecar = TempWorldDir::new("failed_snapshot_bg_retry_sidecar");
    let storage_sc = WorldStorage::create_new(
        &dir_sidecar.path,
        WorldMeta::with_seed(generator.config().seed),
    )
    .unwrap();
    let sc_meta_v0 = WorldMeta {
        player_pos: [3.0, 5.0, 7.0],
        ..storage_sc.meta()
    };
    let sc_meta_v1 = WorldMeta {
        player_pos: [30.0, 50.0, 70.0],
        walk_mode: true,
        ..storage_sc.meta()
    };
    storage_sc.set_test_pause_writer(true);
    storage_sc.mark_dirty(coord, Arc::clone(&chunk_v0));
    storage_sc.arm_test_unpause_on_snapshot(true);
    storage_sc
        .commit_snapshot(sc_meta_v0.clone(), Some(&profile_v0))
        .unwrap();
    storage_sc.wait_for_writer_paused();

    let barrier = dir_sidecar.path.join(META_TMP_FILE);
    fs::create_dir_all(&barrier).unwrap();
    storage_sc.mark_dirty(coord, Arc::clone(&chunk_v1));
    storage_sc.arm_test_unpause_on_snapshot(true);
    assert!(
        storage_sc
            .commit_snapshot(sc_meta_v1.clone(), Some(&profile_v1))
            .is_err()
    );
    storage_sc.wait_for_writer_paused();
    assert_eq!(storage_sc.meta(), sc_meta_v0);
    let (sc_c0, sc_m0, sc_p0) = read_committed_db_snapshot(&storage_sc, coord, reg);
    assert_eq!(sc_c0.unwrap().get(voxel_idx).block, brick_id());
    assert_eq!(sc_m0, sc_meta_v0);
    assert_eq!(sc_p0, profile_v0);

    // 不重提 commit_snapshot，放行后台重试并确定性等待落盘。
    storage_sc.set_test_pause_writer(false);
    storage_sc.wait_for_pending_zero();
    storage_sc.flush_and_shutdown().unwrap();
    fs::remove_dir(&barrier).unwrap();

    let reopened_sc = WorldStorage::open_existing(&dir_sidecar.path).unwrap();
    assert_eq!(reopened_sc.meta(), sc_meta_v1);
    assert_eq!(reopened_sc.load_player_profile(reg).unwrap(), profile_v1);
    assert_eq!(
        reopened_sc
            .load_chunk(coord)
            .unwrap()
            .unwrap()
            .get(voxel_idx)
            .block,
        BLOCK_AIR
    );
    reopened_sc.flush_and_shutdown().unwrap();
}

#[test]
fn mixed_good_and_bad_batch_aborts_atomically_never_deadlocks_flush_and_latches_session_error() {
    let reg = ContentRegistry::builtin_core();
    let generator = TerrainGenerator::new(TerrainConfig::default());

    let good_1 = ChunkCoord::new(0, 0, 0);
    let good_2 = ChunkCoord::new(1, 0, 0);
    let bad_bg = ChunkCoord::new(2, 0, 0);
    let bad_snap = ChunkCoord::new(3, 0, 0);
    let voxel_idx = ChunkIndex::from_coords(3, 16, 3).unwrap();

    let chunk_v0 = {
        let mut e = generator.generate_chunk(good_1).edit();
        e.set_block(voxel_idx, brick_id());
        Arc::new(e.finish())
    };
    let chunk_v1 = {
        let mut e = chunk_v0.edit();
        e.set_block(voxel_idx, BLOCK_AIR);
        Arc::new(e.finish())
    };
    let profile_v0 = PlayerProfile::default();
    let mut profile_v1 = profile_v0.clone();
    assert_eq!(profile_v1.inventory.add_item("core:brick", 2, reg), 0);

    let setup_dir = |label: &str| -> (TempWorldDir, WorldMeta, WorldMeta) {
        let dir = TempWorldDir::new(label);
        let meta_v0 = {
            let s =
                WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed))
                    .unwrap();
            let m0 = WorldMeta {
                player_pos: [5.0, 10.0, 15.0],
                ..s.meta()
            };
            s.set_test_pause_writer(true);
            s.mark_dirty_batch(&[
                (good_1, Arc::clone(&chunk_v0)),
                (good_2, Arc::clone(&chunk_v0)),
                (bad_bg, Arc::clone(&chunk_v0)),
                (bad_snap, Arc::clone(&chunk_v0)),
            ]);
            s.arm_test_unpause_on_snapshot(false);
            s.commit_snapshot(m0.clone(), Some(&profile_v0)).unwrap();
            s.flush_and_shutdown().unwrap();
            m0
        };
        let meta_v1 = WorldMeta {
            player_pos: [55.0, 66.0, 77.0],
            walk_mode: true,
            ..meta_v0.clone()
        };
        inject_corrupt_chunk_record_for_test(&dir.path, bad_bg, b"VDCK_MIXED_BAD_BG");
        inject_corrupt_chunk_record_for_test(&dir.path, bad_snap, b"VDCK_MIXED_BAD_SNAP");
        (dir, meta_v0, meta_v1)
    };

    // 1. 后台刷盘携带配对玩家状态且混合 [好块 + 未读坏块]：整笔回滚并永久锁存故障；
    //    后续 commit_snapshot(P1) / flush / flush_and_shutdown 均立即返回 Err 且零死锁，
    //    三表（chunk_diffs / world_meta / player_state）严格保持 V0/P0（杜绝物品复制）。
    {
        let (dir, meta_v0, meta_v1) = setup_dir("mixed_batch_bg_latch");
        let storage = Arc::new(WorldStorage::open_existing(&dir.path).unwrap());
        {
            let tx = storage.begin_edit_tx();
            storage.mark_dirty(good_1, Arc::clone(&chunk_v1));
            storage.mark_dirty(bad_bg, Arc::clone(&chunk_v1));
            tx.commit(Some(meta_v1.clone()), Some(&profile_v1)).unwrap();
        }
        let s_flush1 = Arc::clone(&storage);
        let flush_err = run_with_timeout(
            Duration::from_secs(5),
            "mixed background flush",
            move || s_flush1.flush(),
        )
        .expect_err("mixed good + corrupt batch with player state must fail flush");
        assert_eq!(flush_err.kind(), io::ErrorKind::InvalidData);
        assert!(storage.is_chunk_faulted(bad_bg));
        assert_eq!(storage.pending_dirty_count(), 0);

        let (g1_disk, m_disk, p_disk) = read_committed_db_snapshot(&storage, good_1, reg);
        assert_eq!(
            g1_disk.unwrap().get(voxel_idx).block,
            brick_id(),
            "好块绝不可在混合坏块批次中被半截落盘"
        );
        assert_eq!(m_disk, meta_v0);
        assert_eq!(p_disk, profile_v0);

        // 锁存生效：后续 commit_snapshot(P1) 必须被拒绝，绝不允许把新玩家背包写到回滚地形上。
        let latched_snap_err = storage
            .commit_snapshot(meta_v1.clone(), Some(&profile_v1))
            .expect_err("latched ACID failure must reject subsequent commit_snapshot(P1)");
        assert_eq!(latched_snap_err.kind(), io::ErrorKind::InvalidData);

        let s_flush_again = Arc::clone(&storage);
        let latched_flush_err = run_with_timeout(
            Duration::from_secs(5),
            "latched flush must return Err immediately",
            move || s_flush_again.flush(),
        )
        .expect_err("latched ACID failure must keep failing flush");
        assert_eq!(latched_flush_err.kind(), io::ErrorKind::InvalidData);

        let shutdown_err = storage
            .flush_and_shutdown()
            .expect_err("latched ACID failure must surface on flush_and_shutdown");
        assert_eq!(shutdown_err.kind(), io::ErrorKind::InvalidData);

        let reopened = WorldStorage::open_existing(&dir.path).unwrap();
        assert_eq!(
            reopened
                .load_chunk(good_1)
                .unwrap()
                .unwrap()
                .get(voxel_idx)
                .block,
            brick_id()
        );
        assert_eq!(reopened.meta(), meta_v0);
        assert_eq!(reopened.load_player_profile(reg).unwrap(), profile_v0);
        reopened.flush_and_shutdown().unwrap();
    }

    // 2. 显式 commit_snapshot 混合 [好块 + 尾部未读坏块]：确定性同批入队、整笔回滚并永久锁存；
    //    后续 flush 与 commit_snapshot(P1) 立即返回 Err（不死锁、不覆写 P1），显式放弃重开后三表仍为 V0/P0。
    {
        let (dir, meta_v0, meta_v1) = setup_dir("mixed_batch_snap_latch");
        let storage = Arc::new(WorldStorage::open_existing(&dir.path).unwrap());
        storage.set_test_pause_writer(true);
        storage.mark_dirty(good_2, Arc::clone(&chunk_v1));
        storage.mark_dirty(bad_snap, Arc::clone(&chunk_v1));
        storage.arm_test_unpause_on_snapshot(false);
        let snap_err = storage
            .commit_snapshot(meta_v1.clone(), Some(&profile_v1))
            .expect_err("snapshot with tail corrupt chunk must abort cleanly");
        assert_eq!(snap_err.kind(), io::ErrorKind::InvalidData);
        assert!(storage.is_chunk_faulted(bad_snap));
        assert_eq!(storage.pending_dirty_count(), 0);

        let (g2_disk, m_disk2, p_disk2) = read_committed_db_snapshot(&storage, good_2, reg);
        assert_eq!(g2_disk.unwrap().get(voxel_idx).block, brick_id());
        assert_eq!(m_disk2, meta_v0);
        assert_eq!(p_disk2, profile_v0);

        let s_flush2 = Arc::clone(&storage);
        let post_flush_err = run_with_timeout(
            Duration::from_secs(5),
            "post-tail-bad-removal flush must return latched Err without deadlock",
            move || s_flush2.flush(),
        )
        .expect_err("latched session fault must reject subsequent flush without deadlock");
        assert_eq!(post_flush_err.kind(), io::ErrorKind::InvalidData);

        let retry_p1_err = storage
            .commit_snapshot(meta_v1.clone(), Some(&profile_v1))
            .expect_err("latched session fault must reject subsequent commit_snapshot(P1)");
        assert_eq!(retry_p1_err.kind(), io::ErrorKind::InvalidData);

        storage.shutdown_without_flush();
        let reopened = WorldStorage::open_existing(&dir.path).unwrap();
        assert_eq!(
            reopened
                .load_chunk(good_2)
                .unwrap()
                .unwrap()
                .get(voxel_idx)
                .block,
            brick_id()
        );
        assert_eq!(reopened.meta(), meta_v0);
        assert_eq!(reopened.load_player_profile(reg).unwrap(), profile_v0);
        reopened.flush_and_shutdown().unwrap();
    }

    // 3. 先前未决纯地形 Unreconciled 错误遭遇显式 commit_snapshot(P1) 时必须升级为永久锁存，
    //    一、二次 commit_snapshot(P1) 均被拒绝，三表严格停留在 V0/P0。
    {
        let (dir, meta_v0, meta_v1) = setup_dir("unreconciled_promotes_to_latch");
        let storage = WorldStorage::open_existing(&dir.path).unwrap();
        assert!(storage.load_chunk(bad_bg).is_err());
        assert!(storage.is_chunk_faulted(bad_bg));
        storage.mark_dirty(bad_bg, Arc::clone(&chunk_v1));

        let err1 = storage
            .commit_snapshot(meta_v1.clone(), Some(&profile_v1))
            .expect_err("prior unreconciled terrain error must fail commit_snapshot");
        assert_eq!(err1.kind(), io::ErrorKind::InvalidData);
        let err2 = storage
            .commit_snapshot(meta_v1.clone(), Some(&profile_v1))
            .expect_err("promoted session latch must keep rejecting subsequent P1 writes");
        assert_eq!(err2.kind(), io::ErrorKind::InvalidData);

        let (g1_disk, m_disk3, p_disk3) = read_committed_db_snapshot(&storage, good_1, reg);
        assert_eq!(g1_disk.unwrap().get(voxel_idx).block, brick_id());
        assert_eq!(m_disk3, meta_v0);
        assert_eq!(p_disk3, profile_v0);

        storage.shutdown_without_flush();
        let reopened = WorldStorage::open_existing(&dir.path).unwrap();
        assert_eq!(
            reopened
                .load_chunk(good_1)
                .unwrap()
                .unwrap()
                .get(voxel_idx)
                .block,
            brick_id()
        );
        assert_eq!(reopened.meta(), meta_v0);
        assert_eq!(reopened.load_player_profile(reg).unwrap(), profile_v0);
        reopened.flush_and_shutdown().unwrap();
    }
}

#[test]
fn commit_snapshot_cutoff_seq_does_not_swallow_newer_edits() {
    let dir = TempWorldDir::new("snapshot_cutoff_seq_isolation");
    let reg = ContentRegistry::builtin_core();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let c1 = ChunkCoord::new(0, 0, 0);
    let c2 = ChunkCoord::new(1, 0, 0);
    let voxel_idx = ChunkIndex::from_coords(5, 16, 5).unwrap();

    let chunk_v0 = {
        let mut e = generator.generate_chunk(c1).edit();
        e.set_block(voxel_idx, brick_id());
        Arc::new(e.finish())
    };
    let chunk_v1 = {
        let mut e = chunk_v0.edit();
        e.set_block(voxel_idx, BLOCK_AIR);
        Arc::new(e.finish())
    };
    let chunk_v2 = {
        let mut e = chunk_v0.edit();
        e.set_block(voxel_idx, BLOCK_AIR);
        Arc::new(e.finish())
    };

    let profile_v0 = PlayerProfile::default();
    let mut profile_v1 = profile_v0.clone();
    assert_eq!(profile_v1.inventory.add_item("core:brick", 1, reg), 0);
    let mut profile_v2 = profile_v1.clone();
    assert_eq!(profile_v2.inventory.add_item("core:wood", 1, reg), 0);

    let storage = Arc::new(
        WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed)).unwrap(),
    );
    let meta_v0 = WorldMeta {
        player_pos: [1.0, 2.0, 3.0],
        ..storage.meta()
    };
    let meta_v1 = WorldMeta {
        player_pos: [10.0, 20.0, 30.0],
        walk_mode: true,
        ..storage.meta()
    };
    let meta_v2 = WorldMeta {
        player_pos: [100.0, 200.0, 300.0],
        walk_mode: false,
        ..storage.meta()
    };

    // 1. 提交基线 V0/P0（c1=brick, c2=brick）。
    storage.set_test_pause_writer(true);
    storage.mark_dirty_batch(&[(c1, Arc::clone(&chunk_v0)), (c2, Arc::clone(&chunk_v0))]);
    storage.arm_test_unpause_on_snapshot(true);
    storage
        .commit_snapshot(meta_v0.clone(), Some(&profile_v0))
        .unwrap();
    storage.wait_for_writer_paused();

    // 2. 后台写者暂停时发布 E1（c1=v1, P1），并把 S1（显式传 player=None 复用暂存 P1）入队，
    //    记录精确 cutoff_seq = seq(E1) 并冻结有效玩家载荷 P1。
    {
        let tx1 = storage.begin_edit_tx();
        storage.mark_dirty(c1, Arc::clone(&chunk_v1));
        tx1.commit(Some(meta_v1.clone()), Some(&profile_v1))
            .unwrap();
    }
    let s_snap = Arc::clone(&storage);
    let m1_clone = meta_v1.clone();
    let snap_thread = thread::spawn(move || s_snap.commit_snapshot(m1_clone, None));
    storage.wait_for_snapshot_queued();

    // 3. 在 S1 落盘前继续提交更新的 E2（c2=v2, meta_v2, profile_v2，seq > S1.cutoff_seq）。
    {
        let tx2 = storage.begin_edit_tx();
        storage.mark_dirty(c2, Arc::clone(&chunk_v2));
        tx2.commit(Some(meta_v2.clone()), Some(&profile_v2))
            .unwrap();
    }

    // 4. 仅放行 S1 单笔刷盘：验证 S1 仅写入 c1=v1 + meta_v1 + profile_v1，
    //    绝不吞并较新的 c2=v2，也不偷带较新的 profile_v2。
    storage.release_one_test_flush();
    snap_thread.join().unwrap().unwrap();
    storage.wait_for_writer_paused();

    let (c1_after_s1, meta_after_s1, prof_after_s1) = read_committed_db_snapshot(&storage, c1, reg);
    let (c2_after_s1, _, _) = read_committed_db_snapshot(&storage, c2, reg);
    assert_eq!(c1_after_s1.unwrap().get(voxel_idx).block, BLOCK_AIR);
    assert_eq!(
        c2_after_s1.unwrap().get(voxel_idx).block,
        brick_id(),
        "旧快照 S1 绝不可吞并 seq > cutoff_seq 的更新地形块 E2"
    );
    assert_eq!(meta_after_s1, meta_v1);
    assert_eq!(
        prof_after_s1, profile_v1,
        "旧快照 S1 必须写入入队时刻冻结的 P1，绝不可误写更新的 P2"
    );
    assert_eq!(storage.pending_dirty_count(), 1);

    // 5. 恢复后台写者，E2 + meta_v2 + profile_v2 随后完整落盘。
    storage.set_test_pause_writer(false);
    storage.flush_and_shutdown().unwrap();

    let reopened = WorldStorage::open_existing(&dir.path).unwrap();
    assert_eq!(
        reopened
            .load_chunk(c1)
            .unwrap()
            .unwrap()
            .get(voxel_idx)
            .block,
        BLOCK_AIR
    );
    assert_eq!(
        reopened
            .load_chunk(c2)
            .unwrap()
            .unwrap()
            .get(voxel_idx)
            .block,
        BLOCK_AIR
    );
    assert_eq!(reopened.meta(), meta_v2);
    assert_eq!(reopened.load_player_profile(reg).unwrap(), profile_v2);
    reopened.flush_and_shutdown().unwrap();
}

#[test]
fn overlapping_edit_tx_guards_never_strand_hang_or_smuggle_chunks() {
    let reg = ContentRegistry::builtin_core();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let c_a = ChunkCoord::new(0, 0, 0);
    let c_b = ChunkCoord::new(1, 0, 0);
    let voxel_idx = ChunkIndex::from_coords(4, 16, 4).unwrap();

    let chunk_v0 = {
        let mut e = generator.generate_chunk(c_a).edit();
        e.set_block(voxel_idx, brick_id());
        Arc::new(e.finish())
    };
    let chunk_v1 = {
        let mut e = chunk_v0.edit();
        e.set_block(voxel_idx, BLOCK_AIR);
        Arc::new(e.finish())
    };
    let profile_v0 = PlayerProfile::default();
    let mut profile_v1 = profile_v0.clone();
    assert_eq!(profile_v1.inventory.add_item("core:brick", 1, reg), 0);

    let setup_storage = |label: &str| -> (TempWorldDir, Arc<WorldStorage>, WorldMeta, WorldMeta) {
        let dir = TempWorldDir::new(label);
        let s = Arc::new(
            WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed))
                .unwrap(),
        );
        let m0 = WorldMeta {
            player_pos: [2.0, 3.0, 4.0],
            ..s.meta()
        };
        let m1 = WorldMeta {
            player_pos: [20.0, 30.0, 40.0],
            walk_mode: true,
            ..m0.clone()
        };
        s.set_test_pause_writer(true);
        s.mark_dirty_batch(&[(c_a, Arc::clone(&chunk_v0)), (c_b, Arc::clone(&chunk_v0))]);
        s.arm_test_unpause_on_snapshot(false);
        s.commit_snapshot(m0.clone(), Some(&profile_v0)).unwrap();
        (dir, s, m0, m1)
    };

    // Case 1: A open -> mark_dirty(c_a) -> B open -> drop A -> drop B：
    // c_a 绝不可永久滞留导致 flush/shutdown 挂起，且三表保持 V0/P0。
    {
        let (dir, s, m0, m1) = setup_storage("overlap_drop_a_drop_b");
        let guard_a = s.begin_edit_tx();
        s.mark_dirty(c_a, Arc::clone(&chunk_v1));
        let guard_b = s.begin_edit_tx();
        drop(guard_a);
        drop(guard_b);

        let s_flush = Arc::clone(&s);
        let err = run_with_timeout(
            Duration::from_secs(5),
            "flush after overlapping drop A -> drop B",
            move || s_flush.flush(),
        )
        .expect_err("uncommitted A drop must latch session error without hanging");
        assert_eq!(err.kind(), io::ErrorKind::Other);
        assert!(s.commit_snapshot(m1, Some(&profile_v1)).is_err());

        let s_close = Arc::clone(&s);
        let close_err = run_with_timeout(
            Duration::from_secs(5),
            "shutdown after overlapping drop A -> drop B",
            move || s_close.flush_and_shutdown(),
        )
        .expect_err("shutdown must surface latched error without hanging");
        assert_eq!(close_err.kind(), io::ErrorKind::Other);

        let reopened = WorldStorage::open_existing(&dir.path).unwrap();
        assert_eq!(
            reopened
                .load_chunk(c_a)
                .unwrap()
                .unwrap()
                .get(voxel_idx)
                .block,
            brick_id()
        );
        assert_eq!(reopened.meta(), m0);
        assert_eq!(reopened.load_player_profile(reg).unwrap(), profile_v0);
        reopened.flush_and_shutdown().unwrap();
    }

    // Case 2: A open -> mark_dirty(c_a) -> B open -> mark_dirty(c_b) -> drop A -> B.commit(...)：
    // B 绝不可偷渡 A 未发布的 c_a，且 flush 绝不挂起。
    {
        let (dir, s, m0, m1) = setup_storage("overlap_drop_a_commit_b");
        let guard_a = s.begin_edit_tx();
        s.mark_dirty(c_a, Arc::clone(&chunk_v1));
        let guard_b = s.begin_edit_tx();
        s.mark_dirty(c_b, Arc::clone(&chunk_v1));
        drop(guard_a);
        assert!(
            guard_b.commit(Some(m1), Some(&profile_v1)).is_err(),
            "A 丢弃导致会话锁存后 B.commit 必须失败且不得偷渡 A 的未发布地形"
        );

        let s_flush = Arc::clone(&s);
        run_with_timeout(
            Duration::from_secs(5),
            "flush after drop A -> B.commit",
            move || s_flush.flush(),
        )
        .expect_err("latched error must return promptly");
        s.shutdown_without_flush();

        let reopened = WorldStorage::open_existing(&dir.path).unwrap();
        assert_eq!(
            reopened
                .load_chunk(c_a)
                .unwrap()
                .unwrap()
                .get(voxel_idx)
                .block,
            brick_id()
        );
        assert_eq!(
            reopened
                .load_chunk(c_b)
                .unwrap()
                .unwrap()
                .get(voxel_idx)
                .block,
            brick_id()
        );
        assert_eq!(reopened.meta(), m0);
        assert_eq!(reopened.load_player_profile(reg).unwrap(), profile_v0);
        reopened.flush_and_shutdown().unwrap();
    }

    // Case 3: A open -> mark_dirty(c_a) -> B open -> mark_dirty(c_b) -> B.commit(...) -> drop A：
    // 内层 B 提交归属给外层 A，A 丢弃时整体取消，绝不半写 c_b 或偷渡玩家状态。
    {
        let (dir, s, m0, m1) = setup_storage("overlap_commit_b_drop_a");
        let guard_a = s.begin_edit_tx();
        s.mark_dirty(c_a, Arc::clone(&chunk_v1));
        let guard_b = s.begin_edit_tx();
        s.mark_dirty(c_b, Arc::clone(&chunk_v1));
        guard_b.commit(Some(m1), Some(&profile_v1)).unwrap();
        s.poke_writer_and_wait_eval();
        let (cb_mid, m_mid, p_mid) = read_committed_db_snapshot(&s, c_b, reg);
        assert_eq!(cb_mid.unwrap().get(voxel_idx).block, brick_id());
        assert_eq!(m_mid, m0);
        assert_eq!(p_mid, profile_v0);

        drop(guard_a);
        let s_flush = Arc::clone(&s);
        run_with_timeout(
            Duration::from_secs(5),
            "flush after B.commit -> drop A",
            move || s_flush.flush(),
        )
        .expect_err("outer A drop must latch and cancel nested uncommitted work");
        s.shutdown_without_flush();

        let reopened = WorldStorage::open_existing(&dir.path).unwrap();
        assert_eq!(
            reopened
                .load_chunk(c_a)
                .unwrap()
                .unwrap()
                .get(voxel_idx)
                .block,
            brick_id()
        );
        assert_eq!(
            reopened
                .load_chunk(c_b)
                .unwrap()
                .unwrap()
                .get(voxel_idx)
                .block,
            brick_id()
        );
        assert_eq!(reopened.meta(), m0);
        assert_eq!(reopened.load_player_profile(reg).unwrap(), profile_v0);
        reopened.flush_and_shutdown().unwrap();
    }

    // Case 4: 真实嵌套路径（editing.rs 外层 A -> execute_placement_transaction 内层 B）：
    // 内层 B.commit(None, None) 将脏块移交外层 A，在 A.commit(meta, profile) 前后台绝不提前拆批落盘。
    {
        let (dir, s, m0, m1) = setup_storage("nested_outer_inner_edit_tx");
        let outer = s.begin_edit_tx();
        {
            let inner = s.begin_edit_tx();
            s.mark_dirty(c_b, Arc::clone(&chunk_v1));
            inner.commit(None, None).unwrap();
        }
        s.poke_writer_and_wait_eval();
        let (cb_mid, m_mid, p_mid) = read_committed_db_snapshot(&s, c_b, reg);
        assert_eq!(
            cb_mid.unwrap().get(voxel_idx).block,
            brick_id(),
            "内层 B 提交后、外层 A 提交前绝不可提前刷出地形"
        );
        assert_eq!(m_mid, m0);
        assert_eq!(p_mid, profile_v0);

        outer.commit(Some(m1.clone()), Some(&profile_v1)).unwrap();
        s.wait_for_pending_zero();
        s.flush_and_shutdown().unwrap();

        let reopened = WorldStorage::open_existing(&dir.path).unwrap();
        assert_eq!(
            reopened
                .load_chunk(c_b)
                .unwrap()
                .unwrap()
                .get(voxel_idx)
                .block,
            BLOCK_AIR
        );
        assert_eq!(reopened.meta(), m1);
        assert_eq!(reopened.load_player_profile(reg).unwrap(), profile_v1);
        reopened.flush_and_shutdown().unwrap();
    }
}

#[test]
fn commit_snapshot_pure_sync_data_fault_rolls_back_and_recovers() {
    use std::sync::atomic::AtomicUsize;

    /// 仅在 `sync_data()` 注入故障的易失写回后端：所有 `write`/`set_len` 均成功写入易失缓存，
    /// 仅当 `sync_data()` 成功时落盘到真实 `world.redb`，精确模拟掉电/刷盘失败时未同步写丢失。
    #[derive(Debug)]
    struct VolatileSyncFaultBackend {
        disk_path: PathBuf,
        buf: Mutex<Vec<u8>>,
        fail_sync: Arc<AtomicBool>,
        sync_faults_triggered: Arc<AtomicUsize>,
        writes_during_fault: Arc<AtomicUsize>,
    }

    impl StorageBackend for VolatileSyncFaultBackend {
        fn len(&self) -> Result<u64, redb::BackendError> {
            Ok(self.buf.lock().unwrap().len() as u64)
        }
        fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), redb::BackendError> {
            let buf = self.buf.lock().unwrap();
            let start = offset as usize;
            let end = start + out.len();
            if end <= buf.len() {
                out.copy_from_slice(&buf[start..end]);
            } else {
                out.fill(0);
                if start < buf.len() {
                    let avail = buf.len() - start;
                    out[..avail].copy_from_slice(&buf[start..]);
                }
            }
            Ok(())
        }
        fn set_len(&self, len: u64) -> Result<(), redb::BackendError> {
            self.buf.lock().unwrap().resize(len as usize, 0);
            Ok(())
        }
        fn sync_data(&self) -> Result<(), redb::BackendError> {
            if self.fail_sync.load(Ordering::Acquire) {
                self.sync_faults_triggered.fetch_add(1, Ordering::AcqRel);
                return Err(redb::BackendError::Io(io::Error::other(
                    "injected pure sync_data fault",
                )));
            }
            let bytes = self.buf.lock().unwrap().clone();
            let mut f = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&self.disk_path)
                .map_err(redb::BackendError::Io)?;
            f.write_all(&bytes).map_err(redb::BackendError::Io)?;
            f.sync_all().map_err(redb::BackendError::Io)?;
            Ok(())
        }
        fn write(&self, offset: u64, data: &[u8]) -> Result<(), redb::BackendError> {
            if self.fail_sync.load(Ordering::Acquire) {
                self.writes_during_fault.fetch_add(1, Ordering::AcqRel);
            }
            let mut buf = self.buf.lock().unwrap();
            let start = offset as usize;
            let end = start + data.len();
            if end > buf.len() {
                buf.resize(end, 0);
            }
            buf[start..end].copy_from_slice(data);
            Ok(())
        }
    }

    /// 直接透传 `FileBackend` 且仅失败 `sync_data()`（OS 页缓存写入保留）：验证即便未同步写留在页缓存中，重开仍全量原子一致（全 V0 或全 V1，绝不分裂）。
    #[derive(Debug)]
    struct DirectFileSyncFaultBackend {
        inner: redb::backends::FileBackend,
        fail_sync: Arc<AtomicBool>,
        sync_faults_triggered: Arc<AtomicUsize>,
        writes_during_fault: Arc<AtomicUsize>,
    }

    impl StorageBackend for DirectFileSyncFaultBackend {
        fn len(&self) -> Result<u64, redb::BackendError> {
            self.inner.len()
        }
        fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), redb::BackendError> {
            self.inner.read(offset, out)
        }
        fn set_len(&self, len: u64) -> Result<(), redb::BackendError> {
            self.inner.set_len(len)
        }
        fn sync_data(&self) -> Result<(), redb::BackendError> {
            if self.fail_sync.load(Ordering::Acquire) {
                self.sync_faults_triggered.fetch_add(1, Ordering::AcqRel);
                return Err(redb::BackendError::Io(io::Error::other(
                    "injected pure sync_data fault",
                )));
            }
            self.inner.sync_data()
        }
        fn write(&self, offset: u64, data: &[u8]) -> Result<(), redb::BackendError> {
            if self.fail_sync.load(Ordering::Acquire) {
                self.writes_during_fault.fetch_add(1, Ordering::AcqRel);
            }
            self.inner.write(offset, data)
        }
    }

    let reg = ContentRegistry::builtin_core();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let coord = ChunkCoord::new(0, 0, 0);
    let voxel_idx = ChunkIndex::from_coords(7, 16, 7).unwrap();
    let base_chunk = generator.generate_chunk(coord);
    let chunk_v0 = {
        let mut e = base_chunk.edit();
        e.set_block(voxel_idx, brick_id());
        Arc::new(e.finish())
    };
    let chunk_v1 = {
        let mut e = chunk_v0.edit();
        e.set_block(voxel_idx, BLOCK_AIR);
        Arc::new(e.finish())
    };
    let profile_v0 = PlayerProfile::default();
    let mut profile_v1 = profile_v0.clone();
    assert_eq!(profile_v1.inventory.add_item("core:brick", 1, reg), 0);

    // Case 1: 纯 sync_data 故障（write/set_len 全部放行，易失写回缓存因刷盘失败丢失）-> 严格回滚到 V0，重开零异常。
    let dir_abort = TempWorldDir::new("pure_sync_data_abort");
    let fail_abort = Arc::new(AtomicBool::new(false));
    let sync_hits_abort = Arc::new(AtomicUsize::new(0));
    let writes_abort = Arc::new(AtomicUsize::new(0));
    let storage_abort = WorldStorage::create_with_backend(
        &dir_abort.path,
        WorldMeta::with_seed(generator.config().seed),
        VolatileSyncFaultBackend {
            disk_path: dir_abort.path.join(REDB_FILE),
            buf: Mutex::new(Vec::new()),
            fail_sync: Arc::clone(&fail_abort),
            sync_faults_triggered: Arc::clone(&sync_hits_abort),
            writes_during_fault: Arc::clone(&writes_abort),
        },
    )
    .unwrap();

    let meta_v0 = WorldMeta {
        player_pos: [8.0, 16.0, 24.0],
        walk_mode: false,
        ..storage_abort.meta()
    };
    let meta_v1 = WorldMeta {
        player_pos: [80.0, 160.0, 240.0],
        walk_mode: true,
        ..storage_abort.meta()
    };
    storage_abort.set_test_pause_writer(true);
    storage_abort.mark_dirty(coord, Arc::clone(&chunk_v0));
    storage_abort.arm_test_unpause_on_snapshot(true);
    storage_abort
        .commit_snapshot(meta_v0.clone(), Some(&profile_v0))
        .unwrap();
    storage_abort.wait_for_writer_paused();

    fail_abort.store(true, Ordering::Release);
    storage_abort.mark_dirty(coord, Arc::clone(&chunk_v1));
    storage_abort.arm_test_unpause_on_snapshot(true);
    let err = storage_abort
        .commit_snapshot(meta_v1.clone(), Some(&profile_v1))
        .expect_err("pure sync_data fault must fail commit_snapshot");
    storage_abort.wait_for_writer_paused();
    assert!(
        err.to_string().contains("sync_data") || err.kind() == io::ErrorKind::Other,
        "unexpected error: {err}"
    );
    assert!(
        writes_abort.load(Ordering::Acquire) >= 1,
        "write 必须全部放行以真正抵达 sync_data 刷盘点"
    );
    assert!(
        sync_hits_abort.load(Ordering::Acquire) >= 1,
        "必须实证触发 sync_data 故障"
    );
    assert_eq!(storage_abort.meta(), meta_v0);
    assert_eq!(WorldStorage::read_meta(&dir_abort.path).unwrap(), meta_v0);
    let (abort_c0, abort_m0, abort_p0) =
        read_disk_db_snapshot(&dir_abort.path.join(REDB_FILE), coord, reg);
    assert_eq!(abort_c0.unwrap().get(voxel_idx).block, brick_id());
    assert_eq!(abort_m0, meta_v0);
    assert_eq!(abort_p0, profile_v0);
    storage_abort.shutdown_without_flush();

    let reopened_abort = WorldStorage::open_existing(&dir_abort.path).unwrap();
    assert_eq!(reopened_abort.meta(), meta_v0);
    assert_eq!(reopened_abort.load_player_profile(reg).unwrap(), profile_v0);
    assert_eq!(
        reopened_abort
            .load_chunk(coord)
            .unwrap()
            .unwrap()
            .get(voxel_idx)
            .block,
        brick_id()
    );
    reopened_abort.flush_and_shutdown().unwrap();
    let inspect_abort = inspect_world_storage(&dir_abort.path).unwrap();
    assert!(
        inspect_abort.anomalies.is_empty(),
        "{:?}",
        inspect_abort.anomalies
    );

    // Case 2: 纯 sync_data 故障解除后重试 -> 故障瞬间三表均为 V0/P0，重开磁盘句柄后完整恢复并提交 V1/P1。
    let dir_retry = TempWorldDir::new("pure_sync_data_retry");
    let fail_retry = Arc::new(AtomicBool::new(false));
    let sync_hits_retry = Arc::new(AtomicUsize::new(0));
    let writes_retry = Arc::new(AtomicUsize::new(0));
    let storage_retry = WorldStorage::create_with_backend(
        &dir_retry.path,
        WorldMeta::with_seed(generator.config().seed),
        VolatileSyncFaultBackend {
            disk_path: dir_retry.path.join(REDB_FILE),
            buf: Mutex::new(Vec::new()),
            fail_sync: Arc::clone(&fail_retry),
            sync_faults_triggered: Arc::clone(&sync_hits_retry),
            writes_during_fault: Arc::clone(&writes_retry),
        },
    )
    .unwrap();

    let r_meta_v0 = WorldMeta {
        player_pos: [8.0, 16.0, 24.0],
        walk_mode: false,
        ..storage_retry.meta()
    };
    let r_meta_v1 = WorldMeta {
        player_pos: [80.0, 160.0, 240.0],
        walk_mode: true,
        ..storage_retry.meta()
    };
    storage_retry.set_test_pause_writer(true);
    storage_retry.mark_dirty(coord, Arc::clone(&chunk_v0));
    storage_retry.arm_test_unpause_on_snapshot(true);
    storage_retry
        .commit_snapshot(r_meta_v0.clone(), Some(&profile_v0))
        .unwrap();
    storage_retry.wait_for_writer_paused();

    fail_retry.store(true, Ordering::Release);
    storage_retry.mark_dirty(coord, Arc::clone(&chunk_v1));
    storage_retry.arm_test_unpause_on_snapshot(true);
    assert!(
        storage_retry
            .commit_snapshot(r_meta_v1.clone(), Some(&profile_v1))
            .is_err()
    );
    storage_retry.wait_for_writer_paused();
    assert!(writes_retry.load(Ordering::Acquire) >= 1);
    assert!(sync_hits_retry.load(Ordering::Acquire) >= 1);
    assert_eq!(storage_retry.meta(), r_meta_v0);
    let (retry_c0, retry_m0, retry_p0) =
        read_disk_db_snapshot(&dir_retry.path.join(REDB_FILE), coord, reg);
    assert_eq!(retry_c0.unwrap().get(voxel_idx).block, brick_id());
    assert_eq!(retry_m0, r_meta_v0);
    assert_eq!(retry_p0, profile_v0);

    fail_retry.store(false, Ordering::Release);
    storage_retry.arm_test_unpause_on_snapshot(false);
    storage_retry
        .commit_snapshot(r_meta_v1.clone(), Some(&profile_v1))
        .expect("retry after pure sync_data fault must recover cleanly");
    storage_retry.flush_and_shutdown().unwrap();

    let reopened_retry = WorldStorage::open_existing(&dir_retry.path).unwrap();
    assert_eq!(reopened_retry.meta(), r_meta_v1);
    assert_eq!(reopened_retry.load_player_profile(reg).unwrap(), profile_v1);
    assert_eq!(
        reopened_retry
            .load_chunk(coord)
            .unwrap()
            .unwrap()
            .get(voxel_idx)
            .block,
        BLOCK_AIR
    );
    reopened_retry.flush_and_shutdown().unwrap();
    let inspect_retry = inspect_world_storage(&dir_retry.path).unwrap();
    assert!(
        inspect_retry.anomalies.is_empty(),
        "{:?}",
        inspect_retry.anomalies
    );

    // Case 3: 直接透传 FileBackend 仅失败 sync_data（OS 页缓存写入保留）-> 重开后三表严格全 V0 或全 V1，绝不分裂且旁侧自动对齐。
    let dir_direct = TempWorldDir::new("pure_sync_data_direct_file");
    let fail_direct = Arc::new(AtomicBool::new(false));
    let sync_hits_direct = Arc::new(AtomicUsize::new(0));
    let writes_direct = Arc::new(AtomicUsize::new(0));
    let file_direct = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(dir_direct.path.join(REDB_FILE))
        .unwrap();
    let storage_direct = WorldStorage::create_with_backend(
        &dir_direct.path,
        WorldMeta::with_seed(generator.config().seed),
        DirectFileSyncFaultBackend {
            inner: redb::backends::FileBackend::new(file_direct),
            fail_sync: Arc::clone(&fail_direct),
            sync_faults_triggered: Arc::clone(&sync_hits_direct),
            writes_during_fault: Arc::clone(&writes_direct),
        },
    )
    .unwrap();
    let d_meta_v0 = WorldMeta {
        player_pos: [8.0, 16.0, 24.0],
        walk_mode: false,
        ..storage_direct.meta()
    };
    let d_meta_v1 = WorldMeta {
        player_pos: [80.0, 160.0, 240.0],
        walk_mode: true,
        ..storage_direct.meta()
    };
    storage_direct.set_test_pause_writer(true);
    storage_direct.mark_dirty(coord, Arc::clone(&chunk_v0));
    storage_direct.arm_test_unpause_on_snapshot(true);
    storage_direct
        .commit_snapshot(d_meta_v0.clone(), Some(&profile_v0))
        .unwrap();
    storage_direct.wait_for_writer_paused();

    fail_direct.store(true, Ordering::Release);
    storage_direct.mark_dirty(coord, Arc::clone(&chunk_v1));
    storage_direct.arm_test_unpause_on_snapshot(true);
    assert!(
        storage_direct
            .commit_snapshot(d_meta_v1.clone(), Some(&profile_v1))
            .is_err()
    );
    storage_direct.wait_for_writer_paused();
    assert!(writes_direct.load(Ordering::Acquire) >= 1);
    assert!(sync_hits_direct.load(Ordering::Acquire) >= 1);
    storage_direct.shutdown_without_flush();

    let reopened_direct = WorldStorage::open_existing(&dir_direct.path).unwrap();
    let m = reopened_direct.meta();
    let p = reopened_direct.load_player_profile(reg).unwrap();
    let blk = reopened_direct
        .load_chunk(coord)
        .unwrap()
        .unwrap()
        .get(voxel_idx)
        .block;
    let all_v0 = m == d_meta_v0 && p == profile_v0 && blk == brick_id();
    let all_v1 = m == d_meta_v1 && p == profile_v1 && blk == BLOCK_AIR;
    assert!(
        all_v0 || all_v1,
        "sync_data 故障重开后三表必须严格全 V0 或全 V1，绝不可分裂: meta={m:?}, blk={blk:?}"
    );
    reopened_direct.flush_and_shutdown().unwrap();
    let inspect_direct = inspect_world_storage(&dir_direct.path).unwrap();
    assert!(
        inspect_direct.anomalies.is_empty(),
        "{:?}",
        inspect_direct.anomalies
    );
}

#[test]
fn poisoned_session_never_deadlocks_while_second_edit_tx_guard_remains_alive() {
    let dir = TempWorldDir::new("poison_no_deadlock_live_guard_b");
    let reg = ContentRegistry::builtin_core();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let coord = ChunkCoord::new(0, 0, 0);
    let voxel_idx = ChunkIndex::from_coords(4, 16, 4).unwrap();
    let chunk_v0 = {
        let mut e = generator.generate_chunk(coord).edit();
        e.set_block(voxel_idx, brick_id());
        Arc::new(e.finish())
    };
    let chunk_v1 = {
        let mut e = chunk_v0.edit();
        e.set_block(voxel_idx, BLOCK_AIR);
        Arc::new(e.finish())
    };
    let profile_v0 = PlayerProfile::default();
    let mut profile_v1 = profile_v0.clone();
    assert_eq!(profile_v1.inventory.add_item("core:brick", 1, reg), 0);

    let storage = Arc::new(
        WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed)).unwrap(),
    );
    let meta_v0 = WorldMeta {
        player_pos: [1.0, 2.0, 3.0],
        ..storage.meta()
    };
    let meta_v1 = WorldMeta {
        player_pos: [10.0, 20.0, 30.0],
        walk_mode: true,
        ..meta_v0.clone()
    };
    storage.set_test_pause_writer(true);
    storage.mark_dirty(coord, Arc::clone(&chunk_v0));
    storage.arm_test_unpause_on_snapshot(false);
    storage
        .commit_snapshot(meta_v0.clone(), Some(&profile_v0))
        .unwrap();

    // A open -> mark_dirty -> B open -> drop A（锁存 poison）；在 B 仍然存活期间调用
    // stage_player_state / commit_snapshot / flush_and_shutdown 均必须立即返回 Err 且零死锁。
    let guard_a = storage.begin_edit_tx();
    storage.mark_dirty(coord, Arc::clone(&chunk_v1));
    let guard_b = storage.begin_edit_tx();
    drop(guard_a);

    let s_stage = Arc::clone(&storage);
    let m_stage = meta_v1.clone();
    let p_stage = profile_v1.clone();
    let stage_err = run_with_timeout(
        Duration::from_secs(5),
        "stage_player_state while guard B alive on poisoned session",
        move || s_stage.stage_player_state(Some(m_stage), Some(&p_stage)),
    )
    .expect_err("stage_player_state must return Err immediately without waiting on guard B");
    assert_eq!(stage_err.kind(), io::ErrorKind::Other);

    let s_snap = Arc::clone(&storage);
    let m_snap = meta_v1.clone();
    let p_snap = profile_v1.clone();
    let snap_err = run_with_timeout(
        Duration::from_secs(5),
        "commit_snapshot while guard B alive on poisoned session",
        move || s_snap.commit_snapshot(m_snap, Some(&p_snap)),
    )
    .expect_err("commit_snapshot must return Err immediately without waiting on guard B");
    assert_eq!(snap_err.kind(), io::ErrorKind::Other);

    let s_close = Arc::clone(&storage);
    let close_err = run_with_timeout(
        Duration::from_secs(5),
        "flush_and_shutdown while guard B alive on poisoned session",
        move || s_close.flush_and_shutdown(),
    )
    .expect_err("flush_and_shutdown must exit and return Err without waiting on guard B");
    assert_eq!(close_err.kind(), io::ErrorKind::Other);

    drop(guard_b);

    let reopened = WorldStorage::open_existing(&dir.path).unwrap();
    assert_eq!(
        reopened
            .load_chunk(coord)
            .unwrap()
            .unwrap()
            .get(voxel_idx)
            .block,
        brick_id()
    );
    assert_eq!(reopened.meta(), meta_v0);
    assert_eq!(reopened.load_player_profile(reg).unwrap(), profile_v0);
    reopened.flush_and_shutdown().unwrap();
}

#[test]
fn commit_snapshot_encode_failure_with_dirty_queue_latches_poison_and_prevents_orphaned_terrain() {
    let dir = TempWorldDir::new("commit_snapshot_encode_fail_poison");
    let reg = ContentRegistry::builtin_core();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let coord = ChunkCoord::new(0, 0, 0);
    let voxel_idx = ChunkIndex::from_coords(4, 16, 4).unwrap();
    let chunk_v0 = {
        let mut e = generator.generate_chunk(coord).edit();
        e.set_block(voxel_idx, brick_id());
        Arc::new(e.finish())
    };
    let chunk_v1 = {
        let mut e = chunk_v0.edit();
        e.set_block(voxel_idx, BLOCK_AIR);
        Arc::new(e.finish())
    };
    let profile_v0 = PlayerProfile::default();
    let mut profile_v1 = profile_v0.clone();
    assert_eq!(profile_v1.inventory.add_item("core:brick", 1, reg), 0);

    let storage =
        WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed)).unwrap();
    let meta_v0 = WorldMeta {
        player_pos: [2.0, 4.0, 6.0],
        ..storage.meta()
    };
    storage.set_test_pause_writer(true);
    storage.mark_dirty(coord, Arc::clone(&chunk_v0));
    storage.arm_test_unpause_on_snapshot(true);
    storage
        .commit_snapshot(meta_v0.clone(), Some(&profile_v0))
        .unwrap();
    storage.wait_for_writer_paused();

    // 写者暂停时裸 mark_dirty 入队脏地形，再以含 NaN 的非有限位姿调用 commit_snapshot：
    // 编码失败必须立刻锁存 poison 并清空待写脏块，后续 flush 绝不可提交孤立地形。
    storage.mark_dirty(coord, Arc::clone(&chunk_v1));
    assert_eq!(storage.pending_dirty_count(), 1);
    let bad_meta = WorldMeta {
        player_pos: [f32::NAN, 4.0, 6.0],
        ..meta_v0.clone()
    };
    let encode_err = storage
        .commit_snapshot(bad_meta, Some(&profile_v1))
        .expect_err("non-finite pose must fail commit_snapshot");
    assert_eq!(encode_err.kind(), io::ErrorKind::InvalidInput);
    assert_eq!(storage.pending_dirty_count(), 0);

    storage.set_test_pause_writer(false);
    let flush_err = storage
        .flush()
        .expect_err("latched encode failure must reject subsequent flush");
    assert_eq!(flush_err.kind(), io::ErrorKind::InvalidInput);
    let close_err = storage
        .flush_and_shutdown()
        .expect_err("latched encode failure must surface on shutdown");
    assert_eq!(close_err.kind(), io::ErrorKind::InvalidInput);

    let reopened = WorldStorage::open_existing(&dir.path).unwrap();
    assert_eq!(
        reopened
            .load_chunk(coord)
            .unwrap()
            .unwrap()
            .get(voxel_idx)
            .block,
        brick_id(),
        "编码失败锁存后绝不可将未配对孤立地形落盘"
    );
    assert_eq!(reopened.meta(), meta_v0);
    assert_eq!(reopened.load_player_profile(reg).unwrap(), profile_v0);
    reopened.flush_and_shutdown().unwrap();
}

#[test]
fn compact_waits_for_edits_published_after_queued_snapshot() {
    let dir = TempWorldDir::new("compact_drains_e2_after_s1");
    let reg = ContentRegistry::builtin_core();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let c1 = ChunkCoord::new(0, 0, 0);
    let c2 = ChunkCoord::new(1, 0, 0);
    let voxel_idx = ChunkIndex::from_coords(5, 16, 5).unwrap();

    let chunk_v0 = {
        let mut e = generator.generate_chunk(c1).edit();
        e.set_block(voxel_idx, brick_id());
        Arc::new(e.finish())
    };
    let chunk_v1 = {
        let mut e = chunk_v0.edit();
        e.set_block(voxel_idx, BLOCK_AIR);
        Arc::new(e.finish())
    };
    let profile_v0 = PlayerProfile::default();
    let mut profile_v1 = profile_v0.clone();
    assert_eq!(profile_v1.inventory.add_item("core:brick", 1, reg), 0);
    let mut profile_v2 = profile_v1.clone();
    assert_eq!(profile_v2.inventory.add_item("core:wood", 1, reg), 0);

    let storage = Arc::new(
        WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed)).unwrap(),
    );
    let meta_v0 = WorldMeta {
        player_pos: [1.0, 2.0, 3.0],
        ..storage.meta()
    };
    let meta_v1 = WorldMeta {
        player_pos: [10.0, 20.0, 30.0],
        walk_mode: true,
        ..meta_v0.clone()
    };
    let meta_v2 = WorldMeta {
        player_pos: [100.0, 200.0, 300.0],
        walk_mode: false,
        ..meta_v0.clone()
    };

    // 基线 V0/P0
    storage.set_test_pause_writer(true);
    storage.mark_dirty_batch(&[(c1, Arc::clone(&chunk_v0)), (c2, Arc::clone(&chunk_v0))]);
    storage.arm_test_unpause_on_snapshot(true);
    storage.commit_snapshot(meta_v0, Some(&profile_v0)).unwrap();
    storage.wait_for_writer_paused();

    // 写者暂停 -> 发布 E1 并入队 S1（cutoff_seq = seq(E1)）-> 再发布 E2（seq > cutoff_seq）-> 调用 compact()
    {
        let tx1 = storage.begin_edit_tx();
        storage.mark_dirty(c1, Arc::clone(&chunk_v1));
        tx1.commit(Some(meta_v1.clone()), Some(&profile_v1))
            .unwrap();
    }
    let s_snap = Arc::clone(&storage);
    let m1_clone = meta_v1.clone();
    let p1_clone = profile_v1.clone();
    let snap_thread = thread::spawn(move || s_snap.commit_snapshot(m1_clone, Some(&p1_clone)));
    storage.wait_for_snapshot_queued();

    {
        let tx2 = storage.begin_edit_tx();
        storage.mark_dirty(c2, Arc::clone(&chunk_v1));
        tx2.commit(Some(meta_v2.clone()), Some(&profile_v2))
            .unwrap();
    }

    let compact_gen_before = storage.test_compact_gen();
    let s_compact = Arc::clone(&storage);
    let compact_thread = thread::spawn(move || s_compact.compact());
    storage.wait_for_compact_requested();

    // 仅放行 S1 单笔刷盘：S1 完成后 E2 仍在待写队列中，compact() 绝不可提前完成。
    storage.release_one_test_flush();
    snap_thread.join().unwrap().unwrap();
    storage.wait_for_writer_paused();
    assert_eq!(storage.pending_dirty_count(), 1);
    assert_eq!(
        storage.test_compact_gen(),
        compact_gen_before,
        "E2 尚未落盘时 compact_gen 绝不可提前推进"
    );
    assert!(
        storage.test_compact_requested(),
        "E2 尚未落盘时 compact_requested 必须保持等待态"
    );

    // 解除暂停：compact() 必须在 S1 与 E2 均落盘后才可返回。
    storage.set_test_pause_writer(false);
    compact_thread.join().unwrap().unwrap();
    assert_eq!(storage.test_compact_gen(), compact_gen_before + 1);

    assert_eq!(storage.pending_dirty_count(), 0);
    let (c1_disk, m_disk, p_disk) = read_committed_db_snapshot(&storage, c1, reg);
    let (c2_disk, _, _) = read_committed_db_snapshot(&storage, c2, reg);
    assert_eq!(c1_disk.unwrap().get(voxel_idx).block, BLOCK_AIR);
    assert_eq!(
        c2_disk.unwrap().get(voxel_idx).block,
        BLOCK_AIR,
        "compact() 返回时必须已将入队快照 S1 之后发布的 E2 持久化到磁盘"
    );
    assert_eq!(m_disk, meta_v2);
    assert_eq!(p_disk, profile_v2);

    // 立即不刷盘关闭并重开，验证 S1 与 E2 均已持久化落盘。
    storage.shutdown_without_flush();
    let reopened = WorldStorage::open_existing(&dir.path).unwrap();
    assert_eq!(
        reopened
            .load_chunk(c1)
            .unwrap()
            .unwrap()
            .get(voxel_idx)
            .block,
        BLOCK_AIR
    );
    assert_eq!(
        reopened
            .load_chunk(c2)
            .unwrap()
            .unwrap()
            .get(voxel_idx)
            .block,
        BLOCK_AIR
    );
    assert_eq!(reopened.meta(), meta_v2);
    assert_eq!(reopened.load_player_profile(reg).unwrap(), profile_v2);
    reopened.flush_and_shutdown().unwrap();
}

#[test]
fn in_flight_batch_aborts_on_concurrent_snapshot_encode_poison_and_poisoned_begin_edit_tx_does_not_register()
 {
    let dir = TempWorldDir::new("inflight_batch_abort_on_poison");
    let reg = ContentRegistry::builtin_core();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let coord = ChunkCoord::new(0, 0, 0);
    let voxel_idx = ChunkIndex::from_coords(4, 16, 4).unwrap();
    let chunk_v0 = {
        let mut e = generator.generate_chunk(coord).edit();
        e.set_block(voxel_idx, brick_id());
        Arc::new(e.finish())
    };
    let chunk_v1 = {
        let mut e = chunk_v0.edit();
        e.set_block(voxel_idx, BLOCK_AIR);
        Arc::new(e.finish())
    };
    let profile_v0 = PlayerProfile::default();
    let mut profile_v1 = profile_v0.clone();
    assert_eq!(profile_v1.inventory.add_item("core:brick", 1, reg), 0);

    let storage =
        WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed)).unwrap();
    let meta_v0 = WorldMeta {
        player_pos: [2.0, 4.0, 6.0],
        ..storage.meta()
    };
    storage.set_test_pause_writer(true);
    storage.mark_dirty(coord, Arc::clone(&chunk_v0));
    storage.arm_test_unpause_on_snapshot(true);
    storage
        .commit_snapshot(meta_v0.clone(), Some(&profile_v0))
        .unwrap();
    storage.wait_for_writer_paused();

    // 让后台写者克隆裸脏批并进入 flush_batch，确定性暂停在 write_txn.commit() 正前方。
    storage.arm_test_pause_before_commit();
    storage.mark_dirty(coord, Arc::clone(&chunk_v1));
    storage.set_test_pause_writer(false);
    storage.wait_for_commit_pause();

    // 写事务在途期间，主线程 commit_snapshot 编码失败锁存会话 poison。
    let bad_meta = WorldMeta {
        player_pos: [f32::NAN, 4.0, 6.0],
        ..meta_v0.clone()
    };
    let encode_err = storage
        .commit_snapshot(bad_meta, Some(&profile_v1))
        .expect_err("non-finite pose must fail commit_snapshot and poison session");
    assert_eq!(encode_err.kind(), io::ErrorKind::InvalidInput);

    // 会话已 poison 后调用 begin_edit_tx 不得再注册活跃事务，commit 须返回锁存错误，drop 须无副作用。
    let poisoned_tx = storage.begin_edit_tx();
    assert_eq!(storage.active_edit_tx_count(), 0);
    assert!(!poisoned_tx.is_active_for(&storage));
    let tx_err = poisoned_tx
        .commit(Some(meta_v0.clone()), Some(&profile_v0))
        .expect_err("commit on poisoned storage must return latched error");
    assert_eq!(tx_err.kind(), io::ErrorKind::InvalidInput);
    {
        let noop_drop_tx = storage.begin_edit_tx();
        assert_eq!(storage.active_edit_tx_count(), 0);
        assert!(!noop_drop_tx.is_active_for(&storage));
    }
    assert_eq!(storage.active_edit_tx_count(), 0);

    // 放行在途写事务：write_txn.commit() 前检测到 poisoned_error，必须 abort 而绝不提交孤立地形。
    storage.release_commit_pause();
    let close_err = storage
        .flush_and_shutdown()
        .expect_err("poisoned storage shutdown must surface latched error");
    assert_eq!(close_err.kind(), io::ErrorKind::InvalidInput);

    let reopened = WorldStorage::open_existing(&dir.path).unwrap();
    assert_eq!(
        reopened
            .load_chunk(coord)
            .unwrap()
            .unwrap()
            .get(voxel_idx)
            .block,
        brick_id(),
        "在途 write_txn 在提交前发现会话已 poison，必须回滚且绝不可提交孤立地形"
    );
    assert_eq!(reopened.meta(), meta_v0);
    assert_eq!(reopened.load_player_profile(reg).unwrap(), profile_v0);
    reopened.flush_and_shutdown().unwrap();

    // 写者退出后调用 begin_edit_tx 同样不得注册活跃事务，且 commit 返回 BrokenPipe。
    let exited_tx = reopened.begin_edit_tx();
    assert_eq!(reopened.active_edit_tx_count(), 0);
    assert!(!exited_tx.is_active_for(&reopened));
    let exited_err = exited_tx
        .commit(None, None)
        .expect_err("commit after writer exit must fail");
    assert_eq!(exited_err.kind(), io::ErrorKind::BrokenPipe);
}

#[test]
fn sidecar_failure_rolls_back_zero_chunk_world_deterministically_under_writer_pause() {
    let dir = TempWorldDir::new("zero_chunk_sidecar_rollback");
    let reg = ContentRegistry::builtin_core();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let coord = ChunkCoord::new(0, 0, 0);
    let voxel_idx = ChunkIndex::from_coords(2, 20, 2).unwrap();
    let edited_chunk = {
        let mut e = generator.generate_chunk(coord).edit();
        e.set_block(voxel_idx, brick_id());
        Arc::new(e.finish())
    };

    let storage =
        WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed)).unwrap();
    let initial_meta = storage.meta();
    let updated_meta = WorldMeta {
        player_pos: [33.0, 25.0, -14.0],
        player_yaw_pitch: [1.45, -0.35],
        walk_mode: true,
        ..initial_meta.clone()
    };
    let mut profile = PlayerProfile {
        play_mode: crate::PlayMode::Creative,
        ..PlayerProfile::default()
    };
    assert_eq!(profile.inventory.add_item("core:brick", 2, reg), 0);

    // 确定性暂停后台写者并注入 world.meta.tmp 障碍，彻底消除 250ms 自动刷盘窗口。
    storage.set_test_pause_writer(true);
    let barrier = dir.path.join(META_TMP_FILE);
    fs::create_dir_all(&barrier).unwrap();

    {
        let edit_tx = storage.begin_edit_tx();
        storage.mark_dirty(coord, Arc::clone(&edited_chunk));
        assert_eq!(storage.pending_dirty_count(), 1);
        assert_eq!(storage.saved_chunk_count(), 0);
        edit_tx
            .commit(Some(updated_meta.clone()), Some(&profile))
            .unwrap();
    }

    storage.arm_test_unpause_on_snapshot(true);
    storage
        .commit_snapshot(updated_meta, Some(&profile))
        .expect_err("world.meta.tmp barrier must fail commit_snapshot");
    storage.wait_for_writer_paused();
    storage.shutdown_without_flush();

    fs::remove_dir(&barrier).unwrap();
    let reopened = WorldStorage::open_existing(&dir.path).unwrap();
    assert_eq!(reopened.saved_chunk_count(), 0);
    assert!(reopened.load_chunk(coord).unwrap().is_none());
    assert_eq!(reopened.meta(), initial_meta);
    assert_eq!(
        reopened.load_player_profile(reg).unwrap(),
        PlayerProfile::default()
    );
    reopened.flush_and_shutdown().unwrap();
}
