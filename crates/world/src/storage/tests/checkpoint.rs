use std::{
    fs, io,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use voxel::{ChunkCoord, ChunkIndex};

use super::{
    super::{
        META_FILE, META_TMP_FILE, REDB_CACHE_BYTES, REDB_FILE, SaveCheckpoint,
        ToggleableFileBackend, WorldMeta, WorldStorage, inject_corrupt_chunk_record_for_test,
        make_valid_crc_bad_payload_chunk_record_for_test, redb_err_to_io,
    },
    fixtures::{TempWorldDir, brick_id, edit_single_block},
};
use crate::{ContentRegistry, PlayMode, PlayerProfile, TerrainConfig, TerrainGenerator};

#[test]
fn checkpoint_atomically_persists_chunks_meta_and_player_and_clears_transient_error() {
    let dir = TempWorldDir::new("checkpoint_atomic");
    let reg = ContentRegistry::builtin_core();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let coord = ChunkCoord::new(0, 0, 0);
    let idx = ChunkIndex::from_coords(4, 12, 6).unwrap();
    let edited = edit_single_block(&generator.generate_chunk(coord), idx, brick_id());

    let mut meta = WorldMeta::with_seed(generator.config().seed);
    meta.player_pos = [14.5, 29.0, -3.25];
    meta.walk_mode = true;

    let mut profile = PlayerProfile {
        play_mode: PlayMode::Creative,
        ..PlayerProfile::default()
    };
    assert_eq!(profile.inventory.add_item("core:brick", 7, reg), 0);

    let storage = WorldStorage::create_new(&dir.path, WorldMeta::with_seed(meta.seed)).unwrap();

    // 1. 瞬态失败（非有限坐标）在事务开启前返回错误并保留 last_save_error，不进入 fatal_error。
    let mut bad_meta = meta.clone();
    bad_meta.player_yaw_pitch[0] = f32::NAN;
    let err = storage
        .save_checkpoint_blocking(SaveCheckpoint {
            chunks: vec![(coord, Arc::clone(&edited))],
            meta: bad_meta.clone(),
            player: Some(profile.clone()),
        })
        .expect_err("non-finite meta must fail checkpoint");
    assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    assert!(!storage.is_fatal());
    assert!(storage.last_save_error().is_some());
    assert_eq!(storage.saved_chunk_count(), 0);
    assert!(storage.load_chunk(coord).unwrap().is_none());

    // 2. 后台提交同样在编码校验失败时退回坐标并保留错误，不进入 fatal_error。
    assert!(matches!(
        storage.submit_checkpoint(SaveCheckpoint {
            chunks: vec![(coord, Arc::clone(&edited))],
            meta: bad_meta,
            player: Some(profile.clone()),
        }),
        Ok(true)
    ));
    let (returned, fail_err) = storage
        .wait_in_flight_checkpoint()
        .expect("background result present")
        .expect_err("non-finite meta must fail background checkpoint");
    assert_eq!(returned, vec![coord]);
    assert_eq!(fail_err.kind(), io::ErrorKind::InvalidInput);
    assert!(!storage.is_fatal());
    assert!(storage.last_save_error().is_some());
    assert_eq!(storage.saved_chunk_count(), 0);

    // 3. 再次提交成功，自动清除 last_save_error 且同时原子落盘三表（不生成任何 .bak 文件）。
    let saved = storage
        .save_checkpoint_blocking(SaveCheckpoint {
            chunks: vec![(coord, Arc::clone(&edited))],
            meta: meta.clone(),
            player: Some(profile.clone()),
        })
        .expect("retry checkpoint must succeed");
    assert_eq!(saved, vec![coord]);
    assert!(storage.last_save_error().is_none());
    assert_eq!(storage.saved_chunk_count(), 1);
    assert!(!dir.path.join("world.redb.bak").exists());

    // 4. 空 chunks Checkpoint 仍须原子落盘最新 meta 与 player。
    let mut meta2 = meta.clone();
    meta2.player_pos = [31.0, 22.0, 9.0];
    let mut profile2 = profile.clone();
    assert_eq!(profile2.inventory.add_item("core:wood", 3, reg), 0);
    let saved_empty = storage
        .save_checkpoint_blocking(SaveCheckpoint {
            chunks: Vec::new(),
            meta: meta2.clone(),
            player: Some(profile2.clone()),
        })
        .expect("empty chunks checkpoint must persist meta & player");
    assert!(saved_empty.is_empty());
    storage.close().unwrap();

    let reopened = WorldStorage::open_existing(&dir.path).unwrap();
    assert_eq!(reopened.meta(), meta2);
    assert_eq!(reopened.load_player_profile(reg).unwrap(), profile2);
    let loaded = reopened
        .load_chunk(coord)
        .unwrap()
        .expect("chunk persisted");
    assert_eq!(loaded.get(idx).block, brick_id());
    assert!(
        reopened
            .load_chunk(ChunkCoord::new(9, 9, 9))
            .unwrap()
            .is_none()
    );
    reopened.close().unwrap();
}

#[test]
fn sidecar_meta_failure_does_not_revert_committed_checkpoint_and_reopen_repairs_sidecar() {
    let dir = TempWorldDir::new("sidecar_decoupled");
    let reg = ContentRegistry::builtin_core();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let coord = ChunkCoord::new(0, 0, 0);
    let idx = ChunkIndex::from_coords(3, 14, 5).unwrap();
    let edited = edit_single_block(&generator.generate_chunk(coord), idx, brick_id());

    let initial_meta = WorldMeta::with_seed(generator.config().seed);
    let mut updated_meta = initial_meta.clone();
    updated_meta.player_pos = [19.0, 33.5, -7.25];
    updated_meta.walk_mode = true;
    let mut profile = PlayerProfile {
        play_mode: PlayMode::Creative,
        ..PlayerProfile::default()
    };
    assert_eq!(profile.inventory.add_item("core:brick", 4, reg), 0);

    let storage = WorldStorage::create_new(&dir.path, initial_meta).unwrap();
    // 占位目录阻断旁侧 world.meta.tmp 写入，主库 commit() 仍必须返回成功且不退回坐标。
    let barrier = dir.path.join(META_TMP_FILE);
    fs::create_dir_all(&barrier).unwrap();
    let saved = storage
        .save_checkpoint_blocking(SaveCheckpoint {
            chunks: vec![(coord, Arc::clone(&edited))],
            meta: updated_meta.clone(),
            player: Some(profile.clone()),
        })
        .expect("main redb commit must succeed even if sidecar world.meta refresh fails");
    assert_eq!(saved, vec![coord]);
    assert_eq!(storage.saved_chunk_count(), 1);
    assert_eq!(storage.meta(), updated_meta);
    assert!(storage.last_save_error().is_none());
    storage.close().unwrap();

    // 移除障碍后重开：必须以 world.redb 为权威恢复全部新数据并回补旁侧 world.meta。
    fs::remove_dir(&barrier).unwrap();
    let reopened = WorldStorage::open_existing(&dir.path).unwrap();
    assert_eq!(reopened.meta(), updated_meta);
    assert_eq!(WorldStorage::read_meta(&dir.path).unwrap(), updated_meta);
    assert_eq!(reopened.load_player_profile(reg).unwrap(), profile);
    assert_eq!(
        reopened.load_chunk(coord).unwrap().unwrap().get(idx).block,
        brick_id()
    );
    assert!(dir.path.join(META_FILE).is_file());
    reopened.close().unwrap();
}

#[test]
fn transient_redb_write_io_error_drops_latched_handle_and_recovers_on_reopen() {
    let dir = TempWorldDir::new("redb_previous_io_recover");
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let coord = ChunkCoord::new(2, 0, -1);
    let idx = ChunkIndex::from_coords(1, 9, 2).unwrap();
    let edited = edit_single_block(&generator.generate_chunk(coord), idx, brick_id());
    let meta = WorldMeta::with_seed(generator.config().seed);

    let fail_writes = Arc::new(AtomicBool::new(false));
    let open_count = Arc::new(AtomicUsize::new(0));
    let fail_clone = Arc::clone(&fail_writes);
    let count_clone = Arc::clone(&open_count);
    let opener = Arc::new(move |db_path: &std::path::Path| {
        count_clone.fetch_add(1, Ordering::SeqCst);
        let backend = ToggleableFileBackend::open_path(db_path, Arc::clone(&fail_clone))?;
        redb::Builder::new()
            .set_cache_size(REDB_CACHE_BYTES)
            .set_check_integrity_on_open(true)
            .create_with_backend(backend)
            .map_err(|e| redb_err_to_io(e.into()))
    });

    let storage = WorldStorage::create_new_with_opener_for_test(&dir.path, meta.clone(), opener)
        .expect("create with toggleable backend");
    assert_eq!(open_count.load(Ordering::SeqCst), 1);

    // 注入真实 redb 写盘 io::Error（触发 redb 5.0.0 内部 PreviousIo 锁存）：
    // 存储层不得进入 fatal_error，且应释放旧句柄。
    fail_writes.store(true, Ordering::SeqCst);
    let err = storage
        .save_checkpoint_blocking(SaveCheckpoint {
            chunks: vec![(coord, Arc::clone(&edited))],
            meta: meta.clone(),
            player: None,
        })
        .expect_err("injected write io error must fail checkpoint");
    assert_eq!(err.kind(), io::ErrorKind::StorageFull);
    assert!(!storage.is_fatal());
    assert!(storage.last_save_error().is_some());
    assert_eq!(storage.saved_chunk_count(), 0);

    // 故障解除后重试 Checkpoint：必须透明重开健康句柄并成功落盘清除 last_save_error。
    fail_writes.store(false, Ordering::SeqCst);
    let mut updated_meta = meta.clone();
    updated_meta.player_pos = [7.5, 25.0, -4.0];
    let saved = storage
        .save_checkpoint_blocking(SaveCheckpoint {
            chunks: vec![(coord, Arc::clone(&edited))],
            meta: updated_meta.clone(),
            player: None,
        })
        .expect("retry after transient redb io error must reopen and succeed");
    assert_eq!(saved, vec![coord]);
    assert_eq!(open_count.load(Ordering::SeqCst), 2, "必须丢弃旧句柄并重开");
    assert!(!storage.is_fatal());
    assert!(storage.last_save_error().is_none());
    assert_eq!(storage.saved_chunk_count(), 1);
    assert_eq!(
        storage.load_chunk(coord).unwrap().unwrap().get(idx).block,
        brick_id()
    );
    storage.close().unwrap();

    // 以标准 open_existing 重开核实磁盘一致性。
    let reopened = WorldStorage::open_existing(&dir.path).unwrap();
    assert_eq!(reopened.meta(), updated_meta);
    assert_eq!(
        reopened.load_chunk(coord).unwrap().unwrap().get(idx).block,
        brick_id()
    );
    reopened.close().unwrap();
}

#[test]
fn single_in_flight_limit_rejects_second_checkpoint_without_dropping_payload() {
    let dir = TempWorldDir::new("single_in_flight");
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let coord = ChunkCoord::new(1, 0, 0);
    let chunk = Arc::new(generator.generate_chunk(coord));
    let meta = WorldMeta::with_seed(generator.config().seed);
    let storage = WorldStorage::create_new(&dir.path, meta.clone()).unwrap();

    let cp1 = SaveCheckpoint {
        chunks: vec![(coord, Arc::clone(&chunk))],
        meta: meta.clone(),
        player: None,
    };
    assert!(storage.submit_checkpoint(cp1).is_ok());

    let cp2 = SaveCheckpoint {
        chunks: vec![(ChunkCoord::new(2, 0, 0), Arc::clone(&chunk))],
        meta,
        player: None,
    };
    let rejected = storage
        .submit_checkpoint(cp2)
        .expect_err("second concurrent checkpoint must be returned to caller");
    assert_eq!(rejected.chunks.len(), 1);
    assert_eq!(rejected.chunks[0].0, ChunkCoord::new(2, 0, 0));

    let ok_coords = storage
        .wait_in_flight_checkpoint()
        .expect("first checkpoint completed")
        .expect("first checkpoint succeeded");
    assert_eq!(ok_coords, vec![coord]);
    assert!(storage.poll_checkpoint_result().is_none());
    storage.close().unwrap();
}

#[test]
fn open_rejects_corrupt_chunk_record_and_runtime_fatal_blocks_writes_and_compact() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let coord = ChunkCoord::new(0, 0, 0);
    let chunk = Arc::new(generator.generate_chunk(coord));
    let meta = WorldMeta::with_seed(generator.config().seed);

    // 1. 损坏 chunk_diffs 魔数/CRC32 记录必须在 open_existing 阶段直接拒载并判为确认主库故障。
    let bad_crc_dir = TempWorldDir::new("open_rejects_bad_crc");
    {
        let s = WorldStorage::create_new(&bad_crc_dir.path, meta.clone()).unwrap();
        s.save_checkpoint_blocking(SaveCheckpoint {
            chunks: vec![(coord, Arc::clone(&chunk))],
            meta: meta.clone(),
            player: None,
        })
        .unwrap();
        s.close().unwrap();
    }
    inject_corrupt_chunk_record_for_test(&bad_crc_dir.path, coord, b"CORRUPT_VDCK_RECORD");
    let open_err = WorldStorage::open_existing(&bad_crc_dir.path)
        .err()
        .expect("open_existing must reject corrupt VDCK header/CRC32");
    assert_eq!(open_err.kind(), io::ErrorKind::InvalidData);
    assert!(WorldStorage::is_confirmed_db_fault_error(&open_err));
    assert!(!bad_crc_dir.path.join("world.redb.bak").exists());

    // 2. 损坏库头同样在 open_existing 直接拒载。
    let corrupt_header_dir = TempWorldDir::new("corrupt_header_reject");
    {
        let s = WorldStorage::create_new(&corrupt_header_dir.path, meta.clone()).unwrap();
        s.close().unwrap();
    }
    let db_path = corrupt_header_dir.path.join(REDB_FILE);
    let mut bytes = fs::read(&db_path).unwrap();
    bytes[0] ^= 0xFF;
    fs::write(&db_path, &bytes).unwrap();
    let header_err = WorldStorage::open_existing(&corrupt_header_dir.path)
        .err()
        .expect("opening corrupt main db must fail");
    assert!(WorldStorage::is_confirmed_db_fault_error(&header_err));

    // 3. 运行期有效 CRC32 但非法体素载荷触发 load_chunk -> fatal_error，
    //    并在 db 写锁内拦截 submit_checkpoint / save_checkpoint_blocking / save_meta / compact。
    let runtime_fatal_dir = TempWorldDir::new("runtime_fatal_blocks");
    {
        let s = WorldStorage::create_new(&runtime_fatal_dir.path, meta.clone()).unwrap();
        s.save_checkpoint_blocking(SaveCheckpoint {
            chunks: vec![(coord, Arc::clone(&chunk))],
            meta: meta.clone(),
            player: None,
        })
        .unwrap();
        s.close().unwrap();
    }
    let bad_payload = make_valid_crc_bad_payload_chunk_record_for_test(coord, b"BAD_PAYLOAD");
    inject_corrupt_chunk_record_for_test(&runtime_fatal_dir.path, coord, &bad_payload);

    let storage = WorldStorage::open_existing(&runtime_fatal_dir.path).unwrap();
    assert!(storage.load_chunk(coord).is_err());
    assert!(storage.is_fatal());
    assert!(storage.fatal_reason().is_some());

    assert!(
        storage
            .submit_checkpoint(SaveCheckpoint {
                chunks: vec![(ChunkCoord::new(3, 0, 0), Arc::clone(&chunk))],
                meta: meta.clone(),
                player: None,
            })
            .is_err(),
        "fatal storage must reject submit_checkpoint"
    );
    assert!(
        storage
            .save_checkpoint_blocking(SaveCheckpoint {
                chunks: vec![(ChunkCoord::new(3, 0, 0), chunk)],
                meta: meta.clone(),
                player: None,
            })
            .is_err(),
        "fatal storage must reject save_checkpoint_blocking"
    );
    assert!(
        storage.save_meta(meta).is_err(),
        "fatal storage must reject save_meta"
    );
    assert!(
        storage.compact().is_err(),
        "fatal storage must reject compact"
    );
    assert_eq!(storage.saved_chunk_count(), 1);
    storage.close().unwrap();
}
