use std::{
    fs, io,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use crate::{
    PersistedDockEntry, PersistedDockState, PersistedDockTarget, PersistedItemInstance,
    PersistedNaturalPlacementMode, PersistedPlacementContext, PersistedPlacementShape,
    PersistedPlayMode, PersistedPlayerState, PersistedSculptContext, PersistedSculptMode,
};
use voxel::{ChunkCoord, ChunkIndex};

use super::{
    super::{
        DEFAULT_WORLD_SEED, META_FILE, META_TMP_FILE, REDB_CACHE_BYTES, REDB_FILE, SaveCheckpoint,
        ToggleableFileBackend, WorldMeta, WorldStorage, inject_corrupt_chunk_record,
        make_valid_crc_bad_payload_chunk_record, redb_err_to_io,
    },
    fixtures::{TEST_BRICK, TEST_WOOD, TempWorldDir, edit_single_block, sample_chunk},
};

#[test]
fn checkpoint_atomically_persists_chunks_meta_and_player_and_clears_transient_error() {
    let dir = TempWorldDir::new("checkpoint_atomic");
    let coord = ChunkCoord::new(0, 0, 0);
    let idx = ChunkIndex::from_coords(4, 12, 6).unwrap();
    let edited = edit_single_block(&sample_chunk(), idx, TEST_BRICK);

    let mut meta = WorldMeta::with_seed(DEFAULT_WORLD_SEED);
    meta.player_pos = [14.5, 29.0, -3.25];
    meta.walk_mode = true;
    let player1 = PersistedPlayerState {
        play_mode: PersistedPlayMode::Survival,
        next_instance_id: 2,
        instances: vec![PersistedItemInstance {
            instance_id: 1,
            item_id: "core:rock".to_owned(),
            count: 25,
            x: 0,
            y: 0,
            rotated: false,
        }],
        ..PersistedPlayerState::default()
    };
    let player2 = PersistedPlayerState {
        play_mode: PersistedPlayMode::Creative,
        next_instance_id: 3,
        instances: vec![
            PersistedItemInstance {
                instance_id: 1,
                item_id: "core:brick".to_owned(),
                count: 12,
                x: 4,
                y: 2,
                rotated: true,
            },
            PersistedItemInstance {
                instance_id: 2,
                item_id: "core:terrain_shaper".to_owned(),
                count: 1,
                x: 1,
                y: 1,
                rotated: false,
            },
        ],
        dock: PersistedDockState {
            active_slot: 3,
            entries: vec![PersistedDockEntry {
                slot: 3,
                target: PersistedDockTarget::Instance {
                    instance_id: 2,
                    item_id: "core:terrain_shaper".to_owned(),
                },
                context: PersistedPlacementContext {
                    surface: content::MaterialForm::Natural,
                    shape: PersistedPlacementShape::Sphere,
                    size: 2,
                    rotation: 1,
                    natural_mode: PersistedNaturalPlacementMode::Adaptive,
                },
                sculpt: PersistedSculptContext {
                    mode: PersistedSculptMode::Sharpen,
                    radius: 2,
                    strength: 2,
                },
            }],
        },
        ..PersistedPlayerState::default()
    };

    let storage = WorldStorage::create_new(&dir.path, WorldMeta::with_seed(meta.seed)).unwrap();
    assert!(storage.load_player_state().unwrap().is_none());

    // 1. 瞬态失败（非有限坐标）在事务开启前返回错误并保留 last_save_error，不进入 fatal_error。
    let mut bad_meta = meta.clone();
    bad_meta.player_yaw_pitch[0] = f32::NAN;
    let err = storage
        .save_checkpoint_blocking(SaveCheckpoint {
            chunks: vec![(coord, Arc::clone(&edited))],
            meta: bad_meta.clone(),
            player_state: Some(player1.clone()),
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
            player_state: Some(player1.clone()),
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

    // 2b. 非法结构化玩家状态在事务开启前返回 InvalidInput 并记录 last_save_error，不进入 fatal_error。
    let mut bad_player = player1.clone();
    bad_player.inventory_width = 0;
    let bad_player_err = storage
        .save_checkpoint_blocking(SaveCheckpoint {
            chunks: vec![(coord, Arc::clone(&edited))],
            meta: meta.clone(),
            player_state: Some(bad_player),
        })
        .expect_err("invalid player_state must fail before commit");
    assert_eq!(bad_player_err.kind(), io::ErrorKind::InvalidInput);
    assert!(!storage.is_fatal());
    assert!(storage.last_save_error().is_some());
    assert_eq!(storage.saved_chunk_count(), 0);

    // 3. 再次提交成功，自动清除 last_save_error 且同时原子落盘三表（不生成任何 .bak 文件）。
    let saved = storage
        .save_checkpoint_blocking(SaveCheckpoint {
            chunks: vec![(coord, Arc::clone(&edited))],
            meta: meta.clone(),
            player_state: Some(player1),
        })
        .expect("retry checkpoint must succeed");
    assert_eq!(saved, vec![coord]);
    assert!(storage.last_save_error().is_none());
    assert_eq!(storage.saved_chunk_count(), 1);
    assert!(!dir.path.join("world.redb.bak").exists());

    // 4. 空 chunks Checkpoint 仍须原子落盘最新 meta 与 player_state。
    let mut meta2 = meta.clone();
    meta2.player_pos = [31.0, 22.0, 9.0];
    let saved_empty = storage
        .save_checkpoint_blocking(SaveCheckpoint {
            chunks: Vec::new(),
            meta: meta2.clone(),
            player_state: Some(player2.clone()),
        })
        .expect("empty chunks checkpoint must persist meta & player_state");
    assert!(saved_empty.is_empty());
    storage.close().unwrap();

    let reopened = WorldStorage::open_existing(&dir.path).unwrap();
    assert_eq!(reopened.meta(), meta2);
    assert_eq!(
        reopened.load_player_state().unwrap().as_ref(),
        Some(&player2)
    );
    let loaded = reopened
        .load_chunk(coord)
        .unwrap()
        .expect("chunk persisted");
    assert_eq!(loaded.get(idx).block, TEST_BRICK);
    assert!(
        reopened
            .load_chunk(ChunkCoord::new(9, 9, 9))
            .unwrap()
            .is_none()
    );
    reopened.close().unwrap();

    assert_eq!(
        WorldStorage::read_player_state(&dir.path).unwrap().as_ref(),
        Some(&player2)
    );
}

#[test]
fn sidecar_meta_failure_does_not_revert_committed_checkpoint_and_reopen_repairs_sidecar() {
    let dir = TempWorldDir::new("sidecar_decoupled");
    let coord = ChunkCoord::new(0, 0, 0);
    let idx = ChunkIndex::from_coords(3, 14, 5).unwrap();
    let edited = edit_single_block(&sample_chunk(), idx, TEST_BRICK);

    let initial_meta = WorldMeta::with_seed(DEFAULT_WORLD_SEED);
    let mut updated_meta = initial_meta.clone();
    updated_meta.player_pos = [19.0, 33.5, -7.25];
    updated_meta.walk_mode = true;
    let player = PersistedPlayerState {
        play_mode: PersistedPlayMode::Creative,
        ..PersistedPlayerState::default()
    };

    let storage = WorldStorage::create_new(&dir.path, initial_meta).unwrap();
    // 占位目录阻断旁侧 world.meta.tmp 写入，主库 commit() 仍必须返回成功且不退回坐标。
    let barrier = dir.path.join(META_TMP_FILE);
    fs::create_dir_all(&barrier).unwrap();
    let saved = storage
        .save_checkpoint_blocking(SaveCheckpoint {
            chunks: vec![(coord, Arc::clone(&edited))],
            meta: updated_meta.clone(),
            player_state: Some(player.clone()),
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
    assert_eq!(
        reopened.load_player_state().unwrap().as_ref(),
        Some(&player)
    );
    assert_eq!(
        reopened.load_chunk(coord).unwrap().unwrap().get(idx).block,
        TEST_BRICK
    );
    assert!(dir.path.join(META_FILE).is_file());
    reopened.close().unwrap();
}

#[test]
fn transient_redb_write_io_error_drops_latched_handle_and_recovers_on_reopen() {
    let dir = TempWorldDir::new("redb_previous_io_recover");
    let coord = ChunkCoord::new(2, 0, -1);
    let idx = ChunkIndex::from_coords(1, 9, 2).unwrap();
    let edited = edit_single_block(&sample_chunk(), idx, TEST_BRICK);
    let meta = WorldMeta::with_seed(DEFAULT_WORLD_SEED);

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
            player_state: None,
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
            player_state: None,
        })
        .expect("retry after transient redb io error must reopen and succeed");
    assert_eq!(saved, vec![coord]);
    assert_eq!(open_count.load(Ordering::SeqCst), 2, "必须丢弃旧句柄并重开");
    assert!(!storage.is_fatal());
    assert!(storage.last_save_error().is_none());
    assert_eq!(storage.saved_chunk_count(), 1);
    assert_eq!(
        storage.load_chunk(coord).unwrap().unwrap().get(idx).block,
        TEST_BRICK
    );
    storage.close().unwrap();

    let reopened = WorldStorage::open_existing(&dir.path).unwrap();
    assert_eq!(reopened.meta(), updated_meta);
    assert_eq!(
        reopened.load_chunk(coord).unwrap().unwrap().get(idx).block,
        TEST_BRICK
    );
    reopened.close().unwrap();
}

#[test]
fn single_in_flight_limit_rejects_second_checkpoint_without_dropping_payload() {
    let dir = TempWorldDir::new("single_in_flight");
    let coord = ChunkCoord::new(1, 0, 0);
    let chunk = Arc::new(sample_chunk());
    let meta = WorldMeta::with_seed(DEFAULT_WORLD_SEED);
    let storage = WorldStorage::create_new(&dir.path, meta.clone()).unwrap();

    let cp1 = SaveCheckpoint {
        chunks: vec![(coord, Arc::clone(&chunk))],
        meta: meta.clone(),
        player_state: None,
    };
    assert!(storage.submit_checkpoint(cp1).is_ok());

    let cp2 = SaveCheckpoint {
        chunks: vec![(ChunkCoord::new(2, 0, 0), Arc::clone(&chunk))],
        meta,
        player_state: None,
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
    let coord = ChunkCoord::new(0, 0, 0);
    let chunk = Arc::new(sample_chunk());
    let meta = WorldMeta::with_seed(DEFAULT_WORLD_SEED);

    // 1. 损坏 chunk_diffs 魔数/CRC32 记录必须在 open_existing 阶段直接拒载并判为确认主库故障。
    let bad_crc_dir = TempWorldDir::new("open_rejects_bad_crc");
    {
        let s = WorldStorage::create_new(&bad_crc_dir.path, meta.clone()).unwrap();
        s.save_checkpoint_blocking(SaveCheckpoint {
            chunks: vec![(coord, Arc::clone(&chunk))],
            meta: meta.clone(),
            player_state: None,
        })
        .unwrap();
        s.close().unwrap();
    }
    inject_corrupt_chunk_record(&bad_crc_dir.path, coord, b"CORRUPT_VDCK_RECORD");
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
            player_state: None,
        })
        .unwrap();
        s.close().unwrap();
    }
    let bad_payload = make_valid_crc_bad_payload_chunk_record(coord, b"BAD_PAYLOAD");
    inject_corrupt_chunk_record(&runtime_fatal_dir.path, coord, &bad_payload);

    let storage = WorldStorage::open_existing(&runtime_fatal_dir.path).unwrap();
    assert!(storage.load_chunk(coord).is_err());
    assert!(storage.is_fatal());
    assert!(storage.fatal_reason().is_some());

    assert!(
        storage
            .submit_checkpoint(SaveCheckpoint {
                chunks: vec![(ChunkCoord::new(3, 0, 0), Arc::clone(&chunk))],
                meta: meta.clone(),
                player_state: None,
            })
            .is_err()
    );
    assert!(
        storage
            .save_checkpoint_blocking(SaveCheckpoint {
                chunks: vec![(ChunkCoord::new(3, 0, 0), chunk)],
                meta: meta.clone(),
                player_state: None,
            })
            .is_err()
    );
    assert!(storage.save_meta(meta).is_err());
    assert!(storage.compact().is_err());
    assert_eq!(storage.saved_chunk_count(), 1);
    storage.close().unwrap();
}

#[test]
fn reopen_rejects_swapped_world_with_same_seed_and_different_instance_id() {
    let seed = DEFAULT_WORLD_SEED;
    let meta = WorldMeta::with_seed(seed);
    let coord_a = ChunkCoord::new(0, 0, 0);
    let coord_b = ChunkCoord::new(4, 0, 2);
    let idx = ChunkIndex::from_coords(2, 10, 2).unwrap();
    let chunk_brick = edit_single_block(&sample_chunk(), idx, TEST_BRICK);
    let chunk_wood = edit_single_block(&sample_chunk(), idx, TEST_WOOD);

    let dir_other = TempWorldDir::new("reopen_swap_other");
    let mut other_meta = meta.clone();
    other_meta.player_pos = [99.0, 40.0, -55.0];
    let other_player = PersistedPlayerState {
        play_mode: PersistedPlayMode::Creative,
        next_instance_id: 2,
        instances: vec![PersistedItemInstance {
            instance_id: 1,
            item_id: "core:soil".to_owned(),
            count: 9,
            x: 2,
            y: 3,
            rotated: false,
        }],
        ..PersistedPlayerState::default()
    };
    {
        let other = WorldStorage::create_new(&dir_other.path, meta.clone()).unwrap();
        other
            .save_checkpoint_blocking(SaveCheckpoint {
                chunks: vec![(coord_a, Arc::clone(&chunk_wood))],
                meta: other_meta.clone(),
                player_state: Some(other_player.clone()),
            })
            .unwrap();
        other.close().unwrap();
    }
    let other_db_bytes = fs::read(dir_other.path.join(REDB_FILE)).unwrap();

    let dir_main = TempWorldDir::new("reopen_swap_main");
    let fail_writes = Arc::new(AtomicBool::new(false));
    let fail_clone = Arc::clone(&fail_writes);
    let opener = Arc::new(move |db_path: &std::path::Path| {
        let backend = ToggleableFileBackend::open_path(db_path, Arc::clone(&fail_clone))?;
        redb::Builder::new()
            .set_cache_size(REDB_CACHE_BYTES)
            .set_check_integrity_on_open(true)
            .create_with_backend(backend)
            .map_err(|e| redb_err_to_io(e.into()))
    });
    let storage =
        WorldStorage::create_new_with_opener_for_test(&dir_main.path, meta.clone(), opener)
            .unwrap();
    storage
        .save_checkpoint_blocking(SaveCheckpoint {
            chunks: vec![(coord_a, Arc::clone(&chunk_brick))],
            meta: meta.clone(),
            player_state: None,
        })
        .unwrap();

    fail_writes.store(true, Ordering::SeqCst);
    let write_err = storage
        .save_checkpoint_blocking(SaveCheckpoint {
            chunks: vec![(coord_b, Arc::clone(&chunk_brick))],
            meta: meta.clone(),
            player_state: None,
        })
        .expect_err("transient write error must fail and drop handle");
    assert_eq!(write_err.kind(), io::ErrorKind::StorageFull);
    assert!(!storage.is_fatal());

    fs::write(dir_main.path.join(REDB_FILE), &other_db_bytes).unwrap();
    fail_writes.store(false, Ordering::SeqCst);

    let mut poisoned_meta = meta.clone();
    poisoned_meta.player_pos = [1.0, 2.0, 3.0];
    let swap_write_err = storage
        .save_checkpoint_blocking(SaveCheckpoint {
            chunks: vec![(coord_b, Arc::clone(&chunk_brick))],
            meta: poisoned_meta,
            player_state: Some(PersistedPlayerState {
                play_mode: PersistedPlayMode::Creative,
                next_instance_id: 2,
                instances: vec![PersistedItemInstance {
                    instance_id: 1,
                    item_id: "core:sand".to_owned(),
                    count: 1,
                    x: 0,
                    y: 0,
                    rotated: false,
                }],
                ..PersistedPlayerState::default()
            }),
        })
        .expect_err("swapped world_instance_id must be rejected on reopen write");
    assert_eq!(swap_write_err.kind(), io::ErrorKind::InvalidData);
    assert!(storage.is_fatal());
    assert!(storage.load_chunk(coord_a).is_err());
    storage.close().unwrap();

    assert_eq!(
        fs::read(dir_main.path.join(REDB_FILE)).unwrap(),
        other_db_bytes
    );
    let verify_other = WorldStorage::open_existing(&dir_main.path).unwrap();
    assert_eq!(verify_other.meta(), other_meta);
    assert_eq!(
        verify_other.load_player_state().unwrap().as_ref(),
        Some(&other_player)
    );
    assert!(verify_other.load_chunk(coord_b).unwrap().is_none());
    assert_eq!(
        verify_other
            .load_chunk(coord_a)
            .unwrap()
            .unwrap()
            .get(idx)
            .block,
        TEST_WOOD
    );
    verify_other.close().unwrap();
}

#[test]
fn save_meta_changing_seed_still_reopens_after_transient_write_io_error() {
    let initial_seed = DEFAULT_WORLD_SEED;
    let updated_seed = initial_seed ^ 0xA5A5_5A5A_1234_5678;
    let coord = ChunkCoord::new(3, 0, -2);
    let idx = ChunkIndex::from_coords(2, 10, 4).unwrap();
    let edited = edit_single_block(&sample_chunk(), idx, TEST_BRICK);

    let dir = TempWorldDir::new("seed_change_reopen_ok");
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

    let storage = WorldStorage::create_new_with_opener_for_test(
        &dir.path,
        WorldMeta::with_seed(initial_seed),
        opener,
    )
    .unwrap();
    let mut updated_meta = storage.meta();
    updated_meta.seed = updated_seed;
    storage.save_meta(updated_meta.clone()).unwrap();

    fail_writes.store(true, Ordering::SeqCst);
    let err = storage
        .save_checkpoint_blocking(SaveCheckpoint {
            chunks: vec![(coord, Arc::clone(&edited))],
            meta: updated_meta.clone(),
            player_state: None,
        })
        .expect_err("transient write failure must drop handle");
    assert_eq!(err.kind(), io::ErrorKind::StorageFull);
    assert!(!storage.is_fatal());

    fail_writes.store(false, Ordering::SeqCst);
    let saved = storage
        .save_checkpoint_blocking(SaveCheckpoint {
            chunks: vec![(coord, Arc::clone(&edited))],
            meta: updated_meta.clone(),
            player_state: None,
        })
        .expect("reopen after legitimate seed change must succeed");
    assert_eq!(saved, vec![coord]);
    assert_eq!(open_count.load(Ordering::SeqCst), 2);
    assert!(!storage.is_fatal());
    assert!(storage.last_save_error().is_none());
    storage.close().unwrap();

    let reopened = WorldStorage::open_existing(&dir.path).unwrap();
    assert_eq!(reopened.meta(), updated_meta);
    assert_eq!(
        reopened.load_chunk(coord).unwrap().unwrap().get(idx).block,
        TEST_BRICK
    );
    reopened.close().unwrap();
}

#[test]
fn cold_saved_chunk_reopen_io_error_latches_fatal_and_preserves_history() {
    let meta = WorldMeta::with_seed(DEFAULT_WORLD_SEED);
    let coord_a = ChunkCoord::new(1, 0, 1);
    let coord_b = ChunkCoord::new(2, 0, 2);
    let idx = ChunkIndex::from_coords(5, 11, 5).unwrap();
    let edited_a = edit_single_block(&sample_chunk(), idx, TEST_BRICK);
    let edited_b = edit_single_block(&sample_chunk(), idx, TEST_BRICK);

    let dir = TempWorldDir::new("cold_chunk_reopen_io_fatal");
    let fail_writes = Arc::new(AtomicBool::new(false));
    let fail_reopen = Arc::new(AtomicBool::new(false));
    let fail_writes_clone = Arc::clone(&fail_writes);
    let fail_reopen_clone = Arc::clone(&fail_reopen);
    let opener = Arc::new(move |db_path: &std::path::Path| {
        if fail_reopen_clone.load(Ordering::SeqCst) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "injected reopen io error",
            ));
        }
        let backend = ToggleableFileBackend::open_path(db_path, Arc::clone(&fail_writes_clone))?;
        redb::Builder::new()
            .set_cache_size(REDB_CACHE_BYTES)
            .set_check_integrity_on_open(true)
            .create_with_backend(backend)
            .map_err(|e| redb_err_to_io(e.into()))
    });

    let storage =
        WorldStorage::create_new_with_opener_for_test(&dir.path, meta.clone(), opener).unwrap();
    storage
        .save_checkpoint_blocking(SaveCheckpoint {
            chunks: vec![(coord_a, Arc::clone(&edited_a))],
            meta: meta.clone(),
            player_state: None,
        })
        .unwrap();

    fail_writes.store(true, Ordering::SeqCst);
    let write_err = storage
        .save_checkpoint_blocking(SaveCheckpoint {
            chunks: vec![(coord_b, Arc::clone(&edited_b))],
            meta: meta.clone(),
            player_state: None,
        })
        .expect_err("transient write failure must drop handle");
    assert_eq!(write_err.kind(), io::ErrorKind::StorageFull);
    assert!(!storage.is_fatal());

    fail_reopen.store(true, Ordering::SeqCst);
    let load_err = storage
        .load_chunk(coord_a)
        .expect_err("reopen failure on saved chunk must fail");
    assert_eq!(load_err.kind(), io::ErrorKind::PermissionDenied);
    assert!(storage.is_fatal());

    fail_reopen.store(false, Ordering::SeqCst);
    fail_writes.store(false, Ordering::SeqCst);
    assert!(
        storage
            .save_checkpoint_blocking(SaveCheckpoint {
                chunks: vec![(coord_a, Arc::new(sample_chunk()))],
                meta,
                player_state: None,
            })
            .is_err()
    );
    storage.close().unwrap();

    let reopened = WorldStorage::open_existing(&dir.path).unwrap();
    assert_eq!(
        reopened
            .load_chunk(coord_a)
            .unwrap()
            .unwrap()
            .get(idx)
            .block,
        TEST_BRICK
    );
    assert!(reopened.load_chunk(coord_b).unwrap().is_none());
    reopened.close().unwrap();
}

#[test]
fn open_existing_and_inspect_reject_corrupt_structured_player_state_record() {
    use redb::Database;

    use super::super::{
        codec::wrap_player_record_bytes,
        inspect::inspect_world_storage,
        redb_io::{PLAYER_STATE_KEY, PLAYER_STATE_TABLE},
    };

    let dir = TempWorldDir::new("corrupt_player_state_record");
    let storage =
        WorldStorage::create_new(&dir.path, WorldMeta::with_seed(DEFAULT_WORLD_SEED)).unwrap();
    storage.close().unwrap();

    // 有效 VDPR 头与 CRC32，但内部 TOML 结构非法（未知字段）。
    let bad_record = wrap_player_record_bytes(
        br#"play_mode = "survival"
inventory_width = 10
inventory_height = 8
next_instance_id = 1
instances = []
unknown_extra = 123
[dock]
active_slot = 0
entries = []
"#,
    );
    {
        let db = Database::open(dir.path.join(REDB_FILE)).unwrap();
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(PLAYER_STATE_TABLE).unwrap();
            table
                .insert(PLAYER_STATE_KEY, bad_record.as_slice())
                .unwrap();
        }
        txn.commit().unwrap();
    }

    let inspection = inspect_world_storage(&dir.path).unwrap();
    assert!(!inspection.valid_player_state);
    assert!(
        inspection
            .anomalies
            .iter()
            .any(|a| a.contains("corrupt db player_state record"))
    );

    let err = WorldStorage::open_existing(&dir.path)
        .err()
        .expect("open_existing must reject structurally invalid player_state");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    assert!(WorldStorage::is_confirmed_db_fault_error(&err));
}
