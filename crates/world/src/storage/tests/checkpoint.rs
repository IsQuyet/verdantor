use std::{fs, io, sync::Arc};

use voxel::{ChunkCoord, ChunkIndex};

use super::{
    super::{
        META_TMP_FILE, REDB_BAK_FILE, REDB_FILE, SaveCheckpoint, WorldMeta, WorldStorage,
        inject_corrupt_chunk_record_for_test,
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

    // 1. 瞬态写盘失败（非有限坐标）回滚单笔事务并退回脏块坐标，不进入 fatal_error。
    let mut bad_meta = meta.clone();
    bad_meta.player_yaw_pitch[0] = f32::NAN;
    let err = storage
        .save_checkpoint_blocking(SaveCheckpoint {
            chunks: vec![(coord, Arc::clone(&edited))],
            meta: bad_meta,
            player: Some(profile.clone()),
        })
        .expect_err("non-finite meta must fail checkpoint");
    assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    assert!(!storage.is_fatal());
    assert!(storage.last_save_error().is_some());
    assert_eq!(storage.saved_chunk_count(), 0);
    assert!(storage.load_chunk(coord).unwrap().is_none());

    // 2. 旁侧 world.meta.tmp 障碍触发后台 Checkpoint 失败：退回坐标并保留错误，仍可恢复。
    let barrier = dir.path.join(META_TMP_FILE);
    fs::create_dir_all(&barrier).unwrap();
    assert!(matches!(
        storage.submit_checkpoint(SaveCheckpoint {
            chunks: vec![(coord, Arc::clone(&edited))],
            meta: meta.clone(),
            player: Some(profile.clone()),
        }),
        Ok(true)
    ));
    let (returned, fail_err) = storage
        .wait_in_flight_checkpoint()
        .expect("background result present")
        .expect_err("barrier must fail background checkpoint");
    assert_eq!(returned, vec![coord]);
    assert!(!fail_err.to_string().is_empty());
    assert!(!storage.is_fatal());
    assert!(storage.last_save_error().is_some());
    assert_eq!(storage.saved_chunk_count(), 0);

    // 3. 障碍移除后再次提交成功，自动清除 last_save_error 且同时原子落盘三表。
    fs::remove_dir(&barrier).unwrap();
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
    assert!(dir.path.join(REDB_BAK_FILE).is_file());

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
fn corrupt_chunk_record_latches_fatal_stops_writes_and_never_overwrites_backup() {
    let dir = TempWorldDir::new("fatal_preserves_bak");
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let coord = ChunkCoord::new(0, 0, 0);
    let chunk = Arc::new(generator.generate_chunk(coord));
    let meta = WorldMeta::with_seed(generator.config().seed);

    {
        let s = WorldStorage::create_new(&dir.path, meta.clone()).unwrap();
        s.save_checkpoint_blocking(SaveCheckpoint {
            chunks: vec![(coord, Arc::clone(&chunk))],
            meta: meta.clone(),
            player: None,
        })
        .unwrap();
        s.close().unwrap();
    }

    let bak_path = dir.path.join(REDB_BAK_FILE);
    assert!(
        bak_path.is_file(),
        "healthy close must create world.redb.bak"
    );
    let bak_sentinel = b"GOOD_BACKUP_SENTINEL".to_vec();
    fs::write(&bak_path, &bak_sentinel).unwrap();

    // 注入损坏 chunk_diffs 记录：打开仍能读表索引，但首次 load_chunk 必须锁存 fatal_error、
    // 禁止后续一切写入且 close() 绝不覆写已有 world.redb.bak。
    inject_corrupt_chunk_record_for_test(&dir.path, coord, b"CORRUPT_VDCK_RECORD");

    // 先验证坏库头打开同样绝不覆写已有 .bak。
    let corrupt_header_dir = TempWorldDir::new("corrupt_header_bak");
    {
        let s = WorldStorage::create_new(&corrupt_header_dir.path, meta.clone()).unwrap();
        s.close().unwrap();
    }
    let header_bak = corrupt_header_dir.path.join(REDB_BAK_FILE);
    fs::write(&header_bak, &bak_sentinel).unwrap();
    let db_path = corrupt_header_dir.path.join(REDB_FILE);
    let mut bytes = fs::read(&db_path).unwrap();
    bytes[0] ^= 0xFF;
    fs::write(&db_path, &bytes).unwrap();
    assert!(WorldStorage::open_existing(&corrupt_header_dir.path).is_err());
    assert_eq!(
        fs::read(&header_bak).unwrap(),
        bak_sentinel,
        "opening corrupt main db must never overwrite world.redb.bak"
    );

    // 再验证运行期损坏记录触发 fatal_error。
    let storage = WorldStorage::open_existing(&dir.path).unwrap();
    // open_existing succeeded on healthy schema, now reset sentinel to test fatal-close guard!
    fs::write(&bak_path, &bak_sentinel).unwrap();
    assert!(storage.load_chunk(coord).is_err());
    assert!(storage.is_fatal());
    assert!(storage.fatal_reason().is_some());

    let rejected = storage.submit_checkpoint(SaveCheckpoint {
        chunks: vec![(ChunkCoord::new(3, 0, 0), Arc::clone(&chunk))],
        meta: meta.clone(),
        player: None,
    });
    assert!(
        rejected.is_err(),
        "fatal storage must reject submit_checkpoint"
    );
    assert!(
        storage
            .save_checkpoint_blocking(SaveCheckpoint {
                chunks: vec![(ChunkCoord::new(3, 0, 0), chunk)],
                meta,
                player: None,
            })
            .is_err(),
        "fatal storage must reject save_checkpoint_blocking"
    );
    storage.close().unwrap();
    assert_eq!(
        fs::read(&bak_path).unwrap(),
        bak_sentinel,
        "closing fatal storage must never overwrite world.redb.bak"
    );
}
