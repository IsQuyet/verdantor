use std::{
    fs, io,
    sync::{Arc, atomic::Ordering},
};

use redb::{Database, ReadableDatabase, ReadableTable, TableDefinition};
use voxel::{BlockId, ChunkCoord, ChunkIndex};

use super::{
    super::{
        CHUNK_DIFFS_TABLE, LEGACY_LOG_FILE, REDB_FILE, WorldMeta, WorldStorage,
        codec::{
            PLAYER_FORMAT_VERSION, PLAYER_RECORD_HEADER_SIZE, PLAYER_RECORD_MAGIC, crc32,
            crc32_update, encode_chunk_key,
        },
        inject_corrupt_chunk_record_for_test, inspect_world_storage,
        meta::{META_FILE, write_meta_atomic},
        redb_io::{META_TABLE, PLAYER_STATE_KEY, PLAYER_STATE_TABLE, WORLD_INSTANCE_ID_KEY},
    },
    fixtures::{
        TempWorldDir, brick_id, create_toggleable_file_storage, create_toggleable_memory_storage,
        edit_single_block,
    },
};
use crate::{ContentRegistry, PlayerProfile, TerrainConfig, TerrainGenerator};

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

    // 1c. 截断为非空垃圾前缀，绝不静默截断或覆盖重建。
    let truncated = b"GARBAGE_CORRUPTED_REDB_PREFIX".to_vec();
    fs::write(&db_path, &truncated).unwrap();
    assert!(WorldStorage::open_existing(&dir_corrupt.path).is_err());
    assert_eq!(fs::read(&db_path).unwrap(), truncated);

    // 1d. 0 字节损坏文件，绝不静默重建空库。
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
    inject_corrupt_chunk_record_for_test(&dir.path, bad_coord, &corrupt_payload);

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
fn previous_io_write_failure_recovers_on_retry_for_flush_and_save_meta() {
    let generator = TerrainGenerator::new(TerrainConfig::default());

    // Phase 1: save_meta 遭遇底层写 I/O 错误后不得污染 world.meta，解除故障重试可恢复落盘。
    let dir_meta = TempWorldDir::new("previous_io_meta");
    let (storage_meta, fail_meta) = create_toggleable_file_storage(
        &dir_meta.path,
        WorldMeta::with_seed(generator.config().seed),
    );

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
    let (storage_flush, fail_flush) = create_toggleable_file_storage(
        &dir_flush.path,
        WorldMeta::with_seed(generator.config().seed),
    );

    let c_ok = ChunkCoord::new(0, 0, 0);
    let c_retry = ChunkCoord::new(1, 0, 0);
    let chunk_ok = Arc::new(generator.generate_chunk(c_ok));
    let retry_idx = ChunkIndex::from_coords(3, 5, 3).unwrap();
    let chunk_retry = edit_single_block(&generator.generate_chunk(c_retry), retry_idx, brick_id());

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
    assert_eq!(loaded_retry.get(retry_idx).block, brick_id());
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
    inject_corrupt_chunk_record_for_test(&dir.path, known_bad, b"VDCK_BATCH_KNOWN_BAD");
    inject_corrupt_chunk_record_for_test(&dir.path, unread_bad, b"VDCK_BATCH_UNREAD_BAD");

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
    const FOREIGN_TABLE: TableDefinition<'_, &str, &str> = TableDefinition::new("foreign_sentinel");
    let dir = TempWorldDir::new("reopen_foreign_guard");
    let (storage, fail_writes) =
        create_toggleable_memory_storage(&dir.path, WorldMeta::with_seed(42));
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

    let idx = ChunkIndex::from_coords(1, 2, 3).unwrap();
    let template = generator.generate_chunk(coord_a);
    let chunk_a = edit_single_block(&template, idx, BlockId(11));
    let chunk_b1 = edit_single_block(&template, idx, BlockId(21));
    let chunk_b2 = edit_single_block(&template, idx, BlockId(22));
    let chunk_d = edit_single_block(&template, idx, BlockId(41));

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
    assert_eq!(saved_b.get(idx).block, BlockId(21));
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
    const SAME_SEED: u64 = 4242;
    let dir = TempWorldDir::new("same_seed_other_instance");
    let dir_other = TempWorldDir::new("other_instance_same_seed");

    // 创建同种子的另一份独立世界存档。
    {
        let other =
            WorldStorage::create_new(&dir_other.path, WorldMeta::with_seed(SAME_SEED)).unwrap();
        other.flush_and_shutdown().unwrap();
    }

    let (storage, fail_writes) =
        create_toggleable_memory_storage(&dir.path, WorldMeta::with_seed(SAME_SEED));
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
fn corrupt_or_invalid_player_state_fails_loudly_without_wiping_or_corrupting_terrain() {
    let dir = TempWorldDir::new("corrupt_player_state");
    let reg = ContentRegistry::builtin_core();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let coord = ChunkCoord::new(0, 0, 0);
    let voxel_idx = ChunkIndex::from_coords(5, 16, 5).unwrap();
    let edited = edit_single_block(&generator.generate_chunk(coord), voxel_idx, brick_id());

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
    let missing_player_err = WorldStorage::open_existing(&dir.path)
        .err()
        .expect("missing player_state record must fail open_existing");
    assert_eq!(missing_player_err.kind(), io::ErrorKind::InvalidData);
    assert!(WorldStorage::is_confirmed_db_fault_error(
        &missing_player_err
    ));
    // 缺少 world.meta 且 player_state 缺失时，真实打开仍必须返回确认主库故障，绝不静默重建默认档案。
    fs::remove_file(dir.path.join(META_FILE)).unwrap();
    let missing_meta_and_player_err = WorldStorage::open_existing(&dir.path)
        .err()
        .expect("missing meta and player_state must fail open_existing");
    assert!(WorldStorage::is_confirmed_db_fault_error(
        &missing_meta_and_player_err
    ));
}

#[test]
fn invalid_world_instance_id_length_fails_readonly_inspection_health_check_and_open() {
    let saves_root = TempWorldDir::new("invalid_instance_id_root");
    let reg = ContentRegistry::builtin_core();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let coord = ChunkCoord::new(0, 0, 0);
    let voxel_idx = ChunkIndex::from_coords(6, 16, 6).unwrap();
    let edited = edit_single_block(&generator.generate_chunk(coord), voxel_idx, brick_id());

    let world_dir = crate::create_world_dir(&saves_root.path, "id-check-world", 0xABCD_EF01, reg)
        .expect("create world dir");
    {
        let storage = WorldStorage::open_existing(&world_dir).unwrap();
        storage.mark_dirty(coord, Arc::clone(&edited));
        storage.flush_and_shutdown().unwrap();
    }

    let valid_id: [u8; 16] = {
        let db = Database::open(world_dir.join(REDB_FILE)).unwrap();
        let rtxn = db.begin_read().unwrap();
        let table = rtxn.open_table(META_TABLE).unwrap();
        let raw = table.get(WORLD_INSTANCE_ID_KEY).unwrap().unwrap();
        raw.value().try_into().expect("initial id must be 16 bytes")
    };

    for bad_id in [&[][..], &b"SHORT_ID"[..], &[0xAB_u8; 20][..]] {
        {
            let db = Database::open(world_dir.join(REDB_FILE)).unwrap();
            let txn = db.begin_write().unwrap();
            {
                let mut table = txn.open_table(META_TABLE).unwrap();
                table.insert(WORLD_INSTANCE_ID_KEY, bad_id).unwrap();
            }
            txn.commit().unwrap();
        }

        let db_before = fs::read(world_dir.join(REDB_FILE)).unwrap();

        // 1. 只读深度体检必须检出非法 world_instance_id 长度并记为异常。
        let inspection = inspect_world_storage(&world_dir).expect("inspect redb container");
        assert!(
            inspection
                .anomalies
                .iter()
                .any(|a| a.contains("world_instance_id")),
            "expected world_instance_id anomaly for len={}, got {:?}",
            bad_id.len(),
            inspection.anomalies
        );

        // 2. 打开入口必须返回 InvalidData 拦截打开，且绝不改写原数据库文件。
        let open_err = WorldStorage::open_existing(&world_dir)
            .err()
            .expect("invalid world_instance_id length must block open_existing");
        assert_eq!(open_err.kind(), io::ErrorKind::InvalidData);
        assert!(
            open_err.to_string().contains("world_instance_id"),
            "open_err={open_err}"
        );
        assert_eq!(fs::read(world_dir.join(REDB_FILE)).unwrap(), db_before);

        // 3. list_worlds 严格遵守无锁快路径不开库：world.meta 损坏或缺失时仅按文件存在性标为 Recoverable；
        //    在任意 world.meta 状态（完好/损坏/缺失）下，真实打开入口 open_existing 都必须返回确认主库故障。
        assert!(WorldStorage::is_confirmed_db_fault_error(&open_err));

        fs::write(world_dir.join(META_FILE), b"CORRUPT_META").unwrap();
        let listed_corrupt = crate::list_worlds(&saves_root.path);
        assert_eq!(listed_corrupt.len(), 1);
        assert!(listed_corrupt[0].is_recoverable());
        let err_corrupt = WorldStorage::open_existing(&world_dir)
            .err()
            .expect("invalid id with corrupt meta must fail open_existing");
        assert!(WorldStorage::is_confirmed_db_fault_error(&err_corrupt));
        assert!(
            err_corrupt.to_string().contains("world_instance_id"),
            "err_corrupt={err_corrupt}"
        );

        fs::remove_file(world_dir.join(META_FILE)).unwrap();
        let listed_missing = crate::list_worlds(&saves_root.path);
        assert_eq!(listed_missing.len(), 1);
        assert!(listed_missing[0].is_recoverable());
        let err_missing = WorldStorage::open_existing(&world_dir)
            .err()
            .expect("invalid id with missing meta must fail open_existing");
        assert!(WorldStorage::is_confirmed_db_fault_error(&err_missing));
        assert!(
            err_missing.to_string().contains("world_instance_id"),
            "err_missing={err_missing}"
        );
        assert_eq!(fs::read(world_dir.join(REDB_FILE)).unwrap(), db_before);
    }

    // 4. 恢复合法 16 字节 world_instance_id 后：无 world.meta 时判为 Recoverable，打开重建后回到 Healthy 且数据无损。
    {
        let db = Database::open(world_dir.join(REDB_FILE)).unwrap();
        let txn = db.begin_write().unwrap();
        {
            let mut table = txn.open_table(META_TABLE).unwrap();
            table
                .insert(WORLD_INSTANCE_ID_KEY, valid_id.as_slice())
                .unwrap();
        }
        txn.commit().unwrap();
    }
    let recoverable = crate::list_worlds(&saves_root.path);
    assert_eq!(recoverable.len(), 1);
    assert!(recoverable[0].is_recoverable());
    assert_eq!(recoverable[0].seed(), None);

    let reopened =
        WorldStorage::open_existing(&world_dir).expect("reopen after restoring valid id");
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

    let clean_inspect = inspect_world_storage(&world_dir).unwrap();
    assert!(
        clean_inspect.anomalies.is_empty(),
        "anomalies={:?}",
        clean_inspect.anomalies
    );
    let healthy = crate::list_worlds(&saves_root.path);
    assert_eq!(healthy.len(), 1);
    assert!(healthy[0].is_healthy());
}

#[test]
fn table_type_mismatch_and_magic_truncated_redb_classify_as_confirmed_db_faults() {
    use redb::MultimapTableDefinition;

    let reg = ContentRegistry::builtin_core();

    // 1. world_meta 表键值类型不符（触发 redb::TableError::TableTypeMismatch）：
    //    open_existing 返回 InvalidData，is_confirmed_db_fault_error 必须确认为主库故障。
    let dir_meta_mismatch = TempWorldDir::new("table_mismatch_meta");
    write_meta_atomic(&dir_meta_mismatch.path, &WorldMeta::with_seed(101)).unwrap();
    {
        const WRONG_META_TABLE: TableDefinition<'_, &str, u64> = TableDefinition::new("world_meta");
        let db = Database::create(dir_meta_mismatch.path.join(REDB_FILE)).unwrap();
        let txn = db.begin_write().unwrap();
        {
            let mut t = txn.open_table(WRONG_META_TABLE).unwrap();
            t.insert("world_meta", 42).unwrap();
        }
        txn.commit().unwrap();
    }
    let meta_mismatch_err = WorldStorage::open_existing(&dir_meta_mismatch.path)
        .err()
        .expect("TableTypeMismatch on world_meta must fail open_existing");
    assert_eq!(meta_mismatch_err.kind(), io::ErrorKind::InvalidData);
    assert!(WorldStorage::is_confirmed_db_fault_error(
        &meta_mismatch_err
    ));

    // 2. chunk_diffs 表键值类型不符（合法 world_meta + player_state，但 chunk_diffs 触发 TableTypeMismatch）：
    //    同样必须归类为 InvalidData 与确认主库故障。
    let dir_chunk_mismatch = TempWorldDir::new("table_mismatch_chunk");
    let valid_world =
        crate::create_world_dir(&dir_chunk_mismatch.path, "mismatch-chunk", 202, reg).unwrap();
    {
        const WRONG_CHUNK_TABLE: TableDefinition<'_, u64, u64> =
            TableDefinition::new("chunk_diffs");
        let db = Database::open(valid_world.join(REDB_FILE)).unwrap();
        let txn = db.begin_write().unwrap();
        assert!(txn.delete_table(CHUNK_DIFFS_TABLE).unwrap());
        {
            let mut t = txn.open_table(WRONG_CHUNK_TABLE).unwrap();
            t.insert(1, 2).unwrap();
        }
        txn.commit().unwrap();
    }
    let chunk_mismatch_err = WorldStorage::open_existing(&valid_world)
        .err()
        .expect("TableTypeMismatch on chunk_diffs must fail open_existing");
    assert_eq!(chunk_mismatch_err.kind(), io::ErrorKind::InvalidData);
    assert!(WorldStorage::is_confirmed_db_fault_error(
        &chunk_mismatch_err
    ));

    // 3. world_meta 被误建为 multimap 表（触发 TableIsMultimap）：必须归类为确认主库故障。
    let dir_multimap = TempWorldDir::new("table_is_multimap");
    write_meta_atomic(&dir_multimap.path, &WorldMeta::with_seed(303)).unwrap();
    {
        const MULTIMAP_META: MultimapTableDefinition<'_, &str, &[u8]> =
            MultimapTableDefinition::new("world_meta");
        let db = Database::create(dir_multimap.path.join(REDB_FILE)).unwrap();
        let txn = db.begin_write().unwrap();
        {
            let mut t = txn.open_multimap_table(MULTIMAP_META).unwrap();
            t.insert("world_meta", &b"bad"[..]).unwrap();
        }
        txn.commit().unwrap();
    }
    let multimap_err = WorldStorage::open_existing(&dir_multimap.path)
        .err()
        .expect("TableIsMultimap must fail open_existing");
    assert_eq!(multimap_err.kind(), io::ErrorKind::InvalidData);
    assert!(WorldStorage::is_confirmed_db_fault_error(&multimap_err));

    // 4. 完整库头下仅截去末尾 1 字节（只读报 RepairAborted 放行后，读写完整性校验返回 Corrupted）：
    //    open_existing 必须返回确认主库故障，绝不误当作瞬态或静默忽略。
    let dir_tail_trunc = TempWorldDir::new("tail_truncated_one_byte");
    let tail_world = crate::create_world_dir(&dir_tail_trunc.path, "tail-trunc", 403, reg).unwrap();
    let tail_redb_path = tail_world.join(REDB_FILE);
    let mut tail_bytes = fs::read(&tail_redb_path).unwrap();
    tail_bytes.pop();
    fs::write(&tail_redb_path, &tail_bytes).unwrap();
    let tail_err = WorldStorage::open_existing(&tail_world)
        .err()
        .expect("1-byte tail truncated redb must fail open_existing");
    assert!(WorldStorage::is_confirmed_db_fault_error(&tail_err));

    // 5. 截断至仅剩合法 9 字节 redb 魔数（触发 io::ErrorKind::UnexpectedEof）：
    //    open_existing 必须拒开且不改写原文件，is_confirmed_db_fault_error 必须确认为主库故障。
    let dir_trunc = TempWorldDir::new("magic_truncated_eof");
    let trunc_world = crate::create_world_dir(&dir_trunc.path, "trunc-magic", 404, reg).unwrap();
    let redb_path = trunc_world.join(REDB_FILE);
    let full_bytes = fs::read(&redb_path).unwrap();
    let magic_only = full_bytes[..9].to_vec();
    fs::write(&redb_path, &magic_only).unwrap();

    let open_trunc_err = WorldStorage::open_existing(&trunc_world)
        .err()
        .expect("9-byte truncated redb must fail open_existing");
    assert!(matches!(
        open_trunc_err.kind(),
        io::ErrorKind::UnexpectedEof | io::ErrorKind::InvalidData
    ));
    assert!(WorldStorage::is_confirmed_db_fault_error(&open_trunc_err));
    assert_eq!(fs::read(&redb_path).unwrap(), magic_only);
}
