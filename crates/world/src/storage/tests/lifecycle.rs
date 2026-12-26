use std::{
    fs,
    io::{self, Write},
};

use redb::{Database, ReadOnlyDatabase, ReadableDatabase, TableDefinition};
use voxel::{ChunkCoord, ChunkIndex};

use super::{
    super::{
        LEGACY_LOG_FILE, META_FILE, META_TMP_FILE, REDB_CACHE_BYTES, REDB_FILE, SaveCheckpoint,
        WorldMeta, WorldStorage,
        codec::crc32,
        init_new_db_tables,
        meta::{
            MAX_WORLD_DISPLAY_NAME_BYTES, META_FORMAT_VERSION, META_SIZE, MetaReadOutcome,
            read_meta_outcome, write_initial_meta_exclusive, write_initial_meta_exclusive_with,
            write_meta_atomic,
        },
        redb_err_to_io,
        redb_io::{META_RECORD_KEY, META_TABLE},
        rollback_created_files,
    },
    fixtures::{TempWorldDir, assert_meta_sidecar_unchanged, brick_id, edit_single_block},
};
use crate::{TerrainConfig, TerrainGenerator};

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
    assert!(initial.display_name.is_empty());

    let updated = WorldMeta {
        format_version: META_FORMAT_VERSION,
        seed: custom_seed,
        player_pos: [-12.5, 42.25, 19.75],
        player_yaw_pitch: [1.35, -0.45],
        walk_mode: true,
        display_name: "我的世界 CON 1!".to_owned(),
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
fn shutdown_without_flush_discards_pending_chunks_without_writing() {
    let dir = TempWorldDir::new("discard_pending");
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let coord = ChunkCoord::new(0, 0, 0);
    let edited = edit_single_block(
        &generator.generate_chunk(coord),
        ChunkIndex::from_coords(4, 10, 4).unwrap(),
        brick_id(),
    );

    {
        let storage =
            WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed))
                .unwrap();
        {
            // Hold a queued checkpoint without allowing a blocking flush; shutdown_without_flush drops it.
            let mut state = storage.shared.lock().unwrap();
            state.in_flight_count = 1;
            state.busy = true;
            state.in_flight = Some(SaveCheckpoint {
                chunks: vec![(coord, edited)],
                meta: storage.meta(),
                player: None,
            });
        }
        assert_eq!(storage.stats().pending_dirty, 1);
        storage.shutdown_without_flush();
        assert_eq!(storage.stats().pending_dirty, 0);
        // Subsequent Drop (`close`) must be a clean no-op.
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
        display_name: "权威世界".to_owned(),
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
fn open_existing_rejects_missing_redb_without_creating_blank_db() {
    let dir = TempWorldDir::new("missing_redb_existing");
    let meta = WorldMeta::with_seed(0x1234_5678_9ABC_DEF0);
    {
        let storage = WorldStorage::create_new(&dir.path, meta).unwrap();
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
    assert_meta_sidecar_unchanged(&dir.path, &meta_bytes_before);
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
    let open_file_backend = |file| {
        redb::Builder::new()
            .set_cache_size(REDB_CACHE_BYTES)
            .create_with_backend(redb::backends::FileBackend::new(file))
            .map_err(|e| redb_err_to_io(e.into()))
    };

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
        None,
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
        open_file_backend,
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
        None,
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
        open_file_backend,
        init_new_db_tables,
        |meta_path, encoded| {
            fs::write(meta_path, b"PREEXISTING_META_SENTINEL").map_err(|e| (e, false))?;
            fs::write(&tmp_preexisting, b"PREEXISTING_TMP_SENTINEL").map_err(|e| (e, false))?;
            write_initial_meta_exclusive(meta_path, encoded)
        },
        None,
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

fn build_v1_meta_bytes(seed: u64) -> Vec<u8> {
    let mut buf = vec![0_u8; META_SIZE];
    buf[0..4].copy_from_slice(b"VDMT");
    buf[4..8].copy_from_slice(&1_u32.to_le_bytes());
    buf[8..16].copy_from_slice(&seed.to_le_bytes());
    for (i, val) in [8.0_f32, 15.5, 8.0].iter().enumerate() {
        buf[16 + i * 4..20 + i * 4].copy_from_slice(&val.to_le_bytes());
    }
    for (i, val) in [-0.25_f32, -0.22].iter().enumerate() {
        buf[28 + i * 4..32 + i * 4].copy_from_slice(&val.to_le_bytes());
    }
    buf[36] = 0;
    let sum = crc32(&buf[0..37]);
    buf[37..41].copy_from_slice(&sum.to_le_bytes());
    buf.extend_from_slice(b"VDPL");
    buf.extend_from_slice(&0_u32.to_le_bytes());
    buf.extend_from_slice(&0_u32.to_le_bytes());
    let trailer_crc = crc32(&buf[META_SIZE..]);
    buf.extend_from_slice(&trailer_crc.to_le_bytes());
    buf
}

#[test]
fn v1_meta_and_redb_are_explicitly_rejected_and_display_name_bounds_enforced() {
    // 1. 合法 v1 world.meta（正确魔数与 CRC32）必须被 decode 拒绝，并由 read_meta_outcome 标为 UnsupportedVersion(1)。
    let v1_bytes = build_v1_meta_bytes(0x1122_3344_5566_7788);
    let err = WorldMeta::decode(&v1_bytes).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    assert!(err.to_string().contains("v1"), "err={err}");

    let v1_dir = TempWorldDir::new("v1_meta_redb");
    {
        let storage = WorldStorage::create_new(&v1_dir.path, WorldMeta::with_seed(42)).unwrap();
        storage.flush_and_shutdown().unwrap();
    }
    // 写入 v1 world.meta 并把 world.redb 内的 world_meta 记录替换为 v1 字节。
    fs::write(v1_dir.path.join(META_FILE), &v1_bytes).unwrap();
    assert!(matches!(
        read_meta_outcome(&v1_dir.path),
        MetaReadOutcome::UnsupportedVersion(1)
    ));
    {
        let db = Database::open(v1_dir.path.join(REDB_FILE)).unwrap();
        let txn = db.begin_write().unwrap();
        {
            let mut t = txn.open_table(META_TABLE).unwrap();
            t.insert(META_RECORD_KEY, v1_bytes.as_slice()).unwrap();
        }
        txn.commit().unwrap();
    }
    let open_err = WorldStorage::open_existing(&v1_dir.path)
        .err()
        .expect("open_existing must reject v1 world.redb");
    assert_eq!(open_err.kind(), io::ErrorKind::InvalidData);
    assert!(WorldStorage::is_confirmed_db_fault_error(&open_err));
    assert!(open_err.to_string().contains("v1"), "open_err={open_err}");

    // 2. display_name 控制字符与超长字节上限必须在 encode 与 decode 两端拦截，且尾段 CRC32 覆盖保护 display_name。
    for bad_name in [
        "bad\0name".to_owned(),
        "bad\nname".to_owned(),
        "bad\rname".to_owned(),
        "a".repeat(MAX_WORLD_DISPLAY_NAME_BYTES + 1),
    ] {
        let bad_meta = WorldMeta {
            display_name: bad_name,
            ..WorldMeta::with_seed(7)
        };
        assert_eq!(
            bad_meta.encode().unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
    }

    let valid_meta = WorldMeta {
        display_name: "我的世界".to_owned(),
        ..WorldMeta::with_seed(99)
    };
    let mut tampered = valid_meta.encode().unwrap();
    // 篡改尾段中 display_name 字节（未更新 trailer CRC）。
    let name_pos = tampered.len() - 4 - "我的世界".len();
    tampered[name_pos] ^= 0x01;
    let crc_err = WorldMeta::decode(&tampered).unwrap_err();
    assert_eq!(crc_err.kind(), io::ErrorKind::InvalidData);
    assert!(crc_err.to_string().contains("CRC32"), "crc_err={crc_err}");

    // 构造合法 trailer CRC 但包含 '\0' 的恶意 display_name 字节，decode 仍须拒绝。
    let ascii_meta = WorldMeta {
        display_name: "abcd".to_owned(),
        ..WorldMeta::with_seed(99)
    };
    let mut forged = ascii_meta.encode().unwrap();
    let ascii_pos = forged.len() - 4 - "abcd".len();
    let crc_off = forged.len() - 4;
    forged[ascii_pos] = b'\0';
    let new_crc = crc32(&forged[META_SIZE..crc_off]);
    forged[crc_off..].copy_from_slice(&new_crc.to_le_bytes());
    let ctrl_err = WorldMeta::decode(&forged).unwrap_err();
    assert_eq!(ctrl_err.kind(), io::ErrorKind::InvalidData);
    assert!(
        ctrl_err.to_string().contains("control"),
        "ctrl_err={ctrl_err}"
    );
}
