use std::{
    fs::{self, OpenOptions},
    io::{self, Write},
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
    time::Duration,
};

use redb::StorageBackend;
use voxel::{ChunkCoord, ChunkIndex};

use super::{
    super::{
        BATCH_FLUSH_CHUNKS, META_TMP_FILE, REDB_FILE, WorldMeta, WorldStorage,
        inject_corrupt_chunk_record_for_test, inspect_world_storage,
    },
    fixtures::{
        TempWorldDir, assert_reopened_block_meta_profile, brick_id, commit_paused_baseline,
        create_toggleable_file_storage, edit_single_block, open_redb_file,
        read_committed_db_snapshot, read_disk_db_snapshot, run_with_timeout,
    },
};
use crate::{
    BLOCK_AIR, ContentRegistry, MaterialForm, MoveOutcome, PlacementContext, PlacementShape,
    PlayMode, PlayerProfile, SculptContext, SculptMode, TerrainConfig, TerrainGenerator,
};

#[test]
fn commit_snapshot_atomically_commits_or_rolls_back_terrain_meta_and_player_on_backend_fault() {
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
    let chunk_v0 = edit_single_block(&generator.generate_chunk(coord), voxel_idx, brick_id());
    let chunk_v1 = edit_single_block(&chunk_v0, voxel_idx, BLOCK_AIR);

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
    let open_faultable = |dir: &TempWorldDir| {
        let fail = Arc::new(AtomicBool::new(false));
        let allow_partial = Arc::new(AtomicUsize::new(1));
        let partial_done = Arc::new(AtomicUsize::new(0));
        let storage = WorldStorage::create_with_backend(
            &dir.path,
            WorldMeta::with_seed(generator.config().seed),
            FaultableFileBackend {
                inner: redb::backends::FileBackend::new(open_redb_file(&dir.path)),
                fail_active: Arc::clone(&fail),
                allow_partial_writes: Arc::clone(&allow_partial),
                partial_writes_done: Arc::clone(&partial_done),
            },
        )
        .unwrap();
        (storage, fail, partial_done)
    };

    // Case 1: 事务提交写到一半（部分数据页已写入，提交头前发生 I/O 错误）后放弃（模拟掉电/崩盘）-> 地形块、位姿、背包与快捷栏严格回滚到 V0，零复制零丢物。
    let dir_abort = TempWorldDir::new("acid_rollback_abort");
    let (storage_abort, fail_abort, partial_done_abort) = open_faultable(&dir_abort);

    let meta_v0 = make_meta(storage_abort.meta(), [10.0, 20.0, 30.0], [0.5, -0.1], true);
    let meta_v1 = make_meta(storage_abort.meta(), [50.0, 60.0, 70.0], [1.2, -0.3], false);
    commit_paused_baseline(
        &storage_abort,
        &[(coord, Arc::clone(&chunk_v0))],
        meta_v0.clone(),
        &profile_v0,
        true,
    );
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
    assert_reopened_block_meta_profile(
        &dir_abort.path,
        coord,
        voxel_idx,
        brick_id(),
        &meta_v0,
        &profile_v0,
        reg,
    );
    assert!(!dir_abort.path.join("player.toml").exists());

    let inspect = inspect_world_storage(&dir_abort.path).expect("inspect after rollback");
    assert!(inspect.anomalies.is_empty(), "{:?}", inspect.anomalies);
    assert!(inspect.valid_player_state);

    // Case 2: 中途故障解除后重试 commit_snapshot -> 重开句柄并在单笔事务内完整提交 V1。
    let dir_retry = TempWorldDir::new("acid_rollback_retry");
    let (storage_retry, fail_retry, _) = open_faultable(&dir_retry);

    let r_meta_v0 = make_meta(storage_retry.meta(), [10.0, 20.0, 30.0], [0.5, -0.1], true);
    let r_meta_v1 = make_meta(storage_retry.meta(), [50.0, 60.0, 70.0], [1.2, -0.3], false);
    commit_paused_baseline(
        &storage_retry,
        &[(coord, Arc::clone(&chunk_v0))],
        r_meta_v0.clone(),
        &profile_v0,
        true,
    );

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

    assert_reopened_block_meta_profile(
        &dir_retry.path,
        coord,
        voxel_idx,
        BLOCK_AIR,
        &r_meta_v1,
        &profile_v1,
        reg,
    );
    assert!(!dir_retry.path.join("player.toml").exists());
}

#[test]
fn staged_player_profile_commits_atomically_with_background_chunk_flush() {
    let dir = TempWorldDir::new("staged_player_flush");
    let reg = ContentRegistry::builtin_core();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let coord = ChunkCoord::new(0, 0, 0);
    let voxel_idx = ChunkIndex::from_coords(2, 16, 2).unwrap();
    let edited = edit_single_block(&generator.generate_chunk(coord), voxel_idx, brick_id());

    let mut profile = PlayerProfile::default();
    assert_eq!(profile.inventory.add_item("core:brick", 7, reg), 0);

    let initial_meta = {
        let storage =
            WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed))
                .unwrap();
        let initial_meta = storage.meta();
        assert_eq!(initial_meta.seed, generator.config().seed);
        storage.set_test_pause_writer(true);
        storage.mark_dirty(coord, edited);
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
        initial_meta
    };

    assert!(!dir.path.join("player.toml").exists());
    assert_reopened_block_meta_profile(
        &dir.path,
        coord,
        voxel_idx,
        brick_id(),
        &initial_meta,
        &profile,
        reg,
    );
}

#[test]
fn edit_tx_blocks_background_autosave_split_across_coalesce_window_and_batch_threshold() {
    let dir = TempWorldDir::new("edit_tx_barrier_no_split");
    let reg = ContentRegistry::builtin_core();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let coord = ChunkCoord::new(0, 0, 0);
    let voxel_idx = ChunkIndex::from_coords(4, 16, 4).unwrap();
    let chunk_v0 = edit_single_block(&generator.generate_chunk(coord), voxel_idx, brick_id());
    let chunk_v1 = edit_single_block(&chunk_v0, voxel_idx, BLOCK_AIR);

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

    commit_paused_baseline(
        &storage,
        &[(coord, Arc::clone(&chunk_v0))],
        meta_v0.clone(),
        &profile_v0,
        false,
    );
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
    let reg = ContentRegistry::builtin_core();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let coord = ChunkCoord::new(0, 0, 0);
    let voxel_idx = ChunkIndex::from_coords(6, 16, 6).unwrap();
    let chunk_v0 = edit_single_block(&generator.generate_chunk(coord), voxel_idx, brick_id());
    let chunk_v1 = edit_single_block(&chunk_v0, voxel_idx, BLOCK_AIR);
    let profile_v0 = PlayerProfile::default();
    let mut profile_v1 = profile_v0.clone();
    assert_eq!(profile_v1.inventory.add_item("core:brick", 1, reg), 0);

    // Case A: 底层 I/O 故障导致显式 commit_snapshot 失败，调用方不重提；验证三表均留在 V0/P0，
    // 故障解除后后台自动重试必须成对提交地形+位姿+背包。
    let dir_io = TempWorldDir::new("failed_snapshot_bg_retry_io");
    let (storage_io, fail_flag) =
        create_toggleable_file_storage(&dir_io.path, WorldMeta::with_seed(generator.config().seed));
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

    commit_paused_baseline(
        &storage_io,
        &[(coord, Arc::clone(&chunk_v0))],
        meta_v0.clone(),
        &profile_v0,
        true,
    );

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

    assert_reopened_block_meta_profile(
        &dir_io.path,
        coord,
        voxel_idx,
        BLOCK_AIR,
        &meta_v1,
        &profile_v1,
        reg,
    );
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
    commit_paused_baseline(
        &storage_sc,
        &[(coord, Arc::clone(&chunk_v0))],
        sc_meta_v0.clone(),
        &profile_v0,
        true,
    );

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

    assert_reopened_block_meta_profile(
        &dir_sidecar.path,
        coord,
        voxel_idx,
        BLOCK_AIR,
        &sc_meta_v1,
        &profile_v1,
        reg,
    );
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

    let chunk_v0 = edit_single_block(&generator.generate_chunk(good_1), voxel_idx, brick_id());
    let chunk_v1 = edit_single_block(&chunk_v0, voxel_idx, BLOCK_AIR);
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
            commit_paused_baseline(
                &s,
                &[
                    (good_1, Arc::clone(&chunk_v0)),
                    (good_2, Arc::clone(&chunk_v0)),
                    (bad_bg, Arc::clone(&chunk_v0)),
                    (bad_snap, Arc::clone(&chunk_v0)),
                ],
                m0.clone(),
                &profile_v0,
                false,
            );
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

        assert_reopened_block_meta_profile(
            &dir.path,
            good_1,
            voxel_idx,
            brick_id(),
            &meta_v0,
            &profile_v0,
            reg,
        );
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
        assert_reopened_block_meta_profile(
            &dir.path,
            good_2,
            voxel_idx,
            brick_id(),
            &meta_v0,
            &profile_v0,
            reg,
        );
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
        assert_reopened_block_meta_profile(
            &dir.path,
            good_1,
            voxel_idx,
            brick_id(),
            &meta_v0,
            &profile_v0,
            reg,
        );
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

    let chunk_v0 = edit_single_block(&generator.generate_chunk(c1), voxel_idx, brick_id());
    let chunk_v1 = edit_single_block(&chunk_v0, voxel_idx, BLOCK_AIR);
    let chunk_v2 = edit_single_block(&chunk_v0, voxel_idx, BLOCK_AIR);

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
    commit_paused_baseline(
        &storage,
        &[(c1, Arc::clone(&chunk_v0)), (c2, Arc::clone(&chunk_v0))],
        meta_v0,
        &profile_v0,
        true,
    );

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

    let chunk_v0 = edit_single_block(&generator.generate_chunk(c_a), voxel_idx, brick_id());
    let chunk_v1 = edit_single_block(&chunk_v0, voxel_idx, BLOCK_AIR);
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
        commit_paused_baseline(
            &s,
            &[(c_a, Arc::clone(&chunk_v0)), (c_b, Arc::clone(&chunk_v0))],
            m0.clone(),
            &profile_v0,
            false,
        );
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

        assert_reopened_block_meta_profile(
            &dir.path,
            c_a,
            voxel_idx,
            brick_id(),
            &m0,
            &profile_v0,
            reg,
        );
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

        assert_reopened_block_meta_profile(
            &dir.path,
            c_b,
            voxel_idx,
            BLOCK_AIR,
            &m1,
            &profile_v1,
            reg,
        );
    }
}

#[test]
fn commit_snapshot_pure_sync_data_fault_rolls_back_and_recovers() {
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
    let chunk_v0 = edit_single_block(&generator.generate_chunk(coord), voxel_idx, brick_id());
    let chunk_v1 = edit_single_block(&chunk_v0, voxel_idx, BLOCK_AIR);
    let profile_v0 = PlayerProfile::default();
    let mut profile_v1 = profile_v0.clone();
    assert_eq!(profile_v1.inventory.add_item("core:brick", 1, reg), 0);

    let open_volatile = |dir: &TempWorldDir| {
        let fail = Arc::new(AtomicBool::new(false));
        let sync_hits = Arc::new(AtomicUsize::new(0));
        let writes = Arc::new(AtomicUsize::new(0));
        let storage = WorldStorage::create_with_backend(
            &dir.path,
            WorldMeta::with_seed(generator.config().seed),
            VolatileSyncFaultBackend {
                disk_path: dir.path.join(REDB_FILE),
                buf: Mutex::new(Vec::new()),
                fail_sync: Arc::clone(&fail),
                sync_faults_triggered: Arc::clone(&sync_hits),
                writes_during_fault: Arc::clone(&writes),
            },
        )
        .unwrap();
        (storage, fail, sync_hits, writes)
    };

    // Case 1: 纯 sync_data 故障（write/set_len 全部放行，易失写回缓存因刷盘失败丢失）-> 严格回滚到 V0，重开零异常。
    let dir_abort = TempWorldDir::new("pure_sync_data_abort");
    let (storage_abort, fail_abort, sync_hits_abort, writes_abort) = open_volatile(&dir_abort);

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
    commit_paused_baseline(
        &storage_abort,
        &[(coord, Arc::clone(&chunk_v0))],
        meta_v0.clone(),
        &profile_v0,
        true,
    );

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

    assert_reopened_block_meta_profile(
        &dir_abort.path,
        coord,
        voxel_idx,
        brick_id(),
        &meta_v0,
        &profile_v0,
        reg,
    );
    let inspect_abort = inspect_world_storage(&dir_abort.path).unwrap();
    assert!(
        inspect_abort.anomalies.is_empty(),
        "{:?}",
        inspect_abort.anomalies
    );

    // Case 2: 纯 sync_data 故障解除后重试 -> 故障瞬间三表均为 V0/P0，重开磁盘句柄后完整恢复并提交 V1/P1。
    let dir_retry = TempWorldDir::new("pure_sync_data_retry");
    let (storage_retry, fail_retry, sync_hits_retry, writes_retry) = open_volatile(&dir_retry);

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
    commit_paused_baseline(
        &storage_retry,
        &[(coord, Arc::clone(&chunk_v0))],
        r_meta_v0.clone(),
        &profile_v0,
        true,
    );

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

    assert_reopened_block_meta_profile(
        &dir_retry.path,
        coord,
        voxel_idx,
        BLOCK_AIR,
        &r_meta_v1,
        &profile_v1,
        reg,
    );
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
    let storage_direct = WorldStorage::create_with_backend(
        &dir_direct.path,
        WorldMeta::with_seed(generator.config().seed),
        DirectFileSyncFaultBackend {
            inner: redb::backends::FileBackend::new(open_redb_file(&dir_direct.path)),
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
    commit_paused_baseline(
        &storage_direct,
        &[(coord, Arc::clone(&chunk_v0))],
        d_meta_v0.clone(),
        &profile_v0,
        true,
    );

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
    let chunk_v0 = edit_single_block(&generator.generate_chunk(coord), voxel_idx, brick_id());
    let chunk_v1 = edit_single_block(&chunk_v0, voxel_idx, BLOCK_AIR);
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
    commit_paused_baseline(
        &storage,
        &[(coord, Arc::clone(&chunk_v0))],
        meta_v0.clone(),
        &profile_v0,
        false,
    );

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

    assert_reopened_block_meta_profile(
        &dir.path,
        coord,
        voxel_idx,
        brick_id(),
        &meta_v0,
        &profile_v0,
        reg,
    );
}

#[test]
fn commit_snapshot_encode_failure_with_dirty_queue_latches_poison_and_prevents_orphaned_terrain() {
    let dir = TempWorldDir::new("commit_snapshot_encode_fail_poison");
    let reg = ContentRegistry::builtin_core();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let coord = ChunkCoord::new(0, 0, 0);
    let voxel_idx = ChunkIndex::from_coords(4, 16, 4).unwrap();
    let chunk_v0 = edit_single_block(&generator.generate_chunk(coord), voxel_idx, brick_id());
    let chunk_v1 = edit_single_block(&chunk_v0, voxel_idx, BLOCK_AIR);
    let profile_v0 = PlayerProfile::default();
    let mut profile_v1 = profile_v0.clone();
    assert_eq!(profile_v1.inventory.add_item("core:brick", 1, reg), 0);

    let storage =
        WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed)).unwrap();
    let meta_v0 = WorldMeta {
        player_pos: [2.0, 4.0, 6.0],
        ..storage.meta()
    };
    commit_paused_baseline(
        &storage,
        &[(coord, Arc::clone(&chunk_v0))],
        meta_v0.clone(),
        &profile_v0,
        true,
    );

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

    assert_reopened_block_meta_profile(
        &dir.path,
        coord,
        voxel_idx,
        brick_id(),
        &meta_v0,
        &profile_v0,
        reg,
    );
}

#[test]
fn compact_waits_for_edits_published_after_queued_snapshot() {
    let dir = TempWorldDir::new("compact_drains_e2_after_s1");
    let reg = ContentRegistry::builtin_core();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let c1 = ChunkCoord::new(0, 0, 0);
    let c2 = ChunkCoord::new(1, 0, 0);
    let voxel_idx = ChunkIndex::from_coords(5, 16, 5).unwrap();

    let chunk_v0 = edit_single_block(&generator.generate_chunk(c1), voxel_idx, brick_id());
    let chunk_v1 = edit_single_block(&chunk_v0, voxel_idx, BLOCK_AIR);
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
    commit_paused_baseline(
        &storage,
        &[(c1, Arc::clone(&chunk_v0)), (c2, Arc::clone(&chunk_v0))],
        meta_v0,
        &profile_v0,
        true,
    );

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
    let chunk_v0 = edit_single_block(&generator.generate_chunk(coord), voxel_idx, brick_id());
    let chunk_v1 = edit_single_block(&chunk_v0, voxel_idx, BLOCK_AIR);
    let profile_v0 = PlayerProfile::default();
    let mut profile_v1 = profile_v0.clone();
    assert_eq!(profile_v1.inventory.add_item("core:brick", 1, reg), 0);

    let storage =
        WorldStorage::create_new(&dir.path, WorldMeta::with_seed(generator.config().seed)).unwrap();
    let meta_v0 = WorldMeta {
        player_pos: [2.0, 4.0, 6.0],
        ..storage.meta()
    };
    commit_paused_baseline(
        &storage,
        &[(coord, Arc::clone(&chunk_v0))],
        meta_v0.clone(),
        &profile_v0,
        true,
    );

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
    let edited_chunk = edit_single_block(&generator.generate_chunk(coord), voxel_idx, brick_id());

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
        play_mode: PlayMode::Creative,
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
