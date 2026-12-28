//! `storage` crate 公开 API 端到端契约与并发安全集成测试。

use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    thread,
    time::Duration,
};

use storage::{
    DEFAULT_WORLD_SEED, PersistedPlayMode, PersistedPlayerState, SaveCheckpoint, WorldHealth,
    WorldMeta, WorldStorage, create_world_dir, inspect_world_storage, list_worlds,
};
use voxel::{BlockId, ChunkCoord, ChunkData, ChunkIndex, VoxelSample};

const BARRIER_TIMEOUT: Duration = Duration::from_secs(5);

struct TimeoutBarrier {
    expected: usize,
    state: Mutex<(usize, bool)>,
    cvar: Condvar,
}

impl TimeoutBarrier {
    fn new(expected: usize) -> Self {
        Self {
            expected,
            state: Mutex::new((0, false)),
            cvar: Condvar::new(),
        }
    }

    fn wait(&self) {
        let mut guard = self.state.lock().expect("barrier lock");
        if guard.1 {
            return;
        }
        guard.0 += 1;
        if guard.0 >= self.expected {
            guard.1 = true;
            self.cvar.notify_all();
            return;
        }
        let (guard, timeout) = self
            .cvar
            .wait_timeout_while(guard, BARRIER_TIMEOUT, |s| !s.1)
            .expect("barrier wait");
        assert!(
            !timeout.timed_out() && guard.1,
            "TimeoutBarrier timed out after {BARRIER_TIMEOUT:?} waiting for sibling threads"
        );
    }
}

struct TempWorldDir(PathBuf);

impl TempWorldDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "verdantor_storage_it_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp world dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempWorldDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn multi_round_write_reopen_compact_and_inspect_roundtrip() {
    let dir = TempWorldDir::new("compact");
    let storage =
        WorldStorage::create_new(dir.path(), WorldMeta::with_seed(DEFAULT_WORLD_SEED)).unwrap();

    let c1 = ChunkCoord::new(1, 0, -1);
    let c2 = ChunkCoord::new(0, 0, 0);
    let mut latest_c1 = ChunkData::uniform(VoxelSample::AIR);
    let chunk_c2 = Arc::new(ChunkData::uniform(VoxelSample::AIR));
    storage
        .save_checkpoint_blocking(SaveCheckpoint {
            chunks: vec![(c2, Arc::clone(&chunk_c2))],
            meta: storage.meta(),
            player_state: None,
        })
        .unwrap();

    for step in 0..16_u16 {
        let mut edit = latest_c1.edit();
        let idx = ChunkIndex::from_coords((step % 32) as u8, 16, 16).unwrap();
        edit.set_block(idx, BlockId(step + 1));
        latest_c1 = edit.finish();
        storage
            .save_checkpoint_blocking(SaveCheckpoint {
                chunks: vec![(c1, Arc::new(latest_c1.clone()))],
                meta: storage.meta(),
                player_state: None,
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
fn concurrent_and_duplicate_create_new_cannot_overwrite_or_delete_existing_redb() {
    let dir = TempWorldDir::new("concurrent_create_new");
    let workers = 8_usize;
    let barrier = Arc::new(TimeoutBarrier::new(workers));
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
    assert_eq!(winners.len(), 1);
    assert_eq!(loser_kinds.len(), workers - 1);
    for kind in loser_kinds {
        assert_eq!(kind, io::ErrorKind::AlreadyExists);
    }

    let winning_seed = winners[0];
    let inspection = inspect_world_storage(dir.path()).expect("winner world.redb intact");
    assert!(inspection.anomalies.is_empty());
    let reopened = WorldStorage::open_existing(dir.path()).expect("reopen winner world");
    assert_eq!(reopened.meta().seed, winning_seed);

    let coord = ChunkCoord::new(0, 0, 0);
    let chunk = Arc::new(ChunkData::uniform(VoxelSample::AIR));
    reopened
        .save_checkpoint_blocking(SaveCheckpoint {
            chunks: vec![(coord, chunk)],
            meta: reopened.meta(),
            player_state: None,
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
    let nat = vec![(1, "core:grass".to_owned()), (2, "core:rock".to_owned())];
    let blk = vec![(1, "core:brick".to_owned())];
    let seed = 0x5EED_CAFE_1234_5678;
    let initial_player = PersistedPlayerState::default();
    let world_dir = create_world_dir(
        saves_root.path(),
        "recover-world",
        seed,
        &nat,
        &blk,
        Some(&initial_player),
    )
    .unwrap();

    let coord = ChunkCoord::new(0, 0, 0);
    let idx = ChunkIndex::from_coords(7, 16, 9).unwrap();
    let mut edited_chunk = ChunkData::uniform(VoxelSample::AIR).edit();
    edited_chunk.set_block(idx, BlockId(1));
    let edited_chunk = Arc::new(edited_chunk.finish());

    let expected_meta = WorldMeta {
        seed,
        player_pos: [18.25, 31.5, -14.75],
        player_yaw_pitch: [1.12, -0.28],
        walk_mode: true,
        display_name: "Recover World".to_owned(),
        natural_palette: nat,
        block_palette: blk,
        ..WorldMeta::default()
    };
    let expected_player = PersistedPlayerState {
        play_mode: PersistedPlayMode::Creative,
        ..PersistedPlayerState::default()
    };

    {
        let storage = WorldStorage::open_existing(&world_dir).unwrap();
        storage
            .save_checkpoint_blocking(SaveCheckpoint {
                chunks: vec![(coord, Arc::clone(&edited_chunk))],
                meta: expected_meta.clone(),
                player_state: Some(expected_player.clone()),
            })
            .unwrap();
        storage.close().unwrap();
    }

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
        corrupt_bytes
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
            recovered.load_player_state().unwrap().as_ref(),
            Some(&expected_player)
        );
        let loaded = recovered
            .load_chunk(coord)
            .unwrap()
            .expect("chunk preserved");
        assert_eq!(loaded.get(idx).block, BlockId(1));
        recovered.flush_and_shutdown().unwrap();
    }

    let listed_after_corrupt_recover = list_worlds(saves_root.path());
    assert_eq!(listed_after_corrupt_recover.len(), 1);
    assert!(listed_after_corrupt_recover[0].is_healthy());
    assert_eq!(listed_after_corrupt_recover[0].seed(), Some(seed));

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
            recovered.load_player_state().unwrap().as_ref(),
            Some(&expected_player)
        );
        let loaded = recovered
            .load_chunk(coord)
            .unwrap()
            .expect("chunk preserved");
        assert_eq!(loaded.get(idx).block, BlockId(1));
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
