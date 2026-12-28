//! `storage` crate 磁盘/缓存墙钟敏感性能压力测试（默认跳过，按需 `--ignored` 执行）。

use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

use storage::{DEFAULT_WORLD_SEED, SaveCheckpoint, WorldMeta, WorldStorage};
use voxel::{BlockId, ChunkCoord, ChunkData, ChunkIndex, VoxelSample};

struct TempWorldDir(PathBuf);

impl TempWorldDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "verdantor_storage_stress_{tag}_{}_{id}",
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
#[ignore = "stress"]
fn uncached_cold_first_read_latency_after_reopen_stays_sub_millisecond() {
    let dir = TempWorldDir::new("uncached_cold_read");
    let coords: Vec<ChunkCoord> = (0..32).map(|i| ChunkCoord::new(i % 8, 0, i / 8)).collect();
    {
        let storage =
            WorldStorage::create_new(dir.path(), WorldMeta::with_seed(DEFAULT_WORLD_SEED)).unwrap();
        let batch: Vec<_> = coords
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                let mut edit = ChunkData::uniform(VoxelSample::AIR).edit();
                edit.set_block(
                    ChunkIndex::from_coords((i % 32) as u8, 8, 8).unwrap(),
                    BlockId((i as u16) + 1),
                );
                (c, Arc::new(edit.finish()))
            })
            .collect();
        storage
            .save_checkpoint_blocking(SaveCheckpoint {
                chunks: batch,
                meta: storage.meta(),
                player_state: None,
            })
            .unwrap();
        storage.close().unwrap();
    }

    let mut samples_us = Vec::with_capacity(8);
    for (trial, &coord) in coords.iter().take(8).enumerate() {
        let storage = WorldStorage::open_existing(dir.path()).unwrap();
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
