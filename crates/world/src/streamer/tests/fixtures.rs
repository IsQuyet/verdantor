use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use voxel::{BlockId, ChunkCoord};

use super::super::{StreamerConfig, WorldEvent, WorldStreamer};
use crate::{
    ContentRegistry, LodQuality, LodViewParams, TerrainGenerator, WorldMeta, WorldStorage,
};

pub(super) struct TempWorldDir {
    path: PathBuf,
}

impl TempWorldDir {
    pub(super) fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("verdantor_streamer_wb_{label}_{pid}_{id}"));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    pub(super) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempWorldDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

pub(super) fn brick_id() -> BlockId {
    ContentRegistry::builtin_core()
        .block_id_by_name("core:brick")
        .expect("core:brick")
}

pub(super) fn m1_config(max_in_flight: usize, unload_hysteresis: i64) -> StreamerConfig {
    StreamerConfig {
        max_in_flight_gen: max_in_flight,
        max_in_flight_mesh: max_in_flight,
        unload_hysteresis,
        max_lod: 0,
    }
}

pub(super) fn lod_config(
    max_lod: u8,
    max_in_flight: usize,
    unload_hysteresis: i64,
) -> StreamerConfig {
    StreamerConfig {
        max_in_flight_gen: max_in_flight,
        max_in_flight_mesh: max_in_flight,
        unload_hysteresis,
        max_lod,
    }
}

pub(super) fn view_params(
    camera_pos: [f32; 3],
    camera_forward: [f32; 3],
    max_lod: u8,
    quality: LodQuality,
    root_radius: i64,
) -> LodViewParams {
    view_params_vh(
        camera_pos,
        camera_forward,
        720.0,
        max_lod,
        quality,
        root_radius,
    )
}

pub(super) fn view_params_vh(
    camera_pos: [f32; 3],
    camera_forward: [f32; 3],
    viewport_height_px: f32,
    max_lod: u8,
    quality: LodQuality,
    root_radius: i64,
) -> LodViewParams {
    LodViewParams {
        camera_pos,
        camera_forward,
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px,
        max_lod,
        quality,
        root_radius,
        ..LodViewParams::default()
    }
}

pub(super) fn wait_idle(streamer: &mut WorldStreamer) -> Vec<WorldEvent> {
    let mut events = Vec::new();
    streamer.wait_until_idle(&mut events);
    events
}

pub(super) fn create_persisted_streamer(
    dir: &Path,
    generator: TerrainGenerator,
    config: StreamerConfig,
) -> (Arc<WorldStorage>, WorldStreamer) {
    let storage = Arc::new(
        WorldStorage::create_new(dir, WorldMeta::with_seed(generator.config().seed))
            .expect("create storage"),
    );
    let streamer = WorldStreamer::with_storage(generator, config, Arc::clone(&storage));
    (storage, streamer)
}

pub(super) fn seed_corrupt_chunk_storage(
    dir: &Path,
    generator: TerrainGenerator,
    bad_coord: ChunkCoord,
    corrupt_payload: &[u8],
) -> Arc<WorldStorage> {
    {
        let storage = WorldStorage::create_new(dir, WorldMeta::with_seed(generator.config().seed))
            .expect("create storage");
        storage
            .save_checkpoint_blocking(crate::storage::SaveCheckpoint {
                chunks: vec![(bad_coord, Arc::new(generator.generate_chunk(bad_coord)))],
                meta: storage.meta(),
                player: None,
            })
            .unwrap();
        storage.close().unwrap();
    }
    crate::storage::inject_corrupt_chunk_record_for_test(dir, bad_coord, corrupt_payload);
    Arc::new(WorldStorage::open_existing(dir).expect("reopen storage"))
}

pub(super) fn seed_runtime_corrupt_chunk_storage(
    dir: &Path,
    generator: TerrainGenerator,
    bad_coord: ChunkCoord,
) -> Arc<WorldStorage> {
    let raw = crate::storage::make_valid_crc_bad_payload_chunk_record_for_test(
        bad_coord,
        b"INVALID_CHUNK_PAYLOAD",
    );
    seed_corrupt_chunk_storage(dir, generator, bad_coord, &raw)
}
