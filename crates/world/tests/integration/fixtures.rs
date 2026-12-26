use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use voxel::{BlockId, ChunkCoord};
use world::{
    ContentRegistry, LodQuality, LodViewParams, StreamerConfig, TerrainGenerator, WorldEvent,
    WorldMeta, WorldStorage, WorldStreamer,
};

pub struct TempWorldDir {
    path: PathBuf,
}

impl TempWorldDir {
    pub fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("verdantor_world_it_{label}_{pid}_{id}"));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempWorldDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

pub fn brick_id() -> BlockId {
    ContentRegistry::builtin_core()
        .block_id_by_name("core:brick")
        .expect("core:brick")
}

pub fn m1_config(max_in_flight: usize, unload_hysteresis: i64) -> StreamerConfig {
    StreamerConfig {
        max_in_flight_gen: max_in_flight,
        max_in_flight_mesh: max_in_flight,
        unload_hysteresis,
        max_lod: 0,
    }
}

pub fn view_params(
    camera_pos: [f32; 3],
    camera_forward: [f32; 3],
    max_lod: u8,
    quality: LodQuality,
    root_radius: i64,
) -> LodViewParams {
    LodViewParams {
        camera_pos,
        camera_forward,
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod,
        quality,
        root_radius,
        ..LodViewParams::default()
    }
}

pub fn drive_with_timeout(streamer: &mut WorldStreamer, timeout: Duration) -> Vec<WorldEvent> {
    let mut events = Vec::new();
    let deadline = Instant::now() + timeout;
    while !streamer.is_idle() {
        assert!(Instant::now() < deadline, "流式调度未在超时时间内收敛");
        streamer.poll(&mut events);
        if !streamer.is_idle() {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    events
}

pub fn wait_idle(streamer: &mut WorldStreamer) -> Vec<WorldEvent> {
    let mut events = Vec::new();
    streamer.wait_until_idle(&mut events);
    events
}

pub fn create_persisted_streamer(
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

pub fn reopen_persisted_streamer(
    dir: &Path,
    generator: TerrainGenerator,
    config: StreamerConfig,
) -> (Arc<WorldStorage>, WorldStreamer) {
    let storage = Arc::new(WorldStorage::open_existing(dir).expect("reopen storage"));
    let streamer = WorldStreamer::with_storage(generator, config, Arc::clone(&storage));
    (storage, streamer)
}

pub fn within_chebyshev_radius(center: ChunkCoord, radius: i64, coord: ChunkCoord) -> bool {
    let r = i128::from(radius);
    let dx = (i128::from(coord.x) - i128::from(center.x)).abs();
    let dy = (i128::from(coord.y) - i128::from(center.y)).abs();
    let dz = (i128::from(coord.z) - i128::from(center.z)).abs();
    dx.max(dy).max(dz) <= r
}
