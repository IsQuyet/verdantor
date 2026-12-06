use std::time::Instant;

use bevy::app::AppExit;
use bevy::prelude::*;
use bevy::render::pipelined_rendering::PipelinedRenderingPlugin;

use world::LOD_LEVEL_COUNT;

use crate::camera::{FlyCamera, ViewConfig};
use crate::world_sync::{RenderSnapshot, SharedRenderTelemetry, WorldSyncState};

const WARMUP_FRAMES: usize = 20;
const STABLE_FRAMES: usize = 180;
const MOVING_MIN_FRAMES_L0: usize = 180;
const MOVING_MIN_FRAMES_LOD: usize = 240;
const MOVING_MAX_FRAMES: usize = 600;
const MOVING_MIN_DISTANCE_L0_M: f32 = 64.0;
const MOVING_MIN_DISTANCE_LOD_M: f32 = 128.0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum BenchPhase {
    ColdLoad,
    StableWarmup,
    StableMeasure,
    MovingWarmup,
    MovingMeasure,
    Done,
}

#[derive(Default)]
struct ColdLoadReport {
    wall_ms: f64,
    loaded_chunks: usize,
    uniform_chunks: usize,
    mixed_chunks: usize,
    non_empty_meshes: usize,
    lod_chunks: [usize; LOD_LEVEL_COUNT],
    lod_meshes: [usize; LOD_LEVEL_COUNT],
    input_vertices: usize,
    gpu_vertices: usize,
    triangles: usize,
    chunk_mib: f64,
    bytes_per_voxel: f64,
    gpu_geom_mib: f64,
    cpu_cache_mib: f64,
}

#[derive(Resource)]
struct BenchRunner {
    phase: BenchPhase,
    started_at: Instant,
    last_frame_at: Option<Instant>,
    warmup_left: usize,
    speed_mps: f32,
    cold: ColdLoadReport,
    stable_ms: Vec<f64>,
    moving_ms: Vec<f64>,
    moving_distance_m: f32,
    stable_main_batches_max: usize,
    stable_shadow_batches_max: usize,
    moving_main_batches_max: usize,
    moving_shadow_batches_max: usize,
    moving_gpu_geom_max_bytes: usize,
    moving_cpu_cache_max_bytes: usize,
    moving_superseded_max: usize,
    moving_pending_despawn_max: usize,
    moving_install_start: u64,
    moving_unload_start: u64,
    stable_render: Option<RenderSnapshot>,
    last_render: Option<RenderSnapshot>,
    pipelined_rendering: bool,
    settled_ticks: usize,
}

impl BenchRunner {
    fn new(pipelined_rendering: bool, speed_mps: f32) -> Self {
        Self {
            phase: BenchPhase::ColdLoad,
            started_at: Instant::now(),
            last_frame_at: None,
            warmup_left: WARMUP_FRAMES,
            speed_mps,
            cold: ColdLoadReport::default(),
            stable_ms: Vec::with_capacity(STABLE_FRAMES),
            moving_ms: Vec::with_capacity(MOVING_MAX_FRAMES),
            moving_distance_m: 0.0,
            stable_main_batches_max: 0,
            stable_shadow_batches_max: 0,
            moving_main_batches_max: 0,
            moving_shadow_batches_max: 0,
            moving_gpu_geom_max_bytes: 0,
            moving_cpu_cache_max_bytes: 0,
            moving_superseded_max: 0,
            moving_pending_despawn_max: 0,
            moving_install_start: 0,
            moving_unload_start: 0,
            stable_render: None,
            last_render: None,
            pipelined_rendering,
            settled_ticks: 0,
        }
    }
}

pub struct BenchPlugin {
    pub pipelined_rendering: bool,
    pub speed_mps: f32,
}

impl Plugin for BenchPlugin {
    fn build(&self, app: &mut App) {
        let pipelined =
            self.pipelined_rendering && app.is_plugin_added::<PipelinedRenderingPlugin>();
        app.insert_resource(BenchRunner::new(pipelined, self.speed_mps))
            .add_systems(Last, step_benchmark);
    }
}

fn step_benchmark(
    mut runner: ResMut<BenchRunner>,
    mut sync: ResMut<WorldSyncState>,
    telemetry: Res<SharedRenderTelemetry>,
    view_config: Res<ViewConfig>,
    mut camera: Single<&mut Transform, With<FlyCamera>>,
    windows: Query<&Window>,
    mut exit: MessageWriter<AppExit>,
) {
    let now = Instant::now();
    let frame_ms = runner
        .last_frame_at
        .map(|prev| now.duration_since(prev).as_secs_f64() * 1000.0);
    runner.last_frame_at = Some(now);

    let render = telemetry.0.snapshot();
    runner.last_render = Some(render.clone());

    match runner.phase {
        BenchPhase::ColdLoad => {
            let visible = sync.visible_mesh_count();
            if sync.is_settled()
                && visible > 0
                && render.gpu_ready_meshes >= visible
                && render.main_opaque_batches > 0
            {
                runner.settled_ticks += 1;
            } else {
                runner.settled_ticks = 0;
            }

            if runner.settled_ticks >= 3 {
                let stats = sync.stats();
                runner.cold = ColdLoadReport {
                    wall_ms: now.duration_since(runner.started_at).as_secs_f64() * 1000.0,
                    loaded_chunks: stats.loaded_chunks,
                    uniform_chunks: stats.uniform_chunks,
                    mixed_chunks: stats.mixed_chunks,
                    non_empty_meshes: visible,
                    lod_chunks: stats.lod_chunks,
                    lod_meshes: sync.lod_mesh_counts(),
                    input_vertices: sync.total_input_vertices,
                    gpu_vertices: sync.total_output_vertices,
                    triangles: sync.total_triangles,
                    chunk_mib: stats.total_chunk_bytes as f64 / (1024.0 * 1024.0),
                    bytes_per_voxel: stats.bytes_per_voxel,
                    gpu_geom_mib: render.gpu_geom_bytes as f64 / (1024.0 * 1024.0),
                    cpu_cache_mib: sync.cpu_mesh_cache_bytes(render.gpu_geom_bytes) as f64
                        / (1024.0 * 1024.0),
                };
                // 稳态与移动阶段恢复常规安装预算，真实反映运行时每帧流式预算。
                sync.burst_load_budget = false;
                runner.phase = BenchPhase::StableWarmup;
                runner.warmup_left = WARMUP_FRAMES;
            }
        }
        BenchPhase::StableWarmup => {
            if runner.warmup_left == 0 {
                runner.phase = BenchPhase::StableMeasure;
            } else {
                runner.warmup_left -= 1;
            }
        }
        BenchPhase::StableMeasure => {
            if let Some(ms) = frame_ms {
                runner.stable_ms.push(ms);
            }
            runner.stable_main_batches_max = runner
                .stable_main_batches_max
                .max(render.main_opaque_batches);
            runner.stable_shadow_batches_max =
                runner.stable_shadow_batches_max.max(render.shadow_batches);

            if runner.stable_ms.len() >= STABLE_FRAMES {
                runner.stable_render = Some(render);
                runner.phase = BenchPhase::MovingWarmup;
                runner.warmup_left = WARMUP_FRAMES;
                runner.moving_distance_m = 0.0;
                runner.moving_install_start = sync.chunks_installed_total;
                runner.moving_unload_start = sync.chunks_unloaded_total;
            }
        }
        BenchPhase::MovingWarmup => {
            advance_bench_flight(&mut camera, runner.speed_mps, frame_ms);
            if runner.warmup_left == 0 {
                runner.phase = BenchPhase::MovingMeasure;
            } else {
                runner.warmup_left -= 1;
            }
        }
        BenchPhase::MovingMeasure => {
            let step = advance_bench_flight(&mut camera, runner.speed_mps, frame_ms);
            runner.moving_distance_m += step;
            if let Some(ms) = frame_ms {
                runner.moving_ms.push(ms);
            }
            runner.moving_main_batches_max = runner
                .moving_main_batches_max
                .max(render.main_opaque_batches);
            runner.moving_shadow_batches_max =
                runner.moving_shadow_batches_max.max(render.shadow_batches);
            runner.moving_gpu_geom_max_bytes =
                runner.moving_gpu_geom_max_bytes.max(render.gpu_geom_bytes);
            runner.moving_cpu_cache_max_bytes = runner
                .moving_cpu_cache_max_bytes
                .max(sync.cpu_mesh_cache_bytes(render.gpu_geom_bytes));
            runner.moving_superseded_max =
                runner.moving_superseded_max.max(sync.superseded_count());
            runner.moving_pending_despawn_max = runner
                .moving_pending_despawn_max
                .max(sync.pending_despawn_count());

            let (min_frames, min_dist) = if view_config.lod_max > 0 {
                (MOVING_MIN_FRAMES_LOD, MOVING_MIN_DISTANCE_LOD_M)
            } else {
                (MOVING_MIN_FRAMES_L0, MOVING_MIN_DISTANCE_L0_M)
            };
            let done_frames =
                runner.moving_ms.len() >= min_frames && runner.moving_distance_m >= min_dist;
            if done_frames || runner.moving_ms.len() >= MOVING_MAX_FRAMES {
                let (width, height) = windows
                    .single()
                    .map_or((1280, 720), |w| (w.physical_width(), w.physical_height()));
                print_report(&runner, &sync, *view_config, (width, height));
                runner.phase = BenchPhase::Done;
                exit.write(AppExit::Success);
            }
        }
        BenchPhase::Done => {}
    }
}

fn advance_bench_flight(camera: &mut Transform, speed_mps: f32, frame_ms: Option<f64>) -> f32 {
    let dt = frame_ms.map_or(1.0 / 120.0, |ms| (ms as f32 / 1000.0).min(0.05));
    let forward = Vec3::new(0.25, 0.0, -0.968_245_8).normalize();
    let dist = speed_mps * dt;
    camera.translation += forward * dist;
    dist
}

struct FrameSummary {
    samples: usize,
    mean_ms: f64,
    p50_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    max_ms: f64,
    fps_p50: f64,
    fps_mean: f64,
}

fn summarize(samples: &[f64]) -> FrameSummary {
    let mut sorted = samples.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let len = sorted.len();
    let pct = |p: usize| sorted[(len * p).div_ceil(100).saturating_sub(1)];
    let mean_ms = sorted.iter().sum::<f64>() / len as f64;
    let p50_ms = pct(50);
    FrameSummary {
        samples: len,
        mean_ms,
        p50_ms,
        p95_ms: pct(95),
        p99_ms: pct(99),
        max_ms: sorted[len - 1],
        fps_p50: if p50_ms > 0.0 { 1000.0 / p50_ms } else { 0.0 },
        fps_mean: if mean_ms > 0.0 { 1000.0 / mean_ms } else { 0.0 },
    }
}

fn print_report(
    runner: &BenchRunner,
    sync: &WorldSyncState,
    view_config: ViewConfig,
    resolution: (u32, u32),
) {
    let stable = summarize(&runner.stable_ms);
    let moving = summarize(&runner.moving_ms);
    let stable_render = runner
        .stable_render
        .as_ref()
        .or(runner.last_render.as_ref())
        .expect("基准结束前必有渲染快照");
    let render = runner.last_render.as_ref().expect("基准结束前必有渲染快照");
    let (gpu_name, backend) = render
        .adapter
        .as_ref()
        .map_or(("unknown", "unknown"), |(n, b)| (n.as_str(), b.as_str()));
    let preprocess = match render.preprocessing_mode {
        0 => "None",
        1 => "PreprocessingOnly",
        2 => "Culling",
        _ => "Unknown",
    };
    let inflation = if runner.cold.input_vertices > 0 {
        runner.cold.gpu_vertices as f64 / runner.cold.input_vertices as f64
    } else {
        1.0
    };
    let installed_during_move = sync
        .chunks_installed_total
        .saturating_sub(runner.moving_install_start);
    let unloaded_during_move = sync
        .chunks_unloaded_total
        .saturating_sub(runner.moving_unload_start);

    println!("=== Verdantor Client GPU Benchmark ===");
    println!(
        "lod_max             : {} ({:.0} m effective)",
        view_config.lod_max,
        view_config.effective_radius_meters()
    );
    println!(
        "radius              : {} chunks (L0 {:.0} m)",
        view_config.radius_chunks,
        view_config.l0_radius_meters()
    );
    println!("window_resolution   : {}x{}", resolution.0, resolution.1);
    println!("gpu_adapter         : {gpu_name} ({backend})");
    println!("pipelined_rendering : {}", runner.pipelined_rendering);
    println!(
        "gpu_preprocessing   : {preprocess} | multi_draw_indirect_count={}",
        render.multi_draw_indirect_count
    );
    println!();
    println!("[cold_load]");
    println!("wall_ms             : {:.2}", runner.cold.wall_ms);
    println!(
        "chunks_loaded       : {} ({} uniform / {} mixed)",
        runner.cold.loaded_chunks, runner.cold.uniform_chunks, runner.cold.mixed_chunks
    );
    println!("lod_active_chunks   : {:?}", runner.cold.lod_chunks);
    println!(
        "non_empty_meshes    : {} {:?}",
        runner.cold.non_empty_meshes, runner.cold.lod_meshes
    );
    println!(
        "vertices            : {} input -> {} gpu (inflation={inflation:.4}x)",
        runner.cold.input_vertices, runner.cold.gpu_vertices
    );
    println!("triangles           : {}", runner.cold.triangles);
    println!(
        "voxel_memory        : {:.2} MiB ({:.4} B/voxel)",
        runner.cold.chunk_mib, runner.cold.bytes_per_voxel
    );
    println!("gpu_geom_memory     : {:.2} MiB", runner.cold.gpu_geom_mib);
    println!("cpu_mesh_cache      : {:.2} MiB", runner.cold.cpu_cache_mib);
    println!();
    println!("[stable] (frames={})", stable.samples);
    println!(
        "frame_time_ms       : mean={:.3} | p50={:.3} | p95={:.3} | p99={:.3} | max={:.3}",
        stable.mean_ms, stable.p50_ms, stable.p95_ms, stable.p99_ms, stable.max_ms
    );
    println!(
        "fps                 : mean={:.1} | p50={:.1}",
        stable.fps_mean, stable.fps_p50
    );
    println!(
        "main_opaque_batches : {} (bins={}, max={})",
        stable_render.main_opaque_batches,
        stable_render.main_opaque_bins,
        runner.stable_main_batches_max
    );
    println!(
        "shadow_batches      : {} ({} views, max={})",
        stable_render.shadow_batches, stable_render.shadow_views, runner.stable_shadow_batches_max
    );
    println!();
    println!(
        "[moving] (frames={}, speed={:.1} m/s, distance={:.1} m)",
        moving.samples, runner.speed_mps, runner.moving_distance_m
    );
    println!(
        "frame_time_ms       : mean={:.3} | p50={:.3} | p95={:.3} | p99={:.3} | max={:.3}",
        moving.mean_ms, moving.p50_ms, moving.p95_ms, moving.p99_ms, moving.max_ms
    );
    println!(
        "fps                 : mean={:.1} | p50={:.1}",
        moving.fps_mean, moving.fps_p50
    );
    println!(
        "streamed_chunks     : installed={} | unloaded={}",
        installed_during_move, unloaded_during_move
    );
    println!(
        "moving_meshes_end   : {:?} (superseded_max={}, pending_despawn_max={})",
        sync.lod_mesh_counts(),
        runner.moving_superseded_max,
        runner.moving_pending_despawn_max
    );
    println!(
        "main_opaque_batches : max={} | shadow_batches max={}",
        runner.moving_main_batches_max, runner.moving_shadow_batches_max
    );
    let moving_gpu_mib = render.gpu_geom_bytes as f64 / (1024.0 * 1024.0);
    let moving_gpu_peak_mib = runner.moving_gpu_geom_max_bytes as f64 / (1024.0 * 1024.0);
    let moving_cpu_peak_mib = runner.moving_cpu_cache_max_bytes as f64 / (1024.0 * 1024.0);
    println!(
        "gpu_geom_memory     : {moving_gpu_mib:.2} MiB (peak={moving_gpu_peak_mib:.2} MiB) | cpu_mesh_cache peak={moving_cpu_peak_mib:.2} MiB"
    );
}
