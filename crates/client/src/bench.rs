use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use bevy::app::{AppExit, OnAppExitSystems};
use bevy::core_pipeline::prepass::DepthPrepass;
use bevy::prelude::*;
use bevy::render::occlusion_culling::OcclusionCulling;
use bevy::render::pipelined_rendering::PipelinedRenderingPlugin;

use voxel::{BlockId, NaturalId};
use world::{BLOCK_AIR, ContentRegistry, LOD_LEVEL_COUNT, TerrainPalette};

use crate::camera::{CameraState, ClientStep, FlyCamera, RenderScalePresenter, ViewConfig};
use crate::light_volume::LightVolumeState;
use crate::material::SharedTerrainMaterial;
use crate::pbr_atlas::PbrAtlasStats;
use crate::settings::{AntiAliasing, RenderScale, scaled_3d_size};
use crate::world_sync::{RenderSnapshot, SharedRenderTelemetry, StreamerHost, WorldSyncState};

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
            .add_systems(Last, step_benchmark.before(OnAppExitSystems));
    }
}

type BenchCamera<'w, 's> = Single<
    'w,
    's,
    (
        &'static mut Transform,
        Has<DepthPrepass>,
        Has<OcclusionCulling>,
    ),
    With<FlyCamera>,
>;

#[expect(
    clippy::too_many_arguments,
    reason = "基准步进系统需在单帧读取世界同步、GPU 遥测、PBR 图集、渲染缩放与相机状态"
)]
fn step_benchmark(
    mut runner: ResMut<BenchRunner>,
    mut sync: ResMut<WorldSyncState>,
    telemetry: Res<SharedRenderTelemetry>,
    pbr_stats: Option<Res<PbrAtlasStats>>,
    view_config: Res<ViewConfig>,
    render_scale: Option<Res<RenderScalePresenter>>,
    mut camera: BenchCamera,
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
            advance_bench_flight(&mut camera.0, runner.speed_mps, frame_ms);
            if runner.warmup_left == 0 {
                runner.phase = BenchPhase::MovingMeasure;
            } else {
                runner.warmup_left -= 1;
            }
        }
        BenchPhase::MovingMeasure => {
            let step = advance_bench_flight(&mut camera.0, runner.speed_mps, frame_ms);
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
                let (width, height, window_mode) =
                    windows.single().map_or((1280, 720, "Windowed"), |w| {
                        (
                            w.physical_width(),
                            w.physical_height(),
                            window_mode_label(w.mode),
                        )
                    });
                let (scale, anti_aliasing) = render_scale
                    .as_deref()
                    .map_or((RenderScale::Scale100, AntiAliasing::default()), |p| {
                        (p.scale, p.anti_aliasing)
                    });
                print_report(
                    &runner,
                    &sync,
                    *view_config,
                    (width, height),
                    window_mode,
                    scale,
                    anti_aliasing,
                    camera.1,
                    camera.2,
                    pbr_stats.as_deref().copied(),
                );
                runner.phase = BenchPhase::Done;
                exit.write(AppExit::Success);
            }
        }
        BenchPhase::Done => {}
    }
}

const EDIT_BENCH_WARMUP_FRAMES: usize = 60;
const EDIT_BENCH_INTERVAL_FRAMES: usize = 10;
const EDIT_BENCH_SCULPT_RADIUS_M: f32 = 1.5;

#[derive(Clone, Copy, PartialEq, Eq)]
enum EditBenchPhase {
    ColdLoad,
    Warmup,
    BlockEdits,
    WaitBlockBatches,
    SculptEdits,
    WaitFinish,
    Done,
}

struct PendingEditSample {
    seq: u64,
    frame_begin_ns: u64,
    cpu_edit_ms: f64,
    gpu_pack_swap_ms: f64,
    is_block: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct EditBenchSample {
    pub(crate) cpu_edit_ms: f64,
    pub(crate) gpu_pack_swap_ms: f64,
    pub(crate) e2e_frame_ms: f64,
}

#[derive(Resource)]
struct EditBenchRunner {
    phase: EditBenchPhase,
    pipelined_rendering: bool,
    content: Arc<ContentRegistry>,
    settled_ticks: usize,
    warmup_left: usize,
    cooldown_left: usize,
    frame_begin_ns: u64,
    block_ops: Vec<([i64; 3], BlockId)>,
    block_idx: usize,
    sculpt_ops: Vec<([f32; 3], i16, NaturalId)>,
    sculpt_idx: usize,
    pending: Option<PendingEditSample>,
    block_samples: Vec<EditBenchSample>,
    sculpt_samples: Vec<EditBenchSample>,
    block_main_batches: usize,
    block_shadow_batches: usize,
    edit_main_batches_max: usize,
    edit_shadow_batches_max: usize,
}

impl EditBenchRunner {
    fn new(pipelined_rendering: bool, content: Arc<ContentRegistry>) -> Self {
        Self {
            phase: EditBenchPhase::ColdLoad,
            pipelined_rendering,
            content,
            settled_ticks: 0,
            warmup_left: EDIT_BENCH_WARMUP_FRAMES,
            cooldown_left: 0,
            frame_begin_ns: 0,
            block_ops: Vec::with_capacity(12),
            block_idx: 0,
            sculpt_ops: Vec::with_capacity(6),
            sculpt_idx: 0,
            pending: None,
            block_samples: Vec::with_capacity(12),
            sculpt_samples: Vec::with_capacity(6),
            block_main_batches: 0,
            block_shadow_batches: 0,
            edit_main_batches_max: 0,
            edit_shadow_batches_max: 0,
        }
    }
}

pub struct EditBenchPlugin {
    pub pipelined_rendering: bool,
    pub content: Arc<ContentRegistry>,
}

impl Plugin for EditBenchPlugin {
    fn build(&self, app: &mut App) {
        let pipelined =
            self.pipelined_rendering && app.is_plugin_added::<PipelinedRenderingPlugin>();
        app.insert_resource(EditBenchRunner::new(pipelined, Arc::clone(&self.content)))
            .add_systems(First, mark_edit_frame_begin)
            .add_systems(Update, step_edit_bench_update.in_set(ClientStep::Edit))
            .add_systems(Last, step_edit_bench_collect.before(OnAppExitSystems));
    }
}

fn mark_edit_frame_begin(
    mut runner: ResMut<EditBenchRunner>,
    telemetry: Res<SharedRenderTelemetry>,
) {
    runner.frame_begin_ns = telemetry.0.elapsed_ns();
}

#[expect(
    clippy::too_many_arguments,
    reason = "基准步进系统需在同一帧协调世界流、编辑与 GPU 替换"
)]
fn step_edit_bench_update(
    mut commands: Commands,
    mut runner: ResMut<EditBenchRunner>,
    cam_state: Res<CameraState>,
    shared_mat: Res<SharedTerrainMaterial>,
    telemetry: Res<SharedRenderTelemetry>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut streamer_host: NonSendMut<StreamerHost>,
    mut sync: ResMut<WorldSyncState>,
    mut light_volume: Option<ResMut<LightVolumeState>>,
    mut camera: Single<&mut Transform, With<FlyCamera>>,
) {
    let render = telemetry.0.snapshot();
    match runner.phase {
        EditBenchPhase::ColdLoad => {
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
                sync.burst_load_budget = false;
                let collider = streamer_host
                    .streamer
                    .as_ref()
                    .expect("编辑基准必须存在活跃 WorldStreamer")
                    .collider();
                let center_hit = collider
                    .raycast([8.25, 24.0, 2.25], [0.0, -1.0, 0.0], 32.0)
                    .expect("近景地表命中以构建编辑基准目标");
                let vx = center_hit.place_voxel[0];
                let vz = center_hit.place_voxel[2];
                let mut col_y = [center_hit.place_voxel[1]; 3];
                for (i, dx) in [-1_i64, 0, 1].into_iter().enumerate() {
                    let rx = (vx + dx) as f32 * 0.5 + 0.25;
                    let rz = vz as f32 * 0.5 + 0.25;
                    if let Some(h) = collider.raycast([rx, 24.0, rz], [0.0, -1.0, 0.0], 32.0) {
                        col_y[i] = h.place_voxel[1];
                    }
                }
                let brick = runner
                    .content
                    .block_id_by_name("core:brick")
                    .expect("内容包必须包含 core:brick");
                let stone = runner
                    .content
                    .block_id_by_name("core:stone")
                    .expect("内容包必须包含 core:stone");
                let wood = runner
                    .content
                    .block_id_by_name("core:wood")
                    .expect("内容包必须包含 core:wood");
                let rock = TerrainPalette::from_registry(&runner.content)
                    .expect("内容包必须包含基础岩石材质")
                    .rock;

                runner.block_ops = vec![
                    ([vx - 1, col_y[0], vz], brick),
                    ([vx, col_y[1], vz], brick),
                    ([vx + 1, col_y[2], vz], brick),
                    ([vx - 1, col_y[0] + 1, vz], brick),
                    ([vx, col_y[1] + 1, vz], stone),
                    ([vx + 1, col_y[2] + 1, vz], brick),
                    ([vx - 1, col_y[0] + 2, vz], wood),
                    ([vx, col_y[1] + 2, vz], stone),
                    ([vx, col_y[1] + 1, vz], BLOCK_AIR),
                    ([vx - 1, col_y[0] + 2, vz], BLOCK_AIR),
                    ([vx + 1, col_y[2] + 2, vz], wood),
                    ([vx + 1, col_y[2] + 3, vz], brick),
                ];

                let sculpt_hit = collider
                    .raycast(
                        [center_hit.point_m[0] - 3.0, 24.0, center_hit.point_m[2]],
                        [0.0, -1.0, 0.0],
                        32.0,
                    )
                    .unwrap_or(center_hit);
                let sp = sculpt_hit.point_m;
                runner.sculpt_ops = vec![
                    (sp, 255, NaturalId(0)),
                    ([sp[0], sp[1] - 0.5, sp[2]], 255, NaturalId(0)),
                    ([sp[0], sp[1] - 0.5, sp[2]], -255, rock),
                    (sp, -255, rock),
                    ([sp[0], sp[1] + 0.5, sp[2]], -255, rock),
                    ([sp[0], sp[1] + 0.5, sp[2]], 255, NaturalId(0)),
                ];

                let look_target = cam_state.local_from_world([
                    center_hit.point_m[0] - 1.2,
                    center_hit.point_m[1] + 0.35,
                    center_hit.point_m[2],
                ]);
                let cam_pos = cam_state.local_from_world([
                    center_hit.point_m[0] - 0.5,
                    center_hit.point_m[1] + 3.8,
                    center_hit.point_m[2] + 7.2,
                ]);
                **camera = Transform::from_translation(cam_pos).looking_at(look_target, Vec3::Y);

                runner.phase = EditBenchPhase::Warmup;
                runner.warmup_left = EDIT_BENCH_WARMUP_FRAMES;
            }
        }
        EditBenchPhase::Warmup => {
            if runner.warmup_left > 0 {
                runner.warmup_left -= 1;
            } else if sync.is_settled() {
                runner.phase = EditBenchPhase::BlockEdits;
                runner.cooldown_left = 0;
            }
        }
        EditBenchPhase::BlockEdits => {
            if runner.pending.is_some() {
                return;
            }
            if runner.cooldown_left > 0 {
                runner.cooldown_left -= 1;
                return;
            }
            if runner.block_idx < runner.block_ops.len() {
                let (voxel, block) = runner.block_ops[runner.block_idx];
                runner.block_idx += 1;
                submit_bench_edit(
                    &mut commands,
                    &mut runner,
                    &cam_state,
                    &shared_mat,
                    &telemetry,
                    &mut meshes,
                    &mut streamer_host,
                    &mut sync,
                    light_volume.as_deref_mut(),
                    true,
                    |s| s.edit_block(voxel, block),
                );
            } else {
                runner.phase = EditBenchPhase::WaitBlockBatches;
                runner.cooldown_left = 4;
            }
        }
        EditBenchPhase::WaitBlockBatches => {
            if runner.cooldown_left > 0 {
                runner.cooldown_left -= 1;
            } else {
                runner.block_main_batches = render.main_opaque_batches;
                runner.block_shadow_batches = render.shadow_batches;
                runner.phase = EditBenchPhase::SculptEdits;
                runner.cooldown_left = 0;
            }
        }
        EditBenchPhase::SculptEdits => {
            if runner.pending.is_some() {
                return;
            }
            if runner.cooldown_left > 0 {
                runner.cooldown_left -= 1;
                return;
            }
            if runner.sculpt_idx < runner.sculpt_ops.len() {
                let (center, delta, mat) = runner.sculpt_ops[runner.sculpt_idx];
                runner.sculpt_idx += 1;
                submit_bench_edit(
                    &mut commands,
                    &mut runner,
                    &cam_state,
                    &shared_mat,
                    &telemetry,
                    &mut meshes,
                    &mut streamer_host,
                    &mut sync,
                    light_volume.as_deref_mut(),
                    false,
                    |s| s.edit_natural_sphere(center, EDIT_BENCH_SCULPT_RADIUS_M, delta, mat),
                );
            } else {
                runner.phase = EditBenchPhase::WaitFinish;
                runner.cooldown_left = 6;
            }
        }
        EditBenchPhase::WaitFinish => {
            if runner.cooldown_left > 0 {
                runner.cooldown_left -= 1;
            }
        }
        EditBenchPhase::Done => {}
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "共享编辑基准执行与当帧同步替换计时助手"
)]
fn submit_bench_edit(
    commands: &mut Commands,
    runner: &mut EditBenchRunner,
    cam_state: &CameraState,
    shared_mat: &SharedTerrainMaterial,
    telemetry: &SharedRenderTelemetry,
    meshes: &mut Assets<Mesh>,
    streamer_host: &mut StreamerHost,
    sync: &mut WorldSyncState,
    light_volume: Option<&mut LightVolumeState>,
    is_block: bool,
    op: impl FnOnce(&mut world::WorldStreamer) -> world::EditOutcome,
) {
    let t0 = Instant::now();
    let streamer = streamer_host
        .streamer
        .as_mut()
        .expect("编辑基准必须存在活跃 WorldStreamer");
    let outcome = op(streamer);
    let cpu_edit_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(outcome.modified_voxels > 0, "编辑基准操作必须真实修改体素");
    let t1 = Instant::now();
    sync.apply_edit_lights_immediately(&outcome.updated_lights, commands, light_volume);
    sync.apply_edit_meshes_immediately(
        streamer,
        &outcome.updated_meshes,
        commands,
        meshes,
        shared_mat,
        cam_state.anchor,
    );
    let gpu_pack_swap_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let seq = telemetry
        .0
        .submitted_edit_seq
        .fetch_add(1, Ordering::Release)
        + 1;
    runner.pending = Some(PendingEditSample {
        seq,
        frame_begin_ns: runner.frame_begin_ns,
        cpu_edit_ms,
        gpu_pack_swap_ms,
        is_block,
    });
    runner.cooldown_left = EDIT_BENCH_INTERVAL_FRAMES;
}

fn step_edit_bench_collect(
    mut runner: ResMut<EditBenchRunner>,
    telemetry: Res<SharedRenderTelemetry>,
    view_config: Res<ViewConfig>,
    render_scale: Option<Res<RenderScalePresenter>>,
    camera: Query<(Has<DepthPrepass>, Has<OcclusionCulling>), With<FlyCamera>>,
    windows: Query<&Window>,
    mut exit: MessageWriter<AppExit>,
) {
    let render = telemetry.0.snapshot();
    if matches!(
        runner.phase,
        EditBenchPhase::BlockEdits
            | EditBenchPhase::WaitBlockBatches
            | EditBenchPhase::SculptEdits
            | EditBenchPhase::WaitFinish
    ) {
        runner.edit_main_batches_max = runner.edit_main_batches_max.max(render.main_opaque_batches);
        runner.edit_shadow_batches_max = runner.edit_shadow_batches_max.max(render.shadow_batches);
    }

    if let Some(pending) = &runner.pending
        && telemetry.0.rendered_edit_seq.load(Ordering::Acquire) >= pending.seq
    {
        let done_ns = telemetry.0.rendered_edit_ns.load(Ordering::Acquire);
        let e2e_frame_ms = done_ns.saturating_sub(pending.frame_begin_ns) as f64 / 1_000_000.0;
        let sample = EditBenchSample {
            cpu_edit_ms: pending.cpu_edit_ms,
            gpu_pack_swap_ms: pending.gpu_pack_swap_ms,
            e2e_frame_ms,
        };
        if pending.is_block {
            runner.block_samples.push(sample);
        } else {
            runner.sculpt_samples.push(sample);
        }
        runner.pending = None;
    }

    if runner.phase == EditBenchPhase::WaitFinish
        && runner.cooldown_left == 0
        && runner.pending.is_none()
    {
        let (width, height, window_mode) = windows.single().map_or((1280, 720, "Windowed"), |w| {
            (
                w.physical_width(),
                w.physical_height(),
                window_mode_label(w.mode),
            )
        });
        let (scale, anti_aliasing) = render_scale
            .as_deref()
            .map_or((RenderScale::Scale100, AntiAliasing::default()), |p| {
                (p.scale, p.anti_aliasing)
            });
        let (depth_prepass, occlusion_culling) = camera.single().unwrap_or((false, false));
        print_edit_report(
            &runner,
            &render,
            *view_config,
            (width, height),
            window_mode,
            scale,
            anti_aliasing,
            depth_prepass,
            occlusion_culling,
        );
        runner.phase = EditBenchPhase::Done;
        exit.write(AppExit::Success);
    }
}

fn window_mode_label(mode: bevy::window::WindowMode) -> &'static str {
    match mode {
        bevy::window::WindowMode::BorderlessFullscreen(_) => "Borderless",
        bevy::window::WindowMode::Fullscreen(_, _) => "Fullscreen",
        bevy::window::WindowMode::Windowed => "Windowed",
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "编辑基准报告汇总场景、硬件、抗锯齿与采样分组统计"
)]
fn print_edit_report(
    runner: &EditBenchRunner,
    render: &RenderSnapshot,
    view_config: ViewConfig,
    resolution: (u32, u32),
    window_mode: &str,
    render_scale: RenderScale,
    anti_aliasing: AntiAliasing,
    depth_prepass: bool,
    occlusion_culling: bool,
) {
    let (gpu_name, backend) = render
        .adapter
        .as_ref()
        .map_or(("unknown", "unknown"), |(n, b)| (n.as_str(), b.as_str()));
    let (render_w, render_h) = scaled_3d_size(resolution, render_scale);
    println!("=== Verdantor Client Edit Latency Benchmark ===");
    println!(
        "lod_max             : {} ({:.0} m effective, radius={})",
        view_config.lod_max,
        view_config.effective_radius_meters(),
        view_config.radius_chunks
    );
    println!(
        "window_resolution   : {}x{} ({window_mode})",
        resolution.0, resolution.1
    );
    println!(
        "render_scale        : {}% ({render_w}x{render_h})",
        render_scale.percent()
    );
    println!("anti_aliasing       : {}", anti_aliasing.label());
    println!(
        "depth_prepass       : {} | occlusion_culling={}",
        depth_prepass, occlusion_culling
    );
    println!("gpu_adapter         : {gpu_name} ({backend})");
    println!("pipelined_rendering : {}", runner.pipelined_rendering);
    println!();

    print_edit_group("block_edits", &runner.block_samples);
    println!(
        "block_wall_batches  : main_opaque_batches={} (max={}) | shadow_batches={} (max={})",
        runner.block_main_batches,
        runner.edit_main_batches_max,
        runner.block_shadow_batches,
        runner.edit_shadow_batches_max
    );
    println!();
    print_edit_group("sculpt_edits", &runner.sculpt_samples);
    println!(
        "post_edit_batches   : main_opaque_batches={} (bins={}) | shadow_batches={} ({} views)",
        render.main_opaque_batches,
        render.main_opaque_bins,
        render.shadow_batches,
        render.shadow_views
    );
}

pub(crate) fn print_edit_group(name: &str, samples: &[EditBenchSample]) {
    let cpu: Vec<f64> = samples.iter().map(|s| s.cpu_edit_ms).collect();
    let swap: Vec<f64> = samples.iter().map(|s| s.gpu_pack_swap_ms).collect();
    let e2e: Vec<f64> = samples.iter().map(|s| s.e2e_frame_ms).collect();
    let cpu_s = summarize(&cpu);
    let swap_s = summarize(&swap);
    let e2e_s = summarize(&e2e);
    println!("[{name}] (ops={})", samples.len());
    println!(
        "cpu_edit_ms         : median={:.3} | p95={:.3} | max={:.3}",
        cpu_s.p50_ms, cpu_s.p95_ms, cpu_s.max_ms
    );
    println!(
        "gpu_pack_swap_ms    : median={:.3} | p95={:.3} | max={:.3}",
        swap_s.p50_ms, swap_s.p95_ms, swap_s.max_ms
    );
    println!(
        "e2e_frame_ms        : median={:.3} | p95={:.3} | max={:.3}",
        e2e_s.p50_ms, e2e_s.p95_ms, e2e_s.max_ms
    );
}

fn advance_bench_flight(camera: &mut Transform, speed_mps: f32, frame_ms: Option<f64>) -> f32 {
    let dt = frame_ms.map_or(1.0 / 120.0, |ms| (ms as f32 / 1000.0).min(0.05));
    let forward = Vec3::new(0.25, 0.0, -0.968_245_8).normalize();
    let dist = speed_mps * dt;
    camera.translation += forward * dist;
    dist
}

pub(crate) struct FrameSummary {
    pub(crate) samples: usize,
    pub(crate) mean_ms: f64,
    pub(crate) p50_ms: f64,
    pub(crate) p95_ms: f64,
    pub(crate) p99_ms: f64,
    pub(crate) max_ms: f64,
    pub(crate) fps_p50: f64,
    pub(crate) fps_mean: f64,
}

pub(crate) fn summarize(samples: &[f64]) -> FrameSummary {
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

#[expect(
    clippy::too_many_arguments,
    reason = "场景基准报告需打印视距、显示配置、硬件特性与三阶段指标"
)]
fn print_report(
    runner: &BenchRunner,
    sync: &WorldSyncState,
    view_config: ViewConfig,
    resolution: (u32, u32),
    window_mode: &str,
    render_scale: RenderScale,
    anti_aliasing: AntiAliasing,
    depth_prepass: bool,
    occlusion_culling: bool,
    pbr_stats: Option<PbrAtlasStats>,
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
    println!("lod_quality         : {}", view_config.lod_quality.label());
    println!(
        "radius              : {} chunks (L0 {:.0} m)",
        view_config.radius_chunks,
        view_config.l0_radius_meters()
    );
    println!(
        "window_resolution   : {}x{} ({window_mode})",
        resolution.0, resolution.1
    );
    let (render_w, render_h) = scaled_3d_size(resolution, render_scale);
    println!(
        "render_scale        : {}% ({render_w}x{render_h})",
        render_scale.percent()
    );
    println!("anti_aliasing       : {}", anti_aliasing.label());
    println!(
        "depth_prepass       : {} | occlusion_culling={}",
        depth_prepass, occlusion_culling
    );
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
    if let Some(pbr) = pbr_stats {
        println!(
            "pbr_texture_array   : {}x{} x{} layers ({} mips, maps={}) | vram={:.2} MiB | cpu_build={:.2} ms",
            pbr.width,
            pbr.height,
            pbr.layer_count,
            pbr.mip_level_count,
            pbr.loaded_maps,
            pbr.vram_bytes as f64 / (1024.0 * 1024.0),
            pbr.build_ms,
        );
    }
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
