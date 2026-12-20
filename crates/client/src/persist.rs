use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use bevy::app::{AppExit, OnAppExitSystems};
use bevy::prelude::*;
use bevy::render::pipelined_rendering::PipelinedRenderingPlugin;
use voxel::{BlockId, ChunkCoord, LocalPos, NaturalId, NaturalSample};
use world::{
    BLOCK_AIR, CHARACTER_EYE_HEIGHT, CharacterState, ContentRegistry, LodCoord, MAX_LOD_LEVEL,
    PlayerProfile, StreamerConfig, TerrainConfig, TerrainGenerator, TerrainPalette,
    VOXEL_SIZE_METERS, WorldEvent, WorldMeta, WorldStorage, WorldStreamer, save_player_profile,
};

use crate::bench::{EditBenchSample, print_edit_group};
use crate::camera::{CameraState, ClientStep, FlyCamera};
use crate::diagnostics::{BenchActivity, FrameDiagnostics};
use crate::inventory_ui::PlayerInventory;
use crate::light_volume::LightVolumeState;
use crate::material::{SharedTerrainMaterial, TerrainGlobals};
use crate::menu::sanitize_ascii_ui;
use crate::player::{ColliderHoldState, MoveMode, PlayerState};
use crate::world_sync::{SharedRenderTelemetry, StreamerHost, WorldSyncState};

const PERSIST_WARMUP_FRAMES: usize = 30;
const PERSIST_EDIT_INTERVAL_FRAMES: usize = 6;
const PERSIST_SCULPT_RADIUS_M: f32 = 1.5;

pub(crate) fn create_world_storage(
    dir: &Path,
    seed: u64,
    base_registry: &ContentRegistry,
) -> Result<(Arc<WorldStorage>, WorldMeta, ContentRegistry), String> {
    let mut meta = WorldMeta::with_seed(seed);
    meta.natural_palette = base_registry.natural_palette().to_vec();
    meta.block_palette = base_registry.block_palette().to_vec();
    let storage = WorldStorage::create_new(dir, meta)
        .map_err(|e| format!("Failed to create world directory '{}': {e}", dir.display()))?;
    bind_storage_palette(storage, dir, base_registry)
}

pub(crate) fn open_world_storage(
    dir: &Path,
    base_registry: &ContentRegistry,
) -> Result<(Arc<WorldStorage>, WorldMeta, ContentRegistry), String> {
    let storage = WorldStorage::open_existing(dir)
        .map_err(|e| format!("Failed to open world directory '{}': {e}", dir.display()))?;
    bind_storage_palette(storage, dir, base_registry)
}

fn bind_storage_palette(
    storage: WorldStorage,
    dir: &Path,
    base_registry: &ContentRegistry,
) -> Result<(Arc<WorldStorage>, WorldMeta, ContentRegistry), String> {
    let mut meta = storage.meta();
    let bound = base_registry.bind_world_palette(&meta.natural_palette, &meta.block_palette)?;
    if meta.natural_palette != bound.natural_palette()
        || meta.block_palette != bound.block_palette()
    {
        meta.natural_palette = bound.natural_palette().to_vec();
        meta.block_palette = bound.block_palette().to_vec();
        storage
            .save_meta(meta.clone())
            .map_err(|e| format!("Failed to save world palette to '{}': {e}", dir.display()))?;
    }
    Ok((Arc::new(storage), meta, bound))
}

pub(crate) struct TempWorldDir {
    path: PathBuf,
}

impl TempWorldDir {
    pub(crate) fn prepare() -> Result<Self, String> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "verdantor_persist_bench_{}_{nanos}",
            std::process::id()
        ));
        if dir.exists() {
            let _ = fs::remove_dir_all(&dir);
        }
        fs::create_dir_all(&dir).map_err(|e| {
            format!(
                "Failed to create temp persist directory '{}': {e}",
                dir.display()
            )
        })?;
        Ok(Self { path: dir })
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempWorldDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[derive(Resource, Default)]
struct PersistExitGuard {
    flushed: bool,
}

/// 持久化生命周期插件：启动时对齐世界锚点材质偏移，退出时保存最新 `world.meta` 并阻塞排空脏块。
pub(crate) struct PersistExitPlugin;

impl Plugin for PersistExitPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<PersistExitGuard>()
            .add_systems(Startup, sync_initial_world_offset)
            .add_systems(Last, flush_and_save_on_exit.in_set(OnAppExitSystems));
    }
}

fn sync_initial_world_offset(
    cam_state: Res<CameraState>,
    mut terrain_globals: Option<ResMut<TerrainGlobals>>,
) {
    if cam_state.anchor == ChunkCoord::default() {
        return;
    }
    if let Some(globals) = terrain_globals.as_deref_mut() {
        globals.set_world_offset(cam_state.anchor);
    }
}

pub(crate) fn format_io_save_error(context: &str, err: &std::io::Error) -> String {
    let msg = err.to_string();
    if msg.is_ascii() && !msg.chars().any(|c| c.is_ascii_control()) {
        format!("{context}: {msg}")
    } else {
        format!("{context}: {:?}", err.kind())
    }
}

fn build_updated_meta(
    storage: &WorldStorage,
    cam_state: &CameraState,
    player: &PlayerState,
    camera_tf: Option<&Transform>,
) -> WorldMeta {
    let prev_meta = storage.meta();
    let player_pos = camera_tf.map_or(prev_meta.player_pos, |tf| {
        cam_state.world_meters_f32(tf.translation)
    });
    WorldMeta {
        player_pos,
        player_yaw_pitch: [cam_state.yaw, cam_state.pitch],
        walk_mode: player.mode == MoveMode::Walk,
        ..prev_meta
    }
}

/// Phase 1 of two-phase Save & Return to Title: non-destructively flush dirty chunks,
/// save `world.meta`, and save `player.toml` while keeping `WorldStreamer` intact.
pub(crate) fn save_active_world(
    streamer: &WorldStreamer,
    cam_state: &CameraState,
    player: &PlayerState,
    camera_tf: Option<&Transform>,
    profile: Option<&PlayerProfile>,
) -> Result<(), String> {
    streamer
        .flush_storage()
        .map_err(|err| format_io_save_error("Failed to flush dirty chunks", &err))?;
    let Some(storage) = streamer.storage() else {
        return Ok(());
    };
    let updated_meta = build_updated_meta(storage, cam_state, player, camera_tf);
    storage
        .save_meta(updated_meta)
        .map_err(|err| format_io_save_error("Failed to save world.meta", &err))?;
    if let Some(profile) = profile {
        save_player_profile(storage.dir(), profile).map_err(|err| sanitize_ascii_ui(&err))?;
    }
    Ok(())
}

pub(crate) fn save_and_shutdown_streamer(
    streamer: WorldStreamer,
    cam_state: &CameraState,
    player: &PlayerState,
    camera_tf: Option<&Transform>,
    profile: Option<&PlayerProfile>,
) -> Result<(), String> {
    let mut meta_err = None;
    if let Some(storage) = streamer.storage() {
        let updated_meta = build_updated_meta(storage, cam_state, player, camera_tf);
        if let Err(err) = storage.save_meta(updated_meta) {
            meta_err = Some(format_io_save_error("Failed to save world.meta", &err));
        }
        if let Some(profile) = profile
            && let Err(err) = save_player_profile(storage.dir(), profile)
            && meta_err.is_none()
        {
            meta_err = Some(sanitize_ascii_ui(&err));
        }
    }
    let shutdown_res = streamer
        .shutdown()
        .map_err(|err| format_io_save_error("Failed to flush and close world storage", &err));
    match (meta_err, shutdown_res) {
        (Some(e), _) | (None, Err(e)) => Err(e),
        (None, Ok(())) => Ok(()),
    }
}

fn flush_and_save_on_exit(
    mut exits: MessageReader<AppExit>,
    cam_state: Res<CameraState>,
    player: Res<PlayerState>,
    inventory: Option<Res<PlayerInventory>>,
    camera: Query<&Transform, With<FlyCamera>>,
    mut streamer_host: NonSendMut<StreamerHost>,
    mut guard: ResMut<PersistExitGuard>,
) {
    if guard.flushed || exits.read().next().is_none() {
        return;
    }
    guard.flushed = true;
    let Some(streamer) = streamer_host.take_and_reset_channel() else {
        return;
    };
    if let Err(err) = save_and_shutdown_streamer(
        streamer,
        &cam_state,
        &player,
        camera.single().ok(),
        inventory.as_deref().map(|i| &i.profile),
    ) {
        eprintln!("verdantor: {err}");
    }
}

#[derive(Clone)]
pub(crate) struct PersistExpectation {
    pub(crate) meta: WorldMeta,
    pub(crate) focus_chunk: ChunkCoord,
    pub(crate) brick_checks: Vec<([i64; 3], BlockId)>,
    pub(crate) brick_ray_checks: Vec<([f32; 3], [f32; 3], [i64; 3])>,
    pub(crate) sculpt_voxel_samples: Vec<([i64; 3], NaturalSample)>,
    pub(crate) sculpt_ray_check: ([f32; 3], [f32; 3], [f32; 3]),
    pub(crate) expected_non_empty_meshes: HashMap<ChunkCoord, (usize, usize)>,
    pub(crate) target_chunks: Vec<ChunkCoord>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PersistPhase {
    ColdLoad,
    Warmup,
    BlockEdits,
    SculptEdit,
    WaitFinish,
    Done,
}

struct PendingSample {
    seq: u64,
    frame_begin_ns: u64,
    cpu_edit_ms: f64,
    gpu_pack_swap_cpu_ms: f64,
    is_block: bool,
}

#[derive(Resource)]
struct PersistBenchRunner {
    phase: PersistPhase,
    pipelined_rendering: bool,
    content: Arc<ContentRegistry>,
    settled_ticks: usize,
    warmup_left: usize,
    cooldown_left: usize,
    frame_begin_ns: u64,
    block_ops: Vec<([i64; 3], BlockId)>,
    block_idx: usize,
    brick_ray_probes: Vec<([f32; 3], [f32; 3], [i64; 3])>,
    sculpt_center: [f32; 3],
    sculpt_ray_origin: [f32; 3],
    sculpt_before_dist: f32,
    final_blocks: HashMap<[i64; 3], BlockId>,
    target_chunks: HashSet<ChunkCoord>,
    mesh_dims: HashMap<ChunkCoord, (usize, usize)>,
    pending: Option<PendingSample>,
    block_samples: Vec<EditBenchSample>,
    sculpt_samples: Vec<EditBenchSample>,
    max_main_batches: usize,
    max_shadow_batches: usize,
    out: Arc<Mutex<Option<PersistExpectation>>>,
}

pub(crate) struct PersistBenchPlugin {
    pub(crate) pipelined_rendering: bool,
    pub(crate) content: Arc<ContentRegistry>,
    pub(crate) out: Arc<Mutex<Option<PersistExpectation>>>,
}

impl Plugin for PersistBenchPlugin {
    fn build(&self, app: &mut App) {
        let pipelined =
            self.pipelined_rendering && app.is_plugin_added::<PipelinedRenderingPlugin>();
        if let Some(mut diag) = app.world_mut().get_resource_mut::<FrameDiagnostics>() {
            diag.set_bench_activity(BenchActivity::ColdLoad);
        }
        app.insert_resource(PersistBenchRunner {
            phase: PersistPhase::ColdLoad,
            pipelined_rendering: pipelined,
            content: Arc::clone(&self.content),
            settled_ticks: 0,
            warmup_left: PERSIST_WARMUP_FRAMES,
            cooldown_left: 0,
            frame_begin_ns: 0,
            block_ops: Vec::new(),
            block_idx: 0,
            brick_ray_probes: Vec::new(),
            sculpt_center: [0.0; 3],
            sculpt_ray_origin: [0.0; 3],
            sculpt_before_dist: 0.0,
            final_blocks: HashMap::new(),
            target_chunks: HashSet::new(),
            mesh_dims: HashMap::new(),
            pending: None,
            block_samples: Vec::new(),
            sculpt_samples: Vec::new(),
            max_main_batches: 0,
            max_shadow_batches: 0,
            out: Arc::clone(&self.out),
        })
        .add_systems(First, mark_persist_frame_begin)
        .add_systems(Update, step_persist_bench_update.in_set(ClientStep::Edit))
        .add_systems(Last, step_persist_bench_collect.before(OnAppExitSystems));
    }
}

fn mark_persist_frame_begin(
    mut runner: ResMut<PersistBenchRunner>,
    telemetry: Res<SharedRenderTelemetry>,
    mut diag: Option<ResMut<FrameDiagnostics>>,
) {
    runner.frame_begin_ns = telemetry.0.elapsed_ns();
    if let Some(diag) = diag.as_deref_mut() {
        let activity = match runner.phase {
            PersistPhase::ColdLoad | PersistPhase::Done => BenchActivity::ColdLoad,
            _ => BenchActivity::Active,
        };
        diag.set_bench_activity(activity);
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "持久化阶段 A 真机基准需协调相机姿态、流式网格与共享碰撞查询"
)]
fn step_persist_bench_update(
    mut commands: Commands,
    mut runner: ResMut<PersistBenchRunner>,
    mut cam_state: ResMut<CameraState>,
    mut player: ResMut<PlayerState>,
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
        PersistPhase::ColdLoad => {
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
                let collider = streamer_host
                    .streamer
                    .as_ref()
                    .expect("持久化阶段 A 必须存在活跃 WorldStreamer")
                    .collider();
                let center_hit = collider
                    .raycast([8.25, 24.0, 2.25], [0.0, -1.0, 0.0], 32.0)
                    .expect("持久化阶段 A 必须命中近景地表");
                let vx = center_hit.place_voxel[0];
                let vz = center_hit.place_voxel[2];
                let mut col_y = [center_hit.place_voxel[1]; 3];
                for (i, dx) in [-1_i64, 0, 1].into_iter().enumerate() {
                    let rx = (vx + dx) as f32 * VOXEL_SIZE_METERS + 0.25;
                    let rz = vz as f32 * VOXEL_SIZE_METERS + 0.25;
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
                runner.block_ops = vec![
                    ([vx - 1, col_y[0], vz], brick),
                    ([vx, col_y[1], vz], brick),
                    ([vx + 1, col_y[2], vz], brick),
                    ([vx - 1, col_y[0] + 1, vz], wood),
                    ([vx, col_y[1] + 1, vz], stone),
                    ([vx + 1, col_y[2] + 1, vz], brick),
                    ([vx, col_y[1] + 2, vz], stone),
                    ([vx + 1, col_y[2] + 2, vz], brick),
                    ([vx, col_y[1] + 2, vz], BLOCK_AIR),
                ];
                let top_left = [vx - 1, col_y[0] + 1, vz];
                let top_mid = [vx, col_y[1] + 1, vz];
                let top_right = [vx + 1, col_y[2] + 2, vz];
                runner.brick_ray_probes = [top_left, top_mid, top_right]
                    .into_iter()
                    .map(|v| {
                        let cx = (v[0] as f32 + 0.5) * VOXEL_SIZE_METERS;
                        let cy = (v[1] as f32 + 0.5) * VOXEL_SIZE_METERS;
                        let cz = (v[2] as f32 + 0.5) * VOXEL_SIZE_METERS;
                        ([cx, cy + 4.0, cz], [0.0, -1.0, 0.0], v)
                    })
                    .collect();

                let sculpt_hit = collider
                    .raycast(
                        [center_hit.point_m[0] - 3.5, 24.0, center_hit.point_m[2]],
                        [0.0, -1.0, 0.0],
                        32.0,
                    )
                    .unwrap_or(center_hit);
                let sp = sculpt_hit.point_m;
                let ray_origin = [sp[0], sp[1] + 4.0, sp[2]];
                let before = collider
                    .raycast(ray_origin, [0.0, -1.0, 0.0], 24.0)
                    .expect("雕刻前射线必须命中地表");
                runner.sculpt_center = sp;
                runner.sculpt_ray_origin = ray_origin;
                runner.sculpt_before_dist = before.distance;

                // 站定在操作点旁边的地表上并切为 Walk 模式，测试世界元数据中非默认位置/视角/行走模式持久化。
                let stand_hit = collider
                    .raycast(
                        [
                            center_hit.point_m[0] + 1.5,
                            24.0,
                            center_hit.point_m[2] + 6.5,
                        ],
                        [0.0, -1.0, 0.0],
                        32.0,
                    )
                    .unwrap_or(center_hit);
                let eye_pos = [
                    stand_hit.point_m[0],
                    stand_hit.point_m[1] + CHARACTER_EYE_HEIGHT,
                    stand_hit.point_m[2],
                ];
                cam_state.yaw = 0.28;
                cam_state.pitch = -0.24;
                player.mode = MoveMode::Walk;
                player.collider_hold = ColliderHoldState::Active;
                player.character = CharacterState::new([
                    eye_pos[0],
                    eye_pos[1] - CHARACTER_EYE_HEIGHT,
                    eye_pos[2],
                ]);
                player.character.grounded = true;
                camera.translation = cam_state.local_from_world(eye_pos);
                camera.rotation =
                    Quat::from_euler(EulerRot::YXZ, cam_state.yaw, cam_state.pitch, 0.0);

                runner.phase = PersistPhase::Warmup;
                runner.warmup_left = PERSIST_WARMUP_FRAMES;
            }
        }
        PersistPhase::Warmup => {
            if runner.warmup_left > 0 {
                runner.warmup_left -= 1;
            } else if sync.is_settled() {
                runner.phase = PersistPhase::BlockEdits;
                runner.cooldown_left = 0;
            }
        }
        PersistPhase::BlockEdits => {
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
                runner.final_blocks.insert(voxel, block);
                submit_persist_edit(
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
                    PERSIST_EDIT_INTERVAL_FRAMES,
                    |s| s.edit_block(voxel, block),
                );
            } else {
                runner.phase = PersistPhase::SculptEdit;
                runner.cooldown_left = 0;
            }
        }
        PersistPhase::SculptEdit => {
            if runner.pending.is_some() {
                return;
            }
            if runner.cooldown_left > 0 {
                runner.cooldown_left -= 1;
                return;
            }
            let center = runner.sculpt_center;
            submit_persist_edit(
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
                4,
                |s| s.edit_natural_sphere(center, PERSIST_SCULPT_RADIUS_M, 255, NaturalId(0)),
            );
            runner.phase = PersistPhase::WaitFinish;
        }
        PersistPhase::WaitFinish => {
            if runner.cooldown_left > 0 {
                runner.cooldown_left -= 1;
            }
        }
        PersistPhase::Done => {}
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "共享持久化编辑阶段 A 的同步测时、脏块跟踪与 GPU 替换助手"
)]
fn submit_persist_edit(
    commands: &mut Commands,
    runner: &mut PersistBenchRunner,
    cam_state: &CameraState,
    shared_mat: &SharedTerrainMaterial,
    telemetry: &SharedRenderTelemetry,
    meshes: &mut Assets<Mesh>,
    streamer_host: &mut StreamerHost,
    sync: &mut WorldSyncState,
    light_volume: Option<&mut LightVolumeState>,
    is_block: bool,
    cooldown: usize,
    op: impl FnOnce(&mut WorldStreamer) -> world::EditOutcome,
) {
    let t0 = Instant::now();
    let streamer = streamer_host
        .streamer
        .as_mut()
        .expect("持久化阶段 A 必须存在活跃 WorldStreamer");
    let outcome = op(streamer);
    let cpu_edit_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(outcome.modified_voxels > 0, "阶段 A 编辑操作必须修改体素");
    for &c in &outcome.dirty_chunks {
        runner.target_chunks.insert(c);
    }
    for (lod, geom) in &outcome.updated_meshes {
        runner
            .mesh_dims
            .insert(lod.coord, (geom.vertices.len(), geom.indices.len()));
    }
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
    let gpu_pack_swap_cpu_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let seq = telemetry
        .0
        .submitted_edit_seq
        .fetch_add(1, Ordering::Release)
        + 1;
    runner.pending = Some(PendingSample {
        seq,
        frame_begin_ns: runner.frame_begin_ns,
        cpu_edit_ms,
        gpu_pack_swap_cpu_ms,
        is_block,
    });
    runner.cooldown_left = cooldown;
}

fn step_persist_bench_collect(
    mut runner: ResMut<PersistBenchRunner>,
    telemetry: Res<SharedRenderTelemetry>,
    cam_state: Res<CameraState>,
    player: Res<PlayerState>,
    camera: Single<&Transform, With<FlyCamera>>,
    streamer_host: NonSend<StreamerHost>,
    mut exit: MessageWriter<AppExit>,
) {
    let render = telemetry.0.snapshot();
    if matches!(
        runner.phase,
        PersistPhase::BlockEdits | PersistPhase::SculptEdit | PersistPhase::WaitFinish
    ) {
        runner.max_main_batches = runner.max_main_batches.max(render.main_opaque_batches);
        runner.max_shadow_batches = runner.max_shadow_batches.max(render.shadow_batches);
    }

    if let Some(pending) = &runner.pending
        && telemetry.0.render_ack_edit_seq.load(Ordering::Acquire) >= pending.seq
    {
        let done_ns = telemetry.0.render_ack_edit_ns.load(Ordering::Acquire);
        let render_schedule_ack_ms =
            done_ns.saturating_sub(pending.frame_begin_ns) as f64 / 1_000_000.0;
        let sample = EditBenchSample {
            cpu_edit_ms: pending.cpu_edit_ms,
            gpu_pack_swap_cpu_ms: pending.gpu_pack_swap_cpu_ms,
            render_schedule_ack_ms,
        };
        if pending.is_block {
            runner.block_samples.push(sample);
        } else {
            runner.sculpt_samples.push(sample);
        }
        runner.pending = None;
    }

    if runner.phase == PersistPhase::WaitFinish
        && runner.cooldown_left == 0
        && runner.pending.is_none()
    {
        let streamer = streamer_host
            .streamer
            .as_ref()
            .expect("持久化阶段 A 必须存在活跃 WorldStreamer");
        let collider = streamer.collider();
        let storage = streamer
            .storage()
            .expect("持久化阶段 A 必须绑定 WorldStorage");

        let mut brick_ray_checks = Vec::with_capacity(runner.brick_ray_probes.len());
        for &(origin, dir, expected_voxel) in &runner.brick_ray_probes {
            let hit = collider
                .raycast(origin, dir, 24.0)
                .expect("阶段 A 硬砖块顶部射线必须命中");
            assert!(hit.is_block, "命中必须识别为硬方块");
            assert_eq!(hit.hit_voxel, expected_voxel, "命中体素必须匹配所砌硬方块");
            brick_ray_checks.push((origin, dir, expected_voxel));
        }

        let sculpt_after = collider
            .raycast(runner.sculpt_ray_origin, [0.0, -1.0, 0.0], 24.0)
            .expect("阶段 A 雕刻坑射线必须命中坑底自然表面");
        assert!(!sculpt_after.is_block, "雕刻坑底必须保持自然表面属性");
        assert!(
            sculpt_after.distance > runner.sculpt_before_dist + 0.25,
            "雕刻后坑底深度必须明显加深: before={}, after={}",
            runner.sculpt_before_dist,
            sculpt_after.distance
        );

        let sc_vox = [
            (runner.sculpt_center[0] / VOXEL_SIZE_METERS).floor() as i64,
            (runner.sculpt_center[1] / VOXEL_SIZE_METERS).floor() as i64,
            (runner.sculpt_center[2] / VOXEL_SIZE_METERS).floor() as i64,
        ];
        let mut sculpt_voxel_samples = Vec::new();
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    let wv = [sc_vox[0] + dx, sc_vox[1] + dy, sc_vox[2] + dz];
                    let cc = ChunkCoord::from_world_voxel(wv[0], wv[1], wv[2]);
                    let lp = LocalPos::from_world_voxel(wv[0], wv[1], wv[2]);
                    if let Some(chunk) = streamer.chunk(cc) {
                        sculpt_voxel_samples.push((wv, chunk.get(lp.index()).natural));
                    }
                }
            }
        }
        assert!(
            !sculpt_voxel_samples.is_empty(),
            "阶段 A 必须采集到雕刻球心周边自然体素样本"
        );

        let expected_non_empty_meshes: HashMap<ChunkCoord, (usize, usize)> = runner
            .mesh_dims
            .iter()
            .filter(|&(_, &(verts, indices))| verts > 0 && indices > 0)
            .map(|(&c, &dims)| (c, dims))
            .collect();
        assert!(
            !expected_non_empty_meshes.is_empty(),
            "阶段 A 至少必须有非空编辑网格"
        );

        let base_meta = storage.meta();
        let expected_meta = WorldMeta {
            player_pos: cam_state.world_meters_f32(camera.translation),
            player_yaw_pitch: [cam_state.yaw, cam_state.pitch],
            walk_mode: player.mode == MoveMode::Walk,
            ..base_meta
        };
        let focus_chunk = cam_state.chunk_coord(camera.translation);

        *runner.out.lock().expect("expectation lock") = Some(PersistExpectation {
            meta: expected_meta,
            focus_chunk,
            brick_checks: runner.final_blocks.iter().map(|(&k, &v)| (k, v)).collect(),
            brick_ray_checks,
            sculpt_voxel_samples,
            sculpt_ray_check: (
                runner.sculpt_ray_origin,
                [0.0, -1.0, 0.0],
                sculpt_after.point_m,
            ),
            expected_non_empty_meshes,
            target_chunks: runner.target_chunks.iter().copied().collect(),
        });

        println!(
            "=== Verdantor M4 Persistence E2E Stage A (GPU / pipelined={}) ===",
            runner.pipelined_rendering
        );
        println!(
            "ack_endpoint        : RenderSystems::PostCleanup (global extract seq; uncoupled from mesh version / swapchain present)"
        );
        print_edit_group("persist_block_edits", &runner.block_samples);
        print_edit_group("persist_sculpt_edit", &runner.sculpt_samples);
        println!(
            "stage_a_batches     : main_opaque_batches_max={} | shadow_batches_max={}",
            runner.max_main_batches, runner.max_shadow_batches
        );
        assert_eq!(
            runner.max_main_batches, 1,
            "持久化开启下编辑主通道批次必须保持 1"
        );

        runner.phase = PersistPhase::Done;
        exit.write(AppExit::Success);
    }
}

pub(crate) fn verify_persist_stage_b(
    dir: &Path,
    lod_max: u8,
    base_registry: &ContentRegistry,
    expectation: &PersistExpectation,
) -> Result<(), String> {
    let t_open = Instant::now();
    // 阶段 B 严格走打开已有世界路径，从 world.redb 恢复权威世界元数据（含 seed 与调色板）。
    let storage = Arc::new(
        WorldStorage::open_existing(dir)
            .map_err(|e| format!("Failed to reopen WorldStorage in stage B: {e}"))?,
    );
    let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
    let recovered_meta = storage.meta();
    assert_eq!(
        recovered_meta, expectation.meta,
        "阶段 B 恢复的 WorldMeta 必须与阶段 A 退出前完全一致"
    );

    let bound_registry = base_registry.bind_world_palette(
        &recovered_meta.natural_palette,
        &recovered_meta.block_palette,
    )?;

    let stats_after_open = storage.stats();
    assert!(
        stats_after_open.saved_chunks > 0,
        "阶段 A 退出后 world.redb 必须至少持久化 1 个脏区块"
    );
    assert_eq!(
        stats_after_open.pending_dirty, 0,
        "阶段 A 退出排空后重开 pending_dirty 必须为 0"
    );

    let generator = TerrainGenerator::from_registry(
        TerrainConfig {
            seed: recovered_meta.seed,
            ..TerrainConfig::default()
        },
        &bound_registry,
    )?;
    let _ = TerrainPalette::from_registry(&bound_registry)?;
    let mut streamer = WorldStreamer::with_storage(
        generator,
        StreamerConfig {
            max_lod: lod_max.min(MAX_LOD_LEVEL),
            ..StreamerConfig::default()
        },
        Arc::clone(&storage),
    )
    .with_content(Arc::new(bound_registry.clone()));
    let mut events = Vec::with_capacity(256);

    // 0. 冷重启后未踏入 L0 范围前，先从远景 L1 直接加载并验证已存硬方块编辑可见。
    let mut l1_verified = false;
    if lod_max >= 1 {
        let probe_v = expectation.brick_ray_checks[0].2;
        let brick_chunk = ChunkCoord::from_world_voxel(probe_v[0], probe_v[1], probe_v[2]);
        let l1_coord = LodCoord::l0(brick_chunk).parent();
        let l1_focus = brick_chunk.offset(10, 0, 0).expect("L1 远景焦点不得溢出");
        streamer.update_focus(l1_focus, 3);
        streamer.wait_until_idle(&mut events);
        assert!(
            streamer.chunk(brick_chunk).is_none(),
            "冷重启 L1 远景视角不应加载目标 L0 块"
        );
        let l1_geom = events
            .iter()
            .rev()
            .find_map(|ev| match ev {
                WorldEvent::MeshReady { coord, geometry } if *coord == l1_coord => Some(geometry),
                WorldEvent::MeshSwap(batch) => batch
                    .install
                    .iter()
                    .find_map(|(coord, geometry)| (*coord == l1_coord).then_some(geometry)),
                _ => None,
            })
            .expect("冷重启 L1 远景必须产出包含存档改造的粗网格");
        assert!(
            l1_geom
                .vertices
                .iter()
                .any(|v| mesher::is_block_material(v.materials[0])),
            "冷重启 L1 远景网格必须直接显现存档中的硬方块"
        );
        l1_verified = true;
        events.clear();
    }

    // 1. 重启恢复加载并验证全部体素、非空网格与射线拾取。
    let t_reload = Instant::now();
    streamer.update_focus(expectation.focus_chunk, 3);
    streamer.wait_until_idle(&mut events);
    let reload_ms = t_reload.elapsed().as_secs_f64() * 1000.0;
    let reload_meshes = collect_l0_mesh_dims(&events);
    verify_world_matches(&streamer, &reload_meshes, expectation, "reboot_reload");

    // 2. 移出 256m+（320m = 20 chunks）触发目标区块彻底卸载。
    events.clear();
    let far_focus = expectation
        .focus_chunk
        .offset(24, 0, 0)
        .expect("远距卸载焦点不得溢出");
    streamer.update_focus(far_focus, 3);
    streamer.wait_until_idle(&mut events);
    for &coord in &expectation.target_chunks {
        assert!(
            streamer.chunk(coord).is_none(),
            "移出 384m 后目标区块 {coord:?} 必须从内存中彻底卸载"
        );
        assert!(
            !streamer.collider().contains(coord),
            "移出 384m 后目标区块 {coord:?} 的碰撞体必须彻底卸载"
        );
    }

    // 3. 移回原焦点重新从 world.redb 重载并再次全量验证。
    events.clear();
    let t_reenter = Instant::now();
    streamer.update_focus(expectation.focus_chunk, 3);
    streamer.wait_until_idle(&mut events);
    let reenter_ms = t_reenter.elapsed().as_secs_f64() * 1000.0;
    let reenter_meshes = collect_l0_mesh_dims(&events);
    verify_world_matches(&streamer, &reenter_meshes, expectation, "evict_and_reload");

    streamer
        .shutdown_storage()
        .map_err(|e| format!("Failed to close storage in stage B: {e}"))?;

    println!();
    println!("=== Verdantor M4 Persistence E2E Stage B (Cold Reopen + 384m Evict/Reload) ===");
    println!(
        "storage_reopen      : {:.2} ms | saved_chunks={} | db_bytes={}",
        open_ms, stats_after_open.saved_chunks, stats_after_open.log_bytes
    );
    println!(
        "meta_restored       : seed=0x{:016x} | pos={:?} | yaw_pitch={:?} | walk_mode={}",
        recovered_meta.seed,
        recovered_meta.player_pos,
        recovered_meta.player_yaw_pitch,
        recovered_meta.walk_mode
    );
    println!(
        "reboot_reload_ms    : {:.2} ms | evict_384m_reload_ms={:.2} ms",
        reload_ms, reenter_ms
    );
    println!(
        "verified_invariants : bricks={} | brick_rays={} | sculpt_voxels={} | non_empty_meshes={} | cold_l1_overlay={l1_verified}",
        expectation.brick_checks.len(),
        expectation.brick_ray_checks.len(),
        expectation.sculpt_voxel_samples.len(),
        expectation.expected_non_empty_meshes.len()
    );
    Ok(())
}

fn collect_l0_mesh_dims(events: &[WorldEvent]) -> HashMap<ChunkCoord, (usize, usize)> {
    let mut dims = HashMap::new();
    let record = |dims: &mut HashMap<ChunkCoord, (usize, usize)>,
                  coord: LodCoord,
                  geometry: &Arc<mesher::SurfaceGeometry>| {
        if coord.level != 0 {
            return;
        }
        if geometry.is_empty() {
            dims.remove(&coord.coord);
        } else {
            dims.insert(
                coord.coord,
                (geometry.vertices.len(), geometry.indices.len()),
            );
        }
    };
    for ev in events {
        match ev {
            WorldEvent::MeshReady { coord, geometry } => record(&mut dims, *coord, geometry),
            WorldEvent::MeshUnloaded(coord) if coord.level == 0 => {
                dims.remove(&coord.coord);
            }
            WorldEvent::MeshSwap(batch) => {
                for (coord, geometry) in &batch.install {
                    record(&mut dims, *coord, geometry);
                }
                for coord in &batch.unload {
                    if coord.level == 0 {
                        dims.remove(&coord.coord);
                    }
                }
            }
            _ => {}
        }
    }
    dims
}

fn verify_world_matches(
    streamer: &WorldStreamer,
    meshes: &HashMap<ChunkCoord, (usize, usize)>,
    expectation: &PersistExpectation,
    stage: &str,
) {
    for &(wv, expected_block) in &expectation.brick_checks {
        let cc = ChunkCoord::from_world_voxel(wv[0], wv[1], wv[2]);
        let lp = LocalPos::from_world_voxel(wv[0], wv[1], wv[2]);
        let chunk = streamer
            .chunk(cc)
            .unwrap_or_else(|| panic!("[{stage}] 目标方块区块 {cc:?} 未加载"));
        assert_eq!(
            chunk.get(lp.index()).block,
            expected_block,
            "[{stage}] 方块 {wv:?} 持久化恢复不匹配"
        );
    }

    for &(wv, expected_nat) in &expectation.sculpt_voxel_samples {
        let cc = ChunkCoord::from_world_voxel(wv[0], wv[1], wv[2]);
        let lp = LocalPos::from_world_voxel(wv[0], wv[1], wv[2]);
        let chunk = streamer
            .chunk(cc)
            .unwrap_or_else(|| panic!("[{stage}] 目标雕刻区块 {cc:?} 未加载"));
        assert_eq!(
            chunk.get(lp.index()).natural,
            expected_nat,
            "[{stage}] 雕刻体素 {wv:?} 持久化恢复不匹配"
        );
    }

    for (&cc, &expected_dims) in &expectation.expected_non_empty_meshes {
        let actual = meshes
            .get(&cc)
            .copied()
            .unwrap_or_else(|| panic!("[{stage}] 目标块 {cc:?} 未产出非空 SurfaceGeometry"));
        assert!(
            actual.0 > 0 && actual.1 > 0,
            "[{stage}] 目标块 {cc:?} 几何为空"
        );
        assert_eq!(
            actual, expected_dims,
            "[{stage}] 目标块 {cc:?} 几何顶点数/索引数不一致"
        );
        assert!(
            streamer.collider().contains(cc),
            "[{stage}] 目标块 {cc:?} 碰撞体缺失"
        );
    }

    let collider = streamer.collider();
    for &(origin, dir, expected_voxel) in &expectation.brick_ray_checks {
        let hit = collider
            .raycast(origin, dir, 24.0)
            .unwrap_or_else(|| panic!("[{stage}] 硬砖块射线 {origin:?} 未命中"));
        assert!(hit.is_block, "[{stage}] 砖块碰撞必须识别为硬方块");
        assert_eq!(
            hit.hit_voxel, expected_voxel,
            "[{stage}] 硬砖块射线命中体素不一致"
        );
    }

    let (sc_origin, sc_dir, sc_point) = expectation.sculpt_ray_check;
    let sc_hit = collider
        .raycast(sc_origin, sc_dir, 24.0)
        .unwrap_or_else(|| panic!("[{stage}] 雕刻坑射线未命中"));
    assert!(!sc_hit.is_block, "[{stage}] 雕刻坑底必须为自然曲面");
    let diff = Vec3::from_array(sc_hit.point_m).distance(Vec3::from_array(sc_point));
    assert!(
        diff < 1e-3,
        "[{stage}] 雕刻坑碰撞命中点偏差过大: expected={sc_point:?}, actual={:?}",
        sc_hit.point_m
    );
}

#[cfg(test)]
mod tests {
    use crate::mesh_pack::CHUNK_SIZE_METERS;

    use super::*;

    #[test]
    fn temp_world_dir_auto_cleans_on_drop() {
        let path = {
            let guard = TempWorldDir::prepare().expect("应能创建唯一临时目录");
            assert!(guard.path().exists());
            guard.path().to_path_buf()
        };
        assert!(!path.exists(), "临时目录必须在 Drop 后自动清理");
    }

    #[test]
    fn distant_saved_pose_computes_local_anchor_and_roundtrips_meta() {
        let dir = TempWorldDir::prepare().expect("temp dir");
        let base_reg = ContentRegistry::builtin_core();
        let custom_meta = {
            let (storage, initial_meta, _) =
                create_world_storage(dir.path(), TerrainConfig::default().seed, base_reg)
                    .expect("create");
            let updated = WorldMeta {
                format_version: 1,
                seed: 0xDEAD_BEEF_CAFE_0001,
                player_pos: [2408.5, 42.25, -1812.75],
                player_yaw_pitch: [1.12, -0.34],
                walk_mode: true,
                ..initial_meta
            };
            storage.save_meta(updated.clone()).expect("save meta");
            storage.flush_and_shutdown().expect("shutdown");
            updated
        };

        let (reopened, restored, _) = open_world_storage(dir.path(), base_reg).expect("reopen");
        assert_eq!(restored, custom_meta);
        let cam = CameraState::from_pose(
            true,
            restored.player_pos,
            restored.player_yaw_pitch[0],
            restored.player_yaw_pitch[1],
        );
        assert_ne!(cam.anchor, ChunkCoord::default());
        let local = cam.local_from_world(restored.player_pos);
        assert!(local.abs().max_element() < CHUNK_SIZE_METERS + 1e-4);
        reopened.flush_and_shutdown().expect("shutdown");
    }

    #[test]
    fn reordered_and_extended_blocks_preserve_saved_world_ids_without_corruption() {
        let pack_dir = TempWorldDir::prepare().expect("pack temp dir");
        let world_dir = TempWorldDir::prepare().expect("world temp dir");

        let pack_toml = include_str!("../../../packs/core/pack.toml");
        let mats_toml = include_str!("../../../packs/core/materials.toml");
        fs::write(pack_dir.path().join("pack.toml"), pack_toml).unwrap();
        fs::write(pack_dir.path().join("materials.toml"), mats_toml).unwrap();

        let (brick_vox, wood_vox) = {
            let reg_v1 = ContentRegistry::load_from_dir(pack_dir.path()).expect("load v1");
            let (storage, meta, bound_v1) =
                create_world_storage(world_dir.path(), TerrainConfig::default().seed, &reg_v1)
                    .expect("create v1 world");
            let brick_id = bound_v1.block_id_by_name("core:brick").unwrap();
            let wood_id = bound_v1.block_id_by_name("core:wood").unwrap();
            assert_eq!(brick_id, BlockId(5));
            assert_eq!(wood_id, BlockId(7));

            let generator = TerrainGenerator::from_registry(
                TerrainConfig {
                    seed: meta.seed,
                    ..TerrainConfig::default()
                },
                &bound_v1,
            )
            .unwrap();
            let mut streamer = WorldStreamer::with_storage(
                generator,
                StreamerConfig {
                    max_lod: 0,
                    ..StreamerConfig::default()
                },
                Arc::clone(&storage),
            );
            streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
            let mut ev = Vec::new();
            streamer.wait_until_idle(&mut ev);

            let hit = streamer
                .collider()
                .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
                .expect("初始地表命中");
            let brick_vox = hit.place_voxel;
            let wood_vox = [brick_vox[0] + 1, brick_vox[1], brick_vox[2]];
            assert_eq!(streamer.edit_block(brick_vox, brick_id).modified_voxels, 1);
            assert_eq!(streamer.edit_block(wood_vox, wood_id).modified_voxels, 1);
            streamer.shutdown_storage().expect("flush v1");
            (brick_vox, wood_vox)
        };

        // 倒置 materials.toml 中硬方块声明顺序，并追加 core:copper。
        let reordered_materials_toml = r#"
[[materials]]
id = "core:grass"
display_name = "Grass"
forms = ["natural"]
hardness = 0.6
base_color = [0.23, 0.40, 0.13]
roughness = 0.86
uv_scale = 0.5

[[materials]]
id = "core:soil"
display_name = "Soil"
forms = ["natural"]
hardness = 0.8
base_color = [0.24, 0.16, 0.10]
roughness = 0.94
uv_scale = 0.5

[[materials]]
id = "core:rock"
display_name = "Rock"
forms = ["natural", "block"]
hardness = 2.5
base_color = [0.29, 0.30, 0.32]
roughness = 0.78
uv_scale = 0.5

[[materials]]
id = "core:sand"
display_name = "Sand"
forms = ["natural"]
hardness = 0.5
base_color = [0.68, 0.60, 0.42]
roughness = 0.90
uv_scale = 0.5

[[materials]]
id = "core:wood"
display_name = "Wood"
forms = ["block"]
hardness = 1.5
base_color = [0.44, 0.26, 0.12]
roughness = 0.74
uv_scale = 1.0

[[materials]]
id = "core:stone"
display_name = "Stone"
forms = ["block"]
hardness = 3.0
base_color = [0.40, 0.43, 0.47]
roughness = 0.78
uv_scale = 1.0

[[materials]]
id = "core:brick"
display_name = "Brick"
forms = ["block"]
hardness = 2.0
base_color = [0.47, 0.15, 0.08]
roughness = 0.84
uv_scale = 1.0

[[materials]]
id = "core:copper"
display_name = "Copper"
forms = ["block"]
hardness = 2.5
base_color = [0.76, 0.42, 0.22]
roughness = 0.45
uv_scale = 1.0
"#;
        fs::write(
            pack_dir.path().join("materials.toml"),
            reordered_materials_toml,
        )
        .unwrap();

        let reg_v2 = ContentRegistry::load_from_dir(pack_dir.path()).expect("load v2");
        assert_eq!(reg_v2.block_id_by_name("core:rock"), Some(BlockId(1)));
        assert_eq!(reg_v2.block_id_by_name("core:wood"), Some(BlockId(2)));
        assert_eq!(reg_v2.block_id_by_name("core:brick"), Some(BlockId(4)));
        assert_eq!(reg_v2.block_id_by_name("core:copper"), Some(BlockId(5)));

        let base_blocks = ContentRegistry::builtin_core().placeable_blocks().len();
        let copper_id = BlockId((base_blocks + 1) as u16);
        let (storage2, meta2, bound_v2) =
            open_world_storage(world_dir.path(), &reg_v2).expect("reopen v2 world");
        // 绑定世界调色板后：1..=base_blocks 保持原槽位，新增 copper 占空闲槽位 base_blocks + 1。
        assert_eq!(bound_v2.block_id_by_name("core:rock"), Some(BlockId(3)));
        assert_eq!(bound_v2.block_id_by_name("core:brick"), Some(BlockId(5)));
        assert_eq!(bound_v2.block_id_by_name("core:stone"), Some(BlockId(6)));
        assert_eq!(bound_v2.block_id_by_name("core:wood"), Some(BlockId(7)));
        assert_eq!(bound_v2.block_id_by_name("core:copper"), Some(copper_id));
        assert_eq!(bound_v2.block(BlockId(3)).unwrap().id, "core:rock");
        assert_eq!(bound_v2.block(BlockId(5)).unwrap().id, "core:brick");
        assert_eq!(bound_v2.block(BlockId(7)).unwrap().id, "core:wood");
        assert_eq!(bound_v2.block(copper_id).unwrap().id, "core:copper");

        let gen2 = TerrainGenerator::from_registry(
            TerrainConfig {
                seed: meta2.seed,
                ..TerrainConfig::default()
            },
            &bound_v2,
        )
        .unwrap();
        let mut streamer2 = WorldStreamer::with_storage(
            gen2,
            StreamerConfig {
                max_lod: 0,
                ..StreamerConfig::default()
            },
            storage2,
        );
        streamer2.update_focus(ChunkCoord::new(0, 0, 0), 1);
        let mut ev2 = Vec::new();
        streamer2.wait_until_idle(&mut ev2);

        let b_cc = ChunkCoord::from_world_voxel(brick_vox[0], brick_vox[1], brick_vox[2]);
        let b_lp = LocalPos::from_world_voxel(brick_vox[0], brick_vox[1], brick_vox[2]);
        let w_cc = ChunkCoord::from_world_voxel(wood_vox[0], wood_vox[1], wood_vox[2]);
        let w_lp = LocalPos::from_world_voxel(wood_vox[0], wood_vox[1], wood_vox[2]);
        let loaded_brick_id = streamer2.chunk(b_cc).unwrap().get(b_lp.index()).block;
        let loaded_wood_id = streamer2.chunk(w_cc).unwrap().get(w_lp.index()).block;
        assert_eq!(loaded_brick_id, BlockId(5));
        assert_eq!(loaded_wood_id, BlockId(7));
        assert_eq!(bound_v2.block(loaded_brick_id).unwrap().id, "core:brick");
        assert_eq!(bound_v2.block(loaded_wood_id).unwrap().id, "core:wood");

        // 再建新增的 copper 并校验重启后依旧精确恢复。
        let copper_vox = [brick_vox[0], brick_vox[1] + 1, brick_vox[2]];
        let copper_out = streamer2.edit_block(copper_vox, copper_id);
        assert_eq!(copper_out.modified_voxels, 1);
        assert!(copper_out.updated_meshes.iter().any(|(_, g)| {
            g.vertices
                .iter()
                .any(|v| mesher::decode_block_material(v.materials[0]) == Some(copper_id))
        }));
        streamer2.shutdown_storage().expect("flush v2");

        let (storage3, meta3, bound_v3) =
            open_world_storage(world_dir.path(), &reg_v2).expect("reopen v3");
        assert_eq!(meta3.block_palette.len(), base_blocks + 1);
        assert_eq!(meta3.block_palette[2], (3, "core:rock".to_owned()));
        assert_eq!(meta3.block_palette[4], (5, "core:brick".to_owned()));
        assert_eq!(meta3.block_palette[6], (7, "core:wood".to_owned()));
        assert_eq!(
            meta3.block_palette.last(),
            Some(&(copper_id.0, "core:copper".to_owned()))
        );
        let c_cc = ChunkCoord::from_world_voxel(copper_vox[0], copper_vox[1], copper_vox[2]);
        let c_lp = LocalPos::from_world_voxel(copper_vox[0], copper_vox[1], copper_vox[2]);
        let reloaded_copper = storage3.load_chunk(c_cc).unwrap().unwrap();
        assert_eq!(reloaded_copper.get(c_lp.index()).block, copper_id);
        assert_eq!(bound_v3.block(copper_id).unwrap().id, "core:copper");
        storage3.flush_and_shutdown().unwrap();
    }

    #[test]
    fn save_active_world_preserves_streamer_on_write_failure_and_recovers_on_retry() {
        use world::{PlayMode, load_player_profile};

        let world_dir = TempWorldDir::prepare().expect("temp world dir");
        let base_reg = ContentRegistry::builtin_core();
        let brick = base_reg.block_id_by_name("core:brick").unwrap();
        let (storage, meta, bound) =
            create_world_storage(world_dir.path(), TerrainConfig::default().seed, base_reg)
                .expect("create");
        let generator = TerrainGenerator::from_registry(
            TerrainConfig {
                seed: meta.seed,
                ..TerrainConfig::default()
            },
            &bound,
        )
        .unwrap();
        let mut streamer = WorldStreamer::with_storage(
            generator,
            StreamerConfig {
                max_lod: 0,
                ..StreamerConfig::default()
            },
            storage,
        );
        streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        let edited_vox = [2, 20, 2];
        assert_eq!(streamer.edit_block(edited_vox, brick).modified_voxels, 1);

        let mut cam_state = CameraState::new(true);
        cam_state.yaw = 0.91;
        cam_state.pitch = -0.22;
        let cam_tf = Transform::from_xyz(12.5, 22.0, -4.5);
        let player = PlayerState {
            mode: MoveMode::Walk,
            ..default()
        };
        let mut profile = PlayerProfile {
            play_mode: PlayMode::Creative,
            ..PlayerProfile::default()
        };
        assert_eq!(profile.inventory.add_item("core:brick", 3, &bound), 0);

        // Inject a real write failure on `world.meta.tmp`.
        let barrier = world_dir.path().join("world.meta.tmp");
        fs::create_dir_all(&barrier).expect("create barrier dir");

        let err = save_active_world(
            &streamer,
            &cam_state,
            &player,
            Some(&cam_tf),
            Some(&profile),
        )
        .expect_err("write barrier must cause save_active_world to fail");
        assert!(
            err.contains("world.meta"),
            "unexpected error message: {err}"
        );

        // Streamer remains alive and still holds the in-memory edit.
        let cc = ChunkCoord::from_world_voxel(edited_vox[0], edited_vox[1], edited_vox[2]);
        let lp = LocalPos::from_world_voxel(edited_vox[0], edited_vox[1], edited_vox[2]);
        assert_eq!(streamer.chunk(cc).unwrap().get(lp.index()).block, brick);

        // Remove barrier and retry save.
        fs::remove_dir(&barrier).expect("remove barrier dir");
        save_active_world(
            &streamer,
            &cam_state,
            &player,
            Some(&cam_tf),
            Some(&profile),
        )
        .expect("retry save_active_world must succeed");
        streamer.shutdown().expect("shutdown streamer");

        // Reopen storage and verify chunks, world.meta, and player.toml persisted losslessly.
        let (reopened, saved_meta, _) =
            open_world_storage(world_dir.path(), base_reg).expect("reopen");
        assert_eq!(saved_meta.player_pos, [12.5, 22.0, -4.5]);
        assert_eq!(saved_meta.player_yaw_pitch, [0.91, -0.22]);
        assert!(saved_meta.walk_mode);
        let loaded_chunk = reopened.load_chunk(cc).unwrap().unwrap();
        assert_eq!(loaded_chunk.get(lp.index()).block, brick);
        reopened.flush_and_shutdown().expect("shutdown reopened");

        let saved_profile = load_player_profile(world_dir.path(), base_reg).expect("load profile");
        assert_eq!(saved_profile.play_mode, PlayMode::Creative);
        assert_eq!(saved_profile.inventory.instances().len(), 1);
        assert_eq!(saved_profile.inventory.instances()[0].count, 3);
    }

    #[test]
    fn save_and_shutdown_streamer_still_saves_profile_when_world_meta_fails() {
        use world::{PlayMode, load_player_profile};

        let world_dir = TempWorldDir::prepare().expect("temp world dir");
        let base_reg = ContentRegistry::builtin_core();
        let (storage, meta, bound) =
            create_world_storage(world_dir.path(), TerrainConfig::default().seed, base_reg)
                .expect("create");
        let generator = TerrainGenerator::from_registry(
            TerrainConfig {
                seed: meta.seed,
                ..TerrainConfig::default()
            },
            &bound,
        )
        .unwrap();
        let streamer = WorldStreamer::with_storage(
            generator,
            StreamerConfig {
                max_lod: 0,
                ..StreamerConfig::default()
            },
            storage,
        );

        let barrier = world_dir.path().join("world.meta.tmp");
        fs::create_dir_all(&barrier).expect("create world.meta.tmp barrier");

        let mut profile = PlayerProfile {
            play_mode: PlayMode::Creative,
            ..PlayerProfile::default()
        };
        assert_eq!(profile.inventory.add_item("core:brick", 2, &bound), 0);

        let err = save_and_shutdown_streamer(
            streamer,
            &CameraState::new(true),
            &PlayerState::default(),
            None,
            Some(&profile),
        )
        .expect_err("world.meta barrier must report error");
        assert!(err.contains("world.meta"));

        let saved_profile = load_player_profile(world_dir.path(), base_reg).expect("load profile");
        assert_eq!(saved_profile.play_mode, PlayMode::Creative);
        assert_eq!(saved_profile.inventory.instances().len(), 1);
        assert_eq!(saved_profile.inventory.instances()[0].count, 2);
    }

    #[test]
    fn open_world_storage_rejects_corrupted_redb_legacy_log_and_missing_redb_without_truncating() {
        let base_reg = ContentRegistry::builtin_core();

        // 1. 损坏的 world.redb 必须报错且原文件字节保持不变。
        let corrupt_dir = TempWorldDir::prepare().expect("temp corrupt dir");
        {
            let (storage, _, _) =
                create_world_storage(corrupt_dir.path(), TerrainConfig::default().seed, base_reg)
                    .expect("create");
            storage.flush_and_shutdown().expect("shutdown");
        }
        let redb_path = corrupt_dir.path().join("world.redb");
        let mut bytes = fs::read(&redb_path).unwrap();
        bytes[0] ^= 0xFF;
        bytes[16] ^= 0xFF;
        fs::write(&redb_path, &bytes).unwrap();
        assert!(open_world_storage(corrupt_dir.path(), base_reg).is_err());
        assert_eq!(fs::read(&redb_path).unwrap(), bytes);

        // 2. 旧版 chunks.log 目录必须拒绝打开，且绝不生成 world.redb 或破坏 chunks.log。
        let legacy_dir = TempWorldDir::prepare().expect("temp legacy dir");
        world::create_world_dir(legacy_dir.path(), "legacy-save", 77, base_reg).unwrap();
        let world_sub = legacy_dir.path().join("legacy-save");
        fs::remove_file(world_sub.join("world.redb")).unwrap();
        let legacy_bytes = b"VDRC_OLD_FORMAT".to_vec();
        fs::write(world_sub.join("chunks.log"), &legacy_bytes).unwrap();
        assert!(open_world_storage(&world_sub, base_reg).is_err());
        assert!(!world_sub.join("world.redb").exists());
        assert_eq!(
            fs::read(world_sub.join("chunks.log")).unwrap(),
            legacy_bytes
        );

        // 3. 完整 world.meta + player.toml 但缺失 world.redb：必须判为 Faulted、拒开报错、且绝不新建空 world.redb。
        let missing_dir = TempWorldDir::prepare().expect("temp missing redb dir");
        let missing_world =
            world::create_world_dir(missing_dir.path(), "missing-redb", 88, base_reg).unwrap();
        save_player_profile(&missing_world, &PlayerProfile::default()).unwrap();
        let meta_before = fs::read(missing_world.join("world.meta")).unwrap();
        let player_before = fs::read(missing_world.join("player.toml")).unwrap();
        fs::remove_file(missing_world.join("world.redb")).unwrap();

        let listed = world::list_worlds(missing_dir.path());
        assert_eq!(listed.len(), 1);
        assert!(!listed[0].is_healthy());
        assert_eq!(listed[0].fault_reason(), Some("Missing world.redb"));

        let err = open_world_storage(&missing_world, base_reg)
            .err()
            .expect("open_world_storage must reject missing world.redb");
        assert!(
            err.contains("world.redb"),
            "error must clearly mention missing world.redb: {err}"
        );
        assert!(
            !missing_world.join("world.redb").exists(),
            "open_world_storage 拒开后绝不可在磁盘创建新的 world.redb"
        );
        assert_eq!(
            fs::read(missing_world.join("world.meta")).unwrap(),
            meta_before
        );
        assert_eq!(
            fs::read(missing_world.join("player.toml")).unwrap(),
            player_before
        );
    }
}
