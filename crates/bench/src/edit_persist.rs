use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use bevy::prelude::*;
use voxel::{BlockId, ChunkCoord, LocalPos, NaturalId, NaturalSample};
use world::{
    BLOCK_AIR, CHARACTER_EYE_HEIGHT, ContentRegistry, LodCoord, MAX_LOD_LEVEL, StreamerConfig,
    TerrainConfig, TerrainGenerator, TerrainPalette, VOXEL_SIZE_METERS, WorldEvent, WorldMeta,
    WorldStorage, WorldStreamer,
};

use renderer::camera::{CameraState, FlyCamera};
use renderer::light_volume::LightVolumeState;
use renderer::material::SharedTerrainMaterial;
use renderer::world_sync::{SharedRenderTelemetry, StreamerHost, WorldSyncState};

use super::config::{
    ACK_ENDPOINT_DESCRIPTION, EDIT_BENCH_SCULPT_RADIUS_M, EDIT_BENCH_SETTLE_FRAMES,
    IN_PROCESS_PERSIST_REOPEN_NOTE, IN_PROCESS_PERSIST_REOPEN_SCOPE, PERSIST_EDIT_INTERVAL_FRAMES,
    PERSIST_SCULPT_RADIUS_M, PERSIST_SETTLE_FRAMES,
};
use super::report_model::{BenchPhase, EditBenchSample, EditGroupMetrics, PersistStageReport};
use super::runner::BenchRunner;
use super::{BenchAuditEnv, BenchWorldEnv};

pub(super) struct PendingEditAck {
    pub(super) seq: u64,
    pub(super) frame_begin_ns: u64,
    pub(super) submitted_ns: u64,
    pub(super) cpu_edit_ms: f64,
    pub(super) gpu_pack_swap_cpu_ms: f64,
    pub(super) is_block: bool,
}

#[derive(Default)]
pub(super) struct EditExecState {
    pub(super) stage_start_ns: u64,
    settle_left: usize,
    pub(super) cooldown_left: usize,
    pub(super) block_ops: Vec<([i64; 3], BlockId)>,
    block_idx: usize,
    sculpt_ops: Vec<([f32; 3], i16, NaturalId)>,
    sculpt_idx: usize,
    pub(super) pending: Option<PendingEditAck>,
    pub(super) block_samples: Vec<EditBenchSample>,
    pub(super) sculpt_samples: Vec<EditBenchSample>,
    pub(super) block_main_batches: usize,
    pub(super) block_shadow_batches: usize,
    pub(super) main_batches_max: usize,
    pub(super) shadow_batches_max: usize,
    pub(super) error: Option<String>,
}

pub(super) struct BenchPersistDir {
    path: PathBuf,
    cleaned: bool,
}

impl BenchPersistDir {
    pub(super) fn prepare() -> Result<Self, String> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "verdantor_bench_persist_{}_{}_{nanos}",
            std::process::id(),
            id
        ));
        if dir.exists() {
            fs::remove_dir_all(&dir).map_err(|e| {
                format!(
                    "Failed to remove stale bench persist directory '{}': {e}",
                    dir.display()
                )
            })?;
        }
        fs::create_dir_all(&dir).map_err(|e| {
            format!(
                "Failed to create isolated bench persist directory '{}': {e}",
                dir.display()
            )
        })?;
        Ok(Self {
            path: dir,
            cleaned: false,
        })
    }

    pub(super) fn path(&self) -> &Path {
        &self.path
    }

    pub(super) fn cleanup(mut self) -> Result<(), String> {
        self.cleaned = true;
        match fs::remove_dir_all(&self.path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(format!(
                "Failed to clean up isolated bench persist directory '{}': {e}",
                self.path.display()
            )),
        }
    }
}

impl Drop for BenchPersistDir {
    fn drop(&mut self) {
        if !self.cleaned {
            match fs::remove_dir_all(&self.path) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    eprintln!(
                        "[Verdantor] Warning: failed to remove isolated bench persist directory '{}': {e}",
                        self.path.display()
                    );
                }
            }
        }
    }
}

#[derive(Clone)]
struct PersistExpectation {
    meta: WorldMeta,
    focus_chunk: ChunkCoord,
    brick_checks: Vec<([i64; 3], BlockId)>,
    brick_ray_checks: Vec<([f32; 3], [f32; 3], [i64; 3])>,
    sculpt_voxel_samples: Vec<([i64; 3], NaturalSample)>,
    sculpt_ray_check: ([f32; 3], [f32; 3], [f32; 3]),
    expected_non_empty_meshes: HashMap<ChunkCoord, (usize, usize)>,
    target_chunks: Vec<ChunkCoord>,
}

pub(super) fn create_bench_world_storage(
    dir: &Path,
    seed: u64,
    base_registry: &ContentRegistry,
) -> Result<(Arc<WorldStorage>, WorldMeta, ContentRegistry), String> {
    let mut meta = WorldMeta::with_seed(seed);
    meta.natural_palette = base_registry.natural_palette().to_vec();
    meta.block_palette = base_registry.block_palette().to_vec();
    let storage = WorldStorage::create_new(dir, meta)
        .map_err(|e| format!("Failed to create world directory '{}': {e}", dir.display()))?;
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

fn format_io_save_error(context: &str, err: &std::io::Error) -> String {
    let msg = err.to_string();
    if msg.is_ascii() && !msg.chars().any(|c| c.is_ascii_control()) {
        format!("{context}: {msg}")
    } else {
        format!("{context}: {:?}", err.kind())
    }
}

fn save_and_shutdown_bench_streamer(
    mut streamer: WorldStreamer,
    cam_state: &CameraState,
    walk_mode: bool,
    camera_tf: &Transform,
) -> Result<(), String> {
    let commit_res = if let Some(storage) = streamer.storage() {
        let prev_meta = storage.meta();
        let updated_meta = WorldMeta {
            player_pos: cam_state.world_meters_f32(camera_tf.translation),
            player_yaw_pitch: [cam_state.yaw, cam_state.pitch],
            walk_mode,
            ..prev_meta
        };
        streamer
            .save_snapshot(updated_meta, None)
            .map_err(|err| format_io_save_error("Failed to save world state", &err))
    } else {
        Ok(())
    };
    let shutdown_res = match &commit_res {
        Ok(()) => streamer
            .shutdown()
            .map_err(|err| format_io_save_error("Failed to flush and close world storage", &err)),
        Err(_) => {
            streamer.shutdown_discard();
            Ok(())
        }
    };
    match (commit_res, shutdown_res) {
        (Err(e), _) | (Ok(()), Err(e)) => Err(e),
        (Ok(()), Ok(())) => Ok(()),
    }
}

#[derive(Default)]
pub(super) struct PersistExecState {
    pub(super) temp_dir: Option<BenchPersistDir>,
    stage_start_ns: u64,
    settle_left: usize,
    pub(super) cooldown_left: usize,
    block_ops: Vec<([i64; 3], BlockId)>,
    block_idx: usize,
    brick_ray_probes: Vec<([f32; 3], [f32; 3], [i64; 3])>,
    sculpt_center: [f32; 3],
    sculpt_ray_origin: [f32; 3],
    sculpt_before_dist: f32,
    walk_mode: bool,
    final_blocks: HashMap<[i64; 3], BlockId>,
    target_chunks: HashSet<ChunkCoord>,
    mesh_dims: HashMap<ChunkCoord, (usize, usize)>,
    pub(super) pending: Option<PendingEditAck>,
    pub(super) block_samples: Vec<EditBenchSample>,
    pub(super) sculpt_samples: Vec<EditBenchSample>,
    pub(super) main_batches_max: usize,
    pub(super) shadow_batches_max: usize,
    pub(super) error: Option<String>,
}

/// 在 `ClientStep::Edit`（流式更新之后）推进 `edit` 与 `persist` 阶段的实时体素编辑、同步打包与渲染回签提交。
#[expect(
    clippy::too_many_arguments,
    reason = "编辑与持久化基准步进系统需在同一帧协调流式器、体素编辑、光照同步与 GPU 替换"
)]
pub(super) fn step_benchmark_edit(
    mut commands: Commands,
    mut runner: ResMut<BenchRunner>,
    mut cam_state: ResMut<CameraState>,
    shared_mat: Option<Res<SharedTerrainMaterial>>,
    telemetry: Res<SharedRenderTelemetry>,
    arena: Res<renderer::arena::SharedTerrainArena>,
    mut streamer_host: Option<NonSendMut<StreamerHost>>,
    mut sync: ResMut<WorldSyncState>,
    mut light_volume: Option<ResMut<LightVolumeState>>,
    mut camera: Single<&mut Transform, With<FlyCamera>>,
) {
    if runner.phase == BenchPhase::Done || runner.finalized {
        return;
    }

    let now_ns = runner.current_monotonic_ns(&telemetry);
    let render = telemetry.0.snapshot();
    let default_mat = SharedTerrainMaterial(Handle::default());
    let mat_ref = shared_mat.as_deref().unwrap_or(&default_mat);

    match runner.phase {
        BenchPhase::EditSetup => {
            runner.edit_exec.stage_start_ns = now_ns;
            let setup_res = prepare_edit_stage_ops(
                &runner.content,
                streamer_host.as_deref().and_then(|h| h.streamer.as_ref()),
                &cam_state,
                &mut camera,
            );
            match setup_res {
                Ok((block_ops, sculpt_ops)) => {
                    runner.edit_exec.block_ops = block_ops;
                    runner.edit_exec.sculpt_ops = sculpt_ops;
                    runner.edit_exec.settle_left =
                        EDIT_BENCH_SETTLE_FRAMES.min(runner.config.edit_interval_frames.max(1));
                    runner.phase = BenchPhase::EditSettle;
                }
                Err(err) => {
                    runner.edit_exec.error = Some(err);
                    runner.stage_failed_this_frame = true;
                    runner.phase = BenchPhase::Done;
                }
            }
        }
        BenchPhase::EditSettle => {
            if runner.edit_exec.settle_left > 0 {
                runner.edit_exec.settle_left -= 1;
            } else if runner.is_world_settled(&sync) {
                runner.edit_exec.cooldown_left = 0;
                runner.phase = BenchPhase::EditBlockOps;
            }
        }
        BenchPhase::EditBlockOps => {
            if runner.edit_exec.pending.is_some() {
                return;
            }
            if runner.edit_exec.cooldown_left > 0 {
                runner.edit_exec.cooldown_left -= 1;
                return;
            }
            if runner.edit_exec.block_idx < runner.edit_exec.block_ops.len() {
                let (voxel, block) = runner.edit_exec.block_ops[runner.edit_exec.block_idx];
                runner.edit_exec.block_idx += 1;
                let frame_begin_ns = runner.frame_begin_ns;
                let cooldown = runner.config.edit_interval_frames;
                match execute_live_edit(
                    &mut commands,
                    &cam_state,
                    mat_ref,
                    &telemetry,
                    &arena,
                    streamer_host.as_deref_mut(),
                    &mut sync,
                    light_volume.as_deref_mut(),
                    |s| s.edit_block(voxel, block),
                ) {
                    Ok((seq, cpu_edit_ms, gpu_pack_swap_cpu_ms, _outcome, _mesh_dims)) => {
                        runner.world_dirty = true;
                        runner.edit_exec.pending = Some(PendingEditAck {
                            seq,
                            frame_begin_ns,
                            submitted_ns: now_ns,
                            cpu_edit_ms,
                            gpu_pack_swap_cpu_ms,
                            is_block: true,
                        });
                        runner.edit_exec.cooldown_left = cooldown;
                    }
                    Err(err) => {
                        runner.edit_exec.error = Some(err);
                        runner.stage_failed_this_frame = true;
                        runner.phase = BenchPhase::Done;
                    }
                }
            } else {
                runner.edit_exec.cooldown_left = 4.min(runner.config.edit_interval_frames.max(1));
                runner.phase = BenchPhase::EditWaitBlockBatches;
            }
        }
        BenchPhase::EditWaitBlockBatches => {
            if runner.edit_exec.pending.is_some() {
                return;
            }
            if runner.edit_exec.cooldown_left > 0 {
                runner.edit_exec.cooldown_left -= 1;
            } else {
                runner.edit_exec.block_main_batches = render.main_opaque_batches;
                runner.edit_exec.block_shadow_batches = render.shadow_batches;
                runner.edit_exec.cooldown_left = 0;
                runner.phase = BenchPhase::EditSculptOps;
            }
        }
        BenchPhase::EditSculptOps => {
            if runner.edit_exec.pending.is_some() {
                return;
            }
            if runner.edit_exec.cooldown_left > 0 {
                runner.edit_exec.cooldown_left -= 1;
                return;
            }
            if runner.edit_exec.sculpt_idx < runner.edit_exec.sculpt_ops.len() {
                let (center, delta, mat) = runner.edit_exec.sculpt_ops[runner.edit_exec.sculpt_idx];
                runner.edit_exec.sculpt_idx += 1;
                let frame_begin_ns = runner.frame_begin_ns;
                let cooldown = runner.config.edit_interval_frames;
                match execute_live_edit(
                    &mut commands,
                    &cam_state,
                    mat_ref,
                    &telemetry,
                    &arena,
                    streamer_host.as_deref_mut(),
                    &mut sync,
                    light_volume.as_deref_mut(),
                    |s| s.edit_natural_sphere(center, EDIT_BENCH_SCULPT_RADIUS_M, delta, mat),
                ) {
                    Ok((seq, cpu_edit_ms, gpu_pack_swap_cpu_ms, _outcome, _mesh_dims)) => {
                        runner.world_dirty = true;
                        runner.edit_exec.pending = Some(PendingEditAck {
                            seq,
                            frame_begin_ns,
                            submitted_ns: now_ns,
                            cpu_edit_ms,
                            gpu_pack_swap_cpu_ms,
                            is_block: false,
                        });
                        runner.edit_exec.cooldown_left = cooldown;
                    }
                    Err(err) => {
                        runner.edit_exec.error = Some(err);
                        runner.stage_failed_this_frame = true;
                        runner.phase = BenchPhase::Done;
                    }
                }
            } else {
                runner.edit_exec.cooldown_left = 6.min(runner.config.edit_interval_frames.max(1));
                runner.phase = BenchPhase::EditWaitFinish;
            }
        }
        BenchPhase::EditWaitFinish => {
            if runner.edit_exec.cooldown_left > 0 {
                runner.edit_exec.cooldown_left -= 1;
            }
        }
        BenchPhase::PersistSetup => {
            runner.persist_exec.stage_start_ns = now_ns;
            let setup_res = prepare_persist_stage_ops(
                &runner.content,
                streamer_host.as_deref().and_then(|h| h.streamer.as_ref()),
                &mut cam_state,
                &mut camera,
            );
            match setup_res {
                Ok(plan) => {
                    runner.persist_exec.block_ops = plan.block_ops;
                    runner.persist_exec.brick_ray_probes = plan.brick_ray_probes;
                    runner.persist_exec.sculpt_center = plan.sculpt_center;
                    runner.persist_exec.sculpt_ray_origin = plan.sculpt_ray_origin;
                    runner.persist_exec.sculpt_before_dist = plan.sculpt_before_dist;
                    runner.persist_exec.walk_mode = true;
                    runner.persist_exec.settle_left =
                        PERSIST_SETTLE_FRAMES.min(runner.config.edit_interval_frames.max(1));
                    runner.phase = BenchPhase::PersistSettle;
                }
                Err(err) => {
                    runner.persist_exec.error = Some(err);
                    runner.stage_failed_this_frame = true;
                    runner.phase = BenchPhase::Done;
                }
            }
        }
        BenchPhase::PersistSettle => {
            if runner.persist_exec.settle_left > 0 {
                runner.persist_exec.settle_left -= 1;
            } else if runner.is_world_settled(&sync) {
                runner.persist_exec.cooldown_left = 0;
                runner.phase = BenchPhase::PersistBlockOps;
            }
        }
        BenchPhase::PersistBlockOps => {
            if runner.persist_exec.pending.is_some() {
                return;
            }
            if runner.persist_exec.cooldown_left > 0 {
                runner.persist_exec.cooldown_left -= 1;
                return;
            }
            if runner.persist_exec.block_idx < runner.persist_exec.block_ops.len() {
                let (voxel, block) = runner.persist_exec.block_ops[runner.persist_exec.block_idx];
                runner.persist_exec.block_idx += 1;
                runner.persist_exec.final_blocks.insert(voxel, block);
                let frame_begin_ns = runner.frame_begin_ns;
                let cooldown = PERSIST_EDIT_INTERVAL_FRAMES.min(runner.config.edit_interval_frames);
                match execute_live_edit(
                    &mut commands,
                    &cam_state,
                    mat_ref,
                    &telemetry,
                    &arena,
                    streamer_host.as_deref_mut(),
                    &mut sync,
                    light_volume.as_deref_mut(),
                    |s| s.edit_block(voxel, block),
                ) {
                    Ok((seq, cpu_edit_ms, gpu_pack_swap_cpu_ms, outcome, mesh_dims)) => {
                        runner.world_dirty = true;
                        for &c in &outcome.dirty_chunks {
                            runner.persist_exec.target_chunks.insert(c);
                        }
                        for (coord, dims) in mesh_dims {
                            runner.persist_exec.mesh_dims.insert(coord, dims);
                        }
                        runner.persist_exec.pending = Some(PendingEditAck {
                            seq,
                            frame_begin_ns,
                            submitted_ns: now_ns,
                            cpu_edit_ms,
                            gpu_pack_swap_cpu_ms,
                            is_block: true,
                        });
                        runner.persist_exec.cooldown_left = cooldown;
                    }
                    Err(err) => {
                        runner.persist_exec.error = Some(err);
                        runner.stage_failed_this_frame = true;
                        runner.phase = BenchPhase::Done;
                    }
                }
            } else {
                runner.persist_exec.cooldown_left = 0;
                runner.phase = BenchPhase::PersistSculptOp;
            }
        }
        BenchPhase::PersistSculptOp => {
            if runner.persist_exec.pending.is_some() {
                return;
            }
            if runner.persist_exec.cooldown_left > 0 {
                runner.persist_exec.cooldown_left -= 1;
                return;
            }
            let center = runner.persist_exec.sculpt_center;
            let frame_begin_ns = runner.frame_begin_ns;
            let cooldown = 4.min(runner.config.edit_interval_frames.max(1));
            match execute_live_edit(
                &mut commands,
                &cam_state,
                mat_ref,
                &telemetry,
                &arena,
                streamer_host.as_deref_mut(),
                &mut sync,
                light_volume.as_deref_mut(),
                |s| s.edit_natural_sphere(center, PERSIST_SCULPT_RADIUS_M, 255, NaturalId(0)),
            ) {
                Ok((seq, cpu_edit_ms, gpu_pack_swap_cpu_ms, outcome, mesh_dims)) => {
                    runner.world_dirty = true;
                    for &c in &outcome.dirty_chunks {
                        runner.persist_exec.target_chunks.insert(c);
                    }
                    for (coord, dims) in mesh_dims {
                        runner.persist_exec.mesh_dims.insert(coord, dims);
                    }
                    runner.persist_exec.pending = Some(PendingEditAck {
                        seq,
                        frame_begin_ns,
                        submitted_ns: now_ns,
                        cpu_edit_ms,
                        gpu_pack_swap_cpu_ms,
                        is_block: false,
                    });
                    runner.persist_exec.cooldown_left = cooldown;
                    runner.phase = BenchPhase::PersistWaitFinish;
                }
                Err(err) => {
                    runner.persist_exec.error = Some(err);
                    runner.stage_failed_this_frame = true;
                    runner.phase = BenchPhase::Done;
                }
            }
        }
        BenchPhase::PersistWaitFinish if runner.persist_exec.cooldown_left > 0 => {
            runner.persist_exec.cooldown_left -= 1;
        }
        _ => {}
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "同步执行实时体素编辑、光照/网格替换并提交渲染回签序号"
)]
#[expect(
    clippy::type_complexity,
    reason = "基准局部辅助返回序号、分项耗时、编辑结果与受影响 L0 几何尺寸"
)]
fn execute_live_edit(
    commands: &mut Commands,
    cam_state: &CameraState,
    _shared_mat: &SharedTerrainMaterial,
    telemetry: &SharedRenderTelemetry,
    arena: &renderer::arena::SharedTerrainArena,
    streamer_host: Option<&mut StreamerHost>,
    sync: &mut WorldSyncState,
    light_volume: Option<&mut LightVolumeState>,
    op: impl FnOnce(&mut WorldStreamer) -> world::EditOutcome,
) -> Result<
    (
        u64,
        f64,
        f64,
        world::EditOutcome,
        Vec<(ChunkCoord, (usize, usize))>,
    ),
    String,
> {
    let streamer = streamer_host
        .and_then(|h| h.streamer.as_mut())
        .ok_or_else(|| "编辑/持久化基准缺少活跃 WorldStreamer".to_owned())?;
    let t0 = Instant::now();
    let outcome = op(streamer);
    let cpu_edit_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if outcome.modified_voxels == 0 {
        return Err("基准编辑操作未修改任何体素 (modified_voxels == 0)".to_owned());
    }
    let t1 = Instant::now();
    sync.apply_edit_immediately(
        streamer,
        &outcome.updated_lights,
        &outcome.dirty_chunks,
        commands,
        arena,
        light_volume,
        cam_state.anchor,
    );
    let gpu_pack_swap_cpu_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let mesh_dims = outcome
        .dirty_chunks
        .iter()
        .map(|&c| {
            let dims = streamer
                .collider()
                .get(c)
                .map(|entry| {
                    let g = entry.geometry();
                    (g.vertices.len(), g.indices.len())
                })
                .unwrap_or((0, 0));
            (c, dims)
        })
        .collect();
    let seq = telemetry
        .0
        .submitted_edit_seq
        .fetch_add(1, Ordering::Release)
        + 1;
    Ok((seq, cpu_edit_ms, gpu_pack_swap_cpu_ms, outcome, mesh_dims))
}

#[expect(
    clippy::type_complexity,
    reason = "编辑基准操作列表包含方块序列与自然雕刻序列"
)]
fn prepare_edit_stage_ops(
    content: &ContentRegistry,
    streamer: Option<&WorldStreamer>,
    cam_state: &CameraState,
    camera: &mut Transform,
) -> Result<(Vec<([i64; 3], BlockId)>, Vec<([f32; 3], i16, NaturalId)>), String> {
    let streamer = streamer.ok_or_else(|| "edit 阶段缺少活跃 WorldStreamer".to_owned())?;
    let collider = streamer.collider();
    let center_hit = collider
        .raycast([8.25, 24.0, 2.25], [0.0, -1.0, 0.0], 32.0)
        .ok_or_else(|| "edit 阶段未能命中近景地表".to_owned())?;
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
    let brick = content
        .block_id_by_name("core:brick")
        .ok_or_else(|| "内容包缺少 core:brick".to_owned())?;
    let stone = content
        .block_id_by_name("core:stone")
        .ok_or_else(|| "内容包缺少 core:stone".to_owned())?;
    let wood = content
        .block_id_by_name("core:wood")
        .ok_or_else(|| "内容包缺少 core:wood".to_owned())?;
    let rock = TerrainPalette::from_registry(content)?.rock;

    let block_ops = vec![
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
    let sculpt_ops = vec![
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
    *camera = Transform::from_translation(cam_pos).looking_at(look_target, Vec3::Y);
    Ok((block_ops, sculpt_ops))
}

struct PersistStagePlan {
    block_ops: Vec<([i64; 3], BlockId)>,
    brick_ray_probes: Vec<([f32; 3], [f32; 3], [i64; 3])>,
    sculpt_center: [f32; 3],
    sculpt_ray_origin: [f32; 3],
    sculpt_before_dist: f32,
}

fn prepare_persist_stage_ops(
    content: &ContentRegistry,
    streamer: Option<&WorldStreamer>,
    cam_state: &mut CameraState,
    camera: &mut Transform,
) -> Result<PersistStagePlan, String> {
    let streamer = streamer.ok_or_else(|| "persist 阶段缺少活跃 WorldStreamer".to_owned())?;
    let collider = streamer.collider();
    let center_hit = collider
        .raycast([8.25, 24.0, 2.25], [0.0, -1.0, 0.0], 32.0)
        .ok_or_else(|| "persist 阶段未能命中近景地表".to_owned())?;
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
    let brick = content
        .block_id_by_name("core:brick")
        .ok_or_else(|| "内容包缺少 core:brick".to_owned())?;
    let stone = content
        .block_id_by_name("core:stone")
        .ok_or_else(|| "内容包缺少 core:stone".to_owned())?;
    let wood = content
        .block_id_by_name("core:wood")
        .ok_or_else(|| "内容包缺少 core:wood".to_owned())?;

    let block_ops = vec![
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
    let brick_ray_probes = [top_left, top_mid, top_right]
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
    let sculpt_ray_origin = [sp[0], sp[1] + 4.0, sp[2]];
    let before = collider
        .raycast(sculpt_ray_origin, [0.0, -1.0, 0.0], 24.0)
        .ok_or_else(|| "persist 阶段雕刻前射线未命中地表".to_owned())?;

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
    camera.translation = cam_state.local_from_world(eye_pos);
    camera.rotation = Quat::from_euler(EulerRot::YXZ, cam_state.yaw, cam_state.pitch, 0.0);

    Ok(PersistStagePlan {
        block_ops,
        brick_ray_probes,
        sculpt_center: sp,
        sculpt_ray_origin,
        sculpt_before_dist: before.distance,
    })
}

struct PersistStageBMetrics {
    reopen_ms: f64,
    reboot_reload_ms: f64,
    evict_384m_reload_ms: f64,
    saved_chunks: usize,
    db_bytes: u64,
    cold_l1_overlay_verified: bool,
}

pub(super) fn finalize_persist_stage(
    runner: &mut BenchRunner,
    world_env: &mut BenchWorldEnv,
    audit_env: &BenchAuditEnv,
    completed_normally: bool,
    has_next_stage: bool,
    cold_scope_note: Option<&'static str>,
) -> PersistStageReport {
    let mut flush_close_ms = None;
    let mut reopen_ms = None;
    let mut reboot_reload_ms = None;
    let mut evict_384m_reload_ms = None;
    let mut saved_chunks = 0_usize;
    let mut db_bytes = 0_u64;
    let mut bricks_verified = 0_usize;
    let mut brick_rays_verified = 0_usize;
    let mut sculpt_voxels_verified = 0_usize;
    let mut non_empty_meshes_verified = 0_usize;
    let mut cold_l1_overlay_verified = false;
    let mut err = runner.persist_exec.error.clone();

    if completed_normally && err.is_none() {
        let stage_a_res = build_persist_expectation(
            &runner.persist_exec,
            world_env
                .streamer_host
                .as_deref()
                .and_then(|h| h.streamer.as_ref()),
            &world_env.cam_state,
            &audit_env.camera.0,
        );
        match stage_a_res {
            Ok(expectation) => {
                bricks_verified = expectation.brick_checks.len();
                brick_rays_verified = expectation.brick_ray_checks.len();
                sculpt_voxels_verified = expectation.sculpt_voxel_samples.len();
                non_empty_meshes_verified = expectation.expected_non_empty_meshes.len();

                if runner.persist_exec.main_batches_max == 0
                    || runner.persist_exec.main_batches_max > 8
                {
                    err = Some(format!(
                        "persist stage main_opaque_batches_max={} out of [1, 8]",
                        runner.persist_exec.main_batches_max
                    ));
                }

                // 阶段 B：同进程排空落盘关闭 -> 原地重开 WorldStorage -> L1 校验 + 384m 卸载重载校验。
                // 仅当后续没有下一阶段时在此清理 ECS 实体；有下一阶段时由 reset_world_for_stage 执行唯一一次 clear_all，避免同帧重复入队 despawn。
                let t_stage_b = Instant::now();
                let streamer = world_env
                    .streamer_host
                    .as_deref_mut()
                    .and_then(StreamerHost::take_and_reset_channel);
                let t_flush = Instant::now();
                let shutdown_res = match streamer {
                    Some(s) => save_and_shutdown_bench_streamer(
                        s,
                        &world_env.cam_state,
                        runner.persist_exec.walk_mode,
                        &audit_env.camera.0,
                    ),
                    None => Err("persist 阶段 B 缺少活跃 WorldStreamer".to_owned()),
                };
                flush_close_ms = Some(t_flush.elapsed().as_secs_f64() * 1000.0);

                if !has_next_stage {
                    world_env.sync.clear_all(
                        &mut world_env.commands,
                        &world_env.arena,
                        &world_env.terrain_entities,
                    );
                    if let Some(lv) = world_env.light_volume.as_deref_mut() {
                        lv.reset_for_world_change();
                    }
                }

                if let Err(e) = shutdown_res {
                    if err.is_none() {
                        err = Some(e);
                    }
                } else if err.is_none() {
                    if let Some(temp_dir) = runner.persist_exec.temp_dir.as_ref() {
                        match verify_persist_stage_b_in_process(
                            temp_dir.path(),
                            audit_env.view_config.lod_max,
                            &runner.content,
                            &expectation,
                        ) {
                            Ok(b) => {
                                reopen_ms = Some(b.reopen_ms);
                                reboot_reload_ms = Some(b.reboot_reload_ms);
                                evict_384m_reload_ms = Some(b.evict_384m_reload_ms);
                                saved_chunks = b.saved_chunks;
                                db_bytes = b.db_bytes;
                                cold_l1_overlay_verified = b.cold_l1_overlay_verified;
                            }
                            Err(e) => {
                                err = Some(e);
                            }
                        }
                    } else {
                        err = Some("persist 阶段缺少隔离临时存档目录".to_owned());
                    }
                }
                runner.advance_clock_after_blocking(t_stage_b.elapsed().as_nanos() as u64);
            }
            Err(e) => {
                err = Some(e);
            }
        }
    }

    // 确保无论成功或失败均先释放可能存活的 storage-backed streamer，再显式清理临时目录并报告清理错误。
    if let Some(host) = world_env.streamer_host.as_deref_mut()
        && let Some(leftover) = host.take_and_reset_channel()
    {
        leftover.shutdown_discard();
    }
    if let Some(temp_dir) = runner.persist_exec.temp_dir.take()
        && let Err(cleanup_err) = temp_dir.cleanup()
    {
        eprintln!("[Verdantor] {cleanup_err}");
        if err.is_none() {
            err = Some(cleanup_err);
        }
    }

    // 阻塞 Stage B 与目录清理完成后重新采样单调时钟，将阶段 B 耗时准确归入 persist.wall_ms。
    let after_stage_b_ns = runner.current_monotonic_ns(&audit_env.telemetry);
    let wall_ms = if runner.persist_exec.stage_start_ns > 0 {
        after_stage_b_ns.saturating_sub(runner.persist_exec.stage_start_ns) as f64 / 1_000_000.0
    } else {
        0.0
    };
    let integrity_passed = completed_normally && err.is_none() && saved_chunks > 0;

    PersistStageReport {
        world_reset_before_stage: runner.stage_world_reset,
        cold_load_kind: runner.stage_cold_load_kind,
        cold_load_scope_note: cold_scope_note,
        reopen_io_scope: IN_PROCESS_PERSIST_REOPEN_SCOPE,
        reopen_io_note: IN_PROCESS_PERSIST_REOPEN_NOTE,
        wall_ms,
        ack_endpoint: ACK_ENDPOINT_DESCRIPTION,
        flush_close_ms,
        reopen_ms,
        reboot_reload_ms,
        evict_384m_reload_ms,
        saved_chunks,
        db_bytes,
        bricks_verified,
        brick_rays_verified,
        sculpt_voxels_verified,
        non_empty_meshes_verified,
        cold_l1_overlay_verified,
        main_opaque_batches_max: runner.persist_exec.main_batches_max,
        shadow_batches_max: runner.persist_exec.shadow_batches_max,
        integrity_passed,
        error: err,
        in_process_cold_load: runner.current_stage_cold_load.clone(),
        block_edits: EditGroupMetrics::from_samples(&runner.persist_exec.block_samples),
        sculpt_edits: EditGroupMetrics::from_samples(&runner.persist_exec.sculpt_samples),
    }
}

fn build_persist_expectation(
    exec: &PersistExecState,
    streamer: Option<&WorldStreamer>,
    cam_state: &CameraState,
    camera: &Transform,
) -> Result<PersistExpectation, String> {
    let streamer = streamer.ok_or_else(|| "persist 阶段 A 缺少活跃 WorldStreamer".to_owned())?;
    let collider = streamer.collider();
    let storage = streamer
        .storage()
        .ok_or_else(|| "persist 阶段 A 必须绑定 WorldStorage".to_owned())?;

    let mut brick_ray_checks = Vec::with_capacity(exec.brick_ray_probes.len());
    for &(origin, dir, expected_voxel) in &exec.brick_ray_probes {
        let hit = collider
            .raycast(origin, dir, 24.0)
            .ok_or_else(|| format!("persist 阶段 A 硬砖块顶部射线未命中: {origin:?}"))?;
        if !hit.is_block {
            return Err(format!("persist 阶段 A 射线命中未识别为硬方块: {origin:?}"));
        }
        if hit.hit_voxel != expected_voxel {
            return Err(format!(
                "persist 阶段 A 命中体素不匹配: expected={expected_voxel:?}, actual={:?}",
                hit.hit_voxel
            ));
        }
        brick_ray_checks.push((origin, dir, expected_voxel));
    }

    let sculpt_after = collider
        .raycast(exec.sculpt_ray_origin, [0.0, -1.0, 0.0], 24.0)
        .ok_or_else(|| "persist 阶段 A 雕刻坑射线未命中坑底自然表面".to_owned())?;
    if sculpt_after.is_block {
        return Err("persist 阶段 A 雕刻坑底必须保持自然表面属性".to_owned());
    }
    if sculpt_after.distance <= exec.sculpt_before_dist + 0.25 {
        return Err(format!(
            "persist 阶段 A 雕刻后坑底深度不足: before={}, after={}",
            exec.sculpt_before_dist, sculpt_after.distance
        ));
    }

    let sc_vox = [
        (exec.sculpt_center[0] / VOXEL_SIZE_METERS).floor() as i64,
        (exec.sculpt_center[1] / VOXEL_SIZE_METERS).floor() as i64,
        (exec.sculpt_center[2] / VOXEL_SIZE_METERS).floor() as i64,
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
    if sculpt_voxel_samples.is_empty() {
        return Err("persist 阶段 A 未采集到雕刻球心周边自然体素样本".to_owned());
    }

    let expected_non_empty_meshes: HashMap<ChunkCoord, (usize, usize)> = exec
        .mesh_dims
        .iter()
        .filter(|&(_, &(verts, indices))| verts > 0 && indices > 0)
        .map(|(&c, &dims)| (c, dims))
        .collect();
    if expected_non_empty_meshes.is_empty() {
        return Err("persist 阶段 A 至少必须有非空编辑网格".to_owned());
    }

    let base_meta = storage.meta();
    let expected_meta = WorldMeta {
        player_pos: cam_state.world_meters_f32(camera.translation),
        player_yaw_pitch: [cam_state.yaw, cam_state.pitch],
        walk_mode: exec.walk_mode,
        ..base_meta
    };
    let focus_chunk = cam_state.chunk_coord(camera.translation);

    Ok(PersistExpectation {
        meta: expected_meta,
        focus_chunk,
        brick_checks: exec.final_blocks.iter().map(|(&k, &v)| (k, v)).collect(),
        brick_ray_checks,
        sculpt_voxel_samples,
        sculpt_ray_check: (
            exec.sculpt_ray_origin,
            [0.0, -1.0, 0.0],
            sculpt_after.point_m,
        ),
        expected_non_empty_meshes,
        target_chunks: exec.target_chunks.iter().copied().collect(),
    })
}

fn verify_persist_stage_b_in_process(
    dir: &Path,
    lod_max: u8,
    base_registry: &ContentRegistry,
    expectation: &PersistExpectation,
) -> Result<PersistStageBMetrics, String> {
    let t_open = Instant::now();
    let storage = Arc::new(
        WorldStorage::open_existing(dir)
            .map_err(|e| format!("Failed to reopen WorldStorage in persist stage B: {e}"))?,
    );
    let reopen_ms = t_open.elapsed().as_secs_f64() * 1000.0;
    let recovered_meta = storage.meta();
    if recovered_meta != expectation.meta {
        return Err(format!(
            "persist stage B WorldMeta mismatch: expected={:?}, recovered={:?}",
            expectation.meta, recovered_meta
        ));
    }

    let bound_registry = base_registry.bind_world_palette(
        &recovered_meta.natural_palette,
        &recovered_meta.block_palette,
    )?;

    let stats_after_open = storage.stats();
    if stats_after_open.saved_chunks == 0 {
        return Err("persist stage B reopened world.redb has 0 saved_chunks".to_owned());
    }
    if stats_after_open.pending_dirty != 0 {
        return Err(format!(
            "persist stage B reopened world.redb has pending_dirty={}",
            stats_after_open.pending_dirty
        ));
    }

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
    .with_content(Arc::new(bound_registry));
    let mut events = Vec::with_capacity(256);

    let mut cold_l1_overlay_verified = false;
    if lod_max >= 1 {
        let probe_v = expectation.brick_ray_checks[0].2;
        let brick_chunk = ChunkCoord::from_world_voxel(probe_v[0], probe_v[1], probe_v[2]);
        let l1_coord = LodCoord::l0(brick_chunk).parent();
        let l1_focus = brick_chunk
            .offset(20, 0, 0)
            .ok_or_else(|| "persist L1 远景焦点溢出".to_owned())?;
        // 720p Medium (tau = 3.5) 下 L1 细分半径约 248m；距目标 20 区块 (320m) 确保保留 L1 粗网格。
        let l1_root_radius = match lod_max {
            1 => 11,
            2 => 6,
            _ => 3,
        };
        streamer.update_focus(l1_focus, l1_root_radius);
        streamer.wait_until_idle(&mut events);
        if streamer.chunk(brick_chunk).is_some() {
            return Err("persist L1 远景视角不应提前加载目标 L0 块".to_owned());
        }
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
            .ok_or_else(|| "persist L1 远景未产出目标粗网格".to_owned())?;
        if !l1_geom
            .vertices
            .iter()
            .any(|v| mesher::is_block_material(v.materials[0]))
        {
            return Err("persist L1 远景网格未显现存档中的硬方块".to_owned());
        }
        cold_l1_overlay_verified = true;
        events.clear();
    }

    let t_reload = Instant::now();
    streamer.update_focus(expectation.focus_chunk, 3);
    streamer.wait_until_idle(&mut events);
    let reboot_reload_ms = t_reload.elapsed().as_secs_f64() * 1000.0;
    let reload_meshes = collect_l0_mesh_dims(&events);
    verify_persist_world_matches(&streamer, &reload_meshes, expectation, "reboot_reload")?;

    events.clear();
    let far_focus = expectation
        .focus_chunk
        .offset(24, 0, 0)
        .ok_or_else(|| "persist 384m 远距卸载焦点溢出".to_owned())?;
    streamer.update_focus(far_focus, 3);
    streamer.wait_until_idle(&mut events);
    for &coord in &expectation.target_chunks {
        if streamer.chunk(coord).is_some() {
            return Err(format!("移出 384m 后目标区块 {coord:?} 未从内存中卸载"));
        }
        if streamer.collider().contains(coord) {
            return Err(format!("移出 384m 后目标区块 {coord:?} 碰撞体未卸载"));
        }
    }

    events.clear();
    let t_reenter = Instant::now();
    streamer.update_focus(expectation.focus_chunk, 3);
    streamer.wait_until_idle(&mut events);
    let evict_384m_reload_ms = t_reenter.elapsed().as_secs_f64() * 1000.0;
    let reenter_meshes = collect_l0_mesh_dims(&events);
    verify_persist_world_matches(&streamer, &reenter_meshes, expectation, "evict_and_reload")?;

    streamer
        .shutdown_storage()
        .map_err(|e| format!("Failed to close storage in persist stage B: {e}"))?;

    Ok(PersistStageBMetrics {
        reopen_ms,
        reboot_reload_ms,
        evict_384m_reload_ms,
        saved_chunks: stats_after_open.saved_chunks,
        db_bytes: stats_after_open.log_bytes,
        cold_l1_overlay_verified,
    })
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

fn verify_persist_world_matches(
    streamer: &WorldStreamer,
    meshes: &HashMap<ChunkCoord, (usize, usize)>,
    expectation: &PersistExpectation,
    stage: &str,
) -> Result<(), String> {
    for &(wv, expected_block) in &expectation.brick_checks {
        let cc = ChunkCoord::from_world_voxel(wv[0], wv[1], wv[2]);
        let lp = LocalPos::from_world_voxel(wv[0], wv[1], wv[2]);
        let chunk = streamer
            .chunk(cc)
            .ok_or_else(|| format!("[{stage}] 目标方块区块 {cc:?} 未加载"))?;
        let actual = chunk.get(lp.index()).block;
        if actual != expected_block {
            return Err(format!(
                "[{stage}] 方块 {wv:?} 持久化恢复不匹配: expected={expected_block:?}, actual={actual:?}"
            ));
        }
    }

    for &(wv, expected_nat) in &expectation.sculpt_voxel_samples {
        let cc = ChunkCoord::from_world_voxel(wv[0], wv[1], wv[2]);
        let lp = LocalPos::from_world_voxel(wv[0], wv[1], wv[2]);
        let chunk = streamer
            .chunk(cc)
            .ok_or_else(|| format!("[{stage}] 目标雕刻区块 {cc:?} 未加载"))?;
        let actual = chunk.get(lp.index()).natural;
        if actual != expected_nat {
            return Err(format!(
                "[{stage}] 雕刻体素 {wv:?} 持久化恢复不匹配: expected={expected_nat:?}, actual={actual:?}"
            ));
        }
    }

    for (&cc, &expected_dims) in &expectation.expected_non_empty_meshes {
        let actual = meshes
            .get(&cc)
            .copied()
            .ok_or_else(|| format!("[{stage}] 目标块 {cc:?} 未产出非空 SurfaceGeometry"))?;
        if actual.0 == 0 || actual.1 == 0 {
            return Err(format!("[{stage}] 目标块 {cc:?} 几何为空"));
        }
        if actual != expected_dims {
            return Err(format!(
                "[{stage}] 目标块 {cc:?} 几何顶点数/索引数不一致: expected={expected_dims:?}, actual={actual:?}"
            ));
        }
        if !streamer.collider().contains(cc) {
            return Err(format!("[{stage}] 目标块 {cc:?} 碰撞体缺失"));
        }
    }

    let collider = streamer.collider();
    for &(origin, dir, expected_voxel) in &expectation.brick_ray_checks {
        let hit = collider
            .raycast(origin, dir, 24.0)
            .ok_or_else(|| format!("[{stage}] 硬砖块射线 {origin:?} 未命中"))?;
        if !hit.is_block {
            return Err(format!("[{stage}] 砖块碰撞未识别为硬方块"));
        }
        if hit.hit_voxel != expected_voxel {
            return Err(format!(
                "[{stage}] 硬砖块射线命中体素不一致: expected={expected_voxel:?}, actual={:?}",
                hit.hit_voxel
            ));
        }
    }

    let (sc_origin, sc_dir, sc_point) = expectation.sculpt_ray_check;
    let sc_hit = collider
        .raycast(sc_origin, sc_dir, 24.0)
        .ok_or_else(|| format!("[{stage}] 雕刻坑射线未命中"))?;
    if sc_hit.is_block {
        return Err(format!("[{stage}] 雕刻坑底必须为自然曲面"));
    }
    let diff = Vec3::from_array(sc_hit.point_m).distance(Vec3::from_array(sc_point));
    if diff >= 1e-3 {
        return Err(format!(
            "[{stage}] 雕刻坑碰撞命中点偏差过大: expected={sc_point:?}, actual={:?}",
            sc_hit.point_m
        ));
    }
    Ok(())
}
