use std::sync::Arc;
use std::time::{Duration, Instant};

use bevy::ecs::system::SystemParam;
use bevy::light::NotShadowCaster;
use bevy::prelude::*;
use bevy::tasks::AsyncComputeTaskPool;
use bevy::window::PrimaryWindow;
use voxel::ChunkCoord;
use world::{
    DEFAULT_ASPECT_RATIO, DEFAULT_FOV_Y_RAD, DEFAULT_SSE_VIEWPORT_HEIGHT_PX, LightChunkUpdate,
    LodCoord, LodViewParams, MAX_LOD_LEVEL, MeshSwapBatch, WorldEvent, WorldStreamer,
    world_worker_threads,
};

use crate::arena::{SharedTerrainArena, TerrainSlotGpu};
use crate::arena_render::TerrainChunkDraw;
use crate::camera::{CameraState, FlyCamera, RenderScalePresenter, ViewConfig, should_rebase};
use crate::config::scaled_3d_size;
use crate::light_volume::LightVolumeState;
use crate::material::TerrainGlobals;
use crate::mesh_pack::CHUNK_SIZE_METERS;

use super::gpu_cache::{PendingInstallItem, chunk_casts_shadow, lod_dist_sq};
use super::pack_install::{PackDone, pack_with_tls};
use super::{StreamerHost, SyncFrameProfile, SyncFrameProfileAccum, TerrainChunk, WorldSyncState};

const INTERACTIVE_LIGHT_BUDGET: Duration = Duration::from_micros(1_500);
const INTERACTIVE_LIGHT_MIN_BUDGET: Duration = Duration::from_micros(400);
const VIEW_SYNC_MIN_MOVE_DIST_M: f32 = 1.5;
const VIEW_SYNC_MIN_MOVE_DIST_SQ: f32 = VIEW_SYNC_MIN_MOVE_DIST_M * VIEW_SYNC_MIN_MOVE_DIST_M;
const VIEW_SYNC_TELEPORT_DIST_SQ: f32 = CHUNK_SIZE_METERS * CHUNK_SIZE_METERS;
const VIEW_SYNC_MIN_INTERVAL: Duration = Duration::from_millis(33);
const INTERACTIVE_MAX_IN_FLIGHT_PACK: usize = 6;
pub(super) const INTERACTIVE_MAX_PENDING_INSTALL: usize = 24;
const COLD_LOAD_MAX_IN_FLIGHT_PACK: usize = 64;

#[inline]
pub(super) fn streaming_in_flight_limits(
    worker_threads: usize,
    burst: bool,
    pack_backlog: usize,
) -> (usize, usize) {
    if burst {
        let limit = worker_threads.saturating_mul(16).clamp(64, 256);
        (limit, limit)
    } else {
        let interactive = worker_threads.max(2);
        if pack_backlog >= INTERACTIVE_MAX_PENDING_INSTALL {
            (interactive, 0)
        } else {
            (interactive, interactive)
        }
    }
}

#[inline]
fn pos_dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn normalize_finite_vec3(v: [f32; 3]) -> Option<[f32; 3]> {
    if !v.iter().all(|x| x.is_finite()) {
        return None;
    }
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if len_sq < 1e-8 {
        return None;
    }
    let inv = len_sq.sqrt().recip();
    Some([v[0] * inv, v[1] * inv, v[2] * inv])
}

#[inline]
fn dot_vec3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross_vec3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// 构造与 `LodFrustum` 严格一致的右手正交相机基底 `(right, up, forward)`。
#[inline]
fn orthonormal_camera_basis(
    forward: [f32; 3],
    up: [f32; 3],
) -> Option<([f32; 3], [f32; 3], [f32; 3])> {
    let f = normalize_finite_vec3(forward)?;
    let up_cand = normalize_finite_vec3(up).unwrap_or([0.0, 1.0, 0.0]);
    let r = normalize_finite_vec3(cross_vec3(f, up_cand)).unwrap_or_else(|| {
        let fallback = if f[1].abs() < 0.9 {
            [0.0, 1.0, 0.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        normalize_finite_vec3(cross_vec3(f, fallback)).unwrap_or([1.0, 0.0, 0.0])
    });
    let u = normalize_finite_vec3(cross_vec3(r, f)).unwrap_or([0.0, 1.0, 0.0]);
    Some((r, u, f))
}

#[derive(SystemParam)]
pub(super) struct RebaseGlobals<'w> {
    terrain_globals: Option<ResMut<'w, TerrainGlobals>>,
    light_volume: Option<Res<'w, LightVolumeState>>,
    arena: Res<'w, SharedTerrainArena>,
}

type RebaseChunkQuery<'w, 's> = Query<
    'w,
    's,
    (&'static mut Transform, &'static mut TerrainChunkDraw),
    (With<TerrainChunk>, Without<FlyCamera>),
>;

pub(super) fn rebase_world_origin(
    streamer_host: NonSend<StreamerHost>,
    mut state: ResMut<CameraState>,
    mut camera: Single<&mut Transform, With<FlyCamera>>,
    mut chunks: RebaseChunkQuery,
    mut globals: RebaseGlobals,
    mut sync: ResMut<WorldSyncState>,
) {
    if streamer_host.streamer.is_none() {
        return;
    }
    let Some([dx, dy, dz]) = should_rebase(camera.translation) else {
        return;
    };
    let Some(next_anchor) = state.anchor.offset(dx, dy, dz) else {
        return;
    };
    let shift = Vec3::new(
        dx as f32 * CHUNK_SIZE_METERS,
        dy as f32 * CHUNK_SIZE_METERS,
        dz as f32 * CHUNK_SIZE_METERS,
    );
    state.anchor = next_anchor;
    camera.translation -= shift;
    for (mut transform, mut draw) in &mut chunks {
        transform.translation -= shift;
        draw.translation -= shift;
    }
    // 同步平移已安装、GPU LRU 缓存及仍可见的待销毁槽位局部坐标，并记录重基准偏移供 Prepass 还原运动矢量。
    globals.arena.with_bridge(|b| {
        b.record_rebase_shift(shift);
        for chunk in sync.installed.values_mut() {
            chunk.slot_gpu.translation_scale.x -= shift.x;
            chunk.slot_gpu.translation_scale.y -= shift.y;
            chunk.slot_gpu.translation_scale.z -= shift.z;
            b.update_slot(chunk.slot_id, chunk.slot_gpu);
        }
        for entry in sync.gpu_lru.entries.values_mut() {
            entry.chunk.slot_gpu.translation_scale.x -= shift.x;
            entry.chunk.slot_gpu.translation_scale.y -= shift.y;
            entry.chunk.slot_gpu.translation_scale.z -= shift.z;
            b.update_slot(entry.chunk.slot_id, entry.chunk.slot_gpu);
        }
        for old in &mut sync.pending_despawn {
            old.slot_gpu.translation_scale.x -= shift.x;
            old.slot_gpu.translation_scale.y -= shift.y;
            old.slot_gpu.translation_scale.z -= shift.z;
            b.update_slot(old.slot_id, old.slot_gpu);
        }
    });
    if let Some(tg) = globals.terrain_globals.as_deref_mut() {
        tg.set_world_offset(next_anchor);
        if let Some(lv) = globals.light_volume.as_deref() {
            let params = lv.uniform_params(next_anchor);
            tg.set_light_volume(params);
            sync.last_light_vol_params = Some(params);
        }
    }
}

#[derive(SystemParam)]
pub(super) struct StreamingEnv<'w, 's> {
    camera_state: Res<'w, CameraState>,
    view_config: Res<'w, ViewConfig>,
    camera: Single<'w, 's, (&'static Transform, &'static Projection), With<FlyCamera>>,
    primary_window: Query<'w, 's, &'static Window, With<PrimaryWindow>>,
    render_scale: Option<Res<'w, RenderScalePresenter>>,
    terrain_globals: Option<ResMut<'w, TerrainGlobals>>,
    light_volume: Option<ResMut<'w, LightVolumeState>>,
}

pub(super) fn drive_world_streaming(
    mut commands: Commands,
    mut env: StreamingEnv,
    arena: Res<SharedTerrainArena>,
    mut streamer_host: NonSendMut<StreamerHost>,
    mut sync: ResMut<WorldSyncState>,
) {
    let StreamerHost {
        streamer,
        pack_tx,
        pack_rx,
    } = &mut *streamer_host;
    let Some(streamer) = streamer.as_mut() else {
        while pack_rx.try_recv().is_ok() {}
        return;
    };

    let frame_start = Instant::now();
    let profiling = sync.detailed_profiling;
    if profiling {
        sync.frame_profile_accum = SyncFrameProfileAccum::default();
    }
    let pack_backlog =
        sync.pending_pack.len() + sync.in_flight_pack.len() + sync.pending_install.len();
    let (gen_limit, mesh_limit) =
        streaming_in_flight_limits(world_worker_threads(), sync.burst_load_budget, pack_backlog);
    streamer.set_in_flight_limits(gen_limit, mesh_limit);

    let (cam_tf, cam_proj) = *env.camera;
    let focus = env.camera_state.chunk_coord(cam_tf.translation);
    let camera_pos = env.camera_state.world_meters_f32(cam_tf.translation);
    let camera_forward = cam_tf.forward().as_vec3().to_array();
    let camera_up = cam_tf.up().as_vec3().to_array();
    let fov_y_rad = match *cam_proj {
        Projection::Perspective(ref p) => p.fov,
        _ => DEFAULT_FOV_Y_RAD,
    };
    let (aspect_ratio, viewport_height_px) = match env.primary_window.single() {
        Ok(win) if win.physical_width() > 0 && win.physical_height() > 0 => {
            let phys_w = win.physical_width();
            let phys_h = win.physical_height();
            let (w3d, h3d) = env.render_scale.as_deref().map_or((phys_w, phys_h), |p| {
                scaled_3d_size((phys_w, phys_h), p.scale)
            });
            (w3d as f32 / h3d.max(1) as f32, h3d as f32)
        }
        _ => (DEFAULT_ASPECT_RATIO, DEFAULT_SSE_VIEWPORT_HEIGHT_PX),
    };
    sync.sync_streamer_view(
        streamer,
        *env.view_config,
        focus,
        camera_pos,
        camera_forward,
        camera_up,
        fov_y_rad,
        aspect_ratio,
        viewport_height_px,
    );
    let after_view = Instant::now();
    sync.last_stream_view_ms = after_view.duration_since(frame_start).as_secs_f32() * 1000.0;

    let mut events = std::mem::take(&mut sync.events);
    events.clear();
    let light_budget = if sync.burst_load_budget {
        None
    } else {
        let spent = after_view.duration_since(frame_start);
        Some(
            INTERACTIVE_LIGHT_BUDGET
                .saturating_sub(spent)
                .max(INTERACTIVE_LIGHT_MIN_BUDGET),
        )
    };
    streamer.poll_with_budget(&mut events, light_budget);
    sync.last_stats = streamer.stats();
    sync.last_storage_stats = streamer.storage_stats();
    let _ = sync.sync_storage_status(streamer);
    sync.streamer_idle = streamer.is_idle();
    let poll_streamer_ms = if profiling {
        Instant::now().duration_since(after_view).as_secs_f32() * 1000.0
    } else {
        0.0
    };

    let mut poll_light_ns = 0_u64;
    if let Some(lv) = env.light_volume.as_deref_mut() {
        let light_t0 = profiling.then(Instant::now);
        lv.sync_window(focus, streamer);
        let params = lv.uniform_params(env.camera_state.anchor);
        if sync.last_light_vol_params != Some(params) {
            if let Some(globals) = env.terrain_globals.as_deref_mut() {
                globals.set_light_volume(params);
            }
            sync.last_light_vol_params = Some(params);
        }
        if let Some(t0) = light_t0 {
            poll_light_ns = poll_light_ns.saturating_add(t0.elapsed().as_nanos() as u64);
        }
    }

    if profiling {
        sync.frame_profile_accum.events_drained = events.len() as u32;
    }
    for ev in events.drain(..) {
        let light_t0 = profiling.then(Instant::now);
        let is_light = sync.apply_stream_event(
            ev,
            &mut commands,
            Some(&arena),
            env.light_volume.as_deref_mut(),
        );
        if is_light && let Some(t0) = light_t0 {
            poll_light_ns = poll_light_ns.saturating_add(t0.elapsed().as_nanos() as u64);
        }
    }
    if let Some(lv) = env.light_volume.as_deref_mut() {
        let light_t0 = profiling.then(Instant::now);
        lv.flush_to_render_queue();
        if let Some(t0) = light_t0 {
            poll_light_ns = poll_light_ns.saturating_add(t0.elapsed().as_nanos() as u64);
        }
    }
    sync.events = events;
    let after_poll = Instant::now();
    sync.last_stream_poll_ms = after_poll.duration_since(after_view).as_secs_f32() * 1000.0;

    while let Ok(done) = pack_rx.try_recv() {
        sync.apply_pack_done(done);
    }

    let (max_in_flight_pack, max_pending_install) = if sync.burst_load_budget {
        (COLD_LOAD_MAX_IN_FLIGHT_PACK, usize::MAX)
    } else {
        (
            INTERACTIVE_MAX_IN_FLIGHT_PACK,
            INTERACTIVE_MAX_PENDING_INSTALL,
        )
    };
    let raw_pack_slots = max_in_flight_pack.saturating_sub(sync.in_flight_pack.len());
    let normal_pack_slots = raw_pack_slots.min(
        max_pending_install.saturating_sub(sync.pending_install.len() + sync.in_flight_pack.len()),
    );
    if raw_pack_slots > 0 && !sync.pending_pack.is_empty() {
        let mut pack_queue: Vec<(bool, i128, LodCoord)> = sync
            .pending_pack
            .keys()
            .copied()
            .map(|coord| {
                (
                    !sync.coord_to_swap.contains_key(&coord),
                    lod_dist_sq(focus, coord),
                    coord,
                )
            })
            .collect();
        pack_queue.sort_unstable_by_key(|&(not_unblock, dist, _)| (not_unblock, dist));

        let mut dispatched = 0_usize;
        let mut normal_used = 0_usize;
        for (not_unblock, _, coord) in pack_queue {
            if dispatched >= raw_pack_slots {
                break;
            }
            if not_unblock {
                if normal_used >= normal_pack_slots {
                    continue;
                }
                normal_used += 1;
            }
            let Some(geometry) = sync.remove_pending_pack(coord) else {
                continue;
            };
            sync.next_pack_ticket += 1;
            let ticket = sync.next_pack_ticket;
            sync.insert_in_flight_pack(coord, ticket);
            dispatched += 1;
            let tx = pack_tx.clone();
            let source_geom = Arc::downgrade(&geometry);
            AsyncComputeTaskPool::get()
                .spawn(async move {
                    let packed = pack_with_tls(&geometry);
                    let _ = tx.send(PackDone {
                        coord,
                        ticket,
                        packed,
                        source_geom,
                    });
                })
                .detach();
        }
    }
    let after_pack_dispatch = profiling.then(Instant::now);

    sync.flush_pending_despawns(&mut commands, &arena, frame_start);
    let after_flush_despawns = profiling.then(Instant::now);

    sync.install_ready_meshes(
        &mut commands,
        &arena,
        env.camera_state.anchor,
        focus,
        frame_start,
    );
    let after_install = Instant::now();
    sync.last_pack_install_ms = after_install.duration_since(after_poll).as_secs_f32() * 1000.0;

    if profiling {
        let pack_recv_dispatch_ms = after_pack_dispatch
            .map_or(0.0, |t| t.duration_since(after_poll).as_secs_f32() * 1000.0);
        let flush_despawns_ms = match (after_pack_dispatch, after_flush_despawns) {
            (Some(a), Some(b)) => b.duration_since(a).as_secs_f32() * 1000.0,
            _ => 0.0,
        };
        let install_ready_ms = after_flush_despawns.map_or(0.0, |t| {
            after_install.duration_since(t).as_secs_f32() * 1000.0
        });
        let acc = sync.frame_profile_accum;
        sync.last_frame_profile = SyncFrameProfile {
            stream_view_ms: sync.last_stream_view_ms,
            stream_poll_ms: sync.last_stream_poll_ms,
            poll_streamer_ms,
            poll_light_ms: poll_light_ns as f32 / 1_000_000.0,
            poll_swap_merge_ms: acc.poll_swap_merge_ns as f32 / 1_000_000.0,
            poll_other_events_ms: acc.poll_other_events_ns as f32 / 1_000_000.0,
            pack_install_ms: sync.last_pack_install_ms,
            pack_recv_dispatch_ms,
            flush_despawns_ms,
            install_ready_ms,
            commit_swap_ms: acc.commit_swap_ns as f32 / 1_000_000.0,
            install_standalone_ms: acc.install_standalone_ns as f32 / 1_000_000.0,
            hide_cmd_ms: acc.hide_cmd_ns as f32 / 1_000_000.0,
            despawn_cmd_ms: acc.despawn_cmd_ns as f32 / 1_000_000.0,
            mesh_remove_ms: acc.mesh_remove_ns as f32 / 1_000_000.0,
            mesh_add_spawn_ms: acc.mesh_add_spawn_ns as f32 / 1_000_000.0,
            overlap_flush_ms: acc.overlap_flush_ns as f32 / 1_000_000.0,
            gpu_lru_ops_ms: acc.gpu_lru_ops_ns as f32 / 1_000_000.0,
            events_drained: acc.events_drained,
            swap_batches_received: acc.swap_batches_received,
            swap_batches_merged: acc.swap_batches_merged,
            swap_overlap_scans: acc.swap_overlap_scans,
            logical_unloads_req: acc.logical_unloads_req,
            logical_unloads_installed: acc.logical_unloads_installed,
            swap_batches_committed: acc.swap_batches_committed,
            chunks_installed_fresh: acc.chunks_installed_fresh,
            chunks_installed_restored: acc.chunks_installed_restored,
            gpu_lru_parked: acc.gpu_lru_parked,
            gpu_lru_evicted: acc.gpu_lru_evicted,
            entities_hidden: acc.entities_hidden,
            entities_despawned_queued: acc.entities_despawned_queued,
            entities_despawned_immediate: acc.entities_despawned_immediate,
            meshes_removed: acc.meshes_removed,
            pending_swaps_len: sync.pending_swaps.len() as u32,
            coord_to_swap_len: sync.coord_to_swap.len() as u32,
            gpu_lru_len: sync.gpu_lru.entries.len() as u32,
            pending_hide_len: sync.pending_hide.len() as u32,
            pending_despawn_len: sync.pending_despawn.len() as u32,
            superseded: sync.pending_swap_unloads as u32,
            pending_pack_len: sync.pending_pack.len() as u32,
            in_flight_pack_len: sync.in_flight_pack.len() as u32,
            pending_install_len: sync.pending_install.len() as u32,
        };
    }
}

impl WorldSyncState {
    #[expect(
        clippy::too_many_arguments,
        reason = "单帧内统一对齐八叉树视图参数并驱动增量刷新"
    )]
    pub(crate) fn sync_streamer_view(
        &mut self,
        streamer: &mut WorldStreamer,
        view_config: ViewConfig,
        focus: ChunkCoord,
        camera_pos: [f32; 3],
        camera_forward: [f32; 3],
        camera_up: [f32; 3],
        fov_y_rad: f32,
        aspect_ratio: f32,
        viewport_height_px: f32,
    ) {
        self.sync_streamer_view_at(
            streamer,
            view_config,
            focus,
            camera_pos,
            camera_forward,
            camera_up,
            fov_y_rad,
            aspect_ratio,
            viewport_height_px,
            Instant::now(),
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "单帧内统一对齐八叉树视图参数并驱动增量刷新，显式传入时间供确定性单测复用"
    )]
    pub(crate) fn sync_streamer_view_at(
        &mut self,
        streamer: &mut WorldStreamer,
        view_config: ViewConfig,
        focus: ChunkCoord,
        camera_pos: [f32; 3],
        camera_forward: [f32; 3],
        camera_up: [f32; 3],
        fov_y_rad: f32,
        aspect_ratio: f32,
        viewport_height_px: f32,
        now: Instant,
    ) {
        if !camera_pos.iter().all(|v| v.is_finite()) {
            return;
        }
        let cur_fwd_norm = normalize_finite_vec3(camera_forward);
        let sanitized_forward = cur_fwd_norm.unwrap_or([0.0, 0.0, 0.0]);
        let sanitized_up = normalize_finite_vec3(camera_up).unwrap_or([0.0, 1.0, 0.0]);
        let fov_y_rad = if fov_y_rad.is_finite() {
            fov_y_rad
        } else {
            DEFAULT_FOV_Y_RAD
        };
        let aspect_ratio = if aspect_ratio.is_finite() {
            aspect_ratio.clamp(0.25, 8.0)
        } else {
            DEFAULT_ASPECT_RATIO
        };
        let viewport_height_px = if viewport_height_px.is_finite() {
            viewport_height_px.max(1.0)
        } else {
            DEFAULT_SSE_VIEWPORT_HEIGHT_PX
        };

        let lod_max = view_config.lod_max.min(MAX_LOD_LEVEL);
        let quality = view_config.lod_quality;
        let radius_chunks = view_config.radius_chunks.max(0);
        let config_changed = self.last_lod_max != Some(lod_max)
            || self.last_lod_quality != Some(quality)
            || self.last_focus.is_none();

        // 真实视口 SSE + 视锥外粗壳视图刷新门控（按完整 3D 姿态角判定转向）：
        // - 配置 / 投影 / 宽高比（> 1e-3）/ 视口高度（> 4px）/ 瞬移（>= 16m）/ 完整 3D 姿态猛转（>= 45°）立即生效；
        // - 微小瞄准晃动（完整 3D 姿态角 < 8°）且位移（< 1.5m）零开销跳过；
        // - 常规连续移动（>= 1.5m）或常规转头（完整 3D 姿态角 >= 8°）按最小间隔 >= 33ms（~30Hz）合并节流。
        let should_update = if let Some(prev) = self.last_view {
            let move_dist_sq = pos_dist_sq(prev.camera_pos, camera_pos);
            let prev_basis = orthonormal_camera_basis(prev.camera_forward, prev.camera_up);
            let cur_basis = orthonormal_camera_basis(sanitized_forward, sanitized_up);
            let (big_turn, regular_turn) = match (prev_basis, cur_basis) {
                (Some((r1, u1, f1)), Some((r2, u2, f2))) => {
                    // 完整 3D 姿态角（由 SO(3) 旋转矩阵迹推导）：cos(theta) = (tr(R) - 1) / 2。
                    let trace = dot_vec3(r1, r2) + dot_vec3(u1, u2) + dot_vec3(f1, f2);
                    let cos_theta = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0);
                    const TURN_COS_EPS: f32 = 1e-5;
                    (
                        cos_theta <= std::f32::consts::FRAC_1_SQRT_2 + TURN_COS_EPS,
                        cos_theta <= 8.0_f32.to_radians().cos() + TURN_COS_EPS,
                    )
                }
                (None, None) => (false, false),
                _ => (true, true),
            };
            let immediate = config_changed
                || (lod_max == 0 && self.last_focus != Some(focus))
                || prev.root_radius != radius_chunks
                || (prev.fov_y_rad - fov_y_rad).abs() > 1e-3
                || (prev.aspect_ratio - aspect_ratio).abs() > 1e-3
                || (prev.viewport_height_px - viewport_height_px).abs() > 4.0
                || move_dist_sq >= VIEW_SYNC_TELEPORT_DIST_SQ
                || big_turn;
            let interval_elapsed = self
                .last_view_sync_at
                .is_none_or(|t| now.saturating_duration_since(t) >= VIEW_SYNC_MIN_INTERVAL);
            immediate
                || ((move_dist_sq >= VIEW_SYNC_MIN_MOVE_DIST_SQ || regular_turn)
                    && interval_elapsed)
        } else {
            true
        };

        if !should_update {
            return;
        }

        self.last_lod_max = Some(lod_max);
        self.last_lod_quality = Some(quality);
        self.last_focus = Some(focus);

        let view = LodViewParams {
            camera_pos,
            camera_forward: sanitized_forward,
            camera_up: sanitized_up,
            fov_y_rad,
            aspect_ratio,
            viewport_height_px,
            max_lod: lod_max,
            quality,
            root_radius: radius_chunks,
        };
        self.last_view = Some(view);
        self.last_view_sync_at = Some(now);
        streamer.update_view(view);
    }

    pub(super) fn apply_world_event(&mut self, ev: WorldEvent) {
        let profiling = self.detailed_profiling;
        match ev {
            WorldEvent::MeshReady { coord, geometry } => {
                let ev_t0 = profiling.then(Instant::now);
                if self.has_overlapping_pending_swap_profiled(coord) {
                    self.apply_swap_batch(MeshSwapBatch {
                        install: vec![(coord, geometry)],
                        unload: Vec::new(),
                    });
                    if let Some(t0) = ev_t0 {
                        self.frame_profile_accum.poll_swap_merge_ns = self
                            .frame_profile_accum
                            .poll_swap_merge_ns
                            .saturating_add(t0.elapsed().as_nanos() as u64);
                    }
                    return;
                }
                self.cancel_pending_pack(coord);
                if geometry.is_empty() {
                    self.evict_gpu_lru_to_despawn(coord);
                    self.retire_live_chunk(coord);
                } else {
                    let mut evicted = Vec::new();
                    let lru_t0 = profiling.then(Instant::now);
                    let hit = self
                        .gpu_lru
                        .try_take_matching(coord, &geometry, &mut evicted);
                    if let Some(t0) = lru_t0 {
                        self.frame_profile_accum.gpu_lru_ops_ns = self
                            .frame_profile_accum
                            .gpu_lru_ops_ns
                            .saturating_add(t0.elapsed().as_nanos() as u64);
                        self.frame_profile_accum.gpu_lru_evicted = self
                            .frame_profile_accum
                            .gpu_lru_evicted
                            .saturating_add(evicted.len() as u32);
                    }
                    for (ev_coord, old) in evicted {
                        self.push_raw_pending_despawn(ev_coord, old);
                    }
                    if let Some(chunk) = hit {
                        self.insert_pending_install(coord, PendingInstallItem::Restored(chunk));
                    } else {
                        self.insert_pending_pack(coord, geometry);
                    }
                }
                if let Some(t0) = ev_t0 {
                    self.frame_profile_accum.poll_other_events_ns = self
                        .frame_profile_accum
                        .poll_other_events_ns
                        .saturating_add(t0.elapsed().as_nanos() as u64);
                }
            }
            WorldEvent::MeshUnloaded(coord) => {
                let ev_t0 = profiling.then(Instant::now);
                if self.has_overlapping_pending_swap_profiled(coord) {
                    self.apply_swap_batch(MeshSwapBatch {
                        install: Vec::new(),
                        unload: vec![coord],
                    });
                    if let Some(t0) = ev_t0 {
                        self.frame_profile_accum.poll_swap_merge_ns = self
                            .frame_profile_accum
                            .poll_swap_merge_ns
                            .saturating_add(t0.elapsed().as_nanos() as u64);
                    }
                    return;
                }
                self.cancel_pending_pack(coord);
                self.chunks_unloaded_total += 1;
                if profiling {
                    self.frame_profile_accum.logical_unloads_req = self
                        .frame_profile_accum
                        .logical_unloads_req
                        .saturating_add(1);
                }
                if let Some(chunk) = self.installed.remove(&coord) {
                    if profiling {
                        self.frame_profile_accum.logical_unloads_installed = self
                            .frame_profile_accum
                            .logical_unloads_installed
                            .saturating_add(1);
                    }
                    self.retire_to_cache_or_despawn(coord, chunk);
                }
                if let Some(t0) = ev_t0 {
                    self.frame_profile_accum.poll_other_events_ns = self
                        .frame_profile_accum
                        .poll_other_events_ns
                        .saturating_add(t0.elapsed().as_nanos() as u64);
                }
            }
            WorldEvent::MeshSwap(batch) => {
                let swap_t0 = profiling.then(Instant::now);
                self.apply_swap_batch(batch);
                if let Some(t0) = swap_t0 {
                    self.frame_profile_accum.poll_swap_merge_ns = self
                        .frame_profile_accum
                        .poll_swap_merge_ns
                        .saturating_add(t0.elapsed().as_nanos() as u64);
                }
            }
            WorldEvent::LightUpdated(tile) => {
                self.l0_skylight.insert(tile.coord, tile.has_skylight);
            }
            WorldEvent::LightUnloaded(coord) => {
                self.l0_skylight.remove(&coord);
            }
        }
    }

    /// 统一消费单条 `WorldStreamer` 流式事件（常规流式同步与编辑当帧加急通道共用同一套底层分发）。
    ///
    /// 返回该事件是否属于光照状态更新/卸载，供常规路径精准统计光照耗时。
    pub(super) fn apply_stream_event(
        &mut self,
        ev: WorldEvent,
        commands: &mut Commands,
        arena: Option<&SharedTerrainArena>,
        light_volume: Option<&mut LightVolumeState>,
    ) -> bool {
        match ev {
            WorldEvent::LightUpdated(tile) => {
                self.apply_light_tile_state(&tile, commands, arena, light_volume);
                true
            }
            WorldEvent::LightUnloaded(coord) => {
                self.l0_skylight.remove(&coord);
                if let Some(lv) = light_volume {
                    lv.apply_light_unload(coord);
                }
                let lod = LodCoord::l0(coord);
                if let Some(enclosed) = self.installed.get(&lod).map(|c| c.enclosed_underground) {
                    let casts_shadow = self.resolve_chunk_casts_shadow(lod, enclosed);
                    self.sync_installed_chunk_shadow(lod, casts_shadow, commands, arena);
                }
                true
            }
            other => {
                self.apply_world_event(other);
                false
            }
        }
    }

    /// 接收单块光照更新：同步至 GPU 3D 环形光照体，并按物理天光有无原位切换已安装 L0 槽位阴影标记与 `NotShadowCaster`。
    pub(crate) fn apply_light_tile_state(
        &mut self,
        tile: &LightChunkUpdate,
        commands: &mut Commands,
        arena: Option<&SharedTerrainArena>,
        light_volume: Option<&mut LightVolumeState>,
    ) {
        self.l0_skylight.insert(tile.coord, tile.has_skylight);
        if let Some(lv) = light_volume {
            lv.apply_light_update(tile);
        }
        let lod = LodCoord::l0(tile.coord);
        let casts_shadow = chunk_casts_shadow(tile.has_skylight);
        self.sync_installed_chunk_shadow(lod, casts_shadow, commands, arena);
    }

    fn sync_installed_chunk_shadow(
        &mut self,
        lod: LodCoord,
        casts_shadow: bool,
        commands: &mut Commands,
        arena: Option<&SharedTerrainArena>,
    ) {
        if let Some(chunk) = self.installed.get_mut(&lod)
            && chunk.casts_shadow != casts_shadow
        {
            if casts_shadow {
                chunk.slot_gpu.flags |= TerrainSlotGpu::FLAG_CASTS_SHADOW;
            } else {
                chunk.slot_gpu.flags &= !TerrainSlotGpu::FLAG_CASTS_SHADOW;
            }
            if let Some(arena) = arena {
                arena.with_bridge(|b| b.update_slot(chunk.slot_id, chunk.slot_gpu));
            }
            let mut ent = commands.entity(chunk.entity);
            ent.insert(TerrainChunkDraw::from_alloc(
                chunk.slot_id,
                chunk.alloc,
                casts_shadow,
                true,
                chunk.slot_gpu.translation_scale.truncate(),
                chunk.slot_gpu.translation_scale.w,
                chunk.aabb,
            ));
            if casts_shadow {
                ent.remove::<NotShadowCaster>();
            } else {
                ent.insert(NotShadowCaster);
            }
            chunk.casts_shadow = casts_shadow;
        }
    }

    #[inline]
    pub(super) fn resolve_chunk_casts_shadow(
        &self,
        coord: LodCoord,
        enclosed_underground: bool,
    ) -> bool {
        let has_skylight = if coord.level == 0 {
            self.l0_skylight.get(&coord.coord).copied().unwrap_or(true)
        } else {
            !enclosed_underground
        };
        chunk_casts_shadow(has_skylight)
    }
}
