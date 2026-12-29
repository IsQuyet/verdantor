use std::sync::Arc;
use std::time::{Duration, Instant};

use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy::tasks::AsyncComputeTaskPool;
use bevy::window::PrimaryWindow;
use voxel::{ChunkCoord, LodCoord, MAX_LOD_LEVEL};
use world::VoxelWorld;

use crate::arena::{SharedTerrainArena, TerrainSlotGpu};
use crate::camera::{CameraState, FlyCamera, RenderScalePresenter, ViewConfig, should_rebase};
use crate::config::scaled_3d_size;
use crate::light_volume::LightVolumeState;
use crate::lighting::LightChunkUpdate;
use crate::lod_tree::{DEFAULT_FOV_Y_RAD, DEFAULT_SSE_VIEWPORT_HEIGHT_PX, LodViewParams};
use crate::material::TerrainGlobals;
use crate::mesh_pack::CHUNK_SIZE_METERS;
use crate::visual_streamer::{VisualEvent, VisualStreamer, VisualSwapBatch, visual_worker_threads};

use super::gpu_cache::{PendingInstallItem, chunk_casts_shadow, lod_dist_sq};
use super::pack_install::{PackDone, pack_with_tls};
use super::{
    ActiveVoxelWorld, SyncFrameProfile, SyncFrameProfileAccum, VisualHost, WorldSyncState,
};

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
            // 保留少量构网槽位给高优粗化与加急更新，避免背压 24 彻底锁死换挡。
            (interactive, interactive.min(2))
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

#[derive(SystemParam)]
pub(super) struct RebaseGlobals<'w> {
    terrain_globals: Option<ResMut<'w, TerrainGlobals>>,
    light_volume: Option<Res<'w, LightVolumeState>>,
    arena: Res<'w, SharedTerrainArena>,
}

pub(super) fn rebase_world_origin(
    visual_host: NonSend<VisualHost>,
    mut state: ResMut<CameraState>,
    mut camera: Single<&mut Transform, With<FlyCamera>>,
    mut globals: RebaseGlobals,
    mut sync: ResMut<WorldSyncState>,
) {
    if visual_host.streamer.is_none() {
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
    // O(1) 重基准：仅更新 Arena 帧统一参数中的浮动原点与 TAA 重基准位移，零实体与零槽位遍历。
    globals
        .arena
        .with_bridge(|b| b.record_rebase(next_anchor, shift));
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
    mut env: StreamingEnv,
    arena: Res<SharedTerrainArena>,
    voxel_world: NonSend<ActiveVoxelWorld>,
    mut visual_host: NonSendMut<VisualHost>,
    mut sync: ResMut<WorldSyncState>,
) {
    let VisualHost {
        streamer,
        pack_tx,
        pack_rx,
    } = &mut *visual_host;
    let (Some(world), Some(streamer)) = (voxel_world.0.as_ref(), streamer.as_mut()) else {
        while pack_rx.try_recv().is_ok() {}
        return;
    };

    arena.with_bridge(|b| b.set_anchor(env.camera_state.anchor));

    let frame_start = Instant::now();
    let profiling = sync.detailed_profiling;
    if profiling {
        sync.frame_profile_accum = SyncFrameProfileAccum::default();
    }
    let pack_backlog =
        sync.pending_pack.len() + sync.in_flight_pack.len() + sync.pending_install.len();
    let (gen_limit, mesh_limit) = streaming_in_flight_limits(
        visual_worker_threads(),
        sync.burst_load_budget,
        pack_backlog,
    );
    streamer.set_in_flight_limits(gen_limit, mesh_limit);

    let (cam_tf, cam_proj) = *env.camera;
    let focus = env.camera_state.chunk_coord(cam_tf.translation);
    let camera_pos = env.camera_state.world_meters_f32(cam_tf.translation);
    let fov_y_rad = match *cam_proj {
        Projection::Perspective(ref p) => p.fov,
        _ => DEFAULT_FOV_Y_RAD,
    };
    let viewport_height_px = match env.primary_window.single() {
        Ok(win) if win.physical_width() > 0 && win.physical_height() > 0 => {
            let phys_w = win.physical_width();
            let phys_h = win.physical_height();
            let (_, h3d) = env.render_scale.as_deref().map_or((phys_w, phys_h), |p| {
                scaled_3d_size((phys_w, phys_h), p.scale)
            });
            h3d as f32
        }
        _ => DEFAULT_SSE_VIEWPORT_HEIGHT_PX,
    };
    let view = LodViewParams {
        camera_pos,
        fov_y_rad,
        viewport_height_px,
        max_lod: env.view_config.lod_max.min(MAX_LOD_LEVEL),
        quality: env.view_config.lod_quality,
        root_radius: env.view_config.radius_chunks.max(0),
    };
    sync.sync_streamer_view_at(world, streamer, focus, view, Instant::now());
    let after_view = Instant::now();
    sync.last_stream_view_ms = after_view.duration_since(frame_start).as_secs_f32() * 1000.0;

    let mut events = std::mem::take(&mut sync.events);
    events.clear();
    let light_budget = if sync.burst_load_budget {
        Duration::MAX
    } else {
        let spent = after_view.duration_since(frame_start);
        INTERACTIVE_LIGHT_BUDGET
            .saturating_sub(spent)
            .max(INTERACTIVE_LIGHT_MIN_BUDGET)
    };
    streamer.poll_with_budget(world, light_budget, &mut events);
    sync.last_stats = streamer.stats();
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
        let is_light = sync.apply_stream_event(ev, Some(&arena), env.light_volume.as_deref_mut());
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
        sync.apply_pack_done(done, Some(&arena));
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

    sync.sweep_dead_gpu_lru(&arena);
    let after_lru_sweep = profiling.then(Instant::now);

    sync.install_ready_meshes(&arena, focus, frame_start);
    let after_install = Instant::now();
    sync.last_pack_install_ms = after_install.duration_since(after_poll).as_secs_f32() * 1000.0;

    if profiling {
        let pack_recv_dispatch_ms = after_pack_dispatch
            .map_or(0.0, |t| t.duration_since(after_poll).as_secs_f32() * 1000.0);
        let lru_sweep_ms = match (after_pack_dispatch, after_lru_sweep) {
            (Some(a), Some(b)) => b.duration_since(a).as_secs_f32() * 1000.0,
            _ => 0.0,
        };
        let install_ready_ms = after_lru_sweep.map_or(0.0, |t| {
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
            lru_sweep_ms,
            install_ready_ms,
            commit_swap_ms: acc.commit_swap_ns as f32 / 1_000_000.0,
            install_standalone_ms: acc.install_standalone_ns as f32 / 1_000_000.0,
            slot_deactivate_ms: acc.slot_deactivate_ns as f32 / 1_000_000.0,
            arena_free_ms: acc.arena_free_ns as f32 / 1_000_000.0,
            arena_upload_ms: acc.arena_upload_ns as f32 / 1_000_000.0,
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
            chunks_unloaded_immediate: acc.chunks_unloaded_immediate,
            pending_swaps_len: sync.pending_swaps.len() as u32,
            coord_to_swap_len: sync.coord_to_swap.len() as u32,
            gpu_lru_len: sync.gpu_lru.entries.len() as u32,
            superseded: sync.pending_swap_unloads as u32,
            pending_pack_len: sync.pending_pack.len() as u32,
            in_flight_pack_len: sync.in_flight_pack.len() as u32,
            pending_install_len: sync.pending_install.len() as u32,
        };
    }
}

impl WorldSyncState {
    pub(super) fn sync_streamer_view_at(
        &mut self,
        world: &VoxelWorld,
        streamer: &mut VisualStreamer,
        focus: ChunkCoord,
        mut view: LodViewParams,
        now: Instant,
    ) {
        if !view.camera_pos.iter().all(|v| v.is_finite()) {
            return;
        }
        if !view.fov_y_rad.is_finite() {
            view.fov_y_rad = DEFAULT_FOV_Y_RAD;
        }
        view.viewport_height_px = if view.viewport_height_px.is_finite() {
            view.viewport_height_px.max(1.0)
        } else {
            DEFAULT_SSE_VIEWPORT_HEIGHT_PX
        };

        // 投影、LOD 配置、纯 L0 跨块和瞬移立即生效。仅对普通位移合并节流。
        if let Some(prev) = self.last_view {
            let move_dist_sq = pos_dist_sq(prev.camera_pos, view.camera_pos);
            let immediate = self.last_lod_max != Some(view.max_lod)
                || self.last_lod_quality != Some(view.quality)
                || self.last_focus.is_none()
                || (view.max_lod == 0 && self.last_focus != Some(focus))
                || prev.root_radius != view.root_radius
                || prev.fov_y_rad != view.fov_y_rad
                || prev.viewport_height_px != view.viewport_height_px
                || move_dist_sq >= VIEW_SYNC_TELEPORT_DIST_SQ;
            let interval_elapsed = self
                .last_view_sync_at
                .is_none_or(|t| now.saturating_duration_since(t) >= VIEW_SYNC_MIN_INTERVAL);
            if !immediate && (move_dist_sq < VIEW_SYNC_MIN_MOVE_DIST_SQ || !interval_elapsed) {
                return;
            }
        }

        self.last_lod_max = Some(view.max_lod);
        self.last_lod_quality = Some(view.quality);
        self.last_focus = Some(focus);
        self.last_view = Some(view);
        self.last_view_sync_at = Some(now);
        streamer.update_view(world, view);
    }

    pub(super) fn apply_visual_event(
        &mut self,
        ev: VisualEvent,
        arena: Option<&SharedTerrainArena>,
    ) {
        let profiling = self.detailed_profiling;
        match ev {
            VisualEvent::MeshReady { coord, geometry } => {
                let ev_t0 = profiling.then(Instant::now);
                if self.has_overlapping_pending_swap_profiled(coord) {
                    self.apply_swap_batch(
                        VisualSwapBatch {
                            install: vec![(coord, geometry)],
                            unload: Vec::new(),
                        },
                        arena,
                    );
                    if let Some(t0) = ev_t0 {
                        self.frame_profile_accum.poll_swap_merge_ns = self
                            .frame_profile_accum
                            .poll_swap_merge_ns
                            .saturating_add(t0.elapsed().as_nanos() as u64);
                    }
                    return;
                }
                self.cancel_pending_pack(coord, arena);
                if geometry.is_empty() {
                    self.evict_gpu_lru_to_despawn(coord, arena);
                    self.retire_live_chunk(coord, arena);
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
                    for (_, old) in evicted {
                        self.free_retired_chunk(arena, old);
                    }
                    if let Some(chunk) = hit {
                        self.insert_pending_install(
                            coord,
                            PendingInstallItem::Restored(chunk),
                            arena,
                        );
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
            VisualEvent::MeshUnloaded(coord) => {
                let ev_t0 = profiling.then(Instant::now);
                if self.has_overlapping_pending_swap_profiled(coord) {
                    self.apply_swap_batch(
                        VisualSwapBatch {
                            install: Vec::new(),
                            unload: vec![coord],
                        },
                        arena,
                    );
                    if let Some(t0) = ev_t0 {
                        self.frame_profile_accum.poll_swap_merge_ns = self
                            .frame_profile_accum
                            .poll_swap_merge_ns
                            .saturating_add(t0.elapsed().as_nanos() as u64);
                    }
                    return;
                }
                self.cancel_pending_pack(coord, arena);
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
                    self.retire_to_cache_or_despawn(coord, chunk, arena);
                }
                if let Some(t0) = ev_t0 {
                    self.frame_profile_accum.poll_other_events_ns = self
                        .frame_profile_accum
                        .poll_other_events_ns
                        .saturating_add(t0.elapsed().as_nanos() as u64);
                }
            }
            VisualEvent::MeshSwap(batch) => {
                let swap_t0 = profiling.then(Instant::now);
                self.apply_swap_batch(batch, arena);
                if let Some(t0) = swap_t0 {
                    self.frame_profile_accum.poll_swap_merge_ns = self
                        .frame_profile_accum
                        .poll_swap_merge_ns
                        .saturating_add(t0.elapsed().as_nanos() as u64);
                }
            }
            VisualEvent::LightUpdated(tile) => {
                self.l0_skylight.insert(tile.coord, tile.has_skylight);
            }
            VisualEvent::LightUnloaded(coord) => {
                self.l0_skylight.remove(&coord);
            }
        }
    }

    /// 统一消费单条 `VisualStreamer` 流式事件（常规流式同步与编辑当帧加急通道共用同一套底层分发）。
    ///
    /// 返回该事件是否属于光照状态更新/卸载，供常规路径精准统计光照耗时。
    pub(super) fn apply_stream_event(
        &mut self,
        ev: VisualEvent,
        arena: Option<&SharedTerrainArena>,
        light_volume: Option<&mut LightVolumeState>,
    ) -> bool {
        match ev {
            VisualEvent::LightUpdated(tile) => {
                self.apply_light_tile_state(&tile, arena, light_volume);
                true
            }
            VisualEvent::LightUnloaded(coord) => {
                self.l0_skylight.remove(&coord);
                if let Some(lv) = light_volume {
                    lv.apply_light_unload(coord);
                }
                let lod = LodCoord::l0(coord);
                if let Some(enclosed) = self.installed.get(&lod).map(|c| c.enclosed_underground) {
                    let casts_shadow = self.resolve_chunk_casts_shadow(lod, enclosed);
                    self.sync_installed_chunk_shadow(lod, casts_shadow, arena);
                }
                true
            }
            other => {
                self.apply_visual_event(other, arena);
                false
            }
        }
    }

    /// 接收单块光照更新：同步至 GPU 3D 环形光照体，并按物理天光有无原位切换已安装 L0 槽位阴影标记。
    pub(crate) fn apply_light_tile_state(
        &mut self,
        tile: &LightChunkUpdate,
        arena: Option<&SharedTerrainArena>,
        light_volume: Option<&mut LightVolumeState>,
    ) {
        self.l0_skylight.insert(tile.coord, tile.has_skylight);
        if let Some(lv) = light_volume {
            lv.apply_light_update(tile);
        }
        let lod = LodCoord::l0(tile.coord);
        let casts_shadow = chunk_casts_shadow(tile.has_skylight);
        self.sync_installed_chunk_shadow(lod, casts_shadow, arena);
    }

    fn sync_installed_chunk_shadow(
        &mut self,
        lod: LodCoord,
        casts_shadow: bool,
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
