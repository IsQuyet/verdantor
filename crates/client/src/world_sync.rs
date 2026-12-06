use std::any::TypeId;
use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use bevy::core_pipeline::core_3d::Opaque3d;
use bevy::ecs::system::SystemParam;
use bevy::pbr::Shadow;
use bevy::prelude::*;
use bevy::render::batching::gpu_preprocessing::{
    GpuPreprocessingMode, GpuPreprocessingSupport, IndirectParametersBuffers,
};
use bevy::render::mesh::{RenderMesh, RenderMeshBufferInfo};
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_phase::ViewBinnedRenderPhases;
use bevy::render::render_resource::{IndexFormat, WgpuFeatures};
use bevy::render::renderer::{RenderAdapterInfo, RenderDevice};
use bevy::render::{Extract, ExtractSchedule, Render, RenderApp, RenderSystems};
use bevy::tasks::AsyncComputeTaskPool;
use mesher::SurfaceGeometry;
use voxel::ChunkCoord;
use world::{
    StreamerConfig, TerrainConfig, TerrainGenerator, WorldEvent, WorldStats, WorldStreamer,
};

use crate::camera::{CameraState, FlyCamera, ViewConfig, should_rebase};
use crate::material::{SharedTerrainMaterial, TerrainMaterial};
use crate::mesh_pack::{CHUNK_SIZE_METERS, MeshPackScratch, PackedTerrainMesh, pack_terrain_mesh};

const INTERACTIVE_INSTALL_COUNT_BUDGET: usize = 4;
const INTERACTIVE_INSTALL_BYTES_BUDGET: usize = 640 * 1024;
const INTERACTIVE_DESPAWN_CAP: usize = 12;
const INTERACTIVE_DESPAWN_PRESSURE_CAP: usize = 24;
const INTERACTIVE_FRAME_BUDGET_MS: f64 = 1.2;
const INTERACTIVE_HARD_BUDGET_MS: f64 = 1.5;
const INTERACTIVE_MAX_IN_FLIGHT_PACK: usize = 6;
const INTERACTIVE_MAX_PENDING_INSTALL: usize = 24;
const COLD_LOAD_INSTALL_BATCH: usize = 128;
const COLD_LOAD_MAX_IN_FLIGHT_PACK: usize = 64;
const COLD_LOAD_IN_FLIGHT_GEN_MESH: usize = 128;

thread_local! {
    static PACK_SCRATCH: RefCell<MeshPackScratch> = RefCell::new(MeshPackScratch::default());
}

#[derive(Component)]
pub struct TerrainChunk;

/// 渲染线程与主线程零锁共享的真实 GPU 批次、几何缓冲字节与就绪统计。
#[derive(Default)]
pub struct RenderTelemetry {
    pub gpu_ready_meshes: AtomicUsize,
    pub gpu_geom_bytes: AtomicUsize,
    pub main_opaque_batches: AtomicUsize,
    pub main_opaque_bins: AtomicUsize,
    pub shadow_batches: AtomicUsize,
    pub shadow_views: AtomicUsize,
    pub preprocessing_mode: AtomicU8,
    pub multi_draw_indirect_count: AtomicBool,
    pub adapter_info: OnceLock<(String, String)>,
}

impl RenderTelemetry {
    pub fn snapshot(&self) -> RenderSnapshot {
        RenderSnapshot {
            gpu_ready_meshes: self.gpu_ready_meshes.load(Ordering::Relaxed),
            gpu_geom_bytes: self.gpu_geom_bytes.load(Ordering::Relaxed),
            main_opaque_batches: self.main_opaque_batches.load(Ordering::Relaxed),
            main_opaque_bins: self.main_opaque_bins.load(Ordering::Relaxed),
            shadow_batches: self.shadow_batches.load(Ordering::Relaxed),
            shadow_views: self.shadow_views.load(Ordering::Relaxed),
            preprocessing_mode: self.preprocessing_mode.load(Ordering::Relaxed),
            multi_draw_indirect_count: self.multi_draw_indirect_count.load(Ordering::Relaxed),
            adapter: self.adapter_info.get().cloned(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct RenderSnapshot {
    pub gpu_ready_meshes: usize,
    pub gpu_geom_bytes: usize,
    pub main_opaque_batches: usize,
    pub main_opaque_bins: usize,
    pub shadow_batches: usize,
    pub shadow_views: usize,
    pub preprocessing_mode: u8,
    pub multi_draw_indirect_count: bool,
    pub adapter: Option<(String, String)>,
}

#[derive(Resource, Clone)]
pub struct SharedRenderTelemetry(pub Arc<RenderTelemetry>);

#[derive(Resource, Default)]
struct ExtractedTerrainMeshes(Vec<AssetId<Mesh>>);

struct InstalledChunk {
    entity: Entity,
    mesh: Handle<Mesh>,
    input_vertices: usize,
    output_vertices: usize,
    triangles: usize,
    gpu_bytes: usize,
}

struct PendingDespawn {
    entity: Entity,
    mesh: Handle<Mesh>,
    gpu_bytes: usize,
}

struct PackDone {
    coord: ChunkCoord,
    ticket: u64,
    packed: Option<PackedTerrainMesh>,
}

#[derive(Resource)]
pub struct WorldSyncState {
    events: Vec<WorldEvent>,
    pending_pack: HashMap<ChunkCoord, Arc<SurfaceGeometry>>,
    pending_pack_bytes: usize,
    in_flight_pack: HashMap<ChunkCoord, u64>,
    next_pack_ticket: u64,
    pending_install: HashMap<ChunkCoord, PackedTerrainMesh>,
    pending_install_bytes: usize,
    pending_despawn: VecDeque<PendingDespawn>,
    pending_despawn_bytes: usize,
    installed: HashMap<ChunkCoord, InstalledChunk>,
    candidates: Vec<(i128, ChunkCoord)>,
    pub last_focus: Option<ChunkCoord>,
    last_stats: WorldStats,
    streamer_idle: bool,
    pub total_input_vertices: usize,
    pub total_output_vertices: usize,
    pub total_triangles: usize,
    pub total_installed_geom_bytes: usize,
    pub chunks_installed_total: u64,
    pub chunks_unloaded_total: u64,
    pub burst_load_budget: bool,
}

struct StreamerHost {
    streamer: WorldStreamer,
    pack_tx: Sender<PackDone>,
    pack_rx: Receiver<PackDone>,
}

impl StreamerHost {
    fn new() -> Self {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let (pack_tx, pack_rx) = mpsc::channel();
        Self {
            streamer: WorldStreamer::new(
                generator,
                StreamerConfig {
                    max_lod: 0,
                    ..StreamerConfig::default()
                },
            ),
            pack_tx,
            pack_rx,
        }
    }
}

impl WorldSyncState {
    pub fn new(burst_load_budget: bool) -> Self {
        Self {
            events: Vec::with_capacity(512),
            pending_pack: HashMap::new(),
            pending_pack_bytes: 0,
            in_flight_pack: HashMap::new(),
            next_pack_ticket: 0,
            pending_install: HashMap::new(),
            pending_install_bytes: 0,
            pending_despawn: VecDeque::new(),
            pending_despawn_bytes: 0,
            installed: HashMap::new(),
            candidates: Vec::with_capacity(512),
            last_focus: None,
            last_stats: WorldStats::default(),
            streamer_idle: false,
            total_input_vertices: 0,
            total_output_vertices: 0,
            total_triangles: 0,
            total_installed_geom_bytes: 0,
            chunks_installed_total: 0,
            chunks_unloaded_total: 0,
            burst_load_budget,
        }
    }

    pub fn stats(&self) -> WorldStats {
        self.last_stats
    }

    pub fn visible_mesh_count(&self) -> usize {
        self.installed.len()
    }

    pub fn cpu_mesh_cache_bytes(&self, gpu_geom_bytes: usize) -> usize {
        let active_resident = self.total_installed_geom_bytes + self.pending_despawn_bytes;
        self.pending_pack_bytes
            + self.pending_install_bytes
            + active_resident.saturating_sub(gpu_geom_bytes)
    }

    pub fn is_settled(&self) -> bool {
        self.streamer_idle
            && self.pending_pack.is_empty()
            && self.in_flight_pack.is_empty()
            && self.pending_install.is_empty()
            && self.pending_despawn.is_empty()
    }
}

pub struct WorldSyncPlugin {
    pub burst_load_budget: bool,
}

impl Plugin for WorldSyncPlugin {
    fn build(&self, app: &mut App) {
        let telemetry = Arc::new(RenderTelemetry::default());
        app.insert_resource(SharedRenderTelemetry(Arc::clone(&telemetry)))
            .insert_resource(WorldSyncState::new(self.burst_load_budget))
            .insert_non_send(StreamerHost::new())
            .add_systems(Update, (rebase_world_origin, drive_world_streaming).chain());

        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .insert_resource(SharedRenderTelemetry(telemetry))
                .init_resource::<ExtractedTerrainMeshes>()
                .add_systems(ExtractSchedule, extract_terrain_meshes)
                .add_systems(
                    Render,
                    collect_render_metrics.in_set(RenderSystems::PrepareBindGroups),
                );
        }
    }
}

fn rebase_world_origin(
    mut state: ResMut<CameraState>,
    mut camera: Single<&mut Transform, With<FlyCamera>>,
    mut chunks: Query<&mut Transform, (With<TerrainChunk>, Without<FlyCamera>)>,
    shared_mat: Res<SharedTerrainMaterial>,
    mut materials: ResMut<Assets<TerrainMaterial>>,
) {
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
    for mut transform in &mut chunks {
        transform.translation -= shift;
    }
    if let Some(mut mat) = materials.get_mut(&shared_mat.0) {
        mat.extension.uniform.world_offset = Vec4::new(
            next_anchor.x as f32 * CHUNK_SIZE_METERS,
            next_anchor.y as f32 * CHUNK_SIZE_METERS,
            next_anchor.z as f32 * CHUNK_SIZE_METERS,
            0.0,
        );
    }
}

#[derive(SystemParam)]
struct StreamingEnv<'w, 's> {
    camera_state: Res<'w, CameraState>,
    view_config: Res<'w, ViewConfig>,
    camera: Single<'w, 's, &'static Transform, With<FlyCamera>>,
    shared_mat: Res<'w, SharedTerrainMaterial>,
}

fn drive_world_streaming(
    mut commands: Commands,
    env: StreamingEnv,
    mut meshes: ResMut<Assets<Mesh>>,
    mut streamer_host: NonSendMut<StreamerHost>,
    mut sync: ResMut<WorldSyncState>,
) {
    let frame_start = Instant::now();
    let radius_u = env.view_config.radius_chunks.max(1) as usize;
    let interactive_gen = (radius_u * 2).clamp(12, 32);
    let interactive_mesh = (radius_u + 4).clamp(10, 16);
    let pack_backlog =
        sync.pending_pack.len() + sync.in_flight_pack.len() + sync.pending_install.len();
    let (gen_limit, mesh_limit) = if sync.burst_load_budget {
        (COLD_LOAD_IN_FLIGHT_GEN_MESH, COLD_LOAD_IN_FLIGHT_GEN_MESH)
    } else if pack_backlog >= INTERACTIVE_MAX_PENDING_INSTALL {
        (interactive_gen, 0)
    } else {
        (interactive_gen, interactive_mesh)
    };
    streamer_host
        .streamer
        .set_in_flight_limits(gen_limit, mesh_limit);

    let focus = env.camera_state.chunk_coord(env.camera.translation);
    if sync.last_focus != Some(focus) {
        sync.last_focus = Some(focus);
        streamer_host
            .streamer
            .update_focus(focus, env.view_config.radius_chunks);
    }

    let mut events = std::mem::take(&mut sync.events);
    events.clear();
    streamer_host.streamer.poll(&mut events);
    sync.last_stats = streamer_host.streamer.stats();
    sync.streamer_idle = streamer_host.streamer.is_idle();

    for ev in events.drain(..) {
        match ev {
            WorldEvent::MeshReady { coord, geometry } if coord.level == 0 => {
                let coord = coord.coord;
                cancel_pending_pack(&mut sync, coord);
                if geometry.is_empty() {
                    remove_installed_chunk(&mut sync, coord);
                } else {
                    sync.pending_pack_bytes += geometry.memory_bytes();
                    if let Some(prev) = sync.pending_pack.insert(coord, geometry) {
                        sync.pending_pack_bytes -= prev.memory_bytes();
                    }
                }
            }
            WorldEvent::MeshUnloaded(coord) if coord.level == 0 => {
                let coord = coord.coord;
                cancel_pending_pack(&mut sync, coord);
                remove_installed_chunk(&mut sync, coord);
                sync.chunks_unloaded_total += 1;
            }
            WorldEvent::MeshReady { .. } | WorldEvent::MeshUnloaded(_) => {}
        }
    }
    sync.events = events;

    while let Ok(done) = streamer_host.pack_rx.try_recv() {
        if sync.in_flight_pack.get(&done.coord) != Some(&done.ticket) {
            continue;
        }
        sync.in_flight_pack.remove(&done.coord);
        if let Some(packed) = done.packed {
            sync.pending_install_bytes += packed.stats.gpu_bytes;
            if let Some(prev) = sync.pending_install.insert(done.coord, packed) {
                sync.pending_install_bytes -= prev.stats.gpu_bytes;
            }
        } else {
            remove_installed_chunk(&mut sync, done.coord);
        }
    }

    let (max_in_flight_pack, max_pending_install) = if sync.burst_load_budget {
        (COLD_LOAD_MAX_IN_FLIGHT_PACK, usize::MAX)
    } else {
        (
            INTERACTIVE_MAX_IN_FLIGHT_PACK,
            INTERACTIVE_MAX_PENDING_INSTALL,
        )
    };
    let pack_headroom =
        max_pending_install.saturating_sub(sync.pending_install.len() + sync.in_flight_pack.len());
    let pack_slots = max_in_flight_pack
        .saturating_sub(sync.in_flight_pack.len())
        .min(pack_headroom);
    if pack_slots > 0 && !sync.pending_pack.is_empty() {
        let mut pack_candidates = std::mem::take(&mut sync.candidates);
        pack_candidates.clear();
        pack_candidates.extend(
            sync.pending_pack
                .keys()
                .copied()
                .map(|coord| (chunk_dist_sq(focus, coord), coord)),
        );
        if pack_candidates.len() > pack_slots {
            let nth = pack_slots - 1;
            pack_candidates.select_nth_unstable_by_key(nth, |&(dist, _)| dist);
            pack_candidates.truncate(pack_slots);
        }
        pack_candidates.sort_unstable_by_key(|&(dist, _)| dist);
        for &(_, coord) in &pack_candidates {
            let Some(geometry) = sync.pending_pack.remove(&coord) else {
                continue;
            };
            sync.pending_pack_bytes -= geometry.memory_bytes();
            sync.next_pack_ticket += 1;
            let ticket = sync.next_pack_ticket;
            sync.in_flight_pack.insert(coord, ticket);
            let tx = streamer_host.pack_tx.clone();
            AsyncComputeTaskPool::get()
                .spawn(async move {
                    let packed = PACK_SCRATCH.with(|cell| {
                        if let Ok(mut scratch) = cell.try_borrow_mut() {
                            pack_terrain_mesh(&geometry, &mut scratch)
                        } else {
                            let mut fallback = MeshPackScratch::default();
                            pack_terrain_mesh(&geometry, &mut fallback)
                        }
                    });
                    let _ = tx.send(PackDone {
                        coord,
                        ticket,
                        packed,
                    });
                })
                .detach();
        }
        pack_candidates.clear();
        sync.candidates = pack_candidates;
    }

    // 先分帧释放已卸载旧网格，让 GPU SlabAllocator 优先复用空闲槽位，同时严控主线程帧时间。
    let despawn_cap = if sync.burst_load_budget {
        usize::MAX
    } else if sync.pending_despawn.len() > 256 {
        INTERACTIVE_DESPAWN_PRESSURE_CAP
    } else {
        INTERACTIVE_DESPAWN_CAP
    };
    let mut despawned = 0_usize;
    while despawned < despawn_cap {
        if !sync.burst_load_budget
            && despawned >= 2
            && frame_start.elapsed().as_secs_f64() * 1000.0 >= INTERACTIVE_FRAME_BUDGET_MS
        {
            break;
        }
        let Some(old) = sync.pending_despawn.pop_front() else {
            break;
        };
        sync.pending_despawn_bytes -= old.gpu_bytes;
        commands.entity(old.entity).despawn();
        meshes.remove(&old.mesh);
        despawned += 1;
    }

    if sync.pending_install.is_empty() {
        return;
    }
    if !sync.burst_load_budget
        && frame_start.elapsed().as_secs_f64() * 1000.0 >= INTERACTIVE_HARD_BUDGET_MS
    {
        return;
    }

    let max_count = if sync.burst_load_budget {
        COLD_LOAD_INSTALL_BATCH
    } else {
        INTERACTIVE_INSTALL_COUNT_BUDGET
    };

    let mut candidates = std::mem::take(&mut sync.candidates);
    candidates.clear();
    candidates.extend(
        sync.pending_install
            .keys()
            .copied()
            .map(|coord| (chunk_dist_sq(focus, coord), coord)),
    );
    if candidates.len() > max_count {
        let nth = max_count - 1;
        candidates.select_nth_unstable_by_key(nth, |&(dist, _)| dist);
        candidates.truncate(max_count);
    }
    candidates.sort_unstable_by_key(|&(dist, _)| dist);

    let mut installed_this_frame = 0_usize;
    let mut installed_bytes = 0_usize;

    for &(_, coord) in &candidates {
        if installed_this_frame >= max_count {
            break;
        }
        if !sync.burst_load_budget
            && installed_this_frame >= 1
            && (installed_bytes >= INTERACTIVE_INSTALL_BYTES_BUDGET
                || frame_start.elapsed().as_secs_f64() * 1000.0 >= INTERACTIVE_FRAME_BUDGET_MS)
        {
            break;
        }

        let Some(packed) = sync.pending_install.remove(&coord) else {
            continue;
        };
        sync.pending_install_bytes -= packed.stats.gpu_bytes;
        installed_bytes += packed.stats.gpu_bytes;
        install_packed_mesh(
            &mut commands,
            &mut meshes,
            &env.shared_mat,
            &mut sync,
            env.camera_state.anchor,
            coord,
            packed,
        );
        installed_this_frame += 1;
    }
    candidates.clear();
    sync.candidates = candidates;
}

fn cancel_pending_pack(sync: &mut WorldSyncState, coord: ChunkCoord) {
    if let Some(prev_geom) = sync.pending_pack.remove(&coord) {
        sync.pending_pack_bytes -= prev_geom.memory_bytes();
    }
    sync.in_flight_pack.remove(&coord);
    if let Some(prev) = sync.pending_install.remove(&coord) {
        sync.pending_install_bytes -= prev.stats.gpu_bytes;
    }
}

fn install_packed_mesh(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    shared_mat: &SharedTerrainMaterial,
    sync: &mut WorldSyncState,
    anchor: ChunkCoord,
    coord: ChunkCoord,
    packed: PackedTerrainMesh,
) {
    remove_installed_chunk(sync, coord);

    let translation = Vec3::new(
        (coord.x - anchor.x) as f32 * CHUNK_SIZE_METERS,
        (coord.y - anchor.y) as f32 * CHUNK_SIZE_METERS,
        (coord.z - anchor.z) as f32 * CHUNK_SIZE_METERS,
    );
    let handle = meshes.add(packed.mesh);
    let entity = commands
        .spawn((
            TerrainChunk,
            Mesh3d(handle.clone()),
            MeshMaterial3d(shared_mat.0.clone()),
            packed.aabb,
            Transform::from_translation(translation),
        ))
        .id();

    sync.total_input_vertices += packed.stats.input_vertices;
    sync.total_output_vertices += packed.stats.output_vertices;
    sync.total_triangles += packed.stats.triangle_count;
    sync.total_installed_geom_bytes += packed.stats.gpu_bytes;
    sync.chunks_installed_total += 1;

    sync.installed.insert(
        coord,
        InstalledChunk {
            entity,
            mesh: handle,
            input_vertices: packed.stats.input_vertices,
            output_vertices: packed.stats.output_vertices,
            triangles: packed.stats.triangle_count,
            gpu_bytes: packed.stats.gpu_bytes,
        },
    );
}

fn remove_installed_chunk(sync: &mut WorldSyncState, coord: ChunkCoord) {
    if let Some(prev) = sync.installed.remove(&coord) {
        sync.total_input_vertices -= prev.input_vertices;
        sync.total_output_vertices -= prev.output_vertices;
        sync.total_triangles -= prev.triangles;
        sync.total_installed_geom_bytes -= prev.gpu_bytes;
        sync.pending_despawn_bytes += prev.gpu_bytes;
        sync.pending_despawn.push_back(PendingDespawn {
            entity: prev.entity,
            mesh: prev.mesh,
            gpu_bytes: prev.gpu_bytes,
        });
    }
}

#[inline]
fn chunk_dist_sq(a: ChunkCoord, b: ChunkCoord) -> i128 {
    let dx = i128::from(a.x) - i128::from(b.x);
    let dy = i128::from(a.y) - i128::from(b.y);
    let dz = i128::from(a.z) - i128::from(b.z);
    dx * dx + dy * dy + dz * dz
}

fn extract_terrain_meshes(
    query: Extract<Query<&Mesh3d, With<TerrainChunk>>>,
    mut extracted: ResMut<ExtractedTerrainMeshes>,
) {
    extracted.0.clear();
    extracted.0.extend(query.iter().map(|m| m.0.id()));
}

#[derive(SystemParam)]
struct RenderPhaseMetrics<'w> {
    opaque_phases: Option<Res<'w, ViewBinnedRenderPhases<Opaque3d>>>,
    shadow_phases: Option<Res<'w, ViewBinnedRenderPhases<Shadow>>>,
    indirect_buffers: Option<Res<'w, IndirectParametersBuffers>>,
    preprocessing: Option<Res<'w, GpuPreprocessingSupport>>,
    adapter_info: Option<Res<'w, RenderAdapterInfo>>,
    render_device: Option<Res<'w, RenderDevice>>,
}

fn collect_render_metrics(
    telemetry: Res<SharedRenderTelemetry>,
    extracted: Res<ExtractedTerrainMeshes>,
    render_meshes: Res<RenderAssets<RenderMesh>>,
    phases: RenderPhaseMetrics,
) {
    if let Some(info) = phases.adapter_info {
        telemetry
            .0
            .adapter_info
            .get_or_init(|| (info.name.clone(), format!("{:?}", info.backend)));
    }
    if let Some(support) = phases.preprocessing {
        let code = match support.max_supported_mode {
            GpuPreprocessingMode::None => 0,
            GpuPreprocessingMode::PreprocessingOnly => 1,
            GpuPreprocessingMode::Culling => 2,
        };
        telemetry
            .0
            .preprocessing_mode
            .store(code, Ordering::Relaxed);
    }
    if let Some(device) = phases.render_device {
        telemetry.0.multi_draw_indirect_count.store(
            device
                .features()
                .contains(WgpuFeatures::MULTI_DRAW_INDIRECT_COUNT),
            Ordering::Relaxed,
        );
    }

    let mut ready = 0_usize;
    let mut geom_bytes = 0_usize;
    for id in &extracted.0 {
        if let Some(mesh) = render_meshes.get(*id) {
            ready += 1;
            let vertex_bytes =
                mesh.vertex_count as usize * mesh.layout.0.layout().array_stride as usize;
            let index_bytes = match mesh.buffer_info {
                RenderMeshBufferInfo::Indexed {
                    count,
                    index_format,
                } => {
                    count as usize
                        * match index_format {
                            IndexFormat::Uint16 => 2,
                            IndexFormat::Uint32 => 4,
                        }
                }
                RenderMeshBufferInfo::NonIndexed => 0,
            };
            geom_bytes += vertex_bytes + index_bytes;
        }
    }
    telemetry.0.gpu_ready_meshes.store(ready, Ordering::Relaxed);
    telemetry
        .0
        .gpu_geom_bytes
        .store(geom_bytes, Ordering::Relaxed);

    if let Some(opaque_phases) = phases.opaque_phases {
        let mut batches = 0_usize;
        for phase in opaque_phases.values() {
            batches += phase.multidrawable_meshes.len()
                + phase.batchable_meshes.len()
                + phase
                    .unbatchable_meshes
                    .values()
                    .map(|u| u.entities.len())
                    .sum::<usize>();
        }
        telemetry
            .0
            .main_opaque_batches
            .store(batches, Ordering::Relaxed);
    }

    if let Some(indirect) = phases.indirect_buffers
        && let Some(opaque) = indirect.get(&TypeId::of::<Opaque3d>())
    {
        telemetry
            .0
            .main_opaque_bins
            .store(opaque.indexed.batch_count(), Ordering::Relaxed);
    }

    if let Some(shadow_phases) = phases.shadow_phases {
        let mut batches = 0_usize;
        for phase in shadow_phases.values() {
            batches += phase.multidrawable_meshes.len()
                + phase.batchable_meshes.len()
                + phase
                    .unbatchable_meshes
                    .values()
                    .map(|u| u.entities.len())
                    .sum::<usize>();
        }
        telemetry
            .0
            .shadow_views
            .store(shadow_phases.len(), Ordering::Relaxed);
        telemetry.0.shadow_batches.store(batches, Ordering::Relaxed);
    }
}
