use std::any::TypeId;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use bevy::core_pipeline::core_3d::Opaque3d;
use bevy::ecs::system::SystemParam;
use bevy::pbr::Shadow;
use bevy::prelude::*;
use bevy::render::batching::gpu_preprocessing::{
    GpuPreprocessingMode, GpuPreprocessingSupport, IndirectParametersBuffers,
};
use bevy::render::mesh::RenderMesh;
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_phase::ViewBinnedRenderPhases;
use bevy::render::renderer::{RenderAdapterInfo, RenderDevice};
use bevy::render::{Extract, ExtractSchedule, Render, RenderApp, RenderSystems};
use mesher::SurfaceGeometry;
use voxel::ChunkCoord;
use world::{
    StreamerConfig, TerrainConfig, TerrainGenerator, WorldEvent, WorldStats, WorldStreamer,
};

use crate::camera::{CameraState, FlyCamera, ViewConfig, should_rebase};
use crate::material::{SharedTerrainMaterial, TerrainMaterial};
use crate::mesh_pack::{CHUNK_SIZE_METERS, MeshPackScratch, pack_terrain_mesh};

const INTERACTIVE_INSTALL_COUNT_BUDGET: usize = 6;
const INTERACTIVE_INSTALL_TIME_MS: f64 = 1.0;
const COLD_LOAD_INSTALL_BATCH: usize = 128;
const MAX_DESPAWNS_PER_FRAME: usize = 24;

#[derive(Component)]
pub struct TerrainChunk;

/// 渲染线程与主线程零锁共享的真实 GPU 批次与就绪统计。
#[derive(Default)]
pub struct RenderTelemetry {
    pub gpu_ready_meshes: AtomicUsize,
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
}

#[derive(Resource)]
pub struct WorldSyncState {
    events: Vec<WorldEvent>,
    pending_install: HashMap<ChunkCoord, Arc<SurfaceGeometry>>,
    pending_despawn: VecDeque<(Entity, Handle<Mesh>)>,
    installed: HashMap<ChunkCoord, InstalledChunk>,
    scratch: MeshPackScratch,
    pub last_focus: Option<ChunkCoord>,
    last_stats: WorldStats,
    streamer_idle: bool,
    pub total_input_vertices: usize,
    pub total_output_vertices: usize,
    pub total_triangles: usize,
    pub chunks_installed_total: u64,
    pub chunks_unloaded_total: u64,
    pub burst_load_budget: bool,
}

struct StreamerHost(WorldStreamer);

impl StreamerHost {
    fn new() -> Self {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        Self(WorldStreamer::new(generator, StreamerConfig::default()))
    }
}

impl WorldSyncState {
    pub fn new(burst_load_budget: bool) -> Self {
        Self {
            events: Vec::with_capacity(512),
            pending_install: HashMap::new(),
            pending_despawn: VecDeque::new(),
            installed: HashMap::new(),
            scratch: MeshPackScratch::default(),
            last_focus: None,
            last_stats: WorldStats {
                loaded_chunks: 0,
                uniform_chunks: 0,
                mixed_chunks: 0,
                pending_gen: 0,
                in_flight_gen: 0,
                pending_mesh: 0,
                in_flight_mesh: 0,
                total_chunk_bytes: 0,
                bytes_per_voxel: 0.0,
            },
            streamer_idle: false,
            total_input_vertices: 0,
            total_output_vertices: 0,
            total_triangles: 0,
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

    pub fn is_settled(&self) -> bool {
        self.streamer_idle && self.pending_install.is_empty() && self.pending_despawn.is_empty()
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
    let focus = env.camera_state.chunk_coord(env.camera.translation);
    if sync.last_focus != Some(focus) {
        sync.last_focus = Some(focus);
        streamer_host
            .0
            .update_focus(focus, env.view_config.radius_chunks);
    }

    let mut events = std::mem::take(&mut sync.events);
    events.clear();
    streamer_host.0.poll(&mut events);
    sync.last_stats = streamer_host.0.stats();
    sync.streamer_idle = streamer_host.0.is_idle();

    for ev in events.drain(..) {
        match ev {
            WorldEvent::MeshReady { coord, geometry } => {
                if geometry.is_empty() {
                    sync.pending_install.remove(&coord);
                    remove_installed_chunk(&mut sync, coord);
                } else {
                    sync.pending_install.insert(coord, geometry);
                }
            }
            WorldEvent::ChunkUnloaded(coord) => {
                sync.pending_install.remove(&coord);
                remove_installed_chunk(&mut sync, coord);
                sync.chunks_unloaded_total += 1;
            }
        }
    }
    sync.events = events;

    // 先释放已卸载旧网格，避免切换视距时短暂叠加显存占用。
    let despawn_limit = if sync.burst_load_budget {
        usize::MAX
    } else {
        MAX_DESPAWNS_PER_FRAME
    };
    for _ in 0..despawn_limit {
        let Some((entity, handle)) = sync.pending_despawn.pop_front() else {
            break;
        };
        commands.entity(entity).despawn();
        meshes.remove(&handle);
    }

    if sync.pending_install.is_empty() {
        return;
    }

    let mut candidates: Vec<(i128, ChunkCoord)> = sync
        .pending_install
        .keys()
        .copied()
        .map(|coord| (chunk_dist_sq(focus, coord), coord))
        .collect();
    candidates.sort_unstable_by_key(|&(dist, _)| dist);

    let max_count = if sync.burst_load_budget {
        COLD_LOAD_INSTALL_BATCH
    } else {
        INTERACTIVE_INSTALL_COUNT_BUDGET
    };
    let start = Instant::now();
    let mut installed_this_frame = 0_usize;

    for (_, coord) in candidates {
        if installed_this_frame >= max_count {
            break;
        }
        if !sync.burst_load_budget
            && installed_this_frame >= 2
            && start.elapsed().as_secs_f64() * 1000.0 >= INTERACTIVE_INSTALL_TIME_MS
        {
            break;
        }

        let Some(geometry) = sync.pending_install.remove(&coord) else {
            continue;
        };
        install_chunk_mesh(
            &mut commands,
            &mut meshes,
            &env.shared_mat,
            &mut sync,
            env.camera_state.anchor,
            coord,
            &geometry,
        );
        installed_this_frame += 1;
    }
}

fn install_chunk_mesh(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    shared_mat: &SharedTerrainMaterial,
    sync: &mut WorldSyncState,
    anchor: ChunkCoord,
    coord: ChunkCoord,
    geometry: &SurfaceGeometry,
) {
    let Some(packed) = pack_terrain_mesh(geometry, &mut sync.scratch) else {
        remove_installed_chunk(sync, coord);
        return;
    };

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
    sync.chunks_installed_total += 1;

    sync.installed.insert(
        coord,
        InstalledChunk {
            entity,
            mesh: handle,
            input_vertices: packed.stats.input_vertices,
            output_vertices: packed.stats.output_vertices,
            triangles: packed.stats.triangle_count,
        },
    );
}

fn remove_installed_chunk(sync: &mut WorldSyncState, coord: ChunkCoord) {
    if let Some(prev) = sync.installed.remove(&coord) {
        sync.total_input_vertices -= prev.input_vertices;
        sync.total_output_vertices -= prev.output_vertices;
        sync.total_triangles -= prev.triangles;
        sync.pending_despawn.push_back((prev.entity, prev.mesh));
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
                .contains(bevy::render::render_resource::WgpuFeatures::MULTI_DRAW_INDIRECT_COUNT),
            Ordering::Relaxed,
        );
    }

    let ready = extracted
        .0
        .iter()
        .filter(|id| render_meshes.get(**id).is_some())
        .count();
    telemetry.0.gpu_ready_meshes.store(ready, Ordering::Relaxed);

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
