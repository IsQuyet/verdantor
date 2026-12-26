mod config;
mod edit_persist;
mod export;
mod lifecycle;
mod move_stage;
mod render_bridge;
mod report_model;
mod runner;
mod stats;
mod validity;

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use bevy::app::OnAppExitSystems;
use bevy::core_pipeline::prepass::DepthPrepass;
use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy::render::occlusion_culling::OcclusionCulling;
use bevy::render::pipelined_rendering::PipelinedRenderingPlugin;
use bevy::render::view::Msaa;
use bevy::render::{ExtractSchedule, RenderApp};
use bevy::window::{PrimaryWindow, WindowCloseRequested};
use bevy_framepace::FramepaceSettings;
use voxel::ChunkCoord;
use world::ContentRegistry;

use crate::diagnostics::{BenchActivity, DiagnosticStep, FrameDiagnostics, mark_main_update_end};
use crate::player::PlayerState;
use renderer::camera::{CameraState, ClientStep, FlyCamera, RenderScalePresenter, ViewConfig};
use renderer::light_volume::LightVolumeState;
use renderer::material::TerrainGlobals;
use renderer::pbr_atlas::PbrAtlasStats;
use renderer::world_sync::{
    SharedRenderTelemetry, StreamerHost, TerrainChunk, WorldSyncState,
    register_detailed_render_profiling,
};

#[cfg(test)]
pub use config::TerminationStatus;
pub use config::{
    BenchConfig, BenchOutcome, BenchStage, BenchSuite, RunnerIdentity,
    default_timeout_for_stages_with_durations, parse_bench_stages_cli,
};
#[cfg(test)]
use config::{
    EDIT_EXPECTED_BLOCK_OPS, EDIT_EXPECTED_SCULPT_OPS, EXPLORE_SEGMENT_COUNT,
    EXPLORE_SEGMENT_DISTANCE_M, EXPLORE_TARGET_DISTANCE_M, IN_PROCESS_COLD_LOAD_NOTE,
    IN_PROCESS_COLD_LOAD_SCOPE, IN_PROCESS_PERSIST_REOPEN_NOTE, IN_PROCESS_PERSIST_REOPEN_SCOPE,
    MAX_MOVING_LAPS, MIN_MOVING_SAMPLES, QUALITY_STANDARD_SINGLE_STRICT, ROOT_JITTER_CROSSINGS,
    ROOT_JITTER_HALF_SPAN_M, ROOT_JITTER_SPAN_M, WARMUP_DEFAULT_MIN_FRAMES,
    default_timeout_for_stages, stage_requires_world_reset,
};
pub(crate) use config::{STEADY_DEFAULT_SECS, WARMUP_DEFAULT_SECS};
use edit_persist::step_benchmark_edit;
#[cfg(test)]
pub(crate) use export::default_bench_output_dir;
#[cfg(test)]
use export::default_bench_output_dir_from;
use lifecycle::{handle_bench_early_exit, step_benchmark};
use move_stage::step_benchmark_move;
#[cfg(test)]
use move_stage::{
    advance_bench_flight, advance_root_jitter, bench_flight_forward, build_spatial_probe_points,
};
#[cfg(feature = "gpu-timing")]
use render_bridge::{
    ExtractedBenchGpuPhaseTag, extract_bench_gpu_phase_tag, record_bench_gpu_phase_tag,
};
#[cfg(test)]
use render_bridge::{
    ResolvedPresentMode, SurfacePresentModeKey, resolve_present_mode_from_supported,
};
use render_bridge::{SharedGpuAdapterDetails, collect_bench_adapter_details};
use report_model::BenchPhase;
#[cfg(test)]
use report_model::SamplePhase;
use runner::BenchRunner;
#[cfg(test)]
use stats::{
    DeliveryProbeTracker, ExploreSegmentTracker, encode_bench_gpu_phase_tag, ols_slope, summarize,
};

pub struct BenchPlugin {
    pub config: BenchConfig,
    pub content: Arc<ContentRegistry>,
    pub outcome: Arc<Mutex<Option<BenchOutcome>>>,
}

impl Plugin for BenchPlugin {
    fn build(&self, app: &mut App) {
        let mut cfg = self.config.clone();
        cfg.pipelined_rendering =
            cfg.pipelined_rendering && app.is_plugin_added::<PipelinedRenderingPlugin>();
        if let Some(telemetry) = app.world().get_resource::<SharedRenderTelemetry>() {
            telemetry.0.clock_epoch.get_or_init(Instant::now);
            telemetry.0.set_bench_inventory_active(true);
            telemetry.0.set_detailed_profiling_active(true);
        }
        if let Some(mut sync) = app.world_mut().get_resource_mut::<WorldSyncState>() {
            sync.set_detailed_profiling(true);
        }
        let adapter_shared = SharedGpuAdapterDetails::default();
        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            adapter_shared
                .0
                .has_render_app
                .store(true, Ordering::Release);
            register_detailed_render_profiling(render_app);
            render_app
                .insert_resource(adapter_shared.clone())
                .add_systems(ExtractSchedule, collect_bench_adapter_details);
            #[cfg(feature = "gpu-timing")]
            render_app
                .init_resource::<ExtractedBenchGpuPhaseTag>()
                .add_systems(ExtractSchedule, extract_bench_gpu_phase_tag)
                .add_systems(
                    bevy::render::renderer::RenderGraph,
                    record_bench_gpu_phase_tag
                        .after(bevy::render::renderer::RenderGraphSystems::Render)
                        .before(bevy::render::diagnostic::resolve_encoder),
                );
        }
        if !app
            .world()
            .contains_resource::<Messages<WindowCloseRequested>>()
        {
            app.add_message::<WindowCloseRequested>();
        }
        app.init_resource::<Assets<Mesh>>();
        if let Some(mut diag) = app.world_mut().get_resource_mut::<FrameDiagnostics>() {
            diag.set_bench_activity(BenchActivity::ColdLoad);
        }
        app.insert_resource(adapter_shared)
            .insert_resource(BenchRunner::new(
                cfg,
                Arc::clone(&self.content),
                Arc::clone(&self.outcome),
            ))
            .add_systems(Startup, sync_bench_initial_world_offset)
            .add_systems(First, mark_bench_frame_begin)
            .add_systems(
                Update,
                (
                    step_benchmark_move.in_set(ClientStep::Move),
                    step_benchmark_edit.in_set(ClientStep::Edit),
                    mark_main_update_end.after(ClientStep::Hud),
                ),
            )
            .add_systems(
                Last,
                (
                    step_benchmark,
                    handle_bench_early_exit.after(step_benchmark),
                )
                    .after(DiagnosticStep::RecordFrameEnd)
                    .before(OnAppExitSystems),
            );
    }
}

fn sync_bench_initial_world_offset(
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

fn mark_bench_frame_begin(mut runner: ResMut<BenchRunner>, telemetry: Res<SharedRenderTelemetry>) {
    if runner.phase == BenchPhase::Done || runner.finalized {
        return;
    }
    runner.frame_begin_ns = runner.current_monotonic_ns(&telemetry);
}

type CameraMetaQuery<'w, 's> = Single<
    'w,
    's,
    (
        &'static mut Transform,
        Option<&'static Projection>,
        Has<DepthPrepass>,
        Has<OcclusionCulling>,
        Option<&'static Msaa>,
    ),
    With<FlyCamera>,
>;

#[derive(SystemParam)]
struct BenchWorldEnv<'w, 's> {
    commands: Commands<'w, 's>,
    meshes: ResMut<'w, Assets<Mesh>>,
    sync: ResMut<'w, WorldSyncState>,
    streamer_host: Option<NonSendMut<'w, StreamerHost>>,
    cam_state: ResMut<'w, CameraState>,
    player: Option<ResMut<'w, PlayerState>>,
    light_volume: Option<ResMut<'w, LightVolumeState>>,
    terrain_globals: Option<ResMut<'w, TerrainGlobals>>,
    terrain_entities: Query<'w, 's, Entity, With<TerrainChunk>>,
}

#[derive(SystemParam)]
struct BenchAuditEnv<'w, 's> {
    telemetry: Res<'w, SharedRenderTelemetry>,
    adapter_details: Res<'w, SharedGpuAdapterDetails>,
    view_config: Res<'w, ViewConfig>,
    pbr_stats: Option<Res<'w, PbrAtlasStats>>,
    render_scale: Option<Res<'w, RenderScalePresenter>>,
    framepace: Option<Res<'w, FramepaceSettings>>,
    diag: Option<ResMut<'w, FrameDiagnostics>>,
    camera: CameraMetaQuery<'w, 's>,
    windows: Query<'w, 's, (Entity, &'static Window), With<PrimaryWindow>>,
}

#[cfg(test)]
mod tests;
