use std::{
    path::PathBuf,
    sync::{Arc, mpsc},
    time::Instant,
};

use bevy::{
    ecs::system::SystemParam,
    prelude::*,
    render::{
        storage::ShaderBuffer,
        view::screenshot::{Screenshot, ScreenshotCaptured},
    },
    window::PrimaryWindow,
};
use render::{
    DisplayBudget, DisplayGroupId, DisplayShutdown, NaturalDisplay, NaturalScene, SceneAssets,
    SceneBudget, SceneStats, TerrainMaterial, TerrainResources,
};
use replica::{
    AdoptOutcome, ClientError, ClientSession, ClientSet, ConfirmedView, ConnectionStatus, GroupId,
    ViewChangeScope,
};
use space::{CHUNK_EDGE, CHUNK_LEVEL, ChunkKey, RegionId, SpaceError, VoxelBox};

use crate::{
    camera::{CameraFrame, FlyCamera},
    config::{MESHERS, Options, UPLOAD_BYTES, ViewDistance, window_title},
    diagnostics::{CpuStage, RunDiagnostics},
    error::DemandError,
    smoke::SmokeRun,
};

pub(crate) const GROUP: GroupId = GroupId(0);
const DISPLAY_GROUP: DisplayGroupId = DisplayGroupId(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, SystemSet)]
pub(crate) enum ClientWork {
    Navigate,
    Demand,
    Geometry,
    Upload,
    Exit,
}

pub(crate) struct ShutdownReport {
    pub shutdown: DisplayShutdown,
    pub fault: Option<String>,
    pub smoke_complete: bool,
    pub stats: Option<SceneStats>,
}

/// 运行时所有权随 App 结束移交池外等待方，Drop 不等待后台任务。
#[derive(Resource)]
pub(crate) struct ClientRuntime {
    display: Option<NaturalDisplay>,
    completion: mpsc::SyncSender<ShutdownReport>,
    fault: Option<String>,
    last_center: Option<ChunkKey>,
    interest_retry_pending: bool,
    pending_view: Option<(Arc<ConfirmedView>, ViewChangeScope)>,
    view_distance: ViewDistance,
    smoke: Option<SmokeRun>,
    smoke_image: Option<PathBuf>,
    diagnostics: Option<RunDiagnostics>,
    ready_nonempty: Option<usize>,
    capture_verified: bool,
    stats: Option<SceneStats>,
}
impl ClientRuntime {
    pub(crate) fn new(
        display: NaturalDisplay,
        options: &Options,
    ) -> (Self, mpsc::Receiver<ShutdownReport>) {
        if options.diagnostics {
            println!("M5_DIAG options={options:?}");
        }
        let (completion, receiver) = mpsc::sync_channel(1);
        (
            Self {
                display: Some(display),
                completion,
                fault: None,
                last_center: None,
                interest_retry_pending: false,
                pending_view: None,
                view_distance: options.view_distance,
                smoke: options
                    .smoke_frames
                    .map(|frames| SmokeRun::new(options.smoke_scenario, frames, options.mesher)),
                smoke_image: options.smoke_image.clone(),
                diagnostics: Some(RunDiagnostics::with_console(options.diagnostics)),
                ready_nonempty: None,
                capture_verified: false,
                stats: None,
            },
            receiver,
        )
    }

    pub(crate) fn display(&self) -> Option<&NaturalDisplay> {
        self.display.as_ref()
    }

    pub(crate) const fn view_distance(&self) -> ViewDistance {
        self.view_distance
    }

    pub(crate) fn diagnostics(&self) -> Option<&RunDiagnostics> {
        self.diagnostics.as_ref()
    }

    fn console_diagnostics(&self) -> bool {
        self.diagnostics
            .as_ref()
            .is_some_and(RunDiagnostics::console_enabled)
    }

    pub(crate) fn flow_snapshot(
        &self,
        session: &ClientSession,
        scene: Option<&NaturalScene>,
    ) -> Option<crate::developer_tools::FlowSnapshot> {
        let stats = self.display.as_ref()?.stats();
        let replica = session.replica(GROUP);
        let scene = scene.map(NaturalScene::stats);
        Some(crate::developer_tools::FlowSnapshot {
            requested_subscription: replica.map(|replica| replica.subscription().serial().get()),
            adopted_subscription: replica.and_then(|replica| {
                replica
                    .confirmed()
                    .at()
                    .map(|_| replica.confirmed().subscription().serial().get())
            }),
            center: self.last_center.map(ChunkKey::coords),
            requested_meters: self.view_distance.meters(),
            mesher: format!("{:?}", self.display.as_ref()?.mode()),
            display_targets: stats.targets,
            confirmed_chunks: replica.map_or(0, |replica| replica.confirmed().len()),
            staged_chunks: replica.map_or(0, |replica| replica.stats().staged_chunks),
            cpu_meshes: stats.meshes,
            scene_nonempty_groups: scene.map_or(0, |stats| stats.visible_meshes),
            in_flight: stats.in_flight,
            waiting: stats.waiting,
            blocked: stats.blocked,
            retired_groups: scene.map_or(0, |stats| stats.retired),
            pending_scene: scene.is_some_and(|stats| stats.pending),
            scene_blocked: scene.map_or(0, |stats| stats.blocked),
            totals: self
                .diagnostics
                .as_ref()
                .map_or_else(Default::default, RunDiagnostics::work_totals),
        })
    }

    pub(crate) fn smoke_active(&self) -> bool {
        self.smoke.is_some()
    }

    fn diagnostic_clock(&self) -> Option<Instant> {
        self.diagnostics.as_ref().map(|_| Instant::now())
    }

    fn record_cpu(&mut self, stage: CpuStage, started: Option<Instant>) {
        if let Some(started) = started
            && let Some(diagnostics) = &mut self.diagnostics
        {
            diagnostics.record(stage, started.elapsed());
        }
    }

    pub(crate) fn fail(&mut self, message: String) {
        if self.fault.is_none() {
            self.fault = Some(message);
        }
    }
}
impl Drop for ClientRuntime {
    fn drop(&mut self) {
        if let Some(diagnostics) = &mut self.diagnostics
            && let Err(error) = diagnostics.flush("shutdown")
        {
            self.fail(format!("运行诊断输出失败：{error}"));
        }
        if let Some(display) = self.display.take() {
            let report = ShutdownReport {
                shutdown: display.shutdown(),
                fault: self.fault.take(),
                smoke_complete: self
                    .smoke
                    .as_ref()
                    .is_none_or(|smoke| smoke.completed_frames() && self.capture_verified),
                stats: self.stats,
            };
            // 只移交一次，容量为一。等待方已放弃时只停止任务域，不在析构里等待。
            let _ = self.completion.try_send(report);
        }
    }
}

pub(crate) fn install(app: &mut App) {
    crate::input::install(app);
    let console = app
        .world()
        .resource::<ClientRuntime>()
        .console_diagnostics();
    crate::developer_tools::install_core(app, console);
    app.add_systems(
        First,
        begin_frame.after(crate::developer_tools::DiagnosticsSet::BeginFrame),
    );
    app.add_systems(
        Last,
        end_frame.in_set(crate::developer_tools::DiagnosticsSet::EndFrame),
    );
    app.add_systems(Update, scripted_navigation.in_set(ClientWork::Navigate));
    app.add_systems(
        Update,
        begin_receive
            .after(ClientWork::Navigate)
            .before(ClientSet::Receive),
    );
    app.add_systems(
        Update,
        end_receive
            .after(ClientSet::Receive)
            .before(ClientSet::Adopt),
    );
    app.configure_sets(
        Update,
        (
            ClientWork::Navigate,
            ClientSet::Receive,
            ClientSet::Adopt,
            ClientWork::Demand,
            ClientWork::Geometry,
            ClientWork::Upload,
            ClientSet::Send,
            ClientWork::Exit,
        )
            .chain(),
    );
    app.add_systems(Update, adopt.in_set(ClientSet::Adopt));
    app.add_systems(
        Update,
        (select_mesher, demand).chain().in_set(ClientWork::Demand),
    );
    app.add_systems(Update, geometry.in_set(ClientWork::Geometry));
    app.add_systems(Update, upload.in_set(ClientWork::Upload));
    app.add_systems(Update, monitor.in_set(ClientWork::Exit));
}

fn begin_frame(mut runtime: ResMut<'_, ClientRuntime>) {
    if let Some(diagnostics) = &mut runtime.diagnostics {
        diagnostics.begin_frame();
    }
}

fn end_frame(mut runtime: ResMut<'_, ClientRuntime>) {
    let changed = runtime
        .smoke
        .as_mut()
        .is_some_and(SmokeRun::take_phase_changed);
    if let Some(diagnostics) = &mut runtime.diagnostics
        && let Err(error) = diagnostics.end_frame(changed)
    {
        runtime.fail(format!("运行诊断输出失败：{error}"));
    }
}

fn begin_receive(mut runtime: ResMut<'_, ClientRuntime>) {
    if let Some(diagnostics) = &mut runtime.diagnostics {
        diagnostics.begin_receive();
    }
}

fn end_receive(session: Res<'_, ClientSession>, mut runtime: ResMut<'_, ClientRuntime>) {
    if let Some(diagnostics) = &mut runtime.diagnostics {
        diagnostics.end_receive();
        if let Some(replica) = session.into_inner().replica(GROUP) {
            diagnostics.replica_stats(replica.stats());
        }
    }
}

fn scripted_navigation(
    mut runtime: ResMut<'_, ClientRuntime>,
    mut frame: ResMut<'_, CameraFrame>,
    mut camera: Single<'_, '_, &mut Transform, With<FlyCamera>>,
) {
    if runtime.fault.is_some() {
        return;
    }
    let offset = runtime
        .smoke
        .as_mut()
        .and_then(|smoke| smoke.navigation_step(Instant::now()));
    if let Some(offset) = offset {
        let next = camera.translation + Vec3::from_array(offset);
        match crate::camera::rebase(frame.0, next) {
            Ok((new_frame, translation)) => {
                frame.0 = new_frame;
                camera.translation = translation;
            }
            Err(error) => runtime.fail(format!("冒烟飞行失败：{error}")),
        }
    }
}

fn adopt(mut session: ResMut<'_, ClientSession>, mut runtime: ResMut<'_, ClientRuntime>) {
    if runtime.fault.is_some() {
        return;
    }
    let started = runtime.diagnostic_clock();
    let mut adopted = 0_usize;
    let now = Instant::now();
    loop {
        let result = session.prepare(GROUP, now).and_then(|candidate| {
            candidate
                .map(|candidate| session.adopt(GROUP, candidate, now))
                .transpose()
        });
        match result {
            Ok(Some(AdoptOutcome::Applied(batch))) => {
                adopted = adopted.saturating_add(1);
                if runtime.console_diagnostics() {
                    info!(
                        "M5_TRACE confirmed_adopt subscription_serial={}",
                        batch.subscription().serial().get()
                    );
                }
            }
            Ok(Some(AdoptOutcome::Stale)) => {}
            Ok(None) => break,
            Err(error) => {
                // 连接层已经按故障性质重新同步或结束连接，终态由 monitor 统一处理。
                warn!("本次确认采用未完成：{error}");
                break;
            }
        }
    }
    runtime.record_cpu(CpuStage::Adopt, started);
    if let Some(diagnostics) = &mut runtime.diagnostics {
        let bytes = if adopted > 0 && diagnostics.console_enabled() {
            session.replica(GROUP).map(|replica| {
                replica
                    .confirmed()
                    .chunks()
                    .fold(0_usize, |total, snapshot| {
                        total.saturating_add(snapshot.data().data().memory_usage().total_bytes())
                    })
            })
        } else {
            None
        };
        diagnostics.adopted(adopted, bytes);
    }
}

fn select_mesher(
    keys: Res<'_, ButtonInput<KeyCode>>,
    policy: Res<'_, crate::input::GameInputPolicy>,
    mut runtime: ResMut<'_, ClientRuntime>,
    mut windows: Query<'_, '_, &mut Window, With<PrimaryWindow>>,
) {
    if runtime.fault.is_some() {
        return;
    }
    let keys = keys.into_inner();
    let policy = policy.into_inner();
    let mode = runtime.smoke.as_ref().map(SmokeRun::mode).or_else(|| {
        if !policy.shortcuts {
            return None;
        }
        MESHERS
            .iter()
            .find(|choice| keys.just_pressed(choice.key))
            .map(|choice| choice.mode)
    });
    let Some(mode) = mode else {
        return;
    };
    let Some(display) = runtime.display.as_mut() else {
        return;
    };
    let changed = display.mode() != mode;
    if let Err(error) = display.set_mode(mode) {
        runtime.fail(error.to_string());
        return;
    }
    if changed {
        runtime.ready_nonempty = None;
        for mut window in &mut windows {
            window.title = window_title(mode);
        }
        info!("自然显示模式切换为 {mode:?}");
    }
}

fn demand(
    mut session: ResMut<'_, ClientSession>,
    mut runtime: ResMut<'_, ClientRuntime>,
    frame: Res<'_, CameraFrame>,
    camera: Single<'_, '_, &Transform, With<FlyCamera>>,
) {
    if runtime.fault.is_some() {
        return;
    }
    if let Err(error) = update_targets(
        &mut session,
        &mut runtime,
        frame.into_inner().0,
        camera.into_inner().translation,
    ) {
        runtime.fail(error.to_string());
    }
}

fn update_targets(
    session: &mut ClientSession,
    runtime: &mut ClientRuntime,
    frame: space::Frame,
    translation: Vec3,
) -> Result<(), DemandError> {
    let center = crate::camera::world_chunk(frame, translation)?;
    let moved = runtime.last_center != Some(center);
    if moved || runtime.interest_retry_pending {
        let bounds = bounds(center, runtime.view_distance.radius() + 1)?;
        match session.request(GROUP, bounds, bounds, 0) {
            Ok(subscription) => {
                runtime.interest_retry_pending = false;
                if runtime.console_diagnostics() {
                    info!(
                        "M5_TRACE interest_requested subscription_serial={} center={:?}",
                        subscription.serial().get(),
                        center.coords(),
                    );
                }
            }
            Err(ClientError::AuditRetiring) => runtime.interest_retry_pending = true,
            Err(error) => return Err(error.into()),
        }
    }
    if let Some(changes) = session.take_changes(GROUP) {
        let (view, scope) = changes.into_parts();
        // 失败重试期间又到达新视图时，完整重查统一覆盖两轮尚未完成的义务。
        let scope = if runtime.pending_view.is_some() {
            ViewChangeScope::Reset
        } else {
            scope
        };
        runtime.pending_view = Some((view, scope));
        runtime.ready_nonempty = None;
    }
    if moved {
        let view = runtime
            .pending_view
            .as_ref()
            .map(|(view, _)| Arc::clone(view))
            .or_else(|| {
                session
                    .replica(GROUP)
                    .map(|replica| Arc::clone(replica.confirmed()))
            });
        let Some(view) = view else {
            return Ok(());
        };
        let targets = bounds(center, runtime.view_distance.radius())?
            .cover_at_level(CHUNK_LEVEL)?
            .map(ChunkKey::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let Some(display) = runtime.display.as_mut() else {
            return Ok(());
        };
        display.set_targets(DISPLAY_GROUP, center, &targets, view)?;
        runtime.last_center = Some(center);
        runtime.pending_view = None;
        runtime.ready_nonempty = None;
    } else if let Some((view, scope)) = &runtime.pending_view {
        let Some(display) = runtime.display.as_mut() else {
            return Ok(());
        };
        display.apply_view_changes(DISPLAY_GROUP, view, scope)?;
        runtime.pending_view = None;
    }
    Ok(())
}

fn geometry(mut runtime: ResMut<'_, ClientRuntime>) {
    if runtime.fault.is_some() {
        return;
    }
    let started = runtime.diagnostic_clock();
    let result = runtime.display.as_mut().map(|display| {
        display.advance(DisplayBudget {
            results: 8,
            requests: 4,
        })
    });
    runtime.record_cpu(CpuStage::MeshAdvance, started);
    match result {
        Some(Ok(progress)) => {
            let stats = runtime
                .console_diagnostics()
                .then(|| runtime.display.as_ref().map(NaturalDisplay::stats))
                .flatten();
            if let Some(diagnostics) = &mut runtime.diagnostics {
                diagnostics.mesh_progress(progress, stats);
            }
        }
        Some(Err(error)) => {
            if runtime.console_diagnostics() {
                println!("M5_DIAG failed_mesh_advance_partial_progress=unavailable");
            }
            runtime.fail(error.to_string());
        }
        None => {}
    }
}

#[derive(SystemParam)]
struct UploadAssets<'w> {
    meshes: ResMut<'w, Assets<Mesh>>,
    materials: ResMut<'w, Assets<TerrainMaterial>>,
    buffers: ResMut<'w, Assets<ShaderBuffer>>,
    images: ResMut<'w, Assets<Image>>,
}

fn upload(
    mut commands: Commands<'_, '_>,
    mut runtime: ResMut<'_, ClientRuntime>,
    frame: Res<'_, CameraFrame>,
    mut scene: ResMut<'_, NaturalScene>,
    resources: Option<ResMut<'_, TerrainResources>>,
    mut assets: UploadAssets<'_>,
) {
    if runtime.fault.is_some() {
        return;
    }
    let Some(mut resources) = resources else {
        runtime.fail("内容 GPU 资源没有完成初始化".to_owned());
        return;
    };
    let started = runtime.diagnostic_clock();
    let result = runtime.display.as_ref().map(|display| {
        scene.advance(
            display,
            frame.into_inner().0,
            &mut SceneAssets {
                meshes: &mut assets.meshes,
                materials: &mut assets.materials,
                buffers: &mut assets.buffers,
                images: &mut assets.images,
            },
            &mut resources,
            &mut commands,
            SceneBudget {
                updates: 4,
                upload_bytes: UPLOAD_BYTES,
                removals: 8,
            },
        )
    });
    runtime.record_cpu(CpuStage::SceneAdvance, started);
    let stats = scene.stats();
    runtime.stats = Some(stats);
    match result {
        Some(Ok(progress)) => {
            if let Some(diagnostics) = &mut runtime.diagnostics {
                diagnostics.scene_progress(progress, stats, resources.asset_bytes());
            }
        }
        Some(Err(error)) => {
            if runtime.console_diagnostics() {
                println!("M5_DIAG failed_scene_advance_partial_progress=unavailable");
            }
            runtime.fail(error.to_string());
        }
        None => {}
    }
}

fn monitor(
    mut commands: Commands<'_, '_>,
    keys: Res<'_, ButtonInput<KeyCode>>,
    policy: Res<'_, crate::input::GameInputPolicy>,
    session: Res<'_, ClientSession>,
    mut runtime: ResMut<'_, ClientRuntime>,
    mut exit: MessageWriter<'_, AppExit>,
) {
    let session = session.into_inner();
    let policy = policy.into_inner();
    if policy.window_focused() && keys.into_inner().just_pressed(KeyCode::Escape) {
        exit.write(AppExit::Success);
        return;
    }
    if session.status() != ConnectionStatus::Online {
        runtime.fail(format!("客户端连接结束：{:?}", session.status()));
    }
    if runtime.smoke.is_some() && runtime.fault.is_none() {
        let ready = match smoke_ready(&mut runtime, session) {
            Ok(ready) => ready,
            Err(error) => {
                runtime.fail(error.to_string());
                false
            }
        };
        let result = runtime
            .smoke
            .as_mut()
            .map(|smoke| smoke.advance(ready, Instant::now()));
        match result {
            Some(Ok(true)) => {
                println!(
                    "M5_SMOKE full_range_ready=true requested_meters={} display_chunks={} input_chunks={} scene={:?}",
                    runtime.view_distance.meters(),
                    runtime.view_distance.display_chunks(),
                    runtime.view_distance.input_chunks(),
                    runtime.stats,
                );
                commands
                    .spawn(Screenshot::primary_window())
                    .observe(verify_capture);
            }
            Some(Err(error)) => {
                let display = runtime.display.as_ref().map(NaturalDisplay::stats);
                let message = format!("{error}，display={display:?}，scene={:?}", runtime.stats);
                runtime.fail(message);
            }
            _ => {}
        }
    }
    if runtime.fault.is_some() {
        exit.write(AppExit::error());
    }
}

fn smoke_ready(runtime: &mut ClientRuntime, session: &ClientSession) -> Result<bool, SpaceError> {
    let Some(replica) = session.replica(GROUP) else {
        return Ok(false);
    };
    if replica.confirmed().len() != runtime.view_distance.input_chunks() {
        return Ok(false);
    }
    let Some(display) = &runtime.display else {
        return Ok(false);
    };
    let cpu = display.stats();
    if cpu.targets != runtime.view_distance.display_chunks()
        || cpu.meshes != cpu.targets
        || cpu.in_flight != 0
        || cpu.waiting != 0
        || cpu.blocked != 0
    {
        return Ok(false);
    }
    let expected = if let Some(count) = runtime.ready_nonempty {
        count
    } else {
        let Some(center) = runtime.last_center else {
            return Ok(false);
        };
        let mut count = 0;
        for region in bounds(center, runtime.view_distance.radius())?.cover_at_level(CHUNK_LEVEL)? {
            let key = ChunkKey::try_from(region)?;
            let voxel::Lookup::Known(record) = display.displayed(key) else {
                return Ok(false);
            };
            if !record
                .sources()
                .matches(|key| replica.confirmed().snapshot(key))
            {
                return Ok(false);
            }
            let natural_empty = match record.mesh().as_ref() {
                render::DisplayMesh::Surface(surface) => surface.geometry().indices().is_empty(),
                render::DisplayMesh::RawCubes(raw) => raw.geometry().indices().is_empty(),
            };
            if !natural_empty || !record.blocks().quads().is_empty() {
                count += 1;
            }
        }
        runtime.ready_nonempty = Some(count);
        count
    };
    Ok(runtime.stats.is_some_and(|scene| {
        scene.visible_meshes == expected
            && scene.meshes == expected
            && scene.retired == 0
            && !scene.pending
            && scene.blocked == 0
    }))
}

#[expect(clippy::needless_pass_by_value, reason = "Bevy 观察者按值注入 On 参数")]
fn verify_capture(
    captured: On<'_, '_, ScreenshotCaptured>,
    mut runtime: ResMut<'_, ClientRuntime>,
    mut exit: MessageWriter<'_, AppExit>,
) {
    if runtime.fault.is_some() {
        exit.write(AppExit::error());
        return;
    }
    match capture_contrast(&captured.image) {
        Ok(contrast) if contrast > 96 => {
            let saved = runtime
                .smoke_image
                .as_ref()
                .map(|path| crate::capture::save_png(&captured.image, path))
                .transpose();
            match saved {
                Ok(_) => {
                    runtime.capture_verified = true;
                    info!(
                        "图形冒烟 GPU 回读通过：{}×{}，RGB 和跨度 {contrast}，不是单色空窗口，PNG 输出 {:?}",
                        captured.image.width(),
                        captured.image.height(),
                        runtime.smoke_image,
                    );
                    exit.write(AppExit::Success);
                }
                Err(error) => runtime.fail(error.to_string()),
            }
        }
        Ok(contrast) => runtime.fail(format!(
            "GPU 截图没有足够的场景对比，RGB 和跨度只有 {contrast}"
        )),
        Err(error) => runtime.fail(error),
    }
    if runtime.fault.is_some() {
        exit.write(AppExit::error());
    }
}

fn capture_contrast(image: &Image) -> Result<u16, String> {
    let pixels = image
        .clone()
        .try_into_dynamic()
        .map_err(|error| format!("GPU 截图不能转换为像素：{error}"))?
        .into_rgb8();
    let (min, max) = pixels
        .pixels()
        .map(|pixel| pixel.0.into_iter().map(u16::from).sum::<u16>())
        .fold((765_u16, 0_u16), |(min, max), value| {
            (min.min(value), max.max(value))
        });
    max.checked_sub(min)
        .ok_or_else(|| "GPU 截图没有像素".to_owned())
}

fn bounds(center: ChunkKey, radius: usize) -> Result<VoxelBox, SpaceError> {
    let radius = i64::try_from(radius).map_err(|_| SpaceError::CoordinateOverflow)?;
    let low = i64::MIN.div_euclid(CHUNK_EDGE);
    let high = i64::MAX.div_euclid(CHUNK_EDGE);
    let min = ChunkKey::new(
        center.space(),
        center
            .coords()
            .map(|coord| coord.saturating_sub(radius).max(low)),
    )?;
    let max = ChunkKey::new(
        center.space(),
        center
            .coords()
            .map(|coord| coord.saturating_add(radius).min(high)),
    )?;
    VoxelBox::new(min.origin(), RegionId::from(max).max_inclusive())
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::{
        asset::RenderAssetUsages,
        render::render_resource::{Extent3d, TextureDimension, TextureFormat},
    };
    use space::{SpaceId, WorldPos};

    fn demand_state(max_targets: usize) -> (ClientSession, ClientRuntime, net::LocalServer) {
        use replica::{ClientLimits, ReplicaLimits};
        use std::{num::NonZeroUsize, time::Duration};
        use world_state::{RunEpoch, WorldId, WorldRun};

        let count = |value| NonZeroUsize::new(value).unwrap();
        let threads = crate::config::ThreadBudget::from_parallelism(
            std::thread::available_parallelism().unwrap(),
        );
        bevy::app::TaskPoolOptions::with_num_threads(threads.bevy).create_default_pools();
        let run = WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: RunEpoch::FIRST,
        };
        let queues = net::QueueLimits {
            messages: count(16),
            bytes: count(1_000_000),
        };
        let (transport, server) = net::local_connection(net::LocalLimits {
            requests: queues,
            control: queues,
            chunks: queues,
        });
        let replica = ReplicaLimits {
            pending_batches: count(8),
            chunks_per_batch: count(128),
            staged_chunks: count(128),
            staged_bytes: count(1_000_000),
            rebuild_bytes: count(1_000_000),
            confirmed_chunks: count(128),
            confirmed_bytes: count(1_000_000),
            max_wait: Duration::from_secs(5),
        };
        let session = ClientSession::new(
            run,
            Arc::new(content::compile(&[]).unwrap()),
            net::SessionId::new(uuid::Uuid::from_u128(2)),
            ClientLimits {
                audit: replica::ClientAuditLimits::for_replica(replica).unwrap(),
                groups: count(1),
                pending_facts: count(8),
                pending_fact_bytes: count(1_000_000),
                receive: net::ReceiveLimits {
                    owned_bytes: count(128 * 1024 * 1024),
                    construction_extra_bytes: 0,
                },
                receive_control: count(8),
                receive_chunks: count(8),
                send_control: count(8),
                resync_attempts: count(2),
                replica,
            },
            transport,
        )
        .unwrap();
        let display = NaturalDisplay::new(
            run,
            Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .build()
                    .unwrap(),
            ),
            render::DisplayLimits {
                max_targets: count(max_targets),
                max_in_flight: count(1),
                max_input_bytes: count(1_000_000),
                max_build_bytes: count(1_000_000),
                max_meshes: count(128),
                max_mesh_bytes: count(1_000_000),
            },
        );
        let mut options = Options::parse([]).unwrap().unwrap();
        options.view_distance = ViewDistance::new(16.0).unwrap();
        let (runtime, _completed) = ClientRuntime::new(display, &options);
        (session, runtime, server)
    }

    // 显示更新拒绝后已取走的 Reset 保存在应用层，成功重试才完成交接。
    #[test]
    fn rejected_display_update_preserves_handoff_until_successful_retry() {
        let (mut session, mut runtime, _server) = demand_state(1);
        let center = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let frame = space::Frame::from(center);
        assert!(update_targets(&mut session, &mut runtime, frame, Vec3::ZERO).is_err());
        assert!(session.take_changes(GROUP).is_none());
        assert!(matches!(
            runtime.pending_view,
            Some((_, ViewChangeScope::Reset))
        ));
        assert_eq!(runtime.last_center, None);
        let (_, mut replacement, _replacement_server) = demand_state(128);
        runtime.display = replacement.display.take();
        update_targets(&mut session, &mut runtime, frame, Vec3::ZERO).unwrap();
        assert!(runtime.pending_view.is_none());
        assert_eq!(runtime.last_center, Some(center));
        assert_eq!(runtime.display().unwrap().stats().targets, 27);
        update_targets(&mut session, &mut runtime, frame, Vec3::ZERO).unwrap();
        assert!(runtime.pending_view.is_none());
    }

    // 已建立组的增量交接失败后保留义务；移动与空通知也继续使用当前确认图。
    #[test]
    fn incremental_failure_retries_and_movement_without_changes_rebinds_current_view() {
        let (mut session, mut runtime, _server) = demand_state(128);
        let center = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let frame = space::Frame::from(center);
        update_targets(&mut session, &mut runtime, frame, Vec3::ZERO).unwrap();
        let view = Arc::clone(session.replica(GROUP).unwrap().confirmed());
        runtime.pending_view = Some((
            Arc::clone(&view),
            ViewChangeScope::Keys(std::collections::HashSet::new()),
        ));
        runtime
            .display
            .as_mut()
            .unwrap()
            .remove_group(DISPLAY_GROUP)
            .unwrap();
        assert!(update_targets(&mut session, &mut runtime, frame, Vec3::ZERO).is_err());
        assert!(runtime.pending_view.is_some());
        let keys = bounds(center, runtime.view_distance.radius())
            .unwrap()
            .cover_at_level(CHUNK_LEVEL)
            .unwrap()
            .map(|region| ChunkKey::try_from(region).unwrap())
            .collect::<Vec<_>>();
        runtime
            .display
            .as_mut()
            .unwrap()
            .set_targets(DISPLAY_GROUP, center, &keys, Arc::clone(&view))
            .unwrap();
        update_targets(&mut session, &mut runtime, frame, Vec3::ZERO).unwrap();
        assert!(runtime.pending_view.is_none());
        assert!(session.take_changes(GROUP).is_none());
        let moved = Vec3::new(16.0, 0.0, 0.0);
        let next_center = crate::camera::world_chunk(frame, moved).unwrap();
        update_targets(&mut session, &mut runtime, frame, moved).unwrap();
        assert_eq!(runtime.last_center, Some(next_center));
        assert!(runtime.pending_view.is_none());
        assert_eq!(runtime.display().unwrap().stats().targets, 27);
    }

    // 显示所有者暂缺时保留交接，期间的新变化统一升级为对最新视图的 Reset。
    #[test]
    fn absent_display_and_new_adoption_preserve_latest_reset_obligation() {
        use net::{BatchChange, BatchId, BatchManifest, ServerControl, ServerTransport};
        use std::num::NonZeroU64;
        use world_state::CommitPoint;

        let (mut session, mut runtime, mut server) = demand_state(128);
        let display = runtime.display.take();
        let center = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let frame = space::Frame::from(center);
        update_targets(&mut session, &mut runtime, frame, Vec3::ZERO).unwrap();
        assert!(runtime.pending_view.is_some());
        let subscription = session.replica(GROUP).unwrap().subscription();
        let old = Arc::clone(session.replica(GROUP).unwrap().confirmed());
        let at = CommitPoint::baseline(session.replica(GROUP).unwrap().run_id());
        let mut app = App::new();
        replica::install_client(&mut app, session).unwrap();
        app.update();
        server
            .try_send_control(ServerControl::Manifest(
                BatchManifest::new(
                    BatchId::new(subscription, NonZeroU64::MIN),
                    BatchChange::Snapshot { at },
                    Vec::new(),
                )
                .unwrap(),
            ))
            .unwrap();
        app.update();
        let mut session = app.world_mut().resource_mut::<ClientSession>();
        let now = Instant::now();
        let candidate = session.prepare(GROUP, now).unwrap().unwrap();
        session.adopt(GROUP, candidate, now).unwrap();
        update_targets(&mut session, &mut runtime, frame, Vec3::ZERO).unwrap();
        let (latest, scope) = runtime.pending_view.as_ref().unwrap();
        assert!(matches!(scope, ViewChangeScope::Reset));
        assert_eq!(latest.at(), Some(at));
        assert!(!Arc::ptr_eq(latest, &old));
        assert!(Arc::ptr_eq(
            latest,
            session.replica(GROUP).unwrap().confirmed()
        ));
        runtime.display = display;
        let moved = Vec3::new(16.0, 0.0, 0.0);
        let next_center = crate::camera::world_chunk(frame, moved).unwrap();
        update_targets(&mut session, &mut runtime, frame, moved).unwrap();
        assert!(runtime.pending_view.is_none());
        assert_eq!(runtime.last_center, Some(next_center));
    }

    fn receive_limits() -> net::ReceiveLimits {
        net::ReceiveLimits {
            owned_bytes: std::num::NonZeroUsize::new(128 * 1024 * 1024).unwrap(),
            construction_extra_bytes: 0,
        }
    }

    fn confirmed_demand_state() -> (
        App,
        ClientRuntime,
        net::LocalServer,
        space::Frame,
        net::HoldingBoundary,
    ) {
        use net::{BatchChange, BatchId, BatchManifest, ServerControl, ServerTransport};
        use std::num::NonZeroU64;

        let (mut session, mut runtime, mut server) = demand_state(128);
        let center = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let frame = space::Frame::from(center);
        update_targets(&mut session, &mut runtime, frame, Vec3::ZERO).unwrap();
        let subscription = session.replica(GROUP).unwrap().subscription();
        let at = world_state::CommitPoint::baseline(session.replica(GROUP).unwrap().run_id());
        let mut app = App::new();
        replica::install_client(&mut app, session).unwrap();
        app.update();
        server.try_receive(receive_limits()).unwrap();
        let batch = BatchId::new(subscription, NonZeroU64::MIN);
        server
            .try_send_control(ServerControl::Manifest(
                BatchManifest::new(batch, BatchChange::Snapshot { at }, Vec::new()).unwrap(),
            ))
            .unwrap();
        app.update();
        {
            let mut session = app.world_mut().resource_mut::<ClientSession>();
            let candidate = session.prepare(GROUP, Instant::now()).unwrap().unwrap();
            session.adopt(GROUP, candidate, Instant::now()).unwrap();
            update_targets(&mut session, &mut runtime, frame, Vec3::ZERO).unwrap();
        }
        app.update();
        server.try_receive(receive_limits()).unwrap();
        (
            app,
            runtime,
            server,
            frame,
            net::HoldingBoundary::new(batch, at),
        )
    }

    // 正式需求系统在审计退役时暂缓且继续发送，回到原中心仍保留新生命周期重试。
    #[test]
    fn demand_retries_audit_retirement_after_returning_to_the_old_center() {
        use net::{
            AuditEnd, AuditId, AuditOutcome, AuditStop, ClientControl, ServerControl,
            ServerTransport,
        };
        use std::num::NonZeroU64;

        let (mut app, runtime, mut server, frame, boundary) = confirmed_demand_state();
        let subscription = boundary.batch().subscription();
        let center = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let round = AuditId::new(subscription, NonZeroU64::MIN);
        server
            .try_send_control(ServerControl::AuditBegin { round, boundary })
            .unwrap();
        app.update();
        server.try_receive(receive_limits()).unwrap();
        app.world_mut()
            .resource_mut::<ClientSession>()
            .cancel(GROUP);
        app.insert_resource(runtime);
        app.insert_resource(CameraFrame(frame));
        let camera = app
            .world_mut()
            .spawn((
                FlyCamera,
                Transform::from_translation(Vec3::new(32.0, 0.0, 0.0)),
            ))
            .id();
        app.add_systems(
            Update,
            demand.after(ClientSet::Adopt).before(ClientSet::Send),
        );
        app.update();
        assert!(app.world().resource::<ClientRuntime>().fault.is_none());
        assert!(
            app.world()
                .resource::<ClientRuntime>()
                .interest_retry_pending
        );
        assert_eq!(
            server.try_receive(receive_limits()).unwrap(),
            ClientControl::AuditEnded {
                round,
                end: AuditEnd::Stopped(AuditStop::Cancelled)
            }
        );
        app.world_mut()
            .get_mut::<Transform>(camera)
            .unwrap()
            .translation = Vec3::ZERO;
        app.update();
        assert_eq!(
            app.world().resource::<ClientRuntime>().last_center,
            Some(center)
        );
        assert!(
            app.world()
                .resource::<ClientRuntime>()
                .interest_retry_pending
        );
        server
            .try_send_control(ServerControl::AuditClosed {
                round,
                outcome: AuditOutcome::Aborted(AuditStop::Cancelled),
            })
            .unwrap();
        app.update();
        assert_eq!(
            server.try_receive(receive_limits()).unwrap(),
            ClientControl::Cancel(subscription)
        );
        app.update();
        let ClientControl::Subscribe {
            subscription: next, ..
        } = server.try_receive(receive_limits()).unwrap()
        else {
            panic!("重试的新订阅");
        };
        assert_ne!(next, subscription);
        let runtime = app.world().resource::<ClientRuntime>();
        assert!(!runtime.interest_retry_pending);
        assert!(runtime.fault.is_none());
    }

    fn image(pixels: [[u8; 4]; 2]) -> Image {
        Image::new(
            Extent3d {
                width: 2,
                height: 1,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            pixels.into_iter().flatten().collect(),
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::MAIN_WORLD,
        )
    }

    // 只装配真实结果观察者与关闭所有权，不启动 Winit 或创建 GPU 设备。
    fn capture_app(path: Option<PathBuf>) -> (App, Entity, mpsc::Receiver<ShutdownReport>) {
        use render::DisplayLimits;
        use std::num::NonZeroUsize;
        use world_state::{RunEpoch, WorldId, WorldRun};

        let display = NaturalDisplay::new(
            WorldRun {
                world: WorldId::new(uuid::Uuid::from_u128(1)),
                epoch: RunEpoch::FIRST,
            },
            Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .build()
                    .unwrap(),
            ),
            DisplayLimits {
                max_targets: NonZeroUsize::MIN,
                max_in_flight: NonZeroUsize::MIN,
                max_input_bytes: NonZeroUsize::MIN,
                max_build_bytes: NonZeroUsize::MIN,
                max_meshes: NonZeroUsize::MIN,
                max_mesh_bytes: NonZeroUsize::MIN,
            },
        );
        let mut options = Options::parse(["--smoke-frames", "1"].map(std::ffi::OsString::from))
            .unwrap()
            .unwrap();
        options.smoke_image = path;
        let (mut runtime, completed) = ClientRuntime::new(display, &options);
        let smoke = runtime.smoke.as_mut().unwrap();
        let now = Instant::now();
        smoke.advance(true, now).unwrap();
        smoke.advance(true, now).unwrap();
        let mut app = App::new();
        app.insert_resource(runtime);
        let capture = app
            .world_mut()
            .spawn(Screenshot::primary_window())
            .observe(verify_capture)
            .id();
        (app, capture, completed)
    }

    // 结果通过对比且可选 PNG 写入完成后才确认，默认无输出路径也可完成。
    #[test]
    fn capture_success_verifies_after_optional_png_write() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("capture.png");
        for output in [None, Some(path.clone())] {
            let requested_file = output.is_some();
            let (mut app, entity, completed) = capture_app(output);
            app.world_mut().trigger(ScreenshotCaptured {
                entity,
                image: image([[0, 0, 0, 255], [255; 4]]),
            });
            let runtime = app.world().resource::<ClientRuntime>();
            assert!(runtime.capture_verified);
            assert!(runtime.fault.is_none());
            assert_eq!(path.exists(), requested_file);
            drop(app);
            let report = completed
                .recv_timeout(std::time::Duration::from_secs(5))
                .unwrap();
            assert!(report.fault.is_none());
            assert!(report.smoke_complete);
            assert!(report.shutdown.wait().unwrap().fault.is_none());
        }
    }

    // 文件冲突不能被当作冒烟成功，失败后仍交回正常的任务域关闭凭证。
    #[test]
    fn capture_write_failure_faults_and_preserves_shutdown_handoff() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("existing.png");
        let original = b"keep existing evidence";
        std::fs::write(&path, original).unwrap();
        let (mut app, entity, completed) = capture_app(Some(path.clone()));
        app.world_mut().trigger(ScreenshotCaptured {
            entity,
            image: image([[0, 0, 0, 255], [255; 4]]),
        });
        let runtime = app.world().resource::<ClientRuntime>();
        assert!(!runtime.capture_verified);
        assert!(runtime.fault.as_ref().unwrap().contains("不能新建诊断 PNG"));
        assert_eq!(std::fs::read(path).unwrap(), original);
        drop(app);
        let report = completed
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        assert!(report.fault.is_some());
        assert!(!report.smoke_complete);
        assert!(report.shutdown.wait().unwrap().fault.is_none());
    }

    // 未通过现有画面对比检查时不能创建文件，也不能标记回读验证成功。
    #[test]
    fn failed_capture_contrast_does_not_create_png() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("uniform.png");
        let (mut app, entity, completed) = capture_app(Some(path.clone()));
        app.world_mut().trigger(ScreenshotCaptured {
            entity,
            image: image([[64, 64, 64, 255]; 2]),
        });
        let runtime = app.world().resource::<ClientRuntime>();
        assert!(!runtime.capture_verified);
        assert!(runtime.fault.is_some());
        assert!(!path.exists());
        drop(app);
        let report = completed
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        assert!(report.fault.is_some());
        assert!(!report.smoke_complete);
        assert!(report.shutdown.wait().unwrap().fault.is_none());
    }

    #[test]
    fn 截图检查区分单色窗口和实际像素对比且不读取未回传图像() {
        let uniform = image([[64, 64, 64, 255]; 2]);
        assert_eq!(capture_contrast(&uniform).unwrap(), 0);
        let contrast = image([[0, 0, 0, 255], [255; 4]]);
        assert_eq!(capture_contrast(&contrast).unwrap(), 765);
        let missing = Image {
            data: None,
            ..default()
        };
        assert!(capture_contrast(&missing).is_err());
    }

    #[test]
    fn 可见范围及边带使用同一个半径并包含整块() {
        let center = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        for distance in [ViewDistance::new(32.0).unwrap(), ViewDistance::default()] {
            assert_eq!(
                bounds(center, distance.radius())
                    .unwrap()
                    .cover_at_level(CHUNK_LEVEL)
                    .unwrap()
                    .count(),
                distance.display_chunks()
            );
            assert_eq!(
                bounds(center, distance.radius() + 1)
                    .unwrap()
                    .cover_at_level(CHUNK_LEVEL)
                    .unwrap()
                    .count(),
                distance.input_chunks()
            );
        }
    }

    #[test]
    fn 世界两端的需求只包含合法块且不构造越界上界() {
        for endpoint in [i64::MIN, i64::MAX] {
            for distance in [ViewDistance::new(32.0).unwrap(), ViewDistance::default()] {
                let center = ChunkKey::containing(WorldPos::new(SpaceId(1), [endpoint; 3]));
                let bounds = bounds(center, distance.radius()).unwrap();
                assert!(bounds.contains(center.origin()));
                assert_eq!(
                    bounds.cover_at_level(CHUNK_LEVEL).unwrap().count(),
                    (distance.radius() + 1).pow(3)
                );
            }
        }
    }
}
