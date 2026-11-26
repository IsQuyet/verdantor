use std::{
    path::PathBuf,
    sync::{Arc, mpsc},
    time::Instant,
};

use bevy::{
    ecs::{schedule::common_conditions::resource_exists, system::SystemParam},
    prelude::*,
    render::{
        storage::ShaderBuffer,
        view::screenshot::{Screenshot, ScreenshotCaptured},
    },
    window::PrimaryWindow,
};
use net::InterestApproval;
use render::{
    DisplayBudget, DisplayGroupId, DisplayShutdown, NaturalDisplay, NaturalScene, SceneAssets,
    SceneBudget, SceneStats, TerrainMaterial, TerrainResources,
};
use replica::{
    AdoptOutcome, ClientError, ClientSession, ClientSet, ConfirmedView, ConnectionStatus, GroupId,
    ViewChangeScope,
};
use space::{ChunkKey, ChunkRange, SpaceError};

use crate::{
    camera::{CameraFrame, FlyCamera},
    config::{
        DEFAULT_RETENTION_EXTRA, MESHERS, Options, UPLOAD_BYTES, ViewDistance,
        required_input_halo_chunks, window_title,
    },
    diagnostics::{CpuStage, RunDiagnostics},
    error::{DemandError, RecoveryError},
    recovery::ConnectionLifecycle,
    smoke::SmokeRun,
    startup::ClientConnector,
};

pub(crate) const GROUP: GroupId = GroupId(0);
const DISPLAY_GROUP: DisplayGroupId = DisplayGroupId(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, SystemSet)]
pub(crate) enum ClientWork {
    InWorld,
    Navigate,
    Demand,
    Geometry,
    Upload,
    Exit,
}

pub(crate) struct ShutdownReport {
    pub display_shutdown: Option<DisplayShutdown>,
    pub fault: Option<String>,
    pub smoke_complete: bool,
    pub stats: Option<SceneStats>,
}

#[derive(Debug)]
struct PendingView {
    view: Arc<ConfirmedView>,
    scope: ViewChangeScope,
}

/// 运行时所有权随 App 结束移交池外等待方，Drop 不等待后台任务。
#[derive(Resource)]
pub(crate) struct ClientRuntime {
    display: Option<NaturalDisplay>,
    connection: Option<ConnectionLifecycle>,
    completion: mpsc::SyncSender<ShutdownReport>,
    fault: Option<String>,
    last_center: Option<ChunkKey>,
    interest_retry_pending: bool,
    applied_approval: Option<InterestApproval>,
    pending_view: Option<PendingView>,
    view_distance: ViewDistance,
    smoke: Option<SmokeRun>,
    smoke_image: Option<PathBuf>,
    diagnostics: Option<RunDiagnostics>,
    ready_nonempty: Option<usize>,
    scene_installed: bool,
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
                connection: None,
                completion,
                fault: None,
                last_center: None,
                interest_retry_pending: false,
                applied_approval: None,
                pending_view: None,
                view_distance: options.view_distance,
                smoke: options
                    .smoke_frames
                    .map(|frames| SmokeRun::new(options.smoke_scenario, frames, options.mesher)),
                smoke_image: options.smoke_image.clone(),
                diagnostics: Some(RunDiagnostics::with_console(options.diagnostics)),
                ready_nonempty: None,
                scene_installed: false,
                capture_verified: false,
                stats: None,
            },
            receiver,
        )
    }

    pub(crate) fn new_connected(
        display: NaturalDisplay,
        options: &Options,
        connector: ClientConnector,
        receipt: replication::ConnectionReceipt,
    ) -> (Self, mpsc::Receiver<ShutdownReport>) {
        let (mut runtime, completed) = Self::new(display, options);
        runtime.connection = Some(ConnectionLifecycle::new(connector, receipt));
        (runtime, completed)
    }

    fn observe_connection(
        &mut self,
        status: ConnectionStatus,
        now: Instant,
    ) -> Result<(), RecoveryError> {
        if let ConnectionStatus::Failed(fault) = status {
            return Err(RecoveryError::Sync(fault));
        }
        if status == ConnectionStatus::Disconnected {
            self.pending_view = None;
            self.ready_nonempty = None;
            if self.smoke.is_some() {
                return Err(RecoveryError::SmokeInterrupted);
            }
        }
        match &mut self.connection {
            Some(connection) => connection.observe(status, now),
            None if status == ConnectionStatus::Disconnected => Err(RecoveryError::Unavailable),
            None => Ok(()),
        }
    }

    pub(crate) fn display(&self) -> Option<&NaturalDisplay> {
        self.display.as_ref()
    }

    /// 采用新运行的显示域与首个连接，沿用进程级设置和退出报告通道。
    pub(crate) fn attach_world(
        &mut self,
        display: NaturalDisplay,
        connector: ClientConnector,
        receipt: replication::ConnectionReceipt,
    ) {
        self.display = Some(display);
        self.connection = Some(ConnectionLifecycle::new(connector, receipt));
    }

    /// 当前场景至少采用过一个完整的显示结果，包括已确认的空结果。
    pub(crate) const fn has_scene_result(&self) -> bool {
        self.scene_installed
    }

    pub(crate) fn take_fault(&mut self) -> Option<String> {
        self.fault.take()
    }

    /// 交还显示关闭凭证，并释放所有只对本世界有效的确认与恢复状态。
    pub(crate) fn retire_world(&mut self) -> Option<DisplayShutdown> {
        self.connection = None;
        self.last_center = None;
        self.interest_retry_pending = false;
        self.applied_approval = None;
        self.pending_view = None;
        self.ready_nonempty = None;
        self.scene_installed = false;
        self.capture_verified = false;
        self.stats = None;
        self.display.take().map(NaturalDisplay::shutdown)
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
            current_session: session.id().uuid().to_string(),
            recovery_stage: self.recovery_stage(session.status()),
            applied_projection_session: self
                .applied_approval
                .map(|approval| approval.subscription().session().uuid().to_string()),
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

    fn recovery_stage(&self, status: ConnectionStatus) -> crate::developer_tools::RecoveryStage {
        use crate::developer_tools::RecoveryStage;

        if self.fault.is_some() {
            return RecoveryStage::Ended;
        }
        match status {
            ConnectionStatus::Disconnected if self.connection.is_some() => {
                RecoveryStage::WaitingForSlot
            }
            ConnectionStatus::Failed(_) | ConnectionStatus::Disconnected => RecoveryStage::Ended,
            ConnectionStatus::Online
                if self
                    .connection
                    .as_ref()
                    .is_some_and(ConnectionLifecycle::is_recovering) =>
            {
                RecoveryStage::WaitingForConfirmation
            }
            ConnectionStatus::Online => RecoveryStage::Online,
        }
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
        let report = ShutdownReport {
            display_shutdown: self.display.take().map(NaturalDisplay::shutdown),
            fault: self.fault.take(),
            smoke_complete: self
                .smoke
                .as_ref()
                .is_none_or(|smoke| smoke.completed_frames() && self.capture_verified),
            stats: self.stats,
        };
        // 运行时退出始终移交报告；空窗中的显示关闭凭证已由退役方持有。
        let _ = self.completion.try_send(report);
    }
}

pub(crate) fn install(app: &mut App) {
    crate::input::install(app);
    let console = app
        .world()
        .resource::<ClientRuntime>()
        .console_diagnostics();
    crate::developer_tools::install_core(app, console);
    #[cfg(feature = "profiling")]
    crate::profiling::install_progress(app);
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
        recover_connection
            .in_set(ClientWork::InWorld)
            .after(ClientWork::Navigate)
            .before(ClientSet::Receive),
    );
    app.add_systems(
        Update,
        finish_recovery
            .in_set(ClientWork::InWorld)
            .after(ClientWork::Demand)
            .before(ClientWork::Geometry),
    );
    app.add_systems(
        Update,
        begin_receive
            .in_set(ClientWork::InWorld)
            .after(ClientWork::Navigate)
            .before(ClientSet::Receive),
    );
    app.add_systems(
        Update,
        end_receive
            .in_set(ClientWork::InWorld)
            .after(ClientSet::Receive)
            .before(ClientSet::Adopt),
    );
    app.configure_sets(
        Update,
        (
            (
                ClientWork::Navigate,
                ClientSet::Receive,
                ClientSet::Adopt,
                ClientWork::Demand,
                ClientWork::Geometry,
                ClientWork::Upload,
                ClientSet::Send,
            )
                .chain()
                .in_set(ClientWork::InWorld),
            ClientWork::Navigate.run_if(crate::world_switch::world_controls),
            ClientWork::InWorld
                .run_if(resource_exists::<ClientSession>)
                .before(ClientWork::Exit),
        ),
    );
    app.add_systems(Update, adopt.in_set(ClientSet::Adopt));
    app.add_systems(
        Update,
        (select_mesher, demand).chain().in_set(ClientWork::Demand),
    );
    app.add_systems(Update, geometry.in_set(ClientWork::Geometry));
    app.add_systems(Update, upload.in_set(ClientWork::Upload));
    app.add_systems(
        Update,
        (monitor, update_window_title)
            .chain()
            .in_set(ClientWork::Exit),
    );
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

fn recover_connection(
    mut session: ResMut<'_, ClientSession>,
    mut runtime: ResMut<'_, ClientRuntime>,
) {
    if runtime.fault.is_some() {
        return;
    }
    let now = Instant::now();
    let status = session.status();
    if let Err(error) = runtime.observe_connection(status, now) {
        runtime.fail(error.to_string());
        return;
    }
    let Some(connection) = &mut runtime.connection else {
        return;
    };
    match connection.advance(status, now) {
        Ok(Some(next)) => {
            *session = next;
            runtime.last_center = None;
            runtime.interest_retry_pending = false;
            runtime.pending_view = None;
            runtime.ready_nonempty = None;
        }
        Ok(_) => {}
        Err(error) => runtime.fail(error.to_string()),
    }
}

fn finish_recovery(session: Res<'_, ClientSession>, mut runtime: ResMut<'_, ClientRuntime>) {
    let session = session.into_inner();
    if runtime.fault.is_some()
        || session.status() != ConnectionStatus::Online
        || runtime.pending_view.is_some()
        || runtime.display.is_none()
    {
        return;
    }
    let applied = runtime
        .applied_approval
        .is_some_and(|approval| approval.subscription().session() == session.id());
    let confirmed = session.replica(GROUP).is_some_and(|replica| {
        let view = replica.confirmed();
        view.subscription().session() == session.id() && view.at().is_some()
    });
    if applied
        && confirmed
        && let Some(connection) = &mut runtime.connection
        && let Err(error) = connection.complete(Instant::now())
    {
        runtime.fail(error.to_string());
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
    if runtime.fault.is_some() || session.status() != ConnectionStatus::Online {
        return;
    }
    #[cfg(feature = "profiling")]
    let _adopt = tracing::info_span!(target: "verdantor::profiling", "app.adopt").entered();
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
    capture_view_changes(&mut session, &mut runtime);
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
    phase: Option<Res<'_, crate::world_switch::WorldSwitch>>,
) {
    if runtime.fault.is_some()
        || !crate::world_switch::allows_world_controls(phase.map(Res::into_inner))
    {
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
        info!("自然显示模式切换为 {mode:?}");
    }
}

fn demand(
    mut session: ResMut<'_, ClientSession>,
    mut runtime: ResMut<'_, ClientRuntime>,
    frame: Res<'_, CameraFrame>,
    camera: Single<'_, '_, &Transform, With<FlyCamera>>,
) {
    if runtime.fault.is_some() || session.status() != ConnectionStatus::Online {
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
    request_interest(session, runtime, center)?;
    capture_view_changes(session, runtime);
    apply_approved_targets(session, runtime)
}

fn request_interest(
    session: &mut ClientSession,
    runtime: &mut ClientRuntime,
    center: ChunkKey,
) -> Result<(), DemandError> {
    if runtime.last_center == Some(center) && !runtime.interest_retry_pending {
        return Ok(());
    }
    let display_radius =
        u32::try_from(runtime.view_distance.radius()).map_err(DemandError::Capacity)?;
    match session.request(
        GROUP,
        center,
        display_radius,
        u32::from(required_input_halo_chunks()),
        DEFAULT_RETENTION_EXTRA,
        0,
    ) {
        Ok(subscription) => {
            runtime.interest_retry_pending = false;
            runtime.last_center = Some(center);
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
    Ok(())
}

fn capture_view_changes(session: &mut ClientSession, runtime: &mut ClientRuntime) {
    if let Some(changes) = session.take_changes(GROUP) {
        let (view, scope) = changes.into_parts();
        let scope = if runtime.pending_view.is_some() {
            ViewChangeScope::Reset
        } else {
            scope
        };
        runtime.pending_view = Some(PendingView { view, scope });
        runtime.ready_nonempty = None;
    }
}

fn apply_approved_targets(
    session: &mut ClientSession,
    runtime: &mut ClientRuntime,
) -> Result<(), DemandError> {
    let Some(approval) = session.interest_approval(GROUP) else {
        if runtime
            .applied_approval
            .is_some_and(|previous| previous.subscription().session() == session.id())
        {
            let Some(display) = runtime.display.as_mut() else {
                return Ok(());
            };
            display.remove_group(DISPLAY_GROUP)?;
            runtime.applied_approval = None;
            runtime.ready_nonempty = None;
        }
        return Ok(());
    };
    let switching_session = runtime
        .applied_approval
        .is_some_and(|previous| previous.subscription().session() != session.id());
    let view = runtime
        .pending_view
        .as_ref()
        .map(|pending| Arc::clone(&pending.view))
        .or_else(|| {
            session
                .replica(GROUP)
                .map(|replica| Arc::clone(replica.confirmed()))
        });
    let Some(view) = view else {
        return Ok(());
    };
    // 新会话的初始空 Reset 尚无采用切点，旧表现继续消费自己绑定的确认输入。
    if switching_session && (view.subscription().session() != session.id() || view.at().is_none()) {
        return Ok(());
    }
    let target_changed = runtime
        .applied_approval
        .is_none_or(|previous| !same_display_range(previous, approval));
    let Some(display) = runtime.display.as_mut() else {
        return Ok(());
    };
    if target_changed {
        let targets = collect_range_targets(
            &approved_range(approval),
            runtime.view_distance.display_chunks(),
        )?;
        display.set_targets(DISPLAY_GROUP, approval.center(), &targets, view)?;
        runtime.ready_nonempty = None;
    } else if switching_session {
        display.apply_view_changes(DISPLAY_GROUP, &view, &ViewChangeScope::Reset)?;
        runtime.ready_nonempty = None;
    } else if let Some(pending) = &runtime.pending_view {
        display.apply_view_changes(DISPLAY_GROUP, &pending.view, &pending.scope)?;
        runtime.ready_nonempty = None;
    }
    runtime.applied_approval = Some(approval);
    runtime.pending_view = None;
    Ok(())
}

fn same_display_range(left: InterestApproval, right: InterestApproval) -> bool {
    left.center() == right.center() && left.display_radius() == right.display_radius()
}

fn approved_range(approval: InterestApproval) -> ChunkRange {
    ChunkRange::around(approval.center(), u64::from(approval.display_radius()))
}

fn collect_range_targets(range: &ChunkRange, limit: usize) -> Result<Vec<ChunkKey>, DemandError> {
    let Some(target_count) = range.bounded_len(limit) else {
        return Err(DemandError::TargetRangeExceedsLimit { limit });
    };
    let targets: Vec<_> = range.keys().collect();
    debug_assert_eq!(targets.len(), target_count);
    Ok(targets)
}

fn range_matches_count(range: &ChunkRange, observed: usize) -> bool {
    range.bounded_len(observed) == Some(observed)
}

fn geometry(mut runtime: ResMut<'_, ClientRuntime>) {
    if runtime.fault.is_some() {
        return;
    }
    #[cfg(feature = "profiling")]
    let _advance =
        tracing::info_span!(target: "verdantor::profiling", "app.mesh.advance").entered();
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
pub(crate) struct SceneAssetResources<'w> {
    meshes: ResMut<'w, Assets<Mesh>>,
    materials: ResMut<'w, Assets<TerrainMaterial>>,
    buffers: ResMut<'w, Assets<ShaderBuffer>>,
    images: ResMut<'w, Assets<Image>>,
}

impl SceneAssetResources<'_> {
    pub(crate) fn assets(&mut self) -> SceneAssets<'_> {
        SceneAssets {
            meshes: &mut self.meshes,
            materials: &mut self.materials,
            buffers: &mut self.buffers,
            images: &mut self.images,
        }
    }
}

fn upload(
    mut commands: Commands<'_, '_>,
    mut runtime: ResMut<'_, ClientRuntime>,
    frame: Res<'_, CameraFrame>,
    mut scene: ResMut<'_, NaturalScene>,
    resources: Option<ResMut<'_, TerrainResources>>,
    mut assets: SceneAssetResources<'_>,
) {
    if runtime.fault.is_some() {
        return;
    }
    let Some(mut resources) = resources else {
        runtime.fail("内容 GPU 资源没有完成初始化".to_owned());
        return;
    };
    #[cfg(feature = "profiling")]
    let _advance =
        tracing::info_span!(target: "verdantor::profiling", "app.scene.advance").entered();
    let started = runtime.diagnostic_clock();
    let result = runtime.display.as_ref().map(|display| {
        scene.advance(
            display,
            frame.into_inner().0,
            &mut assets.assets(),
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
            runtime.scene_installed |= progress.installed != 0;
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
    session: Option<Res<'_, ClientSession>>,
    mut runtime: ResMut<'_, ClientRuntime>,
    mut exit: MessageWriter<'_, AppExit>,
    phase: Option<Res<'_, crate::world_switch::WorldSwitch>>,
) {
    let loading = matches!(
        phase.map(Res::into_inner),
        Some(crate::world_switch::WorldSwitch::Loading { .. })
    );
    let policy = policy.into_inner();
    if policy.window_focused() && keys.into_inner().just_pressed(KeyCode::Escape) {
        exit.write(AppExit::Success);
        return;
    }
    let Some(session) = session.map(Res::into_inner) else {
        if runtime.fault.is_some() {
            exit.write(AppExit::error());
        }
        return;
    };
    if runtime.fault.is_none()
        && let Err(error) = runtime.observe_connection(session.status(), Instant::now())
    {
        runtime.fail(error.to_string());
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
    // 重开加载期间由切换所有者接手故障，窗口保留退出入口和原因。
    if runtime.fault.is_some() && !loading {
        exit.write(AppExit::error());
    }
}

fn update_window_title(
    runtime: Res<ClientRuntime>,
    phase: Option<Res<crate::world_switch::WorldSwitch>>,
    mut windows: Query<&mut Window, With<PrimaryWindow>>,
) {
    let runtime = runtime.into_inner();
    let phase = phase.map(Res::into_inner);
    let title = if let Some(notice) = phase.and_then(crate::world_switch::WorldSwitch::notice) {
        format!("Verdantor — {notice}")
    } else if let Some(display) = runtime.display() {
        let mut title = window_title(display.mode());
        if runtime
            .connection
            .as_ref()
            .is_some_and(ConnectionLifecycle::is_recovering)
        {
            title.push_str(" — 正在重新连接");
        }
        if phase.is_some() && !runtime.smoke_active() {
            use crate::world_switch::RESTART_KEY;
            use std::fmt::Write as _;
            let _ = write!(title, " — {RESTART_KEY:?} 重开临时世界");
        }
        title
    } else {
        return;
    };
    for mut window in &mut windows {
        if window.title != title {
            window.title.clone_from(&title);
        }
    }
}

fn smoke_ready(runtime: &mut ClientRuntime, session: &ClientSession) -> Result<bool, SpaceError> {
    let Some(replica) = session.replica(GROUP) else {
        return Ok(false);
    };
    let Some(approval) = session.interest_approval(GROUP) else {
        return Ok(false);
    };
    let load_radius = u64::from(approval.display_radius())
        .checked_add(u64::from(approval.required_input_halo()))
        .ok_or(SpaceError::CoordinateOverflow)?;
    let input_range = ChunkRange::around(approval.center(), load_radius);
    if !range_matches_count(&input_range, replica.confirmed().len()) {
        return Ok(false);
    }
    let Some(display) = &runtime.display else {
        return Ok(false);
    };
    let targets = approved_range(approval);
    let cpu = display.stats();
    if !range_matches_count(&targets, cpu.targets)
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
        let mut count = 0;
        for key in targets.keys() {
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

#[cfg(test)]
fn chunk_range(center: ChunkKey, radius: usize) -> Result<ChunkRange, SpaceError> {
    let radius = u64::try_from(radius).map_err(|_| SpaceError::CoordinateOverflow)?;
    Ok(ChunkRange::around(center, radius))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::{
        asset::RenderAssetUsages,
        render::render_resource::{Extent3d, TextureDimension, TextureFormat},
    };
    use net::ServerTransport;
    use space::{SpaceId, WorldPos};

    fn empty_content() -> Arc<content::CompiledContent> {
        Arc::new(content::compile(&[]).unwrap())
    }

    fn demand_state(max_targets: usize) -> (ClientSession, ClientRuntime, net::LocalServer) {
        demand_state_for_session(max_targets, net::SessionId::new(uuid::Uuid::from_u128(2)))
    }

    fn demand_state_for_session(
        max_targets: usize,
        identity: net::SessionId,
    ) -> (ClientSession, ClientRuntime, net::LocalServer) {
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
            empty_content(),
            identity,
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

    fn demand_app(max_targets: usize) -> (App, net::LocalServer, space::Frame) {
        let (session, runtime, server) = demand_state(max_targets);
        let center = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let frame = space::Frame::from(center);
        let mut app = App::new();
        replica::install_client(&mut app, session).unwrap();
        app.insert_resource(runtime);
        app.add_systems(Update, adopt.in_set(ClientSet::Adopt));
        (app, server, frame)
    }

    fn run_demand(
        app: &mut App,
        frame: space::Frame,
        translation: Vec3,
    ) -> Result<(), DemandError> {
        use bevy::ecs::system::SystemState;

        let mut state = SystemState::<(ResMut<'_, ClientSession>, ResMut<'_, ClientRuntime>)>::new(
            app.world_mut(),
        );
        let (mut session, mut runtime) = state.get_mut(app.world_mut()).unwrap();
        let result = update_targets(&mut session, &mut runtime, frame, translation);
        state.apply(app.world_mut());
        result
    }

    fn accepted_interest_result(
        subscription: net::SubscriptionId,
        request: net::InterestRequest,
        display_radius: u32,
    ) -> net::ServerControl {
        let approval = InterestApproval::from_request(
            subscription,
            request,
            display_radius,
            request.retention_extra(),
        )
        .unwrap();
        net::ServerControl::InterestResult(Box::new(
            net::InterestResponse::new(
                subscription,
                request,
                net::InterestOutcome::Accepted,
                Some(approval),
            )
            .unwrap(),
        ))
    }

    fn receive_interest_request(
        server: &mut net::LocalServer,
    ) -> (net::SubscriptionId, net::InterestRequest) {
        match server.try_receive(receive_limits()).unwrap() {
            net::ClientControl::Subscribe {
                subscription,
                request,
            }
            | net::ClientControl::UpdateInterest {
                subscription,
                request,
            } => (subscription, request),
            other => panic!("观察需求控制消息无效：{other:?}"),
        }
    }

    fn accept_interest(
        app: &mut App,
        server: &mut net::LocalServer,
        frame: space::Frame,
        translation: Vec3,
        subscription: net::SubscriptionId,
        request: net::InterestRequest,
        display_radius: u32,
    ) -> InterestApproval {
        let approval = InterestApproval::from_request(
            subscription,
            request,
            display_radius,
            request.retention_extra(),
        )
        .unwrap();
        server
            .try_send_control(accepted_interest_result(
                subscription,
                request,
                display_radius,
            ))
            .unwrap();
        app.update();
        run_demand(app, frame, translation).unwrap();
        assert_eq!(
            app.world()
                .resource::<ClientSession>()
                .interest_approval(GROUP),
            Some(approval)
        );
        approval
    }

    fn send_empty_chunk_update(
        server: &mut net::LocalServer,
        batch: net::BatchId,
        run: world_state::WorldRun,
        key: ChunkKey,
    ) {
        use net::ServerTransport;
        use world_state::{ChunkSnapshot, GenerationId};

        server
            .try_send_chunk(net::ChunkResult {
                batch,
                update: world_state::ChunkUpdate::full(ChunkSnapshot::baseline(
                    run,
                    key,
                    GenerationId::from_hash(blake3::hash(b"frozen client approval")),
                    content::ContentChunk::new(
                        empty_content(),
                        voxel::ChunkData::uniform(voxel::VoxelSample::AIR),
                    )
                    .unwrap(),
                )),
            })
            .unwrap();
    }

    // 客户端只声明兴趣偏好；首个服务端批准前不建立表现目标。
    #[test]
    fn initial_interest_has_no_display_targets_before_approval() {
        let (mut app, mut server, frame) = demand_app(128);
        let center = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        run_demand(&mut app, frame, Vec3::ZERO).unwrap();
        app.update();
        let net::ClientControl::Subscribe {
            subscription,
            request,
        } = server.try_receive(receive_limits()).unwrap()
        else {
            panic!("首个观察需求");
        };

        assert_eq!(request.center(), center);
        assert_eq!(request.display_radius(), 1);
        assert_eq!(
            request.required_input_halo(),
            u32::from(required_input_halo_chunks())
        );
        assert_eq!(request.retention_extra(), DEFAULT_RETENTION_EXTRA);
        assert_eq!(
            app.world()
                .resource::<ClientSession>()
                .interest_approval(GROUP),
            None
        );
        assert_eq!(
            app.world()
                .resource::<ClientRuntime>()
                .display()
                .unwrap()
                .stats()
                .targets,
            0
        );
        assert_eq!(
            app.world()
                .resource::<ClientSession>()
                .replica(GROUP)
                .unwrap()
                .subscription(),
            subscription
        );
    }

    // 静止相机收到只有InterestResult的批准更新时，表现范围即时按新批准重配置。
    #[test]
    fn stationary_camera_reconfigures_targets_without_a_manifest() {
        let (mut app, mut server, frame) = demand_app(128);
        run_demand(&mut app, frame, Vec3::ZERO).unwrap();
        app.update();
        let (subscription, request1) = receive_interest_request(&mut server);
        let approval1 = accept_interest(
            &mut app,
            &mut server,
            frame,
            Vec3::ZERO,
            subscription,
            request1,
            request1.display_radius(),
        );
        assert_eq!(
            app.world()
                .resource::<ClientRuntime>()
                .display()
                .unwrap()
                .stats()
                .targets,
            27
        );

        let moved = Vec3::new(16.0, 0.0, 0.0);
        let current_center = crate::camera::world_chunk(frame, moved).unwrap();
        run_demand(&mut app, frame, moved).unwrap();
        app.update();
        let (updated_subscription, request2) = receive_interest_request(&mut server);
        assert_eq!(updated_subscription, subscription);
        assert_eq!(request2.version().get().get(), 2);
        // 相机保持在 current_center，期间服务端只回了批准结果，没有 Manifest。
        let approval2 = accept_interest(
            &mut app,
            &mut server,
            frame,
            moved,
            subscription,
            request2,
            0,
        );
        let session = app.world().resource::<ClientSession>();
        let runtime = app.world().resource::<ClientRuntime>();
        assert_eq!(session.interest_approval(GROUP), Some(approval2));
        assert_ne!(approval1, approval2);
        assert_eq!(runtime.applied_approval, Some(approval2));
        assert_eq!(runtime.last_center, Some(current_center));
        assert_eq!(runtime.display().unwrap().stats().targets, 1);
        assert_eq!(
            server.try_receive(receive_limits()),
            Err(net::ReceiveError::Empty)
        );
    }

    // 旧Manifest的已批准数据仍可采用，表现目标继续由最新批准驱动。
    #[test]
    fn adopted_old_manifest_does_not_revert_the_current_display_targets() {
        use net::{BatchChange, BatchId, BatchManifest, ServerControl, ServerTransport};
        use std::num::NonZeroU64;
        use world_state::CommitPoint;

        let (mut app, mut server, frame) = demand_app(128);
        run_demand(&mut app, frame, Vec3::ZERO).unwrap();
        app.update();
        let (subscription, request1) = receive_interest_request(&mut server);
        let approval1 = accept_interest(
            &mut app,
            &mut server,
            frame,
            Vec3::ZERO,
            subscription,
            request1,
            request1.display_radius(),
        );

        let moved = Vec3::new(16.0, 0.0, 0.0);
        let current_center = crate::camera::world_chunk(frame, moved).unwrap();
        run_demand(&mut app, frame, moved).unwrap();
        app.update();
        let (updated_subscription, request2) = receive_interest_request(&mut server);
        assert_eq!(updated_subscription, subscription);
        let approval2 = accept_interest(
            &mut app,
            &mut server,
            frame,
            moved,
            subscription,
            request2,
            0,
        );

        let run = app
            .world()
            .resource::<ClientSession>()
            .replica(GROUP)
            .unwrap()
            .run_id();
        let batch = BatchId::new(subscription, NonZeroU64::MIN);
        let old_required = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        assert!(approved_range(approval1).contains(old_required));
        assert!(!approved_range(approval2).contains(old_required));
        server
            .try_send_control(ServerControl::Manifest(
                BatchManifest::new(
                    batch,
                    BatchChange::Snapshot {
                        at: CommitPoint::baseline(run),
                    },
                    approval1,
                    vec![old_required],
                )
                .unwrap(),
            ))
            .unwrap();
        send_empty_chunk_update(&mut server, batch, run, old_required);
        app.update();

        assert_eq!(
            server.try_receive(receive_limits()).unwrap(),
            net::ClientControl::Installed {
                fact: NonZeroU64::MIN,
                batch,
                discarded: Box::new([]),
            }
        );
        assert!(matches!(
            app.world()
                .resource::<ClientSession>()
                .replica(GROUP)
                .unwrap()
                .confirmed()
                .snapshot(old_required),
            voxel::Lookup::Known(_)
        ));
        assert_eq!(
            app.world()
                .resource::<ClientSession>()
                .interest_approval(GROUP),
            Some(approval2)
        );

        run_demand(&mut app, frame, moved).unwrap();
        let runtime = app.world().resource::<ClientRuntime>();
        assert!(runtime.pending_view.is_none());
        assert_eq!(runtime.applied_approval, Some(approval2));
        assert_eq!(runtime.last_center, Some(current_center));
        assert_eq!(runtime.display().unwrap().stats().targets, 1);
        assert_eq!(runtime.display().unwrap().issue(old_required), None);
    }

    // 外部旧版错误批准可由replica接纳，但客户端先按本地目标限额拒绝，保留已有交接义务。
    #[test]
    fn oversized_old_approval_is_rejected_before_display_allocation() {
        let (mut app, mut server, frame) = demand_app(128);
        run_demand(&mut app, frame, Vec3::ZERO).unwrap();
        app.update();
        let (subscription, request1) = receive_interest_request(&mut server);

        let moved = Vec3::new(16.0, 0.0, 0.0);
        run_demand(&mut app, frame, moved).unwrap();
        app.update();
        let (updated_subscription, request2) = receive_interest_request(&mut server);
        assert_eq!(updated_subscription, subscription);
        assert_eq!(request1.version().get().get(), 1);
        assert_eq!(request2.version().get().get(), 2);

        let malformed_request = net::InterestRequest::new(
            request1.version(),
            request1.center(),
            u32::MAX,
            request1.required_input_halo(),
            request1.retention_extra(),
            request1.priority(),
            request1.capacity(),
        );
        let approval = InterestApproval::from_request(
            subscription,
            malformed_request,
            u32::MAX,
            malformed_request.retention_extra(),
        )
        .unwrap();
        server
            .try_send_control(net::ServerControl::InterestResult(Box::new(
                net::InterestResponse::new(
                    subscription,
                    malformed_request,
                    net::InterestOutcome::Accepted,
                    Some(approval),
                )
                .unwrap(),
            )))
            .unwrap();
        app.update();
        assert_eq!(
            app.world()
                .resource::<ClientSession>()
                .interest_approval(GROUP),
            Some(approval)
        );

        let view = Arc::clone(
            app.world()
                .resource::<ClientSession>()
                .replica(GROUP)
                .unwrap()
                .confirmed(),
        );
        app.world_mut().resource_mut::<ClientRuntime>().pending_view = Some(PendingView {
            view: Arc::clone(&view),
            scope: ViewChangeScope::Reset,
        });

        let error = run_demand(&mut app, frame, moved).unwrap_err();
        assert!(matches!(
            error,
            DemandError::TargetRangeExceedsLimit { limit: 27 }
        ));
        assert_eq!(
            error.to_string(),
            "显示批准范围超过客户端工作区上限：最多 27 个目标"
        );
        assert!(std::error::Error::source(&error).is_none());
        let runtime = app.world().resource::<ClientRuntime>();
        assert!(runtime.applied_approval.is_none());
        let pending = runtime.pending_view.as_ref().unwrap();
        assert!(Arc::ptr_eq(&pending.view, &view));
        assert!(matches!(pending.scope, ViewChangeScope::Reset));
        assert_eq!(runtime.display().unwrap().stats().targets, 0);
    }

    // 显示更新拒绝后已取走的 Reset 保存在应用层，成功重试才完成交接。
    #[test]
    fn rejected_display_update_preserves_handoff_until_successful_retry() {
        let (mut app, mut server, frame) = demand_app(1);
        let center = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        run_demand(&mut app, frame, Vec3::ZERO).unwrap();
        app.update();
        let net::ClientControl::Subscribe {
            subscription,
            request,
        } = server.try_receive(receive_limits()).unwrap()
        else {
            panic!("首个观察需求");
        };
        server
            .try_send_control(accepted_interest_result(
                subscription,
                request,
                request.display_radius(),
            ))
            .unwrap();
        app.update();

        assert!(run_demand(&mut app, frame, Vec3::ZERO).is_err());
        assert!(
            app.world_mut()
                .resource_mut::<ClientSession>()
                .take_changes(GROUP)
                .is_none()
        );
        assert!(matches!(
            app.world().resource::<ClientRuntime>().pending_view,
            Some(PendingView {
                scope: ViewChangeScope::Reset,
                ..
            })
        ));
        assert_eq!(
            app.world().resource::<ClientRuntime>().last_center,
            Some(center)
        );

        let (_, mut replacement, _replacement_server) = demand_state(128);
        app.world_mut().resource_mut::<ClientRuntime>().display = replacement.display.take();
        run_demand(&mut app, frame, Vec3::ZERO).unwrap();
        assert!(
            app.world()
                .resource::<ClientRuntime>()
                .pending_view
                .is_none()
        );
        assert_eq!(
            app.world()
                .resource::<ClientRuntime>()
                .display()
                .unwrap()
                .stats()
                .targets,
            27
        );
        run_demand(&mut app, frame, Vec3::ZERO).unwrap();
        assert!(
            app.world()
                .resource::<ClientRuntime>()
                .pending_view
                .is_none()
        );
    }

    // 已建立组的增量交接失败后保留义务；移动与空通知也继续使用当前确认图。
    #[test]
    fn incremental_failure_retries_and_movement_without_changes_rebinds_current_view() {
        let (mut app, mut server, frame) = demand_app(128);
        let center = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        run_demand(&mut app, frame, Vec3::ZERO).unwrap();
        app.update();
        let net::ClientControl::Subscribe {
            subscription,
            request,
        } = server.try_receive(receive_limits()).unwrap()
        else {
            panic!("首个观察需求");
        };
        let approval = InterestApproval::from_request(
            subscription,
            request,
            request.display_radius(),
            request.retention_extra(),
        )
        .unwrap();
        server
            .try_send_control(accepted_interest_result(
                subscription,
                request,
                request.display_radius(),
            ))
            .unwrap();
        app.update();
        run_demand(&mut app, frame, Vec3::ZERO).unwrap();
        let view = Arc::clone(
            app.world()
                .resource::<ClientSession>()
                .replica(GROUP)
                .unwrap()
                .confirmed(),
        );
        app.world_mut().resource_mut::<ClientRuntime>().pending_view = Some(PendingView {
            view: Arc::clone(&view),
            scope: ViewChangeScope::Keys(std::collections::HashSet::new()),
        });
        app.world_mut()
            .resource_mut::<ClientRuntime>()
            .display
            .as_mut()
            .unwrap()
            .remove_group(DISPLAY_GROUP)
            .unwrap();
        assert!(run_demand(&mut app, frame, Vec3::ZERO).is_err());
        assert!(
            app.world()
                .resource::<ClientRuntime>()
                .pending_view
                .is_some()
        );
        let keys: Vec<_> = approved_range(approval).keys().collect();
        app.world_mut()
            .resource_mut::<ClientRuntime>()
            .display
            .as_mut()
            .unwrap()
            .set_targets(DISPLAY_GROUP, center, &keys, Arc::clone(&view))
            .unwrap();
        run_demand(&mut app, frame, Vec3::ZERO).unwrap();
        assert!(
            app.world()
                .resource::<ClientRuntime>()
                .pending_view
                .is_none()
        );
        assert!(
            app.world_mut()
                .resource_mut::<ClientSession>()
                .take_changes(GROUP)
                .is_none()
        );
        let moved = Vec3::new(16.0, 0.0, 0.0);
        let next_center = crate::camera::world_chunk(frame, moved).unwrap();
        run_demand(&mut app, frame, moved).unwrap();
        let runtime = app.world().resource::<ClientRuntime>();
        assert_eq!(runtime.last_center, Some(next_center));
        assert_eq!(runtime.applied_approval, Some(approval));
        assert!(runtime.pending_view.is_none());
        assert_eq!(runtime.display().unwrap().stats().targets, 27);
    }

    // 显示所有者暂缺时保留确认视图交接义务，新变化以最新视图 Reset 交付。
    #[test]
    fn absent_display_and_new_adoption_preserve_latest_reset_obligation() {
        use net::{BatchChange, BatchId, BatchManifest, ServerControl, ServerTransport};
        use std::num::NonZeroU64;

        let (mut session, mut runtime, mut server) = demand_state(128);
        let display = runtime.display.take();
        let center = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let frame = space::Frame::from(center);
        update_targets(&mut session, &mut runtime, frame, Vec3::ZERO).unwrap();
        assert!(runtime.pending_view.is_some());
        let mut app = App::new();
        replica::install_client(&mut app, session).unwrap();
        app.insert_resource(runtime);
        app.add_systems(Update, adopt.in_set(ClientSet::Adopt));
        app.update();

        let (subscription, request) = receive_interest_request(&mut server);
        let old = Arc::clone(
            app.world()
                .resource::<ClientSession>()
                .replica(GROUP)
                .unwrap()
                .confirmed(),
        );
        let at = world_state::CommitPoint::baseline(
            app.world()
                .resource::<ClientSession>()
                .replica(GROUP)
                .unwrap()
                .run_id(),
        );
        let approval = accept_interest(
            &mut app,
            &mut server,
            frame,
            Vec3::ZERO,
            subscription,
            request,
            request.display_radius(),
        );
        let batch = BatchId::new(subscription, NonZeroU64::MIN);
        server
            .try_send_control(ServerControl::Manifest(
                BatchManifest::new(batch, BatchChange::Snapshot { at }, approval, Vec::new())
                    .unwrap(),
            ))
            .unwrap();
        app.update();

        let runtime = app.world().resource::<ClientRuntime>();
        let pending = runtime.pending_view.as_ref().unwrap();
        assert!(matches!(pending.scope, ViewChangeScope::Reset));
        assert_eq!(pending.view.at(), Some(at));
        assert!(!Arc::ptr_eq(&pending.view, &old));
        assert!(Arc::ptr_eq(
            &pending.view,
            app.world()
                .resource::<ClientSession>()
                .replica(GROUP)
                .unwrap()
                .confirmed()
        ));
        assert_eq!(
            app.world()
                .resource::<ClientSession>()
                .interest_approval(GROUP),
            Some(approval)
        );
        assert!(matches!(
            server.try_receive(receive_limits()).unwrap(),
            net::ClientControl::Installed { batch: installed, .. } if installed == batch
        ));

        let moved = Vec3::new(16.0, 0.0, 0.0);
        let next_center = crate::camera::world_chunk(frame, moved).unwrap();
        {
            let mut runtime = app.world_mut().resource_mut::<ClientRuntime>();
            runtime.display = display;
        }
        run_demand(&mut app, frame, moved).unwrap();
        let runtime = app.world().resource::<ClientRuntime>();
        assert!(runtime.pending_view.is_none());
        assert_eq!(runtime.last_center, Some(next_center));
        assert_eq!(runtime.applied_approval, Some(approval));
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
        use net::{BatchChange, BatchId, BatchManifest, ClientControl, ServerControl};
        use std::num::NonZeroU64;

        let (mut session, mut runtime, mut server) = demand_state(128);
        let center = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let frame = space::Frame::from(center);
        update_targets(&mut session, &mut runtime, frame, Vec3::ZERO).unwrap();
        let at = world_state::CommitPoint::baseline(session.replica(GROUP).unwrap().run_id());
        let mut app = App::new();
        replica::install_client(&mut app, session).unwrap();
        app.insert_resource(runtime);
        app.add_systems(Update, adopt.in_set(ClientSet::Adopt));
        app.update();
        let (subscription, request) = receive_interest_request(&mut server);
        let approval = InterestApproval::from_request(
            subscription,
            request,
            request.display_radius(),
            request.retention_extra(),
        )
        .unwrap();
        let batch = BatchId::new(subscription, NonZeroU64::MIN);
        server
            .try_send_control(accepted_interest_result(
                subscription,
                request,
                request.display_radius(),
            ))
            .unwrap();
        server
            .try_send_control(ServerControl::Manifest(
                BatchManifest::new(batch, BatchChange::Snapshot { at }, approval, Vec::new())
                    .unwrap(),
            ))
            .unwrap();
        app.update();
        run_demand(&mut app, frame, Vec3::ZERO).unwrap();
        app.update();
        assert!(matches!(
            server.try_receive(receive_limits()).unwrap(),
            ClientControl::Installed { batch: installed, .. } if installed == batch
        ));
        let runtime = app.world_mut().remove_resource::<ClientRuntime>().unwrap();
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
        app.insert_resource(runtime);
        server
            .try_send_control(ServerControl::AuditBegin { round, boundary })
            .unwrap();
        app.update();
        server.try_receive(receive_limits()).unwrap();
        app.world_mut()
            .resource_mut::<ClientSession>()
            .cancel(GROUP);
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

    // 新会话先获批准且范围相同或变化时，都保留旧投影至新确认采用，并释放旧视图。
    #[test]
    fn a_new_session_waits_for_adoption_before_rebinding_the_old_projection() {
        use net::{BatchChange, BatchId, BatchManifest, ServerControl};
        use std::num::NonZeroU64;

        for translation in [Vec3::ZERO, Vec3::new(16.0, 0.0, 0.0)] {
            let (mut app, mut runtime, _old_server, frame, boundary) = confirmed_demand_state();
            let old_approval = runtime.applied_approval.unwrap();
            let old_view = Arc::downgrade(
                app.world()
                    .resource::<ClientSession>()
                    .replica(GROUP)
                    .unwrap()
                    .confirmed(),
            );
            let identity = net::SessionId::new(uuid::Uuid::from_u128(3));
            let (next, _unused, mut server) = demand_state_for_session(128, identity);
            *app.world_mut().resource_mut::<ClientSession>() = next;
            runtime.last_center = None;
            runtime.pending_view = None;
            app.insert_resource(runtime);
            run_demand(&mut app, frame, translation).unwrap();
            assert_eq!(
                app.world().resource::<ClientRuntime>().applied_approval,
                Some(old_approval)
            );
            assert!(old_view.upgrade().is_some());
            app.update();
            let (subscription, request) = receive_interest_request(&mut server);
            assert_eq!(subscription.session(), identity);
            let radius = if translation == Vec3::ZERO {
                request.display_radius()
            } else {
                0
            };
            let approval = accept_interest(
                &mut app,
                &mut server,
                frame,
                translation,
                subscription,
                request,
                radius,
            );
            let runtime = app.world().resource::<ClientRuntime>();
            assert_eq!(runtime.applied_approval, Some(old_approval));
            assert_eq!(runtime.display().unwrap().stats().targets, 27);
            assert!(runtime.pending_view.as_ref().unwrap().view.at().is_none());
            assert!(old_view.upgrade().is_some());

            let batch = BatchId::new(subscription, NonZeroU64::MIN);
            server
                .try_send_control(ServerControl::Manifest(
                    BatchManifest::new(
                        batch,
                        BatchChange::Snapshot { at: boundary.at() },
                        approval,
                        Vec::new(),
                    )
                    .unwrap(),
                ))
                .unwrap();
            app.update();
            run_demand(&mut app, frame, translation).unwrap();
            let runtime = app.world().resource::<ClientRuntime>();
            assert_eq!(runtime.applied_approval, Some(approval));
            assert!(runtime.pending_view.is_none());
            assert_eq!(
                runtime.display().unwrap().stats().targets,
                approved_range(approval).keys().count()
            );
            assert!(old_view.upgrade().is_none());
        }
    }

    // 同一会话重同步失去批准时继续清除显示组，新会话屏障不影响这条既有语义。
    #[test]
    fn losing_approval_in_the_same_session_still_removes_the_display_group() {
        let (mut app, runtime, _server, _frame, _) = confirmed_demand_state();
        let identity = app.world().resource::<ClientSession>().id();
        app.insert_resource(runtime);
        app.world_mut()
            .resource_mut::<ClientSession>()
            .cancel(GROUP);
        // 显式取消已退役的组，发送队列推进后有效批准消失。
        app.update();
        let mut state = bevy::ecs::system::SystemState::<(
            ResMut<'_, ClientSession>,
            ResMut<'_, ClientRuntime>,
        )>::new(app.world_mut());
        let (mut session, mut runtime) = state.get_mut(app.world_mut()).unwrap();
        assert_eq!(session.id(), identity);
        assert!(session.interest_approval(GROUP).is_none());
        apply_approved_targets(&mut session, &mut runtime).unwrap();
        assert!(runtime.applied_approval.is_none());
        assert_eq!(runtime.display().unwrap().stats().targets, 0);
    }

    // 接收阶段刚发现断开时，正式采用与需求系统都跳过该连接，不产生需求故障。
    #[test]
    fn disconnection_observed_during_receive_skips_adoption_and_demand() {
        let (mut app, server, frame) = demand_app(128);
        app.insert_resource(CameraFrame(frame));
        app.world_mut().spawn((FlyCamera, Transform::default()));
        app.add_systems(
            Update,
            demand.after(ClientSet::Adopt).before(ClientSet::Send),
        );
        drop(server);
        app.update();
        assert_eq!(
            app.world().resource::<ClientSession>().status(),
            ConnectionStatus::Disconnected
        );
        let runtime = app.world().resource::<ClientRuntime>();
        assert!(runtime.fault.is_none());
        assert!(runtime.last_center.is_none());
        assert!(runtime.pending_view.is_none());
    }

    // 完整 UUID 以文本进入 JSON，当前会话与仍显示的旧投影身份保持独立。
    #[test]
    fn flow_snapshot_preserves_full_session_and_projection_identities_in_json() {
        let (mut app, mut runtime, _server, frame, _) = confirmed_demand_state();
        let previous = app.world().resource::<ClientSession>().id();
        let identity = net::SessionId::new(uuid::Uuid::from_u128(u128::MAX));
        let (next, _unused, _next_server) = demand_state_for_session(128, identity);
        *app.world_mut().resource_mut::<ClientSession>() = next;
        runtime.last_center = None;
        runtime.pending_view = None;
        app.insert_resource(runtime);
        run_demand(&mut app, frame, Vec3::ZERO).unwrap();
        let session = app.world().resource::<ClientSession>();
        let snapshot = app
            .world()
            .resource::<ClientRuntime>()
            .flow_snapshot(session, None)
            .unwrap();
        assert_eq!(snapshot.current_session, identity.uuid().to_string());
        assert_eq!(
            snapshot.applied_projection_session,
            Some(previous.uuid().to_string())
        );
        assert_eq!(snapshot.requested_subscription, Some(1));
        assert_eq!(snapshot.adopted_subscription, None);
        let json = serde_json::to_value(snapshot).unwrap();
        assert_eq!(
            json["current_session"],
            "ffffffff-ffff-ffff-ffff-ffffffffffff"
        );
        assert_eq!(
            json["applied_projection_session"],
            previous.uuid().to_string()
        );
        assert!(json["current_session"].is_string());
        assert!(json["adopted_subscription"].is_null());
    }

    // 尚未投影时保留缺失身份，失败或退出阶段按真实终态呈现。
    #[test]
    fn flow_snapshot_distinguishes_absent_projection_and_terminal_states() {
        use crate::developer_tools::RecoveryStage;

        let (session, mut runtime, _server) = demand_state(128);
        let initial = runtime.flow_snapshot(&session, None).unwrap();
        assert!(initial.applied_projection_session.is_none());
        assert_eq!(initial.recovery_stage, RecoveryStage::Online);
        assert_eq!(
            runtime.recovery_stage(ConnectionStatus::Failed(
                replica::ClientFault::CacheProtocol
            )),
            RecoveryStage::Ended
        );
        runtime.fail("显示域终止".to_owned());
        let ended = runtime.flow_snapshot(&session, None).unwrap();
        assert_eq!(ended.recovery_stage, RecoveryStage::Ended);
        let json = serde_json::to_value(ended).unwrap();
        assert_eq!(json["recovery_stage"], "Ended");
        assert!(json["applied_projection_session"].is_null());
    }

    // Receive 的真实协议故障保持 Failed，应用报出具体同步故障且不尝试换会话。
    #[test]
    fn a_receive_protocol_failure_ends_the_application_without_replacing_the_session() {
        let (mut app, mut server, _frame) = demand_app(128);
        let original = app.world().resource::<ClientSession>().id();
        app.init_resource::<crate::input::GameInputPolicy>();
        app.init_resource::<ButtonInput<KeyCode>>();
        app.add_systems(Update, monitor.after(ClientSet::Send));
        server
            .try_send_control(net::ServerControl::CacheReady { accepted: false })
            .unwrap();
        app.update();
        let session = app.world().resource::<ClientSession>();
        assert_eq!(session.id(), original);
        assert_eq!(
            session.status(),
            ConnectionStatus::Failed(replica::ClientFault::CacheProtocol)
        );
        let runtime = app.world().resource::<ClientRuntime>();
        assert!(runtime.fault.as_ref().unwrap().contains("CacheProtocol"));
        assert!(runtime.connection.is_none());
        assert!(app.should_exit().is_some_and(|exit| exit.is_error()));
    }

    // 冒烟只接受单次连续会话，检测断开时先报错且不打开恢复回合。
    #[test]
    fn smoke_interruption_is_reported_before_starting_recovery() {
        let (mut session, mut runtime, _server) = demand_state(128);
        runtime.smoke = Some(SmokeRun::new(
            crate::config::SmokeScenario::Stationary,
            std::num::NonZeroU32::MIN,
            render::NaturalView::default(),
        ));
        session.disconnect();
        assert!(matches!(
            runtime.observe_connection(session.status(), Instant::now()),
            Err(RecoveryError::SmokeInterrupted)
        ));
        assert!(runtime.connection.is_none());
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

    // 退役方已持有旧显示关闭凭证时，运行时退出仍向外层交回故障和冒烟结果。
    #[test]
    fn shutdown_reports_a_fault_even_when_display_is_already_retiring() {
        let (mut app, _, completed) = capture_app(None);
        let retiring = {
            let mut runtime = app.world_mut().resource_mut::<ClientRuntime>();
            runtime.fail("临时世界切换失败".to_owned());
            runtime.display.take().unwrap().shutdown()
        };
        drop(app);

        let report = completed
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        assert!(report.display_shutdown.is_none());
        assert_eq!(report.fault.as_deref(), Some("临时世界切换失败"));
        assert!(!report.smoke_complete);
        assert!(retiring.wait().unwrap().fault.is_none());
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
            let shutdown = report.display_shutdown.unwrap();
            assert!(shutdown.wait().unwrap().fault.is_none());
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
        let shutdown = report.display_shutdown.unwrap();
        assert!(shutdown.wait().unwrap().fault.is_none());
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
        let shutdown = report.display_shutdown.unwrap();
        assert!(shutdown.wait().unwrap().fault.is_none());
    }

    // 截图检查区分单色与实际像素对比，并拒绝缺少回传像素的数据。
    #[test]
    fn capture_contrast_distinguishes_uniform_pixels_and_rejects_missing_data() {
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

    // 表现与输入范围共用 ChunkRange，输入扩展只来自网格算法边带常量。
    #[test]
    fn display_and_input_ranges_share_chunk_geometry_and_derived_halo() {
        let center = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let halo = usize::from(required_input_halo_chunks());
        for distance in [ViewDistance::new(32.0).unwrap(), ViewDistance::default()] {
            assert_eq!(
                chunk_range(center, distance.radius())
                    .unwrap()
                    .keys()
                    .count(),
                distance.display_chunks()
            );
            assert_eq!(
                chunk_range(center, distance.radius() + halo)
                    .unwrap()
                    .keys()
                    .count(),
                distance.input_chunks()
            );
        }
    }

    // 世界两端范围由同一 ChunkRange 裁剪，只包含合法 Chunk 身份。
    #[test]
    fn world_edge_ranges_contain_only_addressable_chunks() {
        for endpoint in [i64::MIN, i64::MAX] {
            for distance in [ViewDistance::new(32.0).unwrap(), ViewDistance::default()] {
                let center = ChunkKey::containing(WorldPos::new(SpaceId(1), [endpoint; 3]));
                let range = chunk_range(center, distance.radius()).unwrap();
                assert!(range.contains(center));
                assert_eq!(range.keys().count(), (distance.radius() + 1).pow(3));
            }
        }
    }

    // 已观察成员数必须与整个Chunk范围精确相等，少于或多于范围都未就绪。
    #[test]
    fn range_readiness_requires_the_exact_observed_count() {
        let center = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let range = ChunkRange::around(center, 1);

        assert!(range_matches_count(&range, 27));
        assert!(!range_matches_count(&range, 26));
        assert!(!range_matches_count(&range, 28));
    }

    // 世界端点裁剪后的成员数仍按实际几何范围精确匹配。
    #[test]
    fn range_readiness_uses_the_clipped_world_edge_count() {
        for endpoint in [i64::MIN, i64::MAX] {
            let center = ChunkKey::containing(WorldPos::new(SpaceId(1), [endpoint; 3]));
            let range = ChunkRange::around(center, 1);

            assert!(range_matches_count(&range, 8));
            assert!(!range_matches_count(&range, 27));
        }
    }

    // 资源护栏按世界裁边后的实际目标数放行，不因名义半径裁小集合。
    #[test]
    fn target_collection_accepts_a_world_clipped_range_within_the_limit() {
        for endpoint in [i64::MIN, i64::MAX] {
            let center = ChunkKey::containing(WorldPos::new(SpaceId(1), [endpoint; 3]));
            let range = ChunkRange::around(center, 2);
            let targets = collect_range_targets(&range, 27).unwrap();

            assert_eq!(targets.len(), 27);
        }
    }
}
