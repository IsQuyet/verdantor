use std::{path::PathBuf, sync::mpsc, time::Instant};

use bevy::prelude::*;
use net::InterestApproval;
use render::{DisplayGroupId, DisplayShutdown, NaturalDisplay, SceneStats};
use replica::{ConnectionStatus, GroupId, PredictedChange};
use space::ChunkKey;

use crate::{
    config::{Options, ViewDistance},
    connection::ClientConnector,
    diagnostics::{CpuStage, RunDiagnostics},
    error::RecoveryError,
    recovery::ConnectionLifecycle,
    smoke::SmokeRun,
};

use super::{demand::PendingView, interaction::InteractionState, walking::Walking};

pub(crate) const GROUP: GroupId = GroupId(0);
pub(super) const DISPLAY_GROUP: DisplayGroupId = DisplayGroupId(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, SystemSet)]
pub(crate) enum ClientWork {
    InWorld,
    Navigate,
    Edit,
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

/// 运行时所有权随 App 结束移交池外等待方，Drop 不等待后台任务。
#[derive(Resource)]
pub(crate) struct ClientRuntime {
    pub(super) display: Option<NaturalDisplay>,
    pub(super) connection: Option<ConnectionLifecycle>,
    completion: mpsc::SyncSender<ShutdownReport>,
    pub(super) fault: Option<String>,
    pub(super) last_center: Option<ChunkKey>,
    pub(super) interest_retry_pending: bool,
    pub(super) applied_approval: Option<InterestApproval>,
    pub(super) pending_view: Option<PendingView>,
    pub(super) interaction: InteractionState,
    pub(super) walking: Option<Walking>,
    pub(super) view_distance: ViewDistance,
    pub(super) smoke: Option<SmokeRun>,
    pub(super) smoke_image: Option<PathBuf>,
    pub(super) diagnostics: Option<RunDiagnostics>,
    pub(super) ready_nonempty: Option<usize>,
    pub(super) scene_installed: bool,
    pub(super) capture_verified: bool,
    pub(super) stats: Option<SceneStats>,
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
                interaction: InteractionState::default(),
                walking: None,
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
        runtime.walking = connector.spawn_pose().map(Walking::new);
        runtime.connection = Some(ConnectionLifecycle::new(connector, receipt));
        (runtime, completed)
    }

    pub(crate) fn prepare_edit_geometry(&mut self, prediction: &PredictedChange) -> bool {
        self.interaction.select(prediction)
    }

    pub(super) fn observe_connection(
        &mut self,
        status: ConnectionStatus,
        now: Instant,
    ) -> Result<(), RecoveryError> {
        if let ConnectionStatus::Failed(fault) = status {
            return Err(RecoveryError::Sync(fault));
        }
        if status == ConnectionStatus::Disconnected {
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

    pub(crate) fn walking_spawn(&self) -> Option<character::Pose> {
        self.walking.as_ref().map(|walking| walking.spawn)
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
        self.walking = connector.spawn_pose().map(Walking::new);
        self.connection = Some(ConnectionLifecycle::new(connector, receipt));
    }

    /// 当前场景至少采用过一个完整的显示结果，包括已确认的空结果。
    pub(crate) const fn has_scene_result(&self) -> bool {
        self.scene_installed
    }

    pub(crate) const fn has_fault(&self) -> bool {
        self.fault.is_some()
    }

    pub(crate) fn take_fault(&mut self) -> Option<String> {
        self.fault.take()
    }

    /// 交还显示关闭凭证，并释放所有只对本世界有效的确认与恢复状态。
    pub(crate) fn retire_world(&mut self) -> Option<DisplayShutdown> {
        {
            #[cfg(feature = "profiling")]
            let _reset = tracing::info_span!(target: "verdantor::profiling", "app.world_switch.reset_runtime").entered();
            self.connection = None;
            self.walking = None;
            self.last_center = None;
            self.interest_retry_pending = false;
            self.applied_approval = None;
            self.pending_view = None;
            self.interaction = InteractionState::default();
            self.ready_nonempty = None;
            self.scene_installed = false;
            self.capture_verified = false;
            self.stats = None;
        }
        #[cfg(feature = "profiling")]
        let _shutdown = tracing::info_span!(target: "verdantor::profiling", "app.world_switch.shutdown_display").entered();
        self.display.take().map(NaturalDisplay::shutdown)
    }

    pub(crate) const fn view_distance(&self) -> ViewDistance {
        self.view_distance
    }

    pub(crate) fn diagnostics(&self) -> Option<&RunDiagnostics> {
        self.diagnostics.as_ref()
    }

    pub(super) fn console_diagnostics(&self) -> bool {
        self.diagnostics
            .as_ref()
            .is_some_and(RunDiagnostics::console_enabled)
    }

    pub(crate) fn smoke_active(&self) -> bool {
        self.smoke.is_some()
    }

    pub(super) fn diagnostic_clock(&self) -> Option<Instant> {
        self.diagnostics.as_ref().map(|_| Instant::now())
    }

    pub(super) fn record_cpu(&mut self, stage: CpuStage, started: Option<Instant>) {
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
