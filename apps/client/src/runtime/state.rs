use std::{path::PathBuf, sync::mpsc, time::Instant};

use bevy::prelude::*;
use net::{InterestApproval, MotionRejection, MovementSwitch};
use render::SceneStats;
use replica::{ClientSession, ConnectionStatus, GroupId, MotionQueueError, PredictedChange};
use space::{ChunkKey, Frame};
use terrain_display::{DisplayGroupId, DisplayShutdown, NaturalDisplay};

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

#[derive(Default)]
enum MovementAvailability {
    #[default]
    Unavailable,
    Available {
        rejection: Option<MotionRejection>,
    },
}

/// 同一轮世界的本地运行状态。重开时整体交出，连接恢复只更新会话相关部分。
#[derive(Default)]
pub(super) struct WorldRuntime {
    pub(super) display: Option<NaturalDisplay>,
    pub(super) connection: Option<ConnectionLifecycle>,
    pub(super) last_center: Option<ChunkKey>,
    pub(super) interest_retry_pending: bool,
    pub(super) applied_approval: Option<InterestApproval>,
    pub(super) pending_view: Option<PendingView>,
    pub(super) interaction: InteractionState,
    pub(super) walking: Option<Walking>,
    movement: MovementAvailability,
    pub(super) ready_nonempty: Option<usize>,
    pub(super) scene_installed: bool,
    pub(super) capture_verified: bool,
    pub(super) stats: Option<SceneStats>,
}

impl WorldRuntime {
    fn connected(
        display: NaturalDisplay,
        connector: ClientConnector,
        receipt: replication::ConnectionReceipt,
    ) -> Self {
        Self {
            display: Some(display),
            walking: connector.spawn_pose().map(Walking::new),
            movement: if connector.supports_movement_switch() {
                MovementAvailability::Available { rejection: None }
            } else {
                MovementAvailability::Unavailable
            },
            connection: Some(ConnectionLifecycle::new(connector, receipt)),
            ..Self::default()
        }
    }
}

/// 进程级设置与退出报告跨世界保留，Drop 将关闭凭证交给池外等待方。
#[derive(Resource)]
pub(crate) struct ClientRuntime {
    pub(super) world: WorldRuntime,
    completion: mpsc::SyncSender<ShutdownReport>,
    pub(super) fault: Option<String>,
    pub(super) view_distance: ViewDistance,
    pub(super) smoke: Option<SmokeRun>,
    pub(super) smoke_image: Option<PathBuf>,
    pub(super) diagnostics: Option<RunDiagnostics>,
}

impl ClientRuntime {
    fn from_world(
        world: WorldRuntime,
        options: &Options,
    ) -> (Self, mpsc::Receiver<ShutdownReport>) {
        if options.diagnostics {
            println!("M5_DIAG options={options:?}");
        }
        let (completion, receiver) = mpsc::sync_channel(1);
        (
            Self {
                world,
                completion,
                fault: None,
                view_distance: options.view_distance,
                smoke: options
                    .smoke_frames
                    .map(|frames| SmokeRun::new(options.smoke_scenario, frames, options.mesher)),
                smoke_image: options.smoke_image.clone(),
                diagnostics: Some(RunDiagnostics::with_console(options.diagnostics)),
            },
            receiver,
        )
    }

    #[cfg(test)]
    pub(crate) fn new(
        display: NaturalDisplay,
        options: &Options,
    ) -> (Self, mpsc::Receiver<ShutdownReport>) {
        Self::from_world(
            WorldRuntime {
                display: Some(display),
                ..WorldRuntime::default()
            },
            options,
        )
    }

    pub(crate) fn new_connected(
        display: NaturalDisplay,
        options: &Options,
        connector: ClientConnector,
        receipt: replication::ConnectionReceipt,
    ) -> (Self, mpsc::Receiver<ShutdownReport>) {
        Self::from_world(
            WorldRuntime::connected(display, connector, receipt),
            options,
        )
    }

    pub(crate) fn prepare_edit_geometry(&mut self, prediction: &PredictedChange) -> bool {
        self.world.interaction.select(prediction)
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
            self.world.ready_nonempty = None;
            if self.smoke.is_some() {
                return Err(RecoveryError::SmokeInterrupted);
            }
        }
        match &mut self.world.connection {
            Some(connection) => connection.observe(status, now),
            None if status == ConnectionStatus::Disconnected => Err(RecoveryError::Unavailable),
            None => Ok(()),
        }
    }

    pub(crate) fn walking_spawn(&self) -> Option<character::Pose> {
        self.world.walking.as_ref().map(|walking| walking.spawn)
    }

    pub(crate) fn can_switch_movement(&self, session: &ClientSession) -> bool {
        matches!(self.world.movement, MovementAvailability::Available { .. })
            && !self.has_fault()
            && !self.smoke_active()
            && session.status() == ConnectionStatus::Online
            && !session.movement_switch_pending()
            && (self.world.walking.is_none() || session.motion_stream_progress().is_some())
    }

    pub(crate) const fn movement_rejection(&self) -> Option<MotionRejection> {
        match self.world.movement {
            MovementAvailability::Unavailable => None,
            MovementAvailability::Available { rejection } => rejection,
        }
    }

    pub(super) fn set_movement_rejection(&mut self, next: Option<MotionRejection>) {
        if let MovementAvailability::Available { rejection } = &mut self.world.movement {
            *rejection = next;
        }
    }

    pub(crate) fn request_movement_switch(
        &mut self,
        session: &mut ClientSession,
        frame: Frame,
        eye: [f64; 3],
    ) -> Result<(), MotionQueueError> {
        if !self.can_switch_movement(session) {
            return Err(MotionQueueError::InvalidSwitch);
        }
        let request = if self.world.walking.is_some() {
            MovementSwitch::Fly
        } else {
            MovementSwitch::WalkNear { frame, eye }
        };
        session.request_movement_switch(request)?;
        self.set_movement_rejection(None);
        Ok(())
    }

    pub(crate) fn display(&self) -> Option<&NaturalDisplay> {
        self.world.display.as_ref()
    }

    /// 采用新运行的显示域与首个连接，沿用进程级设置和退出报告通道。
    pub(crate) fn attach_world(
        &mut self,
        display: NaturalDisplay,
        connector: ClientConnector,
        receipt: replication::ConnectionReceipt,
    ) {
        self.world = WorldRuntime::connected(display, connector, receipt);
    }

    /// 当前场景至少采用过一个完整的显示结果，包括已确认的空结果。
    pub(crate) const fn has_scene_result(&self) -> bool {
        self.world.scene_installed
    }

    pub(crate) const fn has_fault(&self) -> bool {
        self.fault.is_some()
    }

    pub(crate) fn take_fault(&mut self) -> Option<String> {
        self.fault.take()
    }

    /// 交还显示关闭凭证，并释放所有只对本世界有效的确认与恢复状态。
    pub(crate) fn retire_world(&mut self) -> Option<DisplayShutdown> {
        let display = {
            #[cfg(feature = "profiling")]
            let _reset = tracing::info_span!(target: "verdantor::profiling", "app.world_switch.reset_runtime").entered();
            let WorldRuntime { display, .. } = std::mem::take(&mut self.world);
            display
        };
        #[cfg(feature = "profiling")]
        let _shutdown = tracing::info_span!(target: "verdantor::profiling", "app.world_switch.shutdown_display").entered();
        display.map(NaturalDisplay::shutdown)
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
            display_shutdown: self.world.display.take().map(NaturalDisplay::shutdown),
            fault: self.fault.take(),
            smoke_complete: self
                .smoke
                .as_ref()
                .is_none_or(|smoke| smoke.completed_frames() && self.world.capture_verified),
            stats: self.world.stats,
        };
        // 运行时退出始终移交报告；空窗中的显示关闭凭证已由退役方持有。
        let _ = self.completion.try_send(report);
    }
}
