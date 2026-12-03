use devtools::{CpuFrame, FlowSnapshot, FrameStamp, RecoveryStage, TelemetrySource};
use render::NaturalScene;
use replica::{ClientSession, ConnectionStatus, GroupId};
use space::ChunkKey;
use terrain_display::NaturalDisplay;

use crate::{diagnostics::RunDiagnostics, recovery::ConnectionLifecycle};

use super::state::{ClientRuntime, GROUP};

impl TelemetrySource for ClientRuntime {
    fn cpu_frame(&self, stamp: FrameStamp) -> Option<CpuFrame> {
        self.diagnostics()
            .map(|diagnostics| diagnostics.cpu_frame(stamp))
    }

    fn flow_snapshot(
        &self,
        session: &ClientSession,
        scene: Option<&NaturalScene>,
    ) -> Option<FlowSnapshot> {
        ClientRuntime::flow_snapshot(self, session, scene)
    }

    fn display(&self) -> Option<&NaturalDisplay> {
        ClientRuntime::display(self)
    }

    fn replica_group(&self) -> GroupId {
        GROUP
    }
}

impl ClientRuntime {
    pub(crate) fn flow_snapshot(
        &self,
        session: &ClientSession,
        scene: Option<&NaturalScene>,
    ) -> Option<FlowSnapshot> {
        let stats = self.world.display.as_ref()?.stats();
        let replica = session.replica(GROUP);
        let scene = scene.map(NaturalScene::stats);
        Some(FlowSnapshot {
            current_session: session.id().uuid().to_string(),
            recovery_stage: self.recovery_stage(session.status()),
            applied_projection_session: self
                .world
                .applied_approval
                .map(|approval| approval.subscription().session().uuid().to_string()),
            requested_subscription: replica.map(|replica| replica.subscription().serial().get()),
            adopted_subscription: replica.and_then(|replica| {
                replica
                    .confirmed()
                    .at()
                    .map(|_| replica.confirmed().subscription().serial().get())
            }),
            center: self.world.last_center.map(ChunkKey::coords),
            requested_meters: self.view_distance.meters(),
            mesher: format!("{:?}", self.world.display.as_ref()?.mode()),
            display_targets: stats.targets,
            confirmed_chunks: replica.map_or(0, |replica| replica.confirmed().len()),
            staged_chunks: replica.map_or(0, |replica| replica.stats().staged_chunks),
            cpu_meshes: stats.meshes,
            scene_nonempty_groups: scene.map_or(0, |stats| stats.visible_meshes),
            in_flight: stats.in_flight,
            waiting: stats.waiting,
            blocked: stats.blocked,
            retired_groups: scene.map_or(0, |stats| stats.retired),
            pending_scene: scene.is_some_and(|stats| !stats.preparation_idle()),
            scene_blocked: scene.map_or(0, |stats| stats.blocked),
            totals: self
                .diagnostics
                .as_ref()
                .map_or_else(Default::default, RunDiagnostics::work_totals),
        })
    }

    pub(super) fn recovery_stage(&self, status: ConnectionStatus) -> RecoveryStage {
        if self.fault.is_some() {
            return RecoveryStage::Ended;
        }
        match status {
            ConnectionStatus::Disconnected if self.world.connection.is_some() => {
                RecoveryStage::WaitingForSlot
            }
            ConnectionStatus::Failed(_) | ConnectionStatus::Disconnected => RecoveryStage::Ended,
            ConnectionStatus::Online
                if self
                    .world
                    .connection
                    .as_ref()
                    .is_some_and(ConnectionLifecycle::is_recovering) =>
            {
                RecoveryStage::WaitingForConfirmation
            }
            ConnectionStatus::Online => RecoveryStage::Online,
        }
    }
}
