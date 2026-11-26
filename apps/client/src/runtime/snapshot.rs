use render::NaturalScene;
use replica::{ClientSession, ConnectionStatus};
use space::ChunkKey;

use crate::{diagnostics::RunDiagnostics, recovery::ConnectionLifecycle};

use super::state::{ClientRuntime, GROUP};

impl ClientRuntime {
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

    pub(super) fn recovery_stage(
        &self,
        status: ConnectionStatus,
    ) -> crate::developer_tools::RecoveryStage {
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
}
