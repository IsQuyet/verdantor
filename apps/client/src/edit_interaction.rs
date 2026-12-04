//! 客户端选取、编辑工具输入和确认状态展示。

use std::time::Instant;

use bevy::{ecs::system::SystemParam, prelude::*};
use edit::OpId;
use net::{EditAim, EditOutcome, EditRejectReason, PickIntent, SubscriptionId};
use player_controls::{Action, Bindings};
use query::{PickRay, PickResult};
use replica::{ClientSession, ClientSet, ConnectionStatus, PredictedChange, PredictedSubmission};
use space::ChunkKey;
use voxel::Lookup;
use world_state::{CommitPoint, SavedWatermark, WorldRun};

use crate::{
    camera::{CameraFrame, FlyCamera},
    controls::Controls,
    edit_pick::{self, EditPick, Preview},
    edit_timing::EditTiming,
    edit_tool::{EditTool, ToolIntent},
    input::GameInputPolicy,
    runtime::{ClientRuntime, ClientWork, GROUP},
    world_owner::WorldOwner,
    world_switch::{WorldSwitch, allows_world_controls},
};

/// 客户端窗口栏展示的编辑生效、保存故障与保存水位状态。
#[derive(Debug, Default, Resource)]
pub(crate) struct EditInteractionState {
    run: Option<WorldRun>,
    tool: EditTool,
    timing: EditTiming,
    last_applied: Option<CommitPoint>,
    last_status: Option<String>,
    saved_watermark: Option<SavedWatermark>,
    save_fault: Option<String>,
    exit_abandon_armed: bool,
}

impl EditInteractionState {
    #[cfg(test)]
    pub(crate) const fn last_applied(&self) -> Option<CommitPoint> {
        self.last_applied
    }

    #[cfg(test)]
    pub(crate) const fn timing_events(
        &self,
    ) -> &std::collections::VecDeque<crate::edit_timing::TimingEvent> {
        self.timing.events()
    }

    pub(crate) fn reset_for_world(&mut self, run: WorldRun) {
        self.run = Some(run);
        self.timing = EditTiming::default();
        self.last_applied = None;
        self.last_status = None;
        self.saved_watermark = None;
        self.save_fault = None;
        self.exit_abandon_armed = false;
    }

    pub(crate) const fn tool(&self) -> EditTool {
        self.tool
    }

    pub(crate) const fn has_save_fault(&self) -> bool {
        self.save_fault.is_some()
    }

    pub(crate) const fn abandon_armed(&self) -> bool {
        self.exit_abandon_armed
    }

    pub(crate) fn retry_save(&mut self, owner: &WorldOwner) {
        if self.has_save_fault() && owner.retry_save() {
            self.last_status = Some("已发起原批重试保存".to_owned());
            self.exit_abandon_armed = false;
        }
    }

    pub(crate) fn set_status(&mut self, status: String) {
        self.last_status = Some(status);
    }

    pub(crate) fn record_save_fault(&mut self, fault: String, arm_exit_abandon: bool) {
        self.save_fault = Some(fault);
        if arm_exit_abandon {
            self.exit_abandon_armed = true;
        }
    }

    /// 存在保存故障时首次 Esc 或关闭窗口仅武装确认并返回 `false`，二次确认放弃并返回 `true`。
    pub(crate) fn confirm_exit_on_save_fault(&mut self) -> bool {
        if self.save_fault.is_none() {
            return true;
        }
        if self.exit_abandon_armed {
            true
        } else {
            self.exit_abandon_armed = true;
            false
        }
    }

    pub(crate) fn note_feedback(&mut self) {
        self.timing.feedback();
    }

    pub(crate) fn prepare_prediction(
        &mut self,
        op: OpId,
        proof: &PredictedChange,
        runtime: &mut ClientRuntime,
    ) {
        let ready = runtime.prepare_edit_geometry(proof);
        self.timing
            .predicted(op, proof.view().confirmed().subscription(), ready);
    }

    pub(crate) fn retry_predictions(
        &mut self,
        confirmed: Option<(SubscriptionId, CommitPoint)>,
        prepare: impl FnMut(OpId) -> bool,
    ) {
        self.timing.retry_predictions(confirmed, prepare);
    }

    fn note_submission(
        &mut self,
        submission: PredictedSubmission,
        runtime: &mut ClientRuntime,
        started: Instant,
    ) {
        let op = submission.op;
        self.last_status = Some(format!("编辑 #{} 已提交", op.value()));
        self.timing.submitted(op, started);
        match submission.prediction {
            Ok(proof) => self.prepare_prediction(op, &proof, runtime),
            Err(miss) => self.timing.prediction_missed(op, miss),
        }
    }

    pub(crate) fn note_adoption(&mut self, at: Option<CommitPoint>) {
        self.timing.observe_adoption(at, Instant::now());
    }

    pub(crate) fn title_suffix(&self, persistent: bool, bindings: &Bindings) -> Option<String> {
        let mut parts = Vec::new();
        if self.run.is_some() {
            parts.push(self.tool.label().to_owned());
        }
        if let Some(fault) = &self.save_fault {
            if self.exit_abandon_armed {
                parts.push(format!(
                    "保存故障（{} 重试 / 再次 {} 或关闭窗口强制放弃退出）：{fault}",
                    bindings.hint(Action::RetrySave, true),
                    bindings.hint(Action::Menu, true)
                ));
            } else {
                parts.push(format!(
                    "保存故障（{} 重试）：{fault}",
                    bindings.hint(Action::RetrySave, true)
                ));
            }
        }
        if let Some(at) = self.last_applied {
            let label = if !persistent {
                "已生效（临时世界）"
            } else if self
                .saved_watermark
                .is_some_and(|watermark| watermark.covers(at).unwrap_or(false))
            {
                "已保存"
            } else {
                "已生效未落盘"
            };
            parts.push(format!("提交 #{}（{label}）", at.seq().value()));
        }
        if let Some(status) = &self.last_status {
            parts.push(status.clone());
        }
        if parts.is_empty() {
            None
        } else {
            Some(parts.join(" · "))
        }
    }
}

pub(crate) fn install(app: &mut App) {
    app.init_resource::<EditInteractionState>()
        .init_resource::<EditPick>()
        .add_systems(
            Update,
            poll_edit_outcomes
                .in_set(ClientWork::InWorld)
                .after(ClientSet::Receive)
                .before(ClientSet::Adopt),
        )
        .add_systems(Update, handle_edit_input.in_set(ClientWork::Edit));
}

#[derive(SystemParam)]
pub(crate) struct EditInput<'w> {
    controls: Res<'w, Controls>,
    keys: Option<Res<'w, ButtonInput<KeyCode>>>,
    buttons: Option<Res<'w, ButtonInput<MouseButton>>>,
    policy: Res<'w, GameInputPolicy>,
    phase: Option<Res<'w, WorldSwitch>>,
}

impl EditInput<'_> {
    fn selected_tool(&self) -> Option<EditTool> {
        let keys = self.keys.as_deref().filter(|_| self.policy.shortcuts)?;
        if self
            .controls
            .0
            .just_pressed(Action::SelectCell, Some(keys), None)
        {
            Some(EditTool::Cell)
        } else if self
            .controls
            .0
            .just_pressed(Action::SelectSmooth, Some(keys), None)
        {
            Some(EditTool::Smooth)
        } else {
            None
        }
    }

    fn tool_intent(&self) -> Option<ToolIntent> {
        let buttons = self.buttons.as_deref().filter(|_| self.policy.look);
        let keys = self.keys.as_deref().filter(|_| self.policy.shortcuts);
        ToolIntent::ALL.into_iter().find(|&intent| {
            self.controls
                .0
                .just_pressed(intent.binding(), keys, buttons)
        })
    }
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "Bevy 按值注入组合 SystemParam"
)]
pub(crate) fn handle_edit_input(
    input: EditInput<'_>,
    camera: Single<'_, '_, &Transform, With<FlyCamera>>,
    frame: Res<'_, CameraFrame>,
    mut runtime: ResMut<'_, ClientRuntime>,
    mut session: ResMut<'_, ClientSession>,
    mut state: ResMut<'_, EditInteractionState>,
    mut picking: ResMut<'_, EditPick>,
) {
    picking.preview = None;
    if runtime.smoke_active()
        || runtime.has_fault()
        || !allows_world_controls(input.phase.as_deref())
        || session.status() != ConnectionStatus::Online
        || session.movement_switch_pending()
    {
        return;
    }
    if let Some(tool) = input.selected_tool() {
        state.tool = tool;
        state.last_status = None;
    }
    if !input.policy.look && !input.policy.shortcuts {
        return;
    }
    let click = input.tool_intent().map(|intent| (Instant::now(), intent));
    let Some(view) = session.presentation(GROUP) else {
        if click.is_some() {
            state.last_status = Some("等待区域同步".to_owned());
        }
        return;
    };
    let frame = frame.into_inner().0;
    let (eye, direction) = edit_pick::sight(camera.into_inner());
    let aim = if runtime.walking_spawn().is_some() {
        if session.motion_stream_progress().is_none() || session.motion_prediction().is_none() {
            return;
        }
        EditAim::Character { direction }
    } else {
        EditAim::LocalCamera {
            frame,
            eye,
            direction,
        }
    };
    let selection = PickRay::new(frame, eye, direction)
        .map_err(|error| error.to_string())
        .and_then(|ray| picking.select(&view, &ray));
    let pick = match selection {
        Ok(PickResult::Picked(pick)) => pick,
        other => {
            if click.is_some() {
                state.last_status = Some(match other {
                    Ok(PickResult::NoTarget) => "视线内没有可编辑体素".to_owned(),
                    Ok(_) => "选取地形正在准备".to_owned(),
                    Err(error) => format!("选取失败：{error}"),
                });
            }
            return;
        }
    };
    picking.preview = Some(Preview { frame, pick });
    let Some((started, intent)) = click else {
        return;
    };
    let Lookup::Known(snapshot) = view.snapshot(ChunkKey::containing(pick.target)) else {
        return;
    };
    let action = match state.tool.action(intent, snapshot.data().content()) {
        Ok(action) => action,
        Err(reason) => {
            state.last_status = Some(reason.to_owned());
            return;
        }
    };
    if action.anchor(&pick).is_none() {
        state.last_status = Some("没有可用于放置或填充的相邻空格".to_owned());
        return;
    }
    match session.submit_picked_edit_with_prediction(
        GROUP,
        PickIntent {
            aim,
            expected: pick,
            action,
        },
    ) {
        Ok(submission) => state.note_submission(submission, &mut runtime, started),
        Err(error) => {
            warn!("提交编辑失败：{error}");
            state.last_status = Some(format!("提交失败：{error}"));
        }
    }
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "Bevy 系统按值注入 Option<NonSend> 参数"
)]
fn poll_edit_outcomes(
    mut session: ResMut<'_, ClientSession>,
    mut state: ResMut<'_, EditInteractionState>,
    keys: Option<Res<'_, ButtonInput<KeyCode>>>,
    policy: Res<'_, GameInputPolicy>,
    controls: Res<'_, Controls>,
    owner: Option<NonSend<'_, WorldOwner>>,
) {
    let keys = keys.map(Res::into_inner);
    let run = session.run();
    if state.run != Some(run) {
        state.reset_for_world(run);
    }
    let persistent = owner.as_deref().is_some_and(WorldOwner::is_persistent);
    state.timing.set_session(run, session.id(), persistent);
    let now = Instant::now();
    // 展示在同运行重连时保留水位；计时只采样本会话收到的进度。
    if let Some(watermark) = session.saved_watermark() {
        state.saved_watermark = Some(watermark);
        state.timing.observe_watermark(watermark, now);
    }
    if let Some(owner) = owner.as_deref() {
        if let Some(fault) = owner.storage_status().and_then(|status| status.fault) {
            state.save_fault = Some(fault.to_string());
            if policy.into_inner().shortcuts
                && controls
                    .into_inner()
                    .0
                    .just_pressed(Action::RetrySave, keys, None)
            {
                state.retry_save(owner);
            }
        } else {
            state.save_fault = None;
            state.exit_abandon_armed = false;
        }
    }
    for (op_id, outcome) in session.drain_edit_outcomes() {
        state.timing.receipt(op_id, outcome, now);
        match outcome {
            EditOutcome::Applied { at } => {
                info!(
                    "编辑已权威生效 op={} commit={}",
                    op_id.value(),
                    at.seq().value()
                );
                state.last_applied = Some(at);
                state.last_status = None;
            }
            EditOutcome::NoChange => {
                state.last_status = Some("编辑无变化".to_owned());
            }
            EditOutcome::Rejected(reason) => {
                let text = reject_label(reason);
                warn!("编辑被拒绝 op={} reason={reason:?}", op_id.value());
                state.last_status = Some(format!("拒绝：{text}"));
            }
        }
    }
}

const fn reject_label(reason: EditRejectReason) -> &'static str {
    match reason {
        EditRejectReason::NotResident(_) => "目标区域未加载",
        EditRejectReason::InvalidContent => "内容非法",
        EditRejectReason::TargetOccupied => "目标格已占用",
        EditRejectReason::CoexistenceConflict => "共存规则冲突",
        EditRejectReason::PreconditionFailed => "选取目标或前置状态已变",
        EditRejectReason::Conflict => "并发修改冲突",
        EditRejectReason::Capacity => "驻留预算不足",
        EditRejectReason::Backpressure => "保存队列背压",
        EditRejectReason::SaveFault => "保存故障停写",
        EditRejectReason::ContentMismatch => "内容版本不符",
    }
}

#[cfg(test)]
mod tests {
    use std::{
        num::{NonZeroU64, NonZeroUsize},
        sync::Arc,
        time::Duration,
    };

    use content::{CompiledContent, ContentChunk, PackSource};
    use edit::{EditContent, EditMode, EditShape, Precondition};
    use net::{
        BatchChange, BatchId, BatchManifest, ChunkResult, ClientControl, InterestApproval,
        LocalLimits, LocalServer, QueueLimits, ReceiveLimits, ServerControl, ServerTransport,
        SessionId,
    };
    use replica::{ClientAuditLimits, ClientLimits, PredictionMiss, ReplicaLimits};
    use space::{ChunkRange, SpaceId, WorldPos};
    use terrain_display::{DisplayLimits, NaturalDisplay};
    use voxel::{ChunkData, NaturalId, VoxelSample};
    use world_state::{ChunkSnapshot, ChunkUpdate, CommitSeq, GenerationId, RunEpoch, WorldId};

    use crate::{config::Options, edit_timing::Stage};

    use super::*;

    fn run(epoch: u64) -> WorldRun {
        WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: RunEpoch::new(std::num::NonZeroU64::new(epoch).unwrap()),
        }
    }

    struct ReplayPeer {
        server: LocalServer,
        receive: ReceiveLimits,
        approval: InterestApproval,
        air: ContentChunk,
    }

    impl ReplayPeer {
        fn batch(&mut self, serial: u64, change: BatchChange, keys: Vec<ChunkKey>) -> BatchId {
            let id = BatchId::new(
                self.approval.subscription(),
                NonZeroU64::new(serial).unwrap(),
            );
            let manifest = BatchManifest::new(id, change, self.approval, keys).unwrap();
            let generation = GenerationId::from_hash(blake3::hash(b"app-edit-replay"));
            for &key in manifest.required() {
                self.server
                    .try_send_chunk(ChunkResult {
                        batch: id,
                        update: ChunkUpdate::full(ChunkSnapshot::baseline(
                            change.target().run(),
                            key,
                            generation,
                            self.air.clone(),
                        )),
                    })
                    .unwrap();
            }
            self.server
                .try_send_control(ServerControl::Manifest(manifest))
                .unwrap();
            id
        }

        fn assert_installed(&mut self, batch: BatchId) {
            assert!(matches!(
                self.server.try_receive(self.receive).unwrap(),
                ClientControl::Installed { batch: installed, .. } if installed == batch
            ));
        }

        fn assert_submitted(&mut self, ops: impl IntoIterator<Item = OpId>) {
            for op in ops {
                assert!(
                    matches!(self.server.try_receive(self.receive).unwrap(), ClientControl::SubmitEdit(command) if command.op_id == op)
                );
            }
        }

        fn reject(&mut self, op_id: OpId) {
            self.server
                .try_send_control(ServerControl::EditOutcome {
                    op_id,
                    outcome: EditOutcome::Rejected(EditRejectReason::Backpressure),
                })
                .unwrap();
        }
    }

    fn replay_connection(
        app: &mut App,
        content: &Arc<CompiledContent>,
        center: ChunkKey,
        missing: Option<ChunkKey>,
    ) -> ReplayPeer {
        let keys: Vec<_> = ChunkRange::around(center, 2).keys().collect();
        let slots = NonZeroUsize::new(keys.len()).unwrap();
        let bytes = NonZeroUsize::new(8 * 1024 * 1024).unwrap();
        let queue = QueueLimits {
            messages: slots,
            bytes,
        };
        let (client, mut server) = net::local_connection(LocalLimits {
            requests: queue,
            control: queue,
            chunks: queue,
        });
        let replica = ReplicaLimits {
            pending_batches: NonZeroUsize::MIN,
            chunks_per_batch: slots,
            staged_chunks: slots,
            staged_bytes: bytes,
            rebuild_bytes: bytes,
            confirmed_chunks: slots,
            confirmed_bytes: bytes,
            max_wait: Duration::from_secs(5),
        };
        let receive = ReceiveLimits {
            owned_bytes: bytes,
            construction_extra_bytes: 0,
        };
        let limits = ClientLimits {
            audit: ClientAuditLimits::for_replica(replica).unwrap(),
            groups: NonZeroUsize::MIN,
            pending_facts: slots,
            pending_fact_bytes: bytes,
            receive,
            receive_control: slots,
            receive_chunks: slots,
            send_control: slots,
            resync_attempts: NonZeroUsize::MIN,
            replica,
        };
        let run = run(1);
        let mut session = ClientSession::new(
            run,
            Arc::clone(content),
            SessionId::new(uuid::Uuid::from_u128(2)),
            limits,
            client,
        )
        .unwrap();
        let subscription = session.request(GROUP, center, 2, 0, 0, 0).unwrap();
        replica::install_client(app, session).unwrap();
        app.update();
        let ClientControl::Subscribe { request, .. } = server.try_receive(receive).unwrap() else {
            panic!("初次更新必须发出订阅");
        };
        let mut peer = ReplayPeer {
            server,
            receive,
            approval: InterestApproval::from_request(subscription, request, 2, 0).unwrap(),
            air: ContentChunk::new(Arc::clone(content), ChunkData::uniform(VoxelSample::AIR))
                .unwrap(),
        };
        let batch = peer.batch(
            1,
            BatchChange::Snapshot {
                at: CommitPoint::baseline(run),
            },
            keys.into_iter()
                .filter(|&key| Some(key) != missing)
                .collect(),
        );
        app.update();
        peer.assert_installed(batch);
        peer
    }

    fn replay_app() -> App {
        let mut app = App::new();
        let one = NonZeroUsize::MIN;
        let bytes = NonZeroUsize::new(8 * 1024 * 1024).unwrap();
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap(),
        );
        let display = NaturalDisplay::new(
            run(1),
            pool,
            DisplayLimits {
                max_targets: one,
                max_in_flight: one,
                max_input_bytes: bytes,
                max_meshes: one,
                max_mesh_bytes: bytes,
                max_build_bytes: bytes,
            },
        );
        let (runtime, _completion) =
            ClientRuntime::new(display, &Options::parse([]).unwrap().unwrap());
        app.insert_resource(runtime)
            .init_resource::<ButtonInput<KeyCode>>();
        crate::runtime::install(&mut app);
        // 使用正式接收、确认和几何阶段；测试只控制命令和远端回执，无需窗口或 GPU。
        app.configure_sets(
            Update,
            (
                ClientWork::Navigate.run_if(|| false),
                ClientWork::Edit.run_if(|| false),
                ClientWork::Demand.run_if(|| false),
                ClientWork::Upload.run_if(|| false),
            ),
        );
        app
    }

    fn submit_fixture_cell(
        app: &mut App,
        pos: WorldPos,
        mode: EditMode,
        condition: Precondition,
    ) -> OpId {
        let world = app.world_mut();
        let submission = world
            .resource_mut::<ClientSession>()
            .submit_edit_with_prediction(GROUP, EditShape::Voxel(pos), mode, condition)
            .unwrap();
        let op = submission.op;
        world.resource_scope(|world, mut state: Mut<EditInteractionState>| {
            state.note_submission(
                submission,
                &mut world.resource_mut::<ClientRuntime>(),
                Instant::now(),
            );
        });
        op
    }

    fn replay_material() -> (Arc<CompiledContent>, EditMode) {
        let pack = PackSource::parse(
            &format!(
                r#"{{"format_version":{},"id":"test","dependencies":[]}}"#,
                content::SOURCE_FORMAT_VERSION
            ),
            r#"[{"operation":"define","id":"test:rock","definition":{"kind":"natural"}}]"#,
        )
        .unwrap();
        let content = Arc::new(content::compile(&[pack]).unwrap());
        let mode = EditMode::Place(EditContent::Natural(
            content.natural_id("test:rock").unwrap(),
        ));
        (content, mode)
    }

    fn replay_session(app: &App) -> &ClientSession {
        app.world().resource::<ClientSession>()
    }

    fn events_for(app: &App, op: OpId) -> Vec<Stage> {
        app.world()
            .resource::<EditInteractionState>()
            .timing_events()
            .iter()
            .filter(|event| event.op == op)
            .map(|event| event.stage)
            .collect()
    }

    // B 首次前置失配；A 被拒后，B 在另一根块准备几何，合法的再次重放不重复计时。
    #[test]
    fn replay_records_first_geometry_ready_for_an_edit_on_a_new_root() {
        let mut app = replay_app();
        let (content, mode) = replay_material();
        let first = WorldPos::new(SpaceId(1), [8; 3]);
        let second = first.checked_offset([32, 0, 0]).unwrap();
        let third = first.checked_offset([0, 2, 0]).unwrap();
        let (first_root, second_root) = (ChunkKey::containing(first), ChunkKey::containing(second));
        assert_ne!(first_root, second_root);
        let mut peer = replay_connection(&mut app, &content, first_root, None);
        let a = submit_fixture_cell(&mut app, first, mode, Precondition::None);
        let b = submit_fixture_cell(
            &mut app,
            second,
            mode,
            Precondition::Expect {
                pos: first,
                content: EditContent::Natural(NaturalId(0)),
            },
        );
        let c = submit_fixture_cell(&mut app, third, mode, Precondition::None);
        for op in [a, c] {
            assert_eq!(
                events_for(&app, op),
                [Stage::Input, Stage::Prediction(Ok(true))]
            );
        }
        assert_eq!(
            events_for(&app, b),
            [
                Stage::Input,
                Stage::Prediction(Err(PredictionMiss::StateRejected))
            ]
        );
        app.update();
        peer.assert_submitted([a, b, c]);
        peer.reject(a);
        app.update();
        let view = replay_session(&app).presentation(GROUP).unwrap();
        assert!(view.predicts(second_root));
        let expected = [
            Stage::Input,
            Stage::Prediction(Err(PredictionMiss::StateRejected)),
            Stage::Prediction(Ok(true)),
        ];
        assert_eq!(events_for(&app, b), expected);
        let base = view.confirmed().at().unwrap();
        let target = base.next().unwrap();
        let batch = peer.batch(2, BatchChange::Delta { base, target }, vec![]);
        app.update();
        peer.assert_installed(batch);
        let session = replay_session(&app);
        assert_eq!(session.status(), ConnectionStatus::Online);
        let replayed = session.presentation(GROUP).unwrap();
        assert_eq!(replayed.confirmed().at(), Some(target));
        assert!(replayed.predicts(second_root));
        let Lookup::Known(root) = replayed.snapshot(second_root) else {
            panic!("B 的在途覆盖应已重放到新切点");
        };
        assert_eq!(root.changed_at(), target.next().unwrap());
        assert_eq!(events_for(&app, b), expected);
    }

    // 提交或重放时首次产生覆盖，缺邻块先报告不可用；同一订阅补齐后只记一次首次就绪。
    #[test]
    fn prediction_records_geometry_ready_when_a_later_batch_supplies_a_neighbor() {
        for replay in [false, true] {
            let mut app = replay_app();
            let (content, mode) = replay_material();
            let blocker_pos = WorldPos::new(SpaceId(1), [8; 3]);
            let pos = blocker_pos.checked_offset([32, 0, 0]).unwrap();
            let root = ChunkKey::containing(pos);
            let neighbor = root.checked_offset([1, 0, 0]).unwrap();
            let mut peer = replay_connection(&mut app, &content, root, Some(neighbor));
            let blocker = replay
                .then(|| submit_fixture_cell(&mut app, blocker_pos, mode, Precondition::None));
            let condition = if replay {
                Precondition::Expect {
                    pos: blocker_pos,
                    content: EditContent::Natural(NaturalId(0)),
                }
            } else {
                Precondition::None
            };
            let op = submit_fixture_cell(&mut app, pos, mode, condition);
            let mut expected = vec![Stage::Input];
            expected.push(Stage::Prediction(if replay {
                Err(PredictionMiss::StateRejected)
            } else {
                Ok(false)
            }));
            assert_eq!(events_for(&app, op), expected);
            app.update();
            peer.assert_submitted(blocker.into_iter().chain([op]));
            if let Some(blocker) = blocker {
                peer.reject(blocker);
                app.update();
                expected.push(Stage::Prediction(Ok(false)));
            }
            let view = replay_session(&app).presentation(GROUP).unwrap();
            assert!(view.predicts(root));
            assert!(matches!(view.snapshot(neighbor), Lookup::NotResident));
            assert_eq!(events_for(&app, op), expected);

            let base = view.confirmed().at().unwrap();
            let added = peer.batch(2, BatchChange::Range { base, target: base }, vec![neighbor]);
            app.update();
            peer.assert_installed(added);
            let session = replay_session(&app);
            assert_eq!(session.status(), ConnectionStatus::Online);
            let view = session.presentation(GROUP).unwrap();
            assert!(view.predicts(root));
            assert!(matches!(view.snapshot(neighbor), Lookup::Known(_)));
            expected.push(Stage::Prediction(Ok(true)));
            assert_eq!(events_for(&app, op), expected);

            let target = base.next().unwrap();
            let again = peer.batch(3, BatchChange::Delta { base, target }, vec![]);
            app.update();
            peer.assert_installed(again);
            assert_eq!(events_for(&app, op), expected);
        }
    }

    // B 失配后，同根块保留的 C 覆盖只能在补齐邻块时为 C 记录几何就绪。
    #[test]
    fn delayed_geometry_ready_belongs_only_to_the_active_same_root_edit() {
        let mut app = replay_app();
        let (content, mode) = replay_material();
        let a_pos = WorldPos::new(SpaceId(1), [8; 3]);
        let b_pos = a_pos.checked_offset([32, 0, 0]).unwrap();
        let c_pos = b_pos.checked_offset([0, 2, 0]).unwrap();
        let root = ChunkKey::containing(b_pos);
        let neighbor = root.checked_offset([1, 0, 0]).unwrap();
        let mut peer = replay_connection(&mut app, &content, root, Some(neighbor));
        let a = submit_fixture_cell(&mut app, a_pos, mode, Precondition::None);
        let b = submit_fixture_cell(
            &mut app,
            b_pos,
            mode,
            Precondition::Expect {
                pos: a_pos,
                content: EditContent::Natural(content.natural_id("test:rock").unwrap()),
            },
        );
        let c = submit_fixture_cell(&mut app, c_pos, mode, Precondition::None);
        let waiting = [Stage::Input, Stage::Prediction(Ok(false))];
        for op in [b, c] {
            assert_eq!(events_for(&app, op), waiting);
            assert_eq!(
                replay_session(&app).active_prediction_roots(GROUP, op),
                Some(&[root][..])
            );
        }
        app.update();
        peer.assert_submitted([a, b, c]);
        peer.reject(a);
        app.update();
        let session = replay_session(&app);
        let view = session.presentation(GROUP).unwrap();
        assert!(matches!(view.snapshot(neighbor), Lookup::NotResident));
        let base = view.confirmed().at().unwrap();
        let batch = peer.batch(2, BatchChange::Range { base, target: base }, vec![neighbor]);
        app.update();
        peer.assert_installed(batch);
        let session = replay_session(&app);
        assert_eq!(session.status(), ConnectionStatus::Online);
        let view = session.presentation(GROUP).unwrap();
        assert!(view.predicts(root));
        assert_eq!(session.active_prediction_roots(GROUP, b), Some(&[][..]));
        assert_eq!(session.active_prediction_roots(GROUP, c), Some(&[root][..]));
        assert_eq!(
            events_for(&app, c),
            [
                Stage::Input,
                Stage::Prediction(Ok(false)),
                Stage::Prediction(Ok(true))
            ]
        );
        assert_eq!(
            events_for(&app, b),
            waiting,
            "C 的几何不能记给仍在途但没有生效覆盖的 B"
        );
    }

    // 切换世界运行会清理旧提交与故障展示，保存故障下退出需二次确认且旧提交不遮挡新拒绝。
    #[test]
    fn edit_state_resets_across_runs_and_guards_exit_on_save_fault() {
        let r1 = run(1);
        let r2 = run(2);
        let at1 = CommitPoint::new(r1, CommitSeq::new(1));
        let mut state = EditInteractionState::default();
        state.reset_for_world(r1);
        state.last_applied = Some(at1);
        state.saved_watermark = Some(SavedWatermark::from_confirmed(at1));
        state.set_status("拒绝：目标格已占用".to_owned());
        let suffix = state.title_suffix(true, &Bindings::default()).unwrap();
        assert!(suffix.contains("提交 #1（已保存）"));
        assert!(suffix.contains("拒绝：目标格已占用"));
        assert!(
            state
                .title_suffix(false, &Bindings::default())
                .unwrap()
                .contains("提交 #1（已生效（临时世界））")
        );

        state.save_fault = Some("磁盘满".to_owned());
        assert!(!state.confirm_exit_on_save_fault());
        assert!(
            state
                .title_suffix(true, &Bindings::default())
                .unwrap()
                .contains("再次 Esc 或关闭窗口强制放弃退出")
        );
        assert!(state.confirm_exit_on_save_fault());

        state.reset_for_world(r2);
        assert_eq!(state.last_applied(), None);
        assert_eq!(
            state.title_suffix(true, &Bindings::default()),
            Some(EditTool::Cell.label().to_owned())
        );
        assert!(state.confirm_exit_on_save_fault());
    }
}
