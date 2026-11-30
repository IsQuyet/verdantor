use std::sync::Arc;

use content::{CompiledContent, ContentChunk};
use edit::{
    CheckedEdit, ChunkSource, EditCommand, EditMode, EditShape, OpId, Precondition,
    prepare_checked_command,
};
use net::EditOutcome;
use space::ChunkKey;
use voxel::Lookup;
use world_state::{ChunkSnapshot, ColumnVersion, CommitPoint};

use super::session::{ClientSession, Group};
use crate::{
    ClientError, ConfirmedView, GroupId, PredictedChange, PredictedSubmission, PredictionMiss,
    PresentationChanges, PresentationView, SyncState,
    changes::PendingChanges,
    presentation::{Overlay, combine_scope},
};

const MAX_PREDICTED_EDITS: usize = 8;
const MAX_PREDICTED_SAMPLES: u32 = 32_768;
const MAX_OVERLAY_CHUNKS: usize = 32;
const MAX_OVERLAY_BYTES: usize = 16 * 1024 * 1024;

struct PendingEdit {
    command: EditCommand,
    samples: u32,
    applied: Option<CommitPoint>,
    active_roots: Vec<ChunkKey>,
    first_cover: FirstCover,
}

// 证明与在途命令共存，每笔至多冻结一份；采用、拒绝或退出订阅时一并释放。
enum FirstCover {
    Waiting,
    Covered(Option<PredictedChange>),
}

#[derive(Default)]
pub(super) struct Prediction {
    pending: Vec<PendingEdit>,
    overlay: Arc<Overlay>,
    changes: PendingChanges,
}

impl Prediction {
    pub(super) fn clear(&mut self, limit: usize) {
        self.pending.clear();
        if !self.overlay.is_empty() {
            self.changes.record(self.overlay.keys().copied(), limit);
            self.overlay = Arc::default();
        }
    }

    fn append(
        &mut self,
        command: EditCommand,
        confirmed: &ConfirmedView,
        content: &Arc<CompiledContent>,
        limit: usize,
    ) -> Result<Vec<ChunkKey>, PredictionMiss> {
        let scope = command.scope().map_err(|_| PredictionMiss::Unavailable)?;
        let total: u32 = self.pending.iter().map(|edit| edit.samples).sum();
        let samples = scope.samples();
        if self.pending.len() == MAX_PREDICTED_EDITS || total + samples > MAX_PREDICTED_SAMPLES {
            return Err(PredictionMiss::Budget);
        }
        if !scope
            .chunks()
            .all(|key| matches!(confirmed.snapshot(key), Lookup::Known(_)))
        {
            return Err(PredictionMiss::Unavailable);
        }
        let at = local_point(confirmed, self.pending.len()).ok_or(PredictionMiss::Unavailable)?;
        let result: Result<Vec<_>, _> =
            match prepare(&self.overlay, confirmed, content, &command, at) {
                Ok(changed) if changed.is_empty() => Err(PredictionMiss::NoChange),
                Ok(changed) => {
                    let keys: Vec<_> = changed.iter().map(ChunkSnapshot::key).collect();
                    self.changes.record(keys.iter().copied(), limit);
                    install(Arc::make_mut(&mut self.overlay), changed);
                    Ok(keys)
                }
                Err(PredictionMiss::Unavailable) => return Err(PredictionMiss::Unavailable),
                Err(miss) => Err(miss),
            };
        // 是否记录在途命令，与当前输入能否产生覆盖分开。
        self.pending.push(PendingEdit {
            command,
            samples,
            applied: None,
            active_roots: result.as_deref().unwrap_or_default().to_vec(),
            first_cover: if result.is_ok() {
                FirstCover::Covered(None)
            } else {
                FirstCover::Waiting
            },
        });
        result
    }

    pub(super) fn receive(
        &mut self,
        op_id: OpId,
        outcome: EditOutcome,
        confirmed: &Arc<ConfirmedView>,
        content: &Arc<CompiledContent>,
        limit: usize,
    ) {
        let Some(index) = self
            .pending
            .iter()
            .position(|edit| edit.command.op_id == op_id)
        else {
            return;
        };
        if let EditOutcome::Applied { at } = outcome {
            self.pending[index].applied = Some(at);
            if !covered(confirmed, at) {
                return;
            }
        } else {
            self.pending.remove(index);
        }
        self.rebase(confirmed, content, limit);
    }

    pub(super) fn rebase(
        &mut self,
        confirmed: &Arc<ConfirmedView>,
        content: &Arc<CompiledContent>,
        limit: usize,
    ) {
        self.pending.retain(|edit| {
            !edit.applied.is_some_and(|at| covered(confirmed, at))
                && edit.command.scope().is_ok_and(|scope| {
                    scope
                        .chunks()
                        .all(|key| matches!(confirmed.snapshot(key), Lookup::Known(_)))
                })
        });
        if self.pending.is_empty() {
            self.clear(limit);
            return;
        }
        let mut next = Arc::new(Overlay::new());
        for (index, edit) in self.pending.iter_mut().enumerate() {
            edit.active_roots.clear();
            let Some(at) = local_point(confirmed, index) else {
                continue;
            };
            let Ok(changed) = prepare(&next, confirmed, content, &edit.command, at) else {
                continue;
            };
            if changed.is_empty() {
                continue;
            }
            edit.active_roots
                .extend(changed.iter().map(ChunkSnapshot::key));
            install(Arc::make_mut(&mut next), changed);
            if matches!(edit.first_cover, FirstCover::Waiting) {
                edit.first_cover = FirstCover::Covered(Some(PredictedChange {
                    view: PresentationView {
                        confirmed: Arc::clone(confirmed),
                        overlay: Arc::clone(&next),
                    },
                    changed: edit.active_roots.clone(),
                }));
            }
        }
        // 同一个暂定序号可在重放后代表不同的内容，因此重查新旧覆盖键的并集。
        self.changes
            .record(self.overlay.keys().chain(next.keys()).copied(), limit);
        self.overlay = next;
    }

    fn take_replays(&mut self) -> Vec<(OpId, PredictedChange)> {
        self.pending
            .iter_mut()
            .filter_map(|edit| {
                let FirstCover::Covered(replay) = &mut edit.first_cover else {
                    return None;
                };
                replay.take().map(|change| (edit.command.op_id, change))
            })
            .collect()
    }
}

fn covered(view: &ConfirmedView, at: CommitPoint) -> bool {
    view.at()
        .and_then(|observed| observed.compare(at).ok())
        .is_some_and(std::cmp::Ordering::is_ge)
}

fn local_point(view: &ConfirmedView, index: usize) -> Option<CommitPoint> {
    let mut point = view.at()?;
    for _ in 0..=index {
        point = point.next().ok()?;
    }
    Some(point)
}

struct PredictionSource<'a> {
    overlay: &'a Overlay,
    confirmed: &'a ConfirmedView,
}

impl PredictionSource<'_> {
    fn snapshot(&self, key: ChunkKey) -> Option<&ChunkSnapshot> {
        self.overlay
            .get(&key)
            .or_else(|| match self.confirmed.snapshot(key) {
                Lookup::Known(snapshot) => Some(snapshot),
                Lookup::NotResident => None,
            })
    }
}

impl ChunkSource for PredictionSource<'_> {
    fn chunk(&self, key: ChunkKey) -> Lookup<ContentChunk> {
        self.snapshot(key).map_or(Lookup::NotResident, |snapshot| {
            Lookup::Known(snapshot.data().clone())
        })
    }
}

fn prepare(
    overlay: &Overlay,
    confirmed: &ConfirmedView,
    content: &Arc<CompiledContent>,
    command: &EditCommand,
    at: CommitPoint,
) -> Result<Vec<ChunkSnapshot>, PredictionMiss> {
    let source = PredictionSource { overlay, confirmed };
    let candidate = match prepare_checked_command(command, content, &source)
        .map_err(|_| PredictionMiss::Unavailable)?
    {
        CheckedEdit::Candidate(candidate) => candidate,
        CheckedEdit::Rejected { .. } => return Err(PredictionMiss::StateRejected),
    };
    let mut chunks = overlay.len();
    let mut bytes = overlay.values().map(snapshot_bytes).sum::<usize>();
    let mut result = Vec::new();
    for update in candidate
        .verify_and_merge(content, &source)
        .map_err(|_| PredictionMiss::Unavailable)?
    {
        let previous = source
            .snapshot(update.key)
            .ok_or(PredictionMiss::Unavailable)?;
        let masks = candidate
            .write_patch(update.key)
            .ok_or(PredictionMiss::Unavailable)?
            .masks();
        let mut columns = previous.column_versions();
        for (column, mask) in columns.iter_mut().zip(masks) {
            if mask != 0 {
                *column = ColumnVersion::from_commit(at.seq());
            }
        }
        let snapshot = ChunkSnapshot::new(
            update.key,
            previous.generation(),
            update.data,
            columns,
            at,
            previous
                .brick_changes()
                .advanced(at.seq(), masks)
                .map_err(|_| PredictionMiss::Unavailable)?,
        )
        .map_err(|_| PredictionMiss::Unavailable)?;
        if let Some(replaced) = overlay.get(&update.key) {
            bytes -= snapshot_bytes(replaced);
        } else {
            chunks += 1;
        }
        bytes += snapshot_bytes(&snapshot);
        result.push(snapshot);
    }
    if chunks > MAX_OVERLAY_CHUNKS || bytes > MAX_OVERLAY_BYTES {
        return Err(PredictionMiss::Budget);
    }
    Ok(result)
}

fn snapshot_bytes(snapshot: &ChunkSnapshot) -> usize {
    snapshot.data().data().memory_usage().total_bytes()
}

fn install(overlay: &mut Overlay, chunks: Vec<ChunkSnapshot>) {
    overlay.extend(
        chunks
            .into_iter()
            .map(|snapshot| (snapshot.key(), snapshot)),
    );
}

impl Group {
    pub(super) fn prediction_active(&self) -> bool {
        self.desired.is_some()
            && self.replica.state() == SyncState::Following
            && self.replica.subscription() == self.replica.confirmed().subscription()
    }

    pub(super) fn reconcile_prediction(&mut self, content: &Arc<CompiledContent>, limit: usize) {
        if self.prediction_active() {
            self.prediction
                .rebase(self.replica.confirmed(), content, limit);
        } else {
            self.prediction.clear(limit);
        }
    }

    fn presentation(&self) -> PresentationView {
        PresentationView {
            confirmed: Arc::clone(self.replica.confirmed()),
            overlay: Arc::clone(&self.prediction.overlay),
        }
    }
}

impl ClientSession {
    /// 提交编辑并交回该操作独立的预测结果与冻结表现凭证；预测未接纳时仍提交原命令。
    ///
    /// # Errors
    ///
    /// 与 [`Self::submit_edit`] 的连接和队列拒绝条件相同。
    pub fn submit_edit_with_prediction(
        &mut self,
        id: GroupId,
        shape: EditShape,
        mode: EditMode,
        precondition: Precondition,
    ) -> Result<PredictedSubmission, ClientError> {
        let op_id = self.submit_edit(shape, mode, precondition)?;
        let command = EditCommand {
            op_id,
            shape,
            mode,
            precondition,
        };
        Ok(self.predicted_submission(id, command))
    }

    /// 将玩家选取意图排队发送，并用同一解析命令生成本地预测。
    ///
    /// # Errors
    ///
    /// 连接或编辑队列不可用、操作号耗尽、选取不满足工具目标要求或命令参数非法时返回错误。
    pub fn submit_picked_edit_with_prediction(
        &mut self,
        id: GroupId,
        intent: net::PickIntent,
    ) -> Result<PredictedSubmission, ClientError> {
        let (op_id, command) = self.submit_outbound_edit(|op_id| {
            let command = intent
                .action
                .command(op_id, &intent.expected)
                .map_err(ClientError::PickedEdit)?
                .ok_or(ClientError::PickedEditTargetMissing)?;
            let outbound = super::edit::OutboundEdit::Picked {
                op_id,
                intent: Box::new(intent),
            };
            Ok((outbound, command))
        })?;
        debug_assert_eq!(op_id, command.op_id);
        Ok(self.predicted_submission(id, command))
    }

    fn predicted_submission(&mut self, id: GroupId, command: EditCommand) -> PredictedSubmission {
        let op_id = command.op_id;
        let prediction = if let Some(group) = self
            .groups
            .get_mut(&id)
            .filter(|group| group.prediction_active())
        {
            #[cfg(feature = "profiling")]
            let _span = tracing::info_span!(target: "verdantor::profiling", "replica.edit.predict", op = ?op_id).entered();
            group
                .prediction
                .append(
                    command,
                    group.replica.confirmed(),
                    &self.content,
                    self.limits.replica.confirmed_chunks.get(),
                )
                .map(|changed| PredictedChange {
                    view: group.presentation(),
                    changed,
                })
        } else {
            Err(PredictionMiss::Unavailable)
        };
        PredictedSubmission {
            op: op_id,
            prediction,
        }
    }

    /// 获取本组当前的冻结表现输入，包含该组仍有效的本地预测。
    #[must_use]
    pub fn presentation(&self, id: GroupId) -> Option<PresentationView> {
        self.groups.get(&id).map(Group::presentation)
    }

    /// 向表现消费方交接确认与本地预测变化，合并出最新输入的一份重查义务。
    ///
    /// 与 [`Self::take_changes`] 共用确认变化交接；每组表现消费方使用其中一个入口。
    pub fn take_presentation_changes(&mut self, id: GroupId) -> Option<PresentationChanges> {
        let group = self.groups.get_mut(&id)?;
        let confirmed = group.replica.take_changes().map(|changes| changes.scope);
        let predicted = group.prediction.changes.take_scope();
        let scope = combine_scope(
            confirmed,
            predicted,
            self.limits.replica.confirmed_chunks.get(),
        )?;
        Some(PresentationChanges {
            view: group.presentation(),
            scope,
        })
    }

    /// 获取该操作在当前预测中实际改变的根块，按提交或本轮重放的结果更新。
    ///
    /// `Some(&[])` 表示操作仍在预测队列中，但本轮没有写入；`None` 表示该组当前
    /// 没有追踪此操作的预测。该结果与首次覆盖的冻结凭证各自独立。
    #[must_use]
    pub fn active_prediction_roots(&self, id: GroupId, op: OpId) -> Option<&[ChunkKey]> {
        let group = self
            .groups
            .get(&id)
            .filter(|group| group.prediction_active())?;
        group
            .prediction
            .pending
            .iter()
            .find(|edit| edit.command.op_id == op)
            .map(|edit| edit.active_roots.as_slice())
    }

    /// 取走仍在途、在重放时首次产生覆盖的操作凭证，按重放顺序交接。
    ///
    /// 凭证冻结在该笔覆盖安装时，后续命令写入与同帧合并重查均不改变它。
    /// 每笔最多交接一次；命令先终止或预测组退出时丢弃尚未取走的凭证。
    pub fn take_replayed_predictions(&mut self, id: GroupId) -> Vec<(OpId, PredictedChange)> {
        self.groups
            .get_mut(&id)
            .map_or_else(Vec::new, |group| group.prediction.take_replays())
    }

    pub(super) fn receive_edit_outcome(
        &mut self,
        op_id: OpId,
        outcome: EditOutcome,
    ) -> Result<(), crate::ClientFault> {
        self.edit.receive_outcome(self.run, op_id, outcome)?;
        let limit = self.limits.replica.confirmed_chunks.get();
        for group in self
            .groups
            .values_mut()
            .filter(|group| group.prediction_active())
        {
            group.prediction.receive(
                op_id,
                outcome,
                group.replica.confirmed(),
                &self.content,
                limit,
            );
        }
        Ok(())
    }
}
