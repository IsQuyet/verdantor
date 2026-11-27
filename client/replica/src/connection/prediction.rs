use std::sync::Arc;

use content::{CompiledContent, ContentChunk};
use edit::{ChunkSource, EditCommand, EditMode, EditShape, OpId, Precondition, prepare_command};
use net::EditOutcome;
use space::ChunkKey;
use voxel::Lookup;
use world_state::{ChunkSnapshot, ColumnVersion, CommitPoint};

use super::session::{ClientSession, Group};
use crate::{
    ClientError, ConfirmedView, GroupId, PresentationChanges, PresentationView, SyncState,
    changes::PendingChanges,
    presentation::{Overlay, combine_scope},
};

const MAX_PREDICTED_EDITS: usize = 8;
const MAX_PREDICTED_SAMPLES: u32 = 32_768;
const MAX_OVERLAY_CHUNKS: usize = 32;
const MAX_OVERLAY_BYTES: usize = 16 * 1024 * 1024;

#[derive(Clone, Copy)]
struct PendingEdit {
    command: EditCommand,
    samples: u32,
    applied: Option<CommitPoint>,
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
    ) {
        let Ok(scope) = command.scope() else {
            return;
        };
        let total: u32 = self.pending.iter().map(|edit| edit.samples).sum();
        let samples = scope.samples();
        if self.pending.len() == MAX_PREDICTED_EDITS
            || total + samples > MAX_PREDICTED_SAMPLES
            || !scope
                .chunks()
                .all(|key| matches!(confirmed.snapshot(key), Lookup::Known(_)))
        {
            return;
        }
        let Some(at) = local_point(confirmed, self.pending.len()) else {
            return;
        };
        if let Some(changed) = prepare(&self.overlay, confirmed, content, &command, at)
            && !changed.is_empty()
        {
            self.changes
                .record(changed.iter().map(ChunkSnapshot::key), limit);
            install(Arc::make_mut(&mut self.overlay), changed);
            self.pending.push(PendingEdit {
                command,
                samples,
                applied: None,
            });
        }
    }

    pub(super) fn receive(
        &mut self,
        op_id: OpId,
        outcome: EditOutcome,
        confirmed: &ConfirmedView,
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
        confirmed: &ConfirmedView,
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
        let mut next = Overlay::new();
        for (index, edit) in self.pending.iter().enumerate() {
            let Some(at) = local_point(confirmed, index) else {
                break;
            };
            if let Some(changed) = prepare(&next, confirmed, content, &edit.command, at) {
                install(&mut next, changed);
            }
        }
        // 同一个暂定序号可在重放后代表不同的内容，因此重查新旧覆盖键的并集。
        self.changes
            .record(self.overlay.keys().chain(next.keys()).copied(), limit);
        self.overlay = Arc::new(next);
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
) -> Option<Vec<ChunkSnapshot>> {
    let source = PredictionSource { overlay, confirmed };
    let candidate = prepare_command(command, content, &source).ok()?;
    let mut chunks = overlay.len();
    let mut bytes = overlay.values().map(snapshot_bytes).sum::<usize>();
    let mut result = Vec::new();
    for update in candidate.verify_and_merge(content, &source).ok()? {
        let previous = source.snapshot(update.key)?;
        let masks = candidate.write_patch(update.key)?.masks();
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
            previous.brick_changes().advanced(at.seq(), masks).ok()?,
        )
        .ok()?;
        if let Some(replaced) = overlay.get(&update.key) {
            bytes -= snapshot_bytes(replaced);
        } else {
            chunks += 1;
        }
        bytes += snapshot_bytes(&snapshot);
        result.push(snapshot);
    }
    (chunks <= MAX_OVERLAY_CHUNKS && bytes <= MAX_OVERLAY_BYTES).then_some(result)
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
    /// 提交编辑并尝试在指定组立即计算本地表现。预测的容量或输入不足时仍提交原命令。
    ///
    /// # Errors
    ///
    /// 与 [`Self::submit_edit`] 的连接和队列拒绝条件相同。
    pub fn submit_predicted_edit(
        &mut self,
        id: GroupId,
        shape: EditShape,
        mode: EditMode,
        precondition: Precondition,
    ) -> Result<OpId, ClientError> {
        let op_id = self.submit_edit(shape, mode, precondition)?;
        if let Some(group) = self
            .groups
            .get_mut(&id)
            .filter(|group| group.prediction_active())
        {
            #[cfg(feature = "profiling")]
            let _span = tracing::info_span!(target: "verdantor::profiling", "replica.edit.predict", op = ?op_id).entered();
            group.prediction.append(
                EditCommand {
                    op_id,
                    shape,
                    mode,
                    precondition,
                },
                group.replica.confirmed(),
                &self.content,
                self.limits.replica.confirmed_chunks.get(),
            );
        }
        Ok(op_id)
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
