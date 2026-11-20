use std::{
    cmp::Ordering,
    collections::{BTreeMap, HashMap},
    sync::{Arc, Weak},
    time::Instant,
};

use bevy_ecs::prelude::Resource;
use content::CompiledContent;
use net::{
    BatchChange, BatchId, BatchManifest, ChunkResult, ClientControl, HoldingBoundary,
    ServerControl, SubscriptionId,
};
use space::ChunkKey;
use voxel::{BrickPosition, ChunkIndex, ColumnKind};
use world_state::{
    ChunkSnapshot, ChunkTarget, ChunkUpdate, ChunkUpdateKind, CommitPoint, UpdateResolution,
    WorldRun,
};

use crate::{
    ConfirmedView, PreparedBatch, ReplicaError, ReplicaLimits, ViewChanges,
    changes::PendingChanges, directory::ConfirmedDirectory, view::ViewPosition,
};

/// 范围退出后的本地载荷策略，不改变服务端维护合同。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExitPolicy {
    /// 退出时实际丢弃载荷，并随采用事实报告。
    #[default]
    Discard,
    /// 保留为不再维护的缓存，不能作为当前维护视图读取。
    Cache,
}

/// 当前订阅的同步状态，与旧确认视图是否仍可读分别表达。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyncState {
    /// 尚未采用本次订阅的首次完整快照。
    AwaitingSnapshot,
    /// 已建立基底，可沿完整事务链前进。
    Following,
    /// 当前生命周期失效，须以新订阅建立完整边界。
    NeedsResync,
}

/// 一条入站消息的处置，不以接收成功表示已采用。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReceiveOutcome {
    /// 已装配或暂存，等待完整性与采用屏障。
    Staged,
    /// 身份、来源及内容均与仍在装配的结果一致。
    Duplicate,
    /// 旧订阅、已结束批次或失效生命周期，没有修改当前状态。
    Stale,
}

/// 候选在采用屏障中的处置。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdoptOutcome {
    /// 完整视图已一次替换。
    Applied(BatchId),
    /// 候选的订阅、基底或所属实例已失效。
    Stale,
}

/// 从装配事实派生的统计，不含外部持有的视图。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplicaStats {
    /// 等待中的批次数，包括数据先到的批次。
    pub pending_batches: usize,
    /// 等待中的区域数。
    pub staged_chunks: usize,
    /// 装配区当前保守计费字节数。
    pub staged_bytes: usize,
    /// 当前发布视图的区域数。
    pub confirmed_chunks: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RepairStatus {
    None,
    Queued,
    Sent,
}

enum PendingPayload {
    Full {
        target: ChunkTarget,
        snapshot: ChunkSnapshot,
    },
    Patch {
        update: ChunkUpdate,
        ready: Option<ChunkSnapshot>,
    },
}

struct PendingChunk {
    payload: PendingPayload,
    repair: RepairStatus,
    checked_against: Weak<ConfirmedView>,
}

impl PendingChunk {
    fn new(update: ChunkUpdate) -> Result<Self, ReplicaError> {
        let payload = if update.kind() == ChunkUpdateKind::Full {
            match resolve_update(&update, None)? {
                UpdateResolution::Ready(snapshot) => PendingPayload::Full {
                    target: update.target().clone(),
                    snapshot,
                },
                UpdateResolution::MissingBase => return Err(ReplicaError::SourceMismatch),
            }
        } else {
            PendingPayload::Patch {
                update,
                ready: None,
            }
        };
        Ok(Self {
            payload,
            repair: RepairStatus::None,
            checked_against: Weak::new(),
        })
    }

    fn target(&self) -> &ChunkTarget {
        match &self.payload {
            PendingPayload::Full { target, .. } => target,
            PendingPayload::Patch { update, .. } => update.target(),
        }
    }

    fn ready(&self) -> Option<&ChunkSnapshot> {
        match &self.payload {
            PendingPayload::Full { snapshot, .. } => Some(snapshot),
            PendingPayload::Patch { ready, .. } => ready.as_ref(),
        }
    }

    fn heap_bytes(&self) -> Option<usize> {
        match &self.payload {
            PendingPayload::Full { target, snapshot } => target
                .memory_usage()
                .heap_bytes
                .checked_add(snapshot_heap_bytes(snapshot)),
            PendingPayload::Patch { update, ready } => update
                .memory_usage()
                .heap_bytes
                .checked_add(ready.as_ref().map_or(0, snapshot_heap_bytes)),
        }
    }

    fn resolve(&mut self, confirmed: &Arc<ConfirmedView>) -> Result<usize, ReplicaError> {
        if Weak::ptr_eq(&self.checked_against, &Arc::downgrade(confirmed)) {
            return Ok(0);
        }
        let key = self.target().key();
        let intact = confirmed
            .directory
            .held(key)
            .filter(|held| held.snapshot.revision_id() == held.revision)
            .zip(confirmed.observed_at(key));
        let mut added = 0;
        if let PendingPayload::Patch { update, ready } = &mut self.payload
            && ready.is_none()
            && self.repair == RepairStatus::None
        {
            match resolve_update(
                update,
                intact.map(|(held, observed)| (&held.snapshot, observed)),
            )? {
                UpdateResolution::Ready(snapshot) => {
                    added = snapshot_heap_bytes(&snapshot);
                    *ready = Some(snapshot);
                }
                UpdateResolution::MissingBase => self.repair = RepairStatus::Queued,
            }
        }
        if let (Some((previous, observed)), Some(snapshot)) = (intact, self.ready()) {
            // 只有旧安装凭据失效才失去继承证明，发送过修复请求本身不放宽历史。
            validate_replacement(&previous.snapshot, snapshot, observed)?;
        }
        self.checked_against = Arc::downgrade(confirmed);
        Ok(added)
    }
}

struct Pending {
    manifest: Option<BatchManifest>,
    chunks: HashMap<ChunkKey, PendingChunk>,
    started: Instant,
    // 仅由本所有者的接纳方法维护，完整重算模型见测试，不参与事实或身份判断。
    charged_bytes: usize,
}

impl Pending {
    fn new(started: Instant) -> Self {
        Self {
            manifest: None,
            chunks: HashMap::new(),
            started,
            charged_bytes: size_of::<Self>(),
        }
    }

    fn install_manifest(
        &mut self,
        manifest: BatchManifest,
    ) -> Result<ReceiveOutcome, ReplicaError> {
        if let Some(previous) = &self.manifest {
            return if *previous == manifest {
                Ok(ReceiveOutcome::Duplicate)
            } else {
                Err(ReplicaError::InvalidManifest)
            };
        }
        for chunk in self.chunks.values() {
            validate_target(&manifest, chunk.target())?;
            if let PendingPayload::Patch { update, .. } = &chunk.payload {
                validate_base(&manifest, update)?;
            }
        }
        let charged_bytes = self
            .charged_bytes
            .checked_add(manifest.heap_bytes())
            .ok_or(ReplicaError::Capacity)?;
        self.manifest = Some(manifest);
        self.charged_bytes = charged_bytes;
        Ok(ReceiveOutcome::Staged)
    }

    fn insert_chunk(&mut self, update: ChunkUpdate) -> Result<ReceiveOutcome, ReplicaError> {
        if let Some(manifest) = &self.manifest {
            validate_result(manifest, &update)?;
        }
        let key = update.key();
        if let Some(previous) = self.chunks.get(&key) {
            if previous.target() != update.target() {
                return Err(ReplicaError::ConflictingResult { key });
            }
            match (&previous.payload, update.kind()) {
                (PendingPayload::Full { .. }, ChunkUpdateKind::Patch) => {
                    // 仅验证目标描述，不声称验证了不再需要的补丁载荷。
                    return Ok(ReceiveOutcome::Stale);
                }
                (PendingPayload::Patch { update: stored, .. }, ChunkUpdateKind::Patch) => {
                    return if *stored == update {
                        Ok(ReceiveOutcome::Duplicate)
                    } else {
                        Err(ReplicaError::ConflictingResult { key })
                    };
                }
                (_, ChunkUpdateKind::Full) => {}
            }
        }
        let next = PendingChunk::new(update)?;
        let mut charged_bytes = self.charged_bytes;
        if let Some(previous) = self.chunks.get(&key) {
            if let (Some(previous), Some(next)) = (previous.ready(), next.ready())
                && !same_result(previous, next)
            {
                return Err(ReplicaError::ConflictingResult { key });
            }
            if matches!(previous.payload, PendingPayload::Full { .. }) {
                return Ok(ReceiveOutcome::Duplicate);
            }
            charged_bytes = charged_bytes
                .checked_sub(previous.heap_bytes().ok_or(ReplicaError::Capacity)?)
                .ok_or(ReplicaError::Capacity)?;
        } else {
            charged_bytes = charged_bytes
                .checked_add(size_of::<(ChunkKey, PendingChunk)>())
                .ok_or(ReplicaError::Capacity)?;
        }
        charged_bytes = charged_bytes
            .checked_add(next.heap_bytes().ok_or(ReplicaError::Capacity)?)
            .ok_or(ReplicaError::Capacity)?;
        self.chunks.insert(key, next);
        self.charged_bytes = charged_bytes;
        Ok(ReceiveOutcome::Staged)
    }

    fn resolve_chunks(&mut self, confirmed: &Arc<ConfirmedView>) -> Result<bool, ReplicaError> {
        let mut complete = true;
        for chunk in self.chunks.values_mut() {
            let added = chunk.resolve(confirmed)?;
            self.charged_bytes = self
                .charged_bytes
                .checked_add(added)
                .ok_or(ReplicaError::Capacity)?;
            complete &= chunk.ready().is_some();
        }
        Ok(complete)
    }

    const fn charged_bytes(&self) -> usize {
        self.charged_bytes
    }
}

/// 一个完整订阅组的确认副本，由客户端线程独占写入。
///
/// 只接收共享协议中的事实，不持有生成器或权威世界引用。跨组事务须先由
/// 供给方建立覆盖全部参与结果的完整组，不能拆成多个独立采用的半事务。
#[derive(Resource)]
pub struct Replica {
    run: WorldRun,
    content: Arc<CompiledContent>,
    subscription: SubscriptionId,
    limits: ReplicaLimits,
    state: SyncState,
    announced: Option<(u64, CommitPoint)>,
    pending: BTreeMap<u64, Pending>,
    confirmed: Arc<ConfirmedView>,
    changes: PendingChanges,
    prepared: Weak<()>,
    exit_policy: ExitPolicy,
}

impl Replica {
    /// 建立尚无确认基底的副本，编号只能由提供的不可变内容上下文解释。
    #[must_use]
    pub fn new(
        run: WorldRun,
        content: Arc<CompiledContent>,
        subscription: SubscriptionId,
        limits: ReplicaLimits,
    ) -> Self {
        Self {
            run,
            content,
            subscription,
            limits,
            state: SyncState::AwaitingSnapshot,
            announced: None,
            pending: BTreeMap::new(),
            confirmed: Arc::new(ConfirmedView {
                position: ViewPosition::Awaiting(subscription),
                directory: ConfirmedDirectory::default(),
            }),
            changes: PendingChanges::new(),
            prepared: Weak::new(),
            exit_policy: ExitPolicy::default(),
        }
    }

    /// 本实例的运行来源。
    #[must_use]
    pub const fn run_id(&self) -> WorldRun {
        self.run
    }

    /// 当前请求生命周期，旧确认视图可能仍来自此前生命周期。
    #[must_use]
    pub const fn subscription(&self) -> SubscriptionId {
        self.subscription
    }

    /// 当前装配状态。
    #[must_use]
    pub const fn state(&self) -> SyncState {
        self.state
    }

    /// 取得可跨任务保留的完整已发布视图。
    #[must_use]
    pub const fn confirmed(&self) -> &Arc<ConfirmedView> {
        &self.confirmed
    }

    /// 向唯一消费方交接合并变化，同时绑定当前最新确认视图。
    ///
    /// 首次交接和完整快照替换要求完整重查。取走后，未完成义务由消费方保留。
    /// 没有待交接变化时返回 None，纯观察切点推进以空键集合交接。
    pub fn take_changes(&mut self) -> Option<ViewChanges> {
        self.changes.take(&self.confirmed)
    }

    /// 设置后续范围退出时的载荷策略，不追溯改变已准备候选。
    pub fn set_exit_policy(&mut self, policy: ExitPolicy) {
        self.exit_policy = policy;
    }

    pub(crate) fn discard(&mut self, keys: &[ChunkKey]) -> Result<(), ReplicaError> {
        let mut directory = self.confirmed.directory.clone();
        let mut discarded = Vec::new();
        for &key in keys {
            if directory.discard(key)? {
                discarded.push(key);
            }
        }
        if discarded.is_empty() {
            return Ok(());
        }
        self.confirmed = Arc::new(ConfirmedView {
            position: self.confirmed.position,
            directory,
        });
        self.changes
            .record(discarded, self.limits.confirmed_chunks.get());
        self.prepared = Weak::new();
        Ok(())
    }

    /// 同一连接内重新订阅，整体作废旧装配，保留旧确认视图直到新组准备完成。
    ///
    /// # Errors
    ///
    /// 会话改变或序号没有严格前进时不改变任何状态。重连由新会话建立新副本。
    pub fn restart(&mut self, subscription: SubscriptionId) -> Result<(), ReplicaError> {
        if subscription.session() != self.subscription.session()
            || subscription.serial() <= self.subscription.serial()
        {
            return Err(ReplicaError::SubscriptionReuse);
        }
        self.pending.clear();
        self.prepared = Weak::new();
        self.announced = None;
        self.subscription = subscription;
        self.state = SyncState::AwaitingSnapshot;
        Ok(())
    }

    fn active(&self, id: BatchId) -> bool {
        id.subscription() == self.subscription && self.state != SyncState::NeedsResync
    }

    /// 在本组被取消或连接断开时作废装配及候选，保留最后的完整确认视图。
    ///
    /// 迟到消息不能重新激活本生命周期，恢复须以新订阅调用 restart。
    pub fn invalidate(&mut self) {
        self.pending.clear();
        self.prepared = Weak::new();
        self.state = SyncState::NeedsResync;
    }

    pub(crate) fn freeze_candidates(&mut self) {
        self.prepared = Weak::new();
    }

    /// 主动推进等待预算，即使连接当前无消息也可使超时装配失效。
    pub fn expire(&mut self, now: Instant) -> bool {
        if self
            .pending
            .values()
            .any(|batch| now.saturating_duration_since(batch.started) >= self.limits.max_wait)
        {
            self.invalidate();
            true
        } else {
            false
        }
    }

    /// 接收可靠有序清单或取消，不发布任何区域。
    ///
    /// # Errors
    ///
    /// 来源、基底、完整性、容量或等待预算错误时使整个当前组失效，保留旧确认视图。
    pub fn receive_control(
        &mut self,
        control: ServerControl,
        now: Instant,
    ) -> Result<ReceiveOutcome, ReplicaError> {
        let id = match &control {
            ServerControl::Manifest(manifest) => manifest.id(),
            ServerControl::Cancelled(id) => *id,
            ServerControl::AuditBegin { .. }
            | ServerControl::AuditRead { .. }
            | ServerControl::AuditFinish { .. }
            | ServerControl::AuditClosed { .. } => return Err(ReplicaError::InvalidManifest),
        };
        if !self.active(id) {
            return Ok(ReceiveOutcome::Stale);
        }
        if self.expire(now) {
            return Err(ReplicaError::TimedOut);
        }
        let result = match control {
            ServerControl::Manifest(manifest) => self.receive_manifest(manifest, now),
            ServerControl::Cancelled(id) => {
                if self.pending.contains_key(&id.serial().get())
                    || self
                        .announced
                        .is_none_or(|(last, _)| id.serial().get() > last)
                {
                    self.invalidate();
                    Ok(ReceiveOutcome::Staged)
                } else {
                    Ok(ReceiveOutcome::Stale)
                }
            }
            ServerControl::AuditBegin { .. }
            | ServerControl::AuditRead { .. }
            | ServerControl::AuditFinish { .. }
            | ServerControl::AuditClosed { .. } => Err(ReplicaError::InvalidManifest),
        };
        if result.is_err() {
            self.invalidate();
        }
        result
    }

    fn receive_manifest(
        &mut self,
        manifest: BatchManifest,
        now: Instant,
    ) -> Result<ReceiveOutcome, ReplicaError> {
        let serial = manifest.id().serial().get();
        if let Some(pending) = self.pending.get_mut(&serial)
            && pending.manifest.is_some()
        {
            return pending.install_manifest(manifest);
        }
        if self.announced.is_some_and(|(last, _)| serial <= last) {
            return Ok(ReceiveOutcome::Stale);
        }
        let target = manifest.change().target();
        if target.run() != self.run
            || manifest.required().len() > self.limits.chunks_per_batch.get()
            || manifest.unmaintained().len() > self.limits.confirmed_chunks.get()
        {
            return Err(if target.run() == self.run {
                ReplicaError::Capacity
            } else {
                ReplicaError::InvalidManifest
            });
        }
        match (self.announced, manifest.change()) {
            (None, BatchChange::Snapshot { at }) => {
                if let Some(previous) = self.confirmed.at()
                    && !matches!(
                        at.compare(previous),
                        Ok(Ordering::Equal | Ordering::Greater)
                    )
                {
                    return Err(ReplicaError::InvalidManifest);
                }
            }
            (
                Some((_, previous)),
                BatchChange::Delta { base, .. } | BatchChange::Range { base, .. },
            ) if previous == base => {}
            (_, BatchChange::Delta { .. } | BatchChange::Range { .. }) => {
                return Err(ReplicaError::BaseMismatch);
            }
            (Some(_), BatchChange::Snapshot { .. }) => return Err(ReplicaError::InvalidManifest),
        }
        // 跳过的批号不可能再有有序清单，仅丢弃其未声明暂存，不删改已声明事务。
        self.pending
            .retain(|&id, pending| id >= serial || pending.manifest.is_some());
        self.pending
            .entry(serial)
            .or_insert_with(|| Pending::new(now))
            .install_manifest(manifest)?;
        self.check_staging()?;
        self.announced = Some((serial, target));
        Ok(ReceiveOutcome::Staged)
    }

    /// 接收可先于清单到达的区域结果，只进入有界装配区。
    ///
    /// # Errors
    ///
    /// 同身份冲突、来源或必要集合不符、容量或超时错误使整个组失效。
    pub fn receive_chunk(
        &mut self,
        result: ChunkResult,
        now: Instant,
    ) -> Result<ReceiveOutcome, ReplicaError> {
        if !self.active(result.batch) {
            return Ok(ReceiveOutcome::Stale);
        }
        if self.expire(now) {
            return Err(ReplicaError::TimedOut);
        }
        let received = self.stage_chunk(result, now);
        if received.is_err() {
            self.invalidate();
        }
        received
    }

    fn stage_chunk(
        &mut self,
        result: ChunkResult,
        now: Instant,
    ) -> Result<ReceiveOutcome, ReplicaError> {
        let serial = result.batch.serial().get();
        if !self.pending.contains_key(&serial)
            && self.announced.is_some_and(|(last, _)| serial <= last)
        {
            return Ok(ReceiveOutcome::Stale);
        }
        let update = result.update;
        if update.changed_at().run() != self.run || update.content().id() != self.content.id() {
            return Err(ReplicaError::SourceMismatch);
        }
        let outcome = self
            .pending
            .entry(serial)
            .or_insert_with(|| Pending::new(now))
            .insert_chunk(update)?;
        self.check_staging()?;
        Ok(outcome)
    }

    fn usage(&self) -> Option<(usize, usize)> {
        self.pending
            .values()
            .try_fold((0_usize, 0_usize), |(chunks, bytes), pending| {
                Some((
                    chunks.checked_add(pending.chunks.len())?,
                    bytes.checked_add(pending.charged_bytes())?,
                ))
            })
    }

    fn check_staging(&self) -> Result<(), ReplicaError> {
        let (chunks, bytes) = self.usage().ok_or(ReplicaError::Capacity)?;
        if self.pending.len() > self.limits.pending_batches.get()
            || self
                .pending
                .values()
                .any(|pending| pending.chunks.len() > self.limits.chunks_per_batch.get())
            || chunks > self.limits.staged_chunks.get()
            || bytes > self.limits.staged_bytes.get()
        {
            return Err(ReplicaError::Capacity);
        }
        Ok(())
    }

    /// 为控制流中首个完整批次构造候选，不修改已发布视图。
    ///
    /// 同时最多发出一个候选凭证，丢弃凭证后可重新准备。调用方在配套交互状态
    /// 准备完成后调用 adopt，显示网格不属于本屏障的等待条件。
    ///
    /// # Errors
    ///
    /// 区域回退、结果冲突、确认容量或等待预算不满足时使整个装配组失效。
    pub fn prepare(&mut self, now: Instant) -> Result<Option<PreparedBatch>, ReplicaError> {
        if self.expire(now) {
            return Err(ReplicaError::TimedOut);
        }
        if self.state == SyncState::NeedsResync || self.prepared.upgrade().is_some() {
            return Ok(None);
        }
        let result = self.build_candidate();
        match result {
            Ok(Some(candidate)) => {
                self.prepared = Arc::downgrade(&candidate.marker);
                Ok(Some(candidate))
            }
            Ok(None) => Ok(None),
            Err(error) => {
                self.invalidate();
                Err(error)
            }
        }
    }

    fn build_candidate(&mut self) -> Result<Option<PreparedBatch>, ReplicaError> {
        let Some((&serial, pending)) = self
            .pending
            .iter_mut()
            .find(|(_, pending)| pending.manifest.is_some())
        else {
            return Ok(None);
        };
        if let Some(manifest) = &pending.manifest
            && let BatchChange::Delta { base, .. } | BatchChange::Range { base, .. } =
                manifest.change()
            && self.confirmed.at() != Some(base)
        {
            return Err(ReplicaError::BaseMismatch);
        }
        // 后批的基底可能来自尚未采用的前批，只能解析当前链首。
        let resolved = pending.resolve_chunks(&self.confirmed)?;
        self.check_staging()?;
        let pending = &self.pending[&serial];
        let Some(manifest) = &pending.manifest else {
            return Ok(None);
        };
        if !resolved || pending.chunks.len() != manifest.required().len() {
            return Ok(None);
        }
        let mut directory = match manifest.change() {
            BatchChange::Snapshot { .. } => ConfirmedDirectory::default(),
            BatchChange::Delta { .. } | BatchChange::Range { .. } => {
                self.confirmed.directory.clone()
            }
        };
        let mut discarded = Vec::new();
        for &key in manifest.unmaintained() {
            let base = self.confirmed.at().ok_or(ReplicaError::BaseMismatch)?;
            if directory.exit(key, base, self.exit_policy)? {
                discarded.push(key);
            }
        }
        for chunk in pending.chunks.values() {
            let Some(snapshot) = chunk.ready() else {
                return Ok(None);
            };
            directory.install(
                snapshot.clone(),
                chunk.target().revision(),
                manifest.change().target(),
            )?;
        }
        directory.check_capacity(self.limits)?;
        Ok(Some(PreparedBatch {
            marker: Arc::new(()),
            base: Arc::clone(&self.confirmed),
            view: Arc::new(ConfirmedView {
                position: ViewPosition::Adopted(HoldingBoundary::new(
                    manifest.id(),
                    manifest.change().target(),
                )),
                directory,
            }),
            batch: manifest.id(),
            discarded: discarded.into_boxed_slice(),
        }))
    }

    /// 在调用方的独占采用屏障中一次发布完整候选，失败候选不得安装配套交互状态。
    ///
    /// # Errors
    ///
    /// 等待预算耗尽时保留旧视图并要求重新同步。失效或其他实例凭证返回 Stale。
    pub fn adopt(
        &mut self,
        candidate: PreparedBatch,
        now: Instant,
    ) -> Result<AdoptOutcome, ReplicaError> {
        if !self.active(candidate.batch)
            || !Weak::ptr_eq(&self.prepared, &Arc::downgrade(&candidate.marker))
            || !Arc::ptr_eq(&self.confirmed, &candidate.base)
        {
            return Ok(AdoptOutcome::Stale);
        }
        if self.expire(now) {
            return Err(ReplicaError::TimedOut);
        }
        let Some(pending) = self.pending.remove(&candidate.batch.serial().get()) else {
            return Ok(AdoptOutcome::Stale);
        };
        let Some(manifest) = pending.manifest else {
            return Ok(AdoptOutcome::Stale);
        };
        match manifest.change() {
            BatchChange::Snapshot { .. } => self.changes.reset(),
            BatchChange::Delta { .. } | BatchChange::Range { .. } => self.changes.record(
                manifest
                    .required()
                    .iter()
                    .chain(manifest.unmaintained())
                    .copied(),
                self.limits.confirmed_chunks.get(),
            ),
        }
        self.confirmed = candidate.view;
        self.prepared = Weak::new();
        self.state = SyncState::Following;
        Ok(AdoptOutcome::Applied(candidate.batch))
    }

    pub(crate) fn next_repair(&self) -> Option<ClientControl> {
        // 只有 prepare 的链首解析能登记 Queued，后批不会提前请求尚未采用的基底。
        self.pending.values().find_map(|pending| {
            let manifest = pending.manifest.as_ref()?;
            pending.chunks.values().find_map(|chunk| {
                (chunk.repair == RepairStatus::Queued).then_some(ClientControl::MissingBase {
                    batch: manifest.id(),
                    key: chunk.target().key(),
                    target: chunk.target().revision(),
                })
            })
        })
    }

    pub(crate) fn repair_sent(&mut self, control: &ClientControl) {
        let ClientControl::MissingBase { batch, key, target } = control else {
            return;
        };
        if !self.active(*batch) {
            return;
        }
        if let Some(pending) = self.pending.get_mut(&batch.serial().get())
            && let Some(chunk) = pending.chunks.get_mut(key)
            && chunk.target().revision() == *target
            && chunk.repair == RepairStatus::Queued
        {
            chunk.repair = RepairStatus::Sent;
        }
    }

    /// 当前装配与发布目录的统计。
    #[must_use]
    pub fn stats(&self) -> ReplicaStats {
        // 接纳后始终通过 checked 预算校验，此处的饱和值仅用于诊断内部不变量损坏。
        let (staged_chunks, staged_bytes) = self.usage().unwrap_or((usize::MAX, usize::MAX));
        ReplicaStats {
            pending_batches: self.pending.len(),
            staged_chunks,
            staged_bytes,
            confirmed_chunks: self.confirmed.len(),
        }
    }
}

fn resolve_update(
    update: &ChunkUpdate,
    base: Option<(&ChunkSnapshot, CommitPoint)>,
) -> Result<UpdateResolution, ReplicaError> {
    update
        .resolve(base)
        .map_err(|error| ReplicaError::InvalidUpdate {
            key: update.key(),
            error,
        })
}

fn snapshot_heap_bytes(snapshot: &ChunkSnapshot) -> usize {
    snapshot.data().data().memory_usage().heap_bytes
        + snapshot.brick_changes().memory_usage().heap_bytes
}

fn validate_result(manifest: &BatchManifest, update: &ChunkUpdate) -> Result<(), ReplicaError> {
    validate_target(manifest, update.target())?;
    validate_base(manifest, update)
}

fn validate_target(manifest: &BatchManifest, target: &ChunkTarget) -> Result<(), ReplicaError> {
    if !manifest.contains(target.key()) {
        return Err(ReplicaError::UnexpectedChunk { key: target.key() });
    }
    if !matches!(
        target.changed_at().compare(manifest.change().target()),
        Ok(Ordering::Less | Ordering::Equal)
    ) {
        return Err(ReplicaError::SourceMismatch);
    }
    Ok(())
}

fn validate_base(manifest: &BatchManifest, update: &ChunkUpdate) -> Result<(), ReplicaError> {
    if update.base().is_some_and(|base| {
        !matches!(
            base.observed.compare(manifest.change().target()),
            Ok(Ordering::Less | Ordering::Equal)
        )
    }) {
        return Err(ReplicaError::SourceMismatch);
    }
    Ok(())
}

fn validate_replacement(
    previous: &ChunkSnapshot,
    next: &ChunkSnapshot,
    observed: CommitPoint,
) -> Result<(), ReplicaError> {
    let conflict = ReplicaError::ConflictingResult { key: next.key() };
    if previous.changed_at().run() != observed.run()
        || next.changed_at().run() != observed.run()
        || previous.generation() != next.generation()
    {
        return Err(conflict);
    }
    match next.changed_at().compare(previous.changed_at()) {
        Ok(Ordering::Greater) => {}
        Ok(Ordering::Equal) if same_result(previous, next) => return Ok(()),
        _ => return Err(conflict),
    }
    let differences = previous.data().data().differing_bricks(next.data().data());
    for column in [ColumnKind::Natural, ColumnKind::Block, ColumnKind::Liquid] {
        for position in BrickPosition::all() {
            let before = previous.brick_changes().at(column, position).value();
            let after = next.brick_changes().at(column, position).value();
            let differs = differences[column.index()] & (1 << position.linear()) != 0;
            // 已确认区间中的事实不可追改，只有切点之后的新变化才能替换槽位历史。
            let unchanged = after == before && !differs;
            let advanced = after > observed.seq().value();
            if !unchanged && !advanced {
                return Err(conflict);
            }
        }
    }
    if [ColumnKind::Natural, ColumnKind::Block, ColumnKind::Liquid]
        .into_iter()
        .any(|column| previous.same_column(next, column) && differences[column.index()] != 0)
    {
        return Err(conflict);
    }
    Ok(())
}

fn same_result(left: &ChunkSnapshot, right: &ChunkSnapshot) -> bool {
    if left.key() != right.key()
        || left.generation() != right.generation()
        || left.changed_at() != right.changed_at()
        || left.column_versions() != right.column_versions()
        || left.brick_changes() != right.brick_changes()
        || left.data().content().id() != right.data().content().id()
    {
        return false;
    }
    let left = left.data().data();
    let right = right.data().data();
    [ColumnKind::Natural, ColumnKind::Block, ColumnKind::Liquid]
        .into_iter()
        .all(|column| left.shares_column(right, column))
        || ChunkIndex::all().all(|index| left.get(index) == right.get(index))
}

#[cfg(test)]
mod tests {
    use std::{
        num::{NonZeroU64, NonZeroUsize},
        time::Duration,
    };

    use content::{ContentChunk, compile};
    use net::SessionId;
    use space::SpaceId;
    use voxel::{ChunkData, NaturalId, NaturalSample, VoxelSample};
    use world_state::{GenerationId, RunEpoch, WorldId};

    use super::*;

    fn run() -> WorldRun {
        WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: RunEpoch::FIRST,
        }
    }

    fn subscription(serial: u64) -> SubscriptionId {
        SubscriptionId::new(
            SessionId::new(uuid::Uuid::from_u128(2)),
            NonZeroU64::new(serial).unwrap(),
        )
    }

    fn batch(subscription: SubscriptionId, serial: u64) -> BatchId {
        BatchId::new(subscription, NonZeroU64::new(serial).unwrap())
    }

    fn key(x: i64) -> ChunkKey {
        ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap()
    }

    fn snapshot(x: i64, mixed: bool) -> ChunkSnapshot {
        let data = ChunkData::from_fn(|index| {
            if mixed && index == ChunkIndex::new(0).unwrap() {
                VoxelSample {
                    natural: NaturalSample::new(NaturalId(0), 200).unwrap(),
                    ..VoxelSample::AIR
                }
            } else {
                VoxelSample::AIR
            }
        });
        ChunkSnapshot::baseline(
            run(),
            key(x),
            GenerationId::from_hash(blake3::hash(b"pending-accounting")),
            ContentChunk::new(Arc::new(compile(&[]).unwrap()), data).unwrap(),
        )
    }

    fn manifest(subscription: SubscriptionId, serial: u64, keys: &[i64]) -> BatchManifest {
        BatchManifest::new(
            batch(subscription, serial),
            BatchChange::Snapshot {
                at: CommitPoint::baseline(run()),
            },
            keys.iter().map(|&x| key(x)).collect(),
        )
        .unwrap()
    }

    // 独立从权威容器重算原计费口径，不调用任何派生计费方法。
    fn recomputed_bytes(pending: &Pending) -> usize {
        let metadata = pending
            .manifest
            .as_ref()
            .map_or(0, BatchManifest::heap_bytes);
        pending
            .chunks
            .values()
            .fold(size_of::<Pending>() + metadata, |bytes, chunk| {
                bytes
                    + size_of::<(ChunkKey, PendingChunk)>()
                    + match &chunk.payload {
                        PendingPayload::Full { target, snapshot } => {
                            target.memory_usage().heap_bytes
                                + snapshot.data().data().memory_usage().heap_bytes
                                + snapshot.brick_changes().memory_usage().heap_bytes
                        }
                        PendingPayload::Patch { update, ready } => {
                            update.memory_usage().heap_bytes
                                + ready.as_ref().map_or(0, |snapshot| {
                                    snapshot.data().data().memory_usage().heap_bytes
                                        + snapshot.brick_changes().memory_usage().heap_bytes
                                })
                        }
                    }
            })
    }

    fn assert_accounting(replica: &Replica) {
        let bytes = replica
            .pending
            .values()
            .map(|pending| {
                let expected = recomputed_bytes(pending);
                assert_eq!(pending.charged_bytes(), expected);
                expected
            })
            .sum::<usize>();
        let chunks = replica
            .pending
            .values()
            .map(|pending| pending.chunks.len())
            .sum::<usize>();
        assert_eq!(replica.usage(), Some((chunks, bytes)));
        assert_eq!(replica.stats().staged_bytes, bytes);
        assert_eq!(replica.stats().staged_chunks, chunks);
    }

    fn limits() -> ReplicaLimits {
        ReplicaLimits {
            pending_batches: NonZeroUsize::new(16).unwrap(),
            chunks_per_batch: NonZeroUsize::new(8).unwrap(),
            staged_chunks: NonZeroUsize::new(64).unwrap(),
            staged_bytes: NonZeroUsize::new(1_000_000).unwrap(),
            confirmed_chunks: NonZeroUsize::new(8).unwrap(),
            confirmed_bytes: NonZeroUsize::new(1_000_000).unwrap(),
            max_wait: Duration::from_secs(5),
        }
    }

    // 清单及唯一结果每次接纳都与完整重算一致而重复不重复收费。
    #[test]
    fn manifest_and_unique_results_match_recomputed_charges_without_double_counting_duplicates() {
        let now = Instant::now();
        let mut pending = Pending::new(now);
        assert_eq!(pending.charged_bytes(), recomputed_bytes(&pending));
        let first = snapshot(0, true);
        pending
            .insert_chunk(ChunkUpdate::full(first.clone()))
            .unwrap();
        assert_eq!(pending.charged_bytes(), recomputed_bytes(&pending));
        let before = pending.charged_bytes();
        assert_eq!(
            pending.insert_chunk(ChunkUpdate::full(first)),
            Ok(ReceiveOutcome::Duplicate)
        );
        assert_eq!(pending.charged_bytes(), before);
        let manifest = manifest(subscription(1), 1, &[0, 1]);
        pending.install_manifest(manifest.clone()).unwrap();
        assert_eq!(pending.charged_bytes(), recomputed_bytes(&pending));
        let before = pending.charged_bytes();
        assert_eq!(
            pending.install_manifest(manifest),
            Ok(ReceiveOutcome::Duplicate)
        );
        assert_eq!(pending.charged_bytes(), before);
        pending
            .insert_chunk(ChunkUpdate::full(snapshot(1, false)))
            .unwrap();
        assert_eq!(pending.charged_bytes(), recomputed_bytes(&pending));
        assert_eq!(pending.started, now);
    }

    // 拒绝冲突结果与错误清单不修改容器和缓存。
    #[test]
    fn conflicting_results_and_invalid_manifests_preserve_containers_and_charges() {
        let mut pending = Pending::new(Instant::now());
        pending
            .insert_chunk(ChunkUpdate::full(snapshot(0, false)))
            .unwrap();
        let before = pending.charged_bytes();
        assert_eq!(
            pending.insert_chunk(ChunkUpdate::full(snapshot(0, true))),
            Err(ReplicaError::ConflictingResult { key: key(0) })
        );
        assert_eq!(pending.chunks.len(), 1);
        assert_eq!(pending.charged_bytes(), before);
        assert_eq!(
            pending.install_manifest(manifest(subscription(1), 1, &[1])),
            Err(ReplicaError::UnexpectedChunk { key: key(0) })
        );
        assert!(pending.manifest.is_none());
        assert_eq!(pending.charged_bytes(), recomputed_bytes(&pending));
        pending
            .install_manifest(manifest(subscription(1), 1, &[0]))
            .unwrap();
        let before = pending.charged_bytes();
        assert_eq!(
            pending.install_manifest(manifest(subscription(1), 1, &[0, 1])),
            Err(ReplicaError::InvalidManifest)
        );
        assert_eq!(
            pending.insert_chunk(ChunkUpdate::full(snapshot(1, true))),
            Err(ReplicaError::UnexpectedChunk { key: key(1) })
        );
        assert_eq!(pending.charged_bytes(), before);
        assert_eq!(pending.charged_bytes(), recomputed_bytes(&pending));
    }

    // 计费加法失败先于所有者事实修改。
    #[test]
    fn accounting_overflow_precedes_owner_state_changes() {
        let mut pending = Pending::new(Instant::now());
        // 无法靠实际分配逼近 usize 上限，故只向私有派生字段注入算术边界。
        pending.charged_bytes = usize::MAX;
        assert_eq!(
            pending.insert_chunk(ChunkUpdate::full(snapshot(0, false))),
            Err(ReplicaError::Capacity)
        );
        assert!(pending.chunks.is_empty());
        assert_eq!(pending.charged_bytes(), usize::MAX);
        assert_eq!(
            pending.install_manifest(manifest(subscription(1), 1, &[0])),
            Err(ReplicaError::Capacity)
        );
        assert!(pending.manifest.is_none());
        assert_eq!(pending.charged_bytes(), usize::MAX);
    }

    // 范围退出列表与目录对象都进入暂存计费，重复清单不重复计费。
    #[test]
    fn range_manifest_charges_membership_and_exit_list_once() {
        let now = Instant::now();
        let at = CommitPoint::baseline(run());
        let control = BatchManifest::range(
            batch(subscription(1), 2),
            at,
            at,
            vec![key(2)],
            vec![key(0), key(1)],
        )
        .unwrap();
        let mut pending = Pending::new(now);
        pending.install_manifest(control.clone()).unwrap();
        let exact =
            size_of::<Pending>() + 2 * size_of::<Box<[ChunkKey]>>() + 3 * size_of::<ChunkKey>();
        assert_eq!(pending.charged_bytes(), exact);
        assert_eq!(
            pending.install_manifest(control),
            Ok(ReceiveOutcome::Duplicate)
        );
        assert_eq!(pending.charged_bytes(), exact);
    }

    // 跳号清理原子采用取消重订阅与失效同步销毁派生账目。
    #[test]
    fn skipped_batches_adoption_cancellation_restart_and_invalidation_clear_derived_charges() {
        let now = Instant::now();
        let mut replica = Replica::new(
            run(),
            Arc::new(compile(&[]).unwrap()),
            subscription(1),
            limits(),
        );
        let receive = |replica: &mut Replica, serial, x| {
            replica
                .receive_chunk(
                    ChunkResult {
                        batch: batch(replica.subscription(), serial),
                        update: world_state::ChunkUpdate::full(snapshot(x, true)),
                    },
                    now,
                )
                .unwrap();
            assert_accounting(replica);
        };
        receive(&mut replica, 1, 0);
        receive(&mut replica, 3, 2);
        replica
            .receive_control(
                ServerControl::Manifest(manifest(subscription(1), 2, &[1])),
                now,
            )
            .unwrap();
        assert!(!replica.pending.contains_key(&1));
        assert_accounting(&replica);
        receive(&mut replica, 2, 1);
        let prepared = replica.prepare(now).unwrap().unwrap();
        assert_accounting(&replica);
        assert_eq!(
            replica.adopt(prepared, now),
            Ok(AdoptOutcome::Applied(batch(subscription(1), 2)))
        );
        assert_eq!(replica.pending.len(), 1);
        assert_accounting(&replica);
        replica
            .receive_control(ServerControl::Cancelled(batch(subscription(1), 3)), now)
            .unwrap();
        assert_accounting(&replica);
        assert_eq!(replica.stats().staged_bytes, 0);
        replica.restart(subscription(2)).unwrap();
        receive(&mut replica, 1, 0);
        replica.restart(subscription(3)).unwrap();
        assert_accounting(&replica);
        receive(&mut replica, 1, 0);
        replica.invalidate();
        assert_accounting(&replica);
    }

    fn at(sequence: u64) -> CommitPoint {
        CommitPoint::new(run(), world_state::CommitSeq::new(sequence))
    }

    fn changed(previous: &ChunkSnapshot, sequence: u64, index: u16, density: u8) -> ChunkSnapshot {
        let changed = ChunkIndex::new(index).unwrap();
        let data = ChunkData::from_fn(|index| {
            if index == changed {
                VoxelSample {
                    natural: NaturalSample::new(NaturalId(0), density).unwrap(),
                    ..VoxelSample::AIR
                }
            } else {
                previous.data().data().get(index)
            }
        });
        let differences = previous.data().data().differing_bricks(&data);
        ChunkSnapshot::new(
            previous.key(),
            previous.generation(),
            ContentChunk::new(Arc::clone(previous.data().content()), data).unwrap(),
            [
                world_state::ColumnVersion::from_commit(at(sequence).seq()),
                world_state::ColumnVersion::BASELINE,
                world_state::ColumnVersion::BASELINE,
            ],
            at(sequence),
            previous
                .brick_changes()
                .advanced(at(sequence).seq(), differences)
                .unwrap(),
        )
        .unwrap()
    }

    fn confirmed_replica(now: Instant, snapshot: ChunkSnapshot) -> Replica {
        let mut replica = Replica::new(
            run(),
            Arc::new(compile(&[]).unwrap()),
            subscription(1),
            limits(),
        );
        replica
            .receive_control(
                ServerControl::Manifest(manifest(subscription(1), 1, &[0])),
                now,
            )
            .unwrap();
        replica
            .receive_chunk(
                ChunkResult {
                    batch: batch(subscription(1), 1),
                    update: ChunkUpdate::full(snapshot),
                },
                now,
            )
            .unwrap();
        let candidate = replica.prepare(now).unwrap().unwrap();
        replica.adopt(candidate, now).unwrap();
        replica
    }

    fn corrupted_unselected_brick(base: &ChunkSnapshot) -> ChunkSnapshot {
        let changed = ChunkIndex::from_coords([voxel::BRICK_EDGE, 0, 0]).unwrap();
        let data = ChunkData::from_fn(|index| {
            if index == changed {
                VoxelSample {
                    natural: NaturalSample::new(NaturalId(0), 180).unwrap(),
                    ..VoxelSample::AIR
                }
            } else {
                base.data().data().get(index)
            }
        });
        ChunkSnapshot::baseline(
            run(),
            base.key(),
            base.generation(),
            ContentChunk::new(Arc::clone(base.data().content()), data).unwrap(),
        )
    }

    fn delta_manifest() -> ServerControl {
        ServerControl::Manifest(
            BatchManifest::new(
                batch(subscription(1), 2),
                BatchChange::Delta {
                    base: at(0),
                    target: at(1),
                },
                vec![key(0)],
            )
            .unwrap(),
        )
    }

    // 安装凭据不随损坏载荷改写，缺失证明只修复该冻结目标而不是追认坏版本。
    #[test]
    fn corrupt_held_payload_requires_full_repair_against_installed_revision() {
        let now = Instant::now();
        let base = snapshot(0, false);
        let target = changed(&base, 1, 0, 200);
        let mut replica = confirmed_replica(now, base.clone());
        let installed = replica.confirmed.directory.held(key(0)).unwrap().revision;
        // 仅注入载荷失配，刻意保留原安装 revision 以核对恢复模型。
        Arc::get_mut(&mut replica.confirmed)
            .unwrap()
            .directory
            .corrupt_payload(corrupted_unselected_brick(&base));
        let old = Arc::clone(&replica.confirmed);
        replica.receive_control(delta_manifest(), now).unwrap();
        replica
            .receive_chunk(
                ChunkResult {
                    batch: batch(subscription(1), 2),
                    update: ChunkUpdate::patch(
                        &target,
                        world_state::ChunkBase::new(&base, at(0)).unwrap(),
                    )
                    .unwrap(),
                },
                now,
            )
            .unwrap();
        assert!(replica.prepare(now).unwrap().is_none());
        assert!(Arc::ptr_eq(&replica.confirmed, &old));
        assert_eq!(
            replica.confirmed.directory.held(key(0)).unwrap().revision,
            installed
        );
        let repair = replica.next_repair().unwrap();
        assert_eq!(
            repair,
            ClientControl::MissingBase {
                batch: batch(subscription(1), 2),
                key: key(0),
                target: target.revision_id()
            }
        );
        replica.repair_sent(&repair);
        assert!(replica.next_repair().is_none());
        replica
            .receive_chunk(
                ChunkResult {
                    batch: batch(subscription(1), 2),
                    update: ChunkUpdate::full(target.clone()),
                },
                now,
            )
            .unwrap();
        let candidate = replica.prepare(now).unwrap().unwrap();
        assert_eq!(
            candidate.view.directory.held(key(0)).unwrap().revision,
            target.revision_id()
        );
        replica.adopt(candidate, now).unwrap();
        assert_eq!(
            replica
                .confirmed
                .directory
                .held(key(0))
                .unwrap()
                .snapshot
                .revision_id(),
            target.revision_id()
        );
        assert_accounting(&replica);
    }

    // 旧 H 完整时错误 expected 不能授权追改已确认历史，即使先收到 MissingBase。
    #[test]
    fn wrong_server_base_does_not_authorize_rewriting_intact_confirmed_history() {
        let now = Instant::now();
        let base = snapshot(0, false);
        let mut replica = confirmed_replica(now, base.clone());
        let target = ChunkSnapshot::new(
            base.key(),
            base.generation(),
            snapshot(0, true).data().clone(),
            [
                world_state::ColumnVersion::from_commit(at(1).seq()),
                world_state::ColumnVersion::BASELINE,
                world_state::ColumnVersion::BASELINE,
            ],
            at(1),
            world_state::BrickChanges::BASELINE,
        )
        .unwrap();
        let wrong = world_state::ChunkBase {
            observed: at(0),
            revision: snapshot(0, true).revision_id(),
        };
        replica.receive_control(delta_manifest(), now).unwrap();
        replica
            .receive_chunk(
                ChunkResult {
                    batch: batch(subscription(1), 2),
                    update: ChunkUpdate::patch(&target, wrong).unwrap(),
                },
                now,
            )
            .unwrap();
        assert!(replica.prepare(now).unwrap().is_none());
        let repair = replica.next_repair().unwrap();
        replica.repair_sent(&repair);
        replica
            .receive_chunk(
                ChunkResult {
                    batch: batch(subscription(1), 2),
                    update: ChunkUpdate::full(target),
                },
                now,
            )
            .unwrap();
        assert_eq!(
            replica.prepare(now).unwrap_err(),
            ReplicaError::ConflictingResult { key: key(0) }
        );
        assert_eq!(
            replica.confirmed.directory.held(key(0)).unwrap().revision,
            base.revision_id()
        );
        assert_eq!(
            replica
                .confirmed
                .directory
                .held(key(0))
                .unwrap()
                .snapshot
                .revision_id(),
            base.revision_id()
        );
    }

    // 全量先到也须按旧安装凭据判断完整性，不要求先产生修复控制消息。
    #[test]
    fn independently_verified_full_can_replace_corrupt_payload_without_prior_feedback() {
        let now = Instant::now();
        let base = snapshot(0, false);
        let target = changed(&base, 1, 0, 200);
        let corrupt = corrupted_unselected_brick(&base);
        let mut replica = confirmed_replica(now, base);
        Arc::get_mut(&mut replica.confirmed)
            .unwrap()
            .directory
            .corrupt_payload(corrupt);
        replica.receive_control(delta_manifest(), now).unwrap();
        replica
            .receive_chunk(
                ChunkResult {
                    batch: batch(subscription(1), 2),
                    update: ChunkUpdate::full(target.clone()),
                },
                now,
            )
            .unwrap();
        let candidate = replica.prepare(now).unwrap().unwrap();
        assert!(replica.next_repair().is_none());
        replica.adopt(candidate, now).unwrap();
        assert_eq!(
            replica.confirmed.directory.held(key(0)).unwrap().revision,
            target.revision_id()
        );
    }

    // 修复状态跟随唯一 entry，不重复计费且失效与重订阅自然清理。
    #[test]
    fn repair_status_is_bounded_idempotent_and_cleared_with_pending_lifecycle() {
        let now = Instant::now();
        let base = snapshot(0, false);
        let target = changed(&base, 1, 0, 200);
        let mut replica = confirmed_replica(now, base.clone());
        replica.discard(&[key(0)]).unwrap();
        replica.receive_control(delta_manifest(), now).unwrap();
        replica
            .receive_chunk(
                ChunkResult {
                    batch: batch(subscription(1), 2),
                    update: ChunkUpdate::patch(
                        &target,
                        world_state::ChunkBase::new(&base, at(0)).unwrap(),
                    )
                    .unwrap(),
                },
                now,
            )
            .unwrap();
        assert!(replica.prepare(now).unwrap().is_none());
        let queued = replica.next_repair().unwrap();
        let stats = replica.stats();
        assert_eq!(stats.staged_chunks, 1);
        for _ in 0..3 {
            assert!(replica.prepare(now).unwrap().is_none());
            assert_eq!(replica.next_repair(), Some(queued.clone()));
            assert_eq!(replica.stats(), stats);
            assert_accounting(&replica);
        }
        replica.repair_sent(&queued);
        for _ in 0..3 {
            assert!(replica.prepare(now).unwrap().is_none());
            assert!(replica.next_repair().is_none());
            assert_eq!(replica.stats(), stats);
        }
        replica.restart(subscription(2)).unwrap();
        assert!(replica.next_repair().is_none());
        replica.repair_sent(&queued);
        assert_eq!(replica.stats().staged_bytes, 0);
    }

    // 空增量只替换组切点，H/M 根及旧视图均保持共享且观察值由各自切点派生。
    #[test]
    fn empty_delta_advances_group_cut_without_copying_directory_roots() {
        let now = Instant::now();
        let mut replica = confirmed_replica(now, snapshot(0, false));
        let previous = Arc::clone(replica.confirmed());
        replica
            .receive_control(
                ServerControl::Manifest(
                    BatchManifest::new(
                        batch(subscription(1), 2),
                        BatchChange::Delta {
                            base: at(0),
                            target: at(7),
                        },
                        Vec::new(),
                    )
                    .unwrap(),
                ),
                now,
            )
            .unwrap();
        let candidate = replica.prepare(now).unwrap().unwrap();
        assert!(
            candidate
                .view
                .directory
                .shares_held_root(&previous.directory)
        );
        assert!(
            candidate
                .view
                .directory
                .shares_maintained_root(&previous.directory)
        );
        assert_eq!(candidate.view.observed_at(key(0)), Some(at(7)));
        assert_eq!(candidate.view.len(), 1);
        assert!(!candidate.view.is_empty());
        assert_eq!(previous.observed_at(key(0)), Some(at(0)));
        assert!(Arc::ptr_eq(replica.confirmed(), &previous));
        replica.adopt(candidate, now).unwrap();
        assert_eq!(replica.confirmed().at(), Some(at(7)));
        assert!(
            replica
                .confirmed
                .directory
                .shares_held_root(&previous.directory)
        );
        assert!(
            replica
                .confirmed
                .directory
                .shares_maintained_root(&previous.directory)
        );
    }

    // 小丢弃仅修改 H 路径，M、切点与旧视图保留，原候选仍被作废。
    #[test]
    fn discard_changes_only_held_root_and_invalidates_candidate() {
        let now = Instant::now();
        let mut replica = confirmed_replica(now, snapshot(0, false));
        replica
            .receive_control(
                ServerControl::Manifest(
                    BatchManifest::new(
                        batch(subscription(1), 2),
                        BatchChange::Delta {
                            base: at(0),
                            target: at(1),
                        },
                        Vec::new(),
                    )
                    .unwrap(),
                ),
                now,
            )
            .unwrap();
        let candidate = replica.prepare(now).unwrap().unwrap();
        let previous = Arc::clone(replica.confirmed());
        replica.discard(&[key(0), key(0), key(99)]).unwrap();
        assert!(
            !replica
                .confirmed
                .directory
                .shares_held_root(&previous.directory)
        );
        assert!(
            replica
                .confirmed
                .directory
                .shares_maintained_root(&previous.directory)
        );
        assert_eq!(replica.confirmed().at(), Some(at(0)));
        assert!(replica.confirmed().maintains(key(0)));
        assert!(replica.confirmed().is_empty());
        assert_eq!(replica.confirmed().held_len(), 0);
        assert_eq!(replica.confirmed().observed_at(key(0)), None);
        assert_eq!(previous.len(), 1);
        assert_eq!(previous.observed_at(key(0)), Some(at(0)));
        assert_eq!(replica.adopt(candidate, now), Ok(AdoptOutcome::Stale));
    }

    // 真实容器大小计入精确容量且共享载荷不跨结果扣减。
    #[test]
    fn exact_capacity_includes_real_container_sizes_without_deducting_shared_payloads() {
        let now = Instant::now();
        let first = snapshot(0, true);
        let second =
            ChunkSnapshot::baseline(run(), key(1), first.generation(), first.data().clone());
        let control = manifest(subscription(1), 1, &[0, 1]);
        let mut pending = Pending::new(now);
        pending.install_manifest(control.clone()).unwrap();
        pending
            .insert_chunk(ChunkUpdate::full(first.clone()))
            .unwrap();
        pending
            .insert_chunk(ChunkUpdate::full(second.clone()))
            .unwrap();
        let exact = recomputed_bytes(&pending);
        assert_eq!(
            exact,
            size_of::<Pending>()
                + control.heap_bytes()
                + 2 * (size_of::<(ChunkKey, PendingChunk)>()
                    + ChunkUpdate::full(first.clone())
                        .target()
                        .memory_usage()
                        .heap_bytes
                    + first.data().data().memory_usage().heap_bytes
                    + first.brick_changes().memory_usage().heap_bytes)
        );
        for capacity in [exact, exact - 1] {
            let mut limits = limits();
            limits.staged_bytes = NonZeroUsize::new(capacity).unwrap();
            let mut replica = Replica::new(
                run(),
                Arc::new(compile(&[]).unwrap()),
                subscription(1),
                limits,
            );
            replica
                .receive_control(ServerControl::Manifest(control.clone()), now)
                .unwrap();
            replica
                .receive_chunk(
                    ChunkResult {
                        batch: control.id(),
                        update: world_state::ChunkUpdate::full(first.clone()),
                    },
                    now,
                )
                .unwrap();
            let result = replica.receive_chunk(
                ChunkResult {
                    batch: control.id(),
                    update: world_state::ChunkUpdate::full(second.clone()),
                },
                now,
            );
            if capacity == exact {
                assert_eq!(result, Ok(ReceiveOutcome::Staged));
                assert_eq!(replica.stats().staged_bytes, exact);
            } else {
                assert_eq!(result, Err(ReplicaError::Capacity));
                assert_eq!(replica.stats().staged_bytes, 0);
            }
            assert_accounting(&replica);
        }
    }
}
