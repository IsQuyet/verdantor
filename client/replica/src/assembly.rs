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
    ChunkBase, ChunkResolvePlan, ChunkSnapshot, ChunkTarget, ChunkUpdate, ChunkUpdateKind,
    CommitPoint, PreparedChunkResolve, UpdateError, WorldRun,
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
        update: Option<ChunkUpdate>,
        base: Option<ChunkBase>,
        ready: Option<ChunkSnapshot>,
    },
    Cached {
        target: ChunkTarget,
    },
}

struct PendingChunk {
    payload: PendingPayload,
    target: Option<ChunkTarget>,
    repair: RepairStatus,
    checked_against: Weak<ConfirmedView>,
}

impl PendingChunk {
    fn patch(update: ChunkUpdate) -> Self {
        let base = update.base();
        Self {
            payload: PendingPayload::Patch {
                update: Some(update),
                base,
                ready: None,
            },
            target: None,
            repair: RepairStatus::None,
            checked_against: Weak::new(),
        }
    }

    fn full(target: ChunkTarget, snapshot: ChunkSnapshot) -> Self {
        Self {
            payload: PendingPayload::Full { target, snapshot },
            target: None,
            repair: RepairStatus::None,
            checked_against: Weak::new(),
        }
    }

    fn cached(target: ChunkTarget, ready: Option<ChunkSnapshot>) -> Self {
        let payload = match ready {
            Some(snapshot) => PendingPayload::Full { target, snapshot },
            None => PendingPayload::Cached { target },
        };
        Self {
            payload,
            target: None,
            repair: RepairStatus::None,
            checked_against: Weak::new(),
        }
    }

    fn rebuild_full(
        update: ChunkUpdate,
        limits: ReplicaLimits,
        available_staged_bytes: usize,
    ) -> Result<Self, ReplicaError> {
        let key = update.key();
        ensure_planning_budget(limits)?;
        let plan = update
            .plan_resolve(None)
            .map_err(|error| update_error(key, error))?
            .ok_or(ReplicaError::SourceMismatch)?;
        let target_heap = update.target().memory_usage().heap_bytes;
        let prepared = prepare_rebuild(plan, limits, key)?;
        check_staged_output(
            target_heap,
            prepared.memory_usage().heap_bytes,
            available_staged_bytes,
        )?;
        let snapshot = prepared
            .finish(limits.rebuild_bytes.get())
            .map_err(|error| update_error(key, error))?;
        Ok(Self::full(update.into_target(), snapshot))
    }

    fn rebuild_cached(
        target: ChunkTarget,
        cached: Option<&ChunkSnapshot>,
        limits: ReplicaLimits,
        available_staged_bytes: usize,
    ) -> Result<Self, ReplicaError> {
        let target_heap = target.memory_usage().heap_bytes;
        let Some(cached) = cached else {
            if target_heap > available_staged_bytes {
                return Err(ReplicaError::Capacity);
            }
            return Ok(Self::cached(target, None));
        };
        ensure_planning_budget(limits)?;
        let plan = match target.plan_rebind_cached(cached) {
            Ok(plan) => plan,
            Err(UpdateError::SourceMismatch) => return Ok(Self::cached(target, None)),
            Err(error) => return Err(update_error(target.key(), error)),
        };
        let prepared = prepare_rebuild(plan, limits, target.key())?;
        check_staged_output(
            target_heap,
            prepared.memory_usage().heap_bytes,
            available_staged_bytes,
        )?;
        let snapshot = match prepared.finish(limits.rebuild_bytes.get()) {
            Ok(snapshot) => Some(snapshot),
            Err(
                UpdateError::SourceMismatch
                | UpdateError::ContentMismatch
                | UpdateError::InvalidContent { .. },
            ) => None,
            Err(error) => return Err(update_error(target.key(), error)),
        };
        Ok(Self::cached(target, snapshot))
    }

    fn target(&self) -> Option<&ChunkTarget> {
        match &self.payload {
            PendingPayload::Full { target, .. } | PendingPayload::Cached { target } => Some(target),
            PendingPayload::Patch { update, .. } => update.as_ref().map(ChunkUpdate::target),
        }
        .or(self.target.as_ref())
    }

    fn ready(&self) -> Option<&ChunkSnapshot> {
        match &self.payload {
            PendingPayload::Full { snapshot, .. } => Some(snapshot),
            PendingPayload::Patch { ready, .. } => ready.as_ref(),
            PendingPayload::Cached { .. } => None,
        }
    }

    fn heap_bytes(&self) -> Option<usize> {
        match &self.payload {
            PendingPayload::Full { target, snapshot } => target
                .memory_usage()
                .heap_bytes
                .checked_add(snapshot_heap_bytes(snapshot)),
            PendingPayload::Patch { update, ready, .. } => {
                let input_heap_bytes = match update {
                    Some(update) => update.memory_usage().heap_bytes,
                    None => self.target.as_ref()?.memory_usage().heap_bytes,
                };
                input_heap_bytes.checked_add(ready.as_ref().map_or(0, snapshot_heap_bytes))
            }
            PendingPayload::Cached { target } => Some(target.memory_usage().heap_bytes),
        }
    }

    fn resolve(
        &mut self,
        confirmed: &Arc<ConfirmedView>,
        limits: ReplicaLimits,
        staged_bytes: usize,
    ) -> Result<(), ReplicaError> {
        if Weak::ptr_eq(&self.checked_against, &Arc::downgrade(confirmed)) {
            return Ok(());
        }
        let key = self.target().ok_or(ReplicaError::Capacity)?.key();
        let intact = confirmed
            .directory
            .held(key)
            .filter(|held| held.snapshot.revision_id() == held.revision)
            .zip(confirmed.observed_at(key));
        let should_resolve = matches!(
            &self.payload,
            PendingPayload::Patch {
                update: Some(_),
                ready: None,
                ..
            }
        ) && self.repair == RepairStatus::None;
        if should_resolve {
            ensure_planning_budget(limits)?;
            let snapshot = {
                let PendingPayload::Patch {
                    update: Some(update),
                    ready: None,
                    ..
                } = &self.payload
                else {
                    return Err(ReplicaError::Capacity);
                };
                let plan = update
                    .plan_resolve(intact.map(|(held, observed)| (&held.snapshot, observed)))
                    .map_err(|error| update_error(key, error))?;
                let Some(plan) = plan else {
                    self.repair = RepairStatus::Queued;
                    self.checked_against = Arc::downgrade(confirmed);
                    return Ok(());
                };
                let input_heap = update.memory_usage().heap_bytes;
                let target_heap = update.target().memory_usage().heap_bytes;
                let available =
                    staged_rebuild_headroom(staged_bytes, Some(input_heap), true, limits)?;
                let prepared = prepare_rebuild(plan, limits, key)?;
                check_staged_output(target_heap, prepared.memory_usage().heap_bytes, available)?;
                prepared
                    .finish(limits.rebuild_bytes.get())
                    .map_err(|error| update_error(key, error))?
            };
            let PendingPayload::Patch { update, ready, .. } = &mut self.payload else {
                return Err(ReplicaError::Capacity);
            };
            let Some(update) = update.take() else {
                return Err(ReplicaError::Capacity);
            };
            self.target = Some(update.into_target());
            *ready = Some(snapshot);
        }
        if matches!(self.payload, PendingPayload::Cached { .. })
            && self.repair == RepairStatus::None
        {
            self.repair = RepairStatus::Queued;
        }
        if let (Some((previous, observed)), Some(snapshot)) = (intact, self.ready()) {
            // 只有旧安装凭据失效才失去继承证明，发送过修复请求本身不放宽历史。
            validate_replacement(&previous.snapshot, snapshot, observed)?;
        }
        self.checked_against = Arc::downgrade(confirmed);
        Ok(())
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
            validate_target(&manifest, chunk.target().ok_or(ReplicaError::Capacity)?)?;
            if let PendingPayload::Patch {
                update: Some(update),
                ..
            } = &chunk.payload
            {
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

    fn insert_chunk_limited(
        &mut self,
        update: ChunkUpdate,
        limits: ReplicaLimits,
        staged_bytes: usize,
    ) -> Result<ReceiveOutcome, ReplicaError> {
        if let Some(manifest) = &self.manifest {
            validate_result(manifest, &update)?;
        }
        let key = update.key();
        if let Some(previous) = self.chunks.get(&key) {
            if previous.target() != Some(update.target()) {
                return Err(ReplicaError::ConflictingResult { key });
            }
            match (&previous.payload, update.kind()) {
                (
                    PendingPayload::Full { .. } | PendingPayload::Cached { .. },
                    ChunkUpdateKind::Patch,
                ) => {
                    // 仅验证目标描述，不声称验证了不再需要的补丁载荷。
                    return Ok(ReceiveOutcome::Stale);
                }
                (
                    PendingPayload::Patch {
                        update: Some(stored),
                        ..
                    },
                    ChunkUpdateKind::Patch,
                ) => {
                    return if *stored == update {
                        Ok(ReceiveOutcome::Duplicate)
                    } else {
                        Err(ReplicaError::ConflictingResult { key })
                    };
                }
                (
                    PendingPayload::Patch {
                        update: None, base, ..
                    },
                    ChunkUpdateKind::Patch,
                ) => {
                    // ChunkUpdate::patch 与 ChunkUpdate::as_patch 均按目标历史及精确基底确定性提取载荷，消费后仍可据此识别重复。
                    return if *base == update.base() {
                        Ok(ReceiveOutcome::Duplicate)
                    } else {
                        Err(ReplicaError::ConflictingResult { key })
                    };
                }
                (_, ChunkUpdateKind::Full) => {}
            }
        }
        let previous_heap = match self.chunks.get(&key) {
            Some(previous) => Some(previous.heap_bytes().ok_or(ReplicaError::Capacity)?),
            None => None,
        };
        let map_slot_bytes = if previous_heap.is_some() {
            0
        } else {
            size_of::<(ChunkKey, PendingChunk)>()
        };
        let input_bytes = size_of::<ChunkResult>()
            .checked_add(update.memory_usage().heap_bytes)
            .and_then(|bytes| bytes.checked_add(map_slot_bytes))
            .ok_or(ReplicaError::Capacity)?;
        ensure_staged_input(staged_bytes, input_bytes, limits)?;
        let available =
            staged_rebuild_headroom(staged_bytes, previous_heap, previous_heap.is_some(), limits)?;
        let next = if update.kind() == ChunkUpdateKind::Full {
            PendingChunk::rebuild_full(update, limits, available)?
        } else {
            PendingChunk::patch(update)
        };
        self.insert_pending(key, next)
    }

    #[cfg(test)]
    fn insert_chunk(&mut self, update: ChunkUpdate) -> Result<ReceiveOutcome, ReplicaError> {
        let staged_bytes = self.charged_bytes;
        self.insert_chunk_limited(update, tests::limits(), staged_bytes)
    }

    fn insert_cached_limited(
        &mut self,
        target: ChunkTarget,
        cached: Option<&ChunkSnapshot>,
        limits: ReplicaLimits,
        staged_bytes: usize,
    ) -> Result<ReceiveOutcome, ReplicaError> {
        if let Some(manifest) = &self.manifest {
            validate_target(manifest, &target)?;
        }
        let key = target.key();
        let previous_heap = match self.chunks.get(&key) {
            Some(previous) => Some(previous.heap_bytes().ok_or(ReplicaError::Capacity)?),
            None => None,
        };
        let map_slot_bytes = if previous_heap.is_some() {
            0
        } else {
            size_of::<(ChunkKey, PendingChunk)>()
        };
        let input_bytes = size_of::<ServerControl>()
            .checked_add(target.memory_usage().total_bytes())
            .and_then(|bytes| bytes.checked_add(map_slot_bytes))
            .ok_or(ReplicaError::Capacity)?;
        ensure_staged_input(staged_bytes, input_bytes, limits)?;
        ensure_planning_budget(limits)?;
        target
            .validate()
            .map_err(|error| update_error(key, error))?;
        if let Some(previous) = self.chunks.get(&key) {
            return if previous.target() == Some(&target) {
                Ok(ReceiveOutcome::Duplicate)
            } else {
                Err(ReplicaError::ConflictingResult { key })
            };
        }
        let available =
            staged_rebuild_headroom(staged_bytes, previous_heap, previous_heap.is_some(), limits)?;
        let next = PendingChunk::rebuild_cached(target, cached, limits, available)?;
        self.insert_pending(key, next)
    }

    #[cfg(test)]
    fn insert_cached(
        &mut self,
        target: ChunkTarget,
        cached: Option<&ChunkSnapshot>,
    ) -> Result<ReceiveOutcome, ReplicaError> {
        let staged_bytes = self.charged_bytes;
        self.insert_cached_limited(target, cached, tests::limits(), staged_bytes)
    }

    fn insert_pending(
        &mut self,
        key: ChunkKey,
        next: PendingChunk,
    ) -> Result<ReceiveOutcome, ReplicaError> {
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

    fn resolve_chunks(
        &mut self,
        confirmed: &Arc<ConfirmedView>,
        limits: ReplicaLimits,
        staged_bytes: usize,
    ) -> Result<bool, ReplicaError> {
        let mut complete = true;
        let mut staged_bytes = staged_bytes;
        for chunk in self.chunks.values_mut() {
            let old_heap = chunk.heap_bytes().ok_or(ReplicaError::Capacity)?;
            chunk.resolve(confirmed, limits, staged_bytes)?;
            let new_heap = chunk.heap_bytes().ok_or(ReplicaError::Capacity)?;
            self.charged_bytes = self
                .charged_bytes
                .checked_sub(old_heap)
                .and_then(|bytes| bytes.checked_add(new_heap))
                .ok_or(ReplicaError::Capacity)?;
            staged_bytes = staged_bytes
                .checked_sub(old_heap)
                .and_then(|bytes| bytes.checked_add(new_heap))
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
///
/// [`receive_control`](Self::receive_control) 与 [`receive_chunk`](Self::receive_chunk)
/// 接收调用者已构造并转交所有权的消息。[`ReplicaLimits`] 约束进入本副本后的装配
/// owners 与重建，不覆盖调用前的解码、构造或调用者仍保留的副本；网络入口须通过
/// [`net::ReceiveLimits`] 在构造前约束接收对象和暂态。进入装配后按 S 核准owner，
/// 单区域完整重建峰值按 R 约束，最终 target 与 Snapshot 在 finish 前按剩余 S 预核。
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
            ServerControl::CacheRead { .. }
            | ServerControl::CacheReady { .. }
            | ServerControl::CachedTarget { .. }
            | ServerControl::InterestResult(_)
            | ServerControl::AuditBegin { .. }
            | ServerControl::AuditRead { .. }
            | ServerControl::AuditFinish { .. }
            | ServerControl::AuditClosed { .. } => return Err(ReplicaError::InvalidManifest),
        };
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(
            target: "verdantor::profiling",
            "replica.receive.control",
            subscription = ?self.subscription,
            batch = ?id,
        )
        .entered();
        if !self.active(id) {
            #[cfg(feature = "profiling")]
            tracing::info!(target: "verdantor::profiling", subscription = ?self.subscription, batch = ?id, outcome = "stale_subscription", "replica.receive.control.result");
            return Ok(ReceiveOutcome::Stale);
        }
        if self.expire(now) {
            #[cfg(feature = "profiling")]
            tracing::info!(target: "verdantor::profiling", subscription = ?self.subscription, batch = ?id, outcome = "timed_out", "replica.receive.control.result");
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
            ServerControl::CacheRead { .. }
            | ServerControl::CacheReady { .. }
            | ServerControl::CachedTarget { .. }
            | ServerControl::InterestResult(_)
            | ServerControl::AuditBegin { .. }
            | ServerControl::AuditRead { .. }
            | ServerControl::AuditFinish { .. }
            | ServerControl::AuditClosed { .. } => Err(ReplicaError::InvalidManifest),
        };
        if result.is_err() {
            self.invalidate();
        }
        #[cfg(feature = "profiling")]
        tracing::info!(
            target: "verdantor::profiling",
            subscription = ?self.subscription,
            batch = ?id,
            sync_state = ?self.state,
            result = ?result,
            "replica.receive.control.result",
        );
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
        #[cfg(feature = "profiling")]
        let profile_batch = result.batch;
        #[cfg(feature = "profiling")]
        let profile_key = result.update.key();
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(
            target: "verdantor::profiling",
            "replica.receive.chunk",
            subscription = ?self.subscription,
            batch = ?profile_batch,
            chunk = ?profile_key,
        )
        .entered();
        if !self.active(result.batch) {
            #[cfg(feature = "profiling")]
            tracing::info!(target: "verdantor::profiling", subscription = ?self.subscription, batch = ?profile_batch, chunk = ?profile_key, outcome = "stale_subscription", "replica.receive.chunk.result");
            return Ok(ReceiveOutcome::Stale);
        }
        if self.expire(now) {
            #[cfg(feature = "profiling")]
            tracing::info!(target: "verdantor::profiling", subscription = ?self.subscription, batch = ?profile_batch, chunk = ?profile_key, outcome = "timed_out", "replica.receive.chunk.result");
            return Err(ReplicaError::TimedOut);
        }
        let received = self.stage_chunk(result, now);
        if received.is_err() {
            self.invalidate();
        }
        #[cfg(feature = "profiling")]
        tracing::info!(target: "verdantor::profiling", subscription = ?self.subscription, batch = ?profile_batch, chunk = ?profile_key, sync_state = ?self.state, result = ?received, "replica.receive.chunk.result");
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
        let staged_bytes = self.staged_bytes_with_pending(serial)?;
        let limits = self.limits;
        let outcome = self
            .pending
            .entry(serial)
            .or_insert_with(|| Pending::new(now))
            .insert_chunk_limited(update, limits, staged_bytes)?;
        self.check_staging()?;
        Ok(outcome)
    }

    pub(crate) fn receive_cached(
        &mut self,
        batch: BatchId,
        target: ChunkTarget,
        cached: Option<&ChunkSnapshot>,
        now: Instant,
    ) -> Result<ReceiveOutcome, ReplicaError> {
        #[cfg(feature = "profiling")]
        let profile_key = target.key();
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(
            target: "verdantor::profiling",
            "replica.receive.cached",
            subscription = ?self.subscription,
            batch = ?batch,
            chunk = ?profile_key,
        )
        .entered();
        if !self.active(batch) {
            #[cfg(feature = "profiling")]
            tracing::info!(target: "verdantor::profiling", subscription = ?self.subscription, batch = ?batch, chunk = ?profile_key, outcome = "stale_subscription", "replica.receive.cached.result");
            return Ok(ReceiveOutcome::Stale);
        }
        if self.expire(now) {
            #[cfg(feature = "profiling")]
            tracing::info!(target: "verdantor::profiling", subscription = ?self.subscription, batch = ?batch, chunk = ?profile_key, outcome = "timed_out", "replica.receive.cached.result");
            return Err(ReplicaError::TimedOut);
        }
        let received = self.stage_cached(batch, target, cached, now);
        if received.is_err() {
            self.invalidate();
        }
        #[cfg(feature = "profiling")]
        tracing::info!(target: "verdantor::profiling", subscription = ?self.subscription, batch = ?batch, chunk = ?profile_key, sync_state = ?self.state, result = ?received, "replica.receive.cached.result");
        received
    }

    fn stage_cached(
        &mut self,
        batch: BatchId,
        target: ChunkTarget,
        cached: Option<&ChunkSnapshot>,
        now: Instant,
    ) -> Result<ReceiveOutcome, ReplicaError> {
        let serial = batch.serial().get();
        if !self.pending.contains_key(&serial)
            && self.announced.is_some_and(|(last, _)| serial <= last)
        {
            return Ok(ReceiveOutcome::Stale);
        }
        if target.changed_at().run() != self.run || target.content().id() != self.content.id() {
            return Err(ReplicaError::SourceMismatch);
        }
        let staged_bytes = self.staged_bytes_with_pending(serial)?;
        let limits = self.limits;
        let outcome = self
            .pending
            .entry(serial)
            .or_insert_with(|| Pending::new(now))
            .insert_cached_limited(target, cached, limits, staged_bytes)?;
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

    fn staged_bytes_with_pending(&self, serial: u64) -> Result<usize, ReplicaError> {
        let current = self.usage().ok_or(ReplicaError::Capacity)?.1;
        if self.pending.contains_key(&serial) {
            Ok(current)
        } else {
            current
                .checked_add(size_of::<Pending>())
                .ok_or(ReplicaError::Capacity)
        }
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
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(
            target: "verdantor::profiling",
            "replica.batch.prepare",
            subscription = ?self.subscription,
        )
        .entered();
        #[cfg(feature = "profiling")]
        let profile_batch = self
            .pending
            .values()
            .find_map(|pending| pending.manifest.as_ref().map(BatchManifest::id));
        if self.expire(now) {
            #[cfg(feature = "profiling")]
            tracing::info!(target: "verdantor::profiling", subscription = ?self.subscription, batch = ?profile_batch, outcome = "timed_out", "replica.batch.prepare.result");
            return Err(ReplicaError::TimedOut);
        }
        if self.state == SyncState::NeedsResync || self.prepared.upgrade().is_some() {
            return Ok(None);
        }
        let result = self.build_candidate();
        match result {
            Ok(Some(candidate)) => {
                self.prepared = Arc::downgrade(&candidate.marker);
                #[cfg(feature = "profiling")]
                tracing::info!(target: "verdantor::profiling", subscription = ?self.subscription, outcome = "assembled", batch = ?candidate.id(), "replica.batch.prepare.result");
                Ok(Some(candidate))
            }
            Ok(None) => Ok(None),
            Err(error) => {
                self.invalidate();
                #[cfg(feature = "profiling")]
                tracing::info!(target: "verdantor::profiling", subscription = ?self.subscription, outcome = "invalidated", error = %error, "replica.batch.prepare.result");
                Err(error)
            }
        }
    }

    fn build_candidate(&mut self) -> Result<Option<PreparedBatch>, ReplicaError> {
        let Some((&serial, pending)) = self
            .pending
            .iter()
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
        let staged_bytes = self.usage().ok_or(ReplicaError::Capacity)?.1;
        let resolved = self
            .pending
            .get_mut(&serial)
            .ok_or(ReplicaError::Capacity)?
            .resolve_chunks(&self.confirmed, self.limits, staged_bytes)?;
        self.check_staging()?;
        let pending = &self.pending[&serial];
        let Some(manifest) = &pending.manifest else {
            return Ok(None);
        };
        if !resolved || pending.chunks.len() != manifest.required().len() {
            return Ok(None);
        }
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(
            target: "verdantor::profiling",
            "replica.batch.assemble",
            subscription = ?self.subscription,
            batch = ?manifest.id(),
            commit_point = ?manifest.change().target(),
        )
        .entered();
        self.confirmed.directory.check_candidate_capacity(
            manifest,
            pending.chunks.values().filter_map(PendingChunk::ready),
            self.exit_policy,
            self.limits,
        )?;
        #[cfg(test)]
        tests::CANDIDATE_BUILDS.set(tests::CANDIDATE_BUILDS.get() + 1);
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
        // 私有候选先移除全部待替换旧 H，再安装；临时移除不产生丢弃事实。
        for &key in pending.chunks.keys() {
            directory.discard(key)?;
        }
        for chunk in pending.chunks.values() {
            let Some(snapshot) = chunk.ready() else {
                return Ok(None);
            };
            let target = chunk.target().ok_or(ReplicaError::Capacity)?;
            directory.install(
                snapshot.clone(),
                target.revision(),
                manifest.change().target(),
            )?;
        }
        directory.check_capacity(self.limits)?;
        #[cfg(feature = "profiling")]
        tracing::info!(
            target: "verdantor::profiling",
            subscription = ?self.subscription,
            batch = ?manifest.id(),
            commit_point = ?manifest.change().target(),
            outcome = "assembled",
            "replica.batch.assemble.result",
        );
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
            approval: manifest.approval(),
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
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(
            target: "verdantor::profiling",
            "replica.batch.adopt",
            subscription = ?self.subscription,
            batch = ?candidate.batch,
        )
        .entered();
        if !self.active(candidate.batch)
            || !Weak::ptr_eq(&self.prepared, &Arc::downgrade(&candidate.marker))
            || !Arc::ptr_eq(&self.confirmed, &candidate.base)
        {
            #[cfg(feature = "profiling")]
            tracing::info!(target: "verdantor::profiling", subscription = ?self.subscription, batch = ?candidate.batch, outcome = "stale_candidate", "replica.batch.adopt.result");
            return Ok(AdoptOutcome::Stale);
        }
        if self.expire(now) {
            #[cfg(feature = "profiling")]
            tracing::info!(target: "verdantor::profiling", subscription = ?self.subscription, batch = ?candidate.batch, outcome = "timed_out", "replica.batch.adopt.result");
            return Err(ReplicaError::TimedOut);
        }
        let Some(pending) = self.pending.remove(&candidate.batch.serial().get()) else {
            #[cfg(feature = "profiling")]
            tracing::info!(target: "verdantor::profiling", subscription = ?self.subscription, batch = ?candidate.batch, outcome = "missing_pending_batch", "replica.batch.adopt.result");
            return Ok(AdoptOutcome::Stale);
        };
        let Some(manifest) = pending.manifest else {
            #[cfg(feature = "profiling")]
            tracing::info!(target: "verdantor::profiling", subscription = ?self.subscription, batch = ?candidate.batch, outcome = "missing_manifest", "replica.batch.adopt.result");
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
        #[cfg(feature = "profiling")]
        tracing::info!(target: "verdantor::profiling", subscription = ?self.subscription, outcome = "installed", batch = ?candidate.batch, "replica.batch.adopt.result");
        Ok(AdoptOutcome::Applied(candidate.batch))
    }

    pub(crate) fn next_repair(&self) -> Option<ClientControl> {
        // 只有 prepare 的链首解析能登记 Queued，后批不会提前请求尚未采用的基底。
        self.pending.values().find_map(|pending| {
            let manifest = pending.manifest.as_ref()?;
            pending.chunks.values().find_map(|chunk| {
                let target = chunk.target()?;
                (chunk.repair == RepairStatus::Queued).then_some(ClientControl::MissingBase {
                    batch: manifest.id(),
                    key: target.key(),
                    target: target.revision(),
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
            && let Some(chunk_target) = chunk.target()
            && chunk_target.revision() == *target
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

fn ensure_planning_budget(limits: ReplicaLimits) -> Result<(), ReplicaError> {
    if ChunkUpdate::planning_extra_bytes() > limits.rebuild_bytes.get() {
        Err(ReplicaError::Capacity)
    } else {
        Ok(())
    }
}

fn prepare_rebuild(
    plan: ChunkResolvePlan<'_>,
    limits: ReplicaLimits,
    key: ChunkKey,
) -> Result<PreparedChunkResolve<'_>, ReplicaError> {
    let rebuild_bytes = limits.rebuild_bytes.get();
    if plan.layout_peak_bytes() > rebuild_bytes {
        return Err(ReplicaError::Capacity);
    }
    let prepared = plan
        .prepare(rebuild_bytes)
        .map_err(|error| update_error(key, error))?;
    if prepared.peak_bytes() > rebuild_bytes {
        return Err(ReplicaError::Capacity);
    }
    Ok(prepared)
}

fn update_error(key: ChunkKey, error: UpdateError) -> ReplicaError {
    if matches!(error, UpdateError::Rebuild(_)) {
        ReplicaError::Capacity
    } else {
        ReplicaError::InvalidUpdate { key, error }
    }
}

fn ensure_staged_input(
    staged_bytes: usize,
    input_bytes: usize,
    limits: ReplicaLimits,
) -> Result<(), ReplicaError> {
    if staged_bytes
        .checked_add(input_bytes)
        .is_none_or(|total| total > limits.staged_bytes.get())
    {
        Err(ReplicaError::Capacity)
    } else {
        Ok(())
    }
}

fn staged_rebuild_headroom(
    staged_bytes: usize,
    replaced_heap_bytes: Option<usize>,
    already_has_slot: bool,
    limits: ReplicaLimits,
) -> Result<usize, ReplicaError> {
    let mut retained = staged_bytes;
    if let Some(bytes) = replaced_heap_bytes {
        retained = retained.checked_sub(bytes).ok_or(ReplicaError::Capacity)?;
    }
    if !already_has_slot {
        retained = retained
            .checked_add(size_of::<(ChunkKey, PendingChunk)>())
            .ok_or(ReplicaError::Capacity)?;
    }
    limits
        .staged_bytes
        .get()
        .checked_sub(retained)
        .ok_or(ReplicaError::Capacity)
}

fn snapshot_heap_bytes(snapshot: &ChunkSnapshot) -> usize {
    snapshot.memory_usage().heap_bytes
}

fn check_staged_output(
    target_heap_bytes: usize,
    snapshot_heap_bytes: usize,
    available_staged_bytes: usize,
) -> Result<(), ReplicaError> {
    if target_heap_bytes
        .checked_add(snapshot_heap_bytes)
        .is_none_or(|bytes| bytes > available_staged_bytes)
    {
        Err(ReplicaError::Capacity)
    } else {
        Ok(())
    }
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
    use net::{InterestApproval, InterestCapacity, InterestRequest, InterestVersion, SessionId};
    use space::SpaceId;
    use voxel::{ChunkData, NaturalId, NaturalSample, VoxelSample};
    use world_state::{GenerationId, RunEpoch, WorldId};

    use super::*;

    #[cfg(feature = "profiling")]
    #[derive(Clone)]
    struct ProfilingCapture(Arc<std::sync::Mutex<Vec<String>>>);

    #[cfg(feature = "profiling")]
    impl<S> tracing_subscriber::Layer<S> for ProfilingCapture
    where
        S: tracing::Subscriber + for<'lookup> tracing_subscriber::registry::LookupSpan<'lookup>,
    {
        fn on_new_span(
            &self,
            attrs: &tracing::span::Attributes<'_>,
            _id: &tracing::span::Id,
            _ctx: tracing_subscriber::layer::Context<'_, S>,
        ) {
            use tracing::field::Visit;

            #[derive(Default)]
            struct Fields(String);
            impl Visit for Fields {
                fn record_debug(
                    &mut self,
                    field: &tracing::field::Field,
                    value: &dyn std::fmt::Debug,
                ) {
                    use std::fmt::Write as _;
                    let _ = write!(self.0, "{}={value:?};", field.name());
                }
            }

            let mut fields = Fields::default();
            attrs.record(&mut fields);
            self.0.lock().unwrap().push(format!(
                "span:{}:{}:{}",
                attrs.metadata().target(),
                attrs.metadata().name(),
                fields.0,
            ));
        }
    }

    thread_local! {
        pub(super) static CANDIDATE_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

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

    fn approval(subscription: SubscriptionId) -> InterestApproval {
        let request = InterestRequest::new(
            InterestVersion::new(NonZeroU64::MIN),
            key(0),
            0,
            0,
            0,
            0,
            InterestCapacity::new(8, 8, 16),
        );
        InterestApproval::from_request(subscription, request, 0, 0).unwrap()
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
            approval(subscription),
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
                        PendingPayload::Patch { update, ready, .. } => {
                            update.as_ref().map_or_else(
                                || {
                                    chunk
                                        .target
                                        .as_ref()
                                        .map_or(0, |target| target.memory_usage().heap_bytes)
                                },
                                |update| update.memory_usage().heap_bytes,
                            ) + ready
                                .as_ref()
                                .map_or(0, |snapshot| snapshot.memory_usage().heap_bytes)
                        }
                        PendingPayload::Cached { target } => target.memory_usage().heap_bytes,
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

    fn rebuild_peak_bytes(plan: ChunkResolvePlan<'_>) -> usize {
        let layout_peak_bytes = plan.layout_peak_bytes();
        let prepared = plan.prepare(usize::MAX).unwrap();
        layout_peak_bytes.max(prepared.peak_bytes())
    }

    pub(super) fn limits() -> ReplicaLimits {
        ReplicaLimits {
            pending_batches: NonZeroUsize::new(16).unwrap(),
            chunks_per_batch: NonZeroUsize::new(8).unwrap(),
            staged_chunks: NonZeroUsize::new(64).unwrap(),
            staged_bytes: NonZeroUsize::new(1_000_000).unwrap(),
            rebuild_bytes: NonZeroUsize::new(1_000_000).unwrap(),
            confirmed_chunks: NonZeroUsize::new(8).unwrap(),
            confirmed_bytes: NonZeroUsize::new(1_000_000).unwrap(),
            max_wait: Duration::from_secs(5),
        }
    }

    // Full、Cached 与 Patch 共用包含布局和完成阶段的峰值额度，边界值按同一报价判定。
    #[test]
    fn rebuild_budget_accepts_exact_peak_and_rejects_one_byte_less() {
        let base = snapshot(0, false);
        let target = changed(&base, 1, 0, 200);
        let full_update = ChunkUpdate::full(target.clone());
        let full_peak = rebuild_peak_bytes(full_update.plan_resolve(None).unwrap().unwrap());
        let mut exact_limits = limits();
        exact_limits.rebuild_bytes = NonZeroUsize::new(full_peak).unwrap();
        assert!(
            PendingChunk::rebuild_full(
                ChunkUpdate::full(target.clone()),
                exact_limits,
                exact_limits.staged_bytes.get(),
            )
            .is_ok()
        );
        let mut short_limits = exact_limits;
        short_limits.rebuild_bytes = NonZeroUsize::new(full_peak - 1).unwrap();
        assert!(matches!(
            PendingChunk::rebuild_full(
                ChunkUpdate::full(target.clone()),
                short_limits,
                short_limits.staged_bytes.get(),
            ),
            Err(ReplicaError::Capacity)
        ));

        let cached_target = ChunkUpdate::full(target.clone()).into_target();
        let cached_peak = rebuild_peak_bytes(cached_target.plan_rebind_cached(&target).unwrap());
        let mut exact_limits = limits();
        exact_limits.rebuild_bytes = NonZeroUsize::new(cached_peak).unwrap();
        assert!(
            PendingChunk::rebuild_cached(
                cached_target.clone(),
                Some(&target),
                exact_limits,
                exact_limits.staged_bytes.get(),
            )
            .is_ok()
        );
        let mut short_limits = exact_limits;
        short_limits.rebuild_bytes = NonZeroUsize::new(cached_peak - 1).unwrap();
        assert!(matches!(
            PendingChunk::rebuild_cached(
                cached_target,
                Some(&target),
                short_limits,
                short_limits.staged_bytes.get(),
            ),
            Err(ReplicaError::Capacity)
        ));

        let patch = ChunkUpdate::patch(&target, ChunkBase::new(&base, at(0)).unwrap()).unwrap();
        let patch_peak =
            rebuild_peak_bytes(patch.plan_resolve(Some((&base, at(0)))).unwrap().unwrap());
        let mut exact_limits = limits();
        exact_limits.rebuild_bytes = NonZeroUsize::new(patch_peak).unwrap();
        let plan = patch.plan_resolve(Some((&base, at(0)))).unwrap().unwrap();
        assert!(
            prepare_rebuild(plan, exact_limits, key(0))
                .unwrap()
                .finish(patch_peak)
                .is_ok()
        );
        let mut short_limits = exact_limits;
        short_limits.rebuild_bytes = NonZeroUsize::new(patch_peak - 1).unwrap();
        let plan = patch.plan_resolve(Some((&base, at(0)))).unwrap().unwrap();
        assert!(matches!(
            prepare_rebuild(plan, short_limits, key(0)),
            Err(ReplicaError::Capacity)
        ));
    }

    // staged 可容纳的快照仍须先取得独立确认容量，拒绝发生于候选根构造前。
    #[test]
    fn snapshot_capacity_is_rejected_before_candidate_construction() {
        let now = Instant::now();
        for (chunks, bytes) in [(1, 1_000_000), (8, 1)] {
            let mut configured = limits();
            configured.confirmed_chunks = NonZeroUsize::new(chunks).unwrap();
            configured.confirmed_bytes = NonZeroUsize::new(bytes).unwrap();
            let mut replica = Replica::new(
                run(),
                Arc::new(compile(&[]).unwrap()),
                subscription(1),
                configured,
            );
            let previous = Arc::clone(replica.confirmed());
            replica
                .receive_control(
                    ServerControl::Manifest(manifest(subscription(1), 1, &[0, 1])),
                    now,
                )
                .unwrap();
            for x in [0, 1] {
                replica
                    .receive_chunk(
                        ChunkResult {
                            batch: batch(subscription(1), 1),
                            update: ChunkUpdate::full(snapshot(x, true)),
                        },
                        now,
                    )
                    .unwrap();
            }
            assert!(replica.stats().staged_bytes <= configured.staged_bytes.get());
            CANDIDATE_BUILDS.set(0);
            assert!(matches!(replica.prepare(now), Err(ReplicaError::Capacity)));
            assert_eq!(CANDIDATE_BUILDS.get(), 0);
            assert!(Arc::ptr_eq(replica.confirmed(), &previous));
            assert_eq!(replica.state(), SyncState::NeedsResync);
        }
    }

    // Delta 与 Range 扩大载荷超限时保留原确认事实，并且没有开始复制候选根。
    #[test]
    fn replacement_capacity_is_rejected_before_candidate_construction() {
        let now = Instant::now();
        for change in [
            BatchChange::Delta {
                base: at(0),
                target: at(1),
            },
            BatchChange::Range {
                base: at(0),
                target: at(1),
            },
        ] {
            let original = snapshot(0, false);
            let replacement = changed(&original, 1, 0, 200);
            let capacity = original.payload_bytes() + size_of::<world_state::ChunkRevisionId>();
            assert!(replacement.payload_bytes() > original.payload_bytes());
            let mut replica = confirmed_replica(now, original);
            replica.limits.confirmed_bytes = NonZeroUsize::new(capacity).unwrap();
            let previous = Arc::clone(replica.confirmed());
            let manifest = BatchManifest::new(
                batch(subscription(1), 2),
                change,
                approval(subscription(1)),
                vec![key(0)],
            )
            .unwrap();
            replica
                .receive_control(ServerControl::Manifest(manifest), now)
                .unwrap();
            replica
                .receive_chunk(
                    ChunkResult {
                        batch: batch(subscription(1), 2),
                        update: ChunkUpdate::full(replacement),
                    },
                    now,
                )
                .unwrap();
            CANDIDATE_BUILDS.set(0);
            assert!(matches!(replica.prepare(now), Err(ReplicaError::Capacity)));
            assert_eq!(CANDIDATE_BUILDS.get(), 0);
            assert!(Arc::ptr_eq(replica.confirmed(), &previous));
            assert_eq!(replica.confirmed().at(), Some(at(0)));
        }
    }

    // 私有替换移除只服务构造顺序，Installed 的 discarded 仅包含真实退出。
    #[test]
    fn internal_replacement_removal_does_not_report_a_discarded_fact() {
        let now = Instant::now();
        let originals = [snapshot(0, false), snapshot(1, false)];
        let mut replica = Replica::new(
            run(),
            Arc::new(compile(&[]).unwrap()),
            subscription(1),
            limits(),
        );
        replica
            .receive_control(
                ServerControl::Manifest(manifest(subscription(1), 1, &[0, 1])),
                now,
            )
            .unwrap();
        for snapshot in &originals {
            replica
                .receive_chunk(
                    ChunkResult {
                        batch: batch(subscription(1), 1),
                        update: ChunkUpdate::full(snapshot.clone()),
                    },
                    now,
                )
                .unwrap();
        }
        let candidate = replica.prepare(now).unwrap().unwrap();
        assert_eq!(
            replica.adopt(candidate, now),
            Ok(AdoptOutcome::Applied(batch(subscription(1), 1)))
        );
        let previous = Arc::clone(replica.confirmed());
        replica.set_exit_policy(ExitPolicy::Discard);
        let replacement = changed(&originals[0], 1, 0, 200);
        let manifest = BatchManifest::range(
            batch(subscription(1), 2),
            at(0),
            at(1),
            approval(subscription(1)),
            vec![key(0)],
            vec![key(1)],
        )
        .unwrap();
        replica
            .receive_control(ServerControl::Manifest(manifest), now)
            .unwrap();
        replica
            .receive_chunk(
                ChunkResult {
                    batch: batch(subscription(1), 2),
                    update: ChunkUpdate::full(replacement),
                },
                now,
            )
            .unwrap();
        let candidate = replica.prepare(now).unwrap().unwrap();
        assert_eq!(candidate.discarded.as_ref(), &[key(1)]);
        assert_eq!(candidate.view.len(), 1);
        assert_eq!(previous.len(), 2);
        assert!(Arc::ptr_eq(replica.confirmed(), &previous));
        assert_eq!(
            replica.adopt(candidate, now),
            Ok(AdoptOutcome::Applied(batch(subscription(1), 2)))
        );
        assert_eq!(replica.confirmed().len(), 1);
        assert_eq!(replica.confirmed().at(), Some(at(1)));
        assert_eq!(previous.len(), 2);
    }

    // 缓存命中与缺载荷目标共用装配计费，重复不重复收费，同目标Full只替换缺失项。
    #[test]
    fn cached_targets_and_full_fallback_match_the_recomputed_staging_charge() {
        let now = Instant::now();
        let first = snapshot(0, true);
        let second = snapshot(1, true);
        let first_target = ChunkUpdate::full(first.clone()).target().clone();
        let second_target = ChunkUpdate::full(second.clone()).target().clone();
        let mut pending = Pending::new(now);
        pending
            .insert_cached(first_target.clone(), Some(&first))
            .unwrap();
        pending.insert_cached(second_target.clone(), None).unwrap();
        assert_eq!(pending.charged_bytes(), recomputed_bytes(&pending));
        let before = pending.charged_bytes();
        assert_eq!(
            pending.insert_cached(first_target, Some(&first)),
            Ok(ReceiveOutcome::Duplicate)
        );
        assert_eq!(
            pending.insert_cached(second_target, None),
            Ok(ReceiveOutcome::Duplicate)
        );
        assert_eq!(pending.charged_bytes(), before);
        pending
            .install_manifest(manifest(subscription(1), 1, &[0, 1]))
            .unwrap();
        pending.insert_chunk(ChunkUpdate::full(second)).unwrap();
        assert_eq!(pending.charged_bytes(), recomputed_bytes(&pending));
        assert_eq!(pending.chunks.len(), 2);
        assert!(pending.chunks.values().all(|chunk| chunk.ready().is_some()));
        assert_eq!(pending.started, now);
    }

    // 首次缓存重建的预核计入新map槽位；S不足时在finish前拒绝且不改确认视图。
    #[test]
    fn cached_rebuild_charges_new_slot_before_finishing_snapshot() {
        let now = Instant::now();
        let base = snapshot(0, true);
        let target_snapshot = changed(&base, 1, 0, 201);
        let target = ChunkUpdate::full(target_snapshot.clone()).into_target();
        let control = BatchManifest::new(
            batch(subscription(1), 2),
            BatchChange::Delta {
                base: at(0),
                target: at(1),
            },
            approval(subscription(1)),
            vec![key(0)],
        )
        .unwrap();
        let pending_bytes = size_of::<Pending>() + control.heap_bytes();
        let slot_bytes = size_of::<(ChunkKey, PendingChunk)>();
        let target_heap = target.memory_usage().heap_bytes;
        let output_heap = |cached: &ChunkSnapshot| {
            target
                .plan_rebind_cached(cached)
                .unwrap()
                .prepare(usize::MAX)
                .unwrap()
                .memory_usage()
                .heap_bytes
        };
        let exact = pending_bytes + slot_bytes + target_heap + output_heap(&target_snapshot);

        let mut exact_replica = confirmed_replica(now, base.clone());
        exact_replica.limits.staged_bytes = NonZeroUsize::new(exact).unwrap();
        exact_replica
            .receive_control(ServerControl::Manifest(control.clone()), now)
            .unwrap();
        let old_view = Arc::clone(exact_replica.confirmed());
        assert_eq!(
            exact_replica
                .receive_cached(control.id(), target.clone(), Some(&target_snapshot), now,),
            Ok(ReceiveOutcome::Staged)
        );
        assert_eq!(exact_replica.stats().staged_bytes, exact);
        assert!(Arc::ptr_eq(exact_replica.confirmed(), &old_view));

        let mismatched_output_heap = output_heap(&base);
        let one_byte_short = pending_bytes + slot_bytes + target_heap + mismatched_output_heap - 1;
        let input_bytes =
            size_of::<ServerControl>() + target.memory_usage().total_bytes() + slot_bytes;
        assert!(pending_bytes + input_bytes <= one_byte_short);
        assert!(matches!(
            target
                .plan_rebind_cached(&base)
                .unwrap()
                .prepare(usize::MAX)
                .unwrap()
                .finish(usize::MAX),
            Err(UpdateError::ContentMismatch)
        ));

        let mut short_replica = confirmed_replica(now, base.clone());
        short_replica.limits.staged_bytes = NonZeroUsize::new(one_byte_short).unwrap();
        short_replica
            .receive_control(ServerControl::Manifest(control.clone()), now)
            .unwrap();
        let old_view = Arc::clone(short_replica.confirmed());
        assert_eq!(
            short_replica.receive_cached(control.id(), target, Some(&base), now),
            Err(ReplicaError::Capacity)
        );
        assert!(Arc::ptr_eq(short_replica.confirmed(), &old_view));
        assert_eq!(short_replica.stats().staged_bytes, 0);
        assert_eq!(short_replica.state(), SyncState::NeedsResync);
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
            approval(subscription(1)),
            vec![key(2)],
            vec![key(0), key(1)],
        )
        .unwrap();
        let mut pending = Pending::new(now);
        pending.install_manifest(control.clone()).unwrap();
        let exact = size_of::<Pending>()
            + size_of::<InterestApproval>()
            + 2 * size_of::<Box<[ChunkKey]>>()
            + 3 * size_of::<ChunkKey>();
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
                approval(subscription(1)),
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
                        approval(subscription(1)),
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
                        approval(subscription(1)),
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
        let before_second = recomputed_bytes(&pending);
        pending
            .insert_chunk(ChunkUpdate::full(second.clone()))
            .unwrap();
        let exact = recomputed_bytes(&pending);
        let admission_peak = before_second
            + size_of::<ChunkResult>()
            + ChunkUpdate::full(second.clone()).memory_usage().heap_bytes
            + size_of::<(ChunkKey, PendingChunk)>();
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
        for capacity in [admission_peak, admission_peak - 1] {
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
            if capacity == admission_peak {
                assert_eq!(result, Ok(ReceiveOutcome::Staged));
                assert_eq!(replica.stats().staged_bytes, exact);
            } else {
                assert_eq!(result, Err(ReplicaError::Capacity));
                assert_eq!(replica.stats().staged_bytes, 0);
            }
            assert_accounting(&replica);
        }
    }

    // scoped subscriber 在真实收包、装配和采用调用中观察到关联身份。
    #[cfg(feature = "profiling")]
    #[test]
    fn scoped_subscriber_observes_replica_batch_lifecycle() {
        use tracing_subscriber::layer::SubscriberExt;

        let _no_subscriber = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
        let records = Arc::new(std::sync::Mutex::new(Vec::new()));
        let subscriber =
            tracing_subscriber::registry().with(ProfilingCapture(Arc::clone(&records)));
        tracing::subscriber::with_default(subscriber, || {
            let now = Instant::now();
            let subscription = subscription(1);
            let snapshot = snapshot(0, false);
            let mut replica = Replica::new(
                run(),
                Arc::new(compile(&[]).unwrap()),
                subscription,
                limits(),
            );
            replica
                .receive_control(
                    ServerControl::Manifest(manifest(subscription, 1, &[0])),
                    now,
                )
                .unwrap();
            replica
                .receive_chunk(
                    ChunkResult {
                        batch: batch(subscription, 1),
                        update: ChunkUpdate::full(snapshot),
                    },
                    now,
                )
                .unwrap();
            let candidate = replica.prepare(now).unwrap().unwrap();
            assert_eq!(
                replica.adopt(candidate, now),
                Ok(AdoptOutcome::Applied(batch(subscription, 1)))
            );
        });
        let records = records.lock().unwrap().join("\n");
        assert!(records.contains("verdantor::profiling:replica.receive.control"));
        assert!(records.contains("verdantor::profiling:replica.receive.chunk"));
        assert!(records.contains("verdantor::profiling:replica.batch.prepare"));
        assert!(records.contains("verdantor::profiling:replica.batch.adopt"));
        assert!(records.contains("subscription="));
        assert!(records.contains("batch="));
    }
}
