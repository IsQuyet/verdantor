use std::{
    collections::BTreeMap,
    sync::{Arc, Weak},
    time::Instant,
};

use bevy_ecs::prelude::Resource;
use content::CompiledContent;
use net::{BatchId, ClientControl, SubscriptionId};
use space::ChunkKey;
use world_state::{CommitPoint, WorldRun};

use super::{
    chunk::RepairStatus,
    pending::Pending,
    types::{ExitPolicy, ReplicaStats, SyncState},
};
use crate::{
    ConfirmedView, ReplicaError, ReplicaLimits, ViewChanges, changes::PendingChanges,
    directory::ConfirmedDirectory, view::ViewPosition,
};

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
    pub(super) run: WorldRun,
    pub(super) content: Arc<CompiledContent>,
    pub(super) subscription: SubscriptionId,
    pub(super) limits: ReplicaLimits,
    pub(super) state: SyncState,
    pub(super) announced: Option<(u64, CommitPoint)>,
    pub(super) pending: BTreeMap<u64, Pending>,
    pub(super) confirmed: Arc<ConfirmedView>,
    pub(super) changes: PendingChanges,
    pub(super) prepared: Weak<()>,
    pub(super) exit_policy: ExitPolicy,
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

    pub(super) fn active(&self, id: BatchId) -> bool {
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

    pub(super) fn usage(&self) -> Option<(usize, usize)> {
        self.pending
            .values()
            .try_fold((0_usize, 0_usize), |(chunks, bytes), pending| {
                Some((
                    chunks.checked_add(pending.chunks.len())?,
                    bytes.checked_add(pending.charged_bytes())?,
                ))
            })
    }

    pub(super) fn staged_bytes_with_pending(&self, serial: u64) -> Result<usize, ReplicaError> {
        let current = self.usage().ok_or(ReplicaError::Capacity)?.1;
        if self.pending.contains_key(&serial) {
            Ok(current)
        } else {
            current
                .checked_add(size_of::<Pending>())
                .ok_or(ReplicaError::Capacity)
        }
    }

    pub(super) fn check_staging(&self) -> Result<(), ReplicaError> {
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
