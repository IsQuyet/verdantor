use std::{
    sync::{Arc, Weak},
    time::Instant,
};

#[cfg(feature = "profiling")]
use net::BatchManifest;
use net::{BatchChange, HoldingBoundary};

use super::{
    chunk::PendingChunk,
    replica::Replica,
    types::{AdoptOutcome, SyncState},
};
use crate::{
    ConfirmedView, PreparedBatch, ReplicaError, directory::ConfirmedDirectory, view::ViewPosition,
};

impl Replica {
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
        super::tests::CANDIDATE_BUILDS.set(super::tests::CANDIDATE_BUILDS.get() + 1);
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
}
