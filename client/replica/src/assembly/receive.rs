use std::{cmp::Ordering, time::Instant};

use net::{BatchChange, BatchId, BatchManifest, ChunkResult, ServerControl};
use world_state::{ChunkSnapshot, ChunkTarget};

use super::{pending::Pending, replica::Replica, types::ReceiveOutcome};
use crate::ReplicaError;

impl Replica {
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
            | ServerControl::AuditClosed { .. }
            | ServerControl::EditOutcome { .. }
            | ServerControl::SavedWatermark(_)
            | ServerControl::CharacterStream(_)
            | ServerControl::MovementSwitched(_) => return Err(ReplicaError::InvalidManifest),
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
            | ServerControl::AuditClosed { .. }
            | ServerControl::EditOutcome { .. }
            | ServerControl::SavedWatermark(_)
            | ServerControl::CharacterStream(_)
            | ServerControl::MovementSwitched(_) => Err(ReplicaError::InvalidManifest),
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
}
