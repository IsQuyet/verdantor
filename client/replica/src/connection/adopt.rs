use std::time::Instant;

use super::session::ClientSession;
use crate::{AdoptOutcome, GroupId, PreparedBatch, ReplicaError, facts::Fact};

impl ClientSession {
    /// 应用层在采用阶段为本组准备候选，不在接收阶段自动发布。
    ///
    /// 上次采用回执尚未交给传输时暂不准备下一批，其他丢弃事实由连接有界排队。
    ///
    /// # Errors
    ///
    /// 完整性、容量或时间错误时保留旧视图，连接层按故障性质恢复或结束连接。
    pub fn prepare(
        &mut self,
        id: GroupId,
        now: Instant,
    ) -> Result<Option<PreparedBatch>, ReplicaError> {
        if self
            .audit
            .as_ref()
            .is_some_and(|audit| audit.group == Some(id))
        {
            return Ok(None);
        }
        let result = self.groups.get_mut(&id).map_or(Ok(None), |group| {
            if self.facts.installed(group.replica.subscription()) {
                Ok(None)
            } else {
                group.replica.prepare(now)
            }
        });
        if let Err(error) = result {
            self.handle_error(id, error);
        }
        result
    }

    /// 应用层配套交互状态准备完成后，在独占采用阶段发布整组候选。
    ///
    /// 仅成功采用登记安装回执，待发送事实保留到传输接纳，先于该订阅的退役消息发送。
    ///
    /// # Errors
    ///
    /// 事实容量或身份不足时返回 FactCapacity，不发布且可重新准备候选。
    /// 事实预检通过后，失效凭证返回 Stale。候选超时则安排重新同步。
    pub fn adopt(
        &mut self,
        id: GroupId,
        candidate: PreparedBatch,
        now: Instant,
    ) -> Result<AdoptOutcome, ReplicaError> {
        #[cfg(feature = "profiling")]
        let profile_batch = candidate.id();
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(
            target: "verdantor::profiling",
            "replica.group.adopt",
            group = ?id,
            subscription = ?profile_batch.subscription(),
            batch = ?profile_batch,
        )
        .entered();
        if self
            .audit
            .as_ref()
            .is_some_and(|audit| audit.group == Some(id))
        {
            #[cfg(feature = "profiling")]
            tracing::info!(target: "verdantor::profiling", group = ?id, subscription = ?profile_batch.subscription(), batch = ?profile_batch, outcome = "audit_frozen", "replica.group.adopt.result");
            return Ok(AdoptOutcome::Stale);
        }
        let fact = Fact::Installed {
            batch: candidate.id(),
            discarded: candidate.discarded.clone(),
        };
        let Some(serial) = self.next_fact else {
            #[cfg(feature = "profiling")]
            tracing::info!(target: "verdantor::profiling", group = ?id, subscription = ?profile_batch.subscription(), batch = ?profile_batch, outcome = "installed_fact_identity_exhausted", "replica.group.adopt.result");
            return Err(ReplicaError::FactCapacity);
        };
        if self.facts.check(&fact, self.limits).is_err() {
            #[cfg(feature = "profiling")]
            tracing::info!(target: "verdantor::profiling", group = ?id, subscription = ?profile_batch.subscription(), batch = ?profile_batch, outcome = "installed_fact_capacity_blocked", "replica.group.adopt.result");
            return Err(ReplicaError::FactCapacity);
        }
        let result = if let Some(group) = self.groups.get_mut(&id) {
            group.replica.adopt(candidate, now)
        } else {
            Ok(AdoptOutcome::Stale)
        };
        match result {
            Ok(AdoptOutcome::Applied(_)) => {
                self.facts.push(serial, fact);
                self.next_fact = serial.checked_add(1);
                if let Some(group) = self.groups.get_mut(&id) {
                    group.attempts = 0;
                    group.reconcile_prediction(
                        &self.content,
                        self.limits.replica.confirmed_chunks.get(),
                    );
                }
            }
            Err(error) => self.handle_error(id, error),
            Ok(AdoptOutcome::Stale) => {}
        }
        #[cfg(feature = "profiling")]
        tracing::info!(
            target: "verdantor::profiling",
            group = ?id,
            subscription = ?profile_batch.subscription(),
            batch = ?profile_batch,
            result = ?result,
            fact_serial = serial.get(),
            "replica.group.adopt.result",
        );
        result
    }
}
