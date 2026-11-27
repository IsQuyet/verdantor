use std::sync::Arc;

use content::{ContentChunk, ContentRuleError};
use space::ChunkKey;
use voxel::ChunkIndex;
#[cfg(feature = "profiling")]
use world_state::WorldRun;
use world_state::{ChunkSnapshot, GenerationId, SavedWatermark};
use worldgen::Generator;

#[cfg(feature = "profiling")]
use crate::identity::GenerationOwnerId;
use crate::{GenerationCompletion, GenerationJob, ResidencyError, task::JobOutput};

use super::{
    directory::Residency,
    slots::{Slot, WorkState},
    types::InstallOutcome,
};

#[cfg(feature = "profiling")]
fn trace_install_result(
    world_run: WorldRun,
    source_owner_id: Option<GenerationOwnerId>,
    target_owner_id: Option<GenerationOwnerId>,
    generation_serial: u64,
    chunk: ChunkKey,
    outcome: &'static str,
) {
    tracing::info!(
        target: "verdantor::profiling",
        world_run = ?world_run,
        source_owner_id = ?source_owner_id,
        target_owner_id = ?target_owner_id,
        generation_serial,
        chunk = ?chunk,
        outcome,
        "world.generation.install.result",
    );
}

impl<G: Generator + 'static> Residency<G> {
    /// 按每次预算移交生成请求，任务须执行或取消后交回完成结果。
    ///
    /// 已取消需求的物理任务仍占在途容量，防止反复移动兴趣创建无限后台工作。
    ///
    /// # Errors
    ///
    /// 任务编号不足以完整派发本批时拒绝本批，不回绕或部分派发。
    pub fn load_requests(
        &mut self,
        budget: usize,
    ) -> Result<Vec<GenerationJob<G>>, ResidencyError> {
        let physical = self.in_flight.len();
        let available = self
            .limits
            .max_in_flight
            .get()
            .saturating_sub(physical)
            .min(
                self.limits
                    .max_resident_chunks
                    .get()
                    .saturating_sub(self.slots.resident.chunks)
                    .saturating_sub(physical),
            )
            .min(budget);
        if available == 0 {
            return Ok(Vec::new());
        }
        // 只扫描可派发索引，以最新来源评分，不缓存中心或优先级变化前的距离。
        let mut keys = Vec::with_capacity(self.slots.queued.len());
        for &key in &self.slots.queued {
            let rank = self
                .interests
                .values()
                .filter_map(|interest| interest.rank(key))
                .min()
                .ok_or(ResidencyError::SourceMismatch { key })?;
            keys.push((rank, key));
        }
        let order = |(rank, key): &((u8, u128), ChunkKey)| (*rank, key.space().0, key.coords());
        if available < keys.len() {
            keys.select_nth_unstable_by_key(available, order);
            keys.truncate(available);
        }
        keys.sort_unstable_by_key(order);
        let count = u64::try_from(keys.len()).map_err(|_| ResidencyError::TicketExhausted)?;
        self.next_serial
            .checked_add(count)
            .ok_or(ResidencyError::TicketExhausted)?;
        let mut jobs = Vec::with_capacity(keys.len());
        for (_, key) in keys {
            self.next_serial += 1;
            #[cfg(feature = "profiling")]
            let _span = tracing::info_span!(
                target: "verdantor::profiling",
                "world.generation.dispatch",
                world_run = ?self.owner.run,
                generation_owner_id = ?self.owner.diagnostic_id,
                generation_serial = self.next_serial,
                chunk = ?key,
            )
            .entered();
            self.slots
                .set_pending(key, WorkState::Loading(self.next_serial));
            self.in_flight.insert(self.next_serial, key);
            #[cfg(feature = "profiling")]
            tracing::info!(
                target: "verdantor::profiling",
                world_run = ?self.owner.run,
                generation_owner_id = ?self.owner.diagnostic_id,
                generation_serial = self.next_serial,
                chunk = ?key,
                outcome = "dispatched",
                "world.generation.dispatch.result"
            );
            jobs.push(GenerationJob {
                generator: Arc::clone(&self.generator),
                owner: Arc::clone(&self.owner),
                serial: self.next_serial,
                key,
                input: self.generator.input_id(key.space()),
            });
        }
        Ok(jobs)
    }

    /// 在所有者线程检查并接纳一个完成结果，不允许任务直接发布。
    ///
    /// # Errors
    ///
    /// 生成失败、输入或内容来源不符、驻留数或载荷字节超预算时不安装结果。
    /// 生成错误等待显式重试，容量错误在腾出驻留空间后可重试。
    pub fn complete(
        &mut self,
        completion: GenerationCompletion,
    ) -> Result<InstallOutcome, ResidencyError> {
        let GenerationCompletion {
            owner,
            serial,
            key,
            input,
            result,
        } = completion;
        #[cfg(feature = "profiling")]
        let source_owner_id = owner.diagnostic_id;
        #[cfg(feature = "profiling")]
        let target_owner_id = self.owner.diagnostic_id;
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(
            target: "verdantor::profiling",
            "world.generation.install",
            world_run = ?owner.run,
            source_owner_id = ?source_owner_id,
            target_owner_id = ?target_owner_id,
            generation_serial = serial,
            chunk = ?key,
        )
        .entered();
        if !Arc::ptr_eq(&self.owner, &owner) || self.in_flight.get(&serial) != Some(&key) {
            #[cfg(feature = "profiling")]
            trace_install_result(
                owner.run,
                source_owner_id,
                target_owner_id,
                serial,
                key,
                "stale_owner_or_serial",
            );
            return Ok(InstallOutcome::Stale);
        }
        self.in_flight.remove(&serial);
        if self.slots.pending(&key) != Some(WorkState::Loading(serial)) {
            #[cfg(feature = "profiling")]
            trace_install_result(
                owner.run,
                source_owner_id,
                target_owner_id,
                serial,
                key,
                "stale_pending_state",
            );
            return Ok(InstallOutcome::Stale);
        }
        let outcome = match result {
            JobOutput::Cancelled => {
                self.slots.set_pending(key, WorkState::Queued);
                #[cfg(feature = "profiling")]
                trace_install_result(
                    owner.run,
                    source_owner_id,
                    target_owner_id,
                    serial,
                    key,
                    "cancelled",
                );
                return Ok(InstallOutcome::Cancelled);
            }
            JobOutput::Deferred => {
                self.slots.set_pending(key, WorkState::Deferred);
                #[cfg(feature = "profiling")]
                trace_install_result(
                    owner.run,
                    source_owner_id,
                    target_owner_id,
                    serial,
                    key,
                    "deferred",
                );
                return Ok(InstallOutcome::Deferred);
            }
            JobOutput::Generated(result) => self.install_generated(key, input, result),
            JobOutput::Restored(result) => self.install_restored(key, input, result),
        };
        #[cfg(feature = "profiling")]
        trace_install_result(
            owner.run,
            source_owner_id,
            target_owner_id,
            serial,
            key,
            match &outcome {
                Ok(_) => "installed",
                Err((_, label)) => label,
            },
        );
        outcome.map_err(|(error, _)| error)
    }

    fn install_restored(
        &mut self,
        key: ChunkKey,
        input: GenerationId,
        result: Result<ChunkSnapshot, String>,
    ) -> Result<InstallOutcome, (ResidencyError, &'static str)> {
        if input != self.generator.input_id(key.space()) {
            self.slots.set_pending(key, WorkState::Failed);
            return Err((
                ResidencyError::SourceMismatch { key },
                "invalid_generation_input",
            ));
        }
        let snapshot = match result {
            Ok(snapshot) => snapshot,
            Err(message) => {
                self.slots.set_pending(key, WorkState::Failed);
                return Err((ResidencyError::Load { key, message }, "load_failed"));
            }
        };
        // 恢复器在读事务中核对耐久确认，快照可早于模拟线程下一次采样水位到达。
        if snapshot.key() != key
            || snapshot.changed_at().run() != self.owner.run
            || snapshot.changed_at().seq().value() > self.published.seq().value()
            || snapshot.generation() != input
            || snapshot.data().content().id() != self.generator.content().id()
        {
            self.slots.set_pending(key, WorkState::Failed);
            return Err((ResidencyError::SourceMismatch { key }, "restore_mismatch"));
        }
        if let Err(error) = self.slots.install(snapshot, self.limits) {
            let label = if matches!(
                &error,
                ResidencyError::ResidentLimit { .. } | ResidencyError::PayloadLimit { .. }
            ) {
                "capacity_blocked"
            } else {
                "install_failed"
            };
            return Err((error, label));
        }
        self.register_interest_changes([key]);
        Ok(InstallOutcome::Installed)
    }

    fn install_generated(
        &mut self,
        key: ChunkKey,
        input: GenerationId,
        result: Result<ContentChunk, (ChunkIndex, ContentRuleError)>,
    ) -> Result<InstallOutcome, (ResidencyError, &'static str)> {
        if input != self.generator.input_id(key.space()) {
            self.slots.set_pending(key, WorkState::Failed);
            return Err((
                ResidencyError::SourceMismatch { key },
                "invalid_generation_input",
            ));
        }
        let data = match result {
            Ok(data) => data,
            Err((index, error)) => {
                self.slots.set_pending(key, WorkState::Failed);
                return Err((
                    ResidencyError::Generation { key, index, error },
                    "generation_failed",
                ));
            }
        };
        if self.saved.is_some() {
            self.slots.set_pending(key, WorkState::Failed);
            return Err((ResidencyError::SourceMismatch { key }, "missing_restore"));
        }
        if data.content().id() != self.generator.content().id() {
            self.slots.set_pending(key, WorkState::Failed);
            return Err((ResidencyError::SourceMismatch { key }, "content_mismatch"));
        }
        if let Err(error) = self.slots.install(
            ChunkSnapshot::baseline(self.owner.run, key, input, data),
            self.limits,
        ) {
            let label = if matches!(
                &error,
                ResidencyError::ResidentLimit { .. } | ResidencyError::PayloadLimit { .. }
            ) {
                "capacity_blocked"
            } else {
                "install_failed"
            };
            return Err((error, label));
        }
        self.register_interest_changes([key]);
        Ok(InstallOutcome::Installed)
    }

    /// 将仍然需要的失败、容量阻塞或暂缓恢复项重新排队，不扫描世界或丢失原需求。
    pub fn retry(&mut self, key: ChunkKey) -> bool {
        if matches!(
            self.slots.pending(&key),
            Some(WorkState::Failed | WorkState::Blocked | WorkState::Deferred)
        ) {
            self.slots.set_pending(key, WorkState::Queued)
        } else {
            false
        }
    }

    /// 采纳耐久前缀，按预算卸载已离开所有滞回范围且可恢复的 Chunk。
    ///
    /// 持久实例使用已确认前缀，临时实例仅回收可重建的生成基线。
    ///
    /// # Errors
    ///
    /// 水位违反 [`Self::observe_saved`] 的条件时拒绝，不卸载任何数据。
    pub fn evict_saved(
        &mut self,
        budget: usize,
        saved: SavedWatermark,
    ) -> Result<Vec<ChunkKey>, ResidencyError> {
        self.observe_saved(saved)?;
        if budget == 0 {
            return Ok(Vec::new());
        }
        let mut evicted: Vec<_> = self
            .slots
            .entries
            .iter()
            .filter_map(|(&key, slot)| {
                let Slot::Resident(data) = slot else {
                    return None;
                };
                (self.can_reload(&data.snapshot)
                    && !self
                        .interests
                        .values()
                        .any(|interest| interest.retention.contains(key)))
                .then_some(key)
            })
            .collect();
        let order = |key: &ChunkKey| (key.space().0, key.coords());
        if budget < evicted.len() {
            evicted.select_nth_unstable_by_key(budget, order);
            evicted.truncate(budget);
        }
        evicted.sort_unstable_by_key(order);
        self.slots.evict(&evicted)?;
        self.geometry.remove_inputs(&evicted);
        self.register_interest_changes(evicted.iter().copied());
        Ok(evicted)
    }
}
