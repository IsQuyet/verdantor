use std::{collections::HashSet, sync::Arc};

use compute::{SubmitRejected, TaskInput};
use mesh::MeshError;
use space::ChunkKey;
use voxel::Lookup;
use world_state::SourceManifest;

use crate::{
    DisplayError, DisplayLimits,
    task::{MeshTask, TaskKey},
};

#[cfg(feature = "profiling")]
use super::receive::profile_result;
use super::{
    group::WorkState,
    record::DisplayTicket,
    source,
    state::{InFlight, NaturalDisplay},
    types::{DisplayIssue, DisplayProgress},
};

impl NaturalDisplay {
    pub(super) fn dispatch(
        &mut self,
        budget: usize,
        progress: &mut DisplayProgress,
    ) -> Result<(), DisplayError> {
        // 本轮只尝试开始时的前 B 项；临时输入压力同样消耗一次候选预算。
        let candidates: Vec<_> = self
            .cache
            .ready
            .iter()
            .take(budget)
            .map(|target| target.key)
            .collect();
        for key in candidates {
            if self.executor.remaining() == 0 {
                break;
            }
            #[cfg(test)]
            self.dispatch_attempts.push(key);
            let usage = self.output_usage();
            let input_available = self.limits.max_input_bytes.get() - self.input_bytes();
            let Some(entry) = self.cache.entries.get(&key) else {
                continue;
            };
            let Some(group) = self.cache.groups.get(&entry.group) else {
                continue;
            };
            #[cfg(feature = "profiling")]
            let _span = tracing::info_span!(target: "verdantor::profiling", "render.display.prepare", key = ?key, mode = ?self.mode).entered();
            let mut requested = HashSet::new();
            let input = match MeshTask::gather(
                key,
                self.mode,
                self.limits
                    .max_mesh_bytes
                    .get()
                    .min(self.limits.max_build_bytes.get()),
                |source| {
                    // 查询前登记，成功和首次缺失都留下算法实际请求轨迹。
                    requested.insert(source);
                    match group.view.snapshot(source) {
                        Lookup::Known(snapshot) => Lookup::Known(snapshot.clone()),
                        Lookup::NotResident => Lookup::NotResident,
                    }
                },
            ) {
                Ok(input) => input,
                Err(MeshError::MissingChunk { key: missing }) => {
                    #[cfg(feature = "profiling")]
                    tracing::info!(target: "verdantor::profiling", key = ?key, mode = ?self.mode, missing = ?missing, "render.display.waiting_input");
                    self.update_entry(key, |entry, _| {
                        entry.work = WorkState::Waiting {
                            key: missing,
                            keys: requested,
                        };
                    });
                    continue;
                }
                Err(error) => {
                    #[cfg(feature = "profiling")]
                    tracing::info!(target: "verdantor::profiling", key = ?key, mode = ?self.mode, error = ?error, "render.display.gather_fault");
                    return Err(DisplayError::Build { key, error });
                }
            };
            let charge = input.input_bytes();
            let Some(bytes) = charge.filter(|&bytes| bytes <= self.limits.max_input_bytes.get())
            else {
                let limit = self.limits.max_input_bytes.get();
                #[cfg(feature = "profiling")]
                tracing::info!(target: "verdantor::profiling", key = ?key, mode = ?self.mode, required = charge, limit, "render.display.blocked_input");
                self.update_entry(key, |entry, _| {
                    entry.work = WorkState::BlockedInput {
                        keys: requested,
                        issue: DisplayIssue::InputBytes {
                            required: charge,
                            limit,
                        },
                    };
                });
                continue;
            };
            let speculative = requested.iter().any(|&key| group.view.predicts(key));
            let old = entry
                .displayed
                .as_ref()
                .map(|record| record.memory_usage().total_bytes());
            if let Some(issue) = output_issue(self.limits, usage, old, None) {
                self.defer_output(key, input.wake_sources(), speculative, issue);
                continue;
            }
            if bytes > input_available {
                continue;
            }
            if self.submit(key, input, requested, bytes, speculative)? {
                progress.submitted += 1;
            } else {
                break;
            }
        }
        Ok(())
    }

    fn defer_output(
        &mut self,
        key: ChunkKey,
        sources: &SourceManifest,
        speculative: bool,
        issue: DisplayIssue,
    ) {
        #[cfg(feature = "profiling")]
        tracing::info!(target: "verdantor::profiling", key = ?key, mode = ?self.mode, issue = ?issue, "render.display.blocked_capacity");
        self.update_entry(key, |entry, view| {
            let Some((sources, speculative)) = source::check(sources, speculative, view)
                .resolve_with(|| sources.clone(), speculative)
            else {
                return;
            };
            entry.work = WorkState::BlockedMesh {
                sources: Arc::new(sources),
                speculative,
                required: None,
                issue,
            };
        });
    }

    fn submit(
        &mut self,
        key: ChunkKey,
        input: MeshTask,
        requested: HashSet<ChunkKey>,
        input_bytes: usize,
        speculative: bool,
    ) -> Result<bool, DisplayError> {
        let serial = self.next_ticket.ok_or(DisplayError::TicketExhausted)?;
        self.next_ticket = serial.checked_add(1);
        let ticket = DisplayTicket(serial);
        let mode = input.mode();
        let tag = TaskKey { key, ticket, mode };
        #[cfg(feature = "profiling")]
        let input = {
            let mut input = input;
            input.profiling_ticket = Some(ticket);
            input
        };
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(target: "verdantor::profiling", "render.display.submit", key = ?key, ticket = ticket.value(), mode = ?mode, input_bytes).entered();
        match self.executor.try_submit(TaskInput::new(tag, input)) {
            Ok(()) => {
                #[cfg(feature = "profiling")]
                profile_result(tag, "submitted");
                self.insert_in_flight(
                    ticket,
                    InFlight {
                        key,
                        mode,
                        input_bytes,
                        speculative,
                    },
                );
                self.update_entry(key, |entry, _| {
                    entry.work = WorkState::Loading {
                        ticket,
                        keys: requested,
                    };
                });
                Ok(true)
            }
            Err(SubmitRejected::Full(input) | SubmitRejected::Failed(input)) => {
                #[cfg(feature = "profiling")]
                profile_result(tag, "submit_rejected");
                drop(input);
                Ok(false)
            }
        }
    }

    pub(super) fn retry_capacity(&mut self) {
        let usage = self.output_usage();
        let limits = self.limits;
        let changed = self.cache.capacity_observation != usage;
        if !changed && self.cache.capacity_dirty.is_empty() {
            return;
        }
        let keys: Vec<_> = if changed {
            self.cache.capacity_observation = usage;
            self.cache.capacity_dirty = HashSet::new();
            self.cache.capacity_blocked.iter().copied().collect()
        } else {
            std::mem::take(&mut self.cache.capacity_dirty)
                .into_iter()
                .collect()
        };
        for key in keys {
            #[cfg(test)]
            {
                self.capacity_checks += 1;
            }
            #[cfg(feature = "profiling")]
            let _span = tracing::info_span!(target: "verdantor::profiling", "render.display.capacity", key = ?key, mode = ?self.mode).entered();
            self.update_entry(key, |entry, _| {
                if let WorkState::BlockedMesh {
                    required, issue, ..
                } = &mut entry.work
                {
                    if matches!(issue, DisplayIssue::BuildBytes { .. }) {
                        return;
                    }
                    let old = entry
                        .displayed
                        .as_ref()
                        .map(|record| record.memory_usage().total_bytes());
                    if let Some(current) = output_issue(limits, usage, old, *required) {
                        *issue = current;
                    } else {
                        #[cfg(feature = "profiling")]
                        tracing::info!(target: "verdantor::profiling", key = ?key, "render.display.capacity_ready");
                        entry.work = WorkState::Idle;
                    }
                }
            });
        }
    }
}

pub(super) fn output_issue(
    limits: DisplayLimits,
    (count, bytes): (usize, usize),
    old: Option<usize>,
    required: Option<usize>,
) -> Option<DisplayIssue> {
    if count - usize::from(old.is_some()) >= limits.max_meshes.get() {
        return Some(DisplayIssue::MeshCount);
    }
    let available = limits.max_mesh_bytes.get() - (bytes - old.unwrap_or(0));
    required
        .filter(|&required| required > available)
        .map(|required| DisplayIssue::MeshBytes {
            required,
            available,
        })
}
