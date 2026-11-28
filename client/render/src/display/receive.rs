use std::sync::Arc;

use compute::TaskEvent;
use crossbeam_channel::TryRecvError;
use world_state::ContextStatus;

use crate::{
    DisplayError,
    task::{DisplayBuild, MeshCompletion, TaskKey},
};

use super::{
    group::WorkState,
    record::DisplayRecord,
    schedule::output_issue,
    source,
    state::NaturalDisplay,
    types::{DisplayIssue, DisplayProgress},
};

impl NaturalDisplay {
    pub(super) fn receive(
        &mut self,
        budget: usize,
        progress: &mut DisplayProgress,
    ) -> Result<(), DisplayError> {
        for _ in 0..budget {
            let event = match self.executor.try_receive() {
                Ok(event) => event,
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    return Err(DisplayError::Compute {
                        key: None,
                        message: "显示计算域意外退出".to_owned(),
                    });
                }
            };
            let (tag, output) = match event {
                TaskEvent::Failed { key, message } => {
                    #[cfg(feature = "profiling")]
                    tracing::info!(target: "verdantor::profiling", key = ?key.map(|tag| tag.key), ticket = key.map(|tag| tag.ticket.value()), mode = ?key.map(|tag| tag.mode), error = %message, "render.display.fault");
                    if let Some(tag) = key {
                        self.remove_in_flight(tag.ticket);
                    }
                    return Err(DisplayError::Compute {
                        key: key.map(|tag| tag.key),
                        message,
                    });
                }
                TaskEvent::Completed { key, output } => (key, output),
            };
            #[cfg(feature = "profiling")]
            let _span = tracing::info_span!(target: "verdantor::profiling", "render.display.report", key = ?tag.key, ticket = tag.ticket.value(), mode = ?tag.mode).entered();
            let Some(physical) = self.remove_in_flight(tag.ticket) else {
                #[cfg(feature = "profiling")]
                profile_result(tag, "stale_ticket");
                progress.stale += 1;
                continue;
            };
            if physical.key != tag.key || physical.mode != tag.mode {
                #[cfg(feature = "profiling")]
                profile_result(tag, "invalid_identity");
                return Err(DisplayError::ResultSource { key: tag.key });
            }
            if tag.mode != self.mode {
                #[cfg(feature = "profiling")]
                profile_result(tag, "stale_mode");
                progress.stale += 1;
                continue;
            }
            let Some(entry) = self.entries.get_mut(&tag.key) else {
                #[cfg(feature = "profiling")]
                profile_result(tag, "stale_target");
                progress.stale += 1;
                continue;
            };
            if !matches!(entry.work, WorkState::Loading { ticket, .. } if ticket == tag.ticket) {
                #[cfg(feature = "profiling")]
                profile_result(tag, "stale_work");
                progress.stale += 1;
                continue;
            }
            self.update_entry(tag.key, |entry, _| entry.work = WorkState::Idle);
            self.complete(tag, output, physical.speculative, progress)?;
        }
        Ok(())
    }

    fn complete(
        &mut self,
        tag: TaskKey,
        output: MeshCompletion,
        speculative: bool,
        progress: &mut DisplayProgress,
    ) -> Result<(), DisplayError> {
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(target: "verdantor::profiling", "render.display.validate", key = ?tag.key, ticket = tag.ticket.value(), mode = ?tag.mode).entered();
        match output {
            MeshCompletion::Cancelled => {
                #[cfg(feature = "profiling")]
                profile_result(tag, "cancelled");
            }
            MeshCompletion::Oversize {
                sources,
                required,
                limit,
            } => {
                #[cfg(feature = "profiling")]
                tracing::info!(target: "verdantor::profiling", key = ?tag.key, ticket = tag.ticket.value(), mode = ?tag.mode, required, limit, "render.display.oversize");
                if sources.run_id() != self.run {
                    #[cfg(feature = "profiling")]
                    profile_result(tag, "invalid_identity");
                    return Err(DisplayError::ResultSource { key: tag.key });
                }
                let checked = self
                    .entries
                    .get(&tag.key)
                    .and_then(|entry| self.groups.get(&entry.group))
                    .map_or(source::Check::Stale, |group| {
                        source::check(&sources, speculative, &group.view)
                    });
                let Some((sources, speculative)) = checked.resolve_with(|| sources, speculative)
                else {
                    // 超限只证明旧输入不能构建，不约束已经到达的较新输入。
                    #[cfg(feature = "profiling")]
                    profile_result(tag, "stale_sources");
                    progress.stale += 1;
                    return Ok(());
                };
                if limit < self.limits.max_mesh_bytes.get() {
                    #[cfg(feature = "profiling")]
                    profile_result(tag, "blocked_build");
                    self.update_entry(tag.key, |entry, _| {
                        entry.work = WorkState::BlockedMesh {
                            sources: Arc::new(sources),
                            speculative,
                            required: Some(required),
                            issue: DisplayIssue::BuildBytes { required, limit },
                        };
                    });
                    return Ok(());
                }
                let usage = self.output_usage();
                let Some(entry) = self.entries.get(&tag.key) else {
                    return Ok(());
                };
                let old = entry
                    .displayed
                    .as_ref()
                    .map(|record| record.memory_usage().total_bytes());
                let Some(issue) = output_issue(self.limits, usage, old, Some(required)) else {
                    return Err(DisplayError::ResultSource { key: tag.key });
                };
                #[cfg(feature = "profiling")]
                profile_result(tag, "blocked_capacity");
                self.update_entry(tag.key, |entry, _| {
                    entry.work = WorkState::BlockedMesh {
                        sources: Arc::new(sources),
                        speculative,
                        required: Some(required),
                        issue,
                    };
                });
            }
            MeshCompletion::Built(result) => {
                let build = result.map_err(|error| {
                    #[cfg(feature = "profiling")]
                    profile_result(tag, "fault");
                    error.at(tag.key)
                })?;
                if build.mesh.key() != tag.key
                    || build.sources.run_id() != self.run
                    || build.mesh.mode() != tag.mode
                {
                    #[cfg(feature = "profiling")]
                    profile_result(tag, "invalid_identity");
                    return Err(DisplayError::ResultSource { key: tag.key });
                }
                if self.source_status(tag.key, &build.sources, false)
                    != Some(ContextStatus::Compatible)
                    || self
                        .entries
                        .get(&tag.key)
                        .and_then(|entry| entry.displayed.as_ref())
                        .is_some_and(|displayed| displayed.ticket.value() >= tag.ticket.value())
                {
                    #[cfg(feature = "profiling")]
                    profile_result(tag, "stale_sources_or_ticket");
                    progress.stale += 1;
                    return Ok(());
                }
                self.install(tag, build, speculative, progress);
            }
        }
        Ok(())
    }

    fn install(
        &mut self,
        tag: TaskKey,
        mut build: DisplayBuild,
        mut speculative: bool,
        progress: &mut DisplayProgress,
    ) {
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(target: "verdantor::profiling", "render.display.adopt", key = ?tag.key, ticket = tag.ticket.value(), mode = ?tag.mode).entered();
        let usage = self.output_usage();
        let limits = self.limits;
        self.update_entry(tag.key, |entry, view| {
            let old = entry
                .displayed
                .as_ref()
                .map(|record| record.memory_usage().total_bytes());
            let fresh = match source::check(&build.sources, speculative, view) {
                source::Check::Unchanged => true,
                source::Check::Rebound { sources, speculative: predicted } => {
                    let Some(rebound) = DisplayRecord::rebound_usage(build.usage, &build.sources, &sources) else {
                        progress.stale += 1;
                        return;
                    };
                    build.sources = sources;
                    build.usage = rebound;
                    speculative = predicted;
                    true
                }
                source::Check::Stale => false,
            };
            let required = build.usage.total_bytes();
            if speculative && !fresh {
                #[cfg(feature = "profiling")]
                profile_result(tag, "stale_prediction");
                progress.stale += 1;
                return;
            }
            if let Some(issue) = output_issue(limits, usage, old, Some(required)) {
                if !fresh {
                    #[cfg(feature = "profiling")]
                    profile_result(tag, "stale_capacity");
                    progress.stale += 1;
                    return;
                }
                #[cfg(feature = "profiling")]
                profile_result(tag, "blocked_capacity");
                entry.work = WorkState::BlockedMesh {
                    sources: Arc::new(build.sources),
                speculative,
                    required: Some(required),
                    issue,
                };
                return;
            }
            entry.displayed = Some(DisplayRecord {
                ticket: tag.ticket,
                mesh: Arc::new(build.mesh),
                materials: Arc::new(build.materials),
                blocks: Arc::new(build.blocks),
                sources: Arc::new(build.sources),
                speculative,
                usage: build.usage,
            });
            entry.work = if fresh {
                WorkState::Fresh
            } else {
                WorkState::Idle
            };
            progress.installed += 1;
            #[cfg(feature = "profiling")]
            tracing::info!(target: "verdantor::profiling", key = ?tag.key, ticket = tag.ticket.value(), mode = ?tag.mode, empty = entry.displayed.as_ref().is_some_and(DisplayRecord::is_empty), fresh, bytes = required, "render.display.installed");
        });
    }
}

#[cfg(feature = "profiling")]
pub(super) fn profile_result(tag: TaskKey, result: &'static str) {
    tracing::info!(target: "verdantor::profiling", key = ?tag.key, ticket = tag.ticket.value(), mode = ?tag.mode, result, "render.display.result");
}
