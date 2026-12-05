//! 每帧采用已完成的后台网格，并在周转区有空位时接纳新工作。

use std::sync::Arc;

use bevy_ecs::prelude::Commands;
use space::{ChunkKey, Frame};
use voxel::Lookup;
use world_state::ContextStatus;

use crate::terrain::{PreparedTerrainMesh, TerrainResources};
use terrain_display::{DisplayOwner, DisplayTicket, NaturalDisplay};

use super::{
    NaturalScene, SceneAssets, SceneBudget, SceneError, SceneProgress,
    packing::PackSource,
    state::{Blocked, Entry, Pending},
};

#[derive(Debug)]
enum DisplayAction {
    Release(ChunkKey, DisplayTicket),
    Rebuild(ChunkKey, DisplayTicket),
}

/// 一轮场景推进的计数与显示交接。运行层应在本轮推进后应用交接。
#[must_use = "需将场景接管和重建请求交还显示所有者"]
#[derive(Debug)]
pub struct SceneAdvance {
    progress: SceneProgress,
    owner: DisplayOwner,
    actions: Vec<DisplayAction>,
}

impl SceneAdvance {
    /// 取得本轮场景工作计数；仅检查场景本身时可独立读取。
    #[must_use]
    pub const fn progress(&self) -> SceneProgress {
        self.progress
    }

    /// 将同一实例的接管确认与重建请求交还显示层，并返回本轮计数。
    pub fn apply(self, display: &mut NaturalDisplay) -> SceneProgress {
        for action in self.actions {
            match action {
                DisplayAction::Release(key, ticket) => {
                    display.release_payload(&self.owner, key, ticket);
                }
                DisplayAction::Rebuild(key, ticket) => {
                    display.request_payload(&self.owner, key, ticket);
                }
            }
        }
        self.progress
    }
}

impl NaturalScene {
    /// 撤下失效表现、重定位、回收旧组，并在预算内安装网格和派发后台打包。
    ///
    /// 应在显示推进之后调用，命令应在渲染提取前应用。此方法只轮询后台工作，
    /// 不等待它完成。同上下文的较早票号仍可先采用，再追上最新显示结果。
    ///
    /// # Errors
    ///
    /// 显示所有者不符、布局或工作结果无效、资源或参考系错误时返回诊断。
    pub fn advance(
        &mut self,
        display: &NaturalDisplay,
        frame: Frame,
        assets: &mut SceneAssets<'_>,
        resources: &mut TerrainResources,
        commands: &mut Commands<'_, '_>,
        budget: SceneBudget,
    ) -> Result<SceneAdvance, SceneError> {
        if !display.matches_owner(&self.owner) {
            return Err(SceneError::WrongDisplay);
        }
        self.prune(display, commands);
        self.rebase(frame, commands)?;
        resources.retain_pending(|content, mode| {
            mode == self.shading && display.scene_keys().any(|key| {
                matches!(display.displayed(key), Lookup::Known(record)
                    if Arc::ptr_eq(record.sources().content(), content)
                        && display.source_status(key, record.sources(), record.is_speculative()) == Some(ContextStatus::Compatible))
            })
        });
        let mut progress = SceneProgress::default();
        let mut actions = Vec::new();
        let mut removals = budget.removals;
        self.reclaim(assets, resources, &mut removals, &mut progress);
        progress.prepared = self.poll_packing(display, budget.updates)?;
        let candidates = self.candidate_keys(display);
        let mut empty_keys = candidates
            .iter()
            .copied()
            .filter(
                |&key| matches!(display.displayed(key), Lookup::Known(record) if record.is_empty()),
            )
            .peekable();
        for _ in 0..budget.updates {
            let pending = if let Some(pending) = self.pending.take() {
                pending
            } else {
                let ready = self
                    .packing
                    .ready_keys()
                    .min_by_key(|&key| display.priority(key));
                while empty_keys
                    .peek()
                    .is_some_and(|&key| self.candidate(display, key, budget.upload_bytes).is_none())
                {
                    empty_keys.next();
                }
                if let Some(record) = empty_keys
                    .peek()
                    .copied()
                    .filter(|&key| {
                        ready.is_none_or(|ready| display.priority(key) < display.priority(ready))
                    })
                    .and_then(|key| self.candidate(display, key, budget.upload_bytes))
                {
                    empty_keys.next();
                    self.install_empty(record, commands);
                    if record.payload().is_some() {
                        actions.push(DisplayAction::Release(record.key(), record.ticket()));
                    }
                    progress.prepared += 1;
                    progress.installed += 1;
                    continue;
                }
                let Some(job) = ready.and_then(|key| self.packing.take_ready(key)) else {
                    break;
                };
                Pending {
                    job,
                    replacing: false,
                }
            };
            let tag = pending.job.source.tag;
            let installed = progress.installed;
            if let Some(pending) = self.adopt_packed(
                pending,
                frame,
                assets,
                resources,
                commands,
                budget.upload_bytes,
                &mut removals,
                &mut progress,
            )? {
                self.pending = Some(pending);
                break;
            }
            if progress.installed != installed {
                actions.push(DisplayAction::Release(tag.key, tag.ticket));
            }
        }
        self.dispatch_packing(display, &candidates, resources, budget, &mut actions)?;
        resources.collect_unused(assets.images, assets.buffers);
        Ok(SceneAdvance {
            progress,
            owner: display.owner(),
            actions,
        })
    }

    fn poll_packing(
        &mut self,
        display: &NaturalDisplay,
        updates: usize,
    ) -> Result<usize, SceneError> {
        let entries = &self.entries;
        let blocked = &mut self.blocked;
        #[cfg(feature = "profiling")]
        let limit = self
            .limits
            .max_prepared_bytes
            .min(self.limits.max_asset_bytes)
            .get();
        self.packing.poll(
            updates,
            |source| current(entries.get(&source.tag.key), source, display),
            |tag, required| {
                #[cfg(feature = "profiling")]
                tracing::info!(target: "verdantor::profiling", key = ?tag.key, ticket = tag.ticket.value(), mode = ?tag.mode, required, limit, "render.scene.oversize");
                blocked.insert(
                    tag.key,
                    Blocked {
                        ticket: tag.ticket,
                        bytes: required,
                    },
                );
            },
        )
    }

    fn dispatch_packing(
        &mut self,
        display: &NaturalDisplay,
        candidates: &[ChunkKey],
        resources: &mut TerrainResources,
        budget: SceneBudget,
        actions: &mut Vec<DisplayAction>,
    ) -> Result<(), SceneError> {
        let waiting = self.pending.as_ref();
        let pending_bytes = waiting.map(|pending| pending.job.mesh.asset_bytes());
        let pending_key = waiting.map(|pending| pending.job.source.tag.key);
        let mut admitted = 0;
        for &key in candidates {
            if admitted == budget.updates {
                break;
            }
            if pending_key == Some(key) || self.packing.contains(key) {
                continue;
            }
            let Some(record) = self
                .candidate(display, key, budget.upload_bytes)
                .filter(|record| !record.is_empty())
            else {
                continue;
            };
            if record.payload().is_none() {
                if display.needs_payload(key, record.ticket()) {
                    actions.push(DisplayAction::Rebuild(key, record.ticket()));
                    admitted += 1;
                }
                continue;
            }
            let layout = resources
                .layout_for(record.sources().content(), self.shading)
                .map_err(|error| SceneError::Terrain { key, error })?;
            if !self.packing.try_submit(record, layout, pending_bytes)? {
                // 保留排在前面的区块的接纳机会；不要让一串小结果持续抢走它所需空间。
                break;
            }
            admitted += 1;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "一次采用需要同帧设备资产、命令和独占上传及回收预算"
    )]
    fn adopt_packed(
        &mut self,
        mut pending: Pending,
        frame: Frame,
        assets: &mut SceneAssets<'_>,
        resources: &mut TerrainResources,
        commands: &mut Commands<'_, '_>,
        upload_bytes: usize,
        removals: &mut usize,
        progress: &mut SceneProgress,
    ) -> Result<Option<Pending>, SceneError> {
        let tag = pending.job.source.tag;
        let key = tag.key;
        let bytes = pending.job.mesh.asset_bytes();
        if bytes > upload_bytes
            || (!pending.replacing && !self.fits_without_old(key, bytes, upload_bytes))
        {
            #[cfg(feature = "profiling")]
            if bytes > upload_bytes {
                tracing::info!(target: "verdantor::profiling", key = ?tag.key, ticket = tag.ticket.value(), mode = ?tag.mode, required = bytes, limit = upload_bytes, "render.scene.oversize");
            } else {
                super::state::profile_packing(tag, "blocked_capacity");
            }
            self.blocked.insert(
                key,
                Blocked {
                    ticket: tag.ticket,
                    bytes,
                },
            );
            return Ok(None);
        }
        if bytes > upload_bytes - progress.uploaded_bytes {
            #[cfg(feature = "profiling")]
            super::state::profile_packing(tag, "waiting_upload");
            return Ok(Some(pending));
        }
        resources
            .check_mesh_buffer(std::mem::size_of_val(pending.job.mesh.influences()))
            .map_err(|error| SceneError::Terrain { key, error })?;
        let content = resources
            .ensure_layout(pending.job.mesh.layout(), assets.images, assets.buffers)
            .map_err(|error| SceneError::Terrain { key, error })?;
        let Some(content) = content else {
            #[cfg(feature = "profiling")]
            super::state::profile_packing(tag, "waiting_content");
            return Ok(Some(pending));
        };
        if !self.fits_now(bytes, upload_bytes) {
            if let Some(old) = self
                .entries
                .get_mut(&key)
                .and_then(|entry| entry.rendered.take())
            {
                self.retire(old, commands);
                pending.replacing = true;
                self.reclaim(assets, resources, removals, progress);
            }
            if !self.fits_now(bytes, upload_bytes) {
                #[cfg(feature = "profiling")]
                super::state::profile_packing(tag, "waiting_reclaim");
                return Ok(Some(pending));
            }
        }
        let asset = PreparedTerrainMesh::bind(pending.job.mesh, content)
            .map_err(|error| SceneError::Terrain { key, error })?;
        self.install(pending.job.source, asset, frame, assets, commands)?;
        progress.uploaded_bytes += bytes;
        progress.installed += 1;
        Ok(None)
    }
}

pub(super) fn current(
    entry: Option<&Entry>,
    source: &mut PackSource,
    display: &NaturalDisplay,
) -> bool {
    entry.is_none_or(|entry| entry.ticket.value() < source.tag.ticket.value())
        && source.compatible(display)
}
