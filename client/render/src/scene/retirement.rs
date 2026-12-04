use std::collections::{VecDeque, hash_map::IntoValues};

use bevy_ecs::prelude::{Commands, Entity};
use space::ChunkKey;

use crate::terrain::TerrainResources;

use super::{
    SceneAssets, SceneError, assets::AssetGroup, packing::PackingQueue, release::ReleaseFence,
    source_retirement::Reclaimer, state::Entry,
};

/// 已隐藏的自然场景及其尚待释放的资源。
///
/// 所有权从 [`super::NaturalScene`] 移交，退役流程无需再读取旧显示结果。
/// 提前销毁时会收齐已经提交的来源回收批次，窗口运行期间应持续调用 [`Self::advance`]。
#[must_use]
pub struct SceneRetirement {
    root: Option<Entity>,
    entries: IntoValues<ChunkKey, Entry>,
    retired: VecDeque<AssetGroup>,
    fence: Option<ReleaseFence>,
    packing: PackingQueue,
    sources: Option<Reclaimer>,
}

impl SceneRetirement {
    pub(super) const fn new(
        root: Option<Entity>,
        entries: IntoValues<ChunkKey, Entry>,
        retired: VecDeque<AssetGroup>,
        packing: PackingQueue,
    ) -> Self {
        Self {
            root,
            entries,
            retired,
            fence: None,
            packing,
            sources: None,
        }
    }

    /// 逐项释放主世界场景。每个空条目、有效网格或已撤下资产组各消耗一个工作额度。
    ///
    /// 同一退役过程沿用原场景的资源所有者，并在渲染提取前应用命令。已撤下条目的
    /// 区块来源由后台回收；上一批未完成时保留尚未处理的条目，供后续帧继续推进。
    /// `true` 表示主世界、后台打包和来源回收均已排空；若渲染器已接入，也已确认资产卸载和在途提交完成。
    ///
    /// # Errors
    ///
    /// 后台打包或来源回收故障、卸载跟踪超限、设备更换或当前资源所有者另有退役等待提交时返回错误。
    pub fn advance(
        &mut self,
        assets: &mut SceneAssets<'_>,
        resources: &mut TerrainResources,
        commands: &mut Commands<'_, '_>,
        budget: usize,
    ) -> Result<bool, SceneError> {
        let cpu_complete = {
            #[cfg(feature = "profiling-detailed")]
            let _span =
                tracing::info_span!(target: "verdantor::profiling", "render.scene.retire_packing")
                    .entered();
            self.packing.drain(budget)?
        };
        let assets_complete = self.advance_assets(assets, resources, commands, budget)?;
        let sources_complete =
            self.entries.len() == 0 && self.sources.as_mut().map_or(Ok(true), Reclaimer::finish)?;
        Ok(cpu_complete && assets_complete && sources_complete)
    }

    fn advance_assets(
        &mut self,
        assets: &mut SceneAssets<'_>,
        resources: &mut TerrainResources,
        commands: &mut Commands<'_, '_>,
        budget: usize,
    ) -> Result<bool, SceneError> {
        if let Some(fence) = &self.fence {
            return fence.completed();
        }
        let batch_limit = budget
            .saturating_sub(self.retired.len())
            .min(self.entries.len());
        let reclaimer = if batch_limit == 0 {
            None
        } else {
            let reclaimer = match &mut self.sources {
                Some(reclaimer) => reclaimer,
                slot @ None => slot.insert(Reclaimer::start()?),
            };
            reclaimer.ready()?.then_some(reclaimer)
        };
        let mut sources = Vec::with_capacity(if reclaimer.is_some() { batch_limit } else { 0 });
        {
            #[cfg(feature = "profiling-detailed")]
            let _span =
                tracing::info_span!(target: "verdantor::profiling", "render.scene.retire_entries")
                    .entered();
            for _ in 0..budget {
                if let Some(group) = self.retired.pop_front() {
                    group.remove(assets, resources.gpu_releases());
                } else if reclaimer.is_some()
                    && let Some(entry) = self.entries.next()
                {
                    if let Some(rendered) = entry.rendered {
                        {
                            #[cfg(feature = "profiling-detailed")]
                            let _span = tracing::info_span!(
                                target: "verdantor::profiling",
                                "render.scene.retire_enqueue_despawn"
                            )
                            .entered();
                            commands.entity(rendered.entity).despawn();
                        }
                        rendered.group.remove(assets, resources.gpu_releases());
                    }
                    sources.push(entry.sources);
                } else {
                    break;
                }
            }
        }
        if let Some(reclaimer) = reclaimer {
            reclaimer.submit(sources)?;
        }
        let finished = self.retired.is_empty() && self.entries.len() == 0;
        if finished && let Some(root) = self.root.take() {
            commands.entity(root).despawn();
        }
        {
            #[cfg(feature = "profiling-detailed")]
            let _span =
                tracing::info_span!(target: "verdantor::profiling", "render.scene.retire_content")
                    .entered();
            resources.collect_unused(assets.images, assets.buffers);
        }
        if !finished {
            return Ok(false);
        }
        resources.retain_pending(|_, _| false);
        let fence = resources.gpu_releases().fence()?;
        let completed = fence.completed();
        self.fence = Some(fence);
        completed
    }
}
