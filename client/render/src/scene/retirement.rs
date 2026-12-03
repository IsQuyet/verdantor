use std::collections::{VecDeque, hash_map::IntoValues};

use bevy_ecs::prelude::{Commands, Entity};
use space::ChunkKey;

use crate::terrain::TerrainResources;

use super::{SceneAssets, SceneError, assets::AssetGroup, release::ReleaseFence, state::Entry};

/// 已隐藏的自然场景及其尚待释放的资源。
///
/// 所有权从 [`super::NaturalScene`] 移交，退役流程无需再读取旧显示结果。
#[must_use]
pub struct SceneRetirement {
    root: Option<Entity>,
    entries: IntoValues<ChunkKey, Entry>,
    retired: VecDeque<AssetGroup>,
    fence: Option<ReleaseFence>,
}

impl SceneRetirement {
    pub(super) const fn new(
        root: Option<Entity>,
        entries: IntoValues<ChunkKey, Entry>,
        retired: VecDeque<AssetGroup>,
    ) -> Self {
        Self {
            root,
            entries,
            retired,
            fence: None,
        }
    }

    /// 逐项释放主世界场景。每个空条目、有效网格或已撤下资产组各消耗一个工作额度。
    ///
    /// 同一退役过程沿用原场景的资源所有者，并在渲染提取前应用命令。
    /// `true` 表示主世界已排空；若渲染器已经接入，也已确认资产卸载和在途提交完成。
    ///
    /// # Errors
    ///
    /// 卸载跟踪超限、设备更换或当前资源所有者另有退役等待提交时返回错误。
    pub fn advance(
        &mut self,
        assets: &mut SceneAssets<'_>,
        resources: &mut TerrainResources,
        commands: &mut Commands<'_, '_>,
        budget: usize,
    ) -> Result<bool, SceneError> {
        if let Some(fence) = &self.fence {
            return fence.completed();
        }
        {
            #[cfg(feature = "profiling-detailed")]
            let _span =
                tracing::info_span!(target: "verdantor::profiling", "render.scene.retire_entries")
                    .entered();
            for _ in 0..budget {
                if let Some(group) = self.retired.pop_front() {
                    group.remove(assets, resources.gpu_releases());
                } else if let Some(entry) = self.entries.next() {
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
                    // 场景移除后释放该条目持有的区块来源，顺序与隐式析构相同。
                    #[cfg(feature = "profiling-detailed")]
                    {
                        let _span = tracing::info_span!(
                            target: "verdantor::profiling",
                            "render.scene.retire_drop_sources"
                        )
                        .entered();
                        drop(entry.sources);
                    }
                } else {
                    break;
                }
            }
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
