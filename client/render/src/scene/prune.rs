use bevy_ecs::prelude::Commands;
use space::ChunkKey;
use voxel::Lookup;
use world_state::ContextStatus;

use crate::{NaturalDisplay, TerrainResources};

use super::{NaturalScene, SceneAssets, SceneProgress};

impl NaturalScene {
    /// 撤下所有依赖本地预测的实体并丢弃对应待上传结果，保留已确认表现。
    ///
    /// 当正常显示推进停止时仍可调用。设备资源在位时按预算回收退役组。
    pub fn retire_predictions(
        &mut self,
        commands: &mut Commands<'_, '_>,
        resources: Option<(&mut SceneAssets<'_>, &mut TerrainResources)>,
        mut removals: usize,
    ) {
        if self
            .pending
            .as_ref()
            .is_some_and(|pending| pending.record.speculative)
        {
            self.pending = None;
        }
        let keys: Vec<_> = self
            .entries
            .iter()
            .filter_map(|(&key, entry)| entry.speculative.then_some(key))
            .collect();
        for key in keys {
            self.retire_entry(key, commands);
        }
        if let Some((assets, resources)) = resources {
            self.reclaim(
                assets,
                resources,
                &mut removals,
                &mut SceneProgress::default(),
            );
            resources.collect_unused(assets.images, assets.buffers);
        }
    }

    pub(super) fn prune(&mut self, display: &NaturalDisplay, commands: &mut Commands<'_, '_>) {
        let stale: Vec<_> = self
            .entries
            .iter_mut()
            .filter_map(|(&key, entry)| {
                if let Lookup::Known(record) = display.displayed(key)
                    && record.ticket() == entry.ticket
                    && !std::ptr::eq(record.sources(), entry.sources.as_ref())
                {
                    // 同票号只变更来源证明，保留现有实体和资产组。
                    entry.sources = record.shared_sources();
                    entry.speculative = record.speculative;
                }
                (entry.mode != display.mode()
                    || matches!(
                        display.source_status(key, &entry.sources, entry.speculative),
                        None | Some(ContextStatus::Changed)
                    ))
                .then_some(key)
            })
            .collect();
        for key in stale {
            self.retire_entry(key, commands);
        }
        self.blocked.retain(|key, blocked| matches!(display.displayed(*key), Lookup::Known(record) if record.ticket() == blocked.ticket));
        if self.pending.as_mut().is_some_and(|pending| {
            let key = pending.asset.key();
            if let Lookup::Known(record) = display.displayed(key)
                && record.ticket() == pending.record.ticket()
                && !std::ptr::eq(record.sources(), pending.record.sources())
            {
                pending.record = record.clone();
            }
            pending.record.mesh().mode() != display.mode()
                || display.source_status(key, pending.record.sources(), pending.record.speculative)
                    != Some(ContextStatus::Compatible)
                || self
                    .entries
                    .get(&key)
                    .is_some_and(|entry| entry.ticket.value() >= pending.record.ticket().value())
        }) {
            #[cfg(feature = "profiling")]
            if let Some(pending) = &self.pending {
                super::state::profile_result(&pending.record, "stale_pending");
            }
            self.pending = None;
        }
    }

    fn retire_entry(&mut self, key: ChunkKey, commands: &mut Commands<'_, '_>) {
        if let Some(entry) = self.entries.remove(&key) {
            #[cfg(feature = "profiling")]
            tracing::info!(target: "verdantor::profiling", key = ?key, ticket = entry.ticket.value(), mode = ?entry.mode, "render.scene.stale");
            if let Some(rendered) = entry.rendered {
                self.retire(rendered, commands);
            }
        }
    }
}
