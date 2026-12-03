use space::ChunkKey;
use voxel::Lookup;
use world_state::ContextStatus;

use terrain_display::{DisplayRecord, NaturalDisplay};

use super::NaturalScene;

impl NaturalScene {
    pub(super) fn candidate_keys(&self, display: &NaturalDisplay) -> Vec<ChunkKey> {
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(target: "verdantor::profiling", "render.scene.candidates")
            .entered();
        // 同次 advance 独占场景、只读 display，候选优先级不会变化。
        // 先排除已安装票号，再只计算一次距离并排序，不能每安装一个结果就重排全范围。
        let mut keys: Vec<_> = display
            .scene_keys()
            .filter_map(|key| {
                let Lookup::Known(record) = display.displayed(key) else {
                    return None;
                };
                if self
                    .entries
                    .get(&key)
                    .is_some_and(|entry| entry.ticket.value() >= record.ticket().value())
                {
                    return None;
                }
                Some((display.priority(key), key))
            })
            .collect();
        keys.sort_unstable_by_key(|&(priority, _)| priority);
        keys.into_iter().map(|(_, key)| key).collect()
    }

    pub(super) fn candidate<'a>(
        &self,
        display: &'a NaturalDisplay,
        key: ChunkKey,
        upload_bytes: usize,
    ) -> Option<&'a DisplayRecord> {
        let Lookup::Known(record) = display.displayed(key) else {
            return None;
        };
        if self
            .entries
            .get(&key)
            .is_some_and(|entry| entry.ticket.value() >= record.ticket().value())
            || self.blocked.get(&key).is_some_and(|blocked| {
                blocked.ticket == record.ticket()
                    && (blocked.bytes > self.limits.max_prepared_bytes.get()
                        || !self.fits_without_old(key, blocked.bytes, upload_bytes))
            })
        {
            return None;
        }
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(target: "verdantor::profiling", "render.scene.validate", key = ?key, ticket = record.ticket().value(), mode = ?record.mesh().mode()).entered();
        (display.source_status(key, record.sources(), record.is_speculative())
            == Some(ContextStatus::Compatible))
        .then_some(record)
    }
}
