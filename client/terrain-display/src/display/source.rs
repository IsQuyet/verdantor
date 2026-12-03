use replica::PresentationView;
use world_state::{ChunkSnapshot, SourceManifest};

pub(super) enum Check {
    Unchanged,
    Rebound {
        sources: SourceManifest,
        speculative: bool,
    },
    Stale,
}

pub(super) fn check(sources: &SourceManifest, speculative: bool, view: &PresentationView) -> Check {
    let covered = sources.chunk_keys().any(|key| view.predicts(key));
    if !speculative && !covered {
        return if sources.matches(|key| view.confirmed().snapshot(key)) {
            Check::Unchanged
        } else {
            Check::Stale
        };
    }

    // 本地工作序号可与正式序号重合；跨覆盖时以实读 Brick 的载荷核对新鲜度。
    let visible = |key| view.snapshot(key);
    let rebound = if sources.matches_payload(visible) {
        None
    } else if let Some(current) = sources.rebound_using(visible, equal_samples) {
        Some(current)
    } else {
        return Check::Stale;
    };
    if !covered {
        return rebound
            .or_else(|| sources.rebound(visible))
            .map_or(Check::Stale, |sources| Check::Rebound {
                sources,
                speculative: false,
            });
    }

    // 有覆盖的邻区可能只贡献未受编辑影响的边带。等价时保留正式历史，
    // 让无覆盖的后续复核可以直接使用变化号。
    let confirmed = |key| view.confirmed().snapshot(key);
    if !speculative && sources.matches_payload(confirmed) && sources.matches(confirmed) {
        return Check::Unchanged;
    }
    if let Some(sources) = sources.rebound_using(confirmed, equal_samples) {
        return Check::Rebound {
            sources,
            speculative: false,
        };
    }

    match rebound {
        Some(sources) => Check::Rebound {
            sources,
            speculative: true,
        },
        None if speculative => Check::Unchanged,
        None => Check::Rebound {
            sources: sources.clone(),
            speculative: true,
        },
    }
}

impl Check {
    pub(super) fn resolve_with(
        self,
        original: impl FnOnce() -> SourceManifest,
        speculative: bool,
    ) -> Option<(SourceManifest, bool)> {
        match self {
            Self::Unchanged => Some((original(), speculative)),
            Self::Rebound {
                sources,
                speculative,
            } => Some((sources, speculative)),
            Self::Stale => None,
        }
    }
}

pub(super) fn matches(
    sources: &SourceManifest,
    speculative: bool,
    view: &PresentationView,
) -> bool {
    !matches!(check(sources, speculative, view), Check::Stale)
}

fn equal_samples(old: &ChunkSnapshot, current: &ChunkSnapshot, masks: [u64; 3]) -> bool {
    old.data()
        .data()
        .differing_bricks_in(current.data().data(), masks)
        == [0; 3]
}
