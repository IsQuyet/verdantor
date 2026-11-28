use replica::PresentationView;
use world_state::SourceManifest;

pub(super) fn uses_prediction(sources: &SourceManifest, view: &PresentationView) -> bool {
    sources.chunk_keys().any(|key| view.predicts(key))
}

pub(super) enum Check {
    Unchanged,
    Rebound {
        sources: SourceManifest,
        speculative: bool,
    },
    Stale,
}

pub(super) fn check(sources: &SourceManifest, speculative: bool, view: &PresentationView) -> Check {
    let predicted = uses_prediction(sources, view);
    if !speculative && !predicted {
        return if sources.matches(|key| view.snapshot(key)) {
            Check::Unchanged
        } else {
            Check::Stale
        };
    }
    if speculative == predicted && sources.matches_payload(|key| view.snapshot(key)) {
        return Check::Unchanged;
    }
    // 本地工作序号与正式序号可以重合。跨覆盖或独立分配时，仅对实读 Brick 证明样本等价。
    sources
        .rebound_using(
            |key| view.snapshot(key),
            |old, current, masks| {
                old.data()
                    .data()
                    .differing_bricks_in(current.data().data(), masks)
                    == [0; 3]
            },
        )
        .map_or(Check::Stale, |sources| Check::Rebound {
            sources,
            speculative: predicted,
        })
}

pub(super) fn matches(
    sources: &SourceManifest,
    speculative: bool,
    view: &PresentationView,
) -> bool {
    !matches!(check(sources, speculative, view), Check::Stale)
}
