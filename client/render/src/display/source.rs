use replica::PresentationView;
use world_state::SourceManifest;

pub(super) fn uses_prediction(sources: &SourceManifest, view: &PresentationView) -> bool {
    sources.chunk_keys().any(|key| view.predicts(key))
}

pub(super) fn matches(
    sources: &SourceManifest,
    speculative: bool,
    view: &PresentationView,
) -> bool {
    if speculative || uses_prediction(sources, view) {
        // 本地工作序号与正式序号可能重合，进入或退出覆盖时以实读载荷证明一致。
        sources.matches_payload(|key| view.snapshot(key))
    } else {
        sources.matches(|key| view.snapshot(key))
    }
}
