use std::sync::Arc;

use mesh::{InteractionGeometry, InteractionScratch};
use replica::{ConfirmedView, PredictedChange, PresentationView};
use space::ChunkKey;
use voxel::Lookup;
use world_state::ChunkSnapshot;

const MAX_ROOTS: usize = 8;
const MAX_LAYER_BYTES: usize = 16 * 1024 * 1024;
const MAX_ROOT_BYTES: usize = 4 * 1024 * 1024;

#[derive(Default)]
pub(super) struct InteractionState {
    roots: Vec<ChunkKey>,
    confirmed: GeometryLayer,
    predicted: GeometryLayer,
    view_changed: bool,
}

#[derive(Default)]
pub(super) struct GeometryLayer(Vec<(ChunkKey, Arc<InteractionGeometry>)>);

impl InteractionState {
    pub(super) fn prepare_confirmation(&self, view: &ConfirmedView) -> GeometryLayer {
        self.confirmed
            .prepare(&self.roots, |key| view.snapshot(key))
    }

    pub(super) fn install_confirmation(&mut self, geometry: GeometryLayer) {
        self.confirmed = geometry;
    }

    pub(super) fn select(&mut self, prediction: &PredictedChange) -> bool {
        let roots = prediction.changed();
        if roots.len() > MAX_ROOTS {
            return false;
        }
        let view = prediction.view();
        if roots != self.roots {
            self.roots = roots.to_vec();
            self.confirmed = self.prepare_confirmation(view.confirmed());
        }
        self.refresh_prediction(view);
        self.roots
            .iter()
            .all(|key| self.predicted.0.iter().any(|(root, _)| root == key))
    }

    pub(super) fn capture_view_change(&mut self, view: &PresentationView) {
        self.refresh_prediction(view);
        self.view_changed = true;
    }

    pub(super) fn take_view_changed(&mut self) -> bool {
        std::mem::take(&mut self.view_changed)
    }

    pub(super) fn retry_prediction(&mut self, roots: &[ChunkKey], view: &PresentationView) -> bool {
        if roots.len() > MAX_ROOTS || !roots.iter().all(|&key| view.predicts(key)) {
            return false;
        }
        let predicted = self.predicted.prepare(roots, |key| view.snapshot(key));
        if predicted.0.len() != roots.len() {
            return false;
        }
        if self.roots != roots {
            self.roots = roots.to_vec();
            self.confirmed = self.prepare_confirmation(view.confirmed());
        }
        self.predicted = predicted;
        true
    }

    pub(super) fn refresh_prediction(&mut self, view: &PresentationView) {
        let roots: Vec<_> = self
            .roots
            .iter()
            .copied()
            .filter(|&root| {
                (-1..=1).any(|x| {
                    (-1..=1).any(|y| {
                        (-1..=1).any(|z| {
                            root.checked_offset([x, y, z])
                                .is_ok_and(|key| view.predicts(key))
                        })
                    })
                })
            })
            .collect();
        self.predicted = self.predicted.prepare(&roots, |key| view.snapshot(key));
    }
}

impl GeometryLayer {
    fn prepare<'a>(
        &self,
        roots: &[ChunkKey],
        mut lookup: impl FnMut(ChunkKey) -> Lookup<&'a ChunkSnapshot>,
    ) -> Self {
        let mut result = Vec::with_capacity(roots.len());
        let mut scratch = InteractionScratch::default();
        let mut bytes = 0;
        for &key in roots {
            let limit = (MAX_LAYER_BYTES - bytes).min(MAX_ROOT_BYTES);
            let existing = self.0.iter().find(|(root, _)| *root == key);
            let geometry = existing
                .and_then(|(_, previous)| previous.reuse_shape(&mut lookup))
                .or_else(|| {
                    InteractionGeometry::build(
                        key,
                        |source| match lookup(source) {
                            Lookup::Known(snapshot) => Lookup::Known(snapshot.clone()),
                            Lookup::NotResident => Lookup::NotResident,
                        },
                        &mut scratch,
                        limit,
                    )
                    .ok()
                });
            if let Some(geometry) = geometry.filter(|prepared| prepared.retained_bytes() <= limit) {
                bytes += geometry.retained_bytes();
                result.push((key, Arc::new(geometry)));
            }
        }
        Self(result)
    }
}
