//! 从冻结表现视图准备选取索引；视线完整就绪后共用同一结果绘制并提交。

use std::{collections::HashMap, sync::Arc};

use bevy::prelude::*;
use mesh::{InteractionGeometry, InteractionScratch, MeshError};
#[cfg(test)]
use query::VoxelPick;
use query::{PickRay, PickResult, TerrainChunk};
use replica::PresentationView;
use space::{CELL_EDGE_METERS, ChunkKey, Frame, WorldPos};
use voxel::{ChunkIndex, Lookup};

const BUILD_BYTES: usize = 4 << 20;

#[derive(Default, Resource)]
pub(crate) struct EditPick {
    cache: HashMap<ChunkKey, TerrainChunk>,
    pub(crate) preview: Option<Preview>,
}

#[derive(Clone, Copy)]
pub(crate) struct Preview {
    pub(crate) frame: Frame,
    #[cfg(test)]
    pub(crate) pick: VoxelPick,
    pub(crate) anchors: [Option<WorldPos>; 2],
    pub(crate) smooth: bool,
}

pub(crate) fn sight(camera: &Transform) -> ([f64; 3], [f64; 3]) {
    let eye = (camera.translation.as_dvec3() / CELL_EDGE_METERS).to_array();
    let direction = camera.forward().as_dvec3().to_array();
    (eye, direction)
}

impl EditPick {
    #[cfg(test)]
    pub(crate) fn select_ready_for_test(
        &mut self,
        view: &PresentationView,
        frame: Frame,
        pose: &Transform,
    ) -> Option<VoxelPick> {
        let (eye, direction) = sight(pose);
        let ray = PickRay::new(frame, eye, direction).ok()?;
        for _ in ray.required_chunks() {
            match self.select(view, &ray).ok()? {
                PickResult::Picked(hit) => return Some(hit),
                PickResult::NoTarget | PickResult::MissingSample(_) => break,
                PickResult::MissingGeometry(_) => {}
            }
        }
        None
    }

    pub(crate) fn select(
        &mut self,
        view: &PresentationView,
        ray: &PickRay,
    ) -> Result<PickResult, String> {
        #[cfg(feature = "profiling")]
        let _pick = tracing::info_span!(target: "verdantor::profiling", "app.edit.pick", cached_indexes = self.cache.len()).entered();
        let roots: Vec<_> = ray.required_chunks().collect();
        self.cache.retain(|key, terrain| {
            roots.contains(key) && terrain.matches_payload(|source| view.snapshot(source))
        });
        if let Some(&key) = roots.iter().find(|key| !self.cache.contains_key(key)) {
            let terrain = match build(view, key) {
                Ok(index) => index,
                Err(MeshError::MissingChunk { key }) => {
                    return Ok(PickResult::MissingGeometry(key));
                }
                Err(error) => return Err(error.to_string()),
            };
            self.cache.insert(
                key,
                TerrainChunk::build(terrain).map_err(|error| error.to_string())?,
            );
        }
        ray.execute(
            |key| self.cache.get(&key),
            |pos| match view.snapshot(ChunkKey::containing(pos)) {
                Lookup::Known(snapshot) => {
                    Lookup::Known(snapshot.data().data().get(ChunkIndex::containing(pos)))
                }
                Lookup::NotResident => Lookup::NotResident,
            },
        )
        .map_err(|error| error.to_string())
    }
}

fn build(view: &PresentationView, key: ChunkKey) -> Result<Arc<InteractionGeometry>, MeshError> {
    #[cfg(feature = "profiling")]
    let _geometry =
        tracing::info_span!(target: "verdantor::profiling", "app.edit.pick_geometry", root = ?key)
            .entered();
    InteractionGeometry::build(
        key,
        |source| match view.snapshot(source) {
            Lookup::Known(snapshot) => Lookup::Known(snapshot.clone()),
            Lookup::NotResident => Lookup::NotResident,
        },
        &mut InteractionScratch::default(),
        BUILD_BYTES,
    )
    .map(Arc::new)
}
