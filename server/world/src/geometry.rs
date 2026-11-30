use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use mesh::{InteractionGeometry, InteractionScratch};
use space::{CHUNK_EDGE_U8, ChunkKey};
use voxel::{BRICK_EDGE, BrickPosition, ColumnKind, Lookup};
use world_state::ChunkSnapshot;

use crate::ResidencyError;

const MAX_CACHE_BYTES: usize = 128 << 20;
const MAX_BUILD_BYTES: usize = 32 << 20;
const MAX_BATCH_ROOTS: usize = 64;
const LAST_BRICK: u8 = CHUNK_EDGE_U8 / BRICK_EDGE - 1;

#[derive(Default)]
pub(crate) struct GeometryCache {
    entries: HashMap<ChunkKey, Arc<InteractionGeometry>>,
    bytes: usize,
}

impl GeometryCache {
    pub(crate) fn get(&self, key: ChunkKey) -> Option<&Arc<InteractionGeometry>> {
        self.entries.get(&key)
    }

    pub(crate) fn remove(&mut self, key: ChunkKey) {
        if let Some(entry) = self.entries.remove(&key) {
            self.bytes -= entry.retained_bytes();
        }
    }

    pub(crate) fn remove_inputs(&mut self, keys: &[ChunkKey]) {
        for &key in keys {
            for root in neighborhood(key) {
                self.remove(root);
            }
        }
    }

    pub(crate) fn remove_changed(&mut self, changes: impl IntoIterator<Item = (ChunkKey, u64)>) {
        for root in changes
            .into_iter()
            .flat_map(|(key, mask)| affected_roots(key, mask))
        {
            self.remove(root);
        }
    }

    // 容量预检只针对整批结果；已驻留旧几何可按缓存规则淘汰，不会截断本批。
    pub(crate) fn apply(&mut self, batch: &GeometryBatch) {
        for (key, _) in &batch.entries {
            self.remove(*key);
        }
        if self.bytes + batch.bytes > MAX_CACHE_BYTES {
            self.entries.clear();
            self.bytes = 0;
        }
        for (key, geometry) in &batch.entries {
            self.entries.insert(*key, Arc::clone(geometry));
        }
        self.bytes += batch.bytes;
    }
}

#[derive(Debug, Default, Clone)]
pub(crate) struct GeometryBatch {
    entries: Vec<(ChunkKey, Arc<InteractionGeometry>)>,
    bytes: usize,
}

impl GeometryBatch {
    pub(crate) fn prepare<'a, 'b>(
        roots: &[ChunkKey],
        mut lookup: impl FnMut(ChunkKey) -> Lookup<&'a ChunkSnapshot>,
        mut previous: impl FnMut(ChunkKey) -> Option<&'b Arc<InteractionGeometry>>,
    ) -> Result<Self, ResidencyError> {
        let mut batch = Self::default();
        let mut scratch = InteractionScratch::default();
        for &key in roots {
            let remaining = MAX_CACHE_BYTES - batch.bytes;
            let reused = previous(key).and_then(|geometry| geometry.reuse_shape(&mut lookup));
            let geometry = match reused {
                Some(geometry) => geometry,
                None => InteractionGeometry::build(
                    key,
                    |source| match lookup(source) {
                        Lookup::Known(snapshot) => Lookup::Known(snapshot.clone()),
                        Lookup::NotResident => Lookup::NotResident,
                    },
                    &mut scratch,
                    MAX_BUILD_BYTES.min(remaining),
                )
                .map_err(|error| ResidencyError::Geometry { key, error })?,
            };
            batch.push(key, geometry)?;
        }
        Ok(batch)
    }

    fn push(&mut self, key: ChunkKey, geometry: InteractionGeometry) -> Result<(), ResidencyError> {
        let bytes = self.bytes.saturating_add(geometry.retained_bytes());
        if bytes > MAX_CACHE_BYTES {
            return Err(ResidencyError::GeometryBudget);
        }
        self.entries.push((key, Arc::new(geometry)));
        self.bytes = bytes;
        Ok(())
    }

    pub(crate) fn rebound<'a>(
        &self,
        roots: &[ChunkKey],
        mut lookup: impl FnMut(ChunkKey) -> Lookup<&'a ChunkSnapshot>,
    ) -> Result<Self, ResidencyError> {
        let mut result = Self::default();
        for &key in roots {
            let current = self
                .entries
                .iter()
                .find(|(draft, _)| *draft == key)
                .and_then(|(_, geometry)| geometry.rebound(&mut lookup))
                .ok_or(ResidencyError::PublicationConflict { key })?;
            result.push(key, current)?;
        }
        Ok(result)
    }

    pub(crate) fn entries(&self) -> &[(ChunkKey, Arc<InteractionGeometry>)] {
        &self.entries
    }
}

pub(crate) fn neighborhood(key: ChunkKey) -> impl Iterator<Item = ChunkKey> {
    (-1..=1).flat_map(move |z| {
        (-1..=1).flat_map(move |y| (-1..=1).filter_map(move |x| key.checked_offset([x, y, z]).ok()))
    })
}

// 自然与硬形状读取的边带均小于一个 Brick；内部槽只影响本块，边槽还影响对应邻居。
fn affected_roots(key: ChunkKey, mask: u64) -> impl Iterator<Item = ChunkKey> {
    BrickPosition::all()
        .filter(move |position| mask & (1 << position.linear()) != 0)
        .flat_map(move |position| {
            let [x, y, z] = position.coords().map(|coord| match coord {
                0 => -1,
                LAST_BRICK => 1,
                _ => 0,
            });
            [0, z].into_iter().flat_map(move |dz| {
                [0, y].into_iter().flat_map(move |dy| {
                    [0, x]
                        .into_iter()
                        .filter_map(move |dx| key.checked_offset([dx, dy, dz]).ok())
                })
            })
        })
}

pub(crate) fn roots(
    changes: impl IntoIterator<Item = (ChunkKey, u64)>,
    mut is_wanted: impl FnMut(ChunkKey) -> bool,
    mut has_input: impl FnMut(ChunkKey) -> bool,
) -> Result<Vec<ChunkKey>, ResidencyError> {
    let mut visited = HashSet::new();
    let mut roots = Vec::new();
    for key in changes
        .into_iter()
        .flat_map(|(key, mask)| affected_roots(key, mask))
    {
        if visited.insert(key) && is_wanted(key) && neighborhood(key).all(&mut has_input) {
            if roots.len() == MAX_BATCH_ROOTS {
                return Err(ResidencyError::GeometryBudget);
            }
            roots.push(key);
        }
    }
    roots.sort_unstable_by_key(|key| (key.space().0, key.coords()));
    Ok(roots)
}

pub(crate) fn solid_mask(snapshot: &ChunkSnapshot) -> u64 {
    let changed = snapshot.changed_at().seq();
    [ColumnKind::Natural, ColumnKind::Block]
        .into_iter()
        .fold(0, |mask, column| {
            BrickPosition::all().fold(mask, |mask, pos| {
                if snapshot.brick_changes().at(column, pos) == changed {
                    mask | (1 << pos.linear())
                } else {
                    mask
                }
            })
        })
}
