use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Weak};

use bevy::camera::primitives::Aabb;
use bevy::prelude::Entity;
use mesher::SurfaceGeometry;
use voxel::ChunkCoord;
use world::LodCoord;

use crate::arena::{GeometryAllocation, TerrainSlotGpu};
use crate::mesh_pack::PackedTerrainMesh;

const GPU_LRU_MAX_ENTRIES: usize = 256;
const GPU_LRU_MAX_BYTES: usize = 24 * 1024 * 1024;

pub(super) struct InstalledChunk {
    pub(super) entity: Entity,
    pub(super) slot_id: u32,
    pub(super) alloc: GeometryAllocation,
    pub(super) slot_gpu: TerrainSlotGpu,
    pub(super) aabb: Aabb,
    pub(super) enclosed_underground: bool,
    pub(super) source_geom: Weak<SurfaceGeometry>,
    pub(super) input_vertices: usize,
    pub(super) output_vertices: usize,
    pub(super) triangles: usize,
    pub(super) gpu_bytes: usize,
    pub(super) casts_shadow: bool,
}

pub(super) enum PendingInstallItem {
    Fresh {
        packed: Box<PackedTerrainMesh>,
        source_geom: Weak<SurfaceGeometry>,
    },
    Restored(InstalledChunk),
}

impl PendingInstallItem {
    #[inline]
    pub(super) fn upload_bytes(&self) -> usize {
        match self {
            Self::Fresh { packed, .. } => packed.stats.gpu_bytes,
            Self::Restored(_) => 0,
        }
    }
}

pub(super) struct GpuLruEntry {
    pub(super) chunk: InstalledChunk,
    stamp: u64,
}

/// 固定条目与显存预算的 GPU 实体/网格 LRU 驻留缓存（通过 `Weak<SurfaceGeometry>` 零 ABA 校验）。
///
/// # Why / Purpose
/// 与 `world::MeshLruCache` 配套承接 LOD 边界踱步防抖：离开规范 Render Cut 的网格隐藏（`Visibility::Hidden`）
/// 泊入本缓存；若折返时上游返回同一 `Arc<SurfaceGeometry>`，直接 `O(1)` 切回 `Visibility::Inherited` 并刷新
/// `Transform`，零重新打包、零 GPU 上传。若上游已淘汰或编辑失效（`strong_count() == 0`），自动回落正常销毁路径。
#[derive(Default)]
pub(super) struct GpuMeshLru {
    pub(super) entries: HashMap<LodCoord, GpuLruEntry>,
    order: VecDeque<(LodCoord, u64)>,
    total_bytes: usize,
    clock: u64,
}

impl GpuMeshLru {
    #[inline]
    pub(super) fn can_park(chunk: &InstalledChunk) -> bool {
        chunk.source_geom.strong_count() > 0 && chunk.gpu_bytes <= GPU_LRU_MAX_BYTES / 4
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn contains_entity(&self, coord: LodCoord, entity: Entity) -> bool {
        self.entries
            .get(&coord)
            .is_some_and(|e| e.chunk.entity == entity)
    }

    pub(super) fn park(
        &mut self,
        coord: LodCoord,
        chunk: InstalledChunk,
        evicted: &mut Vec<(LodCoord, InstalledChunk)>,
    ) {
        self.clock = self.clock.wrapping_add(1);
        let stamp = self.clock;
        let bytes = chunk.gpu_bytes;
        if let Some(prev) = self.entries.insert(coord, GpuLruEntry { chunk, stamp }) {
            self.total_bytes -= prev.chunk.gpu_bytes;
            evicted.push((coord, prev.chunk));
        }
        self.total_bytes += bytes;
        self.order.push_back((coord, stamp));
        self.evict_over_budget(evicted);
    }

    pub(super) fn try_take_matching(
        &mut self,
        coord: LodCoord,
        incoming: &Arc<SurfaceGeometry>,
        evicted: &mut Vec<(LodCoord, InstalledChunk)>,
    ) -> Option<InstalledChunk> {
        let entry = self.entries.remove(&coord)?;
        self.total_bytes -= entry.chunk.gpu_bytes;
        if entry
            .chunk
            .source_geom
            .upgrade()
            .is_some_and(|cached| Arc::ptr_eq(&cached, incoming))
        {
            Some(entry.chunk)
        } else {
            evicted.push((coord, entry.chunk));
            None
        }
    }

    pub(super) fn remove(&mut self, coord: LodCoord) -> Option<InstalledChunk> {
        let entry = self.entries.remove(&coord)?;
        self.total_bytes -= entry.chunk.gpu_bytes;
        Some(entry.chunk)
    }

    pub(super) fn sweep_dead_front(
        &mut self,
        max_steps: usize,
        evicted: &mut Vec<(LodCoord, InstalledChunk)>,
    ) {
        let mut steps = 0_usize;
        while steps < max_steps {
            let Some(&(coord, stamp)) = self.order.front() else {
                break;
            };
            let Some(live) = self.entries.get(&coord) else {
                self.order.pop_front();
                steps += 1;
                continue;
            };
            if live.stamp != stamp {
                self.order.pop_front();
                steps += 1;
                continue;
            }
            if live.chunk.source_geom.strong_count() == 0 {
                self.order.pop_front();
                if let Some(removed) = self.entries.remove(&coord) {
                    self.total_bytes -= removed.chunk.gpu_bytes;
                    evicted.push((coord, removed.chunk));
                }
                steps += 1;
                continue;
            }
            break;
        }
        if self.order.len() > self.entries.len().saturating_mul(4).max(64) {
            let entries = &self.entries;
            self.order
                .retain(|&(coord, stamp)| entries.get(&coord).is_some_and(|e| e.stamp == stamp));
        }
    }

    fn evict_over_budget(&mut self, evicted: &mut Vec<(LodCoord, InstalledChunk)>) {
        while self.entries.len() > GPU_LRU_MAX_ENTRIES || self.total_bytes > GPU_LRU_MAX_BYTES {
            let Some((coord, stamp)) = self.order.pop_front() else {
                break;
            };
            if self.entries.get(&coord).is_some_and(|e| e.stamp == stamp)
                && let Some(removed) = self.entries.remove(&coord)
            {
                self.total_bytes -= removed.chunk.gpu_bytes;
                evicted.push((coord, removed.chunk));
            }
        }
    }

    pub(super) fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.total_bytes = 0;
    }
}

/// 区块是否应参与定向太阳阴影投射（仅依据物理天光与封闭地下状态，与几何 LOD 层级无关）。
#[inline]
#[must_use]
pub(super) const fn chunk_casts_shadow(has_skylight: bool) -> bool {
    has_skylight
}

pub(super) struct PendingDespawn {
    pub(super) coord: LodCoord,
    pub(super) entity: Entity,
    pub(super) slot_id: u32,
    pub(super) alloc: GeometryAllocation,
    pub(super) slot_gpu: TerrainSlotGpu,
    pub(super) gpu_bytes: usize,
}

#[inline]
pub(super) fn lod_overlaps(a: LodCoord, b: LodCoord) -> bool {
    a == b || (a.level < b.level && a.has_ancestor(b)) || (b.level < a.level && b.has_ancestor(a))
}

#[inline]
pub(super) fn lod_dist_sq(focus_l0: ChunkCoord, lod: LodCoord) -> i128 {
    let cx = i128::from(focus_l0.x) * 2 + 1;
    let cy = i128::from(focus_l0.y) * 2 + 1;
    let cz = i128::from(focus_l0.z) * 2 + 1;

    let lx = (i128::from(lod.coord.x) * 2 + 1) << lod.level;
    let ly = (i128::from(lod.coord.y) * 2 + 1) << lod.level;
    let lz = (i128::from(lod.coord.z) * 2 + 1) << lod.level;

    let dx = lx - cx;
    let dy = ly - cy;
    let dz = lz - cz;
    dx * dx + dy * dy + dz * dz
}
