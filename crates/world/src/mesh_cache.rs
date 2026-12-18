//! 固定预算 CPU 几何 LRU 驻留缓存（与 `LodTree` 精确 Render Cut 解耦）。
//!
//! # Why / Purpose
//! 取代 `LodTree` 宽滞回倍率（原 `0.75×` 导致逛图后全层级网格膨胀 `+40%`）：
//! - `LodTree` 负责产出零膨胀的精确 Render Cut；
//! - 离开 Render Cut 的近期网格转入本定容 LRU 缓存，玩家在 LOD 边界来回踱步时可直接 `O(1)` 复用原
//!   `Arc<SurfaceGeometry>`（同时触发客户端 `Weak` 指针零上传 GPU 实体恢复），彻底消除反复构网与显存膨胀。
//!
//! # Performance Overhead / Tradeoffs
//! - 采用时间戳惰性淘汰队列（`HashMap` + `VecDeque<(LodCoord, u64)>`），插入、命中与淘汰均摊 `O(1)`，
//!   严格受 `max_entries` 与 `max_bytes` 双上界约束（默认 `512` 块 / `24 MiB`），零 `unsafe`。

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use mesher::{SurfaceGeometry, TransitionSpec};
use voxel::ChunkCoord;

use crate::lod::LodCoord;

pub(crate) const DEFAULT_MESH_LRU_MAX_ENTRIES: usize = 512;
pub(crate) const DEFAULT_MESH_LRU_MAX_BYTES: usize = 24 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct MeshCacheKey {
    coord: LodCoord,
    transition: TransitionSpec,
}

impl MeshCacheKey {
    #[inline]
    const fn new(coord: LodCoord, transition: TransitionSpec) -> Self {
        let canonical = if coord.level == 0 || transition.faces == 0 {
            TransitionSpec::NONE
        } else {
            transition
        };
        Self {
            coord,
            transition: canonical,
        }
    }
}

struct CacheEntry {
    geometry: Arc<SurfaceGeometry>,
    bytes: usize,
    stamp: u64,
}

/// 固定条目与字节预算的几何 LRU 缓存（供 `WorldStreamer` 边界复现与客户端 `Weak` GPU 缓存联动）。
/// 缓存键同时包含 [`LodCoord`] 与规范化 [`TransitionSpec`]，确保不会把旧过渡面掩码的粗网格误发给新切面。
pub(crate) struct MeshLruCache {
    entries: HashMap<MeshCacheKey, CacheEntry>,
    order: VecDeque<(MeshCacheKey, u64)>,
    total_bytes: usize,
    max_entries: usize,
    max_bytes: usize,
    clock: u64,
    hits: u64,
}

impl MeshLruCache {
    #[must_use]
    pub(crate) fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            entries: HashMap::with_capacity(max_entries.min(512)),
            order: VecDeque::with_capacity(max_entries.min(512)),
            total_bytes: 0,
            max_entries,
            max_bytes,
            clock: 0,
            hits: 0,
        }
    }

    /// 将最新构建的网格写入或刷新到 LRU 头部；超大单块不挤爆预算。
    pub(crate) fn insert(
        &mut self,
        coord: LodCoord,
        transition: TransitionSpec,
        geometry: Arc<SurfaceGeometry>,
    ) {
        if self.max_entries == 0 || self.max_bytes == 0 {
            return;
        }
        let key = MeshCacheKey::new(coord, transition);
        let bytes = geometry.memory_bytes();
        if bytes > self.max_bytes / 4 {
            if let Some(prev) = self.entries.remove(&key) {
                self.total_bytes -= prev.bytes;
            }
            return;
        }
        self.clock = self.clock.wrapping_add(1);
        let stamp = self.clock;
        if let Some(prev) = self.entries.insert(
            key,
            CacheEntry {
                geometry,
                bytes,
                stamp,
            },
        ) {
            self.total_bytes -= prev.bytes;
        }
        self.total_bytes += bytes;
        self.order.push_back((key, stamp));
        self.evict_if_needed();
    }

    /// 按坐标与过渡掩码命中缓存并刷新其最近使用时间戳。
    #[must_use]
    pub(crate) fn get(
        &mut self,
        coord: LodCoord,
        transition: TransitionSpec,
    ) -> Option<Arc<SurfaceGeometry>> {
        let key = MeshCacheKey::new(coord, transition);
        let entry = self.entries.get_mut(&key)?;
        self.clock = self.clock.wrapping_add(1);
        let stamp = self.clock;
        entry.stamp = stamp;
        let geom = Arc::clone(&entry.geometry);
        self.order.push_back((key, stamp));
        self.hits += 1;
        if self.order.len() > self.entries.len().saturating_mul(4).max(64) {
            self.compact_order();
        }
        Some(geom)
    }

    /// 精确失效单个节点（L0 编辑、光场变化或脏 LOD 刷新时失效该坐标全部过渡变体）。
    pub(crate) fn invalidate(&mut self, coord: LodCoord) {
        if coord.level == 0 {
            let key = MeshCacheKey::new(coord, TransitionSpec::NONE);
            if let Some(prev) = self.entries.remove(&key) {
                self.total_bytes -= prev.bytes;
            }
            return;
        }
        let mut removed_bytes = 0_usize;
        self.entries.retain(|k, entry| {
            if k.coord == coord {
                removed_bytes += entry.bytes;
                false
            } else {
                true
            }
        });
        self.total_bytes -= removed_bytes;
    }

    /// 失效 L0 区块的 `3×3×3` 邻域（36³ 自然边带与 34³ 方块边带）及正下方整列（垂直天光遮挡）。
    pub(crate) fn invalidate_l0_edit(&mut self, center: ChunkCoord) {
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    if let Some(nb) = center.offset(dx, dy, dz) {
                        self.invalidate(LodCoord::l0(nb));
                    }
                }
            }
        }
        let below_col: Vec<LodCoord> = self
            .entries
            .keys()
            .filter_map(|k| {
                let lod = k.coord;
                if lod.level == 0
                    && lod.coord.x == center.x
                    && lod.coord.z == center.z
                    && lod.coord.y < center.y - 1
                {
                    Some(lod)
                } else {
                    None
                }
            })
            .collect();
        for lod in below_col {
            self.invalidate(lod);
        }
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.total_bytes = 0;
    }

    #[must_use]
    pub(crate) fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn hits(&self) -> u64 {
        self.hits
    }

    fn evict_if_needed(&mut self) {
        while self.entries.len() > self.max_entries || self.total_bytes > self.max_bytes {
            let Some((key, stamp)) = self.order.pop_front() else {
                break;
            };
            if self.entries.get(&key).is_some_and(|e| e.stamp == stamp)
                && let Some(evicted) = self.entries.remove(&key)
            {
                self.total_bytes -= evicted.bytes;
            }
        }
    }

    fn compact_order(&mut self) {
        let entries = &self.entries;
        self.order
            .retain(|&(key, stamp)| entries.get(&key).is_some_and(|e| e.stamp == stamp));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mesher::SurfaceVertex;
    use voxel::NaturalId;

    fn dummy_geom(tris: usize) -> Arc<SurfaceGeometry> {
        let mut vertices = Vec::with_capacity(tris * 3);
        let mut indices = Vec::with_capacity(tris * 3);
        for i in 0..(tris * 3) {
            vertices.push(SurfaceVertex {
                position: [i as f32, 0.0, 0.0],
                normal: [0.0, 1.0, 0.0],
                materials: [NaturalId(1), NaturalId(0), NaturalId(0), NaturalId(0)],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
            indices.push(i as u32);
        }
        Arc::new(SurfaceGeometry {
            vertices,
            indices,
            enclosed_underground: false,
        })
    }

    #[test]
    fn lru_cache_reuses_arc_evicts_oldest_and_invalidates_neighborhood() {
        let mut cache = MeshLruCache::new(2, 1024 * 1024);
        let c0 = LodCoord::l0(ChunkCoord::new(0, 0, 0));
        let c1 = LodCoord::l0(ChunkCoord::new(1, 0, 0));
        let c2 = LodCoord::l0(ChunkCoord::new(2, 0, 0));
        let g0 = dummy_geom(2);
        let g1 = dummy_geom(2);
        let g2 = dummy_geom(2);

        cache.insert(c0, TransitionSpec::NONE, Arc::clone(&g0));
        cache.insert(c1, TransitionSpec::NONE, Arc::clone(&g1));
        // 访问 c0 将其刷新为最新，插入 c2 应淘汰最旧的 c1。
        let hit0 = cache.get(c0, TransitionSpec::NONE).expect("c0 hit");
        assert!(Arc::ptr_eq(&hit0, &g0));
        assert_eq!(cache.hits(), 1);

        cache.insert(c2, TransitionSpec::NONE, Arc::clone(&g2));
        assert_eq!(cache.len(), 2);
        assert!(cache.get(c1, TransitionSpec::NONE).is_none());
        assert!(cache.get(c0, TransitionSpec::NONE).is_some());
        assert!(cache.get(c2, TransitionSpec::NONE).is_some());

        // 编辑 (1, 0, 0) 应连带失效 3x3x3 邻域内的 c0 与 c2，以及正下方更深列。
        let below = LodCoord::l0(ChunkCoord::new(1, -4, 0));
        cache.insert(below, TransitionSpec::NONE, dummy_geom(1));
        cache.invalidate_l0_edit(ChunkCoord::new(1, 0, 0));
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.total_bytes(), 0);
    }

    #[test]
    fn coarse_cache_keys_isolate_transition_specs_and_invalidate_clears_all_variants() {
        let mut cache = MeshLruCache::new(8, 1024 * 1024);
        let l1 = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
        let spec_a = TransitionSpec::uniform(0b0000_0010);
        let spec_b = TransitionSpec::uniform(0b0000_1010);
        let ga = dummy_geom(1);
        let gb = dummy_geom(2);

        cache.insert(l1, spec_a, Arc::clone(&ga));
        cache.insert(l1, spec_b, Arc::clone(&gb));
        assert_eq!(cache.len(), 2);
        assert!(cache.get(l1, TransitionSpec::NONE).is_none());
        assert!(Arc::ptr_eq(&cache.get(l1, spec_a).unwrap(), &ga));
        assert!(Arc::ptr_eq(&cache.get(l1, spec_b).unwrap(), &gb));

        cache.invalidate(l1);
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.total_bytes(), 0);
    }
}
