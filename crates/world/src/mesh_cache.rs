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
/// 完整 `3×3×3` 邻域（27 个槽位）的位掩码：`bit i` 对应 `dx = (i % 3) - 1, dy = ((i / 3) % 3) - 1, dz = (i / 9) - 1`。
pub(crate) const L0_ALL_NEIGHBORS_MASK: u32 = (1_u32 << 27) - 1;

/// 单一输入驱动的 `L0` 几何有效性印记。
///
/// 唯一刻画产出某份 `Arc<SurfaceGeometry>` 时的权威体素输入：
/// - `input_rev`：影响该区块自身或边界表面的权威体素输入版本号（自身/边界编辑、撤销或邻域故障均递增）；
/// - `present_mask`：构网时 `3×3×3` 邻域 27 槽位的在场位图；仅当 `present_mask == L0_ALL_NEIGHBORS_MASK`
///   时视为完整邻域并允许进入 LRU 缓存或跨消费者复用。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct L0GeometryStamp {
    pub(crate) input_rev: u64,
    pub(crate) present_mask: u32,
}

impl L0GeometryStamp {
    #[inline]
    pub(crate) const fn new(input_rev: u64, present_mask: u32) -> Self {
        Self {
            input_rev,
            present_mask: present_mask & L0_ALL_NEIGHBORS_MASK,
        }
    }

    #[inline]
    pub(crate) const fn complete(input_rev: u64) -> Self {
        Self {
            input_rev,
            present_mask: L0_ALL_NEIGHBORS_MASK,
        }
    }

    #[inline]
    pub(crate) const fn is_complete(self) -> bool {
        self.present_mask == L0_ALL_NEIGHBORS_MASK
    }

    /// 校验临时渲染画面印记是否已追平当前权威输入版本与当前内存可用健康邻域。
    ///
    /// 注意：该方法**仅**用于流式调度判断临时画面是否需要因新邻块到达而重画，
    /// 绝不用于 `shared_l0_geometry`、`MeshLruCache`、碰撞就绪或跨消费者复用认证
    /// （这些出口一律要求 `is_complete()` 且无故障邻居）。
    #[inline]
    pub(crate) const fn satisfies_provisional_resident(
        self,
        current_input_rev: u64,
        available_resident_mask: u32,
    ) -> bool {
        self.input_rev == current_input_rev
            && (self.present_mask & available_resident_mask) == available_resident_mask
    }
}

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
    l0_stamp: Option<L0GeometryStamp>,
    bytes: usize,
    stamp: u64,
}

/// 固定条目与字节预算的几何 LRU 缓存（供 `WorldStreamer` 边界复现与客户端 `Weak` GPU 缓存联动）。
/// - `L0` 条目绑定完整 [`L0GeometryStamp`]，结构上拒收残缺邻域网格并在读取时严格按输入印记校验证据；
/// - 粗 `LOD` 条目同时包含 [`LodCoord`] 与规范化 [`TransitionSpec`]，确保不会把旧过渡面掩码的粗网格误发给新切面。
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

    /// 将完整邻域构建的 `L0` 网格连同其有效性印记写入 LRU 头部；残缺邻域网格绝不入缓存。
    pub(crate) fn insert_l0(
        &mut self,
        coord: ChunkCoord,
        validity: L0GeometryStamp,
        geometry: Arc<SurfaceGeometry>,
    ) {
        if !validity.is_complete() {
            return;
        }
        self.insert_entry(
            MeshCacheKey::new(LodCoord::l0(coord), TransitionSpec::NONE),
            Some(validity),
            geometry,
        );
    }

    /// 按期望的完整 [`L0GeometryStamp`] 命中 `L0` 缓存；若命中过期印记则就地淘汰并返回 `None`。
    #[must_use]
    pub(crate) fn get_l0(
        &mut self,
        coord: ChunkCoord,
        expected: L0GeometryStamp,
    ) -> Option<Arc<SurfaceGeometry>> {
        if !expected.is_complete() {
            return None;
        }
        let key = MeshCacheKey::new(LodCoord::l0(coord), TransitionSpec::NONE);
        let matches = self
            .entries
            .get(&key)
            .is_some_and(|e| e.l0_stamp == Some(expected));
        if !matches {
            if let Some(stale) = self.entries.remove(&key) {
                self.total_bytes -= stale.bytes;
            }
            return None;
        }
        self.get_key(key)
    }

    /// 将最新构建的粗 `LOD` 网格写入或刷新到 LRU 头部；超大单块不挤爆预算。
    pub(crate) fn insert(
        &mut self,
        coord: LodCoord,
        transition: TransitionSpec,
        geometry: Arc<SurfaceGeometry>,
    ) {
        debug_assert!(
            coord.level > 0,
            "L0 网格必须通过 insert_l0 附带完整 L0GeometryStamp 入缓存"
        );
        self.insert_entry(MeshCacheKey::new(coord, transition), None, geometry);
    }

    /// 按坐标与过渡掩码命中粗 `LOD` 缓存并刷新其最近使用时间戳。
    #[must_use]
    pub(crate) fn get(
        &mut self,
        coord: LodCoord,
        transition: TransitionSpec,
    ) -> Option<Arc<SurfaceGeometry>> {
        debug_assert!(
            coord.level > 0,
            "L0 网格必须通过 get_l0 按 L0GeometryStamp 校验读取"
        );
        self.get_key(MeshCacheKey::new(coord, transition))
    }

    fn insert_entry(
        &mut self,
        key: MeshCacheKey,
        l0_stamp: Option<L0GeometryStamp>,
        geometry: Arc<SurfaceGeometry>,
    ) {
        if self.max_entries == 0 || self.max_bytes == 0 {
            return;
        }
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
                l0_stamp,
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

    fn get_key(&mut self, key: MeshCacheKey) -> Option<Arc<SurfaceGeometry>> {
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

    /// 精确失效单个节点（L0 及时回收预算或脏粗 LOD 刷新时失效该坐标全部过渡变体）。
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
    pub(crate) fn contains_l0(&self, coord: ChunkCoord) -> bool {
        self.entries.contains_key(&MeshCacheKey::new(
            LodCoord::l0(coord),
            TransitionSpec::NONE,
        ))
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
    fn lru_cache_reuses_arc_evicts_oldest_and_validates_l0_stamps() {
        let mut cache = MeshLruCache::new(2, 1024 * 1024);
        let c0 = ChunkCoord::new(0, 0, 0);
        let c1 = ChunkCoord::new(1, 0, 0);
        let c2 = ChunkCoord::new(2, 0, 0);
        let g0 = dummy_geom(2);
        let g1 = dummy_geom(2);
        let g2 = dummy_geom(2);
        let s0 = L0GeometryStamp::complete(0);

        // 残缺邻域印记绝不得写入 LRU 缓存。
        let incomplete = L0GeometryStamp::new(0, L0_ALL_NEIGHBORS_MASK & !(1 << 0));
        cache.insert_l0(c0, incomplete, Arc::clone(&g0));
        assert_eq!(cache.len(), 0);
        assert!(!cache.contains_l0(c0));

        cache.insert_l0(c0, s0, Arc::clone(&g0));
        cache.insert_l0(c1, s0, Arc::clone(&g1));
        // 访问 c0 将其刷新为最新，插入 c2 应淘汰最旧的 c1。
        let hit0 = cache.get_l0(c0, s0).expect("c0 hit");
        assert!(Arc::ptr_eq(&hit0, &g0));
        assert_eq!(cache.hits(), 1);

        cache.insert_l0(c2, s0, Arc::clone(&g2));
        assert_eq!(cache.len(), 2);
        assert!(cache.get_l0(c1, s0).is_none());
        assert!(cache.get_l0(c0, s0).is_some());
        assert!(cache.get_l0(c2, s0).is_some());

        // 版本递增后读取过期 L0 条目必须自动失效并回收其字节预算，不误复用。
        let next_rev = L0GeometryStamp::complete(1);
        let bytes_before = cache.total_bytes();
        assert!(cache.get_l0(c0, next_rev).is_none());
        assert!(!cache.contains_l0(c0));
        assert!(cache.total_bytes() < bytes_before);
        assert_eq!(cache.len(), 1);

        cache.invalidate(LodCoord::l0(c2));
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
