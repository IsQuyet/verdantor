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

use crate::{lod::LodCoord, worldgen::TerrainFieldMode};

pub(crate) const DEFAULT_MESH_LRU_MAX_ENTRIES: usize = 512;
pub(crate) const DEFAULT_MESH_LRU_MAX_BYTES: usize = 24 * 1024 * 1024;

/// 单一输入驱动的完整 `L0` 几何有效性印记。
///
/// 在 `G -> D` 构网输入闭包下，仅由完整 `3×3×3` 权威健康邻域构建的有效 `L0` 几何才拥有本印记：
/// - `input_rev`：影响该区块自身或边界表面的权威体素输入版本号（自身/边界编辑、撤销或邻域故障均递增）；
/// - 故障降级视觉与任何残缺结果绝不产出本印记，也不允许进入 `MeshLruCache` 或 `WorldCollider`。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct L0GeometryStamp {
    pub(crate) input_rev: u64,
}

impl L0GeometryStamp {
    #[inline]
    pub(crate) const fn new(input_rev: u64) -> Self {
        Self { input_rev }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct MeshCacheKey {
    coord: LodCoord,
    transition: TransitionSpec,
    field_mode: TerrainFieldMode,
}

impl MeshCacheKey {
    #[inline]
    const fn new(
        coord: LodCoord,
        transition: TransitionSpec,
        field_mode: TerrainFieldMode,
    ) -> Self {
        let canonical = if coord.level == 0 || transition.faces == 0 {
            TransitionSpec::NONE
        } else {
            transition
        };
        Self {
            coord,
            transition: canonical,
            field_mode,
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

    /// 将完整邻域构建的 `L0` 网格连同其有效性印记写入 LRU 头部。
    pub(crate) fn insert_l0(
        &mut self,
        coord: ChunkCoord,
        validity: L0GeometryStamp,
        geometry: Arc<SurfaceGeometry>,
    ) {
        self.insert_entry(
            MeshCacheKey::new(
                LodCoord::l0(coord),
                TransitionSpec::NONE,
                TerrainFieldMode::Full,
            ),
            Some(validity),
            geometry,
        );
    }

    /// 按期望的 [`L0GeometryStamp`] 命中 `L0` 缓存；若命中过期印记则就地淘汰并返回 `None`。
    #[must_use]
    pub(crate) fn get_l0(
        &mut self,
        coord: ChunkCoord,
        expected: L0GeometryStamp,
    ) -> Option<Arc<SurfaceGeometry>> {
        let key = MeshCacheKey::new(
            LodCoord::l0(coord),
            TransitionSpec::NONE,
            TerrainFieldMode::Full,
        );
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

    /// 将远景宏壳域（`MacroShell`）的纯视觉 `L0` 表壳网格写入 LRU 头部（独立于权威 `Full` L0 印记与碰撞几何）。
    pub(crate) fn insert_l0_shell(
        &mut self,
        coord: ChunkCoord,
        field_mode: TerrainFieldMode,
        geometry: Arc<SurfaceGeometry>,
    ) {
        debug_assert!(
            matches!(field_mode, TerrainFieldMode::MacroShell { .. }),
            "insert_l0_shell 仅用于 MacroShell 视觉表壳网格"
        );
        self.insert_entry(
            MeshCacheKey::new(LodCoord::l0(coord), TransitionSpec::NONE, field_mode),
            None,
            geometry,
        );
    }

    /// 按宏壳求值域命中远景 `L0` 视觉表壳网格缓存。
    #[must_use]
    pub(crate) fn get_l0_shell(
        &mut self,
        coord: ChunkCoord,
        field_mode: TerrainFieldMode,
    ) -> Option<Arc<SurfaceGeometry>> {
        debug_assert!(
            matches!(field_mode, TerrainFieldMode::MacroShell { .. }),
            "get_l0_shell 仅用于 MacroShell 视觉表壳网格"
        );
        self.get_key(MeshCacheKey::new(
            LodCoord::l0(coord),
            TransitionSpec::NONE,
            field_mode,
        ))
    }

    /// 将最新构建的粗 `LOD` 网格写入或刷新到 LRU 头部（默认 `Full` 场求值域）。
    #[cfg(test)]
    pub(crate) fn insert(
        &mut self,
        coord: LodCoord,
        transition: TransitionSpec,
        geometry: Arc<SurfaceGeometry>,
    ) {
        self.insert_in_mode(coord, transition, TerrainFieldMode::Full, geometry);
    }

    /// 将指定场求值域最新构建的粗 `LOD` 网格写入或刷新到 LRU 头部；超大单块不挤爆预算。
    pub(crate) fn insert_in_mode(
        &mut self,
        coord: LodCoord,
        transition: TransitionSpec,
        field_mode: TerrainFieldMode,
        geometry: Arc<SurfaceGeometry>,
    ) {
        debug_assert!(
            coord.level > 0,
            "L0 网格必须通过 insert_l0 / insert_l0_shell 入缓存"
        );
        self.insert_entry(
            MeshCacheKey::new(coord, transition, field_mode),
            None,
            geometry,
        );
    }

    /// 按坐标与过渡掩码命中粗 `LOD` 缓存（默认 `Full` 场求值域）。
    #[cfg(test)]
    #[must_use]
    pub(crate) fn get(
        &mut self,
        coord: LodCoord,
        transition: TransitionSpec,
    ) -> Option<Arc<SurfaceGeometry>> {
        self.get_in_mode(coord, transition, TerrainFieldMode::Full)
    }

    /// 按坐标、过渡掩码与场求值域命中粗 `LOD` 缓存并刷新其最近使用时间戳。
    #[must_use]
    pub(crate) fn get_in_mode(
        &mut self,
        coord: LodCoord,
        transition: TransitionSpec,
        field_mode: TerrainFieldMode,
    ) -> Option<Arc<SurfaceGeometry>> {
        debug_assert!(
            coord.level > 0,
            "L0 网格必须通过 get_l0 / get_l0_shell 读取"
        );
        self.get_key(MeshCacheKey::new(coord, transition, field_mode))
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

    /// 精确失效单个节点（同时移除该坐标全部过渡与场求值域变体）。
    pub(crate) fn invalidate(&mut self, coord: LodCoord) {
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
            TerrainFieldMode::Full,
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
        let s0 = L0GeometryStamp::new(0);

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
        let next_rev = L0GeometryStamp::new(1);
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
