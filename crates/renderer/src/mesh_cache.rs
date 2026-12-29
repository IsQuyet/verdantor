//! 固定预算 CPU 打包网格 LRU 驻留缓存（与 `LodTree` 精确 Render Cut 解耦）。
//!
//! # Why / Purpose
//! 取代 `LodTree` 宽滞回倍率（原 `0.75×` 导致逛图后全层级网格膨胀 `+40%`）：
//! - `LodTree` 负责产出零膨胀的精确 Render Cut；
//! - 离开 Render Cut 的近期已打包网格转入本定容 LRU 缓存，玩家在 LOD 边界来回踱步时可直接 `O(1)` 复用原
//!   `Option<Arc<PackedTerrainMesh>>`（同时触发客户端 `Weak` 指针零上传 GPU 实体恢复），彻底消除反复构网、反复打包与显存膨胀。
//!
//! # Performance Overhead / Tradeoffs
//! - 采用时间戳惰性淘汰队列（`HashMap` + `VecDeque<(LodCoord, u64)>`），插入、命中与淘汰均摊 `O(1)`，
//!   严格受 `max_entries` 与 `max_bytes` 双上界约束（默认 `512` 块 / `24 MiB`），零 `unsafe`。

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use mesher::TransitionSpec;
use voxel::{ChunkCoord, LodCoord};

use crate::{mesh_pack::PackedTerrainMesh, visual_streamer::NodeVolumeTag};

pub(crate) const DEFAULT_MESH_LRU_MAX_ENTRIES: usize = 512;
pub(crate) const DEFAULT_MESH_LRU_MAX_BYTES: usize = 24 * 1024 * 1024;

/// 单一输入驱动的完整 `L0` 几何有效性印记。
///
/// 在 `G -> D` 构网输入闭包下，仅由完整 `3×3×3` 权威健康邻域构建的有效 `L0` 几何才拥有本印记：
/// - `input_rev`：影响该区块自身或边界表面的权威体素输入版本号（自身/边界编辑、撤销或邻域故障均递增）；
/// - 故障降级视觉与任何残缺结果绝不产出本印记，也不允许进入 `MeshLruCache`。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct L0GeometryStamp {
    pub(crate) input_rev: u64,
    pub(crate) volume_tag: NodeVolumeTag,
}

impl L0GeometryStamp {
    #[inline]
    pub(crate) const fn new(input_rev: u64, volume_tag: NodeVolumeTag) -> Self {
        Self {
            input_rev,
            volume_tag,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct MeshCacheKey {
    coord: LodCoord,
    transition: TransitionSpec,
    coarse_volume_tag: NodeVolumeTag,
}

impl MeshCacheKey {
    #[inline]
    const fn new(
        coord: LodCoord,
        transition: TransitionSpec,
        coarse_volume_tag: NodeVolumeTag,
    ) -> Self {
        let canonical = if coord.level == 0 || transition.faces == 0 {
            TransitionSpec::NONE
        } else {
            transition
        };
        let tag = if coord.level == 0 {
            NodeVolumeTag::FullVolume
        } else {
            coarse_volume_tag
        };
        Self {
            coord,
            transition: canonical,
            coarse_volume_tag: tag,
        }
    }
}

/// LRU 缓存查询结果：明确区分“未命中”与“命中空网格（`None`）”。
#[derive(Debug, Clone)]
pub(crate) enum CachedMesh {
    Hit(Option<Arc<PackedTerrainMesh>>),
    Miss,
}

struct CacheEntry {
    mesh: Option<Arc<PackedTerrainMesh>>,
    l0_stamp: Option<L0GeometryStamp>,
    bytes: usize,
    stamp: u64,
}

/// 固定条目与字节预算的视觉打包网格 LRU 缓存（供 `VisualStreamer` 边界复现与客户端 `Weak` GPU 缓存联动）。
/// - `L0` 条目绑定完整 [`L0GeometryStamp`]，结构上拒收残缺邻域网格并在读取时严格按输入印记校验证据；
/// - 粗 `LOD` 条目同时包含 [`LodCoord`] 与规范化 [`TransitionSpec`]，确保不会把旧过渡面掩码的粗网格误发给新切面；
/// - `None` 表示已确认的空网格（占 `0` 字节，仍计入 `max_entries`）。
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

    /// 将完整邻域构建的 `L0` 已打包网格（含空网格 `None`）连同其有效性印记写入 LRU 头部。
    pub(crate) fn insert_l0(
        &mut self,
        coord: ChunkCoord,
        validity: L0GeometryStamp,
        mesh: Option<Arc<PackedTerrainMesh>>,
    ) {
        self.insert_entry(
            MeshCacheKey::new(
                LodCoord::l0(coord),
                TransitionSpec::NONE,
                NodeVolumeTag::FullVolume,
            ),
            Some(validity),
            mesh,
        );
    }

    /// 按期望的 [`L0GeometryStamp`] 命中 `L0` 缓存；若命中过期印记则就地淘汰并返回 [`CachedMesh::Miss`]。
    #[must_use]
    pub(crate) fn get_l0(&mut self, coord: ChunkCoord, expected: L0GeometryStamp) -> CachedMesh {
        let key = MeshCacheKey::new(
            LodCoord::l0(coord),
            TransitionSpec::NONE,
            NodeVolumeTag::FullVolume,
        );
        let matches = self
            .entries
            .get(&key)
            .is_some_and(|e| e.l0_stamp == Some(expected));
        if !matches {
            if let Some(stale) = self.entries.remove(&key) {
                self.total_bytes -= stale.bytes;
            }
            return CachedMesh::Miss;
        }
        self.get_key(key)
    }

    /// 将最新构建的粗 `LOD` 已打包网格（含空网格 `None`）写入或刷新到 LRU 头部；超大单块不挤爆预算。
    pub(crate) fn insert(
        &mut self,
        coord: LodCoord,
        transition: TransitionSpec,
        volume_tag: NodeVolumeTag,
        mesh: Option<Arc<PackedTerrainMesh>>,
    ) {
        debug_assert!(coord.level > 0, "L0 网格必须通过 insert_l0 入缓存");
        self.insert_entry(MeshCacheKey::new(coord, transition, volume_tag), None, mesh);
    }

    /// 按坐标、过渡掩码与视觉体积状态印记命中粗 `LOD` 缓存并刷新其最近使用时间戳。
    #[must_use]
    pub(crate) fn get(
        &mut self,
        coord: LodCoord,
        transition: TransitionSpec,
        volume_tag: NodeVolumeTag,
    ) -> CachedMesh {
        debug_assert!(coord.level > 0, "L0 网格必须通过 get_l0 读取");
        self.get_key(MeshCacheKey::new(coord, transition, volume_tag))
    }

    fn insert_entry(
        &mut self,
        key: MeshCacheKey,
        l0_stamp: Option<L0GeometryStamp>,
        mesh: Option<Arc<PackedTerrainMesh>>,
    ) {
        if self.max_entries == 0 || self.max_bytes == 0 {
            return;
        }
        let bytes = mesh.as_deref().map_or(0, PackedTerrainMesh::memory_bytes);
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
                mesh,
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

    fn get_key(&mut self, key: MeshCacheKey) -> CachedMesh {
        let Some(entry) = self.entries.get_mut(&key) else {
            return CachedMesh::Miss;
        };
        self.clock = self.clock.wrapping_add(1);
        let stamp = self.clock;
        entry.stamp = stamp;
        let mesh = entry.mesh.clone();
        self.order.push_back((key, stamp));
        self.hits += 1;
        if self.order.len() > self.entries.len().saturating_mul(4).max(64) {
            self.compact_order();
        }
        CachedMesh::Hit(mesh)
    }

    /// 精确失效单个节点（同时移除该坐标全部过渡变体）。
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
            NodeVolumeTag::FullVolume,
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
    use crate::mesh_pack::{MeshPackScratch, pack_terrain_mesh};
    use mesher::{SurfaceGeometry, SurfaceVertex};
    use voxel::NaturalId;

    fn dummy_packed(tris: usize) -> Option<Arc<PackedTerrainMesh>> {
        if tris == 0 {
            return None;
        }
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
        let geom = SurfaceGeometry {
            vertices,
            indices,
            enclosed_underground: false,
        };
        let mut scratch = MeshPackScratch::default();
        pack_terrain_mesh(&geom, &mut scratch).map(Arc::new)
    }

    #[test]
    fn lru_cache_reuses_arc_evicts_oldest_and_validates_l0_stamps() {
        let mut cache = MeshLruCache::new(2, 1024 * 1024);
        let c0 = ChunkCoord::new(0, 0, 0);
        let c1 = ChunkCoord::new(1, 0, 0);
        let c2 = ChunkCoord::new(2, 0, 0);
        let g0 = dummy_packed(2).unwrap();
        let g1 = dummy_packed(2).unwrap();
        let g2 = dummy_packed(2).unwrap();
        let s0 = L0GeometryStamp::new(0, NodeVolumeTag::SurfaceBand);

        cache.insert_l0(c0, s0, Some(Arc::clone(&g0)));
        cache.insert_l0(c1, s0, Some(Arc::clone(&g1)));
        // 访问 c0 将其刷新为最新，插入 c2 应淘汰最旧的 c1。
        let CachedMesh::Hit(Some(hit0)) = cache.get_l0(c0, s0) else {
            panic!("c0 hit expected");
        };
        assert!(Arc::ptr_eq(&hit0, &g0));
        assert_eq!(cache.hits(), 1);

        cache.insert_l0(c2, s0, Some(Arc::clone(&g2)));
        assert_eq!(cache.len(), 2);
        assert!(matches!(cache.get_l0(c1, s0), CachedMesh::Miss));
        assert!(matches!(cache.get_l0(c0, s0), CachedMesh::Hit(Some(_))));
        assert!(matches!(cache.get_l0(c2, s0), CachedMesh::Hit(Some(_))));

        // volume_tag 变化或版本递增后读取过期 L0 条目必须自动失效并回收其字节预算，不误复用。
        let other_tag = L0GeometryStamp::new(0, NodeVolumeTag::FullVolume);
        assert!(matches!(cache.get_l0(c0, other_tag), CachedMesh::Miss));
        cache.insert_l0(c0, s0, Some(Arc::clone(&g0)));
        let next_rev = L0GeometryStamp::new(1, NodeVolumeTag::SurfaceBand);
        let bytes_before = cache.total_bytes();
        assert!(matches!(cache.get_l0(c0, next_rev), CachedMesh::Miss));
        assert!(!cache.contains_l0(c0));
        assert!(cache.total_bytes() < bytes_before);
        assert_eq!(cache.len(), 1);

        // 空网格 None 占 0 字节，但仍计入 max_entries 且能与 Miss 明确区分。
        let bytes_after_stale = cache.total_bytes();
        cache.insert_l0(c0, next_rev, None);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.total_bytes(), bytes_after_stale);
        assert!(matches!(cache.get_l0(c0, next_rev), CachedMesh::Hit(None)));

        cache.invalidate(LodCoord::l0(c2));
        cache.invalidate(LodCoord::l0(c0));
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.total_bytes(), 0);
    }

    #[test]
    fn coarse_cache_keys_isolate_transition_specs_and_invalidate_clears_all_variants() {
        let mut cache = MeshLruCache::new(8, 1024 * 1024);
        let l1 = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
        let spec_a = TransitionSpec::uniform(0b0000_0010);
        let spec_b = TransitionSpec::uniform(0b0000_1010);
        let ga = dummy_packed(1).unwrap();
        let gb = dummy_packed(2).unwrap();

        cache.insert(
            l1,
            spec_a,
            NodeVolumeTag::SurfaceBand,
            Some(Arc::clone(&ga)),
        );
        cache.insert(
            l1,
            spec_b,
            NodeVolumeTag::SurfaceBand,
            Some(Arc::clone(&gb)),
        );
        cache.insert(l1, spec_a, NodeVolumeTag::FullVolume, Some(Arc::clone(&gb)));
        assert_eq!(cache.len(), 3);
        assert!(matches!(
            cache.get(l1, TransitionSpec::NONE, NodeVolumeTag::SurfaceBand),
            CachedMesh::Miss
        ));
        let CachedMesh::Hit(Some(ha)) = cache.get(l1, spec_a, NodeVolumeTag::SurfaceBand) else {
            panic!("spec_a hit");
        };
        let CachedMesh::Hit(Some(hb)) = cache.get(l1, spec_b, NodeVolumeTag::SurfaceBand) else {
            panic!("spec_b hit");
        };
        let CachedMesh::Hit(Some(hc)) = cache.get(l1, spec_a, NodeVolumeTag::FullVolume) else {
            panic!("spec_a full_volume hit");
        };
        assert!(Arc::ptr_eq(&ha, &ga));
        assert!(Arc::ptr_eq(&hb, &gb));
        assert!(Arc::ptr_eq(&hc, &gb));

        cache.invalidate(l1);
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.total_bytes(), 0);
    }
}
