//! 按需物理大池（Mega-Pool）GPU 几何 Arena、自由块合并分配器与槽位表。
//!
//! # 设计要点
//! - 顶点缓冲与索引缓冲分别由多个阶梯定容物理大池（`MegaPool`）组成：
//!   - 首池默认起始容量为 `DEFAULT_POOL_BYTES`（64 MiB，索引池按 0.75× = 48 MiB 匹配真实几何比），
//!     后续按需求阶梯递增（64 -> 128 -> 256 -> 512 -> 1024 MiB）直至设备上限 `DEFAULT_MAX_POOL_BYTES`（1 GiB）
//!     与 `apply_hardware_limits`（顶点池受 `max_storage_buffer_binding_size` 与 `max_buffer_size` 双重钳制，
//!     索引池受 `max_buffer_size` 钳制），并按 `TERRAIN_VERTEX_STRIDE_BYTES`（16 B）或 `4 B` 对齐；
//!   - 区块分配采用**同号对角池亲和配对策略**：优先在已有 `(p, p)` 同号池对中联合 Best-Fit 复用，
//!     不足时同步在双方共同空闲池 ID 处阶梯开启新对角池 `(p, p)`，彻底消除 $V \times I$ 笛卡尔交叉分裂；
//!   - 池内采用按偏移排序的双向邻接自由链表 + Best-Fit 策略做子分配与释放合并，严禁整池翻倍搬迁拷贝；
//!   - 当某物理池内已分配字节归零时立即回收，避免长距离游走后残留空显存池；
//! - 主世界通过 [`TerrainArenaHandle`] 同步持有 `Arc<Mutex<TerrainArenaBridge>>`，
//!   由 `WorldSyncState` 在安装、热替换与释放时直接申请/回收槽位与字节区间，
//!   并将新增/变更/释放增量排入待上传队列；
//! - 渲染世界每帧在 `PrepareResources` 仅执行 `queue.write_buffer` 局部子区间上传与空池释放，
//!   完全绕开 Bevy `Assets<Mesh>` 与 `MeshAllocator` Slab 扩容搬迁路径。

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};

use bevy::math::Vec3;
use bevy::prelude::*;
use bevy::render::render_resource::{Buffer, BufferDescriptor, BufferUsages, ShaderType};
use bevy::render::renderer::{RenderDevice, RenderQueue};
use voxel::ChunkCoord;

use crate::mesh_pack::{CHUNK_SIZE_METERS, TERRAIN_VERTEX_STRIDE_BYTES};

/// 跨硬件安全默认单池上限（1 GiB：在主流桌面 GPU `max_storage_buffer_binding_size`
/// 与 `u32` 顶点/索引元素偏移安全范围内最大化合批，运行时再由 `apply_hardware_limits` 按设备上限收缩）。
pub const DEFAULT_MAX_POOL_BYTES: u64 = 1024 * 1024 * 1024;
/// 首池默认起始容量（64 MiB，阶梯扩容起点 `64 -> 128 -> 256 -> 512 -> 1024 MiB`，小场景不浪费显存）。
pub const DEFAULT_POOL_BYTES: u64 = 64 * 1024 * 1024;
/// 索引池相对顶点池的阶梯容量比例（`3/4 = 0.75×`），匹配真实地形 ~1.5:1 顶点/索引字节比。
const INDEX_POOL_SCALE_NUM: u64 = 3;
const INDEX_POOL_SCALE_DEN: u64 = 4;
/// 顶点缓冲池对齐（严格等于 16 B 顶点步长）。
pub const VERTEX_POOL_ALIGN_BYTES: u64 = TERRAIN_VERTEX_STRIDE_BYTES as u64;
/// 索引缓冲池对齐（4 B：兼容 `u16` 偶数边界与 `u32` 索引）。
pub const INDEX_POOL_ALIGN_BYTES: u64 = 4;
/// 单个索引池允许绑定的最大 `u32` 索引元素数（避免索引位移越界）。
pub const MAX_POOL_INDEX_ELEMENTS: u64 = DEFAULT_MAX_POOL_BYTES / INDEX_POOL_ALIGN_BYTES;
/// 编译期校验：`u16` 与 `u32` 索引偏移及 16 B 顶点偏移在单池上限内绝不溢出 `u32`。
const _: () = assert!(DEFAULT_MAX_POOL_BYTES <= 1024 * 1024 * 1024);
const _: () = assert!(DEFAULT_MAX_POOL_BYTES / 2 <= u32::MAX as u64);
/// 地形区块逻辑槽位表初始容量。
pub const INITIAL_SLOT_CAPACITY: usize = 1024;

/// 物理池释放延迟帧数（确保在途 GPU 帧读完旧数据后才把区间还给自由链表供新块覆写）。
pub const FREE_RECLAIM_DELAY_FRAMES: u64 = 3;

/// 单次上传索引字节的偶数对齐与 `u16` / `u32` 格式判定。
///
/// 顶点缓冲池按 `16 B` 对齐，索引缓冲池按 `4 B` 对齐；同一物理索引池可混存 `u16` 与 `u32`
/// 子区间，因为 `first_index` 以各自元素步长（2 B / 4 B）除以 4 B 对齐偏移整除得到精确整数。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerrainIndexFormat {
    U16,
    U32,
}

impl TerrainIndexFormat {
    #[inline]
    #[must_use]
    pub const fn is_u32(self) -> bool {
        matches!(self, Self::U32)
    }

    #[inline]
    #[must_use]
    pub const fn element_bytes(self) -> usize {
        match self {
            Self::U16 => 2,
            Self::U32 => 4,
        }
    }
}

/// GPU 端单个地形区块的槽位描述符（96 B / 16 B 对齐，供 StorageBuffer Vertex Pulling 与后续 GPU 剔除共用）。
///
/// 存储固定的 L0 整数区块坐标（64 位拆分为 `chunk_l0_lo` + `chunk_l0_hi`）与局部 AABB，
/// 配合 [`TerrainFrameUniform`] 中的当前浮动原点实现 O(1) 零逐块遍历重基准与大坐标 `f32` 精度安全。
#[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
#[repr(C)]
pub struct TerrainSlotGpu {
    /// L0 整数区块坐标低 32 位 `xyz`（`w` 保留对齐）。
    pub chunk_l0_lo: UVec4,
    /// L0 整数区块坐标高 32 位 `xyz`（`w` 保留对齐）。
    pub chunk_l0_hi: IVec4,
    /// 局部空间 AABB 最小点 `xyz` 与等比缩放 `w`（`1 << lod_level`）。
    pub local_aabb_min: Vec4,
    /// 局部空间 AABB 最大点 `xyz`（`w` 保留对齐）。
    pub local_aabb_max: Vec4,
    /// 顶点池 ID（低 16 位）| 索引池 ID（高 16 位）。
    pub pool_ids: u32,
    /// 顶点起始元素索引（单位：16 B `vec4<u32>` 顶点，非字节）。
    pub first_vertex: u32,
    /// 索引起始元素索引（单位：2 B `u16` 或 4 B `u32`，取决于 `flags` bit 1）。
    pub first_index: u32,
    /// 索引数量（三角形数 × 3）。
    pub index_count: u32,
    /// 标志位：
    /// - bit 0: `active`（1 = 有效可见）
    /// - bit 1: `index_is_u32`（1 = `u32` 索引，0 = `u16` 索引）
    /// - bit 2: `casts_shadow`（1 = 参与 4 级 CSM 定向阴影）
    pub flags: u32,
    /// `LOD` 层级（`0..=4`）。
    pub lod_level: u32,
    /// 保留对齐。
    pub pad0: u32,
    pub pad1: u32,
}

impl TerrainSlotGpu {
    pub const FLAG_ACTIVE: u32 = 1 << 0;
    pub const FLAG_INDEX_U32: u32 = 1 << 1;
    pub const FLAG_CASTS_SHADOW: u32 = 1 << 2;

    #[inline]
    #[must_use]
    pub const fn split_i64_coord(coord: ChunkCoord) -> (UVec4, IVec4) {
        (
            UVec4::new(coord.x as u32, coord.y as u32, coord.z as u32, 0),
            IVec4::new(
                (coord.x >> 32) as i32,
                (coord.y >> 32) as i32,
                (coord.z >> 32) as i32,
                0,
            ),
        )
    }

    #[inline]
    #[must_use]
    pub const fn join_i64_coord(lo: UVec4, hi: IVec4) -> ChunkCoord {
        ChunkCoord::new(
            ((hi.x as i64) << 32) | (lo.x as i64),
            ((hi.y as i64) << 32) | (lo.y as i64),
            ((hi.z as i64) << 32) | (lo.z as i64),
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "构造 GPU 槽位描述符需一次写入 L0 坐标、局部 AABB、池 ID、顶点/索引范围及阴影标记"
    )]
    #[inline]
    #[must_use]
    pub const fn new_active(
        l0_coord: ChunkCoord,
        local_aabb_min: Vec3,
        local_aabb_max: Vec3,
        lod_level: u8,
        vertex_pool: u16,
        index_pool: u16,
        first_vertex: u32,
        first_index: u32,
        index_count: u32,
        index_is_u32: bool,
        casts_shadow: bool,
    ) -> Self {
        let mut flags = Self::FLAG_ACTIVE;
        if index_is_u32 {
            flags |= Self::FLAG_INDEX_U32;
        }
        if casts_shadow {
            flags |= Self::FLAG_CASTS_SHADOW;
        }
        let (chunk_l0_lo, chunk_l0_hi) = Self::split_i64_coord(l0_coord);
        let scale = (1_u32 << lod_level) as f32;
        Self {
            chunk_l0_lo,
            chunk_l0_hi,
            local_aabb_min: Vec4::new(local_aabb_min.x, local_aabb_min.y, local_aabb_min.z, scale),
            local_aabb_max: Vec4::new(local_aabb_max.x, local_aabb_max.y, local_aabb_max.z, 0.0),
            pool_ids: (vertex_pool as u32) | ((index_pool as u32) << 16),
            first_vertex,
            first_index,
            index_count,
            flags,
            lod_level: lod_level as u32,
            pad0: 0,
            pad1: 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn l0_coord(&self) -> ChunkCoord {
        Self::join_i64_coord(self.chunk_l0_lo, self.chunk_l0_hi)
    }

    #[inline]
    #[must_use]
    pub fn scale(&self) -> f32 {
        self.local_aabb_min.w
    }

    /// 精确计算相对当前浮动原点 `anchor` 的世界平移（米），全程使用 64 位整数差值后再转 `f32`。
    #[inline]
    #[must_use]
    pub fn relative_translation(&self, anchor: ChunkCoord) -> Vec3 {
        let l0 = self.l0_coord();
        Vec3::new(
            (l0.x - anchor.x) as f32 * CHUNK_SIZE_METERS,
            (l0.y - anchor.y) as f32 * CHUNK_SIZE_METERS,
            (l0.z - anchor.z) as f32 * CHUNK_SIZE_METERS,
        )
    }

    /// 计算相对当前浮动原点 `anchor` 的世界空间轴对齐包围盒（供逐视图视锥裁剪使用）。
    #[inline]
    #[must_use]
    pub fn world_aabb(&self, anchor: ChunkCoord) -> (Vec3, Vec3) {
        let tr = self.relative_translation(anchor);
        let scale = self.scale();
        (
            tr + self.local_aabb_min.truncate() * scale,
            tr + self.local_aabb_max.truncate() * scale,
        )
    }

    #[inline]
    #[must_use]
    pub const fn is_active(&self) -> bool {
        (self.flags & Self::FLAG_ACTIVE) != 0
    }

    #[inline]
    #[must_use]
    pub const fn casts_shadow(&self) -> bool {
        (self.flags & Self::FLAG_CASTS_SHADOW) != 0
    }

    #[inline]
    #[must_use]
    pub const fn vertex_pool(&self) -> u16 {
        (self.pool_ids & 0xFFFF) as u16
    }

    #[inline]
    #[must_use]
    pub const fn index_pool(&self) -> u16 {
        (self.pool_ids >> 16) as u16
    }
}

/// 单个物理池内的一段字节子分配。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolSlice {
    pub pool_id: u16,
    pub offset: u64,
    pub size: u64,
}

/// 单块几何在顶点池与索引池中的完整分配凭据。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeometryAllocation {
    pub vertex: PoolSlice,
    pub index: PoolSlice,
    pub vertex_count: u32,
    pub index_count: u32,
    pub index_is_u32: bool,
}

impl GeometryAllocation {
    #[inline]
    #[must_use]
    pub const fn gpu_bytes(&self) -> usize {
        (self.vertex.size + self.index.size) as usize
    }

    #[inline]
    #[must_use]
    pub const fn first_vertex(&self) -> u32 {
        (self.vertex.offset / VERTEX_POOL_ALIGN_BYTES) as u32
    }

    #[inline]
    #[must_use]
    pub const fn first_index(&self) -> u32 {
        let elem = if self.index_is_u32 { 4 } else { 2 };
        (self.index.offset / elem) as u32
    }
}

/// 单个定容物理池的纯 CPU 自由空间元数据（按偏移合并，零整池拷贝）。
#[derive(Debug, Clone)]
pub struct PoolMeta {
    pub pool_id: u16,
    pub capacity: u64,
    pub used_bytes: u64,
    pub alloc_count: u32,
    /// 按起始偏移升序索引的空闲区间：`offset -> len`。
    free_by_offset: BTreeMap<u64, u64>,
}

impl PoolMeta {
    #[must_use]
    pub fn new(pool_id: u16, capacity: u64) -> Self {
        let mut free_by_offset = BTreeMap::new();
        if capacity > 0 {
            free_by_offset.insert(0, capacity);
        }
        Self {
            pool_id,
            capacity,
            used_bytes: 0,
            alloc_count: 0,
            free_by_offset,
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.alloc_count == 0 && self.used_bytes == 0
    }

    #[inline]
    #[must_use]
    pub fn largest_free_block(&self) -> u64 {
        self.free_by_offset.values().copied().max().unwrap_or(0)
    }

    /// Best-Fit 分配对齐后的 `[offset, offset + aligned_size)`。
    pub fn allocate(&mut self, aligned_size: u64) -> Option<PoolSlice> {
        if aligned_size == 0 || aligned_size > self.capacity - self.used_bytes {
            return None;
        }
        let best = self
            .free_by_offset
            .iter()
            .filter(|(_, len)| **len >= aligned_size)
            .min_by_key(|(_, len)| **len)
            .map(|(&off, &len)| (off, len))?;
        let (off, len) = best;
        self.free_by_offset.remove(&off);
        if len > aligned_size {
            self.free_by_offset
                .insert(off + aligned_size, len - aligned_size);
        }
        self.used_bytes += aligned_size;
        self.alloc_count += 1;
        Some(PoolSlice {
            pool_id: self.pool_id,
            offset: off,
            size: aligned_size,
        })
    }

    /// 释放并立刻与左右相邻空闲区间合并（防外部碎片）。
    pub fn free(&mut self, slice: PoolSlice) {
        debug_assert_eq!(slice.pool_id, self.pool_id);
        debug_assert!(slice.size > 0);
        debug_assert!(slice.offset + slice.size <= self.capacity);
        debug_assert!(self.used_bytes >= slice.size);
        debug_assert!(self.alloc_count > 0);

        self.used_bytes -= slice.size;
        self.alloc_count -= 1;

        let mut start = slice.offset;
        let mut end = slice.offset + slice.size;

        // 向前合并紧邻的空闲段
        if let Some((&prev_off, &prev_len)) = self.free_by_offset.range(..start).next_back()
            && prev_off + prev_len == start
        {
            self.free_by_offset.remove(&prev_off);
            start = prev_off;
        }

        // 向后合并紧邻的空闲段
        if let Some(&next_len) = self.free_by_offset.get(&end) {
            self.free_by_offset.remove(&end);
            end += next_len;
        }

        self.free_by_offset.insert(start, end - start);
    }
}

/// 单类型（顶点或索引）按需增减的物理大池管理器（支持阶梯多池扩容、亲和配对、空池回收与碎片统计）。
#[derive(Debug)]
pub struct MegaPoolAllocator {
    align: u64,
    default_pool_bytes: u64,
    step_cap_bytes: u64,
    max_pool_bytes: u64,
    pools: Vec<Option<PoolMeta>>,
    /// 延迟回收的释放区间 `(reclaim_after_frame, slice)`。
    pending_frees: VecDeque<(u64, PoolSlice)>,
    /// 最近一次被标记为完全清空、待 GPU 端销毁的池 ID。
    retired_pools: Vec<u16>,
    /// 最近一次新创建的物理池 `(pool_id, capacity)`。
    created_pools: Vec<(u16, u64)>,
    pub total_allocated_bytes: u64,
    pub total_capacity_bytes: u64,
    pub peak_capacity_bytes: u64,
    pub alloc_ops: u64,
    pub free_ops: u64,
    pub pools_created_total: u64,
    pub pools_reclaimed_total: u64,
    active_pools: u32,
}

impl MegaPoolAllocator {
    #[must_use]
    pub fn new(align: u64, default_pool_bytes: u64, max_pool_bytes: u64) -> Self {
        let align = align.max(1);
        let safe_max = (max_pool_bytes / align).max(1) * align;
        let safe_default = ((default_pool_bytes.min(safe_max)) / align).max(1) * align;
        Self {
            align,
            default_pool_bytes: safe_default,
            step_cap_bytes: safe_max,
            max_pool_bytes: safe_max,
            pools: Vec::new(),
            pending_frees: VecDeque::new(),
            retired_pools: Vec::new(),
            created_pools: Vec::new(),
            total_allocated_bytes: 0,
            total_capacity_bytes: 0,
            peak_capacity_bytes: 0,
            alloc_ops: 0,
            free_ops: 0,
            pools_created_total: 0,
            pools_reclaimed_total: 0,
            active_pools: 0,
        }
    }

    #[inline]
    #[must_use]
    pub fn align_up(&self, bytes: u64) -> u64 {
        if bytes == 0 {
            return self.align;
        }
        bytes.div_ceil(self.align) * self.align
    }

    #[inline]
    #[must_use]
    pub const fn max_pool_bytes(&self) -> u64 {
        self.max_pool_bytes
    }

    #[inline]
    #[must_use]
    pub const fn default_pool_bytes(&self) -> u64 {
        self.default_pool_bytes
    }

    #[inline]
    #[must_use]
    pub const fn step_cap_bytes(&self) -> u64 {
        self.step_cap_bytes
    }

    #[inline]
    #[must_use]
    pub const fn active_pool_count(&self) -> usize {
        self.active_pools as usize
    }

    /// 跨硬件更新单池安全上限（仅影响后续新建的物理池）。
    pub fn clamp_max_pool_bytes(&mut self, hardware_max: u64) {
        let safe = (hardware_max / self.align).max(1) * self.align;
        self.max_pool_bytes = self.max_pool_bytes.min(safe);
        self.step_cap_bytes = self.step_cap_bytes.min(self.max_pool_bytes);
        self.default_pool_bytes = self.default_pool_bytes.min(self.step_cap_bytes);
    }

    /// 限制常规阶梯开池的目标上限（不影响单次超大块的 `max_pool_bytes` 硬上限）。
    pub fn clamp_step_cap_bytes(&mut self, step_cap: u64) {
        let safe = (step_cap / self.align).max(1) * self.align;
        self.step_cap_bytes = self.step_cap_bytes.min(safe).min(self.max_pool_bytes);
        self.default_pool_bytes = self.default_pool_bytes.min(self.step_cap_bytes);
    }

    #[inline]
    fn has_pool_index(&self, idx: usize) -> bool {
        self.pools.get(idx).is_some_and(Option::is_some)
    }

    #[inline]
    fn pool_best_fit_len(&self, pool_id: u16, aligned: u64) -> Option<u64> {
        let slot = self.pools.get(pool_id as usize)?.as_ref()?;
        if slot.capacity - slot.used_bytes < aligned {
            return None;
        }
        slot.free_by_offset
            .values()
            .copied()
            .filter(|&l| l >= aligned)
            .min()
    }

    fn allocate_in_pool_aligned(&mut self, pool_id: u16, aligned: u64) -> Option<PoolSlice> {
        let pool = self.pools.get_mut(pool_id as usize)?.as_mut()?;
        let slice = pool.allocate(aligned)?;
        self.alloc_ops += 1;
        self.total_allocated_bytes += slice.size;
        Some(slice)
    }

    /// 计算下一次新开物理池的阶梯容量：首池为 `default_pool_bytes`，随后按活跃池数倍增至 `step_cap_bytes`。
    #[inline]
    fn next_pool_capacity(&self, min_required_aligned: u64) -> u64 {
        let shift = self.active_pools.min(16);
        let stepped = self
            .default_pool_bytes
            .saturating_mul(1_u64 << shift)
            .min(self.step_cap_bytes);
        self.align_up(min_required_aligned.max(stepped))
            .min(self.max_pool_bytes)
    }

    /// 分配一段至少 `bytes` 字节的子区间，所有池满时按需创建阶梯新大池，**绝不整池搬迁拷贝已有数据**。
    pub fn allocate(&mut self, bytes: u64) -> PoolSlice {
        let aligned = self.align_up(bytes);
        assert!(
            aligned <= self.max_pool_bytes,
            "单次地形几何分配 {aligned} B 超过硬件安全单池上限 {} B",
            self.max_pool_bytes
        );

        // 优先复用已有池中的 Best-Fit 空闲区间（优先填满较旧/较满的池以促进空池自然腾空）。
        let mut best_choice: Option<(u64, u16)> = None;
        for slot in self.pools.iter().flatten() {
            if let Some(len) = self.pool_best_fit_len(slot.pool_id, aligned)
                && best_choice.is_none_or(|(best_len, _)| len < best_len)
            {
                best_choice = Some((len, slot.pool_id));
            }
        }
        if let Some((_, pool_id)) = best_choice {
            return self
                .allocate_in_pool_aligned(pool_id, aligned)
                .expect("prechecked best-fit pool must allocate");
        }

        // 所有现有池均无法容纳：按阶梯策略新建物理池。
        let new_cap = self.next_pool_capacity(aligned);
        let pool_id = self.spawn_pool_at(None, new_cap);
        self.allocate_in_pool_aligned(pool_id, aligned)
            .expect("newly spawned pool must fit request")
    }

    /// 软亲和分配：优先复用或同步开辟指定 `preferred_pool`，仅在该池已满时才按常规 Best-Fit / 开新池回退。
    pub fn allocate_preferred(&mut self, bytes: u64, preferred_pool: u16) -> PoolSlice {
        let aligned = self.align_up(bytes);
        assert!(
            aligned <= self.max_pool_bytes,
            "单次地形几何分配 {aligned} B 超过硬件安全单池上限 {} B",
            self.max_pool_bytes
        );

        if self.pool_best_fit_len(preferred_pool, aligned).is_some() {
            return self
                .allocate_in_pool_aligned(preferred_pool, aligned)
                .expect("prechecked preferred pool must allocate");
        }
        if !self.has_pool_index(preferred_pool as usize) {
            let new_cap = self.next_pool_capacity(aligned);
            let pool_id = self.spawn_pool_at(Some(preferred_pool), new_cap);
            return self
                .allocate_in_pool_aligned(pool_id, aligned)
                .expect("newly spawned preferred pool must fit");
        }
        self.allocate(bytes)
    }

    fn spawn_pool_at(&mut self, preferred_id: Option<u16>, capacity: u64) -> u16 {
        let pool_id = match preferred_id {
            Some(id) if !self.has_pool_index(id as usize) => {
                let idx = id as usize;
                if self.pools.len() <= idx {
                    self.pools.resize_with(idx + 1, || None);
                }
                id
            }
            _ => match self.pools.iter().position(Option::is_none) {
                Some(idx) => u16::try_from(idx).expect("物理池数量不超过 u16::MAX"),
                None => {
                    let idx = self.pools.len();
                    self.pools.push(None);
                    u16::try_from(idx).expect("物理池数量不超过 u16::MAX")
                }
            },
        };
        self.pools[pool_id as usize] = Some(PoolMeta::new(pool_id, capacity));
        self.active_pools += 1;
        self.total_capacity_bytes += capacity;
        self.peak_capacity_bytes = self.peak_capacity_bytes.max(self.total_capacity_bytes);
        self.pools_created_total += 1;
        self.created_pools.push((pool_id, capacity));
        pool_id
    }

    /// 立即释放区间并合并相邻空闲块；若所在物理池变空且已无其他在途引用则立即回收。
    pub fn free_immediate(&mut self, slice: PoolSlice) {
        self.free_ops += 1;
        let Some(pool) = self
            .pools
            .get_mut(slice.pool_id as usize)
            .and_then(Option::as_mut)
        else {
            debug_assert!(false, "重复或非法释放物理池 {} 区间", slice.pool_id);
            return;
        };
        pool.free(slice);
        self.total_allocated_bytes -= slice.size;
        let now_empty = pool.is_empty();
        if now_empty && !self.has_pending_free_in_pool(slice.pool_id) {
            let cap = self.pools[slice.pool_id as usize]
                .take()
                .expect("pool was just checked Some")
                .capacity;
            self.total_capacity_bytes -= cap;
            self.active_pools -= 1;
            self.pools_reclaimed_total += 1;
            self.retired_pools.push(slice.pool_id);
        }
    }

    /// 将释放区间排入延迟回收队列，确保在途 GPU 渲染帧完成后再复用或释放空池。
    pub fn free_deferred(&mut self, slice: PoolSlice, current_frame: u64, delay_frames: u64) {
        self.pending_frees
            .push_back((current_frame.saturating_add(delay_frames), slice));
    }

    /// 回收所有已过延迟帧阈值的释放区间，并释放因此彻底清空的物理池。
    pub fn reclaim_deferred(&mut self, current_frame: u64) -> usize {
        let mut reclaimed = 0_usize;
        while let Some(&(ready_frame, _)) = self.pending_frees.front() {
            if ready_frame > current_frame {
                break;
            }
            let (_, slice) = self.pending_frees.pop_front().expect("checked front");
            self.free_immediate(slice);
            reclaimed += 1;
        }
        reclaimed
    }

    /// 清空全部物理池与延迟释放队列（切世界 / 退出清理）。
    pub fn clear_all(&mut self) {
        self.pending_frees.clear();
        for (idx, slot) in self.pools.iter_mut().enumerate() {
            if slot.take().is_some() {
                self.retired_pools.push(idx as u16);
                self.pools_reclaimed_total += 1;
            }
        }
        self.created_pools.clear();
        self.total_allocated_bytes = 0;
        self.total_capacity_bytes = 0;
        self.active_pools = 0;
    }

    /// 检查给定池是否仍有未消费的延迟释放引用。
    fn has_pending_free_in_pool(&self, pool_id: u16) -> bool {
        self.pending_frees.iter().any(|(_, s)| s.pool_id == pool_id)
    }

    pub fn take_lifecycle_events(&mut self) -> (Vec<(u16, u64)>, Vec<u16>) {
        (
            std::mem::take(&mut self.created_pools),
            std::mem::take(&mut self.retired_pools),
        )
    }

    /// 返回 O(1) 实时池容量与计数快照（零遍历，安全用于热路径 [`TerrainArenaBridge::refresh_stats`]）。
    #[inline]
    #[must_use]
    pub fn pool_stats(&self) -> PoolAllocatorStats {
        PoolAllocatorStats {
            active_pools: self.active_pools,
            allocated_bytes: self.total_allocated_bytes,
            capacity_bytes: self.total_capacity_bytes,
            peak_capacity_bytes: self.peak_capacity_bytes,
            pending_free_count: self.pending_frees.len() as u32,
            pools_created_total: self.pools_created_total,
            pools_reclaimed_total: self.pools_reclaimed_total,
        }
    }

    /// 按需扫描全部物理池空闲表计算碎片数与最大连续空闲块（仅用于显式诊断或单测，禁止热路径调用）。
    #[must_use]
    pub fn compute_fragmentation_stats(&self) -> PoolFragmentationStats {
        let mut free_fragments = 0_u32;
        let mut largest_free_bytes = 0_u64;
        for pool in self.pools.iter().flatten() {
            free_fragments += pool.free_by_offset.len() as u32;
            largest_free_bytes = largest_free_bytes.max(pool.largest_free_block());
        }
        PoolFragmentationStats {
            free_fragments,
            largest_free_bytes,
        }
    }
}

/// 单类型（顶点/索引）物理池的按需空闲碎片诊断结果。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolFragmentationStats {
    pub free_fragments: u32,
    pub largest_free_bytes: u64,
}

/// 单类型（顶点/索引）物理池 O(1) 实时状态快照。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolAllocatorStats {
    pub active_pools: u32,
    pub allocated_bytes: u64,
    pub capacity_bytes: u64,
    pub peak_capacity_bytes: u64,
    pub pending_free_count: u32,
    pub pools_created_total: u64,
    pub pools_reclaimed_total: u64,
}

/// 整体地形 GPU Arena 快照（顶点池 + 索引池 + 槽位表）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArenaStatsSnapshot {
    pub vertex: PoolAllocatorStats,
    pub index: PoolAllocatorStats,
    pub active_slots: u32,
    pub slot_capacity: u32,
    pub slot_table_bytes: u64,
}

impl ArenaStatsSnapshot {
    #[inline]
    #[must_use]
    pub const fn total_pool_count(&self) -> u32 {
        self.vertex.active_pools + self.index.active_pools
    }

    #[inline]
    #[must_use]
    pub const fn total_capacity_bytes(&self) -> u64 {
        self.vertex.capacity_bytes + self.index.capacity_bytes + self.slot_table_bytes
    }

    #[inline]
    #[must_use]
    pub const fn total_allocated_bytes(&self) -> u64 {
        self.vertex.allocated_bytes + self.index.allocated_bytes
    }
}

/// 渲染世界单帧共享的轻量地形帧参数（48 B uniform：浮动原点锚点 + 重基准补偿向量）。
#[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
#[repr(C)]
pub struct TerrainFrameUniform {
    /// 当帧浮动原点重基准平移量（米）：`previous_world_position = world_position + rebase_shift`。
    /// 非重基准帧恒为 `Vec4::ZERO`。
    pub rebase_shift: Vec4,
    /// 当前浮动原点区块坐标低 32 位 `xyz`（`w = 0`）。
    pub anchor_lo: UVec4,
    /// 当前浮动原点区块坐标高 32 位 `xyz`（`w = 0`）。
    pub anchor_hi: IVec4,
}

impl TerrainFrameUniform {
    #[inline]
    #[must_use]
    pub const fn from_anchor_and_shift(anchor: ChunkCoord, rebase_shift: Vec3) -> Self {
        let (anchor_lo, anchor_hi) = TerrainSlotGpu::split_i64_coord(anchor);
        Self {
            rebase_shift: Vec4::new(rebase_shift.x, rebase_shift.y, rebase_shift.z, 0.0),
            anchor_lo,
            anchor_hi,
        }
    }
}

/// 槽位分配器（稳定 `u32` 槽位索引，延迟回收防飞行中 GPU 帧覆写，与 GPU `TerrainSlotGpu` 缓冲一一对应）。
#[derive(Debug)]
pub struct SlotAllocator {
    free_list: Vec<u32>,
    pending_frees: VecDeque<(u64, u32)>,
    high_water: u32,
    active_count: u32,
    dirty_slots: Vec<(u32, TerrainSlotGpu)>,
}

impl Default for SlotAllocator {
    fn default() -> Self {
        Self::new()
    }
}

impl SlotAllocator {
    #[must_use]
    pub fn new() -> Self {
        Self {
            free_list: Vec::new(),
            pending_frees: VecDeque::new(),
            high_water: 0,
            active_count: 0,
            dirty_slots: Vec::new(),
        }
    }

    #[inline]
    #[must_use]
    pub const fn active_count(&self) -> u32 {
        self.active_count
    }

    #[inline]
    #[must_use]
    pub const fn high_water(&self) -> u32 {
        self.high_water
    }

    #[inline]
    #[must_use]
    pub fn pending_free_count(&self) -> usize {
        self.pending_frees.len()
    }

    pub fn alloc(&mut self, value: TerrainSlotGpu) -> u32 {
        let slot = match self.free_list.pop() {
            Some(id) => id,
            None => {
                let id = self.high_water;
                self.high_water = self.high_water.checked_add(1).expect("槽位数量超出 u32");
                id
            }
        };
        self.active_count += 1;
        self.dirty_slots.push((slot, value));
        slot
    }

    pub fn update(&mut self, slot: u32, value: TerrainSlotGpu) {
        debug_assert!(slot < self.high_water);
        self.dirty_slots.push((slot, value));
    }

    /// 当前快照立即撤销可见性。旧帧的命令先于本帧写入提交，ID 与几何区间仍延迟复用。
    pub fn free_deferred(&mut self, slot: u32, current_frame: u64, delay_frames: u64) {
        debug_assert!(slot < self.high_water);
        debug_assert!(self.active_count > 0);
        self.active_count -= 1;
        self.dirty_slots.push((slot, TerrainSlotGpu::default()));
        self.pending_frees
            .push_back((current_frame.saturating_add(delay_frames), slot));
    }

    /// 回收已过延迟帧阈值的槽位 ID。
    pub fn reclaim_deferred(&mut self, current_frame: u64) -> usize {
        let mut reclaimed = 0_usize;
        while let Some(&(ready_frame, _)) = self.pending_frees.front() {
            if ready_frame > current_frame {
                break;
            }
            let (_, slot) = self.pending_frees.pop_front().expect("checked front");
            self.free_list.push(slot);
            reclaimed += 1;
        }
        reclaimed
    }

    pub fn clear(&mut self) {
        self.free_list.clear();
        self.pending_frees.clear();
        self.high_water = 0;
        self.active_count = 0;
        self.dirty_slots.clear();
    }

    pub fn take_dirty(&mut self) -> Vec<(u32, TerrainSlotGpu)> {
        std::mem::take(&mut self.dirty_slots)
    }
}

/// 待上传至 GPU 物理大池的一条局部字节写入指令。
#[derive(Clone, Debug)]
pub struct PendingBufferWrite {
    pub pool_id: u16,
    pub offset: u64,
    pub data: Vec<u8>,
}

/// 计算槽位表 GPU 缓冲的实际 2 次幂容量（`refresh_stats` 与 `ensure_slot_buffer` 共用单一权威来源）。
#[inline]
#[must_use]
pub const fn slot_table_capacity(needed_slots: usize) -> usize {
    let min_cap = if needed_slots > INITIAL_SLOT_CAPACITY {
        needed_slots
    } else {
        INITIAL_SLOT_CAPACITY
    };
    min_cap.next_power_of_two()
}

/// 在 `ExtractSchedule` 同步窗口内从共享桥一次性提取的单帧不可变增量快照。
///
/// 渲染世界 `PrepareMeshes` 仅消费本资源而不触碰 `SharedTerrainArena` 互斥锁，
/// 彻底避免流水线渲染下主世界 `N+1` 帧并发执行的 `rebase` / `clear_all` / 水位污染渲染帧 `N`。
#[derive(Resource, Default, Debug)]
pub struct ExtractedArenaDelta {
    pub clear_requested: bool,
    pub vertex_created: Vec<(u16, u64)>,
    pub vertex_retired: Vec<u16>,
    pub index_created: Vec<(u16, u64)>,
    pub index_retired: Vec<u16>,
    pub vertex_writes: Vec<PendingBufferWrite>,
    pub index_writes: Vec<PendingBufferWrite>,
    pub dirty_slots: Vec<(u32, TerrainSlotGpu)>,
    pub needed_slots: usize,
    pub anchor: ChunkCoord,
    pub rebase_shift: Vec3,
    pub stats: ArenaStatsSnapshot,
    /// 本帧主世界调用 `upload_chunk` 新上传的唯一区块数（不跨帧累加）。
    pub added_chunks_this_frame: u32,
    /// 本帧主世界调用 `free_chunk` 释放的唯一区块数（不按顶点/索引/槽位重复计算，不跨帧累加）。
    pub freed_chunks_this_frame: u32,
}

/// 主世界与渲染世界共享的 Arena 分配与增量上传桥接状态。
///
/// 全部几何字节与增量事件在主世界写入本桥，并在 `ExtractSchedule` 同步窗口一次性提取为
/// [`ExtractedArenaDelta`] 供渲染世界 `PrepareMeshes` 消费，零 `Assets<Mesh>` 拷贝、零 `MeshAllocator` Slab 搬迁。
#[derive(Debug)]
pub struct TerrainArenaBridge {
    pub vertex_alloc: MegaPoolAllocator,
    pub index_alloc: MegaPoolAllocator,
    pub slots: SlotAllocator,
    pub current_frame: u64,
    pub vertex_writes: Vec<PendingBufferWrite>,
    pub index_writes: Vec<PendingBufferWrite>,
    /// 当前浮动原点区块坐标（O(1) 重基准时仅更新本字段与 [`pending_rebase_shift`]）。
    pub anchor: ChunkCoord,
    /// 本帧累计的浮动原点重基准偏移（米），供 Prepass 还原上一帧世界坐标消除 TAA 拖影。
    pub pending_rebase_shift: Vec3,
    /// 本帧累计调用 `upload_chunk` 的唯一区块数（提取快照时清零）。
    pub added_chunks_this_frame: u32,
    /// 本帧累计调用 `free_chunk` 的唯一区块数（提取快照时清零）。
    pub freed_chunks_this_frame: u32,
    pub clear_requested: bool,
    pub last_stats: ArenaStatsSnapshot,
}

impl Default for TerrainArenaBridge {
    fn default() -> Self {
        Self::new(DEFAULT_POOL_BYTES, DEFAULT_MAX_POOL_BYTES)
    }
}

impl TerrainArenaBridge {
    #[must_use]
    pub fn new(default_pool_bytes: u64, max_pool_bytes: u64) -> Self {
        let safe_max = max_pool_bytes.min(DEFAULT_MAX_POOL_BYTES);
        let safe_default = default_pool_bytes.min(safe_max);
        let index_default = safe_default
            .saturating_mul(INDEX_POOL_SCALE_NUM)
            .div_ceil(INDEX_POOL_SCALE_DEN)
            .max(INDEX_POOL_ALIGN_BYTES);
        let index_step_cap = safe_max
            .saturating_mul(INDEX_POOL_SCALE_NUM)
            .div_ceil(INDEX_POOL_SCALE_DEN)
            .max(index_default)
            .min(safe_max);
        let mut index_alloc =
            MegaPoolAllocator::new(INDEX_POOL_ALIGN_BYTES, index_default, safe_max);
        index_alloc.clamp_step_cap_bytes(index_step_cap);
        Self {
            vertex_alloc: MegaPoolAllocator::new(VERTEX_POOL_ALIGN_BYTES, safe_default, safe_max),
            index_alloc,
            slots: SlotAllocator::new(),
            current_frame: 0,
            vertex_writes: Vec::new(),
            index_writes: Vec::new(),
            anchor: ChunkCoord::default(),
            pending_rebase_shift: Vec3::ZERO,
            added_chunks_this_frame: 0,
            freed_chunks_this_frame: 0,
            clear_requested: false,
            last_stats: ArenaStatsSnapshot::default(),
        }
    }

    /// O(1) 记录本帧发生的浮动原点重基准：仅更新权威锚点与 TAA 重基准平移补偿向量。
    #[inline]
    pub fn record_rebase(&mut self, next_anchor: ChunkCoord, shift: Vec3) {
        self.anchor = next_anchor;
        self.pending_rebase_shift += shift;
    }

    /// 同步当前活动浮动原点锚点（不累计重基准运动矢量，用于初始大坐标落点或切世界同步）。
    #[inline]
    pub fn set_anchor(&mut self, anchor: ChunkCoord) {
        self.anchor = anchor;
    }

    /// 累加主世界本帧发生的浮动原点重基准平移量（米）。
    #[inline]
    pub fn record_rebase_shift(&mut self, shift: Vec3) {
        self.pending_rebase_shift += shift;
    }

    /// 按 GPU 实际能力收缩物理池上限（无头单元测试可跳过）。
    ///
    /// - 顶点池绑定为 `StorageBuffer`，受 `max_storage_binding_size` 与 `max_buffer_size` 双重钳制；
    /// - 索引池仅使用 `BufferUsages::INDEX`，受 `max_buffer_size` 钳制（不被 storage binding 上限锁死），
    ///   同时其常规阶梯开池上限按 `0.75×` 跟随顶点池单池上限，保持顶/索配对池同步填满。
    pub fn apply_hardware_limits(&mut self, max_storage_binding_size: u64, max_buffer_size: u64) {
        let vertex_safe = max_storage_binding_size
            .min(max_buffer_size)
            .min(DEFAULT_MAX_POOL_BYTES);
        let index_safe = max_buffer_size.min(DEFAULT_MAX_POOL_BYTES);
        self.vertex_alloc.clamp_max_pool_bytes(vertex_safe);
        self.index_alloc.clamp_max_pool_bytes(index_safe);
        let vertex_cap = self.vertex_alloc.max_pool_bytes();
        let index_step_cap = vertex_cap
            .saturating_mul(INDEX_POOL_SCALE_NUM)
            .div_ceil(INDEX_POOL_SCALE_DEN)
            .max(INDEX_POOL_ALIGN_BYTES)
            .min(self.index_alloc.max_pool_bytes());
        self.index_alloc.clamp_step_cap_bytes(index_step_cap);
    }

    fn first_common_free_pool_id(&self) -> Option<u16> {
        let max_len = self
            .vertex_alloc
            .pools
            .len()
            .max(self.index_alloc.pools.len());
        for idx in 0..max_len {
            if !self.vertex_alloc.has_pool_index(idx) && !self.index_alloc.has_pool_index(idx) {
                return u16::try_from(idx).ok();
            }
        }
        u16::try_from(max_len).ok()
    }

    /// 亲和配对分配：优先落入同号对角池 `(p, p)`，彻底消除顶点池 × 索引池笛卡尔交叉桶。
    fn allocate_paired(&mut self, vertex_bytes: u64, index_bytes: u64) -> (PoolSlice, PoolSlice) {
        let v_aligned = self.vertex_alloc.align_up(vertex_bytes);
        let i_aligned = self.index_alloc.align_up(index_bytes);
        assert!(
            v_aligned <= self.vertex_alloc.max_pool_bytes(),
            "单次地形顶点分配 {v_aligned} B 超过硬件安全单池上限 {} B",
            self.vertex_alloc.max_pool_bytes()
        );
        assert!(
            i_aligned <= self.index_alloc.max_pool_bytes(),
            "单次地形索引分配 {i_aligned} B 超过硬件安全单池上限 {} B",
            self.index_alloc.max_pool_bytes()
        );

        // 1. 优先在已存在的同号对角池 `(p, p)` 中执行联合 Best-Fit。
        let shared_len = self
            .vertex_alloc
            .pools
            .len()
            .min(self.index_alloc.pools.len());
        let mut best_pair: Option<(u64, u16)> = None;
        for p in 0..shared_len {
            let pool_id = p as u16;
            if let Some(v_fit) = self.vertex_alloc.pool_best_fit_len(pool_id, v_aligned)
                && let Some(i_fit) = self.index_alloc.pool_best_fit_len(pool_id, i_aligned)
            {
                let score = v_fit.saturating_add(i_fit);
                if best_pair.is_none_or(|(best_score, _)| score < best_score) {
                    best_pair = Some((score, pool_id));
                }
            }
        }
        if let Some((_, pool_id)) = best_pair {
            let v_slice = self
                .vertex_alloc
                .allocate_in_pool_aligned(pool_id, v_aligned)
                .expect("prechecked vertex pool must allocate");
            let i_slice = self
                .index_alloc
                .allocate_in_pool_aligned(pool_id, i_aligned)
                .expect("prechecked index pool must allocate");
            return (v_slice, i_slice);
        }

        // 2. 若一侧已有池 p 可容纳而另一侧同号槽尚空，优先补齐同号配对池 `(p, p)`。
        let max_existing = self
            .vertex_alloc
            .pools
            .len()
            .max(self.index_alloc.pools.len());
        for p in 0..max_existing {
            let pool_id = p as u16;
            let v_has = self.vertex_alloc.has_pool_index(p);
            let i_has = self.index_alloc.has_pool_index(p);
            if v_has
                && !i_has
                && self
                    .vertex_alloc
                    .pool_best_fit_len(pool_id, v_aligned)
                    .is_some()
            {
                let v_slice = self
                    .vertex_alloc
                    .allocate_in_pool_aligned(pool_id, v_aligned)
                    .expect("prechecked vertex pool must allocate");
                let i_slice = self.index_alloc.allocate_preferred(i_aligned, pool_id);
                return (v_slice, i_slice);
            }
            if i_has
                && !v_has
                && self
                    .index_alloc
                    .pool_best_fit_len(pool_id, i_aligned)
                    .is_some()
            {
                let i_slice = self
                    .index_alloc
                    .allocate_in_pool_aligned(pool_id, i_aligned)
                    .expect("prechecked index pool must allocate");
                let v_slice = self.vertex_alloc.allocate_preferred(v_aligned, pool_id);
                return (v_slice, i_slice);
            }
        }

        // 3. 在双方共同首个空闲池 ID 处同步阶梯开辟新对角池 `(p, p)`。
        if let Some(new_id) = self.first_common_free_pool_id() {
            let v_cap = self.vertex_alloc.next_pool_capacity(v_aligned);
            let i_cap = self.index_alloc.next_pool_capacity(i_aligned);
            let vid = self.vertex_alloc.spawn_pool_at(Some(new_id), v_cap);
            let iid = self.index_alloc.spawn_pool_at(Some(new_id), i_cap);
            debug_assert_eq!(vid, new_id);
            debug_assert_eq!(iid, new_id);
            let v_slice = self
                .vertex_alloc
                .allocate_in_pool_aligned(vid, v_aligned)
                .expect("newly spawned vertex pool must fit");
            let i_slice = self
                .index_alloc
                .allocate_in_pool_aligned(iid, i_aligned)
                .expect("newly spawned index pool must fit");
            return (v_slice, i_slice);
        }

        // 4. 极端回退（仅池 ID 空间耗尽时）：独立 Best-Fit + 软亲和。
        let v_slice = self.vertex_alloc.allocate(v_aligned);
        let i_slice = self
            .index_alloc
            .allocate_preferred(i_aligned, v_slice.pool_id);
        (v_slice, i_slice)
    }

    /// 上传一段 packed 顶点（16 B × N）与索引（`u16` 或 `u32`）并分配槽位。
    #[expect(
        clippy::too_many_arguments,
        reason = "地形区块入池需要顶点字节、索引字节、索引格式、L0 整数坐标、局部 AABB 与阴影标志"
    )]
    pub fn upload_chunk(
        &mut self,
        vertex_bytes: Vec<u8>,
        mut index_bytes: Vec<u8>,
        vertex_count: u32,
        index_count: u32,
        index_is_u32: bool,
        l0_coord: ChunkCoord,
        local_aabb_min: Vec3,
        local_aabb_max: Vec3,
        lod_level: u8,
        casts_shadow: bool,
    ) -> (u32, GeometryAllocation, TerrainSlotGpu) {
        debug_assert_eq!(vertex_bytes.len() % 4, 0, "顶点字节长度必须满足 4 B 对齐");
        // 确保写入 GPU 的索引载荷长度严格满足 wgpu COPY_BUFFER_ALIGNMENT (4 B)。
        let padded_idx_len = index_bytes.len().next_multiple_of(4);
        if index_bytes.len() < padded_idx_len {
            index_bytes.resize(padded_idx_len, 0);
        }
        let (vertex_slice, index_slice) =
            self.allocate_paired(vertex_bytes.len() as u64, index_bytes.len() as u64);
        let alloc = GeometryAllocation {
            vertex: vertex_slice,
            index: index_slice,
            vertex_count,
            index_count,
            index_is_u32,
        };
        let slot_data = TerrainSlotGpu::new_active(
            l0_coord,
            local_aabb_min,
            local_aabb_max,
            lod_level,
            vertex_slice.pool_id,
            index_slice.pool_id,
            alloc.first_vertex(),
            alloc.first_index(),
            index_count,
            index_is_u32,
            casts_shadow,
        );
        let slot_id = self.slots.alloc(slot_data);
        self.vertex_writes.push(PendingBufferWrite {
            pool_id: vertex_slice.pool_id,
            offset: vertex_slice.offset,
            data: vertex_bytes,
        });
        self.index_writes.push(PendingBufferWrite {
            pool_id: index_slice.pool_id,
            offset: index_slice.offset,
            data: index_bytes,
        });
        self.added_chunks_this_frame = self.added_chunks_this_frame.saturating_add(1);
        self.refresh_stats();
        (slot_id, alloc, slot_data)
    }

    /// 原位更新槽位元数据（如隐藏/恢复可见、浮动原点平移、切换阴影投射）。
    pub fn update_slot(&mut self, slot_id: u32, slot_data: TerrainSlotGpu) {
        self.slots.update(slot_id, slot_data);
    }

    /// 释放一个槽位及其几何空间（槽位 ID 与显存区间均延迟回收，防止飞行中 GPU 帧读脏数据）。
    pub fn free_chunk(&mut self, slot_id: u32, alloc: GeometryAllocation) {
        self.slots
            .free_deferred(slot_id, self.current_frame, FREE_RECLAIM_DELAY_FRAMES);
        self.vertex_alloc.free_deferred(
            alloc.vertex,
            self.current_frame,
            FREE_RECLAIM_DELAY_FRAMES,
        );
        self.index_alloc
            .free_deferred(alloc.index, self.current_frame, FREE_RECLAIM_DELAY_FRAMES);
        self.freed_chunks_this_frame = self.freed_chunks_this_frame.saturating_add(1);
        self.refresh_stats();
    }

    /// 切世界/退出时一次性清空所有槽位与物理池。
    pub fn clear_all(&mut self) {
        self.slots.clear();
        self.vertex_writes.clear();
        self.index_writes.clear();
        self.anchor = ChunkCoord::default();
        self.pending_rebase_shift = Vec3::ZERO;
        self.added_chunks_this_frame = 0;
        self.freed_chunks_this_frame = 0;
        self.vertex_alloc.clear_all();
        self.index_alloc.clear_all();
        self.clear_requested = true;
        self.refresh_stats();
    }

    /// 在 `ExtractSchedule` 同步窗口一次性提取本帧增量与水位快照，再推进延迟回收队列。
    pub fn drain_frame_delta(&mut self) -> ExtractedArenaDelta {
        self.refresh_stats();
        let (vertex_created, vertex_retired) = self.vertex_alloc.take_lifecycle_events();
        let (index_created, index_retired) = self.index_alloc.take_lifecycle_events();
        let delta = ExtractedArenaDelta {
            clear_requested: std::mem::take(&mut self.clear_requested),
            vertex_created,
            vertex_retired,
            index_created,
            index_retired,
            vertex_writes: std::mem::take(&mut self.vertex_writes),
            index_writes: std::mem::take(&mut self.index_writes),
            dirty_slots: self.slots.take_dirty(),
            needed_slots: self.slots.high_water() as usize,
            anchor: self.anchor,
            rebase_shift: std::mem::take(&mut self.pending_rebase_shift),
            stats: self.last_stats,
            added_chunks_this_frame: std::mem::take(&mut self.added_chunks_this_frame),
            freed_chunks_this_frame: std::mem::take(&mut self.freed_chunks_this_frame),
        };
        // 快照完成后再推进延迟回收：到期回收的空槽与空池将在下一帧提取周期同步至 GPU。
        self.advance_frame_and_reclaim();
        delta
    }

    /// 推进渲染帧序号并回收过期的延迟释放块与槽位 ID。
    pub fn advance_frame_and_reclaim(&mut self) {
        self.current_frame = self.current_frame.wrapping_add(1);
        self.slots.reclaim_deferred(self.current_frame);
        self.vertex_alloc.reclaim_deferred(self.current_frame);
        self.index_alloc.reclaim_deferred(self.current_frame);
        self.refresh_stats();
    }

    pub fn refresh_stats(&mut self) {
        let slot_stride = TerrainSlotGpu::min_size().get();
        let slot_cap = slot_table_capacity(self.slots.high_water() as usize) as u32;
        self.last_stats = ArenaStatsSnapshot {
            vertex: self.vertex_alloc.pool_stats(),
            index: self.index_alloc.pool_stats(),
            active_slots: self.slots.active_count(),
            slot_capacity: slot_cap,
            slot_table_bytes: slot_cap as u64 * slot_stride,
        };
    }

    /// 仅计算当前活跃及延迟回收中几何占用的精确已分配字节数。
    #[inline]
    #[must_use]
    pub const fn allocated_geom_bytes(&self) -> usize {
        (self.vertex_alloc.total_allocated_bytes + self.index_alloc.total_allocated_bytes) as usize
    }
}

/// 渲染世界回传给主世界的单帧 Hi-Z 2-bit 可见性反馈快照。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HiZVisibilityFeedback {
    pub world_epoch: u64,
    pub frame_seq: u64,
    pub words: Vec<u32>,
}

/// 渲染世界与主世界之间的 Hi-Z 可见性反馈邮箱（仅保留最新一帧有效快照，世界重置时立刻清零并阻断过期纪元）。
#[derive(Debug, Default)]
pub struct HiZVisibilityMailbox {
    latest: Option<HiZVisibilityFeedback>,
    min_world_epoch: u64,
}

/// 主世界与渲染世界共享的 Arena 桥接句柄与 Hi-Z 可见性反馈邮箱。
#[derive(Resource, Clone)]
pub struct SharedTerrainArena(
    pub Arc<Mutex<TerrainArenaBridge>>,
    Arc<Mutex<HiZVisibilityMailbox>>,
);

impl Default for SharedTerrainArena {
    fn default() -> Self {
        Self(
            Arc::new(Mutex::new(TerrainArenaBridge::default())),
            Arc::new(Mutex::new(HiZVisibilityMailbox::default())),
        )
    }
}

impl SharedTerrainArena {
    #[inline]
    pub fn with_bridge<R>(&self, f: impl FnOnce(&mut TerrainArenaBridge) -> R) -> R {
        let mut guard = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        f(&mut guard)
    }

    #[inline]
    #[must_use]
    pub fn stats_snapshot(&self) -> ArenaStatsSnapshot {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .last_stats
    }

    /// 渲染线程发布一帧完整的两阶段 Hi-Z 2-bit 可见性回读快照（仅保留最新一帧并拒绝过期纪元）。
    pub fn publish_hiz_visibility_feedback(
        &self,
        world_epoch: u64,
        frame_seq: u64,
        words: Vec<u32>,
    ) {
        if frame_seq == 0 {
            return;
        }
        let mut guard = self
            .1
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if world_epoch < guard.min_world_epoch {
            return;
        }
        if let Some(cur) = guard.latest.as_ref()
            && (cur.world_epoch > world_epoch
                || (cur.world_epoch == world_epoch && cur.frame_seq >= frame_seq))
        {
            return;
        }
        guard.latest = Some(HiZVisibilityFeedback {
            world_epoch,
            frame_seq,
            words,
        });
    }

    /// 主线程拉取当前纪元下比 `min_frame_seq_exclusive` 更新的最新 Hi-Z 可见性快照。
    #[must_use]
    pub fn take_hiz_visibility_feedback(
        &self,
        expected_world_epoch: u64,
        min_frame_seq_exclusive: u64,
    ) -> Option<HiZVisibilityFeedback> {
        let mut guard = self
            .1
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let fb = guard.latest.as_ref()?;
        if fb.world_epoch < expected_world_epoch || fb.world_epoch < guard.min_world_epoch {
            guard.latest = None;
            return None;
        }
        if fb.world_epoch != expected_world_epoch {
            return None;
        }
        if fb.frame_seq <= min_frame_seq_exclusive {
            guard.latest = None;
            return None;
        }
        guard.latest.take()
    }

    /// 世界重置或 `clear_all` 时立即清空邮箱并提升最小有效世界纪元，彻底丢弃旧世界滞留快照。
    pub fn reset_hiz_visibility_feedback(&self, next_world_epoch: u64) {
        let mut guard = self
            .1
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.latest = None;
        guard.min_world_epoch = guard.min_world_epoch.max(next_world_epoch);
    }

    /// 查询给定 `world_epoch` 是否尚未被世界重置淘汰。
    #[must_use]
    pub fn is_hiz_world_epoch_current(&self, world_epoch: u64) -> bool {
        let guard = self
            .1
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        world_epoch >= guard.min_world_epoch
    }
}

/// 渲染世界持有的 GPU 物理大池缓冲集合。
#[derive(Resource, Default)]
pub struct TerrainGpuPools {
    pub vertex_buffers: Vec<Option<Buffer>>,
    pub index_buffers: Vec<Option<Buffer>>,
    pub slot_buffer: Option<Buffer>,
    pub frame_uniform_buffer: Option<Buffer>,
    pub slot_capacity: usize,
    /// CPU 侧槽位表镜像：槽位表扩容新建 GPU 缓冲时一次性重传全部存活槽位，避免旧区块坐标归零丢失。
    pub slots_shadow: Vec<TerrainSlotGpu>,
    /// 按 (pool_ids, flags & FLAG_INDEX_U32) 排序，值为该桶可绘制槽位数（含视锥外）。
    pub(crate) draw_buckets: BTreeMap<(u32, u32), u32>,
    pub limits_applied: bool,
    pub bind_group_generation: u64,
    pub last_upload_bytes: u64,
    pub last_upload_ns: u64,
    /// 最近一次已完成 `queue.write_buffer` 提交的真实 GPU 就绪状态（不含尚未上传的主世界待提交项）。
    pub uploaded_active_slots: u32,
    pub uploaded_geom_bytes: u64,
    pub uploaded_pool_count: u32,
    pub uploaded_capacity_bytes: u64,
    pub uploaded_added_chunks: u32,
    pub uploaded_freed_chunks: u32,
    pub(crate) last_frame_uniform: Option<TerrainFrameUniform>,
}

/// 将连续切片中的每个 [`TerrainSlotGpu`] 按严格 96 B 步长顺序编码为单一连续字节流。
fn encode_slots_contiguous(slots: &[TerrainSlotGpu]) -> Vec<u8> {
    let stride = TerrainSlotGpu::min_size().get() as usize;
    let mut out = Vec::with_capacity(slots.len() * stride);
    let mut enc =
        bevy::render::render_resource::encase::StorageBuffer::new(Vec::with_capacity(stride));
    for slot in slots {
        enc.as_mut().clear();
        enc.write(slot)
            .expect("TerrainSlotGpu ShaderType encoding should never fail");
        out.extend_from_slice(enc.as_ref());
    }
    debug_assert_eq!(out.len(), slots.len() * stride);
    out
}

/// 将本帧脏槽位合入 CPU 镜像，并返回当前需要保留的最小槽位长度。
fn apply_dirty_slots_to_shadow(
    shadow: &mut Vec<TerrainSlotGpu>,
    buckets: &mut BTreeMap<(u32, u32), u32>,
    dirty_slots: &[(u32, TerrainSlotGpu)],
    needed_slots: usize,
) -> usize {
    let mut required = needed_slots;
    for &(slot_id, _) in dirty_slots {
        required = required.max(slot_id as usize + 1);
    }
    if shadow.len() < required {
        shadow.resize(required, TerrainSlotGpu::default());
    }
    // 同帧可连续隐藏、恢复或替换同一槽位，严格按 GPU 写入顺序合并。
    let key = |s: TerrainSlotGpu| {
        (s.is_active() && s.index_count != 0)
            .then_some((s.pool_ids, s.flags & TerrainSlotGpu::FLAG_INDEX_U32))
    };
    for &(slot_id, data) in dirty_slots {
        let old = std::mem::replace(&mut shadow[slot_id as usize], data);
        let (before, after) = (key(old), key(data));
        if before == after {
            continue;
        }
        if let Some(k) = before {
            let count = buckets.get_mut(&k).expect("活跃槽位已有绘制桶");
            *count -= 1;
            if *count == 0 {
                buckets.remove(&k);
            }
        }
        if let Some(k) = after {
            *buckets.entry(k).or_default() += 1;
        }
    }
    required
}

impl TerrainGpuPools {
    fn ensure_frame_uniform_buffer(&mut self, device: &RenderDevice) {
        if self.frame_uniform_buffer.is_some() {
            return;
        }
        let size = TerrainFrameUniform::min_size().get();
        let buffer = device.create_buffer(&BufferDescriptor {
            label: Some("verdantor_terrain_frame_uniform"),
            size,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.frame_uniform_buffer = Some(buffer);
        self.last_frame_uniform = None;
        self.bind_group_generation = self.bind_group_generation.wrapping_add(1);
    }

    fn ensure_slot_buffer(&mut self, device: &RenderDevice, needed_slots: usize) -> bool {
        let target = slot_table_capacity(needed_slots);
        if self.slot_buffer.is_some() && target <= self.slot_capacity {
            return false;
        }
        let stride = TerrainSlotGpu::min_size().get();
        let buffer = device.create_buffer(&BufferDescriptor {
            label: Some("verdantor_terrain_slot_table"),
            size: target as u64 * stride,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.slot_buffer = Some(buffer);
        self.slot_capacity = target;
        self.bind_group_generation = self.bind_group_generation.wrapping_add(1);
        true
    }

    /// 仅消费 `ExtractSchedule` 提取的本帧快照 [`ExtractedArenaDelta`]，避免并发访问主世界共享桥。
    pub fn sync_from_delta(
        &mut self,
        device: &RenderDevice,
        queue: &RenderQueue,
        delta: &mut ExtractedArenaDelta,
    ) {
        let start = std::time::Instant::now();
        self.ensure_frame_uniform_buffer(device);

        if delta.clear_requested {
            delta.clear_requested = false;
            self.vertex_buffers.clear();
            self.index_buffers.clear();
            self.slot_buffer = None;
            self.slot_capacity = 0;
            self.slots_shadow.clear();
            self.draw_buckets.clear();
            self.bind_group_generation = self.bind_group_generation.wrapping_add(1);
        }

        for pool_id in delta.vertex_retired.drain(..) {
            if let Some(slot) = self.vertex_buffers.get_mut(pool_id as usize)
                && slot.take().is_some()
            {
                self.bind_group_generation = self.bind_group_generation.wrapping_add(1);
            }
        }
        for pool_id in delta.index_retired.drain(..) {
            if let Some(slot) = self.index_buffers.get_mut(pool_id as usize)
                && slot.take().is_some()
            {
                self.bind_group_generation = self.bind_group_generation.wrapping_add(1);
            }
        }

        for (pool_id, capacity) in delta.vertex_created.drain(..) {
            let idx = pool_id as usize;
            if self.vertex_buffers.len() <= idx {
                self.vertex_buffers.resize_with(idx + 1, || None);
            }
            self.vertex_buffers[idx] = Some(device.create_buffer(&BufferDescriptor {
                label: Some(&format!("verdantor_terrain_vertex_pool_{pool_id}")),
                size: capacity,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.bind_group_generation = self.bind_group_generation.wrapping_add(1);
        }
        for (pool_id, capacity) in delta.index_created.drain(..) {
            let idx = pool_id as usize;
            if self.index_buffers.len() <= idx {
                self.index_buffers.resize_with(idx + 1, || None);
            }
            self.index_buffers[idx] = Some(device.create_buffer(&BufferDescriptor {
                label: Some(&format!("verdantor_terrain_index_pool_{pool_id}")),
                size: capacity,
                usage: BufferUsages::INDEX | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.bind_group_generation = self.bind_group_generation.wrapping_add(1);
        }

        let mut uploaded = 0_u64;
        for w in delta.vertex_writes.drain(..) {
            if let Some(buf) = self
                .vertex_buffers
                .get(w.pool_id as usize)
                .and_then(Option::as_ref)
            {
                queue.write_buffer(buf, w.offset, &w.data);
                uploaded += w.data.len() as u64;
            }
        }
        for w in delta.index_writes.drain(..) {
            if let Some(buf) = self
                .index_buffers
                .get(w.pool_id as usize)
                .and_then(Option::as_ref)
            {
                queue.write_buffer(buf, w.offset, &w.data);
                uploaded += w.data.len() as u64;
            }
        }

        let rebase_shift = std::mem::take(&mut delta.rebase_shift);
        let frame_uniform = TerrainFrameUniform::from_anchor_and_shift(delta.anchor, rebase_shift);
        if self.last_frame_uniform != Some(frame_uniform)
            && let Some(frame_buf) = self.frame_uniform_buffer.as_ref()
        {
            let mut enc = bevy::render::render_resource::encase::UniformBuffer::new(
                Vec::with_capacity(TerrainFrameUniform::min_size().get() as usize),
            );
            let _ = enc.write(&frame_uniform);
            queue.write_buffer(frame_buf, 0, enc.as_ref());
            uploaded += enc.as_ref().len() as u64;
            self.last_frame_uniform = Some(frame_uniform);
        }

        let dirty_slots = std::mem::take(&mut delta.dirty_slots);
        let needed_slots = delta.needed_slots;
        if !dirty_slots.is_empty() || self.slot_buffer.is_none() {
            let live_len = apply_dirty_slots_to_shadow(
                &mut self.slots_shadow,
                &mut self.draw_buckets,
                &dirty_slots,
                needed_slots,
            );
            let recreated = self.ensure_slot_buffer(device, live_len);
            let stride = TerrainSlotGpu::min_size().get();
            if let Some(slot_buf) = self.slot_buffer.as_ref() {
                if recreated {
                    // 新建或扩容后的槽位表按严格 96 B 步长一次性写入全部存活槽位镜像，保留旧区块数据。
                    if live_len > 0 {
                        let bytes = encode_slots_contiguous(&self.slots_shadow[..live_len]);
                        queue.write_buffer(slot_buf, 0, &bytes);
                        uploaded += bytes.len() as u64;
                    }
                } else {
                    let mut enc = bevy::render::render_resource::encase::StorageBuffer::new(
                        Vec::with_capacity(stride as usize),
                    );
                    for (slot_id, data) in dirty_slots {
                        enc.as_mut().clear();
                        let _ = enc.write(&data);
                        let bytes = enc.as_ref();
                        queue.write_buffer(slot_buf, slot_id as u64 * stride, bytes);
                        uploaded += bytes.len() as u64;
                    }
                }
            }
        }

        // 记录对应本帧快照已完成 queue.write_buffer 提交的真实 GPU 水位与精确缓冲容量。
        let slot_stride = TerrainSlotGpu::min_size().get();
        let actual_slot_bytes = self.slot_capacity as u64 * slot_stride;
        self.uploaded_active_slots = delta.stats.active_slots;
        self.uploaded_geom_bytes = delta.stats.total_allocated_bytes();
        self.uploaded_pool_count = delta.stats.total_pool_count();
        self.uploaded_capacity_bytes = delta.stats.vertex.capacity_bytes
            + delta.stats.index.capacity_bytes
            + actual_slot_bytes;
        self.uploaded_added_chunks = std::mem::take(&mut delta.added_chunks_this_frame);
        self.uploaded_freed_chunks = std::mem::take(&mut delta.freed_chunks_this_frame);

        self.last_upload_bytes = uploaded;
        self.last_upload_ns = start.elapsed().as_nanos() as u64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 与 `terrain.wesl` / `terrain_prepass.wesl` 中 `sub_i64_to_f32` 完全同构的 WGSL 模拟函数。
    fn wgsl_sub_i64_to_f32(a_lo: u32, a_hi: i32, b_lo: u32, b_hi: i32) -> f32 {
        let diff_lo = a_lo.wrapping_sub(b_lo);
        let borrow = if a_lo < b_lo { 1 } else { 0 };
        let diff_hi = a_hi.wrapping_sub(b_hi).wrapping_sub(borrow);
        let diff_hi_adj = diff_hi.wrapping_add(if (diff_lo & 0x8000_0000_u32) != 0 {
            1
        } else {
            0
        });
        (diff_hi_adj as f32) * 4_294_967_296.0 + ((diff_lo as i32) as f32)
    }

    #[test]
    fn terrain_slot_gpu_layout_is_96_bytes_and_16_aligned() {
        use bevy::render::render_resource::ShaderSize;

        assert_eq!(std::mem::size_of::<TerrainSlotGpu>(), 96);
        assert_eq!(TerrainSlotGpu::SHADER_SIZE.get(), 96);
        assert_eq!(TerrainSlotGpu::METADATA.alignment().get(), 16);
        assert_eq!(std::mem::size_of::<TerrainFrameUniform>(), 48);
        assert_eq!(TerrainFrameUniform::SHADER_SIZE.get(), 48);

        let l0 = ChunkCoord::new(1_000_000_002, -4, -2_000_000_004);
        let slot = TerrainSlotGpu::new_active(
            l0,
            Vec3::new(-1.0, 0.0, -1.0),
            Vec3::new(17.0, 16.0, 17.0),
            1,
            3,
            5,
            128,
            512,
            300,
            true,
            false,
        );
        assert!(slot.is_active());
        assert!(!slot.casts_shadow());
        assert_eq!(slot.l0_coord(), l0);
        assert_eq!(slot.scale(), 2.0);
        assert_eq!(slot.vertex_pool(), 3);
        assert_eq!(slot.index_pool(), 5);
        assert_eq!(slot.first_vertex, 128);
        assert_eq!(slot.first_index, 512);
        assert_eq!(slot.index_count, 300);
        assert_eq!(slot.lod_level, 1);
        assert_eq!(
            slot.flags & TerrainSlotGpu::FLAG_INDEX_U32,
            TerrainSlotGpu::FLAG_INDEX_U32
        );
    }

    #[test]
    fn split_i64_sub_in_wgsl_preserves_exact_f32_precision_across_32bit_boundaries() {
        let test_pairs: &[(i64, i64)] = &[
            (0, 0),
            (-1, 0),
            (5, 10),
            (-10, -15),
            ((1_i64 << 31) + 3, (1_i64 << 31) - 2),
            ((1_i64 << 31) - 2, (1_i64 << 31) + 3),
            ((1_i64 << 32) + 3, (1_i64 << 32) - 2),
            ((1_i64 << 32) - 2, (1_i64 << 32) + 3),
            (-(1_i64 << 32) + 7, -(1_i64 << 32) - 9),
            (100_000_000_000_i64 + 64, 100_000_000_000_i64),
            (-100_000_000_000_i64 - 64, -100_000_000_000_i64),
        ];
        for &(a, b) in test_pairs {
            let ca = ChunkCoord::new(a, a - 1, a + 1);
            let cb = ChunkCoord::new(b, b - 1, b + 1);
            let (a_lo, a_hi) = TerrainSlotGpu::split_i64_coord(ca);
            let (b_lo, b_hi) = TerrainSlotGpu::split_i64_coord(cb);
            let rx = wgsl_sub_i64_to_f32(a_lo.x, a_hi.x, b_lo.x, b_hi.x);
            assert_eq!(rx, (a - b) as f32, "failed for a={a}, b={b}");

            let slot = TerrainSlotGpu::new_active(
                ca,
                Vec3::ZERO,
                Vec3::splat(16.0),
                0,
                0,
                0,
                0,
                0,
                3,
                false,
                true,
            );
            assert_eq!(slot.relative_translation(cb).x, rx * CHUNK_SIZE_METERS);
        }
    }

    #[test]
    fn pool_allocator_best_fit_coalesces_adjacent_frees_and_reclaims_empty_pools() {
        let mut alloc = MegaPoolAllocator::new(16, 128, 256);

        let a = alloc.allocate(32);
        let b = alloc.allocate(32);
        let c = alloc.allocate(64);
        assert_eq!(a.pool_id, 0);
        assert_eq!(b.pool_id, 0);
        assert_eq!(c.pool_id, 0);
        assert_eq!(alloc.active_pool_count(), 1);
        assert_eq!(alloc.total_allocated_bytes, 128);

        // 释放中间与左端块必须立刻合并为 64 B 连续空闲段。
        alloc.free_immediate(a);
        alloc.free_immediate(b);
        let stats = alloc.pool_stats();
        assert_eq!(stats.active_pools, 1);
        assert_eq!(stats.allocated_bytes, 64);
        assert_eq!(stats.capacity_bytes, 128);
        let frag = alloc.compute_fragmentation_stats();
        assert_eq!(frag.free_fragments, 1);
        assert_eq!(frag.largest_free_bytes, 64);

        // Best-Fit 应原地复用合并后的 64 B，不新建第二池。
        let reused = alloc.allocate(64);
        assert_eq!(reused.pool_id, 0);
        assert_eq!(reused.offset, 0);
        assert_eq!(alloc.active_pool_count(), 1);

        // 池满时按需开新池，不搬迁已有池 0 数据。
        let overflow = alloc.allocate(48);
        assert_eq!(overflow.pool_id, 1);
        assert_eq!(alloc.active_pool_count(), 2);
        assert_eq!(reused.offset, 0);
        assert_eq!(c.offset, 64);

        // 释放池 1 的唯一块必须立刻回收空池 1，而池 0 仍保留。
        alloc.free_immediate(overflow);
        assert_eq!(alloc.active_pool_count(), 1);
        assert_eq!(alloc.pools_reclaimed_total, 1);
        assert_eq!(alloc.total_capacity_bytes, 128);

        // 清空池 0 后全部回收。
        alloc.free_immediate(reused);
        alloc.free_immediate(c);
        assert_eq!(alloc.active_pool_count(), 0);
        assert_eq!(alloc.total_allocated_bytes, 0);
        assert_eq!(alloc.total_capacity_bytes, 0);
        assert_eq!(alloc.pools_reclaimed_total, 2);
    }

    #[test]
    fn deferred_free_waits_delay_frames_before_reclaiming_empty_pool() {
        let mut alloc = MegaPoolAllocator::new(16, 128, 256);
        let s = alloc.allocate(64);
        alloc.free_deferred(s, 0, FREE_RECLAIM_DELAY_FRAMES);
        assert_eq!(alloc.active_pool_count(), 1);
        assert_eq!(alloc.total_allocated_bytes, 64);

        assert_eq!(alloc.reclaim_deferred(1), 0);
        assert_eq!(alloc.reclaim_deferred(2), 0);
        assert_eq!(alloc.active_pool_count(), 1);

        assert_eq!(alloc.reclaim_deferred(3), 1);
        assert_eq!(alloc.active_pool_count(), 0);
        assert_eq!(alloc.total_allocated_bytes, 0);
        assert_eq!(alloc.total_capacity_bytes, 0);
    }

    #[test]
    fn hardware_limit_clamps_pool_cap_and_slots_reuse_freed_ids() {
        let mut bridge = TerrainArenaBridge::new(1024, 4096);
        bridge.apply_hardware_limits(512, 1024);
        assert_eq!(bridge.vertex_alloc.max_pool_bytes(), 512);
        assert_eq!(bridge.index_alloc.max_pool_bytes(), 1024);
        assert_eq!(bridge.index_alloc.step_cap_bytes(), 384);

        let (s0, a0, _) = bridge.upload_chunk(
            vec![0_u8; 64],
            vec![0_u8; 12],
            4,
            6,
            false,
            ChunkCoord::new(0, 0, 0),
            Vec3::ZERO,
            Vec3::splat(16.0),
            0,
            true,
        );
        let (s1, a1, _) = bridge.upload_chunk(
            vec![0_u8; 64],
            vec![0_u8; 12],
            4,
            6,
            false,
            ChunkCoord::new(1, 0, 0),
            Vec3::ZERO,
            Vec3::splat(16.0),
            0,
            false,
        );
        assert_eq!((s0, s1), (0, 1));
        assert_eq!(bridge.last_stats.active_slots, 2);
        assert_eq!(bridge.allocated_geom_bytes(), 128 + 24);

        bridge.free_chunk(s0, a0);
        assert_eq!(bridge.last_stats.active_slots, 1);
        // 延迟帧到期前不得立刻复用 s0，避免覆写飞行中 GPU 帧正在读取的槽位数据。
        let (s_inflight, a_inflight, _) = bridge.upload_chunk(
            vec![0_u8; 32],
            vec![0_u8; 8],
            2,
            3,
            false,
            ChunkCoord::new(0, 0, 1),
            Vec3::ZERO,
            Vec3::splat(16.0),
            0,
            true,
        );
        assert_ne!(s_inflight, s0, "飞行中帧未结束前不得复用 s0");
        assert_eq!(s_inflight, 2);

        // 推进 FREE_RECLAIM_DELAY_FRAMES 帧后，s0 必须安全回收并可供后续分配复用。
        for _ in 0..FREE_RECLAIM_DELAY_FRAMES {
            bridge.advance_frame_and_reclaim();
        }
        let (s_reused, a_reused, _) = bridge.upload_chunk(
            vec![0_u8; 32],
            vec![0_u8; 8],
            2,
            3,
            false,
            ChunkCoord::new(0, 1, 0),
            Vec3::ZERO,
            Vec3::splat(16.0),
            0,
            true,
        );
        assert_eq!(s_reused, s0, "延迟帧到期后释放槽位 ID 必须 O(1) 复用");

        bridge.free_chunk(s1, a1);
        bridge.free_chunk(s_inflight, a_inflight);
        bridge.free_chunk(s_reused, a_reused);
        for _ in 0..FREE_RECLAIM_DELAY_FRAMES {
            bridge.advance_frame_and_reclaim();
        }
        assert_eq!(bridge.allocated_geom_bytes(), 0);
        assert_eq!(bridge.last_stats.total_pool_count(), 0);
    }

    #[test]
    fn slot_allocator_hides_freed_slots_immediately_but_defers_reuse() {
        let mut slots = SlotAllocator::new();
        let val = TerrainSlotGpu::new_active(
            ChunkCoord::new(1, 0, 0),
            Vec3::ZERO,
            Vec3::splat(16.0),
            0,
            0,
            0,
            0,
            0,
            3,
            false,
            true,
        );
        let id = slots.alloc(val);
        let _ = slots.take_dirty();

        slots.free_deferred(id, 10, FREE_RECLAIM_DELAY_FRAMES);
        assert_eq!(slots.active_count(), 0);
        assert_eq!(slots.pending_free_count(), 1);
        assert_eq!(slots.take_dirty(), vec![(id, TerrainSlotGpu::default())]);
        assert_eq!(slots.reclaim_deferred(12), 0);
        assert_eq!(slots.alloc(val), 1, "延迟到期前必须分配新槽位");
        let _ = slots.take_dirty();

        assert_eq!(slots.reclaim_deferred(13), 1);
        assert!(slots.take_dirty().is_empty());
        assert_eq!(slots.alloc(val), id, "延迟到期后必须复用已回收槽位");
    }

    #[test]
    fn mixed_u16_and_u32_index_allocations_preserve_element_alignment() {
        let mut bridge = TerrainArenaBridge::new(1024, 4096);
        let (_, a_u16, slot_u16) = bridge.upload_chunk(
            vec![0_u8; 48],
            vec![0_u8; 6], // 3 个 u16 = 6 B，应补零对齐至 8 B
            3,
            3,
            false,
            ChunkCoord::new(0, 0, 0),
            Vec3::ZERO,
            Vec3::splat(16.0),
            0,
            true,
        );
        assert_eq!(a_u16.index.size, 8);
        assert_eq!(bridge.index_writes[0].data.len(), 8);
        assert_eq!(&bridge.index_writes[0].data[6..8], &[0, 0]);
        assert_eq!(slot_u16.first_index, 0);
        assert_eq!(slot_u16.index_count, 3);

        let (_, a_u32, slot_u32) = bridge.upload_chunk(
            vec![0_u8; 64],
            vec![0_u8; 12], // 3 个 u32 = 12 B
            4,
            3,
            true,
            ChunkCoord::new(0, 0, 0),
            Vec3::ZERO,
            Vec3::splat(16.0),
            0,
            true,
        );
        assert_eq!(a_u32.index.offset, 8);
        assert_eq!(a_u32.index.offset % 4, 0);
        assert_eq!(slot_u32.first_index, 2);
        assert_eq!(a_u32.first_vertex(), 3);
    }

    #[test]
    fn encode_slots_contiguous_preserves_every_slot_across_growth_past_1024() {
        let mut shadow = Vec::new();
        let mut buckets = BTreeMap::new();
        let total = INITIAL_SLOT_CAPACITY + 5;
        let mut initial_dirty = Vec::with_capacity(INITIAL_SLOT_CAPACITY);
        for i in 0..INITIAL_SLOT_CAPACITY {
            let s = TerrainSlotGpu::new_active(
                ChunkCoord::new(i as i64, 0, -(i as i64)),
                Vec3::ZERO,
                Vec3::splat(16.0),
                0,
                0,
                0,
                i as u32 * 4,
                i as u32 * 6,
                6,
                false,
                i % 2 == 0,
            );
            initial_dirty.push((i as u32, s));
        }
        let live_1 = apply_dirty_slots_to_shadow(
            &mut shadow,
            &mut buckets,
            &initial_dirty,
            INITIAL_SLOT_CAPACITY,
        );
        assert_eq!(live_1, INITIAL_SLOT_CAPACITY);

        let extra_dirty: Vec<(u32, TerrainSlotGpu)> = (INITIAL_SLOT_CAPACITY..total)
            .map(|i| {
                (
                    i as u32,
                    TerrainSlotGpu::new_active(
                        ChunkCoord::new(9000 + i as i64, 1, -2),
                        Vec3::new(-0.5, 0.0, -0.5),
                        Vec3::new(16.5, 16.0, 16.5),
                        1,
                        1,
                        1,
                        100 + i as u32,
                        200 + i as u32,
                        30,
                        true,
                        false,
                    ),
                )
            })
            .collect();
        let live_2 = apply_dirty_slots_to_shadow(&mut shadow, &mut buckets, &extra_dirty, total);
        assert_eq!(live_2, total);
        assert_eq!(
            buckets,
            BTreeMap::from([
                ((0, 0), INITIAL_SLOT_CAPACITY as u32),
                ((0x10001, TerrainSlotGpu::FLAG_INDEX_U32), 5)
            ])
        );

        let encoded = encode_slots_contiguous(&shadow[..live_2]);
        let stride = TerrainSlotGpu::min_size().get() as usize;
        assert_eq!(encoded.len(), total * stride);

        for i in 0..total {
            let off = i * stride;
            let expected = if i < INITIAL_SLOT_CAPACITY {
                initial_dirty[i].1
            } else {
                extra_dirty[i - INITIAL_SLOT_CAPACITY].1
            };
            let lo_x = u32::from_le_bytes(encoded[off..off + 4].try_into().unwrap());
            let lo_y = u32::from_le_bytes(encoded[off + 4..off + 8].try_into().unwrap());
            let lo_z = u32::from_le_bytes(encoded[off + 8..off + 12].try_into().unwrap());
            let hi_x = i32::from_le_bytes(encoded[off + 16..off + 20].try_into().unwrap());
            let hi_y = i32::from_le_bytes(encoded[off + 20..off + 24].try_into().unwrap());
            let hi_z = i32::from_le_bytes(encoded[off + 24..off + 28].try_into().unwrap());
            let scale = f32::from_le_bytes(encoded[off + 44..off + 48].try_into().unwrap());
            let pool_ids = u32::from_le_bytes(encoded[off + 64..off + 68].try_into().unwrap());
            let first_v = u32::from_le_bytes(encoded[off + 68..off + 72].try_into().unwrap());
            let first_i = u32::from_le_bytes(encoded[off + 72..off + 76].try_into().unwrap());
            let idx_cnt = u32::from_le_bytes(encoded[off + 76..off + 80].try_into().unwrap());
            let flags = u32::from_le_bytes(encoded[off + 80..off + 84].try_into().unwrap());
            let lod = u32::from_le_bytes(encoded[off + 84..off + 88].try_into().unwrap());
            assert_eq!(
                UVec4::new(lo_x, lo_y, lo_z, 0),
                expected.chunk_l0_lo,
                "slot {i}"
            );
            assert_eq!(
                IVec4::new(hi_x, hi_y, hi_z, 0),
                expected.chunk_l0_hi,
                "slot {i}"
            );
            assert_eq!(scale, expected.scale(), "slot {i}");
            assert_eq!(pool_ids, expected.pool_ids, "slot {i}");
            assert_eq!(first_v, expected.first_vertex, "slot {i}");
            assert_eq!(first_i, expected.first_index, "slot {i}");
            assert_eq!(idx_cnt, expected.index_count, "slot {i}");
            assert_eq!(flags, expected.flags, "slot {i}");
            assert_eq!(lod, expected.lod_level, "slot {i}");
        }
    }

    #[test]
    fn buckets_follow_ordered_slot_changes_even_when_high_water_stays_nonzero() {
        let mut shadow = Vec::new();
        let mut buckets = BTreeMap::new();
        let a = TerrainSlotGpu::new_active(
            ChunkCoord::default(),
            Vec3::ZERO,
            Vec3::ONE,
            0,
            u16::MAX,
            3,
            0,
            0,
            6,
            true,
            true,
        );
        let mut hidden = a;
        hidden.flags &= !TerrainSlotGpu::FLAG_ACTIVE;
        let empty = TerrainSlotGpu {
            index_count: 0,
            ..a
        };
        apply_dirty_slots_to_shadow(
            &mut shadow,
            &mut buckets,
            &[(64, a), (64, hidden), (64, a), (0, empty)],
            65,
        );
        assert_eq!(
            buckets,
            BTreeMap::from([((0x3ffff, TerrainSlotGpu::FLAG_INDEX_U32), 1)])
        );
        apply_dirty_slots_to_shadow(
            &mut shadow,
            &mut buckets,
            &[(64, TerrainSlotGpu::default())],
            65,
        );
        assert_eq!(shadow.len(), 65);
        assert!(buckets.is_empty());
    }

    #[test]
    fn bridge_clear_all_retires_pools_and_resets_for_fresh_reuse() {
        let mut bridge = TerrainArenaBridge::new(128, 256);
        let (s0, a0, _) = bridge.upload_chunk(
            vec![1_u8; 64],
            vec![2_u8; 16],
            4,
            8,
            false,
            ChunkCoord::new(0, 0, 0),
            Vec3::ZERO,
            Vec3::splat(16.0),
            0,
            true,
        );
        bridge.free_chunk(s0, a0);
        bridge.clear_all();
        assert!(bridge.clear_requested);
        assert_eq!(bridge.allocated_geom_bytes(), 0);
        assert_eq!(bridge.last_stats.active_slots, 0);
        assert_eq!(bridge.last_stats.total_pool_count(), 0);
        assert!(bridge.vertex_writes.is_empty());
        assert!(bridge.index_writes.is_empty());

        let (v_created, v_retired) = bridge.vertex_alloc.take_lifecycle_events();
        assert!(v_created.is_empty());
        assert_eq!(v_retired, vec![0]);

        let (s_next, a_next, _) = bridge.upload_chunk(
            vec![3_u8; 32],
            vec![4_u8; 8],
            2,
            4,
            false,
            ChunkCoord::new(0, 1, 0),
            Vec3::ZERO,
            Vec3::splat(16.0),
            0,
            true,
        );
        assert_eq!(s_next, 0);
        assert_eq!(a_next.vertex.pool_id, 0);
        assert_eq!(a_next.vertex.offset, 0);
    }

    #[test]
    fn drain_frame_delta_isolates_frame_n_from_concurrent_frame_n_plus_1_and_dedups_frees() {
        let mut bridge = TerrainArenaBridge::new(1024, 4096);
        let (s0, a0, _) = bridge.upload_chunk(
            vec![1_u8; 64],
            vec![2_u8; 8],
            4,
            3,
            false,
            ChunkCoord::new(0, 0, 0),
            Vec3::ZERO,
            Vec3::splat(16.0),
            0,
            true,
        );
        bridge.record_rebase(ChunkCoord::new(1, 0, 0), Vec3::new(16.0, 0.0, 0.0));
        bridge.free_chunk(s0, a0);

        // ExtractSchedule 提取帧 N 快照：单块新增与释放计数均应严格为 1（不跨帧累加）。
        let delta_n = bridge.drain_frame_delta();
        assert_eq!(delta_n.anchor, ChunkCoord::new(1, 0, 0));
        assert_eq!(delta_n.rebase_shift, Vec3::new(16.0, 0.0, 0.0));
        assert!(!delta_n.clear_requested);
        assert_eq!(delta_n.added_chunks_this_frame, 1);
        assert_eq!(delta_n.freed_chunks_this_frame, 1);
        assert_eq!(delta_n.stats.active_slots, 0);
        assert_eq!(delta_n.vertex_writes.len(), 1);

        // 模拟主世界 N+1 帧与渲染世界 N 帧并发执行 rebase + clear_all + 新上传：
        // 已提取的 delta_n 必须完全不受污染。
        bridge.record_rebase(ChunkCoord::new(-1, 0, 0), Vec3::new(-32.0, 0.0, 0.0));
        bridge.clear_all();
        let (_, _, _) = bridge.upload_chunk(
            vec![3_u8; 32],
            vec![4_u8; 8],
            2,
            3,
            false,
            ChunkCoord::new(0, 1, 0),
            Vec3::ZERO,
            Vec3::splat(16.0),
            0,
            true,
        );

        assert_eq!(delta_n.rebase_shift, Vec3::new(16.0, 0.0, 0.0));
        assert!(!delta_n.clear_requested);
        assert_eq!(delta_n.added_chunks_this_frame, 1);
        assert_eq!(delta_n.freed_chunks_this_frame, 1);
        assert_eq!(delta_n.stats.active_slots, 0);

        // N+1 帧提取必须拿到清场标记、新上传且不重复计入 N 帧的释放。
        let delta_n1 = bridge.drain_frame_delta();
        assert!(delta_n1.clear_requested);
        assert_eq!(delta_n1.added_chunks_this_frame, 1);
        assert_eq!(delta_n1.freed_chunks_this_frame, 0);
        assert_eq!(delta_n1.stats.active_slots, 1);
        assert_eq!(delta_n1.vertex_writes.len(), 1);

        // 稳态空帧：新增与释放计数均必须归零（严禁把存量槽位数当成每帧新增）。
        let delta_n2 = bridge.drain_frame_delta();
        assert_eq!(delta_n2.added_chunks_this_frame, 0);
        assert_eq!(delta_n2.freed_chunks_this_frame, 0);
        assert_eq!(delta_n2.stats.active_slots, 1);
    }

    #[test]
    fn slot_table_capacity_matches_gpu_allocation_bytes_at_1025_slots() {
        assert_eq!(slot_table_capacity(0), INITIAL_SLOT_CAPACITY);
        assert_eq!(slot_table_capacity(INITIAL_SLOT_CAPACITY), 1024);
        assert_eq!(slot_table_capacity(INITIAL_SLOT_CAPACITY + 1), 2048);

        let mut bridge = TerrainArenaBridge::new(64 * 1024, 128 * 1024);
        for i in 0..=INITIAL_SLOT_CAPACITY {
            let _ = bridge.upload_chunk(
                vec![0_u8; 16],
                vec![0_u8; 8],
                1,
                3,
                false,
                ChunkCoord::new(i as i64, 0, 0),
                Vec3::ZERO,
                Vec3::splat(16.0),
                0,
                true,
            );
        }
        let stride = TerrainSlotGpu::min_size().get();
        assert_eq!(bridge.last_stats.slot_capacity, 2048);
        assert_eq!(bridge.last_stats.slot_table_bytes, 2048 * stride);
    }

    #[test]
    fn paired_affinity_eliminates_cross_pool_buckets_across_churn_and_128mib_cap() {
        // 1) 真实 2048m 规模（~1,879 MiB 顶点 + ~1,240 MiB 索引 ≈ 1.5:1），
        //    分别检验桌面默认大池与强制 128 MiB 硬件上限下的桶数与对角配对率。
        for &(max_storage, max_buffer, max_expected_buckets) in &[
            (
                2 * 1024 * 1024 * 1024 - 1,
                2 * 1024 * 1024 * 1024 - 1,
                8_usize,
            ),
            (128 * 1024 * 1024, 256 * 1024 * 1024, 20_usize),
        ] {
            let mut bridge = TerrainArenaBridge::default();
            bridge.apply_hardware_limits(max_storage, max_buffer);

            let mut live: Vec<(u32, PoolSlice, PoolSlice)> = Vec::new();
            let mut shadow = Vec::new();
            let mut buckets = BTreeMap::new();
            let mut total_v = 0_u64;
            let target_v = 1879 * 1024 * 1024_u64;
            let mut seq = 0_u64;

            // 首轮流式装载至 ~1,879 MiB 顶点 / ~1,250 MiB 索引（模拟 2048m 稳态建图）。
            while total_v < target_v {
                let v_bytes = 256 * 1024 + ((seq % 7) * 64 * 1024);
                let i_bytes = (v_bytes * 2) / 3;
                let (vs, is) = bridge.allocate_paired(v_bytes, i_bytes);
                let slot_data = TerrainSlotGpu::new_active(
                    ChunkCoord::new(seq as i64, 0, 0),
                    Vec3::ZERO,
                    Vec3::splat(16.0),
                    0,
                    vs.pool_id,
                    is.pool_id,
                    (vs.offset / VERTEX_POOL_ALIGN_BYTES) as u32,
                    (is.offset / 2) as u32,
                    (i_bytes / 2) as u32,
                    false,
                    true,
                );
                let slot_id = bridge.slots.alloc(slot_data);
                live.push((slot_id, vs, is));
                total_v += v_bytes;
                seq += 1;
            }

            // 模拟 4 轮漫游淘汰与再分配（每轮交错释放约 25% 区块并在延迟到期后重新填入不同大小区块）。
            for round in 0..4_u64 {
                let mut freed = Vec::new();
                let mut kept = Vec::new();
                for (idx, item) in live.into_iter().enumerate() {
                    if (idx as u64 + round).is_multiple_of(4) {
                        bridge.slots.free_deferred(
                            item.0,
                            bridge.current_frame,
                            FREE_RECLAIM_DELAY_FRAMES,
                        );
                        bridge.vertex_alloc.free_deferred(
                            item.1,
                            bridge.current_frame,
                            FREE_RECLAIM_DELAY_FRAMES,
                        );
                        bridge.index_alloc.free_deferred(
                            item.2,
                            bridge.current_frame,
                            FREE_RECLAIM_DELAY_FRAMES,
                        );
                        freed.push(item.1.size);
                    } else {
                        kept.push(item);
                    }
                }
                live = kept;
                for _ in 0..=FREE_RECLAIM_DELAY_FRAMES {
                    bridge.advance_frame_and_reclaim();
                }
                for (k, _) in freed.into_iter().enumerate() {
                    let v_bytes = 192 * 1024 + (((seq + k as u64) % 9) * 48 * 1024);
                    let i_bytes = (v_bytes * 2) / 3;
                    let (vs, is) = bridge.allocate_paired(v_bytes, i_bytes);
                    let slot_data = TerrainSlotGpu::new_active(
                        ChunkCoord::new((seq + k as u64) as i64, 0, 0),
                        Vec3::ZERO,
                        Vec3::splat(16.0),
                        0,
                        vs.pool_id,
                        is.pool_id,
                        (vs.offset / VERTEX_POOL_ALIGN_BYTES) as u32,
                        (is.offset / 2) as u32,
                        (i_bytes / 2) as u32,
                        false,
                        true,
                    );
                    let slot_id = bridge.slots.alloc(slot_data);
                    live.push((slot_id, vs, is));
                }
                seq += 10_000;
            }

            let delta = bridge.drain_frame_delta();
            apply_dirty_slots_to_shadow(
                &mut shadow,
                &mut buckets,
                &delta.dirty_slots,
                delta.needed_slots,
            );
            let pool_pairs = bridge.vertex_alloc.active_pool_count();
            assert!(
                buckets.len() <= max_expected_buckets,
                "硬件上限 ({max_storage}, {max_buffer}) 下桶数 {} 超出预期 {max_expected_buckets}",
                buckets.len()
            );
            assert_eq!(
                buckets.len(),
                pool_pairs,
                "同格式下所有活跃区块应严格落在 O(P) 对角桶内，零 V×I 交叉分裂"
            );
            for &(pool_ids, _) in buckets.keys() {
                let vp = (pool_ids & 0xFFFF) as u16;
                let ip = (pool_ids >> 16) as u16;
                assert_eq!(vp, ip, "预期对角配对 v_pool == i_pool，实际 ({vp}, {ip})");
            }
        }

        // 2) 端到端 upload_chunk / free_chunk 多轮交错分配验证（含 u16 + u32 混存）。
        let mut small = TerrainArenaBridge::new(4096, 16384);
        let mut chunks = Vec::new();
        for i in 0..40_u32 {
            let v_len = 768 + (i as usize % 5) * 128;
            let is_u32 = i % 10 == 0;
            let i_len = if is_u32 { v_len / 2 } else { (v_len * 2) / 3 };
            let (sid, alloc, _) = small.upload_chunk(
                vec![0_u8; v_len],
                vec![0_u8; i_len],
                (v_len / 16) as u32,
                (i_len / if is_u32 { 4 } else { 2 }) as u32,
                is_u32,
                ChunkCoord::new(i as i64, 0, 0),
                Vec3::ZERO,
                Vec3::splat(16.0),
                0,
                true,
            );
            assert_eq!(alloc.vertex.pool_id, alloc.index.pool_id);
            chunks.push((sid, alloc));
        }
        for (idx, (sid, alloc)) in chunks.iter().enumerate() {
            if idx % 3 == 0 {
                small.free_chunk(*sid, *alloc);
            }
        }
        for _ in 0..=FREE_RECLAIM_DELAY_FRAMES {
            small.advance_frame_and_reclaim();
        }
        for i in 40..60_u32 {
            let v_len = 640 + (i as usize % 4) * 192;
            let (_, alloc, _) = small.upload_chunk(
                vec![0_u8; v_len],
                vec![0_u8; (v_len * 2) / 3],
                (v_len / 16) as u32,
                ((v_len * 2) / 6) as u32,
                false,
                ChunkCoord::new(i as i64, 0, 0),
                Vec3::ZERO,
                Vec3::splat(16.0),
                0,
                true,
            );
            assert_eq!(alloc.vertex.pool_id, alloc.index.pool_id);
        }
        let mut shadow = Vec::new();
        let mut buckets = BTreeMap::new();
        let delta = small.drain_frame_delta();
        apply_dirty_slots_to_shadow(
            &mut shadow,
            &mut buckets,
            &delta.dirty_slots,
            delta.needed_slots,
        );
        let p_count = small.vertex_alloc.active_pool_count();
        assert!(
            buckets.len() <= p_count * 2,
            "含 u16/u32 混合时桶数 {} 不得超过 2*P ({p_count})",
            buckets.len()
        );
    }

    #[test]
    fn stepped_pool_capacity_stays_lightweight_for_small_scenes_and_respects_hw_limits() {
        let mut bridge = TerrainArenaBridge::default();
        assert_eq!(bridge.vertex_alloc.default_pool_bytes(), 64 * 1024 * 1024);
        assert_eq!(bridge.index_alloc.default_pool_bytes(), 48 * 1024 * 1024);

        // 小场景仅上传少量区块时，首池必须维持 64 MiB + 48 MiB，绝不预占 1 GiB 上限。
        let _ = bridge.allocate_paired(4096, 2048);
        let (v_created, _) = bridge.vertex_alloc.take_lifecycle_events();
        let (i_created, _) = bridge.index_alloc.take_lifecycle_events();
        assert_eq!(v_created, vec![(0, 64 * 1024 * 1024)]);
        assert_eq!(i_created, vec![(0, 48 * 1024 * 1024)]);
        assert!(bridge.last_stats.total_capacity_bytes() < DEFAULT_MAX_POOL_BYTES);

        // 触发阶梯扩容：64 -> 128 -> 256 -> 512 -> 1024 MiB（索引按 0.75× 跟随）。
        let expected_v = [64, 128, 256, 512, 1024];
        let expected_i = [48, 96, 192, 384, 768];
        for step in 1..expected_v.len() {
            let v_fill = expected_v[step - 1] * 1024 * 1024;
            let i_fill = expected_i[step - 1] * 1024 * 1024;
            let _ = bridge.allocate_paired(v_fill, i_fill);
            let (vc, _) = bridge.vertex_alloc.take_lifecycle_events();
            let (ic, _) = bridge.index_alloc.take_lifecycle_events();
            assert_eq!(vc, vec![(step as u16, expected_v[step] * 1024 * 1024)]);
            assert_eq!(ic, vec![(step as u16, expected_i[step] * 1024 * 1024)]);
        }

        // 清空重建后必须重新从轻量首池 64 / 48 MiB 开始，且严格受硬件上限钳制。
        bridge.clear_all();
        let _ = bridge.vertex_alloc.take_lifecycle_events();
        let _ = bridge.index_alloc.take_lifecycle_events();
        bridge.apply_hardware_limits(128 * 1024 * 1024, 256 * 1024 * 1024);
        assert_eq!(bridge.vertex_alloc.max_pool_bytes(), 128 * 1024 * 1024);
        assert_eq!(bridge.index_alloc.max_pool_bytes(), 256 * 1024 * 1024);
        assert_eq!(bridge.index_alloc.step_cap_bytes(), 96 * 1024 * 1024);

        let _ = bridge.allocate_paired(64 * 1024 * 1024, 48 * 1024 * 1024);
        let _ = bridge.allocate_paired(128 * 1024 * 1024, 96 * 1024 * 1024);
        let _ = bridge.allocate_paired(64 * 1024 * 1024, 48 * 1024 * 1024);
        let (vc, _) = bridge.vertex_alloc.take_lifecycle_events();
        let (ic, _) = bridge.index_alloc.take_lifecycle_events();
        assert_eq!(
            vc,
            vec![
                (0, 64 * 1024 * 1024),
                (1, 128 * 1024 * 1024),
                (2, 128 * 1024 * 1024),
            ]
        );
        assert_eq!(
            ic,
            vec![
                (0, 48 * 1024 * 1024),
                (1, 96 * 1024 * 1024),
                (2, 96 * 1024 * 1024),
            ]
        );
    }

    #[test]
    fn large_pool_vertex_and_index_offsets_align_without_u32_overflow() {
        let mut bridge = TerrainArenaBridge::default();
        // 填满前 4 个阶梯池（64+128+256+512 = 960 MiB），进入第 5 个 1 GiB 物理大池。
        for cap_mb in [64_u64, 128, 256, 512] {
            let v_bytes = cap_mb * 1024 * 1024;
            let i_bytes = (v_bytes * 3) / 4;
            let _ = bridge.allocate_paired(v_bytes, i_bytes);
        }
        // 在 1 GiB 物理池内部继续切分至接近池顶，验证对齐与 u32 元素索引无溢出。
        let (vs_a, is_a) = bridge.allocate_paired(512 * 1024 * 1024, 384 * 1024 * 1024);
        let (vs_b, is_b) = bridge.allocate_paired(512 * 1024 * 1024 - 16, 384 * 1024 * 1024 - 4);
        assert_eq!((vs_a.pool_id, is_a.pool_id), (4, 4));
        assert_eq!((vs_b.pool_id, is_b.pool_id), (4, 4));
        assert_eq!(vs_b.offset % VERTEX_POOL_ALIGN_BYTES, 0);
        assert_eq!(is_b.offset % INDEX_POOL_ALIGN_BYTES, 0);

        let alloc_u16 = GeometryAllocation {
            vertex: vs_b,
            index: is_b,
            vertex_count: 1,
            index_count: 3,
            index_is_u32: false,
        };
        assert_eq!(u64::from(alloc_u16.first_vertex()) * 16, vs_b.offset);
        assert_eq!(u64::from(alloc_u16.first_index()) * 2, is_b.offset);

        // 极限 1 GiB 末尾偏移下，u16 与 u32 索引偏移均保持在 u32 范围内且精确可逆。
        let max_v = PoolSlice {
            pool_id: 4,
            offset: DEFAULT_MAX_POOL_BYTES - VERTEX_POOL_ALIGN_BYTES,
            size: VERTEX_POOL_ALIGN_BYTES,
        };
        let max_i = PoolSlice {
            pool_id: 4,
            offset: DEFAULT_MAX_POOL_BYTES - INDEX_POOL_ALIGN_BYTES,
            size: INDEX_POOL_ALIGN_BYTES,
        };
        let alloc_edge_u16 = GeometryAllocation {
            vertex: max_v,
            index: max_i,
            vertex_count: 1,
            index_count: 2,
            index_is_u32: false,
        };
        let alloc_edge_u32 = GeometryAllocation {
            vertex: max_v,
            index: max_i,
            vertex_count: 1,
            index_count: 1,
            index_is_u32: true,
        };
        assert_eq!(u64::from(alloc_edge_u16.first_vertex()) * 16, max_v.offset);
        assert_eq!(u64::from(alloc_edge_u16.first_index()) * 2, max_i.offset);
        assert_eq!(u64::from(alloc_edge_u32.first_index()) * 4, max_i.offset);

        let slot = TerrainSlotGpu::new_active(
            ChunkCoord::default(),
            Vec3::ZERO,
            Vec3::ONE,
            0,
            max_v.pool_id,
            max_i.pool_id,
            alloc_edge_u16.first_vertex(),
            alloc_edge_u16.first_index(),
            2,
            false,
            true,
        );
        assert_eq!((slot.vertex_pool(), slot.index_pool()), (4, 4));
        assert_eq!(slot.first_vertex, alloc_edge_u16.first_vertex());
        assert_eq!(slot.first_index, alloc_edge_u16.first_index());
    }
}
