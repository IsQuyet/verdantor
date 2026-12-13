//! 1.0m 粗粒度立体素光照引擎：天光垂直列穿透 + 有界 15 步 RGB 区块光照 BFS。
//!
//! 设计要点：
//! - 每格 `1.0m × 1.0m × 1.0m` 覆盖 `2 × 2 × 2` 个 0.5m 体素；
//! - `ChunkLight` 在全等值时自动折叠为 `Uniform(u16)`（零堆内存），仅混合块持有 8 KiB `Dense`；
//! - `ChunkLightSummary` 在 `Uniform` 空气/深岩块上同样保持零堆内存，且仅在 `8/8` 子体素全实心时才判定为不透明；
//! - 每次增量修改或热编辑仅重算受影响列与 `±1` 邻域（受 `15m < 16m` 传播上界严格保护），仅返回光场真实发生变化的区块供重构网。

use std::collections::{HashMap, HashSet};

use mesher::{
    LIGHT_CELL_EDGE, LIGHT_CELL_EDGE2, LIGHT_CELL_VOLUME, LIGHT_HALO_EDGE, LightSampleGrid,
    PACKED_FULL_SKY, pack_light_u16, unpack_light_u16,
};
use voxel::{BRICK_VOLUME, BlockId, BrickIndex, BrickView, ChunkCoord, ChunkData, NaturalSample};

use crate::content::ContentRegistry;

pub const LIGHT_EDGE: usize = LIGHT_CELL_EDGE;
pub const LIGHT_EDGE2: usize = LIGHT_CELL_EDGE2;
pub const LIGHT_VOLUME: usize = LIGHT_CELL_VOLUME;

const MAX_LIGHT_LEVEL: u16 = 15;
const PACKED_SKY_MAX: u16 = pack_light_u16(0, 0, 0, 15);
const FULL_SKY_BEAM: [u64; 4] = [u64::MAX; 4];
const SLAB_CACHE_CAP: usize = 64;

const DIRS: [(i64, i64, i64); 6] = [
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
];

/// 单 Chunk 16³ 粗粒度不透明摘要（`Opaque::AllAir` / `AllOpaque` 零堆分配，`Mixed` 仅 512 B）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpaqueMask {
    AllAir,
    AllOpaque,
    Mixed(Box<[u64; 64]>),
}

impl OpaqueMask {
    #[inline]
    #[must_use]
    pub fn is_opaque(&self, idx: usize) -> bool {
        match self {
            Self::AllAir => false,
            Self::AllOpaque => true,
            Self::Mixed(bits) => ((bits[idx >> 6] >> (idx & 63)) & 1) != 0,
        }
    }

    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        match self {
            Self::AllAir | Self::AllOpaque => 0,
            Self::Mixed(_) => 64 * std::mem::size_of::<u64>(),
        }
    }
}

/// 从 `ChunkData` 与 `ContentRegistry` 派生的 1.0m 光照静态摘要。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkLightSummary {
    pub opaque: OpaqueMask,
    /// `(lx, lz)` 水平列是否存在任意不透明 `ly`，索引 `lx + 16 * lz`；用于 O(1) 垂直天光柱穿透传播。
    pub col_blocked: [u64; 4],
    /// 稀疏自发光 1m 单元 `(cell_idx_0_4095, [r, g, b])`，无发光体时保持空 `Vec`（零堆分配）。
    pub emitters: Vec<(u16, [u8; 3])>,
}

impl ChunkLightSummary {
    /// 从 `ChunkData` 与 `ContentRegistry` 快速提取粗光照摘要（可在 Rayon 工作线程中并行执行）。
    #[must_use]
    pub fn extract(chunk: &ChunkData, content: &ContentRegistry) -> Self {
        if let Some(sample) = chunk.uniform_value() {
            let is_solid = sample.block.0 != 0 || sample.natural.is_inside();
            let emit = if sample.block.0 != 0 {
                content.block_emissive(sample.block)
            } else {
                content.natural_emissive(sample.natural.material())
            };
            let emitters = if emit != [0, 0, 0] {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "LIGHT_VOLUME == 4096 严格小于 u16::MAX"
                )]
                (0..LIGHT_VOLUME as u16).map(|i| (i, emit)).collect()
            } else {
                Vec::new()
            };
            return if is_solid {
                Self {
                    opaque: OpaqueMask::AllOpaque,
                    col_blocked: [u64::MAX; 4],
                    emitters,
                }
            } else {
                Self {
                    opaque: OpaqueMask::AllAir,
                    col_blocked: [0; 4],
                    emitters,
                }
            };
        }

        let mut opaque_bits = [0_u64; 64];
        let mut col_blocked = [0_u64; 4];
        let mut emitters = Vec::new();
        let mut nat_buf = [NaturalSample::AIR; BRICK_VOLUME];
        let mut blk_buf = [BlockId(0); BRICK_VOLUME];

        for brick in BrickIndex::all() {
            let [bx, by, bz] = brick.coords().map(usize::from);
            let nat_view = chunk.natural_brick(brick);
            let blk_view = chunk.block_brick(brick);

            if let (BrickView::Uniform(nat), BrickView::Uniform(blk)) = (&nat_view, &blk_view) {
                let solid = blk.0 != 0 || nat.is_inside();
                let emit = if blk.0 != 0 {
                    content.block_emissive(*blk)
                } else {
                    content.natural_emissive(nat.material())
                };
                if !solid && emit == [0, 0, 0] {
                    continue;
                }
                for cz in 0..4 {
                    let lz = bz * 4 + cz;
                    for cy in 0..4 {
                        let ly = by * 4 + cy;
                        for cx in 0..4 {
                            let lx = bx * 4 + cx;
                            let idx = cell_index(lx, ly, lz);
                            if solid {
                                opaque_bits[idx >> 6] |= 1_u64 << (idx & 63);
                                let cbit = lx + LIGHT_EDGE * lz;
                                col_blocked[cbit >> 6] |= 1_u64 << (cbit & 63);
                            }
                            if emit != [0, 0, 0] {
                                #[expect(
                                    clippy::cast_possible_truncation,
                                    reason = "cell_index < 4096"
                                )]
                                emitters.push((idx as u16, emit));
                            }
                        }
                    }
                }
                continue;
            }

            match nat_view {
                BrickView::Uniform(s) => nat_buf.fill(s),
                BrickView::Mixed(m) => m.decode_into(&mut nat_buf),
            }
            match blk_view {
                BrickView::Uniform(b) => blk_buf.fill(b),
                BrickView::Mixed(m) => m.decode_into(&mut blk_buf),
            }

            for cz in 0..4 {
                let lz = bz * 4 + cz;
                let sub_vz = cz * 2;
                for cy in 0..4 {
                    let ly = by * 4 + cy;
                    let sub_vy = cy * 2;
                    for cx in 0..4 {
                        let lx = bx * 4 + cx;
                        let sub_vx = cx * 2;
                        let mut solid_count = 0_u8;
                        let mut emit_max = [0_u8; 3];

                        for dz in 0..2 {
                            let z_off = 8 * (sub_vz + dz);
                            for dy in 0..2 {
                                let yz_off = 8 * ((sub_vy + dy) + z_off);
                                for dx in 0..2 {
                                    let b_idx = (sub_vx + dx) + yz_off;
                                    let blk = blk_buf[b_idx];
                                    let nat = nat_buf[b_idx];
                                    let is_solid = blk.0 != 0 || nat.is_inside();
                                    solid_count += u8::from(is_solid);
                                    let e = if blk.0 != 0 {
                                        content.block_emissive(blk)
                                    } else {
                                        content.natural_emissive(nat.material())
                                    };
                                    emit_max[0] = emit_max[0].max(e[0]);
                                    emit_max[1] = emit_max[1].max(e[1]);
                                    emit_max[2] = emit_max[2].max(e[2]);
                                }
                            }
                        }

                        let idx = cell_index(lx, ly, lz);
                        if solid_count == 8 {
                            opaque_bits[idx >> 6] |= 1_u64 << (idx & 63);
                            let cbit = lx + LIGHT_EDGE * lz;
                            col_blocked[cbit >> 6] |= 1_u64 << (cbit & 63);
                        }
                        if emit_max != [0, 0, 0] {
                            #[expect(
                                clippy::cast_possible_truncation,
                                reason = "cell_index < 4096"
                            )]
                            emitters.push((idx as u16, emit_max));
                        }
                    }
                }
            }
        }

        let opaque = if opaque_bits.iter().all(|&w| w == 0) {
            OpaqueMask::AllAir
        } else if opaque_bits.iter().all(|&w| w == u64::MAX) {
            OpaqueMask::AllOpaque
        } else {
            OpaqueMask::Mixed(Box::new(opaque_bits))
        };

        Self {
            opaque,
            col_blocked,
            emitters,
        }
    }

    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        self.opaque.heap_bytes() + self.emitters.capacity() * std::mem::size_of::<(u16, [u8; 3])>()
    }
}

/// 单 Chunk 16³ 光照结果（全等值折叠为 `Uniform(u16)`，混合时持有 8 KiB `Dense`）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChunkLight {
    Uniform(u16),
    Dense(Box<[u16; LIGHT_VOLUME]>),
}

impl ChunkLight {
    #[must_use]
    pub fn from_cells(cells: &[u16; LIGHT_VOLUME]) -> Self {
        let first = cells[0];
        if cells.iter().all(|&v| v == first) {
            Self::Uniform(first)
        } else {
            let boxed = cells
                .to_vec()
                .into_boxed_slice()
                .try_into()
                .expect("长度与 LIGHT_VOLUME 严格相等");
            Self::Dense(boxed)
        }
    }

    #[inline]
    #[must_use]
    pub fn get(&self, idx: usize) -> u16 {
        match self {
            Self::Uniform(v) => *v,
            Self::Dense(arr) => arr[idx],
        }
    }

    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        match self {
            Self::Uniform(_) => 0,
            Self::Dense(_) => LIGHT_VOLUME * std::mem::size_of::<u16>(),
        }
    }
}

struct ChunkLightEntry {
    summary: ChunkLightSummary,
    sky_in: [u64; 4],
    light: ChunkLight,
}

/// 全世界 L0 1.0m 光照图存储与增量传播求解器。
#[derive(Default)]
pub struct LightWorld {
    entries: HashMap<ChunkCoord, ChunkLightEntry>,
    /// 每个 `(cx, cz)` 垂直列内已加载的 `cy`（始终维持降序排列以加速自顶向下天光穿透）。
    columns: HashMap<(i64, i64), Vec<i64>>,
    scratch_slabs: Vec<Box<[u16; LIGHT_VOLUME]>>,
    queue: Vec<(usize, u16)>,
}

impl LightWorld {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn chunk_count(&self) -> usize {
        self.entries.len()
    }

    /// 统计光照图当前全部持久化格点条目的堆内存开销（验证纯天空/纯岩体零堆字节折叠效果）。
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        self.entries
            .values()
            .map(|e| e.summary.heap_bytes() + e.light.heap_bytes())
            .sum::<usize>()
    }

    #[must_use]
    pub fn get_chunk_light(&self, coord: ChunkCoord) -> Option<&ChunkLight> {
        self.entries.get(&coord).map(|e| &e.light)
    }

    #[must_use]
    pub fn sample_cell(&self, coord: ChunkCoord, cell: [usize; 3]) -> Option<[u8; 4]> {
        let entry = self.entries.get(&coord)?;
        let idx = cell_index(cell[0], cell[1], cell[2]);
        Some(unpack_light_u16(entry.light.get(idx)))
    }

    /// 插入或更新某 Chunk 的静态光照摘要；若与旧摘要完全一致则返回 `false`（可 O(1) 跳过重算）。
    pub fn upsert_summary(&mut self, coord: ChunkCoord, summary: ChunkLightSummary) -> bool {
        if let Some(existing) = self.entries.get_mut(&coord) {
            if existing.summary == summary {
                return false;
            }
            existing.summary = summary;
            return true;
        }
        let ys = self.columns.entry((coord.x, coord.z)).or_default();
        if let Err(pos) = ys.binary_search_by(|y| coord.y.cmp(y)) {
            ys.insert(pos, coord.y);
        }
        self.entries.insert(
            coord,
            ChunkLightEntry {
                summary,
                sky_in: [0; 4],
                light: ChunkLight::Uniform(0),
            },
        );
        true
    }

    /// 卸载某 Chunk 并返回因邻接/天光丢失需要重新求解的已加载相关 Chunk 种子。
    pub fn remove_chunk(&mut self, coord: ChunkCoord) -> Vec<ChunkCoord> {
        if self.entries.remove(&coord).is_none() {
            return Vec::new();
        }
        let mut dirty = Vec::new();
        if let Some(ys) = self.columns.get_mut(&(coord.x, coord.z)) {
            ys.retain(|&y| y != coord.y);
            for &y in ys.iter().filter(|&&y| y < coord.y) {
                dirty.push(ChunkCoord::new(coord.x, y, coord.z));
            }
            if ys.is_empty() {
                self.columns.remove(&(coord.x, coord.z));
            }
        }
        for (dx, dy, dz) in DIRS {
            if let Some(nb) = coord.offset(dx, dy, dz)
                && self.entries.contains_key(&nb)
            {
                dirty.push(nb);
            }
        }
        dirty
    }

    /// 对受影响的区块列表执行列天光更新与有界 15 步 3D BFS，返回 `ChunkLight` 真实发生变化的区块坐标。
    pub fn relight_dirty(&mut self, dirty_coords: &[ChunkCoord]) -> Vec<ChunkCoord> {
        if dirty_coords.is_empty() || self.entries.is_empty() {
            return Vec::new();
        }

        let mut epicenters = HashSet::new();
        let mut touched_cols = HashSet::new();
        for &coord in dirty_coords {
            touched_cols.insert((coord.x, coord.z));
            if self.entries.contains_key(&coord) {
                epicenters.insert(coord);
            }
        }

        // 1. 仅对受影响的 (cx, cz) 垂直列自顶向下更新直接天光入射掩码。
        for (cx, cz) in touched_cols {
            let Some(ys) = self.columns.get(&(cx, cz)) else {
                continue;
            };
            let mut beam = FULL_SKY_BEAM;
            for &cy in ys {
                let c = ChunkCoord::new(cx, cy, cz);
                let Some(entry) = self.entries.get_mut(&c) else {
                    continue;
                };
                if entry.sky_in != beam {
                    entry.sky_in = beam;
                    epicenters.insert(c);
                }
                match entry.summary.opaque {
                    OpaqueMask::AllAir => {}
                    OpaqueMask::AllOpaque => beam = [0; 4],
                    OpaqueMask::Mixed(_) => {
                        for (b, &blk) in beam.iter_mut().zip(entry.summary.col_blocked.iter()) {
                            *b &= !blk;
                        }
                    }
                }
            }
        }

        if epicenters.is_empty() {
            return Vec::new();
        }

        // 2. 构建局部重算域 D = 震中及 ±1 已加载 L0 邻域（受 15m < 16m 保护，D 外不可能受震中残留影响）。
        let mut domain_set = HashSet::with_capacity(epicenters.len() * 8);
        for &ep in &epicenters {
            for dz in -1_i64..=1 {
                for dy in -1_i64..=1 {
                    for dx in -1_i64..=1 {
                        if let Some(nb) = ep.offset(dx, dy, dz)
                            && self.entries.contains_key(&nb)
                        {
                            domain_set.insert(nb);
                        }
                    }
                }
            }
        }
        let domain_coords: Vec<ChunkCoord> = domain_set.into_iter().collect();
        let n = domain_coords.len();
        if n == 0 {
            return Vec::new();
        }
        let mut domain_map = HashMap::with_capacity(n);
        for (slot, &coord) in domain_coords.iter().enumerate() {
            domain_map.insert(coord, slot);
        }

        while self.scratch_slabs.len() < n {
            self.scratch_slabs.push(
                vec![0_u16; LIGHT_VOLUME]
                    .into_boxed_slice()
                    .try_into()
                    .expect("长度与 LIGHT_VOLUME 严格相等"),
            );
        }
        for slab in &mut self.scratch_slabs[..n] {
            slab.fill(0);
        }

        let neighbor_slots: Vec<[usize; 6]> = domain_coords
            .iter()
            .map(|&coord| {
                std::array::from_fn(|dir| {
                    let (dx, dy, dz) = DIRS[dir];
                    coord
                        .offset(dx, dy, dz)
                        .and_then(|nb| domain_map.get(&nb).copied())
                        .unwrap_or(usize::MAX)
                })
            })
            .collect();

        // 3. 写入直接垂直天光 + 稀疏自发光种子 + 域外冻结区 B 的边界回流。
        self.queue.clear();
        let mut uniform_sky15 = vec![false; n];
        for slot in 0..n {
            let coord = domain_coords[slot];
            let entry = &self.entries[&coord];
            let slab = &mut self.scratch_slabs[slot];

            match &entry.summary.opaque {
                OpaqueMask::AllAir => {
                    if entry.sky_in == FULL_SKY_BEAM {
                        slab.fill(PACKED_SKY_MAX);
                        uniform_sky15[slot] = true;
                    } else {
                        for lz in 0..LIGHT_EDGE {
                            for lx in 0..LIGHT_EDGE {
                                if beam_has(entry.sky_in, lx, lz) {
                                    for ly in 0..LIGHT_EDGE {
                                        slab[cell_index(lx, ly, lz)] = PACKED_SKY_MAX;
                                    }
                                }
                            }
                        }
                    }
                }
                OpaqueMask::AllOpaque => {}
                OpaqueMask::Mixed(opaque_bits) => {
                    for lz in 0..LIGHT_EDGE {
                        for lx in 0..LIGHT_EDGE {
                            if !beam_has(entry.sky_in, lx, lz) {
                                continue;
                            }
                            for ly in (0..LIGHT_EDGE).rev() {
                                let idx = cell_index(lx, ly, lz);
                                if bit_is_set(opaque_bits, idx) {
                                    break;
                                }
                                slab[idx] = PACKED_SKY_MAX;
                            }
                        }
                    }
                }
            }

            for &(cell_idx, [r, g, b]) in &entry.summary.emitters {
                let cur = slab[usize::from(cell_idx)];
                let merged = merge_rgb(cur, r, g, b);
                slab[usize::from(cell_idx)] = merged;
                if r > 1 || g > 1 || b > 1 {
                    self.queue.push((slot, cell_idx));
                }
            }
        }

        // 3b. 对非全实心块执行外部已收敛邻域回流与天光水平/边缘扩散起爆点采集。
        for slot in 0..n {
            let coord = domain_coords[slot];
            let entry = &self.entries[&coord];
            if matches!(entry.summary.opaque, OpaqueMask::AllOpaque) {
                continue;
            }

            // 来自 D 外部冻结邻域 B 的跨边界光照回流（防止局部重算抹掉外部灯笼/天光）。
            for (dir, &nb_slot) in neighbor_slots[slot].iter().enumerate() {
                if nb_slot != usize::MAX {
                    continue;
                }
                let (dx, dy, dz) = DIRS[dir];
                let Some(nb_coord) = coord.offset(dx, dy, dz) else {
                    continue;
                };
                let Some(nb_entry) = self.entries.get(&nb_coord) else {
                    continue;
                };
                seed_boundary_inflow(
                    slot,
                    dir,
                    &entry.summary.opaque,
                    &nb_entry.light,
                    &mut self.scratch_slabs[slot],
                    &mut self.queue,
                );
            }

            // 采集天光 `sky == 15` 需要向相邻暗区非透明格扩散的起爆格。
            if uniform_sky15[slot] {
                let has_dark_neighbor = neighbor_slots[slot]
                    .iter()
                    .enumerate()
                    .any(|(dir, &ns)| dir != 2 && ns != usize::MAX && !uniform_sky15[ns]);
                if !has_dark_neighbor {
                    continue;
                }
                for dir in [0_usize, 1, 3, 4, 5] {
                    let ns = neighbor_slots[slot][dir];
                    if ns == usize::MAX || uniform_sky15[ns] {
                        continue;
                    }
                    let nb_entry = &self.entries[&domain_coords[ns]];
                    if matches!(nb_entry.summary.opaque, OpaqueMask::AllOpaque) {
                        continue;
                    }
                    seed_face_skylight(
                        dir,
                        ns,
                        &nb_entry.summary.opaque,
                        &mut self.scratch_slabs[ns],
                        &mut self.queue,
                    );
                }
                continue;
            }

            for lz in 0..LIGHT_EDGE {
                for lx in 0..LIGHT_EDGE {
                    if !beam_has(entry.sky_in, lx, lz) {
                        continue;
                    }
                    for ly in (0..LIGHT_EDGE).rev() {
                        let idx = cell_index(lx, ly, lz);
                        if entry.summary.opaque.is_opaque(idx) {
                            break;
                        }
                        if (self.scratch_slabs[slot][idx] >> 12) < MAX_LIGHT_LEVEL {
                            break;
                        }
                        for dir in 0..6 {
                            let (ns, nidx) =
                                step_neighbor(slot, idx, lx, ly, lz, dir, &neighbor_slots[slot]);
                            if ns == usize::MAX {
                                continue;
                            }
                            let nb_opaque = &self.entries[&domain_coords[ns]].summary.opaque;
                            if nb_opaque.is_opaque(nidx) {
                                continue;
                            }
                            let cur = self.scratch_slabs[ns][nidx];
                            if (cur >> 12) < 14 {
                                self.scratch_slabs[ns][nidx] = (cur & 0x0FFF) | (14_u16 << 12);
                                #[expect(clippy::cast_possible_truncation, reason = "nidx < 4096")]
                                self.queue.push((ns, nidx as u16));
                            }
                        }
                    }
                }
            }
        }

        // 4. 有界 15 步 6-邻接 4 通道统一 BFS。
        let mut head = 0_usize;
        while head < self.queue.len() {
            let (slot, idx_u16) = self.queue[head];
            head += 1;
            let idx = usize::from(idx_u16);
            let val = self.scratch_slabs[slot][idx];
            let s = (val >> 12) & 0xF;
            let r = (val >> 8) & 0xF;
            let g = (val >> 4) & 0xF;
            let b = val & 0xF;
            if s <= 1 && r <= 1 && g <= 1 && b <= 1 {
                continue;
            }
            let ps = s.saturating_sub(1);
            let pr = r.saturating_sub(1);
            let pg = g.saturating_sub(1);
            let pb = b.saturating_sub(1);

            let lx = idx & 15;
            let ly = (idx >> 4) & 15;
            let lz = idx >> 8;

            for dir in 0..6 {
                let (ns, nidx) = step_neighbor(slot, idx, lx, ly, lz, dir, &neighbor_slots[slot]);
                if ns == usize::MAX {
                    continue;
                }
                if self.entries[&domain_coords[ns]]
                    .summary
                    .opaque
                    .is_opaque(nidx)
                {
                    continue;
                }
                let nval = self.scratch_slabs[ns][nidx];
                let ns_s = ((nval >> 12) & 0xF).max(ps);
                let ns_r = ((nval >> 8) & 0xF).max(pr);
                let ns_g = ((nval >> 4) & 0xF).max(pg);
                let ns_b = (nval & 0xF).max(pb);
                let next_val = (ns_s << 12) | (ns_r << 8) | (ns_g << 4) | ns_b;
                if next_val != nval {
                    self.scratch_slabs[ns][nidx] = next_val;
                    if ns_s > 1 || ns_r > 1 || ns_g > 1 || ns_b > 1 {
                        #[expect(clippy::cast_possible_truncation, reason = "nidx < 4096")]
                        self.queue.push((ns, nidx as u16));
                    }
                }
            }
        }

        // 5. 写回并自动折叠为 Uniform，仅收集真实发生光照变化的 ChunkCoord。
        let mut changed = Vec::new();
        for (slot, &coord) in domain_coords.iter().enumerate() {
            let new_light = ChunkLight::from_cells(&self.scratch_slabs[slot]);
            let entry = self
                .entries
                .get_mut(&coord)
                .expect("domain_coords 均在 entries 内");
            if entry.light != new_light {
                entry.light = new_light;
                changed.push(coord);
            }
        }

        if self.scratch_slabs.len() > SLAB_CACHE_CAP {
            self.scratch_slabs.truncate(SLAB_CACHE_CAP);
            self.scratch_slabs.shrink_to_fit();
        }
        changed
    }

    /// 构建供 `mesher` 使用的 `18×18×18` 局部光照与不透明采样网格（未加载外部默认满天光 `sky=15`）。
    #[must_use]
    pub fn build_sample_grid(&self, coord: ChunkCoord) -> LightSampleGrid {
        let mut grid = LightSampleGrid::uniform(PACKED_FULL_SKY);
        let slots: [Option<&ChunkLightEntry>; 27] = std::array::from_fn(|i| {
            let dx = (i % 3) as i64 - 1;
            let dy = ((i / 3) % 3) as i64 - 1;
            let dz = (i / 9) as i64 - 1;
            coord.offset(dx, dy, dz).and_then(|c| self.entries.get(&c))
        });

        for gz in 0..LIGHT_HALO_EDGE {
            let (dz, src_z) = map_halo_axis(gz);
            let dz_slot = ((dz + 1) * 9) as usize;
            for gy in 0..LIGHT_HALO_EDGE {
                let (dy, src_y) = map_halo_axis(gy);
                let dyz_slot = dz_slot + ((dy + 1) * 3) as usize;
                for gx in 0..LIGHT_HALO_EDGE {
                    let (dx, src_x) = map_halo_axis(gx);
                    let slot = dyz_slot + (dx + 1) as usize;
                    if let Some(entry) = slots[slot] {
                        let sidx = cell_index(src_x, src_y, src_z);
                        let packed = entry.light.get(sidx);
                        let opaque = entry.summary.opaque.is_opaque(sidx);
                        grid.set_cell(gx, gy, gz, packed, opaque);
                    }
                }
            }
        }
        grid
    }
}

#[inline]
const fn map_halo_axis(g: usize) -> (i64, usize) {
    if g == 0 {
        (-1, LIGHT_EDGE - 1)
    } else if g == LIGHT_HALO_EDGE - 1 {
        (1, 0)
    } else {
        (0, g - 1)
    }
}

#[inline]
const fn cell_index(lx: usize, ly: usize, lz: usize) -> usize {
    lx + LIGHT_EDGE * (ly + LIGHT_EDGE2 * lz / LIGHT_EDGE)
}

#[inline]
const fn beam_has(beam: [u64; 4], lx: usize, lz: usize) -> bool {
    let bit = lx + LIGHT_EDGE * lz;
    ((beam[bit >> 6] >> (bit & 63)) & 1) != 0
}

#[inline]
const fn bit_is_set(bits: &[u64; 64], idx: usize) -> bool {
    ((bits[idx >> 6] >> (idx & 63)) & 1) != 0
}

#[inline]
fn merge_rgb(cur: u16, r: u8, g: u8, b: u8) -> u16 {
    let cr = ((cur >> 8) & 0xF).max(u16::from(r & 0xF));
    let cg = ((cur >> 4) & 0xF).max(u16::from(g & 0xF));
    let cb = (cur & 0xF).max(u16::from(b & 0xF));
    (cur & 0xF000) | (cr << 8) | (cg << 4) | cb
}

#[inline]
const fn step_neighbor(
    slot: usize,
    idx: usize,
    lx: usize,
    ly: usize,
    lz: usize,
    dir: usize,
    nb_slots: &[usize; 6],
) -> (usize, usize) {
    match dir {
        0 => {
            if lx + 1 < LIGHT_EDGE {
                (slot, idx + 1)
            } else {
                (nb_slots[0], idx - (LIGHT_EDGE - 1))
            }
        }
        1 => {
            if lx > 0 {
                (slot, idx - 1)
            } else {
                (nb_slots[1], idx + (LIGHT_EDGE - 1))
            }
        }
        2 => {
            if ly + 1 < LIGHT_EDGE {
                (slot, idx + LIGHT_EDGE)
            } else {
                (nb_slots[2], idx - (LIGHT_EDGE - 1) * LIGHT_EDGE)
            }
        }
        3 => {
            if ly > 0 {
                (slot, idx - LIGHT_EDGE)
            } else {
                (nb_slots[3], idx + (LIGHT_EDGE - 1) * LIGHT_EDGE)
            }
        }
        4 => {
            if lz + 1 < LIGHT_EDGE {
                (slot, idx + LIGHT_EDGE2)
            } else {
                (nb_slots[4], idx - (LIGHT_EDGE - 1) * LIGHT_EDGE2)
            }
        }
        _ => {
            if lz > 0 {
                (slot, idx - LIGHT_EDGE2)
            } else {
                (nb_slots[5], idx + (LIGHT_EDGE - 1) * LIGHT_EDGE2)
            }
        }
    }
}

fn seed_boundary_inflow(
    slot: usize,
    dir: usize,
    my_opaque: &OpaqueMask,
    nb_light: &ChunkLight,
    slab: &mut [u16; LIGHT_VOLUME],
    queue: &mut Vec<(usize, u16)>,
) {
    for v in 0..LIGHT_EDGE {
        for u in 0..LIGHT_EDGE {
            let (my_idx, nb_idx) = match dir {
                0 => (cell_index(LIGHT_EDGE - 1, u, v), cell_index(0, u, v)),
                1 => (cell_index(0, u, v), cell_index(LIGHT_EDGE - 1, u, v)),
                2 => (cell_index(u, LIGHT_EDGE - 1, v), cell_index(u, 0, v)),
                3 => (cell_index(u, 0, v), cell_index(u, LIGHT_EDGE - 1, v)),
                4 => (cell_index(u, v, LIGHT_EDGE - 1), cell_index(u, v, 0)),
                _ => (cell_index(u, v, 0), cell_index(u, v, LIGHT_EDGE - 1)),
            };
            if my_opaque.is_opaque(my_idx) {
                continue;
            }
            let nb_val = nb_light.get(nb_idx);
            let ps = ((nb_val >> 12) & 0xF).saturating_sub(1);
            let pr = ((nb_val >> 8) & 0xF).saturating_sub(1);
            let pg = ((nb_val >> 4) & 0xF).saturating_sub(1);
            let pb = (nb_val & 0xF).saturating_sub(1);
            if ps == 0 && pr == 0 && pg == 0 && pb == 0 {
                continue;
            }
            let cur = slab[my_idx];
            let ns = ((cur >> 12) & 0xF).max(ps);
            let nr = ((cur >> 8) & 0xF).max(pr);
            let ng = ((cur >> 4) & 0xF).max(pg);
            let nb = (cur & 0xF).max(pb);
            let next_val = (ns << 12) | (nr << 8) | (ng << 4) | nb;
            if next_val != cur {
                slab[my_idx] = next_val;
                if ns > 1 || nr > 1 || ng > 1 || nb > 1 {
                    #[expect(clippy::cast_possible_truncation, reason = "my_idx < 4096")]
                    queue.push((slot, my_idx as u16));
                }
            }
        }
    }
}

fn seed_face_skylight(
    dir_from_sky: usize,
    nb_slot: usize,
    nb_opaque: &OpaqueMask,
    nb_slab: &mut [u16; LIGHT_VOLUME],
    queue: &mut Vec<(usize, u16)>,
) {
    for v in 0..LIGHT_EDGE {
        for u in 0..LIGHT_EDGE {
            let nidx = match dir_from_sky {
                0 => cell_index(0, u, v),
                1 => cell_index(LIGHT_EDGE - 1, u, v),
                3 => cell_index(u, LIGHT_EDGE - 1, v),
                4 => cell_index(u, v, 0),
                _ => cell_index(u, v, LIGHT_EDGE - 1),
            };
            if nb_opaque.is_opaque(nidx) {
                continue;
            }
            let cur = nb_slab[nidx];
            if (cur >> 12) < 14 {
                nb_slab[nidx] = (cur & 0x0FFF) | (14_u16 << 12);
                #[expect(clippy::cast_possible_truncation, reason = "nidx < 4096")]
                queue.push((nb_slot, nidx as u16));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use voxel::{NaturalId, VoxelSample};

    use super::*;

    #[test]
    fn uniform_sky_and_rock_fold_to_zero_heap_bytes() {
        let content = ContentRegistry::builtin_core();
        let air = ChunkData::uniform(VoxelSample::AIR);
        let rock = ChunkData::uniform(VoxelSample {
            natural: NaturalSample::saturated(NaturalId(3)),
            ..VoxelSample::AIR
        });

        let mut world = LightWorld::new();
        let top = ChunkCoord::new(0, 1, 0);
        let bot = ChunkCoord::new(0, 0, 0);
        world.upsert_summary(top, ChunkLightSummary::extract(&air, content));
        world.upsert_summary(bot, ChunkLightSummary::extract(&rock, content));
        let changed = world.relight_dirty(&[top, bot]);
        assert!(changed.contains(&top));

        assert_eq!(world.heap_bytes(), 0);
        assert_eq!(
            world.get_chunk_light(top),
            Some(&ChunkLight::Uniform(PACKED_SKY_MAX))
        );
        assert_eq!(world.get_chunk_light(bot), Some(&ChunkLight::Uniform(0)));
    }

    #[test]
    fn skylight_column_pass_blocks_below_roof_and_spreads_15m_into_cave() {
        let content = ContentRegistry::builtin_core();
        let stone = content.block_id_by_name("core:stone").unwrap();

        // 上层 cy=1 全实心石顶覆盖 z >= 1（保留 z=0 为洞口缺口），下层 cy=0 全空旷洞穴。
        let roof = ChunkData::from_fn(|idx| {
            let [_, y, z] = idx.coords();
            if y == 0 || y == 1 {
                if z >= 2 {
                    VoxelSample {
                        block: stone,
                        ..VoxelSample::AIR
                    }
                } else {
                    VoxelSample::AIR
                }
            } else {
                VoxelSample::AIR
            }
        });
        let cave = ChunkData::uniform(VoxelSample::AIR);

        let mut world = LightWorld::new();
        let c_roof = ChunkCoord::new(0, 1, 0);
        let c_cave = ChunkCoord::new(0, 0, 0);
        world.upsert_summary(c_roof, ChunkLightSummary::extract(&roof, content));
        world.upsert_summary(c_cave, ChunkLightSummary::extract(&cave, content));
        world.relight_dirty(&[c_roof, c_cave]);

        // lz=0 未被石顶覆盖，直接天光为 15；往洞穴深处 z 方向每 1m 衰减 1，直到 0。
        assert_eq!(world.sample_cell(c_cave, [8, 15, 0]).unwrap()[3], 15);
        assert_eq!(world.sample_cell(c_cave, [8, 15, 1]).unwrap()[3], 14);
        assert_eq!(world.sample_cell(c_cave, [8, 15, 2]).unwrap()[3], 13);
        assert_eq!(world.sample_cell(c_cave, [8, 15, 15]).unwrap()[3], 0);
        assert_eq!(world.sample_cell(c_cave, [8, 0, 15]).unwrap()[3], 0);
    }

    #[test]
    fn rgb_blocklight_decays_over_15_cells_and_mixes_max_channels() {
        let content = ContentRegistry::builtin_core();
        let lantern = content.block_id_by_name("core:lantern_stone").unwrap(); // [15, 11, 6]
        let crystal = content.block_id_by_name("core:glow_crystal").unwrap(); // [4, 12, 15]

        let chunk = ChunkData::from_fn(|idx| {
            let [x, y, z] = idx.coords();
            if x == 2 && y == 10 && z == 10 {
                VoxelSample {
                    block: lantern,
                    ..VoxelSample::AIR
                }
            } else if x == 10 && y == 10 && z == 10 {
                VoxelSample {
                    block: crystal,
                    ..VoxelSample::AIR
                }
            } else {
                VoxelSample::AIR
            }
        });

        let mut world = LightWorld::new();
        // 加一个实心屋顶阻断天光，专门测试纯粹 RGB 区块光照
        let roof = ChunkData::uniform(VoxelSample {
            block: content.block_id_by_name("core:stone").unwrap(),
            ..VoxelSample::AIR
        });
        let c_roof = ChunkCoord::new(0, 1, 0);
        let c = ChunkCoord::new(0, 0, 0);
        world.upsert_summary(c_roof, ChunkLightSummary::extract(&roof, content));
        world.upsert_summary(c, ChunkLightSummary::extract(&chunk, content));
        world.relight_dirty(&[c_roof, c]);

        // lantern 在 1m cell (1, 5, 5), crystal 在 (5, 5, 5)（距离 4m -> crystal 的 B=15-4=11 叠加至 lantern 处！）
        let at_lantern = world.sample_cell(c, [1, 5, 5]).unwrap();
        let at_crystal = world.sample_cell(c, [5, 5, 5]).unwrap();
        let mid = world.sample_cell(c, [3, 5, 5]).unwrap();
        let far = world.sample_cell(c, [15, 5, 5]).unwrap(); // 距 crystal 10 格

        assert_eq!(at_lantern, [15, 11, 11, 0]);
        assert_eq!(at_crystal, [11, 12, 15, 0]);
        // 中点距双方各 2m：lantern -> [13, 9, 4], crystal -> [2, 10, 13] => max = [13, 10, 13]
        assert_eq!(mid, [13, 10, 13, 0]);
        // 距 lantern(x=1) 14 格 -> R=15-14=1，距 crystal(x=5) 10 格 -> G=2, B=5 => [1, 2, 5, 0]
        assert_eq!(far, [1, 2, 5, 0]);
    }

    #[test]
    fn light_propagates_across_chunk_boundary_and_cleans_up_on_removal() {
        let content = ContentRegistry::builtin_core();
        let lantern = content.block_id_by_name("core:lantern_stone").unwrap();
        let stone = content.block_id_by_name("core:stone").unwrap();

        let c_roof0 = ChunkCoord::new(0, 1, 0);
        let c_roof1 = ChunkCoord::new(1, 1, 0);
        let c0 = ChunkCoord::new(0, 0, 0);
        let c1 = ChunkCoord::new(1, 0, 0);

        let roof = ChunkData::uniform(VoxelSample {
            block: stone,
            ..VoxelSample::AIR
        });
        let c0_with_lantern = ChunkData::from_fn(|idx| {
            let [x, y, z] = idx.coords();
            if x == 30 && y == 16 && z == 16 {
                VoxelSample {
                    block: lantern,
                    ..VoxelSample::AIR
                }
            } else {
                VoxelSample::AIR
            }
        });
        let air = ChunkData::uniform(VoxelSample::AIR);

        let mut world = LightWorld::new();
        for (coord, data) in [
            (c_roof0, &roof),
            (c_roof1, &roof),
            (c0, &c0_with_lantern),
            (c1, &air),
        ] {
            world.upsert_summary(coord, ChunkLightSummary::extract(data, content));
        }
        let changed = world.relight_dirty(&[c_roof0, c_roof1, c0, c1]);
        assert!(changed.contains(&c0));
        assert!(changed.contains(&c1));
        assert_eq!(world.sample_cell(c0, [15, 8, 8]).unwrap(), [15, 11, 6, 0]);
        assert_eq!(world.sample_cell(c1, [0, 8, 8]).unwrap(), [14, 10, 5, 0]);

        // 破坏灯笼石后应干净清除 c0 与跨块邻居 c1 的全部残留光
        world.upsert_summary(c0, ChunkLightSummary::extract(&air, content));
        let changed_after = world.relight_dirty(&[c0]);
        assert!(changed_after.contains(&c0));
        assert!(changed_after.contains(&c1));
        assert_eq!(world.get_chunk_light(c0), Some(&ChunkLight::Uniform(0)));
        assert_eq!(world.get_chunk_light(c1), Some(&ChunkLight::Uniform(0)));
    }

    #[test]
    fn one_meter_cell_opacity_keeps_partial_half_meter_solid_transmissive() {
        let content = ContentRegistry::builtin_core();
        let stone = content.block_id_by_name("core:stone").unwrap();

        // 0.5m 薄屋顶仅填充 y=0 一层，y=1 保持空气 -> 1.0m cell 非全实心 -> 透光；
        // 1.0m 厚屋顶同时填充 y=0 和 y=1 -> 1.0m cell 8/8 实心 -> 严格挡光。
        let thin_roof = ChunkData::from_fn(|idx| {
            if idx.coords()[1] == 0 {
                VoxelSample {
                    block: stone,
                    ..VoxelSample::AIR
                }
            } else {
                VoxelSample::AIR
            }
        });
        let thick_roof = ChunkData::from_fn(|idx| {
            if idx.coords()[1] <= 1 {
                VoxelSample {
                    block: stone,
                    ..VoxelSample::AIR
                }
            } else {
                VoxelSample::AIR
            }
        });

        let thin_sum = ChunkLightSummary::extract(&thin_roof, content);
        assert_eq!(thin_sum.opaque, OpaqueMask::AllAir);
        assert_eq!(thin_sum.col_blocked, [0; 4]);

        let thick_sum = ChunkLightSummary::extract(&thick_roof, content);
        assert_eq!(thick_sum.col_blocked, [u64::MAX; 4]);
    }
}
