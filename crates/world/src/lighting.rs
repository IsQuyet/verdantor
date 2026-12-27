//! 1.0m 粗粒度立体素光照引擎：天光垂直列穿透 + 有界 15 步 RGB 区块光照 BFS。
//!
//! 设计要点：
//! - 每格 `1.0m × 1.0m × 1.0m` 覆盖 `2 × 2 × 2` 个 0.5m 体素；
//! - `ChunkLight` 在全等值时自动折叠为 `Uniform(u16)`（零堆内存），仅混合块持有 8 KiB `Dense`；
//! - `ChunkLightSummary` 在 `Uniform` 空气/深岩块上同样保持零堆内存，且仅在 `8/8` 子体素全实心时才判定为不透明；
//! - 每次增量修改或热编辑仅重算受影响列与 `±1` 邻域（受 `15m < 16m` 传播上界严格保护），仅返回光场真实发生变化的区块供重构网。

use std::collections::{HashMap, HashSet};

use mesher::{
    LIGHT_CELL_EDGE, LIGHT_CELL_EDGE2, LIGHT_CELL_VOLUME, pack_light_u16, unpack_light_u16,
};
use voxel::{BRICK_VOLUME, BlockId, BrickIndex, BrickView, ChunkCoord, ChunkData, NaturalSample};

use crate::content::ContentRegistry;

pub const LIGHT_EDGE: usize = LIGHT_CELL_EDGE;
pub const LIGHT_EDGE2: usize = LIGHT_CELL_EDGE2;
pub const LIGHT_VOLUME: usize = LIGHT_CELL_VOLUME;

const PACKED_SKY_MAX: u16 = pack_light_u16(0, 0, 0, 15);
const FULL_SKY_BEAM: [u64; 4] = [u64::MAX; 4];
const SLAB_CACHE_CAP: usize = 512;

const DIRS: [(i64, i64, i64); 6] = [
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
];

/// 单个 L0 Chunk（16³ = 4,096 个 1.0m 光照格）面向 GPU 3D 环形光照体的紧凑切片载荷。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LightTileData {
    /// 整块均匀（零堆分配）：`rgba = [r, g, b, sky]`（0..=255），`valid = 0` 表示全暗不透明实心，`255` 表示有效格。
    Uniform { rgba: [u8; 4], valid: u8 },
    /// 混合块（布局为 `x + 16 * (y + 16 * z)`，与 `wgpu` 3D 纹理严格对齐）：`rgba` 16 KiB，`valid` 4 KiB。
    Dense {
        rgba: Box<[u8; LIGHT_VOLUME * 4]>,
        valid: Box<[u8; LIGHT_VOLUME]>,
    },
}

/// 单个 L0 Chunk 的增量光照更新（供客户端上传 3D 纹理子块并原位切换地下洞穴阴影投射）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LightChunkUpdate {
    pub coord: ChunkCoord,
    pub has_skylight: bool,
    pub data: LightTileData,
}

#[inline]
const fn packed_light_to_rgba8(packed: u16) -> [u8; 4] {
    [
        (((packed >> 8) & 15) as u8) * 17,
        (((packed >> 4) & 15) as u8) * 17,
        ((packed & 15) as u8) * 17,
        (((packed >> 12) & 15) as u8) * 17,
    ]
}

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
    #[inline]
    pub(crate) fn has_emitters(&self) -> bool {
        !self.emitters.is_empty()
    }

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

    /// 提取单 Chunk 16×16（1.0m 单元）天光列遮挡位掩码（与 [`Self::extract`] 语义逐位一致，零堆分配）。
    #[must_use]
    pub fn extract_col_blocked(chunk: &ChunkData) -> [u64; 4] {
        if let Some(uni) = chunk.uniform_value() {
            let is_solid = uni.block.0 != 0 || uni.natural.is_inside();
            return if is_solid { [u64::MAX; 4] } else { [0; 4] };
        }
        let mut col_blocked = [0_u64; 4];
        let mut nat_buf = [NaturalSample::AIR; 512];
        let mut blk_buf = [BlockId(0); 512];

        for brick in BrickIndex::all() {
            let [bx, _by, bz] = brick.coords().map(usize::from);
            let nat_view = chunk.natural_brick(brick);
            let blk_view = chunk.block_brick(brick);
            if matches!(
                (nat_view, blk_view),
                (BrickView::Uniform(n), BrickView::Uniform(b)) if b.0 == 0 && !n.is_inside()
            ) {
                continue;
            }
            if matches!(
                (nat_view, blk_view),
                (BrickView::Uniform(n), BrickView::Uniform(b)) if b.0 != 0 || n.is_inside()
            ) {
                for cz in 0..4 {
                    let lz = bz * 4 + cz;
                    for cx in 0..4 {
                        let lx = bx * 4 + cx;
                        let cbit = lx + LIGHT_EDGE * lz;
                        col_blocked[cbit >> 6] |= 1_u64 << (cbit & 63);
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
                for cx in 0..4 {
                    let lx = bx * 4 + cx;
                    let cbit = lx + LIGHT_EDGE * lz;
                    let word = cbit >> 6;
                    let mask = 1_u64 << (cbit & 63);
                    if (col_blocked[word] & mask) != 0 {
                        continue;
                    }
                    let sub_vx = cx * 2;
                    'cy_loop: for cy in 0..4 {
                        let sub_vy = cy * 2;
                        let mut solid_count = 0_u8;
                        for dz in 0..2 {
                            let z_off = 8 * (sub_vz + dz);
                            for dy in 0..2 {
                                let yz_off = 8 * ((sub_vy + dy) + z_off);
                                for dx in 0..2 {
                                    let b_idx = (sub_vx + dx) + yz_off;
                                    let is_solid =
                                        blk_buf[b_idx].0 != 0 || nat_buf[b_idx].is_inside();
                                    solid_count += u8::from(is_solid);
                                }
                            }
                        }
                        if solid_count == 8 {
                            col_blocked[word] |= mask;
                            break 'cy_loop;
                        }
                    }
                }
            }
        }
        col_blocked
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

    /// 就地从 `cells` 更新光照（自动折叠 `Uniform` 并在 `Dense` 保持时零堆分配复用缓冲区），返回是否发生实际变化。
    pub fn update_from_cells(&mut self, cells: &[u16; LIGHT_VOLUME]) -> bool {
        let first = cells[0];
        if cells.iter().all(|&v| v == first) {
            let next = Self::Uniform(first);
            if *self == next {
                return false;
            }
            *self = next;
            return true;
        }
        match self {
            Self::Dense(buf) => {
                if buf.as_ref() == cells {
                    return false;
                }
                buf.copy_from_slice(cells);
                true
            }
            Self::Uniform(_) => {
                *self = Self::from_cells(cells);
                true
            }
        }
    }

    #[inline]
    #[must_use]
    pub fn has_any_rgb(&self) -> bool {
        match self {
            Self::Uniform(v) => (v & 0x0FFF) != 0,
            Self::Dense(arr) => arr.iter().any(|&v| (v & 0x0FFF) != 0),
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
    /// 当前光照切片（含 `light` 与 `summary.opaque` 有效掩码）的单调版本号；首次载入为 `1`。
    revision: u64,
    /// 最近一次向渲染层推送的版本号；`0` 表示尚未完成首次推送。
    pushed_revision: u64,
}

#[inline]
fn bump_entry_revision(entry: &mut ChunkLightEntry, unpushed_count: &mut usize) {
    if entry.pushed_revision == entry.revision {
        *unpushed_count += 1;
    }
    entry.revision = entry.revision.wrapping_add(1);
    if entry.revision == 0 {
        entry.revision = 1;
    }
    if entry.revision == entry.pushed_revision {
        entry.revision = entry.revision.wrapping_add(1);
    }
}

/// 全世界 L0 1.0m 光照图存储与增量传播求解器。
#[derive(Default)]
pub struct LightWorld {
    entries: HashMap<ChunkCoord, ChunkLightEntry>,
    /// 每个 `(cx, cz)` 垂直列内已加载的 `cy`（始终维持降序排列以加速自顶向下天光穿透）。
    columns: HashMap<(i64, i64), Vec<i64>>,
    unpushed_count: usize,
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

    /// 是否存在尚未推送（首次加载或光场/不透明掩码已更新）的光照切片。
    #[must_use]
    pub fn has_unpushed_tiles(&self) -> bool {
        self.unpushed_count > 0
    }

    /// 当前待推送光照切片数量。
    #[must_use]
    pub fn unpushed_tile_count(&self) -> usize {
        self.unpushed_count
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
            if existing.summary.opaque != summary.opaque {
                bump_entry_revision(existing, &mut self.unpushed_count);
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
                revision: 1,
                pushed_revision: 0,
            },
        );
        self.unpushed_count += 1;
        true
    }

    /// 卸载某 Chunk 并返回因邻接/天光丢失需要重新求解的已加载相关 Chunk 种子。
    pub fn remove_chunk(&mut self, coord: ChunkCoord) -> Vec<ChunkCoord> {
        let Some(removed) = self.entries.remove(&coord) else {
            return Vec::new();
        };
        if removed.pushed_revision != removed.revision {
            self.unpushed_count -= 1;
        }
        let mut dirty = Vec::new();
        if let Some(ys) = self.columns.get_mut(&(coord.x, coord.z)) {
            ys.retain(|&y| y != coord.y);
            let blocked_any_sky = removed
                .sky_in
                .iter()
                .zip(removed.summary.col_blocked.iter())
                .any(|(&s, &b)| (s & b) != 0);
            if blocked_any_sky {
                for &y in ys.iter().filter(|&&y| y < coord.y) {
                    let below = ChunkCoord::new(coord.x, y, coord.z);
                    if let Some(e) = self.entries.get(&below) {
                        dirty.push(below);
                        if matches!(e.summary.opaque, OpaqueMask::AllOpaque)
                            && e.summary.emitters.is_empty()
                        {
                            break;
                        }
                    }
                }
            }
            if ys.is_empty() {
                self.columns.remove(&(coord.x, coord.z));
            }
        }

        // 无发光体且处于满天光纯空气或深地底全实心块：卸载不影响任何邻域或下层，O(1) 返回空集合。
        if removed.summary.emitters.is_empty()
            && ((matches!(removed.summary.opaque, OpaqueMask::AllAir)
                && removed.light == ChunkLight::Uniform(PACKED_SKY_MAX))
                || (matches!(removed.summary.opaque, OpaqueMask::AllOpaque)
                    && removed.sky_in == [0; 4]))
        {
            return Vec::new();
        }

        if !removed.summary.emitters.is_empty() || removed.light.has_any_rgb() {
            for (dir, (dx, dy, dz)) in DIRS.into_iter().enumerate() {
                if (!removed.summary.emitters.is_empty() || face_has_rgb(&removed.light, dir))
                    && let Some(nb) = coord.offset(dx, dy, dz)
                    && let Some(nb_entry) = self.entries.get(&nb)
                    && !(matches!(nb_entry.summary.opaque, OpaqueMask::AllOpaque)
                        && nb_entry.summary.emitters.is_empty())
                {
                    dirty.push(nb);
                }
            }
        }
        dirty
    }

    /// 只读读取已注册区块的 16×16 天光列遮挡位掩码（若存在）。
    #[must_use]
    pub fn summary_col_blocked(&self, coord: ChunkCoord) -> Option<[u64; 4]> {
        self.entries.get(&coord).map(|e| e.summary.col_blocked)
    }

    /// 判断当前已驻留光照列 `(coord.x, coord.z)` 中是否存在位于 `coord.y` 以下的区块（供非 L0 远端编辑触发下层天光重算）。
    #[must_use]
    pub fn has_column_below(&self, coord: ChunkCoord) -> bool {
        self.columns
            .get(&(coord.x, coord.z))
            .is_some_and(|ys| ys.last().is_some_and(|&min_y| min_y < coord.y))
    }

    /// 对受影响的区块列表执行列天光更新与有界 15 步 3D BFS（无外部未驻留遮挡源；独立单测兼容入口）。
    pub fn relight_dirty(&mut self, dirty_coords: &[ChunkCoord]) -> Vec<ChunkCoord> {
        self.relight_dirty_with_sky_occlusion(dirty_coords, |_, _, _, _, _| [0; 4])
    }

    /// 对受影响的区块列表执行列天光更新与有界 15 步 3D BFS，返回 `ChunkLight` 真实发生变化的区块坐标。
    ///
    /// `sky_occlusion(cx, cz, y_lo, y_hi_incl, remaining_beam)` 为未驻留于 `LightWorld` 的上方区块区间
    /// `[y_lo, y_hi_incl]`（`None` 表示直至正无穷高空）提供由程序化地形场与 `VdbVolume` 摘要共同决定的
    /// 16×16 天光遮挡位掩码，彻底解耦天光基线与视觉 `L0` 驻留。
    pub fn relight_dirty_with_sky_occlusion<F>(
        &mut self,
        dirty_coords: &[ChunkCoord],
        mut sky_occlusion: F,
    ) -> Vec<ChunkCoord>
    where
        F: FnMut(i64, i64, i64, Option<i64>, [u64; 4]) -> [u64; 4],
    {
        if dirty_coords.is_empty() || self.entries.is_empty() {
            return Vec::new();
        }

        let mut epicenters = HashSet::with_capacity(dirty_coords.len());
        let mut touched_cols = HashSet::with_capacity(dirty_coords.len());
        for &coord in dirty_coords {
            touched_cols.insert((coord.x, coord.z));
            if let Some(entry) = self.entries.get(&coord)
                && !is_settled_dark_opaque(entry)
            {
                epicenters.insert(coord);
            }
        }

        // 1. 仅对受影响的 (cx, cz) 垂直列自顶向下更新直接天光入射掩码，并对未驻留空隙/列顶查外部权威遮挡。
        for (cx, cz) in touched_cols {
            let Some(ys) = self.columns.get(&(cx, cz)) else {
                continue;
            };
            let mut beam = FULL_SKY_BEAM;
            let mut prev_loaded_y: Option<i64> = None;
            for &cy in ys {
                if beam != [0; 4] {
                    let gap_lo = cy.saturating_add(1);
                    let has_gap = match prev_loaded_y {
                        None => cy < i64::MAX,
                        Some(prev_y) => prev_y > gap_lo,
                    };
                    if has_gap {
                        let gap_hi = prev_loaded_y.map(|prev_y| prev_y - 1);
                        let blocked = sky_occlusion(cx, cz, gap_lo, gap_hi, beam);
                        for (b, &blk) in beam.iter_mut().zip(blocked.iter()) {
                            *b &= !blk;
                        }
                    }
                }
                prev_loaded_y = Some(cy);

                let c = ChunkCoord::new(cx, cy, cz);
                let Some(entry) = self.entries.get_mut(&c) else {
                    continue;
                };
                if entry.sky_in != beam {
                    let delta = [
                        entry.sky_in[0] ^ beam[0],
                        entry.sky_in[1] ^ beam[1],
                        entry.sky_in[2] ^ beam[2],
                        entry.sky_in[3] ^ beam[3],
                    ];
                    entry.sky_in = beam;
                    if !is_settled_dark_opaque(entry)
                        && sky_change_affects_chunk(&entry.summary.opaque, delta)
                    {
                        epicenters.insert(c);
                    }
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

        // 2. 构建局部重算域 D，跳过无发光体 AllOpaque 与无 RGB 威胁的满天光 AllAir 块；
        //    纯天光震中（震中及邻域均无发光体或现存 RGB 光）仅扩展 6-面直接邻域而非 27 块全展开。
        let mut changed = Vec::new();
        let mut domain_set = HashSet::with_capacity(epicenters.len() * 6);
        let any_ep_has_emitters = epicenters.iter().any(|ep| {
            self.entries
                .get(ep)
                .is_some_and(|e| !e.summary.emitters.is_empty())
        });
        for &ep in &epicenters {
            if has_rgb_in_cube(&self.entries, ep) {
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
            } else {
                domain_set.insert(ep);
                for (dx, dy, dz) in DIRS {
                    if let Some(nb) = ep.offset(dx, dy, dz)
                        && self.entries.contains_key(&nb)
                    {
                        domain_set.insert(nb);
                    }
                }
            }
        }

        let mut domain_coords = Vec::with_capacity(domain_set.len());
        for coord in domain_set {
            let Some(entry) = self.entries.get(&coord) else {
                continue;
            };
            if matches!(entry.summary.opaque, OpaqueMask::AllOpaque)
                && entry.summary.emitters.is_empty()
            {
                if entry.light != ChunkLight::Uniform(0)
                    && let Some(e) = self.entries.get_mut(&coord)
                {
                    e.light = ChunkLight::Uniform(0);
                    bump_entry_revision(e, &mut self.unpushed_count);
                    changed.push(coord);
                }
                continue;
            }
            if matches!(entry.summary.opaque, OpaqueMask::AllAir)
                && entry.sky_in == FULL_SKY_BEAM
                && entry.summary.emitters.is_empty()
                && !any_ep_has_emitters
                && !entry.light.has_any_rgb()
                && !has_rgb_in_cube(&self.entries, coord)
            {
                if entry.light != ChunkLight::Uniform(PACKED_SKY_MAX)
                    && let Some(e) = self.entries.get_mut(&coord)
                {
                    e.light = ChunkLight::Uniform(PACKED_SKY_MAX);
                    bump_entry_revision(e, &mut self.unpushed_count);
                    changed.push(coord);
                }
                continue;
            }
            domain_coords.push(coord);
        }

        let n = domain_coords.len();
        if n == 0 {
            return changed;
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

        // 3–4. 分离不可变 entries 借用与可变 scratch_slabs/queue 借用，BFS 内层零 HashMap 查找。
        solve_light_domain(
            &self.entries,
            &domain_coords,
            &neighbor_slots,
            &mut self.scratch_slabs,
            &mut self.queue,
        );

        // 5. 就地写回并自动折叠为 Uniform，仅收集真实发生光照变化的 ChunkCoord。
        for (slot, &coord) in domain_coords.iter().enumerate() {
            let entry = self
                .entries
                .get_mut(&coord)
                .expect("domain_coords 均在 entries 内");
            if entry.light.update_from_cells(&self.scratch_slabs[slot]) {
                bump_entry_revision(entry, &mut self.unpushed_count);
                changed.push(coord);
            }
        }

        if self.scratch_slabs.len() > SLAB_CACHE_CAP {
            self.scratch_slabs.truncate(SLAB_CACHE_CAP);
            self.scratch_slabs.shrink_to_fit();
        }
        changed
    }

    #[inline]
    pub(crate) fn chunk_has_rgb_or_emitters(&self, coord: ChunkCoord) -> bool {
        self.entries
            .get(&coord)
            .is_some_and(|e| !e.summary.emitters.is_empty() || e.light.has_any_rgb())
    }

    /// 提取单 Chunk 面向 GPU 3D 环形光照体的紧凑切片与天光存在判定（纯均匀块零堆分配）。
    #[must_use]
    pub fn build_tile_update(&self, coord: ChunkCoord) -> Option<LightChunkUpdate> {
        let entry = self.entries.get(&coord)?;
        Some(build_tile_update_from_entry(coord, entry))
    }

    /// 若该区块当前光照版本尚未推送至渲染层，则提取切片并同步标记已推送；已最新则返回 `None`。
    #[must_use]
    pub fn take_tile_update_if_unpushed(&mut self, coord: ChunkCoord) -> Option<LightChunkUpdate> {
        let entry = self.entries.get_mut(&coord)?;
        if entry.pushed_revision == entry.revision {
            return None;
        }
        let tile = build_tile_update_from_entry(coord, entry);
        entry.pushed_revision = entry.revision;
        self.unpushed_count -= 1;
        Some(tile)
    }

    /// 排空并标记全部尚未推送的光照切片（供全量收敛兜底或内容规则切换后同步刷新）。
    pub fn drain_unpushed_tile_updates(&mut self) -> Vec<LightChunkUpdate> {
        if self.unpushed_count == 0 {
            return Vec::new();
        }
        let mut tiles = Vec::with_capacity(self.unpushed_count);
        for (&coord, entry) in &mut self.entries {
            if entry.pushed_revision != entry.revision {
                tiles.push(build_tile_update_from_entry(coord, entry));
                entry.pushed_revision = entry.revision;
                self.unpushed_count -= 1;
            }
        }
        tiles
    }
}

fn build_tile_update_from_entry(coord: ChunkCoord, entry: &ChunkLightEntry) -> LightChunkUpdate {
    match (&entry.light, &entry.summary.opaque) {
        (ChunkLight::Uniform(packed), OpaqueMask::AllAir) => LightChunkUpdate {
            coord,
            has_skylight: (*packed >> 12) > 0,
            data: LightTileData::Uniform {
                rgba: packed_light_to_rgba8(*packed),
                valid: 255,
            },
        },
        (ChunkLight::Uniform(packed), OpaqueMask::AllOpaque) => LightChunkUpdate {
            coord,
            has_skylight: (*packed >> 12) > 0,
            data: LightTileData::Uniform {
                rgba: packed_light_to_rgba8(*packed),
                valid: if *packed == 0 { 0 } else { 255 },
            },
        },
        _ => {
            let mut rgba: Box<[u8; LIGHT_VOLUME * 4]> = vec![0_u8; LIGHT_VOLUME * 4]
                .into_boxed_slice()
                .try_into()
                .expect("长度与 LIGHT_VOLUME * 4 严格相等");
            let mut valid: Box<[u8; LIGHT_VOLUME]> = vec![0_u8; LIGHT_VOLUME]
                .into_boxed_slice()
                .try_into()
                .expect("长度与 LIGHT_VOLUME 严格相等");
            let mut has_skylight = false;
            for idx in 0..LIGHT_VOLUME {
                let packed = entry.light.get(idx);
                if (packed >> 12) > 0 {
                    has_skylight = true;
                }
                let c = packed_light_to_rgba8(packed);
                let base = idx * 4;
                rgba[base] = c[0];
                rgba[base + 1] = c[1];
                rgba[base + 2] = c[2];
                rgba[base + 3] = c[3];
                let is_opaque = entry.summary.opaque.is_opaque(idx);
                valid[idx] = if is_opaque && packed == 0 { 0 } else { 255 };
            }
            LightChunkUpdate {
                coord,
                has_skylight,
                data: LightTileData::Dense { rgba, valid },
            }
        }
    }
}

#[inline]
fn has_rgb_in_cube(entries: &HashMap<ChunkCoord, ChunkLightEntry>, center: ChunkCoord) -> bool {
    for dz in -1_i64..=1 {
        for dy in -1_i64..=1 {
            for dx in -1_i64..=1 {
                if let Some(nb) = center.offset(dx, dy, dz)
                    && let Some(e) = entries.get(&nb)
                    && (!e.summary.emitters.is_empty() || e.light.has_any_rgb())
                {
                    return true;
                }
            }
        }
    }
    false
}

#[inline]
fn is_settled_dark_opaque(entry: &ChunkLightEntry) -> bool {
    matches!(entry.summary.opaque, OpaqueMask::AllOpaque)
        && entry.summary.emitters.is_empty()
        && entry.light == ChunkLight::Uniform(0)
}

#[inline]
fn sky_change_affects_chunk(opaque: &OpaqueMask, delta: [u64; 4]) -> bool {
    match opaque {
        OpaqueMask::AllAir => true,
        OpaqueMask::AllOpaque => false,
        OpaqueMask::Mixed(bits) => {
            for (w, mut mask) in delta.into_iter().enumerate() {
                while mask != 0 {
                    let b = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let col = (w << 6) | b;
                    let lx = col & 15;
                    let lz = col >> 4;
                    if !bit_is_set(bits, cell_index(lx, LIGHT_EDGE - 1, lz)) {
                        return true;
                    }
                }
            }
            false
        }
    }
}

fn face_has_rgb(light: &ChunkLight, dir: usize) -> bool {
    match light {
        ChunkLight::Uniform(v) => (v & 0x0FFF) != 0,
        ChunkLight::Dense(arr) => {
            for v in 0..LIGHT_EDGE {
                for u in 0..LIGHT_EDGE {
                    let idx = match dir {
                        0 => cell_index(LIGHT_EDGE - 1, u, v),
                        1 => cell_index(0, u, v),
                        2 => cell_index(u, LIGHT_EDGE - 1, v),
                        3 => cell_index(u, 0, v),
                        4 => cell_index(u, v, LIGHT_EDGE - 1),
                        _ => cell_index(u, v, 0),
                    };
                    if (arr[idx] & 0x0FFF) != 0 {
                        return true;
                    }
                }
            }
            false
        }
    }
}

fn solve_light_domain(
    entries: &HashMap<ChunkCoord, ChunkLightEntry>,
    domain_coords: &[ChunkCoord],
    neighbor_slots: &[[usize; 6]],
    scratch_slabs: &mut [Box<[u16; LIGHT_VOLUME]>],
    queue: &mut Vec<(usize, u16)>,
) {
    let n = domain_coords.len();
    let domain_entries: Vec<&ChunkLightEntry> = domain_coords.iter().map(|c| &entries[c]).collect();

    // 3. 写入直接垂直天光 + 稀疏自发光种子，并记录每列天光15底界 `stop_ly` 以裁剪水平起爆扫描。
    queue.clear();
    let mut uniform_sky15 = vec![false; n];
    let mut stop_lys = vec![[LIGHT_EDGE as u8; LIGHT_EDGE2]; n];
    for slot in 0..n {
        let entry = domain_entries[slot];
        let slab = &mut scratch_slabs[slot];
        let stop_col = &mut stop_lys[slot];

        match &entry.summary.opaque {
            OpaqueMask::AllAir => {
                if entry.sky_in == FULL_SKY_BEAM {
                    slab.fill(PACKED_SKY_MAX);
                    uniform_sky15[slot] = true;
                    stop_col.fill(0);
                } else {
                    for lz in 0..LIGHT_EDGE {
                        for lx in 0..LIGHT_EDGE {
                            if beam_has(entry.sky_in, lx, lz) {
                                stop_col[lx + LIGHT_EDGE * lz] = 0;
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
                        let mut lowest = LIGHT_EDGE as u8;
                        for ly in (0..LIGHT_EDGE).rev() {
                            let idx = cell_index(lx, ly, lz);
                            if bit_is_set(opaque_bits, idx) {
                                break;
                            }
                            slab[idx] = PACKED_SKY_MAX;
                            #[expect(clippy::cast_possible_truncation, reason = "ly < 16")]
                            {
                                lowest = ly as u8;
                            }
                        }
                        stop_col[lx + LIGHT_EDGE * lz] = lowest;
                    }
                }
            }
        }

        for &(cell_idx, [r, g, b]) in &entry.summary.emitters {
            let cur = slab[usize::from(cell_idx)];
            let merged = merge_rgb(cur, r, g, b);
            slab[usize::from(cell_idx)] = merged;
            if r > 1 || g > 1 || b > 1 {
                queue.push((slot, cell_idx));
            }
        }
    }

    // 3b. 对非全实心块执行外部已收敛邻域回流与天光水平/边缘扩散起爆点采集。
    for slot in 0..n {
        let coord = domain_coords[slot];
        let entry = domain_entries[slot];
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
            let Some(nb_entry) = entries.get(&nb_coord) else {
                continue;
            };
            seed_boundary_inflow(
                slot,
                dir,
                &entry.summary.opaque,
                &nb_entry.light,
                &mut scratch_slabs[slot],
                queue,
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
                let nb_entry = domain_entries[ns];
                if matches!(nb_entry.summary.opaque, OpaqueMask::AllOpaque) {
                    continue;
                }
                seed_face_skylight(
                    dir,
                    ns,
                    &nb_entry.summary.opaque,
                    &mut scratch_slabs[ns],
                    queue,
                );
            }
            continue;
        }

        let nb_slots = neighbor_slots[slot];
        for lz in 0..LIGHT_EDGE {
            for lx in 0..LIGHT_EDGE {
                let my_stop = usize::from(stop_lys[slot][lx + LIGHT_EDGE * lz]);
                if my_stop >= LIGHT_EDGE {
                    continue;
                }
                for dir in [0_usize, 1, 4, 5] {
                    let (ns, nlx, nlz) = match dir {
                        0 if lx + 1 < LIGHT_EDGE => (slot, lx + 1, lz),
                        0 => (nb_slots[0], 0, lz),
                        1 if lx > 0 => (slot, lx - 1, lz),
                        1 => (nb_slots[1], LIGHT_EDGE - 1, lz),
                        4 if lz + 1 < LIGHT_EDGE => (slot, lx, lz + 1),
                        4 => (nb_slots[4], lx, 0),
                        _ if lz > 0 => (slot, lx, lz - 1),
                        _ => (nb_slots[5], lx, LIGHT_EDGE - 1),
                    };
                    if ns == usize::MAX {
                        continue;
                    }
                    let nb_stop = usize::from(stop_lys[ns][nlx + LIGHT_EDGE * nlz]);
                    if nb_stop <= my_stop {
                        continue;
                    }
                    let nb_opaque = &domain_entries[ns].summary.opaque;
                    let top_check = nb_stop.min(LIGHT_EDGE);
                    for ly in my_stop..top_check {
                        let nidx = cell_index(nlx, ly, nlz);
                        if nb_opaque.is_opaque(nidx) {
                            continue;
                        }
                        let cur = scratch_slabs[ns][nidx];
                        if (cur >> 12) < 14 {
                            scratch_slabs[ns][nidx] = (cur & 0x0FFF) | (14_u16 << 12);
                            #[expect(clippy::cast_possible_truncation, reason = "nidx < 4096")]
                            queue.push((ns, nidx as u16));
                        }
                    }
                }
            }
        }
    }

    // 4. 有界 15 步 6-邻接 4 通道统一 BFS（零 HashMap 查找）。
    let mut head = 0_usize;
    while head < queue.len() {
        let (slot, idx_u16) = queue[head];
        head += 1;
        let idx = usize::from(idx_u16);
        let val = scratch_slabs[slot][idx];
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
            if domain_entries[ns].summary.opaque.is_opaque(nidx) {
                continue;
            }
            merge_light_cell(&mut scratch_slabs[ns], ns, nidx, ps, pr, pg, pb, queue);
        }
    }
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "热点内层传播助手直接传入 4 个衰减通道与输出队列以避免结构体装箱开销"
)]
fn merge_light_cell(
    slab: &mut [u16; LIGHT_VOLUME],
    slot: usize,
    idx: usize,
    ps: u16,
    pr: u16,
    pg: u16,
    pb: u16,
    queue: &mut Vec<(usize, u16)>,
) {
    let cur = slab[idx];
    let ns_s = ((cur >> 12) & 0xF).max(ps);
    let ns_r = ((cur >> 8) & 0xF).max(pr);
    let ns_g = ((cur >> 4) & 0xF).max(pg);
    let ns_b = (cur & 0xF).max(pb);
    let next_val = (ns_s << 12) | (ns_r << 8) | (ns_g << 4) | ns_b;
    if next_val != cur {
        slab[idx] = next_val;
        if ns_s > 1 || ns_r > 1 || ns_g > 1 || ns_b > 1 {
            #[expect(clippy::cast_possible_truncation, reason = "idx < 4096")]
            queue.push((slot, idx as u16));
        }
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
    match nb_light {
        ChunkLight::Uniform(0) => {}
        ChunkLight::Uniform(nb_val) => {
            if *nb_val == PACKED_SKY_MAX && dir == 2 {
                return;
            }
            let ps = ((*nb_val >> 12) & 0xF).saturating_sub(1);
            let pr = ((*nb_val >> 8) & 0xF).saturating_sub(1);
            let pg = ((*nb_val >> 4) & 0xF).saturating_sub(1);
            let pb = (*nb_val & 0xF).saturating_sub(1);
            if ps == 0 && pr == 0 && pg == 0 && pb == 0 {
                return;
            }
            for v in 0..LIGHT_EDGE {
                for u in 0..LIGHT_EDGE {
                    let my_idx = match dir {
                        0 => cell_index(LIGHT_EDGE - 1, u, v),
                        1 => cell_index(0, u, v),
                        2 => cell_index(u, LIGHT_EDGE - 1, v),
                        3 => cell_index(u, 0, v),
                        4 => cell_index(u, v, LIGHT_EDGE - 1),
                        _ => cell_index(u, v, 0),
                    };
                    if my_opaque.is_opaque(my_idx) {
                        continue;
                    }
                    merge_light_cell(slab, slot, my_idx, ps, pr, pg, pb, queue);
                }
            }
        }
        ChunkLight::Dense(arr) => {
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
                    let nb_val = arr[nb_idx];
                    let ps = ((nb_val >> 12) & 0xF).saturating_sub(1);
                    let pr = ((nb_val >> 8) & 0xF).saturating_sub(1);
                    let pg = ((nb_val >> 4) & 0xF).saturating_sub(1);
                    let pb = (nb_val & 0xF).saturating_sub(1);
                    if ps == 0 && pr == 0 && pg == 0 && pb == 0 {
                        continue;
                    }
                    merge_light_cell(slab, slot, my_idx, ps, pr, pg, pb, queue);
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

    #[test]
    fn remove_chunk_fast_paths_skip_open_sky_and_deep_rock_but_relight_unblocked_cave_and_rgb() {
        let content = ContentRegistry::builtin_core();
        let stone = content.block_id_by_name("core:stone").unwrap();
        let lantern = content.block_id_by_name("core:lantern_stone").unwrap();

        let air = ChunkData::uniform(VoxelSample::AIR);
        let rock = ChunkData::uniform(VoxelSample {
            block: stone,
            ..VoxelSample::AIR
        });
        let lantern_chunk = ChunkData::from_fn(|idx| {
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

        let mut world = LightWorld::new();
        let c_top_air = ChunkCoord::new(0, 2, 0);
        let c_mid_roof = ChunkCoord::new(0, 1, 0);
        let c_bot_cave = ChunkCoord::new(0, 0, 0);
        let c_deep_rock = ChunkCoord::new(0, -1, 0);
        let c_side_air = ChunkCoord::new(1, 0, 0);
        let c_side_roof = ChunkCoord::new(1, 1, 0);

        for (coord, data) in [
            (c_top_air, &air),
            (c_mid_roof, &rock),
            (c_bot_cave, &lantern_chunk),
            (c_deep_rock, &rock),
            (c_side_roof, &rock),
            (c_side_air, &air),
        ] {
            world.upsert_summary(coord, ChunkLightSummary::extract(data, content));
        }
        world.relight_dirty(&[
            c_top_air,
            c_mid_roof,
            c_bot_cave,
            c_deep_rock,
            c_side_roof,
            c_side_air,
        ]);

        // 1. 卸载满天光纯空气与深地底全实心块均 O(1) 返回空集合。
        assert!(world.remove_chunk(c_top_air).is_empty());
        assert!(world.remove_chunk(c_deep_rock).is_empty());

        // 2. 卸载遮挡下方洞穴的顶盖块时，必须通知下方洞穴重算并恢复满天光。
        let unblocked_dirty = world.remove_chunk(c_mid_roof);
        assert!(unblocked_dirty.contains(&c_bot_cave));
        world.relight_dirty(&unblocked_dirty);
        assert_eq!(world.sample_cell(c_bot_cave, [8, 8, 8]).unwrap()[3], 15);

        // 3. 卸载含 RGB 发光体的块时，必须通知邻接非实心块并清零残留 RGB 光照。
        assert!(world.sample_cell(c_side_air, [0, 8, 8]).unwrap()[0] > 0);
        let rgb_dirty = world.remove_chunk(c_bot_cave);
        assert!(rgb_dirty.contains(&c_side_air));
        world.relight_dirty(&rgb_dirty);
        assert_eq!(world.sample_cell(c_side_air, [0, 8, 8]).unwrap(), [0; 4]);

        // 4. `build_tile_update`：纯满天光空气折叠为 Uniform(valid=255, has_skylight=true)，纯暗实心为 Uniform(valid=0, has_skylight=false)。
        let mut sky_world = LightWorld::new();
        let s0 = ChunkCoord::new(0, 0, 0);
        let s_rock = ChunkCoord::new(1, 0, 0);
        sky_world.upsert_summary(s0, ChunkLightSummary::extract(&air, content));
        sky_world.upsert_summary(s_rock, ChunkLightSummary::extract(&rock, content));
        sky_world.relight_dirty(&[s0, s_rock]);
        let sky_tile = sky_world.build_tile_update(s0).unwrap();
        assert!(sky_tile.has_skylight);
        assert_eq!(
            sky_tile.data,
            LightTileData::Uniform {
                rgba: [0, 0, 0, 255],
                valid: 255
            }
        );
        let rock_tile = sky_world.build_tile_update(s_rock).unwrap();
        assert!(!rock_tile.has_skylight);
        assert_eq!(
            rock_tile.data,
            LightTileData::Uniform {
                rgba: [0, 0, 0, 0],
                valid: 0
            }
        );
    }

    #[test]
    fn light_tile_push_revisions_track_initial_dark_opaque_and_dark_cave_valid_mask_changes() {
        let content = ContentRegistry::builtin_core();
        let stone = content.block_id_by_name("core:stone").unwrap();
        let rock = ChunkData::uniform(VoxelSample {
            block: stone,
            ..VoxelSample::AIR
        });
        let c_roof = ChunkCoord::new(0, 1, 0);
        let c_deep = ChunkCoord::new(0, 0, 0);

        let mut world = LightWorld::new();
        assert!(!world.has_unpushed_tiles());
        assert!(world.upsert_summary(c_roof, ChunkLightSummary::extract(&rock, content)));
        assert!(world.upsert_summary(c_deep, ChunkLightSummary::extract(&rock, content)));
        assert_eq!(world.unpushed_tile_count(), 2);

        // 纯暗不透明块即使 relight_dirty 不产生光值变化，首次推送仍必须产出有效切片。
        let changed = world.relight_dirty(&[c_roof, c_deep]);
        assert!(changed.is_empty());
        let deep_initial = world
            .take_tile_update_if_unpushed(c_deep)
            .expect("纯暗块首次必须待推送");
        assert_eq!(
            deep_initial.data,
            LightTileData::Uniform {
                rgba: [0, 0, 0, 0],
                valid: 0
            }
        );
        assert!(world.take_tile_update_if_unpushed(c_deep).is_none());
        assert_eq!(world.unpushed_tile_count(), 1);

        // 在无光深洞内挖空 1m 单元：ChunkLight 仍为全暗 Uniform(0)，但 opaque 掩码变化导致 valid 改变，必须待推送。
        let dug_cave = ChunkData::from_fn(|idx| {
            let [x, y, z] = idx.coords();
            if x < 2 && y < 2 && z < 2 {
                VoxelSample::AIR
            } else {
                VoxelSample {
                    block: stone,
                    ..VoxelSample::AIR
                }
            }
        });
        assert!(world.upsert_summary(c_deep, ChunkLightSummary::extract(&dug_cave, content)));
        assert_eq!(world.unpushed_tile_count(), 2);
        let _ = world.relight_dirty(&[c_deep]);
        let dug_tile = world
            .take_tile_update_if_unpushed(c_deep)
            .expect("暗洞挖空改变 valid 掩码后必须再次推送");
        assert!(matches!(dug_tile.data, LightTileData::Dense { .. }));
        assert_eq!(world.unpushed_tile_count(), 1);

        // 卸载尚未推送的块必须同步回收 unpushed_tile_count。
        let _ = world.remove_chunk(c_roof);
        assert!(!world.has_unpushed_tiles());
        assert_eq!(world.unpushed_tile_count(), 0);
    }

    #[test]
    fn relight_dirty_propagates_rgb_to_diagonal_air_chunk_when_loaded_after_emitter() {
        let content = ContentRegistry::builtin_core();
        let lantern = content.block_id_by_name("core:lantern_stone").unwrap();
        let air = ChunkData::uniform(VoxelSample::AIR);
        let mut emitter_chunk = air.clone();
        {
            let mut ed = emitter_chunk.edit();
            ed.set_block(voxel::ChunkIndex::from_coords(30, 16, 30).unwrap(), lantern);
            emitter_chunk = ed.finish();
        }
        let c_emit = ChunkCoord::new(0, 0, 0);
        let c_x = ChunkCoord::new(1, 0, 0);
        let c_diag = ChunkCoord::new(1, 0, 1);

        let mut world = LightWorld::new();
        assert!(world.upsert_summary(c_emit, ChunkLightSummary::extract(&emitter_chunk, content)));
        let _ = world.relight_dirty(&[c_emit]);

        // 后装入 +X 与对角 (+X, +Z) 纯空块：仅以 c_x 为震中重算，对角纯空块不得因满天光短路被跳过。
        assert!(world.upsert_summary(c_x, ChunkLightSummary::extract(&air, content)));
        assert!(world.upsert_summary(c_diag, ChunkLightSummary::extract(&air, content)));
        let _ = world.relight_dirty(&[c_x]);

        let diag_rgb = world.sample_cell(c_diag, [0, 8, 0]).unwrap();
        assert!(
            diag_rgb[0] > 0 || diag_rgb[1] > 0 || diag_rgb[2] > 0,
            "角落发光体应经由邻块传播到对角纯空块，got={diag_rgb:?}"
        );
    }
}
