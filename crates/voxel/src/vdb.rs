use std::{
    collections::{HashMap, HashSet},
    mem::size_of,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

use crate::{
    BlockId, BrickIndex, BrickView, CHUNK_EDGE, CHUNK_EDGE_USIZE, CHUNK_SHIFT, ChunkCoord,
    ChunkData, ChunkIndex, LiquidId, NaturalId, VoxelSample,
};

/// 内部目录每层分支位移（每轴 `4` 格，`4³ = 64` 槽位，单 `u64` 位图覆盖）。
pub const VDB_INTERNAL_SHIFT: u8 = 2;
pub const VDB_INTERNAL_EDGE: usize = 1 << VDB_INTERNAL_SHIFT;
pub const VDB_INTERNAL_SLOTS: usize = 1 << (3 * VDB_INTERNAL_SHIFT);
const PAGE_MASK: u8 = CHUNK_EDGE - 1;

static NEXT_VOLUME_ID: AtomicU64 = AtomicU64::new(1);

/// 世界体素坐标（固定 24 字节，支持正负任意整数坐标）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct WorldVoxel {
    pub x: i64,
    pub y: i64,
    pub z: i64,
}

impl WorldVoxel {
    #[must_use]
    pub const fn new(x: i64, y: i64, z: i64) -> Self {
        Self { x, y, z }
    }
}

/// 空间区域单态汇总状态（全空 / 均匀全实 / 混合）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RegionState {
    Empty,
    Solid(VoxelSample),
    Mixed,
}

/// 目录层级汇总位标志（预留 M9.1 GPU 光照自发光位与 M9.4 流体元胞自动机活跃位）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct SummaryFlags(u8);

impl SummaryFlags {
    pub const NONE: Self = Self(0);
    /// 区域内存在非零液体体素（M9.4 流体活跃区裁剪位）。
    pub const FLUID_ACTIVE: Self = Self(1 << 0);
    /// 区域内存在自发光体素（M9.1 GPU 光照活跃区裁剪位）。
    pub const EMISSIVE: Self = Self(1 << 1);

    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[must_use]
    pub const fn is_fluid_active(self) -> bool {
        self.contains(Self::FLUID_ACTIVE)
    }

    #[must_use]
    pub const fn is_emissive(self) -> bool {
        self.contains(Self::EMISSIVE)
    }
}

/// 面向单一 ID 列的紧凑只读位图（按首尾非零 64-bit word 截断，空集合零堆分配）。
#[derive(Debug, Clone, PartialEq, Eq)]
struct IdBitset {
    word_offset: u16,
    words: Box<[u64]>,
}

impl IdBitset {
    fn empty() -> Self {
        Self {
            word_offset: 0,
            words: Box::default(),
        }
    }

    fn from_raw_ids(ids: impl IntoIterator<Item = u16>) -> Self {
        let mut non_zero = Vec::new();
        let mut min_word = u16::MAX;
        let mut max_word = 0_u16;
        for id in ids {
            // ID 0 保留给空气/无材质，始终判定为非自发光以维持稀疏空域不变量。
            if id == 0 {
                continue;
            }
            let word = id >> 6;
            min_word = min_word.min(word);
            max_word = max_word.max(word);
            non_zero.push(id);
        }
        if non_zero.is_empty() {
            return Self::empty();
        }
        let len = usize::from(max_word - min_word) + 1;
        let mut words = vec![0_u64; len].into_boxed_slice();
        for id in non_zero {
            let rel_word = usize::from((id >> 6) - min_word);
            words[rel_word] |= 1_u64 << (id & 63);
        }
        Self {
            word_offset: min_word,
            words,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    #[inline]
    fn contains(&self, id: u16) -> bool {
        // id >> 6 的值域为 0..=1023；若小于 word_offset 则无符号回绕至 >= 64513，
        // 必然大于 words.len() (<= 1024)，单次边界检查即可覆盖上下界。
        let rel_word = (id >> 6).wrapping_sub(self.word_offset);
        self.words
            .get(usize::from(rel_word))
            .is_some_and(|&word| ((word >> (id & 63)) & 1) != 0)
    }

    fn heap_bytes(&self) -> usize {
        self.words.len() * size_of::<u64>()
    }
}

#[derive(Debug, PartialEq, Eq)]
struct EmissiveRulesTable {
    block: IdBitset,
    natural: IdBitset,
    liquid: IdBitset,
}

impl EmissiveRulesTable {
    const OWNER_BYTES: usize = 2 * size_of::<usize>() + size_of::<Self>();

    fn heap_bytes(&self) -> usize {
        Self::OWNER_BYTES
            + self.block.heap_bytes()
            + self.natural.heap_bytes()
            + self.liquid.heap_bytes()
    }
}

/// 面向目录 `SummaryFlags::EMISSIVE` 摘要的紧凑只读自发光查找表。
///
/// 由运行时内容表（如 `ContentRegistry`）动态构建并通过 `Arc` 只读共享，覆盖方块（`BlockId`）、
/// 自然材质（`NaturalId`）与液体（`LiquidId`）三列：
/// 均匀列与无自发光 ID 的列 `O(1)` 跳过、非发光混合砖在调色板层 `O(P)` 零解包快拒，仅当砖调色板
/// 命中候选发光 ID 时扫描压缩位码（最坏 `O(512)`，避免死条目误报且免 `NaturalSample`/密度解包）。
/// ID `0` 保留给空气/无材质，始终判定为非自发光以维持稀疏空域不变量。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmissiveRules {
    table: Option<Arc<EmissiveRulesTable>>,
}

impl EmissiveRules {
    /// 不含任何自发光 ID 的空规则表（零堆分配）。
    pub const NONE: Self = Self { table: None };

    /// 从运行时动态收集的发光 ID 集合构建紧凑只读查找表。
    ///
    /// ID `0` 保留给空气/无材质，会被自动忽略；当三列均无有效非零 ID 时等价于 [`Self::NONE`] 且零堆分配。
    #[must_use]
    pub fn from_ids(
        blocks: impl IntoIterator<Item = BlockId>,
        naturals: impl IntoIterator<Item = NaturalId>,
        liquids: impl IntoIterator<Item = LiquidId>,
    ) -> Self {
        let block = IdBitset::from_raw_ids(blocks.into_iter().map(|id| id.0));
        let natural = IdBitset::from_raw_ids(naturals.into_iter().map(|id| id.0));
        let liquid = IdBitset::from_raw_ids(liquids.into_iter().map(|id| id.0));
        if block.is_empty() && natural.is_empty() && liquid.is_empty() {
            return Self::NONE;
        }
        Self {
            table: Some(Arc::new(EmissiveRulesTable {
                block,
                natural,
                liquid,
            })),
        }
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.table.is_none()
    }

    #[inline]
    #[must_use]
    pub fn has_block_rules(&self) -> bool {
        self.table.as_ref().is_some_and(|t| !t.block.is_empty())
    }

    #[inline]
    #[must_use]
    pub fn has_natural_rules(&self) -> bool {
        self.table.as_ref().is_some_and(|t| !t.natural.is_empty())
    }

    #[inline]
    #[must_use]
    pub fn has_liquid_rules(&self) -> bool {
        self.table.as_ref().is_some_and(|t| !t.liquid.is_empty())
    }

    #[inline]
    #[must_use]
    pub fn matches_block(&self, id: BlockId) -> bool {
        self.table.as_ref().is_some_and(|t| t.block.contains(id.0))
    }

    #[inline]
    #[must_use]
    pub fn matches_natural(&self, id: NaturalId) -> bool {
        self.table
            .as_ref()
            .is_some_and(|t| t.natural.contains(id.0))
    }

    #[inline]
    #[must_use]
    pub fn matches_liquid(&self, id: LiquidId) -> bool {
        self.table.as_ref().is_some_and(|t| t.liquid.contains(id.0))
    }

    #[inline]
    #[must_use]
    pub fn matches_sample(&self, sample: VoxelSample) -> bool {
        let Some(table) = self.table.as_deref() else {
            return false;
        };
        table.block.contains(sample.block.0)
            || table.natural.contains(sample.natural.material().0)
            || table.liquid.contains(sample.liquid.0)
    }

    /// 返回当前查找表占用的堆字节数（含 `Arc` 控制块与位图载荷；空规则表返回 `0`）。
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        self.table
            .as_deref()
            .map_or(0, EmissiveRulesTable::heap_bytes)
    }
}

/// 统一只读空间单态汇总（12 字节，`Empty / Solid / Mixed` + `FLUID_ACTIVE` / `EMISSIVE`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegionSummary {
    pub state: RegionState,
    pub flags: SummaryFlags,
}

impl RegionSummary {
    pub const EMPTY: Self = Self {
        state: RegionState::Empty,
        flags: SummaryFlags::NONE,
    };

    #[must_use]
    pub const fn is_empty(self) -> bool {
        matches!(self.state, RegionState::Empty)
    }

    /// 区域是否严格均匀为纯空气（不含固体与液体）。
    #[must_use]
    pub const fn is_uniform_air(self) -> bool {
        matches!(self.state, RegionState::Empty)
    }

    /// 区域是否严格均匀为纯液体（非空气、无自然实体与硬方块、仅含非零液体）。
    #[must_use]
    pub const fn is_uniform_fluid_only(self) -> bool {
        matches!(
            self.state,
            RegionState::Solid(sample)
                if !sample.natural.is_inside() && sample.block.0 == 0 && sample.liquid.0 != 0
        )
    }

    /// 区域是否严格均匀为非空固体（自然实体或硬方块，排除纯空气与纯液体）。
    #[must_use]
    pub const fn is_uniform_solid(self) -> bool {
        matches!(
            self.state,
            RegionState::Solid(sample) if sample.natural.is_inside() || sample.block.0 != 0
        )
    }

    /// 区域是否严格均匀为无固体区域（纯空气或纯液体）。
    #[must_use]
    pub const fn is_uniform_non_solid(self) -> bool {
        self.is_uniform_air() || self.is_uniform_fluid_only()
    }

    #[must_use]
    pub const fn uniform_sample(self) -> Option<VoxelSample> {
        match self.state {
            RegionState::Empty => Some(VoxelSample::AIR),
            RegionState::Solid(sample) => Some(sample),
            RegionState::Mixed => None,
        }
    }

    /// 合并两个相邻或互补子区域的单态状态与活跃位标志。
    #[inline]
    #[must_use]
    pub const fn merge(self, other: Self) -> Self {
        Self {
            state: merge_state(self.state, other.state),
            flags: self.flags.union(other.flags),
        }
    }

    #[inline]
    #[must_use]
    pub fn from_uniform(sample: VoxelSample, emissive: &EmissiveRules) -> Self {
        let state = if is_air(sample) {
            RegionState::Empty
        } else {
            RegionState::Solid(sample)
        };
        Self {
            state,
            flags: flags_for_sample(sample, emissive),
        }
    }

    #[must_use]
    pub fn from_chunk(page: &ChunkData, emissive: &EmissiveRules) -> Self {
        if let Some(sample) = page.uniform_value() {
            return Self::from_uniform(sample, emissive);
        }
        Self {
            state: RegionState::Mixed,
            flags: compute_chunk_flags(page, emissive),
        }
    }

    /// 计算单个 32³ 区块内部半开子盒 `[sub_min, sub_max)` 的精确单态与活跃位摘要。
    #[must_use]
    pub fn from_chunk_subbox(
        page: &ChunkData,
        sub_min: [u8; 3],
        sub_max: [u8; 3],
        emissive: &EmissiveRules,
    ) -> Self {
        if sub_min[0] >= sub_max[0] || sub_min[1] >= sub_max[1] || sub_min[2] >= sub_max[2] {
            return Self::EMPTY;
        }
        if sub_min == [0, 0, 0] && sub_max == [CHUNK_EDGE; 3] {
            return Self::from_chunk(page, emissive);
        }
        inspect_chunk_subbox(page, sub_min, sub_max, emissive)
    }

    fn aggregate_64(
        default_sample: VoxelSample,
        non_default_mask: u64,
        child_mask: u64,
        uniform_tiles: &[VoxelSample],
        child_summary: impl Fn(usize) -> Self,
        emissive: &EmissiveRules,
    ) -> Self {
        if non_default_mask == 0 {
            return Self::from_uniform(default_sample, emissive);
        }
        let mut flags = SummaryFlags::NONE;
        let mut state: Option<RegionState> = None;

        if non_default_mask != u64::MAX {
            let ds = Self::from_uniform(default_sample, emissive);
            flags = flags.union(ds.flags);
            state = Some(ds.state);
        }
        for &tile in uniform_tiles {
            let ts = Self::from_uniform(tile, emissive);
            flags = flags.union(ts.flags);
            state = Some(match state {
                None => ts.state,
                Some(prev) => merge_state(prev, ts.state),
            });
        }
        let child_count = child_mask.count_ones() as usize;
        for rank in 0..child_count {
            let cs = child_summary(rank);
            flags = flags.union(cs.flags);
            state = Some(match state {
                None => cs.state,
                Some(prev) => merge_state(prev, cs.state),
            });
        }
        Self {
            state: state.unwrap_or(RegionState::Empty),
            flags,
        }
    }
}

/// 完整可达内存分解统计（精确计入自发光规则表、根表桶与控制字节、内部目录节点、Arc 控制块、页头与 Brick 载荷）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryBreakdown {
    pub emissive_rules_bytes: usize,
    pub root_map_bytes: usize,
    pub internal_node_bytes: usize,
    pub page_header_bytes: usize,
    pub brick_payload_bytes: usize,
    pub super_nodes: usize,
    pub mid_nodes: usize,
    pub mixed_pages: usize,
    pub uniform_tiles: usize,
    pub shared_bricks: usize,
}

impl MemoryBreakdown {
    #[must_use]
    pub const fn directory_bytes(self) -> usize {
        self.root_map_bytes + self.internal_node_bytes
    }

    #[must_use]
    pub const fn total_bytes(self) -> usize {
        self.emissive_rules_bytes
            + self.root_map_bytes
            + self.internal_node_bytes
            + self.page_header_bytes
            + self.brick_payload_bytes
    }

    #[must_use]
    pub fn bytes_per_voxel(self, covered_voxels: usize) -> f64 {
        if covered_voxels == 0 {
            0.0
        } else {
            self.total_bytes() as f64 / covered_voxels as f64
        }
    }
}

/// 保守估算标准库 `HashMap<K, V>`（`hashbrown` SwissTable）可达堆字节数。
#[must_use]
pub fn hashmap_heap_bytes<K, V>(capacity: usize) -> usize {
    if capacity == 0 {
        return 0;
    }
    let buckets = ((capacity * 8) / 7 + 1).next_power_of_two().max(4);
    buckets * size_of::<(K, V)>() + buckets + 16
}

/// 单条可校验撤销记录（同时保存编辑前 `before` 与编辑后 `after`，防止过期撤销静默覆写新编辑）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UndoEntry {
    pub world: WorldVoxel,
    pub before: VoxelSample,
    pub after: VoxelSample,
}

/// 批量提交返回的原子撤销记录。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EditUndo {
    volume_id: u64,
    entries: Vec<UndoEntry>,
}

impl EditUndo {
    #[inline]
    #[must_use]
    pub const fn volume_id(&self) -> u64 {
        self.volume_id
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[must_use]
    pub fn entries(&self) -> &[UndoEntry] {
        &self.entries
    }
}

/// `VdbVolume::apply_undo` 冲突错误：拒绝应用后保持卷内容零修改。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UndoConflict {
    /// 该撤销记录属于另一个卷实例（或分叉克隆体）。
    VolumeMismatch { expected: u64, actual: u64 },
    /// 目标体素自提交后已被后续编辑修改，拒绝静默覆写。
    VoxelModified {
        world: WorldVoxel,
        expected: VoxelSample,
        actual: VoxelSample,
    },
}

#[inline]
const fn slot_4(lx: u8, ly: u8, lz: u8) -> u8 {
    debug_assert!(lx < 4 && ly < 4 && lz < 4);
    lx | (ly << 2) | (lz << 4)
}

#[inline]
const fn bit_rank(mask: u64, slot: u8) -> usize {
    (mask & ((1_u64 << slot) - 1)).count_ones() as usize
}

#[inline]
const fn is_air(sample: VoxelSample) -> bool {
    !sample.natural.is_inside()
        && sample.natural.density() == u8::MAX
        && sample.natural.material().0 == 0
        && sample.block.0 == 0
        && sample.liquid.0 == 0
}

#[inline]
fn flags_for_sample(sample: VoxelSample, emissive: &EmissiveRules) -> SummaryFlags {
    let mut flags = SummaryFlags::NONE;
    if sample.liquid.0 != 0 {
        flags = flags.union(SummaryFlags::FLUID_ACTIVE);
    }
    if emissive.matches_sample(sample) {
        flags = flags.union(SummaryFlags::EMISSIVE);
    }
    flags
}

#[inline]
const fn merge_state(a: RegionState, b: RegionState) -> RegionState {
    match (a, b) {
        (RegionState::Empty, RegionState::Empty) => RegionState::Empty,
        (RegionState::Solid(va), RegionState::Solid(vb))
            if va.natural.material().0 == vb.natural.material().0
                && va.natural.density() == vb.natural.density()
                && va.block.0 == vb.block.0
                && va.liquid.0 == vb.liquid.0 =>
        {
            RegionState::Solid(va)
        }
        _ => RegionState::Mixed,
    }
}

fn compute_chunk_flags(chunk: &ChunkData, emissive: &EmissiveRules) -> SummaryFlags {
    if let Some(sample) = chunk.uniform_value() {
        return flags_for_sample(sample, emissive);
    }
    let mut flags = SummaryFlags::NONE;
    if let Some(cols) = chunk.mixed_columns() {
        if cols.liquid.uniform_value() != Some(LiquidId(0)) {
            for brick in BrickIndex::all() {
                let has_liq = match cols.liquid.view(brick) {
                    BrickView::Uniform(id) => id.0 != 0,
                    BrickView::Mixed(m) => m.mask().count() > 0,
                };
                if has_liq {
                    flags = flags.union(SummaryFlags::FLUID_ACTIVE);
                    break;
                }
            }
        }
        if let Some(table) = emissive.table.as_deref() {
            let mut has_emissive = false;
            if !table.block.is_empty() {
                has_emissive = match cols.block.uniform_value() {
                    Some(b) => table.block.contains(b.0),
                    None => BrickIndex::all().any(|brick| match cols.block.view(brick) {
                        BrickView::Uniform(b) => table.block.contains(b.0),
                        BrickView::Mixed(m) => m.any_active_entry(|b| table.block.contains(b.0)),
                    }),
                };
            }
            if !has_emissive && !table.natural.is_empty() {
                has_emissive = match cols.natural.uniform_value() {
                    Some(n) => table.natural.contains(n.material().0),
                    None => BrickIndex::all().any(|brick| match cols.natural.view(brick) {
                        BrickView::Uniform(n) => table.natural.contains(n.material().0),
                        BrickView::Mixed(m) => {
                            m.any_active_material(|n| table.natural.contains(n.0))
                        }
                    }),
                };
            }
            if !has_emissive && !table.liquid.is_empty() {
                has_emissive = match cols.liquid.uniform_value() {
                    Some(l) => table.liquid.contains(l.0),
                    None => BrickIndex::all().any(|brick| match cols.liquid.view(brick) {
                        BrickView::Uniform(l) => table.liquid.contains(l.0),
                        BrickView::Mixed(m) => m.any_active_entry(|l| table.liquid.contains(l.0)),
                    }),
                };
            }
            if has_emissive {
                flags = flags.union(SummaryFlags::EMISSIVE);
            }
        }
    }
    flags
}

fn inspect_chunk_subbox(
    chunk: &ChunkData,
    sub_min: [u8; 3],
    sub_max: [u8; 3],
    emissive: &EmissiveRules,
) -> RegionSummary {
    if let Some(sample) = chunk.uniform_value() {
        return RegionSummary::from_uniform(sample, emissive);
    }
    let span_x = usize::from(sub_max[0] - sub_min[0]);
    let span_y = usize::from(sub_max[1] - sub_min[1]);
    let span_z = usize::from(sub_max[2] - sub_min[2]);
    let len = span_x * span_y * span_z;
    let mut buf = vec![VoxelSample::AIR; len];
    chunk.read_box_overlap(
        sub_min,
        [span_x as u8, span_y as u8, span_z as u8],
        [0, 0, 0],
        [span_x, span_y, span_z],
        &mut buf,
    );
    let mut state: Option<RegionState> = None;
    let mut flags = SummaryFlags::NONE;
    for sample in buf {
        let s_state = if is_air(sample) {
            RegionState::Empty
        } else {
            RegionState::Solid(sample)
        };
        state = Some(match state {
            None => s_state,
            Some(prev) => merge_state(prev, s_state),
        });
        flags = flags.union(flags_for_sample(sample, emissive));
    }
    RegionSummary {
        state: state.unwrap_or(RegionState::Empty),
        flags,
    }
}

fn shared_air_chunk_arc() -> Arc<ChunkData> {
    static AIR_CHUNK: OnceLock<Arc<ChunkData>> = OnceLock::new();
    Arc::clone(AIR_CHUNK.get_or_init(|| Arc::new(ChunkData::uniform(VoxelSample::AIR))))
}

#[inline]
fn uniform_chunk_arc(sample: VoxelSample) -> Arc<ChunkData> {
    if sample == VoxelSample::AIR {
        shared_air_chunk_arc()
    } else {
        Arc::new(ChunkData::uniform(sample))
    }
}

fn apply_local_chunk_edits(chunk: &ChunkData, edits: &mut [([u8; 3], VoxelSample)]) -> ChunkData {
    let mut indexed: Vec<(ChunkIndex, VoxelSample)> = edits
        .iter()
        .map(|&([x, y, z], s)| {
            (
                ChunkIndex::from_coords(x, y, z).expect("32³ local coord"),
                s,
            )
        })
        .collect();
    indexed.sort_unstable_by_key(|&(idx, _)| {
        let (brick, voxel) = idx.split();
        (brick.linear(), voxel.linear())
    });
    chunk.apply_grouped_edits(&indexed)
}

enum PageWrite {
    Uniform(VoxelSample),
    MixedOwned(ChunkData),
    MixedArc(Arc<ChunkData>),
}

#[derive(Debug, Clone)]
struct MidNode {
    default_value: VoxelSample,
    non_default_mask: u64,
    child_mask: u64,
    uniform_tiles: Vec<VoxelSample>,
    children: Vec<Arc<ChunkData>>,
    child_summaries: Vec<RegionSummary>,
    summary: RegionSummary,
}

impl MidNode {
    const OWNER_BYTES: usize = 2 * size_of::<usize>() + size_of::<Self>();
    const LEAF_ARC_OWNER_BYTES: usize = 2 * size_of::<usize>() + size_of::<ChunkData>();

    fn uniform(value: VoxelSample, emissive: &EmissiveRules) -> Self {
        Self {
            default_value: value,
            non_default_mask: 0,
            child_mask: 0,
            uniform_tiles: Vec::new(),
            children: Vec::new(),
            child_summaries: Vec::new(),
            summary: RegionSummary::from_uniform(value, emissive),
        }
    }

    #[inline]
    fn get_slot(&self, slot: u8) -> MidSlot<'_> {
        let bit = 1_u64 << slot;
        if (self.non_default_mask & bit) == 0 {
            MidSlot::Uniform(self.default_value)
        } else if (self.child_mask & bit) == 0 {
            let u_mask = self.non_default_mask & !self.child_mask;
            MidSlot::Uniform(self.uniform_tiles[bit_rank(u_mask, slot)])
        } else {
            let rank = bit_rank(self.child_mask, slot);
            MidSlot::Page(&self.children[rank], self.child_summaries[rank])
        }
    }

    fn set_slot_write(
        &mut self,
        slot: u8,
        page: PageWrite,
        emissive: &EmissiveRules,
    ) -> (Option<VoxelSample>, Option<Arc<ChunkData>>) {
        let bit = 1_u64 << slot;
        let was_non_default = (self.non_default_mask & bit) != 0;
        let was_child = (self.child_mask & bit) != 0;

        match page {
            PageWrite::Uniform(uni) => {
                if was_child {
                    let rank = bit_rank(self.child_mask, slot);
                    self.children.remove(rank);
                    self.child_summaries.remove(rank);
                    self.child_mask &= !bit;
                    self.non_default_mask &= !bit;
                } else if was_non_default {
                    let u_mask = self.non_default_mask & !self.child_mask;
                    let rank = bit_rank(u_mask, slot);
                    if self.uniform_tiles[rank] == uni {
                        return (None, None);
                    }
                    self.uniform_tiles.remove(rank);
                    self.non_default_mask &= !bit;
                } else if uni == self.default_value {
                    return (None, None);
                }

                if uni != self.default_value {
                    let u_mask = self.non_default_mask & !self.child_mask;
                    let rank = bit_rank(u_mask, slot);
                    self.uniform_tiles.insert(rank, uni);
                    self.non_default_mask |= bit;
                }

                self.maybe_shrink_vecs();
                if let Some(folded) = self.try_fold_uniform() {
                    return (Some(folded), None);
                }
                self.recompute_summary(emissive);
                (None, None)
            }
            PageWrite::MixedOwned(owned) => {
                let page_summary = RegionSummary::from_chunk(&owned, emissive);
                let stored = if was_child {
                    let rank = bit_rank(self.child_mask, slot);
                    // 若唯一持有则原地覆盖零 Arc 分配；若已有外部快照共享则直接替换新 Arc，不克隆旧值。
                    if let Some(slot_mut) = Arc::get_mut(&mut self.children[rank]) {
                        *slot_mut = owned;
                    } else {
                        self.children[rank] = Arc::new(owned);
                    }
                    self.child_summaries[rank] = page_summary;
                    Arc::clone(&self.children[rank])
                } else {
                    if was_non_default {
                        let u_mask = self.non_default_mask & !self.child_mask;
                        let rank = bit_rank(u_mask, slot);
                        self.uniform_tiles.remove(rank);
                    }
                    let arc = Arc::new(owned);
                    let rank = bit_rank(self.child_mask, slot);
                    self.children.insert(rank, Arc::clone(&arc));
                    self.child_summaries.insert(rank, page_summary);
                    self.child_mask |= bit;
                    self.non_default_mask |= bit;
                    self.maybe_shrink_vecs();
                    arc
                };
                self.recompute_summary(emissive);
                (None, Some(stored))
            }
            PageWrite::MixedArc(arc) => {
                if was_child {
                    let rank = bit_rank(self.child_mask, slot);
                    if Arc::ptr_eq(&self.children[rank], &arc) {
                        return (None, Some(Arc::clone(&self.children[rank])));
                    }
                    let page_summary = RegionSummary::from_chunk(&arc, emissive);
                    self.children[rank] = Arc::clone(&arc);
                    self.child_summaries[rank] = page_summary;
                    self.recompute_summary(emissive);
                    return (None, Some(arc));
                }
                if was_non_default {
                    let u_mask = self.non_default_mask & !self.child_mask;
                    let rank = bit_rank(u_mask, slot);
                    self.uniform_tiles.remove(rank);
                }
                let page_summary = RegionSummary::from_chunk(&arc, emissive);
                let rank = bit_rank(self.child_mask, slot);
                self.children.insert(rank, Arc::clone(&arc));
                self.child_summaries.insert(rank, page_summary);
                self.child_mask |= bit;
                self.non_default_mask |= bit;
                self.maybe_shrink_vecs();
                self.recompute_summary(emissive);
                (None, Some(arc))
            }
        }
    }

    fn maybe_shrink_vecs(&mut self) {
        if self.uniform_tiles.capacity() > self.uniform_tiles.len() {
            self.uniform_tiles.shrink_to_fit();
        }
        if self.children.capacity() > self.children.len() {
            self.children.shrink_to_fit();
        }
        if self.child_summaries.capacity() > self.child_summaries.len() {
            self.child_summaries.shrink_to_fit();
        }
    }

    fn try_fold_uniform(&self) -> Option<VoxelSample> {
        if self.non_default_mask == 0 {
            return Some(self.default_value);
        }
        if self.child_mask == 0 && self.non_default_mask == u64::MAX {
            let first = self.uniform_tiles[0];
            if self.uniform_tiles.iter().all(|&v| v == first) {
                return Some(first);
            }
        }
        None
    }

    fn recompute_summary(&mut self, emissive: &EmissiveRules) {
        let summaries = &self.child_summaries;
        self.summary = RegionSummary::aggregate_64(
            self.default_value,
            self.non_default_mask,
            self.child_mask,
            &self.uniform_tiles,
            |rank| summaries[rank],
            emissive,
        );
    }

    fn rebuild_summaries(&mut self, emissive: &EmissiveRules) {
        for (page, page_summary) in self.children.iter().zip(&mut self.child_summaries) {
            *page_summary = RegionSummary::from_chunk(page, emissive);
        }
        self.recompute_summary(emissive);
    }

    fn accumulate_memory(&self, out: &mut MemoryBreakdown, seen_ptrs: &mut HashSet<usize>) {
        out.mid_nodes += 1;
        out.internal_node_bytes += Self::OWNER_BYTES
            + self.uniform_tiles.capacity() * size_of::<VoxelSample>()
            + self.children.capacity() * size_of::<Arc<ChunkData>>()
            + self.child_summaries.capacity() * size_of::<RegionSummary>();
        out.uniform_tiles += self.uniform_tiles.len();
        out.mixed_pages += self.children.len();
        for page in &self.children {
            if seen_ptrs.insert(Arc::as_ptr(page) as usize) {
                let pb = page.memory_breakdown_dedup(seen_ptrs);
                out.page_header_bytes += Self::LEAF_ARC_OWNER_BYTES + pb.header_bytes;
                out.brick_payload_bytes += pb.brick_payload_bytes;
                out.shared_bricks += pb.shared_bricks;
            }
        }
    }
}

enum MidSlot<'a> {
    Uniform(VoxelSample),
    Page(&'a Arc<ChunkData>, RegionSummary),
}

#[derive(Debug, Clone)]
struct SuperNode {
    default_value: VoxelSample,
    non_default_mask: u64,
    child_mask: u64,
    uniform_tiles: Vec<VoxelSample>,
    children: Vec<Arc<MidNode>>,
    summary: RegionSummary,
}

impl SuperNode {
    const OWNER_BYTES: usize = 2 * size_of::<usize>() + size_of::<Self>();

    fn uniform(value: VoxelSample, emissive: &EmissiveRules) -> Self {
        Self {
            default_value: value,
            non_default_mask: 0,
            child_mask: 0,
            uniform_tiles: Vec::new(),
            children: Vec::new(),
            summary: RegionSummary::from_uniform(value, emissive),
        }
    }

    #[inline]
    fn get_slot(&self, slot: u8) -> SuperSlot<'_> {
        let bit = 1_u64 << slot;
        if (self.non_default_mask & bit) == 0 {
            SuperSlot::Uniform(self.default_value)
        } else if (self.child_mask & bit) == 0 {
            let u_mask = self.non_default_mask & !self.child_mask;
            SuperSlot::Uniform(self.uniform_tiles[bit_rank(u_mask, slot)])
        } else {
            let rank = bit_rank(self.child_mask, slot);
            SuperSlot::Mid(&self.children[rank])
        }
    }

    fn get_mid_arc_mut(&mut self, slot: u8) -> Option<&mut Arc<MidNode>> {
        let bit = 1_u64 << slot;
        if (self.child_mask & bit) == 0 {
            None
        } else {
            let rank = bit_rank(self.child_mask, slot);
            Some(&mut self.children[rank])
        }
    }

    fn set_mid_slot(
        &mut self,
        slot: u8,
        replacement: Result<Arc<MidNode>, VoxelSample>,
        emissive: &EmissiveRules,
    ) -> Option<VoxelSample> {
        let bit = 1_u64 << slot;
        let was_non_default = (self.non_default_mask & bit) != 0;
        let was_child = (self.child_mask & bit) != 0;

        if was_child {
            let rank = bit_rank(self.child_mask, slot);
            self.children.remove(rank);
            self.child_mask &= !bit;
            self.non_default_mask &= !bit;
        } else if was_non_default {
            let u_mask = self.non_default_mask & !self.child_mask;
            let rank = bit_rank(u_mask, slot);
            self.uniform_tiles.remove(rank);
            self.non_default_mask &= !bit;
        }

        match replacement {
            Err(uni) => {
                if uni != self.default_value {
                    let u_mask = self.non_default_mask & !self.child_mask;
                    let rank = bit_rank(u_mask, slot);
                    self.uniform_tiles.insert(rank, uni);
                    self.non_default_mask |= bit;
                }
            }
            Ok(mid) => {
                let rank = bit_rank(self.child_mask, slot);
                self.children.insert(rank, mid);
                self.child_mask |= bit;
                self.non_default_mask |= bit;
            }
        }

        if self.uniform_tiles.capacity() > self.uniform_tiles.len() {
            self.uniform_tiles.shrink_to_fit();
        }
        if self.children.capacity() > self.children.len() {
            self.children.shrink_to_fit();
        }

        if let Some(folded) = self.try_fold_uniform() {
            return Some(folded);
        }
        self.recompute_summary(emissive);
        None
    }

    fn try_fold_uniform(&self) -> Option<VoxelSample> {
        if self.non_default_mask == 0 {
            return Some(self.default_value);
        }
        if self.child_mask == 0 && self.non_default_mask == u64::MAX {
            let first = self.uniform_tiles[0];
            if self.uniform_tiles.iter().all(|&v| v == first) {
                return Some(first);
            }
        }
        None
    }

    fn recompute_summary(&mut self, emissive: &EmissiveRules) {
        let children = &self.children;
        self.summary = RegionSummary::aggregate_64(
            self.default_value,
            self.non_default_mask,
            self.child_mask,
            &self.uniform_tiles,
            |rank| children[rank].summary,
            emissive,
        );
    }

    fn rebuild_summaries(&mut self, emissive: &EmissiveRules) {
        for mid_arc in &mut self.children {
            Arc::make_mut(mid_arc).rebuild_summaries(emissive);
        }
        self.recompute_summary(emissive);
    }

    fn accumulate_memory(&self, out: &mut MemoryBreakdown, seen_ptrs: &mut HashSet<usize>) {
        out.super_nodes += 1;
        out.internal_node_bytes += Self::OWNER_BYTES
            + self.uniform_tiles.capacity() * size_of::<VoxelSample>()
            + self.children.capacity() * size_of::<Arc<MidNode>>();
        out.uniform_tiles += self.uniform_tiles.len();
        for mid in &self.children {
            mid.accumulate_memory(out, seen_ptrs);
        }
    }
}

enum SuperSlot<'a> {
    Uniform(VoxelSample),
    Mid(&'a Arc<MidNode>),
}

#[derive(Debug, Clone)]
enum RootEntry {
    Uniform(VoxelSample),
    Branch(Arc<SuperNode>),
}

/// 固定深度 OpenVDB 风格宽分支稀疏空间目录（`Root HashMap -> SuperNode(4³) -> MidNode(4³) -> 32³ ChunkData`）。
///
/// 解耦于渲染显示树（`LodTree`），提供统一只读点查、范围盒读取、`RegionSummary` 查询与原子范围提交/校验撤销。
#[derive(Debug)]
pub struct VdbVolume {
    volume_id: u64,
    generation: u64,
    emissive: EmissiveRules,
    roots: HashMap<[i64; 3], RootEntry>,
}

impl Clone for VdbVolume {
    fn clone(&self) -> Self {
        Self {
            // 每个克隆体分配独立 volume_id，防止 PathAccessor 误把分叉克隆体的同代次缓存当成命中。
            volume_id: NEXT_VOLUME_ID.fetch_add(1, Ordering::Relaxed),
            generation: 1,
            emissive: self.emissive.clone(),
            roots: self.roots.clone(),
        }
    }
}

impl VdbVolume {
    pub const MID_SHIFT: u8 = CHUNK_SHIFT + VDB_INTERNAL_SHIFT;
    pub const SUPER_SHIFT: u8 = CHUNK_SHIFT + 2 * VDB_INTERNAL_SHIFT;
    pub const MID_EDGE: usize = 1 << Self::MID_SHIFT;
    pub const SUPER_EDGE: usize = 1 << Self::SUPER_SHIFT;

    /// 使用显式自发光判定规则构造目录（唯一构造契约，避免静默空默认或关闭模式后门）。
    #[must_use]
    pub fn new(emissive: EmissiveRules) -> Self {
        Self {
            volume_id: NEXT_VOLUME_ID.fetch_add(1, Ordering::Relaxed),
            generation: 1,
            emissive,
            roots: HashMap::new(),
        }
    }

    #[inline]
    #[must_use]
    pub const fn volume_id(&self) -> u64 {
        self.volume_id
    }

    #[inline]
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    #[inline]
    #[must_use]
    pub const fn emissive_rules(&self) -> &EmissiveRules {
        &self.emissive
    }

    /// 原子切换自发光判定规则并重刷全目录各级 `RegionSummary`（`ChunkData` 页摘要、`MidNode` 与 `SuperNode`）。
    ///
    /// 若新规则与当前规则集合完全等价（按位图长度线性比对），则跳过全树遍历（对目录规模为 `O(1)`）；
    /// 规则变化时通过写时复制保护既有克隆快照并递增代次。
    pub fn rebuild_summaries(&mut self, emissive: EmissiveRules) {
        if self.emissive == emissive {
            return;
        }
        self.emissive = emissive;
        for entry in self.roots.values_mut() {
            if let RootEntry::Branch(super_arc) = entry {
                Arc::make_mut(super_arc).rebuild_summaries(&self.emissive);
            }
        }
        self.bump_generation();
    }

    #[inline]
    fn bump_generation(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.generation = 1;
        }
    }

    /// 构造绑定到调用方/只读工作线程的 `PathAccessor` 路径缓存访问器。
    #[must_use]
    pub fn make_accessor(&self) -> PathAccessor {
        PathAccessor::new()
    }

    /// 精确统计当前卷的全部可达堆内存（自发光规则表 + 根表桶 + Super/Mid 节点 + Arc 控制块 + 页头 + 8³ Brick）。
    #[must_use]
    pub fn memory_breakdown(&self) -> MemoryBreakdown {
        let mut out = MemoryBreakdown {
            emissive_rules_bytes: self.emissive.heap_bytes(),
            root_map_bytes: hashmap_heap_bytes::<[i64; 3], RootEntry>(self.roots.capacity()),
            ..MemoryBreakdown::default()
        };
        let mut seen_ptrs = HashSet::new();
        for entry in self.roots.values() {
            match entry {
                RootEntry::Uniform(_) => out.uniform_tiles += 1,
                RootEntry::Branch(super_node) => {
                    super_node.accumulate_memory(&mut out, &mut seen_ptrs);
                }
            }
        }
        out
    }

    /// 直接插入或替换一个完整 `32³` `ChunkData`，均匀块自动折叠且不分配页对象。
    pub fn insert_chunk32(&mut self, coord: ChunkCoord, chunk: ChunkData) {
        let page = if let Some(uni) = chunk.uniform_value() {
            PageWrite::Uniform(uni)
        } else {
            PageWrite::MixedOwned(chunk)
        };
        if self
            .set_page_write_no_bump([coord.x, coord.y, coord.z], page)
            .1
        {
            self.bump_generation();
        }
    }

    /// 零值克隆插入或替换一个共享 `Arc<ChunkData>`：均匀块保持单态折叠并释放混合页，混合块直接共享持有该 `Arc`。
    pub fn set_chunk_arc(&mut self, coord: ChunkCoord, chunk: Arc<ChunkData>) {
        let page = if let Some(uni) = chunk.uniform_value() {
            PageWrite::Uniform(uni)
        } else {
            PageWrite::MixedArc(chunk)
        };
        if self
            .set_page_write_no_bump([coord.x, coord.y, coord.z], page)
            .1
        {
            self.bump_generation();
        }
    }

    /// 零克隆读取已物化的混合 `32³` 叶页共享 `Arc<ChunkData>`；若该区块处于隐式均匀态（含空气）则返回 `None`。
    #[must_use]
    pub fn get_chunk_arc(&self, coord: ChunkCoord) -> Option<Arc<ChunkData>> {
        self.lookup_page_slot([coord.x, coord.y, coord.z])
            .ok()
            .map(Arc::clone)
    }

    /// 读取指定 `32³` 块坐标的共享 `Arc<ChunkData>`：物化混合页直接 `Arc::clone`，均匀单态复用轻量均匀快照。
    #[must_use]
    pub fn get_chunk_arc_or_uniform(&self, coord: ChunkCoord) -> Arc<ChunkData> {
        match self.lookup_page_slot([coord.x, coord.y, coord.z]) {
            Ok(page) => Arc::clone(page),
            Err(uni) => uniform_chunk_arc(uni),
        }
    }

    /// 直接读取指定 `32³` 块坐标的不可变 `ChunkData` 快照。
    #[must_use]
    pub fn get_chunk32(&self, coord: ChunkCoord) -> ChunkData {
        match self.lookup_page_slot([coord.x, coord.y, coord.z]) {
            Ok(page) => (**page).clone(),
            Err(uni) => ChunkData::uniform(uni),
        }
    }

    /// 无缓存统一只读单格点查（冷随机跳点推荐直接调用）。
    #[inline]
    #[must_use]
    pub fn get_voxel(&self, wx: i64, wy: i64, wz: i64) -> VoxelSample {
        let super_coord = [
            wx >> Self::SUPER_SHIFT,
            wy >> Self::SUPER_SHIFT,
            wz >> Self::SUPER_SHIFT,
        ];
        let Some(root) = self.roots.get(&super_coord) else {
            return VoxelSample::AIR;
        };
        let super_node = match root {
            RootEntry::Uniform(v) => return *v,
            RootEntry::Branch(node) => node,
        };
        let mid_slot = slot_4(
            ((wx >> Self::MID_SHIFT) & 3) as u8,
            ((wy >> Self::MID_SHIFT) & 3) as u8,
            ((wz >> Self::MID_SHIFT) & 3) as u8,
        );
        let mid_node = match super_node.get_slot(mid_slot) {
            SuperSlot::Uniform(v) => return v,
            SuperSlot::Mid(node) => node,
        };
        let leaf_slot = slot_4(
            ((wx >> CHUNK_SHIFT) & 3) as u8,
            ((wy >> CHUNK_SHIFT) & 3) as u8,
            ((wz >> CHUNK_SHIFT) & 3) as u8,
        );
        match mid_node.get_slot(leaf_slot) {
            MidSlot::Uniform(v) => v,
            MidSlot::Page(page, _) => {
                let idx = ChunkIndex::from_coords(
                    (wx as u8) & PAGE_MASK,
                    (wy as u8) & PAGE_MASK,
                    (wz as u8) & PAGE_MASK,
                )
                .expect("32³ local coord");
                page.get(idx)
            }
        }
    }

    /// 读取任意轴对齐包围盒 `[min_voxel, min_voxel + dims)` 到线性输出缓冲（`x + dims[0]*(y + dims[1]*z)`）。
    pub fn read_box(&self, min_voxel: [i64; 3], dims: [usize; 3], out: &mut [VoxelSample]) {
        let mut accessor = PathAccessor::new();
        accessor.read_box(self, min_voxel, dims, out);
    }

    /// 查询立方区域 `[min_voxel, min_voxel + edge_voxels)` 的统一单态汇总。
    #[must_use]
    pub fn query_region_summary(&self, min_voxel: [i64; 3], edge_voxels: u32) -> RegionSummary {
        self.query_box_summary(min_voxel, [edge_voxels; 3])
    }

    /// 查询轴对齐盒区域 `[min_voxel, min_voxel + dims)` 的统一单态汇总。
    #[must_use]
    pub fn query_box_summary(&self, min_voxel: [i64; 3], dims: [u32; 3]) -> RegionSummary {
        if dims[0] == 0 || dims[1] == 0 || dims[2] == 0 {
            return RegionSummary::EMPTY;
        }
        let min_i128 = [
            i128::from(min_voxel[0]),
            i128::from(min_voxel[1]),
            i128::from(min_voxel[2]),
        ];
        let max_i128 = [
            min_i128[0] + i128::from(dims[0]),
            min_i128[1] + i128::from(dims[1]),
            min_i128[2] + i128::from(dims[2]),
        ];
        let smin = [
            (min_i128[0] >> Self::SUPER_SHIFT) as i64,
            (min_i128[1] >> Self::SUPER_SHIFT) as i64,
            (min_i128[2] >> Self::SUPER_SHIFT) as i64,
        ];
        let smax = [
            ((max_i128[0] - 1) >> Self::SUPER_SHIFT) as i64,
            ((max_i128[1] - 1) >> Self::SUPER_SHIFT) as i64,
            ((max_i128[2] - 1) >> Self::SUPER_SHIFT) as i64,
        ];
        let max_valid_super = i64::MAX >> Self::SUPER_SHIFT;
        let super_edge = Self::SUPER_EDGE as i128;

        let mut acc_state: Option<RegionState> = None;
        let mut acc_flags = SummaryFlags::NONE;

        for sz in smin[2]..=smax[2] {
            for sy in smin[1]..=smax[1] {
                for sx in smin[0]..=smax[0] {
                    let rs = if sx > max_valid_super || sy > max_valid_super || sz > max_valid_super
                    {
                        RegionSummary::EMPTY
                    } else {
                        let s_org = [
                            i128::from(sx) << Self::SUPER_SHIFT,
                            i128::from(sy) << Self::SUPER_SHIFT,
                            i128::from(sz) << Self::SUPER_SHIFT,
                        ];
                        let sub_min = [
                            (min_i128[0].max(s_org[0]) - s_org[0]) as usize,
                            (min_i128[1].max(s_org[1]) - s_org[1]) as usize,
                            (min_i128[2].max(s_org[2]) - s_org[2]) as usize,
                        ];
                        let sub_max = [
                            (max_i128[0].min(s_org[0] + super_edge) - s_org[0]) as usize,
                            (max_i128[1].min(s_org[1] + super_edge) - s_org[1]) as usize,
                            (max_i128[2].min(s_org[2] + super_edge) - s_org[2]) as usize,
                        ];
                        self.query_super([sx, sy, sz], sub_min, sub_max)
                    };
                    acc_state = Some(match acc_state {
                        None => rs.state,
                        Some(prev) => merge_state(prev, rs.state),
                    });
                    acc_flags = acc_flags.union(rs.flags);
                }
            }
        }

        RegionSummary {
            state: acc_state.unwrap_or(RegionState::Empty),
            flags: acc_flags,
        }
    }

    fn query_super(
        &self,
        super_coord: [i64; 3],
        sub_min: [usize; 3],
        sub_max: [usize; 3],
    ) -> RegionSummary {
        let Some(entry) = self.roots.get(&super_coord) else {
            return RegionSummary::EMPTY;
        };
        let super_node = match entry {
            RootEntry::Uniform(v) => return RegionSummary::from_uniform(*v, &self.emissive),
            RootEntry::Branch(node) => node,
        };
        if sub_min == [0, 0, 0] && sub_max == [Self::SUPER_EDGE; 3] {
            return super_node.summary;
        }
        if let Some(uni) = super_node.summary.uniform_sample() {
            return RegionSummary::from_uniform(uni, &self.emissive);
        }

        let mmin = [
            sub_min[0] >> Self::MID_SHIFT,
            sub_min[1] >> Self::MID_SHIFT,
            sub_min[2] >> Self::MID_SHIFT,
        ];
        let mmax = [
            (sub_max[0] - 1) >> Self::MID_SHIFT,
            (sub_max[1] - 1) >> Self::MID_SHIFT,
            (sub_max[2] - 1) >> Self::MID_SHIFT,
        ];
        let mut acc_state: Option<RegionState> = None;
        let mut acc_flags = SummaryFlags::NONE;

        for mz in mmin[2]..=mmax[2] {
            let m_z0 = mz << Self::MID_SHIFT;
            let lz0 = sub_min[2].saturating_sub(m_z0);
            let lz1 = (sub_max[2] - m_z0).min(Self::MID_EDGE);
            for my in mmin[1]..=mmax[1] {
                let m_y0 = my << Self::MID_SHIFT;
                let ly0 = sub_min[1].saturating_sub(m_y0);
                let ly1 = (sub_max[1] - m_y0).min(Self::MID_EDGE);
                for mx in mmin[0]..=mmax[0] {
                    let m_x0 = mx << Self::MID_SHIFT;
                    let lx0 = sub_min[0].saturating_sub(m_x0);
                    let lx1 = (sub_max[0] - m_x0).min(Self::MID_EDGE);
                    let slot = slot_4(mx as u8, my as u8, mz as u8);
                    let rs = match super_node.get_slot(slot) {
                        SuperSlot::Uniform(v) => RegionSummary::from_uniform(v, &self.emissive),
                        SuperSlot::Mid(mid) => {
                            self.query_mid(mid, [lx0, ly0, lz0], [lx1, ly1, lz1])
                        }
                    };
                    acc_state = Some(match acc_state {
                        None => rs.state,
                        Some(prev) => merge_state(prev, rs.state),
                    });
                    acc_flags = acc_flags.union(rs.flags);
                }
            }
        }
        RegionSummary {
            state: acc_state.unwrap_or(RegionState::Empty),
            flags: acc_flags,
        }
    }

    fn query_mid(&self, mid: &MidNode, sub_min: [usize; 3], sub_max: [usize; 3]) -> RegionSummary {
        if sub_min == [0, 0, 0] && sub_max == [Self::MID_EDGE; 3] {
            return mid.summary;
        }
        if let Some(uni) = mid.summary.uniform_sample() {
            return RegionSummary::from_uniform(uni, &self.emissive);
        }
        let pmin = [
            sub_min[0] >> CHUNK_SHIFT,
            sub_min[1] >> CHUNK_SHIFT,
            sub_min[2] >> CHUNK_SHIFT,
        ];
        let pmax = [
            (sub_max[0] - 1) >> CHUNK_SHIFT,
            (sub_max[1] - 1) >> CHUNK_SHIFT,
            (sub_max[2] - 1) >> CHUNK_SHIFT,
        ];
        let mut acc_state: Option<RegionState> = None;
        let mut acc_flags = SummaryFlags::NONE;

        for pz in pmin[2]..=pmax[2] {
            let p_z0 = pz << CHUNK_SHIFT;
            let lz0 = sub_min[2].saturating_sub(p_z0);
            let lz1 = (sub_max[2] - p_z0).min(CHUNK_EDGE_USIZE);
            for py in pmin[1]..=pmax[1] {
                let p_y0 = py << CHUNK_SHIFT;
                let ly0 = sub_min[1].saturating_sub(p_y0);
                let ly1 = (sub_max[1] - p_y0).min(CHUNK_EDGE_USIZE);
                for px in pmin[0]..=pmax[0] {
                    let p_x0 = px << CHUNK_SHIFT;
                    let lx0 = sub_min[0].saturating_sub(p_x0);
                    let lx1 = (sub_max[0] - p_x0).min(CHUNK_EDGE_USIZE);
                    let slot = slot_4(px as u8, py as u8, pz as u8);
                    let rs = match mid.get_slot(slot) {
                        MidSlot::Uniform(v) => RegionSummary::from_uniform(v, &self.emissive),
                        MidSlot::Page(page, page_summary) => {
                            if [lx0, ly0, lz0] == [0, 0, 0]
                                && [lx1, ly1, lz1] == [CHUNK_EDGE_USIZE; 3]
                            {
                                page_summary
                            } else {
                                inspect_chunk_subbox(
                                    page,
                                    [lx0 as u8, ly0 as u8, lz0 as u8],
                                    [lx1 as u8, ly1 as u8, lz1 as u8],
                                    &self.emissive,
                                )
                            }
                        }
                    };
                    acc_state = Some(match acc_state {
                        None => rs.state,
                        Some(prev) => merge_state(prev, rs.state),
                    });
                    acc_flags = acc_flags.union(rs.flags);
                }
            }
        }
        RegionSummary {
            state: acc_state.unwrap_or(RegionState::Empty),
            flags: acc_flags,
        }
    }

    fn stage_edits<'a>(
        &self,
        edits: &[(WorldVoxel, VoxelSample)],
        fallback_page: &mut dyn FnMut([i64; 3]) -> Option<&'a ChunkData>,
    ) -> (Vec<([i64; 3], ChunkData)>, Vec<UndoEntry>) {
        if edits.is_empty() {
            return (Vec::new(), Vec::new());
        }
        struct SortedEdit {
            page_coord: [i64; 3],
            local: [u8; 3],
            order: usize,
            world: WorldVoxel,
            sample: VoxelSample,
        }
        let mut sorted: Vec<SortedEdit> = edits
            .iter()
            .enumerate()
            .map(|(order, &(world, sample))| SortedEdit {
                page_coord: [
                    world.x >> CHUNK_SHIFT,
                    world.y >> CHUNK_SHIFT,
                    world.z >> CHUNK_SHIFT,
                ],
                local: [
                    (world.x as u8) & PAGE_MASK,
                    (world.y as u8) & PAGE_MASK,
                    (world.z as u8) & PAGE_MASK,
                ],
                order,
                world,
                sample,
            })
            .collect();
        sorted.sort_unstable_by_key(|e| (e.page_coord, e.local, e.order));

        // 同一体素坐标保留批次内最后一次写入。
        let mut dedup_len = 0_usize;
        for i in 0..sorted.len() {
            if i + 1 < sorted.len()
                && sorted[i].page_coord == sorted[i + 1].page_coord
                && sorted[i].local == sorted[i + 1].local
            {
                continue;
            }
            if dedup_len != i {
                sorted.swap(dedup_len, i);
            }
            dedup_len += 1;
        }
        sorted.truncate(dedup_len);

        let mut undo_entries = Vec::new();
        let mut local_batch: Vec<([u8; 3], VoxelSample)> = Vec::new();
        let mut staged = Vec::new();

        let mut cursor = 0;
        while cursor < sorted.len() {
            let page_coord = sorted[cursor].page_coord;
            let group_start = cursor;
            while cursor < sorted.len() && sorted[cursor].page_coord == page_coord {
                cursor += 1;
            }
            let uni_fallback;
            let current_page: &ChunkData = if let Some(p) = fallback_page(page_coord) {
                p
            } else {
                match self.lookup_page_slot(page_coord) {
                    Ok(arc) => arc.as_ref(),
                    Err(uni) => {
                        uni_fallback = ChunkData::uniform(uni);
                        &uni_fallback
                    }
                }
            };
            local_batch.clear();
            for e in &sorted[group_start..cursor] {
                let idx = ChunkIndex::from_coords(e.local[0], e.local[1], e.local[2])
                    .expect("32³ local coord");
                let old_sample = current_page.get(idx);
                if old_sample != e.sample {
                    undo_entries.push(UndoEntry {
                        world: e.world,
                        before: old_sample,
                        after: e.sample,
                    });
                    local_batch.push((e.local, e.sample));
                }
            }
            if !local_batch.is_empty() {
                let updated_page = apply_local_chunk_edits(current_page, &mut local_batch);
                staged.push((page_coord, updated_page));
            }
        }
        (staged, undo_entries)
    }

    /// 原子批量提交体素编辑，自动去重（后写覆盖先写）、按页/砖合批写时复制、自动折叠均匀节点并生成可校验 [`EditUndo`]。
    pub fn commit_edits(&mut self, edits: &[(WorldVoxel, VoxelSample)]) -> EditUndo {
        let (staged, undo_entries) = self.stage_edits(edits, &mut |_| None);
        if !staged.is_empty() {
            for (page_coord, updated_page) in staged {
                let write = if let Some(uni) = updated_page.uniform_value() {
                    PageWrite::Uniform(uni)
                } else {
                    PageWrite::MixedOwned(updated_page)
                };
                let _ = self.set_page_write_no_bump(page_coord, write);
            }
            self.bump_generation();
        }
        EditUndo {
            volume_id: self.volume_id,
            entries: undo_entries,
        }
    }

    /// 原子批量提交体素编辑（支持未物化冷块只读基准），返回撤销记录与本次实际变更的共享区块快照。
    pub fn commit_edits_with_fallback<'a>(
        &mut self,
        edits: &[(WorldVoxel, VoxelSample)],
        mut fallback_page: impl FnMut([i64; 3]) -> Option<&'a ChunkData>,
    ) -> (EditUndo, Vec<(ChunkCoord, Arc<ChunkData>)>) {
        let (staged_raw, undo_entries) = self.stage_edits(edits, &mut fallback_page);
        if staged_raw.is_empty() {
            return (
                EditUndo {
                    volume_id: self.volume_id,
                    entries: undo_entries,
                },
                Vec::new(),
            );
        }
        let mut staged = Vec::with_capacity(staged_raw.len());
        for (page_coord, updated_page) in staged_raw {
            let coord = ChunkCoord::new(page_coord[0], page_coord[1], page_coord[2]);
            let shared = if let Some(uni) = updated_page.uniform_value() {
                let _ = self.set_page_write_no_bump(page_coord, PageWrite::Uniform(uni));
                uniform_chunk_arc(uni)
            } else {
                self.set_page_write_no_bump(page_coord, PageWrite::MixedOwned(updated_page))
                    .0
                    .expect("混合页写入必返回共享叶页 Arc")
            };
            staged.push((coord, shared));
        }
        self.bump_generation();
        (
            EditUndo {
                volume_id: self.volume_id,
                entries: undo_entries,
            },
            staged,
        )
    }

    /// 原子校验并应用 [`EditUndo`]：先确认卷身份与全部目标体素仍等于 `after`，冲突时整批拒绝且零修改。
    pub fn apply_undo(&mut self, undo: EditUndo) -> Result<(), UndoConflict> {
        if undo.entries.is_empty() {
            return Ok(());
        }
        if undo.volume_id != self.volume_id {
            return Err(UndoConflict::VolumeMismatch {
                expected: undo.volume_id,
                actual: self.volume_id,
            });
        }
        for entry in &undo.entries {
            let actual = self.get_voxel(entry.world.x, entry.world.y, entry.world.z);
            if actual != entry.after {
                return Err(UndoConflict::VoxelModified {
                    world: entry.world,
                    expected: entry.after,
                    actual,
                });
            }
        }
        let restore: Vec<(WorldVoxel, VoxelSample)> = undo
            .entries
            .into_iter()
            .map(|e| (e.world, e.before))
            .collect();
        let _ = self.commit_edits(&restore);
        Ok(())
    }

    /// 原子校验并应用 [`EditUndo`]（支持未物化冷块只读基准）：冲突返回 `Err(conflict)` 且卷与代次保持零修改。
    pub fn apply_undo_with_fallback<'a>(
        &mut self,
        undo: EditUndo,
        mut fallback_page: impl FnMut([i64; 3]) -> Option<&'a ChunkData>,
    ) -> Result<Vec<(ChunkCoord, std::sync::Arc<ChunkData>)>, UndoConflict> {
        if undo.entries.is_empty() {
            return Ok(Vec::new());
        }
        if undo.volume_id != self.volume_id {
            return Err(UndoConflict::VolumeMismatch {
                expected: undo.volume_id,
                actual: self.volume_id,
            });
        }
        for entry in &undo.entries {
            let page_coord = [
                entry.world.x >> CHUNK_SHIFT,
                entry.world.y >> CHUNK_SHIFT,
                entry.world.z >> CHUNK_SHIFT,
            ];
            let actual = if let Some(page) = fallback_page(page_coord) {
                let idx = ChunkIndex::from_coords(
                    (entry.world.x as u8) & PAGE_MASK,
                    (entry.world.y as u8) & PAGE_MASK,
                    (entry.world.z as u8) & PAGE_MASK,
                )
                .expect("32³ local coord");
                page.get(idx)
            } else {
                self.get_voxel(entry.world.x, entry.world.y, entry.world.z)
            };
            if actual != entry.after {
                return Err(UndoConflict::VoxelModified {
                    world: entry.world,
                    expected: entry.after,
                    actual,
                });
            }
        }
        let restore: Vec<(WorldVoxel, VoxelSample)> = undo
            .entries
            .into_iter()
            .map(|e| (e.world, e.before))
            .collect();
        let (_, staged) = self.commit_edits_with_fallback(&restore, fallback_page);
        Ok(staged)
    }

    fn lookup_page_slot(&self, page_coord: [i64; 3]) -> Result<&Arc<ChunkData>, VoxelSample> {
        let super_coord = [
            page_coord[0] >> (2 * VDB_INTERNAL_SHIFT),
            page_coord[1] >> (2 * VDB_INTERNAL_SHIFT),
            page_coord[2] >> (2 * VDB_INTERNAL_SHIFT),
        ];
        let Some(root) = self.roots.get(&super_coord) else {
            return Err(VoxelSample::AIR);
        };
        let super_node = match root {
            RootEntry::Uniform(v) => return Err(*v),
            RootEntry::Branch(node) => node,
        };
        let mid_slot = slot_4(
            ((page_coord[0] >> VDB_INTERNAL_SHIFT) & 3) as u8,
            ((page_coord[1] >> VDB_INTERNAL_SHIFT) & 3) as u8,
            ((page_coord[2] >> VDB_INTERNAL_SHIFT) & 3) as u8,
        );
        let mid_node = match super_node.get_slot(mid_slot) {
            SuperSlot::Uniform(v) => return Err(v),
            SuperSlot::Mid(node) => node,
        };
        let leaf_slot = slot_4(
            (page_coord[0] & 3) as u8,
            (page_coord[1] & 3) as u8,
            (page_coord[2] & 3) as u8,
        );
        match mid_node.get_slot(leaf_slot) {
            MidSlot::Uniform(v) => Err(v),
            MidSlot::Page(page, _) => Ok(page),
        }
    }

    fn set_page_write_no_bump(
        &mut self,
        page_coord: [i64; 3],
        page: PageWrite,
    ) -> (Option<Arc<ChunkData>>, bool) {
        match (&page, self.lookup_page_slot(page_coord)) {
            (PageWrite::Uniform(uni), Err(existing)) if *uni == existing => return (None, false),
            (PageWrite::MixedArc(arc), Ok(existing)) if Arc::ptr_eq(existing, arc) => {
                return (Some(Arc::clone(existing)), false);
            }
            _ => {}
        }

        let super_coord = [
            page_coord[0] >> (2 * VDB_INTERNAL_SHIFT),
            page_coord[1] >> (2 * VDB_INTERNAL_SHIFT),
            page_coord[2] >> (2 * VDB_INTERNAL_SHIFT),
        ];
        let mid_slot = slot_4(
            ((page_coord[0] >> VDB_INTERNAL_SHIFT) & 3) as u8,
            ((page_coord[1] >> VDB_INTERNAL_SHIFT) & 3) as u8,
            ((page_coord[2] >> VDB_INTERNAL_SHIFT) & 3) as u8,
        );
        let leaf_slot = slot_4(
            (page_coord[0] & 3) as u8,
            (page_coord[1] & 3) as u8,
            (page_coord[2] & 3) as u8,
        );
        let emissive = &self.emissive;

        let root_entry = self
            .roots
            .entry(super_coord)
            .or_insert_with(|| RootEntry::Uniform(VoxelSample::AIR));
        let super_arc = match root_entry {
            RootEntry::Uniform(v) => {
                let bg = *v;
                *root_entry = RootEntry::Branch(Arc::new(SuperNode::uniform(bg, emissive)));
                match root_entry {
                    RootEntry::Branch(node) => node,
                    RootEntry::Uniform(_) => unreachable!(),
                }
            }
            RootEntry::Branch(node) => node,
        };

        let super_mut = Arc::make_mut(super_arc);
        let stored_arc = if let Some(mid_arc) = super_mut.get_mid_arc_mut(mid_slot) {
            let (mid_folded, stored_arc) =
                Arc::make_mut(mid_arc).set_slot_write(leaf_slot, page, emissive);
            if let Some(uni) = mid_folded {
                let super_folded = super_mut.set_mid_slot(mid_slot, Err(uni), emissive);
                if let Some(root_uni) = super_folded {
                    if root_uni == VoxelSample::AIR {
                        self.roots.remove(&super_coord);
                    } else {
                        self.roots.insert(super_coord, RootEntry::Uniform(root_uni));
                    }
                }
            } else {
                super_mut.recompute_summary(emissive);
            }
            stored_arc
        } else {
            let bg = match super_mut.get_slot(mid_slot) {
                SuperSlot::Uniform(v) => v,
                SuperSlot::Mid(_) => unreachable!(),
            };
            let mut mid_node = MidNode::uniform(bg, emissive);
            let (mid_folded, stored_arc) = mid_node.set_slot_write(leaf_slot, page, emissive);
            let replacement = match mid_folded {
                Some(uni) => Err(uni),
                None => Ok(Arc::new(mid_node)),
            };
            let super_folded = super_mut.set_mid_slot(mid_slot, replacement, emissive);
            if let Some(root_uni) = super_folded {
                if root_uni == VoxelSample::AIR {
                    self.roots.remove(&super_coord);
                } else {
                    self.roots.insert(super_coord, RootEntry::Uniform(root_uni));
                }
            }
            stored_arc
        };
        (stored_arc, true)
    }
}

#[derive(Debug, Clone)]
enum CachedSuper {
    Uniform(VoxelSample),
    Branch(Arc<SuperNode>),
}

#[derive(Debug, Clone)]
enum CachedMid {
    Uniform(VoxelSample),
    Node(Arc<MidNode>),
}

#[derive(Debug, Clone)]
enum CachedLeaf {
    Uniform(VoxelSample),
    Page(Arc<ChunkData>),
}

/// OpenVDB `ValueAccessor` 风格调用方/线程局部路径缓存访问器。
///
/// 缓存 `SuperNode -> MidNode -> Leaf` 路径，通过 `(volume_id, generation)` 在每次写提交或撤销后自动失效。
/// 建议仅在只读工作线程（构网/碰撞/光照）按 `thread_local!` 持有，主线程写路径不长期保留未清空的访问器。
#[derive(Debug, Clone, Default)]
pub struct PathAccessor {
    volume_id: u64,
    generation: u64,
    super_origin: [i64; 3],
    cached_super: Option<CachedSuper>,
    mid_origin: [i64; 3],
    cached_mid: Option<CachedMid>,
    leaf_origin: [i64; 3],
    cached_leaf: Option<CachedLeaf>,
}

impl PathAccessor {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            volume_id: 0,
            generation: 0,
            super_origin: [0; 3],
            cached_super: None,
            mid_origin: [0; 3],
            cached_mid: None,
            leaf_origin: [0; 3],
            cached_leaf: None,
        }
    }

    pub fn clear(&mut self) {
        self.volume_id = 0;
        self.generation = 0;
        self.cached_super = None;
        self.cached_mid = None;
        self.cached_leaf = None;
    }

    #[must_use]
    pub const fn cached_generation(&self) -> u64 {
        self.generation
    }

    #[inline]
    fn sync_generation(&mut self, volume: &VdbVolume) {
        if self.volume_id != volume.volume_id || self.generation != volume.generation {
            self.volume_id = volume.volume_id;
            self.generation = volume.generation;
            self.cached_super = None;
            self.cached_mid = None;
            self.cached_leaf = None;
        }
    }

    #[inline]
    fn resolve_mid(&mut self, volume: &VdbVolume, wx: i64, wy: i64, wz: i64) -> &CachedMid {
        self.sync_generation(volume);
        let mid_hit = self.cached_mid.is_some() && {
            let diff = (wx as u64 ^ self.mid_origin[0] as u64)
                | (wy as u64 ^ self.mid_origin[1] as u64)
                | (wz as u64 ^ self.mid_origin[2] as u64);
            (diff >> VdbVolume::MID_SHIFT) == 0
        };
        if !mid_hit {
            self.populate_mid(volume, wx, wy, wz);
        }
        self.cached_mid.as_ref().expect("已填充 MidNode 缓存")
    }

    #[cold]
    fn populate_mid(&mut self, volume: &VdbVolume, wx: i64, wy: i64, wz: i64) {
        let super_hit = self.cached_super.is_some() && {
            let diff = (wx as u64 ^ self.super_origin[0] as u64)
                | (wy as u64 ^ self.super_origin[1] as u64)
                | (wz as u64 ^ self.super_origin[2] as u64);
            (diff >> VdbVolume::SUPER_SHIFT) == 0
        };
        if !super_hit {
            let sc = [
                wx >> VdbVolume::SUPER_SHIFT,
                wy >> VdbVolume::SUPER_SHIFT,
                wz >> VdbVolume::SUPER_SHIFT,
            ];
            self.super_origin = [
                sc[0] << VdbVolume::SUPER_SHIFT,
                sc[1] << VdbVolume::SUPER_SHIFT,
                sc[2] << VdbVolume::SUPER_SHIFT,
            ];
            self.cached_super = Some(match volume.roots.get(&sc) {
                None => CachedSuper::Uniform(VoxelSample::AIR),
                Some(RootEntry::Uniform(v)) => CachedSuper::Uniform(*v),
                Some(RootEntry::Branch(node)) => CachedSuper::Branch(Arc::clone(node)),
            });
        }

        let mc = [
            wx >> VdbVolume::MID_SHIFT,
            wy >> VdbVolume::MID_SHIFT,
            wz >> VdbVolume::MID_SHIFT,
        ];
        self.mid_origin = [
            mc[0] << VdbVolume::MID_SHIFT,
            mc[1] << VdbVolume::MID_SHIFT,
            mc[2] << VdbVolume::MID_SHIFT,
        ];
        let mid_slot = slot_4((mc[0] & 3) as u8, (mc[1] & 3) as u8, (mc[2] & 3) as u8);
        self.cached_mid = Some(match self.cached_super.as_ref().expect("已填充") {
            CachedSuper::Uniform(v) => CachedMid::Uniform(*v),
            CachedSuper::Branch(super_node) => match super_node.get_slot(mid_slot) {
                SuperSlot::Uniform(v) => CachedMid::Uniform(v),
                SuperSlot::Mid(mid) => CachedMid::Node(Arc::clone(mid)),
            },
        });
    }

    #[inline]
    fn resolve_leaf(&mut self, volume: &VdbVolume, wx: i64, wy: i64, wz: i64) -> &CachedLeaf {
        self.sync_generation(volume);
        let leaf_hit = self.cached_leaf.is_some() && {
            let diff = (wx as u64 ^ self.leaf_origin[0] as u64)
                | (wy as u64 ^ self.leaf_origin[1] as u64)
                | (wz as u64 ^ self.leaf_origin[2] as u64);
            (diff >> CHUNK_SHIFT) == 0
        };
        if !leaf_hit {
            self.populate_leaf(volume, wx, wy, wz);
        }
        self.cached_leaf.as_ref().expect("已填充叶子缓存")
    }

    #[cold]
    fn populate_leaf(&mut self, volume: &VdbVolume, wx: i64, wy: i64, wz: i64) {
        let mid_hit = self.cached_mid.is_some() && {
            let diff = (wx as u64 ^ self.mid_origin[0] as u64)
                | (wy as u64 ^ self.mid_origin[1] as u64)
                | (wz as u64 ^ self.mid_origin[2] as u64);
            (diff >> VdbVolume::MID_SHIFT) == 0
        };
        if !mid_hit {
            self.populate_mid(volume, wx, wy, wz);
        }

        let pc = [wx >> CHUNK_SHIFT, wy >> CHUNK_SHIFT, wz >> CHUNK_SHIFT];
        self.leaf_origin = [
            pc[0] << CHUNK_SHIFT,
            pc[1] << CHUNK_SHIFT,
            pc[2] << CHUNK_SHIFT,
        ];
        let leaf_slot = slot_4((pc[0] & 3) as u8, (pc[1] & 3) as u8, (pc[2] & 3) as u8);
        self.cached_leaf = Some(match self.cached_mid.as_ref().expect("已填充") {
            CachedMid::Uniform(v) => CachedLeaf::Uniform(*v),
            CachedMid::Node(mid) => match mid.get_slot(leaf_slot) {
                MidSlot::Uniform(v) => CachedLeaf::Uniform(v),
                MidSlot::Page(page, _) => CachedLeaf::Page(Arc::clone(page)),
            },
        });
    }

    /// 带路径缓存的单格体素读取（写提交/撤销后自动代次失效重取）。
    #[inline]
    #[must_use]
    pub fn get_voxel(&mut self, volume: &VdbVolume, wx: i64, wy: i64, wz: i64) -> VoxelSample {
        match self.resolve_leaf(volume, wx, wy, wz) {
            CachedLeaf::Uniform(v) => *v,
            CachedLeaf::Page(page) => {
                let idx = ChunkIndex::from_coords(
                    (wx as u8) & PAGE_MASK,
                    (wy as u8) & PAGE_MASK,
                    (wz as u8) & PAGE_MASK,
                )
                .expect("32³ local coord");
                page.get(idx)
            }
        }
    }

    /// 带路径缓存的任意轴对齐包围盒读取（支持构网 `34³` 边带、碰撞提取及未来 0.5m 光照/流体掩码）。
    pub fn read_box(
        &mut self,
        volume: &VdbVolume,
        min_voxel: [i64; 3],
        dims: [usize; 3],
        out: &mut [VoxelSample],
    ) {
        let total = dims[0]
            .checked_mul(dims[1])
            .and_then(|v| v.checked_mul(dims[2]))
            .expect("box dimensions overflow usize");
        assert!(
            out.len() >= total,
            "output buffer too small: {} < {total}",
            out.len()
        );
        if total == 0 {
            return;
        }
        let page_edge = i128::from(CHUNK_EDGE);
        let min_i128 = [
            i128::from(min_voxel[0]),
            i128::from(min_voxel[1]),
            i128::from(min_voxel[2]),
        ];
        let end_i128 = [
            min_i128[0] + dims[0] as i128,
            min_i128[1] + dims[1] as i128,
            min_i128[2] + dims[2] as i128,
        ];
        let pmin = [
            (min_i128[0] >> CHUNK_SHIFT) as i64,
            (min_i128[1] >> CHUNK_SHIFT) as i64,
            (min_i128[2] >> CHUNK_SHIFT) as i64,
        ];
        let pmax = [
            ((end_i128[0] - 1) >> CHUNK_SHIFT) as i64,
            ((end_i128[1] - 1) >> CHUNK_SHIFT) as i64,
            ((end_i128[2] - 1) >> CHUNK_SHIFT) as i64,
        ];
        let max_valid_page = i64::MAX >> CHUNK_SHIFT;
        let stride_y = dims[0];
        let stride_z = dims[0] * dims[1];

        for pz in pmin[2]..=pmax[2] {
            let page_z0_i128 = i128::from(pz) << CHUNK_SHIFT;
            let ov_z0 = min_i128[2].max(page_z0_i128);
            let ov_z1 = end_i128[2].min(page_z0_i128 + page_edge);
            let src_z = (ov_z0 - page_z0_i128) as u8;
            let span_z = (ov_z1 - ov_z0) as u8;
            let dst_z = (ov_z0 - min_i128[2]) as usize;

            for py in pmin[1]..=pmax[1] {
                let page_y0_i128 = i128::from(py) << CHUNK_SHIFT;
                let ov_y0 = min_i128[1].max(page_y0_i128);
                let ov_y1 = end_i128[1].min(page_y0_i128 + page_edge);
                let src_y = (ov_y0 - page_y0_i128) as u8;
                let span_y = (ov_y1 - ov_y0) as u8;
                let dst_y = (ov_y0 - min_i128[1]) as usize;

                for px in pmin[0]..=pmax[0] {
                    let page_x0_i128 = i128::from(px) << CHUNK_SHIFT;
                    let ov_x0 = min_i128[0].max(page_x0_i128);
                    let ov_x1 = end_i128[0].min(page_x0_i128 + page_edge);
                    let src_x = (ov_x0 - page_x0_i128) as u8;
                    let span_x = (ov_x1 - ov_x0) as u8;
                    let dst_x = (ov_x0 - min_i128[0]) as usize;

                    if px > max_valid_page || py > max_valid_page || pz > max_valid_page {
                        fill_box_uniform(
                            out,
                            [dst_x, dst_y, dst_z],
                            [
                                usize::from(span_x),
                                usize::from(span_y),
                                usize::from(span_z),
                            ],
                            stride_y,
                            stride_z,
                            VoxelSample::AIR,
                        );
                        continue;
                    }
                    let page_x0 = page_x0_i128 as i64;
                    let page_y0 = page_y0_i128 as i64;
                    let page_z0 = page_z0_i128 as i64;
                    let leaf_slot = slot_4((px & 3) as u8, (py & 3) as u8, (pz & 3) as u8);
                    match self.resolve_mid(volume, page_x0, page_y0, page_z0) {
                        CachedMid::Uniform(value) => {
                            let v = *value;
                            fill_box_uniform(
                                out,
                                [dst_x, dst_y, dst_z],
                                [
                                    usize::from(span_x),
                                    usize::from(span_y),
                                    usize::from(span_z),
                                ],
                                stride_y,
                                stride_z,
                                v,
                            );
                        }
                        CachedMid::Node(mid) => match mid.get_slot(leaf_slot) {
                            MidSlot::Uniform(v) => {
                                fill_box_uniform(
                                    out,
                                    [dst_x, dst_y, dst_z],
                                    [
                                        usize::from(span_x),
                                        usize::from(span_y),
                                        usize::from(span_z),
                                    ],
                                    stride_y,
                                    stride_z,
                                    v,
                                );
                            }
                            MidSlot::Page(page, _) => {
                                page.read_box_overlap(
                                    [src_x, src_y, src_z],
                                    [span_x, span_y, span_z],
                                    [dst_x, dst_y, dst_z],
                                    dims,
                                    out,
                                );
                            }
                        },
                    }
                }
            }
        }
    }
}

#[inline]
fn fill_box_uniform(
    out: &mut [VoxelSample],
    dst_min: [usize; 3],
    span: [usize; 3],
    stride_y: usize,
    stride_z: usize,
    value: VoxelSample,
) {
    for dz in 0..span[2] {
        let z_off = (dst_min[2] + dz) * stride_z;
        for dy in 0..span[1] {
            let row = z_off + (dst_min[1] + dy) * stride_y + dst_min[0];
            out[row..row + span[0]].fill(value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::NaturalSample;

    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn range_i64(&mut self, lo: i64, hi_incl: i64) -> i64 {
            let span = (hi_incl - lo + 1) as u64;
            lo + (self.next_u64() % span) as i64
        }
    }

    fn test_emissive_rules() -> EmissiveRules {
        EmissiveRules::from_ids([BlockId(8)], [NaturalId(5)], [LiquidId(2)])
    }

    #[test]
    fn randomized_cross_boundary_read_write_undo_compaction_matches_dense_reference() {
        let origin = [-40_i64, -24, -40];
        let dims = [80_usize, 48, 80];
        let total = dims[0] * dims[1] * dims[2];
        let dense_idx = |x: i64, y: i64, z: i64| -> usize {
            let lx = (x - origin[0]) as usize;
            let ly = (y - origin[1]) as usize;
            let lz = (z - origin[2]) as usize;
            lx + dims[0] * (ly + dims[1] * lz)
        };

        let rules = test_emissive_rules();
        let mut dense = vec![VoxelSample::AIR; total];
        let mut vol = VdbVolume::new(rules.clone());
        let mut accessor = vol.make_accessor();
        let mut rng = SplitMix64(0x5645_5244_0012_CAFE);

        let palette = [
            VoxelSample::AIR,
            VoxelSample {
                natural: NaturalSample::saturated(NaturalId(3)),
                block: BlockId(0),
                liquid: LiquidId(0),
            },
            VoxelSample {
                natural: NaturalSample::new(NaturalId(1), 96).unwrap(),
                block: BlockId(0),
                liquid: LiquidId(0),
            },
            VoxelSample {
                natural: NaturalSample::AIR,
                block: BlockId(1),
                liquid: LiquidId(0),
            },
            VoxelSample {
                natural: NaturalSample::AIR,
                block: BlockId(8),
                liquid: LiquidId(0),
            },
            VoxelSample {
                natural: NaturalSample::saturated(NaturalId(5)),
                block: BlockId(0),
                liquid: LiquidId(0),
            },
            VoxelSample {
                natural: NaturalSample::AIR,
                block: BlockId(0),
                liquid: LiquidId(1),
            },
            VoxelSample {
                natural: NaturalSample::AIR,
                block: BlockId(0),
                liquid: LiquidId(2),
            },
        ];

        let mut undos = Vec::new();
        for round in 0..24 {
            let mut batch = Vec::new();
            let count = 40 + (rng.next_u64() as usize % 80);
            for _ in 0..count {
                let x = rng.range_i64(origin[0], origin[0] + dims[0] as i64 - 1);
                let y = rng.range_i64(origin[1], origin[1] + dims[1] as i64 - 1);
                let z = rng.range_i64(origin[2], origin[2] + dims[2] as i64 - 1);
                let s = palette[(rng.next_u64() as usize) % palette.len()];
                batch.push((WorldVoxel::new(x, y, z), s));
                dense[dense_idx(x, y, z)] = s;
            }
            if round == 6 {
                for z in -16..0 {
                    for y in -16..0 {
                        for x in -16..0 {
                            batch.push((WorldVoxel::new(x, y, z), palette[1]));
                            dense[dense_idx(x, y, z)] = palette[1];
                        }
                    }
                }
            }
            let prev_gen = vol.generation();
            let undo = vol.commit_edits(&batch);
            if !undo.is_empty() {
                assert_ne!(vol.generation(), prev_gen);
            }
            undos.push(undo);

            let mut read_back = vec![VoxelSample::AIR; total];
            accessor.read_box(&vol, origin, dims, &mut read_back);
            assert_eq!(
                read_back, dense,
                "round={round} read_box 必须与稠密参考逐格一致"
            );

            for _ in 0..64 {
                let x = rng.range_i64(origin[0], origin[0] + dims[0] as i64 - 1);
                let y = rng.range_i64(origin[1], origin[1] + dims[1] as i64 - 1);
                let z = rng.range_i64(origin[2], origin[2] + dims[2] as i64 - 1);
                let expected = dense[dense_idx(x, y, z)];
                assert_eq!(vol.get_voxel(x, y, z), expected);
                assert_eq!(accessor.get_voxel(&vol, x, y, z), expected);
            }

            for &(qx, qy, qz, edge) in &[
                (-32, -16, -32, 32_u32),
                (-16, -16, -16, 16_u32),
                (0, 0, 0, 32_u32),
                (-20, -10, -20, 34_u32),
            ] {
                let got = vol.query_region_summary([qx, qy, qz], edge);
                let mut exp_state: Option<RegionState> = None;
                let mut exp_flags = SummaryFlags::NONE;
                for dz in 0..i64::from(edge) {
                    for dy in 0..i64::from(edge) {
                        for dx in 0..i64::from(edge) {
                            let s = dense[dense_idx(qx + dx, qy + dy, qz + dz)];
                            let st = if is_air(s) {
                                RegionState::Empty
                            } else {
                                RegionState::Solid(s)
                            };
                            exp_state = Some(match exp_state {
                                None => st,
                                Some(p) => merge_state(p, st),
                            });
                            exp_flags = exp_flags.union(flags_for_sample(s, &rules));
                        }
                    }
                }
                assert_eq!(got.state, exp_state.unwrap());
                assert_eq!(got.flags, exp_flags);
            }
        }

        // 逆序全部撤销：必须折叠回 0 SuperNode / 0 MidNode / 0 MixedPage 全空状态。
        accessor.clear();
        for undo in undos.into_iter().rev() {
            vol.apply_undo(undo).expect("LIFO 逆序撤销不得冲突");
        }
        let mut after_undo = vec![VoxelSample::AIR; total];
        accessor.read_box(&vol, origin, dims, &mut after_undo);
        assert!(after_undo.iter().all(|&s| s == VoxelSample::AIR));
        let mem = vol.memory_breakdown();
        assert_eq!(mem.super_nodes, 0, "撤销回全空后应折叠掉全部 SuperNode");
        assert_eq!(mem.mid_nodes, 0, "撤销回全空后应折叠掉全部 MidNode");
        assert_eq!(mem.mixed_pages, 0, "撤销回全空后应折叠掉全部 MixedPage");
    }

    #[test]
    fn stale_or_conflicting_undo_is_rejected_atomically_while_disjoint_undo_succeeds() {
        let block_a = VoxelSample {
            natural: NaturalSample::AIR,
            block: BlockId(1),
            liquid: LiquidId(0),
        };
        let block_b = VoxelSample {
            natural: NaturalSample::AIR,
            block: BlockId(2),
            liquid: LiquidId(0),
        };
        let block_c = VoxelSample {
            natural: NaturalSample::AIR,
            block: BlockId(3),
            liquid: LiquidId(0),
        };

        let mut vol = VdbVolume::new(EmissiveRules::NONE);
        let pt_shared = WorldVoxel::new(4, 5, 6);
        let pt_other = WorldVoxel::new(7, 8, 9);
        let pt_disjoint = WorldVoxel::new(-20, 1, 2);

        // 批次 1: pt_shared: AIR -> A, pt_other: AIR -> A
        let u1 = vol.commit_edits(&[(pt_shared, block_a), (pt_other, block_a)]);
        // 批次 2（覆盖 pt_shared）: pt_shared: A -> B
        let u2 = vol.commit_edits(&[(pt_shared, block_b)]);
        // 批次 3（互不相交坐标）: pt_disjoint: AIR -> C
        let u3 = vol.commit_edits(&[(pt_disjoint, block_c)]);

        // 过期撤销 u1 必须因 pt_shared 已被改为 B 而整批原子拒绝，pt_other 也不得被半途改写！
        let err = vol.apply_undo(u1.clone()).unwrap_err();
        assert_eq!(
            err,
            UndoConflict::VoxelModified {
                world: pt_shared,
                expected: block_a,
                actual: block_b,
            }
        );
        assert_eq!(vol.get_voxel(4, 5, 6), block_b);
        assert_eq!(vol.get_voxel(7, 8, 9), block_a);

        // 克隆卷拒绝原卷的撤销记录。
        let mut cloned = vol.clone();
        assert!(matches!(
            cloned.apply_undo(u3.clone()),
            Err(UndoConflict::VolumeMismatch { .. })
        ));

        // 互不相交的 u3 可以独立安全撤销。
        vol.apply_undo(u3).expect("互不相交坐标的撤销应成功");
        assert_eq!(vol.get_voxel(-20, 1, 2), VoxelSample::AIR);

        // 先撤销 u2（B -> A），再撤销 u1（A -> AIR），全部干净回归空域。
        vol.apply_undo(u2).expect("先撤销后续编辑 u2 应成功");
        vol.apply_undo(u1).expect("冲突消除后再撤销 u1 应成功");
        assert_eq!(vol.get_voxel(4, 5, 6), VoxelSample::AIR);
        assert_eq!(vol.get_voxel(7, 8, 9), VoxelSample::AIR);
        assert_eq!(vol.memory_breakdown().super_nodes, 0);
    }

    #[test]
    fn cloned_vdb_volume_gets_unique_id_and_invalidates_path_accessor() {
        let block_a = VoxelSample {
            natural: NaturalSample::AIR,
            block: BlockId(7),
            liquid: LiquidId(0),
        };
        let block_b = VoxelSample {
            natural: NaturalSample::AIR,
            block: BlockId(9),
            liquid: LiquidId(0),
        };
        let block_c = VoxelSample {
            natural: NaturalSample::AIR,
            block: BlockId(11),
            liquid: LiquidId(0),
        };

        let mut base = VdbVolume::new(EmissiveRules::NONE);
        base.commit_edits(&[(WorldVoxel::new(-5, 3, 12), block_a)]);

        let mut forked = base.clone();
        assert_ne!(base.volume_id(), forked.volume_id());

        let mut diverged = base.clone();
        let mut base2 = base.clone();
        diverged.commit_edits(&[(WorldVoxel::new(-5, 3, 12), block_b)]);
        base2.commit_edits(&[(WorldVoxel::new(-5, 3, 12), block_c)]);
        assert_eq!(diverged.generation(), base2.generation());
        assert_ne!(diverged.volume_id(), base2.volume_id());

        let mut acc = base2.make_accessor();
        assert_eq!(acc.get_voxel(&base2, -5, 3, 12), block_c);
        assert_eq!(acc.get_voxel(&diverged, -5, 3, 12), block_b);
        assert_eq!(acc.get_voxel(&forked, -5, 3, 12), block_a);

        let mut out_a = [VoxelSample::AIR; 1];
        let mut out_b = [VoxelSample::AIR; 1];
        acc.read_box(&base2, [-5, 3, 12], [1, 1, 1], &mut out_a);
        acc.read_box(&diverged, [-5, 3, 12], [1, 1, 1], &mut out_b);
        assert_eq!(out_a[0], block_c);
        assert_eq!(out_b[0], block_b);

        forked.commit_edits(&[(WorldVoxel::new(-5, 3, 12), VoxelSample::AIR)]);
        assert_eq!(acc.get_voxel(&forked, -5, 3, 12), VoxelSample::AIR);
        assert_eq!(acc.get_voxel(&base, -5, 3, 12), block_a);
    }

    #[test]
    fn i64_max_boundary_query_summary_and_read_box_do_not_overflow() {
        let marker = VoxelSample {
            natural: NaturalSample::AIR,
            block: BlockId(42),
            liquid: LiquidId(1),
        };
        let mut vol = VdbVolume::new(EmissiveRules::NONE);
        let edge_pt = WorldVoxel::new(i64::MAX, i64::MAX, i64::MAX);
        vol.commit_edits(&[(edge_pt, marker)]);

        let min = [i64::MAX - 1, i64::MAX - 1, i64::MAX - 1];
        let summary = vol.query_region_summary(min, 4);
        assert_eq!(summary.state, RegionState::Mixed);
        assert!(summary.flags.is_fluid_active());

        let mut out = vec![VoxelSample::AIR; 4 * 4 * 4];
        let mut acc = vol.make_accessor();
        acc.read_box(&vol, min, [4, 4, 4], &mut out);
        for z in 0..4 {
            for y in 0..4 {
                for x in 0..4 {
                    let got = out[x + 4 * (y + 4 * z)];
                    let expected = if [x, y, z] == [1, 1, 1] {
                        marker
                    } else {
                        VoxelSample::AIR
                    };
                    assert_eq!(got, expected);
                }
            }
        }

        let summary_at_max = vol.query_region_summary([i64::MAX, i64::MAX, i64::MAX], 3);
        assert_eq!(summary_at_max.state, RegionState::Mixed);
        let mut small = [VoxelSample::AIR; 8];
        acc.read_box(&vol, [i64::MAX, i64::MAX, i64::MAX], [2, 2, 2], &mut small);
        assert_eq!(small[0], marker);
        assert!(small[1..].iter().all(|&s| s == VoxelSample::AIR));
    }

    #[test]
    fn emissive_rules_and_fluid_flags_track_all_three_columns_across_edits_and_undo() {
        let mut vol = VdbVolume::new(test_emissive_rules());
        let soil = VoxelSample {
            natural: NaturalSample::saturated(NaturalId(2)),
            block: BlockId(0),
            liquid: LiquidId(0),
        };
        let glow_block = VoxelSample {
            natural: NaturalSample::AIR,
            block: BlockId(8),
            liquid: LiquidId(0),
        };
        let glow_ore = VoxelSample {
            natural: NaturalSample::saturated(NaturalId(5)),
            block: BlockId(0),
            liquid: LiquidId(0),
        };
        let glow_lava = VoxelSample {
            natural: NaturalSample::AIR,
            block: BlockId(0),
            liquid: LiquidId(2),
        };

        let u_soil = vol.commit_edits(&[(WorldVoxel::new(-1, 2, 3), soil)]);
        let flags0 = vol.query_region_summary([-32, -32, -32], 64).flags;
        assert!(!flags0.is_emissive() && !flags0.is_fluid_active());

        for (sample, expect_fluid) in [(glow_block, false), (glow_ore, false), (glow_lava, true)] {
            let u = vol.commit_edits(&[(WorldVoxel::new(4, 5, 6), sample)]);
            let f = vol.query_region_summary([-32, -32, -32], 64).flags;
            assert!(f.is_emissive());
            assert_eq!(f.is_fluid_active(), expect_fluid);
            vol.apply_undo(u).unwrap();
            let f2 = vol.query_region_summary([-32, -32, -32], 64).flags;
            assert!(!f2.is_emissive() && !f2.is_fluid_active());
        }

        vol.apply_undo(u_soil).unwrap();
        assert_eq!(
            vol.query_region_summary([-32, -32, -32], 64),
            RegionSummary::EMPTY
        );
    }

    #[test]
    fn memory_breakdown_matches_chunk_heap_totals() {
        let chunk = ChunkData::from_fn(|idx| {
            let [x, y, z] = idx.coords();
            if y < 12 {
                VoxelSample {
                    natural: NaturalSample::saturated(NaturalId(3)),
                    block: BlockId(0),
                    liquid: LiquidId(0),
                }
            } else if y == 12 && (x + z) % 2 == 0 {
                VoxelSample {
                    natural: NaturalSample::new(NaturalId(1), 96).unwrap(),
                    block: BlockId(1),
                    liquid: LiquidId(0),
                }
            } else {
                VoxelSample::AIR
            }
        });
        assert_eq!(
            chunk.memory_breakdown().total_heap_bytes(),
            chunk.memory_usage().heap_bytes
        );
    }

    #[test]
    fn emissive_rules_compact_lookup_table_handles_boundaries_zero_ids_and_equality() {
        assert!(EmissiveRules::NONE.is_empty());
        assert_eq!(EmissiveRules::NONE.heap_bytes(), 0);
        assert!(!EmissiveRules::NONE.matches_sample(VoxelSample::AIR));

        // ID 0 保留给空气/无材质，传入全 0 必须归一化为空规则且零堆分配。
        let only_zeros = EmissiveRules::from_ids([BlockId(0)], [NaturalId(0)], [LiquidId(0)]);
        assert_eq!(only_zeros, EmissiveRules::NONE);
        assert_eq!(only_zeros.heap_bytes(), 0);

        // 覆盖 63/64 跨字边界与 u16::MAX 高位单点，验证三列隔离、乱序去重等价与紧凑内存占用。
        let high_only = EmissiveRules::from_ids([BlockId(u16::MAX)], [], []);
        assert!(high_only.has_block_rules());
        assert!(!high_only.has_natural_rules());
        assert!(!high_only.has_liquid_rules());
        assert!(high_only.matches_block(BlockId(u16::MAX)));
        assert!(!high_only.matches_block(BlockId(u16::MAX - 1)));
        assert!(!high_only.matches_block(BlockId(0)));
        assert!(!high_only.matches_natural(NaturalId(u16::MAX)));
        assert!(!high_only.matches_liquid(LiquidId(u16::MAX)));
        // 单个孤立高位 ID 只占 1 个 u64 载荷（8 字节）+ Arc 表头。
        assert_eq!(
            high_only.heap_bytes(),
            EmissiveRulesTable::OWNER_BYTES + size_of::<u64>()
        );

        let a = EmissiveRules::from_ids(
            [BlockId(64), BlockId(0), BlockId(63), BlockId(64)],
            [NaturalId(1), NaturalId(255)],
            [LiquidId(2), LiquidId(130)],
        );
        let b = EmissiveRules::from_ids(
            [BlockId(63), BlockId(64)],
            [NaturalId(255), NaturalId(1), NaturalId(0)],
            [LiquidId(130), LiquidId(2)],
        );
        assert_eq!(a, b);
        assert!(a.matches_block(BlockId(63)));
        assert!(a.matches_block(BlockId(64)));
        assert!(!a.matches_block(BlockId(62)));
        assert!(!a.matches_block(BlockId(65)));
        assert!(a.matches_natural(NaturalId(1)));
        assert!(a.matches_natural(NaturalId(255)));
        assert!(!a.matches_natural(NaturalId(2)));
        assert!(a.matches_liquid(LiquidId(2)));
        assert!(a.matches_liquid(LiquidId(130)));
        assert!(!a.matches_liquid(LiquidId(1)));
        assert!(!a.matches_sample(VoxelSample::AIR));
    }

    #[test]
    fn rebuild_summaries_updates_all_hierarchy_levels_dead_entries_clones_and_undo() {
        let block_a = VoxelSample {
            natural: NaturalSample::AIR,
            block: BlockId(8),
            liquid: LiquidId(0),
        };
        let block_b = VoxelSample {
            natural: NaturalSample::AIR,
            block: BlockId(9),
            liquid: LiquidId(0),
        };
        let nat_ore = VoxelSample {
            natural: NaturalSample::saturated(NaturalId(5)),
            block: BlockId(0),
            liquid: LiquidId(0),
        };
        let lava = VoxelSample {
            natural: NaturalSample::AIR,
            block: BlockId(0),
            liquid: LiquidId(2),
        };

        let rules_v1 = EmissiveRules::from_ids([BlockId(8)], [], []);
        let mut vol = VdbVolume::new(rules_v1.clone());

        // 1) RootEntry::Uniform（整块 512³ 均匀自然材质）位于 Super(1, 0, 0) -> [512..1024, 0..512, 0..512]
        let uni_ore_chunk = ChunkData::uniform(nat_ore);
        for cz in 0..16 {
            for cy in 0..16 {
                for cx in 16..32 {
                    vol.insert_chunk32(ChunkCoord::new(cx, cy, cz), uni_ore_chunk.clone());
                }
            }
        }
        assert_eq!(
            vol.memory_breakdown().super_nodes,
            0,
            "全均匀 512³ 应折叠为 RootEntry::Uniform"
        );

        // 2) SuperSlot::Uniform（整块 128³ 均匀液体）位于 Super(0,0,0) 的 Mid(1,0,0) -> [128..256, 0..128, 0..128]
        let uni_lava_chunk = ChunkData::uniform(lava);
        for cz in 0..4 {
            for cy in 0..4 {
                for cx in 4..8 {
                    vol.insert_chunk32(ChunkCoord::new(cx, cy, cz), uni_lava_chunk.clone());
                }
            }
        }

        // 3) MidSlot::Uniform（整块 32³ 均匀 block_b）位于 Chunk(1, 0, 0) -> [32..64, 0..32, 0..32]
        vol.insert_chunk32(ChunkCoord::new(1, 0, 0), ChunkData::uniform(block_b));

        // 4) MidSlot::Page（混合页）：Chunk(0, 0, 0) 含单格 block_a，保留 EditUndo 跨重刷验证
        let undo_block_a = vol.commit_edits(&[(WorldVoxel::new(3, 4, 5), block_a)]);

        // 5) 未压缩死条目混合页：Chunk(0, 0, 1) 曾写过 BlockId(8) 后改回 BlockId(1)，不得误报 EMISSIVE
        let mut dead_editor = ChunkData::uniform(VoxelSample::AIR).edit();
        let idx0 = ChunkIndex::from_coords(1, 1, 1).unwrap();
        dead_editor.set_block(idx0, BlockId(8));
        dead_editor.set_block(idx0, BlockId(1));
        let dead_chunk = dead_editor.finish();
        vol.insert_chunk32(ChunkCoord::new(0, 0, 1), dead_chunk);

        let snap_v1 = vol.clone();
        let mut accessor = vol.make_accessor();
        assert_eq!(accessor.get_voxel(&vol, 3, 4, 5), block_a);

        // 同规则重刷 O(1) 短路，不递增 generation。
        let gen_before_noop = vol.generation();
        vol.rebuild_summaries(rules_v1.clone());
        assert_eq!(vol.generation(), gen_before_noop);

        let has_emissive =
            |v: &VdbVolume, min, edge| v.query_region_summary(min, edge).flags.is_emissive();
        let has_fluid =
            |v: &VdbVolume, min, edge| v.query_region_summary(min, edge).flags.is_fluid_active();

        // 验证 v1（仅 BlockId(8) 发光）：
        assert!(has_emissive(&vol, [0, 0, 0], 512));
        assert!(has_emissive(&vol, [0, 0, 0], 128));
        assert!(has_emissive(&vol, [0, 0, 0], 32));
        assert!(!has_emissive(&vol, [0, 0, 32], 32));
        assert!(!has_emissive(&vol, [32, 0, 0], 32));
        assert!(!has_emissive(&vol, [128, 0, 0], 128));
        assert!(has_fluid(&vol, [128, 0, 0], 128));
        assert!(!has_emissive(&vol, [512, 0, 0], 512));

        // 切换至 v2（BlockId(9) + NaturalId(5) + LiquidId(2) 发光，BlockId(8) 取消发光）：
        let rules_v2 = EmissiveRules::from_ids([BlockId(9)], [NaturalId(5)], [LiquidId(2)]);
        vol.rebuild_summaries(rules_v2.clone());
        assert_eq!(vol.emissive_rules(), &rules_v2);
        assert_ne!(vol.generation(), gen_before_noop);

        // 全部层级必须与 v2 严格一致：
        assert!(!has_emissive(&vol, [0, 0, 0], 32));
        assert!(!has_emissive(&vol, [0, 0, 0], 16));
        assert!(has_emissive(&vol, [32, 0, 0], 32));
        assert!(has_emissive(&vol, [0, 0, 0], 128));
        assert!(has_emissive(&vol, [128, 0, 0], 128));
        assert!(has_fluid(&vol, [128, 0, 0], 128));
        assert!(has_emissive(&vol, [0, 0, 0], 512));
        assert!(has_emissive(&vol, [512, 0, 0], 512));
        assert!(has_emissive(&vol, [512, 0, 0], 32));
        assert!(!has_emissive(&vol, [0, 0, 32], 32));

        // 克隆快照 snap_v1 必须完全隔离，仍保持 v1 摘要。
        assert_eq!(snap_v1.emissive_rules(), &rules_v1);
        assert!(has_emissive(&snap_v1, [0, 0, 0], 32));
        assert!(!has_emissive(&snap_v1, [32, 0, 0], 32));
        assert!(!has_emissive(&snap_v1, [128, 0, 0], 128));
        assert!(!has_emissive(&snap_v1, [512, 0, 0], 512));

        // PathAccessor 在 rebuild_summaries 递增代次后可透明刷新读取。
        assert_eq!(accessor.get_voxel(&vol, 3, 4, 5), block_a);
        assert_eq!(accessor.get_voxel(&vol, 512, 0, 0), nat_ore);

        // 切换至 EmissiveRules::NONE（全部取消发光）：各级 EMISSIVE 归零且 FLUID_ACTIVE 保留。
        vol.rebuild_summaries(EmissiveRules::NONE);
        for (min, edge) in [
            ([0, 0, 0], 512),
            ([0, 0, 0], 128),
            ([32, 0, 0], 32),
            ([128, 0, 0], 128),
            ([512, 0, 0], 512),
        ] {
            assert!(!has_emissive(&vol, min, edge));
        }
        assert!(has_fluid(&vol, [128, 0, 0], 128));

        // 切回 rules_v1 后执行重刷前生成的 EditUndo，确认撤销兼容且新规则摘要正确清除。
        vol.rebuild_summaries(rules_v1);
        assert!(has_emissive(&vol, [0, 0, 0], 32));
        assert!(has_emissive(&vol, [0, 0, 0], 128));
        assert!(has_emissive(&vol, [0, 0, 0], 512));
        vol.apply_undo(undo_block_a)
            .expect("跨 rebuild_summaries 撤销旧编辑应成功");
        assert!(!has_emissive(&vol, [0, 0, 0], 32));
        assert!(!has_emissive(&vol, [0, 0, 0], 128));
        assert!(!has_emissive(&vol, [0, 0, 0], 512));
        assert!(has_fluid(&vol, [0, 0, 0], 512));
    }

    #[test]
    fn memory_breakdown_tracks_emissive_rules_across_empty_single_multi_and_reset() {
        let mut vol = VdbVolume::new(EmissiveRules::NONE);
        let m0 = vol.memory_breakdown();
        assert_eq!(m0.emissive_rules_bytes, 0);
        assert_eq!(m0.directory_bytes(), 0);
        assert_eq!(m0.total_bytes(), 0);

        // 切换为单发光 ID 规则：空卷总可达堆内存必须精确计入规则表头/Arc 控制块与单字位图。
        let single_rule = EmissiveRules::from_ids([BlockId(8)], [], []);
        vol.rebuild_summaries(single_rule.clone());
        let m1 = vol.memory_breakdown();
        let expect_single = EmissiveRulesTable::OWNER_BYTES + size_of::<u64>();
        assert_eq!(single_rule.heap_bytes(), expect_single);
        assert_eq!(m1.emissive_rules_bytes, expect_single);
        assert_eq!(m1.directory_bytes(), 0);
        assert_eq!(m1.total_bytes(), expect_single);

        // 切换为跨三列多字规则（block 3 words + natural 1 word + liquid 2 words = 6 words）。
        let multi_rule = EmissiveRules::from_ids(
            [BlockId(1), BlockId(130)],
            [NaturalId(5)],
            [LiquidId(2), LiquidId(65)],
        );
        vol.rebuild_summaries(multi_rule.clone());
        let m2 = vol.memory_breakdown();
        let expect_multi = EmissiveRulesTable::OWNER_BYTES + 6 * size_of::<u64>();
        assert_eq!(multi_rule.heap_bytes(), expect_multi);
        assert_eq!(m2.emissive_rules_bytes, expect_multi);
        assert!(m2.emissive_rules_bytes > m1.emissive_rules_bytes);
        assert_eq!(m2.total_bytes(), expect_multi);

        // 清空规则表后应回落至 0。
        vol.rebuild_summaries(EmissiveRules::NONE);
        let m3 = vol.memory_breakdown();
        assert_eq!(m3.emissive_rules_bytes, 0);
        assert_eq!(m3.total_bytes(), 0);

        // 带节点写入再撤销的卷：规则表字节与目录/载荷字节精确累加。
        vol.rebuild_summaries(single_rule);
        let undo = vol.commit_edits(&[(
            WorldVoxel::new(1, 2, 3),
            VoxelSample {
                natural: NaturalSample::AIR,
                block: BlockId(8),
                liquid: LiquidId(0),
            },
        )]);
        let m_active = vol.memory_breakdown();
        assert_eq!(m_active.emissive_rules_bytes, expect_single);
        assert_eq!(
            m_active.total_bytes(),
            m_active.emissive_rules_bytes
                + m_active.directory_bytes()
                + m_active.page_header_bytes
                + m_active.brick_payload_bytes
        );
        vol.apply_undo(undo).unwrap();
        let m_after_undo = vol.memory_breakdown();
        assert_eq!(m_after_undo.emissive_rules_bytes, expect_single);
        assert_eq!(
            m_after_undo.total_bytes(),
            m_after_undo.emissive_rules_bytes + m_after_undo.directory_bytes()
        );
    }

    #[test]
    fn set_chunk_arc_and_get_chunk_arc_share_pointer_and_fold_uniform() {
        let block_a = VoxelSample {
            natural: NaturalSample::AIR,
            block: BlockId(3),
            liquid: LiquidId(0),
        };
        let solid_stone = VoxelSample {
            natural: NaturalSample::saturated(NaturalId(2)),
            block: BlockId(0),
            liquid: LiquidId(0),
        };
        let mixed = Arc::new(ChunkData::from_fn(|idx| {
            let [x, y, z] = idx.coords();
            if x == 1 && y == 2 && z == 3 {
                block_a
            } else {
                VoxelSample::AIR
            }
        }));

        let mut vol = VdbVolume::new(EmissiveRules::NONE);
        let c0 = ChunkCoord::new(0, 0, 0);
        let c1 = ChunkCoord::new(1, 0, 0);

        // 1. 混合页通过 set_chunk_arc 零值克隆存入，get_chunk_arc 返回完全同一 Arc。
        vol.set_chunk_arc(c0, Arc::clone(&mixed));
        let got0 = vol.get_chunk_arc(c0).expect("已物化混合页必须返回 Some");
        assert!(Arc::ptr_eq(&got0, &mixed));
        let gen_before_noop = vol.generation();
        vol.set_chunk_arc(c0, Arc::clone(&mixed));
        assert_eq!(
            vol.generation(),
            gen_before_noop,
            "重复写入同一 Arc 应 O(1) 短路且不推进代次"
        );

        // 2. 相同 Arc 放入第二个坐标时 memory_breakdown 仅计一次堆载荷，不重复累加。
        let mem_one = vol.memory_breakdown();
        vol.set_chunk_arc(c1, Arc::clone(&mixed));
        let mem_two = vol.memory_breakdown();
        assert_eq!(mem_two.mixed_pages, 2);
        assert_eq!(mem_two.page_header_bytes, mem_one.page_header_bytes);
        assert_eq!(mem_two.brick_payload_bytes, mem_one.brick_payload_bytes);

        // 3. 均匀块通过 set_chunk_arc 写入时自动折叠并释放混合页。
        vol.set_chunk_arc(c0, Arc::new(ChunkData::uniform(solid_stone)));
        assert!(vol.get_chunk_arc(c0).is_none());
        assert_eq!(
            vol.get_chunk_arc_or_uniform(c0).uniform_value(),
            Some(solid_stone)
        );
        assert_eq!(
            vol.query_region_summary([0, 0, 0], 32).state,
            RegionState::Solid(solid_stone)
        );
        assert_eq!(vol.memory_breakdown().mixed_pages, 1);

        vol.set_chunk_arc(c0, Arc::new(ChunkData::uniform(VoxelSample::AIR)));
        vol.set_chunk_arc(c1, Arc::new(ChunkData::uniform(VoxelSample::AIR)));
        assert!(vol.get_chunk_arc(c0).is_none());
        assert!(vol.get_chunk_arc(c1).is_none());
        assert_eq!(vol.memory_breakdown().mixed_pages, 0);
        assert_eq!(vol.memory_breakdown().super_nodes, 0);
    }

    #[test]
    fn cow_write_and_undo_preserve_external_snapshot_and_reuse_unique_arc() {
        let block_a = VoxelSample {
            natural: NaturalSample::AIR,
            block: BlockId(4),
            liquid: LiquidId(0),
        };
        let block_b = VoxelSample {
            natural: NaturalSample::AIR,
            block: BlockId(5),
            liquid: LiquidId(0),
        };
        let cc = ChunkCoord::new(0, 0, 0);
        let p0 = WorldVoxel::new(2, 3, 4);
        let p1 = WorldVoxel::new(5, 6, 7);
        let idx0 = ChunkIndex::from_coords(2, 3, 4).unwrap();
        let idx1 = ChunkIndex::from_coords(5, 6, 7).unwrap();

        let mut vol = VdbVolume::new(EmissiveRules::NONE);
        let _u0 = vol.commit_edits(&[(p0, block_a)]);

        // 1. 无外部持有者（strong_count == 1）时，写入与撤销通过 Arc::make_mut 原地复用同一 Arc。
        let unique_ptr = {
            let arc = vol.get_chunk_arc(cc).unwrap();
            assert_eq!(Arc::strong_count(&arc), 2); // arc + vol
            Arc::as_ptr(&arc)
        };
        let u_inplace = vol.commit_edits(&[(p1, block_b)]);
        {
            let after = vol.get_chunk_arc(cc).unwrap();
            assert_eq!(Arc::as_ptr(&after), unique_ptr);
            assert_eq!(after.get(idx1), block_b);
        }
        vol.apply_undo(u_inplace).unwrap();
        {
            let after_undo = vol.get_chunk_arc(cc).unwrap();
            assert_eq!(Arc::as_ptr(&after_undo), unique_ptr);
            assert_eq!(after_undo.get(idx1), VoxelSample::AIR);
        }

        // 2. 外部持有快照时，commit_edits / commit_edits_with_fallback / apply_undo 必须 COW 隔离，绝不污染旧快照。
        let snap_before_edit = vol.get_chunk_arc(cc).unwrap();
        assert_eq!(snap_before_edit.get(idx0), block_a);
        assert_eq!(snap_before_edit.get(idx1), VoxelSample::AIR);

        let snap_before_undo = {
            let (u_cow_res, live) = {
                let (u_cow, staged) = vol.commit_edits_with_fallback(&[(p1, block_b)], |_| None);
                assert_eq!(staged.len(), 1);
                assert_eq!(Arc::strong_count(&snap_before_edit), 1);
                let live_after_edit = vol.get_chunk_arc(cc).unwrap();
                assert!(Arc::ptr_eq(&staged[0].1, &live_after_edit));
                assert!(!Arc::ptr_eq(&snap_before_edit, &live_after_edit));
                assert_eq!(snap_before_edit.get(idx1), VoxelSample::AIR);
                assert_eq!(live_after_edit.get(idx1), block_b);
                (u_cow, live_after_edit)
            };
            let undo_staged = vol
                .apply_undo_with_fallback(u_cow_res, |_| None)
                .expect("无冲突 COW 撤销必须成功");
            assert_eq!(undo_staged.len(), 1);
            assert_eq!(Arc::strong_count(&live), 1);
            let live_after_undo = vol.get_chunk_arc(cc).unwrap();
            assert!(Arc::ptr_eq(&undo_staged[0].1, &live_after_undo));
            assert!(!Arc::ptr_eq(&live, &live_after_undo));
            assert_eq!(live.get(idx1), block_b);
            assert_eq!(live_after_undo.get(idx1), VoxelSample::AIR);
            live_after_undo
        };

        // 3. 折叠回全空后旧快照仍保持不可变完整。
        let _ = vol.commit_edits(&[(p0, VoxelSample::AIR)]);
        assert!(vol.get_chunk_arc(cc).is_none());
        assert_eq!(vol.memory_breakdown().mixed_pages, 0);
        assert_eq!(snap_before_undo.get(idx0), block_a);
    }

    #[test]
    fn memory_breakdown_dedups_shared_columns_and_bricks_after_liquid_cow_fork() {
        let base_chunk = Arc::new(ChunkData::from_fn(|idx| {
            let [x, y, z] = idx.coords();
            if y < 8 {
                VoxelSample {
                    natural: NaturalSample::saturated(NaturalId(3)),
                    block: BlockId(0),
                    liquid: LiquidId(0),
                }
            } else if y == 8 && (x + z) % 2 == 0 {
                VoxelSample {
                    natural: NaturalSample::new(NaturalId(1), 96).unwrap(),
                    block: BlockId(2),
                    liquid: LiquidId(0),
                }
            } else {
                VoxelSample::AIR
            }
        }));
        let c0 = ChunkCoord::new(0, 0, 0);
        let c1 = ChunkCoord::new(1, 0, 0);

        let mut vol = VdbVolume::new(EmissiveRules::NONE);
        vol.set_chunk_arc(c0, Arc::clone(&base_chunk));
        vol.set_chunk_arc(c1, Arc::clone(&base_chunk));
        let mem_before = vol.memory_breakdown();
        assert_eq!(mem_before.mixed_pages, 2);

        // 仅修改 c1 的单个液体体素，触发列级 COW 分叉（natural 与 block 列及其 Brick 仍与 c0 共享）。
        let liq_sample = VoxelSample {
            natural: NaturalSample::AIR,
            block: BlockId(0),
            liquid: LiquidId(1),
        };
        let liq_voxel = WorldVoxel::new(33, 12, 3);
        let (undo, staged) = vol.commit_edits_with_fallback(&[(liq_voxel, liq_sample)], |_| None);
        assert_eq!(staged.len(), 1);

        let c0_arc = vol.get_chunk_arc(c0).unwrap();
        let c1_arc = vol.get_chunk_arc(c1).unwrap();
        assert!(!Arc::ptr_eq(&c0_arc, &c1_arc));
        assert!(c0_arc.shares_column(&c1_arc, crate::ColumnKind::Natural));
        assert!(c0_arc.shares_column(&c1_arc, crate::ColumnKind::Block));
        assert!(!c0_arc.shares_column(&c1_arc, crate::ColumnKind::Liquid));

        let liquid_only = ChunkData::from_fn(|idx| {
            if idx.coords() == [1, 12, 3] {
                liq_sample
            } else {
                VoxelSample::AIR
            }
        });
        let liq_pb = liquid_only.memory_breakdown();
        assert_eq!(liq_pb.shared_bricks, 1);

        let mem_after = vol.memory_breakdown();
        assert_eq!(mem_after.mixed_pages, 2);
        assert_eq!(mem_after.shared_bricks, mem_before.shared_bricks + 1);
        assert_eq!(
            mem_after.brick_payload_bytes,
            mem_before.brick_payload_bytes + liq_pb.brick_payload_bytes
        );
        assert_eq!(
            mem_after.page_header_bytes,
            mem_before.page_header_bytes + MidNode::LEAF_ARC_OWNER_BYTES + liq_pb.header_bytes
        );

        // 撤销液体编辑并恢复到 c0 相同页后，不再保留额外液体列开销。
        let _ = vol.apply_undo_with_fallback(undo, |_| None).unwrap();
        let mem_reverted = vol.memory_breakdown();
        assert_eq!(mem_reverted.shared_bricks, mem_before.shared_bricks);
        assert_eq!(
            mem_reverted.brick_payload_bytes,
            mem_before.brick_payload_bytes
        );
    }
}
