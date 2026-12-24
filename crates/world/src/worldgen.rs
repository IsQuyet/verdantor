use std::num::NonZeroU16;

use mesher::{
    FIELD_EDGE, FIELD_EDGE2, SurfaceGeometry, SurfaceScratch, TransitionFace, TransitionSpec,
};
use voxel::{
    CHUNK_EDGE, CHUNK_EDGE_USIZE, ChunkCoord, ChunkData, LiquidId, NaturalId, NaturalSample,
    VoxelSample,
};

use crate::{
    content::ContentRegistry,
    lod::LodCoord,
    lod_tree::{LodContentBounds, RegionClass},
};

/// 地形生成阶段从 `ContentRegistry` 一次性解析出的紧凑自然材质编号表（热路径零查找开销）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TerrainPalette {
    pub grass: NaturalId,
    pub soil: NaturalId,
    pub rock: NaturalId,
    pub sand: NaturalId,
}

impl TerrainPalette {
    /// 初始化期从只读 [`ContentRegistry`] 解析地形所需的 4 种基础自然材质。
    pub fn from_registry(registry: &ContentRegistry) -> Result<Self, String> {
        let resolve = |name: &str| -> Result<NaturalId, String> {
            registry
                .natural_id_by_name(name)
                .filter(|id| id.0 != 0)
                .ok_or_else(|| format!("内容包缺少地形必需自然材质 '{name}'"))
        };
        Ok(Self {
            grass: resolve("core:grass")?,
            soil: resolve("core:soil")?,
            rock: resolve("core:rock")?,
            sand: resolve("core:sand")?,
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct TerrainNz {
    grass: NonZeroU16,
    soil: NonZeroU16,
    rock: NonZeroU16,
    sand: NonZeroU16,
}

impl TerrainNz {
    fn from_palette(palette: TerrainPalette) -> Result<Self, String> {
        let nz = |name: &str, id: NaturalId| {
            NonZeroU16::new(id.0).ok_or_else(|| format!("地形材质 '{name}' 编号不能为 0"))
        };
        Ok(Self {
            grass: nz("grass", palette.grass)?,
            soil: nz("soil", palette.soil)?,
            rock: nz("rock", palette.rock)?,
            sand: nz("sand", palette.sand)?,
        })
    }
}

pub(crate) const WATER_ID: LiquidId = LiquidId(1);
const FIELD_AREA: usize = FIELD_EDGE * FIELD_EDGE;
const COARSE_STEP: usize = 4;
const COARSE_EDGE: usize = CHUNK_EDGE_USIZE / COARSE_STEP + 1; // 9
const LOD_CAVE_EDGE: usize = FIELD_EDGE / COARSE_STEP + 1; // 10
const LOD_CAVE_VOLUME: usize = LOD_CAVE_EDGE * LOD_CAVE_EDGE * LOD_CAVE_EDGE; // 1000

/// 支持超过 16 种材质且与遍历顺序无关的确定性材质计票器（供硬方块粗层多数投票使用）。
#[derive(Default)]
pub(crate) struct MaterialVoteCounter {
    inline: [(u16, u32); 16],
    inline_len: usize,
    overflow: Vec<(u16, u32)>,
}

impl MaterialVoteCounter {
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.inline_len = 0;
        self.overflow.clear();
    }

    #[inline]
    pub(crate) fn add_weighted(&mut self, id: u16, weight: u32) {
        if id == 0 || weight == 0 {
            return;
        }
        for entry in &mut self.inline[..self.inline_len] {
            if entry.0 == id {
                entry.1 = entry.1.saturating_add(weight);
                return;
            }
        }
        if self.inline_len < self.inline.len() {
            self.inline[self.inline_len] = (id, weight);
            self.inline_len += 1;
            return;
        }
        for entry in &mut self.overflow {
            if entry.0 == id {
                entry.1 = entry.1.saturating_add(weight);
                return;
            }
        }
        self.overflow.push((id, weight));
    }

    #[inline]
    pub(crate) fn add(&mut self, id: u16) {
        self.add_weighted(id, 1);
    }

    #[inline]
    pub(crate) fn majority_id(&self) -> u16 {
        let mut best_id = 0_u16;
        let mut best_cnt = 0_u32;
        for &(id, cnt) in self.inline[..self.inline_len]
            .iter()
            .chain(self.overflow.iter())
        {
            if cnt > best_cnt || (cnt == best_cnt && id < best_id) {
                best_id = id;
                best_cnt = cnt;
            }
        }
        best_id
    }
}

const HEIGHT_DOMAIN: u64 = 0x4845_4947_4854_3031;
const CAVE_DOMAIN_A: u64 = 0x4341_5645_5F41_3031;
const CAVE_DOMAIN_B: u64 = 0x4341_5645_5F42_3032;
const CAVE_DOMAIN_C: u64 = 0x4341_5645_5F43_3033;

const CAVE_MIN_REL_Y: f32 = -128.0;
const CAVE_MAX_REL_Y: f32 = -6.0;
const CAVE_THRESHOLD: f32 = 0.022;
const CAVE_DIST_SCALE: f32 = 52.0;

/// 默认浅表洞口窄带埋深（体素；`24` 体素 = `12.0m`）。
///
/// 密度编码饱和半宽为 `2.0` 体素，因此在距真 3D 宏壳外表面 `0..11.0m` 埋深内，
/// 表壳场 `F_shell` 与完整场 `F_full` 逐位完全一致，完整保留可见洞口与浅层凹陷；
/// 在 `11.0..12.0m` 埋深处通过宏壳有符号距离平滑封为水密实岩后壁，深腹跳过洞穴噪声。
pub const DEFAULT_CAVE_MOUTH_DEPTH_VOXELS: u16 = 24;

/// 消费方无关的真 3D 宏壳（Macro Shell）保守区域分类结果。
///
/// 将“宏壳外表面与 3D 埋深”和“内部洞穴网络”显式解耦为真 3D 场语义（不假设 2D 高度图，
/// 兼容未来真 3D 悬崖、浮岛与巨型洞窟扩展），供 `LodTree`、天光列顶遮挡以及未来粗光照剪裁图等
/// 下游消费方统一查询，不把特定消费方策略写死在地形生成器内。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MacroShellClass {
    /// 区域（含可选构网边带）严格位于宏壳之外且全为均匀空气。
    OutsideAir,
    /// 区域（含可选构网边带）严格位于宏壳之外且全为均匀水体。
    OutsideWater,
    /// 区域可能触及宏壳外表面或海面。
    SurfaceBand,
    /// 区域严格埋藏于宏壳实体内部，任意采样点到宏壳外表面的 3D 保守最小埋深不小于
    /// `min_burial_voxels`（体素，>= 0，1 体素 = 0.5m）。
    DeepInterior { min_burial_voxels: f32 },
}

impl MacroShellClass {
    #[inline]
    #[must_use]
    pub const fn is_outside_air(self) -> bool {
        matches!(self, Self::OutsideAir)
    }

    #[inline]
    #[must_use]
    pub const fn is_outside_water(self) -> bool {
        matches!(self, Self::OutsideWater)
    }

    #[inline]
    #[must_use]
    pub const fn is_surface_band(self) -> bool {
        matches!(self, Self::SurfaceBand)
    }

    #[inline]
    #[must_use]
    pub const fn is_deep_interior(self) -> bool {
        matches!(self, Self::DeepInterior { .. })
    }

    #[inline]
    #[must_use]
    pub const fn min_burial_voxels(self) -> Option<f32> {
        match self {
            Self::DeepInterior { min_burial_voxels } => Some(min_burial_voxels),
            Self::OutsideAir | Self::OutsideWater | Self::SurfaceBand => None,
        }
    }
}

/// 地形场求值域：显式区分完整内部洞穴场（`F_full`）与深腹封洞宏壳场（`F_shell`）。
///
/// 同一求值域内全层 `L0..=L4` 共享逐格位级一致的有效 L0 符号与 1:2 过渡二分，保证严格 0 开放边水密。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TerrainFieldMode {
    /// 完整权威场（`F_full`）：宏壳外表面 + 全深度内部洞穴网络（用于玩家近身完整域、物理碰撞与 VDB 脏块区）。
    #[default]
    Full,
    /// 远景宏壳表壳场（`F_shell`）：宏壳外表面 + 埋深 `<= cave_mouth_depth_voxels` 的浅表洞口窄带；
    /// 凡 3D 宏壳有符号距离 `d_macro < -cave_mouth_depth_voxels` 的深腹区域封为实心岩并跳过洞穴噪声。
    MacroShell { cave_mouth_depth_voxels: u16 },
}

impl TerrainFieldMode {
    /// 返回默认浅表洞口窄带宽度（`DEFAULT_CAVE_MOUTH_DEPTH_VOXELS`）的宏壳表壳场模式。
    #[inline]
    #[must_use]
    pub const fn default_macro_shell() -> Self {
        Self::MacroShell {
            cave_mouth_depth_voxels: DEFAULT_CAVE_MOUTH_DEPTH_VOXELS,
        }
    }
}

/// 计算指定场求值域下当前点的有效洞穴上界（返回 `None` 表示深腹已饱和封死为实心岩，可跳过洞穴噪声求值）。
#[inline]
fn cave_cap_for_mode(terrain_dist: f32, rel_y: f32, mode: TerrainFieldMode) -> Option<f32> {
    let roof_cap = (CAVE_MAX_REL_Y - rel_y).min(rel_y - CAVE_MIN_REL_Y);
    let cap = match mode {
        TerrainFieldMode::Full => roof_cap,
        TerrainFieldMode::MacroShell {
            cave_mouth_depth_voxels,
        } => roof_cap.min(f32::from(cave_mouth_depth_voxels) + terrain_dist),
    };
    if cap > -2.5 { Some(cap) } else { None }
}

#[derive(Clone, Copy)]
struct HeightOctave {
    shift: u8,
    weight: f32,
}

const HEIGHT_OCTAVES: [HeightOctave; 3] = [
    HeightOctave {
        shift: 7,
        weight: 16.0 / 21.0,
    },
    HeightOctave {
        shift: 5,
        weight: 4.0 / 21.0,
    },
    HeightOctave {
        shift: 4,
        weight: 1.0 / 21.0,
    },
];

/// 基础地形生成参数。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TerrainConfig {
    pub seed: u64,
    pub base_height: i64,
    pub sea_level: i64,
    pub relief: f32,
    pub caves: bool,
}

impl Default for TerrainConfig {
    fn default() -> Self {
        Self {
            seed: 0x5645_5244_414E_5431,
            base_height: 6,
            sea_level: 0,
            relief: 20.0,
            caves: true,
        }
    }
}

/// 可跨 Chunk 复用的地形生成工作缓冲（热路径零重复堆分配）。
#[derive(Debug)]
pub struct WorldgenScratch {
    heights: [f32; FIELD_AREA],
    inv_normals: [f32; FIELD_AREA],
    grad_x: [f32; FIELD_AREA],
    grad_z: [f32; FIELD_AREA],
    cave_coarse: [f32; LOD_CAVE_VOLUME],
    /// L0/L1 对齐 4 格洞穴缓存（供 36³ 边带填充与粗边二分复用，按需扩容）。
    cave_l0_grid: Vec<f32>,
}

impl Default for WorldgenScratch {
    fn default() -> Self {
        Self {
            heights: [0.0; FIELD_AREA],
            inv_normals: [1.0; FIELD_AREA],
            grad_x: [0.0; FIELD_AREA],
            grad_z: [0.0; FIELD_AREA],
            cave_coarse: [-16.0; LOD_CAVE_VOLUME],
            cave_l0_grid: Vec::new(),
        }
    }
}

#[derive(Clone, Copy)]
struct CaveGridView<'a> {
    grid: &'a [f32],
    cx0: i128,
    cy0: i128,
    cz0: i128,
    nx: usize,
    ny: usize,
    nz: usize,
}

impl CaveGridView<'_> {
    #[inline]
    fn sample_if_in_bounds(&self, wx: i128, wy: i128, wz: i128) -> Option<f32> {
        let gs = COARSE_STEP as i128;
        let max_x = self.cx0 + (self.nx as i128 - 1) * gs;
        let max_y = self.cy0 + (self.ny as i128 - 1) * gs;
        let max_z = self.cz0 + (self.nz as i128 - 1) * gs;
        if wx >= self.cx0
            && wx < max_x
            && wy >= self.cy0
            && wy < max_y
            && wz >= self.cz0
            && wz < max_z
        {
            Some(sample_l0_cave_grid(
                self.grid, self.cx0, self.cy0, self.cz0, self.nx, self.ny, wx, wy, wz,
            ))
        } else {
            None
        }
    }
}

#[derive(Clone, Copy)]
struct CaveGridMeta {
    cx0: i128,
    cy0: i128,
    cz0: i128,
    nx: usize,
    ny: usize,
    nz: usize,
}

/// 轻量栈上程序化 L0 采样器（含 1-slot 高度列与 1-slot 4×4×4 洞穴格缓存，与 `sample_l0_voxel_in_mode` 逐位一致）。
pub(crate) struct ProceduralL0Sampler<'a> {
    generator: &'a TerrainGenerator,
    mode: TerrainFieldMode,
    cached_col: Option<(i128, i128, f32, f32)>,
    cave_grid: Option<CaveGridView<'a>>,
    cached_cave_cell: Option<([i128; 3], [f32; 8])>,
}

impl<'a> ProceduralL0Sampler<'a> {
    #[cfg(test)]
    #[inline]
    pub(crate) fn new(generator: &'a TerrainGenerator) -> Self {
        Self::new_in_mode(generator, TerrainFieldMode::Full)
    }

    #[inline]
    pub(crate) fn new_in_mode(generator: &'a TerrainGenerator, mode: TerrainFieldMode) -> Self {
        Self {
            generator,
            mode,
            cached_col: None,
            cave_grid: None,
            cached_cave_cell: None,
        }
    }

    #[inline]
    fn with_cave_grid_in_mode(
        generator: &'a TerrainGenerator,
        mode: TerrainFieldMode,
        cave_grid: Option<CaveGridView<'a>>,
    ) -> Self {
        Self {
            generator,
            mode,
            cached_col: None,
            cave_grid,
            cached_cave_cell: None,
        }
    }

    #[inline]
    pub(crate) fn sample_natural(&mut self, wx: i128, wy: i128, wz: i128) -> NaturalSample {
        let base_i = i128::from(self.generator.config.base_height);
        let sea_i = i128::from(self.generator.config.sea_level);
        let rel_y = (wy - base_i) as f32 + 0.5;
        let deep_rock_margin = match self.mode {
            TerrainFieldMode::Full => 4.0 * self.generator.max_normalizer,
            TerrainFieldMode::MacroShell {
                cave_mouth_depth_voxels,
            } => (f32::from(cave_mouth_depth_voxels) + 4.0) * self.generator.max_normalizer,
        };
        let deep_below = rel_y <= -self.generator.max_relief - deep_rock_margin;

        if deep_below && matches!(self.mode, TerrainFieldMode::MacroShell { .. }) {
            return NaturalSample::from_density(0, self.generator.nz.rock);
        }

        let (terrain_dist, inv_norm) = if deep_below {
            (-4.0_f32, 1.0_f32)
        } else {
            let (rel_h, inv_n) = match self.cached_col {
                Some((cx, cz, ch, cn)) if cx == wx && cz == wz => (ch, cn),
                _ => {
                    let (ch, cn) = self.generator.eval_height_at_i128(wx, wz);
                    self.cached_col = Some((wx, wz, ch, cn));
                    (ch, cn)
                }
            };
            ((rel_y - rel_h) * inv_n, inv_n)
        };

        let mut dist = terrain_dist;
        let in_cave_y =
            self.generator.config.caves && (CAVE_MIN_REL_Y..=CAVE_MAX_REL_Y).contains(&rel_y);
        if in_cave_y && let Some(cap) = cave_cap_for_mode(terrain_dist, rel_y, self.mode) {
            let cave_dist = self.eval_cave_cached(wx, wy, wz);
            dist = dist.max(cave_dist.min(cap));
        }

        let density = encode_distance_f32(dist);
        if density < NaturalSample::SURFACE {
            let mat = if deep_below {
                self.generator.nz.rock
            } else {
                let rel_sea_y = (wy - sea_i) as f32 + 0.5;
                classify_material(
                    &self.generator.nz,
                    terrain_dist,
                    rel_sea_y,
                    inv_norm,
                    in_cave_y && dist > terrain_dist + 0.01,
                )
            };
            NaturalSample::from_density(density, mat)
        } else {
            NaturalSample::from_density(density, self.generator.nz.rock)
        }
    }

    #[inline]
    fn eval_cave_cached(&mut self, wx: i128, wy: i128, wz: i128) -> f32 {
        if let Some(view) = self.cave_grid
            && let Some(val) = view.sample_if_in_bounds(wx, wy, wz)
        {
            return val;
        }
        let gs = COARSE_STEP as i128;
        let gx0 = wx.div_euclid(gs) * gs;
        let gy0 = wy.div_euclid(gs) * gs;
        let gz0 = wz.div_euclid(gs) * gs;
        let fx = (wx - gx0) as f32 * (1.0 / COARSE_STEP as f32);
        let fy = (wy - gy0) as f32 * (1.0 / COARSE_STEP as f32);
        let fz = (wz - gz0) as f32 * (1.0 / COARSE_STEP as f32);

        let vals = match self.cached_cave_cell {
            Some((key, cached)) if key == [gx0, gy0, gz0] => cached,
            _ => {
                let seed = self.generator.config.seed;
                let v = [
                    eval_cave_raw(seed, gx0, gy0, gz0),
                    eval_cave_raw(seed, gx0 + gs, gy0, gz0),
                    eval_cave_raw(seed, gx0, gy0 + gs, gz0),
                    eval_cave_raw(seed, gx0 + gs, gy0 + gs, gz0),
                    eval_cave_raw(seed, gx0, gy0, gz0 + gs),
                    eval_cave_raw(seed, gx0 + gs, gy0, gz0 + gs),
                    eval_cave_raw(seed, gx0, gy0 + gs, gz0 + gs),
                    eval_cave_raw(seed, gx0 + gs, gy0 + gs, gz0 + gs),
                ];
                self.cached_cave_cell = Some(([gx0, gy0, gz0], v));
                v
            }
        };

        let x00 = if fx > 0.0 {
            vals[0] + fx * (vals[1] - vals[0])
        } else {
            vals[0]
        };
        let x10 = if fx > 0.0 {
            vals[2] + fx * (vals[3] - vals[2])
        } else {
            vals[2]
        };
        let x01 = if fx > 0.0 {
            vals[4] + fx * (vals[5] - vals[4])
        } else {
            vals[4]
        };
        let x11 = if fx > 0.0 {
            vals[6] + fx * (vals[7] - vals[6])
        } else {
            vals[6]
        };
        let y0 = if fy > 0.0 {
            x00 + fy * (x10 - x00)
        } else {
            x00
        };
        let y1 = if fy > 0.0 {
            x01 + fy * (x11 - x01)
        } else {
            x01
        };
        if fz > 0.0 { y0 + fz * (y1 - y0) } else { y0 }
    }
}

/// 无状态确定性基础地形生成器（O(1) 均匀折叠 + 4 格粗采样洞穴插值）。
#[derive(Debug, Clone, Copy)]
pub struct TerrainGenerator {
    config: TerrainConfig,
    palette: TerrainPalette,
    nz: TerrainNz,
    max_relief: f32,
    max_normalizer: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LodHaloFill {
    EmptyNoBuffers,
    EmptyWithBuffers(bool),
    SunlitSurface,
    EnclosedUnderground,
}

impl TerrainGenerator {
    #[must_use]
    pub fn new(config: TerrainConfig) -> Self {
        Self::from_registry(config, ContentRegistry::builtin_core())
            .expect("内置官方 core 内容包必包含地形基础自然材质")
    }

    /// 从指定 [`ContentRegistry`] 一次性解析地形材质调色板并构造生成器。
    pub fn from_registry(
        config: TerrainConfig,
        registry: &ContentRegistry,
    ) -> Result<Self, String> {
        let palette = TerrainPalette::from_registry(registry)?;
        Self::with_palette(config, palette)
    }

    /// 使用显式解析后的 [`TerrainPalette`] 构造生成器（热路径零字符串/哈希查询）。
    pub fn with_palette(config: TerrainConfig, palette: TerrainPalette) -> Result<Self, String> {
        let nz = TerrainNz::from_palette(palette)?;
        let relief = config.relief.abs();
        // 2D 单位梯度 + 五次平滑核，每层缩放 1.4 后单层幅值严格 < 1.0，保守取 1.05。
        let max_relief = relief * 1.05 + 0.5;
        let max_axis_grad = relief
            * 4.2
            * HEIGHT_OCTAVES
                .iter()
                .map(|o| o.weight / f32::from(1_u16 << o.shift))
                .sum::<f32>();
        let max_normalizer = (1.0 + 2.0 * max_axis_grad * max_axis_grad).sqrt();
        Ok(Self {
            config,
            palette,
            nz,
            max_relief,
            max_normalizer,
        })
    }

    #[must_use]
    pub const fn config(&self) -> TerrainConfig {
        self.config
    }

    #[must_use]
    pub const fn palette(&self) -> TerrainPalette {
        self.palette
    }

    #[inline]
    pub(crate) const fn rock_sample(&self) -> VoxelSample {
        rock_sample(self.palette.rock)
    }

    #[must_use]
    pub fn generate_chunk(&self, coord: ChunkCoord) -> ChunkData {
        let mut scratch = WorldgenScratch::default();
        self.generate_chunk_with(coord, &mut scratch)
    }

    /// 复用工作缓冲生成确定性 32³ Chunk（完整权威场 `TerrainFieldMode::Full`）。
    #[must_use]
    pub fn generate_chunk_with(
        &self,
        coord: ChunkCoord,
        scratch: &mut WorldgenScratch,
    ) -> ChunkData {
        self.generate_chunk_in_mode_with(coord, TerrainFieldMode::Full, scratch)
    }

    /// 按指定场求值域（`Full` 或 `MacroShell`）复用工作缓冲生成确定性 32³ Chunk。
    #[must_use]
    pub fn generate_chunk_in_mode_with(
        &self,
        coord: ChunkCoord,
        mode: TerrainFieldMode,
        scratch: &mut WorldgenScratch,
    ) -> ChunkData {
        let Some([ox, oy, oz]) = coord.origin_voxel() else {
            return ChunkData::uniform(VoxelSample::AIR);
        };
        if let Some(uniform) = self.coarse_uniform_chunk(oy) {
            return ChunkData::uniform(uniform);
        }

        let oy_i128 = i128::from(oy);
        let base_i128 = i128::from(self.config.base_height);
        let sea_i128 = i128::from(self.config.sea_level);
        let max_y_i128 = oy_i128 + i128::from(CHUNK_EDGE) - 1;
        let rel_min_y = (oy_i128 - base_i128) as f32 + 0.5;
        let rel_max_y = (max_y_i128 - base_i128) as f32 + 0.5;
        let in_cave_band =
            self.config.caves && rel_max_y >= CAVE_MIN_REL_Y && rel_min_y <= CAVE_MAX_REL_Y;

        let rock_depth_voxels = match mode {
            TerrainFieldMode::Full => 4.0,
            TerrainFieldMode::MacroShell {
                cave_mouth_depth_voxels,
            } => f32::from(cave_mouth_depth_voxels) + 4.0,
        };
        let deep_below_surface =
            rel_max_y <= -self.max_relief - rock_depth_voxels * self.max_normalizer;
        if deep_below_surface && matches!(mode, TerrainFieldMode::MacroShell { .. }) {
            return ChunkData::uniform(self.rock_sample());
        }

        let (min_rel_h, max_rel_h, max_norm) = if deep_below_surface {
            (-self.max_relief, self.max_relief, self.max_normalizer)
        } else {
            self.eval_height_columns(ox, oz, scratch)
        };

        // 局部 32x32 地表完全低于当前块：纯天空或纯海水。
        if !deep_below_surface && rel_min_y >= max_rel_h + 2.5 * max_norm {
            if oy >= self.config.sea_level {
                return ChunkData::uniform(VoxelSample::AIR);
            }
            if oy_i128 + i128::from(CHUNK_EDGE) <= sea_i128 {
                return ChunkData::uniform(water_sample());
            }
        }

        // 局部地表远高于当前块：无洞穴或 MacroShell 深腹超过洞口窄带时 O(1) 深岩快路径。
        if (!in_cave_band || matches!(mode, TerrainFieldMode::MacroShell { .. }))
            && (deep_below_surface || rel_max_y <= min_rel_h - rock_depth_voxels * max_norm)
        {
            return ChunkData::uniform(self.rock_sample());
        }

        let mut cave_active = false;
        if in_cave_band {
            let (c_min, c_max) = self.eval_cave_coarse(ox, oy, oz, scratch);
            if deep_below_surface || rel_max_y <= min_rel_h - 4.0 * max_norm {
                if c_max <= -2.2 {
                    return ChunkData::uniform(self.rock_sample());
                }
                if c_min >= 2.2 && matches!(mode, TerrainFieldMode::Full) {
                    return ChunkData::uniform(VoxelSample::AIR);
                }
            }
            cave_active = c_max > -2.2;
        }

        let sea_i = self.config.sea_level;
        let nz_rock = self.nz.rock;

        if deep_below_surface {
            return ChunkData::from_fn(|index| {
                let [lx, ly, lz] = index.coords();
                let wy = oy + i64::from(ly);
                let rel_y = (i128::from(wy) - base_i128) as f32 + 0.5;
                let dist = if (CAVE_MIN_REL_Y..=CAVE_MAX_REL_Y).contains(&rel_y) {
                    let cave_dist =
                        sample_coarse_trilinear(&scratch.cave_coarse, COARSE_EDGE, lx, ly, lz);
                    let roof_cap = (CAVE_MAX_REL_Y - rel_y).min(rel_y - CAVE_MIN_REL_Y);
                    (-4.0_f32).max(cave_dist.min(roof_cap))
                } else {
                    -4.0
                };
                VoxelSample {
                    natural: NaturalSample::from_density(encode_distance_f32(dist), nz_rock),
                    ..VoxelSample::AIR
                }
            });
        }

        let nz = self.nz;
        ChunkData::from_fn(|index| {
            let [lx, ly, lz] = index.coords();
            let col = usize::from(lx) + CHUNK_EDGE_USIZE * usize::from(lz);
            let rel_h = scratch.heights[col];
            let inv_norm = scratch.inv_normals[col];
            let wy = oy + i64::from(ly);
            let wy_i128 = i128::from(wy);
            let rel_y = (wy_i128 - base_i128) as f32 + 0.5;
            let terrain_dist = (rel_y - rel_h) * inv_norm;

            let mut dist = terrain_dist;
            if cave_active
                && (CAVE_MIN_REL_Y..=CAVE_MAX_REL_Y).contains(&rel_y)
                && let Some(cap) = cave_cap_for_mode(terrain_dist, rel_y, mode)
            {
                let cave_dist =
                    sample_coarse_trilinear(&scratch.cave_coarse, COARSE_EDGE, lx, ly, lz);
                dist = dist.max(cave_dist.min(cap));
            }

            let density = encode_distance_f32(dist);
            let rel_sea_y = (wy_i128 - sea_i128) as f32 + 0.5;
            let mat = classify_material(
                &nz,
                terrain_dist,
                rel_sea_y,
                inv_norm,
                cave_active && dist > terrain_dist + 0.01,
            );
            let natural = NaturalSample::from_density(density, mat);
            let liquid = if !natural.is_inside() && wy < sea_i && terrain_dist > -1.0 {
                WATER_ID
            } else {
                LiquidId(0)
            };
            VoxelSample {
                natural,
                liquid,
                ..VoxelSample::AIR
            }
        })
    }

    /// 按 LOD 步长直接填充 `SurfaceScratch` 的 36³ 有效 L0 密度与材料边带（纯天空/深岩 O(1) 早退，零 `ChunkData` 分配）。
    pub fn fill_lod_halo(
        &self,
        lod: LodCoord,
        scratch: &mut WorldgenScratch,
        surf_scratch: &mut SurfaceScratch,
    ) -> bool {
        !matches!(
            self.fill_lod_halo_impl(
                lod,
                TerrainFieldMode::Full,
                scratch,
                surf_scratch,
                false,
                false
            )
            .0,
            LodHaloFill::EmptyNoBuffers | LodHaloFill::EmptyWithBuffers(_)
        )
    }

    /// 始终将 36³ 密度与材料边带填充为确定性程序化有效 L0 基线（即使处于纯天空/深岩早退区也会写入均匀值，供稀疏脏块覆写）。
    #[cfg(test)]
    pub(crate) fn fill_lod_halo_full(
        &self,
        lod: LodCoord,
        scratch: &mut WorldgenScratch,
        surf_scratch: &mut SurfaceScratch,
    ) {
        self.fill_lod_halo_full_in_mode(lod, TerrainFieldMode::Full, scratch, surf_scratch);
    }

    pub(crate) fn fill_lod_halo_full_in_mode(
        &self,
        lod: LodCoord,
        mode: TerrainFieldMode,
        scratch: &mut WorldgenScratch,
        surf_scratch: &mut SurfaceScratch,
    ) {
        let _ = self.fill_lod_halo_impl(lod, mode, scratch, surf_scratch, true, false);
    }

    /// 统一填充 `L0..=L4` 的 `36³` 共享有效 L0 符号边带（彻底移除 27-tap 滤波与 `73³` 半步长滚动缓冲）。
    ///
    /// 每个格点 `(fx, fy, fz)` 直接取世界 L0 整数坐标 `origin + (f - 2) * step` 的精确程序化 L0 样本，
    /// 从源头保证跨层级共享角点逐位同号且与 `LodOverlay` 编辑覆写路径同源。
    fn fill_lod_halo_impl(
        &self,
        lod: LodCoord,
        mode: TerrainFieldMode,
        scratch: &mut WorldgenScratch,
        surf_scratch: &mut SurfaceScratch,
        fill_uniform: bool,
        has_transitions: bool,
    ) -> (LodHaloFill, Option<CaveGridMeta>) {
        let fill_uniform_state = |surf: &mut SurfaceScratch, density: u8, mat: NaturalId| {
            if fill_uniform {
                let (densities, materials) = surf.halo_buffers_mut();
                densities.fill(density);
                materials.fill(mat);
            }
            (LodHaloFill::EmptyNoBuffers, None)
        };

        let Some([ox, oy, oz]) = lod.origin_voxel() else {
            return fill_uniform_state(surf_scratch, u8::MAX, NaturalId(0));
        };
        let step = i128::from(lod.step());
        let half_voxel = 0.5_f32;
        let halo_ox = i128::from(ox) - 2 * step;
        let halo_oy = i128::from(oy) - 2 * step;
        let halo_oz = i128::from(oz) - 2 * step;

        let base_i = i128::from(self.config.base_height);
        let sea_i = i128::from(self.config.sea_level);
        let min_y_i = halo_oy;
        let max_y_i = halo_oy + (FIELD_EDGE as i128 - 1) * step;
        let rel_min_y = (min_y_i - base_i) as f32 + half_voxel;
        let rel_max_y = (max_y_i - base_i) as f32 + half_voxel;
        let in_cave_band =
            self.config.caves && rel_max_y >= CAVE_MIN_REL_Y && rel_min_y <= CAVE_MAX_REL_Y;

        let mat_rock = self.palette.rock;
        let rock_depth_voxels = match mode {
            TerrainFieldMode::Full => 4.0,
            TerrainFieldMode::MacroShell {
                cave_mouth_depth_voxels,
            } => f32::from(cave_mouth_depth_voxels) + 4.0,
        };
        let rock_margin = 4.0 * self.max_normalizer;
        let mode_rock_margin = rock_depth_voxels * self.max_normalizer;
        let air_margin = 2.5 * self.max_normalizer;

        // 1. 解析全局高度早退：全部采用相对 base_height 的 i128 差值，消除大绝对高度下 f32 舍入失真。
        if rel_min_y >= self.max_relief + air_margin {
            return fill_uniform_state(surf_scratch, u8::MAX, NaturalId(0));
        }
        let deep_below_surface = rel_max_y <= -self.max_relief - mode_rock_margin;
        if (!in_cave_band || matches!(mode, TerrainFieldMode::MacroShell { .. }))
            && deep_below_surface
        {
            return fill_uniform_state(surf_scratch, 0, mat_rock);
        }

        // 2. 局部 36×36 高度柱早退：若激活 1:2 过渡面，额外计入半步长最大斜率余量以防漏检细面中间点。
        let sub_margin = if has_transitions && lod.level > 0 {
            let max_slope = (self.max_normalizer * self.max_normalizer - 1.0)
                .max(0.0)
                .sqrt();
            (step as f32) * 0.5 * max_slope
        } else {
            0.0
        };
        let (min_rel_h, _max_rel_h, local_max_norm) = if deep_below_surface {
            (-self.max_relief, self.max_relief, self.max_normalizer)
        } else {
            let (min_rel_h, max_rel_h, max_norm) = self
                .eval_height_columns_grid(halo_ox, halo_oz, step, half_voxel, FIELD_EDGE, scratch);
            if rel_min_y >= max_rel_h + 2.5 * max_norm + sub_margin {
                return fill_uniform_state(surf_scratch, u8::MAX, NaturalId(0));
            }
            if (!in_cave_band || matches!(mode, TerrainFieldMode::MacroShell { .. }))
                && rel_max_y <= min_rel_h - rock_depth_voxels * max_norm - sub_margin
            {
                return fill_uniform_state(surf_scratch, 0, mat_rock);
            }
            (min_rel_h, max_rel_h, max_norm)
        };

        // 3. 洞穴网格预处理：
        //    - L0/L1 (step < 4)：预建对齐 4 格的 L0 洞穴子网格，与 `generate_chunk_with` 逐位一致；
        //    - L2..L4 (step >= 4)：每个粗格点天然是 4 的倍数，直接在 36³ 循环内精确求值 `eval_cave_raw`。
        let mut cave_active = false;
        let mut cave_meta: Option<CaveGridMeta> = None;
        if in_cave_band {
            let mut cave_y_lo = base_i + CAVE_MIN_REL_Y.floor() as i128 - 1;
            if let TerrainFieldMode::MacroShell {
                cave_mouth_depth_voxels,
            } = mode
            {
                // MacroShell 模式下低于 `min_rel_h - (mouth_depth + 3.0) * local_max_norm` 的体素必为纯实心岩，
                // 跳过其 L0/L1 洞穴子网格采样。
                let shell_floor = base_i
                    + (min_rel_h - (f32::from(cave_mouth_depth_voxels) + 3.0) * local_max_norm)
                        .floor() as i128
                    - 1;
                cave_y_lo = cave_y_lo.max(shell_floor);
            }
            let cave_y_hi = base_i + CAVE_MAX_REL_Y.ceil() as i128 + 1;
            let eff_y_lo = min_y_i.max(cave_y_lo);
            let eff_y_hi = max_y_i.min(cave_y_hi);
            if eff_y_lo <= eff_y_hi {
                if step < COARSE_STEP as i128 {
                    let gs = COARSE_STEP as i128;
                    let max_x_i = halo_ox + (FIELD_EDGE as i128 - 1) * step;
                    let max_z_i = halo_oz + (FIELD_EDGE as i128 - 1) * step;
                    let cx0 = halo_ox.div_euclid(gs) * gs;
                    let cx1 = max_x_i.div_euclid(gs) * gs + gs;
                    let cy0 = eff_y_lo.div_euclid(gs) * gs;
                    let cy1 = eff_y_hi.div_euclid(gs) * gs + gs;
                    let cz0 = halo_oz.div_euclid(gs) * gs;
                    let cz1 = max_z_i.div_euclid(gs) * gs + gs;
                    let nx = ((cx1 - cx0) / gs + 1) as usize;
                    let ny = ((cy1 - cy0) / gs + 1) as usize;
                    let nz = ((cz1 - cz0) / gs + 1) as usize;
                    let needed = nx * ny * nz;
                    if scratch.cave_l0_grid.len() < needed {
                        scratch.cave_l0_grid.resize(needed, -16.0);
                    }
                    let mut c_min = f32::INFINITY;
                    let mut c_max = f32::NEG_INFINITY;
                    for gz in 0..nz {
                        let wz = cz0 + gz as i128 * gs;
                        for gy in 0..ny {
                            let wy = cy0 + gy as i128 * gs;
                            let base_idx = nx * (gy + ny * gz);
                            for gx in 0..nx {
                                let wx = cx0 + gx as i128 * gs;
                                let dist = eval_cave_raw(self.config.seed, wx, wy, wz);
                                c_min = c_min.min(dist);
                                c_max = c_max.max(dist);
                                scratch.cave_l0_grid[base_idx + gx] = dist;
                            }
                        }
                    }
                    if deep_below_surface || rel_max_y <= min_rel_h - rock_margin - sub_margin {
                        if c_max <= -2.2 {
                            return fill_uniform_state(surf_scratch, 0, mat_rock);
                        }
                        if c_min >= 2.2 && matches!(mode, TerrainFieldMode::Full) {
                            return fill_uniform_state(surf_scratch, u8::MAX, NaturalId(0));
                        }
                    }
                    cave_active = c_max > -2.2;
                    cave_meta = Some(CaveGridMeta {
                        cx0,
                        cy0,
                        cz0,
                        nx,
                        ny,
                        nz,
                    });
                } else {
                    cave_active = true;
                }
            }
        }

        let (densities, materials) = surf_scratch.halo_buffers_mut();
        let seed = self.config.seed;
        let mut or_acc = 0_u8;
        let mut and_acc = u8::MAX;

        for fz in 0..FIELD_EDGE {
            let wz = halo_oz + fz as i128 * step;
            let z_off = fz * FIELD_EDGE2;
            let h_row = &scratch.heights[fz * FIELD_EDGE..(fz + 1) * FIELD_EDGE];
            let n_row = &scratch.inv_normals[fz * FIELD_EDGE..(fz + 1) * FIELD_EDGE];
            for fy in 0..FIELD_EDGE {
                let wy = halo_oy + fy as i128 * step;
                let rel_y = (wy - base_i) as f32 + half_voxel;
                let rel_sea_y = (wy - sea_i) as f32 + half_voxel;
                let in_cave_y = cave_active && (CAVE_MIN_REL_Y..=CAVE_MAX_REL_Y).contains(&rel_y);
                let row = z_off + fy * FIELD_EDGE;

                if deep_below_surface && !in_cave_y {
                    and_acc = 0;
                    densities[row..row + FIELD_EDGE].fill(0);
                    materials[row..row + FIELD_EDGE].fill(mat_rock);
                    continue;
                }

                for fx in 0..FIELD_EDGE {
                    let wx = halo_ox + fx as i128 * step;
                    let terrain_dist = if deep_below_surface {
                        -4.0
                    } else {
                        (rel_y - h_row[fx]) * n_row[fx]
                    };
                    let mut dist = terrain_dist;
                    if in_cave_y && let Some(cap) = cave_cap_for_mode(terrain_dist, rel_y, mode) {
                        let cave_dist = if let Some(meta) = cave_meta {
                            sample_l0_cave_grid(
                                &scratch.cave_l0_grid,
                                meta.cx0,
                                meta.cy0,
                                meta.cz0,
                                meta.nx,
                                meta.ny,
                                wx,
                                wy,
                                wz,
                            )
                        } else {
                            eval_cave_raw(seed, wx, wy, wz)
                        };
                        dist = dist.max(cave_dist.min(cap));
                    }
                    let density = encode_distance_f32(dist);
                    or_acc |= density;
                    and_acc &= density;
                    densities[row + fx] = density;
                    materials[row + fx] = if density < NaturalSample::SURFACE {
                        let nz = if deep_below_surface {
                            self.nz.rock
                        } else {
                            classify_material(
                                &self.nz,
                                terrain_dist,
                                rel_sea_y,
                                n_row[fx],
                                in_cave_y && dist > terrain_dist + 0.01,
                            )
                        };
                        NaturalId(nz.get())
                    } else {
                        NaturalId(0)
                    };
                }
            }
        }

        let has_inside = (and_acc & 0x80) == 0;
        let has_outside = (or_acc & 0x80) != 0;
        if !(has_inside && has_outside) {
            return (LodHaloFill::EmptyWithBuffers(!has_inside), cave_meta);
        }
        let fill = if deep_below_surface || rel_max_y <= min_rel_h - rock_margin {
            LodHaloFill::EnclosedUnderground
        } else {
            LodHaloFill::SunlitSurface
        };
        (fill, cave_meta)
    }

    /// 采样指定 L0 体素处的真 3D 宏壳有符号距离（体素；`< 0` 表示位于宏壳实体内部，埋深为 `-sdf`；`> 0` 表示位于宏壳之外）。
    #[inline]
    #[must_use]
    pub fn eval_macro_shell_sdf_at(&self, wx: i64, wy: i64, wz: i64) -> f32 {
        let base_i = i128::from(self.config.base_height);
        let rel_y = (i128::from(wy) - base_i) as f32 + 0.5;
        let (rel_h, inv_norm) = self.eval_height_at_i128(i128::from(wx), i128::from(wz));
        (rel_y - rel_h) * inv_norm
    }

    /// 采样 L0 精确程序化三列体素（含自然密度/材质与海平面以下水体，与 `generate_chunk_with` 逐比特一致）。
    #[inline]
    #[must_use]
    pub fn sample_l0_voxel(&self, wx: i64, wy: i64, wz: i64) -> VoxelSample {
        self.sample_l0_voxel_in_mode(wx, wy, wz, TerrainFieldMode::Full)
    }

    /// 按指定场求值域（`Full` 或 `MacroShell`）采样 L0 精确程序化三列体素。
    #[inline]
    #[must_use]
    pub fn sample_l0_voxel_in_mode(
        &self,
        wx: i64,
        wy: i64,
        wz: i64,
        mode: TerrainFieldMode,
    ) -> VoxelSample {
        self.sample_l0_voxel_i128_in_mode(i128::from(wx), i128::from(wy), i128::from(wz), mode)
    }

    #[inline]
    #[must_use]
    pub(crate) fn sample_l0_voxel_i128(&self, wx: i128, wy: i128, wz: i128) -> VoxelSample {
        self.sample_l0_voxel_i128_in_mode(wx, wy, wz, TerrainFieldMode::Full)
    }

    #[inline]
    #[must_use]
    pub(crate) fn sample_l0_voxel_i128_in_mode(
        &self,
        wx: i128,
        wy: i128,
        wz: i128,
        mode: TerrainFieldMode,
    ) -> VoxelSample {
        let base_i = i128::from(self.config.base_height);
        let sea_i = i128::from(self.config.sea_level);
        let rel_y = (wy - base_i) as f32 + 0.5;
        let (rel_h, inv_norm) = self.eval_height_at_i128(wx, wz);
        let terrain_dist = (rel_y - rel_h) * inv_norm;
        let mut dist = terrain_dist;

        let in_cave_y = self.config.caves && (CAVE_MIN_REL_Y..=CAVE_MAX_REL_Y).contains(&rel_y);
        if in_cave_y && let Some(cap) = cave_cap_for_mode(terrain_dist, rel_y, mode) {
            let cave_dist = self.eval_cave_at_l0_i128(wx, wy, wz);
            dist = dist.max(cave_dist.min(cap));
        }

        let density = encode_distance_f32(dist);
        let natural = if density < NaturalSample::SURFACE {
            let rel_sea_y = (wy - sea_i) as f32 + 0.5;
            let mat = classify_material(
                &self.nz,
                terrain_dist,
                rel_sea_y,
                inv_norm,
                in_cave_y && dist > terrain_dist + 0.01,
            );
            NaturalSample::from_density(density, mat)
        } else {
            NaturalSample::from_density(density, self.nz.rock)
        };
        let liquid = if !natural.is_inside() && wy < sea_i && terrain_dist > -1.0 {
            WATER_ID
        } else {
            LiquidId(0)
        };
        VoxelSample {
            natural,
            liquid,
            ..VoxelSample::AIR
        }
    }

    /// 生成指定 LOD 区块的自然曲面网格（完整权威场 `TerrainFieldMode::Full`，共享有效 L0 符号 + 异号粗边 1:2 二分定位）。
    ///
    /// 对完整埋藏于程序化地表高程带以下的未编辑地下粗块（`EnclosedUnderground`），将 `enclosed_underground` 置 `true`，
    /// 使其与 L0 零天光块统一走物理完备的零天光免阴影投射路径。
    pub fn generate_lod_mesh_into(
        &self,
        lod: LodCoord,
        gen_scratch: &mut WorldgenScratch,
        surf_scratch: &mut SurfaceScratch,
        spec: TransitionSpec,
        out: &mut SurfaceGeometry,
    ) {
        self.generate_lod_mesh_in_mode_into(
            lod,
            TerrainFieldMode::Full,
            gen_scratch,
            surf_scratch,
            spec,
            out,
        );
    }

    /// 按指定场求值域（`Full` 或 `MacroShell`）生成指定 LOD 区块的自然曲面网格。
    pub fn generate_lod_mesh_in_mode_into(
        &self,
        lod: LodCoord,
        mode: TerrainFieldMode,
        gen_scratch: &mut WorldgenScratch,
        surf_scratch: &mut SurfaceScratch,
        spec: TransitionSpec,
        out: &mut SurfaceGeometry,
    ) {
        out.vertices.clear();
        out.indices.clear();
        out.enclosed_underground = false;
        let Some([ox, oy, oz]) = lod.origin_voxel() else {
            return;
        };
        let origin_l0 = [i128::from(ox), i128::from(oy), i128::from(oz)];
        let has_transitions = lod.level > 0 && spec.faces != 0;

        let (fill, cave_meta) =
            self.fill_lod_halo_impl(lod, mode, gen_scratch, surf_scratch, false, has_transitions);
        let cave_view = cave_meta.map(|meta| CaveGridView {
            grid: &gen_scratch.cave_l0_grid,
            cx0: meta.cx0,
            cy0: meta.cy0,
            cz0: meta.cz0,
            nx: meta.nx,
            ny: meta.ny,
            nz: meta.nz,
        });
        let mut sampler = ProceduralL0Sampler::with_cave_grid_in_mode(self, mode, cave_view);

        let fill_slabs = |surf: &mut SurfaceScratch, sampler: &mut ProceduralL0Sampler<'_>| {
            if has_transitions {
                let fine_level = lod.level - 1;
                let fine_step = 1_i128 << fine_level;
                for face in TransitionFace::ALL {
                    if (spec.faces & face.bit()) != 0 {
                        surf.fill_transition_slab_shared_l0(face, fine_level, |dx, dy, dz| {
                            let wx = origin_l0[0] + i128::from(dx) * fine_step;
                            let wy = origin_l0[1] + i128::from(dy) * fine_step;
                            let wz = origin_l0[2] + i128::from(dz) * fine_step;
                            sampler.sample_natural(wx, wy, wz)
                        });
                    }
                }
            }
        };

        match fill {
            LodHaloFill::EmptyNoBuffers => {}
            LodHaloFill::EmptyWithBuffers(coarse_side_is_air) => {
                if has_transitions {
                    fill_slabs(surf_scratch, &mut sampler);
                    if surf_scratch.any_transition_slab_has_surface(spec.faces, coarse_side_is_air)
                    {
                        surf_scratch.extract_mc_transvoxel_bisected(
                            lod.level,
                            origin_l0,
                            spec,
                            |wx, wy, wz| sampler.sample_natural(wx, wy, wz),
                            out,
                        );
                    }
                }
            }
            LodHaloFill::SunlitSurface => {
                fill_slabs(surf_scratch, &mut sampler);
                surf_scratch.extract_mc_transvoxel_bisected(
                    lod.level,
                    origin_l0,
                    spec,
                    |wx, wy, wz| sampler.sample_natural(wx, wy, wz),
                    out,
                );
            }
            LodHaloFill::EnclosedUnderground => {
                fill_slabs(surf_scratch, &mut sampler);
                surf_scratch.extract_mc_transvoxel_bisected(
                    lod.level,
                    origin_l0,
                    spec,
                    |wx, wy, wz| sampler.sample_natural(wx, wy, wz),
                    out,
                );
                out.enclosed_underground = true;
            }
        }
    }

    /// 判断指定 L0 区块按当前地形生成器配置是否严格位于程序化纯空天区域（全空气、无液体、无自然/洞穴地形）。
    #[must_use]
    pub fn is_chunk_uniform_sky(&self, coord: ChunkCoord) -> bool {
        let Some([_, oy, _]) = coord.origin_voxel() else {
            return false;
        };
        self.coarse_uniform_chunk(oy) == Some(VoxelSample::AIR)
    }

    /// 返回程序化地形可能包含非均匀体素（地表、海面或洞穴）的解析世界垂直包围区间（米）。
    /// 严格处于该区间之外的未编辑区域保证为均匀纯空天或均匀深岩。
    ///
    /// 以 `f64` 求值并向两侧外扩取整到 `f32`，防止大绝对 `base_height` 下 `f32` 尾数舍入将上下界压成空区间。
    #[must_use]
    pub fn non_uniform_y_bounds_m(&self) -> (f32, f32) {
        let base = self.config.base_height as f64;
        let sea = self.config.sea_level as f64;
        let max_relief = f64::from(self.max_relief);
        let max_norm = f64::from(self.max_normalizer);
        let surface_min_v = base - max_relief - 4.0 * max_norm;
        let min_v = if self.config.caves {
            surface_min_v.min(base + f64::from(CAVE_MIN_REL_Y) - 4.0)
        } else {
            surface_min_v
        };
        let surface_max_v = base + max_relief + 2.5 * max_norm;
        let max_v = surface_max_v.max(sea + 1.0);
        let voxel_m = f64::from(crate::collision::VOXEL_SIZE_METERS);
        let min_m = round_f64_down_to_f32(min_v * voxel_m);
        let mut max_m = round_f64_up_to_f32(max_v * voxel_m);
        if min_m.is_finite() && max_m.is_finite() && max_m <= min_m {
            max_m = min_m.next_up();
        }
        (min_m, max_m)
    }

    /// 返回当前程序化地形生成器的 3D 每轴内容边界（水平 X/Z 无界，垂直 Y 收缩到解析非均匀带）。
    #[must_use]
    pub fn content_bounds(&self) -> LodContentBounds {
        let (min_y, max_y) = self.non_uniform_y_bounds_m();
        LodContentBounds::y_band(min_y, max_y)
    }

    /// 将单态分类结果映射为对应的确定性均匀体素样本；[`RegionClass::MaybeSurface`] 返回 `None`。
    #[inline]
    #[must_use]
    pub const fn uniform_sample_for_class(&self, class: RegionClass) -> Option<VoxelSample> {
        match class {
            RegionClass::AlwaysAir => Some(VoxelSample::AIR),
            RegionClass::AlwaysWater => Some(water_sample()),
            RegionClass::AlwaysSolid => Some(self.rock_sample()),
            RegionClass::MaybeSurface => None,
        }
    }

    /// 保守判定单个 32³ L0 区块按程序化基线是否保证为均匀单态（纯空天、纯水体或深岩），
    /// 命中时返回对应的确定性均匀体素样本，否则返回 `None`。
    #[must_use]
    pub fn classify_chunk_uniform(&self, coord: ChunkCoord) -> Option<VoxelSample> {
        let [_, oy, _] = coord.origin_voxel()?;
        if let Some(sample) = self.coarse_uniform_chunk(oy) {
            return Some(sample);
        }
        self.uniform_sample_for_class(self.classify_lod_node(LodCoord::l0(coord)))
    }

    /// 直接按精确整数体素坐标对任意 LOD 节点执行保守单态/表面分类（完整权威场 `TerrainFieldMode::Full`）。
    #[must_use]
    pub(crate) fn classify_lod_node(&self, node: LodCoord) -> RegionClass {
        self.classify_lod_node_in_mode(node, TerrainFieldMode::Full)
    }

    /// 按指定场求值域（`Full` 或 `MacroShell`）对任意 LOD 节点执行精确整数保守单态/表面分类。
    #[must_use]
    pub(crate) fn classify_lod_node_in_mode(
        &self,
        node: LodCoord,
        mode: TerrainFieldMode,
    ) -> RegionClass {
        let Some((min_v, max_excl)) = lod_node_voxel_box(node) else {
            return RegionClass::MaybeSurface;
        };
        self.classify_voxel_box_in_mode(min_v, max_excl, mode)
    }

    /// 按精确整数体素坐标对任意 LOD 节点执行消费方无关的真 3D 宏壳分类（含构网 Halo 边带）。
    #[must_use]
    pub fn classify_macro_shell_lod_node(&self, node: LodCoord) -> MacroShellClass {
        let Some((min_v, max_excl)) = lod_node_voxel_box(node) else {
            return MacroShellClass::SurfaceBand;
        };
        self.classify_macro_shell_voxel_box(min_v, max_excl, true)
    }

    /// 判断指定 LOD 节点在 `MacroShell { cave_mouth_depth_voxels }` 域下的构网结果是否可能与 `Full` 域不同。
    ///
    /// 返回 `false` 表示该节点（含构网边带）无深腹洞穴被封死，两种场求值域逐位完全等价（例如纯地表 `cy = 0` 块），
    /// 下游可免于在跨近身域边界时做无意义的双模式重网。
    #[must_use]
    pub(crate) fn may_have_deep_caves_beyond_mouth(
        &self,
        node: LodCoord,
        cave_mouth_depth_voxels: u16,
    ) -> bool {
        if !self.config.caves {
            return false;
        }
        let Some((min_v, max_excl)) = lod_node_voxel_box(node) else {
            return true;
        };
        if !self.has_interior_caves_in_voxel_box(min_v, max_excl, true) {
            return false;
        }
        let (halo_min_y, _, _, _) = voxel_box_halo_y(min_v, max_excl, true);
        let base_i = i128::from(self.config.base_height);
        let rel_min_y = (halo_min_y - base_i) as f32;
        // 埋深 d = (rel_h - rel_y) * inv_norm <= max_relief - rel_min_y；
        // 当最大可能埋深 <= cave_mouth_depth_voxels - 2.5 时，mouth_cap >= 2.5，F_shell 与 F_full 逐位一致。
        let max_possible_burial = self.max_relief - rel_min_y;
        max_possible_burial > f32::from(cave_mouth_depth_voxels) - 2.5
    }

    /// 判断体素半开包围盒（可选含构网 Halo 边带）是否可能与内部洞穴网络带相交。
    #[must_use]
    pub(crate) fn has_interior_caves_in_voxel_box(
        &self,
        min_voxel: [i128; 3],
        max_excl_voxel: [i128; 3],
        include_halo: bool,
    ) -> bool {
        if !self.config.caves {
            return false;
        }
        let (halo_min_y, halo_max_y, _, _) =
            voxel_box_halo_y(min_voxel, max_excl_voxel, include_halo);
        let base_i = i128::from(self.config.base_height);
        let rel_min_y = (halo_min_y - base_i) as f32;
        let rel_max_y = (halo_max_y - base_i) as f32;
        rel_max_y >= CAVE_MIN_REL_Y - 4.0 && rel_min_y <= CAVE_MAX_REL_Y + 4.0
    }

    /// 直接按精确整数体素半开包围盒 `[min_voxel, max_excl_voxel)` 执行消费方无关的真 3D 宏壳保守分类。
    ///
    /// - `include_halo = true`：扩充与 `fill_lod_halo_impl` 严格对齐的构网 Halo 边带（供 `LodTree`/构网剪枝）；
    /// - `include_halo = false`：仅检查精确体素本体（供天光列顶遮挡等无 Halo 消费者）。
    #[must_use]
    pub(crate) fn classify_macro_shell_voxel_box(
        &self,
        min_voxel: [i128; 3],
        max_excl_voxel: [i128; 3],
        include_halo: bool,
    ) -> MacroShellClass {
        let ox = min_voxel[0].min(max_excl_voxel[0]);
        let oy = min_voxel[1].min(max_excl_voxel[1]);
        let oz = min_voxel[2].min(max_excl_voxel[2]);
        let x1 = min_voxel[0].max(max_excl_voxel[0]);
        let y1 = min_voxel[1].max(max_excl_voxel[1]);
        let z1 = min_voxel[2].max(max_excl_voxel[2]);

        let span_x = (x1 - ox).max(0);
        let span_y = (y1 - oy).max(0);
        let span_z = (z1 - oz).max(0);

        let (halo_neg, halo_pos) = if include_halo {
            let max_span = span_x.max(span_y).max(span_z);
            let step = (max_span / i128::from(CHUNK_EDGE)).max(1);
            (2 * step, step + 1)
        } else {
            (0, 0)
        };
        let halo_min_y = oy - halo_neg;
        let halo_max_y = oy + span_y + halo_pos;
        let base_i = i128::from(self.config.base_height);
        let sea_i = i128::from(self.config.sea_level);
        let rel_min_y = (halo_min_y - base_i) as f32;
        let rel_max_y = (halo_max_y - base_i) as f32;

        // 1. O(1) 全局高空纯空天早退（相对 base_height 整数差值，避免大绝对高度 f32 舍入失精）。
        if rel_min_y >= self.max_relief + 2.5 * self.max_normalizer && halo_min_y >= sea_i {
            return MacroShellClass::OutsideAir;
        }
        // 2. O(1) 全局极深内部早退：当全局最浅可能埋深已 >= 64 体素（32m）时免算 5×5 局部高度包络。
        let global_min_burial = (-self.max_relief - rel_max_y) / self.max_normalizer;
        if global_min_burial >= 64.0 {
            return MacroShellClass::DeepInterior {
                min_burial_voxels: global_min_burial,
            };
        }

        // 3. 局部 5×5 宏观倍频 + 高频解析幅值包络，计算保守局部宏壳边界。
        let (local_min_rel_h, local_max_rel_h) = self.local_macro_height_bounds(
            ox - halo_neg,
            oz - halo_neg,
            span_x + halo_neg + halo_pos,
            span_z + halo_neg + halo_pos,
        );

        // 严格位于宏壳外表面之外：全在海平面以上为纯空天，全在海平面以下为均匀纯水体。
        if rel_min_y >= local_max_rel_h + 2.5 * self.max_normalizer {
            if halo_min_y >= sea_i {
                return MacroShellClass::OutsideAir;
            }
            if halo_max_y <= sea_i {
                return MacroShellClass::OutsideWater;
            }
        }

        // 严格埋藏于宏壳实体内部：按最大法向归一化系数换算保守 3D 欧氏最小埋深（体素）。
        if rel_max_y < local_min_rel_h {
            let min_burial_voxels = (local_min_rel_h - rel_max_y) / self.max_normalizer;
            return MacroShellClass::DeepInterior { min_burial_voxels };
        }

        MacroShellClass::SurfaceBand
    }

    /// 直接按精确整数体素半开包围盒 `[min_voxel, max_excl_voxel)` 执行保守单态/表面分类（完整权威场 `Full`）。
    #[must_use]
    pub(crate) fn classify_voxel_box(
        &self,
        min_voxel: [i128; 3],
        max_excl_voxel: [i128; 3],
    ) -> RegionClass {
        self.classify_voxel_box_in_mode(min_voxel, max_excl_voxel, TerrainFieldMode::Full)
    }

    /// 按指定场求值域（`Full` 或 `MacroShell`）对精确整数体素半开包围盒执行保守单态/表面分类。
    #[must_use]
    pub(crate) fn classify_voxel_box_in_mode(
        &self,
        min_voxel: [i128; 3],
        max_excl_voxel: [i128; 3],
        mode: TerrainFieldMode,
    ) -> RegionClass {
        self.classify_voxel_box_in_mode_opt_halo(min_voxel, max_excl_voxel, mode, true)
    }

    #[must_use]
    fn classify_voxel_box_in_mode_opt_halo(
        &self,
        min_voxel: [i128; 3],
        max_excl_voxel: [i128; 3],
        mode: TerrainFieldMode,
        include_halo: bool,
    ) -> RegionClass {
        match self.classify_macro_shell_voxel_box(min_voxel, max_excl_voxel, include_halo) {
            MacroShellClass::OutsideAir => RegionClass::AlwaysAir,
            MacroShellClass::OutsideWater => RegionClass::AlwaysWater,
            MacroShellClass::SurfaceBand => RegionClass::MaybeSurface,
            MacroShellClass::DeepInterior { min_burial_voxels } => {
                let in_cave_band =
                    self.has_interior_caves_in_voxel_box(min_voxel, max_excl_voxel, include_halo);
                if !in_cave_band {
                    if min_burial_voxels >= 4.0 {
                        RegionClass::AlwaysSolid
                    } else {
                        RegionClass::MaybeSurface
                    }
                } else {
                    match mode {
                        TerrainFieldMode::Full => RegionClass::MaybeSurface,
                        TerrainFieldMode::MacroShell {
                            cave_mouth_depth_voxels,
                        } => {
                            if min_burial_voxels >= f32::from(cave_mouth_depth_voxels) + 4.0 {
                                RegionClass::AlwaysSolid
                            } else {
                                RegionClass::MaybeSurface
                            }
                        }
                    }
                }
            }
        }
    }

    fn local_macro_height_bounds(
        &self,
        x0: i128,
        z0: i128,
        total_span_x: i128,
        total_span_z: i128,
    ) -> (f32, f32) {
        // 宏观倍频（Octave 0，占总起伏 16/21）在 5×5 均匀格点上采样，高频倍频（Octave 1..）直接用解析幅值包络（<= 0.75 * amp）界定，
        // 避免高频倍频双向加倍；单层 2D 五次平滑梯度噪声在全部 8×8 单位梯度对上满足 |noise| < 0.75 且 |d(noise)/du| < 3.8（单测穷举验证）。
        let relief_abs = self.config.relief.abs();
        let macro_spec = HEIGHT_OCTAVES[0];
        let macro_amp = relief_abs * macro_spec.weight * 1.4;
        let macro_cell = f32::from(1_u16 << macro_spec.shift);
        let detail_amp_bound: f32 = HEIGHT_OCTAVES[1..]
            .iter()
            .map(|o| relief_abs * o.weight * 1.4 * 0.75)
            .sum();

        const GRID_STEPS: i128 = 4; // 5x5 采样点，覆盖含 Halo 的 X/Z 包围范围
        let hw_x = total_span_x as f32 / (2.0 * GRID_STEPS as f32) + 1.0;
        let hw_z = total_span_z as f32 / (2.0 * GRID_STEPS as f32) + 1.0;
        let macro_lip = macro_amp * (3.8 * (hw_x + hw_z) / macro_cell).min(1.5);
        let local_half_band = macro_lip + detail_amp_bound;

        if local_half_band < self.max_relief {
            let mut s_min = f32::INFINITY;
            let mut s_max = f32::NEG_INFINITY;
            for iz in 0..=GRID_STEPS {
                let dz = (total_span_z * iz) / GRID_STEPS;
                let wz = (z0 + dz).clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
                for ix in 0..=GRID_STEPS {
                    let dx = (total_span_x * ix) / GRID_STEPS;
                    let wx = (x0 + dx).clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
                    let h0 = self.eval_height_octave_at(0, wx, wz);
                    s_min = s_min.min(h0);
                    s_max = s_max.max(h0);
                }
            }
            (
                (s_min - local_half_band).max(-self.max_relief),
                (s_max + local_half_band).min(self.max_relief),
            )
        } else {
            (-self.max_relief, self.max_relief)
        }
    }

    /// 对任意 3D 世界空间包围盒 `[min_m, max_m)`（米）执行消费方无关的真 3D 宏壳保守分类（含构网 Halo 边带）。
    ///
    /// 当 `f32` 输入边界超出逐整数体素可精确分辨的范围（`|v_voxel| > 2^24`）时，保守退回 [`MacroShellClass::SurfaceBand`]。
    #[must_use]
    pub fn classify_macro_shell_region(&self, min_m: [f32; 3], max_m: [f32; 3]) -> MacroShellClass {
        let Some((min_v, max_excl)) = meters_box_to_exact_voxels(min_m, max_m) else {
            return MacroShellClass::SurfaceBand;
        };
        self.classify_macro_shell_voxel_box(min_v, max_excl, true)
    }

    /// 对任意 3D 世界空间包围盒 `[min_m, max_m)`（米）执行保守单态/表面分类（完整权威场 `Full`）。
    ///
    /// 当 `f32` 输入边界超出逐整数体素可精确分辨的范围（`|v_voxel| > 2^24`）时，保守退回 [`RegionClass::MaybeSurface`]，
    /// 避免大绝对坐标下因 `f32` 舍入丢失区块跨度而误剪混合地表。
    #[must_use]
    pub fn classify_region(&self, min_m: [f32; 3], max_m: [f32; 3]) -> RegionClass {
        self.classify_region_in_mode(min_m, max_m, TerrainFieldMode::Full)
    }

    /// 按指定场求值域（`Full` 或 `MacroShell`）对任意 3D 世界空间包围盒执行保守单态/表面分类。
    #[must_use]
    pub fn classify_region_in_mode(
        &self,
        min_m: [f32; 3],
        max_m: [f32; 3],
        mode: TerrainFieldMode,
    ) -> RegionClass {
        let Some((min_v, max_excl)) = meters_box_to_exact_voxels(min_m, max_m) else {
            return RegionClass::MaybeSurface;
        };
        self.classify_voxel_box_in_mode(min_v, max_excl, mode)
    }

    /// 按真 3D 宏壳与权威程序化体素场计算垂直区块列 `(cx, cz)` 在未驻留区块区间 `[cy_lo, cy_hi_incl]`
    /// （跳过 `dirty_ys` 中已由 `VdbVolume` 覆写的区块）上的 16×16（1.0m 单元）天光遮挡位掩码。
    ///
    /// 用于将 `LightWorld` 列顶天光入射基线彻底解耦于视觉 `L0` 驻留，同时保持与 `ChunkLightSummary::extract`
    /// 逐位等价的精确不透明语义（程序化体素中自然实心 `natural.is_inside()` 为不透明，液体透明）。
    #[must_use]
    pub fn column_procedural_sky_blocked_mask(
        &self,
        cx: i64,
        cz: i64,
        cy_lo: i64,
        cy_hi_incl: Option<i64>,
        dirty_ys: &[i64],
        remaining_beam: [u64; 4],
    ) -> [u64; 4] {
        if remaining_beam == [0; 4] {
            return [0; 4];
        }
        let edge = i128::from(CHUNK_EDGE);
        let base_i = i128::from(self.config.base_height);
        let max_solid_v = base_i + (self.max_relief + 2.5 * self.max_normalizer).ceil() as i128;
        let proc_top_cy = max_solid_v
            .div_euclid(edge)
            .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
        let eff_hi = cy_hi_incl.map_or(proc_top_cy, |hi| hi.min(proc_top_cy));
        if cy_lo > eff_hi {
            return [0; 4];
        }

        let ox = i128::from(cx) * edge;
        let oz = i128::from(cz) * edge;

        // 1. O(1) 宏壳快路径：找到区间内最底部的未脏区块；若整块（或底板 2 体素岩层）严格位于宏壳深腹且无洞穴，直接全遮断。
        let mut probe_cy = cy_lo;
        while probe_cy <= eff_hi && dirty_ys.contains(&probe_cy) {
            if probe_cy == eff_hi {
                return [0; 4];
            }
            probe_cy += 1;
        }
        if probe_cy <= eff_hi {
            let oy = i128::from(probe_cy) * edge;
            let full_class = self.classify_voxel_box_in_mode_opt_halo(
                [ox, oy, oz],
                [ox + edge, oy + edge, oz + edge],
                TerrainFieldMode::Full,
                false,
            );
            if full_class.is_solid() {
                return [u64::MAX; 4];
            }
            let slab_class = self.classify_voxel_box_in_mode_opt_halo(
                [ox, oy, oz],
                [ox + edge, oy + 2, oz + edge],
                TerrainFieldMode::Full,
                false,
            );
            if slab_class.is_solid() {
                return [u64::MAX; 4];
            }
        }

        // 2. 16×16 精确 1.0m 列判定：仅检查 remaining_beam 仍透光的列，且跳过 dirty_ys 脏块。
        let mut blocked = [0_u64; 4];
        let cave_min_wy = base_i + CAVE_MIN_REL_Y.floor() as i128;
        let cave_max_wy = base_i + CAVE_MAX_REL_Y.ceil() as i128;

        let is_cell_opaque = |wx0: i128, wy0: i128, wz0: i128| -> bool {
            for dz in 0..2_i128 {
                for dy in 0..2_i128 {
                    for dx in 0..2_i128 {
                        if !self
                            .sample_l0_voxel_i128(wx0 + dx, wy0 + dy, wz0 + dz)
                            .natural
                            .is_inside()
                        {
                            return false;
                        }
                    }
                }
            }
            true
        };

        for lz in 0..16_usize {
            let wz0 = oz + (lz as i128) * 2;
            for lx in 0..16_usize {
                let bit = lx + 16 * lz;
                let word = bit >> 6;
                let mask = 1_u64 << (bit & 63);
                if (remaining_beam[word] & mask) == 0 {
                    continue;
                }
                let wx0 = ox + (lx as i128) * 2;
                let h00 = self.eval_height_at_i128(wx0, wz0).0;
                let h10 = self.eval_height_at_i128(wx0 + 1, wz0).0;
                let h01 = self.eval_height_at_i128(wx0, wz0 + 1).0;
                let h11 = self.eval_height_at_i128(wx0 + 1, wz0 + 1).0;
                let min_rel_h = h00.min(h10).min(h01).min(h11);
                let col_top_wy = base_i + (min_rel_h - 1.5).floor() as i128;
                let col_top_even = col_top_wy - col_top_wy.rem_euclid(2);
                let min_allowed_wy = i128::from(cy_lo) * edge;
                if col_top_even < min_allowed_wy {
                    continue;
                }
                let col_top_cy = col_top_even
                    .div_euclid(edge)
                    .clamp(i128::from(i64::MIN), i128::from(eff_hi))
                    as i64;

                let mut cy = col_top_cy;
                let mut hit = false;
                while cy >= cy_lo {
                    if !dirty_ys.contains(&cy) {
                        let chunk_wy0 = i128::from(cy) * edge;
                        let chunk_top_even = (chunk_wy0 + edge - 2).min(col_top_even);
                        if chunk_top_even >= chunk_wy0 {
                            if !self.config.caves
                                || chunk_top_even > cave_max_wy
                                || chunk_wy0 + 1 < cave_min_wy
                            {
                                let test_wy = if !self.config.caves || chunk_top_even > cave_max_wy
                                {
                                    chunk_top_even
                                } else {
                                    chunk_wy0
                                };
                                if is_cell_opaque(wx0, test_wy, wz0) {
                                    hit = true;
                                    break;
                                }
                            }
                            let mut wy0 = chunk_top_even;
                            while wy0 >= chunk_wy0 {
                                if is_cell_opaque(wx0, wy0, wz0) {
                                    hit = true;
                                    break;
                                }
                                wy0 -= 2;
                            }
                            if hit {
                                break;
                            }
                        }
                    }
                    if cy == cy_lo {
                        break;
                    }
                    cy -= 1;
                }
                if hit {
                    blocked[word] |= mask;
                }
            }
        }
        blocked
    }

    #[inline]
    fn eval_height_octave_at(&self, octave_idx: usize, wx: i64, wz: i64) -> f32 {
        let spec = HEIGHT_OCTAVES[octave_idx];
        let amp = self.config.relief * spec.weight * 1.4;
        let domain = HEIGHT_DOMAIN + octave_idx as u64;
        let shift = spec.shift;
        let cell = 1_i64 << shift;
        let inv_cell = 1.0_f32 / cell as f32;
        let mask = cell - 1;
        let cell_x = wx >> shift;
        let cell_z = wz >> shift;
        let tx = ((wx & mask) as f32 + 0.5) * inv_cell;
        let tz = ((wz & mask) as f32 + 0.5) * inv_cell;
        let g00 = grad2(self.config.seed, domain, cell_x, cell_z);
        let g10 = grad2(self.config.seed, domain, cell_x.wrapping_add(1), cell_z);
        let g01 = grad2(self.config.seed, domain, cell_x, cell_z.wrapping_add(1));
        let g11 = grad2(
            self.config.seed,
            domain,
            cell_x.wrapping_add(1),
            cell_z.wrapping_add(1),
        );
        let fx = fade(tx);
        let fz = fade(tz);
        let d00 = g00[0] * tx + g00[1] * tz;
        let d10 = g10[0] * (tx - 1.0) + g10[1] * tz;
        let d01 = g01[0] * tx + g01[1] * (tz - 1.0);
        let d11 = g11[0] * (tx - 1.0) + g11[1] * (tz - 1.0);
        let nx0 = d00 + fx * (d10 - d00);
        let nx1 = d01 + fx * (d11 - d01);
        (nx0 + fz * (nx1 - nx0)) * amp
    }

    /// 无边带 O(1) 全局高度区间均匀单态快检：仅在 `[min_y, max_incl_y]` 保证全为纯空、纯水或深岩时返回确定性样本。
    #[inline]
    pub(crate) fn coarse_uniform_y_range(
        &self,
        min_y: i64,
        max_incl_y: i64,
    ) -> Option<VoxelSample> {
        if min_y > max_incl_y {
            return None;
        }
        let rel_min_y = (i128::from(min_y) - i128::from(self.config.base_height)) as f32 + 0.5;
        let rel_max_y = (i128::from(max_incl_y) - i128::from(self.config.base_height)) as f32 + 0.5;

        if rel_min_y >= self.max_relief + 2.0 * self.max_normalizer {
            if min_y >= self.config.sea_level {
                return Some(VoxelSample::AIR);
            }
            if max_incl_y < self.config.sea_level {
                return Some(water_sample());
            }
        }

        let in_cave_band =
            self.config.caves && rel_max_y >= CAVE_MIN_REL_Y && rel_min_y <= CAVE_MAX_REL_Y;
        if !in_cave_band && rel_max_y <= -self.max_relief - 4.0 * self.max_normalizer {
            return Some(self.rock_sample());
        }
        None
    }

    fn coarse_uniform_chunk(&self, oy: i64) -> Option<VoxelSample> {
        let max_incl = oy.checked_add(i64::from(CHUNK_EDGE) - 1)?;
        self.coarse_uniform_y_range(oy, max_incl)
    }

    fn eval_height_columns(
        &self,
        ox: i64,
        oz: i64,
        scratch: &mut WorldgenScratch,
    ) -> (f32, f32, f32) {
        self.eval_height_columns_grid(
            i128::from(ox),
            i128::from(oz),
            1,
            0.5,
            CHUNK_EDGE_USIZE,
            scratch,
        )
    }

    fn eval_height_columns_grid(
        &self,
        ox: i128,
        oz: i128,
        step: i128,
        half_voxel: f32,
        edge: usize,
        scratch: &mut WorldgenScratch,
    ) -> (f32, f32, f32) {
        self.eval_height_columns_into(
            ox,
            oz,
            step,
            half_voxel,
            edge,
            &mut scratch.heights,
            &mut scratch.inv_normals,
            &mut scratch.grad_x,
            &mut scratch.grad_z,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "通用 2D 高度与法向网格求值，供 32/36 两种网格复用缓冲"
    )]
    fn eval_height_columns_into(
        &self,
        ox: i128,
        oz: i128,
        step: i128,
        half_voxel: f32,
        edge: usize,
        heights: &mut [f32],
        inv_normals: &mut [f32],
        grad_x: &mut [f32],
        grad_z: &mut [f32],
    ) -> (f32, f32, f32) {
        let relief = self.config.relief;
        let area = edge * edge;
        let mut min_h = f32::INFINITY;
        let mut max_h = f32::NEG_INFINITY;
        let mut max_norm = 1.0_f32;

        // 分层累加相对 base_height 的高度偏移与梯度，消除大绝对高度下 f32 尾数吞噬。
        heights[..area].fill(0.0);
        grad_x[..area].fill(0.0);
        grad_z[..area].fill(0.0);

        for (octave_idx, spec) in HEIGHT_OCTAVES.iter().enumerate() {
            let amp = relief * spec.weight * 1.4;
            let domain = HEIGHT_DOMAIN + octave_idx as u64;
            let shift = spec.shift;
            let cell = 1_i128 << shift;
            let inv_cell = 1.0_f32 / cell as f32;
            let mask = cell - 1;

            // 对 shift >= 5，整块在同一晶格内；shift = 4 也只需按列所在晶格求值。
            let mut cached_lx = i64::MIN;
            let mut cached_lz = i64::MIN;
            let mut g00 = [0.0_f32; 2];
            let mut g10 = [0.0_f32; 2];
            let mut g01 = [0.0_f32; 2];
            let mut g11 = [0.0_f32; 2];

            for lz_local in 0..edge {
                let wz = oz + lz_local as i128 * step;
                let cell_z = (wz >> shift) as i64;
                let tz = ((wz & mask) as f32 + half_voxel) * inv_cell;
                let fz = fade(tz);
                let dfz = fade_deriv(tz);

                for lx_local in 0..edge {
                    let wx = ox + lx_local as i128 * step;
                    let cell_x = (wx >> shift) as i64;
                    if cell_x != cached_lx || cell_z != cached_lz {
                        cached_lx = cell_x;
                        cached_lz = cell_z;
                        g00 = grad2(self.config.seed, domain, cell_x, cell_z);
                        g10 = grad2(self.config.seed, domain, cell_x.wrapping_add(1), cell_z);
                        g01 = grad2(self.config.seed, domain, cell_x, cell_z.wrapping_add(1));
                        g11 = grad2(
                            self.config.seed,
                            domain,
                            cell_x.wrapping_add(1),
                            cell_z.wrapping_add(1),
                        );
                    }

                    let tx = ((wx & mask) as f32 + half_voxel) * inv_cell;
                    let fx = fade(tx);
                    let dfx = fade_deriv(tx);

                    let d00 = g00[0] * tx + g00[1] * tz;
                    let d10 = g10[0] * (tx - 1.0) + g10[1] * tz;
                    let d01 = g01[0] * tx + g01[1] * (tz - 1.0);
                    let d11 = g11[0] * (tx - 1.0) + g11[1] * (tz - 1.0);

                    let nx0 = d00 + fx * (d10 - d00);
                    let nx1 = d01 + fx * (d11 - d01);
                    let val = nx0 + fz * (nx1 - nx0);

                    let dnx0_dx = dfx * (d10 - d00) + g00[0] + fx * (g10[0] - g00[0]);
                    let dnx1_dx = dfx * (d11 - d01) + g01[0] + fx * (g11[0] - g01[0]);
                    let gx = (dnx0_dx + fz * (dnx1_dx - dnx0_dx)) * inv_cell;

                    let dnx0_dz = g00[1] + fx * (g10[1] - g00[1]);
                    let dnx1_dz = g01[1] + fx * (g11[1] - g01[1]);
                    let gz = (dfz * (nx1 - nx0) + dnx0_dz + fz * (dnx1_dz - dnx0_dz)) * inv_cell;

                    let col = lx_local + edge * lz_local;
                    heights[col] += val * amp;
                    grad_x[col] += gx * amp;
                    grad_z[col] += gz * amp;
                }
            }
        }

        for col in 0..area {
            let h = heights[col];
            min_h = min_h.min(h);
            max_h = max_h.max(h);
            let gx = grad_x[col];
            let gz = grad_z[col];
            let norm = (1.0 + gx * gx + gz * gz).sqrt();
            max_norm = max_norm.max(norm);
            inv_normals[col] = 1.0 / norm;
        }
        (min_h, max_h, max_norm)
    }

    fn eval_cave_coarse(
        &self,
        ox: i64,
        oy: i64,
        oz: i64,
        scratch: &mut WorldgenScratch,
    ) -> (f32, f32) {
        self.eval_cave_coarse_grid(ox, oy, oz, COARSE_STEP as i64, COARSE_EDGE, scratch)
    }

    fn eval_cave_coarse_grid(
        &self,
        ox: i64,
        oy: i64,
        oz: i64,
        coarse_step: i64,
        coarse_edge: usize,
        scratch: &mut WorldgenScratch,
    ) -> (f32, f32) {
        let mut c_min = f32::INFINITY;
        let mut c_max = f32::NEG_INFINITY;
        let ox = i128::from(ox);
        let oy = i128::from(oy);
        let oz = i128::from(oz);
        let step = i128::from(coarse_step);
        for gz in 0..coarse_edge {
            let wz = oz + gz as i128 * step;
            for gy in 0..coarse_edge {
                let wy = oy + gy as i128 * step;
                let base_idx = coarse_edge * (gy + coarse_edge * gz);
                for gx in 0..coarse_edge {
                    let wx = ox + gx as i128 * step;
                    let dist = eval_cave_raw(self.config.seed, wx, wy, wz);
                    c_min = c_min.min(dist);
                    c_max = c_max.max(dist);
                    scratch.cave_coarse[base_idx + gx] = dist;
                }
            }
        }
        (c_min, c_max)
    }

    fn eval_height_at_i128(&self, wx: i128, wz: i128) -> (f32, f32) {
        let mut rel_h = 0.0_f32;
        let mut grad_x = 0.0_f32;
        let mut grad_z = 0.0_f32;
        let relief = self.config.relief;
        for (octave_idx, spec) in HEIGHT_OCTAVES.iter().enumerate() {
            let amp = relief * spec.weight * 1.4;
            let domain = HEIGHT_DOMAIN + octave_idx as u64;
            let shift = spec.shift;
            let cell = 1_i128 << shift;
            let inv_cell = 1.0_f32 / cell as f32;
            let mask = cell - 1;
            let cell_x = (wx >> shift) as i64;
            let cell_z = (wz >> shift) as i64;
            let tx = ((wx & mask) as f32 + 0.5) * inv_cell;
            let tz = ((wz & mask) as f32 + 0.5) * inv_cell;
            let g00 = grad2(self.config.seed, domain, cell_x, cell_z);
            let g10 = grad2(self.config.seed, domain, cell_x.wrapping_add(1), cell_z);
            let g01 = grad2(self.config.seed, domain, cell_x, cell_z.wrapping_add(1));
            let g11 = grad2(
                self.config.seed,
                domain,
                cell_x.wrapping_add(1),
                cell_z.wrapping_add(1),
            );
            let fx = fade(tx);
            let fz = fade(tz);
            let dfx = fade_deriv(tx);
            let dfz = fade_deriv(tz);
            let d00 = g00[0] * tx + g00[1] * tz;
            let d10 = g10[0] * (tx - 1.0) + g10[1] * tz;
            let d01 = g01[0] * tx + g01[1] * (tz - 1.0);
            let d11 = g11[0] * (tx - 1.0) + g11[1] * (tz - 1.0);
            let nx0 = d00 + fx * (d10 - d00);
            let nx1 = d01 + fx * (d11 - d01);
            rel_h += (nx0 + fz * (nx1 - nx0)) * amp;
            let dnx0_dx = dfx * (d10 - d00) + g00[0] + fx * (g10[0] - g00[0]);
            let dnx1_dx = dfx * (d11 - d01) + g01[0] + fx * (g11[0] - g01[0]);
            grad_x += (dnx0_dx + fz * (dnx1_dx - dnx0_dx)) * inv_cell * amp;
            let dnx0_dz = g00[1] + fx * (g10[1] - g00[1]);
            let dnx1_dz = g01[1] + fx * (g11[1] - g01[1]);
            grad_z += (dfz * (nx1 - nx0) + dnx0_dz + fz * (dnx1_dz - dnx0_dz)) * inv_cell * amp;
        }
        (
            rel_h,
            1.0 / (1.0 + grad_x * grad_x + grad_z * grad_z).sqrt(),
        )
    }

    fn eval_cave_at_l0_i128(&self, wx: i128, wy: i128, wz: i128) -> f32 {
        let gs = COARSE_STEP as i128;
        let gx0 = wx.div_euclid(gs) * gs;
        let gy0 = wy.div_euclid(gs) * gs;
        let gz0 = wz.div_euclid(gs) * gs;
        let inv_gs = 1.0_f32 / gs as f32;
        let fx = (wx - gx0) as f32 * inv_gs;
        let fy = (wy - gy0) as f32 * inv_gs;
        let fz = (wz - gz0) as f32 * inv_gs;

        let sample = |ox: i128, oy: i128, oz: i128| eval_cave_raw(self.config.seed, ox, oy, oz);
        let c000 = sample(gx0, gy0, gz0);
        let c100 = if fx > 0.0 {
            sample(gx0 + gs, gy0, gz0)
        } else {
            c000
        };
        let c010 = if fy > 0.0 {
            sample(gx0, gy0 + gs, gz0)
        } else {
            c000
        };
        let c110 = if fx > 0.0 && fy > 0.0 {
            sample(gx0 + gs, gy0 + gs, gz0)
        } else if fx > 0.0 {
            c100
        } else {
            c010
        };
        let c001 = if fz > 0.0 {
            sample(gx0, gy0, gz0 + gs)
        } else {
            c000
        };
        let c101 = if fz > 0.0 {
            if fx > 0.0 {
                sample(gx0 + gs, gy0, gz0 + gs)
            } else {
                c001
            }
        } else {
            c100
        };
        let c011 = if fz > 0.0 {
            if fy > 0.0 {
                sample(gx0, gy0 + gs, gz0 + gs)
            } else {
                c001
            }
        } else {
            c010
        };
        let c111 = if fz > 0.0 {
            if fx > 0.0 && fy > 0.0 {
                sample(gx0 + gs, gy0 + gs, gz0 + gs)
            } else if fx > 0.0 {
                c101
            } else {
                c011
            }
        } else {
            c110
        };

        let x00 = c000 + fx * (c100 - c000);
        let x10 = c010 + fx * (c110 - c010);
        let x01 = c001 + fx * (c101 - c001);
        let x11 = c011 + fx * (c111 - c011);
        let y0 = x00 + fy * (x10 - x00);
        let y1 = x01 + fy * (x11 - x01);
        y0 + fz * (y1 - y0)
    }
}

#[inline]
fn eval_cave_raw(seed: u64, wx: i128, wy: i128, wz: i128) -> f32 {
    let (n1, n2) = noise3_pair(seed, CAVE_DOMAIN_A, CAVE_DOMAIN_B, 5, wx, wy, wz);
    let n3 = noise3(seed, CAVE_DOMAIN_C, 4, wx, wy, wz);
    let r2 = n1 * n1 + n2 * n2 + 0.04 * n3;
    (CAVE_THRESHOLD - r2) * CAVE_DIST_SCALE
}

#[inline]
fn lod_node_voxel_box(node: LodCoord) -> Option<([i128; 3], [i128; 3])> {
    let origin = node.origin_voxel()?;
    let span = i128::from(CHUNK_EDGE).checked_shl(u32::from(node.level))?;
    let min_v = [
        i128::from(origin[0]),
        i128::from(origin[1]),
        i128::from(origin[2]),
    ];
    Some((min_v, [min_v[0] + span, min_v[1] + span, min_v[2] + span]))
}

#[inline]
fn voxel_box_halo_y(
    min_voxel: [i128; 3],
    max_excl_voxel: [i128; 3],
    include_halo: bool,
) -> (i128, i128, i128, i128) {
    let ox = min_voxel[0].min(max_excl_voxel[0]);
    let oy = min_voxel[1].min(max_excl_voxel[1]);
    let oz = min_voxel[2].min(max_excl_voxel[2]);
    let x1 = min_voxel[0].max(max_excl_voxel[0]);
    let y1 = min_voxel[1].max(max_excl_voxel[1]);
    let z1 = min_voxel[2].max(max_excl_voxel[2]);
    let span_x = (x1 - ox).max(0);
    let span_y = (y1 - oy).max(0);
    let span_z = (z1 - oz).max(0);
    let (halo_neg, halo_pos) = if include_halo {
        let max_span = span_x.max(span_y).max(span_z);
        let step = (max_span / i128::from(CHUNK_EDGE)).max(1);
        (2 * step, step + 1)
    } else {
        (0, 0)
    };
    (oy - halo_neg, oy + span_y + halo_pos, halo_neg, halo_pos)
}

#[inline]
fn meters_box_to_exact_voxels(min_m: [f32; 3], max_m: [f32; 3]) -> Option<([i128; 3], [i128; 3])> {
    if !min_m.iter().chain(max_m.iter()).all(|v| v.is_finite()) {
        return None;
    }
    let lo_m = [
        min_m[0].min(max_m[0]),
        min_m[1].min(max_m[1]),
        min_m[2].min(max_m[2]),
    ];
    let hi_m = [
        min_m[0].max(max_m[0]),
        min_m[1].max(max_m[1]),
        min_m[2].max(max_m[2]),
    ];

    let inv_voxel = 1.0_f32 / crate::collision::VOXEL_SIZE_METERS;
    let vx0_f = (lo_m[0] * inv_voxel).floor();
    let vx1_f = (hi_m[0] * inv_voxel).ceil();
    let vy0_f = (lo_m[1] * inv_voxel).floor();
    let vy1_f = (hi_m[1] * inv_voxel).ceil();
    let vz0_f = (lo_m[2] * inv_voxel).floor();
    let vz1_f = (hi_m[2] * inv_voxel).ceil();
    // `f32` 仅在 `[-2^24, 2^24]` 内能逐整数体素精确分辨；超出后单个体素或整块宽度可能已被舍入吞噬，必须保守放行。
    const MAX_EXACT_VOXEL_F: f32 = 16_777_216.0;
    if [vx0_f, vx1_f, vy0_f, vy1_f, vz0_f, vz1_f]
        .iter()
        .any(|v| v.abs() > MAX_EXACT_VOXEL_F)
    {
        return None;
    }
    Some((
        [vx0_f as i128, vy0_f as i128, vz0_f as i128],
        [vx1_f as i128, vy1_f as i128, vz1_f as i128],
    ))
}

#[inline]
fn round_f64_down_to_f32(v: f64) -> f32 {
    let f = v as f32;
    if f.is_finite() && f64::from(f) > v {
        f.next_down()
    } else {
        f
    }
}

#[inline]
fn round_f64_up_to_f32(v: f64) -> f32 {
    let f = v as f32;
    if f.is_finite() && f64::from(f) < v {
        f.next_up()
    } else {
        f
    }
}

#[inline]
const fn classify_material(
    nz: &TerrainNz,
    terrain_depth: f32,
    rel_sea_y: f32,
    inv_norm: f32,
    cave_wall: bool,
) -> NonZeroU16 {
    if terrain_depth <= -3.5 || cave_wall {
        nz.rock
    } else if rel_sea_y <= 2.0 {
        nz.sand
    } else if inv_norm < 0.64 {
        nz.rock
    } else if terrain_depth <= -1.2 {
        nz.soil
    } else if inv_norm < 0.74 {
        nz.rock
    } else {
        nz.grass
    }
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "热路径 4-格对齐 L0 洞穴缓存三线性插值"
)]
fn sample_l0_cave_grid(
    grid: &[f32],
    cx0: i128,
    cy0: i128,
    cz0: i128,
    nx: usize,
    ny: usize,
    wx: i128,
    wy: i128,
    wz: i128,
) -> f32 {
    let rx = (wx - cx0) as usize;
    let ry = (wy - cy0) as usize;
    let rz = (wz - cz0) as usize;
    let bx = rx >> 2;
    let by = ry >> 2;
    let bz = rz >> 2;
    let fx = f32::from((rx & 3) as u8) * 0.25;
    let fy = f32::from((ry & 3) as u8) * 0.25;
    let fz = f32::from((rz & 3) as u8) * 0.25;

    let plane = nx * ny;
    let i000 = bx + nx * by + plane * bz;
    let i010 = i000 + nx;
    let i001 = i000 + plane;
    let i011 = i010 + plane;

    let c00 = grid[i000] + fx * (grid[i000 + 1] - grid[i000]);
    let c10 = grid[i010] + fx * (grid[i010 + 1] - grid[i010]);
    let c01 = grid[i001] + fx * (grid[i001 + 1] - grid[i001]);
    let c11 = grid[i011] + fx * (grid[i011 + 1] - grid[i011]);

    let c0 = c00 + fy * (c10 - c00);
    let c1 = c01 + fy * (c11 - c01);
    c0 + fz * (c1 - c0)
}

#[inline]
fn sample_coarse_trilinear(
    coarse: &[f32; LOD_CAVE_VOLUME],
    stride: usize,
    lx: u8,
    ly: u8,
    lz: u8,
) -> f32 {
    let bx = usize::from(lx >> 2);
    let by = usize::from(ly >> 2);
    let bz = usize::from(lz >> 2);
    let fx = f32::from(lx & 3) * 0.25;
    let fy = f32::from(ly & 3) * 0.25;
    let fz = f32::from(lz & 3) * 0.25;

    let i000 = bx + stride * (by + stride * bz);
    let i010 = i000 + stride;
    let i001 = i000 + stride * stride;
    let i011 = i010 + stride * stride;

    let c00 = coarse[i000] + fx * (coarse[i000 + 1] - coarse[i000]);
    let c10 = coarse[i010] + fx * (coarse[i010 + 1] - coarse[i010]);
    let c01 = coarse[i001] + fx * (coarse[i001 + 1] - coarse[i001]);
    let c11 = coarse[i011] + fx * (coarse[i011 + 1] - coarse[i011]);

    let c0 = c00 + fy * (c10 - c00);
    let c1 = c01 + fy * (c11 - c01);
    c0 + fz * (c1 - c0)
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "显式四舍五入并 clamp 到 u8 值域后量化"
)]
pub(crate) fn encode_distance_f32(dist: f32) -> u8 {
    (f32::from(NaturalSample::SURFACE) + f32::from(NaturalSample::UNITS_PER_VOXEL) * dist)
        .round()
        .clamp(0.0, 255.0) as u8
}

#[inline]
const fn rock_sample(rock_id: NaturalId) -> VoxelSample {
    VoxelSample {
        natural: NaturalSample::saturated(rock_id),
        block: voxel::BlockId(0),
        liquid: LiquidId(0),
    }
}

#[inline]
const fn water_sample() -> VoxelSample {
    VoxelSample {
        natural: NaturalSample::AIR,
        block: voxel::BlockId(0),
        liquid: WATER_ID,
    }
}

#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn fade_deriv(t: f32) -> f32 {
    30.0 * t * t * (t - 1.0) * (t - 1.0)
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn grad2(seed: u64, domain: u64, ix: i64, iz: i64) -> [f32; 2] {
    const S: f32 = std::f32::consts::FRAC_1_SQRT_2;
    const GRADS2: [[f32; 2]; 8] = [
        [1.0, 0.0],
        [-1.0, 0.0],
        [0.0, 1.0],
        [0.0, -1.0],
        [S, S],
        [-S, S],
        [S, -S],
        [-S, -S],
    ];
    let h = mix64(
        seed ^ domain
            ^ (ix as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (iz as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F),
    );
    GRADS2[(h & 7) as usize]
}

#[inline]
fn grad3_dot(seed_domain: u64, corner: [i64; 3], delta: [f32; 3]) -> f32 {
    let h = mix64(
        seed_domain
            ^ (corner[0] as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (corner[1] as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ (corner[2] as u64).wrapping_mul(0x1656_67B1_9E37_79F9),
    );
    let [dx, dy, dz] = delta;
    match (h & 15) as usize {
        0 => dx + dy,
        1 => -dx + dy,
        2 => dx - dy,
        3 => -dx - dy,
        4 => dx + dz,
        5 => -dx + dz,
        6 => dx - dz,
        7 => -dx - dz,
        8 => dy + dz,
        9 => -dy + dz,
        10 => dy - dz,
        11 => -dy - dz,
        12 => dx + dy,
        13 => -dx + dy,
        14 => -dy + dz,
        _ => -dy - dz,
    }
}

fn noise3_pair(
    seed: u64,
    domain_a: u64,
    domain_b: u64,
    shift: u8,
    wx: i128,
    wy: i128,
    wz: i128,
) -> (f32, f32) {
    let cell = 1_i128 << shift;
    let mask = cell - 1;
    let inv = 1.0_f32 / cell as f32;

    let ix = (wx >> shift) as i64;
    let iy = (wy >> shift) as i64;
    let iz = (wz >> shift) as i64;
    let ix1 = ix.wrapping_add(1);
    let iy1 = iy.wrapping_add(1);
    let iz1 = iz.wrapping_add(1);

    let tx = ((wx & mask) as f32 + 0.5) * inv;
    let ty = ((wy & mask) as f32 + 0.5) * inv;
    let tz = ((wz & mask) as f32 + 0.5) * inv;

    let fx = fade(tx);
    let fy = fade(ty);
    let fz = fade(tz);

    let eval_domain = |domain: u64| {
        let sd = seed ^ domain;
        let c000 = grad3_dot(sd, [ix, iy, iz], [tx, ty, tz]);
        let c100 = grad3_dot(sd, [ix1, iy, iz], [tx - 1.0, ty, tz]);
        let c010 = grad3_dot(sd, [ix, iy1, iz], [tx, ty - 1.0, tz]);
        let c110 = grad3_dot(sd, [ix1, iy1, iz], [tx - 1.0, ty - 1.0, tz]);
        let c001 = grad3_dot(sd, [ix, iy, iz1], [tx, ty, tz - 1.0]);
        let c101 = grad3_dot(sd, [ix1, iy, iz1], [tx - 1.0, ty, tz - 1.0]);
        let c011 = grad3_dot(sd, [ix, iy1, iz1], [tx, ty - 1.0, tz - 1.0]);
        let c111 = grad3_dot(sd, [ix1, iy1, iz1], [tx - 1.0, ty - 1.0, tz - 1.0]);

        let x00 = c000 + fx * (c100 - c000);
        let x10 = c010 + fx * (c110 - c010);
        let x01 = c001 + fx * (c101 - c001);
        let x11 = c011 + fx * (c111 - c011);

        let y0 = x00 + fy * (x10 - x00);
        let y1 = x01 + fy * (x11 - x01);
        (y0 + fz * (y1 - y0)) * 0.85
    };

    (eval_domain(domain_a), eval_domain(domain_b))
}

fn noise3(seed: u64, domain: u64, shift: u8, wx: i128, wy: i128, wz: i128) -> f32 {
    let cell = 1_i128 << shift;
    let mask = cell - 1;
    let inv = 1.0_f32 / cell as f32;

    let ix = (wx >> shift) as i64;
    let iy = (wy >> shift) as i64;
    let iz = (wz >> shift) as i64;
    let ix1 = ix.wrapping_add(1);
    let iy1 = iy.wrapping_add(1);
    let iz1 = iz.wrapping_add(1);

    let tx = ((wx & mask) as f32 + 0.5) * inv;
    let ty = ((wy & mask) as f32 + 0.5) * inv;
    let tz = ((wz & mask) as f32 + 0.5) * inv;

    let fx = fade(tx);
    let fy = fade(ty);
    let fz = fade(tz);

    let sd = seed ^ domain;
    let c000 = grad3_dot(sd, [ix, iy, iz], [tx, ty, tz]);
    let c100 = grad3_dot(sd, [ix1, iy, iz], [tx - 1.0, ty, tz]);
    let c010 = grad3_dot(sd, [ix, iy1, iz], [tx, ty - 1.0, tz]);
    let c110 = grad3_dot(sd, [ix1, iy1, iz], [tx - 1.0, ty - 1.0, tz]);
    let c001 = grad3_dot(sd, [ix, iy, iz1], [tx, ty, tz - 1.0]);
    let c101 = grad3_dot(sd, [ix1, iy, iz1], [tx - 1.0, ty, tz - 1.0]);
    let c011 = grad3_dot(sd, [ix, iy1, iz1], [tx, ty - 1.0, tz - 1.0]);
    let c111 = grad3_dot(sd, [ix1, iy1, iz1], [tx - 1.0, ty - 1.0, tz - 1.0]);

    let x00 = c000 + fx * (c100 - c000);
    let x10 = c010 + fx * (c110 - c010);
    let x01 = c001 + fx * (c101 - c001);
    let x11 = c011 + fx * (c111 - c011);

    let y0 = x00 + fy * (x10 - x00);
    let y1 = x01 + fy * (x11 - x01);

    (y0 + fz * (y1 - y0)) * 0.85
}

#[cfg(test)]
mod tests {
    use voxel::ChunkIndex;

    use super::*;

    #[test]
    fn generator_is_deterministic_and_folds_uniform_sky_and_rock() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let surface_a = generator.generate_chunk(ChunkCoord::new(1, 0, -2));
        let surface_b = generator.generate_chunk(ChunkCoord::new(1, 0, -2));
        for idx in ChunkIndex::all() {
            assert_eq!(surface_a.get(idx), surface_b.get(idx));
        }

        let sky = generator.generate_chunk(ChunkCoord::new(0, 4, 0));
        assert_eq!(sky.uniform_value(), Some(VoxelSample::AIR));
        assert_eq!(sky.memory_usage().heap_bytes, 0);

        let rock = generator.generate_chunk(ChunkCoord::new(0, -6, 0));
        assert_eq!(rock.uniform_value(), Some(generator.rock_sample()));
        assert_eq!(rock.memory_usage().heap_bytes, 0);
    }

    #[test]
    fn surface_contains_multiple_materials_and_handles_far_coords() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut seen = [false; 5];
        for cz in -2..=2 {
            for cx in -2..=2 {
                let chunk = generator.generate_chunk(ChunkCoord::new(cx, 0, cz));
                for idx in ChunkIndex::all() {
                    let mat = chunk.get(idx).natural.material().0 as usize;
                    if mat < seen.len() {
                        seen[mat] = true;
                    }
                }
            }
        }
        assert!(seen[1..=4].iter().all(|&present| present));

        let far = generator.generate_chunk(ChunkCoord::new(3_000_000, 0, -3_000_000));
        assert!(far.memory_usage().total_bytes() > 0);
    }

    #[test]
    fn lod_halo_folds_sky_and_filters_caves_across_levels() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut gen_scratch = WorldgenScratch::default();
        let mut surf_scratch = SurfaceScratch::default();

        // L1..L4 天空与深岩 O(1) 早退，不触发 SurfaceScratch 分配。
        for level in 1..=4 {
            assert!(!generator.fill_lod_halo(
                LodCoord::new(level, ChunkCoord::new(0, 4, 0)),
                &mut gen_scratch,
                &mut surf_scratch,
            ));
            assert!(!generator.fill_lod_halo(
                LodCoord::new(level, ChunkCoord::new(0, -6, 0)),
                &mut gen_scratch,
                &mut surf_scratch,
            ));
        }
        assert_eq!(surf_scratch.memory_bytes(), 0);

        // 移除 L3（按层关洞）后：L2 不再强制关闭洞穴，大洞穴在粗尺度直接共享有效 L0 符号自然保留，
        // 同时完整埋藏于地表以下的深层 L2 洞穴块仍标记 enclosed_underground=true。
        let no_caves = TerrainGenerator::new(TerrainConfig {
            caves: false,
            ..TerrainConfig::default()
        });
        let mut geom = SurfaceGeometry::default();
        let mut geom_no_caves = SurfaceGeometry::default();
        let mut found_l2_cave = false;
        for cy in -1..=0 {
            for cz in -2..=2 {
                for cx in -2..=2 {
                    let coord = LodCoord::new(2, ChunkCoord::new(cx, cy, cz));
                    generator.generate_lod_mesh_into(
                        coord,
                        &mut gen_scratch,
                        &mut surf_scratch,
                        TransitionSpec::NONE,
                        &mut geom,
                    );
                    no_caves.generate_lod_mesh_into(
                        coord,
                        &mut gen_scratch,
                        &mut surf_scratch,
                        TransitionSpec::NONE,
                        &mut geom_no_caves,
                    );
                    if geom != geom_no_caves {
                        found_l2_cave = true;
                    }
                }
            }
        }
        assert!(
            found_l2_cave,
            "移除 L3 后，L2 粗尺度必须自然保留经过统一滤波的大洞穴几何，不再与 caves=false 完全等同"
        );
        // 高海拔高原场景（地表约 y=180 体素，L2 cy=0 覆盖 y∈[0,128) 完全位于地表之下）验证深层 L2 洞穴块标记 enclosed_underground。
        let plateau_gen = TerrainGenerator::new(TerrainConfig {
            base_height: 180,
            ..TerrainConfig::default()
        });
        let mut found_dark_l2 = false;
        'search_l2: for cz in -2..=2 {
            for cx in -2..=2 {
                plateau_gen.generate_lod_mesh_into(
                    LodCoord::new(2, ChunkCoord::new(cx, 0, cz)),
                    &mut gen_scratch,
                    &mut surf_scratch,
                    TransitionSpec::NONE,
                    &mut geom,
                );
                if !geom.is_empty() {
                    assert!(
                        geom.enclosed_underground,
                        "完全埋藏于地表以下的 L2 深层洞穴块 ({cx},0,{cz}) 必须标记 enclosed_underground"
                    );
                    found_dark_l2 = true;
                    break 'search_l2;
                }
            }
        }
        assert!(
            found_dark_l2,
            "移除 L3 后，高原地表之下的 L2 深层洞穴块应产出非空洞穴几何并标记 enclosed_underground"
        );

        // L0..L4 地表块均能直接生成有效网格，且地表块顶点保留天光。
        for level in 0..=4 {
            generator.generate_lod_mesh_into(
                LodCoord::new(level, ChunkCoord::new(0, 0, 0)),
                &mut gen_scratch,
                &mut surf_scratch,
                TransitionSpec::NONE,
                &mut geom,
            );
            assert!(!geom.is_empty(), "L{level} 地表块应产出非空自然曲面");
            assert!(
                !geom.enclosed_underground,
                "L{level} 地表块不应标记为地下封闭零天光块"
            );
        }

        // 完整埋藏于地表以下的未编辑 L1 洞穴块应标记 enclosed_underground=true（用于物理免阴影投射）。
        let mut found_dark_l1 = false;
        'search: for cy in -4..=-2 {
            for cz in -3..=3 {
                for cx in -3..=3 {
                    generator.generate_lod_mesh_into(
                        LodCoord::new(1, ChunkCoord::new(cx, cy, cz)),
                        &mut gen_scratch,
                        &mut surf_scratch,
                        TransitionSpec::NONE,
                        &mut geom,
                    );
                    if !geom.is_empty() {
                        assert!(
                            geom.enclosed_underground,
                            "深层地下封闭 L1 洞穴块 ({cx},{cy},{cz}) 必须标记 enclosed_underground"
                        );
                        found_dark_l1 = true;
                        break 'search;
                    }
                }
            }
        }
        assert!(
            found_dark_l1,
            "应能定位至少一个非空深层地下 L1 洞穴块用于回归验证"
        );

        // 验证 fill_lod_halo_full(level) 在 L1..=L4 均与 sample_l0_voxel 共享逐格位级一致的有效 L0 样本，
        // 保证跨层级共享角点严格同号、从源头消除 1:2 过渡面角点异号撕裂。
        let mut cached_sampler = ProceduralL0Sampler::new(&generator);
        for level in 1..=4_u8 {
            let lod = LodCoord::new(level, ChunkCoord::new(0, 0, 0));
            let origin = lod.origin_voxel().unwrap();
            let step = 1_i64 << level;
            generator.fill_lod_halo_full(lod, &mut gen_scratch, &mut surf_scratch);
            let (densities, materials) = surf_scratch.halo_buffers_mut();
            for fz in [2_usize, 10, 20, 33] {
                for fy in [2_usize, 10, 20, 33] {
                    for fx in [2_usize, 10, 20, 33] {
                        let idx = fx + FIELD_EDGE * (fy + FIELD_EDGE * fz);
                        let halo = mesher::HALO as i64;
                        let wx = origin[0] + (fx as i64 - halo) * step;
                        let wy = origin[1] + (fy as i64 - halo) * step;
                        let wz = origin[2] + (fz as i64 - halo) * step;
                        let sampled = generator.sample_l0_voxel(wx, wy, wz).natural;
                        let cached = cached_sampler.sample_natural(
                            i128::from(wx),
                            i128::from(wy),
                            i128::from(wz),
                        );
                        assert_eq!(
                            cached, sampled,
                            "ProceduralL0Sampler 必须与 sample_l0_voxel 逐位一致 ({wx},{wy},{wz})"
                        );
                        assert_eq!(
                            sampled.density(),
                            densities[idx],
                            "L{level} fill_lod_halo_full 密度必须与有效 L0 样本逐位一致 ({fx},{fy},{fz})"
                        );
                        let expected_mat = if sampled.is_inside() {
                            sampled.material()
                        } else {
                            NaturalId(0)
                        };
                        assert_eq!(
                            expected_mat, materials[idx],
                            "L{level} fill_lod_halo_full 材质必须与有效 L0 样本逐位一致 ({fx},{fy},{fz})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn procedural_l1_transition_slab_aligns_bit_exact_with_l0_boundary() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut gs = WorldgenScratch::default();
        let mut ss = SurfaceScratch::default();
        let l1 = LodCoord::new(1, ChunkCoord::new(-1, 0, 0));
        let mut l1_geom = SurfaceGeometry::default();
        generator.generate_lod_mesh_into(
            l1,
            &mut gs,
            &mut ss,
            TransitionSpec::uniform(TransitionFace::PosX.bit()),
            &mut l1_geom,
        );
        assert!(!l1_geom.is_empty());

        // 验证 L1 PosX 过渡板条交界面 w=1 与 L0 边界 x=0 面逐体素位级一致
        let (slab_d, slab_m) = ss.transition_slab_mut(TransitionFace::PosX);
        let l0_chunk = generator.generate_chunk_with(ChunkCoord::new(0, 0, 0), &mut gs);
        for z in 0..32_usize {
            for y in 0..32_usize {
                let expected = l0_chunk
                    .get(voxel::LocalPos::new(0, y as u8, z as u8).unwrap().index())
                    .natural;
                // PosX: u=+Z, v=+Y
                let s_idx = mesher::transition_slab_index(z + 2, y + 2, 1);
                assert_eq!(
                    slab_d[s_idx],
                    expected.density(),
                    "L1 TransitionSlab (0,{y},{z}) 密度必须与 L0 块逐位一致"
                );
                let expected_mat = if expected.is_inside() {
                    expected.material()
                } else {
                    NaturalId(0)
                };
                assert_eq!(
                    slab_m[s_idx], expected_mat,
                    "L1 TransitionSlab (0,{y},{z}) 材质必须与 L0 块逐位一致"
                );
            }
        }
    }

    #[test]
    fn height_octave_lipschitz_constant_is_strictly_bounded_below_3_8() {
        const S: f32 = std::f32::consts::FRAC_1_SQRT_2;
        const GRADS: [[f32; 2]; 8] = [
            [1.0, 0.0],
            [-1.0, 0.0],
            [0.0, 1.0],
            [0.0, -1.0],
            [S, S],
            [-S, S],
            [S, -S],
            [-S, -S],
        ];
        let mut max_abs_val = 0.0_f32;
        let mut max_abs_deriv = 0.0_f32;
        for &g00 in &GRADS {
            for &g10 in &GRADS {
                for &g01 in &GRADS {
                    for &g11 in &GRADS {
                        for iu in 0..=20 {
                            let tx = iu as f32 / 20.0;
                            let fx = fade(tx);
                            let dfx = fade_deriv(tx);
                            for iv in 0..=20 {
                                let tz = iv as f32 / 20.0;
                                let fz = fade(tz);
                                let d00 = g00[0] * tx + g00[1] * tz;
                                let d10 = g10[0] * (tx - 1.0) + g10[1] * tz;
                                let d01 = g01[0] * tx + g01[1] * (tz - 1.0);
                                let d11 = g11[0] * (tx - 1.0) + g11[1] * (tz - 1.0);
                                let nx0 = d00 + fx * (d10 - d00);
                                let nx1 = d01 + fx * (d11 - d01);
                                let val = nx0 + fz * (nx1 - nx0);
                                let dnx0_dx = dfx * (d10 - d00) + g00[0] + fx * (g10[0] - g00[0]);
                                let dnx1_dx = dfx * (d11 - d01) + g01[0] + fx * (g11[0] - g01[0]);
                                let d_dx = dnx0_dx + fz * (dnx1_dx - dnx0_dx);
                                max_abs_val = max_abs_val.max(val.abs());
                                max_abs_deriv = max_abs_deriv.max(d_dx.abs());
                            }
                        }
                    }
                }
            }
        }
        assert!(
            max_abs_val < 0.75,
            "单倍频噪声幅值上界应严格小于 0.75，实得 {max_abs_val}"
        );
        assert!(
            max_abs_deriv < 3.8,
            "单倍频轴向导数上界应严格小于 3.8，实得 {max_abs_deriv}"
        );
    }

    #[test]
    fn high_relief_3d_lipschitz_pruning_has_zero_false_negatives_and_prunes_valley_sky() {
        let generator = TerrainGenerator::new(TerrainConfig {
            seed: 0x5645_5244_414E_5431,
            base_height: 0,
            sea_level: -400,
            relief: 400.0,
            caves: false,
        });
        let mut scratch = WorldgenScratch::default();
        let (min_band_m, max_band_m) = generator.non_uniform_y_bounds_m();
        assert!(
            max_band_m > 180.0 && min_band_m < -180.0,
            "高起伏山脉全局垂直带应超过 ±180m，实得 [{min_band_m}, {max_band_m}]"
        );

        let mut pruned_air_inside_global = 0_usize;
        let mut pruned_solid_inside_global = 0_usize;
        let mut non_uniform_checked = 0_usize;
        for cz in -3..=3_i64 {
            for cx in -3..=3_i64 {
                for cy in -10..=10_i64 {
                    let coord = ChunkCoord::new(cx, cy, cz);
                    let min_m = [cx as f32 * 16.0, cy as f32 * 16.0, cz as f32 * 16.0];
                    let max_m = [min_m[0] + 16.0, min_m[1] + 16.0, min_m[2] + 16.0];
                    let in_global = max_m[1] > min_band_m && min_m[1] < max_band_m;
                    let class = generator.classify_region(min_m, max_m);
                    let chunk = generator.generate_chunk_with(coord, &mut scratch);
                    match chunk.uniform_value() {
                        None => {
                            non_uniform_checked += 1;
                            assert_eq!(
                                class,
                                RegionClass::MaybeSurface,
                                "零漏剪不变量违反：非均匀高起伏块 {coord:?} 被 classify_region 误判为 {class:?}"
                            );
                        }
                        Some(uniform) => {
                            if uniform == VoxelSample::AIR {
                                assert_ne!(
                                    class,
                                    RegionClass::AlwaysSolid,
                                    "纯空块 {coord:?} 不得被误判为 AlwaysSolid"
                                );
                                if in_global && class == RegionClass::AlwaysAir {
                                    pruned_air_inside_global += 1;
                                }
                            } else {
                                assert_ne!(
                                    class,
                                    RegionClass::AlwaysAir,
                                    "实心块 {coord:?} 不得被误判为 AlwaysAir"
                                );
                                if in_global && class == RegionClass::AlwaysSolid {
                                    pruned_solid_inside_global += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(non_uniform_checked > 0);
        assert!(
            pruned_air_inside_global > 0,
            "高起伏山脉场景中，谷地上空位于全局垂直带内的纯空块应被 classify_region 判为 AlwaysAir"
        );
        assert!(
            pruned_solid_inside_global > 0,
            "高起伏山脉场景中，山峰深底位于全局垂直带内的纯岩块应被 classify_region 判为 AlwaysSolid"
        );
    }

    #[test]
    fn default_classify_region_matches_uniform_sky_and_rock_with_zero_false_negatives() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let (min_band_m, max_band_m) = generator.non_uniform_y_bounds_m();
        assert_eq!(
            generator.content_bounds(),
            LodContentBounds::y_band(min_band_m, max_band_m)
        );

        let mut scratch = WorldgenScratch::default();
        let mut saw_air = 0_usize;
        let mut saw_solid = 0_usize;
        let mut saw_surface = 0_usize;

        for cz in -3..=3_i64 {
            for cx in -3..=3_i64 {
                for cy in -8..=4_i64 {
                    let coord = ChunkCoord::new(cx, cy, cz);
                    let min_m = [cx as f32 * 16.0, cy as f32 * 16.0, cz as f32 * 16.0];
                    let max_m = [min_m[0] + 16.0, min_m[1] + 16.0, min_m[2] + 16.0];
                    let class = generator.classify_region(min_m, max_m);
                    let chunk = generator.generate_chunk_with(coord, &mut scratch);

                    match class {
                        RegionClass::AlwaysAir => {
                            saw_air += 1;
                            assert_eq!(
                                chunk.uniform_value(),
                                Some(VoxelSample::AIR),
                                "AlwaysAir 块 {coord:?} 实际生成必须严格为均匀空气"
                            );
                        }
                        RegionClass::AlwaysWater => {
                            assert_eq!(
                                chunk.uniform_value(),
                                Some(water_sample()),
                                "AlwaysWater 块 {coord:?} 实际生成必须严格为均匀纯水"
                            );
                        }
                        RegionClass::AlwaysSolid => {
                            saw_solid += 1;
                            let uniform = chunk.uniform_value().unwrap_or_else(|| {
                                panic!("AlwaysSolid 块 {coord:?} 实际生成不得包含表面")
                            });
                            assert!(
                                uniform.natural.is_inside() && uniform.liquid == LiquidId(0),
                                "AlwaysSolid 块 {coord:?} 必须为均匀实心岩而非空气或水: {uniform:?}"
                            );
                        }
                        RegionClass::MaybeSurface => {
                            saw_surface += 1;
                        }
                    }

                    if chunk.uniform_value().is_none() {
                        assert_eq!(
                            class,
                            RegionClass::MaybeSurface,
                            "非均匀块 {coord:?} 不得被 classify_region 漏剪"
                        );
                    }
                    // is_chunk_uniform_sky 仅检查 32³ 本体，classify_region 需额外覆盖 L0 -2 体素（1.0m）构网 Halo；
                    // 当本体下沿扣去 1.0m Halo 后仍高于全局非均匀带上沿时，必须归类为 AlwaysAir。
                    if generator.is_chunk_uniform_sky(coord) && min_m[1] - 1.0 >= max_band_m {
                        assert_eq!(
                            class,
                            RegionClass::AlwaysAir,
                            "连同 L0 Halo 均位于纯空天的块 {coord:?} 应归类为 AlwaysAir"
                        );
                    }
                }
            }
        }

        assert!(saw_air > 0 && saw_solid > 0 && saw_surface > 0);
        // 极端/非有限输入必须保守返回 MaybeSurface，绝不误剪。
        assert_eq!(
            generator.classify_region([f32::NAN, 100.0, 0.0], [16.0, 116.0, 16.0]),
            RegionClass::MaybeSurface
        );
        assert_eq!(
            generator.classify_region([0.0, f32::NEG_INFINITY, 0.0], [16.0, 16.0, 16.0]),
            RegionClass::MaybeSurface
        );
        // 反向传参 (max < min) 与非立方长条盒同样保持正确分类。
        assert_eq!(
            generator.classify_region([128.0, 200.0, 64.0], [0.0, 100.0, 0.0]),
            RegionClass::AlwaysAir
        );
        assert_eq!(
            generator.classify_region([0.0, -300.0, 0.0], [128.0, -200.0, 32.0]),
            RegionClass::AlwaysSolid
        );
    }

    #[test]
    fn classify_region_covers_l1_to_l4_halo_footprint_and_counterexample() {
        let mut gs = WorldgenScratch::default();
        let mut ss = SurfaceScratch::default();

        // 审计反例：base_height=-4, relief=0, sea_level=-64, caves=false 下，
        // L4(0,0,0) ([0, 256)³) 本体虽在 max_band (-0.75m) 之上，但其 -32 体素 (-16m) 负侧 Halo 穿过地表。
        let counter_gen = TerrainGenerator::new(TerrainConfig {
            seed: 42,
            base_height: -4,
            relief: 0.0,
            sea_level: -64,
            caves: false,
        });
        let l4_zero = LodCoord::new(4, ChunkCoord::new(0, 0, 0));
        assert!(
            counter_gen.fill_lod_halo(l4_zero, &mut gs, &mut ss),
            "前置条件：反例配置下 L4(0,0,0) 的构网 Halo 确实穿过地表表面"
        );
        assert_eq!(
            counter_gen.classify_region([0.0, 0.0, 0.0], [256.0, 256.0, 256.0]),
            RegionClass::MaybeSurface,
            "Halo 扩充后执行早退，反例 L4(0,0,0) 必须保守返回 MaybeSurface"
        );

        // 覆盖 L1..=L4 负侧 (-2*step) 与正侧 (+step) 精确 Halo 边界（已清除多余半步长扩充）：
        // 只要 fill_lod_halo 存在表面，classify_region 绝不可返回 AlwaysAir / AlwaysSolid；
        // 安全退离 Halo 范围外则正确剪枝为 AlwaysAir / AlwaysSolid。
        for level in 1..=4_u8 {
            let step = 1_i64 << level;
            let size_m = crate::collision::CHUNK_SIZE_METERS * step as f32;

            // (a) 负侧 Halo：节点 [0, size_m)³ 下沿位于 y=0，最低采样格点位于 -2*step。
            let neg_inside_gen = TerrainGenerator::new(TerrainConfig {
                seed: 7,
                base_height: -(2 * step) + 1,
                relief: 0.0,
                sea_level: -2048,
                caves: false,
            });
            let node_above = LodCoord::new(level, ChunkCoord::new(0, 0, 0));
            assert!(
                neg_inside_gen.fill_lod_halo(node_above, &mut gs, &mut ss),
                "L{level} 负侧 Halo 内地表必须产生表面"
            );
            assert_eq!(
                neg_inside_gen.classify_region([0.0, 0.0, 0.0], [size_m, size_m, size_m]),
                RegionClass::MaybeSurface,
                "L{level} 负侧 Halo 触及地表时不得误判为 AlwaysAir"
            );

            let neg_outside_gen = TerrainGenerator::new(TerrainConfig {
                seed: 7,
                base_height: -(2 * step) - 8,
                relief: 0.0,
                sea_level: -2048,
                caves: false,
            });
            assert!(!neg_outside_gen.fill_lod_halo(node_above, &mut gs, &mut ss));
            assert_eq!(
                neg_outside_gen.classify_region([0.0, 0.0, 0.0], [size_m, size_m, size_m]),
                RegionClass::AlwaysAir,
                "L{level} 负侧 Halo 安全脱离地表上方后应正确判为 AlwaysAir"
            );

            // (b) 正侧 Halo：节点 [-size_m, 0) 上沿位于 y=0，最高采样格点位于 +step。
            let pos_inside_gen = TerrainGenerator::new(TerrainConfig {
                seed: 7,
                base_height: step,
                relief: 0.0,
                sea_level: -2048,
                caves: false,
            });
            let node_below = LodCoord::new(level, ChunkCoord::new(0, -1, 0));
            assert!(
                pos_inside_gen.fill_lod_halo(node_below, &mut gs, &mut ss),
                "L{level} 正侧 Halo 内地表必须产生表面"
            );
            assert_eq!(
                pos_inside_gen.classify_region([0.0, -size_m, 0.0], [size_m, 0.0, size_m]),
                RegionClass::MaybeSurface,
                "L{level} 正侧 Halo 触及地表时不得误判为 AlwaysSolid"
            );

            let pos_outside_gen = TerrainGenerator::new(TerrainConfig {
                seed: 7,
                base_height: step + 12,
                relief: 0.0,
                sea_level: -2048,
                caves: false,
            });
            assert!(!pos_outside_gen.fill_lod_halo(node_below, &mut gs, &mut ss));
            assert_eq!(
                pos_outside_gen.classify_region([0.0, -size_m, 0.0], [size_m, 0.0, size_m]),
                RegionClass::AlwaysSolid,
                "L{level} 正侧 Halo 安全位于地表下方深岩时应正确判为 AlwaysSolid"
            );
        }
    }

    #[test]
    fn classify_region_distinguishes_air_water_and_solid_and_sample_l0_voxel_matches_chunk() {
        let ocean_gen = TerrainGenerator::new(TerrainConfig {
            seed: 19,
            base_height: -80,
            relief: 8.0,
            sea_level: 80,
            caves: false,
        });
        assert_eq!(
            ocean_gen.classify_region([0.0, 64.0, 0.0], [16.0, 80.0, 16.0]),
            RegionClass::AlwaysAir
        );
        assert_eq!(
            ocean_gen.classify_region([0.0, 0.0, 0.0], [16.0, 16.0, 16.0]),
            RegionClass::AlwaysWater,
            "海平面以下且严格高于海底地表的均匀纯水区必须分类为 AlwaysWater，严禁与 AlwaysSolid 混淆"
        );
        assert_eq!(
            ocean_gen.classify_region([0.0, -96.0, 0.0], [16.0, -80.0, 16.0]),
            RegionClass::AlwaysSolid
        );
        assert_eq!(
            ocean_gen.classify_chunk_uniform(ChunkCoord::new(0, 4, 0)),
            Some(VoxelSample::AIR)
        );
        assert_eq!(
            ocean_gen.classify_chunk_uniform(ChunkCoord::new(0, 0, 0)),
            Some(water_sample())
        );
        assert_eq!(
            ocean_gen.classify_chunk_uniform(ChunkCoord::new(0, -6, 0)),
            Some(ocean_gen.rock_sample())
        );

        let default_gen = TerrainGenerator::new(TerrainConfig::default());
        let mut scratch = WorldgenScratch::default();
        for coord in [
            ChunkCoord::new(0, 0, 0),
            ChunkCoord::new(0, -1, 0),
            ChunkCoord::new(0, -4, 0),
            ChunkCoord::new(0, 4, 0),
            ChunkCoord::new(-2, 0, 3),
        ] {
            let chunk = default_gen.generate_chunk_with(coord, &mut scratch);
            let [ox, oy, oz] = coord.origin_voxel().unwrap();
            for z in (0..CHUNK_EDGE).step_by(5) {
                for y in (0..CHUNK_EDGE).step_by(5) {
                    for x in (0..CHUNK_EDGE).step_by(5) {
                        let idx = voxel::ChunkIndex::from_coords(x, y, z).unwrap();
                        let from_chunk = chunk.get(idx);
                        let from_point = default_gen.sample_l0_voxel(
                            ox + i64::from(x),
                            oy + i64::from(y),
                            oz + i64::from(z),
                        );
                        assert_eq!(
                            from_point, from_chunk,
                            "sample_l0_voxel 与 generate_chunk_with 在 {coord:?} local=({x},{y},{z}) 不一致"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn extreme_base_height_lod_cave_grid_never_panics_out_of_bounds() {
        let generator = TerrainGenerator::new(TerrainConfig {
            base_height: 100_663_296,
            relief: 0.0,
            caves: true,
            ..TerrainConfig::default()
        });
        let mut gs = WorldgenScratch::default();
        let mut ss = SurfaceScratch::default();
        let mut geom = SurfaceGeometry::default();
        generator.generate_lod_mesh_into(
            LodCoord::new(1, ChunkCoord::new(0, 1_572_863, 0)),
            &mut gs,
            &mut ss,
            TransitionSpec::NONE,
            &mut geom,
        );
        let _ = generator.sample_l0_voxel(-5, 100_663_288, 64);
    }

    #[test]
    fn extreme_base_height_classify_and_non_uniform_bounds_stay_conservative() {
        // 1. 问题 A 回归：base_height = 536_870_928, relief = 0, caves = false, sea_level = 0，
        //    L0 (0, 16_777_216, 0) 跨越真实地表 [536_870_912, 536_870_944)；
        //    整数分类接口绝不可误判为 AlwaysSolid，且 f32 classify_region 在超出逐体素分辨域时必须保守退回 MaybeSurface。
        let high_gen = TerrainGenerator::new(TerrainConfig {
            seed: 42,
            base_height: 536_870_928,
            sea_level: 0,
            relief: 0.0,
            caves: false,
        });
        let surface_cc = ChunkCoord::new(0, 16_777_216, 0);
        let below_cc = ChunkCoord::new(0, 16_777_215, 0);
        let above_cc = ChunkCoord::new(0, 16_777_217, 0);

        let surface_chunk = high_gen.generate_chunk(surface_cc);
        assert!(
            surface_chunk.uniform_value().is_none(),
            "前置条件：L0 (0, 16_777_216, 0) 必为含地表的混合块"
        );
        assert_eq!(
            high_gen.classify_lod_node(LodCoord::l0(surface_cc)),
            RegionClass::MaybeSurface,
            "整数节点分类不得把大高度混合地表块误判为均匀单态"
        );
        assert_eq!(
            high_gen.classify_chunk_uniform(surface_cc),
            None,
            "classify_chunk_uniform 不得用纯岩替代大高度混合地表块"
        );
        assert_eq!(
            high_gen.classify_chunk_uniform(below_cc),
            Some(high_gen.rock_sample()),
            "地表下方深岩块应精确折叠为均匀岩石"
        );
        assert_eq!(
            high_gen.classify_chunk_uniform(above_cc),
            Some(VoxelSample::AIR),
            "地表上方纯空块应精确折叠为均匀空气"
        );
        let chunk_m = crate::collision::CHUNK_SIZE_METERS;
        let min_m = [0.0_f32, surface_cc.y as f32 * chunk_m, 0.0];
        let max_m = [min_m[0] + chunk_m, min_m[1] + chunk_m, min_m[2] + chunk_m];
        assert_eq!(
            high_gen.classify_region(min_m, max_m),
            RegionClass::MaybeSurface,
            "当 f32 米制边界丧失逐体素分辨精度时，classify_region 必须保守退回 MaybeSurface"
        );

        // 2. 问题 B 回归：base_height = 100_663_296 平地配置下，non_uniform_y_bounds_m 必须向外保守取整、
        //    严格满足 min_m < max_m 并覆盖真实体素带，确保 LodTree 不会视为空区间漏掉地表根。
        let flat_high_gen = TerrainGenerator::new(TerrainConfig {
            seed: 42,
            base_height: 100_663_296,
            sea_level: 0,
            relief: 0.0,
            caves: false,
        });
        let (min_band_m, max_band_m) = flat_high_gen.non_uniform_y_bounds_m();
        let exact_surface_m = 100_663_296.0_f64 * f64::from(crate::collision::VOXEL_SIZE_METERS);
        assert!(
            min_band_m.is_finite() && max_band_m.is_finite() && min_band_m < max_band_m,
            "大 base_height 下 non_uniform_y_bounds_m 必须严格满足 min < max，got ({min_band_m}, {max_band_m})"
        );
        assert!(
            f64::from(min_band_m) <= exact_surface_m - 2.25
                && f64::from(max_band_m) >= exact_surface_m + 1.5,
            "non_uniform_y_bounds_m 必须向外完整覆盖真实地表区间，got ({min_band_m}, {max_band_m})"
        );

        let mut tree = crate::lod_tree::LodTree::default();
        let cam_y = exact_surface_m as f32 + 8.0;
        let view = crate::lod_tree::LodViewParams {
            camera_pos: [8.0, cam_y, 8.0],
            camera_forward: [0.0, 0.0, -1.0],
            max_lod: 4,
            quality: crate::lod_tree::LodQuality::Medium,
            root_radius: 2,
            viewport_height_px: 720.0,
            fov_y_rad: 45.0_f32.to_radians(),
        };
        let _ = tree.update(view, flat_high_gen.content_bounds(), |node, _, _| {
            flat_high_gen.classify_lod_node(node)
        });
        assert!(
            !tree.desired().is_empty(),
            "大 base_height 平地配置下 LodTree 必须保留地表根节点，不得因 bounds 坍缩为空而漏根"
        );
    }

    #[test]
    fn macro_shell_field_preserves_shallow_mouth_and_seals_deep_interior() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let shell_mode = TerrainFieldMode::default_macro_shell();
        let mouth_depth = f32::from(DEFAULT_CAVE_MOUTH_DEPTH_VOXELS);

        // 1. 深腹远低于宏壳洞口封口带（默认 base_height=16、relief=22，y=-120..-64 远深于 -24 体素）必须归类为 DeepInterior，
        //    在 MacroShell 模式下被判定为 AlwaysSolid（L0..L4 零子节点、零体素生成、零构网），而在 Full 模式下仍保留深层洞穴。
        let deep_l0 = LodCoord::l0(ChunkCoord::new(0, -4, 0));
        assert!(matches!(
            generator.classify_macro_shell_lod_node(deep_l0),
            MacroShellClass::DeepInterior { .. }
        ));
        assert_eq!(
            generator.classify_lod_node_in_mode(deep_l0, shell_mode),
            RegionClass::AlwaysSolid
        );
        assert_eq!(
            generator.classify_lod_node_in_mode(deep_l0, TerrainFieldMode::Full),
            RegionClass::MaybeSurface
        );
        let deep_l2 = LodCoord::new(2, ChunkCoord::new(0, -2, 0));
        assert!(matches!(
            generator.classify_macro_shell_lod_node(deep_l2),
            MacroShellClass::DeepInterior { .. }
        ));
        assert_eq!(
            generator.classify_lod_node_in_mode(deep_l2, shell_mode),
            RegionClass::AlwaysSolid
        );

        // 2. 逐体素验证：浅表洞口窄带（d_macro >= -D_mouth + 2.0）与 Full 逐位一致；
        //    深腹内部（d_macro <= -D_mouth - 2.5）即便 Full 有洞穴，MacroShell 也严格封死为饱和实心岩。
        let mut saw_shallow_mouth_air = false;
        let mut saw_sealed_deep_cave = false;
        for wz in -24..24_i64 {
            for wx in -24..24_i64 {
                for wy in -96..32_i64 {
                    let d_macro = generator.eval_macro_shell_sdf_at(wx, wy, wz);
                    let full =
                        generator.sample_l0_voxel_in_mode(wx, wy, wz, TerrainFieldMode::Full);
                    let shell = generator.sample_l0_voxel_in_mode(wx, wy, wz, shell_mode);
                    if d_macro >= -mouth_depth + 2.0 {
                        assert_eq!(
                            shell, full,
                            "浅表洞口窄带 ({wx},{wy},{wz}) d_macro={d_macro:.2} 必须与 Full 逐位一致"
                        );
                        if d_macro <= -3.0 && !full.natural.is_inside() {
                            saw_shallow_mouth_air = true;
                        }
                    } else if d_macro <= -mouth_depth - 2.5 {
                        assert_eq!(
                            shell.natural.density(),
                            0,
                            "深腹 ({wx},{wy},{wz}) d_macro={d_macro:.2} 在 MacroShell 下必须严格封死为饱和实心岩"
                        );
                        if !full.natural.is_inside() {
                            saw_sealed_deep_cave = true;
                        }
                    }
                }
            }
        }
        assert!(
            saw_shallow_mouth_air,
            "测试区域应命中至少一个浅表暴露洞口空气体素（验证洞口自然保留）"
        );
        assert!(
            saw_sealed_deep_cave,
            "测试区域应命中至少一个 Full 存在但 MacroShell 封死的深腹洞穴体素"
        );
    }

    #[test]
    fn macro_shell_l0_to_l4_watertight_and_seals_mixed_coarse_deep_caves() {
        use std::collections::HashMap;

        let generator = TerrainGenerator::new(TerrainConfig::default());
        let shell_mode = TerrainFieldMode::default_macro_shell();
        let mut gs = WorldgenScratch::default();
        let mut ss = SurfaceScratch::default();

        // 1. 跨地表与深腹的混合 L1 粗块（cy = -1 覆盖 y = [-32m, 0m]，既含低谷地表/浅表洞口又含深腹洞穴）：
        //    MacroShell 必须封死下层深腹洞穴，三角形数严格少于 Full，且生成稳定无 NaN。
        let mut total_full_tris = 0_usize;
        let mut total_shell_tris = 0_usize;
        for cz in -1..=1_i64 {
            for cx in -1..=1_i64 {
                let lod = LodCoord::new(1, ChunkCoord::new(cx, -1, cz));
                let mut g_full = SurfaceGeometry::default();
                let mut g_shell = SurfaceGeometry::default();
                generator.generate_lod_mesh_in_mode_into(
                    lod,
                    TerrainFieldMode::Full,
                    &mut gs,
                    &mut ss,
                    TransitionSpec::NONE,
                    &mut g_full,
                );
                generator.generate_lod_mesh_in_mode_into(
                    lod,
                    shell_mode,
                    &mut gs,
                    &mut ss,
                    TransitionSpec::NONE,
                    &mut g_shell,
                );
                total_full_tris += g_full.indices.len() / 3;
                total_shell_tris += g_shell.indices.len() / 3;
            }
        }
        assert!(
            total_shell_tris < total_full_tris,
            "混合地表+深腹 L1 粗块在 MacroShell 下必须封死深腹废洞三角形: shell={total_shell_tris}, full={total_full_tris}"
        );

        // 2. 跨 LOD 水密性：验证全部 4 对相邻层级（L0↔L1、L1↔L2、L2↔L3、L3↔L4）在真实共享边界平面 x = 0.25m
        //    （coarse(0, -1..=0, 0) NegX 过渡面 vs fine(-1, -2..2, 0..2)）使用统一 MacroShell 场时，
        //    必须命中真实缝边样本（seam_edges > 0）且严格 0 条开放边（0 open edges）。
        let quant = |p: [f32; 3]| -> [i64; 3] {
            [
                (f64::from(p[0]) * 1000.0).round() as i64,
                (f64::from(p[1]) * 1000.0).round() as i64,
                (f64::from(p[2]) * 1000.0).round() as i64,
            ]
        };
        for fine_level in 0..4_u8 {
            let coarse_level = fine_level + 1;
            let coarse_size_m =
                crate::collision::CHUNK_SIZE_METERS * (1_u32 << coarse_level) as f32;
            let margin_m = (1_u32 << coarse_level) as f32 * 1.5;
            let mut meshes: Vec<(LodCoord, SurfaceGeometry)> = Vec::new();

            for cy in -1..=0_i64 {
                let coarse = LodCoord::new(coarse_level, ChunkCoord::new(0, cy, 0));
                let mut g_coarse = SurfaceGeometry::default();
                generator.generate_lod_mesh_in_mode_into(
                    coarse,
                    shell_mode,
                    &mut gs,
                    &mut ss,
                    TransitionSpec::uniform(TransitionFace::NegX.bit()),
                    &mut g_coarse,
                );
                meshes.push((coarse, g_coarse));
            }
            for fy in -2..2_i64 {
                for fz in 0..2_i64 {
                    let fine = LodCoord::new(fine_level, ChunkCoord::new(-1, fy, fz));
                    let mut g_fine = SurfaceGeometry::default();
                    generator.generate_lod_mesh_in_mode_into(
                        fine,
                        shell_mode,
                        &mut gs,
                        &mut ss,
                        TransitionSpec::NONE,
                        &mut g_fine,
                    );
                    meshes.push((fine, g_fine));
                }
            }

            let mut edge_counts: HashMap<([i64; 3], [i64; 3]), usize> = HashMap::new();
            for (lod, geom) in &meshes {
                let orig = lod.origin_voxel().unwrap();
                let step_m = lod.step() as f32 * 0.5;
                let origin_m = [
                    orig[0] as f32 * 0.5,
                    orig[1] as f32 * 0.5,
                    orig[2] as f32 * 0.5,
                ];
                let world_p = |v: [f32; 3]| -> [f32; 3] {
                    [
                        origin_m[0] + v[0] * step_m,
                        origin_m[1] + v[1] * step_m,
                        origin_m[2] + v[2] * step_m,
                    ]
                };
                for tri in geom.indices.chunks_exact(3) {
                    let pts = [
                        world_p(geom.vertices[tri[0] as usize].position),
                        world_p(geom.vertices[tri[1] as usize].position),
                        world_p(geom.vertices[tri[2] as usize].position),
                    ];
                    let qs = [quant(pts[0]), quant(pts[1]), quant(pts[2])];
                    for &(i, j) in &[(0, 1), (1, 2), (2, 0)] {
                        if qs[i] == qs[j] {
                            continue;
                        }
                        let key = if qs[i] < qs[j] {
                            (qs[i], qs[j])
                        } else {
                            (qs[j], qs[i])
                        };
                        *edge_counts.entry(key).or_insert(0) += 1;
                    }
                }
            }

            let y_lo = -f64::from(coarse_size_m) + f64::from(margin_m);
            let y_hi = f64::from(coarse_size_m) - f64::from(margin_m);
            let z_lo = f64::from(margin_m);
            let z_hi = f64::from(coarse_size_m) - f64::from(margin_m);

            let mut seam_edges = 0_usize;
            let mut open_seam_edges = 0_usize;
            for (&(a, b), &cnt) in &edge_counts {
                let mx = (a[0] + b[0]) as f64 * 0.0005;
                let my = (a[1] + b[1]) as f64 * 0.0005;
                let mz = (a[2] + b[2]) as f64 * 0.0005;
                if (mx - 0.25).abs() < 0.05 && my > y_lo && my < y_hi && mz > z_lo && mz < z_hi {
                    seam_edges += 1;
                    if cnt == 1 {
                        open_seam_edges += 1;
                    }
                }
            }
            assert!(
                seam_edges > 0,
                "L{fine_level}↔L{coarse_level} 共享面 x=0.25m 内部必须命中真实接缝边样本"
            );
            assert_eq!(
                open_seam_edges, 0,
                "MacroShell 模式下 L{fine_level}↔L{coarse_level} 过渡接缝（seam_edges={seam_edges}）必须严格水密（0 open edges）"
            );
        }
    }
}
