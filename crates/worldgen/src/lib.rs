//! Verdantor 确定性基础地形生成、保守单态/表面分类与 36³ 有效 L0 采样核（零构网、零内容包依赖）。

mod classification;
mod noise;
mod presets;
mod sampling;

#[cfg(test)]
mod tests;

use std::num::NonZeroU16;

use voxel::{CHUNK_EDGE_USIZE, LiquidId, NaturalId, NaturalSample, VoxelSample};

use self::noise::HEIGHT_OCTAVES;
pub use self::presets::{GENERATOR_VERSION, TerrainPreset};
pub use self::sampling::{CaveGridMeta, LodHaloFill, ProceduralL0Sampler};

/// 视觉惰性体积求值选项：在权威 `f_final` 上施加连续平滑的洞穴封口包络，保证全 6 向与全 LOD 过渡面严格水密。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LazyVolumeEval {
    /// 活动盒外的宏观表面细节带厚度（体素，如 `24.0 = 12.0m`）。
    pub surface_band_voxels: f32,
    /// 与 L0 区块对齐的玩家 3D 活动盒体素半开范围 `[min_v, max_excl_v)`（`None` 表示仅表面带）。
    pub active_box_voxels: Option<([i128; 3], [i128; 3])>,
}

/// 自然曲面构网所需的单侧 Halo 宽度（与 2 格自然 Halo 契约一致）。
pub const FIELD_HALO: usize = 2;
/// 含双侧 2 格自然 Halo 的采样场边长（`32 + 2 * 2 = 36`）。
pub const FIELD_EDGE: usize = CHUNK_EDGE_USIZE + 2 * FIELD_HALO;
/// 采样场单层切片格点数（`36 * 36`）。
pub const FIELD_EDGE2: usize = FIELD_EDGE * FIELD_EDGE;
/// 采样场总格点数（`36³`）。
pub const FIELD_VOLUME: usize = FIELD_EDGE * FIELD_EDGE * FIELD_EDGE;

/// 程序化海平面以下水体使用的默认液体槽位 ID。
pub const WATER_ID: LiquidId = LiquidId(1);

const COARSE_STEP: usize = 4;
const COARSE_EDGE: usize = CHUNK_EDGE_USIZE / COARSE_STEP + 1; // 9
const LOD_CAVE_EDGE: usize = FIELD_EDGE / COARSE_STEP + 1; // 10
const LOD_CAVE_VOLUME: usize = LOD_CAVE_EDGE * LOD_CAVE_EDGE * LOD_CAVE_EDGE; // 1000

/// 地形生成所需的紧凑自然材质编号表（初始化期一次性解析，热路径零查找开销）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TerrainPalette {
    pub grass: NaturalId,
    pub soil: NaturalId,
    pub rock: NaturalId,
    pub sand: NaturalId,
    pub snow: NaturalId,
    pub glow_crystal: NaturalId,
    pub magma: NaturalId,
}

impl TerrainPalette {
    /// 与内置 `core` 内容包槽位一致的默认自然材质表。
    pub const CORE_DEFAULT: Self = Self {
        grass: NaturalId(1),
        soil: NaturalId(2),
        rock: NaturalId(3),
        sand: NaturalId(4),
        snow: NaturalId(8),
        glow_crystal: NaturalId(6),
        magma: NaturalId(7),
    };
}

impl Default for TerrainPalette {
    fn default() -> Self {
        Self::CORE_DEFAULT
    }
}

#[derive(Debug, Clone, Copy)]
struct TerrainNz {
    grass: NonZeroU16,
    soil: NonZeroU16,
    rock: NonZeroU16,
    sand: NonZeroU16,
    snow: NonZeroU16,
    glow_crystal: NonZeroU16,
    magma: NonZeroU16,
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
            snow: nz("snow", palette.snow)?,
            glow_crystal: nz("glow_crystal", palette.glow_crystal)?,
            magma: nz("magma", palette.magma)?,
        })
    }
}

/// 支持超过 16 种材质且与遍历顺序无关的确定性材质计票器（供硬方块粗层多数投票使用）。
#[derive(Default)]
pub struct MaterialVoteCounter {
    inline: [(u16, u32); 16],
    inline_len: usize,
    overflow: Vec<(u16, u32)>,
}

impl MaterialVoteCounter {
    #[inline]
    pub fn clear(&mut self) {
        self.inline_len = 0;
        self.overflow.clear();
    }

    #[inline]
    pub fn add_weighted(&mut self, id: u16, weight: u32) {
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
    pub fn add(&mut self, id: u16) {
        self.add_weighted(id, 1);
    }

    #[inline]
    #[must_use]
    pub fn majority_id(&self) -> u16 {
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

/// 基础地形生成参数。
///
/// `base_height`、`sea_level` 与 `relief` 仅作用于 [`TerrainPreset::ClassicHills`]；
/// 其余真 3D 预设采用固定几何配方，仅由 `seed`、`preset` 与 `caves` 驱动。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TerrainConfig {
    pub seed: u64,
    pub preset: TerrainPreset,
    pub base_height: i64,
    pub sea_level: i64,
    pub relief: f32,
    pub caves: bool,
}

impl TerrainConfig {
    /// 按指定种子与地形预设构造默认参数。
    #[must_use]
    pub fn with_preset(seed: u64, preset: TerrainPreset) -> Self {
        Self {
            seed,
            preset,
            ..Self::default()
        }
    }
}

impl Default for TerrainConfig {
    fn default() -> Self {
        Self {
            seed: 0x5645_5244_414E_5431,
            preset: TerrainPreset::ClassicHills,
            base_height: 6,
            sea_level: 0,
            relief: 20.0,
            caves: true,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct HeightGridMeta {
    halo_ox: i128,
    halo_oz: i128,
    shift: u8,
}

/// 可跨 Chunk 复用的地形生成工作缓冲（热路径零重复堆分配）。
#[derive(Debug)]
pub struct WorldgenScratch {
    heights: [f32; FIELD_EDGE2],
    inv_normals: [f32; FIELD_EDGE2],
    grad_x: [f32; FIELD_EDGE2],
    grad_z: [f32; FIELD_EDGE2],
    cave_coarse: [f32; LOD_CAVE_VOLUME],
    /// L0/L1 对齐 4 格洞穴缓存（供 36³ 边带填充与粗边二分复用，按需扩容）。
    cave_l0_grid: Vec<f32>,
    /// 最近一次 `fill_lod_halo_into` 计算的 36×36 高度列网格元信息（供 `ProceduralL0Sampler` 复用）。
    height_grid_meta: Option<HeightGridMeta>,
    /// 最近一次 `fill_lod_halo_*` 计算的 4 格对齐 L0 洞穴缓存元信息（供 `ProceduralL0Sampler` 复用）。
    cave_grid_meta: Option<CaveGridMeta>,
}

impl Default for WorldgenScratch {
    fn default() -> Self {
        Self {
            heights: [0.0; FIELD_EDGE2],
            inv_normals: [1.0; FIELD_EDGE2],
            grad_x: [0.0; FIELD_EDGE2],
            grad_z: [0.0; FIELD_EDGE2],
            cave_coarse: [-16.0; LOD_CAVE_VOLUME],
            cave_l0_grid: Vec::new(),
            height_grid_meta: None,
            cave_grid_meta: None,
        }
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

impl TerrainGenerator {
    #[must_use]
    pub fn new(config: TerrainConfig) -> Self {
        Self::with_palette(config, TerrainPalette::default())
            .expect("默认内置 core 地形自然材质槽位均非零")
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
    #[must_use]
    pub const fn rock_sample(&self) -> VoxelSample {
        rock_sample(self.palette.rock)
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
