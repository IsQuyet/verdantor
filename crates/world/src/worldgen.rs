mod macro_shell;
mod noise;
mod sampling;

#[cfg(test)]
mod tests;

use std::num::NonZeroU16;

use mesher::FIELD_EDGE;
use voxel::{CHUNK_EDGE_USIZE, LiquidId, NaturalId, NaturalSample, VoxelSample};

pub use self::macro_shell::{DEFAULT_CAVE_MOUTH_DEPTH_VOXELS, MacroShellClass, TerrainFieldMode};
use self::noise::HEIGHT_OCTAVES;
pub(crate) use self::sampling::ProceduralL0Sampler;
use crate::content::ContentRegistry;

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
