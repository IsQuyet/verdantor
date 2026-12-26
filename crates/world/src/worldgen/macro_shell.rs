use voxel::{CHUNK_EDGE, ChunkCoord, VoxelSample};

use super::{
    TerrainGenerator,
    noise::{CAVE_MAX_REL_Y, CAVE_MIN_REL_Y, HEIGHT_OCTAVES},
    water_sample,
};
use crate::{
    lod::LodCoord,
    lod_tree::{LodContentBounds, MIN_GEOM_ERROR_SCALE, NodeEval, RegionClass},
};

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
pub(super) fn cave_cap_for_mode(
    terrain_dist: f32,
    rel_y: f32,
    mode: TerrainFieldMode,
) -> Option<f32> {
    let roof_cap = (CAVE_MAX_REL_Y - rel_y).min(rel_y - CAVE_MIN_REL_Y);
    let cap = match mode {
        TerrainFieldMode::Full => roof_cap,
        TerrainFieldMode::MacroShell {
            cave_mouth_depth_voxels,
        } => roof_cap.min(f32::from(cave_mouth_depth_voxels) + terrain_dist),
    };
    if cap > -2.5 { Some(cap) } else { None }
}

impl TerrainGenerator {
    /// 采样指定 L0 体素处的真 3D 宏壳有符号距离（体素；`< 0` 表示位于宏壳实体内部，埋深为 `-sdf`；`> 0` 表示位于宏壳之外）。
    #[inline]
    #[must_use]
    pub fn eval_macro_shell_sdf_at(&self, wx: i64, wy: i64, wz: i64) -> f32 {
        let base_i = i128::from(self.config.base_height);
        let rel_y = (i128::from(wy) - base_i) as f32 + 0.5;
        let (rel_h, inv_norm) = self.eval_height_at_i128(i128::from(wx), i128::from(wz));
        (rel_y - rel_h) * inv_norm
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

    /// 尝试仅凭全局高度包络 O(1) 解析判定节点宏壳分类（无需 5×5 噪声求值与缓存驻留）。
    #[inline]
    #[must_use]
    pub(crate) fn try_classify_macro_shell_lod_node_analytic(
        &self,
        node: LodCoord,
    ) -> Option<MacroShellClass> {
        let Some((min_v, max_excl)) = lod_node_voxel_box(node) else {
            return Some(MacroShellClass::SurfaceBand);
        };
        let params = self.macro_shell_box_params(min_v, max_excl, true);
        self.try_classify_macro_shell_analytic(&params)
    }

    /// 在已排除 O(1) 解析早退后执行局部 5×5 宏壳高度包络与几何误差评估（供分类缓存未命中路径复用）。
    #[must_use]
    pub(crate) fn eval_macro_shell_lod_node_local(&self, node: LodCoord) -> (MacroShellClass, f32) {
        let Some((min_v, max_excl)) = lod_node_voxel_box(node) else {
            return (MacroShellClass::SurfaceBand, 1.0);
        };
        let params = self.macro_shell_box_params(min_v, max_excl, true);
        self.eval_macro_shell_local(&params)
    }

    /// 将已求得的消费方无关 [`MacroShellClass`] 与地表几何误差缩放按指定场求值域映射为 [`NodeEval`]（O(1)，零噪声）。
    #[inline]
    #[must_use]
    pub(crate) fn node_eval_for_lod_macro_shell(
        &self,
        node: LodCoord,
        shell: MacroShellClass,
        surface_error_scale: f32,
        mode: TerrainFieldMode,
    ) -> NodeEval {
        match shell {
            MacroShellClass::OutsideAir => NodeEval::from_class(RegionClass::AlwaysAir),
            MacroShellClass::OutsideWater => NodeEval::from_class(RegionClass::AlwaysWater),
            MacroShellClass::SurfaceBand => {
                NodeEval::with_error_scale(RegionClass::MaybeSurface, surface_error_scale)
            }
            MacroShellClass::DeepInterior { min_burial_voxels } => {
                let Some((min_v, max_excl)) = lod_node_voxel_box(node) else {
                    return NodeEval::from_class(RegionClass::MaybeSurface);
                };
                let class =
                    self.deep_interior_region_class(min_v, max_excl, min_burial_voxels, mode, true);
                NodeEval::from_class(class)
            }
        }
    }

    /// 按指定场求值域对任意 LOD 节点直接执行未缓存评估（包含 5×5 局部几何误差估测）。
    #[must_use]
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "供无缓存对照单测直接复用同一评估口径")
    )]
    pub(crate) fn evaluate_lod_node_in_mode(
        &self,
        node: LodCoord,
        mode: TerrainFieldMode,
    ) -> NodeEval {
        if let Some(shell) = self.try_classify_macro_shell_lod_node_analytic(node) {
            return self.node_eval_for_lod_macro_shell(node, shell, 1.0, mode);
        }
        let (shell, surface_error_scale) = self.eval_macro_shell_lod_node_local(node);
        self.node_eval_for_lod_macro_shell(node, shell, surface_error_scale, mode)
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
        let params = self.macro_shell_box_params(min_voxel, max_excl_voxel, include_halo);
        if let Some(shell) = self.try_classify_macro_shell_analytic(&params) {
            return shell;
        }
        self.classify_macro_shell_local(&params)
    }

    #[inline]
    fn macro_shell_box_params(
        &self,
        min_voxel: [i128; 3],
        max_excl_voxel: [i128; 3],
        include_halo: bool,
    ) -> MacroShellBoxParams {
        let ox = min_voxel[0].min(max_excl_voxel[0]);
        let oy = min_voxel[1].min(max_excl_voxel[1]);
        let oz = min_voxel[2].min(max_excl_voxel[2]);
        let x1 = min_voxel[0].max(max_excl_voxel[0]);
        let y1 = min_voxel[1].max(max_excl_voxel[1]);
        let z1 = min_voxel[2].max(max_excl_voxel[2]);

        let span_x = (x1 - ox).max(0);
        let span_y = (y1 - oy).max(0);
        let span_z = (z1 - oz).max(0);

        let max_span = span_x.max(span_y).max(span_z);
        let step = (max_span / i128::from(CHUNK_EDGE)).max(1);
        let (halo_neg, halo_pos) = if include_halo {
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

        MacroShellBoxParams {
            ox,
            oz,
            span_x,
            span_z,
            halo_neg,
            halo_pos,
            halo_min_y,
            halo_max_y,
            rel_min_y,
            rel_max_y,
            sea_i,
            step_voxels: step as f32,
        }
    }

    #[inline]
    fn try_classify_macro_shell_analytic(
        &self,
        params: &MacroShellBoxParams,
    ) -> Option<MacroShellClass> {
        // 1. O(1) 全局高空纯空天早退（相对 base_height 整数差值，避免大绝对高度 f32 舍入失精）。
        if params.rel_min_y >= self.max_relief + 2.5 * self.max_normalizer
            && params.halo_min_y >= params.sea_i
        {
            return Some(MacroShellClass::OutsideAir);
        }
        // 2. O(1) 全局极深内部早退：当全局最浅可能埋深已 >= 64 体素（32m）时免算 5×5 局部高度包络。
        let global_min_burial = (-self.max_relief - params.rel_max_y) / self.max_normalizer;
        if global_min_burial >= 64.0 {
            return Some(MacroShellClass::DeepInterior {
                min_burial_voxels: global_min_burial,
            });
        }
        None
    }

    fn classify_macro_shell_local(&self, params: &MacroShellBoxParams) -> MacroShellClass {
        self.eval_macro_shell_local(params).0
    }

    fn eval_macro_shell_local(&self, params: &MacroShellBoxParams) -> (MacroShellClass, f32) {
        let in_surface_y_band = params.rel_min_y < self.max_relief + 2.5 * self.max_normalizer
            && params.rel_max_y >= -self.max_relief;
        // 局部 5×5 宏观倍频 + 高频解析幅值包络，计算保守局部宏壳边界与仅基于真实采样高度的局部几何误差缩放。
        let (local_min_rel_h, local_max_rel_h, raw_min_h, raw_max_h, local_error_scale) = self
            .local_macro_height_bounds(
                params.ox - params.halo_neg,
                params.oz - params.halo_neg,
                params.span_x + params.halo_neg + params.halo_pos,
                params.span_z + params.halo_neg + params.halo_pos,
                params.step_voxels,
                in_surface_y_band,
            );

        // 严格位于宏壳外表面之外：全在海平面以上为纯空天，全在海平面以下为均匀纯水体。
        if params.rel_min_y >= local_max_rel_h + 2.5 * self.max_normalizer {
            if params.halo_min_y >= params.sea_i {
                return (MacroShellClass::OutsideAir, 1.0);
            }
            if params.halo_max_y <= params.sea_i {
                return (MacroShellClass::OutsideWater, 1.0);
            }
        }

        // 严格埋藏于宏壳实体内部：按最大法向归一化系数换算保守 3D 欧氏最小埋深（体素）。
        if params.rel_max_y < local_min_rel_h {
            let min_burial_voxels = (local_min_rel_h - params.rel_max_y) / self.max_normalizer;
            return (MacroShellClass::DeepInterior { min_burial_voxels }, 1.0);
        }

        // 海岸线与浅表洞口带仅按真实采样高度 [raw_min_h, raw_max_h] ± 2.5 体素判定，
        // 绝不用跨块级保守包络半带锁死误差，避免常规地表 L1..L4 退化为全 1.0。
        let sea_rel_y = (params.sea_i - i128::from(self.config.base_height)) as f32;
        let touches_coastline = params.halo_min_y <= params.sea_i + 3
            && params.halo_max_y >= params.sea_i - 3
            && raw_min_h <= sea_rel_y + 2.5
            && raw_max_h >= sea_rel_y - 2.5;
        let touches_shallow_cave_mouth = self.config.caves
            && params.step_voxels <= 4.0
            && params.rel_min_y <= CAVE_MAX_REL_Y + 2.5
            && params.rel_max_y >= CAVE_MIN_REL_Y - 2.5
            && raw_min_h <= CAVE_MAX_REL_Y + 2.5;
        let surface_error_scale = if touches_coastline || touches_shallow_cave_mouth {
            1.0
        } else {
            local_error_scale
        };

        (MacroShellClass::SurfaceBand, surface_error_scale)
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
            MacroShellClass::DeepInterior { min_burial_voxels } => self.deep_interior_region_class(
                min_voxel,
                max_excl_voxel,
                min_burial_voxels,
                mode,
                include_halo,
            ),
        }
    }

    #[inline]
    fn deep_interior_region_class(
        &self,
        min_voxel: [i128; 3],
        max_excl_voxel: [i128; 3],
        min_burial_voxels: f32,
        mode: TerrainFieldMode,
        include_halo: bool,
    ) -> RegionClass {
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

    fn local_macro_height_bounds(
        &self,
        x0: i128,
        z0: i128,
        total_span_x: i128,
        total_span_z: i128,
        step_voxels: f32,
        need_error_estimate: bool,
    ) -> (f32, f32, f32, f32, f32) {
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
        const GRID_EDGE: usize = 5;
        let hw_x = total_span_x as f32 / (2.0 * GRID_STEPS as f32) + 1.0;
        let hw_z = total_span_z as f32 / (2.0 * GRID_STEPS as f32) + 1.0;
        let macro_lip = macro_amp * (3.8 * (hw_x + hw_z) / macro_cell).min(1.5);
        let local_half_band = macro_lip + detail_amp_bound;
        let tight_bounds = local_half_band < self.max_relief;

        if tight_bounds || need_error_estimate {
            let mut grid = [0.0_f32; GRID_EDGE * GRID_EDGE];
            let mut s_min = f32::INFINITY;
            let mut s_max = f32::NEG_INFINITY;
            for iz in 0..=GRID_STEPS {
                let dz = (total_span_z * iz) / GRID_STEPS;
                let wz = (z0 + dz).clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
                for ix in 0..=GRID_STEPS {
                    let dx = (total_span_x * ix) / GRID_STEPS;
                    let wx = (x0 + dx).clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
                    let h0 = self.eval_height_octave_at(0, wx, wz);
                    grid[iz as usize * GRID_EDGE + ix as usize] = h0;
                    s_min = s_min.min(h0);
                    s_max = s_max.max(h0);
                }
            }
            let mut max_curvature_voxels = 0.0_f32;
            for iz in 0..GRID_EDGE {
                for ix in 0..GRID_EDGE {
                    let h = grid[iz * GRID_EDGE + ix];
                    if ix > 0 && ix + 1 < GRID_EDGE {
                        let mid_x = 0.5
                            * (grid[iz * GRID_EDGE + (ix - 1)] + grid[iz * GRID_EDGE + (ix + 1)]);
                        max_curvature_voxels = max_curvature_voxels.max((h - mid_x).abs());
                    }
                    if iz > 0 && iz + 1 < GRID_EDGE {
                        let mid_z = 0.5
                            * (grid[(iz - 1) * GRID_EDGE + ix] + grid[(iz + 1) * GRID_EDGE + ix]);
                        max_curvature_voxels = max_curvature_voxels.max((h - mid_z).abs());
                    }
                    if ix > 0 && ix + 1 < GRID_EDGE && iz > 0 && iz + 1 < GRID_EDGE {
                        let mid_diag_a = 0.5
                            * (grid[(iz - 1) * GRID_EDGE + (ix - 1)]
                                + grid[(iz + 1) * GRID_EDGE + (ix + 1)]);
                        let mid_diag_b = 0.5
                            * (grid[(iz - 1) * GRID_EDGE + (ix + 1)]
                                + grid[(iz + 1) * GRID_EDGE + (ix - 1)]);
                        max_curvature_voxels = max_curvature_voxels
                            .max((h - mid_diag_a).abs())
                            .max((h - mid_diag_b).abs());
                    }
                }
            }
            let slope_span = (s_max - s_min).max(0.0);
            let geom_err_voxels =
                max_curvature_voxels + 0.04 * detail_amp_bound + 0.04 * slope_span;
            let ratio = geom_err_voxels / step_voxels.max(1.0);
            let t = (ratio / 2.6).clamp(0.0, 1.0);
            let error_scale = MIN_GEOM_ERROR_SCALE + (1.0 - MIN_GEOM_ERROR_SCALE) * t;
            let (bound_min, bound_max) = if tight_bounds {
                (
                    (s_min - local_half_band).max(-self.max_relief),
                    (s_max + local_half_band).min(self.max_relief),
                )
            } else {
                (-self.max_relief, self.max_relief)
            };
            (bound_min, bound_max, s_min, s_max, error_scale)
        } else {
            (
                -self.max_relief,
                self.max_relief,
                -self.max_relief,
                self.max_relief,
                1.0,
            )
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

    pub(super) fn coarse_uniform_chunk(&self, oy: i64) -> Option<VoxelSample> {
        let max_incl = oy.checked_add(i64::from(CHUNK_EDGE) - 1)?;
        self.coarse_uniform_y_range(oy, max_incl)
    }
}

struct MacroShellBoxParams {
    ox: i128,
    oz: i128,
    span_x: i128,
    span_z: i128,
    halo_neg: i128,
    halo_pos: i128,
    halo_min_y: i128,
    halo_max_y: i128,
    rel_min_y: f32,
    rel_max_y: f32,
    sea_i: i128,
    step_voxels: f32,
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
