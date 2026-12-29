use voxel::{CHUNK_EDGE, ChunkCoord, LodCoord, RegionClass, VOXEL_SIZE_METERS, VoxelSample};

use super::{
    ProceduralL0Sampler, TerrainGenerator, TerrainPreset,
    noise::{CAVE_MAX_REL_Y, CAVE_MIN_REL_Y, HEIGHT_OCTAVES},
    presets::{
        classify_preset_3d_local, preset_3d_bounds, preset_3d_coarse_uniform_y_range,
        try_classify_preset_3d_analytic,
    },
    water_sample,
};

impl TerrainGenerator {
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
        self.non_uniform_y_bounds_m_with_detail(true, 0.0)
    }

    /// 返回宏观地形外包络（仅地表与海面，不含纯地下洞穴下探带）的解析世界垂直包围区间（米）。
    ///
    /// 保持单调包含性质：宏观下界 `>= non_uniform_y_bounds_m().0`，上界与 `non_uniform_y_bounds_m().1` 一致。
    #[must_use]
    pub fn macro_non_uniform_y_bounds_m(&self) -> (f32, f32) {
        self.macro_non_uniform_y_bounds_m_with_band(0.0)
    }

    /// 返回含视觉表面细节带余量 `band_voxels`（体素）的宏观地形外包络垂直包围区间（米），
    /// 并严格与 [`Self::non_uniform_y_bounds_m`] 取交集钳制，消除极端 `base_height` 下 1 ULP 越界。
    #[must_use]
    pub fn macro_non_uniform_y_bounds_m_with_band(&self, band_voxels: f32) -> (f32, f32) {
        let (full_min_m, full_max_m) = self.non_uniform_y_bounds_m_with_detail(true, 0.0);
        let (macro_min_m, _) = self.non_uniform_y_bounds_m_with_detail(false, band_voxels);
        let clamped_min = macro_min_m.max(full_min_m).min(full_max_m);
        let mut clamped_max = full_max_m;
        if clamped_min.is_finite() && clamped_max.is_finite() && clamped_max <= clamped_min {
            clamped_max = clamped_min.next_up();
        }
        (clamped_min, clamped_max)
    }

    fn non_uniform_y_bounds_m_with_detail(
        &self,
        include_detail: bool,
        band_voxels: f32,
    ) -> (f32, f32) {
        if self.config.preset != TerrainPreset::ClassicHills {
            let bounds = preset_3d_bounds(self.config.preset, self.config.caves);
            let band_pad = if include_detail {
                0.0
            } else {
                f64::from(band_voxels.max(0.0).ceil()) * 4.0 + 16.0
            };
            let min_v = if include_detail {
                bounds.full_min_y as f64
            } else {
                bounds.macro_min_y as f64 - band_pad
            };
            let max_v = if include_detail {
                bounds.full_max_y as f64
            } else {
                bounds.macro_max_y as f64
            };
            let voxel_m = f64::from(VOXEL_SIZE_METERS);
            let min_m = round_f64_down_to_f32(min_v * voxel_m);
            let mut max_m = round_f64_up_to_f32(max_v * voxel_m);
            if min_m.is_finite() && max_m.is_finite() && max_m <= min_m {
                max_m = min_m.next_up();
            }
            return (min_m, max_m);
        }
        let base = self.config.base_height as f64;
        let sea = self.config.sea_level as f64;
        let max_relief = f64::from(self.max_relief);
        let max_norm = f64::from(self.max_normalizer);
        let burial_margin = if include_detail {
            4.0
        } else {
            f64::from(band_voxels.max(0.0)) + 4.0
        };
        let surface_min_v = base - max_relief - burial_margin * max_norm;
        let min_v = if include_detail && self.config.caves {
            surface_min_v.min(base + f64::from(CAVE_MIN_REL_Y) - 4.0)
        } else {
            surface_min_v
        };
        let surface_max_v = base + max_relief + 2.5 * max_norm;
        let max_v = surface_max_v.max(sea + 1.0);
        let voxel_m = f64::from(VOXEL_SIZE_METERS);
        let min_m = round_f64_down_to_f32(min_v * voxel_m);
        let mut max_m = round_f64_up_to_f32(max_v * voxel_m);
        if min_m.is_finite() && max_m.is_finite() && max_m <= min_m {
            max_m = min_m.next_up();
        }
        (min_m, max_m)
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

    /// 直接按精确整数体素坐标对任意 LOD 节点执行保守单态/表面分类（含构网 Halo 边带）。
    #[must_use]
    pub fn classify_lod_node(&self, node: LodCoord) -> RegionClass {
        let Some((min_v, max_excl)) = lod_node_voxel_box(node) else {
            return RegionClass::MaybeSurface;
        };
        self.classify_voxel_box(min_v, max_excl)
    }

    /// 尝试仅凭全局高度包络 O(1) 解析判定节点分类（无需 5×5 噪声求值与缓存驻留）。
    #[inline]
    #[must_use]
    pub fn try_classify_lod_node_analytic(&self, node: LodCoord) -> Option<RegionClass> {
        let Some((min_v, max_excl)) = lod_node_voxel_box(node) else {
            return Some(RegionClass::MaybeSurface);
        };
        let params = self.region_box_params_with_detail(min_v, max_excl, true, true, 0.0);
        self.try_classify_analytic(&params)
    }

    /// 在已排除 O(1) 解析早退后执行局部 5×5 高度包络分类（供分类缓存未命中路径复用）。
    #[must_use]
    pub fn classify_lod_node_local(&self, node: LodCoord) -> RegionClass {
        let Some((min_v, max_excl)) = lod_node_voxel_box(node) else {
            return RegionClass::MaybeSurface;
        };
        let params = self.region_box_params_with_detail(min_v, max_excl, true, true, 0.0);
        self.classify_local(&params)
    }

    /// 直接按精确整数体素坐标对任意 LOD 节点执行宏观地形外包络分类（含构网 Halo 边带，忽略地下洞穴带）。
    ///
    /// 满足单调包含不变量：若本方法返回 `AlwaysAir` / `AlwaysWater` / `MaybeSurface`，
    /// 则 [`Self::classify_lod_node`] 必返回完全一致的结果；仅 `AlwaysSolid` 节点内部可能因洞穴变为 `MaybeSurface`。
    #[must_use]
    pub fn classify_macro_lod_node(&self, node: LodCoord) -> RegionClass {
        self.classify_macro_lod_node_with_band(node, 0.0)
    }

    /// 尝试仅凭宏观高度包络 O(1) 解析判定节点分类（忽略地下洞穴带，无需 5×5 噪声求值与缓存驻留）。
    #[inline]
    #[must_use]
    pub fn try_classify_macro_lod_node_analytic(&self, node: LodCoord) -> Option<RegionClass> {
        self.try_classify_macro_lod_node_analytic_with_band(node, 0.0)
    }

    /// 在已排除 O(1) 解析早退后执行局部 5×5 宏观高度包络分类（忽略地下洞穴带，供分类缓存未命中路径复用）。
    #[must_use]
    pub fn classify_macro_lod_node_local(&self, node: LodCoord) -> RegionClass {
        self.classify_macro_lod_node_local_with_band(node, 0.0)
    }

    /// 直接按精确整数体素坐标对任意 LOD 节点执行带表面细节带余量 `band_voxels` 的宏观外包络分类。
    ///
    /// 当返回 `RegionClass::AlwaysSolid` 时，保证节点及构网 Halo 内全部体素埋深 `>= band_voxels + 4.0`（即 `band_cap <= -4.0`），
    /// 在 `LazyVolumeEval { surface_band_voxels: band_voxels, active_box_voxels: None }` 下数学上保证全节点均为均匀实心岩。
    #[must_use]
    pub fn classify_macro_lod_node_with_band(
        &self,
        node: LodCoord,
        band_voxels: f32,
    ) -> RegionClass {
        let Some((min_v, max_excl)) = lod_node_voxel_box(node) else {
            return RegionClass::MaybeSurface;
        };
        self.classify_voxel_box_with_detail(min_v, max_excl, true, false, band_voxels)
    }

    /// 尝试仅凭带表面带余量 `band_voxels` 的宏观高度包络 O(1) 解析判定节点分类。
    #[inline]
    #[must_use]
    pub fn try_classify_macro_lod_node_analytic_with_band(
        &self,
        node: LodCoord,
        band_voxels: f32,
    ) -> Option<RegionClass> {
        let Some((min_v, max_excl)) = lod_node_voxel_box(node) else {
            return Some(RegionClass::MaybeSurface);
        };
        let params = self.region_box_params_with_detail(min_v, max_excl, true, false, band_voxels);
        self.try_classify_analytic(&params)
    }

    /// 在已排除 O(1) 解析早退后执行带表面带余量 `band_voxels` 的局部 5×5 宏观高度包络分类。
    #[must_use]
    pub fn classify_macro_lod_node_local_with_band(
        &self,
        node: LodCoord,
        band_voxels: f32,
    ) -> RegionClass {
        let Some((min_v, max_excl)) = lod_node_voxel_box(node) else {
            return RegionClass::MaybeSurface;
        };
        let params = self.region_box_params_with_detail(min_v, max_excl, true, false, band_voxels);
        self.classify_local(&params)
    }

    /// 直接按精确整数体素半开包围盒 `[min_voxel, max_excl_voxel)` 执行保守单态/表面分类（含构网 Halo 边带）。
    #[must_use]
    pub fn classify_voxel_box(
        &self,
        min_voxel: [i128; 3],
        max_excl_voxel: [i128; 3],
    ) -> RegionClass {
        self.classify_voxel_box_opt_halo(min_voxel, max_excl_voxel, true)
    }

    #[must_use]
    fn classify_voxel_box_opt_halo(
        &self,
        min_voxel: [i128; 3],
        max_excl_voxel: [i128; 3],
        include_halo: bool,
    ) -> RegionClass {
        self.classify_voxel_box_with_detail(min_voxel, max_excl_voxel, include_halo, true, 0.0)
    }

    #[must_use]
    fn classify_voxel_box_with_detail(
        &self,
        min_voxel: [i128; 3],
        max_excl_voxel: [i128; 3],
        include_halo: bool,
        include_detail: bool,
        band_voxels: f32,
    ) -> RegionClass {
        let params = self.region_box_params_with_detail(
            min_voxel,
            max_excl_voxel,
            include_halo,
            include_detail,
            band_voxels,
        );
        if let Some(class) = self.try_classify_analytic(&params) {
            return class;
        }
        self.classify_local(&params)
    }

    #[inline]
    fn region_box_params_with_detail(
        &self,
        min_voxel: [i128; 3],
        max_excl_voxel: [i128; 3],
        include_halo: bool,
        include_detail: bool,
        band_voxels: f32,
    ) -> RegionBoxParams {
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
        let in_cave_band = include_detail
            && self.config.caves
            && rel_max_y >= CAVE_MIN_REL_Y - 4.0
            && rel_min_y <= CAVE_MAX_REL_Y + 4.0;
        let burial_threshold = if include_detail {
            4.0
        } else {
            band_voxels.max(0.0) + 4.0
        };

        RegionBoxParams {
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
            in_cave_band,
            burial_threshold,
            include_detail,
            band_voxels,
        }
    }

    #[inline]
    fn try_classify_analytic(&self, params: &RegionBoxParams) -> Option<RegionClass> {
        if self.config.preset != TerrainPreset::ClassicHills {
            return try_classify_preset_3d_analytic(
                self.config.preset,
                self.config.caves,
                params.halo_min_y,
                params.halo_max_y,
                params.include_detail,
                params.band_voxels,
            );
        }
        // 1. O(1) 全局高空纯空天或纯深水早退（相对 base_height 整数差值，避免大绝对高度 f32 舍入失精）。
        if params.rel_min_y >= self.max_relief + 2.5 * self.max_normalizer {
            if params.halo_min_y >= params.sea_i {
                return Some(RegionClass::AlwaysAir);
            }
            if params.halo_max_y <= params.sea_i {
                return Some(RegionClass::AlwaysWater);
            }
        }
        // 2. O(1) 全局深地下早退：洞穴带内必为 MaybeSurface，洞穴带外埋深 >= burial_threshold 体素必为 AlwaysSolid。
        if params.rel_max_y < -self.max_relief {
            if params.in_cave_band {
                return Some(RegionClass::MaybeSurface);
            }
            let global_min_burial = (-self.max_relief - params.rel_max_y) / self.max_normalizer;
            if global_min_burial >= params.burial_threshold {
                return Some(RegionClass::AlwaysSolid);
            }
        }
        None
    }

    fn classify_local(&self, params: &RegionBoxParams) -> RegionClass {
        if self.config.preset != TerrainPreset::ClassicHills {
            let box_min = [
                params.ox - params.halo_neg,
                params.halo_min_y,
                params.oz - params.halo_neg,
            ];
            let box_max_incl = [
                params.ox + params.span_x + params.halo_pos,
                (params.halo_max_y - 1).max(params.halo_min_y),
                params.oz + params.span_z + params.halo_pos,
            ];
            return classify_preset_3d_local(
                self.config.preset,
                self.config.seed,
                self.config.caves,
                box_min,
                box_max_incl,
                params.include_detail,
                params.band_voxels,
            );
        }
        // 局部 5×5 宏观倍频 + 高频解析幅值包络，计算保守局部地表高度边界。
        let (local_min_rel_h, local_max_rel_h) = self.local_height_bounds(
            params.ox - params.halo_neg,
            params.oz - params.halo_neg,
            params.span_x + params.halo_neg + params.halo_pos,
            params.span_z + params.halo_neg + params.halo_pos,
        );
        self.classify_local_with_bounds(params, local_min_rel_h, local_max_rel_h)
    }

    #[inline]
    fn classify_local_with_bounds(
        &self,
        params: &RegionBoxParams,
        local_min_rel_h: f32,
        local_max_rel_h: f32,
    ) -> RegionClass {
        // 严格位于地表之上：全在海平面以上为纯空天，全在海平面以下为均匀纯水体。
        if params.rel_min_y >= local_max_rel_h + 2.5 * self.max_normalizer {
            if params.halo_min_y >= params.sea_i {
                return RegionClass::AlwaysAir;
            }
            if params.halo_max_y <= params.sea_i {
                return RegionClass::AlwaysWater;
            }
        }

        // 严格位于地表之下且不与洞穴带相交：埋深 >= burial_threshold 体素保证为均匀实心岩。
        if !params.in_cave_band && params.rel_max_y < local_min_rel_h {
            let min_burial_voxels = (local_min_rel_h - params.rel_max_y) / self.max_normalizer;
            if min_burial_voxels >= params.burial_threshold {
                return RegionClass::AlwaysSolid;
            }
        }

        RegionClass::MaybeSurface
    }

    fn local_height_bounds(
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

    /// 对任意 3D 世界空间包围盒 `[min_m, max_m)`（米）执行保守单态/表面分类。
    ///
    /// 当 `f32` 输入边界超出逐整数体素可精确分辨的范围（`|v_voxel| > 2^24`）时，保守退回 [`RegionClass::MaybeSurface`]，
    /// 避免大绝对坐标下因 `f32` 舍入丢失区块跨度而误剪混合地表。
    #[must_use]
    pub fn classify_region(&self, min_m: [f32; 3], max_m: [f32; 3]) -> RegionClass {
        let Some((min_v, max_excl)) = meters_box_to_exact_voxels(min_m, max_m) else {
            return RegionClass::MaybeSurface;
        };
        self.classify_voxel_box(min_v, max_excl)
    }

    /// 按权威程序化体素场计算垂直区块列 `(cx, cz)` 在未驻留区块区间 `[cy_lo, cy_hi_incl]`
    /// （跳过 `dirty_ys` 中已由 `VdbVolume` 覆写的区块）上的 16×16（1.0m 单元）天光遮挡位掩码。
    ///
    /// 基于通用 3D 区域分类与自顶向下 `MaybeSurface` 块 8/8 不透明单元探测，
    /// 不依赖单调 2D 高度图假设，同时保持与 `ChunkLightSummary::extract`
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
        let (min_bound_m, max_bound_m) = self.non_uniform_y_bounds_m();
        let eff_hi = if max_bound_m.is_finite() {
            let max_solid_v =
                (f64::from(max_bound_m) / f64::from(VOXEL_SIZE_METERS)).ceil() as i128;
            let proc_top_cy = max_solid_v
                .div_euclid(edge)
                .clamp(i128::from(i64::MIN), i128::from(i64::MAX))
                as i64;
            cy_hi_incl.map_or(proc_top_cy, |hi| hi.min(proc_top_cy))
        } else {
            let Some(hi) = cy_hi_incl else {
                return [0; 4];
            };
            hi
        };
        let scan_lo = if self.config.preset != TerrainPreset::ClassicHills
            && !preset_3d_bounds(self.config.preset, self.config.caves).below_min_is_solid
            && min_bound_m.is_finite()
        {
            let min_solid_v =
                (f64::from(min_bound_m) / f64::from(VOXEL_SIZE_METERS)).floor() as i128;
            let proc_bot_cy = (min_solid_v.div_euclid(edge) - 1)
                .clamp(i128::from(i64::MIN), i128::from(i64::MAX))
                as i64;
            cy_lo.max(proc_bot_cy)
        } else {
            cy_lo
        };
        if scan_lo > eff_hi {
            return [0; 4];
        }

        let dirty_sorted: Vec<i64> = if dirty_ys.is_empty() {
            Vec::new()
        } else {
            let mut v: Vec<i64> = dirty_ys
                .iter()
                .copied()
                .filter(|&cy| cy >= scan_lo && cy <= eff_hi)
                .collect();
            v.sort_unstable();
            v.dedup();
            v
        };

        let ox = i128::from(cx) * edge;
        let oz = i128::from(cz) * edge;

        // 1. 通用 3D 区间分类：先自底向上扫描未脏区块；ClassicHills 同列仅计算一次 5×5 局部高度包络，
        //    真 3D 预设走通用 3D Lipschitz 局部分类；遇 AlwaysSolid 立即 O(1) 返回 remaining_beam。
        let mut dirty_idx = 0_usize;
        let mut maybe_cys = Vec::new();
        let mut local_bounds: Option<(f32, f32)> = None;
        for cy in scan_lo..=eff_hi {
            if dirty_sorted.get(dirty_idx) == Some(&cy) {
                dirty_idx += 1;
                continue;
            }
            let oy = i128::from(cy) * edge;
            let params = self.region_box_params_with_detail(
                [ox, oy, oz],
                [ox + edge, oy + edge, oz + edge],
                false,
                true,
                0.0,
            );
            let class = if let Some(c) = self.try_classify_analytic(&params) {
                c
            } else if self.config.preset == TerrainPreset::ClassicHills {
                let (min_h, max_h) = *local_bounds
                    .get_or_insert_with(|| self.local_height_bounds(ox, oz, edge, edge));
                self.classify_local_with_bounds(&params, min_h, max_h)
            } else {
                self.classify_local(&params)
            };
            match class {
                RegionClass::AlwaysSolid => return remaining_beam,
                RegionClass::AlwaysAir | RegionClass::AlwaysWater => {}
                RegionClass::MaybeSurface => maybe_cys.push(cy),
            }
        }
        if maybe_cys.is_empty() {
            return [0; 4];
        }

        // 2. 按 (lz, lx) 列外循环 + MaybeSurface 块自顶向下内循环，保持 4 根高度列与洞穴格缓存高度局部性。
        let mut blocked = [0_u64; 4];
        let mut sampler = ProceduralL0Sampler::new(self);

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
                'col_cys: for &cy in maybe_cys.iter().rev() {
                    let oy = i128::from(cy) * edge;
                    for ly in (0..16_usize).rev() {
                        let wy0 = oy + (ly as i128) * 2;
                        let mut opaque = true;
                        'cell: for dz in 0..2_i128 {
                            for dy in 0..2_i128 {
                                for dx in 0..2_i128 {
                                    if !sampler
                                        .sample_natural(wx0 + dx, wy0 + dy, wz0 + dz)
                                        .is_inside()
                                    {
                                        opaque = false;
                                        break 'cell;
                                    }
                                }
                            }
                        }
                        if opaque {
                            blocked[word] |= mask;
                            break 'col_cys;
                        }
                    }
                }
            }
        }
        blocked
    }

    /// 无边带 O(1) 全局高度区间均匀单态快检：仅在 `[min_y, max_incl_y]` 保证全为纯空、纯水或深岩时返回确定性样本。
    #[inline]
    pub fn coarse_uniform_y_range(&self, min_y: i64, max_incl_y: i64) -> Option<VoxelSample> {
        if min_y > max_incl_y {
            return None;
        }
        if self.config.preset != TerrainPreset::ClassicHills {
            return preset_3d_coarse_uniform_y_range(
                self.config.preset,
                self.config.caves,
                self.rock_sample(),
                min_y,
                max_incl_y,
            );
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

struct RegionBoxParams {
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
    in_cave_band: bool,
    burial_threshold: f32,
    include_detail: bool,
    band_voxels: f32,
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

    let inv_voxel = 1.0_f32 / VOXEL_SIZE_METERS;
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
