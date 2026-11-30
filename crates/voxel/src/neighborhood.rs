use space::{ChunkKey, WorldPos};

use crate::{Lookup, MissingSample, NaturalSample, VoxelError};

/// 几何边带使用的自然采样，保留其实际读取的合法世界位置。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtendedSample {
    /// 读取到的自然采样。
    pub sample: NaturalSample,
    /// 恒定法向延拓实际依赖的合法采样身份。
    pub source: WorldPos,
}

/// 取得相对 Chunk 原点的格心采样，仅用于几何边带求值。
///
/// `index` 是采样索引，物理采样点为 `index + 0.5` 格。
/// 世界外的虚拟索引沿越界轴读取最近的合法边界采样，其余轴保持不变。
/// 此函数不提供世界外的体素身份，也不用于普通世界查询或编辑。
///
/// # Errors
///
/// 实际依赖的合法采样尚未驻留时返回其位置，不以边界延拓代替未知输入。
pub fn sample_extended(
    chunk: ChunkKey,
    index: [i32; 3],
    mut lookup: impl FnMut(WorldPos) -> Lookup<NaturalSample>,
) -> Result<ExtendedSample, MissingSample> {
    extend(chunk, index.map(i64::from), &mut lookup)
}

fn extend(
    chunk: ChunkKey,
    index: [i64; 3],
    lookup: &mut impl FnMut(WorldPos) -> Lookup<NaturalSample>,
) -> Result<ExtendedSample, MissingSample> {
    let origin = chunk.origin();
    let coords = std::array::from_fn(|axis| {
        let coord = i128::from(origin.coords[axis]) + i128::from(index[axis]);
        // 这是几何场定义的恒定延拓，不是非法世界查询的静默修正。
        i64::try_from(coord).unwrap_or_else(|_| {
            if coord.is_negative() {
                i64::MIN
            } else {
                i64::MAX
            }
        })
    });
    let source = WorldPos::new(origin.space, coords);
    match lookup(source) {
        Lookup::Known(sample) => Ok(ExtendedSample { sample, source }),
        Lookup::NotResident => Err(MissingSample { source }),
    }
}

/// 八个相邻格心组成的三线性插值单元。
///
/// 最小角为 `min_index + 0.5`，不是 `min_index` 格盒的最小角。
/// 角点顺序为 `dx + 2dy + 4dz`，实际依赖始终是合法世界采样。
#[derive(Debug, Clone)]
pub struct InterpolationCell {
    chunk: ChunkKey,
    min_index: [i32; 3],
    samples: [NaturalSample; 8],
    sources: [WorldPos; 8],
}

impl InterpolationCell {
    /// 装配完整单元，不因所属格的材料为零而跳过邻域读取。
    ///
    /// # Errors
    ///
    /// 任意一个实际依赖尚未驻留时返回缺失位置，不发布半个单元。
    pub fn gather(
        chunk: ChunkKey,
        min_index: [i32; 3],
        mut lookup: impl FnMut(WorldPos) -> Lookup<NaturalSample>,
    ) -> Result<Self, MissingSample> {
        let mut samples = [NaturalSample::AIR; 8];
        let mut sources = [chunk.origin(); 8];
        for (corner, (sample, source)) in samples.iter_mut().zip(&mut sources).enumerate() {
            let index = std::array::from_fn(|axis| {
                i64::from(min_index[axis]) + i64::from(corner & (1 << axis) != 0)
            });
            let extended = extend(chunk, index, &mut lookup)?;
            *sample = extended.sample;
            *source = extended.source;
        }
        Ok(Self {
            chunk,
            min_index,
            samples,
            sources,
        })
    }

    /// 八个可信角点采样。
    #[must_use]
    pub const fn samples(&self) -> &[NaturalSample; 8] {
        &self.samples
    }

    /// 实际依赖的合法采样，可含边界延拓产生的重复位置。
    #[must_use]
    pub const fn sources(&self) -> &[WorldPos; 8] {
        &self.sources
    }

    /// 相对归属 Chunk 的物理范围，单位为格，两个端点均包含。
    #[must_use]
    pub fn local_bounds(&self) -> [[f64; 3]; 2] {
        let min = self.min_index.map(|value| f64::from(value) + 0.5);
        [min, min.map(|value| value + 1.0)]
    }

    /// 完整插值单元是否跨过内外阈值，不以某个格盒的材料位判定。
    #[must_use]
    pub fn may_cross_surface(&self) -> bool {
        self.samples.iter().any(|sample| sample.is_inside())
            && self.samples.iter().any(|sample| !sample.is_inside())
    }

    /// 在单元归一化坐标内进行三线性插值。
    ///
    /// # Errors
    ///
    /// 坐标不在有限的 [0, 1] 闭区间内时返回错误，不夹取输入。
    pub fn density_at(&self, fraction: [f64; 3]) -> Result<f64, VoxelError> {
        self.density_and_gradient_at(fraction)
            .map(|(value, _)| value)
    }

    /// 计算同一个三线性标量及其 X/Y/Z 解析梯度，单位分别为编码密度及编码密度每格。
    ///
    /// 位于单元边界时，梯度为本单元一侧的导数。
    ///
    /// # Errors
    ///
    /// 坐标不在有限的 [0, 1] 闭区间内时返回错误。
    pub fn density_and_gradient_at(
        &self,
        fraction: [f64; 3],
    ) -> Result<(f64, [f64; 3]), VoxelError> {
        if fraction.iter().any(|value| !(0.0..=1.0).contains(value)) {
            return Err(VoxelError::InvalidInterpolation);
        }
        let mut value = 0.0;
        let mut gradient = [0.0; 3];
        for (corner, sample) in self.samples.iter().enumerate() {
            let high = |axis| corner & (1_usize << axis) != 0;
            let [x, y, z] = std::array::from_fn(|axis| {
                if high(axis) {
                    fraction[axis]
                } else {
                    1.0 - fraction[axis]
                }
            });
            let density = f64::from(sample.density());
            value += x * y * z * density;
            for (axis, other_weights) in [y * z, x * z, x * y].into_iter().enumerate() {
                let sign = if high(axis) { 1.0 } else { -1.0 };
                gradient[axis] += sign * other_weights * density;
            }
        }
        Ok((value, gradient))
    }

    /// 把跨面单元保守覆盖到与其相交的合法格盒。
    ///
    /// 每个单元覆盖每轴两格，允许多报，不能漏掉真实曲面交点。
    /// 世界外的虚拟格盒不作为世界身份返回。实际网格仍须裁剪到世界物理范围。
    pub fn candidate_voxels(&self) -> impl Iterator<Item = WorldPos> + '_ {
        let active = self.may_cross_surface();
        (0..8).filter_map(move |corner| {
            if !active {
                return None;
            }
            let origin = self.chunk.origin();
            let mut coords = origin.coords;
            for (axis, coord) in coords.iter_mut().enumerate() {
                let value = i128::from(*coord)
                    + i128::from(self.min_index[axis])
                    + i128::from(corner & (1 << axis) != 0);
                *coord = i64::try_from(value).ok()?;
            }
            Some(WorldPos::new(origin.space, coords))
        })
    }
}

#[cfg(test)]
mod tests {
    use space::{CHUNK_EDGE, CHUNK_EDGE_I32, SpaceId, WorldPos};

    use super::*;
    use crate::NaturalId;

    // 梯度来自同一三线性多项式，混合项使三个分量随其他轴的坐标变化。
    #[test]
    fn analytic_gradient_includes_mixed_density_terms() {
        let chunk = ChunkKey::containing(WorldPos::new(SpaceId(1), [0; 3]));
        let cell = InterpolationCell::gather(chunk, [0; 3], |pos| {
            let [x, y, z] = pos.coords.map(|axis| u8::try_from(axis).unwrap());
            let density = 64 + 48 * x + 16 * y + 8 * z + 32 * x * y * z;
            Lookup::Known(
                NaturalSample::new(
                    NaturalId(u16::from(density < NaturalSample::SURFACE)),
                    density,
                )
                .unwrap(),
            )
        })
        .unwrap();
        let fraction = [0.25, 0.5, 0.75];
        let (value, gradient) = cell.density_and_gradient_at(fraction).unwrap();
        assert_eq!(value.to_bits(), 93.0_f64.to_bits());
        assert_eq!(
            gradient.map(f64::to_bits),
            [60.0_f64, 22.0, 12.0].map(f64::to_bits)
        );
        assert_eq!(
            cell.density_at(fraction).unwrap().to_bits(),
            value.to_bits()
        );
    }

    // 解析平面在格心采样之间回到准确表面且覆盖零材料格。
    #[test]
    fn analytic_planes_recover_exact_surfaces_and_cover_zero_material_voxels() {
        let chunk = ChunkKey::containing(WorldPos::new(SpaceId(1), [0; 3]));
        for (height, low, high, fraction) in [(0.0_f64, 96, 160, 0.5), (0.25, 80, 144, 0.75)] {
            let cell = InterpolationCell::gather(chunk, [0, -1, 0], |pos| {
                let density = if pos.coords[1] < 0 { low } else { high };
                Lookup::Known(
                    NaturalSample::new(NaturalId(u16::from(density < 128)), density).unwrap(),
                )
            })
            .unwrap();
            // 格心端点与解析交点均可精确表示，逐位断言保留精确恢复要求。
            assert_eq!(
                cell.local_bounds().map(|point| point.map(f64::to_bits)),
                [[0.5_f64, -0.5, 0.5], [1.5_f64, 0.5, 1.5]].map(|point| point.map(f64::to_bits))
            );
            assert_eq!(
                cell.density_at([0.5, fraction, 0.5]).unwrap().to_bits(),
                128.0_f64.to_bits()
            );
            assert_eq!(
                (cell.local_bounds()[0][1] + fraction).to_bits(),
                height.to_bits()
            );
            assert!(cell.may_cross_surface());
            assert_eq!(cell.samples()[2].material(), NaturalId(0));
            assert!(cell.candidate_voxels().any(|pos| pos.coords == [0, 0, 0]));
        }
    }

    // 世界两端的多轴边带恒定延拓并保留合法依赖。
    #[test]
    fn multi_axis_world_edges_extend_constantly_and_preserve_valid_dependencies() {
        for edge in [i64::MIN, i64::MAX] {
            let position = WorldPos::new(SpaceId(7), [edge; 3]);
            let chunk = ChunkKey::containing(position);
            let offset = if edge == i64::MIN {
                [-2; 3]
            } else {
                [CHUNK_EDGE_I32 + 1; 3]
            };
            let sample = NaturalSample::new(NaturalId(0), 144).unwrap();
            let extended = sample_extended(chunk, offset, |source| {
                assert_eq!(source, position);
                Lookup::Known(sample)
            })
            .unwrap();
            assert_eq!(
                extended,
                ExtendedSample {
                    sample,
                    source: position
                }
            );
            let cell = InterpolationCell::gather(chunk, offset, |_| Lookup::Known(sample)).unwrap();
            assert_eq!(cell.sources(), &[position; 8]);
            assert!(!cell.may_cross_surface());
            assert_eq!(cell.candidate_voxels().count(), 0);
        }
    }

    // 合法但未驻留的邻居不被边界求值替代。
    #[test]
    fn valid_nonresident_neighbors_are_not_replaced_by_boundary_extension() {
        let chunk = ChunkKey::containing(WorldPos::new(SpaceId(0), [0; 3]));
        let missing = WorldPos::new(SpaceId(0), [CHUNK_EDGE, 0, 0]);
        let result = InterpolationCell::gather(chunk, [CHUNK_EDGE_I32 - 1, 0, 0], |pos| {
            if pos == missing {
                Lookup::NotResident
            } else {
                Lookup::Known(NaturalSample::AIR)
            }
        });
        assert_eq!(result.unwrap_err(), MissingSample { source: missing });
        let edge = ChunkKey::containing(WorldPos::new(SpaceId(0), [i64::MAX; 3]));
        assert!(sample_extended(edge, [CHUNK_EDGE_I32 + 1; 3], |_| Lookup::NotResident).is_err());
    }

    // 单元覆盖跨越归属边界且插值不接受非法参数。
    #[test]
    fn cells_cover_chunk_boundaries_and_reject_invalid_interpolation() {
        let chunk = ChunkKey::containing(WorldPos::new(SpaceId(0), [0; 3]));
        let cell = InterpolationCell::gather(chunk, [CHUNK_EDGE_I32 - 1, 0, 0], |pos| {
            Lookup::Known(NaturalSample::saturated(NaturalId(u16::from(
                pos.coords[0] == CHUNK_EDGE - 1,
            ))))
        })
        .unwrap();
        assert_eq!(
            cell.local_bounds()[1][0].to_bits(),
            (f64::from(CHUNK_EDGE_I32) + 0.5).to_bits()
        );
        assert!(
            cell.candidate_voxels()
                .any(|pos| pos.coords[0] == CHUNK_EDGE)
        );
        for value in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
            assert_eq!(
                cell.density_at([value, 0.0, 0.0]),
                Err(VoxelError::InvalidInterpolation)
            );
        }
    }
}
