use mesh::{ChunkNeighborhood, NATURAL_HALO, NaturalMesh, RawNaturalMesh};
use space::CHUNK_LEVEL;
use voxel::{NaturalId, NaturalSample};
use world_state::SourceManifest;

use super::{
    AppearanceError, MaterialInfluence,
    mixtures::{MixtureBuilder, MixtureResult},
};

const KERNEL_WIDTH: usize = 4;
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "模块内固定的四采样核宽度可由 i32 表达"
)]
const RADIUS: i32 = (KERNEL_WIDTH / 2) as i32;
const EDGE: usize = (1 << CHUNK_LEVEL) + KERNEL_WIDTH;
const _: () = assert!(NATURAL_HALO as usize >= KERNEL_WIDTH / 2);

/// 任务线程复用的材料场与稀疏归并缓冲，不持有内容表或旧输出。
#[derive(Default)]
pub(crate) struct AppearanceScratch {
    grid: Vec<NaturalId>,
    decoded: Vec<NaturalSample>,
    combined: Vec<(NaturalId, f64)>,
}

impl AppearanceScratch {
    pub(crate) fn surface(
        &mut self,
        mesh: &NaturalMesh,
        max_heap_bytes: usize,
    ) -> Result<MixtureResult, AppearanceError> {
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(target: "verdantor::profiling", "render.material.fill", key = ?mesh.geometry().key(), max_heap_bytes).entered();
        let mut result = MixtureBuilder::new(max_heap_bytes);
        if mesh.geometry().vertices().is_empty() {
            return result.finish();
        }
        for (index, vertex) in mesh.geometry().vertices().iter().enumerate() {
            self.vertex(
                vertex.cell(),
                vertex.fraction(),
                u32::try_from(index).map_err(|_| AppearanceError::IndexLimit)?,
                &mut result,
            )?;
        }
        result.finish()
    }

    pub(crate) fn raw(
        mesh: &RawNaturalMesh,
        max_heap_bytes: usize,
    ) -> Result<MixtureResult, AppearanceError> {
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(target: "verdantor::profiling", "render.material.fill", key = ?mesh.geometry().key(), max_heap_bytes).entered();
        let mut result = MixtureBuilder::new(max_heap_bytes);
        for (vertex, &material) in mesh.materials().iter().enumerate() {
            if material.0 == 0 {
                return Err(AppearanceError::NoSupport {
                    vertex: u32::try_from(vertex).map_err(|_| AppearanceError::IndexLimit)?,
                });
            }
            result.push([MaterialInfluence {
                material,
                weight: 1.0,
            }])?;
        }
        result.finish()
    }

    pub(crate) fn prepare_surface(
        &mut self,
        input: &ChunkNeighborhood,
        mesh: &NaturalMesh,
        sources: &mut SourceManifest,
    ) -> Result<(), AppearanceError> {
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(target: "verdantor::profiling", "render.material.prepare", key = ?input.key()).entered();
        if mesh.geometry().vertices().is_empty() {
            return Ok(());
        }
        input
            .decode_natural(&mut self.decoded, sources)
            .map_err(AppearanceError::Sample)?;
        self.grid.clear();
        self.grid
            .extend(self.decoded.iter().map(|sample| sample.material()));
        Ok(())
    }

    fn vertex(
        &mut self,
        cell: [i32; 3],
        fraction: [f64; 3],
        vertex: u32,
        output: &mut MixtureBuilder,
    ) -> Result<(), AppearanceError> {
        if fraction
            .into_iter()
            .any(|value| !value.is_finite() || !(0.0..=1.0).contains(&value))
        {
            return Err(AppearanceError::InvalidFraction { vertex });
        }
        let weights = fraction.map(axis_weights);
        self.combined.clear();
        for (z, &wz) in weights[2].iter().enumerate() {
            for (y, &wy) in weights[1].iter().enumerate() {
                for (x, &wx) in weights[0].iter().enumerate() {
                    let weight = wx * wy * wz;
                    if weight == 0.0 {
                        continue;
                    }
                    let offsets = [x, y, z]
                        .map(|axis| i32::try_from(axis).map_err(|_| AppearanceError::IndexLimit));
                    let index = [
                        cell[0] - 1 + offsets[0]?,
                        cell[1] - 1 + offsets[1]?,
                        cell[2] - 1 + offsets[2]?,
                    ];
                    let material = self.material(index)?;
                    if material.0 != 0 {
                        self.combined.push((material, weight));
                    }
                }
            }
        }
        let total = self.combined.iter().map(|(_, weight)| weight).sum::<f64>();
        // 跨面单元至少有一个内部角点，其每轴核权重 >= 1/6，因此总支持严格为正。
        if total <= 0.0 {
            return Err(AppearanceError::NoSupport { vertex });
        }
        self.combined
            .sort_unstable_by_key(|(material, _)| material.0);
        output.push(
            self.combined
                .chunk_by(|a, b| a.0 == b.0)
                .map(|group| MaterialInfluence {
                    material: group[0].0,
                    weight: gpu_weight(group.iter().map(|(_, weight)| weight).sum::<f64>() / total),
                }),
        )
    }

    fn material(&self, index: [i32; 3]) -> Result<NaturalId, AppearanceError> {
        let coords = index.map(|value| {
            value
                .checked_add(RADIUS)
                .and_then(|value| usize::try_from(value).ok())
                .filter(|&value| value < EDGE)
        });
        let [Some(x), Some(y), Some(z)] = coords else {
            return Err(AppearanceError::OutsideStencil { index });
        };
        self.grid
            .get(x + EDGE * (y + EDGE * z))
            .copied()
            .ok_or(AppearanceError::OutsideStencil { index })
    }
}

// 三次 B 样条的四个权重以非负项表达。输入为单元分数坐标，
// 核在相邻单元复用同一世界采样，避免八角归一化在外部等值角点除零。
fn axis_weights(fraction: f64) -> [f64; KERNEL_WIDTH] {
    let inverse = 1.0 - fraction;
    [
        inverse.powi(3) / 6.0,
        (1.0 + 3.0 * inverse + 3.0 * inverse.powi(2) * fraction) / 6.0,
        (1.0 + 3.0 * fraction + 3.0 * fraction.powi(2) * inverse) / 6.0,
        fraction.powi(3) / 6.0,
    ]
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "归一化非负权重进入 GPU f32 表示，不截取材料集合"
)]
fn gpu_weight(weight: f64) -> f32 {
    weight as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MaterialMixtures;

    fn field(offset: [i32; 3], classify: impl Fn([i32; 3]) -> u16) -> AppearanceScratch {
        let mut grid = Vec::new();
        let end = (1_i32 << CHUNK_LEVEL) + RADIUS;
        for z in -RADIUS..end {
            for y in -RADIUS..end {
                for x in -RADIUS..end {
                    grid.push(NaturalId(classify([
                        x + offset[0],
                        y + offset[1],
                        z + offset[2],
                    ])));
                }
            }
        }
        AppearanceScratch {
            grid,
            decoded: Vec::new(),
            combined: Vec::new(),
        }
    }

    fn point(
        field: &mut AppearanceScratch,
        cell: [i32; 3],
        fraction: [f64; 3],
    ) -> MaterialMixtures {
        let mut output = MixtureBuilder::default();
        field.vertex(cell, fraction, 0, &mut output).unwrap();
        let MixtureResult::Complete(result) = output.finish().unwrap() else {
            panic!("无预算限制的测试点必须有完整分布");
        };
        result
    }

    // 核的全区间权重非负归一且两个单元角权重始终提供正支持。
    #[test]
    fn kernel_weights_are_normalized_nonnegative_and_support_both_cell_corners() {
        for step in 0..=4096 {
            let fraction = f64::from(step) / 4096.0;
            let weights = axis_weights(fraction);
            assert!(weights.into_iter().all(|weight| weight >= 0.0));
            assert!((weights.iter().sum::<f64>() - 1.0).abs() < 0.000_000_000_000_001);
            assert!(weights[1] >= 1.0 / 6.0 && weights[2] >= 1.0 / 6.0);
        }
        let left = axis_weights(1.0);
        let right = axis_weights(0.0);
        assert_eq!(
            left[1..]
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            right[..3]
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }

    // 外部等值角点仍有确定非空支持且不伪造空气材质。
    #[test]
    fn outer_isovalue_corner_retains_real_material_support() {
        let mut input = field([0; 3], |position| u16::from(position == [0; 3]));
        let weights = point(&mut input, [0; 3], [1.0; 3]);
        let influence = weights.vertex(0).unwrap();
        assert_eq!(influence.len(), 1);
        assert_eq!(influence[0].material(), NaturalId(1));
        assert_eq!(influence[0].weight().to_bits(), 1.0_f32.to_bits());
        assert!(weights.vertex(1).is_none());
    }

    // 跨单元及跨块复算的同一位置具有逐位相同的完整材料分布。
    #[test]
    fn material_distributions_are_bit_identical_across_cells_and_chunks() {
        let classify = |position: [i32; 3]| {
            if position[1] > 10 {
                0
            } else {
                1 + u16::try_from(position[0].rem_euclid(3)).unwrap()
            }
        };
        let mut left = field([0; 3], classify);
        let mut right = field([32, 0, 0], classify);
        let a = point(&mut left, [31, 10, 0], [1.0, 0.25, 0.75]);
        let b = point(&mut left, [32, 10, 0], [0.0, 0.25, 0.75]);
        let c = point(&mut right, [0, 10, 0], [0.0, 0.25, 0.75]);
        let encoded = |weights: &MaterialMixtures| {
            weights
                .vertex(0)
                .unwrap()
                .iter()
                .map(|item| (item.material(), item.weight().to_bits()))
                .collect::<Vec<_>>()
        };
        assert_eq!(encoded(&a), encoded(&b));
        assert_eq!(encoded(&a), encoded(&c));
    }

    // 四乘四乘四不同材料全部保留而不截取前几个。
    #[test]
    fn retains_all_sixty_four_materials_in_the_stencil() {
        let mut input = field([0; 3], |[x, y, z]| {
            if [x, y, z].into_iter().all(|axis| (-1..=2).contains(&axis)) {
                u16::try_from(1 + (x + 1) + 4 * (y + 1) + 16 * (z + 1)).unwrap()
            } else {
                0
            }
        });
        let result = point(&mut input, [0; 3], [0.5; 3]);
        let influences = result.vertex(0).unwrap();
        assert_eq!(influences.len(), 64);
        assert!(influences.iter().all(|item| item.weight() > 0.0));
        assert!((influences.iter().map(|item| item.weight()).sum::<f32>() - 1.0).abs() < 0.000_001);
        assert!(
            influences
                .windows(2)
                .all(|pair| pair[0].material().0 < pair[1].material().0)
        );
    }

    // 缺失支持或越出构造合同明确失败而不使用默认岩石。
    #[test]
    fn rejects_missing_support_invalid_fractions_and_outside_stencil_queries() {
        let mut empty = field([0; 3], |_| 0);
        let mut output = MixtureBuilder::default();
        assert_eq!(
            empty.vertex([0; 3], [0.5; 3], 3, &mut output),
            Err(AppearanceError::NoSupport { vertex: 3 })
        );
        assert_eq!(
            empty.vertex([0; 3], [f64::NAN; 3], 4, &mut output),
            Err(AppearanceError::InvalidFraction { vertex: 4 })
        );
        assert_eq!(
            empty.material([-3, 0, 0]),
            Err(AppearanceError::OutsideStencil { index: [-3, 0, 0] })
        );
    }
}
