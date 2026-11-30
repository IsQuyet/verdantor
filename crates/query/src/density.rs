use space::{ChunkKey, Frame, LocalVoxel, WorldPos};
use voxel::{ChunkIndex, InterpolationCell, Lookup, MissingSample, NaturalSample};

use crate::{QueryError, bounds};

/// 在冻结自然场中查询位置的结果。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DensityResult {
    /// 八个格心采样已经完整读取。
    Sampled {
        /// 三线性插值后的编码密度，表面阈值沿用 [`NaturalSample::SURFACE`]。
        density: f64,
        /// 沿 X/Y/Z 轴的解析梯度，单位为编码密度每 L0 格。
        gradient: [f64; 3],
    },
    /// 一个实际格心依赖尚未就绪，未返回部分求值结果。
    NotReady(MissingSample),
}

/// 在 `frame` 内以 L0 格为单位查询自然场的位置，值和梯度来自同一个三线性单元。
///
/// `lookup` 在整个调用中读取同一个冻结视图。格盒材料为空时仍按八个格心采样，
/// 世界边缘采用自然场已有的恒定延拓。点恰好位于格心分界面时，梯度取正轴一侧。
///
/// # Errors
///
/// 位置非有限，或所属格在参考系或世界范围外时返回错误。
pub fn sample_density(
    frame: Frame,
    point: [f64; 3],
    lookup: impl FnMut(WorldPos) -> Lookup<NaturalSample>,
) -> Result<DensityResult, QueryError> {
    let voxel = bounds::grid(point.into())?;
    let world = frame.to_world_voxel(LocalVoxel(voxel))?;
    let root = ChunkKey::containing(world);
    let relative = ChunkIndex::containing(world).coords().map(i32::from);
    // 先用整数确定合法格和 Chunk，剩余分数才参与格心换算。
    let centered =
        std::array::from_fn::<_, 3, _>(|axis| point[axis] - f64::from(voxel[axis]) - 0.5);
    let min = std::array::from_fn(|axis| relative[axis] - i32::from(centered[axis] < 0.0));
    let fraction = centered.map(|part| if part < 0.0 { part + 1.0 } else { part });
    let cell = match InterpolationCell::gather(root, min, lookup) {
        Ok(cell) => cell,
        Err(missing) => return Ok(DensityResult::NotReady(missing)),
    };
    let (density, gradient) = cell
        .density_and_gradient_at(fraction)
        .map_err(|_| QueryError::InvalidInput)?;
    Ok(DensityResult::Sampled { density, gradient })
}
