//! 在冻结自然场中按空间坐标读取密度与解析梯度。

use std::fmt;

use space::{ChunkKey, Frame, LocalVoxel, SpaceError, WorldPos, floor_to_i32};
use voxel::{InterpolationCell, Lookup, MissingSample, NaturalSample};

/// 自然场采样的输入或空间转换失败。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DensitySamplingError {
    /// 插值输入不满足体素插值合同。
    InvalidInput,
    /// 局部格超出整数范围或对应世界位置越界。
    Space(SpaceError),
}

impl fmt::Display for DensitySamplingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput => formatter.write_str("无效的自然场采样输入"),
            Self::Space(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for DensitySamplingError {}

impl From<SpaceError> for DensitySamplingError {
    fn from(error: SpaceError) -> Self {
        Self::Space(error)
    }
}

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
/// 位置非有限或超出 `i32` 局部格范围、所属格在世界范围外时返回空间错误；
/// 插值输入不符合体素合同则返回 [`DensitySamplingError::InvalidInput`]。
pub fn sample_density(
    frame: Frame,
    point: [f64; 3],
    lookup: impl FnMut(WorldPos) -> Lookup<NaturalSample>,
) -> Result<DensityResult, DensitySamplingError> {
    let voxel = floor_to_i32(point)?;
    let world = frame.to_world_voxel(LocalVoxel(voxel))?;
    let root = ChunkKey::containing(world);
    let relative = voxel::ChunkIndex::containing(world).coords().map(i32::from);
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
        .map_err(|_| DensitySamplingError::InvalidInput)?;
    Ok(DensityResult::Sampled { density, gradient })
}
