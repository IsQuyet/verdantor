use glam::DVec3;
use query::{Query, TerrainChunk};
use space::{ChunkKey, Frame};

use crate::{MoveError, resolve};

/// 胶囊、运动和支撑规则的参数。长度均为 L0 格。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Config {
    /// 胶囊中央线段半长，允许为零（球体）。
    pub half_segment: f64,
    /// 胶囊半球的正半径。
    pub radius: f64,
    /// 保持在接触表面外侧的间隙，小于半径。
    pub clearance: f64,
    /// 允许跨越的台阶高度，零表示关闭。
    pub step_height: f64,
    /// 有支撑时允许向下贴地的最大距离，零表示关闭。
    pub snap_distance: f64,
    /// 可行走坡度的最大弧度，取值为 `0..π/2`。
    pub max_slope: f64,
}

/// 本次移动的完整结果。未完成或起点相交时调用者保留原位置。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MoveOutcome {
    /// 已确定位置与当前地面的支撑状态。
    Resolved {
        /// 查询参考系内的胶囊中心，单位为 L0 格。
        center: [f64; 3],
        /// 可行走支撑面的单位法线；空中或只有陡坡接触时为空。
        ground_normal: Option<[f64; 3]>,
    },
    /// 地形视图缺少完成本次求解所需的区块。
    NotReady {
        /// 缺少的几何归属。
        key: ChunkKey,
    },
    /// 几何求解从已相交状态开始，需由调用者处理重新放置。
    InitiallyIntersecting,
}

/// 以单一冻结地形视图求解平移的竖直胶囊。输入、速度积分与发布由调用者处理。
#[derive(Debug, Clone, Copy)]
pub struct Controller {
    pub(crate) config: Config,
    pub(crate) min_ground_y: f64,
}

impl Controller {
    /// 验证胶囊和运动配置。
    ///
    /// # Errors
    ///
    /// 非有限值或越出各字段规定的范围时返回错误。
    pub fn new(config: Config) -> Result<Self, MoveError> {
        if !config.half_segment.is_finite()
            || config.half_segment < 0.0
            || !config.radius.is_finite()
            || config.radius <= 0.0
            || !config.clearance.is_finite()
            || config.clearance <= 0.0
            || config.clearance >= config.radius
            || !config.step_height.is_finite()
            || config.step_height < 0.0
            || !config.snap_distance.is_finite()
            || config.snap_distance < 0.0
            || !(0.0..std::f64::consts::FRAC_PI_2).contains(&config.max_slope)
        {
            return Err(MoveError::InvalidConfig);
        }
        Ok(Self {
            config,
            min_ground_y: config.max_slope.cos(),
        })
    }

    /// 在指定参考系中求解期望位移。每次探测从同一份冻结地形读取。
    ///
    /// 斜坡和接触决定滑动方向；有支撑时可尝试台阶和短距离下贴。显式向上的
    /// 位移不触发跨阶或贴地。求解不发布部分结果，也不会改变地形或触发 I/O。
    ///
    /// # Errors
    ///
    /// 非有限位置和位移、不可表示的坐标或无法完成的地形查询返回错误。
    pub fn translate<'a>(
        &self,
        frame: Frame,
        center: [f64; 3],
        displacement: [f64; 3],
        lookup: impl FnMut(ChunkKey) -> Option<&'a TerrainChunk>,
    ) -> Result<MoveOutcome, MoveError> {
        self.translate_with_ceiling(frame, center, displacement, lookup)
            .map(|(outcome, _)| outcome)
    }

    pub(crate) fn translate_with_ceiling<'a>(
        &self,
        frame: Frame,
        center: [f64; 3],
        displacement: [f64; 3],
        mut lookup: impl FnMut(ChunkKey) -> Option<&'a TerrainChunk>,
    ) -> Result<(MoveOutcome, bool), MoveError> {
        let center = DVec3::from_array(center);
        let displacement = DVec3::from_array(displacement);
        if !center.is_finite() || !displacement.length_squared().is_finite() {
            return Err(MoveError::InvalidMotion);
        }
        resolve::translate(*self, center, displacement, |origin, delta| {
            self.sweep(frame, origin, delta)?.execute(&mut lookup)
        })
    }

    pub(crate) fn support_probe(self) -> f64 {
        // 斜面上的垂直间隙大于法线间隙，以允许的最陡坡度确定探测长度。
        2.0 * (self.config.clearance / self.min_ground_y)
    }

    pub(crate) fn sweep(
        &self,
        frame: Frame,
        origin: DVec3,
        displacement: DVec3,
    ) -> Result<Query, query::QueryError> {
        Query::sweep_capsule(
            frame,
            origin.to_array(),
            displacement.to_array(),
            self.config.half_segment,
            self.config.radius,
        )
    }
}
