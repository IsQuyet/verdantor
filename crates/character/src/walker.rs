use std::time::Duration;

use glam::DVec3;
use query::TerrainChunk;
use space::{CHUNK_EDGE_I32, ChunkKey, Frame, LocalChunk};

use crate::{Controller, MoveError, MoveOutcome, resolve};

/// 无时钟固定步行规则的参数，长度使用 L0 格，速度使用格/秒，加速度使用格/秒²。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WalkConfig {
    /// 水平移动速度，单位为格/秒。
    pub speed: f64,
    /// 向下重力加速度的正值，单位为格/秒²。
    pub gravity: f64,
    /// 下落速度的最大绝对值，单位为格/秒。
    pub max_fall_speed: f64,
    /// 起跳瞬间的向上速度，单位为格/秒；零时不允许起跳。
    pub jump_speed: f64,
    /// 每次步进的固定时长。
    pub step: Duration,
}

/// 一个固定步的归一化水平输入与可选的起跳请求。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WalkIntent {
    axes: [f64; 2],
    jump: bool,
}

impl WalkIntent {
    /// 无水平移动、无起跳请求的输入。
    pub const IDLE: Self = Self {
        axes: [0.0; 2],
        jump: false,
    };

    /// 校验并构造输入；斜向长度超过一时按单位圆归一化。
    ///
    /// # Errors
    ///
    /// 任一分量非有限或不在 `[-1, 1]` 时返回 [`MoveError::InvalidMotion`]。
    pub fn new(axes: [f64; 2]) -> Result<Self, MoveError> {
        if axes
            .iter()
            .any(|axis| !axis.is_finite() || !(-1.0..=1.0).contains(axis))
        {
            return Err(MoveError::InvalidWalkIntent);
        }
        let length = axes[0].hypot(axes[1]);
        let axes = if length > 1.0 {
            [axes[0] / length, axes[1] / length]
        } else {
            axes
        };
        Ok(Self { axes, jump: false })
    }

    /// 在该固定步加入一次起跳请求，保留现有水平输入。
    #[must_use]
    pub const fn with_jump(mut self) -> Self {
        self.jump = true;
        self
    }
}

/// 固定步进后的角色姿势，坐标相对于 Chunk 对齐参考系。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pose {
    frame: Frame,
    center: [f64; 3],
    vertical_speed: f64,
    ground_normal: Option<[f64; 3]>,
}

impl Pose {
    /// 以可信参考系和中心构造初始姿势，并规范化到中心所属 Chunk 锚点。
    ///
    /// 初始竖直速度为零且没有支撑；中心单位为 L0 格，可包含小数部分。
    ///
    /// # Errors
    ///
    /// 中心非有限或无法在空间边界内换锚时返回错误。
    pub fn new(frame: Frame, center: [f64; 3]) -> Result<Self, MoveError> {
        let (frame, center) = normalize(frame, DVec3::from_array(center))?;
        Ok(Self {
            frame,
            center: center.to_array(),
            vertical_speed: 0.0,
            ground_normal: None,
        })
    }

    /// 姿势使用的 Chunk 对齐参考系。
    #[must_use]
    pub const fn frame(&self) -> Frame {
        self.frame
    }

    /// 相对于参考系锚点的胶囊中心，单位为 L0 格。
    #[must_use]
    pub const fn center(&self) -> [f64; 3] {
        self.center
    }

    /// 当前竖直速度，向上为正，单位为格/秒。
    #[must_use]
    pub const fn vertical_speed(&self) -> f64 {
        self.vertical_speed
    }

    /// 当前可行走支撑面的单位法线。
    #[must_use]
    pub const fn ground_normal(&self) -> Option<[f64; 3]> {
        self.ground_normal
    }
}

/// 固定步行更新的可用结果；非 Resolved 结果不改变输入姿势。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WalkOutcome {
    /// 更新后的姿势。
    Resolved(Pose),
    /// 求解需要尚未准备的地形区块。
    NotReady {
        /// 缺少的地形区块身份。
        key: ChunkKey,
    },
    /// 起始胶囊已与地形相交。
    InitiallyIntersecting,
}

/// 从给定起点沿竖直方向寻找可行走支撑的结果。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LandingOutcome {
    /// 胶囊落在允许的坡度上，保留接触间隙，速度为零。
    Supported(Pose),
    /// 起点与几何相交，或向下的第一处接触没有可行走支撑。
    Unavailable,
    /// 探测还需要一块未准备好的交互几何。
    NotReady {
        /// 缺少的几何归属。
        key: ChunkKey,
    },
}

/// 由胶囊控制器和固定步行参数组成的无时钟运动规则。
#[derive(Debug, Clone, Copy)]
pub struct Walker {
    controller: Controller,
    config: WalkConfig,
}

impl Walker {
    /// 验证并创建固定步行规则。
    ///
    /// 水平速度与起跳速度可为零；重力和最大下落速度必须为正，固定步长必须非零。
    ///
    /// # Errors
    ///
    /// 参数非有限、越出规定范围或步长为零时返回 [`MoveError::InvalidWalkConfig`]。
    pub fn new(controller: Controller, config: WalkConfig) -> Result<Self, MoveError> {
        if !config.speed.is_finite()
            || config.speed < 0.0
            || !config.gravity.is_finite()
            || config.gravity <= 0.0
            || !config.max_fall_speed.is_finite()
            || config.max_fall_speed <= 0.0
            || !config.jump_speed.is_finite()
            || config.jump_speed < 0.0
            || config.step.is_zero()
        {
            return Err(MoveError::InvalidWalkConfig);
        }
        let seconds = config.step.as_secs_f64();
        if !(config.speed * seconds).is_finite()
            || !(config.gravity * seconds).is_finite()
            || !(config.gravity * seconds * seconds).is_finite()
            || !(config.max_fall_speed * seconds).is_finite()
            || !(config.jump_speed * seconds).is_finite()
        {
            return Err(MoveError::InvalidWalkConfig);
        }
        Ok(Self { controller, config })
    }

    /// 让胶囊从候选中心沿竖直方向探测 `depth` 个 L0 格，取得第一个支撑面上的姿势。
    ///
    /// 接触间隙与允许的坡度沿用行走规则。调用方须保证探测起点位于自然实体外；
    /// 地形碰撞使用曲面，完全包在实体内的胶囊可能没有初始曲面接触。
    ///
    /// # Errors
    ///
    /// 深度非正或非有限，或者地形查询、坐标换锚失败时返回错误。
    pub fn landing<'a>(
        &self,
        start: Pose,
        depth: f64,
        mut lookup: impl FnMut(ChunkKey) -> Option<&'a TerrainChunk>,
    ) -> Result<LandingOutcome, MoveError> {
        if !depth.is_finite() || depth <= 0.0 {
            return Err(MoveError::InvalidMotion);
        }
        let result = resolve::landing(
            self.controller,
            start.center.into(),
            depth,
            |origin, delta| {
                self.controller
                    .sweep(start.frame, origin, delta)?
                    .execute(&mut lookup)
            },
        )?;
        match result {
            MoveOutcome::Resolved {
                center,
                ground_normal: Some(normal),
            } => {
                let mut landed = Pose::new(start.frame, center)?;
                landed.ground_normal = Some(normal);
                Ok(LandingOutcome::Supported(landed))
            }
            MoveOutcome::InitiallyIntersecting
            | MoveOutcome::Resolved {
                ground_normal: None,
                ..
            } => Ok(LandingOutcome::Unavailable),
            MoveOutcome::NotReady { key } => Ok(LandingOutcome::NotReady { key }),
        }
    }

    /// 以固定时长积分一次输入，并在同一冻结地形视图中求解胶囊运动。
    ///
    /// 水平输入使用 X、Z 轴；竖直运动采用半隐式重力积分。遇到缺失地形或初始
    /// 相交时返回不含部分姿势的结果，调用方继续保留传入姿势。
    ///
    /// # Errors
    ///
    /// 地形查询或坐标换锚失败时返回 [`MoveError`]。
    pub fn step<'a>(
        &self,
        pose: Pose,
        intent: WalkIntent,
        mut lookup: impl FnMut(ChunkKey) -> Option<&'a TerrainChunk>,
    ) -> Result<WalkOutcome, MoveError> {
        let seconds = self.config.step.as_secs_f64();
        let mut initial_speed = pose.vertical_speed;
        if intent.jump && pose.ground_normal.is_some() && self.config.jump_speed > 0.0 {
            // 脚下可能刚被编辑；以上一步的支撑为候选，在本步的冻结地形上重新检查。
            match self.landing(pose, self.controller.support_probe(), &mut lookup)? {
                LandingOutcome::Supported(_) => initial_speed = self.config.jump_speed,
                LandingOutcome::Unavailable => {}
                LandingOutcome::NotReady { key } => return Ok(WalkOutcome::NotReady { key }),
            }
        }
        let vertical_speed =
            (initial_speed - self.config.gravity * seconds).max(-self.config.max_fall_speed);
        let displacement = [
            intent.axes[0] * self.config.speed * seconds,
            vertical_speed * seconds,
            intent.axes[1] * self.config.speed * seconds,
        ];
        let (outcome, hit_ceiling) = self.controller.translate_with_ceiling(
            pose.frame,
            pose.center,
            displacement,
            &mut lookup,
        )?;
        match outcome {
            MoveOutcome::NotReady { key } => Ok(WalkOutcome::NotReady { key }),
            MoveOutcome::InitiallyIntersecting => Ok(WalkOutcome::InitiallyIntersecting),
            MoveOutcome::Resolved {
                center,
                ground_normal,
            } => {
                let (frame, center) = normalize(pose.frame, DVec3::from_array(center))?;
                let landed = ground_normal.is_some() && vertical_speed <= 0.0;
                Ok(WalkOutcome::Resolved(Pose {
                    frame,
                    center: center.to_array(),
                    vertical_speed: if landed || (vertical_speed > 0.0 && hit_ceiling) {
                        0.0
                    } else {
                        vertical_speed
                    },
                    ground_normal,
                }))
            }
        }
    }
}

fn normalize(frame: Frame, center: DVec3) -> Result<(Frame, DVec3), MoveError> {
    if !center.is_finite() {
        return Err(MoveError::InvalidMotion);
    }
    let edge = f64::from(CHUNK_EDGE_I32);
    let shifts = center
        .to_array()
        .map(|coordinate| (coordinate / edge).floor());
    if shifts
        .iter()
        .any(|shift| *shift < f64::from(i32::MIN) || *shift >= f64::from(i32::MAX) + 1.0)
    {
        return Err(space::SpaceError::LocalOutOfRange.into());
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "已验证换锚偏移是 i32 范围内的整数 Chunk 数"
    )]
    let shift = shifts.map(|value| value as i32);
    let next_frame = frame.shifted(LocalChunk(shift))?;
    let rebased = center
        - DVec3::new(
            f64::from(shift[0]) * edge,
            f64::from(shift[1]) * edge,
            f64::from(shift[2]) * edge,
        );
    Ok((next_frame, rebased))
}
