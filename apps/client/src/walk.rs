use std::{num::NonZeroUsize, time::Duration};

use character::{Config, Controller, Pose, WalkConfig, Walker};
use host::MotionConfig;
use space::{CELL_EDGE_METERS, ChunkKey, Frame, SpaceId, WorldPos};
use worldgen::Generator;

use crate::error::StartupError;

pub(crate) const STEP: Duration = Duration::from_millis(20);
pub(crate) const INPUT_WINDOW: NonZeroUsize = NonZeroUsize::MIN.saturating_add(3);

/// 一次应用装配同时确定双端行走规则，生成器只决定权威出生搜索的参考点。
pub(crate) struct Setup {
    pub host: MotionConfig,
    pub walker: Walker,
}

impl Setup {
    pub(crate) fn new(
        generator: &impl Generator,
        start_walking: bool,
    ) -> Result<Self, StartupError> {
        let controller = Controller::new(Config {
            half_segment: 0.55 / CELL_EDGE_METERS,
            radius: 0.30 / CELL_EDGE_METERS,
            clearance: 0.01 / CELL_EDGE_METERS,
            step_height: 0.30 / CELL_EDGE_METERS,
            snap_distance: 0.10 / CELL_EDGE_METERS,
            max_slope: 0.8,
        })?;
        let walk = WalkConfig {
            speed: 4.0 / CELL_EDGE_METERS,
            gravity: 9.81 / CELL_EDGE_METERS,
            max_fall_speed: 30.0 / CELL_EDGE_METERS,
            jump_speed: 4.5 / CELL_EDGE_METERS,
            step: STEP,
        };
        let spawn = start_walking.then(|| spawn(generator)).transpose()?;
        Ok(Self {
            host: MotionConfig {
                controller,
                walk,
                spawn,
                preparations_per_tick: NonZeroUsize::MIN,
            },
            walker: Walker::new(controller, walk)?,
        })
    }
}

fn spawn(generator: &impl Generator) -> Result<Pose, StartupError> {
    const X: i32 = -6;
    const Z: i32 = 8;
    let space = SpaceId(1);
    let surface = (-64..=64)
        .rev()
        .find(|&y| {
            generator
                .point(WorldPos::new(
                    space,
                    [i64::from(X), i64::from(y), i64::from(Z)],
                ))
                .natural
                .is_inside()
        })
        .filter(|&y| y < 64)
        .ok_or(StartupError::SpawnUnavailable)?;
    let root = ChunkKey::containing(WorldPos::new(space, [0; 3]));
    // 以生成地面上方为搜索参考点，最终落脚位置取决于宿主当前地形。
    Ok(Pose::new(
        Frame::from(root),
        [
            f64::from(X) + 0.5,
            f64::from(surface) + 4.0,
            f64::from(Z) + 0.5,
        ],
    )?)
}

pub(crate) fn eye(pose: Pose) -> bevy::math::Vec3 {
    (bevy::math::DVec3::from_array(interaction::character_eye(pose.center())) * CELL_EDGE_METERS)
        .as_vec3()
}
