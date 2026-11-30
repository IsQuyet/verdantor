//! 基于冻结地形查询的无 GPU 运动学胶囊角色控制。

mod controller;
mod error;
mod resolve;
mod walker;

pub use controller::{Config, Controller, MoveOutcome};
pub use error::MoveError;
pub use walker::{LandingOutcome, Pose, WalkConfig, WalkIntent, WalkOutcome, Walker};
