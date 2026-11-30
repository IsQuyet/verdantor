//! 基于冻结地形查询的无 GPU 运动学胶囊角色控制。

mod controller;
mod error;
mod resolve;

pub use controller::{Config, Controller, MoveOutcome};
pub use error::MoveError;
