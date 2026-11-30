//! 服务端装配与计算资源接入，领域计算不持有线程池或传输资源。

mod config;
mod editing;
mod error;
mod generation;
mod lifecycle;
mod motion_runtime;
mod movement;
mod picking;
mod runtime;
mod spawn;

pub use config::{ServerConfig, TickBudget};
pub use error::{ServerFault, StartError};
pub use generation::{
    GenerationEvent, GenerationExecutor, GenerationFault, GenerationShutdown, SubmitRejected,
};
pub use lifecycle::{
    DrainStatus, ServerExit, ServerExitReason, ServerHandle, ServerShutdown,
    spawn_persistent_server, spawn_persistent_server_with_motion, spawn_server,
    spawn_server_with_motion,
};
pub use motion_runtime::MotionConfig;
pub use movement::{MotionAuthority, MotionError, MotionStep};
pub use net::{MotionInput, MotionSnapshot};
