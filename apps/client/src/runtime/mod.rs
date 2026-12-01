//! 客户端运行期状态、需求交接、调度流水线与冒烟回读门禁。

mod demand;
mod interaction;
mod pipeline;
mod schedule;
mod smoke_gate;
mod snapshot;
mod state;
#[cfg(test)]
mod tests;
mod walk_input;
mod walking;

pub(crate) use pipeline::SceneAssetResources;
pub(crate) use schedule::install;
pub(crate) use state::GROUP;
pub(crate) use state::{ClientRuntime, ClientWork, ShutdownReport};
