//! 客户端地形的有界 CPU 显示派生。任务从冻结的确认与预测视图读数据，
//! 交付有来源的几何与材质分布，不持有权威事实或图形设备资源。

mod appearance;
mod config;
mod display;
mod error;
mod identity;
mod task;
mod view;

pub use appearance::{AppearanceError, MaterialInfluence, MaterialMixtures};
pub use config::{DisplayBudget, DisplayLimits, DownstreamWork};
pub use display::{
    DisplayEnd, DisplayIssue, DisplayPayload, DisplayProgress, DisplayRecord, DisplayShutdown,
    DisplayStats, DisplayTicket, NaturalDisplay,
};
pub use error::DisplayError;
pub use identity::{DisplayGroupId, DisplayOwner};
pub use view::{DisplayMemoryBreakdown, DisplayMesh, NaturalView};
