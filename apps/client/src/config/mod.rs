//! 客户端命令行选项、视图参数、显示模式与工作池预算配置。

mod budget;
mod choices;
mod cli;
mod smoke_args;
mod view;

pub(crate) use budget::{
    CONTENT_GPU_BYTES, CONTENT_GPU_VERSIONS, DISPLAY_BUILD_BYTES, DISPLAY_MESH_BYTES, MAX_WAIT,
    SCENE_ASSET_BYTES, ThreadBudget, UPLOAD_BYTES,
};
pub(crate) use choices::{
    ContentInput, MESHERS, SmokeScenario, mesher_keys, mesher_names, shading_names, window_title,
};
pub(crate) use cli::Options;
pub(crate) use view::{
    DEFAULT_RETENTION_EXTRA, MAX_VIEW_METERS, ViewDistance, required_input_halo_chunks,
};
