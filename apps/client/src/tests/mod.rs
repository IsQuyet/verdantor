//! 客户端跨模块生命周期合同测试入口，仅装配主题模块。

#[cfg(all(windows, feature = "telemetry"))]
mod batch_probe;
mod control_settings;
#[cfg(feature = "devtools")]
mod devtools_input;
mod edit_loop;
mod edit_timing;
mod headless;
mod headless_metrics;
mod input_events;
mod lifecycle;
mod lifecycle_reference;
mod lifecycle_support;
#[cfg(all(windows, feature = "telemetry"))]
mod main_draw_probe;
mod movement_switch;
mod persistent_close;
mod prediction_gpu;
#[cfg(feature = "profiling")]
mod profiling;
mod reconnection;
#[cfg(all(windows, feature = "telemetry"))]
mod resource_frame_trace;
#[cfg(all(windows, feature = "telemetry"))]
mod resource_usage;
mod smooth_edit;
#[cfg(all(windows, feature = "telemetry", feature = "memory-inventory"))]
mod source_retention;
mod support;
pub(crate) mod terrain;
mod waiting;
mod walking;
mod walking_saved;
mod world_switch;
mod world_switch_gpu;
