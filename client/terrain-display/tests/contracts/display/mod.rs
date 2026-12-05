//! 使用公开确认副本构造真实输入，核对显示票号、渐进采用、容量与取消。

mod budget;
mod fixtures;
mod groups;
mod handoff;
mod lifecycle;
mod modes;
#[cfg(feature = "profiling")]
mod profiling;
mod raw_cubes;
