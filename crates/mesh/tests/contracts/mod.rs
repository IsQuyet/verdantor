//! 网格公共 API 的邻域、提取算法、接触裁剪与资源预算合同。

mod contact;
mod cube;
mod fixtures;
mod marching_cubes;
mod neighborhood;
#[cfg(feature = "profiling")]
mod profiling;
mod raw_cubes;
mod surface_nets;
mod template;
