//! MC33 的拓扑判定、边交点提取与世界边界裁剪。

mod clip;
mod conventions;
mod decision;
mod extract;
mod scratch;
mod tables;

pub use extract::marching_cubes;
pub use scratch::MarchingScratch;
