//! 真实方块列的六向二进制贪心网格，不改变自然原始格盒的逐格参考输出。

mod conventions;
mod extract;
mod geometry;
mod neighborhood;
mod scratch;

pub use conventions::CubeFace;
pub use extract::greedy_cubes;
pub(crate) use extract::visit_greedy_cubes;
pub use geometry::{CubeMesh, CubeQuad};
pub use neighborhood::CubeNeighborhood;
pub use scratch::CubeScratch;
