//! 与内容快照绑定的确定性基础世界生成。
//!
//! 所有世界坐标先按整数格点分解，浮点只处理局部小数与有界高度差。
//! 不依赖 ECS、图形或文件 I/O。

mod generator;
mod noise;
mod terrain;

pub use generator::{DensityBounds, GenerationId, Generator};
pub use terrain::{MissingContent, Scratch, TerrainBindings, TerrainGenerator, TerrainParameters};
