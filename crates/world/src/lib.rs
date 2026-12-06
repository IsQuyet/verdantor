//! Verdantor 确定性基础地形生成与单一权威 Rayon 流式调度。

mod lod;
mod streamer;
mod worldgen;

pub use lod::{LOD_LEVEL_COUNT, LodCoord, MAX_LOD_LEVEL};
pub use streamer::{StreamerConfig, WorldEvent, WorldStats, WorldStreamer};
pub use worldgen::{
    MAT_GRASS, MAT_ROCK, MAT_SAND, MAT_SOIL, TerrainConfig, TerrainGenerator, WorldgenScratch,
};
