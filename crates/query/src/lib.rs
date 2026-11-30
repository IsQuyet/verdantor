//! 在冻结交互几何上执行射线和胶囊扫掠，并从冻结自然场采样密度。

mod bounds;
mod cast;
mod density;
mod error;
mod picking;
mod terrain;

pub use cast::{Contact, Hit, Query, QueryResult, Surface};
pub use density::{DensityResult, sample_density};
pub use error::QueryError;
pub use picking::{PICK_REACH_METERS, PickRay, PickResult, PickedContent, VoxelPick};
pub use terrain::TerrainChunk;
