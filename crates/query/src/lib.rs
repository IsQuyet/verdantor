//! 在同一批冻结交互几何上执行局部射线和胶囊扫掠。

mod bounds;
mod cast;
mod error;
mod terrain;

pub use cast::{Contact, Hit, Query, QueryResult, Surface};
pub use error::QueryError;
pub use terrain::TerrainChunk;
