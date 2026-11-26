//! 世界级 `SQLite` 耐久存档、从生成基线恢复的体素列，以及异步单写者。

mod codec;
mod db;
mod error;
mod identity;
mod limits;
mod save;
mod world;

pub use db::FORMAT_VERSION;
pub use error::{ReserveError, SaveFault, StorageError};
pub use identity::{BaselineProvider, GeneratorSpec, NewWorld, SavedSpace};
pub use limits::SaveLimits;
pub use save::{CommitPackage, SaveHandle, SaveProbe, SaveProbePoint, SaveStatus, SaveTicket};
pub use world::{ChunkLoader, OpenedWorld, WorldStore};
