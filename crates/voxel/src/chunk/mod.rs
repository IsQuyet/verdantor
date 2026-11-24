//! 不可变三列 Chunk 载荷、只读检查汇总与写时复制编辑候选。

mod data;
mod editor;
mod inspect;

pub use data::ChunkData;
pub(crate) use data::{Chunk, Payload};
pub use editor::ChunkEditor;
pub use inspect::{ChunkSummary, ColumnKind, ColumnSummary};
