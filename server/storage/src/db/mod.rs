//! `SQLite` 文件身份、事务、格式映射与按列存取。

mod connection;
mod meta;
mod numbering;
mod region;

pub(crate) use connection::{Checkpoint, checkpoint, open_reader, open_writer};
pub use meta::FORMAT_VERSION;
pub(crate) use meta::{initialize, read_point, set_saved};
pub(crate) use numbering::Numbers;
pub(crate) use region::{SaveCut, load, save_batch};
