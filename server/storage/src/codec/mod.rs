//! §9.4 三列差异的规范字节与压缩记录；生成基线、编号映射及状态版本由调用者提供。

mod chunk;
mod density;
mod error;
mod history;
mod palette;
mod record;
mod wire;

pub(crate) use chunk::update_schema;
pub(crate) use chunk::{COLUMNS, Delta, Numbering, apply_columns};
pub(crate) use error::CodecError;
use error::Result;
pub(crate) use history::{decode as decode_history, encode as encode_history};
pub(crate) use record::{seal, unseal};
