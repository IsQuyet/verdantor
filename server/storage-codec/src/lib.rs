//! 存档三列差异、历史状态和压缩记录的规范编解码。
//!
//! 本 crate 负责持久字节格式及其验证。调用方提供稳定编号映射和差异基线，
//! 并负责数据库事务、持久化时序及外部资源生命周期。

mod chunk;
mod density;
mod error;
mod history;
mod palette;
mod record;
mod wire;

pub use chunk::{COLUMNS, Delta, Numbering, apply_columns, update_schema};
pub use error::{CodecError, Result};
pub use history::{decode as decode_history, encode as encode_history};
pub use record::{seal, unseal};
