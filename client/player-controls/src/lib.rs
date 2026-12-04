//! 玩家动作的默认键位、可同时触发的上下文和用户配置格式。
//!
//! 本域校验完整绑定快照。运行层负责采样、输入接管和配置文件的读写。

mod action;
mod bindings;
mod codec;
mod error;
mod trigger;

pub use action::Action;
pub use bindings::Bindings;
pub use codec::{MAX_CONFIG_BYTES, decode, encode};
pub use error::{BindingError, ConfigError};
pub use trigger::Trigger;
