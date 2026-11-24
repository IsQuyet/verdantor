//! 完整编译产物的 Schema、反序列化前资源预算扫描与 JSON 编解码。

mod budget;
mod codec;
mod definition_budget;
mod texture_budget;

pub use codec::compiled_schema;
pub(super) use codec::content_id;
