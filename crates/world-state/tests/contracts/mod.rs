//! 世界版本、区域快照与派生来源的黑盒合同测试。

mod brick;
mod fingerprint;
mod snapshot;
mod source;
mod source_equivalence;
#[cfg(feature = "memory-inventory")]
mod source_inventory;
mod support;
mod update;
mod version;
