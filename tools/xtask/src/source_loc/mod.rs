//! 扫描 workspace packages 中的 Rust 文件，分别统计非测试代码与测试代码的物理行数。

mod classify;
mod config;
mod policy;
mod run;
mod workspace;

#[cfg(test)]
mod tests;

pub(crate) use run::run;
