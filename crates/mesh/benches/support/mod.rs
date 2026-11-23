//! 两个提取基准共享的可选 Tracy 入口。

#[cfg(feature = "tracy")]
mod tracy;

#[cfg(feature = "tracy")]
pub(super) use tracy::install_tracy;
