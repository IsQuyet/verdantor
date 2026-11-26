//! 通过真实确认副本与后台自然网格，验证标准场景实体和资源的有界生命周期。

mod capacity;
mod fixtures;
mod lifecycle;
mod modes;
#[cfg(feature = "profiling")]
mod profiling;
mod raw_cubes;
