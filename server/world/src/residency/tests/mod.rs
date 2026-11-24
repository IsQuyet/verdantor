//! 驻留目录、兴趣差量、容量计费与生成任务生命周期的状态机单元测试。

mod accounting;
mod fixtures;
mod interest_motion;
mod interest_oracle;
mod membership;
#[cfg(feature = "profiling")]
mod profiling;
mod tickets_and_eviction;
mod work_transitions;
