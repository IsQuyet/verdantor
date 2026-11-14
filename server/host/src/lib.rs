//! 服务端装配与计算资源接入，领域计算不持有线程池或传输资源。

mod generation;

pub use generation::{GenerationEvent, GenerationExecutor, GenerationFault, SubmitError};
