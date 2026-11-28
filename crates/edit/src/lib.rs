//! 体素编辑命令、共存放置规则、自动读写集追踪与写集复核合并。
//!
//! 本 crate 保持纯领域逻辑，不依赖 Bevy、网络或文件 I/O，供服务端权威执行
//! 与客户端预测共用同一套规则。

mod candidate;
mod command;
mod error;
mod evaluate;
mod identity;
mod limits;
mod session;
mod shape;

pub use candidate::{CheckedEdit, EditCandidate, EditPreparation, MergedChunk, VerifiedEdit};
pub use command::{EditCommand, EditContent, EditMode, EditScope, EditShape, Precondition};
pub use error::{EditError, EditErrorKind, RevalidateError};
pub use evaluate::{ChunkSource, evaluate_command, prepare_checked_command, prepare_command};
pub use identity::OpId;
pub use limits::MAX_EDIT_VOXELS;
pub use shape::SphereBrush;
