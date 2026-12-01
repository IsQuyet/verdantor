use compute::{ComputeShutdown, TaskEvent};
use space::ChunkKey;

use crate::{
    DisplayError,
    task::{MeshCompletion, TaskKey},
};

use super::state::DisplayCache;

/// 本目标当前不能准备或安装新显示的原因，不把它解释为空世界。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisplayIssue {
    /// 所需合法输入不在这份不可变视图中，只在视图变化后重试。
    MissingInput {
        /// 缺失的区域。
        key: ChunkKey,
    },
    /// 单个输入不能进入当前在途载荷预算。
    InputBytes {
        /// 计费溢出时为 None，不表示零字节。
        required: Option<usize>,
        /// 配置上限。
        limit: usize,
    },
    /// 单任务构建的动态载荷超过自身上限，不因其他区域释放安装容量而自动重算。
    BuildBytes {
        /// 已确认的最低所需字节数，可能包括接触裁剪工作集。
        required: usize,
        /// 单任务的实际构建上限。
        limit: usize,
    },
    /// 安装结果数已达上限。
    MeshCount,
    /// 新网格不能进入安装载荷预算，旧显示仍保留。
    MeshBytes {
        /// 新网格计费字节数。
        required: usize,
        /// 扣除被替换旧结果后可用的字节数。
        available: usize,
    },
}

/// 一次推进的完成与派发统计，不以收到回报表示已经安装。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DisplayProgress {
    /// 已采用的新显示数，包括确认没有三角形的自然结果。
    pub installed: usize,
    /// 来源、生命周期或目标不再适用的回报数。
    pub stale: usize,
    /// 已派发的物理任务数。
    pub submitted: usize,
}

/// 目录、物理任务与当前安装载荷的统计，不计外部旧 Arc。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DisplayStats {
    /// 当前需要的区域数。
    pub targets: usize,
    /// 尚未消费回报的物理任务数，包括已经不再需要的区域。
    pub in_flight: usize,
    /// 当前安装的显示结果数。
    pub meshes: usize,
    /// 当前在途输入保守字节数。
    pub input_bytes: usize,
    /// 当前安装的显示载荷字节数。
    pub mesh_bytes: usize,
    /// 等待新不可变视图的区域数。
    pub waiting: usize,
    /// 等待容量或输入变化的区域数。
    pub blocked: usize,
}

/// 显示任务域结束后保留的首个故障，不带未发布的网格回报。
#[derive(Debug)]
pub struct DisplayEnd {
    /// 无故障完成时为 None，已有故障不会因关闭而被抹成成功。
    pub fault: Option<DisplayError>,
}

/// 已请求停止的显示任务域与待释放的 CPU 缓存。
///
/// 有序退役应移交池外等待。直接析构会在调用线程释放缓存，不等待任务结束。
#[must_use = "有序结束显示计算及释放缓存需要在共享计算池外等待"]
pub struct DisplayShutdown {
    pub(super) inner: ComputeShutdown<TaskKey, MeshCompletion>,
    pub(super) fault: Option<Box<DisplayError>>,
    pub(super) cache: Box<DisplayCache>,
}

impl std::fmt::Debug for DisplayShutdown {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DisplayShutdown")
            .field("inner", &self.inner)
            .finish_non_exhaustive()
    }
}

impl DisplayShutdown {
    /// 池外结算任务并释放未消费几何与 CPU 缓存，关闭后不再安装结果。
    ///
    /// # Errors
    ///
    /// 本共享池工作线程调用时返还原凭证，允许移交池外。
    pub fn wait(mut self) -> Result<DisplayEnd, Self> {
        let events = match self.inner.wait() {
            Ok(events) => events,
            Err(inner) => {
                return Err(Self {
                    inner,
                    fault: self.fault,
                    cache: self.cache,
                });
            }
        };
        for event in events {
            let fault = match event {
                TaskEvent::Failed { key, message } => Some(DisplayError::Compute {
                    key: key.map(|tag| tag.key),
                    message,
                }),
                TaskEvent::Completed {
                    key,
                    output: MeshCompletion::Built(Err(error)),
                } => Some(error.at(key.key)),
                TaskEvent::Completed { .. } => None,
            };
            if self.fault.is_none() {
                self.fault = fault.map(Box::new);
            }
        }
        {
            #[cfg(feature = "profiling")]
            let _release =
                tracing::info_span!(target: "verdantor::profiling", "render.display.release_cache")
                    .entered();
            drop(self.cache);
        }
        Ok(DisplayEnd {
            fault: self.fault.map(|fault| *fault),
        })
    }
}
