use crate::{Action, Trigger};

/// 拒绝一份不能作为有效键位使用的候选配置。
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BindingError {
    /// 动作的绑定数量超出允许范围。
    #[error("{action:?} 的绑定数量不合法：{count}")]
    Count {
        /// 准备修改的动作。
        action: Action,
        /// 候选触发器数量。
        count: usize,
    },
    /// 动作不接受该设备类型或该键被保留给系统操作。
    #[error("{action:?} 不能使用触发器 {trigger:?}")]
    Unsupported {
        /// 拒绝触发器的动作。
        action: Action,
        /// 当前候选触发器。
        trigger: Trigger,
    },
    /// 同一动作重复列出同一物理输入。
    #[error("{action:?} 重复绑定 {trigger:?}")]
    Duplicate {
        /// 出现重复项的动作。
        action: Action,
        /// 重复出现的触发器。
        trigger: Trigger,
    },
    /// 两个可以同时响应的动作共享了同一物理输入。
    #[error("{first:?} 与 {second:?} 在同一操作场景使用 {trigger:?}")]
    Conflict {
        /// 首个占用触发器的动作。
        first: Action,
        /// 与首个动作冲突的动作。
        second: Action,
        /// 两个动作争用的触发器。
        trigger: Trigger,
    },
}

/// 配置文件无法解码为完整有效的绑定。
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// 文件超过本格式的输入上限。
    #[error("操作配置超过允许大小")]
    TooLarge,
    /// 格式版本不受支持；调用方仍可保留原文件。
    #[error("不支持的操作配置版本 {0}")]
    Version(u32),
    /// JSON 文档或字段不合法。
    #[error("操作配置的 JSON 不合法：{0}")]
    Json(#[from] serde_json::Error),
    /// 同一动作在覆盖列表中出现多次，无法唯一解释。
    #[error("操作配置重复覆盖动作 {0:?}")]
    RepeatedAction(Action),
    /// 合并默认值与覆盖后，完整绑定未通过验证。
    #[error(transparent)]
    Binding(#[from] BindingError),
}
