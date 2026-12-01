use std::fmt;

use world_state::StateError;

/// 清单不满足完整性模型，不能进入传输或装配。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ManifestError {
    /// 同一结果不能在必要集合中出现两次。
    DuplicateChunk,
    /// 同一区域不能同时退出维护和提供更新结果。
    ConflictingMembership,
    /// 内容增量必须严格前进，范围交接不能后退。
    InvalidProgress,
    /// 基底与目标不属于同一世界运行。
    State(StateError),
    /// 清单所属订阅与冻结批准的订阅不一致。
    ApprovalSubscriptionMismatch,
}

impl fmt::Display for ManifestError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateChunk => formatter.write_str("事务清单包含重复区域"),
            Self::InvalidProgress => formatter.write_str("事务目标不满足切点前进合同"),
            Self::ConflictingMembership => formatter.write_str("事务清单同时更新与退出同一区域"),
            Self::State(error) => write!(formatter, "事务清单来源错误：{error}"),
            Self::ApprovalSubscriptionMismatch => {
                formatter.write_str("事务清单与批准上下文属于不同订阅")
            }
        }
    }
}

impl std::error::Error for ManifestError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::State(error) => Some(error),
            _ => None,
        }
    }
}

/// 有效批准违反了原始兴趣请求所允许的范围。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterestApprovalError {
    /// 有效显示半径大于请求半径。
    DisplayRadiusExceedsRequest,
    /// 有效额外保留半径大于请求半径。
    RetentionExtraExceedsRequest,
}

impl fmt::Display for InterestApprovalError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::DisplayRadiusExceedsRequest => "有效显示半径超过原始请求",
            Self::RetentionExtraExceedsRequest => "有效保留半径超过原始请求",
        })
    }
}

impl std::error::Error for InterestApprovalError {}

/// 服务端兴趣处理结果与当前批准版本不满足协议合同。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterestResponseError {
    /// 结果携带了其他订阅的批准。
    SubscriptionMismatch,
    /// 接纳结果未携带批准。
    AcceptedWithoutApproval,
    /// 接纳结果的批准版本与已处理版本不一致。
    AcceptedVersionMismatch,
    /// 接纳结果的批准中心、输入边带、优先级或裁剪半径不符合原始请求。
    AcceptedApprovalMismatch,
    /// 非版本冲突拒绝结果携带的批准并非更早版本。
    RejectedApprovalNotOlder,
    /// `VersionConflict` 结果携带了晚于处理版本的批准。
    ConflictApprovalAfterProcessedVersion,
    /// `VersionConflict` 的同版本批准正文与冲突请求正文相同。
    ConflictApprovalMatchesRequest,
}

impl fmt::Display for InterestResponseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::SubscriptionMismatch => "兴趣处理结果与批准上下文属于不同订阅",
            Self::AcceptedWithoutApproval => "接纳结果缺少当前有效批准",
            Self::AcceptedVersionMismatch => "接纳结果的批准版本与处理版本不一致",
            Self::AcceptedApprovalMismatch => "接纳结果的批准上下文与原始请求不一致",
            Self::RejectedApprovalNotOlder => "拒绝结果的有效批准未早于处理版本",
            Self::ConflictApprovalAfterProcessedVersion => "版本冲突结果的有效批准晚于处理版本",
            Self::ConflictApprovalMatchesRequest => "版本冲突结果的有效批准与冲突正文相同",
        })
    }
}

impl std::error::Error for InterestResponseError {}

/// 持有账元数据未满足规范摘要的输入合同。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HoldingError {
    /// 区域键重复或未按规范数值顺序递增。
    InvalidOrder,
    /// 条目的观察事实来自其他世界运行。
    RunMismatch,
    /// 条目的观察切点晚于本次采用边界。
    FutureObservation,
    /// 条目总数超出协议可表达范围。
    CountExhausted,
    /// 收集的元数据已达到条目预算。
    Capacity,
    /// 排序输出已经开始，输入阶段已结束。
    InputFinished,
    /// 分页偏移未指向完整清单内的有效条目。
    InvalidPage,
}

impl fmt::Display for HoldingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::InvalidOrder => "持有条目未按唯一区域键严格递增",
            Self::RunMismatch => "持有条目的观察事实属于其他世界运行",
            Self::FutureObservation => "持有条目的观察事实晚于采用边界",
            Self::CountExhausted => "持有条目总数耗尽",
            Self::Capacity => "持有元数据超出条目预算",
            Self::InputFinished => "持有元数据输入阶段已经结束",
            Self::InvalidPage => "持有清单分页偏移超出范围",
        })
    }
}

impl std::error::Error for HoldingError {}

/// 连续固定步输入的边界无效。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MotionBatchError {
    /// 输入批没有要提交的固定步。
    Empty,
    /// 最后一个目标 tick 超出编号范围。
    TickOverflow,
}

impl fmt::Display for MotionBatchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Empty => "运动输入批为空",
            Self::TickOverflow => "运动输入批越出 tick 编号范围",
        })
    }
}

impl std::error::Error for MotionBatchError {}

/// 非阻塞接收状态，不把空队列、断开与额度故障混为一谈。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReceiveError {
    /// 当前没有可交付消息。
    Empty,
    /// 发送端退出且队列已经排空。
    Disconnected,
    /// 消息的 Rust 留存费用超过单连接额度，可靠流必须终止。
    TooLarge,
}

impl fmt::Display for ReceiveError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Empty => "传输当前没有消息",
            Self::Disconnected => "传输已经断开",
            Self::TooLarge => "接收消息超过单连接额度",
        })
    }
}

impl std::error::Error for ReceiveError {}
