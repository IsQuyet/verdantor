use space::ChunkKey;

use crate::{InterestResponseError, InterestVersion, SubscriptionId};

/// 客户端声明的三项必需维护输入计数能力，值域为固定宽度 `u64`。
///
/// 三项分别约束维护集合 `M`、单批必要集合和所有暂存批次的必要项总数；零表示不接纳相应项。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InterestCapacity {
    maintenance_chunks: u64,
    required_per_batch: u64,
    staged_chunks: u64,
}

impl InterestCapacity {
    /// 从客户端实际限额映射出的独立计数上限构造能力声明。
    #[must_use]
    pub const fn new(maintenance_chunks: u64, required_per_batch: u64, staged_chunks: u64) -> Self {
        Self {
            maintenance_chunks,
            required_per_batch,
            staged_chunks,
        }
    }

    /// 可维护集合 `M` 的成员总数上限。
    #[must_use]
    pub const fn maintenance_chunks(self) -> u64 {
        self.maintenance_chunks
    }

    /// 单批 `required` 成员数上限。
    #[must_use]
    pub const fn required_per_batch(self) -> u64 {
        self.required_per_batch
    }

    /// 所有待装配批次中 `required` 成员总数上限。
    #[must_use]
    pub const fn staged_chunks(self) -> u64 {
        self.staged_chunks
    }
}

/// 一次订阅需求的不可变请求快照，半径以 Chunk 为单位。
///
/// 请求表达观察中心、显示半径 `r`、显示范围外必需输入边带 `h`、输入范围外的额外保留半径 `e`、
/// 现有优先级和客户端声明的三项维护计数能力。半径使用完整 `u32` 值域；
/// 本协议层不附加服务端容量策略。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InterestRequest {
    version: InterestVersion,
    center: ChunkKey,
    display_radius: u32,
    required_input_halo: u32,
    retention_extra: u32,
    priority: u8,
    capacity: InterestCapacity,
}

impl InterestRequest {
    /// 构造调用者分配版本的需求快照。
    #[must_use]
    pub const fn new(
        version: InterestVersion,
        center: ChunkKey,
        display_radius: u32,
        required_input_halo: u32,
        retention_extra: u32,
        priority: u8,
        capacity: InterestCapacity,
    ) -> Self {
        Self {
            version,
            center,
            display_radius,
            required_input_halo,
            retention_extra,
            priority,
            capacity,
        }
    }

    /// 订阅内严格递增的需求版本。
    #[must_use]
    pub const fn version(self) -> InterestVersion {
        self.version
    }

    /// 本次需求的观察中心 Chunk。
    #[must_use]
    pub const fn center(self) -> ChunkKey {
        self.center
    }

    /// 显示半径 `r`，单位为 Chunk。
    #[must_use]
    pub const fn display_radius(self) -> u32 {
        self.display_radius
    }

    /// 显示范围外必需输入边带 `h`，单位为 Chunk。
    #[must_use]
    pub const fn required_input_halo(self) -> u32 {
        self.required_input_halo
    }

    /// 必需输入范围外的额外保留半径 `e`，单位为 Chunk。
    #[must_use]
    pub const fn retention_extra(self) -> u32 {
        self.retention_extra
    }

    /// 服务端调度优先级，较小值优先。
    #[must_use]
    pub const fn priority(self) -> u8 {
        self.priority
    }

    /// 客户端声明的维护计数能力，不包含 host 自身的容量策略。
    #[must_use]
    pub const fn capacity(self) -> InterestCapacity {
        self.capacity
    }
}

/// 服务端接纳需求后冻结的有效批准快照。
///
/// 批准保存完整原始请求正文，包含 `center`、`h`、优先级和三项客户端计数能力；另存实际批准的显示半径 `r`
/// 与额外保留半径 `e`，两者可以小于请求值。该值随批次冻结，不随之后的需求或批准变化。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InterestApproval {
    subscription: SubscriptionId,
    request: InterestRequest,
    display_radius: u32,
    retention_extra: u32,
}

impl InterestApproval {
    /// 从已校验的原始请求构造有效批准，完整保留请求正文与三项计数能力，仅允许裁小 `r/e`。
    ///
    /// # Errors
    ///
    /// 任一有效半径大于请求值时返回错误。
    pub fn from_request(
        subscription: SubscriptionId,
        request: InterestRequest,
        display_radius: u32,
        retention_extra: u32,
    ) -> Result<Self, crate::InterestApprovalError> {
        if display_radius > request.display_radius() {
            return Err(crate::InterestApprovalError::DisplayRadiusExceedsRequest);
        }
        if retention_extra > request.retention_extra() {
            return Err(crate::InterestApprovalError::RetentionExtraExceedsRequest);
        }
        Ok(Self {
            subscription,
            request,
            display_radius,
            retention_extra,
        })
    }

    /// 获得该批准的订阅身份。
    #[must_use]
    pub const fn subscription(self) -> SubscriptionId {
        self.subscription
    }

    /// 产生该批准的原始请求版本。
    #[must_use]
    pub const fn request_version(self) -> InterestVersion {
        self.request.version()
    }

    /// 产生该批准的原始需求正文，包括客户端声明的三项计数能力。
    #[must_use]
    pub const fn request(self) -> InterestRequest {
        self.request
    }

    /// 服务端校验并保留的观察中心 Chunk。
    #[must_use]
    pub const fn center(self) -> ChunkKey {
        self.request.center()
    }

    /// 服务端实际批准的显示半径 `r`。
    #[must_use]
    pub const fn display_radius(self) -> u32 {
        self.display_radius
    }

    /// 原样满足供给能力的必需输入边带 `h`。
    #[must_use]
    pub const fn required_input_halo(self) -> u32 {
        self.request.required_input_halo()
    }

    /// 服务端实际批准的额外保留半径 `e`。
    #[must_use]
    pub const fn retention_extra(self) -> u32 {
        self.retention_extra
    }

    /// 原样保留的服务端调度优先级，较小值优先。
    #[must_use]
    pub const fn priority(self) -> u8 {
        self.request.priority()
    }

    /// 批次沿用的客户端维护计数能力。
    #[must_use]
    pub const fn capacity(self) -> InterestCapacity {
        self.request.capacity()
    }

    fn matches_request(self, request: InterestRequest) -> bool {
        self.request == request
            && self.display_radius <= request.display_radius()
            && self.retention_extra <= request.retention_extra()
    }
}

/// 服务端拒绝需求的明确原因。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterestRejection {
    /// 服务端计数或驻留资源不足，本次版本已处理且现有批准继续有效。
    Capacity,
    /// 请求中心的空间或必需输入边带不符合服务端协议供给合同。
    InvalidRequest,
    /// 同一版本已经绑定其他请求正文，本次正文冲突且不改变现有批准。
    VersionConflict,
}

/// 服务端处理一个需求后的结果。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterestOutcome {
    /// 本次需求成为当前有效批准。
    Accepted,
    /// 本次需求被拒绝，结果携带原因并继续报告当前有效批准。
    Rejected(InterestRejection),
}

/// 最新已处理需求及当前有效批准。
///
/// `processed_version` 是服务端处理进度：同版本结果可幂等重送，接收方忽略低于已处理进度的旧结果。
/// `Capacity` 与 `InvalidRequest` 拒绝保留更早批准或明确无批准；`VersionConflict` 可保留更早批准，也可保留同版本但不同正文的成功批准。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InterestResponse {
    subscription: SubscriptionId,
    processed_version: InterestVersion,
    outcome: InterestOutcome,
    approved: Option<InterestApproval>,
}

impl InterestResponse {
    /// 构造与版本关系一致的服务端结果。
    ///
    /// 接纳结果必须携带同订阅、同版本且映射原始请求正文的批准。`Capacity` 与 `InvalidRequest` 拒绝可不携带批准，
    /// 或携带较早批准；`VersionConflict` 可不携带批准、携带较早批准，或携带正文不同的同版本批准。
    ///
    /// # Errors
    ///
    /// 批准订阅不匹配、接纳结果缺少当前批准或批准与请求不一致、拒绝结果携带非旧批准、
    /// `VersionConflict` 携带未来批准或相同正文批准时返回错误。
    pub fn new(
        subscription: SubscriptionId,
        processed_request: InterestRequest,
        outcome: InterestOutcome,
        approved: Option<InterestApproval>,
    ) -> Result<Self, InterestResponseError> {
        let processed_version = processed_request.version();
        if let Some(approval) = approved
            && approval.subscription() != subscription
        {
            return Err(InterestResponseError::SubscriptionMismatch);
        }
        match (outcome, approved) {
            (InterestOutcome::Accepted, Some(approval))
                if approval.request_version() == processed_version =>
            {
                if !approval.matches_request(processed_request) {
                    return Err(InterestResponseError::AcceptedApprovalMismatch);
                }
            }
            (InterestOutcome::Accepted, Some(_)) => {
                return Err(InterestResponseError::AcceptedVersionMismatch);
            }
            (InterestOutcome::Accepted, None) => {
                return Err(InterestResponseError::AcceptedWithoutApproval);
            }
            (
                InterestOutcome::Rejected(
                    InterestRejection::Capacity | InterestRejection::InvalidRequest,
                ),
                Some(approval),
            ) if approval.request_version() >= processed_version => {
                return Err(InterestResponseError::RejectedApprovalNotOlder);
            }
            (InterestOutcome::Rejected(InterestRejection::VersionConflict), Some(approval))
                if approval.request_version() > processed_version =>
            {
                return Err(InterestResponseError::ConflictApprovalAfterProcessedVersion);
            }
            (InterestOutcome::Rejected(InterestRejection::VersionConflict), Some(approval))
                if approval.request_version() == processed_version
                    && approval.request() == processed_request =>
            {
                return Err(InterestResponseError::ConflictApprovalMatchesRequest);
            }
            (
                InterestOutcome::Rejected(
                    InterestRejection::Capacity
                    | InterestRejection::InvalidRequest
                    | InterestRejection::VersionConflict,
                ),
                None | Some(_),
            ) => {}
        }
        Ok(Self {
            subscription,
            processed_version,
            outcome,
            approved,
        })
    }

    /// 所属订阅生命周期。
    #[must_use]
    pub const fn subscription(self) -> SubscriptionId {
        self.subscription
    }

    /// 服务端已经处理到的最新请求版本。
    #[must_use]
    pub const fn processed_version(self) -> InterestVersion {
        self.processed_version
    }

    /// 该版本请求的处理结果。
    #[must_use]
    pub const fn outcome(self) -> InterestOutcome {
        self.outcome
    }

    /// 当前有效的成功批准；首次拒绝时明确为 `None`。
    #[must_use]
    pub const fn approved(self) -> Option<InterestApproval> {
        self.approved
    }
}
