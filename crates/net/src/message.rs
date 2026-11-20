use std::{
    cmp::Ordering,
    num::{NonZeroU32, NonZeroU64},
};

use content::ContentId;
use space::ChunkKey;
use world_state::{ChunkRevisionId, ChunkTarget, ChunkUpdate, CommitPoint, WorldId};

use crate::{
    AuditEnd, AuditId, AuditOutcome, BatchId, CacheEntry, HoldingBoundary, HoldingDigest,
    HoldingEntry, InterestResponseError, InterestVersion, ManifestError, SubscriptionId,
};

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

/// 一个批次的适用基底与目标观察切点，不以区域最近变化充当整组切点。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchChange {
    /// 一致快照组，完整替换本订阅的区域集合。
    Snapshot {
        /// 取得该组数据的世界观察切点。
        at: CommitPoint,
    },
    /// 从已确认基底前进的事务结果，未列出的区域保持不变。
    Delta {
        /// 必须已采用的观察切点。
        base: CommitPoint,
        /// 完整采用本批后到达的观察切点。
        target: CommitPoint,
    },
    /// 维护与持有交接，退出项在基底切点结束维护，保留项共同推进目标切点。
    ///
    /// 允许维护集合和切点都不变、仅重新交付已丢弃载荷，不要求伪造范围变化。
    Range {
        /// 已确认维护集合的观察切点。
        base: CommitPoint,
        /// 交接后的观察切点，可以与基底相同。
        target: CommitPoint,
    },
}

impl BatchChange {
    /// 本批完成后的组观察切点。
    #[must_use]
    pub const fn target(self) -> CommitPoint {
        match self {
            Self::Snapshot { at } => at,
            Self::Delta { target, .. } | Self::Range { target, .. } => target,
        }
    }
}

/// 本订阅必须共同采用的基础区域结果与其冻结批准上下文，清单通过可靠有序控制流传递。
///
/// 当前投影为基础 Chunk。后续其他原子确认记录须扩展清单及装配，
/// 不能另开独立安装路径绕过本批完整性。空集合允许仅推进观察切点。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchManifest {
    id: BatchId,
    change: BatchChange,
    approval: Box<InterestApproval>,
    membership: Box<Membership>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Membership {
    required: Box<[ChunkKey]>,
    unmaintained: Box<[ChunkKey]>,
}

impl BatchManifest {
    /// 构造唯一、按空间身份排序的必要集合。
    ///
    /// # Errors
    ///
    /// 批准订阅不匹配、重复区域、内容增量不前进、范围交接后退或跨运行时拒绝，不静默修正。
    pub fn new(
        id: BatchId,
        change: BatchChange,
        approval: InterestApproval,
        required: Vec<ChunkKey>,
    ) -> Result<Self, ManifestError> {
        Self::from_boxed(
            id,
            change,
            approval,
            required.into_boxed_slice(),
            Box::new([]),
        )
    }

    /// 从调用者已经接纳费用的自有列表构造清单，原地规范排序，不复制列表。
    ///
    /// 分配包含固定大小的目录对象和批准快照，列表由调用者原样移交；费用可以通过
    /// [`Self::heap_bytes_for_counts`] 在构造之前核准。
    ///
    /// # Errors
    ///
    /// 与普通构造共用切点、订阅映射、唯一性和成员冲突校验；退出列表只适用于范围交接。
    pub fn from_boxed(
        id: BatchId,
        change: BatchChange,
        approval: InterestApproval,
        mut required: Box<[ChunkKey]>,
        mut unmaintained: Box<[ChunkKey]>,
    ) -> Result<Self, ManifestError> {
        if approval.subscription() != id.subscription() {
            return Err(ManifestError::ApprovalSubscriptionMismatch);
        }
        validate_change(change)?;
        if !matches!(change, BatchChange::Range { .. }) && !unmaintained.is_empty() {
            return Err(ManifestError::ConflictingMembership);
        }
        for keys in [&mut required, &mut unmaintained] {
            keys.sort_unstable_by_key(chunk_order);
            if keys.windows(2).any(|pair| pair[0] == pair[1]) {
                return Err(ManifestError::DuplicateChunk);
            }
        }
        if unmaintained.iter().any(|key| {
            required
                .binary_search_by_key(&chunk_order(key), chunk_order)
                .is_ok()
        }) {
            return Err(ManifestError::ConflictingMembership);
        }
        Ok(Self {
            id,
            change,
            approval: Box::new(approval),
            membership: Box::new(Membership {
                required,
                unmaintained,
            }),
        })
    }

    /// 按两份列表的精确元素数预测目录与批准快照的堆费用，不分配或构造清单。
    #[must_use]
    pub fn heap_bytes_for_counts(required: usize, unmaintained: usize) -> Option<usize> {
        required
            .checked_add(unmaintained)?
            .checked_mul(size_of::<ChunkKey>())?
            .checked_add(size_of::<Membership>())?
            .checked_add(size_of::<InterestApproval>())
    }

    /// 构造维护范围交接，退出集合与必要结果必须各自唯一且不相交。
    ///
    /// # Errors
    ///
    /// 批准订阅不匹配、切点后退、跨运行、重复区域或同时声明退出和更新时拒绝。
    pub fn range(
        id: BatchId,
        base: CommitPoint,
        target: CommitPoint,
        approval: InterestApproval,
        required: Vec<ChunkKey>,
        unmaintained: Vec<ChunkKey>,
    ) -> Result<Self, ManifestError> {
        Self::from_boxed(
            id,
            BatchChange::Range { base, target },
            approval,
            required.into_boxed_slice(),
            unmaintained.into_boxed_slice(),
        )
    }

    /// 本批在基底切点结束维护的区域，通知本身不等于客户端已经丢弃。
    #[must_use]
    pub fn unmaintained(&self) -> &[ChunkKey] {
        &self.membership.unmaintained
    }

    /// 清单自身拥有的批准快照、目录对象和列表字节，不含清单内联字段或分配器开销。
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        size_of_val(self.approval.as_ref())
            + size_of::<Membership>()
            + size_of_val(self.required())
            + size_of_val(self.unmaintained())
    }

    /// 本批身份。
    #[must_use]
    pub const fn id(&self) -> BatchId {
        self.id
    }

    /// 本批冻结时采用的不可变有效批准快照。
    #[must_use]
    pub fn approval(&self) -> InterestApproval {
        *self.approval
    }

    /// 快照或增量的适用关系。
    #[must_use]
    pub const fn change(&self) -> BatchChange {
        self.change
    }

    /// 当前投影中必须共同采用的基础 Chunk。
    #[must_use]
    pub fn required(&self) -> &[ChunkKey] {
        &self.membership.required
    }

    /// 按清单规范顺序查找一个必要区域，不为每个到达结果线性扫描整组。
    #[must_use]
    pub fn contains(&self, key: ChunkKey) -> bool {
        self.membership
            .required
            .binary_search_by_key(&chunk_order(&key), chunk_order)
            .is_ok()
    }
}

fn validate_change(change: BatchChange) -> Result<(), ManifestError> {
    match change {
        BatchChange::Snapshot { .. } => Ok(()),
        BatchChange::Delta { base, target } => {
            if target.compare(base).map_err(ManifestError::State)? != Ordering::Greater {
                return Err(ManifestError::InvalidProgress);
            }
            Ok(())
        }
        BatchChange::Range { base, target } => {
            if target.compare(base).map_err(ManifestError::State)? == Ordering::Less {
                return Err(ManifestError::InvalidProgress);
            }
            Ok(())
        }
    }
}

fn chunk_order(key: &ChunkKey) -> (u32, [i64; 3]) {
    (key.space().0, key.coords())
}

/// 一个批次内的冻结区域目标，以完整载荷或已确认基底上的 Brick 补丁交付。
///
/// 两种编码共用同一目标验证与原子采用屏障，不因单条流完成就成为确认状态。
/// 区域最近变化不得晚于清单目标切点，补丁缺失基底时仅补齐本批冻结目标。
#[derive(Debug, Clone)]
pub struct ChunkResult {
    /// 对应的订阅与批次。
    pub batch: BatchId,
    /// 自有载荷及完整目标描述，装配器仍须检查批次适用关系。
    pub update: ChunkUpdate,
}

/// 客户端通过可靠控制流提出的基础区域需求。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClientControl {
    /// 在首条订阅之前声明本连接唯一一次可选缓存报价，无候选时可省略。
    ///
    /// 完整清单只提供交付提示，不更新持有账。服务端接纳全部条目后才启用，
    /// 连接的会话身份隔离旧报价；重复报价或订阅开始后重新报价属于协议错误。
    CacheOffer {
        /// 候选所属的稳定世界身份。
        world: WorldId,
        /// 缓存编号所依据的编译内容解释上下文。
        content: ContentId,
        /// 完整清单的条目总数，不含旧运行的观察切点与版本资格。
        entries: u64,
        /// 客户端能够响应的最大分页 credit。
        page_entries: NonZeroU32,
    },
    /// 对缓存报价唯一未结清分页 credit 的精确响应，不消耗事实号。
    ///
    /// 偏移严格连续，长度等于 credit 与剩余条目数的较小值。完整清单每个键
    /// 只出现一次，条目顺序不参与内容身份，接收方仍须检查重复和容量。
    CachePage {
        /// 完整清单中的首项偏移。
        offset: u64,
        /// 本页拥有的区域定位与逻辑载荷身份。
        entries: Box<[CacheEntry]>,
    },
    /// 新订阅生命周期，服务端按版本校验并接纳需求。
    Subscribe {
        /// 客户端本次分配的订阅身份。
        subscription: SubscriptionId,
        /// 首个版本化空间需求。
        request: InterestRequest,
    },
    /// 更新现有订阅的最新版本化需求，不撤销已经发出的批次或改变其必要集合。
    UpdateInterest {
        /// 保持不变的订阅身份。
        subscription: SubscriptionId,
        /// 新版本需求；版本在此订阅内严格递增。
        request: InterestRequest,
    },
    /// 客户端已原子采用完整批次，接收和候选准备不能产生此事实。
    Installed {
        /// 连接内连续递增的客户端事实顺序，不是世界提交号。
        fact: NonZeroU64,
        /// 已实际采用的批次。
        batch: BatchId,
        /// 本次采用屏障同时实际丢弃的退出区域，不含仍保留的缓存。
        discarded: Box<[ChunkKey]>,
    },
    /// 客户端实际丢弃载荷，维护合同保持不变，仍需要的区域由服务端补齐。
    Discarded {
        /// 与安装共用的连接内连续事实顺序。
        fact: NonZeroU64,
        /// 持有账所属订阅。
        subscription: SubscriptionId,
        /// 已实际丢弃的唯一区域集合。
        keys: Box<[ChunkKey]>,
    },
    /// 本批某区域缺少补丁基底或缓存载荷验证失败，请补发同一冻结目标的完整载荷。
    ///
    /// 本请求不推进连续事实号。每个批次、区域和目标至多提出一次，背压时保留请求，
    /// 重复请求不创建多个修复结果，也不延长等待期限。单项回退保留本批其他已验证结果。
    MissingBase {
        /// 仍在等待完整采用的批次。
        batch: BatchId,
        /// 缺少匹配基底或可用缓存载荷的必要区域。
        key: ChunkKey,
        /// 请求修复的精确冻结目标，不接受不同目标的全量覆盖。
        target: ChunkRevisionId,
    },
    /// 本订阅冻结持有账的摘要屏障，排在此前全部实际事实之后，不消耗事实号。
    AuditFrozen {
        /// 服务端分配的审计身份。
        round: AuditId,
        /// 本轮冻结的实际采用边界。
        boundary: HoldingBoundary,
        /// 屏障入队时已实际发生的连接级事实前缀，None 表示尚无事实。
        through: Option<NonZeroU64>,
        /// 同一冻结根的完整持有摘要。
        digest: HoldingDigest,
        /// 客户端可响应的单页最大条目数。
        page_entries: NonZeroU32,
    },
    /// 对唯一未结清分页 credit 的精确响应，不推进事实前缀。
    AuditPage {
        /// 当前审计身份。
        round: AuditId,
        /// 规范有序清单中的首项偏移。
        offset: u64,
        /// 长度精确等于 credit 与剩余条目数的较小值。
        entries: Box<[HoldingEntry]>,
    },
    /// 本轮客户端结束屏障，恢复或退役消息必须位于该屏障之后。
    AuditEnded {
        /// 仍保留旧订阅路由的审计身份。
        round: AuditId,
        /// 正常确认结束或客户端请求停止。
        end: AuditEnd,
    },
    /// 取消整个订阅生命周期，不删改在途事务的必要集合。
    Cancel(SubscriptionId),
    /// 当前组无法继续装配，需要为该组建立新的完整快照边界。
    Resync(SubscriptionId),
}

/// 服务端可靠有序的完整性控制消息，区域载荷走独立通道。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServerControl {
    /// 请求缓存完整清单的下一页，任一时刻只有一个未结清 credit。
    CacheRead {
        /// 完整清单中的下一项偏移。
        offset: u64,
        /// 本页条目上限，不超过客户端声明及服务端分页与逐 tick 工作预算。
        credit: NonZeroU32,
    },
    /// 本连接的缓存报价阶段完成，此后客户端可以发送普通订阅。
    CacheReady {
        /// 全部报价已接纳时为 true；容量不足放弃本轮报价时为 false，仍正常供给 Full。
        accepted: bool,
    },
    /// 缓存命中时交付本批必要区域的当前冻结目标，省略重复逻辑载荷。
    ///
    /// 该消息只提供候选目标。客户端须验证实际缓存载荷，失败时请求同一冻结目标的
    /// Full，保留其他已验证命中。所有必要结果仍随完整清单共同采用。
    CachedTarget {
        /// 对应的订阅与批次。
        batch: BatchId,
        /// 拥有完整来源与历史的冻结描述符，不含逻辑载荷或旧运行的确认资格。
        target: Box<ChunkTarget>,
    },
    /// 最新已处理需求的结果及当前仍有效的成功批准。
    InterestResult(Box<InterestResponse>),
    /// 完整批次清单。
    Manifest(BatchManifest),
    /// 取消本批，本订阅须重新同步，不能把缺失项视为空区域。
    Cancelled(BatchId),
    /// 在已完成供给和采用回执的边界冻结一个订阅，其他订阅继续推进。
    AuditBegin {
        /// 本连接内唯一活跃审计身份。
        round: AuditId,
        /// 服务端期望的实际采用边界。
        boundary: HoldingBoundary,
    },
    /// 从同一冻结持有目录读取下一页，任一时刻只有一个未结清 credit。
    AuditRead {
        /// 当前审计身份。
        round: AuditId,
        /// 规范有序目录中的下一项偏移。
        offset: u64,
        /// 本页最大条目数。
        credit: NonZeroU32,
    },
    /// 本轮已有最终结果，客户端须追加结束屏障，服务端继续保持供给门控。
    AuditFinish {
        /// 当前审计身份。
        round: AuditId,
        /// 已发生的最终结果。
        outcome: AuditOutcome,
    },
    /// 服务端已收到结束屏障并释放供给门控，客户端可结束冻结或继续退役。
    AuditClosed {
        /// 已完成的审计身份。
        round: AuditId,
        /// 最终结果，已经重建的持有账不会因后到停止请求回滚。
        outcome: AuditOutcome,
    },
}
