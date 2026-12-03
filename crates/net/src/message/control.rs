use std::num::{NonZeroU32, NonZeroU64};

use content::ContentId;
use edit::{EditCommand, OpId};
use space::ChunkKey;
use world_state::{ChunkRevisionId, ChunkTarget, SavedWatermark, WorldId};

use crate::{
    AuditEnd, AuditId, AuditOutcome, BatchId, BatchManifest, CacheEntry, EditOutcome,
    HoldingBoundary, HoldingDigest, HoldingEntry, InterestRequest, InterestResponse, MotionBatch,
    MotionStream, MovementSwitch, MovementSwitchOutcome, PickIntent, SubscriptionId,
};

/// 客户端通过可靠控制流提出的基础区域需求。
#[derive(Debug, Clone, PartialEq)]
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
    /// 提交一条离散体素编辑命令，由服务端权威校验、发布并回报生效结果。
    SubmitEdit(EditCommand),
    /// 提交由视线选取得到的玩家编辑意图，宿主须复核原命中。
    SubmitPickedEdit {
        /// 会话内唯一并有序的操作号，与普通编辑共用序列。
        op_id: OpId,
        /// 原点击的工具意图与视线依据。
        intent: Box<PickIntent>,
    },
    /// 请求建立当前连接的会话角色。安全落点由宿主在已批准的权威地形上确定。
    SpawnCharacter,
    /// 交付一段未来固定步输入；后续批次无需等待前一批回执。
    MoveCharacterBatch(MotionBatch),
    /// 本地玩家在此前编辑请求之后发出切换；收到终态回执前暂停新的移动和编辑。
    SwitchMovement(MovementSwitch),
}

/// 服务端可靠有序的完整性控制消息，区域载荷走独立通道。
#[derive(Debug, Clone, PartialEq)]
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
    /// 对发起方单条编辑请求的权威生效、无变化或拒绝回执。
    EditOutcome {
        /// 发起方分配的会话内操作号。
        op_id: OpId,
        /// 权威处理结果。
        outcome: EditOutcome,
    },
    /// 服务端已确认耐久的完整提交前缀，新会话先发当前初值、后续单调推进。
    SavedWatermark(SavedWatermark),
    /// 会话角色的出生结果或固定步运动进度，与区域事实同序交付。
    CharacterStream(Box<MotionStream>),
    /// 同一会话内当前切换的终态；若建立新行走流，本消息先于其后续进度。
    MovementSwitched(Box<MovementSwitchOutcome>),
}
