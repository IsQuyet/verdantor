use edit::EditErrorKind;
use interaction::Action;
use query::VoxelPick;
use space::{ChunkKey, Frame};
use world_state::CommitPoint;

/// 玩家点击时的视线输入，方向以世界轴表示，长度由宿主规则确定。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EditAim {
    /// 以宿主当前的权威角色眼位为起点。
    Character {
        /// 客户端瞄准方向，宿主在求交前校验并归一化。
        direction: [f64; 3],
    },
    /// 使用本地应用相机的眼位；仅限宿主显式接纳的进程内飞行模式。
    LocalCamera {
        /// 眼位所用的区块参考系。
        frame: Frame,
        /// 相对参考系原点的眼位，单位为 L0 格。
        eye: [f64; 3],
        /// 客户端瞄准方向，宿主在求交前校验并归一化。
        direction: [f64; 3],
    },
}

/// 玩家点击时的工具意图与选取依据，宿主重算后才生成权威命令。
#[derive(Debug, Clone, PartialEq)]
pub struct PickIntent {
    /// 可由宿主校验的视线输入。
    pub aim: EditAim,
    /// 客户端当前高亮所依据的命中，不能作为权威地形事实。
    pub expected: VoxelPick,
    /// 施加于该命中的工具意图。
    pub action: Action,
}

/// 服务端拒绝一条编辑命令的协议级原因，不暴露内部运行层错误类型。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditRejectReason {
    /// 目标或前置条件所在区域当前未驻留。
    NotResident(ChunkKey),
    /// 命令的空间、形状、体积或内容不合法。
    InvalidContent,
    /// 目标列已存在内容，放置不会隐式覆盖。
    TargetOccupied,
    /// 放置后的三列组合违反内容共存规则。
    CoexistenceConflict,
    /// 命令声明的前置条件与当前世界状态不符。
    PreconditionFailed,
    /// 并发复核检测到读写集失配。
    Conflict,
    /// 驻留数量或载荷字节预算不足。
    Capacity,
    /// 存储待落盘队列背压，暂不接纳新持久变更。
    Backpressure,
    /// 存储处于保存故障状态，已暂停新的持久写入。
    SaveFault,
    /// 客户端或区域内容身份与服务端运行不匹配。
    ContentMismatch,
}

impl From<EditErrorKind> for EditRejectReason {
    fn from(value: EditErrorKind) -> Self {
        match value {
            EditErrorKind::NotResident(key) => Self::NotResident(key),
            EditErrorKind::ContentMismatch => Self::ContentMismatch,
            EditErrorKind::InvalidCommand => Self::InvalidContent,
            EditErrorKind::TargetOccupied => Self::TargetOccupied,
            EditErrorKind::CoexistenceConflict => Self::CoexistenceConflict,
            EditErrorKind::PreconditionFailed => Self::PreconditionFailed,
        }
    }
}

/// 服务端对单条编辑请求的权威处理结论。
///
/// `Applied` 仅表示服务端已完成权威提交，不表示客户端已接收并采用包含该提交的完整视图。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditOutcome {
    /// 编辑已在服务端原子提交于指定切点。
    Applied {
        /// 本次编辑推进到的权威世界提交切点。
        at: CommitPoint,
    },
    /// 命令合法但未产生逻辑净变化，未分配新提交号。
    NoChange,
    /// 命令被拒绝，权威世界保持原状。
    Rejected(EditRejectReason),
}
