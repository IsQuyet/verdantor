use std::{cmp::Ordering, fmt};

use space::{ChunkKey, VoxelBox};
use world_state::{ChunkSnapshot, CommitPoint, StateError};

use crate::{BatchId, SubscriptionId};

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
}
impl BatchChange {
    /// 本批完成后的组观察切点。
    #[must_use]
    pub const fn target(self) -> CommitPoint {
        match self {
            Self::Snapshot { at } => at,
            Self::Delta { target, .. } => target,
        }
    }
}

/// 清单不满足完整性模型，不能进入传输或装配。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ManifestError {
    /// 同一结果不能在必要集合中出现两次。
    DuplicateChunk,
    /// 增量目标必须严格晚于同运行基底。
    InvalidProgress,
    /// 基底与目标不属于同一世界运行。
    State(StateError),
}
impl fmt::Display for ManifestError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateChunk => formatter.write_str("事务清单包含重复区域"),
            Self::InvalidProgress => formatter.write_str("增量目标必须晚于基底"),
            Self::State(error) => write!(formatter, "事务清单来源错误：{error}"),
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

/// 本订阅必须共同采用的基础区域结果，清单通过可靠有序控制流传递。
///
/// 当前投影为基础 Chunk。后续其他原子确认记录须扩展清单及装配，
/// 不能另开独立安装路径绕过本批完整性。空集合允许仅推进观察切点。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchManifest {
    id: BatchId,
    change: BatchChange,
    required: Box<[ChunkKey]>,
}
impl BatchManifest {
    /// 构造唯一、按空间身份排序的必要集合。
    ///
    /// # Errors
    ///
    /// 重复区域、增量不前进或跨运行时拒绝，不静默去重或修正切点。
    pub fn new(
        id: BatchId,
        change: BatchChange,
        mut required: Vec<ChunkKey>,
    ) -> Result<Self, ManifestError> {
        if let BatchChange::Delta { base, target } = change
            && target.compare(base).map_err(ManifestError::State)? != Ordering::Greater
        {
            return Err(ManifestError::InvalidProgress);
        }
        required.sort_unstable_by_key(chunk_order);
        if required.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(ManifestError::DuplicateChunk);
        }
        Ok(Self {
            id,
            change,
            required: required.into_boxed_slice(),
        })
    }

    /// 本批身份。
    #[must_use]
    pub const fn id(&self) -> BatchId {
        self.id
    }

    /// 快照或增量的适用关系。
    #[must_use]
    pub const fn change(&self) -> BatchChange {
        self.change
    }

    /// 当前投影中必须共同采用的基础 Chunk。
    #[must_use]
    pub fn required(&self) -> &[ChunkKey] {
        &self.required
    }

    /// 按清单规范顺序查找一个必要区域，不为每个到达结果线性扫描整组。
    #[must_use]
    pub fn contains(&self, key: ChunkKey) -> bool {
        self.required
            .binary_search_by_key(&chunk_order(&key), chunk_order)
            .is_ok()
    }
}

fn chunk_order(key: &ChunkKey) -> (u32, [i64; 3]) {
    (key.space().0, key.coords())
}

/// 一个批次内的区域最终结果，不因单条流完成就成为确认状态。
///
/// 事务增量当前交付变化区域的完整结果，不是编辑命令重放或 Brick 差量编码。
/// 快照与事务增量由对应清单明确区分，区域最近变化不得晚于清单目标切点。
#[derive(Debug, Clone)]
pub struct ChunkResult {
    /// 对应的订阅与批次。
    pub batch: BatchId,
    /// 不可变载荷及完整来源，装配器仍须检查其适用关系。
    pub snapshot: ChunkSnapshot,
}

/// 客户端通过可靠控制流提出的基础区域需求。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClientControl {
    /// 新订阅生命周期，加载范围与滞回范围由服务端校验和接纳。
    Subscribe {
        /// 客户端本次分配的订阅身份。
        subscription: SubscriptionId,
        /// 希望载入的范围。
        load: VoxelBox,
        /// 保留已载入区域的范围。
        retention: VoxelBox,
        /// 较小值优先。
        priority: u8,
    },
    /// 取消整个订阅生命周期，不删改在途事务的必要集合。
    Cancel(SubscriptionId),
    /// 当前组无法继续装配，需要为该组建立新的完整快照边界。
    Resync(SubscriptionId),
}

/// 服务端可靠有序的完整性控制消息，区域载荷走独立通道。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServerControl {
    /// 完整批次清单。
    Manifest(BatchManifest),
    /// 取消本批，本订阅须重新同步，不能把缺失项视为空区域。
    Cancelled(BatchId),
}
