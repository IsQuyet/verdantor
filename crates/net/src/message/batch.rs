use std::cmp::Ordering;

use space::ChunkKey;
use world_state::{ChunkUpdate, CommitPoint};

use crate::{BatchId, InterestApproval, ManifestError};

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
