use std::cmp::Ordering;

use content::ContentId;
use space::ChunkKey;
use world_state::{ChunkRevisionId, CommitPoint};

use crate::{BatchId, HoldingError};

/// 持有账摘要的规范编码版本，由两端共享同一实现。
pub const HOLDING_DIGEST_VERSION: u32 = 1;

/// 已实际采用的最后批次及其观察切点，不随接收或候选准备前进。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HoldingBoundary {
    batch: BatchId,
    at: CommitPoint,
}

impl HoldingBoundary {
    /// 绑定同一次完整采用发布的批次与切点。
    #[must_use]
    pub const fn new(batch: BatchId, at: CommitPoint) -> Self {
        Self { batch, at }
    }

    /// 最后实际采用的完整批次。
    #[must_use]
    pub const fn batch(self) -> BatchId {
        self.batch
    }

    /// 该批次发布的组观察切点。
    #[must_use]
    pub const fn at(self) -> CommitPoint {
        self.at
    }
}

/// 一项实际持有声明，包含未维护缓存，版本取自安装时验证的凭据。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HoldingEntry {
    /// 区域的稳定空间身份。
    pub key: ChunkKey,
    /// 安装时保存的完整版本身份。
    pub revision: ChunkRevisionId,
    /// 维护项取组切点，缓存项取退出时冻结的观察切点。
    pub observed: CommitPoint,
}

/// 同一采用边界内完整持有集合的规范摘要，不包含体素载荷。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HoldingDigest {
    count: u64,
    hash: [u8; 32],
}

impl HoldingDigest {
    /// 实际持有的唯一区域总数。
    #[must_use]
    pub const fn count(self) -> u64 {
        self.count
    }

    /// 完整的 256 位摘要。
    #[must_use]
    pub const fn bytes(self) -> [u8; 32] {
        self.hash
    }
}

/// 按规范顺序增量消费持有条目，调用方可按自己的工作预算跨帧推进。
///
/// 顺序为 `(space, x, y, z)` 的数值序，分页边界不参与摘要。
/// 摘要绑定格式版本、内容解释身份、世界运行、订阅、最后采用批次及切点。
/// 此构造器只验证元数据结构，持有声明的可信基底资格由服务端另行裁定。
#[derive(Debug)]
pub struct HoldingDigestBuilder {
    boundary: HoldingBoundary,
    hasher: blake3::Hasher,
    previous: Option<ChunkKey>,
    count: u64,
}

impl HoldingDigestBuilder {
    /// 开始一个完整持有集合的摘要；空集合也有绑定上下文的确定摘要。
    #[must_use]
    pub fn new(content: ContentId, boundary: HoldingBoundary) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"Verdantor holding digest\0");
        hasher.update(&HOLDING_DIGEST_VERSION.to_be_bytes());
        hasher.update(&content.bytes());
        let at = boundary.at();
        hasher.update(at.run().world.uuid().as_bytes());
        hasher.update(&at.run().epoch.value().to_be_bytes());
        let batch = boundary.batch();
        hasher.update(batch.subscription().session().uuid().as_bytes());
        hasher.update(&batch.subscription().serial().get().to_be_bytes());
        hasher.update(&batch.serial().get().to_be_bytes());
        hasher.update(&at.seq().value().to_be_bytes());
        Self {
            boundary,
            hasher,
            previous: None,
            count: 0,
        }
    }

    /// 追加下一个严格递增的持有条目，失败时保留此前摘要状态。
    ///
    /// # Errors
    ///
    /// 重复或逆序键、不同运行、晚于组切点的观察事实以及计数耗尽均被拒绝。
    pub fn push(&mut self, entry: HoldingEntry) -> Result<(), HoldingError> {
        if self.previous.is_some_and(|previous| {
            (previous.space().0, previous.coords()) >= (entry.key.space().0, entry.key.coords())
        }) {
            return Err(HoldingError::InvalidOrder);
        }
        match entry.observed.compare(self.boundary.at()) {
            Err(_) => return Err(HoldingError::RunMismatch),
            Ok(Ordering::Greater) => return Err(HoldingError::FutureObservation),
            Ok(Ordering::Less | Ordering::Equal) => {}
        }
        let count = self
            .count
            .checked_add(1)
            .ok_or(HoldingError::CountExhausted)?;
        self.hasher.update(&entry.key.space().0.to_be_bytes());
        for coord in entry.key.coords() {
            self.hasher.update(&coord.to_be_bytes());
        }
        self.hasher.update(&entry.revision.bytes());
        self.hasher
            .update(&entry.observed.seq().value().to_be_bytes());
        self.previous = Some(entry.key);
        self.count = count;
        Ok(())
    }

    /// 完成整个集合的摘要，最终总数同样进入规范编码。
    #[must_use]
    pub fn finish(mut self) -> HoldingDigest {
        self.hasher.update(&self.count.to_be_bytes());
        HoldingDigest {
            count: self.count,
            hash: *self.hasher.finalize().as_bytes(),
        }
    }
}
