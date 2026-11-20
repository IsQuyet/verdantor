use std::collections::BTreeMap;

use content::ContentId;
use space::ChunkKey;

use crate::{HoldingBoundary, HoldingDigest, HoldingDigestBuilder, HoldingEntry, HoldingError};

type OrderKey = (u32, [i64; 3]);

/// 已冻结且按规范排序的完整持有账，可在保持同一摘要的前提下分段读取。
#[derive(Debug)]
pub struct HoldingInventory {
    entries: Vec<HoldingEntry>,
    digest: HoldingDigest,
}

impl HoldingInventory {
    /// 完整持有账的规范摘要。
    #[must_use]
    pub const fn digest(&self) -> HoldingDigest {
        self.digest
    }

    /// 规范排序的全部元数据，页切分由调用方的传输 credit 决定。
    #[must_use]
    pub fn entries(&self) -> &[HoldingEntry] {
        &self.entries
    }

    /// 按非空分页 credit 借用下一段元数据，偏移必须位于完整清单中。
    ///
    /// # Errors
    ///
    /// 偏移无法表示、超出清单或位于末尾时返回分页范围错误。
    pub fn page(
        &self,
        offset: u64,
        credit: std::num::NonZeroU32,
    ) -> Result<&[HoldingEntry], HoldingError> {
        let offset = usize::try_from(offset).map_err(|_| HoldingError::InvalidPage)?;
        if offset >= self.entries.len() {
            return Err(HoldingError::InvalidPage);
        }
        let count = usize::try_from(credit.get()).map_err(|_| HoldingError::InvalidPage)?;
        let len = count.min(self.entries.len() - offset);
        Ok(&self.entries[offset..offset + len])
    }

    /// 清单内联对象与实际输出容量的逻辑费用，不含分配器开销。
    #[must_use]
    pub fn retained_bytes(&self) -> Option<usize> {
        size_of::<Self>().checked_add(
            self.entries
                .capacity()
                .checked_mul(size_of::<HoldingEntry>())?,
        )
    }
}

/// 将无序元数据按预算收集、排序并计算摘要；输入阶段由调用方逐项推进。
///
/// 构建器只保存元数据。冻结载荷根、输入迭代器和并发轮数由各状态所有者计费。
#[derive(Debug)]
pub struct HoldingInventoryBuilder {
    sorted: BTreeMap<OrderKey, HoldingEntry>,
    entries: Vec<HoldingEntry>,
    digest: Box<HoldingDigestBuilder>,
    limit: usize,
    stage: BuildStage,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BuildStage {
    Collecting,
    Output,
    Retiring,
}

impl HoldingInventoryBuilder {
    /// 建立有界构建器，预留完整输出容量，使逐步推进时无需搬迁已有输出。
    ///
    /// # Errors
    ///
    /// 输出容量无法表示或分配失败时返回容量错误。
    pub fn new(
        content: ContentId,
        boundary: HoldingBoundary,
        limit: usize,
    ) -> Result<Self, HoldingError> {
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(limit)
            .map_err(|_| HoldingError::Capacity)?;
        Ok(Self {
            sorted: BTreeMap::new(),
            entries,
            digest: Box::new(HoldingDigestBuilder::new(content, boundary)),
            limit,
            stage: BuildStage::Collecting,
        })
    }

    /// 构建器、排序键值及完整输出预留的保守费用，不抵扣阶段间可复用空间。
    ///
    /// 树节点指针、分配器和输入冻结根由调用方另行限额；算术溢出时返回 None。
    #[must_use]
    pub fn required_bytes(entries: usize) -> Option<usize> {
        let per_entry =
            size_of::<(OrderKey, HoldingEntry)>().checked_add(size_of::<HoldingEntry>())?;
        size_of::<Self>()
            .checked_add(size_of::<HoldingDigestBuilder>())?
            .checked_add(entries.checked_mul(per_entry)?)
    }

    /// 收集下一项无序元数据。重复和超限均保持此前集合不变。
    ///
    /// # Errors
    ///
    /// 重复区域、条目数量超限，或已经开始有序输出后继续输入时拒绝。
    pub fn insert(&mut self, entry: HoldingEntry) -> Result<(), HoldingError> {
        if self.stage != BuildStage::Collecting {
            return Err(HoldingError::InputFinished);
        }
        let key = order_key(entry.key);
        if self.sorted.contains_key(&key) {
            return Err(HoldingError::InvalidOrder);
        }
        if self.sorted.len() >= self.limit {
            return Err(HoldingError::Capacity);
        }
        self.sorted.insert(key, entry);
        Ok(())
    }

    /// 输入结束后，最多消费指定条数的排序与哈希工作，返回是否已全部完成。
    ///
    /// 调用方从首次推进起停止插入，零预算仅观察完成状态。
    ///
    /// # Errors
    ///
    /// 条目的运行或观察事实无效时拒绝该项；此前已经处理的前缀仍保留。
    pub fn advance(&mut self, work: usize) -> Result<bool, HoldingError> {
        if self.stage == BuildStage::Retiring {
            return Err(HoldingError::InputFinished);
        }
        if work == 0 {
            return Ok(self.sorted.is_empty());
        }
        self.stage = BuildStage::Output;
        for _ in 0..work {
            let Some((&key, &entry)) = self.sorted.first_key_value() else {
                break;
            };
            self.digest.push(entry)?;
            self.sorted.remove(&key);
            self.entries.push(entry);
        }
        Ok(self.sorted.is_empty())
    }

    /// 当前内联对象、排序键值和实际输出容量的逻辑费用。
    ///
    /// 树节点指针与分配器开销另由条目限额约束。
    #[must_use]
    pub fn retained_bytes(&self) -> Option<usize> {
        let sorted = self
            .sorted
            .len()
            .checked_mul(size_of::<(OrderKey, HoldingEntry)>())?;
        let output = self
            .entries
            .capacity()
            .checked_mul(size_of::<HoldingEntry>())?;
        size_of::<Self>()
            .checked_add(size_of::<HoldingDigestBuilder>())?
            .checked_add(sorted)?
            .checked_add(output)
    }

    /// 停止构建后分预算退役树和输出，清理期间保持输入关闭。
    pub fn retire_step(&mut self, work: usize) -> bool {
        self.stage = BuildStage::Retiring;
        let mut remaining = work;
        while remaining > 0 && self.sorted.pop_first().is_some() {
            remaining -= 1;
        }
        let next_len = self.entries.len().saturating_sub(remaining);
        self.entries.truncate(next_len);
        self.sorted.is_empty() && self.entries.is_empty()
    }

    /// 取出已完成的完整清单；尚有排序工作时退还构建器。
    ///
    /// # Errors
    ///
    /// 未消费完收集的全部条目时返回原构建器。
    pub fn finish(self) -> Result<HoldingInventory, Self> {
        if self.stage == BuildStage::Retiring || !self.sorted.is_empty() {
            return Err(self);
        }
        Ok(HoldingInventory {
            entries: self.entries,
            digest: self.digest.finish(),
        })
    }
}

fn order_key(key: ChunkKey) -> OrderKey {
    (key.space().0, key.coords())
}
