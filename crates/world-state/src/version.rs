use std::cmp::Ordering;

use crate::{StateError, WorldRun};

/// 世界一次运行内的提交序号，0 保留给生成基线。
///
/// 裸序号不提供大小比较，提交顺序通过带运行身份的 [`CommitPoint`] 比较。
///
/// ```compile_fail
/// use world_state::CommitSeq;
/// let _ = CommitSeq::new(1) < CommitSeq::new(2);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CommitSeq(u64);

impl CommitSeq {
    /// 生成基线与初始耐久前缀。
    pub const BASELINE: Self = Self(0);

    /// 构造已声明来源中的序号，运行身份由提交位置携带。
    #[must_use]
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// 显式格式映射与诊断使用的数值。
    #[must_use]
    pub const fn value(self) -> u64 {
        self.0
    }

    /// 分配下一次提交序号。
    ///
    /// # Errors
    ///
    /// 计数耗尽时返回错误，不回绕到生成基线。
    pub fn next(self) -> Result<Self, StateError> {
        self.0
            .checked_add(1)
            .map(Self)
            .ok_or(StateError::CounterExhausted)
    }
}

/// 某一世界运行内的提交位置，也可作为一致快照的切点。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CommitPoint {
    run: WorldRun,
    seq: CommitSeq,
}

impl CommitPoint {
    /// 绑定运行身份与序号。
    #[must_use]
    pub const fn new(run: WorldRun, seq: CommitSeq) -> Self {
        Self { run, seq }
    }

    /// 当前运行的生成基线。
    #[must_use]
    pub const fn baseline(run: WorldRun) -> Self {
        Self::new(run, CommitSeq::BASELINE)
    }

    /// 所属世界运行。
    #[must_use]
    pub const fn run(self) -> WorldRun {
        self.run
    }

    /// 该运行中的序号。
    #[must_use]
    pub const fn seq(self) -> CommitSeq {
        self.seq
    }

    /// 在同一次运行内比较提交先后，不跨运行猜测编号大小。
    ///
    /// # Errors
    ///
    /// 世界或启动世代不同则返回错误。
    pub fn compare(self, other: Self) -> Result<Ordering, StateError> {
        if self.run != other.run {
            return Err(StateError::RunMismatch);
        }
        Ok(self.seq.0.cmp(&other.seq.0))
    }

    /// 生成保持运行身份的下一次提交位置。
    ///
    /// # Errors
    ///
    /// 序号耗尽时返回错误。
    pub fn next(self) -> Result<Self, StateError> {
        Ok(Self::new(self.run, self.seq.next()?))
    }
}

/// 某列当前内容的来源标记，只在对应运行、区域和列内判等。
///
/// 0 表示生成基线。恢复为基线时允许回到 0，不表示世界提交顺序倒退。
///
/// ```compile_fail
/// use world_state::{ColumnVersion, CommitSeq};
/// let _ = ColumnVersion::from_commit(CommitSeq::new(1))
///     < ColumnVersion::from_commit(CommitSeq::new(2));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ColumnVersion(u64);

impl ColumnVersion {
    /// 该列由生成基线恢复。
    pub const BASELINE: Self = Self(0);

    /// 标记产生当前列内容的提交，不代表最近发生过的所有区域变化。
    #[must_use]
    pub const fn from_commit(commit: CommitSeq) -> Self {
        Self(commit.0)
    }

    /// 显式格式映射与诊断使用的来源编号。
    #[must_use]
    pub const fn value(self) -> u64 {
        self.0
    }
}

/// 存储方已确认耐久的完整提交前缀，与内容来源标记分别表达。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SavedWatermark(CommitPoint);

impl SavedWatermark {
    /// 新世界尚无持久变化时的耐久前缀。
    #[must_use]
    pub const fn baseline(run: WorldRun) -> Self {
        Self(CommitPoint::baseline(run))
    }

    /// 供存储适配器在取得检查点或完成耐久确认后构造。
    #[must_use]
    pub const fn from_confirmed(point: CommitPoint) -> Self {
        Self(point)
    }

    /// 已确认的运行与切点。
    #[must_use]
    pub const fn point(self) -> CommitPoint {
        self.0
    }

    /// 判断同次运行中的持久变化是否已包含在耐久前缀中。
    ///
    /// # Errors
    ///
    /// 运行身份不符时返回错误。
    pub fn covers(self, change: CommitPoint) -> Result<bool, StateError> {
        Ok(self.0.compare(change)? != Ordering::Less)
    }

    /// 接纳同次运行中不后退的存储确认。
    ///
    /// # Errors
    ///
    /// 不同运行或水位倒退时拒绝，不改写当前值。
    pub fn advance(self, confirmed: CommitPoint) -> Result<Self, StateError> {
        if self.0.compare(confirmed)? == Ordering::Greater {
            return Err(StateError::WatermarkRegression);
        }
        Ok(Self(confirmed))
    }
}
