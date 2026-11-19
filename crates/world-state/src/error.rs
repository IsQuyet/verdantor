use std::fmt;

/// 世界来源、版本关系或区域元数据不符合合同。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateError {
    /// 两个标记属于不同世界或启动世代，不能比较提交顺序。
    RunMismatch,
    /// 提交或启动世代计数已耗尽，不允许回绕。
    CounterExhausted,
    /// 列内容的来源提交晚于该区域最近持久变化。
    ColumnFromFuture,
    /// 已确认的耐久前缀不能在同一次运行中后退。
    WatermarkRegression,
    /// 派生输入不是由同一份不可变内容表解释。
    ContentMismatch,
    /// 同次读取混入了同一区域的不同生成来源或不一致的 Brick 冻结来源。
    SourceConflict,
    /// Brick 的最后变化记录不能被相同或更早的提交覆盖。
    BrickChangeRegression,
    /// Brick 的变化提交晚于所属区域最近变化。
    BrickFromFuture,
}

impl fmt::Display for StateError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::RunMismatch => "标记属于不同的世界运行",
            Self::CounterExhausted => "世界版本计数已耗尽",
            Self::ColumnFromFuture => "列内容来源晚于区域最近持久变化",
            Self::WatermarkRegression => "耐久水位不能在同一次运行中后退",
            Self::ContentMismatch => "派生输入的内容解释上下文不一致",
            Self::SourceConflict => "同次计算读取了冲突的区域 Brick 来源",
            Self::BrickChangeRegression => "Brick 变化提交必须严格前进",
            Self::BrickFromFuture => "Brick 变化晚于区域最近变化",
        })
    }
}

impl std::error::Error for StateError {}
