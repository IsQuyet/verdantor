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
}
impl fmt::Display for StateError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::RunMismatch => "标记属于不同的世界运行",
            Self::CounterExhausted => "世界版本计数已耗尽",
            Self::ColumnFromFuture => "列内容来源晚于区域最近持久变化",
            Self::WatermarkRegression => "耐久水位不能在同一次运行中后退",
        })
    }
}
impl std::error::Error for StateError {}
