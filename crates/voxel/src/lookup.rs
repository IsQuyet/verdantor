//! 区分已知数据与尚未驻留的查询结果。

/// 驻留查询的明确结果，未知绝不编码为空气。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lookup<T> {
    /// 数据已知且可用。
    Known(T),
    /// 合法位置的数据尚未驻留。
    NotResident,
}
