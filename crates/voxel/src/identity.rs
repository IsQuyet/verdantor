//! 内容快照内三类体素列编号及其封闭契约。

mod sealed {
    pub trait Sealed {}
}

/// 调色板可保存的三类编号，编号 0 均表示该列没有内容。
///
/// 此 trait 由本 crate 封闭实现，不能将任意数值当作第四种体素列。
pub trait ColumnId: sealed::Sealed + Copy + Eq + std::fmt::Debug + Send + Sync {
    /// 没有内容的编号。
    const NONE: Self;

    /// 编号在其列内的数值，不包含内容上下文身份。
    fn raw(self) -> u16;
}

macro_rules! define_id {
    ($name:ident, $description:literal) => {
        #[doc = $description]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
        pub struct $name(pub u16);

        impl sealed::Sealed for $name {}

        impl ColumnId for $name {
            const NONE: Self = Self(0);
            fn raw(self) -> u16 {
                self.0
            }
        }
    };
}

define_id!(
    NaturalId,
    "自然材料的运行时编号，只在绑定的内容快照中有意义。"
);
define_id!(BlockId, "方块状态的运行时编号，与自然材料和液体编号独立。");
define_id!(
    LiquidId,
    "液体状态的运行时编号，形态与等级由内容状态表解释。"
);
