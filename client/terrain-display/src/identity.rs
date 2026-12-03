use std::sync::{Arc, Weak};

/// 场景所绑定的 CPU 显示实例。退役后仍可对照身份，不延长显示实例寿命。
#[derive(Debug)]
pub struct DisplayOwner(Weak<()>);

impl DisplayOwner {
    pub(crate) fn new(identity: &Arc<()>) -> Self {
        Self(Arc::downgrade(identity))
    }

    pub(crate) fn matches(&self, identity: &Arc<()>) -> bool {
        self.0.ptr_eq(&Arc::downgrade(identity))
    }
}

/// 一组共享最新不可变确认输入与调度中心的显示目标身份。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DisplayGroupId(pub u64);
