use std::num::NonZeroU64;

use uuid::Uuid;

/// 一条连接的会话身份，重连须由宿主分配新身份，不复用旧会话的订阅序号。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SessionId(Uuid);
impl SessionId {
    /// 绑定宿主已分配的身份，本层不产生随机数。
    #[must_use]
    pub const fn new(id: Uuid) -> Self {
        Self(id)
    }

    /// 显式格式映射使用的 UUID。
    #[must_use]
    pub const fn uuid(self) -> Uuid {
        self.0
    }
}

/// 一次订阅生命周期，同会话内序号不得重用，局部重订阅不使其他订阅失效。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SubscriptionId {
    session: SessionId,
    serial: NonZeroU64,
}
impl SubscriptionId {
    /// 从连接身份与本次分配的序号构造。
    #[must_use]
    pub const fn new(session: SessionId, serial: NonZeroU64) -> Self {
        Self { session, serial }
    }

    /// 所属连接。
    #[must_use]
    pub const fn session(self) -> SessionId {
        self.session
    }

    /// 连接内的订阅序号。
    #[must_use]
    pub const fn serial(self) -> NonZeroU64 {
        self.serial
    }
}

/// 服务端分配的一次持有账审计身份，轮次在连接内单调递增且不复用。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AuditId {
    subscription: SubscriptionId,
    serial: NonZeroU64,
}

impl AuditId {
    /// 绑定目标订阅与服务端已分配的轮次。
    #[must_use]
    pub const fn new(subscription: SubscriptionId, serial: NonZeroU64) -> Self {
        Self {
            subscription,
            serial,
        }
    }

    /// 本轮冻结的订阅生命周期。
    #[must_use]
    pub const fn subscription(self) -> SubscriptionId {
        self.subscription
    }

    /// 连接内单调前进的审计轮次。
    #[must_use]
    pub const fn serial(self) -> NonZeroU64 {
        self.serial
    }
}

/// 订阅内一个完整采用批次的身份，序号按可靠控制流递增，不是世界提交号。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BatchId {
    subscription: SubscriptionId,
    serial: NonZeroU64,
}
impl BatchId {
    /// 绑定订阅与该订阅内的批次序号。
    #[must_use]
    pub const fn new(subscription: SubscriptionId, serial: NonZeroU64) -> Self {
        Self {
            subscription,
            serial,
        }
    }

    /// 所属订阅生命周期。
    #[must_use]
    pub const fn subscription(self) -> SubscriptionId {
        self.subscription
    }

    /// 订阅内的控制流顺序。
    #[must_use]
    pub const fn serial(self) -> NonZeroU64 {
        self.serial
    }
}
