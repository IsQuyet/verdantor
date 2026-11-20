use std::{fmt, io};

use crate::GenerationFault;
use world::ResidencyError;

/// 启动前校验或模拟线程创建失败，尚未开始服务世界。
#[derive(Debug)]
pub enum StartError {
    /// tick 间隔为零、无法表示等待时刻，或初始连接数超预算。
    InvalidConfiguration,
    /// 同一连接身份出现两次。
    DuplicateSession,
    /// 操作系统未能创建模拟线程。
    Thread(io::Error),
}
impl fmt::Display for StartError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfiguration => formatter.write_str("服务端启动预算或 tick 间隔不合法"),
            Self::DuplicateSession => formatter.write_str("服务端初始连接身份重复"),
            Self::Thread(error) => write!(formatter, "无法创建模拟线程：{error}"),
        }
    }
}
impl std::error::Error for StartError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Thread(error) => Some(error),
            _ => None,
        }
    }
}

/// 只终止相关连接的交付或请求故障，不阻塞其他连接及世界 tick。
#[derive(Debug, Clone)]
pub enum DisconnectReason {
    /// 对端已关闭控制发送端。
    PeerClosed,
    /// 请求来源、重复身份或计数不合法。
    InvalidRequest,
    /// 世界拒绝该连接的兴趣请求。
    Request(ResidencyError),
    /// 本连接需求或等待交付的载荷超出预算。
    Capacity,
    /// 区域供给或队列接纳超过等待预算。
    TimedOut,
    /// 单条消息超过传输允许的大小。
    MessageTooLarge,
    /// 已接纳的精确分配无法完成。
    AllocationFailed,
    /// 冻结、交付布局或所有权合同发生内部不一致。
    DeliveryInvariant(&'static str),
}

/// 关联世界运行必须终止的故障，不以空区域或继续提交掩盖。
#[derive(Debug)]
pub enum ServerFault {
    /// 后台生成故障。
    Generation(GenerationFault),
    /// 权威运行时来源、任务或生成结果不合法。
    World(ResidencyError),
    /// 模拟线程发生未恢复 panic。
    Panic(String),
    /// tick 计数或时刻已无法继续表示。
    ClockExhausted,
    /// 执行器的运行身份或关闭上下文与宿主装配不一致。
    ExecutorState,
}
impl fmt::Display for ServerFault {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Generation(error) => write!(formatter, "生成任务终止世界运行：{error}"),
            Self::World(error) => write!(formatter, "世界运行终止：{error}"),
            Self::Panic(message) => write!(formatter, "模拟线程 panic：{message}"),
            Self::ClockExhausted => formatter.write_str("服务端 tick 计数或时刻耗尽"),
            Self::ExecutorState => formatter.write_str("生成执行器的运行或关闭上下文不一致"),
        }
    }
}
impl std::error::Error for ServerFault {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Generation(error) => Some(error),
            Self::World(error) => Some(error),
            _ => None,
        }
    }
}
