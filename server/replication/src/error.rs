use std::{collections::TryReserveError, fmt};

use world::ResidencyError;

/// 复制协议与预算参数校验失败。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConfigError;

impl fmt::Display for ConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("服务端同步、审计或缓存配置预算不合法")
    }
}

impl std::error::Error for ConfigError {}

/// 建立服务端接纳守卫失败，尚未开始接受连接。
#[derive(Debug)]
pub enum AdmissionError {
    /// 本进程的宿主身份序列已经耗尽。
    IdentityExhausted,
    /// 无法预留有界连接队列。
    Allocation(TryReserveError),
}

impl fmt::Display for AdmissionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IdentityExhausted => formatter.write_str("服务端宿主身份序列耗尽"),
            Self::Allocation(error) => write!(formatter, "无法预留服务端连接队列：{error}"),
        }
    }
}

impl std::error::Error for AdmissionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::IdentityExhausted => None,
            Self::Allocation(error) => Some(error),
        }
    }
}

/// 未接纳的端点，始终保留原始具体类型以供重试或由调用方关闭。
pub enum AcceptRejected<T> {
    /// 宿主已关闭接纳，包含会话身份序列耗尽。
    Closed(T),
    /// 排队、在用和退役清理中的连接已经占满责任槽位。
    Full(T),
}

impl<T> fmt::Debug for AcceptRejected<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Closed(_) => "AcceptRejected::Closed(..)",
            Self::Full(_) => "AcceptRejected::Full(..)",
        })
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
