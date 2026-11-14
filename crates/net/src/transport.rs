use std::fmt;

use crate::{ChunkResult, ClientControl, ServerControl};

/// 连接是否可以直接共享进程内不可变载荷。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PayloadSharing {
    /// 原样交接共享对象，允许后续附带可复用的权威几何。
    Shared,
    /// 经过受检编码与解码，不共享运行时对象。
    Encoded,
}

/// 发送失败始终归还未接纳的原消息，调用方决定重试或使相应交付失效。
#[derive(Debug)]
pub enum SendError<M> {
    /// 当前条目或字节容量不足，不等待消费者。
    Full(M),
    /// 单条消息已超过字节上限，等待不会使其可发送。
    TooLarge(M),
    /// 接收端已退出。
    Disconnected(M),
}
impl<M> SendError<M> {
    /// 收回尚未交付的消息。
    #[must_use]
    pub fn into_message(self) -> M {
        match self {
            Self::Full(message) | Self::TooLarge(message) | Self::Disconnected(message) => message,
        }
    }
}

/// 非阻塞接收状态，不把空队列与断开混为一谈。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReceiveError {
    /// 当前没有可交付消息。
    Empty,
    /// 发送端退出且队列已经排空。
    Disconnected,
}
impl fmt::Display for ReceiveError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Empty => "传输当前没有消息",
            Self::Disconnected => "传输已经断开",
        })
    }
}
impl std::error::Error for ReceiveError {}

/// 客户端使用的窄传输能力，不提供权威世界查询旁路。
///
/// 控制消息按发送接纳顺序交付，区域结果不保证与控制流或彼此的到达顺序。
/// 所有方法非阻塞。收到消息只归还传输队列容量，后续装配由副本另行计费。
pub trait ClientTransport {
    /// 连接的共享能力。
    fn payload_sharing(&self) -> PayloadSharing;

    /// 接纳一条控制消息。
    ///
    /// # Errors
    ///
    /// 满队列、单条超限或断开时归还原消息，绝不默默丢弃已接纳消息。
    #[expect(
        clippy::result_large_err,
        reason = "背压按值退还原消息，不在容量不足时额外分配错误载荷"
    )]
    fn try_send(&mut self, message: ClientControl) -> Result<(), SendError<ClientControl>>;

    /// 取得下一条可靠有序控制消息。
    ///
    /// # Errors
    ///
    /// 当前无消息或连接已排空断开。
    fn try_receive_control(&mut self) -> Result<ServerControl, ReceiveError>;

    /// 取得一份完整区域结果。
    ///
    /// # Errors
    ///
    /// 当前无消息或连接已排空断开。
    fn try_receive_chunk(&mut self) -> Result<ChunkResult, ReceiveError>;
}

/// 服务端使用的非阻塞传输能力，慢连接不能阻塞模拟线程。
pub trait ServerTransport {
    /// 连接的共享能力。
    fn payload_sharing(&self) -> PayloadSharing;

    /// 接纳下一条可靠有序控制消息。
    ///
    /// # Errors
    ///
    /// 满队列、单条超限或断开时归还原消息。
    fn try_send_control(&mut self, message: ServerControl) -> Result<(), SendError<ServerControl>>;

    /// 接纳一份区域结果，不承诺其与控制流的相对到达顺序。
    ///
    /// # Errors
    ///
    /// 满队列、单条超限或断开时归还原消息。
    #[expect(
        clippy::result_large_err,
        reason = "背压按值退还原消息，不在容量不足时额外分配错误载荷"
    )]
    fn try_send_chunk(&mut self, message: ChunkResult) -> Result<(), SendError<ChunkResult>>;

    /// 取得下一条客户端控制消息。
    ///
    /// # Errors
    ///
    /// 当前无消息或连接已排空断开。
    fn try_receive(&mut self) -> Result<ClientControl, ReceiveError>;
}
