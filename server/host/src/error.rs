use std::{collections::TryReserveError, fmt, io};

use replication::{AdmissionError, ConfigError};
use storage::StorageError;
use world::ResidencyError;

use crate::GenerationFault;

/// 启动前校验或模拟线程创建失败，尚未开始服务世界。
#[derive(Debug)]
pub enum StartError {
    /// tick 间隔、等待时刻或聚合资源预算不合法。
    InvalidConfiguration,
    /// 本进程的宿主身份序列已经耗尽。
    IdentityExhausted,
    /// 无法预留有界连接队列。
    Allocation(TryReserveError),
    /// 操作系统未能创建模拟线程。
    Thread(io::Error),
}
impl fmt::Display for StartError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfiguration => formatter.write_str("服务端启动预算或 tick 间隔不合法"),
            Self::IdentityExhausted => formatter.write_str("服务端宿主身份序列耗尽"),
            Self::Allocation(error) => write!(formatter, "无法预留服务端连接队列：{error}"),
            Self::Thread(error) => write!(formatter, "无法创建模拟线程：{error}"),
        }
    }
}
impl std::error::Error for StartError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Thread(error) => Some(error),
            Self::Allocation(error) => Some(error),
            _ => None,
        }
    }
}
impl From<ConfigError> for StartError {
    fn from(_: ConfigError) -> Self {
        Self::InvalidConfiguration
    }
}
impl From<AdmissionError> for StartError {
    fn from(error: AdmissionError) -> Self {
        match error {
            AdmissionError::IdentityExhausted => Self::IdentityExhausted,
            AdmissionError::Allocation(error) => Self::Allocation(error),
        }
    }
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
    /// 本宿主的会话身份序列耗尽，接纳已经关闭。
    SessionIdsExhausted,
    /// 持久化存储关闭或刷盘失败。
    Storage(StorageError),
}
impl fmt::Display for ServerFault {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Generation(error) => write!(formatter, "生成任务终止世界运行：{error}"),
            Self::World(error) => write!(formatter, "世界运行终止：{error}"),
            Self::Panic(message) => write!(formatter, "模拟线程 panic：{message}"),
            Self::ClockExhausted => formatter.write_str("服务端 tick 计数或时刻耗尽"),
            Self::ExecutorState => formatter.write_str("生成执行器的运行或关闭上下文不一致"),
            Self::SessionIdsExhausted => formatter.write_str("服务端会话身份序列耗尽"),
            Self::Storage(error) => write!(formatter, "世界存储故障：{error}"),
        }
    }
}
impl std::error::Error for ServerFault {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Generation(error) => Some(error),
            Self::World(error) => Some(error),
            Self::Storage(error) => Some(error),
            _ => None,
        }
    }
}
