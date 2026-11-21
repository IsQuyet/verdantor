use std::fmt;

/// 应用层计算宿主容量与审计预算时的具体失败。
#[derive(Debug)]
pub(crate) enum ServerConfigError {
    Capacity(std::num::TryFromIntError),
    Host(host::StartError),
}

impl fmt::Display for ServerConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Capacity(error) => write!(formatter, "宿主容量无法表示：{error}"),
            Self::Host(error) => write!(formatter, "宿主审计预算不适用：{error}"),
        }
    }
}

impl std::error::Error for ServerConfigError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Capacity(error) => Some(error),
            Self::Host(error) => Some(error),
        }
    }
}

impl From<std::num::TryFromIntError> for ServerConfigError {
    fn from(error: std::num::TryFromIntError) -> Self {
        Self::Capacity(error)
    }
}

impl From<host::StartError> for ServerConfigError {
    fn from(error: host::StartError) -> Self {
        Self::Host(error)
    }
}

/// 应用层计算客户端容量与审计预算时的具体失败。
#[derive(Debug)]
pub(crate) enum ClientConfigError {
    Capacity(std::num::TryFromIntError),
    ReceiveLimitOverflow,
    Replica(replica::ClientError),
}

impl fmt::Display for ClientConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Capacity(error) => write!(formatter, "客户端容量无法表示：{error}"),
            Self::ReceiveLimitOverflow => formatter.write_str("客户端接收额度总量溢出"),
            Self::Replica(error) => write!(formatter, "客户端审计预算不适用：{error}"),
        }
    }
}

impl std::error::Error for ClientConfigError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Capacity(error) => Some(error),
            Self::ReceiveLimitOverflow => None,
            Self::Replica(error) => Some(error),
        }
    }
}

impl From<std::num::TryFromIntError> for ClientConfigError {
    fn from(error: std::num::TryFromIntError) -> Self {
        Self::Capacity(error)
    }
}

impl From<replica::ClientError> for ClientConfigError {
    fn from(error: replica::ClientError) -> Self {
        Self::Replica(error)
    }
}

/// 应用层将相机需求与确认输入交接给显示所有者时的失败。
#[derive(Debug)]
pub(crate) enum DemandError {
    Capacity(std::num::TryFromIntError),
    TargetRangeExceedsLimit { limit: usize },
    Space(space::SpaceError),
    Session(replica::ClientError),
    Display(render::DisplayError),
}

impl fmt::Display for DemandError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Capacity(error) => write!(formatter, "显示需求半径无法表示：{error}"),
            Self::TargetRangeExceedsLimit { limit } => {
                write!(
                    formatter,
                    "显示批准范围超过客户端工作区上限：最多 {limit} 个目标"
                )
            }
            Self::Space(error) => write!(formatter, "显示需求空间寻址失败：{error}"),
            Self::Session(error) => write!(formatter, "显示需求提交失败：{error}"),
            Self::Display(error) => write!(formatter, "确认输入交接失败：{error}"),
        }
    }
}

impl std::error::Error for DemandError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Capacity(error) => Some(error),
            Self::TargetRangeExceedsLimit { .. } => None,
            Self::Space(error) => Some(error),
            Self::Session(error) => Some(error),
            Self::Display(error) => Some(error),
        }
    }
}

impl From<std::num::TryFromIntError> for DemandError {
    fn from(error: std::num::TryFromIntError) -> Self {
        Self::Capacity(error)
    }
}

impl From<space::SpaceError> for DemandError {
    fn from(error: space::SpaceError) -> Self {
        Self::Space(error)
    }
}

impl From<replica::ClientError> for DemandError {
    fn from(error: replica::ClientError) -> Self {
        Self::Session(error)
    }
}

impl From<render::DisplayError> for DemandError {
    fn from(error: render::DisplayError) -> Self {
        Self::Display(error)
    }
}
