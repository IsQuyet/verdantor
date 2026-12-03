use std::fmt;

/// 剖析工具合同、进程级装配与采集器握手失败。
#[derive(Debug)]
pub(crate) enum ProfilingError {
    #[cfg(not(feature = "profiling"))]
    NotCompiled,
    ContractJson(serde_json::Error),
    ContractIo(std::io::Error),
    #[cfg(feature = "profiling")]
    NonUnicodeEnvironment(&'static str),
    #[cfg(feature = "profiling")]
    CaptureId(uuid::Error),
    #[cfg(feature = "profiling")]
    WaitValue(std::num::ParseIntError),
    #[cfg(feature = "profiling")]
    WaitRange(u64),
    #[cfg(feature = "profiling")]
    WaitWithoutCaptureId,
    #[cfg(feature = "profiling")]
    AlreadyInitialized,
    #[cfg(feature = "profiling")]
    SubscriberUnavailable,
    #[cfg(feature = "profiling")]
    FilteredOut,
    #[cfg(feature = "profiling")]
    ConnectTimeout(std::time::Duration),
}

impl fmt::Display for ProfilingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            #[cfg(not(feature = "profiling"))]
            Self::NotCompiled => formatter.write_str("此产物未启用 profiling feature"),
            Self::ContractJson(error) => write!(formatter, "剖析工具合同输出失败：{error}"),
            Self::ContractIo(error) => write!(formatter, "剖析工具合同写入失败：{error}"),
            #[cfg(feature = "profiling")]
            Self::NonUnicodeEnvironment(name) => {
                write!(formatter, "剖析环境变量 {name} 需要 UTF-8 文本")
            }
            #[cfg(feature = "profiling")]
            Self::CaptureId(error) => write!(formatter, "剖析采集身份无效：{error}"),
            #[cfg(feature = "profiling")]
            Self::WaitValue(error) => write!(formatter, "剖析连接等待毫秒数无效：{error}"),
            #[cfg(feature = "profiling")]
            Self::WaitRange(value) => write!(
                formatter,
                "剖析连接等待 {value}ms 超出 1..={}ms",
                crate::limits::PROFILING_MAX_CONNECT_WAIT_MS
            ),
            #[cfg(feature = "profiling")]
            Self::WaitWithoutCaptureId => formatter.write_str("自动等待采集器需要同时提供采集身份"),
            #[cfg(feature = "profiling")]
            Self::AlreadyInitialized => {
                formatter.write_str("本进程剖析入口已经被调用，只允许初始化一次")
            }
            #[cfg(feature = "profiling")]
            Self::SubscriberUnavailable => {
                formatter.write_str("进程 tracing subscriber 已被占用，未能安装本次 Tracy layer")
            }
            #[cfg(feature = "profiling")]
            Self::FilteredOut => formatter
                .write_str("当前日志过滤器关闭了剖析 info 事件，请启用 verdantor::profiling=info"),
            #[cfg(feature = "profiling")]
            Self::ConnectTimeout(wait) => write!(
                formatter,
                "在 {}ms 内未连接到本机 Tracy 采集器",
                wait.as_millis()
            ),
        }
    }
}

impl std::error::Error for ProfilingError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::ContractJson(error) => Some(error),
            Self::ContractIo(error) => Some(error),
            #[cfg(feature = "profiling")]
            Self::CaptureId(error) => Some(error),
            #[cfg(feature = "profiling")]
            Self::WaitValue(error) => Some(error),
            _ => None,
        }
    }
}

/// 集成客户端启动与首次连接失败，保留原始原因及必要的宿主关闭故障。
#[derive(Debug)]
pub(crate) enum StartupError {
    Capacity(std::num::TryFromIntError),
    Content(content_io::LoadError),
    Terrain(worldgen::MissingContent),
    Motion(character::MoveError),
    SpawnUnavailable,
    Io(std::io::Error),
    Pool(rayon::ThreadPoolBuildError),
    ServerConfig(ServerConfigError),
    ClientConfig(ClientConfigError),
    Host(host::StartError),
    Storage(storage::StorageError),
    RetirementWorker(std::io::Error),
    Display(terrain_display::DisplayError),
    ConnectionFull,
    ConnectionClosed,
    Shutdown {
        cause: Box<StartupError>,
        fault: host::ServerFault,
    },
    ShutdownContext {
        cause: Box<StartupError>,
    },
}

impl fmt::Display for StartupError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Capacity(error) => write!(formatter, "启动容量无法表示：{error}"),
            Self::Content(error) => write!(formatter, "内容加载失败：{error}"),
            Self::Terrain(error) => write!(formatter, "地形装配失败：{error}"),
            Self::Motion(error) => write!(formatter, "角色装配失败：{error}"),
            Self::SpawnUnavailable => formatter.write_str("预定出生区域未找到地表"),
            Self::Io(error) => write!(formatter, "计算线程预算不可用：{error}"),
            Self::Pool(error) => write!(formatter, "共享计算池创建失败：{error}"),
            Self::ServerConfig(error) => write!(formatter, "宿主配置失败：{error}"),
            Self::ClientConfig(error) => write!(formatter, "客户端配置失败：{error}"),
            Self::Host(error) => write!(formatter, "宿主启动失败：{error}"),
            Self::Storage(error) => write!(formatter, "世界存档打开失败：{error}"),
            Self::RetirementWorker(error) => write!(formatter, "世界退役线程启动失败：{error}"),
            Self::Display(error) => write!(formatter, "显示域装配失败：{error}"),
            Self::ConnectionFull => formatter.write_str("首次本地连接被宿主容量拒绝"),
            Self::ConnectionClosed => formatter.write_str("首次本地连接时宿主已关闭接纳"),
            Self::Shutdown { cause, fault } => {
                write!(formatter, "{cause}；服务端关闭失败：{fault}")
            }
            Self::ShutdownContext { cause } => {
                write!(formatter, "{cause}；当前线程无法等待服务端关闭")
            }
        }
    }
}

impl std::error::Error for StartupError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Capacity(error) => Some(error),
            Self::Content(error) => Some(error),
            Self::Terrain(error) => Some(error),
            Self::Motion(error) => Some(error),
            Self::Io(error) | Self::RetirementWorker(error) => Some(error),
            Self::Pool(error) => Some(error),
            Self::ServerConfig(error) => Some(error),
            Self::ClientConfig(error) => Some(error),
            Self::Host(error) => Some(error),
            Self::Storage(error) => Some(error),
            Self::Display(error) => Some(error),
            Self::SpawnUnavailable | Self::ConnectionFull | Self::ConnectionClosed => None,
            Self::Shutdown { cause, .. } | Self::ShutdownContext { cause } => Some(cause),
        }
    }
}

impl From<std::num::TryFromIntError> for StartupError {
    fn from(error: std::num::TryFromIntError) -> Self {
        Self::Capacity(error)
    }
}

impl From<character::MoveError> for StartupError {
    fn from(error: character::MoveError) -> Self {
        Self::Motion(error)
    }
}

/// 应用恢复回合无法继续推进的具体原因。
#[derive(Debug)]
pub(crate) enum RecoveryError {
    Sync(replica::ClientFault),
    HostEnded,
    AdmissionClosed,
    Config(ClientConfigError),
    TimedOut,
    AttemptsExhausted,
    DeadlineOverflow,
    SmokeInterrupted,
    Unavailable,
}

impl fmt::Display for RecoveryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sync(fault) => write!(formatter, "客户端同步合同失败：{fault:?}"),
            Self::HostEnded => formatter.write_str("宿主已结束，连接恢复终止"),
            Self::AdmissionClosed => formatter.write_str("宿主已关闭接纳，连接恢复终止"),
            Self::Config(error) => write!(formatter, "恢复会话装配失败：{error}"),
            Self::TimedOut => formatter.write_str("连接恢复超过绝对期限，尚未完成新确认显示交接"),
            Self::AttemptsExhausted => formatter.write_str("连接恢复的新会话接纳次数已耗尽"),
            Self::DeadlineOverflow => formatter.write_str("连接恢复截止时刻无法表示"),
            Self::SmokeInterrupted => formatter.write_str("冒烟验收的连续会话中断"),
            Self::Unavailable => formatter.write_str("连接已断开，应用缺少恢复上下文"),
        }
    }
}

impl std::error::Error for RecoveryError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Config(error) => Some(error),
            _ => None,
        }
    }
}

/// 应用层计算宿主容量与同步预算时的具体失败。
#[derive(Debug)]
pub(crate) enum ServerConfigError {
    Capacity(std::num::TryFromIntError),
    Replication(replication::ConfigError),
}

impl fmt::Display for ServerConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Capacity(error) => write!(formatter, "宿主容量无法表示：{error}"),
            Self::Replication(error) => write!(formatter, "服务端同步预算不适用：{error}"),
        }
    }
}

impl std::error::Error for ServerConfigError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Capacity(error) => Some(error),
            Self::Replication(error) => Some(error),
        }
    }
}

impl From<std::num::TryFromIntError> for ServerConfigError {
    fn from(error: std::num::TryFromIntError) -> Self {
        Self::Capacity(error)
    }
}

impl From<replication::ConfigError> for ServerConfigError {
    fn from(error: replication::ConfigError) -> Self {
        Self::Replication(error)
    }
}

/// 应用层计算客户端容量与审计预算时的具体失败。
#[derive(Debug)]
pub(crate) enum ClientConfigError {
    Capacity(std::num::TryFromIntError),
    ReceiveLimitOverflow,
    Replica(replica::ClientError),
    Motion(replica::MotionQueueError),
}

impl fmt::Display for ClientConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Capacity(error) => write!(formatter, "客户端容量无法表示：{error}"),
            Self::ReceiveLimitOverflow => formatter.write_str("客户端接收额度总量溢出"),
            Self::Replica(error) => write!(formatter, "客户端审计预算不适用：{error}"),
            Self::Motion(error) => write!(formatter, "会话运动装配失败：{error}"),
        }
    }
}

impl std::error::Error for ClientConfigError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Capacity(error) => Some(error),
            Self::ReceiveLimitOverflow => None,
            Self::Replica(error) => Some(error),
            Self::Motion(error) => Some(error),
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
    Display(terrain_display::DisplayError),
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

impl From<terrain_display::DisplayError> for DemandError {
    fn from(error: terrain_display::DisplayError) -> Self {
        Self::Display(error)
    }
}
