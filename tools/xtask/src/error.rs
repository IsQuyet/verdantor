use std::{error::Error, ffi::OsString, fmt, io, process::ExitStatus};

#[derive(Debug)]
pub(super) enum TaskError {
    InvalidInput(&'static str),
    Profiling(String),
    Issue(String),
    AstGrep(String),
    SourceLoc(String),
    StaticCheck(String),
    IssueCreateUncertain {
        detail: String,
    },
    IssueCreatedUnverified {
        number: u64,
        url: String,
        detail: String,
    },
    IssueRemoteSucceededLocalFailed {
        number: u64,
        url: String,
        detail: String,
    },
    Io(io::Error),
    Json(serde_json::Error),
    Csv(csv::Error),
    StartCommand {
        program: OsString,
        source: io::Error,
    },
    CommandFailed {
        command: String,
        status: ExitStatus,
    },
}

#[derive(Debug)]
pub(crate) enum IssueCreateError {
    NotStarted { detail: String },
    Uncertain { detail: String },
}

impl fmt::Display for IssueCreateError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotStarted { detail } => write!(formatter, "创建进程未启动：{detail}"),
            Self::Uncertain { detail } => write!(formatter, "创建结果不确定：{detail}"),
        }
    }
}

impl Error for IssueCreateError {}

impl fmt::Display for TaskError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(usage) => formatter.write_str(usage),
            Self::Profiling(message)
            | Self::Issue(message)
            | Self::AstGrep(message)
            | Self::SourceLoc(message)
            | Self::StaticCheck(message) => formatter.write_str(message),
            Self::IssueCreateUncertain { detail } => write!(
                formatter,
                "创建结果不确定：{detail}；输入已保留，请先查证远端，未自动重试"
            ),
            Self::IssueCreatedUnverified {
                number,
                url,
                detail,
            } => write!(
                formatter,
                "已创建、回读待核验：#{number} {url}；{detail}；输入已保留，未自动重试"
            ),
            Self::IssueRemoteSucceededLocalFailed {
                number,
                url,
                detail,
            } => write!(
                formatter,
                "远端成功、本地关联失败：#{number} {url}；{detail}；保持 Publishing，请用 link 恢复，禁止重发"
            ),
            Self::Io(source) => write!(formatter, "剖析 I/O 失败：{source}"),
            Self::Json(source) => write!(formatter, "剖析 JSON 无效：{source}"),
            Self::Csv(source) => write!(formatter, "剖析 CSV 无效：{source}"),
            Self::StartCommand { program, source } => {
                write!(
                    formatter,
                    "启动 {} 失败：{source}",
                    program.to_string_lossy()
                )
            }
            Self::CommandFailed { command, status } => {
                write!(formatter, "命令 {command} 以 {status} 退出")
            }
        }
    }
}

impl Error for TaskError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::StartCommand { source, .. } | Self::Io(source) => Some(source),
            Self::Json(source) => Some(source),
            Self::Csv(source) => Some(source),
            Self::InvalidInput(_)
            | Self::Profiling(_)
            | Self::Issue(_)
            | Self::AstGrep(_)
            | Self::SourceLoc(_)
            | Self::StaticCheck(_)
            | Self::IssueCreateUncertain { .. }
            | Self::IssueCreatedUnverified { .. }
            | Self::IssueRemoteSucceededLocalFailed { .. }
            | Self::CommandFailed { .. } => None,
        }
    }
}
