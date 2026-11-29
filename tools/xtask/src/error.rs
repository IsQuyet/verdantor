use std::{error::Error, ffi::OsString, fmt, io, process::ExitStatus};

#[derive(Debug)]
pub(super) enum TaskError {
    InvalidInput(&'static str),
    Profiling(String),
    AstGrep(String),
    SourceLoc(String),
    StaticCheck(String),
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

impl fmt::Display for TaskError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(usage) => formatter.write_str(usage),
            Self::Profiling(message)
            | Self::AstGrep(message)
            | Self::SourceLoc(message)
            | Self::StaticCheck(message) => formatter.write_str(message),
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
            | Self::AstGrep(_)
            | Self::SourceLoc(_)
            | Self::StaticCheck(_)
            | Self::CommandFailed { .. } => None,
        }
    }
}
