use std::{error::Error, fmt};

#[derive(Debug)]
pub(super) enum IssueError {
    InvalidInput(&'static str),
    Issue(String),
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

impl fmt::Display for IssueError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(usage) => formatter.write_str(usage),
            Self::Issue(message) => formatter.write_str(message),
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
        }
    }
}

impl Error for IssueError {}
