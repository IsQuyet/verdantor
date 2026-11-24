use std::{error::Error, fmt, io, path::PathBuf, process::ExitStatus};

#[derive(Debug)]
pub(super) enum CheckError {
    InvalidArguments(&'static str),
    UnknownWorkspacePackage(String),
    AmbiguousWorkspacePackage(String),
    MetadataCommand(io::Error),
    MetadataFailed {
        status: ExitStatus,
        stderr: String,
    },
    MetadataJson(serde_json::Error),
    WorkspaceMemberMissing(String),
    ManifestRead {
        path: PathBuf,
        source: io::Error,
    },
    ManifestParse {
        path: PathBuf,
        source: toml_edit::TomlError,
    },
    InvalidVersion {
        package: String,
        dependency: String,
        value: String,
        source: semver::Error,
    },
}

impl fmt::Display for CheckError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArguments(usage) => formatter.write_str(usage),
            Self::UnknownWorkspacePackage(package) => {
                write!(formatter, "workspace 中不存在名为 {package} 的 package")
            }
            Self::AmbiguousWorkspacePackage(package) => {
                write!(
                    formatter,
                    "workspace 中有多个名为 {package} 的 package，无法唯一选择"
                )
            }
            Self::MetadataCommand(source) => {
                write!(formatter, "启动 cargo metadata 失败：{source}")
            }
            Self::MetadataFailed { status, stderr } => {
                write!(formatter, "cargo metadata 以 {status} 退出：{stderr}")
            }
            Self::MetadataJson(source) => {
                write!(formatter, "解析 cargo metadata 输出失败：{source}")
            }
            Self::WorkspaceMemberMissing(id) => {
                write!(formatter, "cargo metadata 缺少 workspace 成员：{id}")
            }
            Self::ManifestRead { path, source } => {
                write!(formatter, "读取 {} 失败：{source}", path.display())
            }
            Self::ManifestParse { path, source } => {
                write!(formatter, "解析 {} 失败：{source}", path.display())
            }
            Self::InvalidVersion {
                package,
                dependency,
                value,
                source,
            } => write!(
                formatter,
                "package {package} 的依赖 {dependency} 版本约束 {value:?} 无效：{source}"
            ),
        }
    }
}

impl Error for CheckError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::MetadataCommand(source) | Self::ManifestRead { source, .. } => Some(source),
            Self::MetadataJson(source) => Some(source),
            Self::ManifestParse { source, .. } => Some(source),
            Self::InvalidVersion { source, .. } => Some(source),
            Self::InvalidArguments(_)
            | Self::UnknownWorkspacePackage(_)
            | Self::AmbiguousWorkspacePackage(_)
            | Self::MetadataFailed { .. }
            | Self::WorkspaceMemberMissing(_) => None,
        }
    }
}
