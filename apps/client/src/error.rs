use std::fmt;

/// 应用层将相机需求与确认输入交接给显示所有者时的失败。
#[derive(Debug)]
pub(crate) enum DemandError {
    Space(space::SpaceError),
    Session(replica::ClientError),
    Display(render::DisplayError),
}

impl fmt::Display for DemandError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Space(error) => write!(formatter, "显示需求空间寻址失败：{error}"),
            Self::Session(error) => write!(formatter, "显示需求提交失败：{error}"),
            Self::Display(error) => write!(formatter, "确认输入交接失败：{error}"),
        }
    }
}

impl std::error::Error for DemandError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Space(error) => Some(error),
            Self::Session(error) => Some(error),
            Self::Display(error) => Some(error),
        }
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
