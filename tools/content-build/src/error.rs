use std::{error::Error, fmt, io, path::PathBuf};

use content::CompileError;
use content_io::LoadError;

/// 命令边界的失败类别，保留路径与底层诊断，不在内部擦除错误类型。
#[derive(Debug)]
pub(super) enum CommandError {
    InvalidInput(&'static str),
    File { path: PathBuf, source: io::Error },
    Load(LoadError),
    Compile(CompileError),
    Json(serde_json::Error),
}

impl fmt::Display for CommandError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(message) => formatter.write_str(message),
            Self::File { path, source } => write!(formatter, "{}: {source}", path.display()),
            Self::Load(source) => source.fmt(formatter),
            Self::Compile(source) => source.fmt(formatter),
            Self::Json(source) => source.fmt(formatter),
        }
    }
}

impl Error for CommandError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::InvalidInput(_) => None,
            Self::File { source, .. } => Some(source),
            Self::Load(source) => Some(source),
            Self::Compile(source) => Some(source),
            Self::Json(source) => Some(source),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 命令规则错误保持既有文本，不能伪造底层 I/O 来源。
    #[test]
    fn invalid_input_preserves_the_message_without_fabricating_a_source() {
        let error = CommandError::InvalidInput("编译产物必须位于内容源目录之外");
        assert_eq!(error.to_string(), "编译产物必须位于内容源目录之外");
        assert!(error.source().is_none());
    }

    // 文件失败同时保留实际路径、原始诊断和可下溯的错误类型。
    #[test]
    fn file_errors_preserve_paths_and_typed_sources() {
        let path = PathBuf::from("内容/产物.json");
        let source = io::Error::new(io::ErrorKind::PermissionDenied, "文件不可写");
        let expected = format!("{}: {source}", path.display());
        let error = CommandError::File { path, source };
        assert_eq!(error.to_string(), expected);
        let source = error.source().unwrap().downcast_ref::<io::Error>().unwrap();
        assert_eq!(source.kind(), io::ErrorKind::PermissionDenied);
    }

    // 加载、编译与序列化错误不改写诊断，也不丢失具体来源。
    #[test]
    fn wrapped_errors_preserve_diagnostics_and_concrete_sources() {
        let load = LoadError::UnboundProvider("base".to_owned());
        let expected = load.to_string();
        let error = CommandError::Load(load);
        assert_eq!(error.to_string(), expected);
        assert!(error.source().unwrap().is::<LoadError>());

        let compile = CompileError::UnsupportedArtifactVersion(1);
        let expected = compile.to_string();
        let error = CommandError::Compile(compile);
        assert_eq!(error.to_string(), expected);
        assert!(error.source().unwrap().is::<CompileError>());

        let json = serde_json::from_str::<serde_json::Value>("{").unwrap_err();
        let expected = json.to_string();
        let error = CommandError::Json(json);
        assert_eq!(error.to_string(), expected);
        assert!(error.source().unwrap().is::<serde_json::Error>());
    }
}
