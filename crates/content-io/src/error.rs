use std::{fmt, io, path::PathBuf, string::FromUtf8Error};

use content::{CompileError, ParseError, TextureError};

/// 读取失败对应的实际容量职责。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadLimit {
    /// 源包目录数。
    Packs,
    /// 单个清单或定义文件。
    SourceFile,
    /// 单个编码 PNG 文件。
    ResourceFile,
    /// 本次读取的全部编码输入。
    TotalInput,
    /// 单个编译产物文件。
    ArtifactFile,
}

/// 内容 I/O 失败，保留路径、容量职责与原始错误链。
#[derive(Debug)]
pub enum LoadError {
    /// 文件系统操作失败。
    Io {
        /// 实际操作的路径。
        path: PathBuf,
        /// 文件系统诊断。
        source: io::Error,
    },
    /// 源文本不是合法 UTF-8。
    Utf8 {
        /// 失败文件。
        path: PathBuf,
        /// 原始解码诊断。
        source: FromUtf8Error,
    },
    /// JSON 源文件的结构或字段类型无效。
    Parse {
        /// 已定位到清单或定义文件。
        path: PathBuf,
        /// 解析诊断。
        source: ParseError,
    },
    /// 预算不足，不交出半份编译结果。
    Limit {
        /// 容量职责。
        kind: LoadLimit,
        /// 对应文件，包数量限制时为 None。
        path: Option<PathBuf>,
        /// 需求量，算术溢出时为 None。
        required: Option<u64>,
        /// 配置上限。
        limit: u64,
    },
    /// 输入必须是普通文件。
    NotFile {
        /// 非文件输入。
        path: PathBuf,
    },
    /// 资源经符号链接等解析后离开提供包的目录。
    OutsidePack {
        /// 包的规范目录。
        root: PathBuf,
        /// 资源实际指向的位置。
        resolved: PathBuf,
    },
    /// PNG 结构、尺寸或解码容量无效。
    Image {
        /// 失败图片。
        path: PathBuf,
        /// 图片解码原文。
        source: image::ImageError,
    },
    /// 解码像素不符合内容核心的数据约束。
    Pixels {
        /// 对应图片。
        path: PathBuf,
        /// 像素诊断。
        source: TextureError,
    },
    /// 内容语义、引用、资源或编译产物无效。
    Compile(CompileError),
    /// 核心请求了未绑定的资源提供包，拒绝改用其他目录。
    UnboundProvider(String),
}

impl fmt::Display for LoadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => write!(formatter, "{}: {source}", path.display()),
            Self::Utf8 { path, source } => {
                write!(formatter, "{} 不是 UTF-8: {source}", path.display())
            }
            Self::Parse { path, source } => write!(formatter, "{}: {source}", path.display()),
            Self::Limit {
                kind,
                path,
                required,
                limit,
            } => write!(
                formatter,
                "内容读取 {kind:?} 超过预算 {limit}，需求 {required:?}，路径 {}",
                path.as_ref()
                    .map_or_else(|| "无".to_owned(), |path| path.display().to_string())
            ),
            Self::NotFile { path } => write!(formatter, "内容输入不是普通文件：{}", path.display()),
            Self::OutsidePack { root, resolved } => write!(
                formatter,
                "资源 {} 位于提供包 {} 之外",
                resolved.display(),
                root.display()
            ),
            Self::Image { path, source } => {
                write!(formatter, "PNG {} 无效：{source}", path.display())
            }
            Self::Pixels { path, source } => {
                write!(formatter, "图片 {} 的像素无效：{source}", path.display())
            }
            Self::Compile(source) => write!(formatter, "内容编译失败：{source}"),
            Self::UnboundProvider(pack) => write!(formatter, "资源提供包未绑定目录：{pack}"),
        }
    }
}

impl std::error::Error for LoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Utf8 { source, .. } => Some(source),
            Self::Parse { source, .. } => Some(source),
            Self::Image { source, .. } => Some(source),
            Self::Pixels { source, .. } => Some(source),
            Self::Compile(source) => Some(source),
            _ => None,
        }
    }
}
