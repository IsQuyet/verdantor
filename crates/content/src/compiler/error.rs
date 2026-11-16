use std::{error::Error, fmt};

use crate::{PackId, ResourcePath, StableName, TextureError};

/// 内容编译或产物重建失败，不通过加载顺序或静默缩放兜底。
#[derive(Debug)]
pub enum CompileError {
    /// 源名称不符合稳定身份语法。
    InvalidName {
        /// 来源包。
        pack: String,
        /// 失败字段。
        field: &'static str,
        /// 保留的原文。
        value: String,
    },
    /// 只接受当前源格式。
    UnsupportedSourceVersion {
        /// 来源包。
        pack: String,
        /// 实际版本。
        version: u32,
    },
    /// 包身份重复。
    DuplicatePack(PackId),
    /// 依赖包缺失。
    MissingDependency {
        /// 发起方。
        pack: PackId,
        /// 缺失依赖。
        dependency: PackId,
    },
    /// 未解析的包之间存在循环。
    DependencyCycle(Vec<PackId>),
    /// 重复 Define 不构成覆盖。
    DuplicateDefinition {
        /// 定义方。
        pack: PackId,
        /// 目标稳定身份。
        content: StableName,
    },
    /// 替换前驱不在依赖闭包内。
    UndeclaredOverride {
        /// 替换方。
        pack: PackId,
        /// 声明前驱。
        after: PackId,
    },
    /// 声明前驱与当前有效提供者不一致。
    ConflictingOverride {
        /// 替换方。
        pack: PackId,
        /// 目标稳定身份。
        content: StableName,
        /// 声明前驱。
        expected: PackId,
        /// 实际提供者，目标不存在时为空。
        actual: Option<PackId>,
    },
    /// 某世界列或资源表超出其编号空间。
    TooManyStates(&'static str),
    /// 引用缺失、非法或类别不符。
    InvalidReference {
        /// 引用发起方。
        content: StableName,
        /// 源字段。
        field: &'static str,
        /// 引用原文。
        value: String,
        /// 要求的类别。
        expected: &'static str,
        /// 实际类别，缺失或非法名称时为空。
        actual: Option<&'static str>,
    },
    /// 数值或关系不满足内容规则。
    InvalidParameter {
        /// 定义身份。
        content: StableName,
        /// 源字段。
        field: &'static str,
        /// 明确原因。
        reason: &'static str,
    },
    /// 同一无序自然材料对被多次声明。
    DuplicateTransition {
        /// 已规范排序的材料对。
        materials: [StableName; 2],
        /// 首个策略身份。
        first: StableName,
        /// 竞争策略身份。
        second: StableName,
    },
    /// PNG 加载失败，保留有效提供包、内容身份、路径与底层错误。
    Resource {
        /// 有效定义的提供包。
        pack: PackId,
        /// 纹理稳定身份。
        content: StableName,
        /// 包内资源路径。
        path: ResourcePath,
        /// I/O 或解码器原始错误。
        source: Box<dyn Error + Send + Sync>,
    },
    /// 某个纹理的可信像素或过程参数不合法。
    InvalidTexture {
        /// 纹理稳定身份。
        content: StableName,
        /// 布局或过程生成诊断。
        source: TextureError,
    },
    /// 尺寸受检运算失败。
    Texture(TextureError),
    /// 超过实际使用的编译预算。
    LimitExceeded {
        /// 预算名称。
        limit: &'static str,
        /// 请求数量。
        actual: u64,
        /// 当前允许上限。
        maximum: u64,
    },
    /// JSON 产物语法、字段或序列化无效。
    Artifact(serde_json::Error),
    /// 编译格式不受支持。
    UnsupportedArtifactVersion(u32),
    /// 产物描述、资源布局或引用不符合编译合同。
    InvalidArtifact(&'static str),
    /// 重新派生身份与声明身份不一致。
    ArtifactHashMismatch,
    /// 产物包含重复稳定定义。
    DuplicateArtifactDefinition(StableName),
}
impl fmt::Display for CompileError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidName { pack, field, value } => {
                write!(formatter, "包 {pack} 的 {field} 身份非法：{value}")
            }
            Self::UnsupportedSourceVersion { pack, version } => {
                write!(formatter, "包 {pack} 的源格式版本 {version} 不受支持")
            }
            Self::DuplicatePack(pack) => write!(formatter, "包身份重复：{pack}"),
            Self::MissingDependency { pack, dependency } => {
                write!(formatter, "包 {pack} 缺少依赖 {dependency}")
            }
            Self::DependencyCycle(packs) => write!(formatter, "包依赖存在循环：{packs:?}"),
            Self::DuplicateDefinition { pack, content } => {
                write!(formatter, "包 {pack} 重复定义 {content}，必须显式替换")
            }
            Self::UndeclaredOverride { pack, after } => {
                write!(formatter, "包 {pack} 替换 {after} 的内容但未声明依赖")
            }
            Self::ConflictingOverride {
                pack,
                content,
                expected,
                actual,
            } => write!(
                formatter,
                "包 {pack} 替换 {content} 要求前驱 {expected}，实际为 {actual:?}"
            ),
            Self::TooManyStates(column) => write!(formatter, "{column} 状态超过非空编号范围"),
            Self::InvalidReference {
                content,
                field,
                value,
                expected,
                actual,
            } => write!(
                formatter,
                "内容 {content} 的 {field} 引用 {value} 要求 {expected}，实际为 {actual:?}"
            ),
            Self::InvalidParameter {
                content,
                field,
                reason,
            } => write!(formatter, "内容 {content} 的 {field} 无效：{reason}"),
            Self::DuplicateTransition {
                materials,
                first,
                second,
            } => write!(
                formatter,
                "材料对 {} / {} 的过渡策略竞争：{first} 与 {second}",
                materials[0], materials[1]
            ),
            Self::Resource {
                pack,
                content,
                path,
                source,
            } => write!(
                formatter,
                "包 {pack} 的纹理 {content} 无法加载 {path}：{source}"
            ),
            Self::InvalidTexture { content, source } => {
                write!(formatter, "纹理 {content} 无效：{source}")
            }
            Self::Texture(source) => fmt::Display::fmt(source, formatter),
            Self::LimitExceeded {
                limit,
                actual,
                maximum,
            } => write!(formatter, "{limit} 超出预算：请求 {actual}，上限 {maximum}"),
            Self::Artifact(error) => write!(formatter, "内容产物无效：{error}"),
            Self::UnsupportedArtifactVersion(version) => {
                write!(formatter, "内容产物版本 {version} 不受支持")
            }
            Self::InvalidArtifact(reason) => write!(formatter, "内容产物结构无效：{reason}"),
            Self::ArtifactHashMismatch => {
                formatter.write_str("内容产物摘要与规范定义及编译资源不一致")
            }
            Self::DuplicateArtifactDefinition(name) => write!(formatter, "内容产物重复定义 {name}"),
        }
    }
}
impl Error for CompileError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Artifact(error) => Some(error),
            Self::Resource { source, .. } => Some(source.as_ref()),
            Self::InvalidTexture { source, .. } | Self::Texture(source) => Some(source),
            _ => None,
        }
    }
}

#[derive(Debug)]
pub(super) struct ResourceLoaderRequired;
impl fmt::Display for ResourceLoaderRequired {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("PNG 纹理需要 compile_with_resources 提供像素加载器")
    }
}
impl Error for ResourceLoaderRequired {}
