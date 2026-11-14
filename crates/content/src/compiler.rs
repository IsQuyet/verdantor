use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    num::NonZeroU8,
    sync::Arc,
};

use serde::{Deserialize, Serialize};
use voxel::{ChunkData, ChunkIndex, LiquidId, NaturalId, SampleRules, VoxelSample};

use crate::{
    ContentRuleError, DefinitionBody, DefinitionChange, LiquidForm, LiquidState, PackId,
    PackSource, SOURCE_FORMAT_VERSION, StableName,
};

const COMPILED_FORMAT_VERSION: u32 = 1;

/// 由有效定义与编译格式派生的内容身份，不含机器路径或运行时句柄。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ContentId([u8; 32]);

impl ContentId {
    /// 完整的 256 位内容摘要。
    #[must_use]
    pub const fn bytes(self) -> [u8; 32] {
        self.0
    }
}
impl fmt::Display for ContentId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in self.0 {
            write!(formatter, "{byte:02x}")?;
        }
        Ok(())
    }
}

/// 内容编译失败，保留包、目标或字段上下文，不以加载顺序兜底。
#[derive(Debug)]
pub enum CompileError {
    /// 名称不满足稳定身份语法。
    InvalidName {
        /// 包或清单来源。
        pack: String,
        /// 失败的源字段。
        field: &'static str,
        /// 未被自动修改的原值。
        value: String,
    },
    /// 源格式尚不受支持。
    UnsupportedSourceVersion {
        /// 清单中的包名。
        pack: String,
        /// 实际源版本。
        version: u32,
    },
    /// 包身份重复。
    DuplicatePack(PackId),
    /// 依赖包缺失。
    MissingDependency {
        /// 依赖发起方。
        pack: PackId,
        /// 缺失的依赖。
        dependency: PackId,
    },
    /// 剩余包之间存在循环依赖。
    DependencyCycle(Vec<PackId>),
    /// 未使用 Replace 的重复内容定义。
    DuplicateDefinition {
        /// 当前定义方。
        pack: PackId,
        /// 被重复定义的内容。
        content: StableName,
    },
    /// 替换未声明对前驱包的依赖。
    UndeclaredOverride {
        /// 替换发起方。
        pack: PackId,
        /// 未进入依赖闭包的前驱。
        after: PackId,
    },
    /// 替换的前驱与实际有效提供者不同，或目标不存在。
    ConflictingOverride {
        /// 替换发起方。
        pack: PackId,
        /// 替换目标。
        content: StableName,
        /// 声明的前驱提供者。
        expected: PackId,
        /// 当前有效提供者。
        actual: Option<PackId>,
    },
    /// 某列展开后的非空状态超过 u16 编号空间。
    TooManyStates(&'static str),
    /// 编译产物的结构或序列化失败。
    Artifact(serde_json::Error),
    /// 编译产物格式不受支持。
    UnsupportedArtifactVersion(u32),
    /// 编译产物的有效定义与其声明身份不符。
    ArtifactHashMismatch,
    /// 编译产物包含重复的稳定定义。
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
            Self::TooManyStates(column) => {
                write!(formatter, "{column} 列状态超过 u16 非空编号范围")
            }
            Self::Artifact(error) => write!(formatter, "内容产物无效：{error}"),
            Self::UnsupportedArtifactVersion(version) => {
                write!(formatter, "内容产物版本 {version} 不受支持")
            }
            Self::ArtifactHashMismatch => formatter.write_str("内容产物摘要与有效定义不一致"),
            Self::DuplicateArtifactDefinition(name) => write!(formatter, "内容产物重复定义 {name}"),
        }
    }
}
impl std::error::Error for CompileError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Artifact(error) => Some(error),
            _ => None,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CompiledDefinition {
    id: StableName,
    definition: DefinitionBody,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Artifact {
    format_version: u32,
    content_id: ContentId,
    definitions: Vec<CompiledDefinition>,
}

/// 由一组包编译得到的不可变状态表与解释规则。
///
/// 编号 0 在三列中始终为空。运行时表的位置由稳定身份排序与固定属性顺序派生。
#[derive(Debug)]
pub struct CompiledContent {
    id: ContentId,
    definitions: BTreeMap<StableName, DefinitionBody>,
    natural_ids: BTreeMap<StableName, NaturalId>,
    natural_names: Vec<StableName>,
    liquid_ids: BTreeMap<LiquidState, LiquidId>,
    liquid_states: Vec<LiquidState>,
}

impl CompiledContent {
    fn from_definitions(
        definitions: BTreeMap<StableName, DefinitionBody>,
    ) -> Result<Self, CompileError> {
        let canonical = serde_json::to_vec(&definitions).map_err(CompileError::Artifact)?;
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"verdantor-compiled-content\0");
        hasher.update(&COMPILED_FORMAT_VERSION.to_le_bytes());
        hasher.update(&canonical);
        let id = ContentId(*hasher.finalize().as_bytes());
        let mut natural_ids = BTreeMap::new();
        let mut natural_names = Vec::new();
        let mut liquid_ids = BTreeMap::new();
        let mut liquid_states = Vec::new();
        for (name, body) in &definitions {
            match body {
                DefinitionBody::Natural {} => {
                    let id = u16::try_from(natural_names.len() + 1)
                        .map_err(|_| CompileError::TooManyStates("自然"))?;
                    natural_ids.insert(name.clone(), NaturalId(id));
                    natural_names.push(name.clone());
                }
                DefinitionBody::Liquid { max_level } => {
                    let forms = std::iter::once(LiquidForm::Source)
                        .chain(
                            (1..=max_level.get())
                                .filter_map(NonZeroU8::new)
                                .map(LiquidForm::Flowing),
                        )
                        .chain(
                            (1..=max_level.get())
                                .filter_map(NonZeroU8::new)
                                .map(LiquidForm::Finite),
                        );
                    for form in forms {
                        let id = u16::try_from(liquid_states.len() + 1)
                            .map_err(|_| CompileError::TooManyStates("液体"))?;
                        let state = LiquidState {
                            kind: name.clone(),
                            form,
                        };
                        liquid_ids.insert(state.clone(), LiquidId(id));
                        liquid_states.push(state);
                    }
                }
            }
        }
        Ok(Self {
            id,
            definitions,
            natural_ids,
            natural_names,
            liquid_ids,
            liquid_states,
        })
    }

    /// 内容的规范身份。
    #[must_use]
    pub const fn id(&self) -> ContentId {
        self.id
    }

    /// 按稳定名称查找自然材料编号，名称不存在或属于另一类别时返回 None。
    #[must_use]
    pub fn natural_id(&self, name: &str) -> Option<NaturalId> {
        self.natural_ids.get(name).copied()
    }

    /// 按编号取得自然材料稳定身份，0 与未知编号没有材料。
    #[must_use]
    pub fn natural_name(&self, id: NaturalId) -> Option<&StableName> {
        self.natural_names.get(usize::from(id.0).checked_sub(1)?)
    }

    /// 按稳定液体状态查找运行时编号。
    #[must_use]
    pub fn liquid_id(&self, state: &LiquidState) -> Option<LiquidId> {
        self.liquid_ids.get(state).copied()
    }

    /// 按编号取得液体形态与等级，0 与未知编号没有状态。
    #[must_use]
    pub fn liquid_state(&self, id: LiquidId) -> Option<&LiquidState> {
        self.liquid_states.get(usize::from(id.0).checked_sub(1)?)
    }

    /// 生成版本化开发产物，不保存运行时表位置。
    ///
    /// # Errors
    ///
    /// JSON 序列化失败时保留其诊断。
    pub fn artifact_json(&self) -> Result<Vec<u8>, CompileError> {
        serde_json::to_vec_pretty(&Artifact {
            format_version: COMPILED_FORMAT_VERSION,
            content_id: self.id,
            definitions: self
                .definitions
                .iter()
                .map(|(id, definition)| CompiledDefinition {
                    id: id.clone(),
                    definition: definition.clone(),
                })
                .collect(),
        })
        .map_err(CompileError::Artifact)
    }

    /// 加载编译产物，验证格式与摘要后重新构造可信状态表。
    ///
    /// # Errors
    ///
    /// 无效字段、非法稳定身份、不支持的格式、状态空间溢出或摘要不符时拒绝加载。
    pub fn from_artifact_json(bytes: &[u8]) -> Result<Self, CompileError> {
        let artifact: Artifact = serde_json::from_slice(bytes).map_err(CompileError::Artifact)?;
        if artifact.format_version != COMPILED_FORMAT_VERSION {
            return Err(CompileError::UnsupportedArtifactVersion(
                artifact.format_version,
            ));
        }
        let mut definitions = BTreeMap::new();
        for entry in artifact.definitions {
            if definitions
                .insert(entry.id.clone(), entry.definition)
                .is_some()
            {
                return Err(CompileError::DuplicateArtifactDefinition(entry.id));
            }
        }
        let compiled = Self::from_definitions(definitions)?;
        if compiled.id != artifact.content_id {
            return Err(CompileError::ArtifactHashMismatch);
        }
        Ok(compiled)
    }
}

impl SampleRules for CompiledContent {
    type Error = ContentRuleError;
    fn validate(&self, sample: VoxelSample) -> Result<(), Self::Error> {
        if sample.natural.material().0 != 0
            && self.natural_name(sample.natural.material()).is_none()
        {
            return Err(ContentRuleError::UnknownNatural(sample.natural.material()));
        }
        if sample.block.0 != 0 {
            return Err(ContentRuleError::UnknownBlock(sample.block));
        }
        if sample.liquid.0 != 0 && self.liquid_state(sample.liquid).is_none() {
            return Err(ContentRuleError::UnknownLiquid(sample.liquid));
        }
        if sample.natural.is_inside() && sample.liquid.0 != 0 {
            return Err(ContentRuleError::NaturalWithLiquid);
        }
        Ok(())
    }
}

/// 一份载荷与解释它的内容快照不可分地交接。
#[derive(Debug, Clone)]
pub struct ContentChunk {
    content: Arc<CompiledContent>,
    data: ChunkData,
}

impl ContentChunk {
    /// 绑定并校验 Chunk，不使用当前全局注册表解释传入编号。
    ///
    /// # Errors
    ///
    /// 任意格不符合这份内容快照时返回其位置与原因。
    pub fn new(
        content: Arc<CompiledContent>,
        data: ChunkData,
    ) -> Result<Self, (ChunkIndex, ContentRuleError)> {
        data.validate_content(content.as_ref())?;
        Ok(Self { content, data })
    }

    /// 与载荷绑定的不可变内容解释上下文。
    #[must_use]
    pub const fn content(&self) -> &Arc<CompiledContent> {
        &self.content
    }

    /// 在上述上下文中解释的不可变三列载荷。
    #[must_use]
    pub const fn data(&self) -> &ChunkData {
        &self.data
    }
}

/// 解析包依赖与显式覆盖，得到唯一有效定义后编译状态表。
///
/// # Errors
///
/// 非法身份、缺失或循环依赖、重复定义、竞争替换及状态空间溢出时返回诊断。
pub fn compile(sources: &[PackSource]) -> Result<CompiledContent, CompileError> {
    let mut packs = BTreeMap::new();
    for source in sources {
        let manifest = &source.manifest;
        if manifest.format_version != SOURCE_FORMAT_VERSION {
            return Err(CompileError::UnsupportedSourceVersion {
                pack: manifest.id.clone(),
                version: manifest.format_version,
            });
        }
        let id = parse_pack(&manifest.id, "id", &manifest.id)?;
        let dependencies = manifest
            .dependencies
            .iter()
            .map(|value| parse_pack(&manifest.id, "dependencies", value))
            .collect::<Result<BTreeSet<_>, _>>()?;
        if packs.insert(id.clone(), (source, dependencies)).is_some() {
            return Err(CompileError::DuplicatePack(id));
        }
    }
    for (id, (_, dependencies)) in &packs {
        for dependency in dependencies {
            if !packs.contains_key(dependency) {
                return Err(CompileError::MissingDependency {
                    pack: id.clone(),
                    dependency: dependency.clone(),
                });
            }
        }
    }
    let mut closures: BTreeMap<PackId, BTreeSet<PackId>> = BTreeMap::new();
    let mut resolved: BTreeMap<StableName, (PackId, DefinitionBody)> = BTreeMap::new();
    while closures.len() < packs.len() {
        let next = packs.iter().find(|(id, (_, dependencies))| {
            !closures.contains_key(*id) && dependencies.iter().all(|id| closures.contains_key(id))
        });
        let Some((id, (source, dependencies))) = next else {
            return Err(CompileError::DependencyCycle(
                packs
                    .keys()
                    .filter(|id| !closures.contains_key(*id))
                    .cloned()
                    .collect(),
            ));
        };
        let mut closure = dependencies.clone();
        for dependency in dependencies {
            if let Some(ancestors) = closures.get(dependency) {
                closure.extend(ancestors.iter().cloned());
            }
        }
        for change in &source.definitions {
            let (target, body, after) = match change {
                DefinitionChange::Define { id, definition } => (id, definition, None),
                DefinitionChange::Replace {
                    id,
                    definition,
                    after,
                } => (id, definition, Some(after)),
            };
            let name = StableName::new(target.clone()).map_err(|_| CompileError::InvalidName {
                pack: id.to_string(),
                field: "definitions.id",
                value: target.clone(),
            })?;
            if let Some(after) = after {
                let expected = parse_pack(id.as_str(), "definitions.after", after)?;
                if !closure.contains(&expected) {
                    return Err(CompileError::UndeclaredOverride {
                        pack: id.clone(),
                        after: expected,
                    });
                }
                let actual = resolved.get(&name).map(|(provider, _)| provider.clone());
                if actual.as_ref() != Some(&expected) {
                    return Err(CompileError::ConflictingOverride {
                        pack: id.clone(),
                        content: name,
                        expected,
                        actual,
                    });
                }
            } else if resolved.contains_key(&name) {
                return Err(CompileError::DuplicateDefinition {
                    pack: id.clone(),
                    content: name,
                });
            }
            resolved.insert(name, (id.clone(), body.clone()));
        }
        closures.insert(id.clone(), closure);
    }
    CompiledContent::from_definitions(
        resolved
            .into_iter()
            .map(|(name, (_, body))| (name, body))
            .collect(),
    )
}

fn parse_pack(pack: &str, field: &'static str, value: &str) -> Result<PackId, CompileError> {
    PackId::new(value).map_err(|_| CompileError::InvalidName {
        pack: pack.to_owned(),
        field,
        value: value.to_owned(),
    })
}
