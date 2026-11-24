use std::{
    collections::BTreeMap,
    io::{self, Write},
};

use schemars::{JsonSchema, Schema, schema_for};
use serde::{Deserialize, Serialize};

use crate::{ContentLimits, StableName, limits::check_usize, source::with_format_version};

use super::{
    super::{
        CompileError, CompiledContent,
        model::{
            COMPILED_FORMAT_VERSION, CanonicalDefinition, CompiledTextureArray,
            CompiledTextureLayer, ContentId, TextureArrayData, TextureLayerData,
        },
    },
    budget::check_artifact_budget,
};

#[derive(Deserialize)]
struct VersionHeader {
    format_version: u32,
}

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(rename = "CompiledDefinition")]
struct DefinitionRecord<I, D> {
    id: I,
    definition: D,
}

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(rename = "CompiledArtifact")]
struct ArtifactRecord<D, A> {
    format_version: u32,
    content_id: ContentId,
    definitions: D,
    texture_arrays: A,
}

type ArtifactInput = ArtifactRecord<
    Vec<DefinitionRecord<StableName, CanonicalDefinition>>,
    Vec<TextureArrayData<TextureLayerData>>,
>;

#[derive(Serialize)]
struct HashInput<'a> {
    definitions: &'a BTreeMap<StableName, CanonicalDefinition>,
    texture_arrays: &'a [CompiledTextureArray],
}

/// 从完整编译产物的真实解码声明派生 Schema，并绑定编译版本。
#[must_use]
pub fn compiled_schema() -> Schema {
    with_format_version(schema_for!(ArtifactInput), COMPILED_FORMAT_VERSION)
}

impl CompiledContent {
    /// 写出单个完整 JSON，包含规范稳定引用、数组元数据及真实 mip 像素，不含源路径。
    ///
    /// # Errors
    ///
    /// 序列化失败或超过创建快照时指定的产物字节预算时返回错误。
    pub fn artifact_json(&self) -> Result<Vec<u8>, CompileError> {
        let output = ArtifactRecord {
            format_version: COMPILED_FORMAT_VERSION,
            content_id: self.id,
            definitions: self
                .definitions
                .iter()
                .map(|(id, definition)| DefinitionRecord { id, definition })
                .collect::<Vec<_>>(),
            texture_arrays: self.arrays.as_slice(),
        };
        let mut buffer = ArtifactBuffer {
            bytes: Vec::new(),
            maximum: self.limits.max_artifact_bytes,
            exceeded: None,
        };
        if let Err(error) = serde_json::to_writer_pretty(&mut buffer, &output) {
            if let Some(actual) = buffer.exceeded {
                check_usize("产物字节", actual, buffer.maximum)?;
            }
            return Err(CompileError::Artifact(error));
        }
        Ok(buffer.bytes)
    }

    /// 在默认资源预算内重建完整可信快照，不信任外部编号或摘要。
    ///
    /// # Errors
    ///
    /// 旧版本、非法结构/引用/像素、错误 mip、超预算或身份不符时拒绝。
    pub fn from_artifact_json(bytes: &[u8]) -> Result<Self, CompileError> {
        Self::from_artifact_json_with_limits(bytes, ContentLimits::default())
    }

    /// 在 I/O 层指定的真实预算内加载，先检查 JSON 大小与资源计数，再反序列化完整像素。
    ///
    /// # Errors
    ///
    /// 与 `from_artifact_json` 相同，任何预算超限都不会被静默修正。
    pub fn from_artifact_json_with_limits(
        bytes: &[u8],
        limits: ContentLimits,
    ) -> Result<Self, CompileError> {
        check_usize("产物字节", bytes.len(), limits.max_artifact_bytes)?;
        let header: VersionHeader =
            serde_json::from_slice(bytes).map_err(CompileError::Artifact)?;
        if header.format_version != COMPILED_FORMAT_VERSION {
            return Err(CompileError::UnsupportedArtifactVersion(
                header.format_version,
            ));
        }
        check_artifact_budget(bytes, limits)?;
        let input: ArtifactInput = serde_json::from_slice(bytes).map_err(CompileError::Artifact)?;
        if input.format_version != COMPILED_FORMAT_VERSION {
            return Err(CompileError::UnsupportedArtifactVersion(
                input.format_version,
            ));
        }
        check_usize(
            "有效定义数量",
            input.definitions.len(),
            limits.max_definitions,
        )?;
        let mut definitions = BTreeMap::new();
        for entry in input.definitions {
            if definitions
                .insert(entry.id.clone(), entry.definition)
                .is_some()
            {
                return Err(CompileError::DuplicateArtifactDefinition(entry.id));
            }
        }
        let arrays = input
            .texture_arrays
            .into_iter()
            .map(|array| {
                CompiledTextureArray(TextureArrayData {
                    width: array.width,
                    height: array.height,
                    layers: array.layers.into_iter().map(CompiledTextureLayer).collect(),
                })
            })
            .collect();
        let content = Self::from_parts(definitions, arrays, limits)?;
        if content.id != input.content_id {
            return Err(CompileError::ArtifactHashMismatch);
        }
        Ok(content)
    }
}

pub(in crate::compiler) fn content_id(
    definitions: &BTreeMap<StableName, CanonicalDefinition>,
    texture_arrays: &[CompiledTextureArray],
) -> Result<ContentId, CompileError> {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"verdantor-compiled-content\0");
    hasher.update(&COMPILED_FORMAT_VERSION.to_le_bytes());
    serde_json::to_writer(
        HashWriter(&mut hasher),
        &HashInput {
            definitions,
            texture_arrays,
        },
    )
    .map_err(CompileError::Artifact)?;
    Ok(ContentId(*hasher.finalize().as_bytes()))
}

struct HashWriter<'a>(&'a mut blake3::Hasher);
impl Write for HashWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct ArtifactBuffer {
    bytes: Vec<u8>,
    maximum: usize,
    exceeded: Option<usize>,
}
impl Write for ArtifactBuffer {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let length = self
            .bytes
            .len()
            .checked_add(bytes.len())
            .ok_or_else(|| io::Error::other("产物字节数量溢出"))?;
        if length > self.maximum {
            self.exceeded = Some(length);
            return Err(io::Error::other("产物超出指定字节预算"));
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
