use std::{collections::BTreeMap, sync::Arc};

use content::{CompiledContent, ContentChunk};
use space::{ChunkKey, SpaceId};
use world_state::{GenerationId, WorldId};

use crate::{StorageError, limits::MAX_SPEC_BYTES};

/// 生成实现拥有的持久规格。`format` 标识算法及该算法的规格版本，`bytes` 编码全部生成参数。
/// 存储逐字节保留规格，打开时交给生成实现解析，生成实现负责拒绝未知版本或参数。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GeneratorSpec {
    format: Box<str>,
    bytes: Box<[u8]>,
}

impl GeneratorSpec {
    /// 构造带格式标识的生成规格。
    ///
    /// # Errors
    ///
    /// 标识为空、带有非法字符或载荷超过存档限额时返回错误。
    pub fn new(
        format: impl Into<Box<str>>,
        bytes: impl Into<Box<[u8]>>,
    ) -> Result<Self, StorageError> {
        let format = format.into();
        let bytes = bytes.into();
        if format.is_empty()
            || format.len() > 128
            || !format
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"_:-.".contains(&b))
            || bytes.len() > MAX_SPEC_BYTES
        {
            return Err(StorageError::Invalid("生成规格"));
        }
        Ok(Self { format, bytes })
    }

    /// 生成规格的算法与版本标识。
    #[must_use]
    pub fn format(&self) -> &str {
        &self.format
    }

    /// 生成实现拥有的完整参数字节。
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// 单一空间的持久规格，由注入的生成实现解释。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedSpace {
    /// 持久空间身份。
    pub id: SpaceId,
    /// 构造该空间规范基线所需的持久规格。
    pub spec: GeneratorSpec,
}

/// 创建新世界所需的权威起始配置。
#[derive(Debug, Clone)]
pub struct NewWorld {
    /// 世界的稳定身份。用于打开已存在文件时核验身份。
    pub id: WorldId,
    /// 生成器的世界级默认规格。
    pub generator: GeneratorSpec,
    /// 各空间独立的生成参数。提交事务仍覆盖整个世界。
    pub spaces: Vec<SavedSpace>,
}

/// 已绑定已保存规格与本次运行的内容解释的生成实现。
pub trait BaselineProvider: Send + Sync + 'static {
    /// 某空间实际绑定的生成身份。
    ///
    /// # Errors
    ///
    /// 生成器不支持该登记空间时返回诊断。
    fn generation(&self, space: SpaceId) -> Result<GenerationId, StorageError>;

    /// 按规格重建指定区域的生成基线。
    ///
    /// # Errors
    ///
    /// 无法取得指定空间或生成基线时返回诊断。
    fn baseline(&self, key: ChunkKey) -> Result<ContentChunk, StorageError>;
}

pub(crate) struct Source {
    pub(crate) generator: GeneratorSpec,
    pub(crate) spaces: Vec<SavedSpace>,
    pub(crate) generations: BTreeMap<u32, GenerationId>,
    pub(crate) content: Arc<CompiledContent>,
}

impl Source {
    pub(crate) fn generation(&self, space: SpaceId) -> Result<GenerationId, StorageError> {
        self.generations
            .get(&space.0)
            .copied()
            .ok_or(StorageError::UnknownSpace(space))
    }

    pub(crate) fn check(
        &self,
        key: ChunkKey,
        generation: GenerationId,
        baseline: &ContentChunk,
    ) -> Result<(), StorageError> {
        if self.generation(key.space())? != generation
            || self.content.id() != baseline.content().id()
        {
            return Err(StorageError::SourceMismatch(key));
        }
        Ok(())
    }
}

pub(crate) fn generation_from_bytes(bytes: [u8; 32]) -> GenerationId {
    GenerationId::from_hash(blake3::Hash::from_bytes(bytes))
}

pub(crate) fn world_generation(
    spaces: &[SavedSpace],
    generations: &BTreeMap<u32, GenerationId>,
    generator: &GeneratorSpec,
) -> Result<GenerationId, StorageError> {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"Verdantor.WorldStorage.Generation.v1\0");
    write_spec(&mut hasher, generator)?;
    for space in spaces {
        hasher.update(&space.id.0.to_le_bytes());
        write_spec(&mut hasher, &space.spec)?;
        let id = generations
            .get(&space.id.0)
            .ok_or(StorageError::UnknownSpace(space.id))?;
        hasher.update(&id.bytes());
    }
    Ok(GenerationId::from_hash(hasher.finalize()))
}

fn write_spec(hasher: &mut blake3::Hasher, spec: &GeneratorSpec) -> Result<(), StorageError> {
    for bytes in [spec.format().as_bytes(), spec.bytes()] {
        let len = u32::try_from(bytes.len()).map_err(|_| StorageError::Invalid("规格过大"))?;
        hasher.update(&len.to_le_bytes());
        hasher.update(bytes);
    }
    Ok(())
}
