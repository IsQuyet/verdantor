//! 本地持久化世界存档打开、地形生成规格编解码与同源基线提供方。

use std::{path::Path, sync::Arc};

use content::{CompiledContent, ContentChunk};
use serde::{Deserialize, Serialize};
use space::{ChunkKey, SpaceId};
use storage::{
    BaselineProvider, GeneratorSpec, NewWorld, OpenedWorld, SaveLimits, SavedSpace, StorageError,
    WorldStore,
};
use uuid::Uuid;
use world_state::{GenerationId, WorldId};
use worldgen::{Generator, Scratch, TerrainBindings, TerrainGenerator, TerrainParameters};

fn terrain_spec_format() -> String {
    format!("verdantor:terrain:v{}", TerrainGenerator::SPEC_VERSION)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TerrainSpecV1 {
    seed: u64,
    base_height: i64,
    sea_level: i64,
    relief: u16,
    caves: bool,
    rock: String,
    soil: String,
    sand: String,
    water: String,
}

impl TerrainSpecV1 {
    fn from_parts(parameters: TerrainParameters, bindings: &TerrainBindings) -> Self {
        Self {
            seed: parameters.seed,
            base_height: parameters.base_height,
            sea_level: parameters.sea_level,
            relief: parameters.relief,
            caves: parameters.caves,
            rock: bindings.rock.clone(),
            soil: bindings.soil.clone(),
            sand: bindings.sand.clone(),
            water: bindings.water.clone(),
        }
    }

    fn into_parts(self) -> (TerrainParameters, TerrainBindings) {
        (
            TerrainParameters {
                seed: self.seed,
                base_height: self.base_height,
                sea_level: self.sea_level,
                relief: self.relief,
                caves: self.caves,
            },
            TerrainBindings {
                rock: self.rock,
                soil: self.soil,
                sand: self.sand,
                water: self.water,
            },
        )
    }
}

struct TerrainBaselineProvider(Arc<TerrainGenerator>);

impl BaselineProvider for TerrainBaselineProvider {
    fn generation(&self, space: SpaceId) -> Result<GenerationId, StorageError> {
        Ok(self.0.input_id(space))
    }

    fn baseline(&self, key: ChunkKey) -> Result<ContentChunk, StorageError> {
        let mut scratch = Scratch::default();
        self.0
            .chunk(key, &mut scratch)
            .map_err(|(_, error)| StorageError::Baseline(error.to_string()))
    }
}

fn encode_terrain_spec(
    parameters: TerrainParameters,
    bindings: &TerrainBindings,
) -> Result<GeneratorSpec, StorageError> {
    let payload = serde_json::to_vec(&TerrainSpecV1::from_parts(parameters, bindings))
        .map_err(|error| StorageError::Baseline(error.to_string()))?;
    GeneratorSpec::new(terrain_spec_format(), payload)
}

fn decode_terrain_spec(
    spec: &GeneratorSpec,
    content: Arc<CompiledContent>,
) -> Result<Arc<TerrainGenerator>, StorageError> {
    let expected = terrain_spec_format();
    if spec.format() != expected {
        return Err(StorageError::Baseline(format!(
            "不支持的地形生成规格格式：{}（当前需要 {expected}）",
            spec.format()
        )));
    }
    let decoded: TerrainSpecV1 = serde_json::from_slice(spec.bytes())
        .map_err(|error| StorageError::Baseline(format!("地形生成规格解析失败：{error}")))?;
    let (parameters, bindings) = decoded.into_parts();
    TerrainGenerator::new(content, parameters, &bindings)
        .map(Arc::new)
        .map_err(|error| StorageError::Baseline(error.to_string()))
}

/// 打开或创建持久化本地地形世界，并返回存档与同源地形生成器。
pub(crate) fn open_terrain_world(
    directory: &Path,
    content: Arc<CompiledContent>,
    default_parameters: TerrainParameters,
    default_bindings: &TerrainBindings,
) -> Result<(OpenedWorld, Arc<TerrainGenerator>), StorageError> {
    open_terrain_world_inner(
        directory,
        content,
        default_parameters,
        default_bindings,
        None,
    )
}

#[cfg(test)]
pub(crate) fn open_terrain_world_with_probe(
    directory: &Path,
    content: Arc<CompiledContent>,
    default_parameters: TerrainParameters,
    default_bindings: &TerrainBindings,
    probe: Arc<dyn storage::SaveProbe>,
) -> Result<(OpenedWorld, Arc<TerrainGenerator>), StorageError> {
    open_terrain_world_inner(
        directory,
        content,
        default_parameters,
        default_bindings,
        Some(probe),
    )
}

fn open_terrain_world_inner(
    directory: &Path,
    content: Arc<CompiledContent>,
    default_parameters: TerrainParameters,
    default_bindings: &TerrainBindings,
    probe: Option<Arc<dyn storage::SaveProbe>>,
) -> Result<(OpenedWorld, Arc<TerrainGenerator>), StorageError> {
    let exists = directory.join("world.store").try_exists()?;
    let creation = if exists {
        None
    } else {
        let spec = encode_terrain_spec(default_parameters, default_bindings)?;
        Some(NewWorld {
            id: WorldId::new(Uuid::new_v4()),
            generator: spec.clone(),
            spaces: vec![SavedSpace {
                id: SpaceId(1),
                spec,
            }],
        })
    };
    let mut resolved = None;
    let bind = |spec: &GeneratorSpec,
                spaces: &[SavedSpace],
                content: &Arc<CompiledContent>|
     -> Result<TerrainBaselineProvider, StorageError> {
        let main_space = spaces
            .iter()
            .find(|space| space.id == SpaceId(1))
            .ok_or(StorageError::UnknownSpace(SpaceId(1)))?;
        if main_space.spec != *spec {
            return Err(StorageError::Baseline(
                "主空间生成规格与世界级规格不一致".to_owned(),
            ));
        }
        let generator = decode_terrain_spec(spec, Arc::clone(content))?;
        resolved = Some(Arc::clone(&generator));
        Ok(TerrainBaselineProvider(generator))
    };
    let opened = match probe {
        Some(probe) => WorldStore::open_with_probe(
            directory,
            creation,
            content,
            SaveLimits::default(),
            bind,
            probe,
        )?,
        None => {
            WorldStore::open_or_create(directory, creation, content, SaveLimits::default(), bind)?
        }
    };
    let generator = resolved.ok_or(StorageError::Invalid("生成基线未初始化"))?;
    Ok((opened, generator))
}
