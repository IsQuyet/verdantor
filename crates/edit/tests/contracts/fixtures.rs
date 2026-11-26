use std::{collections::HashMap, sync::Arc};

use content::{CompiledContent, ContentChunk, PackSource, compile};
use edit::ChunkSource;
use space::{ChunkKey, SpaceId, WorldPos};
use voxel::{BlockId, ChunkData, ChunkIndex, LiquidId, Lookup, NaturalId, VoxelSample};

pub(crate) struct TestWorld {
    pub(crate) content: Arc<CompiledContent>,
    pub(crate) chunks: HashMap<ChunkKey, ContentChunk>,
}

impl TestWorld {
    pub(crate) fn new() -> Self {
        let manifest = include_str!("../../../../content/verdantor.base/manifest.json");
        let definitions = include_str!("../../../../content/verdantor.base/definitions.json");
        let pack = PackSource::parse(manifest, definitions).expect("基础内容包有效");
        let content = Arc::new(compile(&[pack]).expect("基础内容包可编译"));
        Self {
            content,
            chunks: HashMap::new(),
        }
    }

    pub(crate) fn insert_air(&mut self, key: ChunkKey) {
        let chunk = ContentChunk::new(
            Arc::clone(&self.content),
            ChunkData::uniform(VoxelSample::AIR),
        )
        .expect("空气块合法");
        self.chunks.insert(key, chunk);
    }

    pub(crate) fn set_sample(&mut self, pos: WorldPos, sample: VoxelSample) {
        let key = ChunkKey::containing(pos);
        let index = ChunkIndex::containing(pos);
        let existing = self.chunks.get(&key).map_or_else(
            || ChunkData::uniform(VoxelSample::AIR),
            |c| c.data().clone(),
        );
        let mut editor = existing.edit();
        editor.set_natural(index, sample.natural);
        editor.set_block(index, sample.block);
        editor.set_liquid(index, sample.liquid);
        let chunk =
            ContentChunk::new(Arc::clone(&self.content), editor.finish()).expect("测试采样合法");
        self.chunks.insert(key, chunk);
    }

    pub(crate) fn sample(&self, pos: WorldPos) -> VoxelSample {
        let key = ChunkKey::containing(pos);
        let index = ChunkIndex::containing(pos);
        self.chunks[&key].data().get(index)
    }

    pub(crate) fn rock(&self) -> NaturalId {
        self.content.natural_id("verdantor:rock").expect("岩石存在")
    }

    pub(crate) fn stone(&self) -> BlockId {
        self.content
            .block_id("verdantor:stone_cube")
            .expect("立方体石头存在")
    }

    pub(crate) fn stair(&self) -> BlockId {
        self.content
            .block_id("verdantor:stone_stair")
            .expect("共存模板存在")
    }

    pub(crate) fn water(&self) -> LiquidId {
        let state = content::LiquidState {
            kind: content::StableName::new("verdantor:water").expect("合法稳定名"),
            form: content::LiquidForm::Source,
        };
        self.content.liquid_id(&state).expect("水源存在")
    }
}

impl ChunkSource for TestWorld {
    fn chunk(&self, key: ChunkKey) -> Lookup<ContentChunk> {
        match self.chunks.get(&key) {
            Some(chunk) => Lookup::Known(chunk.clone()),
            None => Lookup::NotResident,
        }
    }
}

pub(crate) fn pos(x: i64, y: i64, z: i64) -> WorldPos {
    WorldPos::new(SpaceId(0), [x, y, z])
}
