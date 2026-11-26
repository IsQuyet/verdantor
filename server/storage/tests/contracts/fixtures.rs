use std::{path::Path, sync::Arc, time::Duration};

use content::{CompiledContent, ContentChunk, PackSource, SOURCE_FORMAT_VERSION, compile};
use space::{ChunkKey, SpaceId};
use storage::{
    BaselineProvider, CommitPackage, GeneratorSpec, NewWorld, OpenedWorld, SaveLimits, SavedSpace,
    StorageError, WorldStore,
};
use voxel::{BlockId, ChunkData, ChunkIndex, LiquidId, NaturalId, NaturalSample, VoxelSample};
use world_state::{BrickChanges, ChunkSnapshot, ColumnVersion, CommitPoint, GenerationId, WorldId};

pub(super) const WAIT: Duration = Duration::from_secs(10);
pub(super) const SPACE_A: SpaceId = SpaceId(2);
pub(super) const SPACE_B: SpaceId = SpaceId(u32::MAX);

const PREFIX: &str = r#"
 {"operation":"define","id":"test:paint","definition":{"kind":"texture","source":{"kind":"solid","size":[1,1],"color":[1,2,3,255]}}},
 {"operation":"define","id":"test:surface","definition":{"kind":"surface","albedo":"test:paint"}}"#;
const STONE: &str = r#"
 ,{"operation":"define","id":"test:rock","definition":{"kind":"natural"}},
 {"operation":"define","id":"test:stone","definition":{"kind":"cube","faces":["test:surface","test:surface","test:surface","test:surface","test:surface","test:surface"],"period":{"cells":1,"repeats":1}}},
 {"operation":"define","id":"test:water","definition":{"kind":"liquid","max_level":2}}"#;
const ADD: [&str; 3] = [
    r#",{"operation":"define","id":"test:algae","definition":{"kind":"natural"}}"#,
    r#",{"operation":"define","id":"test:acorn","definition":{"kind":"cube","faces":["test:surface","test:surface","test:surface","test:surface","test:surface","test:surface"],"period":{"cells":1,"repeats":1}}}"#,
    r#",{"operation":"define","id":"test:acid","definition":{"kind":"liquid","max_level":2}}"#,
];

pub(super) fn compiled(added: bool) -> Arc<CompiledContent> {
    with_additions([added; 3])
}

pub(super) fn with_additions(include: [bool; 3]) -> Arc<CompiledContent> {
    let added = ADD
        .into_iter()
        .zip(include)
        .filter_map(|(definition, yes)| yes.then_some(definition))
        .collect::<String>();
    let pack = PackSource::parse(
        &format!(r#"{{"format_version":{SOURCE_FORMAT_VERSION},"id":"test","dependencies":[]}}"#),
        &format!("[{PREFIX}{STONE}{added}]"),
    )
    .unwrap();
    Arc::new(compile(&[pack]).unwrap())
}

pub(super) fn creation() -> NewWorld {
    NewWorld {
        id: WorldId::new(uuid::Uuid::from_u128(24)),
        generator: GeneratorSpec::new("test:plain.1", [8, 0, 3].as_slice()).unwrap(),
        spaces: [SPACE_B, SPACE_A]
            .into_iter()
            .map(|id| SavedSpace {
                id,
                spec: GeneratorSpec::new("test:space.1", id.0.to_le_bytes().as_slice()).unwrap(),
            })
            .collect(),
    }
}

pub(super) struct Baselines(pub(super) Arc<CompiledContent>);

impl BaselineProvider for Baselines {
    fn generation(&self, space: SpaceId) -> Result<GenerationId, StorageError> {
        let mut hash = blake3::Hasher::new();
        hash.update(&space.0.to_le_bytes());
        hash.update(&self.0.id().bytes());
        Ok(GenerationId::from_hash(hash.finalize()))
    }

    fn baseline(&self, _: ChunkKey) -> Result<ContentChunk, StorageError> {
        Ok(baseline(&self.0))
    }
}

pub(super) fn bind(
    spec: &GeneratorSpec,
    spaces: &[SavedSpace],
    content: &Arc<CompiledContent>,
) -> Result<Baselines, StorageError> {
    if spec != &creation().generator || spaces.iter().map(|s| s.id).ne([SPACE_A, SPACE_B]) {
        return Err(StorageError::Baseline("夹具生成规格不匹配".into()));
    }
    Ok(Baselines(Arc::clone(content)))
}

pub(super) fn open(path: &Path, fresh: bool, content: &Arc<CompiledContent>) -> OpenedWorld {
    WorldStore::open_or_create(
        path,
        fresh.then(creation),
        Arc::clone(content),
        SaveLimits::default(),
        bind,
    )
    .unwrap()
}

pub(super) fn key(space: SpaceId) -> ChunkKey {
    ChunkKey::new(space, [-500, 0, 89]).unwrap()
}

pub(super) fn baseline(content: &Arc<CompiledContent>) -> ContentChunk {
    let mut edit = ChunkData::uniform(VoxelSample::AIR).edit();
    let rock = content.natural_id("test:rock").unwrap();
    edit.set_natural(ChunkIndex::new(63).unwrap(), NaturalSample::saturated(rock));
    ContentChunk::new(Arc::clone(content), edit.finish()).unwrap()
}

pub(super) fn edit(
    world: &OpenedWorld,
    content: &Arc<CompiledContent>,
    key: ChunkKey,
    point: CommitPoint,
) -> ChunkSnapshot {
    let mut editor = baseline(content).data().edit();
    let rock: NaturalId = content.natural_id("test:rock").unwrap();
    let stone: BlockId = content.block_id("test:stone").unwrap();
    let water: LiquidId = content
        .liquid_id(&content::LiquidState {
            kind: content::StableName::new("test:water").unwrap(),
            form: content::LiquidForm::Source,
        })
        .unwrap();
    editor.set_natural(
        ChunkIndex::new(0).unwrap(),
        NaturalSample::new(rock, 56).unwrap(),
    );
    editor.set_block(ChunkIndex::new(1).unwrap(), stone);
    editor.set_liquid(ChunkIndex::new(2).unwrap(), water);
    snapshot(
        world,
        key,
        point,
        ContentChunk::new(Arc::clone(content), editor.finish()).unwrap(),
    )
}

pub(super) fn snapshot(
    world: &OpenedWorld,
    key: ChunkKey,
    point: CommitPoint,
    data: ContentChunk,
) -> ChunkSnapshot {
    ChunkSnapshot::new(
        key,
        world.load.generation(key.space()).unwrap(),
        data,
        [ColumnVersion::from_commit(point.seq()); 3],
        point,
        BrickChanges::uniform(point.seq()),
    )
    .unwrap()
}

pub(super) fn publish(world: &OpenedWorld, point: CommitPoint, chunks: Vec<ChunkSnapshot>) {
    let bytes = CommitPackage::voxel_bytes(&chunks);
    world
        .save
        .try_reserve(chunks.len(), bytes)
        .unwrap()
        .commit(CommitPackage::new(point, chunks.into_boxed_slice()));
}

pub(super) fn load(
    world: &OpenedWorld,
    content: &Arc<CompiledContent>,
    key: ChunkKey,
) -> ChunkSnapshot {
    world
        .load
        .load(
            key,
            world.load.generation(key.space()).unwrap(),
            baseline(content),
        )
        .unwrap()
}

pub(super) fn count(connection: &rusqlite::Connection, sql: &str) -> u32 {
    connection.query_row(sql, [], |row| row.get(0)).unwrap()
}
