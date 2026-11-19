//! 各主题共享的世界运行、区域键和生成输入夹具。

use std::sync::Arc;

use content::{CompiledContent, PackSource, SOURCE_FORMAT_VERSION, compile};
use space::{ChunkKey, SpaceId};
use uuid::Uuid;
use world_state::{GenerationId, RunEpoch, WorldId, WorldRun};

pub(super) fn run(world: u128) -> WorldRun {
    WorldRun {
        world: WorldId::new(Uuid::from_u128(world)),
        epoch: RunEpoch::FIRST,
    }
}

pub(super) fn key(x: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap()
}

pub(super) fn input(tag: &[u8]) -> GenerationId {
    GenerationId::from_hash(blake3::hash(tag))
}

pub(super) fn context() -> Arc<CompiledContent> {
    let source = PackSource::parse(
        &format!(r#"{{"format_version":{SOURCE_FORMAT_VERSION},"id":"test","dependencies":[]}}"#),
        r#"[
            {"operation":"define","id":"test:rock","definition":{"kind":"natural"}},
            {"operation":"define","id":"test:soil","definition":{"kind":"natural"}},
            {"operation":"define","id":"test:paint","definition":{"kind":"texture","source":{"kind":"solid","size":[1,1],"color":[1,2,3,255]}}},
            {"operation":"define","id":"test:surface","definition":{"kind":"surface","albedo":"test:paint"}},
            {"operation":"define","id":"test:cube_a","definition":{"kind":"cube","faces":["test:surface","test:surface","test:surface","test:surface","test:surface","test:surface"],"period":{"cells":1,"repeats":1}}},
            {"operation":"define","id":"test:cube_b","definition":{"kind":"cube","faces":["test:surface","test:surface","test:surface","test:surface","test:surface","test:surface"],"period":{"cells":1,"repeats":1}}},
            {"operation":"define","id":"test:water","definition":{"kind":"liquid","max_level":2}}
        ]"#,
    )
    .unwrap();
    Arc::new(compile(&[source]).unwrap())
}
