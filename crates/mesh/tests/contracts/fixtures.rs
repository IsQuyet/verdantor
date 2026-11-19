//! 同一黑盒目标内语义相同的基础身份、自然材料与形状放置夹具。

use std::sync::Arc;

use content::{CompiledContent, PackSource, QuarterTurn, SOURCE_FORMAT_VERSION, ShapeBox, compile};
use space::{ChunkKey, SpaceId};
use world_state::{RunEpoch, WorldId, WorldRun};

pub(super) const TURNS: [QuarterTurn; 4] = [
    QuarterTurn::R0,
    QuarterTurn::R90,
    QuarterTurn::R180,
    QuarterTurn::R270,
];

#[derive(Clone, Copy)]
pub(super) struct Placed {
    pub(super) cell: [i32; 3],
    pub(super) kind: &'static str,
    pub(super) turn: QuarterTurn,
}

impl Placed {
    pub(super) fn new(cell: [i32; 3], kind: &'static str) -> Self {
        Self {
            cell,
            kind,
            turn: QuarterTurn::R0,
        }
    }
}

pub(super) fn run() -> WorldRun {
    WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    }
}

pub(super) fn root() -> ChunkKey {
    ChunkKey::new(SpaceId(1), [0; 3]).unwrap()
}

pub(super) fn natural_content() -> Arc<CompiledContent> {
    let pack = PackSource::parse(
        &format!(
            r#"{{"format_version":{SOURCE_FORMAT_VERSION},"id":"test","dependencies":[]}}"#
        ),
        r#"[{"operation":"define","id":"test:rock","definition":{"kind":"natural"}},{"operation":"define","id":"test:sand","definition":{"kind":"natural"}}]"#,
    )
    .unwrap();
    Arc::new(compile(&[pack]).unwrap())
}

pub(super) fn part(min: [f64; 3], max: [f64; 3]) -> ShapeBox {
    ShapeBox { min, max }
}

/// 仅供旧列来源夹具构造各列独立的完整 Brick 历史，不用于断言实际读集。
pub(super) fn column_changes(
    versions: [world_state::ColumnVersion; 3],
) -> world_state::BrickChanges {
    let mut sequences = versions
        .map(world_state::ColumnVersion::value)
        .into_iter()
        .filter(|&sequence| sequence != 0)
        .collect::<Vec<_>>();
    sequences.sort_unstable();
    sequences.dedup();
    let mut changes = world_state::BrickChanges::BASELINE;
    for sequence in sequences {
        changes = changes
            .advanced(
                world_state::CommitSeq::new(sequence),
                versions.map(|version| {
                    if version.value() == sequence {
                        u64::MAX
                    } else {
                        0
                    }
                }),
            )
            .unwrap();
    }
    changes
}
