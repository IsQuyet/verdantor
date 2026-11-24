use std::{
    num::{NonZeroU16, NonZeroU32},
    sync::Arc,
};

use content::{
    BlockState, Coexistence, CompiledContent, ContentChunk, DefinitionBody, DefinitionChange,
    Manifest, PackSource, QuarterTurn, SOURCE_FORMAT_VERSION, ShapeBox, StableName,
    SurfaceParameters, TexturePeriod, TextureSource, compile,
};
use mesh::BlockNeighborhood;
use space::ChunkKey;
use voxel::{BlockId, ChunkData, ChunkIndex, Lookup, VoxelSample};
use world_state::{ChunkSnapshot, GenerationId, RunEpoch, WorldId, WorldRun};

use super::super::fixtures::{Placed, TURNS, part};

pub(super) const NORMALS: [[i32; 3]; 6] = [
    [-1, 0, 0],
    [1, 0, 0],
    [0, -1, 0],
    [0, 1, 0],
    [0, 0, -1],
    [0, 0, 1],
];

pub(super) type TinyFace = ([i32; 3], [i32; 3], usize, u32, u16);

pub(super) fn run() -> WorldRun {
    WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(51)),
        epoch: RunEpoch::FIRST,
    }
}

fn period() -> TexturePeriod {
    TexturePeriod {
        cells: NonZeroU32::new(3).unwrap(),
        repeats: NonZeroU16::new(2).unwrap(),
    }
}

pub(super) fn raw_boxes(kind: &str) -> Vec<ShapeBox> {
    match kind {
        "cube" => vec![part([0.0; 3], [1.0; 3])],
        "step" => vec![
            part([0.0; 3], [1.0, 0.5, 1.0]),
            part([0.5, 0.5, 0.0], [1.0; 3]),
        ],
        "wall" => vec![part([0.375, 0.0, 0.0], [0.625, 1.0, 1.0])],
        "window" => vec![
            part([0.0; 3], [1.0, 0.25, 1.0]),
            part([0.0, 0.75, 0.0], [1.0; 3]),
            part([0.0; 3], [1.0, 1.0, 0.25]),
            part([0.0, 0.0, 0.75], [1.0; 3]),
        ],
        "overlap" => vec![
            part([0.0; 3], [0.75, 1.0, 1.0]),
            part([0.25, 0.0, 0.0], [1.0; 3]),
        ],
        "slab" => vec![part([0.0; 3], [1.0, 0.5, 1.0])],
        "precision" => vec![part([0.0; 3], [f64::EPSILON / 64.0, 1.0, 1.0])],
        _ => panic!("未知测试形状"),
    }
}

pub(super) fn content() -> Arc<CompiledContent> {
    let define = |id: String, definition| DefinitionChange::Define { id, definition };
    let defaults = SurfaceParameters::default();
    let mut definitions = vec![define(
        "test:paint".into(),
        DefinitionBody::Texture {
            source: TextureSource::Solid {
                size: [1, 1],
                color: [128, 64, 32, 255],
            },
        },
    )];
    for face in 0..6 {
        definitions.push(define(
            format!("test:surface_{face}"),
            DefinitionBody::Surface {
                albedo: "test:paint".into(),
                tint: defaults.tint(),
                roughness: defaults.roughness(),
                metallic: defaults.metallic(),
            },
        ));
    }
    let faces = || std::array::from_fn(|face| format!("test:surface_{face}"));
    definitions.push(define(
        "test:cube".into(),
        DefinitionBody::Cube {
            faces: faces(),
            period: period(),
        },
    ));
    for kind in ["step", "wall", "window", "overlap", "slab", "precision"] {
        definitions.push(define(
            format!("test:{kind}_shape"),
            DefinitionBody::Shape {
                boxes: raw_boxes(kind),
            },
        ));
        definitions.push(define(
            format!("test:{kind}"),
            DefinitionBody::Template {
                shape: format!("test:{kind}_shape"),
                faces: faces(),
                period: period(),
                rotations: if kind == "precision" {
                    vec![QuarterTurn::R0]
                } else {
                    TURNS.to_vec()
                },
                coexistence: Coexistence {
                    natural: true,
                    liquid: true,
                },
            },
        ));
    }
    Arc::new(
        compile(&[PackSource {
            manifest: Manifest {
                format_version: SOURCE_FORMAT_VERSION,
                id: "test".into(),
                dependencies: vec![],
            },
            definitions,
        }])
        .unwrap(),
    )
}

pub(super) fn content_with_complex_contact_cover() -> Arc<CompiledContent> {
    let mut boxes = Vec::new();
    for z in 0_u32..4 {
        for y in 0_u32..4 {
            boxes.push(part(
                [0.0, f64::from(y) / 4.0, f64::from(z) / 4.0],
                [
                    if (y + z) % 2 == 0 { 0.5 } else { 1.0 },
                    f64::from(y + 1) / 4.0,
                    f64::from(z + 1) / 4.0,
                ],
            ));
        }
    }
    let defaults = SurfaceParameters::default();
    let define = |id: &str, definition| DefinitionChange::Define {
        id: id.into(),
        definition,
    };
    Arc::new(
        compile(&[PackSource {
            manifest: Manifest {
                format_version: SOURCE_FORMAT_VERSION,
                id: "test".into(),
                dependencies: vec![],
            },
            definitions: vec![
                define(
                    "test:paint",
                    DefinitionBody::Texture {
                        source: TextureSource::Solid {
                            size: [1, 1],
                            color: [128, 64, 32, 255],
                        },
                    },
                ),
                define(
                    "test:surface",
                    DefinitionBody::Surface {
                        albedo: "test:paint".into(),
                        tint: defaults.tint(),
                        roughness: defaults.roughness(),
                        metallic: defaults.metallic(),
                    },
                ),
                define(
                    "test:cube",
                    DefinitionBody::Cube {
                        faces: ["test:surface"; 6].map(str::to_owned),
                        period: period(),
                    },
                ),
                define("test:cover", DefinitionBody::Shape { boxes }),
                define(
                    "test:complex",
                    DefinitionBody::Template {
                        shape: "test:cover".into(),
                        faces: ["test:surface"; 6].map(str::to_owned),
                        period: period(),
                        rotations: vec![QuarterTurn::R0],
                        coexistence: Coexistence {
                            natural: true,
                            liquid: true,
                        },
                    },
                ),
            ],
        }])
        .unwrap(),
    )
}

pub(super) fn id(content: &CompiledContent, placed: Placed) -> BlockId {
    content
        .block_state_id(&BlockState {
            kind: StableName::new(format!("test:{}", placed.kind)).unwrap(),
            rotation: placed.turn,
        })
        .unwrap()
}

pub(super) fn snapshot(
    key: ChunkKey,
    content: &Arc<CompiledContent>,
    data: ChunkData,
) -> ChunkSnapshot {
    ChunkSnapshot::baseline(
        run(),
        key,
        GenerationId::from_hash(blake3::hash(b"template-test")),
        ContentChunk::new(Arc::clone(content), data).unwrap(),
    )
}

pub(super) fn data(content: &CompiledContent, placed: &[Placed], offset: [i64; 3]) -> ChunkData {
    let mut data = ChunkData::uniform(VoxelSample::AIR).edit();
    for &placed in placed {
        let local = std::array::from_fn(|axis| i64::from(placed.cell[axis]) - 32 * offset[axis]);
        if local.into_iter().all(|value| (0..32).contains(&value)) {
            let index =
                ChunkIndex::from_coords(local.map(|value| u8::try_from(value).unwrap())).unwrap();
            data.set_block(index, id(content, placed));
        }
    }
    data.finish()
}

pub(super) fn neighborhood(
    key: ChunkKey,
    content: &Arc<CompiledContent>,
    placed: &[Placed],
) -> BlockNeighborhood {
    BlockNeighborhood::gather(key, |requested| {
        let offset = std::array::from_fn(|axis| requested.coords()[axis] - key.coords()[axis]);
        Lookup::Known(snapshot(requested, content, data(content, placed, offset)))
    })
    .unwrap()
}

pub(super) fn turns(turn: QuarterTurn) -> usize {
    match turn {
        QuarterTurn::R0 => 0,
        QuarterTurn::R90 => 1,
        QuarterTurn::R180 => 2,
        QuarterTurn::R270 => 3,
    }
}
