use std::{
    collections::HashMap,
    num::{NonZeroU16, NonZeroU32},
    sync::Arc,
};

use content::{
    BlockState, Coexistence, CompiledContent, ContentChunk, DefinitionBody, DefinitionChange,
    Manifest, PackSource, QuarterTurn, SOURCE_FORMAT_VERSION, StableName, SurfaceParameters,
    TexturePeriod, TextureSource, compile,
};
use mesh::{
    BlockNeighborhood, ChunkNeighborhood, MarchingScratch, NaturalMesh, NaturalMethod,
    SurfaceScratch, marching_cubes, surface_nets,
};
use space::ChunkKey;
use voxel::{BlockId, ChunkData, Lookup, NaturalSample, VoxelSample};
use world_state::{ChunkSnapshot, GenerationId, RunEpoch, WorldId, WorldRun};

use super::super::fixtures::{Placed, TURNS, part};

pub(super) const METHODS: [NaturalMethod; 2] =
    [NaturalMethod::SurfaceNets, NaturalMethod::MarchingCubes];

pub(super) fn run() -> WorldRun {
    WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(61)),
        epoch: RunEpoch::FIRST,
    }
}

pub(super) fn content() -> Arc<CompiledContent> {
    let define = |id: &str, definition| DefinitionChange::Define {
        id: id.into(),
        definition,
    };
    let defaults = SurfaceParameters::default();
    let mut definitions = vec![
        define("test:rock", DefinitionBody::Natural { appearance: None }),
        define("test:sand", DefinitionBody::Natural { appearance: None }),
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
    ];
    for (name, boxes) in [
        ("solid", vec![part([0.0; 3], [1.0; 3])]),
        ("solid_alternate", vec![part([0.0; 3], [1.0; 3])]),
        ("half", vec![part([0.0; 3], [1.0, 0.5, 1.0])]),
        (
            "step",
            vec![
                part([0.0; 3], [1.0, 0.5, 1.0]),
                part([0.5, 0.5, 0.0], [1.0; 3]),
            ],
        ),
        ("wall", vec![part([0.1, 0.0, 0.0], [0.3, 1.0, 1.0])]),
        (
            "window",
            vec![
                part([0.25, 0.0, 0.0], [0.75, 0.2, 1.0]),
                part([0.25, 0.8, 0.0], [0.75, 1.0, 1.0]),
                part([0.25, 0.0, 0.0], [0.75, 1.0, 0.2]),
                part([0.25, 0.0, 0.8], [0.75, 1.0, 1.0]),
            ],
        ),
        (
            "overlap",
            vec![part([0.0; 3], [0.75; 3]), part([0.25; 3], [1.0; 3])],
        ),
        (
            "precision",
            vec![part([0.0; 3], [f64::MIN_POSITIVE, 1.0, 1.0])],
        ),
        (
            "precision_gap",
            vec![part([f64::MIN_POSITIVE, 0.0, 0.0], [1.0; 3])],
        ),
    ] {
        definitions.push(define(
            &format!("test:{name}_shape"),
            DefinitionBody::Shape { boxes },
        ));
        definitions.push(define(
            &format!("test:{name}"),
            DefinitionBody::Template {
                shape: format!("test:{name}_shape"),
                faces: ["test:surface"; 6].map(str::to_owned),
                period: TexturePeriod {
                    cells: NonZeroU32::MIN,
                    repeats: NonZeroU16::MIN,
                },
                rotations: if name.starts_with("precision") {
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

pub(super) fn block_id(content: &CompiledContent, placed: Placed) -> BlockId {
    content
        .block_state_id(&BlockState {
            kind: StableName::new(format!("test:{}", placed.kind)).unwrap(),
            rotation: placed.turn,
        })
        .unwrap()
}

pub(super) struct Scene {
    pub(super) root: ChunkKey,
    pub(super) content: Arc<CompiledContent>,
    pub(super) snapshots: HashMap<ChunkKey, ChunkSnapshot>,
    pub(super) placed: Vec<Placed>,
}

impl Scene {
    pub(super) fn new(root: ChunkKey, weights: [i64; 3], offset: i64, placed: Vec<Placed>) -> Self {
        let content = content();
        let rock = NonZeroU16::new(content.natural_id("test:rock").unwrap().0).unwrap();
        let sand = NonZeroU16::new(content.natural_id("test:sand").unwrap().0).unwrap();
        let mut snapshots = HashMap::new();
        for z in -1..=1 {
            for y in -1..=1 {
                for x in -1..=2 {
                    let delta = [x, y, z];
                    let Ok(key) = root.checked_offset(delta) else {
                        continue;
                    };
                    let data = ChunkData::from_fn(|index| {
                        let local: [i64; 3] = std::array::from_fn(|axis| {
                            32 * delta[axis] + i64::from(index.coords()[axis])
                        });
                        let raw = 128
                            + (0..3)
                                .map(|axis| weights[axis] * (2 * local[axis] + 1))
                                .sum::<i64>()
                            - offset;
                        let density = u8::try_from(raw.clamp(0, 255)).unwrap();
                        let block = placed
                            .iter()
                            .find(|placed| placed.cell.map(i64::from) == local)
                            .map_or(BlockId(0), |&placed| block_id(&content, placed));
                        VoxelSample {
                            natural: NaturalSample::from_density(
                                density,
                                if local[0].rem_euclid(3) == 0 {
                                    sand
                                } else {
                                    rock
                                },
                            ),
                            block,
                            ..VoxelSample::AIR
                        }
                    });
                    snapshots.insert(
                        key,
                        ChunkSnapshot::baseline(
                            run(),
                            key,
                            GenerationId::from_hash(blake3::hash(b"contact-test")),
                            ContentChunk::new(Arc::clone(&content), data).unwrap(),
                        ),
                    );
                }
            }
        }
        Self {
            root,
            content,
            snapshots,
            placed,
        }
    }

    pub(super) fn natural(&self, root: ChunkKey) -> ChunkNeighborhood {
        ChunkNeighborhood::gather(root, |key| {
            self.snapshots
                .get(&key)
                .cloned()
                .map_or(Lookup::NotResident, Lookup::Known)
        })
        .unwrap()
    }

    pub(super) fn blocks(&self, root: ChunkKey) -> BlockNeighborhood {
        BlockNeighborhood::gather(root, |key| {
            self.snapshots
                .get(&key)
                .cloned()
                .map_or(Lookup::NotResident, Lookup::Known)
        })
        .unwrap()
    }

    pub(super) fn boxes(&self) -> Vec<content::ShapeBox> {
        self.placed
            .iter()
            .flat_map(|&placed| {
                self.content
                    .block_shape(block_id(&self.content, placed))
                    .unwrap()
                    .boxes()
                    .iter()
                    .map(move |shape| {
                        part(
                            std::array::from_fn(|axis| {
                                f64::from(placed.cell[axis]) + shape.min[axis]
                            }),
                            std::array::from_fn(|axis| {
                                f64::from(placed.cell[axis]) + shape.max[axis]
                            }),
                        )
                    })
            })
            .collect()
    }
}

pub(super) fn extract(natural: &ChunkNeighborhood, method: NaturalMethod) -> NaturalMesh {
    match method {
        NaturalMethod::SurfaceNets => {
            surface_nets(natural, &mut SurfaceScratch::default()).unwrap()
        }
        NaturalMethod::MarchingCubes => {
            marching_cubes(natural, &mut MarchingScratch::default()).unwrap()
        }
    }
}
