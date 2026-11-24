use std::{collections::BTreeMap, num::NonZeroU8};

use voxel::{BlockId, LiquidId, NaturalId};

use crate::{
    BlockState, ContentLimits, LiquidForm, LiquidState, QuarterTurn, ShapeBox, StableName,
    limits::check_usize,
};

use super::{
    super::{
        CompileError,
        artifact::content_id,
        model::{
            CanonicalDefinition, CompiledBlock, CompiledCube, CompiledSurface, CompiledTemplate,
            CompiledTexture, CompiledTextureArray, NaturalAppearance, SurfaceId, TextureArrayId,
            TextureId,
        },
        shape::{ShapeCompiler, canonicalize_shapes},
        validate::{validate_arrays, validate_definitions},
    },
    CompiledContent,
};

impl CompiledContent {
    pub(in crate::compiler) fn from_parts(
        mut definitions: BTreeMap<StableName, CanonicalDefinition>,
        arrays: Vec<CompiledTextureArray>,
        limits: ContentLimits,
    ) -> Result<Self, CompileError> {
        check_usize("有效定义数量", definitions.len(), limits.max_definitions)?;
        validate_definitions(&definitions)?;
        canonicalize_shapes(&mut definitions, limits)?;
        validate_arrays(&definitions, &arrays, limits)?;
        let mut content = Self {
            id: content_id(&definitions, &arrays)?,
            definitions,
            arrays,
            limits,
            natural_ids: BTreeMap::new(),
            natural_names: Vec::new(),
            appearances: Vec::new(),
            block_ids: BTreeMap::new(),
            blocks: Vec::new(),
            shapes: Vec::new(),
            liquid_ids: BTreeMap::new(),
            liquid_states: Vec::new(),
            surface_ids: BTreeMap::new(),
            surfaces: Vec::new(),
            texture_ids: BTreeMap::new(),
            textures: Vec::new(),
            transitions: BTreeMap::new(),
        };
        content.number_states()?;
        content.bind_appearances()?;
        Ok(content)
    }

    fn number_states(&mut self) -> Result<(), CompileError> {
        for (name, body) in &self.definitions {
            match body {
                CanonicalDefinition::Natural { .. } => {
                    let id = u16::try_from(self.natural_names.len() + 1)
                        .map_err(|_| CompileError::TooManyStates("自然"))?;
                    self.natural_ids.insert(name.clone(), NaturalId(id));
                    self.natural_names.push(name.clone());
                }
                CanonicalDefinition::Cube { .. } => {
                    let id = u16::try_from(self.block_ids.len() + 1)
                        .map_err(|_| CompileError::TooManyStates("方块"))?;
                    self.block_ids.insert(
                        BlockState {
                            kind: name.clone(),
                            rotation: QuarterTurn::R0,
                        },
                        BlockId(id),
                    );
                }
                CanonicalDefinition::Template { rotations, .. } => {
                    for &rotation in rotations {
                        let id = u16::try_from(self.block_ids.len() + 1)
                            .map_err(|_| CompileError::TooManyStates("方块"))?;
                        self.block_ids.insert(
                            BlockState {
                                kind: name.clone(),
                                rotation,
                            },
                            BlockId(id),
                        );
                    }
                }
                CanonicalDefinition::Liquid { max_level } => {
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
                        let id = u16::try_from(self.liquid_states.len() + 1)
                            .map_err(|_| CompileError::TooManyStates("液体"))?;
                        let state = LiquidState {
                            kind: name.clone(),
                            form,
                        };
                        self.liquid_ids.insert(state.clone(), LiquidId(id));
                        self.liquid_states.push(state);
                    }
                }
                CanonicalDefinition::Surface { .. } => {
                    let index = u32::try_from(self.surface_ids.len())
                        .map_err(|_| CompileError::TooManyStates("表面"))?;
                    self.surface_ids.insert(name.clone(), SurfaceId(index));
                }
                CanonicalDefinition::Texture {} => {
                    let index = u32::try_from(self.texture_ids.len())
                        .map_err(|_| CompileError::TooManyStates("纹理"))?;
                    self.texture_ids.insert(name.clone(), TextureId(index));
                }
                CanonicalDefinition::Shape { .. } | CanonicalDefinition::Transition { .. } => {}
            }
        }
        Ok(())
    }

    fn bind_appearances(&mut self) -> Result<(), CompileError> {
        let mut locations = BTreeMap::new();
        for (array, value) in self.arrays.iter().enumerate() {
            let array = TextureArrayId(
                u32::try_from(array).map_err(|_| CompileError::TooManyStates("纹理数组"))?,
            );
            for (layer, value) in value.layers().iter().enumerate() {
                let layer =
                    u32::try_from(layer).map_err(|_| CompileError::TooManyStates("纹理数组层"))?;
                locations.insert(value.name().clone(), CompiledTexture { array, layer });
            }
        }
        self.textures = self
            .texture_ids
            .keys()
            .map(|name| get(&locations, name))
            .collect::<Result<_, _>>()?;
        for definition in self.definitions.values() {
            match definition {
                CanonicalDefinition::Surface { albedo, parameters } => {
                    self.surfaces.push(CompiledSurface {
                        albedo: get(&self.texture_ids, albedo)?,
                        parameters: *parameters,
                    });
                }
                CanonicalDefinition::Natural { appearance } => {
                    let appearance = appearance
                        .as_ref()
                        .map(|value| -> Result<_, CompileError> {
                            Ok(NaturalAppearance {
                                sides: get(&self.surface_ids, &value.sides)?,
                                top: get(&self.surface_ids, &value.top)?,
                                bottom: get(&self.surface_ids, &value.bottom)?,
                                period: value.period,
                                projection_sharpness: value.projection_sharpness,
                            })
                        })
                        .transpose()?;
                    self.appearances.push(appearance);
                }
                CanonicalDefinition::Transition { materials, mode } => {
                    let pair = (
                        get(&self.natural_ids, &materials[0])?,
                        get(&self.natural_ids, &materials[1])?,
                    );
                    self.transitions.insert(pair, *mode);
                }
                _ => {}
            }
        }
        self.bind_blocks()
    }

    fn bind_blocks(&mut self) -> Result<(), CompileError> {
        let mut shapes = ShapeCompiler::new(self.limits);
        for (name, definition) in &self.definitions {
            match definition {
                CanonicalDefinition::Cube { faces, period } => {
                    let shape = shapes.intern(
                        name,
                        &[ShapeBox {
                            min: [0.0; 3],
                            max: [1.0; 3],
                        }],
                        QuarterTurn::R0,
                    )?;
                    let cube = CompiledCube {
                        shape,
                        faces: bind_faces(&self.surface_ids, faces)?,
                        period: *period,
                    };
                    self.blocks.push((
                        BlockState {
                            kind: name.clone(),
                            rotation: QuarterTurn::R0,
                        },
                        CompiledBlock::Cube(cube),
                    ));
                }
                CanonicalDefinition::Template {
                    shape,
                    faces,
                    period,
                    rotations,
                    coexistence,
                } => {
                    let Some(CanonicalDefinition::Shape { boxes }) = self.definitions.get(shape)
                    else {
                        return Err(CompileError::InvalidArtifact("已验证的 Shape 引用无法找到"));
                    };
                    let surfaces = bind_faces(&self.surface_ids, faces)?;
                    for &rotation in rotations {
                        let template = CompiledTemplate {
                            shape: shapes.intern(name, boxes, rotation)?,
                            faces: rotation.face_sources().map(|index| surfaces[index]),
                            period: *period,
                            coexistence: *coexistence,
                            rotation,
                        };
                        self.blocks.push((
                            BlockState {
                                kind: name.clone(),
                                rotation,
                            },
                            CompiledBlock::Template(template),
                        ));
                    }
                }
                _ => {}
            }
        }
        self.shapes = shapes.finish();
        Ok(())
    }
}

fn bind_faces(
    table: &BTreeMap<StableName, SurfaceId>,
    faces: &[StableName; 6],
) -> Result<[SurfaceId; 6], CompileError> {
    Ok([
        get(table, &faces[0])?,
        get(table, &faces[1])?,
        get(table, &faces[2])?,
        get(table, &faces[3])?,
        get(table, &faces[4])?,
        get(table, &faces[5])?,
    ])
}

fn get<T: Copy>(table: &BTreeMap<StableName, T>, name: &StableName) -> Result<T, CompileError> {
    table
        .get(name)
        .copied()
        .ok_or(CompileError::InvalidArtifact(
            "已验证的类型引用无法在派生表中找到",
        ))
}
