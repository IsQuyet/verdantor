use std::{collections::BTreeMap, num::NonZeroU8};

use voxel::{BlockId, LiquidId, NaturalId, SampleRules, VoxelSample};

use crate::{
    ContentLimits, ContentRuleError, LiquidForm, LiquidState, StableName, TransitionMode,
    limits::check_usize,
};

use super::{
    CompileError,
    artifact::content_id,
    model::{
        CanonicalDefinition, CompiledBlock, CompiledCube, CompiledSurface, CompiledTexture,
        CompiledTextureArray, ContentId, NaturalAppearance, SurfaceId, TextureArrayId, TextureId,
    },
    validate::{validate_arrays, validate_definitions},
};

/// 不可变的内容解释与真实编译资源快照，编号只在这份快照中有意义。
#[derive(Debug)]
pub struct CompiledContent {
    pub(super) id: ContentId,
    pub(super) definitions: BTreeMap<StableName, CanonicalDefinition>,
    pub(super) arrays: Vec<CompiledTextureArray>,
    pub(super) limits: ContentLimits,
    natural_ids: BTreeMap<StableName, NaturalId>,
    natural_names: Vec<StableName>,
    appearances: Vec<Option<NaturalAppearance>>,
    block_ids: BTreeMap<StableName, BlockId>,
    blocks: Vec<(StableName, CompiledBlock)>,
    liquid_ids: BTreeMap<LiquidState, LiquidId>,
    liquid_states: Vec<LiquidState>,
    surface_ids: BTreeMap<StableName, SurfaceId>,
    surfaces: Vec<CompiledSurface>,
    texture_ids: BTreeMap<StableName, TextureId>,
    textures: Vec<CompiledTexture>,
    transitions: BTreeMap<(NaturalId, NaturalId), TransitionMode>,
}
impl CompiledContent {
    pub(super) fn from_parts(
        definitions: BTreeMap<StableName, CanonicalDefinition>,
        arrays: Vec<CompiledTextureArray>,
        limits: ContentLimits,
    ) -> Result<Self, CompileError> {
        check_usize("有效定义数量", definitions.len(), limits.max_definitions)?;
        validate_definitions(&definitions)?;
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
                    self.block_ids.insert(name.clone(), BlockId(id));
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
                CanonicalDefinition::Transition { .. } => {}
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
        for (name, definition) in &self.definitions {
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
                CanonicalDefinition::Cube { faces, period } => {
                    let cube = CompiledCube {
                        faces: [
                            get(&self.surface_ids, &faces[0])?,
                            get(&self.surface_ids, &faces[1])?,
                            get(&self.surface_ids, &faces[2])?,
                            get(&self.surface_ids, &faces[3])?,
                            get(&self.surface_ids, &faces[4])?,
                            get(&self.surface_ids, &faces[5])?,
                        ],
                        period: *period,
                    };
                    self.blocks.push((name.clone(), CompiledBlock::Cube(cube)));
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
        Ok(())
    }

    /// 规范定义、真实像素与编译解释的完整身份。
    #[must_use]
    pub const fn id(&self) -> ContentId {
        self.id
    }

    /// 按稳定名查询自然编号，类别不符或不存在时为空。
    #[must_use]
    pub fn natural_id(&self, name: &str) -> Option<NaturalId> {
        self.natural_ids.get(name).copied()
    }

    /// 按自然编号取得稳定名，0 不对应任何材料。
    #[must_use]
    pub fn natural_name(&self, id: NaturalId) -> Option<&StableName> {
        self.natural_names.get(usize::from(id.0).checked_sub(1)?)
    }

    /// 遍历实际自然材料表，不要求消费者猜测编号构造。
    #[must_use]
    pub fn natural_materials(&self) -> impl ExactSizeIterator<Item = (NaturalId, &StableName)> {
        self.natural_ids.iter().map(|(name, &id)| (id, name))
    }

    /// 自然材料的实际编译外观，未知编号或纯语义材料返回 None。
    ///
    /// 图形装配必须为实际显示的缺外观材料提供明确诊断，不能静默套用检查材质。
    #[must_use]
    pub fn natural_appearance(&self, id: NaturalId) -> Option<&NaturalAppearance> {
        self.appearances
            .get(usize::from(id.0).checked_sub(1)?)
            .and_then(Option::as_ref)
    }

    /// 按稳定名查询唯一的无属性方块状态，类别不符或不存在时为空。
    ///
    /// 方块状态拥有独立于自然材料与液体的编号空间，0 保留为空。
    #[must_use]
    pub fn block_id(&self, name: &str) -> Option<BlockId> {
        self.block_ids.get(name).copied()
    }

    /// 按方块状态编号取得稳定名，0 与未知编号为空。
    #[must_use]
    pub fn block_name(&self, id: BlockId) -> Option<&StableName> {
        self.blocks
            .get(usize::from(id.0).checked_sub(1)?)
            .map(|(name, _)| name)
    }

    /// 读取完整独占一格的 Cube，空编号、未知编号或其他几何种类为空。
    #[must_use]
    pub fn cube(&self, id: BlockId) -> Option<&CompiledCube> {
        match self.block(id)? {
            CompiledBlock::Cube(cube) => Some(cube),
        }
    }

    /// 遍历全部实际方块状态，顺序与稳定身份一致。
    #[must_use]
    pub fn blocks(&self) -> impl ExactSizeIterator<Item = (BlockId, &StableName)> {
        self.block_ids.iter().map(|(name, &id)| (id, name))
    }

    fn block(&self, id: BlockId) -> Option<&CompiledBlock> {
        self.blocks
            .get(usize::from(id.0).checked_sub(1)?)
            .map(|(_, block)| block)
    }

    /// 按稳定液体状态查询编号。
    #[must_use]
    pub fn liquid_id(&self, state: &LiquidState) -> Option<LiquidId> {
        self.liquid_ids.get(state).copied()
    }

    /// 按编号查询液体状态，0 与未知编号为空。
    #[must_use]
    pub fn liquid_state(&self, id: LiquidId) -> Option<&LiquidState> {
        self.liquid_states.get(usize::from(id.0).checked_sub(1)?)
    }

    /// 按稳定名查询可信表面编号。
    #[must_use]
    pub fn surface_id(&self, name: &str) -> Option<SurfaceId> {
        self.surface_ids.get(name).copied()
    }

    /// 按编号读取表面，编号必须由同一份快照取得。
    #[must_use]
    pub fn surface(&self, id: SurfaceId) -> Option<&CompiledSurface> {
        self.surfaces.get(id.index())
    }

    /// 遍历可信表面目录，顺序与稳定身份一致。
    #[must_use]
    pub fn surfaces(&self) -> impl ExactSizeIterator<Item = (SurfaceId, &CompiledSurface)> {
        self.surface_ids.values().copied().zip(self.surfaces.iter())
    }

    /// 按稳定名查询可信纹理编号。
    #[must_use]
    pub fn texture_id(&self, name: &str) -> Option<TextureId> {
        self.texture_ids.get(name).copied()
    }

    /// 读取纹理的真实数组和层位置，不使用自然编号代替层号。
    #[must_use]
    pub fn texture(&self, id: TextureId) -> Option<&CompiledTexture> {
        self.textures.get(id.index())
    }

    /// 遍历可信纹理目录，顺序与稳定身份一致。
    #[must_use]
    pub fn textures(&self) -> impl ExactSizeIterator<Item = (TextureId, &CompiledTexture)> {
        self.texture_ids.values().copied().zip(self.textures.iter())
    }

    /// 编译后的全部同尺寸 RGBA8 sRGB 数组。
    #[must_use]
    pub fn texture_arrays(&self) -> &[CompiledTextureArray] {
        &self.arrays
    }

    /// 查询两个合法自然材料的过渡，未声明材料对或同材料默认为 Smooth。
    #[must_use]
    pub fn transition_mode(&self, a: NaturalId, b: NaturalId) -> Option<TransitionMode> {
        self.natural_name(a)?;
        self.natural_name(b)?;
        let pair = if a <= b { (a, b) } else { (b, a) };
        Some(
            self.transitions
                .get(&pair)
                .copied()
                .unwrap_or(TransitionMode::Smooth),
        )
    }

    /// 只遍历显式稀疏过渡规则，材料对已规范排序，数量不随全组合增长。
    #[must_use]
    pub fn transitions(
        &self,
    ) -> impl ExactSizeIterator<Item = (NaturalId, NaturalId, TransitionMode)> {
        self.transitions.iter().map(|(&(a, b), &mode)| (a, b, mode))
    }
}

fn get<T: Copy>(table: &BTreeMap<StableName, T>, name: &StableName) -> Result<T, CompileError> {
    table
        .get(name)
        .copied()
        .ok_or(CompileError::InvalidArtifact(
            "已验证的类型引用无法在派生表中找到",
        ))
}

impl SampleRules for CompiledContent {
    type Error = ContentRuleError;

    fn validate(&self, sample: VoxelSample) -> Result<(), Self::Error> {
        if sample.natural.material().0 != 0
            && self.natural_name(sample.natural.material()).is_none()
        {
            return Err(ContentRuleError::UnknownNatural(sample.natural.material()));
        }
        if sample.block.0 != 0 && self.block(sample.block).is_none() {
            return Err(ContentRuleError::UnknownBlock(sample.block));
        }
        if sample.liquid.0 != 0 && self.liquid_state(sample.liquid).is_none() {
            return Err(ContentRuleError::UnknownLiquid(sample.liquid));
        }
        if let Some(CompiledBlock::Cube(_)) = self.block(sample.block) {
            if sample.natural.is_inside() {
                return Err(ContentRuleError::BlockWithNatural);
            }
            if sample.liquid.0 != 0 {
                return Err(ContentRuleError::BlockWithLiquid);
            }
        }
        if sample.natural.is_inside() && sample.liquid.0 != 0 {
            return Err(ContentRuleError::NaturalWithLiquid);
        }
        Ok(())
    }
}
