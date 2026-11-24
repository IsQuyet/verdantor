use std::collections::BTreeMap;

use voxel::{BlockId, LiquidId, NaturalId};

use crate::{BlockState, ContentLimits, LiquidState, QuarterTurn, StableName, TransitionMode};

use super::super::model::{
    CanonicalDefinition, CompiledBlock, CompiledCube, CompiledShape, CompiledSurface,
    CompiledTexture, CompiledTextureArray, ContentId, NaturalAppearance, ShapeId, SurfaceId,
    TextureId,
};

/// 不可变的内容解释与真实编译资源快照，编号只在这份快照中有意义。
#[derive(Debug)]
pub struct CompiledContent {
    pub(in crate::compiler) id: ContentId,
    pub(in crate::compiler) definitions: BTreeMap<StableName, CanonicalDefinition>,
    pub(in crate::compiler) arrays: Vec<CompiledTextureArray>,
    pub(in crate::compiler) limits: ContentLimits,
    pub(super) natural_ids: BTreeMap<StableName, NaturalId>,
    pub(super) natural_names: Vec<StableName>,
    pub(super) appearances: Vec<Option<NaturalAppearance>>,
    pub(super) block_ids: BTreeMap<BlockState, BlockId>,
    pub(super) blocks: Vec<(BlockState, CompiledBlock)>,
    pub(super) shapes: Vec<CompiledShape>,
    pub(super) liquid_ids: BTreeMap<LiquidState, LiquidId>,
    pub(super) liquid_states: Vec<LiquidState>,
    pub(super) surface_ids: BTreeMap<StableName, SurfaceId>,
    pub(super) surfaces: Vec<CompiledSurface>,
    pub(super) texture_ids: BTreeMap<StableName, TextureId>,
    pub(super) textures: Vec<CompiledTexture>,
    pub(super) transitions: BTreeMap<(NaturalId, NaturalId), TransitionMode>,
}

impl CompiledContent {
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

    /// 按稳定名查询 rotation0，Template 未声明 R0 时为空。
    ///
    /// 方块状态拥有独立于自然材料与液体的编号空间，0 保留为空。
    #[must_use]
    pub fn block_id(&self, name: &str) -> Option<BlockId> {
        let kind = StableName::new(name).ok()?;
        self.block_state_id(&BlockState {
            kind,
            rotation: QuarterTurn::R0,
        })
    }

    /// 按完整稳定状态查询编号，不将未声明朝向回退到 R0。
    #[must_use]
    pub fn block_state_id(&self, state: &BlockState) -> Option<BlockId> {
        self.block_ids.get(state).copied()
    }

    /// 按方块状态编号取得可持久解释状态，0 与未知编号为空。
    #[must_use]
    pub fn block_state(&self, id: BlockId) -> Option<&BlockState> {
        self.blocks
            .get(usize::from(id.0).checked_sub(1)?)
            .map(|(state, _)| state)
    }

    /// 按方块状态编号取得类型稳定名，0 与未知编号为空。
    #[must_use]
    pub fn block_name(&self, id: BlockId) -> Option<&StableName> {
        self.block_state(id).map(|state| &state.kind)
    }

    /// 读取完整独占一格的 Cube，空编号、未知编号或其他几何种类为空。
    #[must_use]
    pub fn cube(&self, id: BlockId) -> Option<&CompiledCube> {
        match self.block(id)? {
            CompiledBlock::Cube(cube) => Some(cube),
            CompiledBlock::Template(_) => None,
        }
    }

    /// 遍历全部实际方块状态，顺序与稳定身份一致。
    #[must_use]
    pub fn blocks(&self) -> impl ExactSizeIterator<Item = (BlockId, &StableName)> {
        self.block_ids.iter().map(|(state, &id)| (id, &state.kind))
    }

    /// 读取已编译的具体方块状态，0 与未知编号为空。
    #[must_use]
    pub fn block(&self, id: BlockId) -> Option<&CompiledBlock> {
        self.blocks
            .get(usize::from(id.0).checked_sub(1)?)
            .map(|(_, block)| block)
    }

    /// 读取当前快照中的可信几何，编号必须来自同一快照。
    #[must_use]
    pub fn shape(&self, id: ShapeId) -> Option<&CompiledShape> {
        self.shapes.get(id.index())
    }

    /// 统一读取 Cube 或 Template 的实际旋转后实体几何。
    #[must_use]
    pub fn block_shape(&self, id: BlockId) -> Option<&CompiledShape> {
        let shape = match self.block(id)? {
            CompiledBlock::Cube(value) => value.shape(),
            CompiledBlock::Template(value) => value.shape(),
        };
        self.shape(shape)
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
