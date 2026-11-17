use std::{fmt, num::NonZeroU8};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    Coexistence, QuarterTurn, ShapeBox, ShapePatch, StableName, SurfaceParameters, TexturePeriod,
    TexturePixels, TransitionMode,
};

/// 当前完整编译产物及其像素解释版本。
pub const COMPILED_FORMAT_VERSION: u32 = 4;

/// 由规范有效定义、纹理数组和解释版本共同派生的 256 位内容身份。
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(transparent)]
pub struct ContentId(pub(super) [u8; 32]);
impl ContentId {
    /// 完整摘要字节。
    #[must_use]
    pub const fn bytes(self) -> [u8; 32] {
        self.0
    }
}
impl fmt::Display for ContentId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in self.0 {
            write!(formatter, "{byte:02x}")?;
        }
        Ok(())
    }
}

/// 某份内容快照内的纹理位置，不是 NaturalId，也不持久化。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TextureId(pub(super) u32);
impl TextureId {
    /// 当前快照可信纹理表中的位置。
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// 某份内容快照内的表面位置，不占世界列状态编号。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SurfaceId(pub(super) u32);
impl SurfaceId {
    /// 当前快照可信表面表中的位置。
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// 某份内容快照内的纹理数组位置。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TextureArrayId(pub(super) u32);
impl TextureArrayId {
    /// 当前快照数组目录中的位置。
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// 已解析表面引用的自然外观，顶部和底部均已归一为实际使用表面。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NaturalAppearance {
    pub(super) sides: SurfaceId,
    pub(super) top: SurfaceId,
    pub(super) bottom: SurfaceId,
    pub(super) period: TexturePeriod,
    pub(super) projection_sharpness: f32,
}
impl NaturalAppearance {
    /// 侧面表面。
    #[must_use]
    pub const fn sides(self) -> SurfaceId {
        self.sides
    }
    /// 正 Y 面表面，未声明覆盖时与 sides 相同。
    #[must_use]
    pub const fn top(self) -> SurfaceId {
        self.top
    }
    /// 负 Y 面表面，未声明覆盖时与 sides 相同。
    #[must_use]
    pub const fn bottom(self) -> SurfaceId {
        self.bottom
    }
    /// 精确的有理格周期。
    #[must_use]
    pub const fn period(self) -> TexturePeriod {
        self.period
    }
    /// 已验证有限且为正数的混合锐度。
    #[must_use]
    pub const fn projection_sharpness(self) -> f32 {
        self.projection_sharpness
    }
}

/// 某份内容快照内按实际盒并集几何去重的位置，不包含表面、类型或共存规则。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ShapeId(pub(super) u32);
impl ShapeId {
    /// 当前快照可信形状表中的位置。
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// 同一实体的规范碰撞盒与外露表面，盒并集是唯一几何事实来源。
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledShape {
    pub(super) boxes: Vec<ShapeBox>,
    pub(super) patches: Vec<ShapePatch>,
}
impl CompiledShape {
    /// 组成同一碰撞、接触实体的无内部重叠规范盒，不能解释为独立实体。
    #[must_use]
    pub fn boxes(&self) -> &[ShapeBox] {
        &self.boxes
    }

    /// 该实体全部外露矩形，可直接用于方向投影和部分面遮挡。
    #[must_use]
    pub fn surface_patches(&self) -> &[ShapePatch] {
        &self.patches
    }
}

/// 完整独占一格的方块外观，六个面均已解析为当前快照中的可信表面。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompiledCube {
    pub(super) shape: ShapeId,
    pub(super) faces: [SurfaceId; 6],
    pub(super) period: TexturePeriod,
}
impl CompiledCube {
    /// 与 Template 共用几何目录的完整单格形状。
    #[must_use]
    pub const fn shape(&self) -> ShapeId {
        self.shape
    }

    /// 按 -X、+X、-Y、+Y、-Z、+Z 顺序返回六面表面。
    #[must_use]
    pub const fn faces(&self) -> [SurfaceId; 6] {
        self.faces
    }

    /// 六面共用的精确有理格周期。
    #[must_use]
    pub const fn period(&self) -> TexturePeriod {
        self.period
    }
}

/// 已旋转几何与逐面表面的一个 Template 状态。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompiledTemplate {
    pub(super) shape: ShapeId,
    pub(super) faces: [SurfaceId; 6],
    pub(super) period: TexturePeriod,
    pub(super) coexistence: Coexistence,
    pub(super) rotation: QuarterTurn,
}
impl CompiledTemplate {
    /// 应用本状态旋转后，按实际几何去重的形状。
    #[must_use]
    pub const fn shape(&self) -> ShapeId {
        self.shape
    }

    /// 旋转后的世界六面表面，顺序为 -X、+X、-Y、+Y、-Z、+Z。
    #[must_use]
    pub const fn faces(&self) -> [SurfaceId; 6] {
        self.faces
    }

    /// 六面共用的精确有理格周期。
    #[must_use]
    pub const fn period(&self) -> TexturePeriod {
        self.period
    }

    /// 本类型与同格其他列的共存声明。
    #[must_use]
    pub const fn coexistence(&self) -> Coexistence {
        self.coexistence
    }

    /// 此编译状态的稳定朝向。
    #[must_use]
    pub const fn rotation(&self) -> QuarterTurn {
        self.rotation
    }
}

/// 方块状态共用同一编号表，几何种类由状态区分，不与 `NaturalId` 混用。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompiledBlock {
    /// 完整独占一格的 Cube。
    Cube(CompiledCube),
    /// 由显式盒并集和朝向编译的 Template。
    Template(CompiledTemplate),
}

/// 已校验纹理引用与 PBR 参数的表面。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompiledSurface {
    pub(super) albedo: TextureId,
    pub(super) parameters: SurfaceParameters,
}
impl CompiledSurface {
    /// 当前快照中的颜色纹理。
    #[must_use]
    pub const fn albedo(self) -> TextureId {
        self.albedo
    }
    /// 有限且在定义域内的 PBR 参数。
    #[must_use]
    pub const fn parameters(self) -> SurfaceParameters {
        self.parameters
    }
}

/// 稳定纹理在实际编译数组中的显式位置，不能用自然编号推测层号。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompiledTexture {
    pub(super) array: TextureArrayId,
    pub(super) layer: u32,
}
impl CompiledTexture {
    /// 所属数组。
    #[must_use]
    pub const fn array(self) -> TextureArrayId {
        self.array
    }
    /// 所属数组内的层号。
    #[must_use]
    pub const fn layer(self) -> u32 {
        self.layer
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct TextureLayerData {
    pub(super) texture: StableName,
    pub(super) mips: Vec<TexturePixels>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(rename = "TextureArray")]
pub(super) struct TextureArrayData<L> {
    #[schemars(range(min = 1))]
    pub(super) width: u32,
    #[schemars(range(min = 1))]
    pub(super) height: u32,
    pub(super) layers: Vec<L>,
}

/// 一个实际颜色纹理层，从完整精度到 1×1 的可信 mip 链。
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct CompiledTextureLayer(pub(super) TextureLayerData);
impl CompiledTextureLayer {
    /// 第一个元素为基级，最后一个为 1×1，所有层都使用相同的线性过滤规则。
    #[must_use]
    pub fn mips(&self) -> &[TexturePixels] {
        &self.0.mips
    }

    pub(super) fn name(&self) -> &StableName {
        &self.0.texture
    }
}

/// 一组同尺寸、同 RGBA8 sRGB 颜色角色的真实纹理，不对不同尺寸作者资源做缩放。
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct CompiledTextureArray(pub(super) TextureArrayData<CompiledTextureLayer>);
impl CompiledTextureArray {
    /// 基级宽度。
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.0.width
    }
    /// 基级高度。
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.0.height
    }
    /// 每层都有完整且一致的 mip 尺寸结构。
    #[must_use]
    pub fn layers(&self) -> &[CompiledTextureLayer] {
        &self.0.layers
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct AppearanceDefinition {
    pub(super) sides: StableName,
    pub(super) top: StableName,
    pub(super) bottom: StableName,
    pub(super) period: TexturePeriod,
    #[schemars(extend("exclusiveMinimum" = 0))]
    pub(super) projection_sharpness: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum CanonicalDefinition {
    Natural {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        appearance: Option<AppearanceDefinition>,
    },
    Cube {
        faces: [StableName; 6],
        period: TexturePeriod,
    },
    Shape {
        #[schemars(length(min = 1))]
        boxes: Vec<ShapeBox>,
    },
    Template {
        shape: StableName,
        faces: [StableName; 6],
        period: TexturePeriod,
        #[schemars(length(min = 1, max = 4), extend("uniqueItems" = true))]
        rotations: Vec<QuarterTurn>,
        coexistence: Coexistence,
    },
    Liquid {
        max_level: NonZeroU8,
    },
    Texture {},
    Surface {
        albedo: StableName,
        parameters: SurfaceParameters,
    },
    Transition {
        materials: [StableName; 2],
        mode: TransitionMode,
    },
}
impl CanonicalDefinition {
    pub(super) const fn kind(&self) -> &'static str {
        match self {
            Self::Natural { .. } => "natural",
            Self::Cube { .. } => "cube",
            Self::Shape { .. } => "shape",
            Self::Template { .. } => "template",
            Self::Liquid { .. } => "liquid",
            Self::Texture {} => "texture",
            Self::Surface { .. } => "surface",
            Self::Transition { .. } => "transition",
        }
    }
}
