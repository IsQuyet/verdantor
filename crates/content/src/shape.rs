use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(JsonSchema)]
#[schemars(transparent)]
#[expect(dead_code, reason = "仅用于从 f64 分量声明派生有界坐标 Schema")]
pub(crate) struct LocalCoordinate(#[schemars(range(min = 0.0, max = 1.0))] f64);

/// 单格局部的轴对齐盒。内容编译时验证各坐标有限、位于 0..=1 且每轴 min < max。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ShapeBox {
    /// X、Y、Z 三轴的最小坐标。
    #[schemars(with = "[LocalCoordinate; 3]")]
    pub min: [f64; 3],
    /// X、Y、Z 三轴的最大坐标。
    #[schemars(with = "[LocalCoordinate; 3]")]
    pub max: [f64; 3],
}

/// 盒并集的外露矩形，不包含组件相交处或相接处的内部面。
#[derive(Debug, Clone, PartialEq)]
pub struct ShapePatch {
    /// 法线轴，0、1、2 分别表示 X、Y、Z。
    pub axis: usize,
    /// 外法线是否指向该轴正向。
    pub positive: bool,
    /// 矩形最小角，法线轴与 max 相等，其余两轴严格递增。
    pub min: [f64; 3],
    /// 矩形最大角，坐标连续且位于单格内。
    pub max: [f64; 3],
}

/// 绕单格中心的右手系 +Y 轴旋转，R90 将 (x, z) 映射到 (z, 1-x)。
///
/// 坐标反射按 f64 运算，不做容差吸附。旋转后若任一规范盒因舍入失去正体积，编译失败。
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum QuarterTurn {
    /// 原朝向。
    R0,
    /// 旋转 90 度。
    R90,
    /// 旋转 180 度。
    R180,
    /// 旋转 270 度。
    R270,
}
impl QuarterTurn {
    pub(crate) const fn face_sources(self) -> [usize; 6] {
        match self {
            Self::R0 => [0, 1, 2, 3, 4, 5],
            Self::R90 => [4, 5, 2, 3, 1, 0],
            Self::R180 => [1, 0, 2, 3, 5, 4],
            Self::R270 => [5, 4, 2, 3, 0, 1],
        }
    }
}

/// Template 与同格其他列的声明关系，不改变自然材料与液体互斥的规则。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Coexistence {
    /// 是否允许同格存在内部自然材料。
    pub natural: bool,
    /// 是否允许同格存在液体。
    pub liquid: bool,
}
