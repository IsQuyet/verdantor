use std::fmt;

use serde::{
    Deserialize,
    de::{self, DeserializeSeed, IgnoredAny, MapAccess, Visitor},
};

use crate::ContentLimits;

use super::{
    super::CompileError, definition_budget::DefinitionListSeed,
    texture_budget::TextureArrayListSeed,
};

struct BudgetExceeded {
    limit: &'static str,
    actual: u64,
    maximum: u64,
}

pub(super) struct ArtifactBudget {
    limits: ContentLimits,
    definitions: usize,
    shapes: usize,
    boxes: usize,
    arrays: usize,
    layers: usize,
    rgba_bytes: usize,
    total_texels: u64,
    mip_levels: usize,
    exceeded: Option<BudgetExceeded>,
}
impl ArtifactBudget {
    fn new(limits: ContentLimits) -> Self {
        Self {
            limits,
            definitions: 0,
            shapes: 0,
            boxes: 0,
            arrays: 0,
            layers: 0,
            rgba_bytes: 0,
            total_texels: 0,
            mip_levels: usize::try_from(u32::BITS - limits.max_texture_dimension.leading_zeros())
                .unwrap_or(usize::MAX),
            exceeded: None,
        }
    }

    pub(super) fn exceed<E: de::Error>(
        &mut self,
        limit: &'static str,
        actual: u64,
        maximum: u64,
    ) -> Result<(), E> {
        self.exceeded = Some(BudgetExceeded {
            limit,
            actual,
            maximum,
        });
        Err(E::custom("编译产物超出反序列化资源预算"))
    }

    pub(super) fn count<E: de::Error>(&mut self, counter: BudgetCounter) -> Result<(), E> {
        let (actual, maximum, name) = match counter {
            BudgetCounter::Definitions => (
                self.definitions.saturating_add(1),
                self.limits.max_definitions,
                "有效定义数量",
            ),
            BudgetCounter::Shapes => (
                self.shapes.saturating_add(1),
                self.limits.max_shapes,
                "形状数量",
            ),
            BudgetCounter::Boxes => (
                self.boxes.saturating_add(1),
                self.limits.max_shape_boxes,
                "形状盒总数",
            ),
            BudgetCounter::Arrays => (
                self.arrays.saturating_add(1),
                self.limits.max_textures,
                "纹理数组数量",
            ),
            BudgetCounter::Layers => (
                self.layers.saturating_add(1),
                self.limits.max_textures,
                "纹理层数量",
            ),
        };
        if actual > maximum {
            return self.exceed(
                name,
                u64::try_from(actual).unwrap_or(u64::MAX),
                u64::try_from(maximum).unwrap_or(u64::MAX),
            );
        }
        match counter {
            BudgetCounter::Definitions => self.definitions = actual,
            BudgetCounter::Shapes => self.shapes = actual,
            BudgetCounter::Boxes => self.boxes = actual,
            BudgetCounter::Arrays => self.arrays = actual,
            BudgetCounter::Layers => self.layers = actual,
        }
        Ok(())
    }

    pub(super) fn mip<E: de::Error>(&mut self, count: &mut usize) -> Result<(), E> {
        let actual = count.saturating_add(1);
        if actual > self.mip_levels {
            return self.exceed(
                "纹理 mip 层数",
                u64::try_from(actual).unwrap_or(u64::MAX),
                u64::try_from(self.mip_levels).unwrap_or(u64::MAX),
            );
        }
        *count = actual;
        Ok(())
    }

    pub(super) fn pixel<E: de::Error>(&mut self) -> Result<(), E> {
        let actual = self.rgba_bytes.saturating_add(1);
        if actual > self.limits.max_compiled_bytes {
            return self.exceed(
                "编译像素总字节",
                u64::try_from(actual).unwrap_or(u64::MAX),
                u64::try_from(self.limits.max_compiled_bytes).unwrap_or(u64::MAX),
            );
        }
        self.rgba_bytes = actual;
        Ok(())
    }

    pub(super) fn texture<E: de::Error>(&mut self, width: u32, height: u32) -> Result<(), E> {
        if width == 0 || height == 0 {
            return Err(E::custom("纹理 mip 尺寸必须非零"));
        }
        let dimension = u64::from(width.max(height));
        let maximum = u64::from(self.limits.max_texture_dimension);
        if dimension > maximum {
            return self.exceed("纹理边长", dimension, maximum);
        }
        let area = u64::from(width) * u64::from(height);
        let total = self.total_texels.saturating_add(area);
        if total > self.limits.max_total_texels {
            return self.exceed("完整 mip 像素总数", total, self.limits.max_total_texels);
        }
        let bytes = total.saturating_mul(4);
        let maximum_bytes = u64::try_from(self.limits.max_compiled_bytes).unwrap_or(u64::MAX);
        if bytes > maximum_bytes {
            return self.exceed("编译像素总字节", bytes, maximum_bytes);
        }
        self.total_texels = total;
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub(super) enum BudgetCounter {
    Definitions,
    Shapes,
    Boxes,
    Arrays,
    Layers,
}

pub(super) fn check_artifact_budget(
    bytes: &[u8],
    limits: ContentLimits,
) -> Result<(), CompileError> {
    let mut budget = ArtifactBudget::new(limits);
    let result = {
        let mut deserializer = serde_json::Deserializer::from_slice(bytes);
        ArtifactBudgetSeed(&mut budget)
            .deserialize(&mut deserializer)
            .and_then(|()| deserializer.end())
    };
    match result {
        Ok(()) => Ok(()),
        Err(error) => match budget.exceeded {
            Some(exceeded) => Err(CompileError::LimitExceeded {
                limit: exceeded.limit,
                actual: exceeded.actual,
                maximum: exceeded.maximum,
            }),
            None => Err(CompileError::Artifact(error)),
        },
    }
}

pub(super) enum ArtifactField {
    Definitions,
    Definition,
    Kind,
    Boxes,
    Rotations,
    TextureArrays,
    Layers,
    Mips,
    Width,
    Height,
    Rgba,
    Other,
}

pub(super) struct ArtifactFieldKey(pub(super) ArtifactField);
impl<'de> Deserialize<'de> for ArtifactFieldKey {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_identifier(ArtifactFieldVisitor)
    }
}

struct ArtifactFieldVisitor;
impl Visitor<'_> for ArtifactFieldVisitor {
    type Value = ArtifactFieldKey;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("compiled artifact field")
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        let field = match value {
            "definitions" => ArtifactField::Definitions,
            "definition" => ArtifactField::Definition,
            "kind" => ArtifactField::Kind,
            "boxes" => ArtifactField::Boxes,
            "rotations" => ArtifactField::Rotations,
            "texture_arrays" => ArtifactField::TextureArrays,
            "layers" => ArtifactField::Layers,
            "mips" => ArtifactField::Mips,
            "width" => ArtifactField::Width,
            "height" => ArtifactField::Height,
            "rgba" => ArtifactField::Rgba,
            _ => ArtifactField::Other,
        };
        Ok(ArtifactFieldKey(field))
    }
}

struct ArtifactBudgetSeed<'a>(&'a mut ArtifactBudget);
impl<'de> DeserializeSeed<'de> for ArtifactBudgetSeed<'_> {
    type Value = ();

    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_map(ArtifactBudgetVisitor(self.0))
    }
}

struct ArtifactBudgetVisitor<'a>(&'a mut ArtifactBudget);
impl<'de> Visitor<'de> for ArtifactBudgetVisitor<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("compiled artifact object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while let Some(ArtifactFieldKey(key)) = map.next_key()? {
            match key {
                ArtifactField::Definitions => map.next_value_seed(DefinitionListSeed(self.0))?,
                ArtifactField::TextureArrays => {
                    map.next_value_seed(TextureArrayListSeed(self.0))?;
                }
                _ => {
                    let _: IgnoredAny = map.next_value()?;
                }
            }
        }
        Ok(())
    }
}
