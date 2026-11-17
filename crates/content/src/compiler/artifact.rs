use std::{
    collections::BTreeMap,
    fmt,
    io::{self, Write},
};

use schemars::{JsonSchema, Schema, schema_for};
use serde::{
    Deserialize, Serialize,
    de::{self, DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor},
};

use crate::{
    ContentLimits, QuarterTurn, ShapeBox, StableName, limits::check_usize,
    source::with_format_version,
};

use super::{
    CompileError, CompiledContent,
    model::{
        COMPILED_FORMAT_VERSION, CanonicalDefinition, CompiledTextureArray, CompiledTextureLayer,
        ContentId, TextureArrayData, TextureLayerData,
    },
};

#[derive(Deserialize)]
struct VersionHeader {
    format_version: u32,
}

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(rename = "CompiledDefinition")]
struct DefinitionRecord<I, D> {
    id: I,
    definition: D,
}
#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(rename = "CompiledArtifact")]
struct ArtifactRecord<D, A> {
    format_version: u32,
    content_id: ContentId,
    definitions: D,
    texture_arrays: A,
}
type ArtifactInput = ArtifactRecord<
    Vec<DefinitionRecord<StableName, CanonicalDefinition>>,
    Vec<TextureArrayData<TextureLayerData>>,
>;

struct BudgetExceeded {
    limit: &'static str,
    actual: u64,
    maximum: u64,
}

struct ArtifactBudget {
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

    fn exceed<E: de::Error>(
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

    fn count<E: de::Error>(&mut self, counter: BudgetCounter) -> Result<(), E> {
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

    fn mip<E: de::Error>(&mut self, count: &mut usize) -> Result<(), E> {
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

    fn pixel<E: de::Error>(&mut self) -> Result<(), E> {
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

    fn texture<E: de::Error>(&mut self, width: u32, height: u32) -> Result<(), E> {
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
enum BudgetCounter {
    Definitions,
    Shapes,
    Boxes,
    Arrays,
    Layers,
}

fn check_artifact_budget(bytes: &[u8], limits: ContentLimits) -> Result<(), CompileError> {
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

enum ArtifactField {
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

struct ArtifactFieldKey(ArtifactField);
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

struct DefinitionListSeed<'a>(&'a mut ArtifactBudget);
impl<'de> DeserializeSeed<'de> for DefinitionListSeed<'_> {
    type Value = ();

    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_seq(DefinitionListVisitor(self.0))
    }
}

struct DefinitionListVisitor<'a>(&'a mut ArtifactBudget);
impl<'de> Visitor<'de> for DefinitionListVisitor<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("compiled definition sequence")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<(), A::Error> {
        while sequence
            .next_element_seed(DefinitionSeed(self.0))?
            .is_some()
        {}
        Ok(())
    }
}

// 在 CanonicalDefinition 的 Vec 分配前逐项计数。字段顺序不影响几何或 RGBA 预算。
struct DefinitionSeed<'a>(&'a mut ArtifactBudget);
impl<'de> DeserializeSeed<'de> for DefinitionSeed<'_> {
    type Value = ();

    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        self.0.count(BudgetCounter::Definitions)?;
        deserializer.deserialize_map(DefinitionVisitor(self.0))
    }
}

struct DefinitionVisitor<'a>(&'a mut ArtifactBudget);
impl<'de> Visitor<'de> for DefinitionVisitor<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("compiled definition record")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while let Some(ArtifactFieldKey(field)) = map.next_key()? {
            if matches!(field, ArtifactField::Definition) {
                map.next_value_seed(DefinitionBodySeed(self.0))?;
            } else {
                let _: IgnoredAny = map.next_value()?;
            }
        }
        Ok(())
    }
}

struct DefinitionBodySeed<'a>(&'a mut ArtifactBudget);
impl<'de> DeserializeSeed<'de> for DefinitionBodySeed<'_> {
    type Value = ();

    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_map(DefinitionBodyVisitor(self.0))
    }
}

struct DefinitionBodyVisitor<'a>(&'a mut ArtifactBudget);
impl<'de> Visitor<'de> for DefinitionBodyVisitor<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("compiled definition body")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while let Some(ArtifactFieldKey(field)) = map.next_key()? {
            match field {
                ArtifactField::Kind => {
                    let kind: String = map.next_value()?;
                    if kind == "shape" {
                        self.0.count(BudgetCounter::Shapes)?;
                    }
                }
                ArtifactField::Boxes => map.next_value_seed(GeometryListSeed {
                    budget: self.0,
                    rotations: false,
                })?,
                ArtifactField::Rotations => map.next_value_seed(GeometryListSeed {
                    budget: self.0,
                    rotations: true,
                })?,
                _ => {
                    let _: IgnoredAny = map.next_value()?;
                }
            }
        }
        Ok(())
    }
}

struct GeometryListSeed<'a> {
    budget: &'a mut ArtifactBudget,
    rotations: bool,
}
impl<'de> DeserializeSeed<'de> for GeometryListSeed<'_> {
    type Value = ();

    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_seq(GeometryListVisitor(self))
    }
}

struct GeometryListVisitor<'a>(GeometryListSeed<'a>);
impl<'de> Visitor<'de> for GeometryListVisitor<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("bounded shape boxes or rotations")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<(), A::Error> {
        let mut rotations = 0_usize;
        while sequence
            .next_element_seed(GeometryItemSeed {
                budget: self.0.budget,
                rotation_count: if self.0.rotations {
                    Some(&mut rotations)
                } else {
                    None
                },
            })?
            .is_some()
        {}
        Ok(())
    }
}

struct GeometryItemSeed<'a> {
    budget: &'a mut ArtifactBudget,
    rotation_count: Option<&'a mut usize>,
}
impl<'de> DeserializeSeed<'de> for GeometryItemSeed<'_> {
    type Value = ();

    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        if let Some(count) = self.rotation_count {
            *count = count.saturating_add(1);
            if *count > 4 {
                return self.budget.exceed(
                    "Template 朝向数量",
                    u64::try_from(*count).unwrap_or(u64::MAX),
                    4,
                );
            }
            let _ = QuarterTurn::deserialize(deserializer)?;
        } else {
            self.budget.count(BudgetCounter::Boxes)?;
            // 盒自身只含两个定长三元数组，预检不缓存任意长度的嵌套 JSON。
            let _ = ShapeBox::deserialize(deserializer)?;
        }
        Ok(())
    }
}

struct TextureArrayListSeed<'a>(&'a mut ArtifactBudget);
impl<'de> DeserializeSeed<'de> for TextureArrayListSeed<'_> {
    type Value = ();

    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_seq(TextureArrayListVisitor(self.0))
    }
}

struct TextureArrayListVisitor<'a>(&'a mut ArtifactBudget);
impl<'de> Visitor<'de> for TextureArrayListVisitor<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("compiled texture array sequence")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<(), A::Error> {
        while sequence
            .next_element_seed(TextureArraySeed(self.0))?
            .is_some()
        {}
        Ok(())
    }
}

struct TextureArraySeed<'a>(&'a mut ArtifactBudget);
impl<'de> DeserializeSeed<'de> for TextureArraySeed<'_> {
    type Value = ();

    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        self.0.count(BudgetCounter::Arrays)?;
        deserializer.deserialize_map(TextureArrayVisitor(self.0))
    }
}

struct TextureArrayVisitor<'a>(&'a mut ArtifactBudget);
impl<'de> Visitor<'de> for TextureArrayVisitor<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("compiled texture array object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while let Some(ArtifactFieldKey(key)) = map.next_key()? {
            if matches!(key, ArtifactField::Layers) {
                map.next_value_seed(TextureLayerListSeed(self.0))?;
            } else {
                let _: IgnoredAny = map.next_value()?;
            }
        }
        Ok(())
    }
}

struct TextureLayerListSeed<'a>(&'a mut ArtifactBudget);
impl<'de> DeserializeSeed<'de> for TextureLayerListSeed<'_> {
    type Value = ();

    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_seq(TextureLayerListVisitor(self.0))
    }
}

struct TextureLayerListVisitor<'a>(&'a mut ArtifactBudget);
impl<'de> Visitor<'de> for TextureLayerListVisitor<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("compiled texture layer sequence")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<(), A::Error> {
        while sequence
            .next_element_seed(TextureLayerSeed(self.0))?
            .is_some()
        {}
        Ok(())
    }
}

struct TextureLayerSeed<'a>(&'a mut ArtifactBudget);
impl<'de> DeserializeSeed<'de> for TextureLayerSeed<'_> {
    type Value = ();

    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        self.0.count(BudgetCounter::Layers)?;
        deserializer.deserialize_map(TextureLayerVisitor {
            budget: self.0,
            mip_count: 0,
        })
    }
}

struct TextureLayerVisitor<'a> {
    budget: &'a mut ArtifactBudget,
    mip_count: usize,
}
impl<'de> Visitor<'de> for TextureLayerVisitor<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("compiled texture layer object")
    }

    fn visit_map<A: MapAccess<'de>>(mut self, mut map: A) -> Result<(), A::Error> {
        while let Some(ArtifactFieldKey(key)) = map.next_key()? {
            if matches!(key, ArtifactField::Mips) {
                map.next_value_seed(MipListSeed {
                    budget: self.budget,
                    count: &mut self.mip_count,
                })?;
            } else {
                let _: IgnoredAny = map.next_value()?;
            }
        }
        Ok(())
    }
}

struct MipListSeed<'a> {
    budget: &'a mut ArtifactBudget,
    count: &'a mut usize,
}
impl<'de> DeserializeSeed<'de> for MipListSeed<'_> {
    type Value = ();

    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_seq(MipListVisitor {
            budget: self.budget,
            count: self.count,
        })
    }
}

struct MipListVisitor<'a> {
    budget: &'a mut ArtifactBudget,
    count: &'a mut usize,
}
impl<'de> Visitor<'de> for MipListVisitor<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("texture mip sequence")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<(), A::Error> {
        while sequence
            .next_element_seed(PixelSeed(self.budget))?
            .is_some()
        {
            self.budget.mip(self.count)?;
        }
        Ok(())
    }
}

struct PixelSeed<'a>(&'a mut ArtifactBudget);
impl<'de> DeserializeSeed<'de> for PixelSeed<'_> {
    type Value = ();

    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_map(PixelVisitor {
            budget: self.0,
            width: None,
            height: None,
            rgba_bytes: 0,
        })
    }
}

struct PixelVisitor<'a> {
    budget: &'a mut ArtifactBudget,
    width: Option<u32>,
    height: Option<u32>,
    rgba_bytes: usize,
}
impl<'de> Visitor<'de> for PixelVisitor<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("compiled texture mip object")
    }

    fn visit_map<A: MapAccess<'de>>(mut self, mut map: A) -> Result<(), A::Error> {
        while let Some(ArtifactFieldKey(key)) = map.next_key()? {
            match key {
                ArtifactField::Width => self.width = Some(map.next_value()?),
                ArtifactField::Height => self.height = Some(map.next_value()?),
                ArtifactField::Rgba => {
                    map.next_value_seed(RgbaListSeed {
                        budget: self.budget,
                        byte_count: &mut self.rgba_bytes,
                    })?;
                }
                _ => {
                    let _: IgnoredAny = map.next_value()?;
                }
            }
        }
        let width = self
            .width
            .ok_or_else(|| <A::Error as de::Error>::missing_field("width"))?;
        let height = self
            .height
            .ok_or_else(|| <A::Error as de::Error>::missing_field("height"))?;
        self.budget.texture(width, height)?;
        let expected = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or_else(|| <A::Error as de::Error>::custom("纹理 mip 字节数溢出"))?;
        if u64::try_from(self.rgba_bytes).unwrap_or(u64::MAX) != expected {
            return Err(<A::Error as de::Error>::custom(
                "纹理 mip 字节数与宽高不一致",
            ));
        }
        Ok(())
    }
}

struct RgbaListSeed<'a> {
    budget: &'a mut ArtifactBudget,
    byte_count: &'a mut usize,
}
impl<'de> DeserializeSeed<'de> for RgbaListSeed<'_> {
    type Value = ();

    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_seq(RgbaListVisitor {
            budget: self.budget,
            byte_count: self.byte_count,
        })
    }
}

struct RgbaListVisitor<'a> {
    budget: &'a mut ArtifactBudget,
    byte_count: &'a mut usize,
}
impl<'de> Visitor<'de> for RgbaListVisitor<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("RGBA byte sequence")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<(), A::Error> {
        while sequence.next_element::<IgnoredAny>()?.is_some() {
            self.budget.pixel()?;
            *self.byte_count = self.byte_count.saturating_add(1);
        }
        Ok(())
    }
}
#[derive(Serialize)]
struct HashInput<'a> {
    definitions: &'a BTreeMap<StableName, CanonicalDefinition>,
    texture_arrays: &'a [CompiledTextureArray],
}

/// 从完整编译产物的真实解码声明派生 Schema，并绑定编译版本。
#[must_use]
pub fn compiled_schema() -> Schema {
    with_format_version(schema_for!(ArtifactInput), COMPILED_FORMAT_VERSION)
}

impl CompiledContent {
    /// 写出单个完整 JSON，包含规范稳定引用、数组元数据及真实 mip 像素，不含源路径。
    ///
    /// # Errors
    ///
    /// 序列化失败或超过创建快照时指定的产物字节预算时返回错误。
    pub fn artifact_json(&self) -> Result<Vec<u8>, CompileError> {
        let output = ArtifactRecord {
            format_version: COMPILED_FORMAT_VERSION,
            content_id: self.id,
            definitions: self
                .definitions
                .iter()
                .map(|(id, definition)| DefinitionRecord { id, definition })
                .collect::<Vec<_>>(),
            texture_arrays: self.arrays.as_slice(),
        };
        let mut buffer = ArtifactBuffer {
            bytes: Vec::new(),
            maximum: self.limits.max_artifact_bytes,
            exceeded: None,
        };
        if let Err(error) = serde_json::to_writer_pretty(&mut buffer, &output) {
            if let Some(actual) = buffer.exceeded {
                check_usize("产物字节", actual, buffer.maximum)?;
            }
            return Err(CompileError::Artifact(error));
        }
        Ok(buffer.bytes)
    }

    /// 在默认资源预算内重建完整可信快照，不信任外部编号或摘要。
    ///
    /// # Errors
    ///
    /// 旧版本、非法结构/引用/像素、错误 mip、超预算或身份不符时拒绝。
    pub fn from_artifact_json(bytes: &[u8]) -> Result<Self, CompileError> {
        Self::from_artifact_json_with_limits(bytes, ContentLimits::default())
    }

    /// 在 I/O 层指定的真实预算内加载，先检查 JSON 大小与资源计数，再反序列化完整像素。
    ///
    /// # Errors
    ///
    /// 与 `from_artifact_json` 相同，任何预算超限都不会被静默修正。
    pub fn from_artifact_json_with_limits(
        bytes: &[u8],
        limits: ContentLimits,
    ) -> Result<Self, CompileError> {
        check_usize("产物字节", bytes.len(), limits.max_artifact_bytes)?;
        let header: VersionHeader =
            serde_json::from_slice(bytes).map_err(CompileError::Artifact)?;
        if header.format_version != COMPILED_FORMAT_VERSION {
            return Err(CompileError::UnsupportedArtifactVersion(
                header.format_version,
            ));
        }
        check_artifact_budget(bytes, limits)?;
        let input: ArtifactInput = serde_json::from_slice(bytes).map_err(CompileError::Artifact)?;
        if input.format_version != COMPILED_FORMAT_VERSION {
            return Err(CompileError::UnsupportedArtifactVersion(
                input.format_version,
            ));
        }
        check_usize(
            "有效定义数量",
            input.definitions.len(),
            limits.max_definitions,
        )?;
        let mut definitions = BTreeMap::new();
        for entry in input.definitions {
            if definitions
                .insert(entry.id.clone(), entry.definition)
                .is_some()
            {
                return Err(CompileError::DuplicateArtifactDefinition(entry.id));
            }
        }
        let arrays = input
            .texture_arrays
            .into_iter()
            .map(|array| {
                CompiledTextureArray(TextureArrayData {
                    width: array.width,
                    height: array.height,
                    layers: array.layers.into_iter().map(CompiledTextureLayer).collect(),
                })
            })
            .collect();
        let content = Self::from_parts(definitions, arrays, limits)?;
        if content.id != input.content_id {
            return Err(CompileError::ArtifactHashMismatch);
        }
        Ok(content)
    }
}

pub(super) fn content_id(
    definitions: &BTreeMap<StableName, CanonicalDefinition>,
    texture_arrays: &[CompiledTextureArray],
) -> Result<ContentId, CompileError> {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"verdantor-compiled-content\0");
    hasher.update(&COMPILED_FORMAT_VERSION.to_le_bytes());
    serde_json::to_writer(
        HashWriter(&mut hasher),
        &HashInput {
            definitions,
            texture_arrays,
        },
    )
    .map_err(CompileError::Artifact)?;
    Ok(ContentId(*hasher.finalize().as_bytes()))
}

struct HashWriter<'a>(&'a mut blake3::Hasher);
impl Write for HashWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct ArtifactBuffer {
    bytes: Vec<u8>,
    maximum: usize,
    exceeded: Option<usize>,
}
impl Write for ArtifactBuffer {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let length = self
            .bytes
            .len()
            .checked_add(bytes.len())
            .ok_or_else(|| io::Error::other("产物字节数量溢出"))?;
        if length > self.maximum {
            self.exceeded = Some(length);
            return Err(io::Error::other("产物超出指定字节预算"));
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
