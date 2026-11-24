use std::fmt;

use serde::de::{self, DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor};

use super::budget::{ArtifactBudget, ArtifactField, ArtifactFieldKey, BudgetCounter};

pub(super) struct TextureArrayListSeed<'a>(pub(super) &'a mut ArtifactBudget);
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
