use std::fmt;

use serde::{
    Deserialize,
    de::{DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor},
};

use crate::{QuarterTurn, ShapeBox};

use super::budget::{ArtifactBudget, ArtifactField, ArtifactFieldKey, BudgetCounter};

pub(super) struct DefinitionListSeed<'a>(pub(super) &'a mut ArtifactBudget);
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
