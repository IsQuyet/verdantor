use std::collections::{BTreeMap, BTreeSet};

use crate::{ContentLimits, StableName, limits::TextureBudget, resource::validate_mips};

use super::{
    CompileError,
    model::{CanonicalDefinition, CompiledTextureArray},
    shape::validate_boxes,
};

pub(super) fn validate_definitions(
    definitions: &BTreeMap<StableName, CanonicalDefinition>,
) -> Result<(), CompileError> {
    let mut transitions = BTreeMap::new();
    for (name, definition) in definitions {
        match definition {
            CanonicalDefinition::Natural {
                appearance: Some(value),
            } => {
                for (field, target) in [
                    ("appearance.sides", &value.sides),
                    ("appearance.top", &value.top),
                    ("appearance.bottom", &value.bottom),
                ] {
                    require(definitions, name, field, target, "surface")?;
                }
                if !value.projection_sharpness.is_finite() || value.projection_sharpness <= 0.0 {
                    return Err(CompileError::InvalidParameter {
                        content: name.clone(),
                        field: "appearance.projection_sharpness",
                        reason: "必须是有限正数",
                    });
                }
            }
            CanonicalDefinition::Cube { faces, .. } => {
                for face in faces {
                    require(definitions, name, "faces", face, "surface")?;
                }
            }
            CanonicalDefinition::Shape { boxes } => validate_boxes(name, boxes)?,
            CanonicalDefinition::Template {
                shape,
                faces,
                rotations,
                ..
            } => {
                require(definitions, name, "shape", shape, "shape")?;
                for face in faces {
                    require(definitions, name, "faces", face, "surface")?;
                }
                if rotations.is_empty() || rotations.windows(2).any(|pair| pair[0] >= pair[1]) {
                    return Err(CompileError::InvalidParameter {
                        content: name.clone(),
                        field: "rotations",
                        reason: "朝向集合必须非空且按固定顺序唯一排列",
                    });
                }
            }
            CanonicalDefinition::Surface { albedo, .. } => {
                require(definitions, name, "albedo", albedo, "texture")?;
            }
            CanonicalDefinition::Transition { materials, .. } => {
                for target in materials {
                    require(definitions, name, "materials", target, "natural")?;
                }
                if materials[0] >= materials[1] {
                    return Err(CompileError::InvalidParameter {
                        content: name.clone(),
                        field: "materials",
                        reason: "规范材料对必须由两个不同身份升序组成",
                    });
                }
                if let Some(first) = transitions.insert(materials.clone(), name.clone()) {
                    return Err(CompileError::DuplicateTransition {
                        materials: materials.clone(),
                        first,
                        second: name.clone(),
                    });
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn require(
    definitions: &BTreeMap<StableName, CanonicalDefinition>,
    content: &StableName,
    field: &'static str,
    target: &StableName,
    expected: &'static str,
) -> Result<(), CompileError> {
    let actual = definitions.get(target).map(CanonicalDefinition::kind);
    if actual != Some(expected) {
        return Err(CompileError::InvalidReference {
            content: content.clone(),
            field,
            value: target.to_string(),
            expected,
            actual,
        });
    }
    Ok(())
}

pub(super) fn validate_arrays(
    definitions: &BTreeMap<StableName, CanonicalDefinition>,
    arrays: &[CompiledTextureArray],
    limits: ContentLimits,
) -> Result<(), CompileError> {
    let mut seen = BTreeSet::new();
    let mut previous_size = None;
    let mut budget = TextureBudget::new(limits);
    for array in arrays {
        let size = (array.width(), array.height());
        if previous_size.is_some_and(|previous| previous >= size) || array.layers().is_empty() {
            return Err(CompileError::InvalidArtifact(
                "纹理数组必须按尺寸唯一升序排列且非空",
            ));
        }
        previous_size = Some(size);
        let mut previous_name = None;
        for layer in array.layers() {
            if previous_name.is_some_and(|previous| previous >= layer.name()) {
                return Err(CompileError::InvalidArtifact(
                    "数组层必须按纹理稳定身份唯一升序排列",
                ));
            }
            previous_name = Some(layer.name());
            if !matches!(
                definitions.get(layer.name()),
                Some(CanonicalDefinition::Texture {})
            ) || !seen.insert(layer.name())
            {
                return Err(CompileError::InvalidArtifact(
                    "纹理层必须唯一绑定有效纹理定义",
                ));
            }
            budget.reserve(array.width(), array.height())?;
            let first = layer
                .mips()
                .first()
                .ok_or(CompileError::InvalidArtifact("纹理层缺少基级"))?;
            if first.width() != array.width() || first.height() != array.height() {
                return Err(CompileError::InvalidArtifact("数组基级尺寸与其层不一致"));
            }
            if layer.mips().iter().any(|mip| !mip.is_opaque()) {
                return Err(CompileError::InvalidParameter {
                    content: layer.name().clone(),
                    field: "alpha",
                    reason: "当前表面只支持完全不透明纹理",
                });
            }
            // 预算先于派生 mip 校验执行，不为越预算尺寸生成临时载荷。
            if !validate_mips(layer.mips()).map_err(|source| CompileError::InvalidTexture {
                content: layer.name().clone(),
                source,
            })? {
                return Err(CompileError::InvalidParameter {
                    content: layer.name().clone(),
                    field: "mips",
                    reason: "必须是按编译规则生成的完整 mip 链",
                });
            }
        }
    }
    let expected = definitions
        .values()
        .filter(|definition| matches!(definition, CanonicalDefinition::Texture {}))
        .count();
    if seen.len() != expected {
        return Err(CompileError::InvalidArtifact(
            "有效纹理定义与实际数组层不一一对应",
        ));
    }
    Ok(())
}
