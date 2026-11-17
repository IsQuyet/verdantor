use std::{collections::BTreeMap, error::Error};

use crate::{
    ContentLimits, DefinitionBody, NaturalAppearanceSource, PackId, PackSource, ResourcePath,
    StableName, SurfaceParameters, TexturePixels, TextureSource,
    limits::{TextureBudget, check_usize},
    resource::{checker, mip_chain, solid},
};

use super::{
    CompileError, CompiledContent,
    error::ResourceLoaderRequired,
    model::{
        AppearanceDefinition, CanonicalDefinition, CompiledTextureArray, CompiledTextureLayer,
        TextureArrayData, TextureLayerData,
    },
    resolve::{EffectiveDefinitions, resolve},
    shape::canonicalize_shapes,
    validate::validate_definitions,
};

/// 编译不需要外部资源的包，纯过程纹理仍是实际内容资源。
///
/// # Errors
///
/// 源版本、依赖、覆盖、引用、资源或预算无效时拒绝。PNG 需要改用带 loader 的入口。
pub fn compile(packs: &[PackSource]) -> Result<CompiledContent, CompileError> {
    compile_with_limits(packs, ContentLimits::default())
}

/// 使用实际预算编译纯数据与过程资源输入。
///
/// # Errors
///
/// 与 compile 相同，超过指定预算时明确失败。
pub fn compile_with_limits(
    packs: &[PackSource],
    limits: ContentLimits,
) -> Result<CompiledContent, CompileError> {
    compile_with_resources_and_limits(packs, limits, |_, _| {
        Err::<TexturePixels, _>(ResourceLoaderRequired)
    })
}

/// 为有效 PNG 定义取得可信 RGBA8 sRGB 像素，不访问被替换掉的旧资源。
///
/// # Errors
///
/// 编译规则、像素预算或 loader 失败时保留内容上下文及底层错误。
pub fn compile_with_resources<E>(
    packs: &[PackSource],
    loader: impl FnMut(&PackId, &ResourcePath) -> Result<TexturePixels, E>,
) -> Result<CompiledContent, CompileError>
where
    E: Error + Send + Sync + 'static,
{
    compile_with_resources_and_limits(packs, ContentLimits::default(), loader)
}

/// 按 I/O 层传入的真实预算编译有效源定义与资源。
///
/// loader 只收到有效定义的提供包与包内路径。所有源依赖、覆盖和类型引用先验证，
/// 然后才读取纹理，运行时产物不保留提供包或源 PNG 定位。
///
/// # Errors
///
/// 任一编译规则、资源、数值或预算无效时拒绝，不生成部分内容快照。
pub fn compile_with_resources_and_limits<E>(
    packs: &[PackSource],
    limits: ContentLimits,
    mut loader: impl FnMut(&PackId, &ResourcePath) -> Result<TexturePixels, E>,
) -> Result<CompiledContent, CompileError>
where
    E: Error + Send + Sync + 'static,
{
    let effective = resolve(packs, limits)?;
    let mut definitions = normalize(&effective)?;
    validate_definitions(&definitions)?;
    canonicalize_shapes(&mut definitions, limits)?;
    let arrays = textures(&effective, limits, &mut loader)?;
    CompiledContent::from_parts(definitions, arrays, limits)
}

fn normalize(
    effective: &EffectiveDefinitions,
) -> Result<BTreeMap<StableName, CanonicalDefinition>, CompileError> {
    effective
        .iter()
        .map(|(name, entry)| {
            let definition = match &entry.body {
                DefinitionBody::Natural { appearance } => CanonicalDefinition::Natural {
                    appearance: appearance
                        .as_ref()
                        .map(|value| appearance_definition(name, value))
                        .transpose()?,
                },
                DefinitionBody::Cube { faces, period } => CanonicalDefinition::Cube {
                    faces: [
                        reference(name, "faces", &faces[0], "surface")?,
                        reference(name, "faces", &faces[1], "surface")?,
                        reference(name, "faces", &faces[2], "surface")?,
                        reference(name, "faces", &faces[3], "surface")?,
                        reference(name, "faces", &faces[4], "surface")?,
                        reference(name, "faces", &faces[5], "surface")?,
                    ],
                    period: *period,
                },
                DefinitionBody::Shape { boxes } => CanonicalDefinition::Shape {
                    boxes: boxes.clone(),
                },
                DefinitionBody::Template {
                    shape,
                    faces,
                    period,
                    rotations,
                    coexistence,
                } => {
                    let mut rotations = rotations.clone();
                    rotations.sort();
                    CanonicalDefinition::Template {
                        shape: reference(name, "shape", shape, "shape")?,
                        faces: [
                            reference(name, "faces", &faces[0], "surface")?,
                            reference(name, "faces", &faces[1], "surface")?,
                            reference(name, "faces", &faces[2], "surface")?,
                            reference(name, "faces", &faces[3], "surface")?,
                            reference(name, "faces", &faces[4], "surface")?,
                            reference(name, "faces", &faces[5], "surface")?,
                        ],
                        period: *period,
                        rotations,
                        coexistence: *coexistence,
                    }
                }
                DefinitionBody::Liquid { max_level } => CanonicalDefinition::Liquid {
                    max_level: *max_level,
                },
                DefinitionBody::Texture { .. } => CanonicalDefinition::Texture {},
                DefinitionBody::Surface {
                    albedo,
                    tint,
                    roughness,
                    metallic,
                } => {
                    let parameters = SurfaceParameters::checked(*tint, *roughness, *metallic)
                        .ok_or_else(|| CompileError::InvalidParameter {
                            content: name.clone(),
                            field: "surface",
                            reason: "tint、roughness 与 metallic 必须有限且处于 0..=1",
                        })?;
                    CanonicalDefinition::Surface {
                        albedo: reference(name, "albedo", albedo, "texture")?,
                        parameters,
                    }
                }
                DefinitionBody::Transition { materials, mode } => {
                    let mut materials = [
                        reference(name, "materials", &materials[0], "natural")?,
                        reference(name, "materials", &materials[1], "natural")?,
                    ];
                    materials.sort();
                    CanonicalDefinition::Transition {
                        materials,
                        mode: *mode,
                    }
                }
            };
            Ok((name.clone(), definition))
        })
        .collect()
}

fn appearance_definition(
    name: &StableName,
    value: &NaturalAppearanceSource,
) -> Result<AppearanceDefinition, CompileError> {
    Ok(AppearanceDefinition {
        sides: reference(name, "appearance.sides", &value.sides, "surface")?,
        top: reference(
            name,
            "appearance.top",
            value.top.as_ref().unwrap_or(&value.sides),
            "surface",
        )?,
        bottom: reference(
            name,
            "appearance.bottom",
            value.bottom.as_ref().unwrap_or(&value.sides),
            "surface",
        )?,
        period: value.period,
        projection_sharpness: value.projection_sharpness,
    })
}

fn reference(
    content: &StableName,
    field: &'static str,
    value: &str,
    expected: &'static str,
) -> Result<StableName, CompileError> {
    StableName::new(value).map_err(|_| CompileError::InvalidReference {
        content: content.clone(),
        field,
        value: value.to_owned(),
        expected,
        actual: None,
    })
}

fn textures<E>(
    effective: &EffectiveDefinitions,
    limits: ContentLimits,
    loader: &mut impl FnMut(&PackId, &ResourcePath) -> Result<TexturePixels, E>,
) -> Result<Vec<CompiledTextureArray>, CompileError>
where
    E: Error + Send + Sync + 'static,
{
    let texture_count = effective
        .values()
        .filter(|definition| matches!(&definition.body, DefinitionBody::Texture { .. }))
        .count();
    check_usize("纹理数量", texture_count, limits.max_textures)?;
    let mut budget = TextureBudget::new(limits);
    let mut groups: BTreeMap<(u32, u32), Vec<CompiledTextureLayer>> = BTreeMap::new();
    for (name, definition) in effective {
        let DefinitionBody::Texture { source } = &definition.body else {
            continue;
        };
        let pixels = match source {
            TextureSource::Png { path } => {
                let pixels = loader(&definition.provider, path).map_err(|source| {
                    CompileError::Resource {
                        pack: definition.provider.clone(),
                        content: name.clone(),
                        path: path.clone(),
                        source: Box::new(source),
                    }
                })?;
                budget.reserve(pixels.width(), pixels.height())?;
                pixels
            }
            TextureSource::Solid { size, color } => {
                budget.reserve(u32::from(size[0]), u32::from(size[1]))?;
                solid(*size, *color).map_err(|source| CompileError::InvalidTexture {
                    content: name.clone(),
                    source,
                })?
            }
            TextureSource::Checker {
                size,
                cell_size,
                colors,
            } => {
                budget.reserve(u32::from(size[0]), u32::from(size[1]))?;
                checker(*size, *cell_size, *colors).map_err(|source| {
                    CompileError::InvalidTexture {
                        content: name.clone(),
                        source,
                    }
                })?
            }
        };
        let size = (pixels.width(), pixels.height());
        let mips = mip_chain(pixels).map_err(|source| CompileError::InvalidTexture {
            content: name.clone(),
            source,
        })?;
        groups
            .entry(size)
            .or_default()
            .push(CompiledTextureLayer(TextureLayerData {
                texture: name.clone(),
                mips,
            }));
    }
    Ok(groups
        .into_iter()
        .map(|((width, height), layers)| {
            CompiledTextureArray(TextureArrayData {
                width,
                height,
                layers,
            })
        })
        .collect())
}
