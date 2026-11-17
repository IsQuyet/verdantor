use std::collections::{BTreeMap, BTreeSet};

use crate::{
    ContentLimits, DefinitionBody, DefinitionChange, PackId, PackSource, SOURCE_FORMAT_VERSION,
    StableName, limits::check_usize,
};

use super::CompileError;

pub(super) struct EffectiveDefinition {
    pub(super) provider: PackId,
    pub(super) body: DefinitionBody,
}
pub(super) type EffectiveDefinitions = BTreeMap<StableName, EffectiveDefinition>;

pub(super) fn resolve(
    sources: &[PackSource],
    limits: ContentLimits,
) -> Result<EffectiveDefinitions, CompileError> {
    let packs = index_packs(sources, limits)?;
    let mut closures: BTreeMap<PackId, BTreeSet<PackId>> = BTreeMap::new();
    let mut resolved: EffectiveDefinitions = BTreeMap::new();
    while closures.len() < packs.len() {
        let next = packs.iter().find(|(id, (_, dependencies))| {
            !closures.contains_key(*id) && dependencies.iter().all(|id| closures.contains_key(id))
        });
        let Some((id, (source, dependencies))) = next else {
            return Err(CompileError::DependencyCycle(
                packs
                    .keys()
                    .filter(|id| !closures.contains_key(*id))
                    .cloned()
                    .collect(),
            ));
        };
        let mut closure = dependencies.clone();
        for dependency in dependencies {
            if let Some(ancestors) = closures.get(dependency) {
                closure.extend(ancestors.iter().cloned());
            }
        }
        for change in &source.definitions {
            let (target, body, after) = match change {
                DefinitionChange::Define { id, definition } => (id, definition, None),
                DefinitionChange::Replace {
                    id,
                    definition,
                    after,
                } => (id, definition, Some(after)),
            };
            let name = StableName::new(target.clone()).map_err(|_| CompileError::InvalidName {
                pack: id.to_string(),
                field: "definitions.id",
                value: target.clone(),
            })?;
            if let Some(after) = after {
                let expected = parse_pack(id.as_str(), "definitions.after", after)?;
                if !closure.contains(&expected) {
                    return Err(CompileError::UndeclaredOverride {
                        pack: id.clone(),
                        after: expected,
                    });
                }
                let actual = resolved.get(&name).map(|entry| entry.provider.clone());
                if actual.as_ref() != Some(&expected) {
                    return Err(CompileError::ConflictingOverride {
                        pack: id.clone(),
                        content: name,
                        expected,
                        actual,
                    });
                }
            } else if resolved.contains_key(&name) {
                return Err(CompileError::DuplicateDefinition {
                    pack: id.clone(),
                    content: name,
                });
            }
            resolved.insert(
                name,
                EffectiveDefinition {
                    provider: id.clone(),
                    body: body.clone(),
                },
            );
        }
        closures.insert(id.clone(), closure);
    }
    check_usize("有效定义数量", resolved.len(), limits.max_definitions)?;
    Ok(resolved)
}

type IndexedPacks<'a> = BTreeMap<PackId, (&'a PackSource, BTreeSet<PackId>)>;

fn index_packs(
    sources: &[PackSource],
    limits: ContentLimits,
) -> Result<IndexedPacks<'_>, CompileError> {
    let mut operations = 0_usize;
    let mut shapes = 0_usize;
    let mut boxes = 0_usize;
    let mut packs = BTreeMap::new();
    for source in sources {
        for change in &source.definitions {
            let body = match change {
                DefinitionChange::Define { definition, .. }
                | DefinitionChange::Replace { definition, .. } => definition,
            };
            match body {
                DefinitionBody::Shape { boxes: components } => {
                    shapes = super::shape::checked_add(shapes, 1)?;
                    boxes = super::shape::checked_add(boxes, components.len())?;
                    check_usize("形状数量", shapes, limits.max_shapes)?;
                    check_usize("形状盒总数", boxes, limits.max_shape_boxes)?;
                }
                DefinitionBody::Template { rotations, .. } => {
                    check_usize("Template 朝向数量", rotations.len(), 4)?;
                }
                _ => {}
            }
        }
        operations = operations
            .checked_add(source.definitions.len())
            .ok_or(CompileError::InvalidArtifact("源操作数量溢出"))?;
        check_usize("源定义操作数量", operations, limits.max_definitions)?;
        let manifest = &source.manifest;
        if manifest.format_version != SOURCE_FORMAT_VERSION {
            return Err(CompileError::UnsupportedSourceVersion {
                pack: manifest.id.clone(),
                version: manifest.format_version,
            });
        }
        let id = parse_pack(&manifest.id, "id", &manifest.id)?;
        let dependencies = manifest
            .dependencies
            .iter()
            .map(|value| parse_pack(&manifest.id, "dependencies", value))
            .collect::<Result<BTreeSet<_>, _>>()?;
        if packs.insert(id.clone(), (source, dependencies)).is_some() {
            return Err(CompileError::DuplicatePack(id));
        }
    }
    for (id, (_, dependencies)) in &packs {
        for dependency in dependencies {
            if !packs.contains_key(dependency) {
                return Err(CompileError::MissingDependency {
                    pack: id.clone(),
                    dependency: dependency.clone(),
                });
            }
        }
    }
    Ok(packs)
}

fn parse_pack(pack: &str, field: &'static str, value: &str) -> Result<PackId, CompileError> {
    PackId::new(value).map_err(|_| CompileError::InvalidName {
        pack: pack.to_owned(),
        field,
        value: value.to_owned(),
    })
}
