//! 内容编译的确定性、诊断、产物校验和解释上下文黑盒验证。

use std::{num::NonZeroU8, sync::Arc};

use content::{
    CompileError, CompiledContent, ContentChunk, ContentRuleError, DefinitionBody,
    DefinitionChange, LiquidForm, LiquidState, Manifest, PackSource, SOURCE_FORMAT_VERSION,
    StableName, compile, definitions_schema, manifest_schema,
};
use proptest::prelude::*;
use voxel::{BlockId, ChunkData, LiquidId, NaturalId, NaturalSample, SampleRules, VoxelSample};

fn pack(id: &str, dependencies: &[&str], definitions: Vec<DefinitionChange>) -> PackSource {
    PackSource {
        manifest: Manifest {
            format_version: SOURCE_FORMAT_VERSION,
            id: id.to_owned(),
            dependencies: dependencies
                .iter()
                .map(|value| (*value).to_owned())
                .collect(),
        },
        definitions,
    }
}
fn natural(id: &str) -> DefinitionChange {
    DefinitionChange::Define {
        id: id.to_owned(),
        definition: DefinitionBody::Natural { appearance: None },
    }
}
fn water(max_level: u8) -> DefinitionBody {
    DefinitionBody::Liquid {
        max_level: NonZeroU8::new(max_level).unwrap(),
    }
}
fn base() -> PackSource {
    pack(
        "base",
        &[],
        vec![
            natural("base:rock"),
            natural("base:soil"),
            DefinitionChange::Define {
                id: "base:water".to_owned(),
                definition: water(8),
            },
        ],
    )
}
fn replacement(id: &str, after: &str, max_level: u8) -> PackSource {
    pack(
        id,
        &[after],
        vec![DefinitionChange::Replace {
            id: "base:water".to_owned(),
            after: after.to_owned(),
            definition: water(max_level),
        }],
    )
}

// 包与定义排列保持内容身份、规范产物和自然材料编号一致。
#[test]
fn pack_and_definition_order_preserve_identity_and_artifact() {
    let a = pack("a", &[], vec![natural("a:rock"), natural("a:soil")]);
    let b = base();
    let c = replacement("override", "base", 4);
    let expected = compile(&[a.clone(), b.clone(), c.clone()]).unwrap();
    for order in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let mut packs = [a.clone(), b.clone(), c.clone()];
        for pack in &mut packs {
            pack.definitions.reverse();
        }
        let input = order.map(|index| packs[index].clone());
        let compiled = compile(&input).unwrap();
        assert_eq!(compiled.id(), expected.id());
        assert_eq!(
            compiled.artifact_json().unwrap(),
            expected.artifact_json().unwrap()
        );
        assert_eq!(compiled.natural_id("a:rock"), expected.natural_id("a:rock"));
    }
}

// 液体状态按类型与固定属性顺序展开，编号零保留为空。
#[test]
fn liquid_states_expand_in_fixed_order_and_reserve_zero() {
    let compiled = compile(&[base()]).unwrap();
    let name = StableName::new("base:water").unwrap();
    assert_eq!(compiled.natural_name(NaturalId(0)), None);
    assert_eq!(compiled.liquid_state(LiquidId(0)), None);
    assert_eq!(compiled.liquid_state(LiquidId(18)), None);
    let forms = std::iter::once(LiquidForm::Source)
        .chain((1..=8).map(|level| LiquidForm::Flowing(NonZeroU8::new(level).unwrap())))
        .chain((1..=8).map(|level| LiquidForm::Finite(NonZeroU8::new(level).unwrap())));
    for (id, form) in (1_u16..).zip(forms) {
        let state = LiquidState {
            kind: name.clone(),
            form,
        };
        assert_eq!(compiled.liquid_id(&state), Some(LiquidId(id)));
        assert_eq!(compiled.liquid_state(LiquidId(id)), Some(&state));
    }
}

// 显式覆盖链产生最终定义，竞争覆盖在不同输入顺序下均拒绝。
#[test]
fn explicit_override_chains_resolve_and_competing_overrides_fail() {
    let expected = compile(&[
        base(),
        replacement("first", "base", 4),
        replacement("second", "first", 2),
    ])
    .unwrap();
    let expected_state = LiquidState {
        kind: StableName::new("base:water").unwrap(),
        form: LiquidForm::Finite(NonZeroU8::new(2).unwrap()),
    };
    assert!(expected.liquid_id(&expected_state).is_some());
    assert_eq!(expected.liquid_state(LiquidId(6)), None);
    for inputs in [
        vec![
            base(),
            replacement("a", "base", 4),
            replacement("b", "base", 2),
        ],
        vec![
            replacement("b", "base", 2),
            replacement("a", "base", 4),
            base(),
        ],
    ] {
        assert!(matches!(
            compile(&inputs),
            Err(CompileError::ConflictingOverride { .. })
        ));
    }
}

// 缺失或循环依赖、重复包和定义、未声明或缺失目标的覆盖均明确拒绝。
#[test]
fn invalid_dependencies_duplicates_and_undeclared_overrides_are_rejected() {
    assert!(matches!(
        compile(&[base(), base()]),
        Err(CompileError::DuplicatePack(_))
    ));
    assert!(matches!(
        compile(&[pack("a", &["missing"], vec![])]),
        Err(CompileError::MissingDependency { .. })
    ));
    assert!(matches!(
        compile(&[pack("a", &["b"], vec![]), pack("b", &["a"], vec![])]),
        Err(CompileError::DependencyCycle(_))
    ));
    assert!(matches!(
        compile(&[base(), pack("a", &["base"], vec![natural("base:rock")])]),
        Err(CompileError::DuplicateDefinition { .. })
    ));
    let mut undeclared = replacement("a", "base", 4);
    undeclared.manifest.dependencies.clear();
    assert!(matches!(
        compile(&[base(), undeclared]),
        Err(CompileError::UndeclaredOverride { .. })
    ));
    let missing_target = pack(
        "a",
        &["base"],
        vec![DefinitionChange::Replace {
            id: "base:missing".to_owned(),
            after: "base".to_owned(),
            definition: DefinitionBody::Natural { appearance: None },
        }],
    );
    assert!(matches!(
        compile(&[base(), missing_target]),
        Err(CompileError::ConflictingOverride { actual: None, .. })
    ));
}

// 产物往返保留内容身份，加载时校验摘要、版本和重复定义。
#[test]
fn artifact_loading_validates_digest_version_and_duplicates() {
    let compiled = compile(&[base()]).unwrap();
    let bytes = compiled.artifact_json().unwrap();
    let loaded = CompiledContent::from_artifact_json(&bytes).unwrap();
    assert_eq!(loaded.id(), compiled.id());
    assert_eq!(loaded.artifact_json().unwrap(), bytes);
    let mut artifact: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    artifact["definitions"][0]["id"] = "base:renamed".into();
    assert!(matches!(
        CompiledContent::from_artifact_json(&serde_json::to_vec(&artifact).unwrap()),
        Err(CompileError::ArtifactHashMismatch)
    ));
    let mut artifact: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    artifact["format_version"] = 999.into();
    assert!(matches!(
        CompiledContent::from_artifact_json(&serde_json::to_vec(&artifact).unwrap()),
        Err(CompileError::UnsupportedArtifactVersion(999))
    ));
    let mut artifact: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let duplicate = artifact["definitions"][0].clone();
    artifact["definitions"]
        .as_array_mut()
        .unwrap()
        .push(duplicate);
    assert!(matches!(
        CompiledContent::from_artifact_json(&serde_json::to_vec(&artifact).unwrap()),
        Err(CompileError::DuplicateArtifactDefinition(_))
    ));
}

// 绑定的旧快照保留原内容解释，共存检查拒绝自然材料含水及未知方块、液体编号。
#[test]
fn bound_chunks_retain_old_content_and_validate_sample_coexistence() {
    let old = Arc::new(compile(&[base()]).unwrap());
    let rock = old.natural_id("base:rock").unwrap();
    let data = ChunkData::uniform(VoxelSample {
        natural: NaturalSample::saturated(rock),
        ..VoxelSample::AIR
    });
    let bound = ContentChunk::new(Arc::clone(&old), data).unwrap();
    let current = compile(&[base(), pack("additional", &[], vec![natural("base:a")])]).unwrap();
    assert_ne!(old.id(), current.id());
    assert_ne!(old.natural_id("base:rock"), current.natural_id("base:rock"));
    let sample = bound.data().uniform_value().unwrap();
    assert_eq!(
        bound
            .content()
            .natural_name(sample.natural.material())
            .unwrap()
            .as_str(),
        "base:rock"
    );
    assert!(Arc::ptr_eq(bound.content(), &old));
    assert_eq!(
        old.validate(VoxelSample {
            liquid: LiquidId(1),
            ..sample
        }),
        Err(ContentRuleError::NaturalWithLiquid)
    );
    assert_eq!(
        old.validate(VoxelSample {
            block: BlockId(1),
            ..VoxelSample::AIR
        }),
        Err(ContentRuleError::UnknownBlock(BlockId(1)))
    );
    assert_eq!(
        old.validate(VoxelSample {
            liquid: LiquidId(u16::MAX),
            ..VoxelSample::AIR
        }),
        Err(ContentRuleError::UnknownLiquid(LiquidId(u16::MAX)))
    );
}

// 源解析与 Schema 来自同一声明，未知操作、非法液位和额外字段均拒绝。
#[test]
fn source_parsing_and_schema_share_declarations_and_reject_unknown_fields() {
    let manifest = r#"{"format_version":4,"id":"base","dependencies":[]}"#;
    let definitions = r#"[{"operation":"define","id":"base:water","definition":{"kind":"liquid","max_level":8}}]"#;
    assert!(PackSource::parse(manifest, definitions).is_ok());
    for invalid in [
        r#"[{"operation":"patch","id":"base:water"}]"#,
        r#"[{"operation":"define","id":"base:water","definition":{"kind":"liquid","max_level":0}}]"#,
        r#"[{"operation":"define","id":"base:water","definition":{"kind":"natural","extra":1}}]"#,
    ] {
        assert!(PackSource::parse(manifest, invalid).is_err());
    }
    let manifest_schema = serde_json::to_value(manifest_schema()).unwrap();
    let definitions_schema = serde_json::to_value(definitions_schema()).unwrap();
    assert_eq!(manifest_schema["additionalProperties"], false);
    assert!(manifest_schema["properties"]["id"].is_object());
    assert_eq!(definitions_schema["type"], "array");
}

// 液体状态展开超过非空编号范围时明确拒绝。
#[test]
fn liquid_state_expansion_rejects_nonempty_id_overflow() {
    let definitions = (0..129)
        .map(|index| DefinitionChange::Define {
            id: format!("base:liquid-{index}"),
            definition: water(255),
        })
        .collect();
    assert!(matches!(
        compile(&[pack("base", &[], definitions)]),
        Err(CompileError::TooManyStates("液体"))
    ));
}

proptest! {
    // 输入顺序和定义排列保持规范身份与产物一致。
    #[test]
    fn input_permutations_preserve_canonical_identity(reverse_packs in any::<bool>(), rotation in 0_usize..3, reverse_definitions in any::<bool>()) {
        let mut inputs = vec![base(), pack("extra", &[], vec![natural("extra:a"), natural("extra:b")]), replacement("replace", "base", 4)];
        let expected = compile(&inputs).unwrap();
        if reverse_packs { inputs.reverse(); }
        inputs.rotate_left(rotation);
        if reverse_definitions { for pack in &mut inputs { pack.definitions.reverse(); } }
        let actual = compile(&inputs).unwrap();
        prop_assert_eq!(actual.id(), expected.id());
        prop_assert_eq!(actual.artifact_json().unwrap(), expected.artifact_json().unwrap());
    }
}
