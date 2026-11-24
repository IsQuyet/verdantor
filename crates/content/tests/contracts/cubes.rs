use std::{io, num::NonZeroU16, sync::Arc};

use content::{
    CompileError, CompiledContent, ContentChunk, ContentLimits, ContentRuleError, DefinitionBody,
    DefinitionChange, compile, compile_with_limits, compile_with_resources,
};
use voxel::{BlockId, ChunkData, LiquidId, NaturalId, NaturalSample, SampleRules, VoxelSample};

use super::fixtures::{
    artifact, cube, cubed, define, load, natural, pack, pixels, png, solid, surface,
};

// Cube 六面按固定方向解析，方块编号独立于自然材料和表面编号，重排与往返保持结果。
#[test]
fn cube_faces_resolve_in_fixed_order_with_distinct_id_domains() {
    let faces = [
        "base:west",
        "base:east",
        "base:bottom",
        "base:top",
        "base:north",
        "base:south",
    ];
    let mut definitions = vec![
        solid("base:paint", [1, 1], [17, 31, 47, 255]),
        natural("base:rock", None),
        cube("base:z-brick", faces),
        cube("base:a-brick", ["base:top"; 6]),
    ];
    definitions.extend(faces.map(|name| surface(name, "base:paint")));
    let source = pack("base", &[], definitions);
    let content = compile(std::slice::from_ref(&source)).unwrap();
    let brick = content.block_id("base:z-brick").unwrap();
    let compiled_cube = content.cube(brick).unwrap();
    assert_eq!(brick, BlockId(2));
    assert_eq!(
        compiled_cube.faces(),
        faces.map(|name| content.surface_id(name).unwrap())
    );
    assert_eq!(compiled_cube.period().cells.get(), 8);
    assert_eq!(compiled_cube.period().repeats.get(), 3);
    assert_eq!(content.block_name(brick).unwrap().as_str(), "base:z-brick");
    assert_eq!(content.blocks().len(), 2);
    assert_eq!(
        content
            .blocks()
            .map(|(id, name)| (id, name.as_str()))
            .collect::<Vec<_>>(),
        [(BlockId(1), "base:a-brick"), (BlockId(2), "base:z-brick")]
    );
    assert_eq!(content.natural_id("base:rock"), Some(NaturalId(1)));
    for name in ["base:paint", "base:rock", "base:top", "base:missing"] {
        assert_eq!(content.block_id(name), None);
    }
    assert_eq!(content.natural_id("base:z-brick"), None);
    for id in [BlockId(0), BlockId(3), BlockId(u16::MAX)] {
        assert_eq!(content.block_name(id), None);
        assert_eq!(content.cube(id), None);
    }
    let mut reversed = source;
    reversed.definitions.reverse();
    let reordered = compile(&[reversed]).unwrap();
    assert_eq!(reordered.id(), content.id());
    assert_eq!(
        reordered.artifact_json().unwrap(),
        content.artifact_json().unwrap()
    );
    let loaded = CompiledContent::from_artifact_json(&content.artifact_json().unwrap()).unwrap();
    assert_eq!(loaded.cube(brick), Some(compiled_cube));
    assert_eq!(
        loaded.blocks().collect::<Vec<_>>(),
        content.blocks().collect::<Vec<_>>()
    );
}

// Cube 各面缺失、非法及错类型引用均在 PNG 读取前拒绝。
#[test]
fn invalid_cube_face_references_fail_before_png_reads() {
    for index in 0..6 {
        for (target, actual) in [
            ("bad name", None),
            ("base:missing", None),
            ("base:paint", Some("texture")),
            ("base:rock", Some("natural")),
            ("base:brick", Some("cube")),
        ] {
            let mut faces = ["base:surface"; 6];
            faces[index] = target;
            let mut reads = 0;
            let error = compile_with_resources(
                &[pack(
                    "base",
                    &[],
                    vec![
                        png("base:paint", "不应读取.png"),
                        surface("base:surface", "base:paint"),
                        natural("base:rock", None),
                        cube("base:brick", faces),
                    ],
                )],
                |_, _| {
                    reads += 1;
                    Ok::<_, io::Error>(pixels(1, 1, [255; 4]))
                },
            )
            .unwrap_err();
            assert_eq!(reads, 0);
            assert!(matches!(error, CompileError::InvalidReference {
                    field: "faces", expected: "surface", actual: found, value, ..
                } if found == actual && value == target));
        }
    }
}

// Cube 独占格与合法编号检查共同约束样本和 Chunk 载荷，空自然材料的详细密度仍合法。
#[test]
fn cube_exclusivity_and_valid_ids_constrain_chunk_payloads() {
    let mut source = cubed();
    source.definitions.push(define(
        "base:water",
        DefinitionBody::Liquid {
            max_level: std::num::NonZeroU8::MIN,
        },
    ));
    let content = Arc::new(compile(&[source]).unwrap());
    let brick = content.block_id("base:brick").unwrap();
    let rock = content.natural_id("base:rock").unwrap();
    let sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };
    assert_eq!(content.validate(sample), Ok(()));
    assert!(ContentChunk::new(Arc::clone(&content), ChunkData::uniform(sample)).is_ok());
    // 外部详细密度不携带自然材料，不能把它误判为非空自然材料。
    assert_eq!(
        content.validate(VoxelSample {
            natural: NaturalSample::new(NaturalId(0), NaturalSample::SURFACE).unwrap(),
            ..sample
        }),
        Ok(())
    );
    for (invalid, expected) in [
        (
            VoxelSample {
                natural: NaturalSample::new(rock, NaturalSample::SURFACE - 1).unwrap(),
                ..sample
            },
            ContentRuleError::BlockWithNatural,
        ),
        (
            VoxelSample {
                liquid: LiquidId(1),
                ..sample
            },
            ContentRuleError::BlockWithLiquid,
        ),
        (
            VoxelSample {
                natural: NaturalSample::saturated(NaturalId(u16::MAX)),
                ..sample
            },
            ContentRuleError::UnknownNatural(NaturalId(u16::MAX)),
        ),
        (
            VoxelSample {
                block: BlockId(u16::MAX),
                ..sample
            },
            ContentRuleError::UnknownBlock(BlockId(u16::MAX)),
        ),
        (
            VoxelSample {
                liquid: LiquidId(u16::MAX),
                ..sample
            },
            ContentRuleError::UnknownLiquid(LiquidId(u16::MAX)),
        ),
    ] {
        assert_eq!(content.validate(invalid), Err(expected));
        let (_, error) =
            ContentChunk::new(Arc::clone(&content), ChunkData::uniform(invalid)).unwrap_err();
        assert_eq!(error, expected);
    }
}

// Cube 表面与周期完整参与身份，覆盖后只编译最终引用。
#[test]
fn cube_faces_and_period_affect_identity_and_overrides_use_final_references() {
    let mut source = cubed();
    source.definitions.push(surface("base:other", "base:paint"));
    let content = compile(std::slice::from_ref(&source)).unwrap();
    let mut switched = source.clone();
    let DefinitionChange::Define {
        definition: DefinitionBody::Cube { faces, .. },
        ..
    } = &mut switched.definitions[3]
    else {
        panic!("夹具应在自然材料后定义 Cube");
    };
    faces[5] = "base:other".into();
    let changed = compile(&[switched]).unwrap();
    assert_ne!(changed.id(), content.id());
    let mut rescaled = source.clone();
    let DefinitionChange::Define {
        definition: DefinitionBody::Cube { period, .. },
        ..
    } = &mut rescaled.definitions[3]
    else {
        panic!("夹具应在自然材料后定义 Cube");
    };
    period.repeats = NonZeroU16::new(2).unwrap();
    assert_ne!(compile(&[rescaled]).unwrap().id(), content.id());
    let patch = pack(
        "patch",
        &["base"],
        vec![DefinitionChange::Replace {
            id: "base:brick".into(),
            after: "base".into(),
            definition: DefinitionBody::Cube {
                faces: std::array::from_fn(|_| "base:other".to_owned()),
                period: content
                    .cube(content.block_id("base:brick").unwrap())
                    .unwrap()
                    .period(),
            },
        }],
    );
    let DefinitionChange::Define {
        definition: DefinitionBody::Cube { faces, .. },
        ..
    } = &mut source.definitions[3]
    else {
        panic!("夹具应在自然材料后定义 Cube");
    };
    faces[0] = "base:replaced-missing".into();
    let replaced = compile(&[patch, source]).unwrap();
    let cube = replaced
        .cube(replaced.block_id("base:brick").unwrap())
        .unwrap();
    assert_eq!(
        cube.faces(),
        [replaced.surface_id("base:other").unwrap(); 6]
    );
    assert_eq!(replaced.blocks().len(), 1);
}

// Cube 产物重建验证每面稳定引用、非零周期和完整数组长度，周期篡改使摘要失效。
#[test]
fn cube_artifacts_validate_face_references_period_and_array_length() {
    let content = compile(&[cubed()]).unwrap();
    let original = artifact(&content);
    for index in 0..6 {
        let mut invalid = original.clone();
        let cube = invalid["definitions"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|entry| entry["id"] == "base:brick")
            .unwrap();
        cube["definition"]["faces"][index] = "base:rock".into();
        assert!(matches!(
            load(&invalid),
            Err(CompileError::InvalidReference {
                field: "faces",
                expected: "surface",
                actual: Some("natural"),
                ..
            })
        ));
    }
    for field in ["cells", "repeats"] {
        let mut invalid = original.clone();
        let cube = invalid["definitions"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|entry| entry["id"] == "base:brick")
            .unwrap();
        cube["definition"]["period"][field] = 0.into();
        assert!(matches!(load(&invalid), Err(CompileError::Artifact(_))));
    }
    for count in [5, 7] {
        let mut invalid = original.clone();
        let cube = invalid["definitions"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|entry| entry["id"] == "base:brick")
            .unwrap();
        cube["definition"]["faces"] = serde_json::json!(vec!["base:surface"; count]);
        assert!(matches!(load(&invalid), Err(CompileError::Artifact(_))));
    }
    let mut changed = original;
    let cube = changed["definitions"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|entry| entry["id"] == "base:brick")
        .unwrap();
    cube["definition"]["period"]["repeats"] = 2.into();
    assert!(matches!(
        load(&changed),
        Err(CompileError::ArtifactHashMismatch)
    ));
}

// Cube 编译与加载均应用实际资源预算，像素载荷超额时提前拒绝。
#[test]
fn cube_compilation_and_loading_apply_resource_budgets() {
    let source = cubed();
    let content = compile(std::slice::from_ref(&source)).unwrap();
    let bytes = content.artifact_json().unwrap();
    for limits in [
        ContentLimits {
            max_definitions: 3,
            ..ContentLimits::default()
        },
        ContentLimits {
            max_compiled_bytes: 3,
            ..ContentLimits::default()
        },
    ] {
        assert!(matches!(
            compile_with_limits(std::slice::from_ref(&source), limits),
            Err(CompileError::LimitExceeded { .. })
        ));
        assert!(matches!(
            CompiledContent::from_artifact_json_with_limits(&bytes, limits),
            Err(CompileError::LimitExceeded { .. })
        ));
    }
    let mut malformed = artifact(&content);
    malformed["texture_arrays"][0]["layers"][0]["mips"][0]["rgba"] =
        serde_json::json!([255, 255, 255, 255, 255]);
    assert!(matches!(
        CompiledContent::from_artifact_json_with_limits(
            &serde_json::to_vec(&malformed).unwrap(),
            ContentLimits {
                max_compiled_bytes: 4,
                ..ContentLimits::default()
            },
        ),
        Err(CompileError::LimitExceeded {
            limit: "编译像素总字节",
            actual: 5,
            maximum: 4,
        })
    ));
}

// Cube 状态数量超过非空方块编号范围时明确拒绝。
#[test]
fn cube_state_expansion_rejects_nonempty_block_id_overflow() {
    let mut definitions = vec![
        solid("base:paint", [1, 1], [255; 4]),
        surface("base:surface", "base:paint"),
    ];
    definitions.extend(
        (0..=u16::MAX).map(|index| cube(&format!("base:cube-{index}"), ["base:surface"; 6])),
    );
    let limits = ContentLimits {
        max_definitions: definitions.len(),
        ..ContentLimits::default()
    };
    assert!(matches!(
        compile_with_limits(&[pack("base", &[], definitions)], limits),
        Err(CompileError::TooManyStates("方块"))
    ));
}
