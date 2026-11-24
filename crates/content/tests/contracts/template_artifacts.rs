use std::io;

use content::{
    CompileError, CompiledContent, ContentLimits, DefinitionBody, DefinitionChange, QuarterTurn,
    ResourcePath, TextureSource, compile, compile_with_limits, compile_with_resources,
};

use super::fixtures::{
    TURNS, definition_mut, exclusive, load, shape_box, template_source, unit_box,
};

// 源盒要求有限单格坐标、正体积和非空集合，不可信产物同样拒绝可序列化的非法盒。
#[test]
fn sources_and_artifacts_require_finite_nonempty_positive_volume_boxes() {
    let invalid = [
        vec![],
        vec![shape_box([0.0; 3], [0.0, 1.0, 1.0])],
        vec![shape_box([0.5, 0.0, 0.0], [0.25, 1.0, 1.0])],
        vec![shape_box([-0.25, 0.0, 0.0], [1.0; 3])],
        vec![shape_box([0.0; 3], [1.25, 1.0, 1.0])],
        vec![shape_box([f64::NAN, 0.0, 0.0], [1.0; 3])],
        vec![shape_box([0.0; 3], [f64::INFINITY, 1.0, 1.0])],
        vec![shape_box([f64::NEG_INFINITY, 0.0, 0.0], [1.0; 3])],
    ];
    let good = compile(&[template_source(
        vec![unit_box()],
        vec![QuarterTurn::R0],
        exclusive(),
    )])
    .unwrap();
    for boxes in invalid {
        assert!(matches!(
            compile(&[template_source(
                boxes.clone(),
                vec![QuarterTurn::R0],
                exclusive()
            )]),
            Err(CompileError::InvalidParameter { field: "boxes", .. })
        ));
        if boxes.iter().all(|value| {
            value
                .min
                .iter()
                .chain(&value.max)
                .all(|value| value.is_finite())
        }) {
            let mut artifact =
                serde_json::from_slice::<serde_json::Value>(&good.artifact_json().unwrap())
                    .unwrap();
            definition_mut(&mut artifact, "base:shape")["boxes"] =
                serde_json::to_value(boxes).unwrap();
            assert!(matches!(
                load(&artifact),
                Err(CompileError::InvalidParameter { field: "boxes", .. })
            ));
        }
    }
}

// 极薄组件在原朝向合法，旋转产生浮点塌缩时明确拒绝。
#[test]
fn rotation_rejects_floating_point_collapse_of_thin_boxes() {
    let thin = shape_box([0.0; 3], [f64::from_bits(1), 1.0, 1.0]);
    assert!(
        compile(&[template_source(
            vec![thin.clone()],
            vec![QuarterTurn::R0],
            exclusive()
        )])
        .is_ok()
    );
    assert!(matches!(
        compile(&[template_source(
            vec![thin],
            vec![QuarterTurn::R90],
            exclusive()
        )]),
        Err(CompileError::InvalidParameter { field: "boxes", .. })
    ));
}

// Template 的 Shape 与六面 Surface 引用在 PNG 读取前完成名称和类型验证。
#[test]
fn template_shape_and_face_references_validate_before_png_reads() {
    for (field, targets) in [
        (
            "shape",
            vec![
                "base:missing",
                "bad name",
                "base:rock",
                "base:west",
                "base:template",
            ],
        ),
        (
            "faces",
            vec![
                "base:missing",
                "bad name",
                "base:rock",
                "base:shape",
                "base:template",
            ],
        ),
    ] {
        for target in targets {
            for face in 0..if field == "faces" { 6 } else { 1 } {
                let mut input =
                    template_source(vec![unit_box()], vec![QuarterTurn::R0], exclusive());
                for change in &mut input.definitions {
                    if let DefinitionChange::Define { definition, .. } = change {
                        match definition {
                            DefinitionBody::Template { shape, faces, .. } => {
                                if field == "shape" {
                                    *shape = target.to_owned();
                                } else {
                                    faces[face] = target.to_owned();
                                }
                            }
                            DefinitionBody::Texture { source } => {
                                *source = TextureSource::Png {
                                    path: ResourcePath::new("must-not-read.png").unwrap(),
                                }
                            }
                            _ => {}
                        }
                    }
                }
                let mut reads = 0;
                let error = compile_with_resources(&[input], |_, _| {
                    reads += 1;
                    Err::<content::TexturePixels, _>(io::Error::other("不应读取"))
                })
                .unwrap_err();
                assert!(
                    matches!(error, CompileError::InvalidReference { field: actual, .. } if actual == field)
                );
                assert_eq!(reads, 0);
            }
        }
    }
}

// 几何源、旋转产物和临时工作集均受独立预算限制，编译与加载共享限额。
#[test]
fn geometry_sources_rotations_and_working_sets_have_independent_budgets() {
    let input = template_source(
        vec![shape_box([0.0; 3], [0.25, 0.5, 0.75])],
        TURNS.to_vec(),
        exclusive(),
    );
    let content = compile(std::slice::from_ref(&input)).unwrap();
    let bytes = content.artifact_json().unwrap();
    for limits in [
        ContentLimits {
            max_shapes: 3,
            ..ContentLimits::default()
        },
        ContentLimits {
            max_shape_boxes: 3,
            ..ContentLimits::default()
        },
        ContentLimits {
            max_shape_patches: 23,
            ..ContentLimits::default()
        },
        ContentLimits {
            max_shape_cells: 0,
            ..ContentLimits::default()
        },
    ] {
        assert!(matches!(
            compile_with_limits(std::slice::from_ref(&input), limits),
            Err(CompileError::LimitExceeded { .. })
        ));
        assert!(matches!(
            CompiledContent::from_artifact_json_with_limits(&bytes, limits),
            Err(CompileError::LimitExceeded { .. })
        ));
    }
    let limits = ContentLimits {
        max_shapes: 4,
        max_shape_boxes: 4,
        max_shape_patches: 24,
        max_shape_cells: 1,
        ..ContentLimits::default()
    };
    assert!(compile_with_limits(std::slice::from_ref(&input), limits).is_ok());
    assert!(CompiledContent::from_artifact_json_with_limits(&bytes, limits).is_ok());
    let split = template_source(
        vec![
            shape_box([0.0; 3], [0.5, 1.0, 1.0]),
            shape_box([0.5, 0.0, 0.0], [1.0; 3]),
        ],
        vec![QuarterTurn::R0],
        exclusive(),
    );
    assert!(matches!(
        compile_with_limits(
            &[split],
            ContentLimits {
                max_shape_boxes: 1,
                ..ContentLimits::default()
            }
        ),
        Err(CompileError::LimitExceeded {
            limit: "形状盒总数",
            ..
        })
    ));
    let crossing = template_source(
        vec![
            shape_box([0.0; 3], [0.75; 3]),
            shape_box([0.25; 3], [1.0; 3]),
        ],
        vec![QuarterTurn::R0],
        exclusive(),
    );
    assert!(matches!(
        compile_with_limits(
            &[crossing],
            ContentLimits {
                max_shape_cells: 26,
                ..ContentLimits::default()
            }
        ),
        Err(CompileError::LimitExceeded {
            limit: "形状分割单元数",
            actual: 27,
            ..
        })
    ));
}

// 恶意产物的几何集合在完整反序列化前受总载荷和朝向预算约束，RGBA 预算继续生效。
#[test]
fn artifact_geometry_and_rgba_payloads_are_bounded_before_allocation() {
    let content = compile(&[template_source(
        vec![unit_box()],
        vec![QuarterTurn::R0],
        exclusive(),
    )])
    .unwrap();
    let original =
        serde_json::from_slice::<serde_json::Value>(&content.artifact_json().unwrap()).unwrap();
    let mut oversized = original.clone();
    // 第二个组件故意不是盒。预算必须在完整 ShapeBox 反序列化之前失败。
    definition_mut(&mut oversized, "base:shape")["boxes"] =
        serde_json::json!([{"min":[0,0,0],"max":[1,1,1]}, "not a box"]);
    let limits = ContentLimits {
        max_shape_boxes: 1,
        ..ContentLimits::default()
    };
    assert!(matches!(
        CompiledContent::from_artifact_json_with_limits(
            &serde_json::to_vec(&oversized).unwrap(),
            limits
        ),
        Err(CompileError::LimitExceeded {
            limit: "形状盒总数",
            actual: 2,
            maximum: 1
        })
    ));
    let mut oversized = original.clone();
    definition_mut(&mut oversized, "base:template")["rotations"] =
        serde_json::json!(["r0", "r90", "r180", "r270", {"bad":1}]);
    assert!(matches!(
        load(&oversized),
        Err(CompileError::LimitExceeded {
            limit: "Template 朝向数量",
            actual: 5,
            maximum: 4
        })
    ));
    let mut oversized = original.clone();
    let duplicate = oversized["definitions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["id"] == "base:shape")
        .unwrap()
        .clone();
    oversized["definitions"]
        .as_array_mut()
        .unwrap()
        .push(duplicate);
    assert!(matches!(
        CompiledContent::from_artifact_json_with_limits(
            &serde_json::to_vec(&oversized).unwrap(),
            ContentLimits {
                max_shapes: 1,
                ..ContentLimits::default()
            }
        ),
        Err(CompileError::LimitExceeded {
            limit: "形状数量",
            actual: 2,
            maximum: 1
        })
    ));
    let mut oversized = original;
    oversized["texture_arrays"][0]["layers"][0]["mips"][0]["rgba"] =
        serde_json::json!([255, 255, 255, 255, 255]);
    assert!(matches!(
        CompiledContent::from_artifact_json_with_limits(
            &serde_json::to_vec(&oversized).unwrap(),
            ContentLimits {
                max_compiled_bytes: 4,
                ..ContentLimits::default()
            }
        ),
        Err(CompileError::LimitExceeded {
            limit: "编译像素总字节",
            actual: 5,
            maximum: 4
        })
    ));
}

// 产物校验 Shape 引用、朝向规范及共存和几何摘要，篡改均拒绝。
#[test]
fn artifacts_validate_shape_references_rotations_coexistence_and_geometry() {
    let content = compile(&[template_source(
        vec![unit_box()],
        TURNS.to_vec(),
        exclusive(),
    )])
    .unwrap();
    let original =
        serde_json::from_slice::<serde_json::Value>(&content.artifact_json().unwrap()).unwrap();
    for (field, value) in [
        ("shape", serde_json::json!("base:rock")),
        ("faces", serde_json::json!(vec!["base:shape"; 6])),
        ("rotations", serde_json::json!([])),
        ("rotations", serde_json::json!(["r0", "r0"])),
        ("rotations", serde_json::json!(["r90", "r0"])),
    ] {
        let mut artifact = original.clone();
        definition_mut(&mut artifact, "base:template")[field] = value;
        assert!(load(&artifact).is_err(), "{field}");
    }
    for (id, field, value) in [
        (
            "base:template",
            "coexistence",
            serde_json::json!({"natural":true,"liquid":true}),
        ),
        ("base:template", "rotations", serde_json::json!(["r0"])),
        (
            "base:shape",
            "boxes",
            serde_json::json!([{"min":[0,0,0],"max":[0.5,1,1]}]),
        ),
    ] {
        let mut artifact = original.clone();
        definition_mut(&mut artifact, id)[field] = value;
        assert!(
            matches!(load(&artifact), Err(CompileError::ArtifactHashMismatch)),
            "{field}"
        );
    }
}
