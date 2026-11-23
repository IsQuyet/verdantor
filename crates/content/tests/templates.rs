//! Template 状态、盒并集几何、旋转、预算与不可信产物的黑盒合同。

use std::{
    io,
    num::{NonZeroU8, NonZeroU16, NonZeroU32},
};

use content::{
    BlockState, Coexistence, CompileError, CompiledBlock, CompiledContent, ContentLimits,
    ContentRuleError, DefinitionBody, DefinitionChange, Manifest, PackSource, QuarterTurn,
    ResourcePath, SOURCE_FORMAT_VERSION, ShapeBox, ShapePatch, StableName, SurfaceParameters,
    TexturePeriod, TextureSource, compile, compile_with_limits, compile_with_resources,
};
use proptest::prelude::*;
use voxel::{BlockId, LiquidId, NaturalSample, SampleRules, VoxelSample};

const TURNS: [QuarterTurn; 4] = [
    QuarterTurn::R0,
    QuarterTurn::R90,
    QuarterTurn::R180,
    QuarterTurn::R270,
];
const FACES: [&str; 6] = [
    "base:west",
    "base:east",
    "base:bottom",
    "base:top",
    "base:north",
    "base:south",
];

fn period() -> TexturePeriod {
    TexturePeriod {
        cells: NonZeroU32::new(8).unwrap(),
        repeats: NonZeroU16::new(3).unwrap(),
    }
}
fn define(id: &str, definition: DefinitionBody) -> DefinitionChange {
    DefinitionChange::Define {
        id: id.to_owned(),
        definition,
    }
}
fn shape_box(min: [f64; 3], max: [f64; 3]) -> ShapeBox {
    ShapeBox { min, max }
}
fn unit_box() -> ShapeBox {
    shape_box([0.0; 3], [1.0; 3])
}
fn template(shape: &str, rotations: Vec<QuarterTurn>, coexistence: Coexistence) -> DefinitionBody {
    DefinitionBody::Template {
        shape: shape.to_owned(),
        faces: FACES.map(str::to_owned),
        period: period(),
        rotations,
        coexistence,
    }
}
fn source(
    boxes: Vec<ShapeBox>,
    rotations: Vec<QuarterTurn>,
    coexistence: Coexistence,
) -> PackSource {
    let parameters = SurfaceParameters::default();
    let mut definitions = vec![
        define("base:shape", DefinitionBody::Shape { boxes }),
        define(
            "base:template",
            template("base:shape", rotations, coexistence),
        ),
        define(
            "base:texture",
            DefinitionBody::Texture {
                source: TextureSource::Solid {
                    size: [1, 1],
                    color: [255; 4],
                },
            },
        ),
        define("base:rock", DefinitionBody::Natural { appearance: None }),
        define(
            "base:water",
            DefinitionBody::Liquid {
                max_level: NonZeroU8::new(1).unwrap(),
            },
        ),
    ];
    definitions.extend(FACES.map(|name| {
        define(
            name,
            DefinitionBody::Surface {
                albedo: "base:texture".to_owned(),
                tint: parameters.tint(),
                roughness: parameters.roughness(),
                metallic: parameters.metallic(),
            },
        )
    }));
    PackSource {
        manifest: Manifest {
            format_version: SOURCE_FORMAT_VERSION,
            id: "base".to_owned(),
            dependencies: vec![],
        },
        definitions,
    }
}
fn exclusive() -> Coexistence {
    Coexistence {
        natural: false,
        liquid: false,
    }
}
fn state(kind: &str, rotation: QuarterTurn) -> BlockState {
    BlockState {
        kind: StableName::new(kind).unwrap(),
        rotation,
    }
}
fn template_at(content: &CompiledContent, rotation: QuarterTurn) -> &content::CompiledTemplate {
    let id = content
        .block_state_id(&state("base:template", rotation))
        .unwrap();
    match content.block(id).unwrap() {
        CompiledBlock::Template(value) => value,
        CompiledBlock::Cube(_) => panic!("应编译为 Template"),
    }
}
fn load(value: &serde_json::Value) -> Result<CompiledContent, CompileError> {
    CompiledContent::from_artifact_json(&serde_json::to_vec(value).unwrap())
}
fn definition_mut<'a>(artifact: &'a mut serde_json::Value, id: &str) -> &'a mut serde_json::Value {
    &mut artifact["definitions"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|entry| entry["id"] == id)
        .unwrap()["definition"]
}
fn area(patch: &ShapePatch) -> f64 {
    (0..3)
        .filter(|&axis| axis != patch.axis)
        .map(|axis| patch.max[axis] - patch.min[axis])
        .product()
}

// Template 源朝向与持久状态使用明确拼写，必需字段缺失或额外字段均拒绝。
#[test]
fn template_sources_and_states_require_explicit_rotations_and_fields() {
    let body = serde_json::to_value(template("base:shape", TURNS.to_vec(), exclusive())).unwrap();
    assert_eq!(
        body["rotations"],
        serde_json::json!(["r0", "r90", "r180", "r270"])
    );
    for field in ["shape", "faces", "period", "rotations", "coexistence"] {
        let mut missing = body.clone();
        missing.as_object_mut().unwrap().remove(field);
        assert!(
            serde_json::from_value::<DefinitionBody>(missing).is_err(),
            "{field}"
        );
    }
    let mut bad = body.clone();
    bad["rotations"][0] = "north".into();
    assert!(serde_json::from_value::<DefinitionBody>(bad).is_err());
    let mut bad = body;
    bad["coexistence"]["extra"] = true.into();
    assert!(serde_json::from_value::<DefinitionBody>(bad).is_err());
    for rotation in TURNS {
        let expected = state("base:template", rotation);
        let encoded = serde_json::to_vec(&expected).unwrap();
        assert_eq!(
            serde_json::from_slice::<BlockState>(&encoded).unwrap(),
            expected
        );
    }
}

// 朝向集合非空且唯一，R0 仅在显式声明后可查询，状态查询保持类型与编号约束。
#[test]
fn rotations_are_nonempty_unique_and_r0_requires_declaration() {
    for rotations in [
        vec![],
        vec![QuarterTurn::R90, QuarterTurn::R90],
        vec![QuarterTurn::R0, QuarterTurn::R270, QuarterTurn::R0],
    ] {
        assert!(matches!(
            compile(&[source(vec![unit_box()], rotations, exclusive())]),
            Err(CompileError::InvalidParameter {
                field: "rotations",
                ..
            })
        ));
    }
    let content = compile(&[source(
        vec![unit_box()],
        vec![QuarterTurn::R90],
        exclusive(),
    )])
    .unwrap();
    assert_eq!(content.block_id("base:template"), None);
    assert_eq!(
        content.block_state_id(&state("base:template", QuarterTurn::R0)),
        None
    );
    let id = content
        .block_state_id(&state("base:template", QuarterTurn::R90))
        .unwrap();
    assert_eq!(content.block_name(id).unwrap().as_str(), "base:template");
    assert_eq!(
        content.block_state(id),
        Some(&state("base:template", QuarterTurn::R90))
    );
    assert_eq!(content.cube(id), None);
    assert_eq!(content.natural_id("base:template"), None);
    for invalid in [BlockId(0), BlockId(2), BlockId(u16::MAX)] {
        assert!(content.block(invalid).is_none());
        assert!(content.block_state(invalid).is_none());
        assert!(content.block_shape(invalid).is_none());
    }
}

// 状态按类型与固定朝向编号，几何和逐面表面同步旋转，重排与往返保持结果。
#[test]
fn template_states_use_fixed_ids_and_rotate_geometry_with_faces() {
    let boxes = vec![shape_box([0.0, 0.0, 0.0], [0.25, 0.5, 0.75])];
    let mut input = source(boxes, TURNS.into_iter().rev().collect(), exclusive());
    input.definitions.push(define(
        "base:cube",
        DefinitionBody::Cube {
            faces: FACES.map(str::to_owned),
            period: period(),
        },
    ));
    let content = compile(std::slice::from_ref(&input)).unwrap();
    let expected_boxes = [
        shape_box([0.0, 0.0, 0.0], [0.25, 0.5, 0.75]),
        shape_box([0.0, 0.0, 0.75], [0.75, 0.5, 1.0]),
        shape_box([0.75, 0.0, 0.25], [1.0, 0.5, 1.0]),
        shape_box([0.25, 0.0, 0.0], [1.0, 0.5, 0.25]),
    ];
    let face_orders = [
        [0, 1, 2, 3, 4, 5],
        [4, 5, 2, 3, 1, 0],
        [1, 0, 2, 3, 5, 4],
        [5, 4, 2, 3, 0, 1],
    ];
    for (index, rotation) in TURNS.into_iter().enumerate() {
        let id = content
            .block_state_id(&state("base:template", rotation))
            .unwrap();
        assert_eq!(usize::from(id.0), index + 2);
        assert_eq!(
            content.block_state(id),
            Some(&state("base:template", rotation))
        );
        let value = template_at(&content, rotation);
        assert_eq!(value.rotation(), rotation);
        assert_eq!(value.period(), period());
        assert_eq!(value.coexistence(), exclusive());
        assert_eq!(
            value.faces(),
            face_orders[index].map(|face| content.surface_id(FACES[face]).unwrap())
        );
        assert_eq!(
            content.shape(value.shape()).unwrap().boxes(),
            &[expected_boxes[index].clone()]
        );
        assert!(std::ptr::eq(
            content.shape(value.shape()).unwrap(),
            content.block_shape(id).unwrap()
        ));
    }
    let cube = content
        .cube(content.block_id("base:cube").unwrap())
        .unwrap();
    assert_eq!(content.shape(cube.shape()).unwrap().boxes(), &[unit_box()]);
    assert_eq!(
        content.block_state_id(&state("base:cube", QuarterTurn::R90)),
        None
    );
    assert_eq!(content.blocks().len(), 5);
    input.definitions.reverse();
    if let DefinitionChange::Define {
        definition: DefinitionBody::Template { rotations, .. },
        ..
    } = input
        .definitions
        .iter_mut()
        .find(
            |change| matches!(change, DefinitionChange::Define { id, .. } if id == "base:template"),
        )
        .unwrap()
    {
        rotations.reverse();
    }
    let reordered = compile(&[input]).unwrap();
    assert_eq!(
        content.artifact_json().unwrap(),
        reordered.artifact_json().unwrap()
    );
    let loaded = CompiledContent::from_artifact_json(&content.artifact_json().unwrap()).unwrap();
    for (id, _) in content.blocks() {
        assert_eq!(content.block_state(id), loaded.block_state(id));
        assert_eq!(content.block(id), loaded.block(id));
        assert_eq!(content.block_shape(id), loaded.block_shape(id));
    }
}

// 旋转对称与等价盒并集共享几何，同时保留独立状态、表面和共存语义。
#[test]
fn equivalent_rotations_share_geometry_and_preserve_state_semantics() {
    let mut input = source(vec![unit_box()], TURNS.to_vec(), exclusive());
    input.definitions.push(define(
        "base:cube",
        DefinitionBody::Cube {
            faces: std::array::from_fn(|_| "base:top".to_owned()),
            period: period(),
        },
    ));
    input.definitions.push(define(
        "base:other",
        template(
            "base:shape",
            vec![QuarterTurn::R180],
            Coexistence {
                natural: true,
                liquid: true,
            },
        ),
    ));
    let content = compile(&[input]).unwrap();
    let cube = content
        .cube(content.block_id("base:cube").unwrap())
        .unwrap();
    for rotation in TURNS {
        assert_eq!(template_at(&content, rotation).shape(), cube.shape());
    }
    let id = content
        .block_state_id(&state("base:other", QuarterTurn::R180))
        .unwrap();
    let CompiledBlock::Template(other) = content.block(id).unwrap() else {
        panic!("Template");
    };
    assert_eq!(other.shape(), cube.shape());
    assert_eq!(
        other.coexistence(),
        Coexistence {
            natural: true,
            liquid: true
        }
    );
    assert_ne!(other.faces(), cube.faces());
    assert_eq!(content.blocks().len(), 6);
    assert_eq!(content.block_shape(id).unwrap().surface_patches().len(), 6);
}

// 二重旋转对称仅合并等价朝向的几何，并保留四个可解释状态。
#[test]
fn twofold_symmetry_shares_equivalent_geometry_and_preserves_four_states() {
    let content = compile(&[source(
        vec![shape_box([0.25, 0.0, 0.0], [0.75, 0.5, 1.0])],
        TURNS.to_vec(),
        exclusive(),
    )])
    .unwrap();
    let ids = TURNS.map(|rotation| template_at(&content, rotation).shape());
    assert_eq!(ids[0], ids[2]);
    assert_eq!(ids[1], ids[3]);
    assert_ne!(ids[0], ids[1]);
    assert_eq!(content.blocks().len(), 4);
}

// Template 状态展开超过方块编号上限时明确拒绝。
#[test]
fn template_state_expansion_rejects_block_id_overflow() {
    let mut input = source(vec![unit_box()], TURNS.to_vec(), exclusive());
    input.definitions.retain(
        |change| !matches!(change, DefinitionChange::Define { id, .. } if id == "base:template"),
    );
    input.definitions.extend((0..16_384).map(|index| {
        define(
            &format!("base:template-{index}"),
            template("base:shape", TURNS.to_vec(), exclusive()),
        )
    }));
    assert!(matches!(
        compile(&[input]),
        Err(CompileError::TooManyStates("方块"))
    ));
}

// 重叠、相接、隐藏组件与负零归一为相同真实几何和来源稳定产物。
#[test]
fn equivalent_box_unions_and_negative_zero_share_canonical_artifacts() {
    let canonical = compile(&[source(vec![unit_box()], TURNS.to_vec(), exclusive())]).unwrap();
    for boxes in [
        vec![
            shape_box([0.0; 3], [0.75, 1.0, 1.0]),
            shape_box([0.25, 0.0, 0.0], [1.0; 3]),
        ],
        vec![
            shape_box([0.0; 3], [0.5, 1.0, 1.0]),
            shape_box([0.5, 0.0, 0.0], [1.0; 3]),
        ],
        vec![unit_box(), shape_box([0.125; 3], [0.875; 3]), unit_box()],
        vec![shape_box([-0.0; 3], [1.0; 3])],
    ] {
        let content = compile(&[source(boxes, TURNS.to_vec(), exclusive())]).unwrap();
        assert_eq!(content.id(), canonical.id());
        assert_eq!(
            content.artifact_json().unwrap(),
            canonical.artifact_json().unwrap()
        );
        assert_eq!(
            template_at(&content, QuarterTurn::R0).shape(),
            template_at(&canonical, QuarterTurn::R0).shape()
        );
    }
    let base = source(vec![unit_box()], TURNS.to_vec(), exclusive());
    let replacement = PackSource {
        manifest: Manifest {
            format_version: SOURCE_FORMAT_VERSION,
            id: "override".to_owned(),
            dependencies: vec!["base".to_owned()],
        },
        definitions: vec![DefinitionChange::Replace {
            id: "base:shape".to_owned(),
            after: "base".to_owned(),
            definition: DefinitionBody::Shape {
                boxes: vec![unit_box(), shape_box([0.25; 3], [0.75; 3])],
            },
        }],
    };
    assert_eq!(
        compile(&[replacement, base])
            .unwrap()
            .artifact_json()
            .unwrap(),
        canonical.artifact_json().unwrap()
    );
}

// 重叠盒仅暴露并集边界，表面面积、台阶位置和总体积保持精确。
#[test]
#[expect(
    clippy::float_cmp,
    reason = "坐标、面积与体积均为精确二进制有理数，必须严格检验并集边界而非容差接近"
)]
fn overlapping_boxes_expose_only_union_boundary_patches() {
    let content = compile(&[source(
        vec![
            shape_box([0.0; 3], [0.75, 0.5, 1.0]),
            shape_box([0.25, 0.0, 0.0], [1.0, 1.0, 1.0]),
        ],
        vec![QuarterTurn::R0],
        exclusive(),
    )])
    .unwrap();
    let shape = content
        .block_shape(content.block_id("base:template").unwrap())
        .unwrap();
    assert_eq!(shape.surface_patches().iter().map(area).sum::<f64>(), 5.75);
    assert!(
        !shape
            .surface_patches()
            .iter()
            .any(|patch| patch.axis == 0 && patch.min[0] == 0.75)
    );
    let step = shape
        .surface_patches()
        .iter()
        .find(|patch| patch.axis == 0 && !patch.positive && patch.min[0] == 0.25)
        .unwrap();
    assert_eq!(step.min, [0.25, 0.5, 0.0]);
    assert_eq!(step.max, [0.25, 1.0, 1.0]);
    let volume = shape
        .boxes()
        .iter()
        .map(|value| {
            (0..3)
                .map(|axis| value.max[axis] - value.min[axis])
                .product::<f64>()
        })
        .sum::<f64>();
    assert_eq!(volume, 0.875);
}

// 门框开口保留内壁与空洞，前后表面均保持开口边界。
#[test]
#[expect(
    clippy::float_cmp,
    reason = "门框端点与面积均可精确表示，严格比较才能发现错误填孔或内壁位置变化"
)]
fn doorway_openings_preserve_inner_walls_and_uncovered_holes() {
    let content = compile(&[source(
        vec![
            shape_box([0.0, 0.0, 0.0], [0.25, 1.0, 0.25]),
            shape_box([0.75, 0.0, 0.0], [1.0, 1.0, 0.25]),
            shape_box([0.0, 0.75, 0.0], [1.0, 1.0, 0.25]),
        ],
        TURNS.to_vec(),
        Coexistence {
            natural: true,
            liquid: true,
        },
    )])
    .unwrap();
    let shape = content
        .block_shape(content.block_id("base:template").unwrap())
        .unwrap();
    let center = [0.5, 0.5, 0.125];
    assert!(!contains(shape.boxes(), center));
    for positive in [false, true] {
        let front = shape
            .surface_patches()
            .iter()
            .filter(|patch| patch.axis == 2 && patch.positive == positive);
        assert_eq!(front.clone().map(area).sum::<f64>(), 0.625);
        assert!(front.into_iter().all(|patch| !(patch.min[0] < 0.5
            && patch.max[0] > 0.5
            && patch.min[1] < 0.5
            && patch.max[1] > 0.5)));
    }
    assert!(
        shape
            .surface_patches()
            .iter()
            .any(|patch| patch.axis == 0 && patch.positive && patch.min[0] == 0.25)
    );
    assert!(
        shape
            .surface_patches()
            .iter()
            .any(|patch| patch.axis == 0 && !patch.positive && patch.min[0] == 0.75)
    );
    assert!(
        shape
            .surface_patches()
            .iter()
            .any(|patch| patch.axis == 1 && !patch.positive && patch.min[1] == 0.75)
    );
}

// 模板按声明分别判定自然材料和液体共存，自然材料与液体继续互斥。
#[test]
fn template_coexistence_flags_preserve_natural_liquid_exclusion() {
    for natural in [false, true] {
        for liquid in [false, true] {
            let content = compile(&[source(
                vec![unit_box()],
                vec![QuarterTurn::R0],
                Coexistence { natural, liquid },
            )])
            .unwrap();
            let block = content.block_id("base:template").unwrap();
            let rock = NaturalSample::saturated(content.natural_id("base:rock").unwrap());
            let sample = VoxelSample {
                block,
                ..VoxelSample::AIR
            };
            assert_eq!(content.validate(sample), Ok(()));
            assert_eq!(
                content.validate(VoxelSample {
                    natural: rock,
                    ..sample
                }),
                if natural {
                    Ok(())
                } else {
                    Err(ContentRuleError::BlockWithNatural)
                }
            );
            assert_eq!(
                content.validate(VoxelSample {
                    liquid: LiquidId(1),
                    ..sample
                }),
                if liquid {
                    Ok(())
                } else {
                    Err(ContentRuleError::BlockWithLiquid)
                }
            );
            assert!(
                content
                    .validate(VoxelSample {
                        natural: rock,
                        liquid: LiquidId(1),
                        ..sample
                    })
                    .is_err()
            );
            if natural && liquid {
                assert_eq!(
                    content.validate(VoxelSample {
                        natural: rock,
                        liquid: LiquidId(1),
                        ..sample
                    }),
                    Err(ContentRuleError::NaturalWithLiquid)
                );
            }
        }
    }
}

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
    let good = compile(&[source(vec![unit_box()], vec![QuarterTurn::R0], exclusive())]).unwrap();
    for boxes in invalid {
        assert!(matches!(
            compile(&[source(boxes.clone(), vec![QuarterTurn::R0], exclusive())]),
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
        compile(&[source(
            vec![thin.clone()],
            vec![QuarterTurn::R0],
            exclusive()
        )])
        .is_ok()
    );
    assert!(matches!(
        compile(&[source(vec![thin], vec![QuarterTurn::R90], exclusive())]),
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
                let mut input = source(vec![unit_box()], vec![QuarterTurn::R0], exclusive());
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
    let input = source(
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
    let split = source(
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
    let crossing = source(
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
    let content = compile(&[source(vec![unit_box()], vec![QuarterTurn::R0], exclusive())]).unwrap();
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
    let content = compile(&[source(vec![unit_box()], TURNS.to_vec(), exclusive())]).unwrap();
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

fn contains(boxes: &[ShapeBox], point: [f64; 3]) -> bool {
    boxes.iter().any(|value| {
        (0..3).all(|axis| point[axis] >= value.min[axis] && point[axis] <= value.max[axis])
    })
}
#[expect(
    clippy::float_cmp,
    reason = "这里检查离散参考面与编译 patch 是否位于同一精确坐标平面，不是近似数值计算"
)]
fn covers(patch: &ShapePatch, axis: usize, positive: bool, point: [f64; 3]) -> bool {
    patch.axis == axis
        && patch.positive == positive
        && patch.min[axis] == point[axis]
        && (0..3)
            .filter(|&i| i != axis)
            .all(|i| patch.min[i] < point[i] && point[i] < patch.max[i])
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(96))]
    // 盒并集碰撞体和外露 patch 精确匹配独立离散参考模型，等价细分、旋转、重排与产物往返保持结果。
    #[test]
    fn box_union_collision_and_boundary_patches_match_discrete_reference(
        raw in prop::collection::vec(([0_u8..4, 0_u8..4, 0_u8..4], [1_u8..5, 1_u8..5, 1_u8..5]), 1..9)
    ) {
        let boxes = raw.into_iter().map(|(a,b)| shape_box(
            std::array::from_fn(|axis| f64::from(a[axis].min(b[axis]-1)) / 4.0),
            std::array::from_fn(|axis| f64::from((a[axis]+1).max(b[axis])) / 4.0),
        )).collect::<Vec<_>>();
        let content = compile(&[source(boxes.clone(), vec![QuarterTurn::R0], exclusive())]).unwrap();
        let shape = content.block_shape(content.block_id("base:template").unwrap()).unwrap();
        for x in 0..4 { for y in 0..4 { for z in 0..4 {
            let point = [x,y,z].map(|i| (f64::from(i)+0.5)/4.0);
            prop_assert_eq!(contains(&boxes, point), contains(shape.boxes(), point));
        } } }
        for axis in 0..3 {
            let tangents = match axis { 0 => [1,2], 1 => [0,2], _ => [0,1] };
            for plane in 0..=4 { for u in 0..4 { for v in 0..4 {
                let mut point = [0.0;3];
                point[axis] = f64::from(plane)/4.0;
                point[tangents[0]] = (f64::from(u)+0.5)/4.0;
                point[tangents[1]] = (f64::from(v)+0.5)/4.0;
                let mut low = point;
                let mut high = point;
                low[axis] -= 0.125;
                high[axis] += 0.125;
                let low = contains(&boxes, low);
                let high = contains(&boxes, high);
                for positive in [false,true] {
                    let expected = if positive { low && !high } else { high && !low };
                    let actual = shape.surface_patches().iter().filter(|patch| covers(patch, axis, positive, point)).count();
                    prop_assert_eq!(actual, usize::from(expected));
                }
            } } }
        }
        for (i,a) in shape.boxes().iter().enumerate() {
            for b in &shape.boxes()[i+1..] {
                prop_assert!(!(0..3).all(|axis| a.min[axis] < b.max[axis] && b.min[axis] < a.max[axis]));
            }
        }
        let mut subdivided = Vec::new();
        for value in &boxes {
            let midpoint = f64::midpoint(value.min[0], value.max[0]);
            let mut low = value.clone();
            let mut high = value.clone();
            low.max[0] = midpoint;
            high.min[0] = midpoint;
            subdivided.extend([low, high]);
        }
        let subdivided = compile(&[source(subdivided, vec![QuarterTurn::R0], exclusive())]).unwrap();
        prop_assert_eq!(content.id(), subdivided.id());
        let rotated = compile(&[source(boxes.clone(), TURNS.to_vec(), exclusive())]).unwrap();
        for rotation in TURNS {
            let geometry = rotated.shape(template_at(&rotated, rotation).shape()).unwrap();
            for x in 0..4 { for y in 0..4 { for z in 0..4 {
                let point = [x,y,z].map(|i| (f64::from(i)+0.5)/4.0);
                let [x,y,z] = point;
                let inverse = match rotation {
                    QuarterTurn::R0 => [x,y,z],
                    QuarterTurn::R90 => [1.0-z,y,x],
                    QuarterTurn::R180 => [1.0-x,y,1.0-z],
                    QuarterTurn::R270 => [z,y,1.0-x],
                };
                prop_assert_eq!(contains(&boxes, inverse), contains(geometry.boxes(), point));
            } } }
        }
        let mut reversed = boxes.clone();
        reversed.reverse();
        reversed.extend(boxes);
        let equivalent = compile(&[source(reversed, vec![QuarterTurn::R0], exclusive())]).unwrap();
        prop_assert_eq!(content.id(), equivalent.id());
        let loaded = CompiledContent::from_artifact_json(&content.artifact_json().unwrap()).unwrap();
        prop_assert_eq!(content.block_shape(content.block_id("base:template").unwrap()), loaded.block_shape(loaded.block_id("base:template").unwrap()));
    }
}
