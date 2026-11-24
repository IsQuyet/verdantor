use content::{
    BlockState, Coexistence, CompileError, CompiledBlock, CompiledContent, DefinitionBody,
    DefinitionChange, QuarterTurn, compile,
};
use voxel::{BlockId, LiquidId, NaturalSample, SampleRules, VoxelSample};

use super::fixtures::{
    FACES, TURNS, define, exclusive, period, shape_box, state, template, template_at,
    template_source, unit_box,
};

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
            compile(&[template_source(vec![unit_box()], rotations, exclusive())]),
            Err(CompileError::InvalidParameter {
                field: "rotations",
                ..
            })
        ));
    }
    let content = compile(&[template_source(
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
    let mut input = template_source(boxes, TURNS.into_iter().rev().collect(), exclusive());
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
    let mut input = template_source(vec![unit_box()], TURNS.to_vec(), exclusive());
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
    let content = compile(&[template_source(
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
    let mut input = template_source(vec![unit_box()], TURNS.to_vec(), exclusive());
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

// 模板按声明分别判定自然材料和液体共存，自然材料与液体继续互斥。
#[test]
fn template_coexistence_flags_preserve_natural_liquid_exclusion() {
    for natural in [false, true] {
        for liquid in [false, true] {
            let content = compile(&[template_source(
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
                    Err(content::ContentRuleError::BlockWithNatural)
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
                    Err(content::ContentRuleError::BlockWithLiquid)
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
                    Err(content::ContentRuleError::NaturalWithLiquid)
                );
            }
        }
    }
}
