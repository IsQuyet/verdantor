use std::sync::Arc;

use content::{
    CompileError, CompiledContent, ContentChunk, DefinitionBody, DefinitionChange, PackSource,
    SurfaceParameters, TextureSource, TransitionMode, compile,
};
use voxel::{ChunkData, NaturalId, NaturalSample, VoxelSample};

use super::fixtures::{
    appearance, define, natural, pack, painted, solid, surface, texture_mips, transition,
};

// 材料、资源和数组目录独立于包与定义输入顺序。
#[test]
fn material_resource_and_array_order_is_input_order_independent() {
    let left = painted([2, 2]);
    let right = pack(
        "extra",
        &[],
        vec![
            solid("extra:z", [3, 5], [7, 11, 13, 255]),
            solid("extra:a", [2, 2], [17, 19, 23, 255]),
            surface("extra:surface", "extra:z"),
            natural("extra:soil", Some("extra:surface")),
            transition(
                "extra:edge",
                ["extra:soil", "base:rock"],
                TransitionMode::Hard,
            ),
        ],
    );
    let expected = compile(&[left.clone(), right.clone()]).unwrap();
    let mut reversed = [right, left];
    for input in &mut reversed {
        input.definitions.reverse();
    }
    let actual = compile(&reversed).unwrap();
    assert_eq!(actual.id(), expected.id());
    assert_eq!(
        actual.artifact_json().unwrap(),
        expected.artifact_json().unwrap()
    );
    assert_eq!(
        actual.transitions().collect::<Vec<_>>(),
        expected.transitions().collect::<Vec<_>>()
    );
}

// 纹理按真实尺寸分数组，类型化映射分别连接自然材料、表面、纹理与层位置，往返保持一致。
#[test]
fn textures_group_by_dimensions_and_use_typed_resource_mappings() {
    let content = compile(&[pack(
        "base",
        &[],
        vec![
            solid("base:z", [1, 2], [1, 2, 3, 255]),
            solid("base:b", [3, 5], [4, 5, 6, 255]),
            solid("base:a", [3, 5], [7, 8, 9, 255]),
            surface("base:surface", "base:b"),
            natural("base:rock", Some("base:surface")),
        ],
    )])
    .unwrap();
    assert_eq!(
        content
            .texture_arrays()
            .iter()
            .map(|array| (array.width(), array.height(), array.layers().len()))
            .collect::<Vec<_>>(),
        [(1, 2, 1), (3, 5, 2)]
    );
    let b = content
        .texture(content.texture_id("base:b").unwrap())
        .unwrap();
    let a = content
        .texture(content.texture_id("base:a").unwrap())
        .unwrap();
    assert_eq!(
        (a.array().index(), a.layer(), b.array().index(), b.layer()),
        (1, 0, 1, 1)
    );
    let natural = content.natural_id("base:rock").unwrap();
    let appearance = content.natural_appearance(natural).unwrap();
    assert_eq!(
        appearance.sides(),
        content.surface_id("base:surface").unwrap()
    );
    assert_eq!(
        content.surface(appearance.sides()).unwrap().albedo(),
        content.texture_id("base:b").unwrap()
    );
    assert_eq!(content.surfaces().len(), 1);
    assert_eq!(content.textures().len(), 3);
    assert_eq!(
        content
            .natural_materials()
            .map(|(id, name)| (id, name.as_str()))
            .collect::<Vec<_>>(),
        [(natural, "base:rock")]
    );
    assert!(content.natural_id("base:a").is_none());
    assert!(content.surface_id("base:a").is_none());
    assert!(content.texture_id("base:rock").is_none());
    let loaded = CompiledContent::from_artifact_json(&content.artifact_json().unwrap()).unwrap();
    assert_eq!(loaded.texture_arrays(), content.texture_arrays());
    assert_eq!(
        loaded
            .textures()
            .map(|(id, texture)| (id.index(), texture.array().index(), texture.layer()))
            .collect::<Vec<_>>(),
        content
            .textures()
            .map(|(id, texture)| (id.index(), texture.array().index(), texture.layer()))
            .collect::<Vec<_>>()
    );
}

// 表面默认来自权威参数，可选顶底覆盖保留自然状态编号并正确解析表面参数。
#[test]
fn surface_defaults_and_face_overrides_preserve_natural_state_ids() {
    let source = PackSource::parse(r#"{"format_version":4,"id":"base","dependencies":[]}"#, r#"[
        {"operation":"define","id":"base:paint","definition":{"kind":"texture","source":{"kind":"solid","size":[1,1],"color":[1,2,3,255]}}},
        {"operation":"define","id":"base:surface","definition":{"kind":"surface","albedo":"base:paint"}},
        {"operation":"define","id":"base:top","definition":{"kind":"surface","albedo":"base:paint","tint":[0.5,0.25,1.0],"roughness":0.5,"metallic":0.25}},
        {"operation":"define","id":"base:rock","definition":{"kind":"natural","appearance":{"sides":"base:surface","top":"base:top","period":{"cells":32,"repeats":3},"projection_sharpness":4.0}}}
    ]"#).unwrap();
    let content = compile(&[source]).unwrap();
    let rock = content.natural_id("base:rock").unwrap();
    let appearance = content.natural_appearance(rock).unwrap();
    assert_eq!(rock, NaturalId(1));
    assert_eq!(appearance.top(), content.surface_id("base:top").unwrap());
    assert_eq!(appearance.bottom(), appearance.sides());
    assert_eq!(appearance.period().repeats.get(), 3);
    assert_eq!(
        content.surface(appearance.sides()).unwrap().parameters(),
        SurfaceParameters::default()
    );
    let top = content.surface(appearance.top()).unwrap().parameters();
    assert_eq!(
        top.tint().map(f32::to_bits),
        [0.5_f32, 0.25, 1.0].map(f32::to_bits)
    );
    assert_eq!(top.roughness().to_bits(), 0.5_f32.to_bits());
    assert_eq!(top.metallic().to_bits(), 0.25_f32.to_bits());
}

// 无序过渡对规范化，重复策略在不同列表顺序下均拒绝。
#[test]
fn transition_pairs_are_canonical_and_duplicate_policies_are_rejected() {
    let definitions = vec![
        natural("base:a", None),
        natural("base:b", None),
        natural("base:c", None),
        transition("base:edge", ["base:b", "base:a"], TransitionMode::Hard),
    ];
    let content = compile(&[pack("base", &[], definitions.clone())]).unwrap();
    let a = content.natural_id("base:a").unwrap();
    let b = content.natural_id("base:b").unwrap();
    let c = content.natural_id("base:c").unwrap();
    assert_eq!(content.transition_mode(a, b), Some(TransitionMode::Hard));
    assert_eq!(content.transition_mode(b, a), Some(TransitionMode::Hard));
    assert_eq!(content.transition_mode(a, c), Some(TransitionMode::Smooth));
    assert_eq!(content.transition_mode(a, a), Some(TransitionMode::Smooth));
    assert_eq!(content.transition_mode(a, NaturalId(0)), None);
    assert_eq!(
        content.transitions().collect::<Vec<_>>(),
        [(a, b, TransitionMode::Hard)]
    );
    for mode in [TransitionMode::Hard, TransitionMode::Smooth] {
        let mut duplicate = definitions.clone();
        duplicate.push(transition("base:competing", ["base:a", "base:b"], mode));
        for reverse in [false, true] {
            let mut input = duplicate.clone();
            if reverse {
                input.reverse();
            }
            assert!(matches!(
                compile(&[pack("base", &[], input)]),
                Err(CompileError::DuplicateTransition { .. })
            ));
        }
    }
}

// 新快照的编号和像素变化后，旧快照仍保留原编号解释、像素及 Arc 资源。
#[test]
fn old_snapshots_retain_original_ids_pixels_and_arc_resources() {
    let old = Arc::new(compile(&[painted([1, 1])]).unwrap());
    let rock = old.natural_id("base:rock").unwrap();
    let bound = ContentChunk::new(
        Arc::clone(&old),
        ChunkData::uniform(VoxelSample {
            natural: NaturalSample::saturated(rock),
            ..VoxelSample::AIR
        }),
    )
    .unwrap();
    let replacement = pack(
        "patch",
        &["base"],
        vec![
            DefinitionChange::Replace {
                id: "base:paint".into(),
                after: "base".into(),
                definition: DefinitionBody::Texture {
                    source: TextureSource::Solid {
                        size: [1, 1],
                        color: [255; 4],
                    },
                },
            },
            natural("base:a", None),
        ],
    );
    let new = compile(&[painted([1, 1]), replacement]).unwrap();
    assert_ne!(new.id(), old.id());
    assert_ne!(new.natural_id("base:rock"), Some(rock));
    assert_eq!(
        bound.content().natural_name(rock).unwrap().as_str(),
        "base:rock"
    );
    assert_eq!(
        texture_mips(bound.content(), "base:paint")[0].rgba(),
        &[32, 64, 128, 255]
    );
    assert_eq!(texture_mips(&new, "base:paint")[0].rgba(), &[255; 4]);
    assert!(Arc::ptr_eq(bound.content(), &old));
}

// 无外观自然定义仍可产生合法世界载荷，并保持图形资源目录为空。
#[test]
fn natural_definitions_without_appearance_need_no_graphics_placeholders() {
    let content =
        Arc::new(compile(&[pack("base", &[], vec![natural("base:rock", None)])]).unwrap());
    let rock = content.natural_id("base:rock").unwrap();
    assert!(content.natural_appearance(rock).is_none());
    assert!(content.texture_arrays().is_empty());
    assert_eq!(content.textures().len(), 0);
    assert_eq!(content.surfaces().len(), 0);
    let bound = ContentChunk::new(
        Arc::clone(&content),
        ChunkData::uniform(VoxelSample {
            natural: NaturalSample::saturated(rock),
            ..VoxelSample::AIR
        }),
    )
    .unwrap();
    assert!(Arc::ptr_eq(bound.content(), &content));
    let loaded = CompiledContent::from_artifact_json(&content.artifact_json().unwrap()).unwrap();
    assert!(
        loaded
            .natural_appearance(loaded.natural_id("base:rock").unwrap())
            .is_none()
    );
}

// 超过八种材料时仍完整编译全部资源和表面，并保留每层像素。
#[test]
fn all_material_resources_compile_beyond_eight_materials() {
    let mut definitions = Vec::new();
    for index in 0_u8..12 {
        let texture = format!("base:paint-{index:02}");
        let material = format!("base:material-{index:02}");
        let face = format!("base:surface-{index:02}");
        definitions.push(solid(&texture, [1, 1], [index, 17, 31, 255]));
        definitions.push(surface(&face, &texture));
        definitions.push(natural(&material, Some(&face)));
    }
    let content = compile(&[pack("base", &[], definitions)]).unwrap();
    assert_eq!(
        (
            content.natural_materials().len(),
            content.surfaces().len(),
            content.textures().len()
        ),
        (12, 12, 12)
    );
    assert_eq!(content.texture_arrays().len(), 1);
    assert_eq!(content.texture_arrays()[0].layers().len(), 12);
    assert_eq!(content.transitions().len(), 0);
    for index in 0_u8..12 {
        let id = content
            .natural_id(&format!("base:material-{index:02}"))
            .unwrap();
        let face = content.natural_appearance(id).unwrap().sides();
        let texture = content.surface(face).unwrap().albedo();
        let location = content.texture(texture).unwrap();
        assert_eq!(location.layer(), u32::from(index));
        assert_eq!(
            content.texture_arrays()[location.array().index()].layers()
                [usize::try_from(location.layer()).unwrap()]
            .mips()[0]
                .rgba(),
            &[index, 17, 31, 255]
        );
    }
}

// 显式顶底表面分别解析，缺失任一覆盖表面都会拒绝。
#[test]
fn explicit_top_and_bottom_surfaces_resolve_and_missing_overrides_fail() {
    let mut value = appearance("base:sides");
    value.top = Some("base:top".into());
    value.bottom = Some("base:bottom".into());
    let definitions = vec![
        solid("base:paint", [1, 1], [255; 4]),
        surface("base:sides", "base:paint"),
        surface("base:top", "base:paint"),
        surface("base:bottom", "base:paint"),
        define(
            "base:rock",
            DefinitionBody::Natural {
                appearance: Some(value.clone()),
            },
        ),
    ];
    let content = compile(&[pack("base", &[], definitions)]).unwrap();
    let face = content
        .natural_appearance(content.natural_id("base:rock").unwrap())
        .unwrap();
    assert_eq!(face.sides(), content.surface_id("base:sides").unwrap());
    assert_eq!(face.top(), content.surface_id("base:top").unwrap());
    assert_eq!(face.bottom(), content.surface_id("base:bottom").unwrap());
    for field in ["top", "bottom"] {
        let mut invalid = value.clone();
        if field == "top" {
            invalid.top = Some("base:missing".into());
        } else {
            invalid.bottom = Some("base:missing".into());
        }
        let input = pack(
            "base",
            &[],
            vec![
                solid("base:paint", [1, 1], [255; 4]),
                surface("base:sides", "base:paint"),
                surface("base:top", "base:paint"),
                surface("base:bottom", "base:paint"),
                define(
                    "base:rock",
                    DefinitionBody::Natural {
                        appearance: Some(invalid),
                    },
                ),
            ],
        );
        assert!(matches!(
            compile(&[input]),
            Err(CompileError::InvalidReference { .. })
        ));
    }
}
