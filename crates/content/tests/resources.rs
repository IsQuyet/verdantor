//! 通过公开 API 验证资源输入、材料引用、真实数组、完整 mip 与快照身份。

use std::{
    error::Error as _,
    io,
    num::{NonZeroU16, NonZeroU32},
    sync::Arc,
};

use content::{
    CompileError, CompiledContent, ContentChunk, ContentLimits, ContentRuleError, DefinitionBody,
    DefinitionChange, Manifest, NaturalAppearanceSource, PackSource, ResourcePath,
    SOURCE_FORMAT_VERSION, SurfaceParameters, TextureError, TexturePeriod, TexturePixels,
    TextureSource, TransitionMode, compile, compile_with_limits, compile_with_resources,
    compile_with_resources_and_limits,
};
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
fn define(id: &str, definition: DefinitionBody) -> DefinitionChange {
    DefinitionChange::Define {
        id: id.to_owned(),
        definition,
    }
}
fn solid(id: &str, size: [u16; 2], color: [u8; 4]) -> DefinitionChange {
    define(
        id,
        DefinitionBody::Texture {
            source: TextureSource::Solid { size, color },
        },
    )
}
fn png(id: &str, path: &str) -> DefinitionChange {
    define(
        id,
        DefinitionBody::Texture {
            source: TextureSource::Png {
                path: ResourcePath::new(path).unwrap(),
            },
        },
    )
}
fn surface(id: &str, albedo: &str) -> DefinitionChange {
    let defaults = SurfaceParameters::default();
    define(
        id,
        DefinitionBody::Surface {
            albedo: albedo.to_owned(),
            tint: defaults.tint(),
            roughness: defaults.roughness(),
            metallic: defaults.metallic(),
        },
    )
}
fn appearance(sides: &str) -> NaturalAppearanceSource {
    NaturalAppearanceSource {
        sides: sides.to_owned(),
        top: None,
        bottom: None,
        period: TexturePeriod {
            cells: NonZeroU32::new(32).unwrap(),
            repeats: NonZeroU16::MIN,
        },
        projection_sharpness: 4.0,
    }
}
fn natural(id: &str, sides: Option<&str>) -> DefinitionChange {
    define(
        id,
        DefinitionBody::Natural {
            appearance: sides.map(appearance),
        },
    )
}
fn transition(id: &str, materials: [&str; 2], mode: TransitionMode) -> DefinitionChange {
    define(
        id,
        DefinitionBody::Transition {
            materials: materials.map(str::to_owned),
            mode,
        },
    )
}
fn cube(id: &str, faces: [&str; 6]) -> DefinitionChange {
    define(
        id,
        DefinitionBody::Cube {
            faces: faces.map(str::to_owned),
            period: TexturePeriod {
                cells: NonZeroU32::new(8).unwrap(),
                repeats: NonZeroU16::new(3).unwrap(),
            },
        },
    )
}
fn cubed() -> PackSource {
    let mut source = painted([1, 1]);
    source
        .definitions
        .push(cube("base:brick", ["base:surface"; 6]));
    source
}
fn painted(size: [u16; 2]) -> PackSource {
    pack(
        "base",
        &[],
        vec![
            solid("base:paint", size, [32, 64, 128, 255]),
            surface("base:surface", "base:paint"),
            natural("base:rock", Some("base:surface")),
        ],
    )
}
fn pixels(width: u32, height: u32, color: [u8; 4]) -> TexturePixels {
    let count = usize::try_from(width * height).unwrap();
    TexturePixels::new(width, height, color.repeat(count)).unwrap()
}
fn texture_mips<'a>(content: &'a CompiledContent, name: &str) -> &'a [TexturePixels] {
    let texture = content.texture(content.texture_id(name).unwrap()).unwrap();
    content.texture_arrays()[texture.array().index()].layers()
        [usize::try_from(texture.layer()).unwrap()]
    .mips()
}
fn artifact(content: &CompiledContent) -> serde_json::Value {
    serde_json::from_slice(&content.artifact_json().unwrap()).unwrap()
}
fn load(value: &serde_json::Value) -> Result<CompiledContent, CompileError> {
    CompiledContent::from_artifact_json(&serde_json::to_vec(value).unwrap())
}

// 自然外观所用纹理、PNG 输入和产物均拒绝当前不支持的透明覆盖率。
#[test]
fn texture_sources_and_artifacts_reject_translucent_coverage() {
    let solid_source = pack(
        "base",
        &[],
        vec![
            solid("base:paint", [1, 1], [255, 0, 0, 128]),
            surface("base:surface", "base:paint"),
            natural("base:rock", Some("base:surface")),
        ],
    );
    assert!(matches!(
        compile(&[solid_source]),
        Err(CompileError::InvalidParameter { field: "alpha", .. })
    ));

    let png_source = pack("base", &[], vec![png("base:paint", "image.png")]);
    assert!(matches!(
        compile_with_resources(&[png_source], |_, _| {
            Ok::<_, io::Error>(pixels(1, 1, [255, 0, 0, 128]))
        }),
        Err(CompileError::InvalidParameter { field: "alpha", .. })
    ));

    let content = compile(&[painted([1, 1])]).unwrap();
    let mut transparent_artifact = artifact(&content);
    transparent_artifact["texture_arrays"][0]["layers"][0]["mips"][0]["rgba"][3] = 128.into();
    assert!(matches!(
        load(&transparent_artifact),
        Err(CompileError::InvalidParameter { field: "alpha", .. })
    ));
}

// 覆盖完成后只读取有效提供包的新 PNG 路径，规范产物去除来源信息。
#[test]
fn resolved_overrides_read_only_effective_provider_png_paths() {
    let base = pack(
        "base",
        &[],
        vec![
            png("base:paint", "旧图.png"),
            surface("base:surface", "base:paint"),
            natural("base:rock", Some("base:surface")),
        ],
    );
    let patch = pack(
        "patch",
        &["base"],
        vec![DefinitionChange::Replace {
            id: "base:paint".into(),
            after: "base".into(),
            definition: DefinitionBody::Texture {
                source: TextureSource::Png {
                    path: ResourcePath::new("textures/新图.png").unwrap(),
                },
            },
        }],
    );
    let mut reads = Vec::new();
    let content = compile_with_resources(&[patch, base], |provider, path| {
        reads.push((provider.as_str().to_owned(), path.as_str().to_owned()));
        Ok::<_, io::Error>(pixels(2, 1, [3, 5, 7, 255]))
    })
    .unwrap();
    assert_eq!(
        reads,
        [("patch".to_owned(), "textures/新图.png".to_owned())]
    );
    assert_eq!(
        texture_mips(&content, "base:paint")[0].rgba(),
        &[3, 5, 7, 255, 3, 5, 7, 255]
    );
    let text = String::from_utf8(content.artifact_json().unwrap()).unwrap();
    assert!(!text.contains("旧图.png") && !text.contains("新图.png") && !text.contains("patch"));
}

// PNG 被过程纹理替换后，无资源加载入口仍能编译最终像素。
#[test]
fn procedural_overrides_compile_without_loading_replaced_png() {
    let base = pack("base", &[], vec![png("base:paint", "不存在.png")]);
    let patch = pack(
        "patch",
        &["base"],
        vec![DefinitionChange::Replace {
            id: "base:paint".into(),
            after: "base".into(),
            definition: DefinitionBody::Texture {
                source: TextureSource::Solid {
                    size: [1, 1],
                    color: [9, 8, 7, 255],
                },
            },
        }],
    );
    let content = compile(&[base, patch]).unwrap();
    assert_eq!(
        texture_mips(&content, "base:paint")[0].rgba(),
        &[9, 8, 7, 255]
    );
}

// PNG 加载错误保留提供包、内容、路径及原始错误来源，缺少加载器时明确诊断。
#[test]
fn png_load_errors_preserve_provider_content_path_and_source() {
    let error = compile_with_resources(
        &[pack(
            "base",
            &[],
            vec![png("base:paint", "textures/坏图.png")],
        )],
        |_, _| Err::<TexturePixels, _>(io::Error::new(io::ErrorKind::InvalidData, "PNG 校验失败")),
    )
    .unwrap_err();
    assert!(
        matches!(&error, CompileError::Resource { pack, content, path, .. }
        if pack.as_str() == "base" && content.as_str() == "base:paint" && path.as_str() == "textures/坏图.png")
    );
    let source = error.source().unwrap().downcast_ref::<io::Error>().unwrap();
    assert_eq!(source.kind(), io::ErrorKind::InvalidData);
    assert!(error.to_string().contains("PNG 校验失败"));
    let error = compile(&[pack(
        "base",
        &[],
        vec![png("base:paint", "textures/需要加载器.png")],
    )])
    .unwrap_err();
    assert!(matches!(error, CompileError::Resource { .. }));
    assert!(error.to_string().contains("compile_with_resources"));
}

// PNG 与过程纹理的像素相同时，不同源路径和提供包得到相同内容身份及产物。
#[test]
fn equal_pixels_share_identity_across_sources_paths_and_providers() {
    let procedural = compile(&[painted([2, 2])]).unwrap();
    for (provider, path) in [("base", "a.png"), ("another-provider", "另一路径/b.png")] {
        let content = compile_with_resources(
            &[pack(
                provider,
                &[],
                vec![
                    png("base:paint", path),
                    surface("base:surface", "base:paint"),
                    natural("base:rock", Some("base:surface")),
                ],
            )],
            |_, _| Ok::<_, io::Error>(pixels(2, 2, [32, 64, 128, 255])),
        )
        .unwrap();
        assert_eq!(content.id(), procedural.id());
        assert_eq!(
            content.artifact_json().unwrap(),
            procedural.artifact_json().unwrap()
        );
    }
    let checker = pack(
        "base",
        &[],
        vec![
            define(
                "base:paint",
                DefinitionBody::Texture {
                    source: TextureSource::Checker {
                        size: [2, 2],
                        cell_size: 1,
                        colors: [[32, 64, 128, 255]; 2],
                    },
                },
            ),
            surface("base:surface", "base:paint"),
            natural("base:rock", Some("base:surface")),
        ],
    );
    assert_eq!(compile(&[checker]).unwrap().id(), procedural.id());
}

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

// 完整 mip 覆盖奇数矩形尺寸，棋盘纹理在线性颜色空间过滤。
#[test]
fn mip_chains_cover_odd_rectangles_and_filter_in_linear_space() {
    let content = compile(&[pack(
        "base",
        &[],
        vec![
            define(
                "base:checker",
                DefinitionBody::Texture {
                    source: TextureSource::Checker {
                        size: [2, 1],
                        cell_size: 1,
                        colors: [[0, 0, 0, 255], [255; 4]],
                    },
                },
            ),
            solid("base:odd", [3, 5], [30, 60, 90, 255]),
            define(
                "base:cells",
                DefinitionBody::Texture {
                    source: TextureSource::Checker {
                        size: [3, 2],
                        cell_size: 2,
                        colors: [[1, 2, 3, 255], [4, 5, 6, 255]],
                    },
                },
            ),
        ],
    )])
    .unwrap();
    let checker = texture_mips(&content, "base:checker");
    assert_eq!(checker[1].rgba(), &[188, 188, 188, 255]);
    let odd = texture_mips(&content, "base:odd");
    assert_eq!(
        odd.iter()
            .map(|mip| (mip.width(), mip.height()))
            .collect::<Vec<_>>(),
        [(3, 5), (1, 2), (1, 1)]
    );
    assert!(odd.iter().all(|mip| {
        mip.rgba()
            .chunks_exact(4)
            .all(|pixel| pixel == [30, 60, 90, 255])
    }));
    assert_eq!(
        &texture_mips(&content, "base:cells")[0].rgba()[..12],
        &[1, 2, 3, 255, 1, 2, 3, 255, 4, 5, 6, 255]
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

// 缺失、错类型和自引用资源，以及依赖循环，均在 PNG 读取前拒绝。
#[test]
fn invalid_references_and_dependency_cycles_fail_before_png_reads() {
    for (definition, expected, actual) in [
        (surface("base:surface", "base:missing"), "texture", None),
        (
            surface("base:surface", "base:rock"),
            "texture",
            Some("natural"),
        ),
        (
            surface("base:surface", "base:surface"),
            "texture",
            Some("surface"),
        ),
        (
            natural("base:other", Some("base:paint")),
            "surface",
            Some("texture"),
        ),
        (
            transition(
                "base:edge",
                ["base:rock", "base:paint"],
                TransitionMode::Hard,
            ),
            "natural",
            Some("texture"),
        ),
    ] {
        let mut reads = 0;
        let error = compile_with_resources(
            &[pack(
                "base",
                &[],
                vec![
                    png("base:paint", "不应读.png"),
                    natural("base:rock", None),
                    definition,
                ],
            )],
            |_, _| {
                reads += 1;
                Ok::<_, io::Error>(pixels(1, 1, [255; 4]))
            },
        )
        .unwrap_err();
        assert_eq!(reads, 0);
        assert!(
            matches!(error, CompileError::InvalidReference { expected: wanted, actual: found, .. } if wanted == expected && found == actual)
        );
    }
    let mut reads = 0;
    let error = compile_with_resources(
        &[
            pack("a", &["b"], vec![png("a:paint", "a.png")]),
            pack("b", &["a"], vec![]),
        ],
        |_, _| {
            reads += 1;
            Ok::<_, io::Error>(pixels(1, 1, [255; 4]))
        },
    )
    .unwrap_err();
    assert!(matches!(error, CompileError::DependencyCycle(_)));
    assert_eq!(reads, 0);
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

// 非法数值、尺寸、棋盘单元与周期参数均按原值拒绝。
#[test]
fn invalid_numeric_and_texture_parameters_are_rejected_unchanged() {
    for invalid in [-0.1, 1.1, f32::NAN, f32::INFINITY] {
        for field in 0..3 {
            let defaults = SurfaceParameters::default();
            let (mut tint, mut roughness, mut metallic) =
                (defaults.tint(), defaults.roughness(), defaults.metallic());
            match field {
                0 => tint[1] = invalid,
                1 => roughness = invalid,
                _ => metallic = invalid,
            }
            let source = pack(
                "base",
                &[],
                vec![
                    solid("base:paint", [1, 1], [255; 4]),
                    define(
                        "base:surface",
                        DefinitionBody::Surface {
                            albedo: "base:paint".into(),
                            tint,
                            roughness,
                            metallic,
                        },
                    ),
                ],
            );
            assert!(matches!(
                compile(&[source]),
                Err(CompileError::InvalidParameter { .. })
            ));
        }
    }
    for invalid in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        let mut value = appearance("base:surface");
        value.projection_sharpness = invalid;
        let source = pack(
            "base",
            &[],
            vec![
                solid("base:paint", [1, 1], [255; 4]),
                surface("base:surface", "base:paint"),
                define(
                    "base:rock",
                    DefinitionBody::Natural {
                        appearance: Some(value),
                    },
                ),
            ],
        );
        assert!(matches!(
            compile(&[source]),
            Err(CompileError::InvalidParameter { .. })
        ));
    }
    for size in [[0, 1], [1, 0]] {
        assert!(matches!(
            compile(&[pack("base", &[], vec![solid("base:paint", size, [255; 4])])]),
            Err(CompileError::Texture(TextureError::EmptySize))
        ));
    }
    let checker = pack(
        "base",
        &[],
        vec![define(
            "base:paint",
            DefinitionBody::Texture {
                source: TextureSource::Checker {
                    size: [2, 2],
                    cell_size: 0,
                    colors: [[255; 4]; 2],
                },
            },
        )],
    );
    assert!(matches!(
        compile(&[checker]),
        Err(CompileError::InvalidTexture {
            source: TextureError::EmptyCell,
            ..
        })
    ));
    let manifest = r#"{"format_version":4,"id":"base","dependencies":[]}"#;
    for period in [r#"{"cells":0,"repeats":1}"#, r#"{"cells":1,"repeats":0}"#] {
        let definition = format!(
            r#"[{{"operation":"define","id":"base:rock","definition":{{"kind":"natural","appearance":{{"sides":"base:surface","period":{period},"projection_sharpness":1}}}}}}]"#
        );
        assert!(PackSource::parse(manifest, &definition).is_err());
    }
}

// 编译和产物读入共用完整 mip 的资源预算，产物输出与输入同时受字节限额约束。
#[test]
fn compilation_and_artifact_loading_share_full_mip_budgets() {
    let source = painted([2, 2]);
    let content = compile(std::slice::from_ref(&source)).unwrap();
    let bytes = content.artifact_json().unwrap();
    for limits in [
        ContentLimits {
            max_texture_dimension: 1,
            ..ContentLimits::default()
        },
        ContentLimits {
            max_total_texels: 4,
            ..ContentLimits::default()
        },
        ContentLimits {
            max_compiled_bytes: 19,
            ..ContentLimits::default()
        },
        ContentLimits {
            max_textures: 0,
            ..ContentLimits::default()
        },
        ContentLimits {
            max_definitions: 2,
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
    let limits = ContentLimits {
        max_total_texels: 5,
        max_compiled_bytes: 20,
        ..ContentLimits::default()
    };
    assert!(compile_with_limits(&[source], limits).is_ok());
    assert!(CompiledContent::from_artifact_json_with_limits(&bytes, limits).is_ok());
    let limits = ContentLimits {
        max_artifact_bytes: bytes.len() - 1,
        ..ContentLimits::default()
    };
    assert!(matches!(
        CompiledContent::from_artifact_json_with_limits(&bytes, limits),
        Err(CompileError::LimitExceeded { .. })
    ));
    let limited = compile_with_limits(
        &[painted([2, 2])],
        ContentLimits {
            max_artifact_bytes: 16,
            ..ContentLimits::default()
        },
    )
    .unwrap();
    assert!(matches!(
        limited.artifact_json(),
        Err(CompileError::LimitExceeded { .. })
    ));
    let png_source = pack("base", &[], vec![png("base:paint", "image.png")]);
    let limits = ContentLimits {
        max_total_texels: 4,
        ..ContentLimits::default()
    };
    assert!(matches!(
        compile_with_resources_and_limits(&[png_source], limits, |_, _| Ok::<_, io::Error>(
            pixels(2, 2, [255; 4])
        )),
        Err(CompileError::LimitExceeded { .. })
    ));
}

// 产物像素反序列化前应用合计载荷预算。
#[test]
fn artifact_pixel_payload_budgets_apply_before_deserialization() {
    let content = compile(&[painted([1, 1])]).unwrap();
    let mut oversized = artifact(&content);
    oversized["texture_arrays"][0]["layers"][0]["mips"][0]["rgba"] =
        serde_json::json!([255, 255, 255, 255, 255]);
    let bytes = serde_json::to_vec(&oversized).unwrap();
    let limits = ContentLimits {
        max_compiled_bytes: 4,
        ..ContentLimits::default()
    };
    assert!(matches!(
        CompiledContent::from_artifact_json_with_limits(&bytes, limits),
        Err(CompileError::LimitExceeded {
            limit: "编译像素总字节",
            actual: 5,
            maximum: 4,
        })
    ));
}

// 单像素篡改使声明摘要失效，重新编译不同像素产生不同内容身份。
#[test]
fn pixel_changes_update_identity_and_invalidate_declared_digests() {
    let content = compile(&[painted([1, 1])]).unwrap();
    let mut changed = artifact(&content);
    changed["texture_arrays"][0]["layers"][0]["mips"][0]["rgba"][0] = 99.into();
    assert!(matches!(
        load(&changed),
        Err(CompileError::ArtifactHashMismatch)
    ));
    let different = compile(&[pack(
        "base",
        &[],
        vec![
            solid("base:paint", [1, 1], [99, 64, 128, 255]),
            surface("base:surface", "base:paint"),
            natural("base:rock", Some("base:surface")),
        ],
    )])
    .unwrap();
    assert_ne!(content.id(), different.id());
}

// 产物重建严格验证数组、引用、尺寸、完整 mip 和字段约束。
#[test]
fn artifact_reconstruction_validates_arrays_references_mips_and_fields() {
    let content = compile(&[painted([2, 2])]).unwrap();
    let original = artifact(&content);
    let mut bad = original.clone();
    bad["texture_arrays"][0]["layers"][0]["mips"][1]["rgba"][0] = 0.into();
    assert!(matches!(
        load(&bad),
        Err(CompileError::InvalidParameter { field: "mips", .. })
    ));
    let mut bad = original.clone();
    bad["texture_arrays"][0]["width"] = 3.into();
    assert!(matches!(load(&bad), Err(CompileError::InvalidArtifact(_))));
    let mut bad = original.clone();
    bad["texture_arrays"][0]["layers"][0]["mips"][0]["rgba"] = serde_json::json!([0, 0]);
    assert!(matches!(load(&bad), Err(CompileError::Artifact(_))));
    let mut bad = original.clone();
    bad["texture_arrays"][0]["layers"][0]["mips"]
        .as_array_mut()
        .unwrap()
        .pop();
    assert!(matches!(
        load(&bad),
        Err(CompileError::InvalidParameter { field: "mips", .. })
    ));
    let mut bad = original.clone();
    let duplicate = bad["texture_arrays"][0]["layers"][0].clone();
    bad["texture_arrays"][0]["layers"]
        .as_array_mut()
        .unwrap()
        .push(duplicate);
    assert!(matches!(load(&bad), Err(CompileError::InvalidArtifact(_))));
    let mut bad = original.clone();
    bad["texture_arrays"] = serde_json::json!([]);
    assert!(matches!(load(&bad), Err(CompileError::InvalidArtifact(_))));
    let mut bad = original.clone();
    bad["texture_arrays"][0]["layers"][0]["texture"] = "base:rock".into();
    assert!(matches!(load(&bad), Err(CompileError::InvalidArtifact(_))));
    let mut bad = original.clone();
    bad["definitions"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|definition| definition["id"] == "base:surface")
        .unwrap()["definition"]["albedo"] = "base:rock".into();
    assert!(matches!(
        load(&bad),
        Err(CompileError::InvalidReference { .. })
    ));
    let mut bad = original.clone();
    bad["definitions"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|definition| definition["id"] == "base:paint")
        .unwrap()["definition"]["array"] = 0.into();
    assert!(matches!(load(&bad), Err(CompileError::Artifact(_))));
    let mut bad = original;
    bad["definitions"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|definition| definition["id"] == "base:surface")
        .unwrap()["definition"]["parameters"]["roughness"] = 2.into();
    assert!(matches!(load(&bad), Err(CompileError::Artifact(_))));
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

// 已知纹理数量超预算时，在调用 PNG 加载器前拒绝。
#[test]
fn texture_count_limits_fail_before_png_loading() {
    let mut reads = 0;
    let error = compile_with_resources_and_limits(
        &[pack("base", &[], vec![png("base:paint", "不应解码.png")])],
        ContentLimits {
            max_textures: 0,
            ..ContentLimits::default()
        },
        |_, _| {
            reads += 1;
            Ok::<_, io::Error>(pixels(1, 1, [255; 4]))
        },
    )
    .unwrap_err();
    assert!(matches!(
        error,
        CompileError::LimitExceeded {
            limit: "纹理数量",
            ..
        }
    ));
    assert_eq!(reads, 0);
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

// 产物数组顺序及尺寸分组保持规范形式，调换数组或重复尺寸均拒绝。
#[test]
fn artifact_array_reordering_and_duplicate_dimensions_are_rejected() {
    let content = compile(&[pack(
        "base",
        &[],
        vec![
            solid("base:a", [1, 2], [1, 1, 1, 255]),
            solid("base:b", [2, 1], [2, 2, 2, 255]),
        ],
    )])
    .unwrap();
    let original = artifact(&content);
    let mut reversed = original.clone();
    reversed["texture_arrays"].as_array_mut().unwrap().reverse();
    assert!(matches!(
        load(&reversed),
        Err(CompileError::InvalidArtifact(_))
    ));
    let mut repeated = original;
    let duplicate = repeated["texture_arrays"][0].clone();
    repeated["texture_arrays"]
        .as_array_mut()
        .unwrap()
        .push(duplicate);
    assert!(matches!(
        load(&repeated),
        Err(CompileError::InvalidArtifact(_))
    ));
}
