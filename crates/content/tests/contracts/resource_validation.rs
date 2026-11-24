use std::io;

use content::{
    CompileError, DefinitionBody, PackSource, SurfaceParameters, TextureError, TextureSource,
    TransitionMode, compile, compile_with_resources,
};

use super::fixtures::{appearance, define, natural, pack, pixels, png, solid, surface, transition};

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
