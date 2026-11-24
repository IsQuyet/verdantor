use std::{error::Error as _, io};

use content::{
    CompileError, ContentLimits, DefinitionBody, DefinitionChange, ResourcePath, TexturePixels,
    TextureSource, compile, compile_with_resources, compile_with_resources_and_limits,
};

use super::fixtures::{
    artifact, define, load, natural, pack, painted, pixels, png, solid, surface, texture_mips,
};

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
