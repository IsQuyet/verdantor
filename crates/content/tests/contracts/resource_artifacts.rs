use std::io;

use content::{
    CompileError, CompiledContent, ContentLimits, compile, compile_with_limits,
    compile_with_resources_and_limits,
};

use super::fixtures::{artifact, load, natural, pack, painted, pixels, png, solid, surface};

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
