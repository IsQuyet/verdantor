//! 资源实际读取、有效提供包与编译产物的独立性。

use std::fs;

use content::ContentLimits;
use content_io::{LoadLimits, load_artifact, load_packs};
use serde_json::json;

use super::fixtures::{definitions, pack, png};

// 包内unicode_png被实际解码且完整产物不依赖源目录继续存在。
#[test]
fn unicode_pack_png_is_decoded_and_artifacts_outlive_source_directories() {
    let directory = tempfile::tempdir().unwrap();
    let source = pack(directory.path(), "base", &[], &definitions("图像/岩石.png"));
    png(&source.join("图像/岩石.png"), [3, 5], [40, 100, 180, 255]);
    let content = load_packs(std::slice::from_ref(&source), LoadLimits::default()).unwrap();
    let texture = content
        .texture(content.texture_id("test:texture").unwrap())
        .unwrap();
    let array = &content.texture_arrays()[texture.array().index()];
    let mips = array.layers()[usize::try_from(texture.layer()).unwrap()].mips();
    assert_eq!((array.width(), array.height()), (3, 5));
    assert_eq!(
        mips.iter()
            .map(|pixels| (pixels.width(), pixels.height()))
            .collect::<Vec<_>>(),
        [(3, 5), (1, 2), (1, 1)]
    );
    assert!(
        mips[0]
            .rgba()
            .chunks_exact(4)
            .all(|pixel| pixel == [40, 100, 180, 255])
    );
    let artifact = directory.path().join("compiled.json");
    fs::write(&artifact, content.artifact_json().unwrap()).unwrap();
    fs::rename(&source, directory.path().join("source-moved")).unwrap();
    let restored = load_artifact(&artifact, ContentLimits::default()).unwrap();
    assert_eq!(restored.id(), content.id());
    assert_eq!(
        restored.artifact_json().unwrap(),
        content.artifact_json().unwrap()
    );
}

// 相同像素在不同目录和资源相对路径下仍有相同内容身份。
#[test]
fn identical_pixels_preserve_content_identity_across_directories_and_resource_paths() {
    let left = tempfile::tempdir().unwrap();
    let right = tempfile::tempdir().unwrap();
    let a = pack(left.path(), "base", &[], &definitions("a.png"));
    let b = pack(right.path(), "base", &[], &definitions("其他/文件.png"));
    png(&a.join("a.png"), [2, 3], [10, 20, 30, 255]);
    png(&b.join("其他/文件.png"), [2, 3], [10, 20, 30, 255]);
    let a = load_packs(&[a], LoadLimits::default()).unwrap();
    let b = load_packs(&[b], LoadLimits::default()).unwrap();
    assert_eq!(a.id(), b.id());
    assert_eq!(a.artifact_json().unwrap(), b.artifact_json().unwrap());
}

// 无效旧png被覆盖后不访问不存在的旧资源。
#[test]
fn replaced_png_definitions_do_not_read_missing_old_resources() {
    let directory = tempfile::tempdir().unwrap();
    let base = pack(directory.path(), "base", &[], &definitions("missing.png"));
    let patch = pack(
        directory.path(),
        "patch",
        &["base"],
        &json!([
            {"operation":"replace","id":"test:texture","after":"base","definition":{
                "kind":"texture","source":{"kind":"solid","size":[2,2],"color":[90,80,70,255]}
            }}
        ]),
    );
    let content = load_packs(&[patch, base], LoadLimits::default()).unwrap();
    assert!(content.natural_id("test:rock").is_some());
    let texture = content
        .texture(content.texture_id("test:texture").unwrap())
        .unwrap();
    assert_eq!(
        content.texture_arrays()[texture.array().index()].layers()[0].mips()[0].rgba(),
        [90, 80, 70, 255].repeat(4)
    );
}

// 资源从有效提供包定位而不从基础包或当前目录找同名文件。
#[test]
fn resources_are_resolved_from_the_effective_provider_not_the_base_or_current_directory() {
    let directory = tempfile::tempdir().unwrap();
    let base = pack(directory.path(), "base", &[], &definitions("same.png"));
    let patch = pack(
        directory.path(),
        "patch",
        &["base"],
        &json!([
            {"operation":"replace","id":"test:texture","after":"base","definition":{
                "kind":"texture","source":{"kind":"png","path":"same.png"}
            }}
        ]),
    );
    png(&base.join("same.png"), [2, 2], [255, 0, 0, 255]);
    png(&patch.join("same.png"), [2, 2], [0, 0, 255, 255]);
    let content = load_packs(&[base, patch], LoadLimits::default()).unwrap();
    let texture = content
        .texture(content.texture_id("test:texture").unwrap())
        .unwrap();
    assert_eq!(
        content.texture_arrays()[texture.array().index()].layers()[0].mips()[0].rgba(),
        [0, 0, 255, 255].repeat(4)
    );
}
