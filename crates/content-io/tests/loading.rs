//! 使用真实包目录、PNG 与编译产物验证同一文件输入适配，不启动 Bevy。

use std::{
    fs,
    path::{Path, PathBuf},
};

use content::{ContentLimits, SOURCE_FORMAT_VERSION};
use content_io::{LoadError, LoadLimit, LoadLimits, load_artifact, load_packs};
use image::{ImageFormat, Rgba, RgbaImage};
use serde_json::json;

fn pack(root: &Path, id: &str, dependencies: &[&str], definitions: &serde_json::Value) -> PathBuf {
    let path = root.join(id);
    fs::create_dir_all(&path).unwrap();
    fs::write(
        path.join("manifest.json"),
        serde_json::to_vec(&json!({
            "format_version": SOURCE_FORMAT_VERSION, "id": id, "dependencies": dependencies
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        path.join("definitions.json"),
        serde_json::to_vec(definitions).unwrap(),
    )
    .unwrap();
    path
}

fn definitions(path: &str) -> serde_json::Value {
    json!([
        {"operation":"define","id":"test:rock","definition":{"kind":"natural","appearance":{
            "sides":"test:surface","period":{"cells":7,"repeats":1},"projection_sharpness":4.0
        }}},
        {"operation":"define","id":"test:surface","definition":{"kind":"surface","albedo":"test:texture"}},
        {"operation":"define","id":"test:texture","definition":{"kind":"texture","source":{"kind":"png","path":path}}}
    ])
}

fn png(path: &Path, size: [u32; 2], color: [u8; 4]) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    RgbaImage::from_pixel(size[0], size[1], Rgba(color))
        .save_with_format(path, ImageFormat::Png)
        .unwrap();
}

#[test]
fn 包内unicode_png被实际解码且完整产物不依赖源目录继续存在() {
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

#[test]
fn 相同像素在不同目录和资源相对路径下仍有相同内容身份() {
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

#[test]
fn 无效旧png被覆盖后不访问不存在的旧资源() {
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

#[test]
fn 资源从有效提供包定位而不从基础包或当前目录找同名文件() {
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

#[test]
fn 单文件与总输入预算均在接纳编译结果之前拒绝() {
    let directory = tempfile::tempdir().unwrap();
    let source = pack(directory.path(), "base", &[], &json!([]));
    let manifest_bytes = fs::metadata(source.join("manifest.json")).unwrap().len();
    let limits = LoadLimits {
        max_source_file_bytes: 1,
        ..LoadLimits::default()
    };
    assert!(matches!(
        load_packs(std::slice::from_ref(&source), limits),
        Err(LoadError::Limit {
            kind: LoadLimit::SourceFile,
            ..
        })
    ));
    let limits = LoadLimits {
        max_total_input_bytes: usize::try_from(manifest_bytes).unwrap(),
        ..LoadLimits::default()
    };
    assert!(
        matches!(load_packs(&[source], limits), Err(LoadError::Limit { kind: LoadLimit::TotalInput, limit, .. }) if limit == manifest_bytes)
    );
}

#[test]
fn 包数和编译产物文件字节同样有界() {
    let directory = tempfile::tempdir().unwrap();
    let source = pack(directory.path(), "base", &[], &json!([]));
    let limits = LoadLimits {
        max_packs: 0,
        ..LoadLimits::default()
    };
    assert!(matches!(
        load_packs(std::slice::from_ref(&source), limits),
        Err(LoadError::Limit {
            kind: LoadLimit::Packs,
            ..
        })
    ));
    let content = load_packs(&[source], LoadLimits::default()).unwrap();
    let artifact = directory.path().join("compiled.json");
    fs::write(&artifact, content.artifact_json().unwrap()).unwrap();
    let limits = ContentLimits {
        max_artifact_bytes: 1,
        ..ContentLimits::default()
    };
    assert!(matches!(
        load_artifact(&artifact, limits),
        Err(LoadError::Limit {
            kind: LoadLimit::ArtifactFile,
            ..
        })
    ));
}

#[test]
fn png编码容量解码尺寸及坏文件错误均保留实际路径() {
    let directory = tempfile::tempdir().unwrap();
    let source = pack(directory.path(), "base", &[], &definitions("large.png"));
    let image = source.join("large.png");
    png(&image, [8, 8], [1, 2, 3, 255]);
    let limits = LoadLimits {
        max_resource_file_bytes: 1,
        ..LoadLimits::default()
    };
    let error = load_packs(std::slice::from_ref(&source), limits).unwrap_err();
    assert!(error.to_string().contains("large.png"));
    let limits = LoadLimits {
        content: ContentLimits {
            max_texture_dimension: 4,
            ..ContentLimits::default()
        },
        ..LoadLimits::default()
    };
    assert!(
        load_packs(std::slice::from_ref(&source), limits)
            .unwrap_err()
            .to_string()
            .contains("large.png")
    );
    fs::write(&image, b"not a PNG").unwrap();
    let error = load_packs(&[source], LoadLimits::default()).unwrap_err();
    assert!(error.to_string().contains("large.png"));
    assert!(std::error::Error::source(&error).is_some());
}

#[test]
fn 不合法utf8与json在源文件职责上报而不交给资源解码() {
    let directory = tempfile::tempdir().unwrap();
    let source = pack(directory.path(), "base", &[], &json!([]));
    let manifest = fs::canonicalize(source.join("manifest.json")).unwrap();
    fs::write(&manifest, [0xff, 0xfe]).unwrap();
    assert!(
        matches!(load_packs(std::slice::from_ref(&source), LoadLimits::default()), Err(LoadError::Utf8 { path, .. }) if path == manifest)
    );
    fs::write(&manifest, b"{}").unwrap();
    assert!(
        matches!(load_packs(&[source], LoadLimits::default()), Err(LoadError::Parse { path, .. }) if path == manifest)
    );
}

#[cfg(unix)]
#[test]
fn 包内符号链接不能把资源请求引到提供包之外() {
    let directory = tempfile::tempdir().unwrap();
    let source = pack(directory.path(), "base", &[], &definitions("escape.png"));
    let outside = directory.path().join("outside.png");
    png(&outside, [2, 2], [255; 4]);
    std::os::unix::fs::symlink(&outside, source.join("escape.png")).unwrap();
    let error = load_packs(&[source], LoadLimits::default()).unwrap_err();
    assert!(error.to_string().contains("之外"));
}
