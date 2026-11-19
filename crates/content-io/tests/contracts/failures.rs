//! 非法图片、文本及资源逃逸的错误归属。

use std::fs;

use content::ContentLimits;
use content_io::{LoadError, LoadLimits, load_packs};
use serde_json::json;

use super::fixtures::{definitions, pack, png};

// png编码容量解码尺寸及坏文件错误均保留实际路径。
#[test]
fn png_encoded_size_decoded_dimensions_and_invalid_files_preserve_actual_error_paths() {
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

// 不合法utf8与json在源文件职责上报而不交给资源解码。
#[test]
fn invalid_utf8_and_json_are_reported_as_source_file_failures() {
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

// 包内符号链接不能把资源请求引到提供包之外。
#[cfg(unix)]
#[test]
fn pack_symlinks_cannot_resolve_resources_outside_the_provider() {
    let directory = tempfile::tempdir().unwrap();
    let source = pack(directory.path(), "base", &[], &definitions("escape.png"));
    let outside = directory.path().join("outside.png");
    png(&outside, [2, 2], [255; 4]);
    std::os::unix::fs::symlink(&outside, source.join("escape.png")).unwrap();
    let error = load_packs(&[source], LoadLimits::default()).unwrap_err();
    assert!(error.to_string().contains("之外"));
}
