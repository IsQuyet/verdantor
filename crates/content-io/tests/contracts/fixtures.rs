//! 真实内容目录、定义与 PNG 的构造，不隐藏加载动作和断言。

use std::{
    fs,
    path::{Path, PathBuf},
};

use content::SOURCE_FORMAT_VERSION;
use image::{ImageFormat, Rgba, RgbaImage};
use serde_json::json;

pub(super) fn pack(
    root: &Path,
    id: &str,
    dependencies: &[&str],
    definitions: &serde_json::Value,
) -> PathBuf {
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

pub(super) fn definitions(path: &str) -> serde_json::Value {
    json!([
        {"operation":"define","id":"test:rock","definition":{"kind":"natural","appearance":{
            "sides":"test:surface","period":{"cells":7,"repeats":1},"projection_sharpness":4.0
        }}},
        {"operation":"define","id":"test:surface","definition":{"kind":"surface","albedo":"test:texture"}},
        {"operation":"define","id":"test:texture","definition":{"kind":"texture","source":{"kind":"png","path":path}}}
    ])
}

pub(super) fn png(path: &Path, size: [u32; 2], color: [u8; 4]) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    RgbaImage::from_pixel(size[0], size[1], Rgba(color))
        .save_with_format(path, ImageFormat::Png)
        .unwrap();
}
