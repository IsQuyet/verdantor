//! 真实 Schema 命令与基础内容包的固定身份。

use std::{fs, path::Path};

use content::{PackSource, compile};
use tempfile::TempDir;

use super::fixtures::run;

// 真实 Schema 命令与基础内容包编译保持固定内容身份。
#[test]
fn real_schema_commands_and_base_pack_compilation_preserve_the_golden_identity() {
    let temp = TempDir::new().unwrap();
    let result = run(&[Path::new("schema"), temp.path()]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    for name in [
        "manifest.schema.json",
        "definitions.schema.json",
        "compiled.schema.json",
    ] {
        let schema: serde_json::Value =
            serde_json::from_slice(&fs::read(temp.path().join(name)).unwrap()).unwrap();
        assert!(schema["$schema"].is_string());
    }
    let source = PackSource::parse(
        include_str!("../../../../content/verdantor.base/manifest.json"),
        include_str!("../../../../content/verdantor.base/definitions.json"),
    )
    .unwrap();
    let compiled = compile(&[source]).unwrap();
    assert!(compiled.natural_id("verdantor:rock").is_some());
    assert!(compiled.natural_id("verdantor:sand").is_some());
    let cube = compiled.block_id("verdantor:stone_cube").unwrap();
    assert!(compiled.cube(cube).is_some());
    for name in ["stone_stair", "stone_thin_wall", "stone_window_frame"] {
        let block = compiled.block_id(&format!("verdantor:{name}")).unwrap();
        assert!(matches!(
            compiled.block(block),
            Some(content::CompiledBlock::Template(_))
        ));
        assert!(!compiled.block_shape(block).unwrap().boxes().is_empty());
    }
    assert_eq!(
        compiled.id().to_string(),
        "6b8523407d37df020aee8d758e1613040570c0d697be5a30179db5079258fecb"
    );
}
