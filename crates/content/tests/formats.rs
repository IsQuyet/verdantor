//! 格式版本、同源 Schema 和拒绝旧格式的黑盒合同。

use content::{
    COMPILED_FORMAT_VERSION, CompileError, CompiledContent, PackSource, SOURCE_FORMAT_VERSION,
    compile, compiled_schema, definitions_schema, manifest_schema,
};

#[test]
fn schema与清单产物共用明确版本且不保留旧格式() {
    assert_eq!((SOURCE_FORMAT_VERSION, COMPILED_FORMAT_VERSION), (2, 2));
    let manifest = serde_json::to_value(manifest_schema()).unwrap();
    let definitions = serde_json::to_value(definitions_schema()).unwrap();
    let compiled = serde_json::to_value(compiled_schema()).unwrap();
    for (schema, version) in [
        (&manifest, SOURCE_FORMAT_VERSION),
        (&definitions, SOURCE_FORMAT_VERSION),
        (&compiled, COMPILED_FORMAT_VERSION),
    ] {
        assert_eq!(schema["x-verdantor-format-version"], version);
    }
    assert_eq!(
        manifest["properties"]["format_version"]["const"],
        SOURCE_FORMAT_VERSION
    );
    assert_eq!(
        compiled["properties"]["format_version"]["const"],
        COMPILED_FORMAT_VERSION
    );
    assert_eq!(manifest["additionalProperties"], false);
    assert_eq!(compiled["additionalProperties"], false);
    assert_eq!(definitions["type"], "array");
    let current = PackSource::parse(
        r#"{"format_version":2,"id":"base","dependencies":[]}"#,
        r#"[{"operation":"define","id":"base:rock","definition":{"kind":"natural"}}]"#,
    )
    .unwrap();
    let content = compile(&[current]).unwrap();
    let artifact = content.artifact_json().unwrap();
    let loaded = CompiledContent::from_artifact_json(&artifact).unwrap();
    assert_eq!(loaded.id(), content.id());
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&artifact).unwrap()["format_version"],
        COMPILED_FORMAT_VERSION
    );
    let old = PackSource::parse(
        r#"{"format_version":1,"id":"base","dependencies":[]}"#,
        "[]",
    )
    .unwrap();
    assert!(matches!(
        compile(&[old]),
        Err(CompileError::UnsupportedSourceVersion { version: 1, .. })
    ));
    assert!(matches!(
        CompiledContent::from_artifact_json(br#"{"format_version":1}"#),
        Err(CompileError::UnsupportedArtifactVersion(1))
    ));
}

#[test]
fn 格式2的schema指纹固定且演进需要同步审视版本() {
    // 黄金值取自实际派生声明。外部字段或解释变化必须同时审视格式版本与这些证据。
    for (name, version, schema, expected) in [
        (
            "manifest",
            SOURCE_FORMAT_VERSION,
            manifest_schema(),
            "207a9e6d5bdfd6cd55660b9b81e67d56f493a42d4b37ead3ebd63fd824dccb5b",
        ),
        (
            "definitions",
            SOURCE_FORMAT_VERSION,
            definitions_schema(),
            "e2107133734fce18939336346de7e0e4ddf2c363a82919fdb2839c1a20c35d13",
        ),
        (
            "compiled",
            COMPILED_FORMAT_VERSION,
            compiled_schema(),
            "b2ab57b1277a95db2a9b93d21e51b95320b7caa7b51686cf23a18e7e083b8138",
        ),
    ] {
        assert_eq!(version, 2, "{name} 的黄金证据属于格式 2");
        let fingerprint = blake3::hash(&serde_json::to_vec(&schema).unwrap()).to_hex();
        assert_eq!(
            fingerprint.as_str(),
            expected,
            "{name} Schema 已变化，需要审视版本与规范样例"
        );
    }
}
