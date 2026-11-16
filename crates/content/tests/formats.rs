//! 格式版本、同源 Schema 和拒绝旧格式的黑盒合同。

use content::{
    COMPILED_FORMAT_VERSION, CompileError, CompiledContent, DefinitionBody, DefinitionChange,
    PackSource, SOURCE_FORMAT_VERSION, compile, compiled_schema, definitions_schema,
    manifest_schema,
};

#[test]
fn schema与清单产物共用明确版本且不保留旧格式() {
    assert_eq!((SOURCE_FORMAT_VERSION, COMPILED_FORMAT_VERSION), (3, 3));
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
        r#"{"format_version":3,"id":"base","dependencies":[]}"#,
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
    for version in [1, 2] {
        let manifest = format!(r#"{{"format_version":{version},"id":"base","dependencies":[]}}"#);
        let old = PackSource::parse(&manifest, "[]").unwrap();
        assert!(matches!(
            compile(&[old]),
            Err(CompileError::UnsupportedSourceVersion { version: actual, .. }) if actual == version
        ));
        let artifact = format!(r#"{{"format_version":{version}}}"#);
        assert!(matches!(
            CompiledContent::from_artifact_json(artifact.as_bytes()),
            Err(CompileError::UnsupportedArtifactVersion(actual)) if actual == version
        ));
    }
}

#[test]
fn cube源必须显式给出六面与非零有理周期且不接受假状态属性() {
    let manifest = r#"{"format_version":3,"id":"base","dependencies":[]}"#;
    let body = serde_json::json!({
        "kind": "cube",
        "faces": ["base:west", "base:east", "base:bottom", "base:top", "base:north", "base:south"],
        "period": {"cells": 8, "repeats": 3}
    });
    let definitions = |body: &serde_json::Value| {
        serde_json::to_string(&serde_json::json!([{
            "operation": "define", "id": "base:brick", "definition": body
        }]))
        .unwrap()
    };
    let source = PackSource::parse(manifest, &definitions(&body)).unwrap();
    assert!(matches!(
        &source.definitions[0],
        DefinitionChange::Define {
            definition: DefinitionBody::Cube { faces, period }, ..
        } if faces[0] == "base:west" && faces[5] == "base:south"
            && period.cells.get() == 8 && period.repeats.get() == 3
    ));
    for count in [5, 7] {
        let mut invalid = body.clone();
        invalid["faces"] = serde_json::json!(vec!["base:surface"; count]);
        assert!(PackSource::parse(manifest, &definitions(&invalid)).is_err());
    }
    for field in ["faces", "period"] {
        let mut invalid = body.clone();
        invalid.as_object_mut().unwrap().remove(field);
        assert!(PackSource::parse(manifest, &definitions(&invalid)).is_err());
    }
    for field in ["cells", "repeats"] {
        let mut invalid = body.clone();
        invalid["period"][field] = 0.into();
        assert!(PackSource::parse(manifest, &definitions(&invalid)).is_err());
    }
    for field in ["properties", "states", "appearance"] {
        let mut invalid = body.clone();
        invalid[field] = serde_json::json!({});
        assert!(PackSource::parse(manifest, &definitions(&invalid)).is_err());
    }
}

#[test]
fn 格式3的schema指纹固定且演进需要同步审视版本() {
    // 黄金值取自实际派生声明。外部字段或解释变化必须同时审视格式版本与这些证据。
    for (name, version, schema, expected) in [
        (
            "manifest",
            SOURCE_FORMAT_VERSION,
            manifest_schema(),
            "3c89b8624c54e606bdcc05118b5ccdc9cf3dddbf7dc868355600f8e5b424b93e",
        ),
        (
            "definitions",
            SOURCE_FORMAT_VERSION,
            definitions_schema(),
            "07f4ec3baf24fca7f1efd656f3a68054c520a537abcebb26878fec60c8752542",
        ),
        (
            "compiled",
            COMPILED_FORMAT_VERSION,
            compiled_schema(),
            "4f99b105da75460b3b151878b035a3ae857867af7209dc9bc96d018be4e17f33",
        ),
    ] {
        assert_eq!(version, 3, "{name} 的黄金证据属于格式 3");
        let fingerprint = blake3::hash(&serde_json::to_vec(&schema).unwrap()).to_hex();
        assert_eq!(
            fingerprint.as_str(),
            expected,
            "{name} Schema 已变化，需要审视版本与规范样例"
        );
    }
}
