//! 格式版本、同源 Schema 和拒绝旧格式的黑盒合同。

use content::{
    COMPILED_FORMAT_VERSION, CompileError, CompiledContent, DefinitionBody, DefinitionChange,
    PackSource, SOURCE_FORMAT_VERSION, compile, compiled_schema, definitions_schema,
    manifest_schema,
};

// Schema、清单与产物共用当前格式版本，编译和加载均拒绝旧版本。
#[test]
fn schemas_and_artifacts_share_current_versions_and_reject_old_formats() {
    assert_eq!((SOURCE_FORMAT_VERSION, COMPILED_FORMAT_VERSION), (4, 4));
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
        r#"{"format_version":4,"id":"base","dependencies":[]}"#,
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
    for version in [1, 2, 3] {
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

// Cube 源显式提供六面与非零有理周期，并拒绝额外状态属性。
#[test]
fn cube_sources_require_six_faces_and_nonzero_period_without_state_fields() {
    let manifest = r#"{"format_version":4,"id":"base","dependencies":[]}"#;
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

// Shape 和 Template 的 Schema 表达有界坐标、非空盒及有限唯一朝向集合。
#[test]
fn shape_and_template_schemas_bound_boxes_and_unique_rotations() {
    for schema in [definitions_schema(), compiled_schema()] {
        let schema = serde_json::to_value(schema).unwrap();
        let coordinate = &schema["$defs"]["LocalCoordinate"];
        assert_eq!(coordinate["type"], "number");
        assert_eq!(coordinate["minimum"], 0.0);
        assert_eq!(coordinate["maximum"], 1.0);
        for field in ["min", "max"] {
            let vector = &schema["$defs"]["ShapeBox"]["properties"][field];
            assert_eq!(vector["minItems"], 3);
            assert_eq!(vector["maxItems"], 3);
            assert_eq!(vector["items"]["$ref"], "#/$defs/LocalCoordinate");
        }
        let definitions = if schema["type"] == "array" {
            &schema["$defs"]["DefinitionBody"]
        } else {
            &schema["$defs"]["CanonicalDefinition"]
        };
        let variants = definitions["oneOf"].as_array().unwrap();
        let shape = variants
            .iter()
            .find(|value| value["properties"]["kind"]["const"] == "shape")
            .unwrap();
        assert_eq!(shape["properties"]["boxes"]["minItems"], 1);
        let template = variants
            .iter()
            .find(|value| value["properties"]["kind"]["const"] == "template")
            .unwrap();
        let rotations = &template["properties"]["rotations"];
        assert_eq!(rotations["minItems"], 1);
        assert_eq!(rotations["maxItems"], 4);
        assert_eq!(rotations["uniqueItems"], true);
        let turns = schema["$defs"]["QuarterTurn"]["oneOf"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value["const"].clone())
            .collect::<Vec<_>>();
        assert_eq!(
            turns,
            serde_json::json!(["r0", "r90", "r180", "r270"])
                .as_array()
                .unwrap()
                .as_slice()
        );
    }
}

// 格式 4 的 Schema 指纹保持固定，声明演进需要同步审视版本和黄金证据。
#[test]
fn format_four_schema_fingerprints_remain_stable() {
    // 黄金值取自实际派生声明。外部字段或解释变化必须同时审视格式版本与这些证据。
    let mut mismatches = Vec::new();
    for (name, version, schema, expected) in [
        (
            "manifest",
            SOURCE_FORMAT_VERSION,
            manifest_schema(),
            "01c8aa7852c3625b75602dccb5125136a41b714740478843a344ac8718f86a84",
        ),
        (
            "definitions",
            SOURCE_FORMAT_VERSION,
            definitions_schema(),
            "6c80c63ad4326fc32f83c73f03cbe6a1a7bec6f09e41fb4007834e4d38ab6b0d",
        ),
        (
            "compiled",
            COMPILED_FORMAT_VERSION,
            compiled_schema(),
            "4b11f60a7ae2f3a5af412019672b75ddd2e861a270eb36a35fb9bbef227ea4f9",
        ),
    ] {
        assert_eq!(version, 4, "{name} 的黄金证据属于格式 4");
        let fingerprint = blake3::hash(&serde_json::to_vec(&schema).unwrap()).to_hex();
        if fingerprint.as_str() != expected {
            mismatches.push((name, fingerprint.to_string(), expected));
        }
    }
    assert!(
        mismatches.is_empty(),
        "Schema 已变化，需要审视版本与规范样例：{mismatches:#?}"
    );
}
