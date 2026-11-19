//! 文件、累计输入、包数量与产物的接纳预算。

use std::fs;

use content::ContentLimits;
use content_io::{LoadError, LoadLimit, LoadLimits, load_artifact, load_packs};
use serde_json::json;

use super::fixtures::pack;

// 单文件与总输入预算均在接纳编译结果之前拒绝。
#[test]
fn source_file_and_total_input_budgets_reject_before_accepting_compiled_results() {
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

// 包数和编译产物文件字节同样有界。
#[test]
fn pack_counts_and_artifact_file_bytes_are_bounded() {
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
