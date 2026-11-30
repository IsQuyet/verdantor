use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};

use serde::{Deserialize, Serialize};

use crate::error::TaskError;

use super::{
    cli::{Options, Scenario},
    process::{self, Budget},
};

#[derive(Deserialize, Serialize)]
pub(super) struct Contract {
    pub schema_version: u32,
    pub profiling_compiled: bool,
    pub memory_compiled: bool,
    pub detailed_compiled: bool,
    pub environment: Environment,
    pub markers: Markers,
    pub identity_interval_ms: u64,
    pub cpu_scenario_test: String,
    pub walk_scenario_test: Option<String>,
    pub gpu_scenario_test: Option<String>,
    pub gpu_timeline_alignment: String,
}

impl Contract {
    pub fn scenario_test(&self, scenario: Scenario) -> Result<&str, TaskError> {
        match scenario {
            Scenario::Cpu128m => Ok(&self.cpu_scenario_test),
            Scenario::Walk128m => self
                .walk_scenario_test
                .as_deref()
                .filter(|name| !name.is_empty())
                .ok_or_else(|| TaskError::Profiling("实际产物未提供 walk_scenario_test".into())),
            Scenario::GpuOffscreen => self
                .gpu_scenario_test
                .as_deref()
                .ok_or_else(|| TaskError::Profiling("实际产物未提供 GPU 场景测试".into())),
            Scenario::App => Err(TaskError::Profiling("正式应用场景无需测试 harness".into())),
        }
    }
}

#[derive(Deserialize, Serialize)]
pub(super) struct Environment {
    pub capture_id: String,
    pub connect_wait_ms: String,
    pub max_connect_wait_ms: u64,
}

#[derive(Deserialize, Serialize)]
pub(super) struct Markers {
    pub begin: String,
    pub end: String,
    pub identity: String,
}

#[derive(Deserialize)]
struct Metadata {
    packages: Vec<Package>,
}

#[derive(Deserialize, Serialize)]
struct Package {
    id: String,
    name: String,
    version: String,
    manifest_path: PathBuf,
    source: Option<String>,
}

#[derive(Serialize)]
pub(super) struct Graph {
    pub native_version: String,
    pub sys_manifest: PathBuf,
    pub sys_version: String,
    pub trace_components: Vec<String>,
    pub host: String,
}

#[derive(Serialize)]
pub(super) struct Artifact {
    pub executable: PathBuf,
    pub executable_blake3: String,
    pub pdb: Option<PathBuf>,
    pub pdb_blake3: Option<String>,
    pub package_id: String,
    pub manifest_path: PathBuf,
    pub source_root: PathBuf,
    pub cargo_profile: String,
    pub compiler_profile: serde_json::Value,
    pub features: Vec<String>,
    pub target: serde_json::Value,
}

pub(super) fn graph(
    root: &Path,
    output: &Path,
    options: &Options,
    budget: &Budget,
) -> Result<Graph, TaskError> {
    let timeout = Duration::from_secs(options.build_seconds);
    let rustc = process::query(
        Command::new("rustc").arg("-vV"),
        output,
        "rustc-version",
        timeout,
        budget,
    )?;
    let host = rustc
        .lines()
        .find_map(|line| line.strip_prefix("host: "))
        .ok_or_else(|| TaskError::Profiling("rustc 未声明 host".into()))?
        .to_owned();
    let mut metadata = Command::new("cargo");
    metadata
        .current_dir(root)
        .args([
            "metadata",
            "--locked",
            "--format-version",
            "1",
            "--filter-platform",
            &host,
            "--no-default-features",
            "--features",
        ])
        .arg(
            options
                .features()
                .iter()
                .map(|feature| format!("client/{feature}"))
                .collect::<Vec<_>>()
                .join(","),
        );
    let data: Metadata = serde_json::from_str(&process::query(
        &mut metadata,
        output,
        "metadata",
        timeout,
        budget,
    )?)
    .map_err(TaskError::Json)?;
    let mut traced = cargo_tree(root, &host);
    feature_args(&mut traced, options);
    let traced = process::query(
        &mut traced,
        output,
        "production-profiling-tree",
        timeout,
        budget,
    )?;
    let traced = parse_tree(&traced)?;
    let baseline = process::query(
        &mut cargo_tree(root, &host),
        output,
        "production-default-tree",
        timeout,
        budget,
    )?;
    let baseline = parse_tree(&baseline)?;
    validate_default(&baseline)?;
    let sys = data
        .packages
        .iter()
        .filter(|package| {
            package.name == "tracy-client-sys"
                && traced.contains_key(&(package.name.clone(), package.version.clone()))
        })
        .collect::<Vec<_>>();
    if sys.len() != 1 {
        return Err(TaskError::Profiling(format!(
            "生产 profiling 图要求唯一 tracy-client-sys，得到 {}",
            sys.len()
        )));
    }
    let sys = sys[0];
    let native_root = sys
        .manifest_path
        .parent()
        .ok_or_else(|| TaskError::Profiling("sys 清单缺少父目录".into()))?;
    let header = native_root.join("tracy/common/TracyVersion.hpp");
    let native_version = native_version(&process::read_text(&header, 65536)?)?;
    let internal = data
        .packages
        .iter()
        .find(|package| {
            package.name == "bevy_internal"
                && traced.contains_key(&(package.name.clone(), package.version.clone()))
        })
        .ok_or_else(|| TaskError::Profiling("生产图缺少 bevy_internal".into()))?;
    let manifest = process::read_text(&internal.manifest_path, 4 * 1024 * 1024)?;
    let trace_components = validate_trace(&manifest, &traced)?;
    Ok(Graph {
        native_version,
        sys_manifest: sys.manifest_path.clone(),
        sys_version: sys.version.clone(),
        trace_components,
        host,
    })
}

type FeatureGraph = BTreeMap<(String, String), BTreeSet<String>>;

fn cargo_tree(root: &Path, host: &str) -> Command {
    let mut command = Command::new("cargo");
    command.current_dir(root).args([
        "tree",
        "--locked",
        "-p",
        "client",
        "--target",
        host,
        "--edges",
        "normal,build",
        "--prefix",
        "none",
        "--format",
        "{p}|{f}",
    ]);
    command
}

fn feature_args(command: &mut Command, options: &Options) {
    if !options.default_features {
        command.arg("--no-default-features");
    }
    command.arg("--features").arg(options.features().join(","));
}

fn parse_tree(text: &str) -> Result<FeatureGraph, TaskError> {
    let mut graph = BTreeMap::new();
    for line in text.lines().filter(|line| !line.is_empty()) {
        let (package, features) = line
            .split_once('|')
            .ok_or_else(|| TaskError::Profiling(format!("cargo tree 行无效：{line}")))?;
        let mut words = package.split_whitespace();
        let name = words
            .next()
            .ok_or_else(|| TaskError::Profiling("空 package".into()))?;
        let version = words
            .next()
            .and_then(|word| word.strip_prefix('v'))
            .ok_or_else(|| TaskError::Profiling(format!("cargo tree 缺少版本：{line}")))?;
        let features = features
            .trim_end_matches(" (*)")
            .split(',')
            .filter(|feature| !feature.is_empty())
            .map(str::to_owned)
            .collect();
        graph.insert((name.into(), version.into()), features);
    }
    Ok(graph)
}

fn validate_default(graph: &FeatureGraph) -> Result<(), TaskError> {
    if graph.keys().any(|(name, _)| {
        matches!(
            name.as_str(),
            "tracy-client" | "tracy-client-sys" | "tracing-tracy"
        )
    }) {
        return Err(TaskError::Profiling(
            "默认 normal/build 生产图包含 Tracy，检查 feature 默认传播".into(),
        ));
    }
    Ok(())
}

fn validate_trace(manifest: &str, graph: &FeatureGraph) -> Result<Vec<String>, TaskError> {
    let document = manifest
        .parse::<toml_edit::DocumentMut>()
        .map_err(|error| TaskError::Profiling(format!("bevy_internal 清单无效：{error}")))?;
    let trace = document
        .get("features")
        .and_then(|features| features.get("trace"))
        .and_then(toml_edit::Item::as_array)
        .ok_or_else(|| TaskError::Profiling("bevy_internal 未声明 features.trace 数组".into()))?;
    let mut components = BTreeSet::new();
    for feature in trace.iter().filter_map(toml_edit::Value::as_str) {
        let Some((dependency, target_feature)) = feature.split_once('/') else {
            continue;
        };
        let dependency = dependency.trim_end_matches('?');
        for ((name, _), enabled) in graph.iter().filter(|((name, _), _)| name == dependency) {
            if !enabled.contains(target_feature) {
                return Err(TaskError::Profiling(format!(
                    "原生 trace 覆盖缺失：{name}/{target_feature}（来自 bevy_internal/features.trace）"
                )));
            }
            components.insert(format!("{name}/{target_feature}"));
        }
    }
    for name in ["bevy_render", "bevy_log"] {
        if !graph
            .iter()
            .any(|((package, _), features)| package == name && features.contains("tracing-tracy"))
        {
            return Err(TaskError::Profiling(format!("{name}/tracing-tracy 未开启")));
        }
    }
    Ok(components.into_iter().collect())
}

fn native_version(header: &str) -> Result<String, TaskError> {
    let mut values = Vec::new();
    for name in ["Major", "Minor", "Patch"] {
        let prefix = format!("constexpr int {name} = ");
        let values_for_name = header
            .lines()
            .filter_map(|line| line.trim().strip_prefix(&prefix))
            .collect::<Vec<_>>();
        if values_for_name.len() != 1 {
            return Err(TaskError::Profiling(format!(
                "TracyVersion.hpp 缺少唯一 {name}"
            )));
        }
        let value = values_for_name[0]
            .trim_end_matches(';')
            .parse::<u32>()
            .map_err(|error| TaskError::Profiling(format!("原生版本无效：{error}")))?;
        values.push(value.to_string());
    }
    Ok(values.join("."))
}

pub(super) fn build(
    root: &Path,
    output: &Path,
    options: &Options,
    test: bool,
    budget: &Budget,
) -> Result<Artifact, TaskError> {
    let mut command = Command::new("cargo");
    command
        .current_dir(root)
        .arg(if test { "test" } else { "build" })
        .args([
            "--locked",
            "-p",
            "client",
            "--bin",
            "verdantor",
            "--profile",
            &options.profile,
            "--message-format",
            "json-render-diagnostics",
        ]);
    if test {
        command.arg("--no-run");
    }
    feature_args(&mut command, options);
    let label = if test { "build-scenario" } else { "build-app" };
    let json = process::query(
        &mut command,
        output,
        label,
        Duration::from_secs(options.build_seconds),
        budget,
    )?;
    let mut artifacts = Vec::new();
    for line in json.lines().filter(|line| !line.is_empty()) {
        let value: serde_json::Value = serde_json::from_str(line).map_err(TaskError::Json)?;
        if value["reason"] == "compiler-artifact"
            && value["target"]["name"] == "verdantor"
            && value["profile"]["test"] == test
            && !value["executable"].is_null()
        {
            artifacts.push(value);
        }
    }
    if artifacts.len() != 1 {
        return Err(TaskError::Profiling(format!(
            "Cargo JSON 要求唯一 executable，得到 {}",
            artifacts.len()
        )));
    }
    artifact(&artifacts[0], &options.profile)
}

pub(super) fn verify_scenario_test(
    executable: &Path,
    name: &str,
    output: &Path,
    options: &Options,
    budget: &Budget,
) -> Result<(), TaskError> {
    let list = process::query(
        Command::new(executable).args(["--list", "--format", "terse"]),
        output,
        "scenario-tests",
        Duration::from_secs(options.connect_seconds),
        budget,
    )?;
    let matches = list
        .lines()
        .filter_map(|line| line.strip_suffix(": test"))
        .filter(|test| *test == name)
        .count();
    if matches != 1 {
        return Err(TaskError::Profiling(format!(
            "实际测试产物的 harness 清单要求唯一场景 {name:?}，得到 {matches}；请核对应用合同与测试名称"
        )));
    }
    Ok(())
}

fn artifact(value: &serde_json::Value, profile: &str) -> Result<Artifact, TaskError> {
    let get_string = |key: &str| {
        value[key]
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| TaskError::Profiling(format!("Cargo artifact 缺少 {key}")))
    };
    let executable = PathBuf::from(get_string("executable")?)
        .canonicalize()
        .map_err(TaskError::Io)?;
    let pdb = executable.with_extension("pdb");
    let pdb = pdb.is_file().then_some(pdb);
    let manifest_path = PathBuf::from(get_string("manifest_path")?);
    let features = serde_json::from_value(value["features"].clone()).map_err(TaskError::Json)?;
    Ok(Artifact {
        executable_blake3: process::hash(&executable)?,
        pdb_blake3: pdb.as_deref().map(process::hash).transpose()?,
        executable,
        pdb,
        package_id: get_string("package_id")?,
        source_root: manifest_path
            .parent()
            .ok_or_else(|| TaskError::Profiling("Cargo 清单缺少源码根目录".into()))?
            .to_path_buf(),
        manifest_path,
        cargo_profile: profile.into(),
        compiler_profile: value["profile"].clone(),
        features,
        target: value["target"].clone(),
    })
}

pub(super) fn contract(
    executable: &Path,
    output: &Path,
    options: &Options,
    budget: &Budget,
) -> Result<Contract, TaskError> {
    let text = process::query(
        Command::new(executable).arg("--profiling-contract"),
        output,
        "application-contract",
        Duration::from_secs(options.connect_seconds),
        budget,
    )?;
    let contract: Contract = serde_json::from_str(&text).map_err(TaskError::Json)?;
    if contract.schema_version != 1
        || !contract.profiling_compiled
        || contract.memory_compiled != options.memory
        || contract.detailed_compiled != options.detailed
    {
        return Err(TaskError::Profiling(
            "实际应用合同 schema/features 与请求不符（capture 也需声明 --memory/--detailed）"
                .into(),
        ));
    }
    if contract.environment.capture_id.is_empty()
        || contract.environment.connect_wait_ms.is_empty()
        || contract.markers.begin.is_empty()
        || contract.markers.end.is_empty()
        || contract.markers.identity.is_empty()
        || contract.cpu_scenario_test.is_empty()
        || contract.identity_interval_ms == 0
    {
        return Err(TaskError::Profiling(
            "实际应用合同缺少必要环境、标记或场景".into(),
        ));
    }
    if options.connect_seconds * 1000 > contract.environment.max_connect_wait_ms {
        return Err(TaskError::Profiling(format!(
            "--connect-seconds 超过应用合同上限 {}ms",
            contract.environment.max_connect_wait_ms
        )));
    }
    if options.scenario == Scenario::GpuOffscreen && contract.gpu_scenario_test.is_none() {
        return Err(TaskError::Profiling(
            "实际产物未提供 gpu_scenario_test（需要 telemetry）".into(),
        ));
    }
    if options.scenario == Scenario::Walk128m {
        contract.scenario_test(options.scenario)?;
    }
    process::write_json(&output.join("application-contract.json"), &contract)?;
    Ok(contract)
}

#[cfg(test)]
mod tests {
    use super::*;

    // 原生版本从 vendored header 解析，缺失或重复定义被拒绝。
    #[test]
    fn native_version_is_derived_from_the_header() {
        let header = "constexpr int Major = 2;\nconstexpr int Minor = 3;\nconstexpr int Patch = 4;";
        assert_eq!(native_version(header).unwrap(), "2.3.4");
        assert!(native_version(&(header.to_owned() + "\nconstexpr int Patch = 5;")).is_err());
    }

    // dev 图的存在与否由调用图边界处理，默认生产图自身必须无 Tracy。
    #[test]
    fn default_production_graph_rejects_native_tracy() {
        let graph =
            parse_tree("client v0.1.0 (local)|default\ntracy-client-sys v0.30.1|enable").unwrap();
        assert!(validate_default(&graph).is_err());
    }

    // 覆盖项从权威 trace 数组派生，实际图中未启用的可选组件自然跳过。
    #[test]
    fn trace_coverage_follows_the_authoritative_feature_list() {
        let manifest = "[features]\ntrace = ['bevy_new?/trace', 'bevy_absent?/trace']";
        let valid = parse_tree("bevy_new v1.0.0|trace\nbevy_log v1.0.0|tracing-tracy\nbevy_render v1.0.0|tracing-tracy").unwrap();
        assert_eq!(
            validate_trace(manifest, &valid).unwrap(),
            ["bevy_new/trace"]
        );
        let invalid = parse_tree(
            "bevy_new v1.0.0|\nbevy_log v1.0.0|tracing-tracy\nbevy_render v1.0.0|tracing-tracy",
        )
        .unwrap();
        assert!(validate_trace(manifest, &invalid).is_err());
    }
}
