use std::{ffi::OsString, io::Write};

use serde::Serialize;

use crate::{error::ProfilingError, limits::PROFILING_MAX_CONNECT_WAIT_MS};

pub(super) const CAPTURE_ID_ENV: &str = "VERDANTOR_PROFILE_CAPTURE_ID";
pub(super) const CONNECT_WAIT_ENV: &str = "VERDANTOR_PROFILE_CONNECT_WAIT_MS";
#[cfg(feature = "profiling")]
pub(super) const TARGET: &str = "verdantor::profiling";
pub(super) const CAPTURE_BEGIN: &str = "profiling.capture.begin";
pub(super) const CAPTURE_END: &str = "profiling.capture.end";
pub(super) const CAPTURE_IDENTITY: &str = "profiling.capture.identity";
pub(super) const IDENTITY_INTERVAL_MS: u64 = 1_000;
pub(super) const CPU_SCENARIO: &str = "tests::profiling::cpu::cpu_128m_pipeline";
const WALK_SCENARIO: &str = "tests::profiling::walking::walking_128m_pipeline";

#[derive(Serialize)]
struct Contract {
    schema_version: u32,
    profiling_compiled: bool,
    memory_compiled: bool,
    detailed_compiled: bool,
    environment: Environment,
    markers: Markers,
    identity_interval_ms: u64,
    cpu_scenario_test: &'static str,
    walk_scenario_test: &'static str,
    gpu_scenario_test: Option<&'static str>,
    gpu_timeline_alignment: &'static str,
}

#[derive(Serialize)]
struct Environment {
    capture_id: &'static str,
    connect_wait_ms: &'static str,
    max_connect_wait_ms: u64,
}

#[derive(Serialize)]
struct Markers {
    begin: &'static str,
    end: &'static str,
    identity: &'static str,
}

fn describe() -> Contract {
    Contract {
        schema_version: 1,
        profiling_compiled: cfg!(feature = "profiling"),
        memory_compiled: cfg!(feature = "profiling-memory"),
        detailed_compiled: cfg!(feature = "profiling-detailed"),
        environment: Environment {
            capture_id: CAPTURE_ID_ENV,
            connect_wait_ms: CONNECT_WAIT_ENV,
            max_connect_wait_ms: PROFILING_MAX_CONNECT_WAIT_MS,
        },
        markers: Markers {
            begin: CAPTURE_BEGIN,
            end: CAPTURE_END,
            identity: CAPTURE_IDENTITY,
        },
        identity_interval_ms: IDENTITY_INTERVAL_MS,
        cpu_scenario_test: CPU_SCENARIO,
        walk_scenario_test: WALK_SCENARIO,
        gpu_scenario_test: cfg!(all(feature = "profiling", feature = "telemetry"))
            .then_some("tests::profiling::gpu::offscreen_tracy_and_source_frames"),
        gpu_timeline_alignment: "Bevy RenderQueue uses approximate CPU/GPU frame alignment; source-frame identity is provided by the telemetry report",
    }
}

/// 工具从实际产物读取环境变量和标记合同，避免在工具中独立维护这些值。
pub(crate) fn print_contract(args: &[OsString]) -> Result<bool, ProfilingError> {
    if args.len() != 1 || args[0] != "--profiling-contract" {
        return Ok(false);
    }
    let mut output = std::io::stdout().lock();
    serde_json::to_writer(&mut output, &describe()).map_err(ProfilingError::ContractJson)?;
    writeln!(output).map_err(ProfilingError::ContractIo)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    // 描述来自当前构建及同一组常量，采集器与应用无需各自维护标记和环境变量。
    #[test]
    fn description_uses_the_runtime_contract_and_compiled_capabilities() {
        let description = describe();
        assert_eq!(description.profiling_compiled, cfg!(feature = "profiling"));
        assert_eq!(description.environment.capture_id, CAPTURE_ID_ENV);
        assert_eq!(description.markers.end, CAPTURE_END);
        assert_eq!(
            description.environment.max_connect_wait_ms,
            PROFILING_MAX_CONNECT_WAIT_MS
        );
        let json = serde_json::to_value(description).unwrap();
        assert_eq!(json["cpu_scenario_test"], CPU_SCENARIO);
        assert_eq!(json["walk_scenario_test"], WALK_SCENARIO);
    }

    // 合同导出仅接收独立开关，混合参数继续由正式命令行解析器判断。
    #[test]
    fn contract_switch_does_not_consume_normal_application_arguments() {
        assert!(!print_contract(&[]).unwrap());
        assert!(
            !print_contract(&["--profiling-contract".into(), "--view-distance".into()]).unwrap()
        );
    }
}
