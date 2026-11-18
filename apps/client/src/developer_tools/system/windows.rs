use std::collections::HashMap;

use serde::Deserialize;
use wmi::{FilterValue, WMIConnection, build_query};

use super::{
    super::model::{GpuAdapterMemory, ProcessMemory, Reading, Unavailable},
    worker::Provider,
};

/// 连接只在采样线程中构造、使用和析构，不能移动到主线程或 ECS 资源。
pub(super) struct WindowsProvider {
    connection: WMIConnection,
    pid: u32,
    process_query: String,
    gpu_query: String,
}

impl WindowsProvider {
    pub(super) fn connect() -> Result<Self, Unavailable> {
        let pid = std::process::id();
        let process_query = process_query(pid)?;
        let gpu_query = gpu_query(pid)?;
        let connection = WMIConnection::new()
            .map_err(|error| Unavailable::Failed(format!("WMI connection failed: {error}")))?;
        Ok(Self {
            connection,
            pid,
            process_query,
            gpu_query,
        })
    }
}

impl Provider for WindowsProvider {
    fn process_memory(&mut self) -> Reading<ProcessMemory> {
        let result = self
            .connection
            .raw_query::<ProcessRow>(&self.process_query)
            .map_err(|error| {
                Unavailable::Failed(format!(
                    "WMI process memory query for PID {} failed: {error}",
                    self.pid
                ))
            })
            .and_then(|rows| decode_process(&rows, self.pid));
        reading(result)
    }

    fn gpu_memory(&mut self) -> Reading<Vec<GpuAdapterMemory>> {
        let result = self
            .connection
            .raw_query::<GpuRow>(&self.gpu_query)
            .map_err(|error| {
                Unavailable::Failed(format!(
                    "WMI WDDM process memory query for PID {} failed: {error}",
                    self.pid
                ))
            })
            .and_then(|rows| decode_gpu(rows, self.pid));
        reading(result)
    }
}

// 字段和类名由 serde 定义，WQL 的 SELECT 从同一份定义生成。
// CIM_UINT64 字符串先由 wmi 按 CIM 类型解析，serde 再拒绝负数、空值和非整数字段。
#[derive(Debug, Deserialize)]
#[serde(
    rename = "Win32_PerfRawData_PerfProc_Process",
    rename_all = "PascalCase"
)]
struct ProcessRow {
    #[serde(rename = "IDProcess")]
    id_process: u32,
    working_set: u64,
    working_set_peak: u64,
    private_bytes: u64,
    virtual_bytes: u64,
}

#[derive(Debug, Deserialize)]
#[serde(
    rename = "Win32_PerfRawData_GPUPerformanceCounters_GPUProcessMemory",
    rename_all = "PascalCase"
)]
struct GpuRow {
    name: String,
    dedicated_usage: u64,
    shared_usage: u64,
}

fn process_query(pid: u32) -> Result<String, Unavailable> {
    let filters = HashMap::from([("IDProcess".to_owned(), FilterValue::Number(i64::from(pid)))]);
    build_query::<ProcessRow>(Some(&filters)).map_err(|error| {
        Unavailable::Failed(format!("WMI process query construction failed: {error}"))
    })
}

fn gpu_query(pid: u32) -> Result<String, Unavailable> {
    // WQL LIKE 中下划线是通配符，[_] 才能精确限定 pid_ 与 PID 后的分隔符。
    let filters = HashMap::from([(
        "Name".to_owned(),
        FilterValue::StringLike(format!("pid[_]{pid}[_]%")),
    )]);
    build_query::<GpuRow>(Some(&filters)).map_err(|error| {
        Unavailable::Failed(format!("WMI WDDM query construction failed: {error}"))
    })
}

fn decode_process(rows: &[ProcessRow], pid: u32) -> Result<ProcessMemory, Unavailable> {
    let [row] = rows else {
        return Err(Unavailable::Failed(format!(
            "Expected one OS process memory instance for PID {pid}, received {}",
            rows.len()
        )));
    };
    if row.id_process != pid {
        return Err(Unavailable::Failed(format!(
            "WMI returned PID {} for the restricted PID {pid} query",
            row.id_process
        )));
    }
    Ok(ProcessMemory {
        working_set: row.working_set,
        private_commit: row.private_bytes,
        peak_working_set: row.working_set_peak,
        // VirtualBytes 是虚拟地址空间，不是物理驻留或 private commit。
        virtual_bytes: row.virtual_bytes,
    })
}

fn decode_gpu(mut rows: Vec<GpuRow>, pid: u32) -> Result<Vec<GpuAdapterMemory>, Unavailable> {
    if rows.is_empty() {
        return Err(Unavailable::Unsupported(format!(
            "No WDDM GPU process memory instance is available for PID {pid}"
        )));
    }
    let prefix = format!("pid_{pid}_");
    for row in &rows {
        if row.name.strip_prefix(&prefix).is_none_or(str::is_empty) {
            return Err(Unavailable::Failed(format!(
                "WMI returned instance {:?} outside the restricted PID {pid} GPU query",
                row.name
            )));
        }
    }
    rows.sort_unstable_by(|left, right| left.name.cmp(&right.name));
    if let Some(pair) = rows.windows(2).find(|pair| pair[0].name == pair[1].name) {
        return Err(Unavailable::Failed(format!(
            "WMI returned duplicate WDDM process memory instance {:?}",
            pair[0].name
        )));
    }
    // 每个 adapter 实例单独保留，既不合并 adapter，也不与 OS 进程内存求和。
    Ok(rows
        .into_iter()
        .map(|row| GpuAdapterMemory {
            instance: row.name,
            dedicated: row.dedicated_usage,
            shared: row.shared_usage,
        })
        .collect())
}

fn reading<T>(result: Result<T, Unavailable>) -> Reading<T> {
    match result {
        Ok(value) => Reading::Value(value),
        Err(reason) => Reading::Unavailable(reason),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn process_row(pid: u32) -> ProcessRow {
        ProcessRow {
            id_process: pid,
            working_set: 12,
            working_set_peak: 24,
            private_bytes: 36,
            virtual_bytes: 48,
        }
    }

    fn gpu_row(instance: &str, dedicated: u64, shared: u64) -> GpuRow {
        GpuRow {
            name: instance.to_owned(),
            dedicated_usage: dedicated,
            shared_usage: shared,
        }
    }

    // 查询自身 PID，不按进程名匹配，也不先枚举所有进程再过滤。
    #[test]
    fn process_query_selects_only_required_fields_for_the_exact_pid() {
        let query = process_query(321).unwrap();
        assert!(query.contains("FROM Win32_PerfRawData_PerfProc_Process"));
        assert!(query.contains("WHERE IDProcess = 321"));
        assert!(!query.contains('*'));
        for field in [
            "IDProcess",
            "WorkingSet",
            "WorkingSetPeak",
            "PrivateBytes",
            "VirtualBytes",
        ] {
            assert!(query.contains(field), "missing field {field}: {query}");
        }
    }

    // PID 前后分隔符按字面量限定，123 不能匹配 1234 或 pidX123Y。
    #[test]
    fn gpu_query_escapes_literal_pid_separators() {
        let query = gpu_query(123).unwrap();
        assert!(query.contains("FROM Win32_PerfRawData_GPUPerformanceCounters_GPUProcessMemory"));
        assert!(query.contains("WHERE Name LIKE \"pid[_]123[_]%\""));
        assert!(!query.contains('*'));
    }

    // 各 OS 字段保留原单位 bytes 和各自语义，不把虚拟字节归入驻留量。
    #[test]
    fn process_fields_keep_their_independent_meanings() {
        let process = decode_process(&[process_row(99)], 99).unwrap();
        assert_eq!(
            (
                process.working_set,
                process.peak_working_set,
                process.private_commit,
                process.virtual_bytes
            ),
            (12, 24, 36, 48)
        );
    }

    // 没有自身进程实例不能当成零字节成功。
    #[test]
    fn missing_process_instance_is_unavailable() {
        assert!(matches!(
            decode_process(&[], 99),
            Err(Unavailable::Failed(_))
        ));
    }

    // 不能静默选取重复实例中的第一项。
    #[test]
    fn duplicate_process_instances_are_rejected() {
        assert!(matches!(
            decode_process(&[process_row(99), process_row(99)], 99),
            Err(Unavailable::Failed(_))
        ));
    }

    // 即使查询已经限定 PID，边界仍校验返回身份，不能安装其他进程的数据。
    #[test]
    fn mismatched_process_pid_is_rejected() {
        assert!(matches!(
            decode_process(&[process_row(100)], 99),
            Err(Unavailable::Failed(_))
        ));
    }

    // 真零是合法读数，64 位字节值不经过浮点数或有符号窄转换。
    #[test]
    fn zero_and_full_width_unsigned_fields_deserialize_exactly() {
        let row: ProcessRow = serde_json::from_value(json!({
            "IDProcess": 99,
            "WorkingSet": 0,
            "WorkingSetPeak": u64::MAX,
            "PrivateBytes": 0,
            "VirtualBytes": u64::MAX,
        }))
        .unwrap();
        let process = decode_process(&[row], 99).unwrap();
        assert_eq!(process.working_set, 0);
        assert_eq!(process.virtual_bytes, u64::MAX);
    }

    // 网络/系统提供的负数、浮点数和空字段都不是有效的字节计数。
    #[test]
    fn invalid_numeric_fields_are_not_coerced_or_defaulted() {
        for invalid in [
            json!(-1),
            json!(1.5),
            json!(null),
            json!("18446744073709551616"),
        ] {
            assert!(
                serde_json::from_value::<GpuRow>(json!({
                    "Name": "pid_99_luid_0x0_0x1_phys_0",
                    "DedicatedUsage": invalid,
                    "SharedUsage": 0,
                }))
                .is_err()
            );
        }
        assert!(u64::deserialize(wmi::Variant::I8(-1)).is_err());
        assert!(u64::deserialize(wmi::Variant::R8(1.5)).is_err());
        assert!(u64::deserialize(wmi::Variant::Null).is_err());
    }

    // 缺实例和实例中测得零字节是两种状态。
    #[test]
    fn missing_gpu_instances_are_unavailable_instead_of_an_empty_success() {
        assert!(matches!(
            decode_gpu(vec![], 99),
            Err(Unavailable::Unsupported(_))
        ));
    }

    // 同一个进程的不同 adapter 保留各自身份与 dedicated/shared，禁止自动汇总。
    #[test]
    fn gpu_adapters_remain_separate_and_real_zero_is_preserved() {
        let adapters = decode_gpu(
            vec![
                gpu_row("pid_99_luid_0x0_0x2_phys_0", 10, 20),
                gpu_row("pid_99_luid_0x0_0x1_phys_0", 0, 0),
            ],
            99,
        )
        .unwrap();
        assert_eq!(adapters.len(), 2);
        assert_eq!(adapters[0].instance, "pid_99_luid_0x0_0x1_phys_0");
        assert_eq!((adapters[0].dedicated, adapters[0].shared), (0, 0));
        assert_eq!((adapters[1].dedicated, adapters[1].shared), (10, 20));
    }

    // LIKE 防护之外仍验证返回的完整 PID 前缀，不扫描或接纳其他进程实例。
    #[test]
    fn gpu_instances_from_other_pids_are_rejected() {
        for instance in ["pid_990_luid_a", "pidX99Yluid_a", "pid_99_"] {
            assert!(matches!(
                decode_gpu(vec![gpu_row(instance, 1, 2)], 99),
                Err(Unavailable::Failed(_))
            ));
        }
    }

    // 重复 adapter 实例不是两块独立分配，不能重复计数。
    #[test]
    fn duplicate_gpu_adapter_instances_are_rejected() {
        let instance = "pid_99_luid_0x0_0x1_phys_0";
        assert!(matches!(
            decode_gpu(vec![gpu_row(instance, 1, 2), gpu_row(instance, 3, 4)], 99),
            Err(Unavailable::Failed(_))
        ));
    }
}
