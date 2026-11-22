use std::{collections::BTreeSet, fs, path::Path, process::Command, time::Duration};

use serde::Serialize;

use crate::error::TaskError;

use super::{
    build::Contract,
    cli::Options,
    native::Tools,
    process::{self, Budget},
};

// 原生 exporter 原样拼接字段；TAB 避开常见逗号，双引号不承担转义语义。
const EXPORT_SEPARATOR: u8 = b'\t';

#[derive(Default, Serialize)]
pub(super) struct Evidence {
    pub readable: bool,
    pub cpu_zones: u64,
    pub gpu_zones: u64,
    pub gpu_zero_duration_zones: u64,
    pub messages: u64,
    pub plots: u64,
    pub zone_names: BTreeSet<String>,
    pub gpu_zone_names: BTreeSet<String>,
    pub threads: BTreeSet<String>,
    pub cpu_zones_with_fields: u64,
    pub identity_matches: u64,
    pub identity_span_ns: u64,
    pub begin_matches: u64,
    pub end_matches: u64,
    pub lifecycle_complete: bool,
    pub lifecycle_outcome: Option<String>,
    pub failures: Vec<String>,
}

struct Message {
    text: String,
    time: u64,
}

pub(super) fn export(
    output: &Path,
    tools: &Tools,
    options: &Options,
    budget: &Budget,
    contract: &Contract,
    capture_id: &str,
    pid: u32,
) -> Evidence {
    let mut evidence = Evidence::default();
    let exports: &[(&str, &[&str])] = &[
        ("cpu", &["-u"]),
        ("gpu", &["-g"]),
        ("messages", &["-m"]),
        ("plots", &["-u", "-p"]),
    ];
    let mut all_readable = true;
    for (name, args) in exports {
        if let Err(error) = export_one(output, tools, options, budget, name, args) {
            all_readable = false;
            evidence.failures.push(error.to_string());
        }
    }
    for (index, name) in options.plots.iter().enumerate() {
        if let Err(error) = export_one(
            output,
            tools,
            options,
            budget,
            &format!("plot-{index}"),
            &["-u", "-p", "-f", name],
        ) {
            all_readable = false;
            evidence.failures.push(error.to_string());
        }
    }
    if all_readable {
        let result = (|| {
            read_cpu(&output.join("cpu.csv"), &mut evidence)?;
            read_gpu(&output.join("gpu.csv"), &mut evidence)?;
            evidence.plots = read_plots(&output.join("plots.csv"))?;
            let messages = read_messages(&output.join("messages.csv"))?;
            evidence.messages = u64::try_from(messages.len())
                .map_err(|error| TaskError::Profiling(error.to_string()))?;
            evaluate_messages(&messages, contract, capture_id, pid, &mut evidence);
            Ok::<(), TaskError>(())
        })();
        match result {
            Ok(()) => evidence.readable = true,
            Err(error) => evidence.failures.push(error.to_string()),
        }
    }
    evidence
}

fn export_one(
    output: &Path,
    tools: &Tools,
    options: &Options,
    budget: &Budget,
    name: &str,
    args: &[&str],
) -> Result<(), TaskError> {
    let label = format!("export-{name}");
    let status = process::execute(
        Command::new(&tools.csvexport.path)
            .args(args)
            .arg("-s")
            .arg(char::from(EXPORT_SEPARATOR).to_string())
            .arg(output.join("capture.tracy")),
        output,
        &label,
        Duration::from_secs(options.finish_seconds),
        budget,
    )?;
    fs::rename(
        output.join(format!("{label}.stdout.log")),
        output.join(format!("{name}.csv")),
    )
    .map_err(TaskError::Io)?;
    if !status.success() {
        return Err(TaskError::CommandFailed {
            command: label,
            status,
        });
    }
    Ok(())
}

fn reader(path: &Path, expected: &[&str]) -> Result<csv::Reader<fs::File>, TaskError> {
    let mut reader = csv::ReaderBuilder::new()
        .delimiter(EXPORT_SEPARATOR)
        .quoting(false)
        .flexible(false)
        .from_path(path)
        .map_err(TaskError::Csv)?;
    let headers = reader.headers().map_err(TaskError::Csv)?;
    if !headers.iter().eq(expected.iter().copied()) {
        return Err(TaskError::Profiling(format!(
            "{} 原生 CSV 表头不匹配：{headers:?}",
            path.display()
        )));
    }
    Ok(reader)
}

fn read_cpu(path: &Path, evidence: &mut Evidence) -> Result<(), TaskError> {
    let mut reader = reader(
        path,
        &[
            "name",
            "src_file",
            "src_line",
            "ns_since_start",
            "exec_time_ns",
            "thread",
            "value",
        ],
    )?;
    for record in reader.records() {
        let record = record.map_err(TaskError::Csv)?;
        integer(&record[2], "src_line")?;
        integer(&record[3], "ns_since_start")?;
        integer(&record[4], "exec_time_ns")?;
        if record[0].is_empty() || record[5].is_empty() {
            return Err(TaskError::Profiling("CPU zone 缺少名称或线程".into()));
        }
        evidence.cpu_zones += 1;
        evidence.zone_names.insert(record[0].into());
        evidence.threads.insert(record[5].into());
        if !record[6].is_empty() {
            evidence.cpu_zones_with_fields += 1;
        }
    }
    Ok(())
}

fn read_gpu(path: &Path, evidence: &mut Evidence) -> Result<(), TaskError> {
    let mut reader = reader(
        path,
        &[
            "name",
            "src_file",
            "Time from start of program",
            "GPU execution time",
        ],
    )?;
    for record in reader.records() {
        let record = record.map_err(TaskError::Csv)?;
        integer(&record[2], "GPU start")?;
        let duration = integer(&record[3], "GPU duration")?;
        if record[0].is_empty() {
            return Err(TaskError::Profiling("GPU zone 缺少名称".into()));
        }
        if duration == 0 {
            evidence.gpu_zero_duration_zones += 1;
        } else {
            evidence.gpu_zones += 1;
            evidence.gpu_zone_names.insert(record[0].into());
        }
    }
    Ok(())
}

fn read_plots(path: &Path) -> Result<u64, TaskError> {
    let mut reader = reader(
        path,
        &[
            "name",
            "src_file",
            "src_line",
            "ns_since_start",
            "exec_time_ns",
            "thread",
            "value",
        ],
    )?;
    let mut count = 0;
    for record in reader.records() {
        let record = record.map_err(TaskError::Csv)?;
        integer(&record[3], "plot/zone start")?;
        if record[2].is_empty() && record[4].is_empty() && record[5].is_empty() {
            let value = record[6]
                .parse::<f64>()
                .map_err(|error| TaskError::Profiling(format!("plot value 无效：{error}")))?;
            if !value.is_finite() {
                return Err(TaskError::Profiling("plot value 必须有限".into()));
            }
            count += 1;
        }
    }
    Ok(count)
}

fn read_messages(path: &Path) -> Result<Vec<Message>, TaskError> {
    let mut reader = reader(path, &["MessageName", "total_ns"])?;
    reader
        .records()
        .map(|record| {
            let record = record.map_err(TaskError::Csv)?;
            Ok(Message {
                text: record[0].into(),
                time: integer(&record[1], "message time")?,
            })
        })
        .collect()
}

fn integer(value: &str, name: &str) -> Result<u64, TaskError> {
    value
        .parse()
        .map_err(|error| TaskError::Profiling(format!("{name} 无效：{error}")))
}

fn field<'a>(text: &'a str, name: &str) -> Option<&'a str> {
    text.split(", ").skip(1).find_map(|field| {
        let (key, value) = field.split_once(" = ")?;
        (key == name).then_some(value)
    })
}

fn marker(text: &str, marker: &str) -> bool {
    text.split(", ").next() == Some(marker)
}

fn evaluate_messages(
    messages: &[Message],
    contract: &Contract,
    capture_id: &str,
    pid: u32,
    evidence: &mut Evidence,
) {
    let pid = pid.to_string();
    let owns_id = |message: &&Message| field(&message.text, "capture_id") == Some(capture_id);
    let begins = messages
        .iter()
        .filter(owns_id)
        .filter(|message| {
            marker(&message.text, &contract.markers.begin)
                && field(&message.text, "pid") == Some(pid.as_str())
        })
        .collect::<Vec<_>>();
    let ends = messages
        .iter()
        .filter(owns_id)
        .filter(|message| marker(&message.text, &contract.markers.end))
        .collect::<Vec<_>>();
    let identities: Vec<_> = messages
        .iter()
        .filter(owns_id)
        .filter(|message| {
            marker(&message.text, &contract.markers.identity)
                && field(&message.text, "pid") == Some(pid.as_str())
        })
        .collect();
    evidence.identity_matches = identities.len() as u64;
    if let Some((first, last)) = identities
        .iter()
        .map(|message| message.time)
        .min()
        .zip(identities.iter().map(|message| message.time).max())
    {
        evidence.identity_span_ns = last - first;
    }
    evidence.begin_matches = begins.len() as u64;
    evidence.end_matches = ends.len() as u64;
    if let ([begin], [end]) = (begins.as_slice(), ends.as_slice()) {
        evidence.lifecycle_outcome = field(&end.text, "outcome").map(str::to_owned);
        evidence.lifecycle_complete = begin.time <= end.time
            && matches!(
                evidence.lifecycle_outcome.as_deref(),
                Some("succeeded" | "failed")
            );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn contract() -> Contract {
        serde_json::from_value(serde_json::json!({
            "schema_version": 1, "profiling_compiled": true, "memory_compiled": false, "detailed_compiled": false,
            "environment": {"capture_id": "ID", "connect_wait_ms": "WAIT", "max_connect_wait_ms": 1000},
            "markers": {"begin": "start", "end": "end", "identity": "identity"},
            "identity_interval_ms": 1000,
            "cpu_scenario_test": "cpu", "gpu_scenario_test": null, "gpu_timeline_alignment": "approximate"
        })).unwrap()
    }

    // 原生 TAB 格式保留字段内逗号及前导双引号，双引号不解释为转义标记。
    #[test]
    fn cpu_csv_retains_quoted_fields() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("cpu.csv");
        let header = "name\tsrc_file\tsrc_line\tns_since_start\texec_time_ns\tthread\tvalue";
        let value = "\"quoted\" key=a, batch={first:1, second:2}";
        fs::write(
            &path,
            format!("{header}\nzone\tfile.rs\t1\t10\t20\tworker\t{value}\n"),
        )
        .unwrap();
        let fields = reader(&path, &header.split('\t').collect::<Vec<_>>())
            .unwrap()
            .records()
            .next()
            .unwrap()
            .unwrap();
        assert_eq!(&fields[6], value);
        let mut evidence = Evidence::default();
        read_cpu(&path, &mut evidence).unwrap();
        assert_eq!((evidence.cpu_zones, evidence.cpu_zones_with_fields), (1, 1));
    }

    // 字段含选定分隔符时明确拒绝，保留严格列数约束。
    #[test]
    fn native_separator_collisions_are_rejected() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("cpu.csv");
        fs::write(&path, "name\tsrc_file\tsrc_line\tns_since_start\texec_time_ns\tthread\tvalue\nzone\tfile.rs\t1\t10\t20\tworker\tkey=a\tunexpected\n").unwrap();
        assert!(read_cpu(&path, &mut Evidence::default()).is_err());
    }

    // 用官方工具对实际 CPU trace 的四类 TAB 导出验证本工具完整读取路径。
    #[test]
    #[ignore = "需要 XTASK_NATIVE_EXPORT_FIXTURE_DIRECTORY 指向官方四类实际导出"]
    fn cpu_native_tab_exports_are_readable() {
        let root = std::path::PathBuf::from(
            std::env::var_os("XTASK_NATIVE_EXPORT_FIXTURE_DIRECTORY").unwrap(),
        );
        let mut evidence = Evidence::default();
        read_cpu(&root.join("cpu.tsv"), &mut evidence).unwrap();
        read_gpu(&root.join("gpu.tsv"), &mut evidence).unwrap();
        evidence.plots = read_plots(&root.join("plots.tsv")).unwrap();
        evidence.messages = read_messages(&root.join("messages.tsv")).unwrap().len() as u64;
        assert!(evidence.cpu_zones > 0 && evidence.messages > 0 && evidence.plots > 0);
        println!(
            "{}",
            serde_json::json!({"readable": true,
            "cpu_zones": evidence.cpu_zones, "gpu_zones": evidence.gpu_zones,
            "messages": evidence.messages, "plots": evidence.plots,
            "threads": evidence.threads, "cpu_zones_with_fields": evidence.cpu_zones_with_fields,
            "scope": "native export readability only; lifecycle and pipeline coverage are not evaluated"})
        );
    }

    // 损坏表头、列数和数值均作为可读性失败，不用文件非空替代证据。
    #[test]
    fn malformed_csv_is_rejected() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("messages.csv");
        fs::write(&path, "MessageName\ttotal_ns\nend\tNaN\n").unwrap();
        assert!(read_messages(&path).is_err());
        fs::write(&path, "MessageName\ttotal_ns\nend\t1\textra\n").unwrap();
        assert!(read_messages(&path).is_err());
    }

    // 相同 marker 的其他进程和其他 capture_id 均无法满足本次生命周期。
    #[test]
    fn lifecycle_requires_identity_order_and_normal_outcome() {
        let messages = vec![
            Message {
                text: "start, capture_id = ours, pid = 77".into(),
                time: 2,
            },
            Message {
                text: "identity, capture_id = ours, pid = 77".into(),
                time: 3,
            },
            Message {
                text: "end, capture_id = ours, outcome = succeeded".into(),
                time: 4,
            },
        ];
        let mut evidence = Evidence::default();
        evaluate_messages(&messages, &contract(), "ours", 77, &mut evidence);
        assert!(evidence.lifecycle_complete);
        assert_eq!(evidence.identity_matches, 1);
        let mut wrong = Evidence::default();
        evaluate_messages(&messages, &contract(), "ours", 7, &mut wrong);
        assert!(!wrong.lifecycle_complete);
        assert_eq!(wrong.identity_matches, 0);
    }

    // aborted 明确保留为截断生命周期，正常失败与程序退出由上层分开报告。
    #[test]
    fn aborted_end_does_not_complete_the_lifecycle() {
        let messages = vec![
            Message {
                text: "start, capture_id = ours, pid = 1".into(),
                time: 1,
            },
            Message {
                text: "end, capture_id = ours, outcome = aborted".into(),
                time: 2,
            },
        ];
        let mut evidence = Evidence::default();
        evaluate_messages(&messages, &contract(), "ours", 1, &mut evidence);
        assert!(!evidence.lifecycle_complete);
    }
}
