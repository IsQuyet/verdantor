use std::{
    process::{Command, Stdio},
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use rayon::{ThreadPool, ThreadPoolBuilder};

const ENTERED: &str = "VERDANTOR_COMPUTE_TEST_ENTERED::";

pub(super) fn pool(threads: usize) -> Arc<ThreadPool> {
    Arc::new(
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap(),
    )
}

fn harness_name(function_path: &str) -> &str {
    function_path.split_once("::").unwrap().1
}

pub(super) fn isolated(function_path: &str, flag: &str) -> bool {
    let name = harness_name(function_path);
    if std::env::var_os(flag).is_some() {
        println!("{ENTERED}{name}");
        return false;
    }
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name, "--nocapture"])
        .env(flag, "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            let output = child.wait_with_output().unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                status.success(),
                "子进程异常退出 {status}：{stdout}{stderr}"
            );
            assert!(
                stdout.contains(&format!("{ENTERED}{name}")),
                "子进程没有实际进入目标测试 {name}：{stdout}{stderr}"
            );
            return true;
        }
        if Instant::now() >= deadline {
            child.kill().unwrap();
            let output = child.wait_with_output().unwrap();
            panic!(
                "组合故障处理超时：{}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        thread::sleep(Duration::from_millis(10));
    }
}

#[cfg(test)]
mod tests {
    use super::harness_name;

    // 只去掉 target 的 crate 名，保留所有模块层级以匹配测试框架的精确名称。
    #[test]
    fn subprocess_filter_preserves_nested_module_paths() {
        assert_eq!(
            harness_name("contracts::failures::nested::case"),
            "failures::nested::case"
        );
    }
}
