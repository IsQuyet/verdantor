use std::{
    process::{Command, Stdio},
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use compute::{ComputeExecutor, ComputeTask, TaskEvent};
use crossbeam_channel::TryRecvError;
use rayon::{ThreadPool, ThreadPoolBuilder};

pub(super) const COMPLETION_TIMEOUT: Duration = Duration::from_secs(5);
const ENTERED: &str = "VERDANTOR_COMPUTE_TEST_ENTERED::";

#[track_caller]
pub(super) fn receive<K: Copy + Send + 'static, T: ComputeTask>(
    executor: &ComputeExecutor<K, T>,
) -> TaskEvent<K, T::Output> {
    let started = Instant::now();
    loop {
        match executor.try_receive() {
            Ok(event) => return event,
            Err(TryRecvError::Empty) if started.elapsed() < COMPLETION_TIMEOUT => {
                thread::yield_now();
            }
            Err(error) => panic!(
                "计算回报等待结束：site={} task_type={} elapsed={:?} limit={COMPLETION_TIMEOUT:?} receive={error:?} accepted={} remaining={} failed={}",
                std::panic::Location::caller(),
                std::any::type_name::<T>(),
                started.elapsed(),
                executor.accepted(),
                executor.remaining(),
                executor.is_failed(),
            ),
        }
    }
}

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
