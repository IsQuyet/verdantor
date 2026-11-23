"""资源采样与命令退出状态的合同测试。"""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from runner_resources import Report, linux_memory, measure


class ResourceTests(unittest.TestCase):
    # Linux 物理总量和可用量按 kB 字段转换为字节。
    def test_linux_memory_preserves_total_and_available(self):
        self.assertEqual(
            linux_memory("MemTotal: 1000 kB\nMemAvailable: 400 kB\nOther: 1 kB\n"),
            (1024000, 409600),
        )

    # 缺字段、单位错误和超出总量都明确暴露采样故障。
    def test_linux_memory_rejects_invalid_inputs(self):
        for text in (
            "MemTotal: 1000 kB\n",
            "MemTotal: 1000 MB\nMemAvailable: 400 kB\n",
            "MemTotal: 100 kB\nMemAvailable: 400 kB\n",
        ):
            with self.subTest(text=text), self.assertRaises((KeyError, ValueError)):
                linux_memory(text)

    # 内存峰值与磁盘低水位由同一组采样维护，初值和终值分别保留。
    def test_report_aggregates_sample_extrema(self):
        report = Report(["cargo", "test"], 4, "false")
        with patch("runner_resources.system_memory", side_effect=[(100, 80), (100, 30)]), patch(
            "runner_resources.shutil.disk_usage",
            side_effect=[shutil_usage(1000, 300, 700), shutil_usage(1000, 500, 500)],
        ):
            report.sample(Path.cwd())
            report.sample(Path.cwd())
        self.assertEqual(report.samples, 2)
        self.assertEqual(report.peak_system_used_memory_bytes, 70)
        self.assertEqual(report.initial_disk_free_bytes, 700)
        self.assertEqual(report.minimum_disk_free_bytes, 500)
        self.assertEqual(report.final_disk_free_bytes, 500)

    # 成功和失败命令的退出码均原样传递，最终结果写为可解析的结构化报告。
    def test_command_results_preserve_exit_codes(self):
        with tempfile.TemporaryDirectory() as directory:
            for code in (0, 7):
                with self.subTest(code=code):
                    output = Path(directory) / f"result-{code}.json"
                    result = measure([sys.executable, "-c", f"raise SystemExit({code})"], output)
                    report = json.loads(output.read_text(encoding="utf-8"))
                    self.assertEqual(result, code)
                    self.assertEqual(report["exit_code"], code)
                    self.assertEqual(report["status"], "succeeded" if code == 0 else "failed")
                    self.assertGreaterEqual(report["samples"], 2)
                    self.assertGreater(report["total_memory_bytes"], 0)
                    self.assertFalse(output.with_suffix(".json.tmp").exists())

    # 命令行入口将分隔符后的参数原样交给子进程，并保留失败退出码。
    def test_cli_preserves_arguments_and_failure_status(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            command = [sys.executable, "-c", "raise SystemExit(7)"]
            result = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("runner_resources.py")),
                    "--output",
                    str(output),
                    "--",
                    *command,
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 7, result.stderr)
            self.assertEqual(json.loads(output.read_text())["command"], command)

    # 子进程未启动时保留明确状态，并向调用者抛出原始启动异常。
    def test_spawn_failures_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            with patch("runner_resources.subprocess.Popen", side_effect=FileNotFoundError), self.assertRaises(
                FileNotFoundError
            ):
                measure(["missing-command"], output)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "start_failed")
            self.assertIsNone(report["exit_code"])

    # 长命令在完成前更新采样，最终仍以真实退出码结束。
    def test_timeouts_sample_until_the_command_finishes(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            with patch("runner_resources.subprocess.Popen") as spawn:
                spawn.return_value.wait.side_effect = [subprocess.TimeoutExpired("cargo", 2), 0]
                self.assertEqual(measure(["cargo", "test"], output), 0)
            self.assertEqual(json.loads(output.read_text())["samples"], 3)


# 模拟磁盘结果保留标准库的字段形状。
def shutil_usage(total, used, free):
    from collections import namedtuple

    return namedtuple("DiskUsage", "total used free")(total, used, free)


if __name__ == "__main__":
    unittest.main()
