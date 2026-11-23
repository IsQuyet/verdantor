"""运行 CI 命令并采样宿主资源；数值表示整机使用量，采样峰值供容量判断。"""

import argparse
import ctypes
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


def linux_memory(text: str) -> tuple[int, int]:
    """从 Linux meminfo 取得物理总量与可用量，单位统一为字节。"""
    fields = dict(line.split(":", 1) for line in text.splitlines() if ":" in line)
    values = []
    for name in ("MemTotal", "MemAvailable"):
        parts = fields[name].split()
        if len(parts) != 2 or parts[1] != "kB":
            raise ValueError(f"无效的 {name}: {fields[name]}")
        values.append(int(parts[0]) * 1024)
    total, available = values
    if not 0 <= available <= total:
        raise ValueError("物理内存的可用量超出总量")
    return total, available


def system_memory() -> tuple[int, int]:
    if os.name != "nt":
        return linux_memory(Path("/proc/meminfo").read_text(encoding="ascii"))

    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_uint32),
            ("load", ctypes.c_uint32),
            ("total_physical", ctypes.c_uint64),
            ("available_physical", ctypes.c_uint64),
            ("total_pagefile", ctypes.c_uint64),
            ("available_pagefile", ctypes.c_uint64),
            ("total_virtual", ctypes.c_uint64),
            ("available_virtual", ctypes.c_uint64),
            ("available_extended_virtual", ctypes.c_uint64),
        ]

    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    query = ctypes.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx
    query.argtypes = [ctypes.POINTER(MemoryStatus)]
    query.restype = ctypes.c_int
    if not query(ctypes.byref(status)):
        raise ctypes.WinError(ctypes.get_last_error())
    return status.total_physical, status.available_physical


@dataclass
class Report:
    command: list[str]
    cpu_count: int | None
    cache_hit: str
    status: str = "running"
    exit_code: int | None = None
    elapsed_seconds: float = 0.0
    samples: int = 0
    total_memory_bytes: int = 0
    peak_system_used_memory_bytes: int = 0
    disk_total_bytes: int = 0
    initial_disk_free_bytes: int = 0
    minimum_disk_free_bytes: int = 0
    final_disk_free_bytes: int = 0

    def sample(self, volume: Path) -> None:
        total, available = system_memory()
        disk = shutil.disk_usage(volume)
        if self.samples == 0:
            self.initial_disk_free_bytes = disk.free
            self.minimum_disk_free_bytes = disk.free
        self.samples += 1
        self.total_memory_bytes = total
        self.peak_system_used_memory_bytes = max(
            self.peak_system_used_memory_bytes, total - available
        )
        self.disk_total_bytes = disk.total
        self.minimum_disk_free_bytes = min(self.minimum_disk_free_bytes, disk.free)
        self.final_disk_free_bytes = disk.free

    def save(self, output: Path) -> None:
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")
        temporary.replace(output)


def measure(command: list[str], output: Path, interval: float = 2.0) -> int:
    if interval <= 0:
        raise ValueError("采样间隔必须为正数")
    output.parent.mkdir(parents=True, exist_ok=True)
    report = Report(command, os.cpu_count(), os.environ.get("CARGO_CACHE_HIT", "unknown"))
    volume = Path.cwd()
    started = time.monotonic()
    report.sample(volume)
    report.save(output)
    try:
        process = subprocess.Popen(command)
    except OSError:
        report.status = "start_failed"
        report.elapsed_seconds = time.monotonic() - started
        report.save(output)
        raise
    # 采样或保存失败时，仍由当前调用等待自己启动的命令结束。
    with process:
        while True:
            try:
                code = process.wait(timeout=interval)
            except subprocess.TimeoutExpired:
                report.elapsed_seconds = time.monotonic() - started
                report.sample(volume)
                report.save(output)
            else:
                break
    report.exit_code = code
    report.status = "succeeded" if code == 0 else "failed"
    report.elapsed_seconds = time.monotonic() - started
    report.sample(volume)
    report.save(output)
    print(json.dumps(asdict(report)), flush=True)
    return code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("请在 -- 后提供要运行的命令")
    return measure(command, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
