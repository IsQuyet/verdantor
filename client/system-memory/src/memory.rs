use serde::Serialize;

/// 当前进程从操作系统计数器读取的内存视角。
#[derive(Debug, Clone, Serialize)]
pub struct ProcessMemory {
    /// 进程工作集 / RSS（字节）。
    pub working_set: u64,
    /// 进程私有提交字节数。
    pub private_commit: u64,
    /// 进程历史峰值工作集（字节）。
    pub peak_working_set: u64,
    /// 进程虚拟地址空间保留量（字节）。
    pub virtual_bytes: u64,
}

/// WDDM 按 GPU 适配器实例上报的本进程显存使用量。
#[derive(Debug, Clone, Serialize)]
pub struct GpuAdapterMemory {
    /// WDDM 计数器实例名（包含 PID 与 LUID）。
    pub instance: String,
    /// 专用显存占用（字节）。
    pub dedicated: u64,
    /// 共享系统内存占用（字节）。
    pub shared: u64,
}
