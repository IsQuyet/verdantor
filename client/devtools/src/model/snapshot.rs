use std::time::Duration;

use serde::Serialize;

use super::reading::Reading;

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

/// 内存与载荷统计行所属的核算口径，禁止跨口径直接相加。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum MemoryBasis {
    /// CPU 侧可达业务载荷或预算记账。
    ReachablePayload,
    /// CPU 场景资产仍持有的数组与对象载荷（非物理显存）。
    CpuSceneAsset,
    /// GPU 逻辑资源估计载荷（非分配器保留块或物理 VRAM）。
    GpuLogicalPayload,
}

#[cfg(feature = "ui")]
impl MemoryBasis {
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::ReachablePayload => "Reachable payload / budget accounting",
            Self::CpuSceneAsset => "CPU asset payload (not VRAM)",
            Self::GpuLogicalPayload => "Logical GPU resource payload",
        }
    }
}

/// 单项带核算口径的内存或载荷统计行。
#[derive(Debug, Clone, Serialize)]
pub struct MemoryLine {
    /// 统计项名称。
    pub name: String,
    /// 统计到的字节数或不可用原因。
    pub bytes: Reading<u64>,
    /// 该行采用的核算口径。
    pub basis: MemoryBasis,
}

/// 低频采样的 CPU 可达载荷与资产载荷明细。
#[derive(Debug, Clone, Default, Serialize)]
pub struct PayloadMemory {
    /// 各分项载荷统计行。
    pub lines: Vec<MemoryLine>,
    /// 显示域预算记账总额（字节）。
    pub display_accounted_total: u64,
}

/// wgpu 分配器按标签分组的 GPU 分配明细。
#[derive(Debug, Clone, Serialize)]
pub struct GpuAllocationGroup {
    /// 分配组标签名称。
    pub name: String,
    /// 该组已分配字节数。
    pub bytes: u64,
    /// 该组内活跃分配块数量。
    pub allocations: usize,
}

/// wgpu 内部 GPU 内存分配器总体统计。
#[derive(Debug, Clone, Serialize)]
pub struct GpuAllocatorMemory {
    /// 已分配给资源的字节数。
    pub allocated: u64,
    /// 向驱动保留的块总字节数。
    pub reserved: u64,
    /// 按资源标签聚合的分配分组。
    pub groups: Vec<GpuAllocationGroup>,
}

/// 客户端流式同步与网格/场景流水线的累计工作计数。
#[derive(Debug, Clone, Default, Serialize)]
pub struct WorkTotals {
    /// 累计采纳的确认块批次数。
    pub adopted: u64,
    /// 累计提交给后台网格器的任务数。
    pub mesh_submitted: u64,
    /// 累计安装到显示域的网格结果数。
    pub mesh_installed: u64,
    /// 累计因过期而丢弃的网格结果数。
    pub mesh_stale: u64,
    /// 累计在渲染场景中准备就绪的网格组数。
    pub scene_prepared: u64,
    /// 累计安装到场景中的网格组数。
    pub scene_installed: u64,
    /// 累计从场景中移除的网格组数。
    pub scene_removed: u64,
    /// 累计提交到资产系统的场景网格逻辑字节数。
    pub scene_submitted_bytes: u64,
}

/// 连接恢复的只读采样阶段，结束状态同时保留在应用的具体故障诊断中。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum RecoveryStage {
    /// 当前会话在线且显示与投影已对齐。
    Online,
    /// 已断开并正在等待服务端准入新连接槽位。
    WaitingForSlot,
    /// 新会话已接通，等待确认显示覆盖接管画面。
    WaitingForConfirmation,
    /// 会话已停止或因故障结束。
    Ended,
}

#[cfg(feature = "ui")]
impl RecoveryStage {
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Online => "Online",
            Self::WaitingForSlot => "Waiting for admission",
            Self::WaitingForConfirmation => "Waiting for confirmed display",
            Self::Ended => "Ended",
        }
    }
}

/// 客户端流式世界、确认副本与场景管线的只读快照。
#[derive(Debug, Clone, Serialize)]
pub struct FlowSnapshot {
    /// 当前活跃网络会话 UUID 字符串。
    pub current_session: String,
    /// 当前连接恢复阶段。
    pub recovery_stage: RecoveryStage,
    /// 最近一次已应用到场景投影的会话 UUID。
    pub applied_projection_session: Option<String>,
    /// 已向服务端请求的订阅序号。
    pub requested_subscription: Option<u64>,
    /// 客户端副本已采纳确认的订阅序号。
    pub adopted_subscription: Option<u64>,
    /// 当前世界订阅中心区块坐标 `[x, y, z]`。
    pub center: Option<[i64; 3]>,
    /// 当前请求的视距半径（米）。
    pub requested_meters: f64,
    /// 当前使用的网格化方案名称。
    pub mesher: String,
    /// 当前显示目标区块数。
    pub display_targets: usize,
    /// 确认副本中当前持有的区块数。
    pub confirmed_chunks: usize,
    /// 副本接收暂存区中的区块数。
    pub staged_chunks: usize,
    /// 当前 CPU 显示域保留的网格记录数。
    pub cpu_meshes: usize,
    /// 场景中当前可见的非空网格组数。
    pub scene_nonempty_groups: usize,
    /// 当前正在后台构建中的网格任务数。
    pub in_flight: usize,
    /// 等待提交给网格器的目标区块数。
    pub waiting: usize,
    /// 因预算上限被阻塞的 CPU 显示区块数。
    pub blocked: usize,
    /// 正在等待退役回收的场景网格组数。
    pub retired_groups: usize,
    /// 是否存在尚未提交到场景的待处理更新。
    pub pending_scene: bool,
    /// 因场景资产预算上限被阻塞的安装组数。
    pub scene_blocked: usize,
    /// 会话累计工作计数器快照。
    pub totals: WorkTotals,
}

/// 两次低频观测之间的工作增量，速率由该窗口唯一推导，不按 UI 帧数估算。
#[derive(Debug, Clone, Serialize)]
pub struct WorkWindow {
    /// 两次采样之间经过的单调时长。
    pub duration: Duration,
    /// 该时间窗口内完成的工作增量。
    pub completed: WorkTotals,
}

impl WorkWindow {
    /// 根据前后两次 `WorkTotals` 与单调采样时刻构造工作增量窗口；若时间或计数回退则返回 `None`。
    #[must_use]
    pub fn between(
        previous_at: Duration,
        old: &WorkTotals,
        current_at: Duration,
        new: &WorkTotals,
    ) -> Option<Self> {
        let duration = current_at.checked_sub(previous_at)?;
        if duration.is_zero() {
            return None;
        }
        Some(Self {
            duration,
            completed: WorkTotals {
                adopted: new.adopted.checked_sub(old.adopted)?,
                mesh_submitted: new.mesh_submitted.checked_sub(old.mesh_submitted)?,
                mesh_installed: new.mesh_installed.checked_sub(old.mesh_installed)?,
                mesh_stale: new.mesh_stale.checked_sub(old.mesh_stale)?,
                scene_prepared: new.scene_prepared.checked_sub(old.scene_prepared)?,
                scene_installed: new.scene_installed.checked_sub(old.scene_installed)?,
                scene_removed: new.scene_removed.checked_sub(old.scene_removed)?,
                scene_submitted_bytes: new
                    .scene_submitted_bytes
                    .checked_sub(old.scene_submitted_bytes)?,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 工作窗口保留准确增量和时长，并拒绝累计值或时间回退及零时长。
    #[test]
    fn work_window_preserves_exact_deltas_and_rejects_regression() {
        let old = WorkTotals {
            mesh_installed: 10,
            scene_submitted_bytes: 100,
            ..WorkTotals::default()
        };
        let new = WorkTotals {
            mesh_installed: 17,
            scene_submitted_bytes: 600,
            ..WorkTotals::default()
        };
        let at = Duration::from_secs(2);
        let window = WorkWindow::between(at, &old, at + Duration::from_millis(500), &new).unwrap();
        assert_eq!(window.duration, Duration::from_millis(500));
        assert_eq!(window.completed.mesh_installed, 7);
        assert_eq!(window.completed.scene_submitted_bytes, 500);
        assert!(WorkWindow::between(at, &old, at, &new).is_none());
        assert!(WorkWindow::between(at, &new, at + Duration::from_secs(1), &old).is_none());
        assert!(WorkWindow::between(at, &old, Duration::ZERO, &new).is_none());
    }
}
