use std::{collections::VecDeque, time::Duration};

use bevy::prelude::Resource;
use serde::Serialize;

use super::{
    reading::{FRAME_HISTORY, Observed, Reading, Unavailable},
    snapshot::{
        FlowSnapshot, GpuAdapterMemory, GpuAllocatorMemory, MemoryLine, PayloadMemory,
        ProcessMemory, WorkWindow,
    },
    timing::{CpuFrame, GpuFrame, GpuPass, GpuSampling},
};

/// 仅保存数值和有限历史，不保留世界快照、Mesh、纹理或设备句柄。
#[derive(Clone, Resource, Serialize)]
pub struct Telemetry {
    /// 最近一次发布遥测相对诊断会话起点的单调时间。
    pub at: Duration,
    /// 最近有限数量的 CPU 源帧历史。
    pub cpu: VecDeque<CpuFrame>,
    /// 最近有限数量的 GPU 源帧历史。
    pub gpu: VecDeque<GpuFrame>,
    /// 具名 GPU 通道耗时读数。
    pub gpu_passes: Reading<Vec<GpuPass>>,
    /// 操作系统进程内存读数。
    pub process: Reading<Observed<ProcessMemory>>,
    /// WDDM 按适配器统计的本进程显存读数。
    pub gpu_process: Reading<Observed<Vec<GpuAdapterMemory>>>,
    /// CPU 可达载荷与场景资产载荷读数。
    pub payload: Reading<Observed<PayloadMemory>>,
    /// wgpu GPU 内存分配器读数。
    pub gpu_allocator: Reading<Observed<GpuAllocatorMemory>>,
    /// 逻辑 GPU 资源载荷明细行。
    pub gpu_logical: Vec<MemoryLine>,
    /// 流式世界与显示管线最新快照。
    pub flow: Reading<Observed<FlowSnapshot>>,
    /// 两次流式采样之间的增量工作窗口。
    pub flow_window: Reading<Observed<WorkWindow>>,
    /// GPU 时间戳采样整体可用状态。
    pub gpu_status: Reading<()>,
    /// GPU 时间戳采样覆盖率与故障计数器。
    pub gpu_sampling: GpuSampling,
    /// 最近一次诊断报告导出路径或导出错误信息。
    pub export_status: Reading<String>,
}

impl Default for Telemetry {
    fn default() -> Self {
        Self {
            at: Duration::ZERO,
            cpu: VecDeque::with_capacity(FRAME_HISTORY),
            gpu: VecDeque::with_capacity(FRAME_HISTORY),
            gpu_passes: Reading::Unavailable(Unavailable::NotInstrumented),
            process: Reading::default(),
            gpu_process: Reading::default(),
            payload: Reading::default(),
            gpu_allocator: Reading::default(),
            gpu_logical: Vec::new(),
            flow: Reading::default(),
            flow_window: Reading::default(),
            gpu_status: Reading::default(),
            gpu_sampling: GpuSampling::default(),
            export_status: Reading::default(),
        }
    }
}

impl Telemetry {
    pub(crate) fn push_cpu(&mut self, frame: CpuFrame) {
        if self.cpu.back().is_some_and(|old| old.id == frame.id) {
            self.cpu.pop_back();
        }
        if self.cpu.len() == FRAME_HISTORY {
            self.cpu.pop_front();
        }
        self.cpu.push_back(frame);
    }

    #[cfg(any(feature = "telemetry", test))]
    pub(crate) fn push_gpu(&mut self, frame: GpuFrame) {
        if let Some(index) = self.gpu.iter().position(|old| old.id == frame.id) {
            self.gpu[index] = frame;
            return;
        }
        if self.gpu.len() == FRAME_HISTORY {
            self.gpu.pop_front();
        }
        self.gpu.push_back(frame);
    }

    #[cfg(feature = "ui")]
    pub(crate) fn clear_history(&mut self) {
        self.cpu.clear();
        self.gpu.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::super::reading::{FrameContext, FrameId};
    use super::super::timing::GpuScope;
    use super::*;

    // 固定历史上限，诊断会话时长不能决定保有内存量。
    #[test]
    fn frame_history_retains_only_the_bounded_tail() {
        let mut telemetry = Telemetry::default();
        for id in 0..1_000 {
            telemetry.push_cpu(CpuFrame::empty(FrameId(id), Duration::ZERO));
        }
        assert_eq!(telemetry.cpu.len(), FRAME_HISTORY);
        assert_eq!(telemetry.cpu.front().unwrap().id, FrameId(400));
        assert_eq!(telemetry.cpu.back().unwrap().id, FrameId(999));
    }

    // 异步回读更新源帧，不能绑定到最近主帧或重复插入同一帧。
    #[test]
    fn asynchronous_gpu_samples_keep_their_source_frame() {
        let mut telemetry = Telemetry::default();
        telemetry.push_cpu(CpuFrame::empty(FrameId(12), Duration::ZERO));
        for id in [8, 9, 8] {
            telemetry.push_gpu(GpuFrame {
                id: FrameId(id),
                render_frame: id,
                device_epoch: 1,
                at: Duration::ZERO,
                context: FrameContext::unobserved(),
                scope: GpuScope::RenderGraphQueueElapsed,
                draw_commands: Reading::Value(Duration::from_millis(1)),
                render_graph: Reading::Value(Duration::from_millis(2)),
            });
        }
        assert_eq!(telemetry.gpu.len(), 2);
        assert_eq!(telemetry.gpu[0].id, FrameId(8));
        assert_eq!(telemetry.cpu.back().unwrap().id, FrameId(12));
    }

    // 真零值保留为测量值，禁用、缺样和采样错误不会伪装成零。
    #[test]
    fn unavailable_readings_are_distinct_from_real_zero() {
        assert_eq!(Reading::Value(0_u64).value(), Some(&0));
        let missing: Reading<u64> = Reading::Unavailable(Unavailable::Disabled);
        assert!(missing.value().is_none());
    }
}
