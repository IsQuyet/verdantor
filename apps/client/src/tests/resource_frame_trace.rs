//! 为显存策略对照记录同一源帧的客户端墙钟、渲染调度和异步 GPU 读数。

use std::{
    collections::BTreeSet,
    fs::{File, OpenOptions},
    io::{BufWriter, Write},
    time::Duration,
};

use bevy::app::App;
use devtools::{CpuMetric, Telemetry};
use serde_json::{Value, json};

pub(super) struct FrameTrace {
    sink: BufWriter<File>,
    previous_step: Option<u64>,
    gpu_written: BTreeSet<u64>,
}

impl FrameTrace {
    pub(super) fn install(app: &mut App, other_probe_enabled: bool) -> Option<Self> {
        let path = std::env::var_os("VERDANTOR_MEMORY_FRAME_OUT")?;
        assert!(
            !other_probe_enabled,
            "逐帧计时与同步绘制回读、来源盘点分开运行"
        );
        let sink = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .unwrap();
        devtools::install_graphics(app, false, false);
        Some(Self {
            sink: BufWriter::new(sink),
            previous_step: None,
            gpu_written: BTreeSet::new(),
        })
    }

    pub(super) fn record(&mut self, app: &App, stage: &str, world_phase: &str, update: Duration) {
        let telemetry = app.world().resource::<Telemetry>();
        let current = telemetry.cpu.back().expect("当前更新必须发布源帧");
        let previous = self.previous_step.replace(current.id.0);
        self.write(&json!({
            "kind": "step", "frame": current.id, "stage": stage, "world_phase": world_phase,
            "at": current.at, "update": update,
        }));
        if let Some(previous) = previous {
            // 离屏关闭流水渲染。每帧的 RenderApp 在 app.update 返回前结束，下一帧 First 合并分段。
            // 正式输入助手也会推进更新；保留这段诊断帧，由编辑标记划分，外侧 step 耗时仅覆盖直接计时的更新。
            for source in telemetry
                .cpu
                .iter()
                .rev()
                .skip(1)
                .take_while(|frame| frame.id.0 >= previous)
            {
                self.write(&json!({
                    "kind": "cpu", "frame": source.id, "at": source.at, "interval": source.interval,
                    "spans": source.spans,
                }));
            }
        }
        let oldest = telemetry.cpu.front().unwrap().id.0;
        while self.gpu_written.first().is_some_and(|&id| id < oldest) {
            self.gpu_written.pop_first();
        }
        for frame in &telemetry.gpu {
            // GPU 回读可能晚到。以来源编号连接，不用当前阶段给迟到读数贴标签。
            if frame.id.0 >= oldest
                && frame.render_graph.value().is_some()
                && self.gpu_written.insert(frame.id.0)
            {
                self.write(&json!({"kind": "gpu", "sample": frame}));
            }
        }
    }

    #[cfg(feature = "memory-inventory")]
    pub(super) fn mark_edit(&mut self, app: &App, stage: &str) {
        let current = app.world().resource::<Telemetry>().cpu.back().unwrap();
        self.write(&json!({"kind": "edit_marker", "frame": current.id, "stage": stage}));
    }

    pub(super) fn finish(&mut self, app: &App) {
        let telemetry = app.world().resource::<Telemetry>();
        self.write(&json!({
            "kind": "coverage", "gpu_status": telemetry.gpu_status,
            "gpu_sampling": telemetry.gpu_sampling, "cpu_metrics": CpuMetric::ALL,
        }));
        self.sink.flush().unwrap();
    }

    fn write(&mut self, row: &Value) {
        serde_json::to_writer(&mut self.sink, row).unwrap();
        writeln!(self.sink).unwrap();
    }
}
