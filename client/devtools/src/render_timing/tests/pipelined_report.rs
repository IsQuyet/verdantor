use std::time::Duration;

use super::super::bridge::SLOT_COUNT;
use super::fixture::{Fixture, REQUIRED_SAMPLES};
use crate::{
    clock::FrameClock,
    model::{CpuMetric, Telemetry},
};

const PIPELINED_CPU_METRICS: [CpuMetric; 3] = [
    CpuMetric::RenderExtract,
    CpuMetric::RenderSyncDispatch,
    CpuMetric::RenderSchedule,
];

fn joined_pipelined_samples(telemetry: &Telemetry) -> usize {
    telemetry
        .gpu
        .iter()
        .filter(|gpu| {
            gpu.draw_commands.value().is_some()
                && gpu.render_graph.value().is_some()
                && telemetry.cpu.iter().any(|cpu| {
                    cpu.id == gpu.id
                        && cpu.at == gpu.at
                        && PIPELINED_CPU_METRICS
                            .iter()
                            .all(|metric| cpu.spans[metric.index()].is_some())
                })
        })
        .count()
}

fn json_duration(value: &serde_json::Value) -> Duration {
    serde_json::from_value(value.clone()).expect("报告时间必须是有效的整数 secs/nanos Duration")
}

fn validate_pipelined_report_frames(document: &serde_json::Value) -> usize {
    let telemetry = &document["telemetry"];
    let cpu_frames = telemetry["cpu"]
        .as_array()
        .expect("报告必须保留 CPU 帧数组");
    let gpu_frames = telemetry["gpu"]
        .as_array()
        .expect("报告必须保留 GPU 帧数组");
    let pending = telemetry["gpu_sampling"]["pending"].as_u64().unwrap();
    assert!(pending <= u64::try_from(SLOT_COUNT).unwrap());
    let captured_at = json_duration(&document["captured_at"]);
    let mut render_frames = std::collections::BTreeSet::new();
    let mut joined = 0;
    for gpu in gpu_frames {
        let (Some(draw), Some(graph)) = (
            gpu["draw_commands"].get("Value"),
            gpu["render_graph"].get("Value"),
        ) else {
            continue;
        };
        assert!(json_duration(draw) <= json_duration(graph));
        let source = gpu["id"].as_u64().expect("GPU 源身份必须是整数 FrameId");
        let render_frame = gpu["render_frame"].as_u64().unwrap();
        let epoch = gpu["device_epoch"].as_u64().unwrap();
        assert!(epoch > 0);
        assert!(
            render_frames.insert((epoch, render_frame)),
            "同一设备渲染帧不能重复安装 GPU 数据"
        );
        let cpu = cpu_frames
            .iter()
            .find(|cpu| cpu["id"].as_u64() == Some(source))
            .unwrap_or_else(|| panic!("报告中的 GPU 源帧 {source} 必须关联同身份 CPU 行"));
        let source_at = json_duration(&gpu["at"]);
        assert_eq!(source_at, json_duration(&cpu["at"]));
        assert_eq!(gpu["context"], cpu["context"]);
        assert!(source_at <= captured_at);
        let spans: Vec<Option<Duration>> = serde_json::from_value(cpu["spans"].clone()).unwrap();
        assert_eq!(spans.len(), CpuMetric::ALL.len());
        assert!(spans[CpuMetric::Present.index()].is_none());
        if PIPELINED_CPU_METRICS
            .iter()
            .all(|metric| spans[metric.index()].is_some())
        {
            joined += 1;
        }
    }
    joined
}

fn verify_pipelined_json_report(telemetry: &Telemetry, captured_at: Duration) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("pipelined-telemetry.json");
    crate::report::write_report(&path, telemetry, captured_at).unwrap();
    let document: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    // 同一个生产报告写入器直接序列化同型模型，测试不重建另一份截图或显示层数据。
    assert_eq!(
        document["telemetry"],
        serde_json::to_value(telemetry).unwrap()
    );
    assert_eq!(
        document["captured_at"],
        serde_json::to_value(captured_at).unwrap()
    );
    let joined = validate_pipelined_report_frames(&document);
    assert_eq!(joined, joined_pipelined_samples(telemetry));
    assert!(joined >= REQUIRED_SAMPLES);
    let error = crate::report::write_report(&path, telemetry, captured_at)
        .expect_err("create_new 必须拒绝覆盖同一证据文件");
    assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
}

// 真实无窗口流水渲染将 CPU/GPU 同源帧准确连接到生产 JSON 报告，并保留证据文件。
#[test]
#[ignore = "真实无窗口 pipelined 结构化采集与生产 JSON 报告，不依赖截图，不覆盖设备故障恢复"]
fn offscreen_pipelined_timestamp_report_preserves_source_frames() {
    let mut fixture = Fixture::with_pipelined(true);
    fixture.until("真实 pipelined CPU/GPU 同源采集", |app| {
        joined_pipelined_samples(app.world().resource::<Telemetry>()) >= REQUIRED_SAMPLES
    });
    fixture.drain();
    assert!(
        fixture
            .app
            .world()
            .resource::<super::fixture::CapturedImage>()
            .colored_pixels
            .is_none(),
        "本用例不能通过截图推断调试数据正确"
    );
    let telemetry = fixture.app.world().resource::<Telemetry>().clone();
    let captured_at = fixture.app.world().resource::<FrameClock>().elapsed();
    verify_pipelined_json_report(&telemetry, captured_at);
}
