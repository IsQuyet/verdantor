use bevy::render::renderer::RenderDevice;

use super::fixture::Fixture;
use crate::{
    model::{Reading, Telemetry, Unavailable},
    system::{ShutdownStatus, install as install_system},
};

// 真实离屏设备提供本进程 WDDM 显存及可用 allocator 报告，关闭后采样线程停止。
#[test]
#[ignore = "真实离屏设备的WDDM与allocator采样，不创建窗口"]
fn offscreen_process_gpu_memory_and_allocator_report() {
    let mut fixture = Fixture::new();
    let mut shutdown = install_system(&mut fixture.app).unwrap();
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        fixture.until("本进程真实 WDDM 显存采样", |app| {
            matches!(
                app.world().resource::<Telemetry>().gpu_process,
                Reading::Value(_)
                    | Reading::Unavailable(Unavailable::Failed(_) | Unavailable::Unsupported(_))
            )
        });
        let telemetry = fixture.app.world().resource::<Telemetry>();
        let process = telemetry
            .process
            .value()
            .unwrap_or_else(|| panic!("本进程内存未成功采样：{:?}", telemetry.process));
        let gpu = telemetry
            .gpu_process
            .value()
            .unwrap_or_else(|| panic!("本进程 WDDM 未成功采样：{:?}", telemetry.gpu_process));
        assert!(!gpu.value.is_empty());
        assert!(
            gpu.value
                .iter()
                .any(|adapter| adapter.dedicated > 0 || adapter.shared > 0)
        );
        let allocator = fixture
            .app
            .world()
            .resource::<RenderDevice>()
            .wgpu_device()
            .generate_allocator_report();
        let allocator_json = allocator.as_ref().map(|report| {
            let total: u64 = report.allocations.iter().map(|allocation| allocation.size).sum();
            assert_eq!(total, report.total_allocated_bytes);
            assert!(report.total_reserved_bytes >= total);
            serde_json::json!({"allocated": total, "reserved": report.total_reserved_bytes, "allocations": report.allocations.len()})
        });
        println!(
            "DEVTOOLS_GPU_MEMORY {}",
            serde_json::json!({
                "render_device": true, "scope": "per-process WDDM instances and wgpu allocator; non-additive scopes",
                "process": process, "wddm": gpu, "allocator": allocator_json,
                "allocator_unavailable_reason": allocator.is_none().then_some("active backend did not provide an allocator report"),
            })
        );
    }));
    drop(fixture);
    assert_eq!(shutdown.shutdown(), ShutdownStatus::Stopped);
    if let Err(payload) = outcome {
        std::panic::resume_unwind(payload);
    }
}
