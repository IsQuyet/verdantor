use super::super::*;
use super::harness::{add_diag_measurements, add_gpu_seq_tags};

#[test]
fn collect_fresh_gpu_pass_samples_handles_dual_cameras_excludes_stale_and_decodes_frame_seq() {
    let mut store = DiagnosticsStore::default();
    let mut last_batch_time = None;
    assert!(collect_fresh_gpu_pass_samples(&store, &mut last_batch_time).is_empty());

    let t1 = Instant::now();
    let seq1: u64 = (3_u64 << 32) | 42_u64;

    add_diag_measurements(
        &mut store,
        t1,
        "render/main_opaque_pass_3d/elapsed_gpu",
        &[2.50],
    );
    // 模拟双相机同帧写出两条同名 Pass 记录（均带批次时间 t1）：两条必须都被累加，不能被 back() 丢弃。
    add_diag_measurements(
        &mut store,
        t1,
        "render/upscaling/elapsed_gpu",
        &[0.40, 0.60],
    );
    // 4 段嵌套路径不得重复累加。
    add_diag_measurements(&mut store, t1, "render/cas/cas_pass/elapsed_gpu", &[9.99]);
    add_gpu_seq_tags(&mut store, t1, seq1);

    let batch1 = collect_fresh_gpu_pass_samples(&store, &mut last_batch_time);
    assert_eq!(batch1.len(), 1);
    assert_eq!(batch1[0].frame_seq, Some(seq1));
    assert!(
        (batch1[0].gpu_pass_ms - 3.50).abs() < 1e-4,
        "got {:?}",
        batch1[0]
    );
    assert!((batch1[0].main_opaque_ms.expect("main_opaque_ms") - 2.50).abs() < 1e-4);
    assert!((batch1[0].post_ui_ms.expect("post_ui_ms") - 1.00).abs() < 1e-4);
    assert_eq!(batch1[0].depth_prepass_ms, None);
    assert_eq!(batch1[0].shadow_ms, None);
    assert_eq!(batch1[0].other_ms, None);

    // 同一批次无新数据到达时不得重复回报旧值。
    assert!(collect_fresh_gpu_pass_samples(&store, &mut last_batch_time).is_empty());

    // 模拟 3D 视图未产出新时间戳、仅 2D Pass 产生新批次 t2（且未带 frame_seq 标签）：
    // 陈旧停留在 t1 的 3D Pass 必须被排除，且无标签批次 frame_seq 必须为 None。
    let t2 = t1 + Duration::from_millis(16);
    add_diag_measurements(&mut store, t2, "render/upscaling/elapsed_gpu", &[0.25]);
    let batch2 = collect_fresh_gpu_pass_samples(&store, &mut last_batch_time);
    assert_eq!(batch2.len(), 1);
    assert_eq!(batch2[0].frame_seq, None);
    assert!(
        (batch2[0].gpu_pass_ms - 0.25).abs() < 1e-4,
        "got {:?}",
        batch2[0]
    );
    assert_eq!(batch2[0].main_opaque_ms, None);
    assert!((batch2[0].post_ui_ms.expect("post_ui_ms") - 0.25).abs() < 1e-4);
    assert_eq!(batch2[0].other_ms, None);
}

#[test]
fn collect_fresh_gpu_pass_batch_separates_passes_and_rejects_ambiguous_multi_view() {
    // 1. 单主 3D 视图（含 Bevy 0.20.1 EARLY+LATE 两条同名 per_view_shadow_pass）+ 2D/UI + 未分类通道必须精确分桶。
    let mut store = DiagnosticsStore::default();
    let mut last_batch_time = None;
    let t1 = Instant::now();
    add_diag_measurements(
        &mut store,
        t1,
        "render/main_opaque_pass_3d/elapsed_gpu",
        &[2.40],
    );
    add_diag_measurements(&mut store, t1, "render/early prepass/elapsed_gpu", &[0.55]);
    add_diag_measurements(
        &mut store,
        t1,
        "render/per_view_shadow_pass/elapsed_gpu",
        &[0.55, 0.20],
    );
    add_diag_measurements(&mut store, t1, BENCH_GPU_PHASE_TAG_PATH, &[5.0]);
    add_diag_measurements(&mut store, t1, "render/ui/elapsed_gpu", &[0.20]);
    add_diag_measurements(
        &mut store,
        t1,
        "render/main_opaque_pass_2d/elapsed_gpu",
        &[0.15],
    );
    add_diag_measurements(
        &mut store,
        t1,
        "render/main_transparent_pass_3d/elapsed_gpu",
        &[0.30],
    );
    add_diag_measurements(
        &mut store,
        t1,
        "render/auxiliary_views/elapsed_gpu",
        &[0.10],
    );
    // 4 段嵌套子区间（cas_pass 与 shadow indirect）严禁与父区间重复累加。
    add_diag_measurements(&mut store, t1, "render/cas/cas_pass/elapsed_gpu", &[9.99]);
    add_diag_measurements(
        &mut store,
        t1,
        "render/per_view_shadow_pass/early_view_shadow_indirect_parameters_building/elapsed_gpu",
        &[8.88],
    );

    let batch = collect_fresh_gpu_pass_batch(&store, &mut last_batch_time)
        .expect("fresh GPU batch must be collected");
    assert!(!batch.ambiguous_multi_view);
    assert_eq!(batch.multi_view_main_opaque_count, 1);
    assert_eq!(batch.source_phase_tag, Some(5));
    assert!((batch.main_opaque_pass_ms.unwrap() - 2.40).abs() < 1e-6);
    assert!((batch.depth_prepass_ms.unwrap() - 0.55).abs() < 1e-6);
    // 早晚两条同名 per_view_shadow_pass 须合计为 0.75ms，且 auxiliary_views 绝不能混入 shadow_pass。
    assert!((batch.shadow_pass_ms.unwrap() - 0.75).abs() < 1e-6);
    assert_eq!(
        batch.shadow_pass_paths,
        vec!["render/per_view_shadow_pass/elapsed_gpu"]
    );
    // main_transparent_pass_3d 与 auxiliary_views 绝不能混入 post_process_ui，必须进 other_passes。
    assert!((batch.post_process_ui_ms.unwrap() - 0.35).abs() < 1e-6);
    assert!((batch.other_passes_ms.unwrap() - 0.40).abs() < 1e-6);
    assert_eq!(
        batch.other_passes_paths,
        vec![
            "render/auxiliary_views/elapsed_gpu",
            "render/main_transparent_pass_3d/elapsed_gpu",
        ]
    );
    assert!((batch.gpu_total_ms.unwrap() - (2.40 + 0.55 + 0.75 + 0.35 + 0.40)).abs() < 1e-6);
    // 同一批时间戳禁止重复采样。
    assert!(collect_fresh_gpu_pass_batch(&store, &mut last_batch_time).is_none());

    // 2. 逆序双 3D 相机（副 3D 相机 1.10ms 先于主相机 2.40ms 写入）：必须标为 ambiguous_multi_view 并拒绝错归属！
    let t2 = t1 + Duration::from_millis(16);
    add_diag_measurements(
        &mut store,
        t2,
        "render/main_opaque_pass_3d/elapsed_gpu",
        &[1.10, 2.40],
    );
    add_diag_measurements(
        &mut store,
        t2,
        "render/early prepass/elapsed_gpu",
        &[0.30, 0.55],
    );
    add_diag_measurements(
        &mut store,
        t2,
        "render/per_view_shadow_pass/elapsed_gpu",
        &[0.45, 0.75],
    );
    add_diag_measurements(&mut store, t2, "render/ui/elapsed_gpu", &[0.20]);

    let amb = collect_fresh_gpu_pass_batch(&store, &mut last_batch_time)
        .expect("ambiguous batch must still be reported");
    assert!(amb.ambiguous_multi_view);
    assert_eq!(amb.multi_view_main_opaque_count, 2);
    assert!(amb.main_opaque_pass_ms.is_none());
    assert!(amb.depth_prepass_ms.is_none());
    assert!(amb.shadow_pass_ms.is_none());
    assert!(amb.gpu_total_ms.is_none());
}

#[test]
fn render_schedule_first_to_post_cleanup_pushes_indexed_render_cpu_sample() {
    use bevy::render::{Render, RenderSystems};

    use renderer::world_sync::{
        ExtractedTerrainMeshes, RENDER_CPU_RING_CAP, RenderCpuFrameTimer, RenderTelemetry,
        mark_render_cpu_start, record_render_cpu_end,
    };

    let telemetry = Arc::new(RenderTelemetry::default());
    let mut world = World::new();
    world.insert_resource(SharedRenderTelemetry(Arc::clone(&telemetry)));
    let mut extracted = ExtractedTerrainMeshes::default();
    extracted.frame_seq = 42;
    world.insert_resource(extracted);
    world.init_resource::<RenderCpuFrameTimer>();

    let mut first_sched = Schedule::new(First);
    first_sched.add_systems(mark_render_cpu_start);

    let mut render_sched = Render::base_schedule();
    render_sched.add_systems((
        || std::thread::sleep(Duration::from_millis(1)),
        record_render_cpu_end.in_set(RenderSystems::PostCleanup),
    ));

    first_sched.run(&mut world);
    render_sched.run(&mut world);

    let mut out = [(0_u64, 0_u64); RENDER_CPU_RING_CAP];
    let count = telemetry.drain_render_cpu_samples(&mut out);
    assert_eq!(count, 1);
    assert_eq!(out[0].0, 42);
    assert!(out[0].1 > 0, "render_cpu_ns must be positive: {}", out[0].1);
}

#[test]
fn diagnostics_plugin_installs_render_diagnostics_only_when_gpu_timing_enabled() {
    use bevy::app::SubApp;
    use bevy::render::RenderApp;
    use bevy::render::diagnostic::RenderDiagnosticsPlugin;

    let mut app = App::new();
    app.insert_sub_app(RenderApp, SubApp::new());
    app.add_plugins(DiagnosticsPlugin);

    assert_eq!(
        app.is_plugin_added::<RenderDiagnosticsPlugin>(),
        cfg!(feature = "gpu-timing")
    );
    #[cfg(feature = "gpu-timing")]
    {
        let render_app = app.get_sub_app(RenderApp).expect("RenderApp present");
        assert!(
            render_app
                .world()
                .contains_resource::<ExtractedDiagGpuFrameSeq>()
        );

        // 模拟 profile-tracy 下 RenderPlugin 预先挂载 RenderDiagnosticsPlugin：不得重复挂载 panic。
        let mut preinstalled = App::new();
        preinstalled.insert_sub_app(RenderApp, SubApp::new());
        preinstalled.add_plugins(RenderDiagnosticsPlugin);
        preinstalled.add_plugins(DiagnosticsPlugin);
        assert!(preinstalled.is_plugin_added::<RenderDiagnosticsPlugin>());
        assert!(
            preinstalled
                .get_sub_app(RenderApp)
                .expect("RenderApp present")
                .world()
                .contains_resource::<ExtractedDiagGpuFrameSeq>()
        );
    }
}
