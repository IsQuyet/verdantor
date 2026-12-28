use std::collections::HashSet;

use super::super::*;
use super::harness::{
    TempDiagDir, add_diag_measurements, add_gpu_seq_tags, advance_real_and_virtual,
    build_minimal_diag_app, build_plugin_diag_app, dummy_spike,
};

#[test]
fn frame_diagnostics_percentiles_sparkline_and_spike_blackbox_work() {
    let mut diag = FrameDiagnostics::default();

    // 预热 60 帧内的高帧耗不得污染尖刺黑匣子。
    for i in 0..SPIKE_WARMUP_FRAMES {
        let ms = if i == 10 { 35.0 } else { 5.0 };
        diag.record_sample(ms, true, |idx| dummy_spike(idx, ms));
    }
    assert_eq!(diag.total_spikes(), 0);
    assert!(diag.recent_spikes().is_empty());

    // 暂停态 33ms 响应式休眠同样不得污染尖刺黑匣子，且重新进 Playing 需重新过预热。
    diag.record_sample(33.0, false, |idx| dummy_spike(idx, 33.0));
    assert_eq!(diag.total_spikes(), 0);

    for _ in 0..SPIKE_WARMUP_FRAMES {
        diag.record_sample(5.0, true, |idx| dummy_spike(idx, 5.0));
    }
    // 正式游玩期注入 2 次尖刺。
    diag.record_sample(24.5, true, |idx| dummy_spike(idx, 24.5));
    diag.record_sample(6.0, true, |idx| dummy_spike(idx, 6.0));
    diag.record_sample(31.2, true, |idx| dummy_spike(idx, 31.2));

    assert_eq!(diag.total_spikes(), 2);
    let spikes = diag.recent_spikes();
    assert_eq!(spikes.len(), 2);
    assert!((spikes[0].frame_ms - 24.5).abs() < 1e-4);
    assert!((spikes[1].frame_ms - 31.2).abs() < 1e-4);

    let summary = diag.summary();
    assert!(summary.sample_count > 100);
    assert!((summary.p50_ms - 5.0).abs() < 1e-4);
    assert!(summary.max_ms >= 33.0);
    assert!(summary.spikes_over_16ms >= 4);
    assert!(summary.sparkline.iter().any(|&b| b >= 31.0));
}

#[test]
fn parse_repro_pose_and_format_repro_command_roundtrip() {
    let pose = parse_repro_pose_arg("-155.25, 7.5, 34.0, 0.42, -0.18").unwrap();
    assert_eq!(pose.pos, [-155.25, 7.5, 34.0]);
    assert!((pose.yaw - 0.42).abs() < 1e-6);
    assert!((pose.pitch + 0.18).abs() < 1e-6);

    // 超限俯仰角安全夹紧。
    let clamped = parse_repro_pose_arg("0,10,0,0,5.0").unwrap();
    assert!((clamped.pitch - 1.55).abs() < 1e-6);

    // 非法格式均被拒绝。
    for bad in [
        "",
        "1,2,3,4",
        "1,2,3,4,5,6",
        "1,2,NaN,0,0",
        "1,2,inf,0,0",
        "a,b,c,d,e",
    ] {
        assert!(parse_repro_pose_arg(bad).is_err(), "must reject '{bad}'");
    }

    let cmd = format_repro_command(
        0x0123_4567_89ab_cdef,
        [-155.25, 7.5, 34.0],
        [0.42, -0.18],
        ViewConfig::default(),
        100,
        "4x",
    );
    assert!(cmd.contains("--seed 0x0123456789abcdef"));
    assert!(cmd.contains("--repro-pose -155.2500,7.5000,34.0000,0.420,-0.180"));
    assert!(cmd.contains("--aa 4x"));
}

#[test]
fn sample_frame_diagnostics_uses_unclamped_real_time_aligns_prev_frame_and_writes_f9_csv() {
    let dir = TempDiagDir::new("trace_test");
    let mut app = build_minimal_diag_app(
        dir.path(),
        WorldSyncState::new(false),
        Arc::new(renderer::world_sync::RenderTelemetry::default()),
    );

    // 模拟 61 帧正常 5ms 预热。
    for _ in 0..=SPIKE_WARMUP_FRAMES {
        advance_real_and_virtual(&mut app, 5, 5);
    }

    // 启动 F9 录制，并故意把 Time<Real> 推进 400ms、而虚拟时钟 Time 截断在 250ms。
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::F9);
    advance_real_and_virtual(&mut app, 5, 5);
    assert!(
        app.world()
            .resource::<FrameDiagnostics>()
            .is_recording_trace()
    );

    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .reset_all();
    // 模拟 Time<Virtual> 默认 250ms 封顶截断：诊断必须按 Time<Real> 完整记录 400ms！
    advance_real_and_virtual(&mut app, 400, 250);

    let diag = app.world().resource::<FrameDiagnostics>();
    assert_eq!(diag.total_spikes(), 1);
    let spike = &diag.recent_spikes()[0];
    assert!(
        (spike.frame_ms - 400.0).abs() < 1e-2,
        "真实 400ms 卡顿绝不能被 Time<Virtual> 截断为 250ms: got {}",
        spike.frame_ms
    );
    assert!(diag.ema_ms() > 40.0);

    // 再次按 F9 停止录制并落盘 CSV。
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::F9);
    advance_real_and_virtual(&mut app, 6, 6);
    assert!(
        !app.world()
            .resource::<FrameDiagnostics>()
            .is_recording_trace()
    );

    let csv_files = dir.list_diag("trace-", ".csv");
    let csv_file = csv_files.first().expect("trace csv written");
    let csv_text = fs::read_to_string(csv_file).expect("read csv");
    let lines: Vec<&str> = csv_text.lines().collect();
    assert!(
        lines.len() >= 3,
        "header + >=2 samples expected: {csv_text}"
    );
    assert!(lines[0].starts_with("frame,frame_ms,view_ms,poll_ms,pack_ms"));
    assert!(
        csv_text.contains(",400.000,"),
        "CSV 必须包含未截断的 400.000ms 行: {csv_text}"
    );
}

#[test]
fn debug_view_cycles_and_syncs_terrain_uniform_w_channel() {
    use bevy::render::storage::ShaderBuffer;

    use renderer::material::{
        SharedTerrainUniformBuffer, TerrainGlobals, TerrainUniform, flush_terrain_globals_system,
        new_terrain_uniform_buffer,
    };

    let mut app = App::new();
    app.init_resource::<DebugViewMode>()
        .init_resource::<TerrainGlobals>()
        .init_resource::<Assets<ShaderBuffer>>()
        .add_systems(Update, sync_debug_view_shader)
        .add_systems(PostUpdate, flush_terrain_globals_system);

    let buf_handle = app
        .world_mut()
        .resource_mut::<Assets<ShaderBuffer>>()
        .add(new_terrain_uniform_buffer(&TerrainUniform::default()));
    app.insert_resource(SharedTerrainUniformBuffer(buf_handle.clone()));

    for (expected_mode, expected_w) in [
        (DebugViewMode::Off, 0.0_f32),
        (DebugViewMode::LodMap, 1.0_f32),
        (DebugViewMode::Lighting, 2.0_f32),
        (DebugViewMode::Off, 0.0_f32),
    ] {
        assert_eq!(*app.world().resource::<DebugViewMode>(), expected_mode);
        app.update();
        let w = app
            .world()
            .resource::<TerrainGlobals>()
            .uniform
            .world_offset
            .w;
        assert!((w - expected_w).abs() < 1e-6);
        let buf = app
            .world()
            .resource::<Assets<ShaderBuffer>>()
            .get(&buf_handle)
            .unwrap();
        assert_eq!(buf.buffer_size(), 96);
        let bytes = buf.cast_slice::<u8>().unwrap();
        let buf_w = f32::from_le_bytes(bytes[12..16].try_into().unwrap());
        assert!((buf_w - expected_w).abs() < 1e-6);
        let next = app.world().resource::<DebugViewMode>().next();
        *app.world_mut().resource_mut::<DebugViewMode>() = next;
    }
}

#[test]
fn diagnostic_snapshot_serializes_clean_toml_and_writes_to_disk() {
    let dir = TempDiagDir::new("diag_test");
    let snap = DiagnosticSnapshot {
        schema_version: DIAGNOSTIC_SCHEMA_VERSION,
        timestamp_unix_secs: 1_700_000_000,
        timestamp_unix_millis: 1_700_000_000_000,
        capture: CaptureSection {
            event_id: "manual-1700000000000-s0001".to_owned(),
            trigger: "manual_f10".to_owned(),
            severity: "manual".to_owned(),
            event_frame_seq: 88,
            event_mono_ms: 1234.5,
            event_frame_ms: 24.5,
            event_context: "active".to_owned(),
            pre_target_secs: 0.0,
            post_target_secs: 0.0,
            pre_frames: 240,
            post_frames: 0,
            pre_covered_ms: 1200.0,
            post_covered_ms: 0.0,
            pre_gap_reason: None,
            post_gap_reason: Some("manual_snapshot_no_tail".to_owned()),
            render_ack_status: "acked".to_owned(),
            timeline_csv: "ring-1700000000000-s0001.csv".to_owned(),
            coalesced_stalls: 0,
            max_stall_ms: 24.5,
            dropped_burst_captures: 0,
            expected_pauses: ExpectedPauseCounts::default(),
            coalesced_events: Vec::new(),
        },
        build: BuildSection {
            version: "0.1.0".to_owned(),
            os: "windows".to_owned(),
            arch: "x86_64".to_owned(),
            profile: "release".to_owned(),
        },
        hardware: HardwareSection {
            gpu_adapter: "Test GPU".to_owned(),
            backend: "Vulkan".to_owned(),
            gpu_preprocessing: "Culling".to_owned(),
            multi_draw_indirect_count: true,
            timestamp_query_supported: true,
        },
        settings: SettingsSection {
            display_mode: "Borderless".to_owned(),
            window_physical: [2560, 1440],
            render_scale_percent: 100,
            anti_aliasing: "MSAA 4x".to_owned(),
            vsync: true,
            lod_max: 4,
            lod_quality: "Medium".to_owned(),
            radius_chunks: 8,
            time_mode: "Auto".to_owned(),
            debug_view: "Off".to_owned(),
        },
        world: WorldSection {
            world_name: "world-1".to_owned(),
            seed_hex: "0x000000000000002a".to_owned(),
            day_phase: 0.5,
            play_mode: "Creative".to_owned(),
            move_mode: "Fly".to_owned(),
            pos: [8.0, 15.5, 8.0],
            yaw_pitch: [-0.25, -0.22],
            chunk: [0, 0, 0],
            repro_command: "verdantor --seed 0x2a".to_owned(),
        },
        perf: PerfSection {
            frame_seq: 88,
            mono_ms: 1234.5,
            frame_ms: 24.5,
            context: "active".to_owned(),
            sample_frames: 120,
            ring_buffer_frames: 240,
            p50_ms: 5.5,
            p95_ms: 7.8,
            p99_ms: 9.2,
            max_ms: 24.5,
            spikes_over_16ms_window: 1,
            total_spikes_over_20ms: 1,
            main_cpu_ms: 2.1,
            render_cpu_ms: Some(1.4),
            gpu_pass_ms: Some(3.8),
            cpu_stream_view_ms: 0.12,
            cpu_stream_poll_ms: 0.34,
            cpu_pack_install_ms: 0.56,
            last_edit_ms: 1.2,
            event_queues: FrameQueueSnapshot {
                frame_seq: 88,
                mono_ms: 1234.5,
                loaded_chunks: 3328,
                lod_meshes: [1207, 552, 339, 360, 458],
                main_opaque_bins: 657,
                gpu_geom_mib: 216.01,
                pending_gen: 0,
                in_flight_gen: 0,
                pending_mesh: 0,
                in_flight_mesh: 0,
                pending_pack: 0,
                pending_install: 0,
                superseded: 0,
            },
            recent_spikes: vec![dummy_spike(88, 24.5)],
        },
        memory: MemorySection {
            snapshot_frame_seq: 89,
            snapshot_scope: "export_time_live".to_owned(),
            loaded_chunks: 3328,
            uniform_chunks: 2114,
            mixed_chunks: 1214,
            visible_meshes: 2916,
            lod_meshes: [1207, 552, 339, 360, 458],
            total_triangles: 11_614_990,
            main_opaque_batches: 1,
            main_opaque_bins: 657,
            shadow_batches: 4,
            voxel_mib: 27.86,
            bytes_per_voxel: 0.268,
            gpu_geom_mib: 216.01,
            pbr_vram_mib: 256.0,
            pending_gen: 0,
            in_flight_gen: 0,
            pending_mesh: 0,
            in_flight_mesh: 0,
            pending_pack: 0,
            in_flight_pack: 0,
            pending_install: 0,
            superseded: 0,
            storage_saved_chunks: 12,
            storage_pending_dirty: 0,
        },
    };
    let path = write_diagnostic_snapshot(&dir.diag_dir(), "diag-1700000000000-s0001.toml", &snap)
        .expect("write snapshot");
    let text = fs::read_to_string(&path).expect("read snapshot");
    assert!(text.contains("[hardware]"));
    assert!(text.contains("[world]"));
    assert!(text.contains("[perf]"));
    assert!(text.contains("main_cpu_ms"));
    assert!(text.contains("render_cpu_ms"));
    assert!(text.contains("gpu_pass_ms"));
    assert!(text.contains("[[perf.recent_spikes]]"));
    assert!(text.contains("repro_command"));
}

#[test]
fn f10_exports_toml_and_ring_csv_with_three_tier_timings_and_400ms_spike() {
    let dir = TempDiagDir::new("ring_f10_test");
    let telemetry = Arc::new(renderer::world_sync::RenderTelemetry::default());

    let mut app = build_minimal_diag_app(
        dir.path(),
        WorldSyncState::new(false),
        Arc::clone(&telemetry),
    );
    app.init_resource::<MainCpuFrameTimer>();

    let mut clock_ns = 10_000_000_u64;
    let step_explicit =
        |app: &mut App, clock_ns: &mut u64, interval_ns: u64, main_cpu_ns: u64, real_ms: u64| {
            app.world_mut()
                .resource_mut::<MainCpuFrameTimer>()
                .begin_frame_at_ns(*clock_ns, 0);
            advance_real_and_virtual(app, real_ms, real_ms);
            app.world_mut()
                .resource_mut::<MainCpuFrameTimer>()
                .end_frame_at_ns(*clock_ns + main_cpu_ns, 0);
            *clock_ns += interval_ns;
        };

    // 1. 预热阶段（Frame 1 先建立基线跳过，随后 61 帧入环）：未收到 RenderApp 与 GPU 批次时，
    //    render_cpu_ms 与 gpu_pass_ms 均应保留 None（CSV 为空单元格）。
    for _ in 0..=(SPIKE_WARMUP_FRAMES + 1) {
        step_explicit(&mut app, &mut clock_ns, 6_000_000, 1_000_000, 6);
    }

    // 尖刺帧注入确定性 2.5ms 主线程耗时，并拉长至下一帧的单调时钟间隔为 400ms
    // （同时故意让 Time<Real> 仅推进 6ms 以模拟 Bevy TimeSender 2-slot FIFO 滞后），
    // 验证 400ms 尖刺与 2.5ms main_cpu_ms 仍严格绑定在 seq_spike 上。
    step_explicit(&mut app, &mut clock_ns, 400_000_000, 2_500_000, 6);
    let seq_spike = app.world().resource::<MainCpuFrameTimer>().current_seq();

    // 在尖刺汇报帧到达一批硬件 GPU Pass 时间戳（携带 seq_spike 的 lo/hi 帧序号标签；gpu-timing 下按帧精确回填，默认构建保持零开销跳过）。
    let mut store = DiagnosticsStore::default();
    let now = Instant::now();
    add_diag_measurements(&mut store, now, "render/prepass/elapsed_gpu", &[1.25]);
    add_diag_measurements(
        &mut store,
        now,
        "render/main_opaque_pass_3d/elapsed_gpu",
        &[2.50],
    );
    // 4 段嵌套路径不得重复累加到顶层汇总中。
    add_diag_measurements(&mut store, now, "render/cas/cas_pass/elapsed_gpu", &[9.99]);
    add_gpu_seq_tags(&mut store, now, seq_spike);
    app.insert_resource(store);

    step_explicit(&mut app, &mut clock_ns, 6_000_000, 1_000_000, 6);
    let seq_post = app
        .world()
        .resource::<MainCpuFrameTimer>()
        .last_completed_seq()
        .expect("post frame completed_seq");
    assert_eq!(seq_post, seq_spike + 1);

    // 模拟流水线异步到达：慢帧 seq_spike (35ms) 与随后快帧 seq_post (3ms) 先后入队，
    // 快帧绝不能覆盖慢帧，且必须按各自 frame_seq 精确回填到对应 TraceRow 与 SpikeEvent。
    telemetry.push_render_cpu_sample(seq_spike, 35_000_000);
    telemetry.push_render_cpu_sample(seq_post, 3_000_000);

    // 尖刺后恢复帧 + 按下 F10 触发事后回溯导出（无需事先按 F9）。
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::F10);
    step_explicit(&mut app, &mut clock_ns, 7_000_000, 1_000_000, 7);

    let diag = app.world().resource::<FrameDiagnostics>();
    assert_eq!(diag.total_spikes(), 1);
    let spike = &diag.recent_spikes()[0];
    assert_eq!(spike.frame_index, seq_spike);
    assert!(
        spike.frame_ms >= 400.0 && spike.frame_ms < 450.0,
        "400ms 主循环间隔必须严格落在 seq_spike 上，不受 TimeSender FIFO 滞后错位: got {}",
        spike.frame_ms
    );
    assert!(
        spike.main_cpu_ms > 0.5,
        "First -> Last 必须实测出正值主线程耗时: got {}",
        spike.main_cpu_ms
    );
    assert!((spike.render_cpu_ms.expect("spike render_cpu_ms backfilled") - 35.0).abs() < 1e-3);
    if cfg!(feature = "gpu-timing") {
        assert!((spike.gpu_pass_ms.expect("gpu_pass_ms available") - 3.75).abs() < 1e-3);
    } else {
        assert_eq!(spike.gpu_pass_ms, None);
    }

    let toml_file = dir
        .list_diag("diag-", ".toml")
        .into_iter()
        .next()
        .expect("diag-<ts>.toml written");
    let ring_file = dir
        .list_diag("ring-", ".csv")
        .into_iter()
        .next()
        .expect("ring-<ts>.csv written");
    let toml_text = fs::read_to_string(toml_file).unwrap();
    let ring_text = fs::read_to_string(ring_file).unwrap();

    // TOML [perf] 必须与最新环形尾帧 seq_post 一致：render_cpu_ms = 3.0，且因 seq_post 无新 GPU 批次而省略 gpu_pass_ms
    // （同时 [[perf.recent_spikes]] 仍完整保留 seq_spike 上的 gpu_pass_ms = 3.75）。
    let perf_header = toml_text
        .split("[perf]")
        .nth(1)
        .and_then(|s| s.split("[[perf.recent_spikes]]").next())
        .expect("[perf] section before recent_spikes");
    assert!(perf_header.contains("main_cpu_ms ="));
    assert!(perf_header.contains("render_cpu_ms = 3.0"));
    assert!(
        !perf_header.contains("gpu_pass_ms ="),
        "[perf] 不得把上一帧陈旧 gpu_pass_ms 顺延到无新 GPU 批次的尾帧: {perf_header}"
    );
    assert!(toml_text.contains("ring_buffer_frames ="));
    if cfg!(feature = "gpu-timing") {
        assert!(toml_text.contains("gpu_pass_ms = 3.75"));
    } else {
        assert!(!toml_text.contains("gpu_pass_ms ="));
    }

    let ring_lines: Vec<&str> = ring_text.lines().collect();
    assert_eq!(
        ring_lines.len(),
        1 + (SPIKE_WARMUP_FRAMES as usize + 4),
        "ring-<ts>.csv 必须包含全部前后帧与尖刺波形"
    );
    assert!(ring_lines[0].contains("main_cpu_ms,render_cpu_ms,gpu_pass_ms"));

    // 验证环形帧号严格递增且无重复 `1`。
    let mut seen_frames = HashSet::new();
    let mut prev_frame = 0_u64;
    for line in &ring_lines[1..] {
        let f: u64 = line.split(',').next().unwrap().parse().unwrap();
        assert!(
            f > prev_frame,
            "ring frame must strictly increase: {f} after {prev_frame}"
        );
        assert!(seen_frames.insert(f), "duplicate frame id {f}");
        prev_frame = f;
    }

    let spike_line_idx = ring_lines
        .iter()
        .enumerate()
        .skip(1)
        .find_map(|(idx, l)| {
            let mut cols = l.split(',');
            let frame_id: u64 = cols.next()?.parse().ok()?;
            let frame_ms: f32 = cols.next()?.parse().ok()?;
            (frame_id == seq_spike && frame_ms >= 400.0).then_some(idx)
        })
        .expect("ring csv must record >=400ms spike on exact seq_spike row");
    assert!(spike_line_idx > 1, "must contain pre-spike frames");
    assert!(
        spike_line_idx + 1 < ring_lines.len(),
        "must contain post-spike frame"
    );
    // 慢帧 seq_spike 必须保留 35.000ms，不能被快帧 3.000ms 覆盖，且未到达 GPU 数据时不得写 0.000。
    let cols_spike: Vec<&str> = ring_lines[spike_line_idx].split(',').collect();
    assert_eq!(cols_spike[7], "35.000");
    if cfg!(feature = "gpu-timing") {
        assert_eq!(cols_spike[8], "3.750");
    } else {
        assert_eq!(cols_spike[8], "");
    }
    let cols_post: Vec<&str> = ring_lines[spike_line_idx + 1].split(',').collect();
    assert_eq!(cols_post[7], "3.000");
    // 尖刺后帧未到达新 GPU 批次，不得重复上一批次值或写 0.000。
    assert_eq!(cols_post[8], "");
    // 预热早期（render_cpu_ms=None, gpu_pass_ms=None）必须输出空单元格 `,,` 而非 `0.000`。
    let cols_warmup: Vec<&str> = ring_lines[1].split(',').collect();
    assert_eq!(cols_warmup[7], "");
    assert_eq!(cols_warmup[8], "");
}

#[test]
fn f9_auto_flush_at_capacity_includes_backfilled_render_cpu_ms_on_final_row() {
    let dir = TempDiagDir::new("f9_autoflush_test");
    let telemetry = Arc::new(renderer::world_sync::RenderTelemetry::default());
    let mut app = build_plugin_diag_app(Some(dir.path()), Arc::clone(&telemetry), false, None);

    // 先走过 Frame 1 建立基线，再按 F9 启动录制。
    app.update();
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::F9);
    app.update();
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .reset_all();
    assert!(
        app.world()
            .resource::<FrameDiagnostics>()
            .is_recording_trace()
    );

    // 推进至还差 1 帧达到 TRACE_MAX_SAMPLES（F9 开启当帧在 sample_frame_diagnostics 之后生效，尚无样本入队）。
    for _ in 0..(TRACE_MAX_SAMPLES - 1) {
        app.update();
    }
    assert!(
        app.world()
            .resource::<FrameDiagnostics>()
            .is_recording_trace()
    );

    // 在第 3,600 帧即将录制的 completed_seq 上预置异步到达的 render_cpu_ms (12.345ms)。
    let final_seq = app.world().resource::<MainCpuFrameTimer>().current_seq();
    telemetry.push_render_cpu_sample(final_seq, 12_345_000);

    // 第 3,600 帧触发自动落盘：必须先回填 final_seq 的 12.345ms 再写盘清空！
    app.update();
    assert!(
        !app.world()
            .resource::<FrameDiagnostics>()
            .is_recording_trace()
    );

    let trace_file = dir
        .list_diag("trace-", ".csv")
        .into_iter()
        .next()
        .expect("auto-flushed trace csv written");
    let csv_text = fs::read_to_string(&trace_file).expect("read trace csv");
    let lines: Vec<&str> = csv_text.lines().collect();
    assert_eq!(lines.len(), 1 + TRACE_MAX_SAMPLES);
    let last_cols: Vec<&str> = lines.last().unwrap().split(',').collect();
    assert_eq!(last_cols[0], final_seq.to_string());
    assert_eq!(last_cols[7], "12.345");
}

#[test]
fn ring_buffer_wraps_cleanly_at_capacity_and_retains_latest_frames() {
    let mut diag = FrameDiagnostics::default();
    let total = RING_HISTORY_LEN + 50;
    for i in 1..=total {
        let ms = 4.0 + (i % 5) as f32;
        diag.record_frame(
            TraceRow {
                frame_ms: ms,
                main_cpu_ms: 1.0,
                render_cpu_ms: Some(0.5),
                gpu_pass_ms: None,
                ..Default::default()
            },
            true,
            |idx| dummy_spike(idx, ms),
        );
    }
    assert_eq!(diag.ring_len, RING_HISTORY_LEN);
    let summary = diag.summary();
    assert_eq!(summary.sample_count, FRAME_HISTORY_LEN);

    let frames: Vec<u64> = diag.iter_ring_chronological().map(|r| r.frame).collect();
    assert_eq!(frames.len(), RING_HISTORY_LEN);
    assert_eq!(frames.first().copied(), Some(51));
    assert_eq!(frames.last().copied(), Some(total as u64));
}

#[test]
fn no_hud_ring_buffer_and_f10_track_live_resident_bytes_and_ignore_f9_same_frame_freshness() {
    let dir = TempDiagDir::new("nohud_diag");
    let telemetry = Arc::new(renderer::world_sync::RenderTelemetry::default());
    // 预设过期旧值（未置位 gpu_geom_bytes_fresh），验证不会泄漏进环形缓冲或 F10 快照。
    telemetry.update_published_metrics(|m| m.gpu_geom_bytes = 123_456);

    let mut sync = WorldSyncState::new(false);
    let bytes_4mib = 4 * 1024 * 1024;
    sync.seed_test_installed_bytes(world::LodCoord::l0(ChunkCoord::new(0, 0, 0)), bytes_4mib);

    let mut app = build_minimal_diag_app(dir.path(), sync, Arc::clone(&telemetry));

    // 第 1 帧基线，第 2 帧写入 4 MiB 驻留值至环形缓冲。
    for _ in 0..2 {
        app.world_mut()
            .resource_mut::<Time<Real>>()
            .advance_by(Duration::from_millis(8));
        app.update();
    }
    assert_eq!(telemetry.mesh_inventory_passes(), 0);
    assert!(!telemetry.gpu_geom_bytes_is_fresh());

    // --no-hud 期间场景网格增长至 10 MiB，下一帧环形缓冲必须实时反映 10 MiB（而非 0 或旧值）。
    let bytes_6mib = 6 * 1024 * 1024;
    app.world_mut()
        .resource_mut::<WorldSyncState>()
        .seed_test_installed_bytes(world::LodCoord::l0(ChunkCoord::new(1, 0, 0)), bytes_6mib);
    for _ in 0..2 {
        app.world_mut()
            .resource_mut::<Time<Real>>()
            .advance_by(Duration::from_millis(8));
        app.update();
    }

    let latest_mib = app
        .world()
        .resource::<FrameDiagnostics>()
        .latest_ring_row()
        .expect("ring row present")
        .gpu_geom_mib;
    assert!((latest_mib - 10.0).abs() < 1e-3, "got {latest_mib}");

    // F9 与 F10 同帧按下：F9 置位需求但渲染线程尚未重采（fresh=false），F10 必须仍取 10 MiB 驻留值。
    {
        let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        keys.press(KeyCode::F9);
        keys.press(KeyCode::F10);
    }
    app.world_mut()
        .resource_mut::<Time<Real>>()
        .advance_by(Duration::from_millis(8));
    app.update();
    assert!(telemetry.needs_mesh_inventory());
    assert!(!telemetry.gpu_geom_bytes_is_fresh());

    let toml_path = dir
        .list_diag("diag-", ".toml")
        .into_iter()
        .next()
        .expect("diag toml written");
    let raw_toml = fs::read_to_string(&toml_path).unwrap();
    assert!(
        raw_toml.contains("gpu_geom_mib = 10.0"),
        "F9+F10 同帧快照必须回退至真实 10 MiB 驻留值:\n{raw_toml}"
    );
}

#[test]
fn crash_state_preserves_non_utf8_target_dir_and_redacts_report_diagnostics_dir() {
    #[cfg(windows)]
    let raw_root = {
        use std::os::windows::ffi::OsStringExt;
        // 含孤立 UTF-16 代理项 0xD800 的合法 Windows 非 UTF-8 路径。
        PathBuf::from(std::ffi::OsString::from_wide(&[
            b'C' as u16,
            b':' as u16,
            b'\\' as u16,
            b'p' as u16,
            0xD800,
            b'd' as u16,
        ]))
    };
    #[cfg(unix)]
    let raw_root = {
        use std::os::unix::ffi::OsStringExt;
        PathBuf::from(std::ffi::OsString::from_vec(
            b"/tmp/verdantor-\xff-data".to_vec(),
        ))
    };
    #[cfg(not(any(windows, unix)))]
    let raw_root = PathBuf::from("verdantor-data-root");

    let paths = LocalDataPaths::from_root(raw_root.clone());
    let mut state = CrashState::default();
    configure_crash_state(&mut state, Some(&paths));

    assert_eq!(
        state.target_dir.as_deref(),
        Some(paths.diagnostics_dir().as_path())
    );
    assert_eq!(state.context.diagnostics_dir, "diagnostics");

    let toml_text = serialize_crash_report(
        ExportStamp {
            unix_secs: 1_700_000_000,
            unix_millis: 1_700_000_000_000,
            seq: 1,
        },
        "boom".to_owned(),
        "test.rs:1:1".to_owned(),
        &state.context,
    )
    .expect("serialize crash report");
    let parsed: toml::Value = toml::from_str(&toml_text).expect("parse crash report");
    assert_eq!(
        parsed["context"]["diagnostics_dir"].as_str(),
        Some("diagnostics")
    );
    assert!(!toml_text.contains("verdantor-"));
    assert!(!toml_text.contains("C:\\p"));

    configure_crash_state(&mut state, None);
    assert!(state.target_dir.is_none());
    assert!(state.context.diagnostics_dir.is_empty());
}
