use super::*;

fn dummy_spike(frame_index: u64, frame_ms: f32) -> SpikeEvent {
    SpikeEvent {
        frame_index,
        frame_ms,
        main_cpu_ms: 2.1,
        render_cpu_ms: Some(1.4),
        gpu_pass_ms: Some(3.8),
        stream_view_ms: 0.2,
        stream_poll_ms: 0.4,
        pack_install_ms: 0.9,
        last_edit_ms: 0.0,
        pos: [10.0, 20.0, 30.0],
        yaw_pitch: [0.1, -0.2],
        main_batches: 1,
        main_bins: 650,
        shadow_batches: 4,
        loaded_chunks: 3000,
        visible_meshes: 2800,
        pending_gen: 0,
        in_flight_gen: 0,
        pending_mesh: 0,
        in_flight_mesh: 0,
        pending_pack: 0,
        pending_install: 0,
        superseded: 0,
    }
}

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
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "verdantor_trace_test_{}_{nanos}",
        std::process::id()
    ));

    let mut app = App::new();
    app.insert_resource(Time::<Real>::default())
        .insert_resource(Time::<Virtual>::default())
        .insert_resource(Time::<()>::default())
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<ViewConfig>()
        .insert_resource(CameraState::new(false))
        .insert_resource(WorldSyncState::new(false))
        .insert_resource(SharedRenderTelemetry(Arc::new(
            crate::world_sync::RenderTelemetry::default(),
        )))
        .insert_resource(SavesRoot(dir.clone()))
        .init_resource::<FrameDiagnostics>()
        .init_resource::<DebugViewMode>()
        .add_systems(
            Update,
            (sample_frame_diagnostics, handle_debug_hotkeys).chain(),
        );

    // 模拟 61 帧正常 5ms 预热。
    for _ in 0..=SPIKE_WARMUP_FRAMES {
        app.world_mut()
            .resource_mut::<Time<Real>>()
            .advance_by(Duration::from_millis(5));
        app.world_mut()
            .resource_mut::<Time<()>>()
            .advance_by(Duration::from_millis(5));
        app.update();
    }

    // 启动 F9 录制，并故意把 Time<Real> 推进 400ms、而虚拟时钟 Time 截断在 250ms。
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::F9);
    app.world_mut()
        .resource_mut::<Time<Real>>()
        .advance_by(Duration::from_millis(5));
    app.world_mut()
        .resource_mut::<Time<()>>()
        .advance_by(Duration::from_millis(5));
    app.update();
    assert!(
        app.world()
            .resource::<FrameDiagnostics>()
            .is_recording_trace()
    );

    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .reset_all();
    app.world_mut()
        .resource_mut::<Time<Real>>()
        .advance_by(Duration::from_millis(400));
    // 模拟 Time<Virtual> 默认 250ms 封顶截断：诊断必须按 Time<Real> 完整记录 400ms！
    app.world_mut()
        .resource_mut::<Time<()>>()
        .advance_by(Duration::from_millis(250));
    app.update();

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
    app.world_mut()
        .resource_mut::<Time<Real>>()
        .advance_by(Duration::from_millis(6));
    app.world_mut()
        .resource_mut::<Time<()>>()
        .advance_by(Duration::from_millis(6));
    app.update();
    assert!(
        !app.world()
            .resource::<FrameDiagnostics>()
            .is_recording_trace()
    );

    let diag_dir = dir.join("diagnostics");
    let csv_file = fs::read_dir(&diag_dir)
        .expect("diagnostics dir created")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|e| e == "csv"))
        .expect("trace csv written");
    let csv_text = fs::read_to_string(&csv_file).expect("read csv");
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
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn debug_view_cycles_and_syncs_terrain_uniform_w_channel() {
    use bevy::render::storage::ShaderBuffer;

    use crate::material::{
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
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "verdantor_diag_test_{}_{nanos}",
        std::process::id()
    ));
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
    let path = write_diagnostic_snapshot(&dir, "diag-1700000000000-s0001.toml", &snap)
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
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn f10_exports_toml_and_ring_csv_with_three_tier_timings_and_400ms_spike() {
    use std::collections::HashSet;
    use std::sync::atomic::AtomicBool;

    use bevy::diagnostic::{Diagnostic, DiagnosticMeasurement, DiagnosticPath};

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "verdantor_ring_f10_test_{}_{nanos}",
        std::process::id()
    ));
    let telemetry = Arc::new(crate::world_sync::RenderTelemetry::default());
    let busy_work = Arc::new(AtomicBool::new(false));
    let busy_flag = Arc::clone(&busy_work);

    let mut app = App::new();
    app.insert_resource(Time::<Real>::default())
        .insert_resource(Time::<Virtual>::default())
        .insert_resource(Time::<()>::default())
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<ViewConfig>()
        .insert_resource(CameraState::new(false))
        .insert_resource(WorldSyncState::new(false))
        .insert_resource(SharedRenderTelemetry(Arc::clone(&telemetry)))
        .insert_resource(SavesRoot(dir.clone()))
        .add_plugins(DiagnosticsPlugin)
        .add_systems(
            Update,
            (move || {
                if busy_flag.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(2));
                }
            })
            .before(sample_frame_diagnostics),
        );

    let advance_and_update = |app: &mut App, real_ms: u64, virtual_ms: u64| {
        app.world_mut()
            .resource_mut::<Time<Real>>()
            .advance_by(Duration::from_millis(real_ms));
        app.world_mut()
            .resource_mut::<Time<()>>()
            .advance_by(Duration::from_millis(virtual_ms));
        app.update();
    };

    // 1. 预热阶段（Frame 1 先建立基线跳过，随后 61 帧入环）：未收到 RenderApp 与 GPU 批次时，
    //    render_cpu_ms 与 gpu_pass_ms 均应保留 None（CSV 为空单元格）。
    for _ in 0..=(SPIKE_WARMUP_FRAMES + 1) {
        advance_and_update(&mut app, 6, 6);
    }

    // 在尖刺帧打开真实工作负载以验证 First -> Last 实际测得正值 main_cpu_ms。
    busy_work.store(true, Ordering::Relaxed);
    advance_and_update(&mut app, 6, 6);
    let seq_spike = app.world().resource::<MainCpuFrameTimer>().current_seq();
    busy_work.store(false, Ordering::Relaxed);

    // 模拟主线程 400ms 真实主循环间隔卡顿（同时故意让 Time<Real> 仅推进 6ms 以模拟 Bevy TimeSender 2-slot FIFO 滞后），
    // 验证 400ms 尖刺仍严格绑定在 seq_spike 上而不是错位到 seq_spike + 1！
    app.world_mut()
        .resource_mut::<MainCpuFrameTimer>()
        .rewind_prev_first(Duration::from_millis(400));

    // 在尖刺汇报帧到达一批硬件 GPU Pass 时间戳（携带 seq_spike 的 lo/hi 帧序号标签；gpu-timing 下按帧精确回填，默认构建保持零开销跳过）。
    let mut store = DiagnosticsStore::default();
    let now = Instant::now();
    for (path, val) in [
        ("render/prepass/elapsed_gpu", 1.25_f64),
        ("render/main_opaque_pass_3d/elapsed_gpu", 2.50_f64),
        // 4 段嵌套路径不得重复累加到顶层汇总中。
        ("render/cas/cas_pass/elapsed_gpu", 9.99_f64),
        (
            DIAG_GPU_FRAME_SEQ_LO_PATH,
            f64::from((seq_spike & 0xffff_ffff) as u32),
        ),
        (
            DIAG_GPU_FRAME_SEQ_HI_PATH,
            f64::from((seq_spike >> 32) as u32),
        ),
    ] {
        let mut d = Diagnostic::new(DiagnosticPath::new(path));
        d.add_measurement(DiagnosticMeasurement {
            time: now,
            value: val,
        });
        store.add(d);
    }
    app.insert_resource(store);

    advance_and_update(&mut app, 6, 6);
    let seq_post = app
        .world()
        .resource::<MainCpuFrameTimer>()
        .last_completed_seq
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
    advance_and_update(&mut app, 7, 7);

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

    let diag_dir = dir.join("diagnostics");
    let mut toml_file = None;
    let mut ring_file = None;
    for entry in fs::read_dir(&diag_dir).expect("diagnostics dir exists") {
        let p = entry.unwrap().path();
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.starts_with("diag-") && name.ends_with(".toml") {
            toml_file = Some(p);
        } else if name.starts_with("ring-") && name.ends_with(".csv") {
            ring_file = Some(p);
        }
    }
    let toml_text = fs::read_to_string(toml_file.expect("diag-<ts>.toml written")).unwrap();
    let ring_text = fs::read_to_string(ring_file.expect("ring-<ts>.csv written")).unwrap();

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

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn f9_auto_flush_at_capacity_includes_backfilled_render_cpu_ms_on_final_row() {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "verdantor_f9_autoflush_test_{}_{nanos}",
        std::process::id()
    ));
    let telemetry = Arc::new(crate::world_sync::RenderTelemetry::default());

    let mut app = App::new();
    app.insert_resource(Time::<Real>::default())
        .insert_resource(Time::<Virtual>::default())
        .insert_resource(Time::<()>::default())
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<ViewConfig>()
        .insert_resource(CameraState::new(false))
        .insert_resource(WorldSyncState::new(false))
        .insert_resource(SharedRenderTelemetry(Arc::clone(&telemetry)))
        .insert_resource(SavesRoot(dir.clone()))
        .add_plugins(DiagnosticsPlugin);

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

    let diag_dir = dir.join("diagnostics");
    let trace_file = fs::read_dir(&diag_dir)
        .expect("diagnostics dir created")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("trace-") && n.ends_with(".csv"))
        })
        .expect("auto-flushed trace csv written");
    let csv_text = fs::read_to_string(&trace_file).expect("read trace csv");
    let lines: Vec<&str> = csv_text.lines().collect();
    assert_eq!(lines.len(), 1 + TRACE_MAX_SAMPLES);
    let last_cols: Vec<&str> = lines.last().unwrap().split(',').collect();
    assert_eq!(last_cols[0], final_seq.to_string());
    assert_eq!(last_cols[7], "12.345");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn collect_fresh_gpu_pass_samples_handles_dual_cameras_excludes_stale_and_decodes_frame_seq() {
    use bevy::diagnostic::{Diagnostic, DiagnosticMeasurement, DiagnosticPath};

    let mut store = DiagnosticsStore::default();
    let mut last_batch_time = None;
    assert!(collect_fresh_gpu_pass_samples(&store, &mut last_batch_time).is_empty());

    let t1 = Instant::now();
    let seq1: u64 = (3_u64 << 32) | 42_u64;
    let add = |store: &mut DiagnosticsStore, path: &'static str, time: Instant, value: f64| {
        let dp = DiagnosticPath::new(path);
        if store.get(&dp).is_none() {
            store.add(Diagnostic::new(dp.clone()));
        }
        store
            .get_mut(&dp)
            .unwrap()
            .add_measurement(DiagnosticMeasurement { time, value });
    };

    add(
        &mut store,
        "render/main_opaque_pass_3d/elapsed_gpu",
        t1,
        2.50,
    );
    // 模拟双相机同帧写出两条同名 Pass 记录（均带批次时间 t1）：两条必须都被累加，不能被 back() 丢弃。
    add(&mut store, "render/upscaling/elapsed_gpu", t1, 0.40);
    add(&mut store, "render/upscaling/elapsed_gpu", t1, 0.60);
    // 4 段嵌套路径不得重复累加。
    add(&mut store, "render/cas/cas_pass/elapsed_gpu", t1, 9.99);
    add(
        &mut store,
        DIAG_GPU_FRAME_SEQ_LO_PATH,
        t1,
        f64::from((seq1 & 0xffff_ffff) as u32),
    );
    add(
        &mut store,
        DIAG_GPU_FRAME_SEQ_HI_PATH,
        t1,
        f64::from((seq1 >> 32) as u32),
    );

    let batch1 = collect_fresh_gpu_pass_samples(&store, &mut last_batch_time);
    assert_eq!(batch1.len(), 1);
    assert_eq!(batch1[0].frame_seq, Some(seq1));
    assert!(
        (batch1[0].gpu_pass_ms - 3.50).abs() < 1e-4,
        "got {:?}",
        batch1[0]
    );

    // 同一批次无新数据到达时不得重复回报旧值。
    assert!(collect_fresh_gpu_pass_samples(&store, &mut last_batch_time).is_empty());

    // 模拟 EcoOff 关闭 3D 后仅 2D Pass 产生新批次 t2（且未带 frame_seq 标签）：
    // 陈旧停留在 t1 的 3D Pass 必须被排除，且无标签批次 frame_seq 必须为 None。
    let t2 = t1 + Duration::from_millis(16);
    add(&mut store, "render/upscaling/elapsed_gpu", t2, 0.25);
    let batch2 = collect_fresh_gpu_pass_samples(&store, &mut last_batch_time);
    assert_eq!(batch2.len(), 1);
    assert_eq!(batch2[0].frame_seq, None);
    assert!(
        (batch2[0].gpu_pass_ms - 0.25).abs() < 1e-4,
        "got {:?}",
        batch2[0]
    );
}

#[test]
fn collect_fresh_gpu_pass_batch_separates_passes_and_rejects_ambiguous_multi_view() {
    use bevy::diagnostic::{Diagnostic, DiagnosticMeasurement, DiagnosticPath};

    let add_diag = |store: &mut DiagnosticsStore, t: Instant, path: &'static str, vals: &[f64]| {
        let dp = DiagnosticPath::new(path);
        if store.get(&dp).is_none() {
            store.add(Diagnostic::new(dp.clone()));
        }
        let d = store.get_mut(&dp).unwrap();
        for &v in vals {
            d.add_measurement(DiagnosticMeasurement { time: t, value: v });
        }
    };

    // 1. 单主 3D 视图（含 Bevy 0.20.1 EARLY+LATE 两条同名 per_view_shadow_pass）+ 2D/UI + 未分类通道必须精确分桶。
    let mut store = DiagnosticsStore::default();
    let mut last_batch_time = None;
    let t1 = Instant::now();
    add_diag(
        &mut store,
        t1,
        "render/main_opaque_pass_3d/elapsed_gpu",
        &[2.40],
    );
    add_diag(&mut store, t1, "render/early prepass/elapsed_gpu", &[0.55]);
    add_diag(
        &mut store,
        t1,
        "render/per_view_shadow_pass/elapsed_gpu",
        &[0.55, 0.20],
    );
    add_diag(&mut store, t1, BENCH_GPU_PHASE_TAG_PATH, &[5.0]);
    add_diag(&mut store, t1, "render/ui/elapsed_gpu", &[0.20]);
    add_diag(
        &mut store,
        t1,
        "render/main_opaque_pass_2d/elapsed_gpu",
        &[0.15],
    );
    add_diag(
        &mut store,
        t1,
        "render/main_transparent_pass_3d/elapsed_gpu",
        &[0.30],
    );
    add_diag(
        &mut store,
        t1,
        "render/auxiliary_views/elapsed_gpu",
        &[0.10],
    );
    // 4 段嵌套子区间（cas_pass 与 shadow indirect）严禁与父区间重复累加。
    add_diag(&mut store, t1, "render/cas/cas_pass/elapsed_gpu", &[9.99]);
    add_diag(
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
    add_diag(
        &mut store,
        t2,
        "render/main_opaque_pass_3d/elapsed_gpu",
        &[1.10, 2.40],
    );
    add_diag(
        &mut store,
        t2,
        "render/early prepass/elapsed_gpu",
        &[0.30, 0.55],
    );
    add_diag(
        &mut store,
        t2,
        "render/per_view_shadow_pass/elapsed_gpu",
        &[0.45, 0.75],
    );
    add_diag(&mut store, t2, "render/ui/elapsed_gpu", &[0.20]);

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
    use crate::world_sync::{
        ExtractedTerrainMeshes, RENDER_CPU_RING_CAP, RenderCpuFrameTimer, RenderTelemetry,
        mark_render_cpu_start, record_render_cpu_end,
    };
    use bevy::render::{Render, RenderSystems};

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
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "verdantor_nohud_diag_{}_{nanos}",
        std::process::id()
    ));
    let telemetry = Arc::new(crate::world_sync::RenderTelemetry::default());
    // 预设过期旧值（未置位 gpu_geom_bytes_fresh），验证不会泄漏进环形缓冲或 F10 快照。
    telemetry.update_published_metrics(|m| m.gpu_geom_bytes = 123_456);

    let mut sync = WorldSyncState::new(false);
    let bytes_4mib = 4 * 1024 * 1024;
    sync.seed_test_installed_bytes(world::LodCoord::l0(ChunkCoord::new(0, 0, 0)), bytes_4mib);

    let mut app = App::new();
    app.insert_resource(Time::<Real>::default())
        .insert_resource(Time::<Virtual>::default())
        .insert_resource(Time::<()>::default())
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<ViewConfig>()
        .insert_resource(CameraState::new(false))
        .insert_resource(sync)
        .insert_resource(SharedRenderTelemetry(Arc::clone(&telemetry)))
        .insert_resource(SavesRoot(dir.clone()))
        .init_resource::<FrameDiagnostics>()
        .init_resource::<DebugViewMode>()
        .add_systems(
            Update,
            (sample_frame_diagnostics, handle_debug_hotkeys).chain(),
        );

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
    app.world_mut()
        .resource_mut::<Time<Real>>()
        .advance_by(Duration::from_millis(8));
    app.update();
    // 再推进 1 帧让 prev_frame 对齐写入 ring。
    app.world_mut()
        .resource_mut::<Time<Real>>()
        .advance_by(Duration::from_millis(8));
    app.update();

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

    let diag_dir = dir.join("diagnostics");
    let toml_path = fs::read_dir(&diag_dir)
        .expect("diagnostics dir exists")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("diag-") && n.ends_with(".toml"))
        })
        .expect("diag toml written");
    let raw_toml = fs::read_to_string(&toml_path).unwrap();
    assert!(
        raw_toml.contains("gpu_geom_mib = 10.0"),
        "F9+F10 同帧快照必须回退至真实 10 MiB 驻留值:\n{raw_toml}"
    );
    let _ = fs::remove_dir_all(&dir);
}

fn make_auto_freeze_test_app(
    dir: &Path,
    telemetry: Arc<crate::world_sync::RenderTelemetry>,
    with_menu: bool,
) -> App {
    let mut sync = WorldSyncState::new(false);
    sync.set_active_world(Some("world-a".to_owned()), 0x1234);
    let mut app = App::new();
    app.insert_resource(Time::<Real>::default())
        .insert_resource(Time::<Virtual>::default())
        .insert_resource(Time::<()>::default())
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<ViewConfig>()
        .insert_resource(CameraState::new(with_menu))
        .insert_resource(sync)
        .insert_resource(SharedRenderTelemetry(telemetry))
        .insert_resource(SavesRoot(dir.to_path_buf()))
        .add_plugins(DiagnosticsPlugin);
    if with_menu {
        app.insert_resource(PauseMenuState::for_mode(GameMode::Playing));
    }
    app
}

fn step_synthetic_frame(app: &mut App, dt_us: u64) {
    let delta = Duration::from_micros(dt_us);
    app.world_mut()
        .resource_mut::<MainCpuFrameTimer>()
        .rewind_prev_first(delta);
    app.world_mut()
        .resource_mut::<Time<Real>>()
        .advance_by(delta);
    app.world_mut().resource_mut::<Time<()>>().advance_by(delta);
    app.update();
}

fn list_files_in(dir: &Path, prefix: &str, ext: &str) -> Vec<PathBuf> {
    let Ok(rd) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out: Vec<PathBuf> = rd
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with(prefix) && n.ends_with(ext))
        })
        .collect();
    out.sort();
    out
}

fn list_diag_files(dir: &Path, prefix: &str, ext: &str) -> Vec<PathBuf> {
    list_files_in(&diagnostics_dir(dir), prefix, ext)
}

fn list_auto_freeze_files(dir: &Path, prefix: &str, ext: &str) -> Vec<PathBuf> {
    list_files_in(&auto_freeze_dir(dir), prefix, ext)
}

fn unique_test_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let seq = NEXT_EXPORT_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "verdantor_{tag}_{}_{nanos}_{seq}",
        std::process::id()
    ))
}

#[test]
fn auto_freeze_thresholds_instant_10s_pre_snapshot_3s_post_tail_and_late_render_ack() {
    let dir = unique_test_dir("auto_freeze_core");
    let telemetry = Arc::new(crate::world_sync::RenderTelemetry::default());
    let mut app = make_auto_freeze_test_app(&dir, Arc::clone(&telemetry), true);

    // 先跑 10.2s 正常 300 FPS 帧（3,060 帧 @ 3.34ms）填满 10s 事前窗。
    for _ in 0..3_060 {
        step_synthetic_frame(&mut app, 3_340);
    }

    // 1. 阈值下侧（85ms < 100ms）：不得触发自动留证。
    step_synthetic_frame(&mut app, 85_000);
    assert!(
        !app.world()
            .resource::<FrameDiagnostics>()
            .has_active_freeze_capture()
    );

    // 2. 120ms 自动保全档（100ms..250ms）：触发 auto_preserve 并在 3s 尾段后异步落盘。
    let seq_120 = app.world().resource::<MainCpuFrameTimer>().current_seq();
    step_synthetic_frame(&mut app, 120_000);
    assert!(
        app.world()
            .resource::<FrameDiagnostics>()
            .has_active_freeze_capture()
    );
    for _ in 0..910 {
        step_synthetic_frame(&mut app, 3_340);
    }
    assert!(
        !app.world()
            .resource::<FrameDiagnostics>()
            .has_active_freeze_capture()
    );
    assert!(
        app.world()
            .resource::<FrameDiagnostics>()
            .wait_auto_freeze_writes(Duration::from_secs(5))
    );

    // 3. 已知 FRZ-001 级别 ~594ms 严重冻结（>= 250ms）：
    //    先再跑足 10.2s 前史，在 seq_frz 注入 594ms 停顿，并在恢复后晚 3 帧回签 render_cpu_ms = 588.5ms，
    //    随后模拟高帧率跑 4,500 帧（远超 3,600 帧常驻环容量），证明事前环已于恢复当下冻结而未被覆盖。
    for _ in 0..3_060 {
        step_synthetic_frame(&mut app, 3_340);
    }
    let seq_frz = app.world().resource::<MainCpuFrameTimer>().current_seq();
    step_synthetic_frame(&mut app, 594_000);
    assert!(
        app.world()
            .resource::<FrameDiagnostics>()
            .has_active_freeze_capture()
    );

    // 模拟渲染线程晚 3 帧回签慢帧 seq_frz 的 588.5ms 渲染调度耗时。
    for _ in 0..3 {
        step_synthetic_frame(&mut app, 3_340);
    }
    telemetry.push_render_cpu_sample(seq_frz, 588_500_000);

    // 跑完 3s 尾段后再额外跑 3,600 帧彻底冲刷常驻环，确认冻结的 10s 事前快照丝毫无损。
    for _ in 0..4_510 {
        step_synthetic_frame(&mut app, 3_340);
    }
    assert!(
        app.world()
            .resource::<FrameDiagnostics>()
            .wait_auto_freeze_writes(Duration::from_secs(5))
    );

    let tomls = list_auto_freeze_files(&dir, "freeze-", ".toml");
    assert!(list_diag_files(&dir, "freeze-", ".toml").is_empty());
    assert_eq!(
        tomls.len(),
        2,
        "expected 1 auto_preserve + 1 priority_freeze"
    );

    let auto_toml = fs::read_to_string(
        tomls
            .iter()
            .find(|p| p.to_string_lossy().ends_with("-a.toml"))
            .expect("auto_preserve toml"),
    )
    .unwrap();
    let prio_toml_path = tomls
        .iter()
        .find(|p| p.to_string_lossy().ends_with("-p.toml"))
        .expect("priority_freeze toml");
    let prio_toml = fs::read_to_string(prio_toml_path).unwrap();

    let auto_val: toml::Value = toml::from_str(&auto_toml).expect("parse auto toml");
    let prio_val: toml::Value = toml::from_str(&prio_toml).expect("parse priority toml");
    assert_eq!(auto_val["schema_version"].as_integer(), Some(2));
    assert_eq!(
        auto_val["capture"]["trigger"].as_str(),
        Some("auto_preserve")
    );
    assert_eq!(
        auto_val["capture"]["event_frame_seq"].as_integer(),
        Some(seq_120 as i64)
    );
    assert_eq!(
        prio_val["capture"]["trigger"].as_str(),
        Some("priority_freeze")
    );
    assert_eq!(
        prio_val["capture"]["severity"].as_str(),
        Some("priority_freeze")
    );
    assert_eq!(
        prio_val["capture"]["event_frame_seq"].as_integer(),
        Some(seq_frz as i64)
    );
    assert_ne!(
        auto_val["capture"]["event_id"].as_str(),
        prio_val["capture"]["event_id"].as_str()
    );
    assert!(
        prio_val["capture"]["pre_covered_ms"].as_float().unwrap() >= 9_950.0,
        "priority freeze must cover >=10s pre history: {prio_toml}"
    );
    assert!(
        prio_val["capture"]["post_covered_ms"].as_float().unwrap() >= 3_000.0,
        "priority freeze must cover >=3s post tail: {prio_toml}"
    );
    assert!(prio_val["capture"].get("pre_gap_reason").is_none());
    assert!(prio_val["capture"].get("post_gap_reason").is_none());
    assert_eq!(
        prio_val["capture"]["render_ack_status"].as_str(),
        Some("acked")
    );
    assert!(
        (prio_val["perf"]["render_cpu_ms"].as_float().unwrap() - 588.5).abs() < 1e-2,
        "late render_cpu_ms must backfill priority freeze TOML: {prio_toml}"
    );

    let csv_name = prio_val["capture"]["timeline_csv"].as_str().unwrap();
    let csv_text = fs::read_to_string(auto_freeze_dir(&dir).join(csv_name)).unwrap();
    let lines: Vec<&str> = csv_text.lines().collect();
    assert!(lines[0].ends_with(",mono_ms,context,segment"));
    let mut pre_count = 0_usize;
    let mut event_count = 0_usize;
    let mut post_count = 0_usize;
    let mut prev_frame = 0_u64;
    let mut first_pre_mono = None;
    let mut event_mono = 0.0_f64;
    for line in &lines[1..] {
        let cols: Vec<&str> = line.split(',').collect();
        let f: u64 = cols[0].parse().unwrap();
        assert!(f > prev_frame, "CSV frames must strictly increase");
        prev_frame = f;
        let mono: f64 = cols[27].parse().unwrap();
        match cols[29] {
            "pre" => {
                pre_count += 1;
                if first_pre_mono.is_none() {
                    first_pre_mono = Some(mono);
                }
            }
            "event" => {
                event_count += 1;
                event_mono = mono;
                assert_eq!(f, seq_frz);
                let fms: f32 = cols[1].parse().unwrap();
                assert!(fms >= 594.0);
                assert_eq!(cols[7], "588.500");
            }
            "post" => post_count += 1,
            other => panic!("unexpected CSV segment: {other}"),
        }
    }
    assert_eq!(event_count, 1);
    assert!(pre_count >= 1_500, "pre_count={pre_count}");
    assert!(post_count >= 500, "post_count={post_count}");
    assert!(
        event_mono - first_pre_mono.unwrap() >= 9_950.0,
        "CSV pre segment must retain full ~10s before seq_frz despite post ring rollover"
    );

    // 4. 短会话前史缺口 + 尾段容量触顶缺口语义验证。
    let dir_short = unique_test_dir("auto_freeze_gaps");
    let mut app_short = make_auto_freeze_test_app(
        &dir_short,
        Arc::new(crate::world_sync::RenderTelemetry::default()),
        true,
    );
    app_short
        .world_mut()
        .resource_mut::<FrameDiagnostics>()
        .set_auto_freeze_limits(AutoFreezeLimits {
            post_max_rows: 10,
            ..AutoFreezeLimits::default()
        });
    for _ in 0..70 {
        step_synthetic_frame(&mut app_short, 5_000);
    }
    step_synthetic_frame(&mut app_short, 320_000);
    for _ in 0..12 {
        step_synthetic_frame(&mut app_short, 5_000);
    }
    assert!(
        app_short
            .world()
            .resource::<FrameDiagnostics>()
            .wait_auto_freeze_writes(Duration::from_secs(5))
    );
    let gap_tomls = list_auto_freeze_files(&dir_short, "freeze-", ".toml");
    assert_eq!(gap_tomls.len(), 1);
    let gap_val: toml::Value = toml::from_str(&fs::read_to_string(&gap_tomls[0]).unwrap()).unwrap();
    assert_eq!(
        gap_val["capture"]["pre_gap_reason"].as_str(),
        Some("session_shorter_than_window")
    );
    assert_eq!(
        gap_val["capture"]["post_gap_reason"].as_str(),
        Some("post_buffer_capacity_capped")
    );
    assert_eq!(gap_val["capture"]["post_frames"].as_integer(), Some(10));

    drop(app);
    drop(app_short);
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&dir_short);
}

#[test]
fn expected_pauses_are_tagged_and_excluded_from_auto_freeze_and_bench_cold_load_is_excluded() {
    let dir = unique_test_dir("auto_freeze_pauses");
    let telemetry = Arc::new(crate::world_sync::RenderTelemetry::default());
    let mut app = make_auto_freeze_test_app(&dir, Arc::clone(&telemetry), true);

    for _ in 0..70 {
        step_synthetic_frame(&mut app, 5_000);
    }

    // 1. Paused 菜单暂停 400ms：记入 expected_pauses.paused，不触发冻结留证。
    app.world_mut().resource_mut::<PauseMenuState>().mode = GameMode::Paused;
    step_synthetic_frame(&mut app, 400_000);
    app.world_mut().resource_mut::<PauseMenuState>().mode = GameMode::Playing;
    for _ in 0..70 {
        step_synthetic_frame(&mut app, 5_000);
    }

    // 2. 失焦 450ms：记入 expected_pauses.unfocused，不触发冻结留证。
    app.world_mut()
        .resource_mut::<PauseMenuState>()
        .window_unfocused = true;
    step_synthetic_frame(&mut app, 450_000);
    app.world_mut()
        .resource_mut::<PauseMenuState>()
        .window_unfocused = false;
    for _ in 0..70 {
        step_synthetic_frame(&mut app, 5_000);
    }

    // 3. Title 页 350ms：记入 expected_pauses.title。
    app.world_mut().resource_mut::<PauseMenuState>().mode = GameMode::Title;
    step_synthetic_frame(&mut app, 350_000);
    app.world_mut().resource_mut::<PauseMenuState>().mode = GameMode::Playing;
    for _ in 0..70 {
        step_synthetic_frame(&mut app, 5_000);
    }

    // 4. 切世界 500ms：记入 expected_pauses.world_switch。
    app.world_mut()
        .resource_mut::<WorldSyncState>()
        .set_active_world(Some("world-b".to_owned()), 0x5678);
    step_synthetic_frame(&mut app, 500_000);

    let pauses = app.world().resource::<FrameDiagnostics>().expected_pauses();
    assert_eq!(pauses.paused, 1);
    assert_eq!(pauses.unfocused, 1);
    assert_eq!(pauses.title, 1);
    assert_eq!(pauses.world_switch, 1);
    assert!(
        !app.world()
            .resource::<FrameDiagnostics>()
            .has_active_freeze_capture()
    );
    assert!(list_auto_freeze_files(&dir, "freeze-", ".toml").is_empty());
    assert!(list_diag_files(&dir, "freeze-", ".toml").is_empty());

    // 5. 基准 ColdLoad 阶段 400ms 必须排除，进入 BenchActive 后 300ms 必须捕获并标记 context = "bench"。
    let dir_bench = unique_test_dir("auto_freeze_bench");
    let mut bench_app = make_auto_freeze_test_app(
        &dir_bench,
        Arc::new(crate::world_sync::RenderTelemetry::default()),
        false,
    );
    bench_app
        .world_mut()
        .resource_mut::<FrameDiagnostics>()
        .set_bench_activity(BenchActivity::ColdLoad);
    for _ in 0..5 {
        step_synthetic_frame(&mut bench_app, 5_000);
    }
    step_synthetic_frame(&mut bench_app, 400_000);
    assert_eq!(
        bench_app
            .world()
            .resource::<FrameDiagnostics>()
            .expected_pauses()
            .cold_load,
        1
    );
    assert!(
        !bench_app
            .world()
            .resource::<FrameDiagnostics>()
            .has_active_freeze_capture()
    );

    bench_app
        .world_mut()
        .resource_mut::<FrameDiagnostics>()
        .set_bench_activity(BenchActivity::Active);
    for _ in 0..6 {
        step_synthetic_frame(&mut bench_app, 5_000);
    }
    step_synthetic_frame(&mut bench_app, 300_000);
    assert!(
        bench_app
            .world()
            .resource::<FrameDiagnostics>()
            .has_active_freeze_capture()
    );
    for _ in 0..620 {
        step_synthetic_frame(&mut bench_app, 5_000);
    }
    assert!(
        bench_app
            .world()
            .resource::<FrameDiagnostics>()
            .wait_auto_freeze_writes(Duration::from_secs(5))
    );
    let bench_tomls = list_auto_freeze_files(&dir_bench, "freeze-", ".toml");
    assert_eq!(bench_tomls.len(), 1);
    let bench_val: toml::Value =
        toml::from_str(&fs::read_to_string(&bench_tomls[0]).unwrap()).unwrap();
    assert_eq!(
        bench_val["capture"]["event_context"].as_str(),
        Some("bench")
    );
    assert_eq!(
        bench_val["capture"]["expected_pauses"]["cold_load"].as_integer(),
        Some(1)
    );

    drop(app);
    drop(bench_app);
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&dir_bench);
}

#[test]
fn world_switch_mid_tail_and_app_exit_finalize_without_losing_pre_history() {
    let dir = unique_test_dir("auto_freeze_lifecycle");
    let telemetry = Arc::new(crate::world_sync::RenderTelemetry::default());
    let mut app = make_auto_freeze_test_app(&dir, Arc::clone(&telemetry), true);

    // 1. 世界 A 中触发 350ms 冻结，仅收集 200ms 尾段即切换至世界 B：必须立刻收口并标注 world_switch。
    for _ in 0..100 {
        step_synthetic_frame(&mut app, 5_000);
    }
    step_synthetic_frame(&mut app, 350_000);
    for _ in 0..40 {
        step_synthetic_frame(&mut app, 5_000);
    }
    assert!(
        app.world()
            .resource::<FrameDiagnostics>()
            .has_active_freeze_capture()
    );

    app.world_mut()
        .resource_mut::<WorldSyncState>()
        .set_active_world(Some("world-b".to_owned()), 0x9999);
    step_synthetic_frame(&mut app, 5_000);
    assert!(
        !app.world()
            .resource::<FrameDiagnostics>()
            .has_active_freeze_capture()
    );
    assert!(
        app.world()
            .resource::<FrameDiagnostics>()
            .wait_auto_freeze_writes(Duration::from_secs(5))
    );

    // 2. 世界 B 预热后触发 420ms 冻结，仅收 150ms 尾段即触发 AppExit：必须通过 OnAppExitSystems 干净落盘不丢前史。
    for _ in 0..80 {
        step_synthetic_frame(&mut app, 5_000);
    }
    step_synthetic_frame(&mut app, 420_000);
    for _ in 0..30 {
        step_synthetic_frame(&mut app, 5_000);
    }
    assert!(
        app.world()
            .resource::<FrameDiagnostics>()
            .has_active_freeze_capture()
    );

    app.world_mut().write_message(AppExit::Success);
    step_synthetic_frame(&mut app, 5_000);
    assert!(
        !app.world()
            .resource::<FrameDiagnostics>()
            .has_active_freeze_capture()
    );

    let tomls = list_auto_freeze_files(&dir, "freeze-", ".toml");
    assert_eq!(tomls.len(), 2);
    let v0: toml::Value = toml::from_str(&fs::read_to_string(&tomls[0]).unwrap()).unwrap();
    let v1: toml::Value = toml::from_str(&fs::read_to_string(&tomls[1]).unwrap()).unwrap();
    assert_eq!(v0["world"]["world_name"].as_str(), Some("world-a"));
    assert_eq!(
        v0["capture"]["post_gap_reason"].as_str(),
        Some("world_switch")
    );
    assert!(v0["capture"]["pre_frames"].as_integer().unwrap() >= 90);
    assert!(v0["capture"]["post_covered_ms"].as_float().unwrap() < 1_000.0);

    assert_eq!(v1["world"]["world_name"].as_str(), Some("world-b"));
    assert_eq!(v1["capture"]["post_gap_reason"].as_str(), Some("app_exit"));
    assert!(v1["capture"]["pre_frames"].as_integer().unwrap() >= 70);
    assert_eq!(
        v1["capture"]["pre_gap_reason"].as_str(),
        Some("world_switch_boundary")
    );

    drop(app);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ab003_ab004_concurrent_f10_same_second_non_collision_alignment_and_anti_recursion() {
    let dir = unique_test_dir("auto_freeze_ab003_004");
    let telemetry = Arc::new(crate::world_sync::RenderTelemetry::default());
    let mut app = make_auto_freeze_test_app(&dir, Arc::clone(&telemetry), true);

    for _ in 0..70 {
        step_synthetic_frame(&mut app, 5_000);
    }

    // 触发自动冻结捕获（在途收集 3s 尾段）。
    step_synthetic_frame(&mut app, 280_000);
    assert!(
        app.world()
            .resource::<FrameDiagnostics>()
            .has_active_freeze_capture()
    );

    // 在同一秒内连续两次按 F10，并与自动冻结落盘并发：文件名必须全部唯一无覆盖（AB-003）。
    for _ in 0..2 {
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::F10);
        step_synthetic_frame(&mut app, 5_000);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
    }
    for _ in 0..620 {
        step_synthetic_frame(&mut app, 5_000);
    }
    assert!(
        app.world()
            .resource::<FrameDiagnostics>()
            .wait_auto_freeze_writes(Duration::from_secs(5))
    );

    let diag_tomls = list_diag_files(&dir, "diag-", ".toml");
    let ring_csvs = list_diag_files(&dir, "ring-", ".csv");
    let freeze_tomls = list_auto_freeze_files(&dir, "freeze-", ".toml");
    assert!(list_diag_files(&dir, "freeze-", ".toml").is_empty());
    assert_eq!(diag_tomls.len(), 2, "rapid F10 presses must not overwrite");
    assert_eq!(ring_csvs.len(), 2, "rapid F10 ring CSVs must not overwrite");
    assert_eq!(freeze_tomls.len(), 1);

    // AB-004 校验：[perf] 与 [perf.event_queues] 严格对齐已完成帧 N，[memory] 明确标注为导出时实时快照帧 N+1。
    let f10_val: toml::Value =
        toml::from_str(&fs::read_to_string(&diag_tomls[0]).unwrap()).unwrap();
    let perf_seq = f10_val["perf"]["frame_seq"].as_integer().unwrap();
    let queue_seq = f10_val["perf"]["event_queues"]["frame_seq"]
        .as_integer()
        .unwrap();
    let mem_seq = f10_val["memory"]["snapshot_frame_seq"]
        .as_integer()
        .unwrap();
    assert_eq!(perf_seq, queue_seq);
    assert_eq!(mem_seq, perf_seq + 1);
    assert_eq!(
        f10_val["memory"]["snapshot_scope"].as_str(),
        Some("export_time_live")
    );

    // 防递归校验：手动 F10 当帧若因同步写盘造成 300ms 停顿，必须被标记为 diagnostic_export 且不得递归触发自动冻结！
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::F10);
    step_synthetic_frame(&mut app, 5_000);
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .reset_all();
    step_synthetic_frame(&mut app, 300_000);
    assert!(
        !app.world()
            .resource::<FrameDiagnostics>()
            .has_active_freeze_capture(),
        "F10 export stall must not recursively trigger auto-freeze"
    );
    assert_eq!(
        app.world()
            .resource::<FrameDiagnostics>()
            .expected_pauses()
            .diagnostic_export,
        1
    );

    drop(app);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn auto_freeze_burst_coalescing_queue_disk_caps_and_write_failure_isolation() {
    // 1. 尾段内连发停顿合并与优先级升级（150ms -> 410ms 合并为单个 priority_freeze）。
    let dir_burst = unique_test_dir("auto_freeze_burst");
    let mut app = make_auto_freeze_test_app(
        &dir_burst,
        Arc::new(crate::world_sync::RenderTelemetry::default()),
        true,
    );
    for _ in 0..70 {
        step_synthetic_frame(&mut app, 5_000);
    }
    step_synthetic_frame(&mut app, 150_000);
    for _ in 0..20 {
        step_synthetic_frame(&mut app, 5_000);
    }
    step_synthetic_frame(&mut app, 410_000);
    for _ in 0..600 {
        step_synthetic_frame(&mut app, 5_000);
    }
    assert!(
        app.world()
            .resource::<FrameDiagnostics>()
            .wait_auto_freeze_writes(Duration::from_secs(5))
    );
    let burst_tomls = list_auto_freeze_files(&dir_burst, "freeze-", ".toml");
    assert_eq!(burst_tomls.len(), 1);
    assert!(burst_tomls[0].to_string_lossy().ends_with("-p.toml"));
    let burst_val: toml::Value =
        toml::from_str(&fs::read_to_string(&burst_tomls[0]).unwrap()).unwrap();
    assert_eq!(
        burst_val["capture"]["severity"].as_str(),
        Some("priority_freeze")
    );
    assert_eq!(
        burst_val["capture"]["coalesced_stalls"].as_integer(),
        Some(1)
    );
    assert!(burst_val["capture"]["max_stall_ms"].as_float().unwrap() >= 410.0);
    assert_eq!(
        burst_val["capture"]["coalesced_events"]
            .as_array()
            .map(Vec::len),
        Some(1)
    );
    drop(app);

    // 2. 待写队列深度硬上限 + 高优先级置换低优先级 + 磁盘文件数/字节硬上限（不误删手动 diag-*）。
    let dir_cap = unique_test_dir("auto_freeze_caps");
    let mut app_cap = make_auto_freeze_test_app(
        &dir_cap,
        Arc::new(crate::world_sync::RenderTelemetry::default()),
        true,
    );
    let tight_limits = AutoFreezeLimits {
        pre_target_secs: 0.2,
        post_target_secs: 0.05,
        post_max_rows: 16,
        write_queue_cap: 2,
        disk_budget_bytes: 512 * 1024,
        disk_max_files: 4, // 至多保留 2 组 freeze-*（4 个文件）
        burst_window_ms: 60_000.0,
        burst_max_auto_preserve: 10,
        burst_max_priority: 10,
    };
    {
        let mut diag = app_cap.world_mut().resource_mut::<FrameDiagnostics>();
        diag.set_auto_freeze_limits(tight_limits);
        diag.auto_writer.set_worker_paused(true);
    }
    // 先写一份手动 F10，验证磁盘清理绝不会触碰 diag-* / ring-*。
    for _ in 0..70 {
        step_synthetic_frame(&mut app_cap, 5_000);
    }
    app_cap
        .world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::F10);
    step_synthetic_frame(&mut app_cap, 5_000);
    app_cap
        .world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .reset_all();
    step_synthetic_frame(&mut app_cap, 5_000);

    // 后台线程暂停期间连续完成 4 组捕获（2 个 AutoPreserve + 1 个 PriorityFreeze + 1 个 AutoPreserve）：
    // 队列上限为 2 -> 应丢弃 2 组，且 PriorityFreeze 挤掉 1 个 AutoPreserve。
    for stall_us in [120_000_u64, 130_000, 320_000, 140_000] {
        step_synthetic_frame(&mut app_cap, stall_us);
        for _ in 0..12 {
            step_synthetic_frame(&mut app_cap, 5_000);
        }
    }
    {
        let diag = app_cap.world().resource::<FrameDiagnostics>();
        assert_eq!(diag.auto_writer_stats().dropped_queue_full, 2);
        diag.auto_writer.set_worker_paused(false);
        assert!(diag.wait_auto_freeze_writes(Duration::from_secs(5)));
    }
    let after_queue = list_auto_freeze_files(&dir_cap, "freeze-", ".toml");
    assert_eq!(after_queue.len(), 2);
    assert!(
        after_queue
            .iter()
            .any(|p| p.to_string_lossy().ends_with("-p.toml")),
        "priority freeze must survive queue cap eviction"
    );

    // 再触发 2 组 PriorityFreeze，验证磁盘硬上限 disk_max_files=4 自动淘汰旧 freeze-*，且手动 diag-* 完好。
    for _ in 0..2 {
        step_synthetic_frame(&mut app_cap, 350_000);
        for _ in 0..12 {
            step_synthetic_frame(&mut app_cap, 5_000);
        }
    }
    assert!(
        app_cap
            .world()
            .resource::<FrameDiagnostics>()
            .wait_auto_freeze_writes(Duration::from_secs(5))
    );
    let final_freeze_tomls = list_auto_freeze_files(&dir_cap, "freeze-", ".toml");
    let final_freeze_csvs = list_auto_freeze_files(&dir_cap, "freeze-", ".csv");
    assert!(list_diag_files(&dir_cap, "freeze-", ".toml").is_empty());
    assert!(final_freeze_tomls.len() + final_freeze_csvs.len() <= 4);
    assert_eq!(
        list_diag_files(&dir_cap, "diag-", ".toml").len(),
        1,
        "manual F10 diag must never be deleted by auto-freeze disk cap"
    );
    drop(app_cap);

    // 3. 写盘失败隔离：在 saves_root/diagnostics 放置同名普通文件阻断创建目录，
    //    客户端不得 panic 且同 saves_root 下世界存档 WorldStorage 读写完全不受影响！
    let dir_fail = unique_test_dir("auto_freeze_fail_iso");
    fs::create_dir_all(&dir_fail).unwrap();
    fs::write(dir_fail.join("diagnostics"), b"not-a-directory").unwrap();

    let mut app_fail = make_auto_freeze_test_app(
        &dir_fail,
        Arc::new(crate::world_sync::RenderTelemetry::default()),
        true,
    );
    app_fail
        .world_mut()
        .resource_mut::<FrameDiagnostics>()
        .set_auto_freeze_limits(AutoFreezeLimits {
            post_target_secs: 0.05,
            ..AutoFreezeLimits::default()
        });
    for _ in 0..70 {
        step_synthetic_frame(&mut app_fail, 5_000);
    }
    step_synthetic_frame(&mut app_fail, 310_000);
    for _ in 0..15 {
        step_synthetic_frame(&mut app_fail, 5_000);
    }
    assert!(
        app_fail
            .world()
            .resource::<FrameDiagnostics>()
            .wait_auto_freeze_writes(Duration::from_secs(5))
    );
    let fail_stats = app_fail
        .world()
        .resource::<FrameDiagnostics>()
        .auto_writer_stats();
    assert_eq!(fail_stats.failed_writes, 1);
    assert_eq!(fail_stats.completed_writes, 0);

    // 同目录下真实 WorldStorage 存档保存与刷新必须 100% 正常。
    let world_dir = dir_fail.join("world-save-check");
    let storage = world::WorldStorage::create_new(&world_dir, world::WorldMeta::with_seed(42))
        .expect("create world storage");
    let meta = storage.meta();
    storage.save_meta(meta).expect("save world.meta unaffected");
    storage.flush().expect("flush world storage unaffected");
    drop(storage);
    drop(app_fail);

    let _ = fs::remove_dir_all(&dir_burst);
    let _ = fs::remove_dir_all(&dir_cap);
    let _ = fs::remove_dir_all(&dir_fail);
}

#[test]
fn auto_freeze_gpu_pass_backfills_exact_frame_seq_during_tail_without_misattribution() {
    use bevy::diagnostic::{Diagnostic, DiagnosticMeasurement, DiagnosticPath};

    let dir = unique_test_dir("auto_freeze_gpu_backfill");
    let telemetry = Arc::new(crate::world_sync::RenderTelemetry::default());
    let mut app = make_auto_freeze_test_app(&dir, Arc::clone(&telemetry), true);
    app.insert_resource(DiagnosticsStore::default());
    app.world_mut()
        .resource_mut::<FrameDiagnostics>()
        .set_auto_freeze_limits(AutoFreezeLimits {
            pre_target_secs: 0.6,
            post_target_secs: 0.5,
            ..AutoFreezeLimits::default()
        });
    // 同时开启 F9 连续录制以覆盖 trace_rows 的 >64 帧滞后回填路径。
    step_synthetic_frame(&mut app, 5_000);
    app.world_mut()
        .resource_mut::<FrameDiagnostics>()
        .start_trace(Duration::ZERO);

    for _ in 0..5 {
        step_synthetic_frame(&mut app, 5_000);
    }
    // seq_pre_old 位于冻结前 >70 帧处，用于验证 pre_rows 与 trace_rows 在 >64 帧深度下仍能精确回填。
    let seq_pre_old = app.world().resource::<MainCpuFrameTimer>().current_seq();
    for _ in 0..75 {
        step_synthetic_frame(&mut app, 5_000);
    }

    // 1. 触发 360ms 冻结帧 seq_stall：恢复当下尚未收到该帧的 GPU 时间戳批次，event_row.gpu_pass_ms 必须初值为 None。
    let seq_stall = app.world().resource::<MainCpuFrameTimer>().current_seq();
    step_synthetic_frame(&mut app, 360_000);
    {
        let diag = app.world().resource::<FrameDiagnostics>();
        let cap = diag
            .active_capture
            .as_ref()
            .expect("freeze capture must be active");
        assert_eq!(cap.event_row.frame, seq_stall);
        assert_eq!(cap.event_row.gpu_pass_ms, None);
        assert_eq!(cap.snapshot.perf.gpu_pass_ms, None);
        assert!(cap.pre_rows.len() > 70);
    }

    // 记录尾段首帧 seq_post 后再推进 70 帧（350ms < 500ms 尾段窗），使 seq_post 同样落后尾端 >64 帧。
    let seq_post = app.world().resource::<MainCpuFrameTimer>().current_seq();
    for _ in 0..70 {
        step_synthetic_frame(&mut app, 5_000);
    }

    let push_gpu_batch =
        |app: &mut App, time: Instant, seq: Option<u64>, prepass_ms: f64, opaque_ms: f64| {
            let mut store = app.world_mut().resource_mut::<DiagnosticsStore>();
            let mut add = |path: &'static str, value: f64| {
                let dp = DiagnosticPath::new(path);
                if store.get(&dp).is_none() {
                    store.add(Diagnostic::new(dp.clone()));
                }
                store
                    .get_mut(&dp)
                    .unwrap()
                    .add_measurement(DiagnosticMeasurement { time, value });
            };
            add("render/prepass/elapsed_gpu", prepass_ms);
            add("render/main_opaque_pass_3d/elapsed_gpu", opaque_ms);
            if let Some(s) = seq {
                add(
                    DIAG_GPU_FRAME_SEQ_LO_PATH,
                    f64::from((s & 0xffff_ffff) as u32),
                );
                add(DIAG_GPU_FRAME_SEQ_HI_PATH, f64::from((s >> 32) as u32));
            }
        };

    // 2. 先后到达一个无标签批次 + 滞后 >64 帧的 seq_pre_old（4.25ms）与 seq_post（2.10ms）带标签批次：
    //    无标签或非冻结帧批次都绝不能误写到冻结帧 seq_stall 上，同时 pre_rows / post_rows / trace_rows 均须回填成功！
    let t_untagged = Instant::now();
    push_gpu_batch(&mut app, t_untagged, None, 1.00, 8.88);
    let t_pre_old = t_untagged + Duration::from_millis(1);
    push_gpu_batch(&mut app, t_pre_old, Some(seq_pre_old), 1.25, 3.00);
    let t_post = t_pre_old + Duration::from_millis(1);
    push_gpu_batch(&mut app, t_post, Some(seq_post), 0.60, 1.50);

    step_synthetic_frame(&mut app, 5_000);
    if !cfg!(feature = "gpu-timing") {
        // 默认构建下 sample_frame_diagnostics 必须零开销跳过 GPU 扫描（gpu_pass_ms 保持 None）。
        let diag = app.world().resource::<FrameDiagnostics>();
        assert_eq!(
            diag.active_capture.as_ref().unwrap().event_row.gpu_pass_ms,
            None
        );
        assert!(
            diag.active_capture
                .as_ref()
                .unwrap()
                .post_rows
                .iter()
                .all(|r| r.gpu_pass_ms.is_none())
        );
        // 显式调用与 gpu-timing 同一入口的排空回填路径，在默认 cargo test 下完整验证回填逻辑。
        let store = app
            .world_mut()
            .remove_resource::<DiagnosticsStore>()
            .unwrap();
        app.world_mut()
            .resource_mut::<FrameDiagnostics>()
            .drain_and_backfill_gpu_pass_samples(&store);
        app.insert_resource(store);
    }
    {
        let diag = app.world().resource::<FrameDiagnostics>();
        let cap = diag.active_capture.as_ref().unwrap();
        assert_eq!(
            cap.event_row.gpu_pass_ms, None,
            "untagged or unrelated GPU batches must not overwrite stall event_row"
        );
        let pre_old_row = cap
            .pre_rows
            .iter()
            .find(|r| r.frame == seq_pre_old)
            .expect("seq_pre_old row present in pre_rows");
        assert!(
            (pre_old_row
                .gpu_pass_ms
                .expect("seq_pre_old >64f delayed gpu backfilled")
                - 4.25)
                .abs()
                < 1e-3
        );
        let post_row = cap
            .post_rows
            .iter()
            .find(|r| r.frame == seq_post)
            .expect("seq_post row present in post_rows");
        assert!(
            (post_row
                .gpu_pass_ms
                .expect("seq_post >64f delayed gpu backfilled")
                - 2.10)
                .abs()
                < 1e-3
        );
        for (seq, expected) in [(seq_pre_old, 4.25_f32), (seq_post, 2.10_f32)] {
            let trace_row = diag
                .trace_rows
                .iter()
                .find(|r| r.frame == seq)
                .expect("delayed seq present in trace_rows");
            assert!(
                (trace_row
                    .gpu_pass_ms
                    .expect("trace_rows >64f delayed gpu backfilled")
                    - expected)
                    .abs()
                    < 1e-3
            );
        }
    }

    // 3. 在尾段收尾前，滞后的冻结帧 seq_stall 自身 GPU 批次到达（3.25 + 11.50 = 14.75ms）：
    //    必须精确回填到 cap.event_row 与 trace_rows，并最终体现在落盘 TOML [perf].gpu_pass_ms 与 CSV event 行中！
    let t_stall = t_post + Duration::from_millis(1);
    push_gpu_batch(&mut app, t_stall, Some(seq_stall), 3.25, 11.50);
    step_synthetic_frame(&mut app, 5_000);
    if !cfg!(feature = "gpu-timing") {
        let store = app
            .world_mut()
            .remove_resource::<DiagnosticsStore>()
            .unwrap();
        app.world_mut()
            .resource_mut::<FrameDiagnostics>()
            .drain_and_backfill_gpu_pass_samples(&store);
        app.insert_resource(store);
    }
    {
        let diag = app.world().resource::<FrameDiagnostics>();
        let trace_stall = diag
            .trace_rows
            .iter()
            .find(|r| r.frame == seq_stall)
            .expect("seq_stall present in trace_rows");
        assert!((trace_stall.gpu_pass_ms.expect("trace_rows stall gpu") - 14.75).abs() < 1e-3);
    }

    // 跑完剩余尾段触发异步落盘。
    for _ in 0..40 {
        step_synthetic_frame(&mut app, 5_000);
    }
    assert!(
        !app.world()
            .resource::<FrameDiagnostics>()
            .has_active_freeze_capture()
    );
    assert!(
        app.world()
            .resource::<FrameDiagnostics>()
            .wait_auto_freeze_writes(Duration::from_secs(5))
    );

    let tomls = list_auto_freeze_files(&dir, "freeze-", ".toml");
    assert_eq!(tomls.len(), 1);
    let toml_text = fs::read_to_string(&tomls[0]).unwrap();
    let val: toml::Value = toml::from_str(&toml_text).unwrap();
    assert!(
        (val["perf"]["gpu_pass_ms"]
            .as_float()
            .expect("TOML [perf].gpu_pass_ms populated")
            - 14.75)
            .abs()
            < 1e-2,
        "finalized TOML [perf].gpu_pass_ms must carry exact backfilled stall GPU value:\n{toml_text}"
    );
    let spike_gpu = val["perf"]["recent_spikes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["frame_index"].as_integer() == Some(seq_stall as i64))
        .and_then(|s| s["gpu_pass_ms"].as_float())
        .expect("spike gpu_pass_ms backfilled");
    assert!((spike_gpu - 14.75).abs() < 1e-2);

    let csv_name = val["capture"]["timeline_csv"].as_str().unwrap();
    let csv_text = fs::read_to_string(auto_freeze_dir(&dir).join(csv_name)).unwrap();
    let mut saw_pre_old = false;
    let mut saw_event = false;
    let mut saw_post = false;
    for line in csv_text.lines().skip(1) {
        let cols: Vec<&str> = line.split(',').collect();
        let f: u64 = cols[0].parse().unwrap();
        if cols[29] == "event" {
            saw_event = true;
            assert_eq!(f, seq_stall);
            assert_eq!(cols[8], "14.750");
        } else if f == seq_pre_old {
            saw_pre_old = true;
            assert_eq!(cols[29], "pre");
            assert_eq!(cols[8], "4.250");
        } else if f == seq_post {
            saw_post = true;
            assert_eq!(cols[29], "post");
            assert_eq!(cols[8], "2.100");
        }
    }
    assert!(saw_pre_old, "CSV must contain pre row for seq_pre_old");
    assert!(saw_event, "CSV must contain event row for seq_stall");
    assert!(saw_post, "CSV must contain post row for seq_post");

    drop(app);
    let _ = fs::remove_dir_all(&dir);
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

#[test]
fn auto_freeze_skips_only_one_boundary_frame_after_unpause_and_focus_regain_while_preserving_hud_warmup()
 {
    let dir = unique_test_dir("auto_freeze_1f_boundary");
    let telemetry = Arc::new(crate::world_sync::RenderTelemetry::default());
    let mut app = make_auto_freeze_test_app(&dir, Arc::clone(&telemetry), true);
    app.world_mut()
        .resource_mut::<FrameDiagnostics>()
        .set_auto_freeze_limits(AutoFreezeLimits {
            pre_target_secs: 0.2,
            post_target_secs: 0.05,
            post_max_rows: 16,
            ..AutoFreezeLimits::default()
        });

    // 仅运行 5 帧基线（远低于 60 帧 HUD 尖刺预热阈值）。
    for _ in 0..5 {
        step_synthetic_frame(&mut app, 5_000);
    }

    // 1. 暂停 -> 恢复：第 1 帧（边界帧）跳过，第 2 帧卡顿立即触发自动冻结，无需等待 60 帧预热。
    app.world_mut().resource_mut::<PauseMenuState>().mode = GameMode::Paused;
    step_synthetic_frame(&mut app, 400_000);
    app.world_mut().resource_mut::<PauseMenuState>().mode = GameMode::Playing;

    // 恢复后第 1 帧（边界帧）：即使出现 300ms 停顿也应记为 Paused 而非触发自动冻结。
    step_synthetic_frame(&mut app, 300_000);
    {
        let diag = app.world().resource::<FrameDiagnostics>();
        assert!(
            !diag.has_active_freeze_capture(),
            "frame 1 after unpause must be skipped as the single boundary frame"
        );
        assert_eq!(diag.expected_pauses().paused, 2);
        assert_eq!(diag.total_spikes(), 0);
    }

    // 恢复后第 2 帧：真实 280ms 卡顿必须立即触发自动冻结，同时 HUD 60 帧尖刺预热仍保持隔离。
    step_synthetic_frame(&mut app, 280_000);
    {
        let diag = app.world().resource::<FrameDiagnostics>();
        assert!(
            diag.has_active_freeze_capture(),
            "frame 2 after unpause must trigger auto-freeze without waiting 60 frames"
        );
        assert_eq!(
            diag.total_spikes(),
            0,
            "HUD 60-frame spike warmup must remain decoupled from auto-freeze"
        );
    }
    for _ in 0..15 {
        step_synthetic_frame(&mut app, 5_000);
    }
    assert!(
        app.world()
            .resource::<FrameDiagnostics>()
            .wait_auto_freeze_writes(Duration::from_secs(5))
    );
    let after_unpause = list_auto_freeze_files(&dir, "freeze-", ".toml");
    assert_eq!(after_unpause.len(), 1);
    let unpause_val: toml::Value =
        toml::from_str(&fs::read_to_string(&after_unpause[0]).unwrap()).unwrap();
    assert_eq!(
        unpause_val["capture"]["event_context"].as_str(),
        Some("active")
    );

    // 2. 失焦 -> 复焦：同样仅跳过 1 帧边界帧，第 2 帧真实 310ms 卡顿立即触发自动冻结。
    app.world_mut()
        .resource_mut::<PauseMenuState>()
        .window_unfocused = true;
    step_synthetic_frame(&mut app, 450_000);
    app.world_mut()
        .resource_mut::<PauseMenuState>()
        .window_unfocused = false;

    // 复焦后第 1 帧（边界帧）：跳过并归入 unfocused。
    step_synthetic_frame(&mut app, 320_000);
    {
        let diag = app.world().resource::<FrameDiagnostics>();
        assert!(
            !diag.has_active_freeze_capture(),
            "frame 1 after focus-regain must be skipped as the single boundary frame"
        );
        assert_eq!(diag.expected_pauses().unfocused, 2);
    }

    // 复焦后第 2 帧：立即触发自动冻结，HUD 60 帧尖刺预热仍不受影响。
    step_synthetic_frame(&mut app, 310_000);
    {
        let diag = app.world().resource::<FrameDiagnostics>();
        assert!(
            diag.has_active_freeze_capture(),
            "frame 2 after focus-regain must trigger auto-freeze without waiting 60 frames"
        );
        assert_eq!(diag.total_spikes(), 0);
    }
    for _ in 0..15 {
        step_synthetic_frame(&mut app, 5_000);
    }
    assert!(
        app.world()
            .resource::<FrameDiagnostics>()
            .wait_auto_freeze_writes(Duration::from_secs(5))
    );
    assert_eq!(list_auto_freeze_files(&dir, "freeze-", ".toml").len(), 2);
    assert!(list_diag_files(&dir, "freeze-", ".toml").is_empty());

    // 3. 跑满 60 帧 HUD 预热后，25ms 尖刺正常计入 HUD 尖刺黑匣子（验证 HUD 预热行为完好）。
    for _ in 0..SPIKE_WARMUP_FRAMES {
        step_synthetic_frame(&mut app, 5_000);
    }
    step_synthetic_frame(&mut app, 25_000);
    assert_eq!(app.world().resource::<FrameDiagnostics>().total_spikes(), 1);

    // 4. 未挂载 SavesRoot 的无头测试环境（如 bench 单元测试）遇 >=100ms 停顿时不得触发落盘或污染 ./saves。
    let mut headless_app = App::new();
    headless_app
        .insert_resource(Time::<Real>::default())
        .insert_resource(Time::<Virtual>::default())
        .insert_resource(Time::<()>::default())
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<ViewConfig>()
        .insert_resource(CameraState::new(false))
        .insert_resource(WorldSyncState::new(false))
        .insert_resource(SharedRenderTelemetry(Arc::new(
            crate::world_sync::RenderTelemetry::default(),
        )))
        .add_plugins(DiagnosticsPlugin);
    for _ in 0..5 {
        step_synthetic_frame(&mut headless_app, 5_000);
    }
    step_synthetic_frame(&mut headless_app, 350_000);
    assert!(
        !headless_app
            .world()
            .resource::<FrameDiagnostics>()
            .has_active_freeze_capture(),
        "auto-freeze must stay disabled when SavesRoot is not mounted"
    );

    drop(headless_app);
    drop(app);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn auto_freeze_isolates_subdir_and_quota_never_touches_parent_manual_or_legacy_files() {
    let dir = unique_test_dir("auto_freeze_subdir_iso");
    let mut app = make_auto_freeze_test_app(
        &dir,
        Arc::new(crate::world_sync::RenderTelemetry::default()),
        true,
    );
    app.world_mut()
        .resource_mut::<FrameDiagnostics>()
        .set_auto_freeze_limits(AutoFreezeLimits {
            pre_target_secs: 0.1,
            post_target_secs: 0.04,
            post_max_rows: 12,
            write_queue_cap: 8,
            disk_budget_bytes: 512 * 1024,
            disk_max_files: 4, // auto-freeze/ 至多保留 2 组（4 个文件）
            burst_window_ms: 60_000.0,
            burst_max_auto_preserve: 10,
            burst_max_priority: 10,
        });

    for _ in 0..5 {
        step_synthetic_frame(&mut app, 5_000);
    }

    // 在父目录 diagnostics/ 写入手动 F10（diag-*.toml + ring-*.csv）与 F9（trace-*.csv）。
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::F10);
    step_synthetic_frame(&mut app, 5_000);
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .reset_all();
    step_synthetic_frame(&mut app, 5_000);

    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::F9);
    step_synthetic_frame(&mut app, 5_000);
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .reset_all();
    for _ in 0..3 {
        step_synthetic_frame(&mut app, 5_000);
    }
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::F9);
    step_synthetic_frame(&mut app, 5_000);
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .reset_all();
    step_synthetic_frame(&mut app, 5_000);

    // 在父目录 diagnostics/ 额外放置历史遗留 freeze-* 文件：配额逻辑绝不得迁移或删除子目录外文件。
    let legacy_toml = diagnostics_dir(&dir).join("freeze-1700000000000-s0000-a.toml");
    let legacy_csv = diagnostics_dir(&dir).join("freeze-1700000000000-s0000-a.csv");
    fs::write(&legacy_toml, b"legacy_freeze_toml = true\n").unwrap();
    fs::write(&legacy_csv, b"frame,frame_ms\n").unwrap();

    // 连续触发 4 次自动冻结（超出 disk_max_files = 4 触发多次淘汰）。
    for _ in 0..4 {
        step_synthetic_frame(&mut app, 320_000);
        for _ in 0..12 {
            step_synthetic_frame(&mut app, 5_000);
        }
        assert!(
            app.world()
                .resource::<FrameDiagnostics>()
                .wait_auto_freeze_writes(Duration::from_secs(5))
        );
    }

    // 所有新自动冻结产物均严格隔离在 diagnostics/auto-freeze/ 内且受配额约束。
    let af_tomls = list_auto_freeze_files(&dir, "freeze-", ".toml");
    let af_csvs = list_auto_freeze_files(&dir, "freeze-", ".csv");
    assert_eq!(af_tomls.len(), 2);
    assert_eq!(af_csvs.len(), 2);
    assert!(
        af_tomls
            .iter()
            .all(|p| p.parent() == Some(auto_freeze_dir(&dir).as_path()))
    );

    // 父目录中的手动 F9/F10 诊断包与历史遗留 freeze-* 文件全部原封不动。
    assert_eq!(list_diag_files(&dir, "diag-", ".toml").len(), 1);
    assert_eq!(list_diag_files(&dir, "ring-", ".csv").len(), 1);
    assert_eq!(list_diag_files(&dir, "trace-", ".csv").len(), 1);
    assert_eq!(list_diag_files(&dir, "freeze-", ".toml"), vec![legacy_toml]);
    assert_eq!(list_diag_files(&dir, "freeze-", ".csv"), vec![legacy_csv]);

    drop(app);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn auto_freeze_quota_accounting_preserves_usage_on_delete_failure_without_infinite_loop() {
    let dir = unique_test_dir("auto_freeze_delete_fail");
    let freeze_dir = auto_freeze_dir(&dir);
    fs::create_dir_all(&freeze_dir).unwrap();

    // 构造 3 组旧到新的 freeze-* 产物（每组 300B toml + 700B csv = 1,000B，共 3,000B / 6 文件）。
    for (idx, ts) in [(1_u32, 1000_u64), (2, 2000), (3, 3000)] {
        let stem = format!("freeze-{ts}-s{idx:04}-a");
        fs::write(freeze_dir.join(format!("{stem}.toml")), vec![b't'; 300]).unwrap();
        fs::write(freeze_dir.join(format!("{stem}.csv")), vec![b'c'; 700]).unwrap();
    }
    let locked_csv = freeze_dir.join("freeze-1000-s0001-a.csv");

    // 1. 部分删除失败：第 1 组 .csv 无法删除（700B 不得被虚扣），算法自动推进至第 2 组且不重复重试失败文件。
    let mut attempts_partial: BTreeMap<PathBuf, usize> = BTreeMap::new();
    let limits_partial = AutoFreezeLimits {
        disk_budget_bytes: 2_500,
        disk_max_files: 6,
        ..AutoFreezeLimits::default()
    };
    let report_partial = enforce_freeze_disk_budget_with(
        &freeze_dir,
        FreezeSeverity::AutoPreserve,
        500,
        limits_partial,
        |path| {
            *attempts_partial.entry(path.to_path_buf()).or_insert(0) += 1;
            if path == locked_csv.as_path() {
                Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "simulated locked file",
                ))
            } else {
                fs::remove_file(path)
            }
        },
    );
    assert_eq!(report_partial.outcome, FreezeBudgetOutcome::Admitted);
    // 剩余：locked_csv (700B) + 第 3 组 (300B + 700B) = 1,700B / 3 文件。
    assert_eq!(report_partial.remaining_bytes, 1_700);
    assert_eq!(report_partial.remaining_files, 3);
    assert_eq!(report_partial.evicted_files, 3);
    assert_eq!(report_partial.failed_removals, 1);
    assert!(locked_csv.exists());
    assert!(
        attempts_partial.values().all(|&n| n == 1),
        "every candidate file must be attempted at most once (no infinite retry): {attempts_partial:?}"
    );

    // 2. 全部删除失败：剩余字节/文件数保持原值（零虚扣），安全返回 admitted = false 且不死循环。
    let mut attempts_all_fail: BTreeMap<PathBuf, usize> = BTreeMap::new();
    let limits_tight = AutoFreezeLimits {
        disk_budget_bytes: 1_800,
        disk_max_files: 4,
        ..AutoFreezeLimits::default()
    };
    let report_denied = enforce_freeze_disk_budget_with(
        &freeze_dir,
        FreezeSeverity::PriorityFreeze,
        500,
        limits_tight,
        |path| {
            *attempts_all_fail.entry(path.to_path_buf()).or_insert(0) += 1;
            Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "simulated undeletable file",
            ))
        },
    );
    assert_eq!(report_denied.outcome, FreezeBudgetOutcome::QuotaExceeded);
    assert_eq!(report_denied.remaining_bytes, 1_700);
    assert_eq!(report_denied.remaining_files, 3);
    assert_eq!(report_denied.evicted_files, 0);
    assert_eq!(report_denied.failed_removals, 3);
    assert!(
        attempts_all_fail.values().all(|&n| n == 1),
        "undeletable files must never cause infinite retry loops: {attempts_all_fail:?}"
    );

    // 3. 端到端真实文件锁验证（Windows 下 share_mode(0) 使真实 fs::remove_file 失败）：
    //    配额不得因删除失败而被虚扣超写，主循环与后台写盘线程均无 panic / 卡死。
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;

        let dir_os = unique_test_dir("auto_freeze_os_lock");
        let mut app = make_auto_freeze_test_app(
            &dir_os,
            Arc::new(crate::world_sync::RenderTelemetry::default()),
            true,
        );
        app.world_mut()
            .resource_mut::<FrameDiagnostics>()
            .set_auto_freeze_limits(AutoFreezeLimits {
                pre_target_secs: 0.1,
                post_target_secs: 0.04,
                post_max_rows: 12,
                write_queue_cap: 4,
                disk_budget_bytes: 512 * 1024,
                disk_max_files: 4, // 最多保留 2 组（4 个文件）
                burst_window_ms: 60_000.0,
                burst_max_auto_preserve: 10,
                burst_max_priority: 10,
            });
        for _ in 0..5 {
            step_synthetic_frame(&mut app, 5_000);
        }
        for _ in 0..2 {
            step_synthetic_frame(&mut app, 300_000);
            for _ in 0..12 {
                step_synthetic_frame(&mut app, 5_000);
            }
            assert!(
                app.world()
                    .resource::<FrameDiagnostics>()
                    .wait_auto_freeze_writes(Duration::from_secs(5))
            );
        }
        let existing: Vec<PathBuf> = list_auto_freeze_files(&dir_os, "freeze-", ".toml")
            .into_iter()
            .chain(list_auto_freeze_files(&dir_os, "freeze-", ".csv"))
            .collect();
        assert_eq!(existing.len(), 4);

        // 独占锁定全部 4 个自动冻结文件，使真实 fs::remove_file 返回共享冲突错误。
        let locks: Vec<fs::File> = existing
            .iter()
            .map(|p| {
                fs::OpenOptions::new()
                    .read(true)
                    .share_mode(0)
                    .open(p)
                    .expect("open locked auto-freeze file")
            })
            .collect();

        // 触发第 3 次 PriorityFreeze：淘汰全部失败后必须准确计为 dropped_disk_cap，不超额写入也不阻塞主循环。
        step_synthetic_frame(&mut app, 350_000);
        for _ in 0..12 {
            step_synthetic_frame(&mut app, 5_000);
        }
        assert!(
            app.world()
                .resource::<FrameDiagnostics>()
                .wait_auto_freeze_writes(Duration::from_secs(5))
        );
        let stats = app
            .world()
            .resource::<FrameDiagnostics>()
            .auto_writer_stats();
        assert_eq!(stats.dropped_disk_cap, 1);
        assert_eq!(stats.completed_writes, 2);
        assert_eq!(
            list_auto_freeze_files(&dir_os, "freeze-", ".toml").len()
                + list_auto_freeze_files(&dir_os, "freeze-", ".csv").len(),
            4
        );

        drop(locks);
        drop(app);
        let _ = fs::remove_dir_all(&dir_os);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn bench_active_focus_regain_skips_only_one_boundary_frame_while_preserving_cold_load_warmup() {
    let dir = unique_test_dir("auto_freeze_bench_focus");
    let telemetry = Arc::new(crate::world_sync::RenderTelemetry::default());
    let mut app = make_auto_freeze_test_app(&dir, Arc::clone(&telemetry), false);
    app.world_mut()
        .resource_mut::<FrameDiagnostics>()
        .set_auto_freeze_limits(AutoFreezeLimits {
            pre_target_secs: 0.1,
            post_target_secs: 0.04,
            post_max_rows: 12,
            ..AutoFreezeLimits::default()
        });
    // 挂载真实 PrimaryWindow，覆盖 sources.window.single().is_ok_and(|w| !w.focused) 失焦/复焦路径。
    let win_entity = app
        .world_mut()
        .spawn((
            bevy::window::PrimaryWindow,
            Window {
                focused: true,
                ..default()
            },
        ))
        .id();

    // 1. ColdLoad -> Active 仍保留 2 帧初始冷载预热（第 1 帧边界为 ColdLoad，第 2、3 帧为 Warmup）。
    app.world_mut()
        .resource_mut::<FrameDiagnostics>()
        .set_bench_activity(BenchActivity::ColdLoad);
    for _ in 0..3 {
        step_synthetic_frame(&mut app, 5_000);
    }
    step_synthetic_frame(&mut app, 400_000);
    assert_eq!(
        app.world()
            .resource::<FrameDiagnostics>()
            .expected_pauses()
            .cold_load,
        1
    );

    app.world_mut()
        .resource_mut::<FrameDiagnostics>()
        .set_bench_activity(BenchActivity::Active);
    // 边界帧（ColdLoad -> Active）跳过。
    step_synthetic_frame(&mut app, 300_000);
    assert_eq!(
        app.world()
            .resource::<FrameDiagnostics>()
            .expected_pauses()
            .cold_load,
        2
    );
    // 冷载后初始 BENCH_FREEZE_WARMUP_FRAMES（2 帧）仍归入 Warmup。
    for expected_warmup in 1..=BENCH_FREEZE_WARMUP_FRAMES {
        step_synthetic_frame(&mut app, 300_000);
        let diag = app.world().resource::<FrameDiagnostics>();
        assert!(!diag.has_active_freeze_capture());
        assert_eq!(diag.expected_pauses().warmup, expected_warmup);
    }
    // 第 3 帧进入正式 Bench 态。
    step_synthetic_frame(&mut app, 5_000);

    // 2. 活跃基准期间窗口失焦 -> 复焦：仅跳过 1 帧边界帧，第 2 帧卡顿立即触发捕获并标记为 bench！
    app.world_mut()
        .entity_mut(win_entity)
        .get_mut::<Window>()
        .unwrap()
        .focused = false;
    step_synthetic_frame(&mut app, 400_000);
    {
        let diag = app.world().resource::<FrameDiagnostics>();
        assert!(!diag.has_active_freeze_capture());
        assert_eq!(diag.expected_pauses().unfocused, 1);
    }

    app.world_mut()
        .entity_mut(win_entity)
        .get_mut::<Window>()
        .unwrap()
        .focused = true;
    // 复焦后第 1 帧（边界帧）：跳过并归入 unfocused，不得增加 warmup。
    step_synthetic_frame(&mut app, 310_000);
    {
        let diag = app.world().resource::<FrameDiagnostics>();
        assert!(
            !diag.has_active_freeze_capture(),
            "frame 1 after benchmark focus-regain must be skipped as the single boundary frame"
        );
        assert_eq!(diag.expected_pauses().unfocused, 2);
        assert_eq!(diag.expected_pauses().warmup, BENCH_FREEZE_WARMUP_FRAMES);
    }

    // 复焦后第 2 帧：必须立即触发自动冻结，不再被第 2/3 帧 Warmup 吞掉！
    step_synthetic_frame(&mut app, 290_000);
    {
        let diag = app.world().resource::<FrameDiagnostics>();
        assert!(
            diag.has_active_freeze_capture(),
            "frame 2 after active benchmark focus-regain must trigger auto-freeze immediately"
        );
        assert_eq!(diag.expected_pauses().warmup, BENCH_FREEZE_WARMUP_FRAMES);
    }

    for _ in 0..15 {
        step_synthetic_frame(&mut app, 5_000);
    }
    assert!(
        app.world()
            .resource::<FrameDiagnostics>()
            .wait_auto_freeze_writes(Duration::from_secs(5))
    );
    let tomls = list_auto_freeze_files(&dir, "freeze-", ".toml");
    assert_eq!(tomls.len(), 1);
    let val: toml::Value = toml::from_str(&fs::read_to_string(&tomls[0]).unwrap()).unwrap();
    assert_eq!(val["capture"]["event_context"].as_str(), Some("bench"));

    drop(app);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn auto_freeze_rejects_symlink_or_junction_subdir_without_touching_parent_diagnostics() {
    let dir = unique_test_dir("auto_freeze_symlink_reject");
    let diag_dir = diagnostics_dir(&dir);
    let freeze_dir = auto_freeze_dir(&dir);
    fs::create_dir_all(&diag_dir).unwrap();

    // 父目录 diagnostics/ 预置手动 F10/F9 诊断包与历史遗留 freeze-* 文件。
    let manual_diag = diag_dir.join("diag-1700000000000-s0001.toml");
    let manual_ring = diag_dir.join("ring-1700000000000-s0001.csv");
    let manual_trace = diag_dir.join("trace-1700000000000-s0002.csv");
    let legacy_toml = diag_dir.join("freeze-1700000000000-s0000-a.toml");
    let legacy_csv = diag_dir.join("freeze-1700000000000-s0000-a.csv");
    fs::write(&manual_diag, b"manual_diag = true\n").unwrap();
    fs::write(&manual_ring, b"frame,frame_ms\n").unwrap();
    fs::write(&manual_trace, b"frame,frame_ms\n").unwrap();
    fs::write(&legacy_toml, b"legacy_freeze = true\n").unwrap();
    fs::write(&legacy_csv, b"frame,frame_ms\n").unwrap();

    // 将 diagnostics/auto-freeze 构造成指向父目录 diagnostics/ 的重解析点（Windows Junction / POSIX Symlink）。
    #[cfg(windows)]
    {
        let status = std::process::Command::new("cmd")
            .args([
                "/C",
                "mklink",
                "/J",
                freeze_dir.to_str().unwrap(),
                diag_dir.to_str().unwrap(),
            ])
            .output()
            .expect("spawn cmd mklink /J");
        assert!(
            status.status.success(),
            "mklink /J failed: stdout={} stderr={}",
            String::from_utf8_lossy(&status.stdout),
            String::from_utf8_lossy(&status.stderr)
        );
    }
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&diag_dir, &freeze_dir).expect("create symlink");
    }

    // 1. 直接目录校验与配额扫描均必须 fail-closed 拒绝，绝不扫描或淘汰父目录文件。
    assert!(ensure_safe_auto_freeze_dir(&freeze_dir).is_err());
    let tight = AutoFreezeLimits {
        disk_budget_bytes: 16 * 1024,
        disk_max_files: 2,
        ..AutoFreezeLimits::default()
    };
    assert!(matches!(
        enforce_freeze_disk_budget(&freeze_dir, FreezeSeverity::PriorityFreeze, 500, tight),
        FreezeBudgetOutcome::RejectedUnsafeOrIncomplete(_)
    ));

    // 2. 端到端异步落盘路径同样拒绝写入与淘汰，计入 failed_writes，且父目录所有文件原封不动。
    let mut app = make_auto_freeze_test_app(
        &dir,
        Arc::new(crate::world_sync::RenderTelemetry::default()),
        true,
    );
    app.world_mut()
        .resource_mut::<FrameDiagnostics>()
        .set_auto_freeze_limits(AutoFreezeLimits {
            pre_target_secs: 0.1,
            post_target_secs: 0.04,
            post_max_rows: 12,
            disk_budget_bytes: 16 * 1024,
            disk_max_files: 2,
            ..AutoFreezeLimits::default()
        });
    for _ in 0..5 {
        step_synthetic_frame(&mut app, 5_000);
    }
    step_synthetic_frame(&mut app, 320_000);
    for _ in 0..12 {
        step_synthetic_frame(&mut app, 5_000);
    }
    assert!(
        app.world()
            .resource::<FrameDiagnostics>()
            .wait_auto_freeze_writes(Duration::from_secs(5))
    );
    let stats = app
        .world()
        .resource::<FrameDiagnostics>()
        .auto_writer_stats();
    assert_eq!(stats.failed_writes, 1);
    assert_eq!(stats.completed_writes, 0);
    assert_eq!(stats.dropped_disk_cap, 0);

    // 父目录内所有 F9/F10 与历史文件完整存在，且没有新增任何 freeze-* 文件。
    assert_eq!(list_diag_files(&dir, "diag-", ".toml"), vec![manual_diag]);
    assert_eq!(list_diag_files(&dir, "ring-", ".csv"), vec![manual_ring]);
    assert_eq!(list_diag_files(&dir, "trace-", ".csv"), vec![manual_trace]);
    assert_eq!(list_diag_files(&dir, "freeze-", ".toml"), vec![legacy_toml]);
    assert_eq!(list_diag_files(&dir, "freeze-", ".csv"), vec![legacy_csv]);

    drop(app);
    // 先解除重解析点/符号链接本身再清理临时目录，避免递归穿透。
    #[cfg(windows)]
    let _ = fs::remove_dir(&freeze_dir);
    #[cfg(unix)]
    let _ = fs::remove_file(&freeze_dir);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn auto_freeze_quota_fails_closed_on_incomplete_scan_and_counts_metadata_failure_conservatively() {
    let dir = unique_test_dir("auto_freeze_incomplete_scan");
    let missing_dir = auto_freeze_dir(&dir);
    let limits = AutoFreezeLimits {
        disk_budget_bytes: 64 * 1024,
        disk_max_files: 4,
        ..AutoFreezeLimits::default()
    };

    // 1. 不存在/不可读目录：必须 fail-closed（不得当作 0 占用盲目放行）。
    assert!(matches!(
        enforce_freeze_disk_budget(&missing_dir, FreezeSeverity::PriorityFreeze, 500, limits),
        FreezeBudgetOutcome::RejectedUnsafeOrIncomplete(_)
    ));

    // 2. read_dir 枚举中途返回 Err：必须 fail-closed 且绝不执行任何盲目淘汰！
    let mut evicted_on_err = Vec::new();
    let incomplete_entries: Vec<std::io::Result<ScannedFreezeEntry>> = vec![
        Ok(ScannedFreezeEntry {
            path: PathBuf::from("freeze-1000-s0001-a.toml"),
            file_name: "freeze-1000-s0001-a.toml".to_owned(),
            metadata: Ok(ScannedEntryMeta {
                is_file: true,
                len: 300,
            }),
        }),
        Ok(ScannedFreezeEntry {
            path: PathBuf::from("freeze-1000-s0001-a.csv"),
            file_name: "freeze-1000-s0001-a.csv".to_owned(),
            metadata: Ok(ScannedEntryMeta {
                is_file: true,
                len: 700,
            }),
        }),
        Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "simulated mid-scan directory entry error",
        )),
    ];
    let tight_for_evict = AutoFreezeLimits {
        disk_budget_bytes: 1_200,
        disk_max_files: 2,
        ..AutoFreezeLimits::default()
    };
    let report_incomplete = enforce_freeze_disk_budget_from_entries(
        incomplete_entries,
        FreezeSeverity::PriorityFreeze,
        500,
        tight_for_evict,
        |path| {
            evicted_on_err.push(path.to_path_buf());
            Ok(())
        },
    );
    assert!(matches!(
        report_incomplete.outcome,
        FreezeBudgetOutcome::RejectedUnsafeOrIncomplete(_)
    ));
    assert!(
        evicted_on_err.is_empty(),
        "incomplete directory scan must fail closed without running blind eviction: {evicted_on_err:?}"
    );

    // 3. 单文件 metadata() 失败：必须保守计为至少 1 个受管文件（不得按 0 丢弃导致超配额放行）。
    let entries_meta_fail: Vec<std::io::Result<ScannedFreezeEntry>> = vec![
        Ok(ScannedFreezeEntry {
            path: PathBuf::from("freeze-1000-s0001-p.toml"),
            file_name: "freeze-1000-s0001-p.toml".to_owned(),
            metadata: Ok(ScannedEntryMeta {
                is_file: true,
                len: 300,
            }),
        }),
        Ok(ScannedFreezeEntry {
            path: PathBuf::from("freeze-1000-s0001-p.csv"),
            file_name: "freeze-1000-s0001-p.csv".to_owned(),
            metadata: Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "simulated metadata() failure",
            )),
        }),
        Ok(ScannedFreezeEntry {
            path: PathBuf::from("freeze-2000-s0002-p.toml"),
            file_name: "freeze-2000-s0002-p.toml".to_owned(),
            metadata: Ok(ScannedEntryMeta {
                is_file: true,
                len: 300,
            }),
        }),
    ];
    // disk_max_files = 4，共 3 个 -p 文件（含 1 个 metadata 失败文件）-> 3 + 2 = 5 > 4，AutoPreserve 不可淘汰 -p -> 必须拒绝！
    let report_meta_fail = enforce_freeze_disk_budget_from_entries(
        entries_meta_fail,
        FreezeSeverity::AutoPreserve,
        500,
        limits,
        |_| Ok(()),
    );
    assert_eq!(report_meta_fail.outcome, FreezeBudgetOutcome::QuotaExceeded);
    assert_eq!(report_meta_fail.remaining_files, 3);
    assert_eq!(report_meta_fail.remaining_bytes, 600);
    assert_eq!(report_meta_fail.evicted_files, 0);

    // 4. metadata() 失败的可淘汰文件若同时 remove_file 失败：文件计数不虚扣且只尝试一次（无死循环）。
    let entries_unstat_undeletable: Vec<std::io::Result<ScannedFreezeEntry>> = vec![
        Ok(ScannedFreezeEntry {
            path: PathBuf::from("freeze-1000-s0001-a.toml"),
            file_name: "freeze-1000-s0001-a.toml".to_owned(),
            metadata: Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "stat denied",
            )),
        }),
        Ok(ScannedFreezeEntry {
            path: PathBuf::from("freeze-2000-s0002-p.toml"),
            file_name: "freeze-2000-s0002-p.toml".to_owned(),
            metadata: Ok(ScannedEntryMeta {
                is_file: true,
                len: 300,
            }),
        }),
        Ok(ScannedFreezeEntry {
            path: PathBuf::from("freeze-2000-s0002-p.csv"),
            file_name: "freeze-2000-s0002-p.csv".to_owned(),
            metadata: Ok(ScannedEntryMeta {
                is_file: true,
                len: 400,
            }),
        }),
    ];
    let mut attempts = 0_usize;
    let report_undeletable = enforce_freeze_disk_budget_from_entries(
        entries_unstat_undeletable,
        FreezeSeverity::AutoPreserve,
        500,
        limits,
        |_| {
            attempts += 1;
            Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "remove denied",
            ))
        },
    );
    assert_eq!(
        report_undeletable.outcome,
        FreezeBudgetOutcome::QuotaExceeded
    );
    assert_eq!(attempts, 1);
    assert_eq!(report_undeletable.remaining_files, 3);
    assert_eq!(report_undeletable.failed_removals, 1);
}

#[test]
fn auto_freeze_quota_fails_closed_when_read_dir_fails_after_valid_dir_precheck() {
    let dir = unique_test_dir("auto_freeze_readdir_open_err");
    let freeze_dir = auto_freeze_dir(&dir);
    fs::create_dir_all(&freeze_dir).unwrap();
    let existing_toml = freeze_dir.join("freeze-1000-s0001-a.toml");
    let existing_csv = freeze_dir.join("freeze-1000-s0001-a.csv");
    fs::write(&existing_toml, vec![b't'; 300]).unwrap();
    fs::write(&existing_csv, vec![b'c'; 700]).unwrap();

    // 确认目录预检真实通过（合法非符号链接目录），进而命中 read_dir 打开失败分支。
    assert!(validate_existing_auto_freeze_dir(&freeze_dir).is_ok());

    let tight = AutoFreezeLimits {
        disk_budget_bytes: 1_200,
        disk_max_files: 2,
        ..AutoFreezeLimits::default()
    };
    let mut opened_path = None;
    let mut evicted = Vec::new();
    let report = enforce_freeze_disk_budget_with_reader(
        &freeze_dir,
        FreezeSeverity::PriorityFreeze,
        500,
        tight,
        |path| {
            opened_path = Some(path.to_path_buf());
            Err::<std::iter::Empty<std::io::Result<ScannedFreezeEntry>>, _>(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "simulated read_dir open failure",
            ))
        },
        |path| {
            evicted.push(path.to_path_buf());
            Ok(())
        },
    );

    assert_eq!(opened_path.as_deref(), Some(freeze_dir.as_path()));
    assert!(
        matches!(
            &report.outcome,
            FreezeBudgetOutcome::RejectedUnsafeOrIncomplete(msg)
                if msg.contains("read_dir failed")
        ),
        "expected read_dir open-failure rejection, got {:?}",
        report.outcome
    );
    assert!(evicted.is_empty());
    assert_eq!(report.evicted_files, 0);
    assert!(existing_toml.exists());
    assert!(existing_csv.exists());

    let _ = fs::remove_dir_all(&dir);
}
