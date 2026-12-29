use bevy::ecs::system::SystemState;

use super::super::*;
use super::harness::{TempDiagDir, add_diag_measurements, add_gpu_seq_tags, read_toml};

/// 基于显式单调纳秒时钟的轻量诊断驱动器（不触发 `DiagnosticsPlugin` 真实墙钟系统）。
struct ExplicitDiagHarness {
    world: World,
    schedule: Schedule,
    clock_ns: u64,
}

impl ExplicitDiagHarness {
    fn new(data_root: Option<&Path>, with_menu: bool, world_label: Option<(&str, u64)>) -> Self {
        let mut sync = WorldSyncState::new(false);
        let mut runtime = crate::app::runtime::WorldRuntime::new(default_world_seed());
        if let Some((name, seed)) = world_label {
            runtime.set_test_world_identity(Some(name.to_owned()), seed);
            sync.bump_world_epoch();
        }
        let mut world = World::new();
        world.insert_resource(Time::<Real>::default());
        world.insert_resource(Time::<Virtual>::default());
        world.insert_resource(Time::<()>::default());
        world.init_resource::<ButtonInput<KeyCode>>();
        world.init_resource::<ViewConfig>();
        world.insert_resource(CameraState::new(with_menu));
        world.insert_resource(runtime);
        world.insert_resource(sync);
        world.insert_resource(SharedRenderTelemetry(Arc::new(
            renderer::world_sync::RenderTelemetry::default(),
        )));
        world.init_resource::<FrameDiagnostics>();
        world.init_resource::<MainCpuFrameTimer>();
        world.init_resource::<DebugViewMode>();
        world.init_resource::<Messages<AppExit>>();
        if let Some(dir) = data_root {
            world.insert_resource(LocalDataPaths::from_root(dir.to_path_buf()));
        }
        if with_menu {
            world.insert_resource(PauseMenuState::for_mode(GameMode::Playing));
        }

        let mut schedule = Schedule::default();
        schedule.add_systems(
            (
                sample_frame_diagnostics,
                handle_debug_hotkeys,
                finalize_auto_freeze_on_exit,
            )
                .chain(),
        );

        Self {
            world,
            schedule,
            clock_ns: 10_000_000,
        }
    }

    fn with_world_a(dir: &Path, with_menu: bool) -> Self {
        Self::new(Some(dir), with_menu, Some(("world-a", 0x1234)))
    }

    fn telemetry(&self) -> Arc<renderer::world_sync::RenderTelemetry> {
        Arc::clone(&self.world.resource::<SharedRenderTelemetry>().0)
    }

    fn diag(&self) -> &FrameDiagnostics {
        self.world.resource::<FrameDiagnostics>()
    }

    fn diag_mut(&mut self) -> Mut<'_, FrameDiagnostics> {
        self.world.resource_mut::<FrameDiagnostics>()
    }

    fn wait_idle(&self) {
        assert!(self.diag().wait_auto_freeze_writes(Duration::from_secs(5)));
    }

    /// 以显式时间步进驱动 `sample_frame_diagnostics -> handle_debug_hotkeys -> finalize_auto_freeze_on_exit`。
    fn step_schedule(&mut self, dt_us: u64) {
        let dt_ns = dt_us * 1_000;
        let delta = Duration::from_micros(dt_us);
        self.clock_ns = self.clock_ns.saturating_add(dt_ns);
        self.world
            .resource_mut::<MainCpuFrameTimer>()
            .begin_frame_at_ns(self.clock_ns, 0);
        self.world.resource_mut::<Time<Real>>().advance_by(delta);
        self.world.resource_mut::<Time<()>>().advance_by(delta);
        self.schedule.run(&mut self.world);
        self.world
            .resource_mut::<MainCpuFrameTimer>()
            .end_frame_at_ns(self.clock_ns.saturating_add(500_000), 0);
    }

    fn step_schedule_n(&mut self, count: usize, dt_us: u64) {
        for _ in 0..count {
            self.step_schedule(dt_us);
        }
    }

    fn press_key(&mut self, key: KeyCode, dt_us: u64) {
        self.world.resource_mut::<ButtonInput<KeyCode>>().press(key);
        self.step_schedule(dt_us);
        self.world
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
    }

    /// 绕过 Bevy 调度器空转，直接以显式单调时间戳批量推进环形缓冲、异步回填与自动冻结状态机。
    fn step_direct_batch(&mut self, count: usize, dt_us: u64) -> u64 {
        let dt_ns = dt_us * 1_000;
        let frame_ms = dt_us as f32 / 1_000.0;
        let mut last_seq = 0_u64;
        let mut clock_ns = self.clock_ns;

        self.world
            .resource_scope(|world, mut diag: Mut<FrameDiagnostics>| {
                let mut timer = world
                    .remove_resource::<MainCpuFrameTimer>()
                    .expect("MainCpuFrameTimer installed");
                let debug_view = *world.resource::<DebugViewMode>();
                let mut sys_state = SystemState::<DiagnosticSources>::new(world);
                let sources = sys_state.get(world).expect("DiagnosticSources valid");
                let world_epoch = sources.sync.world_epoch();
                let mut drained = [RenderCpuSample::default(); RENDER_CPU_RING_CAP];

                for _ in 0..count {
                    clock_ns = clock_ns.saturating_add(dt_ns);
                    timer.begin_frame_at_ns(clock_ns, 0);
                    timer.end_frame_at_ns(clock_ns.saturating_add(500_000), 0);
                    let seq = timer.last_completed_seq().unwrap_or(1);
                    let mono_ms = clock_ns as f64 / 1_000_000.0;
                    last_seq = seq;

                    let timing = FrameTimingSample {
                        frame: seq,
                        mono_ms,
                        frame_ms,
                        main_cpu_ms: 0.5,
                        render_cpu_ms: None,
                        gpu_pass_ms: None,
                        context: FrameContextTag::Active,
                    };
                    let row = TraceRow {
                        frame: seq,
                        mono_ms,
                        frame_ms,
                        main_cpu_ms: 0.5,
                        world_epoch,
                        context: FrameContextTag::Active,
                        ..Default::default()
                    };
                    let recorded = diag.record_frame(row, true, |idx| {
                        PrevFrameTelemetry::default().to_spike_event(idx, timing)
                    });

                    let n = sources
                        .telemetry
                        .0
                        .drain_render_timing_samples(&mut drained);
                    for &sample in &drained[..n] {
                        diag.backfill_render_cpu_ms(
                            sample.frame_seq,
                            sample.render_cpu_ns as f32 / 1_000_000.0,
                        );
                    }

                    let latest_backfilled = recorded.and_then(|_| diag.latest_ring_row().copied());
                    step_auto_freeze_capture(
                        &sources,
                        debug_view,
                        &mut diag,
                        world_epoch,
                        latest_backfilled,
                    );
                }

                world.insert_resource(timer);
            });

        self.clock_ns = clock_ns;
        last_seq
    }
}

#[test]
fn auto_freeze_thresholds_instant_10s_pre_snapshot_3s_post_tail_and_late_render_ack() {
    let dir = TempDiagDir::new("auto_freeze_core");
    let mut h = ExplicitDiagHarness::with_world_a(dir.path(), true);
    let telemetry = h.telemetry();

    // 先跑 10.2s 正常 300 FPS 帧（3,060 帧 @ 3.34ms）填满 10s 事前窗（零 Bevy app.update 空转）。
    h.step_direct_batch(3_060, 3_340);

    // 1. 阈值下侧（85ms < 100ms）：不得触发自动留证。
    h.step_direct_batch(1, 85_000);
    assert!(!h.diag().has_active_freeze_capture());

    // 2. 120ms 自动保全档（100ms..250ms）：触发 auto_preserve 并在 3s 尾段后异步落盘。
    let seq_120 = h.step_direct_batch(1, 120_000);
    assert!(h.diag().has_active_freeze_capture());
    h.step_direct_batch(910, 3_340);
    assert!(!h.diag().has_active_freeze_capture());
    h.wait_idle();

    // 3. 已知 FRZ-001 级别 ~594ms 严重冻结（>= 250ms）：
    //    先再跑足 10.2s 前史，在 seq_frz 注入 594ms 停顿，并在恢复后晚 3 帧回签 render_cpu_ms = 588.5ms，
    //    随后模拟高帧率跑 4,510 帧（远超 3,600 帧常驻环容量），证明事前环已于恢复当下冻结而未被覆盖。
    h.step_direct_batch(3_060, 3_340);
    let seq_frz = h.step_direct_batch(1, 594_000);
    assert!(h.diag().has_active_freeze_capture());

    // 模拟渲染线程晚 3 帧回签慢帧 seq_frz 的 588.5ms 渲染调度耗时。
    h.step_direct_batch(3, 3_340);
    telemetry.push_render_cpu_sample(seq_frz, 588_500_000);

    // 跑完 3s 尾段后再额外跑超 3,600 帧彻底冲刷常驻环，确认冻结的 10s 事前快照丝毫无损。
    h.step_direct_batch(4_510, 3_340);
    h.wait_idle();

    let tomls = dir.list_freeze("freeze-", ".toml");
    assert!(dir.list_diag("freeze-", ".toml").is_empty());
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
    let csv_text = fs::read_to_string(dir.freeze_dir().join(csv_name)).unwrap();
    let lines: Vec<&str> = csv_text.lines().collect();
    assert!(lines[0].ends_with(",mono_ms,context,segment"));
    let header: Vec<&str> = lines[0].split(',').collect();
    let idx_mono = header.iter().position(|&h| h == "mono_ms").unwrap();
    let idx_seg = header.iter().position(|&h| h == "segment").unwrap();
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
        let mono: f64 = cols[idx_mono].parse().unwrap();
        match cols[idx_seg] {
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
    let dir_short = TempDiagDir::new("auto_freeze_gaps");
    let mut h_short = ExplicitDiagHarness::with_world_a(dir_short.path(), true);
    h_short.diag_mut().set_auto_freeze_limits(AutoFreezeLimits {
        post_max_rows: 10,
        ..AutoFreezeLimits::default()
    });
    h_short.step_direct_batch(70, 5_000);
    h_short.step_direct_batch(1, 320_000);
    h_short.step_direct_batch(12, 5_000);
    h_short.wait_idle();
    let gap_tomls = dir_short.list_freeze("freeze-", ".toml");
    assert_eq!(gap_tomls.len(), 1);
    let gap_val = read_toml(&gap_tomls[0]);
    assert_eq!(
        gap_val["capture"]["pre_gap_reason"].as_str(),
        Some("session_shorter_than_window")
    );
    assert_eq!(
        gap_val["capture"]["post_gap_reason"].as_str(),
        Some("post_buffer_capacity_capped")
    );
    assert_eq!(gap_val["capture"]["post_frames"].as_integer(), Some(10));
}

#[test]
fn auto_freeze_burst_cooldown_limits_and_recovers_after_window() {
    let dir = TempDiagDir::new("auto_freeze_cooldown");
    let mut h = ExplicitDiagHarness::with_world_a(dir.path(), true);
    h.diag_mut().set_auto_freeze_limits(AutoFreezeLimits {
        pre_target_secs: 0.05,
        post_target_secs: 0.02,
        post_max_rows: 8,
        burst_window_ms: 10_000.0,
        burst_max_auto_preserve: 2,
        burst_max_priority: 2,
        ..AutoFreezeLimits::default()
    });

    h.step_direct_batch(10, 5_000);

    // 在 10s 爆发窗内触发 2 次 120ms 自动保全，第 3 次必须被限流冷却拒绝并计入 dropped。
    for _ in 0..2 {
        h.step_direct_batch(1, 120_000);
        h.step_direct_batch(5, 5_000);
    }
    h.step_direct_batch(1, 120_000);
    assert!(!h.diag().has_active_freeze_capture());
    assert_eq!(h.diag().total_dropped_captures(), 1);

    // 显式推进时间越过 10s 爆发窗后，冷却期解除，后续 300ms 严重冻结应恢复触发。
    h.step_direct_batch(1, 12_000);
    h.clock_ns = h.clock_ns.saturating_add(11_000_000_000);
    h.step_direct_batch(1, 300_000);
    assert!(h.diag().has_active_freeze_capture());
    h.step_direct_batch(5, 5_000);
    h.wait_idle();

    let tomls = dir.list_freeze("freeze-", ".toml");
    assert_eq!(tomls.len(), 3);
    assert_eq!(
        tomls
            .iter()
            .filter(|p| p.to_string_lossy().ends_with("-p.toml"))
            .count(),
        1
    );
}

#[test]
fn expected_pauses_are_tagged_and_excluded_from_auto_freeze() {
    let dir = TempDiagDir::new("auto_freeze_pauses");
    let mut h = ExplicitDiagHarness::with_world_a(dir.path(), true);

    h.step_schedule_n(70, 5_000);

    // 1. Paused 菜单暂停 400ms：记入 expected_pauses.paused，不触发冻结留证。
    h.world.resource_mut::<PauseMenuState>().mode = GameMode::Paused;
    h.step_schedule(400_000);
    h.world.resource_mut::<PauseMenuState>().mode = GameMode::Playing;
    h.step_schedule_n(70, 5_000);

    // 2. 失焦 450ms：记入 expected_pauses.unfocused，不触发冻结留证。
    h.world.resource_mut::<PauseMenuState>().window_unfocused = true;
    h.step_schedule(450_000);
    h.world.resource_mut::<PauseMenuState>().window_unfocused = false;
    h.step_schedule_n(70, 5_000);

    // 3. Title 页 350ms：记入 expected_pauses.title。
    h.world.resource_mut::<PauseMenuState>().mode = GameMode::Title;
    h.step_schedule(350_000);
    h.world.resource_mut::<PauseMenuState>().mode = GameMode::Playing;
    h.step_schedule_n(70, 5_000);

    // 4. 切世界 500ms：记入 expected_pauses.world_switch。
    h.world
        .resource_mut::<crate::app::runtime::WorldRuntime>()
        .set_test_world_identity(Some("world-b".to_owned()), 0x5678);
    h.world.resource_mut::<WorldSyncState>().bump_world_epoch();
    h.step_schedule(500_000);

    let pauses = h.diag().expected_pauses();
    assert_eq!(pauses.paused, 1);
    assert_eq!(pauses.unfocused, 1);
    assert_eq!(pauses.title, 1);
    assert_eq!(pauses.world_switch, 1);
    assert!(!h.diag().has_active_freeze_capture());
    assert!(dir.list_freeze("freeze-", ".toml").is_empty());
    assert!(dir.list_diag("freeze-", ".toml").is_empty());
}

#[test]
fn world_switch_mid_tail_and_app_exit_finalize_without_losing_pre_history() {
    let dir = TempDiagDir::new("auto_freeze_lifecycle");
    let mut h = ExplicitDiagHarness::with_world_a(dir.path(), true);

    // 1. 世界 A 中触发 350ms 冻结，仅收集 200ms 尾段即切换至世界 B：必须立刻收口并标注 world_switch。
    h.step_schedule_n(100, 5_000);
    h.step_schedule(350_000);
    h.step_schedule_n(40, 5_000);
    assert!(h.diag().has_active_freeze_capture());

    h.world
        .resource_mut::<crate::app::runtime::WorldRuntime>()
        .set_test_world_identity(Some("world-b".to_owned()), 0x9999);
    h.world.resource_mut::<WorldSyncState>().bump_world_epoch();
    h.step_schedule(5_000);
    assert!(!h.diag().has_active_freeze_capture());
    h.wait_idle();

    // 2. 世界 B 预热后触发 420ms 冻结，仅收 150ms 尾段即触发 AppExit：必须通过 finalize_auto_freeze_on_exit 干净落盘不丢前史。
    h.step_schedule_n(80, 5_000);
    h.step_schedule(420_000);
    h.step_schedule_n(30, 5_000);
    assert!(h.diag().has_active_freeze_capture());

    h.world.write_message(AppExit::Success);
    h.step_schedule(5_000);
    assert!(!h.diag().has_active_freeze_capture());

    let tomls = dir.list_freeze("freeze-", ".toml");
    assert_eq!(tomls.len(), 2);
    let v0 = read_toml(&tomls[0]);
    let v1 = read_toml(&tomls[1]);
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
}

#[test]
fn ab003_ab004_concurrent_f10_same_second_non_collision_alignment_and_anti_recursion() {
    let dir = TempDiagDir::new("auto_freeze_ab003_004");
    let mut h = ExplicitDiagHarness::with_world_a(dir.path(), true);

    h.step_schedule_n(70, 5_000);

    // 触发自动冻结捕获（在途收集 3s 尾段）。
    h.step_schedule(280_000);
    assert!(h.diag().has_active_freeze_capture());

    // 在同一秒内连续两次按 F10，并与自动冻结落盘并发：文件名必须全部唯一无覆盖（AB-003）。
    for _ in 0..2 {
        h.press_key(KeyCode::F10, 5_000);
    }
    h.step_schedule_n(620, 5_000);
    h.wait_idle();

    let diag_tomls = dir.list_diag("diag-", ".toml");
    let ring_csvs = dir.list_diag("ring-", ".csv");
    let freeze_tomls = dir.list_freeze("freeze-", ".toml");
    assert!(dir.list_diag("freeze-", ".toml").is_empty());
    assert_eq!(diag_tomls.len(), 2, "rapid F10 presses must not overwrite");
    assert_eq!(ring_csvs.len(), 2, "rapid F10 ring CSVs must not overwrite");
    assert_eq!(freeze_tomls.len(), 1);

    // AB-004 校验：[perf] 与 [perf.event_queues] 严格对齐已完成帧 N，[memory] 明确标注为导出时实时快照帧 N+1。
    let f10_val = read_toml(&diag_tomls[0]);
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
    h.press_key(KeyCode::F10, 5_000);
    h.step_schedule(300_000);
    assert!(
        !h.diag().has_active_freeze_capture(),
        "F10 export stall must not recursively trigger auto-freeze"
    );
    assert_eq!(h.diag().expected_pauses().diagnostic_export, 1);
}

#[test]
fn auto_freeze_gpu_pass_backfills_exact_frame_seq_during_tail_without_misattribution() {
    let dir = TempDiagDir::new("auto_freeze_gpu_backfill");
    let mut h = ExplicitDiagHarness::with_world_a(dir.path(), true);
    h.world.insert_resource(DiagnosticsStore::default());
    h.diag_mut().set_auto_freeze_limits(AutoFreezeLimits {
        pre_target_secs: 0.6,
        post_target_secs: 0.5,
        ..AutoFreezeLimits::default()
    });
    // 同时开启 F9 连续录制以覆盖 trace_rows 的 >64 帧滞后回填路径。
    h.step_schedule(5_000);
    h.diag_mut().start_trace(Duration::ZERO);

    h.step_schedule_n(5, 5_000);
    // seq_pre_old 位于冻结前 >70 帧处，用于验证 pre_rows 与 trace_rows 在 >64 帧深度下仍能精确回填。
    let seq_pre_old = h.world.resource::<MainCpuFrameTimer>().current_seq();
    h.step_schedule_n(75, 5_000);

    // 1. 触发 360ms 冻结帧 seq_stall：恢复当下尚未收到该帧的 GPU 时间戳批次，event_row.gpu_pass_ms 必须初值为 None。
    let seq_stall = h.world.resource::<MainCpuFrameTimer>().current_seq();
    h.step_schedule(360_000);
    {
        let diag = h.diag();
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
    let seq_post = h.world.resource::<MainCpuFrameTimer>().current_seq();
    h.step_schedule_n(70, 5_000);

    let push_gpu_batch =
        |world: &mut World, time: Instant, seq: Option<u64>, prepass_ms: f64, opaque_ms: f64| {
            let mut store = world.resource_mut::<DiagnosticsStore>();
            add_diag_measurements(
                &mut store,
                time,
                "render/prepass/elapsed_gpu",
                &[prepass_ms],
            );
            add_diag_measurements(
                &mut store,
                time,
                "render/main_opaque_pass_3d/elapsed_gpu",
                &[opaque_ms],
            );
            if let Some(s) = seq {
                add_gpu_seq_tags(&mut store, time, s);
            }
        };

    let drain_gpu_if_disabled = |world: &mut World| {
        if !cfg!(feature = "gpu-timing") {
            let store = world.remove_resource::<DiagnosticsStore>().unwrap();
            world
                .resource_mut::<FrameDiagnostics>()
                .drain_and_backfill_gpu_pass_samples(&store);
            world.insert_resource(store);
        }
    };

    // 2. 先后到达一个无标签批次 + 滞后 >64 帧的 seq_pre_old（4.25ms）与 seq_post（2.10ms）带标签批次：
    //    无标签或非冻结帧批次都绝不能误写到冻结帧 seq_stall 上，同时 pre_rows / post_rows / trace_rows 均须回填成功！
    let t_untagged = Instant::now();
    push_gpu_batch(&mut h.world, t_untagged, None, 1.00, 8.88);
    let t_pre_old = t_untagged + Duration::from_millis(1);
    push_gpu_batch(&mut h.world, t_pre_old, Some(seq_pre_old), 1.25, 3.00);
    let t_post = t_pre_old + Duration::from_millis(1);
    push_gpu_batch(&mut h.world, t_post, Some(seq_post), 0.60, 1.50);

    h.step_schedule(5_000);
    if !cfg!(feature = "gpu-timing") {
        let diag = h.diag();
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
        drain_gpu_if_disabled(&mut h.world);
    }
    {
        let diag = h.diag();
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
    push_gpu_batch(&mut h.world, t_stall, Some(seq_stall), 3.25, 11.50);
    h.step_schedule(5_000);
    drain_gpu_if_disabled(&mut h.world);
    {
        let diag = h.diag();
        let trace_stall = diag
            .trace_rows
            .iter()
            .find(|r| r.frame == seq_stall)
            .expect("seq_stall present in trace_rows");
        assert!((trace_stall.gpu_pass_ms.expect("trace_rows stall gpu") - 14.75).abs() < 1e-3);
    }

    // 跑完剩余尾段触发异步落盘。
    h.step_schedule_n(40, 5_000);
    assert!(!h.diag().has_active_freeze_capture());
    h.wait_idle();

    let tomls = dir.list_freeze("freeze-", ".toml");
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
    let csv_text = fs::read_to_string(dir.freeze_dir().join(csv_name)).unwrap();
    let mut csv_lines = csv_text.lines();
    let header: Vec<&str> = csv_lines.next().unwrap().split(',').collect();
    let idx_seg = header.iter().position(|&h| h == "segment").unwrap();
    let idx_gpu = header.iter().position(|&h| h == "gpu_pass_ms").unwrap();
    let mut saw_pre_old = false;
    let mut saw_event = false;
    let mut saw_post = false;
    for line in csv_lines {
        let cols: Vec<&str> = line.split(',').collect();
        let f: u64 = cols[0].parse().unwrap();
        if cols[idx_seg] == "event" {
            saw_event = true;
            assert_eq!(f, seq_stall);
            assert_eq!(cols[idx_gpu], "14.750");
        } else if f == seq_pre_old {
            saw_pre_old = true;
            assert_eq!(cols[idx_seg], "pre");
            assert_eq!(cols[idx_gpu], "4.250");
        } else if f == seq_post {
            saw_post = true;
            assert_eq!(cols[idx_seg], "post");
            assert_eq!(cols[idx_gpu], "2.100");
        }
    }
    assert!(saw_pre_old, "CSV must contain pre row for seq_pre_old");
    assert!(saw_event, "CSV must contain event row for seq_stall");
    assert!(saw_post, "CSV must contain post row for seq_post");
}

#[test]
fn auto_freeze_skips_only_one_boundary_frame_after_unpause_and_focus_regain_while_preserving_hud_warmup()
 {
    let dir = TempDiagDir::new("auto_freeze_1f_boundary");
    let mut h = ExplicitDiagHarness::with_world_a(dir.path(), true);
    h.diag_mut().set_auto_freeze_limits(AutoFreezeLimits {
        pre_target_secs: 0.2,
        post_target_secs: 0.05,
        post_max_rows: 16,
        ..AutoFreezeLimits::default()
    });

    // 仅运行 5 帧基线（远低于 60 帧 HUD 尖刺预热阈值）。
    h.step_schedule_n(5, 5_000);

    // 1. 暂停 -> 恢复：第 1 帧（边界帧）跳过，第 2 帧卡顿立即触发自动冻结，无需等待 60 帧预热。
    h.world.resource_mut::<PauseMenuState>().mode = GameMode::Paused;
    h.step_schedule(400_000);
    h.world.resource_mut::<PauseMenuState>().mode = GameMode::Playing;

    // 恢复后第 1 帧（边界帧）：即使出现 300ms 停顿也应记为 Paused 而非触发自动冻结。
    h.step_schedule(300_000);
    {
        let diag = h.diag();
        assert!(
            !diag.has_active_freeze_capture(),
            "frame 1 after unpause must be skipped as the single boundary frame"
        );
        assert_eq!(diag.expected_pauses().paused, 2);
        assert_eq!(diag.total_spikes(), 0);
    }

    // 恢复后第 2 帧：真实 280ms 卡顿必须立即触发自动冻结，同时 HUD 60 帧尖刺预热仍保持隔离。
    h.step_schedule(280_000);
    {
        let diag = h.diag();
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
    h.step_schedule_n(15, 5_000);
    h.wait_idle();
    let after_unpause = dir.list_freeze("freeze-", ".toml");
    assert_eq!(after_unpause.len(), 1);
    let unpause_val = read_toml(&after_unpause[0]);
    assert_eq!(
        unpause_val["capture"]["event_context"].as_str(),
        Some("active")
    );

    // 2. 失焦 -> 复焦：同样仅跳过 1 帧边界帧，第 2 帧真实 310ms 卡顿立即触发自动冻结。
    h.world.resource_mut::<PauseMenuState>().window_unfocused = true;
    h.step_schedule(450_000);
    h.world.resource_mut::<PauseMenuState>().window_unfocused = false;

    // 复焦后第 1 帧（边界帧）：跳过并归入 unfocused。
    h.step_schedule(320_000);
    {
        let diag = h.diag();
        assert!(
            !diag.has_active_freeze_capture(),
            "frame 1 after focus-regain must be skipped as the single boundary frame"
        );
        assert_eq!(diag.expected_pauses().unfocused, 2);
    }

    // 复焦后第 2 帧：立即触发自动冻结，HUD 60 帧尖刺预热仍不受影响。
    h.step_schedule(310_000);
    {
        let diag = h.diag();
        assert!(
            diag.has_active_freeze_capture(),
            "frame 2 after focus-regain must trigger auto-freeze without waiting 60 frames"
        );
        assert_eq!(diag.total_spikes(), 0);
    }
    h.step_schedule_n(15, 5_000);
    h.wait_idle();
    assert_eq!(dir.list_freeze("freeze-", ".toml").len(), 2);
    assert!(dir.list_diag("freeze-", ".toml").is_empty());

    // 3. 跑满 60 帧 HUD 预热后，25ms 尖刺正常计入 HUD 尖刺黑匣子（验证 HUD 预热行为完好）。
    h.step_schedule_n(SPIKE_WARMUP_FRAMES as usize, 5_000);
    h.step_schedule(25_000);
    assert_eq!(h.diag().total_spikes(), 1);

    // 4. 未挂载 LocalDataPaths 的无头测试环境（如 bench 单元测试）：
    //    遇 >=100ms 停顿不触发自动冻结；手动 F10 / F9 停止 / F9 满容均跳过写盘且绝不回退 ./saves。
    let saves_existed_before = Path::new("saves").exists();
    let mut headless = ExplicitDiagHarness::new(None, false, None);
    headless.step_schedule_n(5, 5_000);
    headless.step_schedule(350_000);
    assert!(
        !headless.diag().has_active_freeze_capture(),
        "auto-freeze must stay disabled when LocalDataPaths is not mounted"
    );

    headless.press_key(KeyCode::F10, 5_000);
    {
        let now = headless.world.resource::<Time<Real>>().elapsed();
        let toast = headless
            .diag()
            .active_toast(now)
            .expect("F10 without LocalDataPaths must report skipped toast");
        assert!(toast.contains("not configured"), "toast={toast}");
    }

    headless.press_key(KeyCode::F9, 5_000);
    assert!(headless.diag().is_recording_trace());
    headless.press_key(KeyCode::F9, 5_000);
    {
        let diag = headless.diag();
        assert!(!diag.is_recording_trace());
        let now = headless.world.resource::<Time<Real>>().elapsed();
        let toast = diag
            .active_toast(now)
            .expect("F9 stop without LocalDataPaths must report skipped toast");
        assert!(toast.contains("not configured"), "toast={toast}");
    }

    // 模拟 F9 满容触发自动落盘路径，同样必须跳过且不创建 ./saves。
    {
        let now = headless.world.resource::<Time<Real>>().elapsed();
        let mut diag = headless.diag_mut();
        diag.start_trace(now);
        diag.trace_rows
            .resize(TRACE_MAX_SAMPLES, TraceRow::default());
    }
    headless.step_schedule(5_000);
    {
        let diag = headless.diag();
        assert!(!diag.is_recording_trace());
        assert!(diag.trace_rows.is_empty());
        let now = headless.world.resource::<Time<Real>>().elapsed();
        let toast = diag
            .active_toast(now)
            .expect("F9 auto-flush without LocalDataPaths must report skipped toast");
        assert!(toast.contains("not configured"), "toast={toast}");
    }
    assert_eq!(
        Path::new("saves").exists(),
        saves_existed_before,
        "headless diagnostics without LocalDataPaths must never create ./saves"
    );
}
