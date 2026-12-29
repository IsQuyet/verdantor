use bevy::diagnostic::{Diagnostic, DiagnosticMeasurement, DiagnosticPath};

use super::super::*;

pub(super) struct TempDiagDir(PathBuf);

impl TempDiagDir {
    pub(super) fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seq = NEXT_EXPORT_SEQ.fetch_add(1, Ordering::Relaxed);
        Self(std::env::temp_dir().join(format!(
            "verdantor_{tag}_{}_{nanos}_{seq}",
            std::process::id()
        )))
    }

    pub(super) fn path(&self) -> &Path {
        &self.0
    }

    pub(super) fn diag_dir(&self) -> PathBuf {
        self.0.join("diagnostics")
    }

    pub(super) fn freeze_dir(&self) -> PathBuf {
        let expected = self.0.join("diagnostics").join("auto-freeze");
        assert_eq!(auto_freeze_dir(&self.diag_dir()), expected);
        expected
    }

    pub(super) fn list_diag(&self, prefix: &str, ext: &str) -> Vec<PathBuf> {
        list_files_in(&self.diag_dir(), prefix, ext)
    }

    pub(super) fn list_freeze(&self, prefix: &str, ext: &str) -> Vec<PathBuf> {
        list_files_in(&self.freeze_dir(), prefix, ext)
    }
}

impl Drop for TempDiagDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(super) fn list_files_in(dir: &Path, prefix: &str, ext: &str) -> Vec<PathBuf> {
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

pub(super) fn dummy_spike(frame_index: u64, frame_ms: f32) -> SpikeEvent {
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

/// 搭建最小诊断 `App`（仅挂载 `sample_frame_diagnostics` + `handle_debug_hotkeys`，不启用完整 `DiagnosticsPlugin`）。
pub(super) fn build_minimal_diag_app(
    data_root: &Path,
    sync: WorldSyncState,
    telemetry: Arc<renderer::world_sync::RenderTelemetry>,
) -> App {
    let mut app = App::new();
    app.insert_resource(Time::<Real>::default())
        .insert_resource(Time::<Virtual>::default())
        .insert_resource(Time::<()>::default())
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<ViewConfig>()
        .insert_resource(CameraState::new(false))
        .insert_resource(sync)
        .insert_resource(SharedRenderTelemetry(telemetry))
        .insert_resource(LocalDataPaths::from_root(data_root.to_path_buf()))
        .init_resource::<FrameDiagnostics>()
        .init_resource::<DebugViewMode>()
        .add_systems(
            Update,
            (sample_frame_diagnostics, handle_debug_hotkeys).chain(),
        );
    app
}

/// 搭建完整 `DiagnosticsPlugin` 测试 `App`（可选择是否挂载 `LocalDataPaths` 与 `PauseMenuState`）。
pub(super) fn build_plugin_diag_app(
    data_root: Option<&Path>,
    telemetry: Arc<renderer::world_sync::RenderTelemetry>,
    with_menu: bool,
    world_label: Option<(&str, u64)>,
) -> App {
    let mut sync = WorldSyncState::new(false);
    let mut runtime = crate::world_runtime::WorldRuntime::new(default_world_seed());
    if let Some((name, seed)) = world_label {
        runtime.set_test_world_identity(Some(name.to_owned()), seed);
        sync.bump_world_epoch();
    }
    let mut app = App::new();
    app.insert_resource(Time::<Real>::default())
        .insert_resource(Time::<Virtual>::default())
        .insert_resource(Time::<()>::default())
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<ViewConfig>()
        .insert_resource(CameraState::new(with_menu))
        .insert_resource(runtime)
        .insert_resource(sync)
        .insert_resource(SharedRenderTelemetry(telemetry))
        .add_plugins(DiagnosticsPlugin);
    if let Some(dir) = data_root {
        app.insert_resource(LocalDataPaths::from_root(dir.to_path_buf()));
    }
    if with_menu {
        app.insert_resource(PauseMenuState::for_mode(GameMode::Playing));
    }
    app
}

pub(super) fn make_auto_freeze_app(
    dir: &Path,
    telemetry: Arc<renderer::world_sync::RenderTelemetry>,
    with_menu: bool,
) -> App {
    build_plugin_diag_app(Some(dir), telemetry, with_menu, Some(("world-a", 0x1234)))
}

pub(super) fn fast_auto_freeze_limits() -> AutoFreezeLimits {
    AutoFreezeLimits {
        pre_target_secs: 0.1,
        post_target_secs: 0.04,
        post_max_rows: 12,
        ..AutoFreezeLimits::default()
    }
}

pub(super) fn advance_real_and_virtual(app: &mut App, real_ms: u64, virtual_ms: u64) {
    app.world_mut()
        .resource_mut::<Time<Real>>()
        .advance_by(Duration::from_millis(real_ms));
    app.world_mut()
        .resource_mut::<Time<()>>()
        .advance_by(Duration::from_millis(virtual_ms));
    app.update();
}

#[derive(Resource)]
struct SyntheticMainClockNs(u64);

fn ensure_synthetic_main_timer(app: &mut App) -> u64 {
    if let Some(clock) = app.world().get_resource::<SyntheticMainClockNs>() {
        return clock.0;
    }
    let mut schedules = app
        .world_mut()
        .remove_resource::<Schedules>()
        .expect("Schedules installed");
    let _ = schedules.remove_systems_in_set(
        First,
        mark_main_cpu_start,
        app.world_mut(),
        bevy::ecs::schedule::ScheduleCleanupPolicy::RemoveSystemsOnly,
    );
    let _ = schedules.remove_systems_in_set(
        Last,
        record_main_cpu_end,
        app.world_mut(),
        bevy::ecs::schedule::ScheduleCleanupPolicy::RemoveSystemsOnly,
    );
    app.world_mut().insert_resource(schedules);
    let init_ns = 10_000_000_u64;
    app.insert_resource(SyntheticMainClockNs(init_ns));
    init_ns
}

pub(super) fn step_synthetic_frame(app: &mut App, dt_us: u64) {
    let dt_ns = dt_us.saturating_mul(1_000);
    let delta = Duration::from_micros(dt_us);
    let prev_ns = ensure_synthetic_main_timer(app);
    let now_ns = prev_ns.saturating_add(dt_ns);
    app.world_mut().resource_mut::<SyntheticMainClockNs>().0 = now_ns;

    app.world_mut()
        .resource_mut::<MainCpuFrameTimer>()
        .begin_frame_at_ns(now_ns, 0);
    app.world_mut()
        .resource_mut::<Time<Real>>()
        .advance_by(delta);
    app.world_mut().resource_mut::<Time<()>>().advance_by(delta);
    app.update();
    let mut timer = app.world_mut().resource_mut::<MainCpuFrameTimer>();
    timer.mark_update_end_at_ns(now_ns.saturating_add(300_000));
    timer.end_frame_at_ns(now_ns.saturating_add(500_000), 0);
}

pub(super) fn step_synthetic_frames(app: &mut App, count: usize, dt_us: u64) {
    for _ in 0..count {
        step_synthetic_frame(app, dt_us);
    }
}

pub(super) fn press_key_synthetic(app: &mut App, key: KeyCode, dt_us: u64) {
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(key);
    step_synthetic_frame(app, dt_us);
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .reset_all();
}

pub(super) fn wait_auto_freeze_idle(app: &App) {
    assert!(
        app.world()
            .resource::<FrameDiagnostics>()
            .wait_auto_freeze_writes(Duration::from_secs(5))
    );
}

pub(super) fn read_toml(path: &Path) -> toml::Value {
    toml::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

pub(super) fn add_diag_measurements(
    store: &mut DiagnosticsStore,
    time: Instant,
    path: &'static str,
    vals: &[f64],
) {
    let dp = DiagnosticPath::new(path);
    if store.get(&dp).is_none() {
        store.add(Diagnostic::new(dp.clone()));
    }
    let diag = store.get_mut(&dp).unwrap();
    for &value in vals {
        diag.add_measurement(DiagnosticMeasurement { time, value });
    }
}

pub(super) fn add_gpu_seq_tags(store: &mut DiagnosticsStore, time: Instant, seq: u64) {
    add_diag_measurements(
        store,
        time,
        DIAG_GPU_FRAME_SEQ_LO_PATH,
        &[f64::from((seq & 0xffff_ffff) as u32)],
    );
    add_diag_measurements(
        store,
        time,
        DIAG_GPU_FRAME_SEQ_HI_PATH,
        &[f64::from((seq >> 32) as u32)],
    );
}

pub(super) fn scanned_file_entry(name: &str, len: u64) -> std::io::Result<ScannedFreezeEntry> {
    Ok(ScannedFreezeEntry {
        path: PathBuf::from(name),
        file_name: name.to_owned(),
        metadata: Ok(ScannedEntryMeta { is_file: true, len }),
    })
}

pub(super) fn scanned_meta_err_entry(name: &str, msg: &str) -> std::io::Result<ScannedFreezeEntry> {
    Ok(ScannedFreezeEntry {
        path: PathBuf::from(name),
        file_name: name.to_owned(),
        metadata: Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            msg,
        )),
    })
}
