use std::fs;

use voxel::{BlockId, LocalPos};
use world::{
    LodCoord, LodQuality, LodViewParams, StreamerConfig, TerrainConfig, TerrainGenerator,
    WorldEvent, WorldStorage, WorldStreamer, toml,
};

use renderer::world_sync::SpatialProbeStatus;

use super::super::*;
use super::harness::{
    BenchHarnessOpts, DT_60, TempBenchDir, attach_no_caves_lod1_streamer, build_headless_bench_app,
    parse_toml, run_until_done, seed_mock_probe_coverage, setup_real_streamer_surface_probe,
    step_dt,
};

fn sync_streamer_view_for_probe(
    streamer: &mut WorldStreamer,
    sync: &mut WorldSyncState,
    view_config: ViewConfig,
    pos: [f32; 3],
    defer: bool,
) {
    let view = LodViewParams {
        camera_pos: pos,
        camera_forward: [0.0, 0.0, -1.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: view_config.lod_max,
        quality: view_config.lod_quality,
        root_radius: view_config.radius_chunks,
        ..LodViewParams::default()
    };
    streamer.update_view(view);
    let mut events = Vec::new();
    streamer.wait_until_idle(&mut events);
    for ev in events {
        sync.test_apply_mesh_event(ev, defer);
    }
    sync.test_sync_from_streamer(streamer);
}

#[test]
fn turnaround_and_root_jitter_stages_report_delivery_probes_and_csv_roundtrip() {
    let dir = TempBenchDir::new("turnaround_jitter_roundtrip");
    let report_path = dir.join("ta_rj.toml");
    let outcome = Arc::new(Mutex::new(None));
    let opts = BenchHarnessOpts::fast_stages(
        vec![BenchStage::Turnaround, BenchStage::RootJitter],
        4,
        None,
        Some(report_path.clone()),
    );
    let view_cfg = opts.config.view_config;

    let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
    let mut inj_lru = false;
    for _ in 0..3_500 {
        let (stage, phase, catch_anchor) = {
            let r = app.world().resource::<BenchRunner>();
            (r.current_stage(), r.phase, r.probe.catch_up_anchor_pos_m)
        };
        if phase == BenchPhase::Done {
            break;
        }
        if stage == Some(BenchStage::RootJitter) && phase == BenchPhase::MovingMeasure && !inj_lru {
            app.world_mut()
                .resource_mut::<WorldSyncState>()
                .gpu_lru_restores_total += 7;
            inj_lru = true;
        }
        if phase == BenchPhase::CatchUpMeasure
            && let Some(anchor) = catch_anchor
        {
            seed_mock_probe_coverage(&mut app, anchor, view_cfg);
        }
        step_dt(&mut app, DT_60);
    }
    assert!(inj_lru);
    let out = outcome.lock().unwrap().take().unwrap();
    assert!(out.is_valid && out.exit_success, "{:?}", out.failure_codes);

    let parsed = parse_toml(&report_path);
    assert_eq!(parsed["meta"]["warmup_included"].as_bool(), Some(false));
    assert!(parsed["stages"].get("warmup").is_none());
    assert!(parsed["stages"].get("steady").is_none());

    let ta = &parsed["stages"]["turnaround"];
    assert!(
        (384.0..385.5).contains(
            &ta["outbound"]["route"]["actual_lap_distance_m"]
                .as_float()
                .unwrap()
        )
    );
    assert!(
        (384.0..385.5).contains(
            &ta["return_leg"]["route"]["actual_lap_distance_m"]
                .as_float()
                .unwrap()
        )
    );
    assert_eq!(ta["delivery_probe"]["global_settled"].as_bool(), Some(true));
    assert_eq!(
        ta["delivery_probe"]["coverage_recovered"].as_bool(),
        Some(true)
    );

    let rj = &parsed["stages"]["root_jitter"];
    assert_eq!(
        rj["delivery_probe"]["boundary_crossings"].as_integer(),
        Some(ROOT_JITTER_CROSSINGS as i64)
    );
    assert_eq!(
        rj["delivery_probe"]["gpu_lru_restores_during_move"].as_integer(),
        Some(7)
    );
    assert_eq!(
        rj["delivery_probe"]["coverage_recovered"].as_bool(),
        Some(true)
    );

    let csv_text = fs::read_to_string(out.raw_samples_path.unwrap()).unwrap();
    assert!(
        csv_text
            .lines()
            .skip(1)
            .any(|l| l.starts_with("turnaround,outbound,"))
    );
    assert!(
        csv_text
            .lines()
            .skip(1)
            .any(|l| l.starts_with("turnaround,return,"))
    );
    assert!(
        csv_text
            .lines()
            .skip(1)
            .any(|l| l.starts_with("root_jitter,moving,"))
    );
    assert!(
        csv_text
            .lines()
            .skip(1)
            .any(|l| l.starts_with("root_jitter,catch_up,"))
    );
}

#[test]
fn spatial_probe_classifies_all_four_states_against_real_streamer() {
    let (streamer, mut sync, l0_c, geom_arc, surface_pt) = setup_real_streamer_surface_probe();

    assert_eq!(
        sync.probe_spatial_point(surface_pt, Some(&streamer)),
        SpatialProbeStatus::TargetPrecisionReady
    );
    assert_eq!(
        sync.probe_spatial_point([8.0, 84.0, 8.0], Some(&streamer)),
        SpatialProbeStatus::ValidEmptyAir
    );
    let l1_parent = LodCoord::l0(l0_c).parent();
    sync.seed_test_installed_bytes(l1_parent, 4096);
    assert_eq!(
        sync.probe_spatial_point(surface_pt, Some(&streamer)),
        SpatialProbeStatus::MissingOrOverlapping
    );
    sync.test_apply_mesh_event(WorldEvent::MeshUnloaded(LodCoord::l0(l0_c)), false);
    sync.test_apply_mesh_event(
        WorldEvent::MeshReady {
            coord: LodCoord::l0(l0_c),
            geometry: geom_arc,
        },
        true,
    );
    assert_eq!(
        sync.probe_spatial_point(surface_pt, Some(&streamer)),
        SpatialProbeStatus::ValidParentFallback
    );
    sync.test_apply_mesh_event(WorldEvent::MeshUnloaded(l1_parent), false);
    assert_eq!(
        sync.probe_spatial_point(surface_pt, Some(&streamer)),
        SpatialProbeStatus::MissingOrOverlapping
    );
    assert_eq!(sync.test_drain_pending_installs(1), 1);
    assert_eq!(
        sync.probe_spatial_point(surface_pt, Some(&streamer)),
        SpatialProbeStatus::TargetPrecisionReady
    );
}

#[test]
fn controlled_delayed_delivery_exposes_backlog_degraded_probes_and_catch_up_latency() {
    #[derive(Resource)]
    struct ControlledStreamDriver {
        delayed_mode: bool,
        stage: u8,
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "受控流式测试驱动系统需同步访问相机、视距、流式宿主与同步队列"
    )]
    fn drive_controlled_stream(
        runner: Res<BenchRunner>,
        cam_state: Res<CameraState>,
        view_config: Res<ViewConfig>,
        camera: Single<&Transform, With<FlyCamera>>,
        telemetry: Res<SharedRenderTelemetry>,
        mut driver: ResMut<ControlledStreamDriver>,
        mut host: NonSendMut<StreamerHost>,
        mut sync: ResMut<WorldSyncState>,
    ) {
        let Some(streamer) = host.streamer.as_mut() else {
            return;
        };
        let cam_pos = cam_state.world_meters_f32(camera.translation);
        match runner.phase {
            BenchPhase::ColdLoad if driver.stage == 0 => {
                sync_streamer_view_for_probe(streamer, &mut sync, *view_config, cam_pos, false);
                driver.stage = 1;
            }
            BenchPhase::OutboundMeasure
                if driver.stage == 1 && runner.outbound_mv.lap_distance_m >= 360.0 =>
            {
                sync_streamer_view_for_probe(
                    streamer,
                    &mut sync,
                    *view_config,
                    cam_pos,
                    driver.delayed_mode,
                );
                driver.stage = 2;
            }
            BenchPhase::ReturnMeasure
                if driver.stage == 2 && runner.return_mv.lap_distance_m >= 270.0 =>
            {
                if driver.delayed_mode {
                    sync.test_drain_pending_installs(usize::MAX);
                }
                sync_streamer_view_for_probe(streamer, &mut sync, *view_config, cam_pos, false);
                driver.stage = 3;
            }
            BenchPhase::ReturnMeasure
                if driver.stage == 3 && runner.return_mv.lap_distance_m >= 360.0 =>
            {
                sync_streamer_view_for_probe(
                    streamer,
                    &mut sync,
                    *view_config,
                    cam_pos,
                    driver.delayed_mode,
                );
                driver.stage = 4;
            }
            BenchPhase::CatchUpMeasure if driver.delayed_mode => {
                sync.test_drain_pending_installs(2);
                sync.test_sync_from_streamer(streamer);
            }
            _ => {}
        }
        telemetry
            .0
            .update_published_metrics(|m| m.gpu_ready_meshes = sync.visible_mesh_count());
    }

    let dir = TempBenchDir::new("delayed_vs_normal");
    let run_case = |tag: &str, delayed_mode: bool, move_dt_ns: u64| -> toml::Value {
        let report_path = dir.join(&format!("{tag}.toml"));
        let outcome = Arc::new(Mutex::new(None));
        let opts = BenchHarnessOpts::turnaround_real_streamer(report_path.clone());

        let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
        attach_no_caves_lod1_streamer(&mut app);
        app.insert_resource(ControlledStreamDriver {
            delayed_mode,
            stage: 0,
        })
        .add_systems(Update, drive_controlled_stream.in_set(ClientStep::Stream));

        for _ in 0..4_000 {
            let phase = app.world().resource::<BenchRunner>().phase;
            if phase == BenchPhase::Done {
                break;
            }
            let dt = match phase {
                BenchPhase::OutboundMeasure | BenchPhase::ReturnMeasure => move_dt_ns,
                _ => 12_000_000,
            };
            step_dt(&mut app, dt);
        }
        let out = outcome.lock().unwrap().take().unwrap();
        assert!(
            out.is_valid && out.exit_success,
            "{tag} failed: {:?}",
            out.failure_codes
        );
        parse_toml(&report_path)
    };

    let normal = run_case("normal", false, 12_000_000);
    let delayed = run_case("delayed", true, 6_000_000);

    let normal_p50 = normal["stages"]["turnaround"]["moving"]["frame_time_ms"]["p50_ms"]
        .as_float()
        .unwrap();
    let delayed_p50 = delayed["stages"]["turnaround"]["moving"]["frame_time_ms"]["p50_ms"]
        .as_float()
        .unwrap();
    assert!(
        delayed_p50 < normal_p50,
        "delayed must appear faster in frame time ({delayed_p50} vs {normal_p50})"
    );

    let n_dp = &normal["stages"]["turnaround"]["delivery_probe"];
    let d_dp = &delayed["stages"]["turnaround"]["delivery_probe"];
    assert_eq!(
        n_dp["outbound_end"]["unfinished_work_total"].as_integer(),
        Some(0)
    );
    assert_eq!(
        n_dp["return_end"]["unfinished_work_total"].as_integer(),
        Some(0)
    );
    assert_eq!(
        n_dp["return_end"]["spatial_demand"]["undelivered_target_chunks"].as_integer(),
        Some(0)
    );
    assert_eq!(
        n_dp["return_end"]["spatial_probes"]["missing_or_overlapping"].as_integer(),
        Some(0)
    );
    assert_eq!(
        n_dp["return_end"]["spatial_probes"]["valid_parent_fallback"].as_integer(),
        Some(0)
    );
    assert!(
        n_dp["return_end"]["spatial_probes"]["target_precision_ready"]
            .as_integer()
            .unwrap()
            > 0
    );
    assert!(
        n_dp["return_end"]["spatial_probes"]["valid_empty_air"]
            .as_integer()
            .unwrap()
            > 0
    );

    assert!(
        d_dp["outbound_end"]["unfinished_work_total"]
            .as_integer()
            .unwrap()
            > 0
    );
    assert!(
        d_dp["outbound_end"]["pipeline"]["pending_install"]
            .as_integer()
            .unwrap()
            > 0
    );
    assert!(
        d_dp["outbound_end"]["spatial_probes"]["missing_or_overlapping"]
            .as_integer()
            .unwrap()
            > 0
    );
    assert!(
        d_dp["return_end"]["unfinished_work_total"]
            .as_integer()
            .unwrap()
            > 0
    );
    assert!(
        d_dp["return_end"]["pipeline"]["pending_install"]
            .as_integer()
            .unwrap()
            > 0
    );
    assert!(
        d_dp["return_end"]["pipeline"]["superseded"]
            .as_integer()
            .unwrap()
            > 0
    );
    assert!(
        d_dp["return_end"]["spatial_demand"]["undelivered_target_chunks"]
            .as_integer()
            .unwrap()
            > 0
    );
    assert!(
        d_dp["return_end"]["spatial_probes"]["valid_parent_fallback"]
            .as_integer()
            .unwrap()
            > 0
    );

    let n_cov = n_dp["coverage_recovery_ms"].as_float().unwrap();
    let n_settle = n_dp["global_settle_ms"].as_float().unwrap();
    let d_cov = d_dp["coverage_recovery_ms"].as_float().unwrap();
    let d_settle = d_dp["global_settle_ms"].as_float().unwrap();
    assert!(d_cov > n_cov, "d_cov={d_cov} must exceed n_cov={n_cov}");
    assert!(
        d_settle > n_settle,
        "d_settle={d_settle} must exceed n_settle={n_settle}"
    );
    assert!(d_settle >= d_cov, "d_settle={d_settle} < d_cov={d_cov}");

    assert_eq!(
        d_dp["catch_up_end"]["unfinished_work_total"].as_integer(),
        Some(0)
    );
    assert_eq!(
        d_dp["catch_up_end"]["spatial_probes"]["valid_parent_fallback"].as_integer(),
        Some(0)
    );
    assert_eq!(
        d_dp["catch_up_end"]["spatial_probes"]["missing_or_overlapping"].as_integer(),
        Some(0)
    );
    assert_eq!(d_dp["coverage_recovered"].as_bool(), Some(true));
    assert_eq!(d_dp["global_settled"].as_bool(), Some(true));
}

#[test]
fn spatial_probe_rejects_dropped_non_empty_chunk_and_distinguishes_air_from_solid() {
    let (streamer, mut sync, l0_c, _geom_arc, surface_pt) = setup_real_streamer_surface_probe();

    assert_eq!(
        sync.probe_spatial_point(surface_pt, Some(&streamer)),
        SpatialProbeStatus::TargetPrecisionReady
    );
    sync.test_apply_mesh_event(WorldEvent::MeshUnloaded(LodCoord::l0(l0_c)), false);
    assert!(sync.is_settled());
    assert_eq!(
        sync.probe_spatial_point(surface_pt, Some(&streamer)),
        SpatialProbeStatus::MissingOrOverlapping
    );

    assert_eq!(
        sync.probe_spatial_point([8.0, 84.0, 8.0], Some(&streamer)),
        SpatialProbeStatus::ValidEmptyAir
    );
    assert_eq!(
        sync.probe_spatial_point([8.0, -40.0, 8.0], Some(&streamer)),
        SpatialProbeStatus::TargetPrecisionReady
    );

    let empty_sync = WorldSyncState::new(false);
    assert_eq!(
        empty_sync.probe_spatial_point([8.0, 80.0, 8.0], None),
        SpatialProbeStatus::MissingOrOverlapping
    );
    assert_eq!(
        empty_sync.probe_spatial_point([8.0, 4.0, 8.0], None),
        SpatialProbeStatus::MissingOrOverlapping
    );
}

#[test]
fn spatial_probe_respects_persisted_edit_in_uniform_sky_chunk_outside_desired() {
    let dir = TempBenchDir::new("persisted_sky_probe");
    let generator = TerrainGenerator::new(TerrainConfig {
        caves: false,
        ..TerrainConfig::default()
    });
    let sky_coord = ChunkCoord::new(0, 20, 0);
    assert!(generator.is_chunk_uniform_sky(sky_coord));

    let storage = Arc::new(
        WorldStorage::create_new(
            &dir.0,
            world::WorldMeta::with_seed(TerrainConfig::default().seed),
        )
        .unwrap(),
    );
    let mut editor = generator.generate_chunk(sky_coord).edit();
    let local = LocalPos::new(4, 4, 4).unwrap();
    editor.set_block(local.index(), BlockId(1));
    storage
        .save_checkpoint_blocking(world::SaveCheckpoint {
            chunks: vec![(sky_coord, Arc::new(editor.finish()))],
            meta: storage.meta(),
            player: None,
        })
        .unwrap();

    let mut streamer = WorldStreamer::with_storage(
        generator,
        StreamerConfig {
            max_lod: 1,
            ..StreamerConfig::default()
        },
        Arc::clone(&storage),
    );
    streamer.update_view(LodViewParams {
        camera_pos: [8.0, 15.5, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: 1,
        quality: LodQuality::Low,
        root_radius: 3,
        ..LodViewParams::default()
    });
    let mut events = Vec::new();
    streamer.wait_until_idle(&mut events);
    let sync = WorldSyncState::new(false);

    assert!(streamer.chunk(sky_coord).is_none());
    let edited_pt = [2.25_f32, 322.25_f32, 2.25_f32];
    let (desired, _, _, _, is_point_air) = streamer.probe_point_coverage(edited_pt);
    assert!(desired.is_none());
    assert!(!is_point_air);
    assert_eq!(
        sync.probe_spatial_point(edited_pt, Some(&streamer)),
        SpatialProbeStatus::MissingOrOverlapping
    );

    let clean_sky_pt = [2.25_f32, 338.25_f32, 2.25_f32];
    let (clean_desired, _, _, _, clean_air) = streamer.probe_point_coverage(clean_sky_pt);
    assert!(clean_desired.is_none());
    assert!(clean_air);
    assert_eq!(
        sync.probe_spatial_point(clean_sky_pt, Some(&streamer)),
        SpatialProbeStatus::ValidEmptyAir
    );

    streamer.shutdown().unwrap();
}

#[test]
fn settled_but_never_recovered_catch_up_keeps_recovery_none_and_fails_validity() {
    #[derive(Resource, Default)]
    struct DropSurfaceDriver {
        stage: u8,
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "测试驱动系统需同步访问相机、视距、流式宿主与同步队列"
    )]
    fn drive_dropped_surface(
        runner: Res<BenchRunner>,
        cam_state: Res<CameraState>,
        view_config: Res<ViewConfig>,
        camera: Single<&Transform, With<FlyCamera>>,
        telemetry: Res<SharedRenderTelemetry>,
        mut driver: ResMut<DropSurfaceDriver>,
        mut host: NonSendMut<StreamerHost>,
        mut sync: ResMut<WorldSyncState>,
    ) {
        let Some(streamer) = host.streamer.as_mut() else {
            return;
        };
        let cam_pos = cam_state.world_meters_f32(camera.translation);
        if runner.phase == BenchPhase::ColdLoad && driver.stage == 0 {
            sync_streamer_view_for_probe(streamer, &mut sync, *view_config, cam_pos, false);
            driver.stage = 1;
        } else if runner.phase == BenchPhase::ReturnMeasure
            && driver.stage == 1
            && runner.return_mv.lap_distance_m >= 360.0
        {
            sync_streamer_view_for_probe(streamer, &mut sync, *view_config, cam_pos, false);
            for pt in build_spatial_probe_points(cam_pos, *view_config) {
                if pt[1] >= 48.0 {
                    continue;
                }
                let c = ChunkCoord::new(
                    (pt[0] / renderer::mesh_pack::CHUNK_SIZE_METERS).floor() as i64,
                    (pt[1] / renderer::mesh_pack::CHUNK_SIZE_METERS).floor() as i64,
                    (pt[2] / renderer::mesh_pack::CHUNK_SIZE_METERS).floor() as i64,
                );
                sync.test_apply_mesh_event(WorldEvent::MeshUnloaded(LodCoord::l0(c)), false);
            }
            driver.stage = 2;
        }
        telemetry
            .0
            .update_published_metrics(|m| m.gpu_ready_meshes = sync.visible_mesh_count());
    }

    let dir = TempBenchDir::new("settled_unrecovered");
    let report_path = dir.join("unrecovered.toml");
    let outcome = Arc::new(Mutex::new(None));
    let opts = BenchHarnessOpts::turnaround_real_streamer(report_path.clone());

    let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
    attach_no_caves_lod1_streamer(&mut app);
    app.init_resource::<DropSurfaceDriver>()
        .add_systems(Update, drive_dropped_surface.in_set(ClientStep::Stream));

    run_until_done(&mut app, DT_60, 3_000);
    let out = outcome.lock().unwrap().take().unwrap();
    assert!(!out.is_valid && !out.exit_success);
    assert_eq!(out.termination, TerminationStatus::CorrectnessFailed);
    assert!(
        out.failure_codes
            .contains(&"unrecovered_coverage".to_owned()),
        "expected unrecovered_coverage in {:?}",
        out.failure_codes
    );

    let parsed = parse_toml(&report_path);
    let dp = &parsed["stages"]["turnaround"]["delivery_probe"];
    assert!(
        dp.get("coverage_recovery_ms").is_none(),
        "coverage_recovery_ms must stay None when probes never recover"
    );
    assert_eq!(dp["coverage_recovered"].as_bool(), Some(false));
    assert_eq!(dp["global_settled"].as_bool(), Some(true));
    assert!(
        dp["catch_up_end"]["spatial_probes"]["missing_or_overlapping"]
            .as_integer()
            .unwrap()
            >= 1
    );
}
