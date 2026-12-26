use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use world::toml;

use super::report_model::{
    BenchReport, PhaseMetrics, RawFrameSample, StreamingDeliveryProbeReport,
};

/// 场景基准产物的默认输出根目录（与玩家本地数据目录完全解耦）。
pub(crate) fn default_bench_output_dir() -> PathBuf {
    match std::env::current_dir() {
        Ok(cwd) => default_bench_output_dir_from(&cwd),
        Err(_) => PathBuf::from(".local").join("benchmarks"),
    }
}

pub(super) fn default_bench_output_dir_from(start_dir: &Path) -> PathBuf {
    for ancestor in start_dir.ancestors() {
        if ancestor.join("Cargo.toml").is_file() && ancestor.join(".git").exists() {
            return ancestor.join(".local").join("benchmarks");
        }
    }
    PathBuf::from(".local").join("benchmarks")
}

/// 生成默认单进程多阶段基准报告路径：`<default_dir>/bench-<suite>-<epoch_ms>.toml`。
pub(super) fn default_bench_report_path_in(default_dir: &Path, suite_label: &str) -> PathBuf {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    default_dir.join(format!("bench-{suite_label}-{ms}.toml"))
}

pub(super) fn derive_raw_csv_path(report_path: &Path) -> PathBuf {
    let file_name = match report_path.file_stem().filter(|s| !s.is_empty()) {
        Some(stem) => {
            let mut name = stem.to_os_string();
            name.push(".frames.csv");
            name
        }
        None => std::ffi::OsString::from("bench.frames.csv"),
    };
    match report_path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(file_name),
        _ => PathBuf::from(file_name),
    }
}

pub(super) fn write_bench_artifacts(
    report: &BenchReport,
    samples: &[RawFrameSample],
    report_path: &Path,
    csv_path: &Path,
) -> Result<(), String> {
    for path in [report_path, csv_path] {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create dir '{}' failed: {e}", parent.display()))?;
        }
    }

    // 逐帧 CSV 口径说明（保持前 21 列兼容，尾部追加分项剖析列）：
    // - 帧间隔：`dt_ms` 为 `Move -> Move` 基准门禁口径，`diag_first_interval_ms` 为主循环 `First -> First` 口径；
    // - 非可加帧间窗口：`inter_frame_gap_ms`（`Last(RecordFrameEnd) -> 下帧 First`）包含 `bench_last_ms`、
    //   `pre_extract_ms`（`RecordFrameEnd -> Extract 进入`）与 `post_extract_ms`（`Extract 进入 -> 下帧 First`）；
    //   `prev_render_overlap_ms`（`RecordFrameEnd -> 上帧 PostCleanup`）可与 `bench_last_ms` 重叠且被 `pre_extract_ms` 包含，不可直接累加；
    // - 非可加渲染分段：`render_cpu_ms` 覆盖 `RenderApp(First -> PostCleanup)`，`render_mesh_alloc_ms`、
    //   `render_swapchain_acq_ms`、`render_graph_encode_ms`、`render_graph_submit_ms`（图提交段）与
    //   `render_post_graph_tail_ms`（图后尾段：含读回解析、二次 `queue.submit` 与呈现）均为检查点子区间，彼此之和不等于 `render_cpu_ms`；
    // - 几何显存：`gpu_geom_mib` 为同帧号+同纪元渲染线程实测值（缺测留空），`gpu_geom_est_mib` 为主世界 O(1) 常驻估算值；
    // - GPU 通道：`gpu_pass_ms` 及 5 组通道桶缺测时均留空（`None`），不输出 `0`。
    let mut csv = String::with_capacity(samples.len() * 512 + 1024);
    csv.push_str("stage,phase,lap,frame_seq,diag_completed_seq,timestamp_ns,dt_ms,diag_first_interval_ms,diag_main_cpu_ms,pos_x,pos_y,pos_z,lap_distance_m,total_distance_m,overshoot_m,focused,installed_total,unloaded_total,visible_meshes,main_batches,shadow_batches,main_update_ms,main_post_update_ms,bench_last_ms,inter_frame_gap_ms,prev_render_overlap_ms,pre_extract_ms,extract_handoff_ms,post_extract_ms,gpu_geom_mib,gpu_geom_est_mib,ws_view_ms,ws_poll_ms,ws_poll_streamer_ms,ws_poll_light_ms,ws_poll_swap_merge_ms,ws_poll_other_ms,ws_pack_install_ms,ws_pack_dispatch_ms,ws_flush_despawns_ms,ws_install_ready_ms,ws_commit_swap_ms,ws_install_standalone_ms,ws_hide_cmd_ms,ws_despawn_cmd_ms,ws_mesh_remove_ms,ws_mesh_add_spawn_ms,ws_overlap_flush_ms,ws_gpu_lru_ops_ms,ws_events,ws_swap_recv,ws_swap_merged,ws_swap_overlap_scans,ws_unloads_req,ws_unloads_installed,ws_swaps_committed,ws_inst_fresh,ws_inst_restored,ws_lru_parked,ws_lru_evicted,ws_entities_hidden,ws_despawn_queued,ws_despawn_imm,ws_meshes_removed,q_pending_swaps,q_coord_to_swap,q_gpu_lru,q_pending_hide,q_pending_despawn,q_superseded,q_pending_pack,q_in_flight_pack,q_pending_install,render_cpu_ms,render_mesh_alloc_ms,render_swapchain_acq_ms,render_graph_encode_ms,render_graph_submit_ms,render_post_graph_tail_ms,render_slab_count,render_slabs_mib,render_displaced_keys,render_mesh_adds,render_mesh_removes,prev_render_cpu_ms,prev_render_mesh_alloc_ms,prev_render_swapchain_acq_ms,prev_render_graph_encode_ms,prev_render_graph_submit_ms,prev_render_post_graph_tail_ms,prev_render_displaced_keys,gpu_pass_ms,gpu_main_opaque_ms,gpu_depth_prepass_ms,gpu_shadow_ms,gpu_post_ui_ms,gpu_other_ms\n");
    let fmt_opt_f32 = |v: Option<f32>| v.map_or_else(String::new, |x| format!("{x:.4}"));
    let fmt_opt_ns_ms =
        |ns: Option<u64>| ns.map_or_else(String::new, |x| format!("{:.4}", x as f64 / 1_000_000.0));
    let fmt_opt_mib = |bytes: Option<u64>| {
        bytes.map_or_else(String::new, |b| {
            format!("{:.3}", b as f64 / (1024.0 * 1024.0))
        })
    };
    let fmt_opt_u32 = |v: Option<u32>| v.map_or_else(String::new, |x| x.to_string());
    for s in samples {
        let diag_seq = s
            .diag_completed_seq
            .map_or_else(String::new, |v| v.to_string());
        let diag_dt = fmt_opt_f32(s.diag_first_interval_ms);
        let diag_cpu = fmt_opt_f32(s.diag_main_cpu_ms);
        let focused_s = s.focused.map_or("", |b| if b { "true" } else { "false" });
        let main_batches_s = s.main_batches.map_or_else(String::new, |v| v.to_string());
        let shadow_batches_s = s.shadow_batches.map_or_else(String::new, |v| v.to_string());

        let cur_r = s.render_timing;
        let prev_r = s.prev_render_timing;
        let inter_frame_gap_ns = (s.main_end_ns > 0 && s.first_next_ns >= s.main_end_ns)
            .then(|| s.first_next_ns - s.main_end_ns);
        let prev_render_overlap_ns = prev_r.and_then(|pr| {
            (s.main_end_ns > 0 && pr.render_end_ns > 0)
                .then(|| pr.render_end_ns.saturating_sub(s.main_end_ns))
        });
        let pre_extract_ns = cur_r.and_then(|cr| {
            (s.main_end_ns > 0 && cr.extract_enter_ns > 0)
                .then(|| cr.extract_enter_ns.saturating_sub(s.main_end_ns))
        });
        let extract_handoff_ns = cur_r.and_then(|cr| {
            (cr.extract_enter_ns > 0 && cr.render_start_ns >= cr.extract_enter_ns)
                .then(|| cr.render_start_ns - cr.extract_enter_ns)
        });
        let post_extract_ns = cur_r.and_then(|cr| {
            (cr.extract_enter_ns > 0 && s.first_next_ns >= cr.extract_enter_ns)
                .then(|| s.first_next_ns - cr.extract_enter_ns)
        });
        let gpu_geom_mib_s = fmt_opt_mib(cur_r.and_then(|r| r.gpu_geom_bytes));
        let slabs_mib_s = cur_r.map_or_else(String::new, |r| {
            format!("{:.3}", r.slabs_bytes as f64 / (1024.0 * 1024.0))
        });
        let p = &s.sync_profile;
        let g = s.gpu_timing;

        let _ = write!(
            csv,
            "{},{},{},{},{},{},{:.6},{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{},{},{},{},{},{},{},{},{:.4},{},{},{},{},{},{},{:.3},",
            s.stage.as_str(),
            s.phase.as_str(),
            s.lap,
            s.frame_seq,
            diag_seq,
            s.timestamp_ns,
            s.dt_ms,
            diag_dt,
            diag_cpu,
            s.pos_m[0],
            s.pos_m[1],
            s.pos_m[2],
            s.lap_distance_m,
            s.total_distance_m,
            s.overshoot_m,
            focused_s,
            s.installed_total,
            s.unloaded_total,
            s.visible_meshes,
            main_batches_s,
            shadow_batches_s,
            fmt_opt_f32(s.diag_main_update_ms),
            fmt_opt_f32(s.diag_main_post_update_ms),
            s.bench_last_ms,
            fmt_opt_ns_ms(inter_frame_gap_ns),
            fmt_opt_ns_ms(prev_render_overlap_ns),
            fmt_opt_ns_ms(pre_extract_ns),
            fmt_opt_ns_ms(extract_handoff_ns),
            fmt_opt_ns_ms(post_extract_ns),
            gpu_geom_mib_s,
            s.resident_gpu_bytes_est as f64 / (1024.0 * 1024.0),
        );
        let _ = write!(
            csv,
            "{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},",
            p.stream_view_ms,
            p.stream_poll_ms,
            p.poll_streamer_ms,
            p.poll_light_ms,
            p.poll_swap_merge_ms,
            p.poll_other_events_ms,
            p.pack_install_ms,
            p.pack_recv_dispatch_ms,
            p.flush_despawns_ms,
            p.install_ready_ms,
            p.commit_swap_ms,
            p.install_standalone_ms,
            p.hide_cmd_ms,
            p.despawn_cmd_ms,
            p.mesh_remove_ms,
            p.mesh_add_spawn_ms,
            p.overlap_flush_ms,
            p.gpu_lru_ops_ms,
        );
        let _ = write!(
            csv,
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},",
            p.events_drained,
            p.swap_batches_received,
            p.swap_batches_merged,
            p.swap_overlap_scans,
            p.logical_unloads_req,
            p.logical_unloads_installed,
            p.swap_batches_committed,
            p.chunks_installed_fresh,
            p.chunks_installed_restored,
            p.gpu_lru_parked,
            p.gpu_lru_evicted,
            p.entities_hidden,
            p.entities_despawned_queued,
            p.entities_despawned_immediate,
            p.meshes_removed,
            p.pending_swaps_len,
            p.coord_to_swap_len,
            p.gpu_lru_len,
            p.pending_hide_len,
            p.pending_despawn_len,
            p.superseded,
            p.pending_pack_len,
            p.in_flight_pack_len,
            p.pending_install_len,
        );
        let _ = writeln!(
            csv,
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            fmt_opt_ns_ms(cur_r.map(|r| r.render_cpu_ns)),
            fmt_opt_ns_ms(cur_r.map(|r| r.mesh_alloc_ns)),
            fmt_opt_ns_ms(cur_r.map(|r| r.swapchain_acquire_ns)),
            fmt_opt_ns_ms(cur_r.map(|r| r.graph_encode_ns)),
            fmt_opt_ns_ms(cur_r.map(|r| r.graph_submit_ns)),
            fmt_opt_ns_ms(cur_r.map(|r| r.post_graph_tail_ns)),
            fmt_opt_u32(cur_r.map(|r| r.slab_count)),
            slabs_mib_s,
            fmt_opt_u32(cur_r.map(|r| r.displaced_keys)),
            fmt_opt_u32(cur_r.map(|r| r.extracted_mesh_adds)),
            fmt_opt_u32(cur_r.map(|r| r.extracted_mesh_removes)),
            fmt_opt_ns_ms(prev_r.map(|r| r.render_cpu_ns)),
            fmt_opt_ns_ms(prev_r.map(|r| r.mesh_alloc_ns)),
            fmt_opt_ns_ms(prev_r.map(|r| r.swapchain_acquire_ns)),
            fmt_opt_ns_ms(prev_r.map(|r| r.graph_encode_ns)),
            fmt_opt_ns_ms(prev_r.map(|r| r.graph_submit_ns)),
            fmt_opt_ns_ms(prev_r.map(|r| r.post_graph_tail_ns)),
            fmt_opt_u32(prev_r.map(|r| r.displaced_keys)),
            fmt_opt_f32(g.and_then(|x| x.gpu_pass_ms)),
            fmt_opt_f32(g.and_then(|x| x.main_opaque_ms)),
            fmt_opt_f32(g.and_then(|x| x.depth_prepass_ms)),
            fmt_opt_f32(g.and_then(|x| x.shadow_ms)),
            fmt_opt_f32(g.and_then(|x| x.post_ui_ms)),
            fmt_opt_f32(g.and_then(|x| x.other_ms)),
        );
    }
    fs::write(csv_path, csv)
        .map_err(|e| format!("write raw samples '{}' failed: {e}", csv_path.display()))?;

    let toml_text =
        toml::to_string_pretty(report).map_err(|e| format!("serialize BenchReport failed: {e}"))?;
    fs::write(report_path, toml_text)
        .map_err(|e| format!("write report '{}' failed: {e}", report_path.display()))?;
    Ok(())
}

pub(super) fn format_human_summary(report: &BenchReport, report_path: Option<&Path>) -> String {
    let m = &report.meta;
    let v = &report.validity;
    let mut out = String::with_capacity(2048);
    let stages_list: Vec<&str> = report.stages_requested.iter().map(|s| s.as_str()).collect();
    let _ = writeln!(
        out,
        "=== Verdantor Multi-Stage Bench [suite={} | stages={}] valid={} accept={} term={} ===",
        report.suite,
        stages_list.join(","),
        v.is_valid,
        v.acceptance_eligible,
        v.termination.as_str()
    );
    if !v.failure_details.is_empty() {
        let _ = writeln!(out, "failures    : {}", v.failure_details.join(" | "));
    }
    let _ = writeln!(
        out,
        "env         : seed={} | lod={} ({:.0}m, {}) | win={:?} internal={:?} ({}%) aa={} | max_fps={:?} present={:?}->{} capped={} | budget={} | resets={} | adapter={:?} | pbr_ok={} | focus={:?}",
        m.seed_hex,
        m.lod_max,
        m.effective_radius_m,
        m.lod_quality,
        m.window_physical,
        m.internal_3d_resolution,
        m.render_scale_percent,
        m.anti_aliasing_requested,
        m.max_fps_effective
            .as_deref()
            .unwrap_or(&m.max_fps_requested),
        m.present_mode,
        m.present_mode_effective,
        m.frame_rate_capped,
        m.budget_effective,
        m.world_resets_performed,
        m.gpu_adapter,
        !m.pbr_fallback_1x1 && m.pbr_loaded_maps >= m.pbr_expected_maps,
        m.focus_maintained,
    );

    if let Some(w) = &report.stages.warmup {
        let c = &w.cold_load;
        let _ = writeln!(
            out,
            "warmup_cold : {:.2}ms | chunks={} meshes={} | voxel={:.2}MiB ({:.4} B/vox) | gpu={:.2}MiB",
            c.wall_ms,
            c.loaded_chunks,
            c.non_empty_meshes,
            c.chunk_mib,
            c.bytes_per_voxel,
            c.gpu_geom_mib,
        );
        write_phase_line(&mut out, "warmup", &w.metrics);
    }
    if let Some(s) = &report.stages.steady {
        write_phase_line(&mut out, "steady", &s.metrics);
    }
    if let Some(st) = &report.stages.straight {
        write_phase_line(&mut out, "straight", &st.moving);
        if let Some(r) = &st.moving.route {
            let _ = writeln!(
                out,
                "straight_rt : done={} laps={} dist={:.2}/{:.2}m overshoot={:.2}m gpu_peak={:.2}MiB cpu_peak={:.2}MiB",
                r.completed_route,
                r.laps_completed,
                r.actual_lap_distance_m,
                r.target_lap_distance_m,
                r.last_lap_overshoot_m,
                r.gpu_geom_peak_mib,
                r.cpu_mesh_cache_peak_mib,
            );
        }
    }
    if let Some(ta) = &report.stages.turnaround {
        write_phase_line(&mut out, "ta_moving", &ta.moving);
        write_phase_line(&mut out, "ta_outbound", &ta.outbound);
        write_phase_line(&mut out, "ta_return", &ta.return_leg);
        write_phase_line(&mut out, "ta_catch_up", &ta.catch_up);
        write_delivery_probe_summary(&mut out, "ta", &ta.delivery_probe);
    }
    if let Some(rj) = &report.stages.root_jitter {
        write_phase_line(&mut out, "rj_moving", &rj.moving);
        write_phase_line(&mut out, "rj_catch_up", &rj.catch_up);
        write_delivery_probe_summary(&mut out, "rj", &rj.delivery_probe);
    }
    if let Some(ex) = &report.stages.explore {
        write_phase_line(&mut out, "ex_moving", &ex.moving);
        write_phase_line(&mut out, "ex_catch_up", &ex.catch_up);
        write_delivery_probe_summary(&mut out, "ex", &ex.delivery_probe);
        let d = &ex.decay;
        let fmt_opt = |v: Option<f64>, unit: &str| {
            v.map_or_else(|| "N/A".to_owned(), |x| format!("{x:+.3}{unit}"))
        };
        let _ = writeln!(
            out,
            "ex_decay    : segs={}/{} ({:.0}m) | p99_slope={} | cpu_p99_slope={} | voxel_mib_slope={} (2nd_half={:+}B) | gpu_mib_slope={} (2nd_half={:+}B)",
            d.populated_segments,
            d.target_segments,
            d.segment_distance_m,
            fmt_opt(d.frame_p99_slope_ms_per_km, "ms/km"),
            fmt_opt(d.main_cpu_p99_slope_ms_per_km, "ms/km"),
            fmt_opt(d.voxel_mib_slope_per_km, "MiB/km"),
            d.voxel_bytes_second_half_delta.unwrap_or(0),
            fmt_opt(d.gpu_resident_mib_slope_per_km, "MiB/km"),
            d.gpu_resident_bytes_second_half_delta.unwrap_or(0),
        );
    }
    if let Some(ed) = &report.stages.edit {
        let blk_med = ed
            .block_edits
            .cpu_edit_ms
            .as_ref()
            .map_or(0.0, |s| s.p50_ms);
        let blk_ack = ed
            .block_edits
            .render_schedule_ack_ms
            .as_ref()
            .map_or(0.0, |s| s.p50_ms);
        let sc_med = ed
            .sculpt_edits
            .cpu_edit_ms
            .as_ref()
            .map_or(0.0, |s| s.p50_ms);
        let sc_ack = ed
            .sculpt_edits
            .render_schedule_ack_ms
            .as_ref()
            .map_or(0.0, |s| s.p50_ms);
        let _ = writeln!(
            out,
            "edit        : ok={} wall={:.1}ms block(n={}, cpu_p50={:.3}ms, ack_p50={:.3}ms) sculpt(n={}, cpu_p50={:.3}ms, ack_p50={:.3}ms) batches={}/{}",
            ed.integrity_passed,
            ed.wall_ms,
            ed.block_ops_count,
            blk_med,
            blk_ack,
            ed.sculpt_ops_count,
            sc_med,
            sc_ack,
            ed.main_opaque_batches_max,
            ed.shadow_batches_max,
        );
    }
    if let Some(pe) = &report.stages.persist {
        let _ = writeln!(
            out,
            "persist     : ok={} wall={:.1}ms flush={:.2}ms reopen(warm_cache)={:.2}ms reload={:.2}ms evict_384m={:.2}ms saved_chunks={} db_bytes={} l1={}",
            pe.integrity_passed,
            pe.wall_ms,
            pe.flush_close_ms.unwrap_or(0.0),
            pe.reopen_ms.unwrap_or(0.0),
            pe.reboot_reload_ms.unwrap_or(0.0),
            pe.evict_384m_reload_ms.unwrap_or(0.0),
            pe.saved_chunks,
            pe.db_bytes,
            pe.cold_l1_overlay_verified,
        );
    }
    if let Some(p) = report_path {
        let _ = writeln!(
            out,
            "artifacts   : report={} csv={}",
            p.display(),
            report.raw_samples_path.as_deref().unwrap_or("-")
        );
    }
    out
}

fn write_delivery_probe_summary(out: &mut String, prefix: &str, dp: &StreamingDeliveryProbeReport) {
    let cov = dp
        .coverage_recovery_ms
        .map_or_else(|| "UNRECOVERED".to_owned(), |v| format!("{v:.2}ms"));
    let settle = dp
        .global_settle_ms
        .map_or_else(|| "UNSETTLED".to_owned(), |v| format!("{v:.2}ms"));
    let jitter_info = dp.boundary_crossings.map_or_else(String::new, |c| {
        format!(
            " | crossings={} excursion={:.3}m boundary_z={:.1}m",
            c,
            dp.max_excursion_m.unwrap_or(0.0),
            dp.root_boundary_z_m.unwrap_or(0.0)
        )
    });
    let _ = writeln!(
        out,
        "{prefix}_delivery : cov_recovery={} (ok={}) | global_settle={} (ok={}) | lru_restores={}{}",
        cov,
        dp.coverage_recovered,
        settle,
        dp.global_settled,
        dp.gpu_lru_restores_during_move,
        jitter_info,
    );
}

fn write_phase_line(out: &mut String, name: &str, phase: &PhaseMetrics) {
    let ft = phase.frame_time_ms.as_ref().map_or_else(
        || "MISSING".to_owned(),
        |s| {
            format!(
                "p50={:.3} p95={:.3} p99={:.3} max={:.3}ms",
                s.p50_ms, s.p95_ms, s.p99_ms, s.max_ms
            )
        },
    );
    let gpu = phase.gpu_pass_ms.main_opaque_pass.as_ref().map_or_else(
        || {
            format!(
                "MISSING({})",
                phase.gpu_pass_ms.missing_reason.unwrap_or("unknown")
            )
        },
        |s| {
            let depth = phase
                .gpu_pass_ms
                .depth_prepass
                .as_ref()
                .map_or_else(|| "-".to_owned(), |d| format!("{:.3}", d.p50_ms));
            let shadow = phase
                .gpu_pass_ms
                .shadow_pass
                .as_ref()
                .map_or_else(|| "-".to_owned(), |d| format!("{:.3}", d.p50_ms));
            let total = phase
                .gpu_pass_ms
                .gpu_total
                .as_ref()
                .map_or_else(|| "-".to_owned(), |d| format!("{:.3}", d.p50_ms));
            format!(
                "opaque={:.3}/{:.3}ms(n={}) depth={} shadow={} total={}",
                s.p50_ms, s.p95_ms, s.samples, depth, shadow, total
            )
        },
    );
    let _ = writeln!(
        out,
        "{name:<12}: n={} wall={:.1}ms tail={:.1}ms {} gpu=[{}] over={} severe={} inst/un={}/{} batches={}/{}",
        phase.frames,
        phase.wall_ms,
        phase.tail_partial_ms.unwrap_or(0.0),
        ft,
        gpu,
        phase.over_budget_frames,
        phase.severe_long_frames.len(),
        phase.chunks_installed,
        phase.chunks_unloaded,
        phase.main_opaque_batches_max,
        phase.shadow_batches_max,
    );
}

#[inline]
pub(super) fn unix_secs_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}
