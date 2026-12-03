use std::{
    ffi::OsString,
    path::PathBuf,
    thread,
    time::{Duration, Instant},
};

use bevy::prelude::*;
use host::ServerExitReason;
use render::NaturalScene;
use replica::ClientSession;
use terrain_display::NaturalDisplay;

use crate::{
    camera::FlyCamera,
    config::{ContentInput, MESHERS, Options},
    runtime::ClientRuntime,
};

use super::{
    headless::{APPLICATION_RUN, MemoryInventory, settled_memory_inventory},
    lifecycle_support::headless_options,
};

fn await_memory_inventory(app: &mut App) -> Result<MemoryInventory, String> {
    // 独立盘点容许大数据集收敛，不修改已有功能测试的30s期限。
    let deadline = Instant::now() + Duration::from_mins(5);
    loop {
        app.update();
        if let Some(inventory) = settled_memory_inventory(app) {
            return Ok(inventory);
        }
        if app.should_exit().is_some_and(|exit| exit.is_error()) || Instant::now() >= deadline {
            return Err(format!(
                "无头盘点未收敛：display={:?} scene={:?}",
                app.world()
                    .resource::<ClientRuntime>()
                    .display()
                    .map(NaturalDisplay::stats),
                app.world().resource::<NaturalScene>().stats(),
            ));
        }
        thread::sleep(Duration::from_millis(1));
    }
}

fn memory_inventory_json(inventory: &MemoryInventory, elapsed: Duration) -> serde_json::Value {
    let parts = inventory.parts;
    serde_json::json!({
        "kind": "headless_memory_inventory",
        "schema_version": 1,
        "mode": "mc",
        "meters": 128,
        "center": [0, 1, 1],
        "render_device": false,
        "paced_realtime_test": false,
        "scope": "converged reachable CPU payload; not RSS, VRAM or throughput",
        "elapsed_seconds": elapsed.as_secs_f64(),
        "records": inventory.records,
        "nonempty": inventory.nonempty,
        "vertices": inventory.vertices,
        "indices": inventory.indices,
        "cpu_display_total_bytes": inventory.cached_bytes,
        "cpu_scene_asset_plan_bytes_not_vram": inventory.cpu_asset_plan_bytes,
        "gpu_memory": null,
        "parts_bytes": {
            "inline": parts.inline_bytes,
            "natural_vertices": parts.natural_vertices_bytes,
            "natural_indices": parts.natural_indices_bytes,
            "raw_cube_materials": parts.raw_materials_bytes,
            "material_mixtures": parts.material_mixtures_bytes,
            "block_geometry": parts.block_geometry_bytes,
            "source_manifests": parts.sources_bytes,
            "other_structures": parts.structure_bytes,
        },
    })
}

fn sampled_nanoseconds(values: &[u64]) -> serde_json::Value {
    if values.is_empty() {
        return serde_json::Value::Null;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let percentile = |percent: usize| sorted[(sorted.len() * percent).div_ceil(100) - 1];
    serde_json::json!({
        "count": sorted.len(),
        "mean_ns": u64::try_from(sorted.iter().map(|&value| u128::from(value)).sum::<u128>() / sorted.len() as u128).unwrap(),
        "p50_ns": percentile(50), "p95_ns": percentile(95),
        "p99_ns": percentile(99), "max_ns": sorted.last(),
    })
}

// 备选 MC 仍能独立完成固定路线采样并按顺序关闭流水。
#[test]
#[ignore = "显式运行128m MC固定节奏无头采样，成功仅表示测量完成，不表示性能达标"]
fn headless_128m_mc_paced_flow() {
    sample_paced_flow(Some("mc"));
}

// 默认 SN 沿同一轨迹、视距和采样合同完成流水观测。
#[test]
#[ignore = "显式运行128m默认 SN 固定节奏无头采样，成功仅表示测量完成，不表示性能达标"]
fn headless_128m_sn_paced_flow() {
    sample_paced_flow(None);
}

// 固定墙钟时隙，不用 update+sleep(1ms) 冒充实时帧率，也不在超期后突发补帧。
#[expect(
    clippy::too_many_lines,
    reason = "同一应用的四段时隙采样与池外关闭保留在一个测试作用域，避免失败清理顺序分散"
)]
fn sample_paced_flow(mesher: Option<&str>) {
    use devtools::{CpuMetric, Telemetry, WorkTotals, WorkWindow};

    let parameter = |name: &str, default: u64| -> u64 {
        match std::env::var(name) {
            Ok(value) => value
                .parse()
                .unwrap_or_else(|_| panic!("{name} 不是有效正整数")),
            Err(std::env::VarError::NotPresent) => default,
            Err(error) => panic!("{name} 无法读取：{error}"),
        }
    };
    let hz = parameter("VERDANTOR_FLOW_HZ", 60);
    let seconds = parameter("VERDANTOR_FLOW_SECONDS", 10);
    assert!([30, 60].contains(&hz), "VERDANTOR_FLOW_HZ 只接受30或60");
    assert!(
        (1..=120).contains(&seconds),
        "VERDANTOR_FLOW_SECONDS 必须为1..=120"
    );
    let _application = APPLICATION_RUN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let args = ["--view-distance", "128"]
        .into_iter()
        .chain(mesher.into_iter().flat_map(|name| ["--mesher", name]));
    let mut options = Options::parse(args.map(OsString::from)).unwrap().unwrap();
    let mode = MESHERS
        .iter()
        .find(|choice| choice.mode == options.mesher)
        .unwrap()
        .name;
    assert_eq!(mode, mesher.unwrap_or("sn"));
    options.content = ContentInput::Packs(vec![
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../content/verdantor.base"),
    ]);
    let (mut app, host, completed) = headless_options(&options);
    assert!(
        !app.world()
            .contains_resource::<bevy::render::renderer::RenderDevice>()
    );
    assert!(!app.is_plugin_added::<bevy::winit::WinitPlugin>());
    let phase_names = ["cold_start", "stationary_warmup", "moving", "park_catch_up"];
    let mut durations: [Vec<u64>; 4] = std::array::from_fn(|_| Vec::new());
    let mut main_spans: [Vec<u64>; 4] = std::array::from_fn(|_| Vec::new());
    let mut scene_spans: [Vec<u64>; 4] = std::array::from_fn(|_| Vec::new());
    let mut missed = [0_u64; 4];
    let mut overruns = [0_u64; 4];
    let mut first: [Option<(Duration, WorkTotals)>; 4] = std::array::from_fn(|_| None);
    let mut last = first.clone();
    let mut observations = Vec::new();
    let total_slots = 4 * seconds * hz;
    let phase_slots = seconds * hz;
    let total_time = Duration::from_secs(4 * seconds);
    let interval = Duration::from_secs_f64(1.0 / f64::from(u32::try_from(hz).unwrap()));
    let started = Instant::now();
    let mut slot = 0;
    while slot < total_slots {
        let deadline = started + Duration::from_nanos(slot * 1_000_000_000 / hz);
        if let Some(remaining) = deadline.checked_duration_since(Instant::now()) {
            thread::sleep(remaining);
        }
        let at = started.elapsed();
        if at >= total_time {
            break;
        }
        let phase = usize::try_from(at.as_secs() / seconds).unwrap();
        let moving = at
            .saturating_sub(Duration::from_secs(2 * seconds))
            .min(Duration::from_secs(seconds));
        // 与正式默认相机一致的12m/s。位置直接由墙钟决定，掉帧不会偷偷放慢轨迹。
        #[expect(
            clippy::cast_possible_truncation,
            reason = "采样轨迹最多1440m，转f32仅用于正式局部相机坐标"
        )]
        let translation = Vec3::new(12.0 + (moving.as_secs_f64() * 12.0) as f32, 18.0, 26.0);
        app.world_mut()
            .query_filtered::<&mut Transform, With<FlyCamera>>()
            .single_mut(app.world_mut())
            .unwrap()
            .translation = translation;
        let work_started = Instant::now();
        app.update();
        let work_elapsed = work_started.elapsed();
        durations[phase].push(u64::try_from(work_elapsed.as_nanos()).unwrap());
        overruns[phase] += u64::from(work_elapsed > interval);
        let world = app.world();
        let cpu = world.resource::<Telemetry>().cpu.back().unwrap();
        if let Some(span) = cpu.spans[CpuMetric::MainSchedule.index()] {
            main_spans[phase].push(u64::try_from(span.as_nanos()).unwrap());
        }
        if let Some(span) = cpu.spans[CpuMetric::ScenePrepare.index()] {
            scene_spans[phase].push(u64::try_from(span.as_nanos()).unwrap());
        }
        let observation_started = started.elapsed();
        if last[phase].as_ref().is_none_or(|(previous, _)| {
            observation_started.saturating_sub(*previous) >= Duration::from_millis(250)
        }) {
            let flow = world
                .resource::<ClientRuntime>()
                .flow_snapshot(
                    world.resource::<ClientSession>(),
                    Some(world.resource::<NaturalScene>()),
                )
                .unwrap();
            let observation_at = started.elapsed();
            if first[phase].is_none() {
                first[phase] = Some((observation_at, flow.totals.clone()));
            }
            last[phase] = Some((observation_at, flow.totals.clone()));
            // 源帧开始只用于轨迹与阶段，累计计数必须绑定 update 后的实际观测时刻。
            observations.push(serde_json::json!({"observed_at_ns": observation_at.as_nanos(), "frame_started_at_ns": at.as_nanos(), "phase": phase_names[phase], "source_frame": cpu.id, "flow": flow}));
        }
        let future_slot =
            u64::try_from(started.elapsed().as_nanos() * u128::from(hz) / 1_000_000_000 + 1)
                .unwrap();
        let next = future_slot.max(slot + 1).min(total_slots);
        for skipped in slot + 1..next {
            missed[usize::try_from(skipped / phase_slots).unwrap()] += 1;
        }
        slot = next;
    }
    let elapsed = started.elapsed();
    // 不让判定或报告错误跳过正式关闭，等待仍在ECS之外。
    host.request_stop();
    drop(app);
    let report = completed.recv_timeout(Duration::from_secs(5)).unwrap();
    let display_end = report.display_shutdown.unwrap().wait().unwrap();
    let host_end = host.shutdown().wait().unwrap();
    assert!(report.fault.is_none(), "{:?}", report.fault);
    assert!(display_end.fault.is_none());
    assert!(matches!(host_end.reason, ServerExitReason::Stopped));
    let phases: Vec<_> = (0..4)
        .map(|phase| {
            let window = first[phase].as_ref().zip(last[phase].as_ref()).and_then(
                |((before_at, before), (at, now))| {
                    WorkWindow::between(*before_at, before, *at, now)
                },
            );
            serde_json::json!({
                "phase": phase_names[phase], "planned_seconds": seconds,
                "completed_frames": durations[phase].len(), "missed_slots": missed[phase],
                "updates_exceeding_frame_budget": overruns[phase],
                "app_update_wall": sampled_nanoseconds(&durations[phase]),
                "main_schedule_wall": sampled_nanoseconds(&main_spans[phase]),
                "scene_prepare_wall": sampled_nanoseconds(&scene_spans[phase]),
                "work_window": window,
            })
        })
        .collect();
    println!(
        "DEVTOOLS_PACED_FLOW {}",
        serde_json::json!({
            "schema_version": 1, "kind": "paced_headless_flow", "mode": mode, "meters": 128,
            "target_hz": hz, "speed_meters_per_second": 12, "elapsed_seconds": elapsed.as_secs_f64(),
            "render_device": false, "gpu_time": null, "vram": null,
            "scope": "real host/replica/display/CPU scene-asset pipeline; no GPU/present; completion is not a performance pass",
            "phases": phases, "observations": observations,
        })
    );
}

// 真实流水的静态内存账单，不是实时吞吐或 GPU 测量。没有窗口插件和 RenderDevice。
#[test]
#[ignore = "显式运行128m MC无头内存盘点，不属于常规快速回归"]
fn headless_128m_mc_memory_inventory() {
    let _application = APPLICATION_RUN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut options =
        Options::parse(["--view-distance", "128", "--mesher", "mc"].map(OsString::from))
            .unwrap()
            .unwrap();
    options.content = ContentInput::Packs(vec![
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../content/verdantor.base"),
    ]);
    let (mut app, host, completed) = headless_options(&options);
    app.world_mut()
        .query_filtered::<&mut Transform, With<FlyCamera>>()
        .single_mut(app.world_mut())
        .unwrap()
        .translation = Vec3::new(12.0, 18.0, 26.0);
    assert!(
        !app.world()
            .contains_resource::<bevy::render::renderer::RenderDevice>()
    );
    assert!(!app.is_plugin_added::<bevy::winit::WinitPlugin>());
    let started = Instant::now();
    let inventory = await_memory_inventory(&mut app);
    let elapsed = started.elapsed();
    host.request_stop();
    drop(app);
    let report = completed.recv_timeout(Duration::from_secs(5)).unwrap();
    let display_end = report.display_shutdown.unwrap().wait().unwrap();
    let host_end = host.shutdown().wait().unwrap();
    assert!(report.fault.is_none(), "{:?}", report.fault);
    assert!(display_end.fault.is_none());
    assert!(matches!(host_end.reason, ServerExitReason::Stopped));
    let inventory = inventory.unwrap();
    assert_eq!(inventory.records, 4913);
    assert_eq!(inventory.confirmed_chunks, 6859);
    assert_eq!(
        inventory.parts.memory_usage().total_bytes(),
        inventory.cached_bytes
    );
    let json = memory_inventory_json(&inventory, elapsed);
    println!(
        "DEVTOOLS_MEMORY_INVENTORY {}",
        serde_json::to_string(&json).unwrap()
    );
}
