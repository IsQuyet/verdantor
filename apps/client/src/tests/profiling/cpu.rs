use std::{
    thread,
    time::{Duration, Instant},
};

use bevy::prelude::*;
use host::ServerExitReason;
use render::NaturalScene;
use terrain_display::{NaturalDisplay, NaturalView};

use super::super::headless::{APPLICATION_RUN, headless_integrated, settled_memory_inventory};
use crate::{config::Options, runtime::ClientRuntime, startup::start};

// 默认128m真实流水必须完整采用当前来源并退出所有领域；无头场景只证明CPU能力。
#[test]
#[ignore = "由 cargo profile 独立进程执行128m真实流水采集"]
fn cpu_128m_pipeline() {
    let _application = APPLICATION_RUN.lock().unwrap();
    let options = Options::parse([]).unwrap().unwrap();
    assert_eq!(
        options.view_distance,
        crate::config::ViewDistance::new(128.0).unwrap()
    );
    assert_eq!(options.mesher, NaturalView::default());
    let (app, capture) = crate::profiling::initialize(&options).unwrap();
    let (_, integrated) = start(&options).unwrap();
    let (mut app, host, completed) = headless_integrated(app, &options, integrated);
    let started = Instant::now();
    let deadline = started + Duration::from_mins(5);
    let result = loop {
        {
            let _frame =
                tracing::info_span!(target: "verdantor::profiling", "app.cpu.frame").entered();
            app.update();
        }
        if let Some(inventory) = settled_memory_inventory(&app) {
            let runtime = app.world().resource::<ClientRuntime>();
            let session = app.world().resource::<replica::ClientSession>();
            let scene = app.world().resource::<NaturalScene>();
            let flow = runtime.flow_snapshot(session, Some(scene)).unwrap();
            tracing::info!(target: "verdantor::profiling", message = "profiling.cpu.complete", center = ?flow.center,
                input_chunks = inventory.confirmed_chunks, display_records = inventory.records,
                nonempty_groups = inventory.nonempty, vertices = inventory.vertices,
                indices = inventory.indices, display_logical_bytes = inventory.cached_bytes,
                scene_plan_bytes = inventory.cpu_asset_plan_bytes,
                elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0,
                render_device = false);
            break Ok(());
        }
        if app.should_exit().is_some() || Instant::now() >= deadline {
            break Err(format!(
                "CPU流水未完整收敛：display={:?} scene={:?}",
                app.world()
                    .resource::<ClientRuntime>()
                    .display()
                    .map(NaturalDisplay::stats),
                app.world().resource::<NaturalScene>().stats()
            ));
        }
        thread::sleep(Duration::from_millis(1));
    };
    // 失败同样沿真实关闭路径排空，最后标记位于两端任务退出之后。
    host.request_stop();
    drop(app);
    let mut failures: Vec<_> = result.err().into_iter().collect();
    match completed.recv_timeout(Duration::from_secs(10)) {
        Ok(report) => {
            if let Some(fault) = report.fault {
                failures.push(fault);
            }
            match report
                .display_shutdown
                .map(terrain_display::DisplayShutdown::wait)
            {
                Some(Ok(end)) => {
                    if let Some(fault) = end.fault {
                        failures.push(format!("显示任务域关闭失败：{fault}"));
                    }
                }
                Some(Err(_)) => failures.push("池内等待被拒绝".to_owned()),
                None => failures.push("CPU 流水结束时未移交活动显示任务域".to_owned()),
            }
        }
        Err(error) => failures.push(format!("显示关闭凭证未到达：{error}")),
    }
    match host.shutdown().wait() {
        Ok(report) => {
            if let ServerExitReason::Failed(fault) = report.reason {
                failures.push(format!("宿主关闭失败：{fault}"));
            }
        }
        Err(_) => failures.push("宿主关闭等待被拒绝".to_owned()),
    }
    capture.finish(failures.is_empty());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
