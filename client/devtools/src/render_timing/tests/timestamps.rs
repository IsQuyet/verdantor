use bevy::app::AppExit;

use super::fixture::{
    Fixture, REQUIRED_SAMPLES, assert_measured_sources, measured_after, spawn_camera,
};
use crate::{
    clock::DiagnosticsControl,
    model::{FrameId, Reading, Telemetry, Unavailable},
};

// 真实离屏 GPU 验证双作用域回读、来源帧对应及采样暂停、恢复和关闭。
#[test]
#[ignore = "需要真实 GPU，显式离屏执行，不创建窗口，不覆盖设备重建或 MapFailed"]
fn offscreen_timestamp_round_trip_and_control_lifecycle() {
    let mut fixture = Fixture::new();
    fixture.until("双范围 GPU timestamp 回读", |app| {
        measured_after(app, None) >= REQUIRED_SAMPLES
    });
    assert_measured_sources(&fixture.app);
    fixture.capture_image(fixture.target.clone());
    verify_dual_camera_sampling(&mut fixture);
    let (after_disabled, disabled_ids) = suspend_sampling_and_verify_sources(&mut fixture);
    resume_sampling_and_verify_sources(&mut fixture, after_disabled, &disabled_ids);
    verify_pending_shutdown(&mut fixture);
}

fn verify_dual_camera_sampling(fixture: &mut Fixture) {
    // 两个真实相机各自执行子 Schedule，根图仍然每次 App 更新只采一组 query。
    let second_target = spawn_camera(&mut fixture.app, 1);
    fixture.drain();
    let attempted_before = fixture
        .app
        .world()
        .resource::<Telemetry>()
        .gpu_sampling
        .attempted;
    for _ in 0..8 {
        fixture.step();
    }
    fixture.drain();
    assert_eq!(
        fixture
            .app
            .world()
            .resource::<Telemetry>()
            .gpu_sampling
            .attempted
            - attempted_before,
        8
    );
    fixture.capture_image(second_target);
}

fn suspend_sampling_and_verify_sources(fixture: &mut Fixture) -> (FrameId, Vec<FrameId>) {
    let before_disabled = fixture.source();
    fixture
        .app
        .world_mut()
        .resource_mut::<DiagnosticsControl>()
        .workspace_requested = false;
    let mut disabled_ids = Vec::new();
    for _ in 0..6 {
        fixture.step();
        disabled_ids.push(fixture.source());
    }
    fixture.drain();
    let after_disabled = fixture.source();
    {
        let telemetry = fixture.app.world().resource::<Telemetry>();
        for id in &disabled_ids {
            let frame = telemetry.gpu.iter().find(|frame| frame.id == *id).unwrap();
            assert!(frame.id.0 > before_disabled.0);
            assert!(matches!(
                frame.draw_commands,
                Reading::Unavailable(Unavailable::Disabled)
            ));
            assert!(matches!(
                frame.render_graph,
                Reading::Unavailable(Unavailable::Disabled)
            ));
        }
    }

    (after_disabled, disabled_ids)
}

fn resume_sampling_and_verify_sources(
    fixture: &mut Fixture,
    after_disabled: FrameId,
    disabled_ids: &[FrameId],
) {
    fixture
        .app
        .world_mut()
        .resource_mut::<DiagnosticsControl>()
        .workspace_requested = true;
    fixture.until("重新开启后的新源帧 timestamp", |app| {
        measured_after(app, Some(after_disabled)) >= REQUIRED_SAMPLES
    });
    fixture.drain();
    assert_measured_sources(&fixture.app);
    {
        let telemetry = fixture.app.world().resource::<Telemetry>();
        for id in disabled_ids {
            let frame = telemetry.gpu.iter().find(|frame| frame.id == *id).unwrap();
            assert!(matches!(
                frame.draw_commands,
                Reading::Unavailable(Unavailable::Disabled)
            ));
            assert!(
                matches!(
                    frame.render_graph,
                    Reading::Unavailable(Unavailable::Disabled)
                ),
                "旧回读不能在重新开启后被安装到禁用期间的源帧"
            );
        }
    }
}

fn verify_pending_shutdown(fixture: &mut Fixture) {
    // 实际提交之后、下一次生产 poll 之前关闭，此时 callback 即使已完成也尚未被消费。
    let pending: Vec<_> = fixture
        .app
        .world()
        .resource::<Telemetry>()
        .gpu
        .iter()
        .filter(|frame| {
            matches!(
                frame.render_graph,
                Reading::Unavailable(Unavailable::Pending)
            )
        })
        .map(|frame| (frame.id, frame.render_frame, frame.device_epoch))
        .collect();
    assert!(
        !pending.is_empty(),
        "退出验收前必须存在真实已提交、尚未消费的采样"
    );
    let failed_before = fixture
        .app
        .world()
        .resource::<Telemetry>()
        .gpu_sampling
        .failed;
    let pending_count = u64::try_from(pending.len()).unwrap();
    assert!(
        fixture
            .app
            .world_mut()
            .write_message(AppExit::Success)
            .is_some()
    );
    fixture.step();
    fixture.drain();
    let telemetry = fixture.app.world().resource::<Telemetry>();
    assert_eq!(telemetry.gpu_sampling.pending, 0);
    assert!(telemetry.gpu_sampling.failed >= failed_before.saturating_add(pending_count));
    for (source, render_frame, epoch) in pending {
        let frame = telemetry
            .gpu
            .iter()
            .find(|frame| frame.id == source)
            .unwrap();
        assert_eq!(
            (frame.render_frame, frame.device_epoch),
            (render_frame, epoch)
        );
        assert!(matches!(
            frame.draw_commands,
            Reading::Unavailable(Unavailable::PendingAtShutdown)
        ));
        assert!(matches!(
            frame.render_graph,
            Reading::Unavailable(Unavailable::PendingAtShutdown)
        ));
    }
}
