//! 持久化客户端窗口关闭、F8 重开与保存故障排空的端到端无头回归。

use std::{
    sync::{
        Arc, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use bevy::{
    prelude::*,
    window::{PrimaryWindow, WindowCloseRequested},
};
use edit::{EditContent, EditMode, EditShape, Precondition};
use mesh::NaturalMethod;
use render::NaturalView;
use replica::ClientSession;
use space::{ChunkKey, SpaceId, WorldPos};
use storage::{SaveProbe, SaveProbePoint, StorageError};
use voxel::{BlockId, ChunkIndex, Lookup};
use world_state::{CommitPoint, CommitSeq};

use crate::{
    application::finish_shutdown,
    edit_interaction::EditInteractionState,
    retirement::RetirementWorker,
    runtime::GROUP,
    startup::start_with_save_probe,
    world_owner::WorldOwner,
    world_switch::{self, RestartConfirmed, WorldScene, WorldSwitch},
};

use super::{
    headless::{APPLICATION_RUN, headless_integrated},
    lifecycle_support::lifecycle_options,
};

struct FailProbe {
    once: bool,
    armed: AtomicBool,
}

impl SaveProbe for FailProbe {
    fn at(&self, event: SaveProbePoint, _through: CommitPoint) -> Result<(), StorageError> {
        if event == SaveProbePoint::BeforeCommit {
            let trigger = if self.once {
                self.armed.swap(false, Ordering::AcqRel)
            } else {
                self.armed.load(Ordering::Acquire)
            };
            if trigger {
                return Err(StorageError::Io(std::io::Error::other("模拟磁盘满")));
            }
        }
        Ok(())
    }
}

fn wait_until(app: &mut App, msg: &str, mut predicate: impl FnMut(&App) -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !predicate(app) {
        app.update();
        assert!(Instant::now() < deadline, "{msg}");
        thread::sleep(Duration::from_millis(5));
    }
}

fn setup_persistent_app(
    save_dir: &std::path::Path,
    probe: &Arc<dyn SaveProbe>,
) -> (
    App,
    WorldOwner,
    std::sync::mpsc::Receiver<crate::runtime::ShutdownReport>,
    Entity,
) {
    let mut options = lifecycle_options(NaturalView::Surface(NaturalMethod::SurfaceNets));
    options.world = Some(save_dir.to_path_buf());
    let (factory, integrated) = start_with_save_probe(&options, probe).unwrap();
    let (mut app, host, completed) = headless_integrated(App::new(), &options, integrated);
    let worker = RetirementWorker::start().unwrap();
    let owner = WorldOwner::new(host, factory, worker);
    world_switch::install(&mut app, owner.clone(), WorldScene::new(&options).unwrap());
    let window = app
        .world_mut()
        .query_filtered::<Entity, With<PrimaryWindow>>()
        .single(app.world())
        .unwrap();
    (app, owner, completed, window)
}

fn wait_stone_and_place(app: &mut App, target: WorldPos) -> BlockId {
    let key = ChunkKey::containing(target);
    let mut stone = BlockId(0);
    wait_until(app, "等待初始确认区域超时", |app| {
        if let Some(session) = app.world().get_resource::<ClientSession>()
            && let Some(replica) = session.replica(GROUP)
            && let Lookup::Known(snapshot) = replica.confirmed().snapshot(key)
        {
            stone = snapshot
                .data()
                .content()
                .block_id("verdantor:stone_cube")
                .unwrap();
            return true;
        }
        false
    });
    app.world_mut()
        .resource_mut::<ClientSession>()
        .submit_edit(
            EditShape::Voxel(target),
            EditMode::Place(EditContent::Block(stone)),
            Precondition::Expect {
                pos: target,
                content: EditContent::Block(BlockId(0)),
            },
        )
        .unwrap();
    wait_until(app, "等待编辑生效回执超时", |app| {
        app.world()
            .resource::<EditInteractionState>()
            .last_applied()
            .is_some_and(|at| at.seq() == CommitSeq::new(1))
    });
    stone
}

// 关闭排空时才首次触发保存故障：窗口关闭与 F8 均不得丢弃世界，按 F9 原批重试成功后无损退出并重开恢复。
#[test]
fn window_close_catches_first_fault_during_drain_and_recovers_via_f9() {
    let _guard = APPLICATION_RUN
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let dir = tempfile::tempdir().unwrap();
    let probe: Arc<dyn SaveProbe> = Arc::new(FailProbe {
        once: true,
        armed: AtomicBool::new(true),
    });
    let (mut app, owner, completed, window) = setup_persistent_app(dir.path(), &probe);
    let target = WorldPos::new(SpaceId(1), [2, 12, 2]);
    let stone = wait_stone_and_place(&mut app, target);

    // 紧接编辑生效后立刻发起主窗口关闭，迫使保存故障在关闭排空期首次暴露。
    app.world_mut()
        .write_message(WindowCloseRequested { window })
        .unwrap();
    wait_until(
        &mut app,
        "等待排空捕获首次保存故障并退回在位状态超时",
        |app| {
            matches!(app.world().resource::<WorldSwitch>(), WorldSwitch::Active)
                && app
                    .world()
                    .resource::<EditInteractionState>()
                    .title_suffix(true)
                    .is_some_and(|text| text.contains("再次 Esc 或关闭窗口强制放弃退出"))
        },
    );
    assert!(app.should_exit().is_none());

    // 故障期间 F8 重开同样被拦下且不丢弃宿主。
    app.world_mut().write_message(RestartConfirmed).unwrap();
    app.update();
    assert!(matches!(
        app.world().resource::<WorldSwitch>(),
        WorldSwitch::Active
    ));
    assert!(app.should_exit().is_none());

    // 按 F9 原地重试保存，等待故障清除且提交 #1 耐久落盘。
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::F9);
    app.update();
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .reset(KeyCode::F9);
    wait_until(&mut app, "等待 F9 原批重试落盘超时", |_| {
        owner
            .storage_status()
            .is_some_and(|s| s.fault.is_none() && s.saved.point().seq() == CommitSeq::new(1))
    });

    // 再次请求窗口关闭：排空确认已落盘后正常退出。
    app.world_mut()
        .write_message(WindowCloseRequested { window })
        .unwrap();
    wait_until(&mut app, "等待无损关闭退出超时", |app| {
        app.should_exit() == Some(AppExit::Success)
    });
    drop(app);
    assert!(finish_shutdown(owner, &completed).is_ok());

    // 重新打开同一存档，验证被 F9 救回的编辑完好持久在盘上。
    let mut options = lifecycle_options(NaturalView::Surface(NaturalMethod::SurfaceNets));
    options.world = Some(dir.path().to_path_buf());
    let (mut app2, host2, completed2) = super::lifecycle_support::headless_options(&options);
    let key = ChunkKey::containing(target);
    let index = ChunkIndex::containing(target);
    wait_until(&mut app2, "等待重开存档恢复石块超时", |app| {
        app.world()
            .get_resource::<ClientSession>()
            .and_then(|session| session.replica(GROUP))
            .is_some_and(|replica| {
                matches!(
                    replica.confirmed().snapshot(key),
                    Lookup::Known(snap) if snap.data().data().get(index).block == stone
                )
            })
    });
    drop(app2);
    let report2 = completed2.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(report2.fault.is_none());
    assert!(
        report2
            .display_shutdown
            .unwrap()
            .wait()
            .unwrap()
            .fault
            .is_none()
    );
    assert!(matches!(
        host2.shutdown().wait().unwrap().reason,
        host::ServerExitReason::Stopped
    ));
}

// 已有保存故障时，首次窗口关闭只武装确认而不退出，第二次窗口关闭才明确确认放弃并退出。
#[test]
fn window_close_requires_second_confirmation_on_existing_save_fault() {
    let _guard = APPLICATION_RUN
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let dir = tempfile::tempdir().unwrap();
    let probe: Arc<dyn SaveProbe> = Arc::new(FailProbe {
        once: false,
        armed: AtomicBool::new(true),
    });
    let (mut app, owner, completed, window) = setup_persistent_app(dir.path(), &probe);
    let target = WorldPos::new(SpaceId(1), [2, 12, 2]);
    let _ = wait_stone_and_place(&mut app, target);

    wait_until(
        &mut app,
        "等待关闭前已有保存故障暴露超时",
        |_| owner.storage_status().is_some_and(|s| s.fault.is_some()),
    );

    // 首次点击关闭窗口：不得直接退出，必须停在当前世界并武装二次确认。
    app.world_mut()
        .write_message(WindowCloseRequested { window })
        .unwrap();
    app.update();
    assert!(app.should_exit().is_none());
    // 下一帧无新点击也不得因消息缓冲残留而自动触发第二次关闭。
    app.update();
    assert!(app.should_exit().is_none());
    assert!(
        app.world()
            .resource::<EditInteractionState>()
            .title_suffix(true)
            .is_some_and(|text| text.contains("再次 Esc 或关闭窗口强制放弃退出"))
    );

    // 第二次显式点击关闭窗口：用户确认放弃未保存批次后退出。
    app.world_mut()
        .write_message(WindowCloseRequested { window })
        .unwrap();
    app.update();
    assert_eq!(app.should_exit(), Some(AppExit::Success));
    drop(app);
    // 显式放弃退出时底层 shutdown 仍可能回报原保存故障，此处只验证线程与资源完整收敛。
    let _ = finish_shutdown(owner, &completed);
}
