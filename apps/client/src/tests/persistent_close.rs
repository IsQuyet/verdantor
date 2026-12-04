//! 持久化客户端窗口关闭、F8 重开、运行故障退出与保存故障排空的端到端无头回归。

use std::{
    sync::{
        Arc, Condvar, Mutex, PoisonError,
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
use replica::ClientSession;
use space::{ChunkKey, SpaceId, WorldPos};
use storage::{SaveProbe, SaveProbePoint, StorageError};
use terrain_display::NaturalView;
use voxel::{BlockId, ChunkIndex, Lookup};
use world_state::{CommitPoint, CommitSeq};

use crate::{
    application::finish_shutdown,
    edit_interaction::EditInteractionState,
    retirement::RetirementWorker,
    runtime::{ClientRuntime, GROUP},
    startup::start_programmatic,
    world_owner::WorldOwner,
    world_switch::{self, FlushIntent, RestartRequest, WorldScene, WorldSwitch},
};

use super::{
    headless::{APPLICATION_RUN, headless_integrated},
    lifecycle_support::lifecycle_options,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum GatePhase {
    Idle,
    Armed,
    Waiting,
    Released(bool),
}

struct GatedCommitProbe {
    state: Mutex<GatePhase>,
    cv: Condvar,
}

impl GatedCommitProbe {
    fn new(armed: bool) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(if armed {
                GatePhase::Armed
            } else {
                GatePhase::Idle
            }),
            cv: Condvar::new(),
        })
    }

    fn arm(&self) {
        *self.state.lock().unwrap() = GatePhase::Armed;
    }

    fn wait_entered(&self) {
        let (phase, _) = self
            .cv
            .wait_timeout_while(self.state.lock().unwrap(), Duration::from_secs(5), |p| {
                !matches!(*p, GatePhase::Waiting | GatePhase::Released(_))
            })
            .unwrap();
        assert!(
            matches!(*phase, GatePhase::Waiting | GatePhase::Released(_)),
            "等待 BeforeCommit 门闩命中超时"
        );
    }

    fn release(&self, fail: bool) {
        *self.state.lock().unwrap() = GatePhase::Released(fail);
        self.cv.notify_all();
    }
}

impl SaveProbe for GatedCommitProbe {
    fn at(&self, event: SaveProbePoint, _through: CommitPoint) -> Result<(), StorageError> {
        if event != SaveProbePoint::BeforeCommit {
            return Ok(());
        }
        let mut phase = self.state.lock().unwrap();
        if *phase != GatePhase::Armed {
            return Ok(());
        }
        *phase = GatePhase::Waiting;
        self.cv.notify_all();
        let deadline = Instant::now() + Duration::from_secs(15);
        let fail = loop {
            if let GatePhase::Released(fail) = *phase {
                *phase = GatePhase::Idle;
                break fail;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                *phase = GatePhase::Idle;
                return Err(StorageError::Io(std::io::Error::other("测试门闩等待超时")));
            }
            let (next, _) = self.cv.wait_timeout(phase, left).unwrap();
            phase = next;
        };
        if fail {
            Err(StorageError::Io(std::io::Error::other("模拟磁盘满")))
        } else {
            Ok(())
        }
    }
}

struct ReleaseProbeOnDrop(Arc<GatedCommitProbe>);

impl Drop for ReleaseProbeOnDrop {
    fn drop(&mut self) {
        self.0.release(false);
    }
}

struct AlwaysFailProbe(AtomicBool);

impl SaveProbe for AlwaysFailProbe {
    fn at(&self, event: SaveProbePoint, _through: CommitPoint) -> Result<(), StorageError> {
        if event == SaveProbePoint::BeforeCommit && self.0.load(Ordering::Acquire) {
            return Err(StorageError::Io(std::io::Error::other("模拟持久写失败")));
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
    let (factory, integrated) = start_programmatic(&options, Some(probe)).unwrap();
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

fn wait_stone_and_place(app: &mut App, target: WorldPos, expected_seq: u64) -> BlockId {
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
            .is_some_and(|at| at.seq() == CommitSeq::new(expected_seq))
    });
    stone
}

fn press_f9(app: &mut App) {
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::F9);
    app.update();
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .reset(KeyCode::F9);
}

fn assert_reopened_blocks(dir: &std::path::Path, positions: &[WorldPos], stone: BlockId) {
    let mut options = lifecycle_options(NaturalView::Surface(NaturalMethod::SurfaceNets));
    options.world = Some(dir.to_path_buf());
    let (mut app, host, completed) = super::lifecycle_support::headless_options(&options);
    wait_until(&mut app, "等待重开存档恢复石块超时", |app| {
        app.world()
            .get_resource::<ClientSession>()
            .and_then(|session| session.replica(GROUP))
            .is_some_and(|replica| {
                positions.iter().all(|&pos| {
                    matches!(
                        replica.confirmed().snapshot(ChunkKey::containing(pos)),
                        Lookup::Known(snap)
                            if snap.data().data().get(ChunkIndex::containing(pos)).block == stone
                    )
                })
            })
    });
    drop(app);
    let report = completed.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(report.fault.is_none());
    assert!(
        report
            .display_shutdown
            .unwrap()
            .wait()
            .unwrap()
            .fault
            .is_none()
    );
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        host::ServerExitReason::Stopped
    ));
}

// 用门闩探针分别观测窗口关闭进入 Flushing(Exit) 与 F8 进入 Flushing(Restart) 后首次遇故障，
// 均保留宿主与原批，经 F9 原批重试恢复后两笔编辑均无损持久化。
#[test]
fn window_close_and_f8_catch_first_fault_during_drain_and_recover_via_f9() {
    let _guard = APPLICATION_RUN
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let dir = tempfile::tempdir().unwrap();
    let gate = GatedCommitProbe::new(true);
    let probe: Arc<dyn SaveProbe> = gate.clone();
    let (mut app, owner, completed, window) = setup_persistent_app(dir.path(), &probe);
    // 释放守卫在 app 与 owner 之后声明，确保展开时先唤醒探针再关闭宿主。
    let _release = ReleaseProbeOnDrop(Arc::clone(&gate));
    let pos1 = WorldPos::new(SpaceId(1), [2, 12, 2]);
    let pos2 = WorldPos::new(SpaceId(1), [3, 12, 2]);
    let stone = wait_stone_and_place(&mut app, pos1, 1);

    // 1. 窗口关闭先进入 Flushing(Exit)，释放门闩触发首次故障后退回 Active 而不退出。
    app.world_mut()
        .write_message(WindowCloseRequested { window })
        .unwrap();
    app.update();
    assert!(matches!(
        app.world().resource::<WorldSwitch>(),
        WorldSwitch::Flushing(FlushIntent::Exit)
    ));
    gate.wait_entered();
    gate.release(true);
    wait_until(
        &mut app,
        "等待窗口关闭排空捕获首次故障超时",
        |app| {
            matches!(app.world().resource::<WorldSwitch>(), WorldSwitch::Active)
                && owner.storage_status().is_some_and(|s| s.fault.is_some())
        },
    );
    assert!(app.should_exit().is_none());
    press_f9(&mut app);
    wait_until(&mut app, "等待第一笔 F9 重试落盘超时", |_| {
        owner
            .storage_status()
            .is_some_and(|s| s.fault.is_none() && s.saved.point().seq() == CommitSeq::new(1))
    });

    // 2. 重新武装门闩提交第二笔编辑，F8 先进入 Flushing(Restart) 后再放行首次故障。
    gate.arm();
    let _ = wait_stone_and_place(&mut app, pos2, 2);
    app.world_mut()
        .write_message(RestartRequest::Confirm)
        .unwrap();
    app.update();
    assert!(matches!(
        app.world().resource::<WorldSwitch>(),
        WorldSwitch::Flushing(FlushIntent::Restart)
    ));
    gate.wait_entered();
    gate.release(true);
    wait_until(&mut app, "等待 F8 排空捕获首次故障超时", |app| {
        matches!(app.world().resource::<WorldSwitch>(), WorldSwitch::Active)
            && owner.storage_status().is_some_and(|s| s.fault.is_some())
    });
    assert!(app.should_exit().is_none());
    press_f9(&mut app);
    wait_until(&mut app, "等待第二笔 F9 重试落盘超时", |_| {
        owner
            .storage_status()
            .is_some_and(|s| s.fault.is_none() && s.saved.point().seq() == CommitSeq::new(2))
    });

    // 无损退出并重开核对两笔编辑均已持久化。
    app.world_mut()
        .write_message(WindowCloseRequested { window })
        .unwrap();
    wait_until(&mut app, "等待无损关闭退出超时", |app| {
        app.should_exit() == Some(AppExit::Success)
    });
    drop(app);
    assert!(finish_shutdown(owner, &completed).is_ok());
    assert_reopened_blocks(dir.path(), &[pos1, pos2], stone);
}

// 已有保存故障时，首次窗口关闭只武装确认而不退出，第二次窗口关闭才明确确认放弃并退出。
#[test]
fn window_close_requires_second_confirmation_on_existing_save_fault() {
    let _guard = APPLICATION_RUN
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let dir = tempfile::tempdir().unwrap();
    let probe: Arc<dyn SaveProbe> = Arc::new(AlwaysFailProbe(AtomicBool::new(true)));
    let (mut app, owner, completed, window) = setup_persistent_app(dir.path(), &probe);
    let target = WorldPos::new(SpaceId(1), [2, 12, 2]);
    let _ = wait_stone_and_place(&mut app, target, 1);

    wait_until(
        &mut app,
        "等待关闭前已有保存故障暴露超时",
        |_| owner.storage_status().is_some_and(|s| s.fault.is_some()),
    );

    app.world_mut()
        .write_message(WindowCloseRequested { window })
        .unwrap();
    app.update();
    assert!(app.should_exit().is_none());
    app.update();
    assert!(app.should_exit().is_none());
    assert!(
        app.world()
            .resource::<EditInteractionState>()
            .title_suffix(true, &player_controls::Bindings::default())
            .is_some_and(|text| text.contains("再次 Esc 或关闭窗口强制放弃退出"))
    );

    app.world_mut()
        .write_message(WindowCloseRequested { window })
        .unwrap();
    app.update();
    assert_eq!(app.should_exit(), Some(AppExit::Success));
    drop(app);
    let _ = finish_shutdown(owner, &completed);
}

// 客户端运行故障与保存故障同时存在时，不得直接 AppExit::error() 丢弃原批；
// 经 F9 重试落盘后才以错误退出码退出，且重启读回已生效编辑。
#[test]
fn runtime_fault_with_save_fault_waits_for_f9_and_preserves_error_exit() {
    let _guard = APPLICATION_RUN
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let dir = tempfile::tempdir().unwrap();
    let fail = Arc::new(AlwaysFailProbe(AtomicBool::new(true)));
    let probe: Arc<dyn SaveProbe> = fail.clone();
    let (mut app, owner, completed, _window) = setup_persistent_app(dir.path(), &probe);
    let target = WorldPos::new(SpaceId(1), [2, 12, 2]);
    let stone = wait_stone_and_place(&mut app, target, 1);

    wait_until(&mut app, "等待保存故障暴露超时", |_| {
        owner.storage_status().is_some_and(|s| s.fault.is_some())
    });

    // 注入客户端运行故障（例如磁盘满同时导致诊断输出失败），数帧内不得绕过保存保护退出。
    app.world_mut()
        .resource_mut::<ClientRuntime>()
        .fail("模拟客户端诊断输出失败".to_owned());
    for _ in 0..5 {
        app.update();
        assert!(app.should_exit().is_none());
    }

    // 磁盘恢复后按 F9 重试保存：原批落盘后才自动完成排空，并保留 AppExit::error() 错误码。
    fail.0.store(false, Ordering::Release);
    press_f9(&mut app);
    wait_until(
        &mut app,
        "等待 F9 落盘后以错误退出码退出超时",
        |app| app.should_exit() == Some(AppExit::error()),
    );
    drop(app);
    assert!(finish_shutdown(owner, &completed).is_err());
    assert_reopened_blocks(dir.path(), &[target], stone);
}
