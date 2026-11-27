//! 集成客户端与服务端的单格放置/移除端到端无头合同测试。

use std::{
    cmp::Ordering,
    sync::PoisonError,
    thread,
    time::{Duration, Instant},
};

use bevy::prelude::*;
use edit::{EditContent, EditMode, EditShape, Precondition};
use host::ServerExitReason;
use mesh::NaturalMethod;
use render::NaturalView;
use replica::ClientSession;
use space::{ChunkKey, SpaceId, WorldPos};
use voxel::{BlockId, ChunkIndex, Lookup};
use world_state::{CommitPoint, CommitSeq};

use crate::{edit_interaction::EditInteractionState, runtime::GROUP};

use super::{
    headless::APPLICATION_RUN,
    lifecycle_support::{headless_options, lifecycle_options},
};

fn wait_initial_stone(app: &mut App, target_key: ChunkKey, target_index: ChunkIndex) -> BlockId {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        app.update();
        if let Some(session) = app.world().get_resource::<ClientSession>()
            && let Some(replica) = session.replica(GROUP)
            && let Lookup::Known(snapshot) = replica.confirmed().snapshot(target_key)
        {
            assert_eq!(snapshot.data().data().get(target_index).block, BlockId(0));
            return snapshot
                .data()
                .content()
                .block_id("verdantor:stone_cube")
                .expect("基础内容含石块");
        }
        assert!(Instant::now() < deadline, "等待初始确认区域超时");
        thread::sleep(Duration::from_millis(5));
    }
}

fn wait_confirmed_block(
    app: &mut App,
    target_key: ChunkKey,
    target_index: ChunkIndex,
    expected_block: BlockId,
    after: Option<CommitPoint>,
) -> CommitPoint {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        app.update();
        let applied = app
            .world()
            .resource::<EditInteractionState>()
            .last_applied();
        let session = app.world().resource::<ClientSession>();
        let commit_ready = applied.is_some_and(|at| match after {
            Some(prev) => at.compare(prev).is_ok_and(Ordering::is_gt),
            None => at.seq() == CommitSeq::new(1),
        });
        if commit_ready
            && let Some(at) = applied
            && let Some(replica) = session.replica(GROUP)
            && let Some(view_at) = replica.confirmed().at()
            && view_at.compare(at).is_ok_and(Ordering::is_ge)
            && let Lookup::Known(snapshot) = replica.confirmed().snapshot(target_key)
            && snapshot.data().data().get(target_index).block == expected_block
        {
            return at;
        }
        assert!(Instant::now() < deadline, "等待编辑生效与副本采用超时");
        thread::sleep(Duration::from_millis(5));
    }
}

// 客户端通过会话提交单格放置与移除，服务端权威提交并经确认副本反映新旧状态。
#[test]
fn integrated_place_and_remove_block_updates_confirmed_view() {
    let _guard = APPLICATION_RUN
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let options = lifecycle_options(NaturalView::Surface(NaturalMethod::SurfaceNets));
    let (mut app, host, completed) = headless_options(&options);

    let target = WorldPos::new(SpaceId(1), [2, 12, 2]);
    let target_key = ChunkKey::containing(target);
    let target_index = ChunkIndex::containing(target);
    let stone = wait_initial_stone(&mut app, target_key, target_index);

    // 提交放置方块，等待权威回执与确认副本同步采用。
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
        .expect("提交放置命令成功");
    let placed_at = wait_confirmed_block(&mut app, target_key, target_index, stone, None);

    // 同时验证视线网格拾取能命中刚放置的石块并给出相邻空格。
    let frame = app.world().resource::<crate::camera::CameraFrame>().0;
    let session = app.world().resource::<ClientSession>();
    let replica = session.replica(GROUP).expect("主空间副本已存在");
    #[expect(
        clippy::cast_possible_truncation,
        reason = "测试坐标远在 f32 精确范围内"
    )]
    let cell = space::CELL_EDGE_METERS as f32;
    let hit = crate::edit_interaction::pick_voxel(
        frame,
        Vec3::new(0.5 * cell, 12.5 * cell, 2.5 * cell),
        Dir3::X,
        |key| replica.confirmed().snapshot(key),
        12.0,
    )
    .expect("视线拾取应命中刚放置的石块");
    assert_eq!(hit.hit, target);
    assert!(hit.has_block);
    assert_eq!(hit.place, Some(WorldPos::new(SpaceId(1), [1, 12, 2])));

    // 再提交移除方块，确认副本恢复为空方块列。
    app.world_mut()
        .resource_mut::<ClientSession>()
        .submit_edit(
            EditShape::Voxel(target),
            EditMode::Remove(voxel::ColumnKind::Block),
            Precondition::None,
        )
        .expect("提交移除命令成功");
    wait_confirmed_block(
        &mut app,
        target_key,
        target_index,
        BlockId(0),
        Some(placed_at),
    );

    drop(app);
    let report = completed.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(report.fault.is_none(), "{:?}", report.fault);
    let shutdown = report.display_shutdown.unwrap();
    assert!(shutdown.wait().unwrap().fault.is_none());
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}

// 使用 --world 持久化目录时，放置的方块等待已保存水位并退出，重开同目录后方块与水位保持。
#[test]
fn persistent_world_preserves_placed_block_across_client_restarts() {
    let _guard = APPLICATION_RUN
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let save_dir = tempfile::tempdir().unwrap();
    let mut options = lifecycle_options(NaturalView::Surface(NaturalMethod::SurfaceNets));
    options.world = Some(save_dir.path().to_path_buf());

    let target = WorldPos::new(SpaceId(1), [2, 12, 2]);
    let target_key = ChunkKey::containing(target);
    let target_index = ChunkIndex::containing(target);

    // 首次进入：放置石块并等待客户端收到覆盖该提交的耐久水位。
    let (mut app, host, completed) = headless_options(&options);
    let stone = wait_initial_stone(&mut app, target_key, target_index);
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
        .expect("提交放置命令成功");
    let placed_at = wait_confirmed_block(&mut app, target_key, target_index, stone, None);

    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        app.update();
        let saved = app
            .world()
            .resource::<ClientSession>()
            .is_commit_saved(placed_at);
        let suffix = app
            .world()
            .resource::<EditInteractionState>()
            .title_suffix(true);
        if saved
            && suffix
                .as_deref()
                .is_some_and(|text| text.contains("已保存"))
        {
            break;
        }
        assert!(Instant::now() < deadline, "等待已保存水位回传客户端超时");
        thread::sleep(Duration::from_millis(5));
    }

    drop(app);
    let report = completed.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(report.fault.is_none(), "{:?}", report.fault);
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
        ServerExitReason::Stopped
    ));

    // 重开同一目录：确认石块已从磁盘恢复且会话已收到继承的初始耐久水位。
    let (mut app2, host2, completed2) = headless_options(&options);
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        app2.update();
        if let Some(session) = app2.world().get_resource::<ClientSession>()
            && let Some(replica) = session.replica(GROUP)
            && let Lookup::Known(snapshot) = replica.confirmed().snapshot(target_key)
            && let Some(watermark) = session.saved_watermark()
        {
            assert_eq!(snapshot.data().data().get(target_index).block, stone);
            assert_eq!(snapshot.changed_at().seq(), CommitSeq::new(1));
            assert_eq!(watermark.point().seq(), CommitSeq::new(1));
            break;
        }
        assert!(Instant::now() < deadline, "重开存档后等待恢复确认区域超时");
        thread::sleep(Duration::from_millis(5));
    }

    drop(app2);
    let report2 = completed2.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(report2.fault.is_none(), "{:?}", report2.fault);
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
        ServerExitReason::Stopped
    ));
}
