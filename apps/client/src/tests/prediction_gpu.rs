//! 用真实离屏 GPU 验证预测显示的确认交接与世界退役。

use std::sync::Arc;

use bevy::{input::keyboard::Key, prelude::*, window::PrimaryWindow};
use render::{NaturalChunk, NaturalScene, ShadingMode};
use replica::{ClientSession, ClientSet, PresentationView};
use space::ChunkKey;
use terrain_display::{DisplayRecord, NaturalView};
use voxel::Lookup;

use super::{
    headless::APPLICATION_RUN,
    input_events::{press_right, tap},
    lifecycle_support::{await_mode, await_position, lifecycle_options},
    smooth_edit::{aim_at_seam, presentation},
    world_switch_gpu::{FramePixels, RestartGpu, mesh_is_uploaded},
};
use crate::{runtime::ClientRuntime, world_switch::WorldSwitch};

#[derive(Resource, Default)]
struct HoldReceive(bool);

fn receiving(hold: Res<HoldReceive>) -> bool {
    !hold.into_inner().0
}

fn hold_receive(app: &mut App, hold: bool) {
    app.world_mut().resource_mut::<HoldReceive>().0 = hold;
}

fn scene_meshes(app: &App, keys: [ChunkKey; 2]) -> [Option<AssetId<Mesh>>; 2] {
    let world = app.world();
    let mut query = world
        .try_query::<(&NaturalChunk, &Mesh3d, &InheritedVisibility)>()
        .unwrap();
    let mut meshes = [None; 2];
    for (chunk, mesh, visible) in query.iter(world) {
        if let Some(index) = keys.iter().position(|key| *key == chunk.0)
            && visible.get()
        {
            assert!(meshes[index].replace(mesh.0.id()).is_none());
        }
    }
    meshes
}

fn displayed(app: &App, key: ChunkKey) -> &DisplayRecord {
    let display = app.world().resource::<ClientRuntime>().display().unwrap();
    let Lookup::Known(record) = display.displayed(key) else {
        panic!("测试区块缺少显示记录：{key:?}");
    };
    record
}

struct VisiblePrediction {
    gpu: RestartGpu,
    keys: [ChunkKey; 2],
    meshes: [AssetId<Mesh>; 2],
    view: PresentationView,
    pixels: FramePixels,
}

impl VisiblePrediction {
    fn fill() -> Self {
        // 临时世界的 Enter 立即开始退役，便于把旧连接的接收门关到会话移除为止。
        let mut options = lifecycle_options(NaturalView::default());
        options.shading = ShadingMode::Geometry;
        let mut gpu = RestartGpu::with_options(&options);
        gpu.app
            .init_resource::<HoldReceive>()
            .configure_sets(Update, ClientSet::Receive.run_if(receiving));
        gpu.app
            .world_mut()
            .spawn((Window::default(), PrimaryWindow));
        await_position(&mut gpu.app, [0; 3]);
        let anchor = aim_at_seam(&mut gpu.app);
        let other = anchor.checked_offset([1, 2, 0]).unwrap();
        let keys = [ChunkKey::containing(anchor), ChunkKey::containing(other)];
        assert_ne!(keys[0], keys[1]);
        await_mode(&mut gpu.app, options.mesher);
        let baseline = gpu.capture_when("编辑前离屏画面", |_, pixels| pixels.nonblack > 50);
        assert_eq!(
            gpu.capture_when("固定视角重复回读基线", |_, _| true),
            baseline
        );
        let baseline_meshes = scene_meshes(&gpu.app, keys).map(Option::unwrap);
        let before = presentation(gpu.app.world()).unwrap();
        let at = before.confirmed().at().unwrap();

        tap(&mut gpu.app, KeyCode::Digit2, Key::Character("2".into()));
        hold_receive(&mut gpu.app, true);
        press_right(&mut gpu.app);
        let view = presentation(gpu.app.world()).unwrap();
        assert_eq!(view.confirmed().at(), Some(at));
        assert!(keys.into_iter().all(|key| view.predicts(key)));
        await_mode(&mut gpu.app, options.mesher);
        let meshes = scene_meshes(&gpu.app, keys).map(Option::unwrap);
        for ((key, mesh), old) in keys.into_iter().zip(meshes).zip(baseline_meshes) {
            assert_ne!(mesh, old, "{key:?} 未上传新的预测网格");
            assert!(mesh_is_uploaded(&gpu.app, mesh));
            assert!(
                displayed(&gpu.app, key)
                    .sources()
                    .matches_payload(|source| view.snapshot(source))
            );
        }
        let assert_unconfirmed = |app: &App| {
            let current = presentation(app.world()).unwrap();
            assert!(Arc::ptr_eq(current.confirmed(), before.confirmed()));
            assert_eq!(current.confirmed().at(), Some(at));
            assert!(keys.into_iter().all(|key| current.predicts(key)));
        };
        let pixels = gpu.capture_checked("接收暂停时的预测画面", assert_unconfirmed, |_, _| true);
        assert!(pixels.nonblack > 50);
        assert_ne!(pixels.digest, baseline.digest);
        assert_eq!(
            gpu.capture_checked("确认前重读稳定预测", assert_unconfirmed, |_, _| {
                true
            }),
            pixels
        );
        assert_eq!(scene_meshes(&gpu.app, keys), meshes.map(Some));
        eprintln!("确认仍在 {at:?}：基线 {baseline:?}；预测 {pixels:?}；网格 {meshes:?}");
        Self {
            gpu,
            keys,
            meshes,
            view,
            pixels,
        }
    }
}

// 跨接缝平滑预测先于确认上屏，等价确认的每次调度保留实体网格及跨交接读回像素。
#[test]
#[ignore = "需要实际 GPU，单独运行离屏预测确认验收"]
fn exact_smooth_prediction_keeps_meshes_and_pixels_through_confirmation() {
    let _application = APPLICATION_RUN.lock().unwrap();
    let VisiblePrediction {
        mut gpu,
        keys,
        meshes,
        view: predicted,
        pixels,
    } = VisiblePrediction::fill();
    let at = predicted.confirmed().at().unwrap();
    let sources = keys.map(|key| displayed(&gpu.app, key).sources().clone());
    let mut checks = 0;
    let mut assert_meshes = |app: &App| {
        assert_eq!(scene_meshes(app, keys), meshes.map(Some));
        assert!(meshes.into_iter().all(|mesh| mesh_is_uploaded(app, mesh)));
        checks += 1;
    };
    hold_receive(&mut gpu.app, false);
    gpu.capture_checked("等价确认交接", &mut assert_meshes, |app, image| {
        assert_eq!(image, &pixels, "确认交接期间回读不连续");
        let view = presentation(app.world()).unwrap();
        view.confirmed()
            .at()
            .is_some_and(|current| current.compare(at).is_ok_and(std::cmp::Ordering::is_gt))
            && keys.into_iter().all(|key| !view.predicts(key))
    });
    let confirmed = presentation(gpu.app.world()).unwrap();
    assert!(
        sources
            .iter()
            .any(|source| !source.matches_payload(|key| confirmed.snapshot(key))),
        "夹具必须经过混合 Brick 的独立分配，不能只覆盖共享引用快路径"
    );
    for key in keys {
        let (Lookup::Known(local), Lookup::Known(authoritative)) =
            (predicted.snapshot(key), confirmed.snapshot(key))
        else {
            panic!("预测与确认都应包含测试区块：{key:?}");
        };
        assert_eq!(
            local
                .data()
                .data()
                .differing_bricks_in(authoritative.data().data(), [u64::MAX; 3]),
            [0; 3],
            "测试要求逐样本一致的准确预测：{key:?}"
        );
        assert!(
            displayed(&gpu.app, key)
                .sources()
                .matches_payload(|source| confirmed.snapshot(source)),
            "显示来源应已绑定到确认快照：{key:?}"
        );
    }
    // 显式再发一次请求，确保样本来自确认后的帧，而非尚在途的交接前回读。
    assert_eq!(
        gpu.capture_checked("确认后的稳定画面", &mut assert_meshes, |_, _| true),
        pixels
    );
    eprintln!(
        "确认前 {at:?}，确认后 {:?}；逐帧检查 {checks} 次，网格 {meshes:?} 与像素 {pixels:?} 保持",
        confirmed.confirmed().at().unwrap()
    );
    gpu.resume_retirement();
    gpu.shutdown();
}

// F8 等待正式确认时预测仍在屏幕；Enter 隐藏并退役旧预测网格后恢复新世界画面。
#[test]
#[ignore = "需要实际 GPU，单独运行离屏预测资产退役验收"]
fn f8_restart_retires_uploaded_prediction_meshes_before_replacement_draws() {
    let _application = APPLICATION_RUN.lock().unwrap();
    let VisiblePrediction {
        mut gpu,
        keys,
        meshes,
        view,
        pixels,
    } = VisiblePrediction::fill();
    let at = view.confirmed().at().unwrap();
    let old = at.run();
    tap(&mut gpu.app, KeyCode::F8, Key::F8);
    assert!(matches!(
        gpu.app.world().resource::<WorldSwitch>(),
        WorldSwitch::Confirming
    ));
    let still_predicted = presentation(gpu.app.world()).unwrap();
    assert_eq!(still_predicted.confirmed().at(), Some(at));
    assert!(keys.into_iter().all(|key| still_predicted.predicts(key)));
    assert_eq!(scene_meshes(&gpu.app, keys), meshes.map(Some));
    assert!(
        meshes
            .into_iter()
            .all(|mesh| mesh_is_uploaded(&gpu.app, mesh))
    );
    tap(&mut gpu.app, KeyCode::Enter, Key::Enter);
    assert!(!gpu.app.world().contains_resource::<ClientSession>());
    assert!(!gpu.app.world().contains_resource::<NaturalScene>());
    assert_eq!(scene_meshes(&gpu.app, keys), [None; 2]);
    let blank = gpu.capture_when("F8 确认后旧预测画面已隐藏", |_, image| {
        image.nonblack == 0
    });
    assert!(matches!(
        gpu.app.world().resource::<WorldSwitch>(),
        WorldSwitch::Retiring(_)
    ));

    hold_receive(&mut gpu.app, false);
    gpu.resume_retirement();
    let replacement = gpu.capture_checked(
        "新世界画面恢复",
        |app| {
            // 新会话一装入就检查退役，不等待首张非黑画面掩盖过晚的释放。
            if let Some(session) = app.world().get_resource::<ClientSession>() {
                assert_ne!(session.run(), old);
                let assets = app.world().resource::<Assets<Mesh>>();
                for mesh in meshes {
                    assert!(!assets.contains(mesh), "主世界仍持有旧预测网格 {mesh:?}");
                    assert!(
                        !mesh_is_uploaded(app, mesh),
                        "GPU 仍持有旧预测网格 {mesh:?}"
                    );
                }
            }
        },
        |app, image| {
            matches!(app.world().resource::<WorldSwitch>(), WorldSwitch::Active)
                && presentation(app.world())
                    .is_some_and(|view| view.confirmed().at().is_some_and(|at| at.run() != old))
                && image.nonblack > 50
        },
    );
    assert_ne!(replacement.digest, pixels.digest);
    eprintln!(
        "F8 已释放主世界与 GPU 的旧预测网格 {meshes:?}；旧 {pixels:?}；隐藏 {blank:?}；新 {replacement:?}"
    );
    gpu.shutdown();
}
