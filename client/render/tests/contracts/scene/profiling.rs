use std::{
    io::Write,
    sync::{Arc, Mutex},
};

use render::SceneBudget;
use space::Frame;
use terrain_display::NaturalView;
use tracing_subscriber::fmt::format::FmtSpan;

use super::fixtures::{Fixture, SceneFixture, budget, key, upload_bytes};

// scoped 场景诊断保留打包、上传延期、已知空结果、实际安装与退役回收的独立语义。
#[test]
fn scoped_profile_preserves_scene_asset_lifecycle() {
    #[derive(Clone, Default)]
    struct Capture(Arc<Mutex<Vec<u8>>>);
    impl Write for Capture {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    // tracing-core 0.1.36 需合并活跃 dispatcher，避免无订阅线程首次注册时缓存 never。
    let _unscoped_interest = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let capture = Capture::default();
    let writer = capture.clone();
    let subscriber = tracing_subscriber::fmt()
        .without_time()
        .with_ansi(false)
        .with_span_events(FmtSpan::NEW | FmtSpan::CLOSE)
        .with_writer(move || writer.clone())
        .finish();
    let fixture = Fixture::new();
    let input = fixture.view(8, 1, 1);
    let empty = key(0).checked_offset([0, 1, 0]).unwrap();
    let roots = [key(0), key(1), empty];
    let mut display = fixture.display(&input, &roots);
    tracing::subscriber::with_default(subscriber, || {
        let frame = Frame::from(key(0));
        let mut scene = SceneFixture::new(&display, 3);
        let required = upload_bytes(&display, key(0));
        scene
            .advance(
                &display,
                frame,
                SceneBudget {
                    upload_bytes: required,
                    ..budget()
                },
            )
            .unwrap();
        assert!(scene.scene.stats().pending);
        scene.advance(&display, frame, budget()).unwrap();
        assert_eq!(scene.scene.stats().visible_meshes, 2);
        assert_eq!(scene.assets.len(), 2);
        assert!(!scene.scene.stats().pending);
        let mut blocked = SceneFixture::new(&display, 3);
        blocked
            .advance(
                &display,
                frame,
                SceneBudget {
                    upload_bytes: 1,
                    ..budget()
                },
            )
            .unwrap();
        assert_eq!(blocked.scene.stats().blocked, 2);
        assert_eq!(blocked.assets.len(), 0);
        display.set_mode(NaturalView::RawCubes).unwrap();
        let progress = scene
            .advance(
                &display,
                frame,
                SceneBudget {
                    updates: 0,
                    removals: 2,
                    upload_bytes: 0,
                },
            )
            .unwrap();
        assert_eq!(progress.removed, 2);
        assert_eq!(scene.scene.stats().visible_meshes, 0);
        assert_eq!(scene.assets.len(), 0);
    });
    assert!(display.shutdown().wait().unwrap().fault.is_none());
    let text = String::from_utf8(capture.0.lock().unwrap().clone()).unwrap();
    for phase in [
        "render.scene.candidates",
        "render.scene.validate",
        "render.scene.pack",
        "render.scene.install",
        "waiting_upload",
        "installed_empty",
        "render.scene.oversize",
        "render.scene.stale",
        "render.scene.reclaimed",
    ] {
        assert!(text.contains(phase), "缺少 {phase}: {text}");
    }
    let line = text
        .lines()
        .find(|line| line.contains("render.scene.reclaimed"))
        .unwrap();
    assert!(
        line.contains("key=")
            && line.contains("ticket=")
            && line.contains("mode=Surface(SurfaceNets)"),
        "{line}"
    );
}
