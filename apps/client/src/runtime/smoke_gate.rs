use std::time::Instant;

use bevy::{prelude::*, render::view::screenshot::ScreenshotCaptured};
use replica::ClientSession;
use space::{ChunkRange, SpaceError};

use crate::camera::{CameraFrame, FlyCamera};

use super::{
    demand::{approved_range, range_matches_count},
    state::{ClientRuntime, GROUP},
};

pub(super) fn scripted_navigation(
    mut runtime: ResMut<'_, ClientRuntime>,
    mut frame: ResMut<'_, CameraFrame>,
    mut camera: Single<'_, '_, &mut Transform, With<FlyCamera>>,
) {
    if runtime.fault.is_some() {
        return;
    }
    let offset = runtime
        .smoke
        .as_mut()
        .and_then(|smoke| smoke.navigation_step(Instant::now()));
    if let Some(offset) = offset {
        let next = camera.translation + Vec3::from_array(offset);
        match crate::camera::rebase(frame.0, next) {
            Ok((new_frame, translation)) => {
                frame.0 = new_frame;
                camera.translation = translation;
            }
            Err(error) => runtime.fail(format!("冒烟飞行失败：{error}")),
        }
    }
}

pub(super) fn smoke_ready(
    runtime: &mut ClientRuntime,
    session: &ClientSession,
) -> Result<bool, SpaceError> {
    let Some(replica) = session.replica(GROUP) else {
        return Ok(false);
    };
    let Some(approval) = session.interest_approval(GROUP) else {
        return Ok(false);
    };
    let load_radius = u64::from(approval.display_radius())
        .checked_add(u64::from(approval.required_input_halo()))
        .ok_or(SpaceError::CoordinateOverflow)?;
    let input_range = ChunkRange::around(approval.center(), load_radius);
    if !range_matches_count(&input_range, replica.confirmed().len()) {
        return Ok(false);
    }
    let Some(display) = &runtime.world.display else {
        return Ok(false);
    };
    let targets = approved_range(approval);
    let cpu = display.stats();
    if !range_matches_count(&targets, cpu.targets)
        || cpu.meshes != cpu.targets
        || cpu.in_flight != 0
        || cpu.waiting != 0
        || cpu.blocked != 0
    {
        return Ok(false);
    }
    let expected = if let Some(count) = runtime.world.ready_nonempty {
        count
    } else {
        let mut count = 0;
        for key in targets.keys() {
            let voxel::Lookup::Known(record) = display.displayed(key) else {
                return Ok(false);
            };
            if !record
                .sources()
                .matches(|key| replica.confirmed().snapshot(key))
            {
                return Ok(false);
            }
            let natural_empty = match record.mesh().as_ref() {
                terrain_display::DisplayMesh::Surface(surface) => {
                    surface.geometry().indices().is_empty()
                }
                terrain_display::DisplayMesh::RawCubes(raw) => raw.geometry().indices().is_empty(),
            };
            if !natural_empty || !record.blocks().quads().is_empty() {
                count += 1;
            }
        }
        runtime.world.ready_nonempty = Some(count);
        count
    };
    Ok(runtime.world.stats.is_some_and(|scene| {
        scene.visible_meshes == expected
            && scene.meshes == expected
            && scene.retired == 0
            && scene.preparation_idle()
            && scene.blocked == 0
    }))
}

#[expect(clippy::needless_pass_by_value, reason = "Bevy 观察者按值注入 On 参数")]
pub(super) fn verify_capture(
    captured: On<'_, '_, ScreenshotCaptured>,
    mut runtime: ResMut<'_, ClientRuntime>,
    mut exit: MessageWriter<'_, AppExit>,
) {
    if runtime.fault.is_some() {
        exit.write(AppExit::error());
        return;
    }
    match capture_contrast(&captured.image) {
        Ok(contrast) if contrast > 96 => {
            let saved = runtime
                .smoke_image
                .as_ref()
                .map(|path| crate::capture::save_png(&captured.image, path))
                .transpose();
            match saved {
                Ok(_) => {
                    runtime.world.capture_verified = true;
                    info!(
                        "图形冒烟 GPU 回读通过：{}×{}，RGB 和跨度 {contrast}，不是单色空窗口，PNG 输出 {:?}",
                        captured.image.width(),
                        captured.image.height(),
                        runtime.smoke_image,
                    );
                    exit.write(AppExit::Success);
                }
                Err(error) => runtime.fail(error.to_string()),
            }
        }
        Ok(contrast) => runtime.fail(format!(
            "GPU 截图没有足够的场景对比，RGB 和跨度只有 {contrast}"
        )),
        Err(error) => runtime.fail(error),
    }
    if runtime.fault.is_some() {
        exit.write(AppExit::error());
    }
}

fn capture_contrast(image: &Image) -> Result<u16, String> {
    let pixels = image
        .clone()
        .try_into_dynamic()
        .map_err(|error| format!("GPU 截图不能转换为像素：{error}"))?
        .into_rgb8();
    let (min, max) = pixels
        .pixels()
        .map(|pixel| pixel.0.into_iter().map(u16::from).sum::<u16>())
        .fold((765_u16, 0_u16), |(min, max), value| {
            (min.min(value), max.max(value))
        });
    max.checked_sub(min)
        .ok_or_else(|| "GPU 截图没有像素".to_owned())
}

#[cfg(test)]
mod tests {
    use std::{
        path::PathBuf,
        sync::{Arc, mpsc},
    };

    use bevy::{
        asset::RenderAssetUsages,
        render::{
            render_resource::{Extent3d, TextureDimension, TextureFormat},
            view::screenshot::Screenshot,
        },
    };
    use terrain_display::NaturalDisplay;

    use super::*;
    use crate::{config::Options, runtime::ShutdownReport};

    fn image(pixels: [[u8; 4]; 2]) -> Image {
        Image::new(
            Extent3d {
                width: 2,
                height: 1,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            pixels.into_iter().flatten().collect(),
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::MAIN_WORLD,
        )
    }

    // 只装配真实结果观察者与关闭所有权，不启动 Winit 或创建 GPU 设备。
    fn capture_app(path: Option<PathBuf>) -> (App, Entity, mpsc::Receiver<ShutdownReport>) {
        use std::num::NonZeroUsize;
        use terrain_display::DisplayLimits;
        use world_state::{RunEpoch, WorldId, WorldRun};

        let display = NaturalDisplay::new(
            WorldRun {
                world: WorldId::new(uuid::Uuid::from_u128(1)),
                epoch: RunEpoch::FIRST,
            },
            Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .build()
                    .unwrap(),
            ),
            DisplayLimits {
                max_targets: NonZeroUsize::MIN,
                max_in_flight: NonZeroUsize::MIN,
                max_input_bytes: NonZeroUsize::MIN,
                max_build_bytes: NonZeroUsize::MIN,
                max_meshes: NonZeroUsize::MIN,
                max_mesh_bytes: NonZeroUsize::MIN,
            },
        );
        let mut options = Options::parse(["--smoke-frames", "1"].map(std::ffi::OsString::from))
            .unwrap()
            .unwrap();
        options.smoke_image = path;
        let (mut runtime, completed) = ClientRuntime::new(display, &options);
        let smoke = runtime.smoke.as_mut().unwrap();
        let now = Instant::now();
        smoke.advance(true, now).unwrap();
        smoke.advance(true, now).unwrap();
        let mut app = App::new();
        app.insert_resource(runtime);
        let capture = app
            .world_mut()
            .spawn(Screenshot::primary_window())
            .observe(verify_capture)
            .id();
        (app, capture, completed)
    }

    // 退役方已持有旧显示关闭凭证时，运行时退出仍向外层交回故障和冒烟结果。
    #[test]
    fn shutdown_reports_a_fault_even_when_display_is_already_retiring() {
        let (mut app, _, completed) = capture_app(None);
        let retiring = {
            let mut runtime = app.world_mut().resource_mut::<ClientRuntime>();
            runtime.fail("临时世界切换失败".to_owned());
            runtime.world.display.take().unwrap().shutdown()
        };
        drop(app);

        let report = completed
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        assert!(report.display_shutdown.is_none());
        assert_eq!(report.fault.as_deref(), Some("临时世界切换失败"));
        assert!(!report.smoke_complete);
        assert!(retiring.wait().unwrap().fault.is_none());
    }

    // 结果通过对比且可选 PNG 写入完成后才确认，默认无输出路径也可完成。
    #[test]
    fn capture_success_verifies_after_optional_png_write() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("capture.png");
        for output in [None, Some(path.clone())] {
            let requested_file = output.is_some();
            let (mut app, entity, completed) = capture_app(output);
            app.world_mut().trigger(ScreenshotCaptured {
                entity,
                image: image([[0, 0, 0, 255], [255; 4]]),
            });
            let runtime = app.world().resource::<ClientRuntime>();
            assert!(runtime.world.capture_verified);
            assert!(runtime.fault.is_none());
            assert_eq!(path.exists(), requested_file);
            drop(app);
            let report = completed
                .recv_timeout(std::time::Duration::from_secs(5))
                .unwrap();
            assert!(report.fault.is_none());
            assert!(report.smoke_complete);
            let shutdown = report.display_shutdown.unwrap();
            assert!(shutdown.wait().unwrap().fault.is_none());
        }
    }

    // 文件冲突不能被当作冒烟成功，失败后仍交回正常的任务域关闭凭证。
    #[test]
    fn capture_write_failure_faults_and_preserves_shutdown_handoff() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("existing.png");
        let original = b"keep existing evidence";
        std::fs::write(&path, original).unwrap();
        let (mut app, entity, completed) = capture_app(Some(path.clone()));
        app.world_mut().trigger(ScreenshotCaptured {
            entity,
            image: image([[0, 0, 0, 255], [255; 4]]),
        });
        let runtime = app.world().resource::<ClientRuntime>();
        assert!(!runtime.world.capture_verified);
        assert!(runtime.fault.as_ref().unwrap().contains("不能新建诊断 PNG"));
        assert_eq!(std::fs::read(path).unwrap(), original);
        drop(app);
        let report = completed
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        assert!(report.fault.is_some());
        assert!(!report.smoke_complete);
        let shutdown = report.display_shutdown.unwrap();
        assert!(shutdown.wait().unwrap().fault.is_none());
    }

    // 未通过现有画面对比检查时不能创建文件，也不能标记回读验证成功。
    #[test]
    fn failed_capture_contrast_does_not_create_png() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("uniform.png");
        let (mut app, entity, completed) = capture_app(Some(path.clone()));
        app.world_mut().trigger(ScreenshotCaptured {
            entity,
            image: image([[64, 64, 64, 255]; 2]),
        });
        let runtime = app.world().resource::<ClientRuntime>();
        assert!(!runtime.world.capture_verified);
        assert!(runtime.fault.is_some());
        assert!(!path.exists());
        drop(app);
        let report = completed
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        assert!(report.fault.is_some());
        assert!(!report.smoke_complete);
        let shutdown = report.display_shutdown.unwrap();
        assert!(shutdown.wait().unwrap().fault.is_none());
    }

    // 截图检查区分单色与实际像素对比，并拒绝缺少回传像素的数据。
    #[test]
    fn capture_contrast_distinguishes_uniform_pixels_and_rejects_missing_data() {
        let uniform = image([[64, 64, 64, 255]; 2]);
        assert_eq!(capture_contrast(&uniform).unwrap(), 0);
        let contrast = image([[0, 0, 0, 255], [255; 4]]);
        assert_eq!(capture_contrast(&contrast).unwrap(), 765);
        let missing = Image {
            data: None,
            ..default()
        };
        assert!(capture_contrast(&missing).is_err());
    }
}
