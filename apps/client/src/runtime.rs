use std::{
    num::NonZeroU32,
    sync::{Arc, Weak, mpsc},
    time::{Duration, Instant},
};

use bevy::{
    ecs::system::SystemParam,
    prelude::*,
    render::{
        storage::ShaderBuffer,
        view::screenshot::{Screenshot, ScreenshotCaptured},
    },
    window::PrimaryWindow,
};
use render::{
    DisplayBudget, DisplayShutdown, DisplayTarget, NaturalDisplay, NaturalScene, SceneAssets,
    SceneBudget, SceneStats, TerrainMaterial, TerrainResources,
};
use replica::{ClientSession, ClientSet, ConfirmedView, ConnectionStatus, GroupId};
use space::{CHUNK_EDGE, CHUNK_LEVEL, ChunkKey, RegionId, SpaceError, VoxelBox};

use crate::{
    camera::{CameraFrame, FlyCamera},
    config::{MESHERS, Options, UPLOAD_BYTES, ViewDistance, window_title},
};

const GROUP: GroupId = GroupId(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, SystemSet)]
pub(crate) enum ClientWork {
    Navigate,
    Demand,
    Geometry,
    Upload,
    Exit,
}

pub(crate) struct ShutdownReport {
    pub shutdown: DisplayShutdown,
    pub fault: Option<String>,
    pub smoke_complete: bool,
    pub stats: Option<SceneStats>,
}

/// 运行时所有权随 App 结束移交池外等待方，Drop 不等待后台任务。
#[derive(Resource)]
pub(crate) struct ClientRuntime {
    display: Option<NaturalDisplay>,
    completion: mpsc::SyncSender<ShutdownReport>,
    fault: Option<String>,
    last_center: Option<ChunkKey>,
    last_view: Option<Weak<ConfirmedView>>,
    view_distance: ViewDistance,
    smoke_frames: Option<NonZeroU32>,
    ready_frames: u32,
    capture_requested: bool,
    capture_verified: bool,
    started: Option<Instant>,
    stats: Option<SceneStats>,
}
impl ClientRuntime {
    pub(crate) fn new(
        display: NaturalDisplay,
        options: &Options,
    ) -> (Self, mpsc::Receiver<ShutdownReport>) {
        let (completion, receiver) = mpsc::sync_channel(1);
        (
            Self {
                display: Some(display),
                completion,
                fault: None,
                last_center: None,
                last_view: None,
                view_distance: options.view_distance,
                smoke_frames: options.smoke_frames,
                ready_frames: 0,
                capture_requested: false,
                capture_verified: false,
                started: None,
                stats: None,
            },
            receiver,
        )
    }

    pub(crate) fn display(&self) -> Option<&NaturalDisplay> {
        self.display.as_ref()
    }

    pub(crate) const fn view_distance(&self) -> ViewDistance {
        self.view_distance
    }

    pub(crate) fn fail(&mut self, message: String) {
        if self.fault.is_none() {
            self.fault = Some(message);
        }
    }
}
impl Drop for ClientRuntime {
    fn drop(&mut self) {
        if let Some(display) = self.display.take() {
            let report = ShutdownReport {
                shutdown: display.shutdown(),
                fault: self.fault.take(),
                smoke_complete: self.smoke_frames.is_none_or(|frames| {
                    self.ready_frames >= frames.get() && self.capture_verified
                }),
                stats: self.stats,
            };
            // 只移交一次，容量为一。等待方已放弃时只停止任务域，不在析构里等待。
            let _ = self.completion.try_send(report);
        }
    }
}

pub(crate) fn install(app: &mut App) {
    app.configure_sets(
        Update,
        (
            ClientWork::Navigate,
            ClientSet::Receive,
            ClientSet::Adopt,
            ClientWork::Demand,
            ClientWork::Geometry,
            ClientWork::Upload,
            ClientSet::Send,
            ClientWork::Exit,
        )
            .chain(),
    );
    app.add_systems(Update, adopt.in_set(ClientSet::Adopt));
    app.add_systems(
        Update,
        (select_mesher, demand).chain().in_set(ClientWork::Demand),
    );
    app.add_systems(Update, geometry.in_set(ClientWork::Geometry));
    app.add_systems(Update, upload.in_set(ClientWork::Upload));
    app.add_systems(Update, monitor.in_set(ClientWork::Exit));
}

fn adopt(mut session: ResMut<'_, ClientSession>, runtime: Res<'_, ClientRuntime>) {
    if runtime.into_inner().fault.is_some() {
        return;
    }
    let now = Instant::now();
    loop {
        let result = session.prepare(GROUP, now).and_then(|candidate| {
            candidate
                .map(|candidate| session.adopt(GROUP, candidate, now))
                .transpose()
        });
        match result {
            Ok(Some(_)) => {}
            Ok(None) => break,
            Err(error) => {
                // 连接层已经按故障性质重新同步或结束连接，终态由 monitor 统一处理。
                warn!("本次确认采用未完成：{error}");
                break;
            }
        }
    }
}

fn select_mesher(
    keys: Res<'_, ButtonInput<KeyCode>>,
    mut runtime: ResMut<'_, ClientRuntime>,
    mut windows: Query<'_, '_, &mut Window, With<PrimaryWindow>>,
) {
    if runtime.fault.is_some() {
        return;
    }
    let keys = keys.into_inner();
    let Some(choice) = MESHERS.iter().find(|choice| keys.just_pressed(choice.key)) else {
        return;
    };
    let Some(display) = runtime.display.as_mut() else {
        return;
    };
    let changed = display.mode() != choice.mode;
    if let Err(error) = display.set_mode(choice.mode) {
        runtime.fail(error.to_string());
        return;
    }
    if changed {
        for mut window in &mut windows {
            window.title = window_title(choice.mode);
        }
        info!("自然显示模式切换为 {:?}", choice.mode);
    }
}

fn demand(
    mut session: ResMut<'_, ClientSession>,
    mut runtime: ResMut<'_, ClientRuntime>,
    frame: Res<'_, CameraFrame>,
    camera: Single<'_, '_, &Transform, With<FlyCamera>>,
) {
    if runtime.fault.is_some() {
        return;
    }
    if let Err(error) = update_targets(
        &mut session,
        &mut runtime,
        frame.into_inner().0,
        camera.into_inner().translation,
    ) {
        runtime.fail(error.to_string());
    }
}

fn update_targets(
    session: &mut ClientSession,
    runtime: &mut ClientRuntime,
    frame: space::Frame,
    translation: Vec3,
) -> Result<(), Box<dyn std::error::Error>> {
    let center = crate::camera::world_chunk(frame, translation)?;
    let moved = runtime.last_center != Some(center);
    if moved {
        let bounds = bounds(center, runtime.view_distance.radius() + 1)?;
        session.request(GROUP, bounds, bounds, 0)?;
    }
    let Some(replica) = session.replica(GROUP) else {
        return Ok(());
    };
    let view = replica.confirmed();
    let unchanged = runtime
        .last_view
        .as_ref()
        .is_some_and(|old| Weak::ptr_eq(old, &Arc::downgrade(view)));
    if moved || !unchanged {
        let targets = bounds(center, runtime.view_distance.radius())?
            .cover_at_level(CHUNK_LEVEL)?
            .map(|region| {
                ChunkKey::try_from(region).map(|key| DisplayTarget {
                    key,
                    view: Arc::clone(view),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        if let Some(display) = runtime.display.as_mut() {
            display.set_targets(center, &targets)?;
        }
        runtime.last_center = Some(center);
        runtime.last_view = Some(Arc::downgrade(view));
    }
    Ok(())
}

fn geometry(mut runtime: ResMut<'_, ClientRuntime>) {
    if runtime.fault.is_some() {
        return;
    }
    if let Some(display) = runtime.display.as_mut()
        && let Err(error) = display.advance(DisplayBudget {
            results: 8,
            requests: 4,
        })
    {
        runtime.fail(error.to_string());
    }
}

#[derive(SystemParam)]
struct UploadAssets<'w> {
    meshes: ResMut<'w, Assets<Mesh>>,
    materials: ResMut<'w, Assets<TerrainMaterial>>,
    buffers: ResMut<'w, Assets<ShaderBuffer>>,
    images: ResMut<'w, Assets<Image>>,
}

fn upload(
    mut commands: Commands<'_, '_>,
    mut runtime: ResMut<'_, ClientRuntime>,
    frame: Res<'_, CameraFrame>,
    mut scene: ResMut<'_, NaturalScene>,
    resources: Option<ResMut<'_, TerrainResources>>,
    mut assets: UploadAssets<'_>,
) {
    if runtime.fault.is_some() {
        return;
    }
    let Some(mut resources) = resources else {
        runtime.fail("内容 GPU 资源没有完成初始化".to_owned());
        return;
    };
    if let Some(display) = runtime.display.as_ref()
        && let Err(error) = scene.advance(
            display,
            frame.into_inner().0,
            &mut SceneAssets {
                meshes: &mut assets.meshes,
                materials: &mut assets.materials,
                buffers: &mut assets.buffers,
                images: &mut assets.images,
            },
            &mut resources,
            &mut commands,
            SceneBudget {
                updates: 4,
                upload_bytes: UPLOAD_BYTES,
                removals: 8,
            },
        )
    {
        runtime.fail(error.to_string());
    }
    runtime.stats = Some(scene.stats());
}

fn monitor(
    mut commands: Commands<'_, '_>,
    keys: Res<'_, ButtonInput<KeyCode>>,
    session: Res<'_, ClientSession>,
    mut runtime: ResMut<'_, ClientRuntime>,
    mut exit: MessageWriter<'_, AppExit>,
) {
    let session = session.into_inner();
    if keys.into_inner().just_pressed(KeyCode::Escape) {
        exit.write(AppExit::Success);
        return;
    }
    if session.status() != ConnectionStatus::Online {
        runtime.fail(format!("客户端连接结束：{:?}", session.status()));
    }
    if let Some(frames) = runtime.smoke_frames {
        let started = *runtime.started.get_or_insert_with(Instant::now);
        if runtime.stats.is_some_and(|stats| stats.visible_meshes > 0) {
            runtime.ready_frames = runtime.ready_frames.saturating_add(1);
        }
        if runtime.ready_frames >= frames.get() && !runtime.capture_requested {
            commands
                .spawn(Screenshot::primary_window())
                .observe(verify_capture);
            runtime.capture_requested = true;
        }
        if started.elapsed() > Duration::from_secs(45) && !runtime.capture_verified {
            runtime.fail("图形冒烟未在 45 秒内完成场景绘制和 GPU 截图回读".to_owned());
        }
    }
    if runtime.fault.is_some() {
        exit.write(AppExit::error());
    }
}

#[expect(clippy::needless_pass_by_value, reason = "Bevy 观察者按值注入 On 参数")]
fn verify_capture(
    captured: On<'_, '_, ScreenshotCaptured>,
    mut runtime: ResMut<'_, ClientRuntime>,
    mut exit: MessageWriter<'_, AppExit>,
) {
    match capture_contrast(&captured.image) {
        Ok(contrast) if contrast > 96 => {
            runtime.capture_verified = true;
            info!(
                "图形冒烟 GPU 回读通过：{}×{}，RGB 和跨度 {contrast}，不是单色空窗口",
                captured.image.width(),
                captured.image.height()
            );
            if runtime.fault.is_none() {
                exit.write(AppExit::Success);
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

fn bounds(center: ChunkKey, radius: usize) -> Result<VoxelBox, SpaceError> {
    let radius = i64::try_from(radius).map_err(|_| SpaceError::CoordinateOverflow)?;
    let low = i64::MIN.div_euclid(CHUNK_EDGE);
    let high = i64::MAX.div_euclid(CHUNK_EDGE);
    let min = ChunkKey::new(
        center.space(),
        center
            .coords()
            .map(|coord| coord.saturating_sub(radius).max(low)),
    )?;
    let max = ChunkKey::new(
        center.space(),
        center
            .coords()
            .map(|coord| coord.saturating_add(radius).min(high)),
    )?;
    VoxelBox::new(min.origin(), RegionId::from(max).max_inclusive())
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::{
        asset::RenderAssetUsages,
        render::render_resource::{Extent3d, TextureDimension, TextureFormat},
    };
    use space::{SpaceId, WorldPos};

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

    #[test]
    fn 截图检查区分单色窗口和实际像素对比且不读取未回传图像() {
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

    #[test]
    fn 可见范围及边带使用同一个半径并包含整块() {
        let center = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        for distance in [ViewDistance::new(32.0).unwrap(), ViewDistance::default()] {
            assert_eq!(
                bounds(center, distance.radius())
                    .unwrap()
                    .cover_at_level(CHUNK_LEVEL)
                    .unwrap()
                    .count(),
                distance.display_chunks()
            );
            assert_eq!(
                bounds(center, distance.radius() + 1)
                    .unwrap()
                    .cover_at_level(CHUNK_LEVEL)
                    .unwrap()
                    .count(),
                distance.input_chunks()
            );
        }
    }

    #[test]
    fn 世界两端的需求只包含合法块且不构造越界上界() {
        for endpoint in [i64::MIN, i64::MAX] {
            for distance in [ViewDistance::new(32.0).unwrap(), ViewDistance::default()] {
                let center = ChunkKey::containing(WorldPos::new(SpaceId(1), [endpoint; 3]));
                let bounds = bounds(center, distance.radius()).unwrap();
                assert!(bounds.contains(center.origin()));
                assert_eq!(
                    bounds.cover_at_level(CHUNK_LEVEL).unwrap().count(),
                    (distance.radius() + 1).pow(3)
                );
            }
        }
    }
}
