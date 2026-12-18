use std::time::Duration;

use bevy::anti_alias::contrast_adaptive_sharpening::ContrastAdaptiveSharpening;
use bevy::anti_alias::smaa::Smaa;
use bevy::anti_alias::taa::TemporalAntiAliasing;
use bevy::asset::RenderAssetUsages;
use bevy::camera::visibility::RenderLayers;
use bevy::camera::{CameraUpdateSystems, ClearColorConfig, Hdr, RenderTarget, ShadowLodOrigin};
use bevy::core_pipeline::prepass::{DepthPrepass, MotionVectorPrepass};
use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::ecs::system::SystemParam;
use bevy::image::{ImageSampler, ImageSamplerDescriptor};
use bevy::input::mouse::AccumulatedMouseMotion;
use bevy::pbr::{DistanceFog, FogFalloff};
use bevy::post_process::bloom::{Bloom, BloomCompositeMode, BloomPrefilter};
use bevy::prelude::*;
use bevy::render::camera::{MipBias, TemporalJitter};
use bevy::render::render_resource::{
    Extent3d, TextureDimension, TextureFormat, TextureUsages, TextureViewDescriptor,
};
use bevy::render::view::Msaa;
use bevy::ui::widget::NodeImageMode;
use bevy::window::{CursorGrabMode, CursorOptions, PrimaryWindow, WindowRef};
use voxel::ChunkCoord;

use world::LodQuality;

use crate::menu::{GameMode, MenuBgMode, PauseMenuState};
use crate::mesh_pack::CHUNK_SIZE_METERS;
use crate::settings::{
    AntiAliasing, DEFAULT_WINDOW_HEIGHT, DEFAULT_WINDOW_WIDTH, RenderScale, scaled_3d_size,
};

pub const DEFAULT_LOOK_SENSITIVITY: f32 = 0.0025;
const REBASE_LIMIT_METERS: f32 = 1024.0;
pub(crate) const BACKDROP_BG: Color = Color::srgb(0.06, 0.09, 0.14);
pub(crate) const PAUSED_LIVE_3D_INTERVAL: Duration = Duration::from_millis(29);

#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub enum ClientStep {
    Menu,
    Look,
    Move,
    Rebase,
    Stream,
    Edit,
    Hud,
}

#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CameraPostStartupSync;

/// 第一人称 3D 主视角相机标记组件。
///
/// # Why / Purpose
/// 唯一承载场景 PBR 渲染、硬件 `DepthPrepass`（Early-Z 剪除 Triplanar 过度绘制）、`Hdr` 线性宽色域、`Bloom` 辉光
/// 与 `AcesFitted` 色调映射的主相机；通过渲染管线分离防止 UI 与 3D 线框受到后处理影响。
///
/// # Requires / Pitfalls
/// - 必须与 [`DepthPrepass`]、[`Hdr`]、[`Tonemapping::AcesFitted`] 成套挂载；若在无 `Hdr` 时挂载 `Bloom` 会静默跳过泛光。
/// - 带非零 [`BloomPrefilter`] 时必须使用 [`BloomCompositeMode::Additive`]，否则 `EnergyConserving` 会把未达阈值的日光场景整体压暗。
/// - 辅助相机 [`PauseBackdropCamera`] 严禁挂载 `Hdr` / `Bloom` 或非 `Off` MSAA，避免 HUD 与设置面板文字发糊泛光。
///
/// # Performance Overhead / Tradeoffs
/// - 开启 `Hdr`（`Rgba16Float`）+ 半分辨率 Mip 链 `Bloom` 相比 LDR 直出略有带宽开销，但在 720p/1440p 下换取高光辉光且保持 `main=1 / shadow=4` 批次不变。
/// - `DepthPrepass` 在 2K 开放体素地形实测提升约 +37% 帧率；保留不使用会引发 `Hi-Z` 双遍负优化的 `OcclusionCulling`。
///
/// # High-level Mechanism
/// 默认 100% 游玩态直接输出到主窗口，`<100%` 渲染缩放或 `Paused + Live30Fps` 下通过 [`RenderScalePresenter`] 切到 `Rgba8UnormSrgb` 离屏纹理再全屏合成。
#[derive(Component)]
pub struct FlyCamera;

/// 暂停/标题与离屏呈现专用 2D 合成相机（固定 `Msaa::Off`、无 `Hdr`、无 `Bloom`）。
#[derive(Component)]
pub struct PauseBackdropCamera;

#[derive(Component)]
pub struct RenderScaleViewportNode;

/// 3D 渲染缩放与暂停态离屏呈现控制器。
///
/// # Why / Purpose
/// 在降低 3D 像素填充压力（`50% / 75% / 85%` Render Scale）或冻结暂停态重绘预算（`Live30Fps / EcoOff`）的同时，
/// 让所有 HUD 与菜单 UI 始终保持 100% 原生窗口清晰度。
///
/// # Requires / Pitfalls
/// - 离屏纹理必须使用 `Rgba8UnormSrgb` + `ImageSampler::linear()`；Bevy `Core3d` 的 `Hdr + Bloom + Tonemapping::AcesFitted`
///   会在 `Rgba16Float` 上完成后再经 `upscaling` 正确做线性->sRGB 写入，确保 100% 与 75% 亮度、伽马完全一致。
/// - 切回 `Playing @ 100%` 时会立即释放离屏纹理句柄并将 `IsDefaultUiCamera` 归还给 `FlyCamera`。
///
/// # Performance Overhead / Tradeoffs
/// - `Playing @ 100%` 零额外离屏内存与二次全屏采样开销；`75%` 下像素着色素数降至 56.25%。
///
/// # High-level Mechanism
/// 每帧由 `sync_camera_render_pipeline` 按 `GameMode`、`RenderScale` 与 `MenuBgMode` 原子切换 `FlyCamera.target`、`PauseBackdropCamera.is_active` 及 `RenderScaleViewportNode` 可见性。
#[derive(Resource, Debug, Clone, Default)]
pub struct RenderScalePresenter {
    pub scale: RenderScale,
    pub anti_aliasing: AntiAliasing,
    last_applied_aa: Option<AntiAliasing>,
    pub offscreen: Option<Handle<Image>>,
    pub allocated_size: (u32, u32),
    pub last_pause_3d_render: Option<Duration>,
    pub paused_3d_ema_ms: Option<f64>,
    pub three_d_disabled: bool,
}

impl RenderScalePresenter {
    #[must_use]
    pub fn new(scale: RenderScale) -> Self {
        Self {
            scale,
            anti_aliasing: AntiAliasing::default(),
            last_applied_aa: None,
            offscreen: None,
            allocated_size: (0, 0),
            last_pause_3d_render: None,
            paused_3d_ema_ms: None,
            three_d_disabled: false,
        }
    }

    #[must_use]
    pub const fn with_anti_aliasing(mut self, anti_aliasing: AntiAliasing) -> Self {
        self.anti_aliasing = anti_aliasing;
        self
    }

    /// 返回当前生效的 3D 内部渲染像素尺寸（离屏模式取已分配 RT 尺寸，直出模式取窗口物理像素）。
    #[must_use]
    pub fn effective_internal_3d_size(&self, window_phys: (u32, u32)) -> (u32, u32) {
        if self.offscreen.is_some() && self.allocated_size != (0, 0) {
            self.allocated_size
        } else {
            scaled_3d_size(window_phys, self.scale)
        }
    }

    #[inline]
    #[must_use]
    pub const fn last_applied_anti_aliasing(&self) -> Option<AntiAliasing> {
        self.last_applied_aa
    }
}

/// 更新 `Paused + Live30Fps` 离屏 3D 刷新间隔的指数滑动平均（毫秒）。
#[inline]
pub(crate) fn update_paused_3d_ema(
    prev_ema: Option<f64>,
    prev_render: Option<Duration>,
    now: Duration,
) -> f64 {
    if let Some(prev) = prev_render {
        let dt_ms = now.saturating_sub(prev).as_secs_f64() * 1000.0;
        if dt_ms > 0.0 {
            return prev_ema.map_or(dt_ms, |ema| ema * 0.8 + dt_ms * 0.2);
        }
    }
    prev_ema.unwrap_or(PAUSED_LIVE_3D_INTERVAL.as_secs_f64() * 1000.0)
}

/// 判断 `Paused + Live30Fps` 离屏 3D 背景是否需要在本帧触发一次渲染刷新。
#[inline]
pub(crate) fn should_render_paused_3d(
    last_render: Option<Duration>,
    now: Duration,
    force_refresh: bool,
) -> bool {
    force_refresh
        || last_render.is_none_or(|prev| now.saturating_sub(prev) >= PAUSED_LIVE_3D_INTERVAL)
}

/// 相机导航与世界锚点状态。
#[derive(Resource)]
pub struct CameraState {
    pub anchor: ChunkCoord,
    pub initial_pos: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub look_sensitivity: f32,
    pub cursor_locked: bool,
    pub interactive: bool,
    pub just_locked_this_frame: bool,
}

impl CameraState {
    pub const DEFAULT_SPAWN_POS: [f32; 3] = [8.0, 15.5, 8.0];
    pub const DEFAULT_YAW: f32 = -0.25;
    pub const DEFAULT_PITCH: f32 = -0.22;

    pub fn new(interactive: bool) -> Self {
        Self::from_pose(
            interactive,
            Self::DEFAULT_SPAWN_POS,
            Self::DEFAULT_YAW,
            Self::DEFAULT_PITCH,
        )
    }

    pub fn from_pose(interactive: bool, initial_pos: [f32; 3], yaw: f32, pitch: f32) -> Self {
        let anchor = if initial_pos.iter().any(|v| v.abs() > REBASE_LIMIT_METERS) {
            ChunkCoord::new(
                (initial_pos[0] / CHUNK_SIZE_METERS).floor() as i64,
                (initial_pos[1] / CHUNK_SIZE_METERS).floor() as i64,
                (initial_pos[2] / CHUNK_SIZE_METERS).floor() as i64,
            )
        } else {
            ChunkCoord::new(0, 0, 0)
        };
        Self {
            anchor,
            initial_pos,
            yaw,
            pitch,
            look_sensitivity: DEFAULT_LOOK_SENSITIVITY,
            // 交互模式冷启动进入 Paused (Main)，绝不自动强抢鼠标；仅在进入 Playing 时锁定。
            cursor_locked: false,
            interactive,
            just_locked_this_frame: false,
        }
    }

    pub fn world_meters(&self, local: Vec3) -> [f64; 3] {
        [
            self.anchor.x as f64 * f64::from(CHUNK_SIZE_METERS) + f64::from(local.x),
            self.anchor.y as f64 * f64::from(CHUNK_SIZE_METERS) + f64::from(local.y),
            self.anchor.z as f64 * f64::from(CHUNK_SIZE_METERS) + f64::from(local.z),
        ]
    }

    pub fn world_meters_f32(&self, local: Vec3) -> [f32; 3] {
        let w = self.world_meters(local);
        [w[0] as f32, w[1] as f32, w[2] as f32]
    }

    pub fn local_from_world(&self, world_m: [f32; 3]) -> Vec3 {
        Vec3::new(
            (f64::from(world_m[0]) - self.anchor.x as f64 * f64::from(CHUNK_SIZE_METERS)) as f32,
            (f64::from(world_m[1]) - self.anchor.y as f64 * f64::from(CHUNK_SIZE_METERS)) as f32,
            (f64::from(world_m[2]) - self.anchor.z as f64 * f64::from(CHUNK_SIZE_METERS)) as f32,
        )
    }

    pub fn chunk_coord(&self, local: Vec3) -> ChunkCoord {
        let dx = (local.x / CHUNK_SIZE_METERS).floor() as i64;
        let dy = (local.y / CHUNK_SIZE_METERS).floor() as i64;
        let dz = (local.z / CHUNK_SIZE_METERS).floor() as i64;
        self.anchor.offset(dx, dy, dz).unwrap_or(self.anchor)
    }
}

#[derive(Resource, Debug, Clone, Copy)]
pub struct ViewConfig {
    pub radius_chunks: i64,
    pub lod_max: u8,
    pub lod_quality: LodQuality,
}

impl Default for ViewConfig {
    fn default() -> Self {
        Self {
            radius_chunks: 8,
            lod_max: world::MAX_LOD_LEVEL,
            lod_quality: LodQuality::Medium,
        }
    }
}

impl ViewConfig {
    pub fn l0_radius_meters(self) -> f32 {
        self.radius_chunks as f32 * CHUNK_SIZE_METERS
    }

    pub fn effective_radius_meters(self) -> f32 {
        self.l0_radius_meters() * (1_u32 << self.lod_max) as f32
    }

    pub fn radius_for_lod(self, lod_max: u8) -> f32 {
        self.l0_radius_meters() * (1_u32 << lod_max) as f32
    }

    #[must_use]
    pub fn fog_bounds(self) -> (f32, f32) {
        let radius_m = self.effective_radius_meters();
        (radius_m * 0.58, radius_m * 0.98)
    }

    #[must_use]
    pub fn shadow_max_distance(self) -> f32 {
        (self.effective_radius_meters() * 0.85).clamp(96.0, 240.0)
    }

    pub fn far_clip(self) -> f32 {
        (self.effective_radius_meters() * 2.5).max(2600.0)
    }

    pub fn window_title(self) -> String {
        let lod_tag = if self.lod_max == 0 {
            "L0".to_owned()
        } else {
            format!("L0-L{}", self.lod_max)
        };
        format!(
            "Verdantor ({:.0}m, {lod_tag})",
            self.effective_radius_meters()
        )
    }
}

pub struct CameraPlugin;

impl Plugin for CameraPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<RenderScalePresenter>()
            .configure_sets(
                Update,
                (
                    ClientStep::Menu,
                    ClientStep::Look,
                    ClientStep::Move,
                    ClientStep::Rebase,
                    ClientStep::Stream,
                    ClientStep::Edit,
                    ClientStep::Hud,
                )
                    .chain(),
            )
            .add_systems(Startup, setup_camera)
            .add_systems(
                PostStartup,
                sync_camera_render_pipeline_startup
                    .in_set(CameraPostStartupSync)
                    .before(CameraUpdateSystems),
            )
            .add_systems(
                Update,
                (
                    sync_view_config_changes
                        .run_if(resource_changed::<ViewConfig>)
                        .after(ClientStep::Menu)
                        .before(sync_camera_render_pipeline),
                    sync_camera_render_pipeline
                        .after(ClientStep::Menu)
                        .before(ClientStep::Look),
                    control_look.in_set(ClientStep::Look),
                ),
            );
    }
}

/// 创建与非 HDR `Camera3d + Tonemapping::AcesFitted` 及 `ImageNode`（linear UI 合成）色域完全一致的 sRGB 离屏目标纹理。
#[must_use]
pub fn create_offscreen_render_image(width: u32, height: u32) -> Image {
    let mut sampler = ImageSamplerDescriptor::linear();
    sampler.label = Some("verdantor_render_scale_offscreen_sampler".to_owned());

    let mut image = Image::new_uninit(
        Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    );
    image.texture_descriptor.label = Some("verdantor_render_scale_offscreen");
    image.texture_descriptor.usage |= TextureUsages::RENDER_ATTACHMENT;
    image.texture_view_descriptor = Some(TextureViewDescriptor {
        label: Some("verdantor_render_scale_offscreen_view"),
        ..Default::default()
    });
    image.sampler = ImageSampler::Descriptor(sampler);
    image
}

fn ensure_offscreen_image(
    presenter: &mut RenderScalePresenter,
    images: &mut Assets<Image>,
    target_w: u32,
    target_h: u32,
) -> (Handle<Image>, bool) {
    let target_size = (target_w, target_h);
    if let Some(handle) = presenter.offscreen.clone() {
        if presenter.allocated_size == target_size && images.get(&handle).is_some() {
            return (handle, false);
        }
        if let Some(mut existing) = images.get_mut(&handle) {
            existing.resize(Extent3d {
                width: target_w,
                height: target_h,
                depth_or_array_layers: 1,
            });
            presenter.allocated_size = target_size;
            return (handle, true);
        }
    }
    let handle = images.add(create_offscreen_render_image(target_w, target_h));
    presenter.offscreen = Some(handle.clone());
    presenter.allocated_size = target_size;
    (handle, true)
}

type FlyCameraPipelineQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static mut Camera,
        &'static mut RenderTarget,
        &'static mut Projection,
        Option<&'static mut Msaa>,
        Has<IsDefaultUiCamera>,
    ),
    (With<FlyCamera>, Without<PauseBackdropCamera>),
>;

type BackdropCameraPipelineQuery<'w, 's> = Query<
    'w,
    's,
    (Entity, &'static mut Camera, Has<IsDefaultUiCamera>),
    (With<PauseBackdropCamera>, Without<FlyCamera>),
>;

type ViewportNodePipelineQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static mut ImageNode,
        &'static mut Node,
        &'static mut Visibility,
    ),
    With<RenderScaleViewportNode>,
>;

#[derive(SystemParam)]
pub(crate) struct CameraPipelineParams<'w, 's> {
    commands: Commands<'w, 's>,
    state: Res<'w, CameraState>,
    menu: Option<Res<'w, PauseMenuState>>,
    view_config: Option<Res<'w, ViewConfig>>,
    presenter: ResMut<'w, RenderScalePresenter>,
    real_time: Option<Res<'w, Time<Real>>>,
    images: Option<ResMut<'w, Assets<Image>>>,
    primary: Query<'w, 's, &'static Window, With<PrimaryWindow>>,
    fly_cam: FlyCameraPipelineQuery<'w, 's>,
    backdrop_cam: BackdropCameraPipelineQuery<'w, 's>,
    viewport_node: ViewportNodePipelineQuery<'w, 's>,
}

fn set_backdrop_camera(
    commands: &mut Commands,
    backdrop_cam: &mut BackdropCameraPipelineQuery,
    active: bool,
) {
    if let Ok((entity, mut cam, is_default_ui)) = backdrop_cam.single_mut() {
        if cam.is_active != active {
            cam.is_active = active;
        }
        if active && !is_default_ui {
            commands.entity(entity).insert(IsDefaultUiCamera);
        } else if !active && is_default_ui {
            commands.entity(entity).remove::<IsDefaultUiCamera>();
        }
    }
}

fn sync_camera_render_pipeline_startup(mut params: CameraPipelineParams) {
    // PostStartup 尚无 GPU Render Pass，不提前消费首帧暂停 3D 渲染配额，确保紧随其后的 Update 首帧稳定绘制。
    sync_camera_render_pipeline_inner(&mut params, false);
}

pub(crate) fn sync_camera_render_pipeline(mut params: CameraPipelineParams) {
    sync_camera_render_pipeline_inner(&mut params, true);
}

fn apply_fly_camera_aa(commands: &mut Commands, entity: Entity, aa: AntiAliasing) {
    let mut ent = commands.entity(entity);
    ent.insert(aa.to_bevy_msaa());
    match aa {
        AntiAliasing::Smaa => {
            ent.remove::<(
                TemporalAntiAliasing,
                TemporalJitter,
                MipBias,
                MotionVectorPrepass,
                ContrastAdaptiveSharpening,
            )>()
            .insert(Smaa::default());
        }
        AntiAliasing::Taa => {
            ent.remove::<Smaa>().insert((
                TemporalAntiAliasing::default(),
                ContrastAdaptiveSharpening::default(),
            ));
        }
        AntiAliasing::Off | AntiAliasing::Msaa2x | AntiAliasing::Msaa4x => {
            ent.remove::<(
                Smaa,
                TemporalAntiAliasing,
                TemporalJitter,
                MipBias,
                MotionVectorPrepass,
                ContrastAdaptiveSharpening,
            )>();
        }
    }
}

fn sync_camera_render_pipeline_inner(params: &mut CameraPipelineParams, record_pause_render: bool) {
    let target_aa = params.presenter.anti_aliasing;
    let mut aa_changed = false;
    if let Ok((entity, _, _, _, mut msaa, _)) = params.fly_cam.single_mut() {
        let target_msaa = target_aa.to_bevy_msaa();
        if let Some(ref mut cur_msaa) = msaa
            && **cur_msaa != target_msaa
        {
            **cur_msaa = target_msaa;
            aa_changed = true;
        }
        if params.presenter.last_applied_aa != Some(target_aa) {
            apply_fly_camera_aa(&mut params.commands, entity, target_aa);
            params.presenter.last_applied_aa = Some(target_aa);
            aa_changed = true;
        }
    }

    let eco_backdrop = params.state.interactive
        && params.menu.as_deref().is_some_and(|m| {
            m.mode == GameMode::Title
                || (m.mode == GameMode::Paused && m.bg_mode == MenuBgMode::EcoOff)
        });
    let window_phys = params
        .primary
        .single()
        .map_or((DEFAULT_WINDOW_WIDTH, DEFAULT_WINDOW_HEIGHT), |w| {
            (w.physical_width(), w.physical_height())
        });

    if eco_backdrop {
        params.presenter.last_pause_3d_render = None;
        params.presenter.paused_3d_ema_ms = None;
        params.presenter.three_d_disabled = true;
        let release_offscreen =
            params.presenter.scale == RenderScale::Scale100 && params.presenter.offscreen.is_some();
        if let Ok((entity, mut cam, mut target, _, _, is_default_ui)) = params.fly_cam.single_mut()
        {
            if cam.is_active {
                cam.is_active = false;
            }
            if release_offscreen && !matches!(&*target, RenderTarget::Window(WindowRef::Primary)) {
                *target = RenderTarget::Window(WindowRef::Primary);
            }
            if is_default_ui {
                params.commands.entity(entity).remove::<IsDefaultUiCamera>();
            }
        }
        set_backdrop_camera(&mut params.commands, &mut params.backdrop_cam, true);
        if let Ok((mut img_node, mut node, mut vis)) = params.viewport_node.single_mut() {
            if release_offscreen && img_node.image != Handle::default() {
                img_node.image = Handle::default();
            }
            if node.display != Display::None {
                node.display = Display::None;
            }
            if *vis != Visibility::Hidden {
                *vis = Visibility::Hidden;
            }
        }
        if release_offscreen {
            params.presenter.offscreen = None;
            params.presenter.allocated_size = (0, 0);
        }
        return;
    }

    let paused_live_3d = params.state.interactive
        && params
            .menu
            .as_deref()
            .is_some_and(|m| m.mode == GameMode::Paused && m.bg_mode == MenuBgMode::Live30Fps);
    let use_offscreen = (paused_live_3d || params.presenter.scale != RenderScale::Scale100)
        && params.images.is_some();

    if use_offscreen {
        let Some(images) = params.images.as_deref_mut() else {
            return;
        };
        params.presenter.three_d_disabled = false;
        if !paused_live_3d {
            params.presenter.last_pause_3d_render = None;
            params.presenter.paused_3d_ema_ms = None;
        }
        let (target_w, target_h) = scaled_3d_size(window_phys, params.presenter.scale);
        let (handle, resized) =
            ensure_offscreen_image(&mut params.presenter, images, target_w, target_h);

        if let Ok((entity, mut cam, mut target, mut proj, _, is_default_ui)) =
            params.fly_cam.single_mut()
        {
            let rebound = target.as_image().is_none_or(|cur| *cur != handle);
            if rebound {
                *target = RenderTarget::Image(handle.clone().into());
            }
            let view_config_changed = params
                .view_config
                .as_ref()
                .is_some_and(|vc| vc.is_changed());
            let render_this_frame = if paused_live_3d {
                let force_refresh = rebound || resized || view_config_changed || aa_changed;
                let now = params
                    .real_time
                    .as_deref()
                    .map_or(Duration::ZERO, Time::elapsed);
                let should_render = should_render_paused_3d(
                    params.presenter.last_pause_3d_render,
                    now,
                    force_refresh,
                );
                if should_render && record_pause_render {
                    let prev_render = params.presenter.last_pause_3d_render;
                    params.presenter.paused_3d_ema_ms = Some(update_paused_3d_ema(
                        params.presenter.paused_3d_ema_ms,
                        prev_render,
                        now,
                    ));
                    params.presenter.last_pause_3d_render = Some(now);
                }
                should_render
            } else {
                true
            };
            if render_this_frame {
                let was_inactive = !cam.is_active;
                if was_inactive {
                    cam.is_active = true;
                }
                // Bevy 0.20 camera_system 不监听 RenderTarget::is_changed()，切换目标、激活状态或尺寸时必须标记 Projection 变更。
                if was_inactive || rebound || resized {
                    proj.set_changed();
                }
            } else if cam.is_active {
                cam.is_active = false;
            }
            if is_default_ui {
                params.commands.entity(entity).remove::<IsDefaultUiCamera>();
            }
        }
        set_backdrop_camera(&mut params.commands, &mut params.backdrop_cam, true);
        if let Ok((mut img_node, mut node, mut vis)) = params.viewport_node.single_mut() {
            if img_node.image != handle {
                img_node.image = handle;
            }
            if node.display != Display::Flex {
                node.display = Display::Flex;
            }
            if *vis != Visibility::Visible {
                *vis = Visibility::Visible;
            }
        }
        return;
    }

    params.presenter.last_pause_3d_render = None;
    params.presenter.paused_3d_ema_ms = None;
    params.presenter.three_d_disabled = false;
    if let Ok((entity, mut cam, mut target, mut proj, _, is_default_ui)) =
        params.fly_cam.single_mut()
    {
        let was_inactive = !cam.is_active;
        if was_inactive {
            cam.is_active = true;
        }
        let rebound = !matches!(&*target, RenderTarget::Window(WindowRef::Primary));
        if rebound {
            *target = RenderTarget::Window(WindowRef::Primary);
        }
        if was_inactive || rebound {
            proj.set_changed();
        }
        if !is_default_ui {
            params.commands.entity(entity).insert(IsDefaultUiCamera);
        }
    }
    set_backdrop_camera(&mut params.commands, &mut params.backdrop_cam, false);
    if let Ok((mut img_node, mut node, mut vis)) = params.viewport_node.single_mut() {
        if img_node.image != Handle::default() {
            img_node.image = Handle::default();
        }
        if node.display != Display::None {
            node.display = Display::None;
        }
        if *vis != Visibility::Hidden {
            *vis = Visibility::Hidden;
        }
    }
    if params.presenter.offscreen.is_some() {
        params.presenter.offscreen = None;
        params.presenter.allocated_size = (0, 0);
    }
}

fn setup_camera(
    mut commands: Commands,
    state: Res<CameraState>,
    view_config: Res<ViewConfig>,
    presenter: Res<RenderScalePresenter>,
    mut cursor: Query<&mut CursorOptions, With<PrimaryWindow>>,
) {
    let rotation = Quat::from_euler(EulerRot::YXZ, state.yaw, state.pitch, 0.0);
    let (fog_start, fog_end) = view_config.fog_bounds();

    let local_pos = state.local_from_world(state.initial_pos);
    let fly_entity = commands
        .spawn((
            FlyCamera,
            ShadowLodOrigin,
            Camera3d::default(),
            presenter.anti_aliasing.to_bevy_msaa(),
            // DepthPrepass 配合 terrain_prepass.wesl 硬件 Early-Z 消除 Triplanar PBR 过度绘制（2K +37% FPS）；
            // 实测 Bevy 0.20 原生两阶段 OcclusionCulling 在本开放地形场景下因 Hi-Z 金字塔降采样与双遍间接绘制开销反降帧 8%–22%，暂不启用。
            DepthPrepass,
            Hdr,
            Bloom {
                intensity: 0.14,
                low_frequency_boost: 0.45,
                composite_mode: BloomCompositeMode::Additive,
                prefilter: BloomPrefilter {
                    threshold: 2.25,
                    threshold_softness: 0.18,
                },
                ..Bloom::NATURAL
            },
            Projection::Perspective(PerspectiveProjection {
                fov: std::f32::consts::FRAC_PI_4,
                near: 0.25,
                far: view_config.far_clip(),
                ..default()
            }),
            Tonemapping::AcesFitted,
            DistanceFog {
                color: Color::srgb(0.54, 0.73, 0.90),
                falloff: FogFalloff::Linear {
                    start: fog_start,
                    end: fog_end,
                },
                ..default()
            },
            Transform::from_translation(local_pos).with_rotation(rotation),
            IsDefaultUiCamera,
        ))
        .id();
    apply_fly_camera_aa(&mut commands, fly_entity, presenter.anti_aliasing);

    // RenderLayers::none() 避免 3D Gizmos（选区线框）绘制到 2D 呈现/背景相机，同时保留全屏幕 UI 合成能力。
    commands.spawn((
        PauseBackdropCamera,
        Camera2d,
        Msaa::Off,
        RenderLayers::none(),
        Camera {
            order: 1,
            is_active: false,
            clear_color: ClearColorConfig::Custom(BACKDROP_BG),
            ..default()
        },
    ));

    commands.spawn((
        RenderScaleViewportNode,
        ImageNode {
            image: Handle::default(),
            image_mode: NodeImageMode::Stretch,
            ..default()
        },
        Node {
            position_type: PositionType::Absolute,
            left: Val::Px(0.0),
            top: Val::Px(0.0),
            width: Val::Percent(100.0),
            height: Val::Percent(100.0),
            display: Display::None,
            ..default()
        },
        GlobalZIndex(-100),
        Visibility::Hidden,
    ));

    if let Ok(mut options) = cursor.single_mut() {
        apply_cursor_lock(&mut options, state.cursor_locked);
    }
}

fn sync_view_config_changes(
    view_config: Res<ViewConfig>,
    mut prev: Local<Option<(i64, u8)>>,
    mut camera: Query<(&mut DistanceFog, &mut Projection), With<FlyCamera>>,
    mut primary: Query<&mut Window, With<PrimaryWindow>>,
) {
    let key = (view_config.radius_chunks, view_config.lod_max);
    if *prev == Some(key) {
        return;
    }
    let is_initial = prev.is_none();
    *prev = Some(key);
    if is_initial {
        return;
    }

    let (fog_start, fog_end) = view_config.fog_bounds();
    let far = view_config.far_clip();
    if let Ok((mut fog, mut proj)) = camera.single_mut() {
        fog.falloff = FogFalloff::Linear {
            start: fog_start,
            end: fog_end,
        };
        if let Projection::Perspective(perspective) = &mut *proj {
            perspective.far = far;
        }
    }
    if let Ok(mut window) = primary.single_mut() {
        window.title = view_config.window_title();
    }
}

fn control_look(
    motion: Res<AccumulatedMouseMotion>,
    menu: Option<Res<PauseMenuState>>,
    mut state: ResMut<CameraState>,
    mut camera: Single<&mut Transform, With<FlyCamera>>,
    primary: Query<&Window, With<PrimaryWindow>>,
) {
    let playing = menu.as_deref().is_none_or(PauseMenuState::is_playing);
    let window_focused = primary.single().is_ok_and(|w| w.focused);
    if !state.interactive
        || !playing
        || !window_focused
        || !state.cursor_locked
        || state.just_locked_this_frame
    {
        return;
    }

    if motion.delta != Vec2::ZERO {
        state.yaw -= motion.delta.x * state.look_sensitivity;
        state.pitch = (state.pitch - motion.delta.y * state.look_sensitivity).clamp(-1.54, 1.54);
        camera.rotation = Quat::from_euler(EulerRot::YXZ, state.yaw, state.pitch, 0.0);
    }
}

/// 当相机离锚点过远时整块平移坐标系，确保 `f32` 局部顶点永远保持高精度。
pub fn should_rebase(translation: Vec3) -> Option<[i64; 3]> {
    if translation.abs().max_element() <= REBASE_LIMIT_METERS {
        return None;
    }
    Some([
        (translation.x / CHUNK_SIZE_METERS).floor() as i64,
        (translation.y / CHUNK_SIZE_METERS).floor() as i64,
        (translation.z / CHUNK_SIZE_METERS).floor() as i64,
    ])
}

pub(crate) fn apply_cursor_lock(options: &mut CursorOptions, locked: bool) {
    let (target_grab, target_visible) = if locked {
        (CursorGrabMode::Locked, false)
    } else {
        (CursorGrabMode::None, true)
    };
    if options.grab_mode != target_grab {
        options.grab_mode = target_grab;
    }
    if options.visible != target_visible {
        options.visible = target_visible;
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use bevy::window::WindowResolution;

    use super::*;

    fn setup_camera_pipeline_test_app(
        scale: RenderScale,
        mode: GameMode,
        bg_mode: MenuBgMode,
        with_images: bool,
    ) -> App {
        let mut app = App::new();
        app.init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<AccumulatedMouseMotion>()
            .init_resource::<Time>()
            .insert_resource(ViewConfig::default())
            .insert_resource(CameraState::new(true))
            .insert_resource(RenderScalePresenter::new(scale))
            .insert_resource({
                let mut menu = PauseMenuState::for_mode(mode);
                menu.bg_mode = bg_mode;
                menu
            });
        if with_images {
            app.init_resource::<Assets<Image>>();
        }
        app.world_mut().spawn((
            PrimaryWindow,
            Window {
                focused: true,
                resolution: WindowResolution::new(1280, 720),
                ..default()
            },
            CursorOptions::default(),
        ));
        app.init_resource::<Time<Real>>();
        app.add_plugins(CameraPlugin);
        app.update();
        app
    }

    fn camera_snapshot(
        app: &mut App,
    ) -> (
        bool,
        Option<Handle<Image>>,
        bool,
        bool,
        bool,
        Display,
        Visibility,
    ) {
        let world = app.world_mut();
        let (fly_active, fly_img, fly_default) = {
            let mut q = world.query_filtered::<
                (&Camera, &RenderTarget, Has<IsDefaultUiCamera>),
                (With<FlyCamera>, Without<PauseBackdropCamera>),
            >();
            let (cam, target, d) = q.single(world).unwrap();
            (cam.is_active, target.as_image().cloned(), d)
        };
        let (backdrop_active, backdrop_default) = {
            let mut q = world.query_filtered::<
                (&Camera, Has<IsDefaultUiCamera>),
                (With<PauseBackdropCamera>, Without<FlyCamera>),
            >();
            let (cam, d) = q.single(world).unwrap();
            (cam.is_active, d)
        };
        let (vp_disp, vp_vis) = {
            let mut q =
                world.query_filtered::<(&Node, &Visibility), With<RenderScaleViewportNode>>();
            let (node, vis) = q.single(world).unwrap();
            (node.display, *vis)
        };
        (
            fly_active,
            fly_img,
            fly_default,
            backdrop_active,
            backdrop_default,
            vp_disp,
            vp_vis,
        )
    }

    #[test]
    fn should_render_paused_3d_enforces_29ms_cadence_and_force_refresh() {
        let t0 = Duration::from_secs(1);

        assert!(should_render_paused_3d(None, t0, false));
        assert!(!should_render_paused_3d(
            Some(t0),
            t0 + Duration::from_millis(16),
            false
        ));
        assert!(!should_render_paused_3d(
            Some(t0),
            t0 + Duration::from_millis(28),
            false
        ));
        assert!(should_render_paused_3d(
            Some(t0),
            t0 + Duration::from_millis(29),
            false
        ));
        assert!(should_render_paused_3d(
            Some(t0),
            t0 + Duration::from_millis(31),
            false
        ));
        assert!(should_render_paused_3d(
            Some(t0),
            t0 + Duration::from_millis(50),
            false
        ));
        assert!(should_render_paused_3d(
            Some(t0),
            t0 + Duration::from_millis(1),
            true
        ));
    }

    #[test]
    fn paused_live_3d_decouples_offscreen_30fps_from_high_rate_ui_across_scales() {
        for (scale, expected_size) in [
            (RenderScale::Scale100, (1280, 720)),
            (RenderScale::Scale75, (960, 540)),
        ] {
            let mut app = setup_camera_pipeline_test_app(
                scale,
                GameMode::Paused,
                MenuBgMode::Live30Fps,
                true,
            );

            // 1. 首帧进入 Paused + Live30Fps：FlyCamera 激活渲染 1 帧至离屏纹理，PauseBackdropCamera 为唯一默认 UI 相机。
            let (
                fly_active,
                fly_img,
                fly_default,
                backdrop_active,
                backdrop_default,
                vp_disp,
                vp_vis,
            ) = camera_snapshot(&mut app);
            assert!(fly_active);
            let handle = fly_img.expect("paused live 3d must render to offscreen image");
            assert!(!fly_default);
            assert!(backdrop_active);
            assert!(backdrop_default);
            assert_eq!(vp_disp, Display::Flex);
            assert_eq!(vp_vis, Visibility::Visible);
            let img = app
                .world()
                .resource::<Assets<Image>>()
                .get(&handle)
                .unwrap();
            assert_eq!((img.width(), img.height()), expected_size);
            assert!(
                app.world()
                    .resource::<RenderScalePresenter>()
                    .last_pause_3d_render
                    .is_some()
            );

            // 2. 29ms 窗口内的下一帧（如 UI 悬停/窗口拖拽唤醒）：FlyCamera 休眠 0 3D 渲染开销，UI 相机与离屏画布持续呈现。
            app.world_mut()
                .resource_mut::<Time<Real>>()
                .advance_by(Duration::from_millis(10));
            app.update();
            let (fly_active_2, fly_img_2, fly_def_2, bd_active_2, bd_def_2, vp_disp_2, vp_vis_2) =
                camera_snapshot(&mut app);
            assert!(!fly_active_2);
            assert_eq!(fly_img_2, Some(handle.clone()));
            assert!(!fly_def_2);
            assert!(bd_active_2);
            assert!(bd_def_2);
            assert_eq!(vp_disp_2, Display::Flex);
            assert_eq!(vp_vis_2, Visibility::Visible);

            // 3. 修改 ViewConfig（如切换 View Distance / LOD Quality）：立即唤醒 FlyCamera 刷新 1 帧，随后继续静默。
            app.world_mut().resource_mut::<ViewConfig>().lod_max = 2;
            app.update();
            assert!(camera_snapshot(&mut app).0);
            app.world_mut()
                .resource_mut::<Time<Real>>()
                .advance_by(Duration::from_millis(10));
            app.update();
            assert!(!camera_snapshot(&mut app).0);

            // 4. 经过 >=29ms 间隔后再次唤醒 FlyCamera 刷新 1 帧。
            app.world_mut()
                .resource_mut::<Time<Real>>()
                .advance_by(PAUSED_LIVE_3D_INTERVAL);
            app.update();
            assert!(camera_snapshot(&mut app).0);
        }
    }

    #[test]
    fn resuming_to_playing_at_100_rebinds_fly_camera_to_window_and_drops_offscreen() {
        let mut app = setup_camera_pipeline_test_app(
            RenderScale::Scale100,
            GameMode::Paused,
            MenuBgMode::Live30Fps,
            true,
        );
        // 第 2 帧（10ms < 29ms 窗口内）确认已进入 3D 休眠态且持有离屏纹理。
        app.world_mut()
            .resource_mut::<Time<Real>>()
            .advance_by(Duration::from_millis(10));
        app.update();
        assert!(!camera_snapshot(&mut app).0);
        assert!(
            app.world()
                .resource::<RenderScalePresenter>()
                .offscreen
                .is_some()
        );

        // 切回 Playing @ 100%：FlyCamera 当帧直连 Primary 窗口并拿回唯一 IsDefaultUiCamera，释放离屏纹理。
        app.world_mut().resource_mut::<PauseMenuState>().mode = GameMode::Playing;
        app.update();
        let (fly_active, fly_img, fly_default, backdrop_active, backdrop_default, vp_disp, vp_vis) =
            camera_snapshot(&mut app);
        assert!(fly_active);
        assert!(fly_img.is_none());
        assert!(fly_default);
        assert!(!backdrop_active);
        assert!(!backdrop_default);
        assert_eq!(vp_disp, Display::None);
        assert_eq!(vp_vis, Visibility::Hidden);
        let presenter = app.world().resource::<RenderScalePresenter>();
        assert!(presenter.offscreen.is_none());
        assert_eq!(presenter.allocated_size, (0, 0));
        assert!(presenter.last_pause_3d_render.is_none());
        assert!(presenter.paused_3d_ema_ms.is_none());
        assert!(!presenter.three_d_disabled);
    }

    #[test]
    fn paused_3d_rate_telemetry_tracks_live30_eco_and_playing() {
        let t0 = Duration::from_secs(1);
        let initial = update_paused_3d_ema(None, None, t0);
        assert!((initial - 29.0).abs() < 1e-6);
        let next = update_paused_3d_ema(Some(initial), Some(t0), t0 + Duration::from_millis(39));
        assert!((next - 31.0).abs() < 1e-6);

        let mut app = setup_camera_pipeline_test_app(
            RenderScale::Scale100,
            GameMode::Paused,
            MenuBgMode::Live30Fps,
            true,
        );
        let p = app.world().resource::<RenderScalePresenter>();
        assert!(!p.three_d_disabled);
        assert!(p.paused_3d_ema_ms.is_some());

        app.world_mut().resource_mut::<PauseMenuState>().bg_mode = MenuBgMode::EcoOff;
        app.update();
        let p = app.world().resource::<RenderScalePresenter>();
        assert!(p.three_d_disabled);
        assert!(p.paused_3d_ema_ms.is_none());

        app.world_mut().resource_mut::<PauseMenuState>().mode = GameMode::Playing;
        app.update();
        let p = app.world().resource::<RenderScalePresenter>();
        assert!(!p.three_d_disabled);
        assert!(p.paused_3d_ema_ms.is_none());
    }

    #[test]
    fn paused_live_3d_without_image_assets_falls_back_cleanly_to_direct_fly_camera() {
        let mut app = setup_camera_pipeline_test_app(
            RenderScale::Scale100,
            GameMode::Paused,
            MenuBgMode::Live30Fps,
            false,
        );
        let (fly_active, fly_img, fly_default, backdrop_active, backdrop_default, vp_disp, vp_vis) =
            camera_snapshot(&mut app);
        assert!(fly_active);
        assert!(fly_img.is_none());
        assert!(fly_default);
        assert!(!backdrop_active);
        assert!(!backdrop_default);
        assert_eq!(vp_disp, Display::None);
        assert_eq!(vp_vis, Visibility::Hidden);
    }

    #[test]
    fn fly_camera_spawns_depth_prepass_and_syncs_msaa_dynamically() {
        use bevy::render::occlusion_culling::OcclusionCulling;

        let mut app = setup_camera_pipeline_test_app(
            RenderScale::Scale100,
            GameMode::Paused,
            MenuBgMode::Live30Fps,
            true,
        );

        let fly_msaa = |app: &mut App| -> Msaa {
            let world = app.world_mut();
            let mut q = world.query_filtered::<&Msaa, With<FlyCamera>>();
            *q.single(world).unwrap()
        };
        let backdrop_msaa = |app: &mut App| -> Msaa {
            let world = app.world_mut();
            let mut q = world.query_filtered::<&Msaa, With<PauseBackdropCamera>>();
            *q.single(world).unwrap()
        };

        {
            let world = app.world_mut();
            let mut q = world.query_filtered::<(
                Has<DepthPrepass>,
                Has<OcclusionCulling>,
                Has<Hdr>,
                Has<Bloom>,
            ), With<FlyCamera>>();
            let (has_prepass, has_occlusion, has_hdr, has_bloom) = q.single(world).unwrap();
            assert!(has_prepass);
            assert!(!has_occlusion);
            assert!(has_hdr);
            assert!(has_bloom);

            let mut bq =
                world.query_filtered::<(Has<Hdr>, Has<Bloom>), With<PauseBackdropCamera>>();
            let (bg_hdr, bg_bloom) = bq.single(world).unwrap();
            assert!(!bg_hdr);
            assert!(!bg_bloom);
        }
        assert_eq!(fly_msaa(&mut app), Msaa::Off);
        assert_eq!(backdrop_msaa(&mut app), Msaa::Off);
        {
            let world = app.world_mut();
            let mut q = world.query_filtered::<(
                Has<Smaa>,
                Has<TemporalAntiAliasing>,
                Has<ContrastAdaptiveSharpening>,
                Has<DepthPrepass>,
            ), With<FlyCamera>>();
            let (has_smaa, has_taa, has_cas, has_depth) = q.single(world).unwrap();
            assert!(has_smaa);
            assert!(!has_taa);
            assert!(!has_cas);
            assert!(has_depth);
        }

        // 29ms 窗口内修改 AntiAliasing 应立即同步 FlyCamera AA 组件并唤醒 1 帧背景刷新，同时保持 PauseBackdropCamera 为 Off。
        app.update();
        assert!(!camera_snapshot(&mut app).0);

        app.world_mut()
            .resource_mut::<RenderScalePresenter>()
            .anti_aliasing = AntiAliasing::Taa;
        app.update();
        assert_eq!(fly_msaa(&mut app), Msaa::Off);
        assert!(camera_snapshot(&mut app).0);
        {
            let world = app.world_mut();
            let mut q = world.query_filtered::<(
                Has<Smaa>,
                Has<TemporalAntiAliasing>,
                Has<ContrastAdaptiveSharpening>,
                Has<MotionVectorPrepass>,
                Has<DepthPrepass>,
            ), With<FlyCamera>>();
            let (has_smaa, has_taa, has_cas, has_mv, has_depth) = q.single(world).unwrap();
            assert!(!has_smaa);
            assert!(has_taa);
            assert!(has_cas);
            assert!(has_mv);
            assert!(has_depth);
        }

        app.world_mut()
            .resource_mut::<RenderScalePresenter>()
            .anti_aliasing = AntiAliasing::Msaa4x;
        app.update();
        assert_eq!(fly_msaa(&mut app), Msaa::Sample4);
        assert_eq!(backdrop_msaa(&mut app), Msaa::Off);
        assert!(camera_snapshot(&mut app).0);
        {
            let world = app.world_mut();
            let mut q = world.query_filtered::<(
                Has<Smaa>,
                Has<TemporalAntiAliasing>,
                Has<TemporalJitter>,
                Has<MotionVectorPrepass>,
                Has<ContrastAdaptiveSharpening>,
                Has<DepthPrepass>,
            ), With<FlyCamera>>();
            let (has_smaa, has_taa, has_jitter, has_mv, has_cas, has_depth) =
                q.single(world).unwrap();
            assert!(!has_smaa);
            assert!(!has_taa);
            assert!(!has_jitter);
            assert!(!has_mv);
            assert!(!has_cas);
            assert!(has_depth);
        }

        app.world_mut()
            .resource_mut::<RenderScalePresenter>()
            .anti_aliasing = AntiAliasing::Msaa2x;
        app.update();
        assert_eq!(fly_msaa(&mut app), Msaa::Sample2);
        assert_eq!(backdrop_msaa(&mut app), Msaa::Off);
        assert!(camera_snapshot(&mut app).0);

        app.world_mut()
            .resource_mut::<RenderScalePresenter>()
            .anti_aliasing = AntiAliasing::Off;
        app.update();
        assert_eq!(fly_msaa(&mut app), Msaa::Off);
        assert_eq!(backdrop_msaa(&mut app), Msaa::Off);
        assert!(camera_snapshot(&mut app).0);
    }

    #[test]
    fn offscreen_render_image_has_gpu_debug_labels_and_fog_shadow_decoupled_from_lod() {
        let img = create_offscreen_render_image(1280, 720);
        assert_eq!(
            img.texture_descriptor.label,
            Some("verdantor_render_scale_offscreen")
        );
        assert_eq!(
            img.texture_view_descriptor.as_ref().and_then(|v| v.label),
            Some("verdantor_render_scale_offscreen_view")
        );
        assert!(matches!(
            &img.sampler,
            ImageSampler::Descriptor(desc)
                if desc.label.as_deref() == Some("verdantor_render_scale_offscreen_sampler")
        ));

        let l0_256m = ViewConfig {
            radius_chunks: 16,
            lod_max: 0,
            lod_quality: LodQuality::Medium,
        };
        let l1_256m = ViewConfig {
            radius_chunks: 8,
            lod_max: 1,
            lod_quality: LodQuality::Medium,
        };
        assert_eq!(
            l0_256m.effective_radius_meters(),
            l1_256m.effective_radius_meters()
        );
        assert_eq!(l0_256m.fog_bounds(), l1_256m.fog_bounds());
        assert_eq!(l0_256m.shadow_max_distance(), l1_256m.shadow_max_distance());
    }
}
