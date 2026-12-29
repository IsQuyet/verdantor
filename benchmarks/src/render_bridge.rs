use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use bevy::ecs::system::NonSendMarker;
use bevy::prelude::*;
use bevy::render::Extract;
use bevy::render::renderer::{RenderAdapter, RenderAdapterInfo, RenderInstance};
use bevy::render::view::Msaa;
use bevy::render::view::window::{ExtractedWindow, SurfaceData};
use bevy::window::{PresentMode, PrimaryWindow, WindowMode};
use bevy_framepace::Limiter;

#[cfg(feature = "gpu-timing")]
use super::runner::BenchRunner;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum ResolvedPresentMode {
    #[default]
    Unknown,
    Immediate,
    Mailbox,
    Fifo,
    FifoRelaxed,
}

impl ResolvedPresentMode {
    #[inline]
    fn from_debug_name(name: &str) -> Option<Self> {
        match name {
            "Immediate" => Some(Self::Immediate),
            "Mailbox" => Some(Self::Mailbox),
            "Fifo" => Some(Self::Fifo),
            "FifoRelaxed" => Some(Self::FifoRelaxed),
            _ => None,
        }
    }

    #[inline]
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Unknown => "Unknown",
            Self::Immediate => "Immediate",
            Self::Mailbox => "Mailbox",
            Self::Fifo => "Fifo",
            Self::FifoRelaxed => "FifoRelaxed",
        }
    }

    #[inline]
    pub(super) const fn is_known(self) -> bool {
        !matches!(self, Self::Unknown)
    }

    #[inline]
    pub(super) const fn caps_frame_rate(self) -> Option<bool> {
        match self {
            Self::Immediate | Self::Mailbox => Some(false),
            Self::Fifo | Self::FifoRelaxed => Some(true),
            Self::Unknown => None,
        }
    }
}

/// 窗口 swapchain 配置键：与 `bevy_render-0.20.1/src/view/window/mod.rs:352-358,453-468`
/// 触发 `create_surfaces` 重选 `PresentMode` 的输入完全对齐（窗口实体 + 物理尺寸 + 请求模式）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SurfacePresentModeKey {
    pub(super) window_entity: Entity,
    pub(super) physical_width: u32,
    pub(super) physical_height: u32,
    pub(super) requested_mode: PresentMode,
}

impl SurfacePresentModeKey {
    #[inline]
    pub(super) fn from_window(window_entity: Entity, window: &Window) -> Self {
        Self {
            window_entity,
            physical_width: window.physical_width().max(1),
            physical_height: window.physical_height().max(1),
            requested_mode: window.present_mode,
        }
    }
}

/// 严格对齐 `bevy_render-0.20.1/src/view/window/mod.rs:472-512` 的回退优先级，
/// 根据 swapchain 实际支持的 `SurfaceCapabilities.present_modes` 计算生效的呈现模式。
pub(super) fn resolve_present_mode_from_supported(
    requested: PresentMode,
    supported: &[ResolvedPresentMode],
) -> ResolvedPresentMode {
    let fallbacks: &[ResolvedPresentMode] = match requested {
        PresentMode::AutoVsync => &[ResolvedPresentMode::FifoRelaxed, ResolvedPresentMode::Fifo],
        PresentMode::AutoNoVsync => &[
            ResolvedPresentMode::Immediate,
            ResolvedPresentMode::Mailbox,
            ResolvedPresentMode::Fifo,
        ],
        PresentMode::Mailbox => &[
            ResolvedPresentMode::Mailbox,
            ResolvedPresentMode::Immediate,
            ResolvedPresentMode::Fifo,
        ],
        PresentMode::Immediate => &[ResolvedPresentMode::Immediate, ResolvedPresentMode::Fifo],
        PresentMode::Fifo => &[ResolvedPresentMode::Fifo],
        PresentMode::FifoRelaxed => &[ResolvedPresentMode::FifoRelaxed, ResolvedPresentMode::Fifo],
    };
    fallbacks
        .iter()
        .copied()
        .find(|candidate| supported.contains(candidate))
        .unwrap_or(ResolvedPresentMode::Unknown)
}

fn probe_winit_surface_present_mode(
    window_entity: Entity,
    requested: PresentMode,
    instance: &RenderInstance,
    adapter: &RenderAdapter,
) -> ResolvedPresentMode {
    bevy::winit::WINIT_WINDOWS.with(|cell| {
        let Ok(winit_windows) = cell.try_borrow() else {
            return ResolvedPresentMode::Unknown;
        };
        let Some(winit_window) = winit_windows.get_window(window_entity) else {
            return ResolvedPresentMode::Unknown;
        };
        let Ok(surface) = instance.create_surface(&**winit_window) else {
            return ResolvedPresentMode::Unknown;
        };
        let caps = surface.get_capabilities(adapter);
        let supported: Vec<ResolvedPresentMode> = caps
            .present_modes
            .iter()
            .filter_map(|mode| ResolvedPresentMode::from_debug_name(&format!("{mode:?}")))
            .collect();
        resolve_present_mode_from_supported(requested, &supported)
    })
}

#[derive(Debug, Clone, Default)]
pub(super) struct GpuAdapterDetails {
    pub(super) name: String,
    pub(super) backend: String,
    pub(super) driver: String,
}

#[derive(Debug, Default)]
pub(super) struct BenchRenderBridgeInner {
    pub(super) adapter: OnceLock<GpuAdapterDetails>,
    pub(super) has_render_app: AtomicBool,
    resolved_present_mode: Mutex<Option<(SurfacePresentModeKey, ResolvedPresentMode)>>,
}

#[derive(Resource, Clone, Default)]
pub(super) struct SharedGpuAdapterDetails(pub(super) Arc<BenchRenderBridgeInner>);

impl SharedGpuAdapterDetails {
    #[inline]
    pub(super) fn has_render_app(&self) -> bool {
        self.0.has_render_app.load(Ordering::Acquire)
    }

    pub(super) fn set_resolved_present_mode(
        &self,
        key: SurfacePresentModeKey,
        resolved: ResolvedPresentMode,
    ) {
        if let Ok(mut guard) = self.0.resolved_present_mode.lock() {
            *guard = Some((key, resolved));
        }
    }

    pub(super) fn clear_resolved_present_mode(&self) {
        if let Ok(mut guard) = self.0.resolved_present_mode.lock() {
            *guard = None;
        }
    }

    pub(super) fn resolved_present_mode_for(
        &self,
        key: Option<SurfacePresentModeKey>,
    ) -> ResolvedPresentMode {
        let Some(key) = key else {
            return ResolvedPresentMode::Unknown;
        };
        self.0
            .resolved_present_mode
            .lock()
            .ok()
            .and_then(|guard| {
                guard
                    .as_ref()
                    .filter(|(cached_key, _)| *cached_key == key)
                    .map(|(_, resolved)| *resolved)
            })
            .unwrap_or(ResolvedPresentMode::Unknown)
    }

    pub(super) fn refresh_present_mode(
        &self,
        key: SurfacePresentModeKey,
        surface_reconfiguring: bool,
        probe: impl FnOnce() -> ResolvedPresentMode,
    ) -> ResolvedPresentMode {
        if !surface_reconfiguring {
            let cached = self.resolved_present_mode_for(Some(key));
            if cached.is_known() {
                return cached;
            }
        }
        self.set_resolved_present_mode(key, ResolvedPresentMode::Unknown);
        let resolved = probe();
        self.set_resolved_present_mode(key, resolved);
        resolved
    }
}

pub(super) fn collect_bench_adapter_details(
    info: Option<Res<RenderAdapterInfo>>,
    render_instance: Option<Res<RenderInstance>>,
    render_adapter: Option<Res<RenderAdapter>>,
    primary_windows: Extract<Query<(Entity, &Window), With<PrimaryWindow>>>,
    extracted_surfaces: Query<(&ExtractedWindow, Has<SurfaceData>), With<PrimaryWindow>>,
    shared: Res<SharedGpuAdapterDetails>,
    _main_thread: NonSendMarker,
) {
    if let Some(info) = info {
        shared.0.adapter.get_or_init(|| GpuAdapterDetails {
            name: info.name.clone(),
            backend: format!("{:?}", info.backend),
            driver: info.driver.clone(),
        });
    }
    let Ok((window_entity, window)) = primary_windows.single() else {
        shared.clear_resolved_present_mode();
        return;
    };
    let key = SurfacePresentModeKey::from_window(window_entity, window);
    let surface_reconfiguring = match extracted_surfaces.single() {
        Ok((extracted, has_surface)) => {
            !has_surface
                || extracted.size_changed
                || extracted.present_mode_changed
                || extracted.physical_width != key.physical_width
                || extracted.physical_height != key.physical_height
                || extracted.present_mode != key.requested_mode
        }
        Err(_) => true,
    };
    let (Some(instance), Some(adapter)) = (render_instance.as_deref(), render_adapter.as_deref())
    else {
        shared.refresh_present_mode(key, surface_reconfiguring, || ResolvedPresentMode::Unknown);
        return;
    };
    shared.refresh_present_mode(key, surface_reconfiguring, || {
        probe_winit_surface_present_mode(window_entity, key.requested_mode, instance, adapter)
    });
}

#[cfg(feature = "gpu-timing")]
#[derive(Resource, Default)]
pub(super) struct ExtractedBenchGpuPhaseTag(pub(super) u32);

#[cfg(feature = "gpu-timing")]
pub(super) fn extract_bench_gpu_phase_tag(
    runner: bevy::render::Extract<Option<Res<BenchRunner>>>,
    mut extracted: ResMut<ExtractedBenchGpuPhaseTag>,
) {
    extracted.0 = runner
        .as_deref()
        .map_or(0, BenchRunner::active_gpu_phase_tag);
}

#[cfg(feature = "gpu-timing")]
pub(super) fn record_bench_gpu_phase_tag(
    extracted: Res<ExtractedBenchGpuPhaseTag>,
    recorder: Option<Res<bevy::render::diagnostic::DiagnosticsRecorder>>,
    render_device: Res<bevy::render::renderer::RenderDevice>,
    render_queue: Res<bevy::render::renderer::RenderQueue>,
    mut pending_buffers: ResMut<bevy::render::renderer::PendingCommandBuffers>,
    mut tag_buffer: Local<Option<bevy::render::render_resource::Buffer>>,
) {
    use bevy::render::diagnostic::RecordDiagnostics;
    use bevy::render::render_resource::{
        BufferDescriptor, BufferUsages, CommandEncoderDescriptor, WgpuFeatures,
    };

    let Some(recorder) = recorder else {
        return;
    };
    if !render_device
        .features()
        .contains(WgpuFeatures::TIMESTAMP_QUERY)
    {
        return;
    }
    let buf = tag_buffer.get_or_insert_with(|| {
        render_device.create_buffer(&BufferDescriptor {
            label: Some("verdantor_bench_gpu_phase_tag_src"),
            size: 4,
            usage: BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });
    render_queue.write_buffer(buf, 0, &extracted.0.to_le_bytes());
    let mut encoder = render_device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("verdantor_bench_gpu_phase_tag_encoder"),
    });
    recorder.record_u32(
        &mut encoder,
        &buf.slice(..),
        renderer::telemetry::BENCH_GPU_PHASE_TAG_NAME,
    );
    pending_buffers.push_encoder(encoder, "verdantor_bench_gpu_phase_tag");
}

#[inline]
const fn present_mode_always_caps_frame_rate(mode: PresentMode) -> bool {
    matches!(
        mode,
        PresentMode::AutoVsync | PresentMode::Fifo | PresentMode::FifoRelaxed
    )
}

#[inline]
pub(super) const fn effective_vsync_state(
    requested: Option<PresentMode>,
    resolved: ResolvedPresentMode,
) -> Option<bool> {
    match resolved.caps_frame_rate() {
        Some(capped) => Some(capped),
        None => match requested {
            Some(mode) if present_mode_always_caps_frame_rate(mode) => Some(true),
            _ => None,
        },
    }
}

#[inline]
pub(super) fn framepace_limiter_is_capped(limiter: &Limiter) -> bool {
    match limiter {
        Limiter::Off => false,
        Limiter::Auto => true,
        Limiter::Manual(duration) => !duration.is_zero(),
    }
}

pub(super) fn format_framepace_limiter_effective(limiter: &Limiter) -> String {
    match limiter {
        Limiter::Off => "unlimited".to_owned(),
        Limiter::Auto => "auto".to_owned(),
        Limiter::Manual(duration) if duration.is_zero() => "unlimited".to_owned(),
        Limiter::Manual(duration) => {
            let fps = 1.0 / duration.as_secs_f64();
            let rounded = fps.round();
            if (fps - rounded).abs() < 1e-3 && rounded >= 1.0 {
                format!("{}", rounded as u32)
            } else {
                format!("{fps:.2}")
            }
        }
    }
}

#[inline]
pub(super) const fn format_msaa_effective(msaa: Msaa) -> &'static str {
    match msaa {
        Msaa::Off => "Off",
        Msaa::Sample2 => "2x",
        Msaa::Sample4 => "4x",
        Msaa::Sample8 => "8x",
    }
}

pub(super) fn window_mode_label(mode: WindowMode) -> &'static str {
    match mode {
        WindowMode::BorderlessFullscreen(_) => "Borderless",
        WindowMode::Fullscreen(_, _) => "Fullscreen",
        WindowMode::Windowed => "Windowed",
    }
}
