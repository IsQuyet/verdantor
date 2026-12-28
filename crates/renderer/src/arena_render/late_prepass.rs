//! 复检后只补画主视图的地形桶，保留首遍网格、其他 NonMesh 及背景运动矢量。
use bevy::camera::{MainPassResolutionOverride, Viewport};
use bevy::core_pipeline::prepass::{Opaque3dPrepass, ViewPrepassTextures};
use bevy::prelude::*;
use bevy::render::camera::ExtractedCamera;
use bevy::render::diagnostic::RecordDiagnostics;
use bevy::render::render_phase::{
    BinnedPhaseItem, DrawFunctions, PhaseItemExtraIndex, TrackedRenderPass, ViewBinnedRenderPhases,
};
use bevy::render::render_resource::{CommandEncoder, LoadOp, RenderPassDescriptor, StoreOp};
use bevy::render::renderer::{RenderContext, RenderDevice, ViewQuery};
use bevy::render::texture::ColorAttachment;
use bevy::render::view::{ExtractedView, ViewDepthStencilTexture};

use super::{DrawTerrainArenaLatePrepass, DrawTerrainArenaPrepass, TerrainIndirectState};

pub(crate) const LATE_PREPASS_LABEL: &str = "terrain_late_prepass";

type PrepassView = (
    &'static ExtractedCamera,
    &'static ExtractedView,
    &'static ViewDepthStencilTexture,
    &'static ViewPrepassTextures,
    Option<&'static MainPassResolutionOverride>,
);

pub(crate) fn draw_late_prepass(
    world: &World,
    view: ViewQuery<PrepassView>,
    state: Res<TerrainIndirectState>,
    phases: Res<ViewBinnedRenderPhases<Opaque3dPrepass>>,
    mut context: RenderContext,
) {
    let entity = view.entity();
    let Some(gpu) = &state.0 else { return };
    let Some((camera, index)) = gpu.main else {
        return;
    };
    if camera != entity || gpu.late_buffers(index).is_none() {
        return;
    }
    let (camera, extracted, depth, textures, resolution) = view.into_inner();
    let Some(phase) = phases.get(&extracted.retained_view_entity) else {
        return;
    };
    let mut functions = world.resource::<DrawFunctions<Opaque3dPrepass>>().write();
    let early = functions.id::<DrawTerrainArenaPrepass>();
    let late = functions.id::<DrawTerrainArenaLatePrepass>();
    let mut bins = phase
        .non_mesh_items
        .iter()
        .filter(|((key, _), _)| key.draw_function == early)
        .peekable();
    if bins.peek().is_none() {
        return;
    }

    let draw = functions.get_mut(late).unwrap();
    draw.prepare(world);
    let diagnostics = context.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let mut pass = begin_pass(world.resource(), context.command_encoder(), depth, textures);
    let span = diagnostics.pass_span(&mut pass, LATE_PREPASS_LABEL);
    if let Some(viewport) =
        Viewport::from_viewport_and_override(camera.viewport.as_ref(), resolution)
    {
        pass.set_camera_viewport(&viewport);
    }
    // 与 Bevy 的 NonMesh 调用约定一致。沿用首遍的管线和代理实体，仅切换命令缓冲。
    for ((key, bin), items) in bins {
        for (&main, &proxy) in items.entities.iter() {
            let item = Opaque3dPrepass::new(
                key.clone(),
                bin.clone(),
                (proxy, main),
                0..1,
                PhaseItemExtraIndex::None,
            );
            if let Err(err) = draw.draw(world, &mut pass, entity, &item) {
                error!("地形复检预通道绘制失败 {err:?}");
            }
        }
    }
    span.end(&mut pass);
    drop(pass);
    refresh_depth_copy(context.command_encoder(), depth, textures);
}

pub(super) fn begin_pass<'a>(
    device: &RenderDevice,
    encoder: &'a mut CommandEncoder,
    depth: &ViewDepthStencilTexture,
    textures: &ViewPrepassTextures,
) -> TrackedRenderPass<'a> {
    // 与 Opaque3dPrepass 的四个槽位对齐。纯深度管线没有片元输出。
    let colors = [
        textures
            .normal
            .as_ref()
            .map(ColorAttachment::get_attachment),
        textures
            .motion_vectors
            .as_ref()
            .map(ColorAttachment::get_attachment),
        None,
        None,
    ];
    let colors = if colors.iter().all(Option::is_none) {
        &[][..]
    } else {
        &colors[..]
    };
    // Bevy 在首遍取得附件时已经消费 clear，后续 get_attachment 自动使用 Load。
    let attachment = depth.get_attachment(StoreOp::Store);
    debug_assert!(matches!(attachment.depth_ops, Some(ops) if matches!(ops.load, LoadOp::Load)));
    debug_assert!(
        colors
            .iter()
            .flatten()
            .all(|c| matches!(c.ops.load, LoadOp::Load))
    );
    let pass = encoder.begin_render_pass(&RenderPassDescriptor {
        label: Some(LATE_PREPASS_LABEL),
        color_attachments: colors,
        depth_stencil_attachment: Some(attachment),
        ..default()
    });
    TrackedRenderPass::new(device, pass)
}

pub(super) fn refresh_depth_copy(
    encoder: &mut CommandEncoder,
    depth: &ViewDepthStencilTexture,
    textures: &ViewPrepassTextures,
) {
    if let Some(copy) = &textures.depth {
        encoder.copy_texture_to_texture(
            depth.texture().as_image_copy(),
            copy.texture.texture.as_image_copy(),
            textures.size,
        );
    }
}
