//! 在真实复检命令上使用可辨识的测试片元，检查补画前后两个像素的全部附件。
use super::*;
use crate::arena_render::late_prepass::{begin_pass, refresh_depth_copy};
use bevy::core_pipeline::prepass::{
    MOTION_VECTOR_PREPASS_FORMAT, NORMAL_PREPASS_FORMAT, ViewPrepassTextures,
    prepass_target_descriptors,
};
use bevy::render::render_resource::{
    DynamicBindGroupEntries, IndexFormat, RawFragmentState, RenderPipeline,
};
use bevy::render::texture::{ColorAttachment, DepthStencilAttachment};

fn pipeline_for_probe(device: &RenderDevice, samples: u32, colors: bool) -> RenderPipeline {
    let module = device.create_and_validate_shader_module(ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::Wgsl(
            "
            @vertex fn vertex(@builtin(vertex_index) i: u32, @builtin(instance_index) slot: u32)
                -> @builtin(position) vec4f {
                let corners = array(vec2f(-1,-1), vec2f(3,-1), vec2f(-1,3));
                return vec4f(corners[i], select(0.25, 0.5, slot == 1u), 1);
            }
            struct Output { @location(0) normal: vec4f, @location(1) motion: vec2f }
            @fragment fn fragment() -> Output {
                return Output(vec4f(1,0,0,1), vec2f(-0.5,0.25));
            }"
            .into(),
        ),
    });
    let targets = prepass_target_descriptors(colors, colors, false);
    device.create_render_pipeline(&RawRenderPipelineDescriptor {
        label: None,
        layout: None,
        multiview_mask: None,
        cache: None,
        primitive: default(),
        vertex: RawVertexState {
            module: &module,
            entry_point: None,
            buffers: &[],
            compilation_options: default(),
        },
        fragment: colors.then_some(RawFragmentState {
            module: &module,
            entry_point: None,
            targets: &targets,
            compilation_options: default(),
        }),
        depth_stencil: Some(DepthStencilState {
            format: TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(CompareFunction::GreaterEqual),
            stencil: default(),
            bias: default(),
        }),
        multisample: MultisampleState {
            count: samples,
            ..default()
        },
    })
}

pub(super) fn draw(
    device: &RenderDevice,
    encoder: &mut CommandEncoder,
    source: &CachedTexture,
    gpu: &GpuCulling,
    pools: &TerrainGpuPools,
    colors: bool,
) -> Buffer {
    let size = source.texture.size();
    let samples = source.texture.sample_count();
    let texture = |format| {
        let texture = device.create_texture(&TextureDescriptor {
            label: None,
            size,
            sample_count: samples,
            mip_level_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsages::TEXTURE_BINDING
                | TextureUsages::RENDER_ATTACHMENT
                | TextureUsages::COPY_DST,
            view_formats: &[],
        });
        CachedTexture {
            default_view: texture.create_view(&default()),
            texture,
        }
    };
    let color = |format| {
        ColorAttachment::new(
            texture(format),
            None,
            None,
            Some(LinearRgba::new(0., 1., 0., 1.).into()),
        )
    };
    let depth = ViewDepthStencilTexture::new(source.clone(), None, None);
    let textures = ViewPrepassTextures {
        depth: Some(DepthStencilAttachment::new(
            texture(TextureFormat::Depth32Float),
            None,
            None,
            None,
        )),
        normal: colors.then(|| color(NORMAL_PREPASS_FORMAT)),
        motion_vectors: colors.then(|| color(MOTION_VECTOR_PREPASS_FORMAT)),
        deferred: None,
        deferred_lighting_pass_id: None,
        size,
    };
    // 首遍写绿色，主深度已有 0.75 的遮挡面，仅右下角最后一个样本为 0。
    if let (Some(normal), Some(motion)) = (&textures.normal, &textures.motion_vectors) {
        encoder.begin_render_pass(&RenderPassDescriptor {
            color_attachments: &[Some(normal.get_attachment()), Some(motion.get_attachment())],
            ..default()
        });
    }
    refresh_depth_copy(encoder, &depth, &textures);
    let pipeline = pipeline_for_probe(device, samples, colors);
    let batch = &gpu.batches[0];
    let indices = pools.index_buffers[batch.index_pool as usize]
        .as_ref()
        .unwrap();
    {
        let mut pass = begin_pass(device, encoder, &depth, &textures);
        pass.set_render_pipeline(&pipeline);
        pass.set_index_buffer(indices.slice(..), IndexFormat::Uint16);
        batch.draw_indirect(&mut pass, gpu.mode, gpu.late_buffers(0).unwrap());
    }
    refresh_depth_copy(encoder, &depth, &textures);
    read_attachments(device, encoder, source, &textures)
}

fn read_attachments(
    device: &RenderDevice,
    encoder: &mut CommandEncoder,
    source: &CachedTexture,
    textures: &ViewPrepassTextures,
) -> Buffer {
    let samples = source.texture.sample_count();
    let kind = if samples == 1 {
        "texture_depth_2d"
    } else {
        "texture_depth_multisampled_2d"
    };
    let size = if textures.normal.is_some() { 48 } else { 16 };
    let output = device.create_buffer(&BufferDescriptor {
        label: None,
        size,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let mut entries = DynamicBindGroupEntries::sequential((
        &source.default_view,
        textures.depth_only_view().unwrap(),
        output.as_entire_binding(),
    ));
    let (declarations, read_colors) = if let (Some(normal), Some(motion)) =
        (textures.normal_view(), textures.motion_vectors_view())
    {
        entries = entries.extend_sequential((normal, motion));
        (
            "@group(0) @binding(3) var normal: texture_2d<f32>;
          @group(0) @binding(4) var motion: texture_2d<f32>;",
            "result[i + 1u] = vec4f(textureLoad(normal, p, 0).xy, textureLoad(motion, p, 0).xy);",
        )
    } else {
        ("", "")
    };
    let module = device.create_and_validate_shader_module(ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::Wgsl(
            format!(
                "
            @group(0) @binding(0) var depth: {kind};
            @group(0) @binding(1) var snapshot: {kind};
            @group(0) @binding(2) var<storage, read_write> result: array<vec4f>;
            {declarations}
            @compute @workgroup_size(1) fn probe() {{
                for (var i = 0u; i < 2u; i++) {{
                    let p = (textureDimensions(depth) - 1u) * i;
                    let z = textureLoad(depth, p, {sample});
                    let copy = textureLoad(snapshot, p, {sample});
                    result[0][2u * i] = z;
                    result[0][2u * i + 1u] = copy;
                    {read_colors}
                }}
            }}",
                sample = samples - 1
            )
            .into(),
        ),
    });
    let pipeline = pipeline(device, &module, "probe");
    let group = device.create_bind_group(None, &pipeline.get_bind_group_layout(0).into(), &entries);
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    let staging = device.create_buffer(&BufferDescriptor {
        label: None,
        size,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    encoder.copy_buffer_to_buffer(&output, 0, &staging, 0, size);
    staging
}

pub(super) fn verify(device: &RenderDevice, staging: Buffer) {
    let slice = staging.slice(..);
    slice.map_async(MapMode::Read, |r| r.unwrap());
    device.poll(PollType::wait_indefinitely()).unwrap();
    let bytes = slice.get_mapped_range().unwrap();
    let values: Vec<_> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert_eq!(&values[..4], &[0.75, 0.75, 0.5, 0.5]);
    if values.len() > 4 {
        assert_eq!(&values[4..], &[0., 1., 0., 1., 1., 0., -0.5, 0.25]);
    }
}
