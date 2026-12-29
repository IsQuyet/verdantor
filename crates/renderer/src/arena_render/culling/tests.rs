use super::*;
use crate::arena::{TerrainArenaBridge, TerrainSlotGpu};
use bevy::render::render_resource::{
    BufferDescriptor, CompareFunction, DepthStencilState, Extent3d, LoadOp, MapMode,
    MultisampleState, Operations, PollType, RawRenderPipelineDescriptor, RawVertexState,
    RenderPassDepthStencilAttachment, RenderPassDescriptor, StoreOp, TextureDescriptor,
    TextureDimension, TextureFormat,
};
use bevy::render::renderer::initialize_renderer;
use voxel::ChunkCoord;

mod prepass;

#[test]
fn backend_requires_indirect_instances_and_guards_dx12_count() {
    let flags = DownlevelFlags::COMPUTE_SHADERS | DownlevelFlags::INDIRECT_EXECUTION;
    let first = WgpuFeatures::INDIRECT_FIRST_INSTANCE;
    let count = WgpuFeatures::MULTI_DRAW_INDIRECT_COUNT;
    for backend in [Backends::VULKAN, Backends::DX12, Backends::METAL] {
        assert_eq!(indirect_mode(backend, count, flags), None);
        assert_eq!(indirect_mode(backend, first, DownlevelFlags::empty()), None);
        assert_eq!(
            indirect_mode(backend, first, flags),
            Some(IndirectMode::Fixed)
        );
        assert_eq!(
            indirect_mode(backend, first | count, flags),
            Some(if backend == Backends::DX12 {
                IndirectMode::Fixed
            } else {
                IndirectMode::Count
            })
        );
    }
}

#[test]
fn culling_matches_vertex_shader_coordinates_and_indirect_layout() {
    fn function<'a>(source: &'a str, name: &str) -> &'a str {
        source
            .split_once(name)
            .unwrap()
            .1
            .split_once('}')
            .unwrap()
            .0
    }
    for vertex in [
        include_str!("../../terrain.wesl"),
        include_str!("../../terrain_prepass.wesl"),
    ] {
        for name in [
            "struct TerrainSlot {",
            "struct TerrainFrameUniform {",
            "fn sub_i64_to_f32(",
            "fn slot_translation_rel_anchor(",
        ] {
            assert_eq!(function(SHADER, name), function(vertex, name));
        }
    }
    for (name, value) in [
        ("FLAG_ACTIVE", TerrainSlotGpu::FLAG_ACTIVE),
        ("FLAG_INDEX_U32", TerrainSlotGpu::FLAG_INDEX_U32),
        ("FLAG_CASTS_SHADOW", TerrainSlotGpu::FLAG_CASTS_SHADOW),
        ("SKIP_NEAR_PLANE", SKIP_NEAR_PLANE),
        ("REQUIRE_CASTS_SHADOW", REQUIRE_CASTS_SHADOW),
        ("FIXED_COUNT", FIXED_COUNT),
        ("RETEST", RETEST),
    ] {
        assert!(SHADER.contains(&format!("const {name} = {value}u;")));
    }
    assert_eq!(DrawIndexedIndirectArgs::min_size().get(), 20);
    assert_eq!(CullView::min_size().get(), 176);
}

/// 只在离屏测试同步回读。每个视图的计数区后紧跟所有 20 B 命令。
fn check_output(
    gpu: &mut GpuCulling,
    device: &RenderDevice,
    queue: &RenderQueue,
    pools: &TerrainGpuPools,
    anchor: ChunkCoord,
) {
    let count_bytes = gpu.batches.len() as u64 * 4;
    let arg_bytes = gpu
        .batches
        .iter()
        .map(|b| u64::from(b.draw_count) * 20)
        .sum::<u64>();
    let stride = count_bytes + arg_bytes;
    let staging = device.create_buffer(&BufferDescriptor {
        label: None,
        size: stride * gpu.groups.len() as u64,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&default());
    gpu.encode(&mut encoder);
    for i in 0..gpu.groups.len() {
        let (args, counts) = gpu.buffers(i).unwrap();
        let start = i as u64 * stride;
        encoder.copy_buffer_to_buffer(counts, 0, &staging, start, count_bytes);
        encoder.copy_buffer_to_buffer(args, 0, &staging, start + count_bytes, arg_bytes);
    }
    queue.submit([encoder.finish()]);
    let slice = staging.slice(..);
    slice.map_async(MapMode::Read, |r| r.unwrap());
    device.poll(PollType::wait_indefinitely()).unwrap();
    let bytes = slice.get_mapped_range().unwrap();
    for (i, data) in bytes.chunks_exact(stride as usize).enumerate() {
        let shadow = i != 0;
        let frustum = ViewFrustumPlanes {
            planes: gpu.views[i].params.get().planes,
            skip_near: shadow,
        };
        for batch in &gpu.batches {
            let offset = batch.count_offset as usize;
            let n = u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap());
            let start = (count_bytes + batch.indirect_offset) as usize;
            let mut actual: Vec<_> = data[start..start + n as usize * 20]
                .chunks_exact(20)
                .map(<[u8]>::to_vec)
                .collect();
            let mut expected = Vec::new();
            for (id, s) in pools.slots_shadow.iter().enumerate() {
                if !s.is_active()
                    || s.index_count == 0
                    || s.vertex_pool() != batch.vertex_pool
                    || s.index_pool() != batch.index_pool
                    || (s.flags & TerrainSlotGpu::FLAG_INDEX_U32 != 0) != batch.index_is_u32
                {
                    continue;
                }
                let (min, max) = s.world_aabb(anchor);
                let keep = (!shadow || s.casts_shadow()) && frustum.intersects_aabb(min, max);
                if keep || gpu.mode == IndirectMode::Fixed {
                    let mut arg = Vec::new();
                    DrawIndexedIndirectArgs {
                        index_count: s.index_count,
                        first_index: s.first_index,
                        base_vertex: 0,
                        instance_count: u32::from(keep),
                        first_instance: id as u32,
                    }
                    .encode_into(&mut arg);
                    expected.push(arg);
                }
            }
            actual.sort_unstable();
            expected.sort_unstable();
            assert_eq!(actual, expected, "view {i}, {batch:?}, {:?}", gpu.mode);
        }
    }
}

#[test]
#[ignore = "需要本机可用的 Compute 设备，执行真实 WGSL 与离屏回读"]
fn gpu_cull_readback_matches_cpu_across_rebase_free_and_clear() {
    let resources = bevy::tasks::block_on(initialize_renderer(
        Backends::from_env().unwrap_or(Backends::PRIMARY),
        None,
        &default(),
    ));
    let (device, queue) = (&resources.0, &resources.1);
    eprintln!("GPU {:?} {}", resources.2.backend, resources.2.name);
    let mut pools = TerrainGpuPools::default();
    let mut bridge = TerrainArenaBridge::new(1024, 1024);
    let x = 1_i64 << 32;
    let anchor = ChunkCoord::new(x - 1, -x, 50_000_000);
    let next = ChunkCoord::new(x, -x - 1, anchor.z);
    bridge.set_anchor(anchor);
    let mut removed = None;
    for i in 0..65 {
        let coord = if i == 3 { anchor } else { next };
        let wide = i == 2 || i == 64;
        let z = if i == 2 { 4.0 } else { 0.25 };
        let (id, alloc, mut s) = bridge.upload_chunk(
            vec![0; 48],
            vec![0; if wide { 12 } else { 6 }],
            3,
            3,
            wide,
            coord,
            Vec3::new(0.0, 0.0, z),
            Vec3::new(0.25, 0.25, z + 0.25),
            1,
            i != 1,
        );
        if (4..64).contains(&i) {
            s.flags &= !TerrainSlotGpu::FLAG_ACTIVE;
            bridge.update_slot(id, s);
        }
        if i == 0 {
            removed = Some((id, alloc));
        }
    }
    let mut first = bridge.drain_frame_delta();
    bridge.record_rebase(next, Vec3::new(16.0, -16.0, 0.0));
    let (id, alloc) = removed.unwrap();
    bridge.free_chunk(id, alloc);
    let mut second = bridge.drain_frame_delta();
    bridge.clear_all();
    let mut gpu = GpuCulling::new(device, IndirectMode::Count);
    for (delta, offset) in [
        (&mut first, Vec3::new(-16.0, 16.0, 0.0)),
        (&mut second, Vec3::ZERO),
    ] {
        pools.sync_from_delta(device, queue, delta);
        for mode in [IndirectMode::Count, IndirectMode::Fixed] {
            gpu.mode = mode;
            gpu.begin_frame(&pools, device, queue);
            for i in 0..5 {
                let frustum =
                    ViewFrustumPlanes::from_clip_from_world(Mat4::from_translation(offset), i != 0);
                let batches = gpu.queue_view(&pools, &frustum, i != 0);
                assert_eq!(batches.len(), 3);
                assert!(batches.iter().all(|b| b.view_index == i));
            }
            gpu.prepare_groups(device, queue, &pools, None);
            check_output(&mut gpu, device, queue, &pools, delta.anchor);
        }
    }
    pools.sync_from_delta(device, queue, &mut bridge.drain_frame_delta());
    gpu.begin_frame(&pools, device, queue);
    assert!(gpu.groups.is_empty() && gpu.batches.is_empty() && gpu.buffers(0).is_none());
}

fn depth_target(device: &RenderDevice, width: u32, samples: u32) -> CachedTexture {
    let texture = device.create_texture(&TextureDescriptor {
        label: None,
        size: Extent3d {
            width,
            height: 17,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: samples,
        dimension: TextureDimension::D2,
        format: TextureFormat::Depth32Float,
        usage: TextureUsages::RENDER_ATTACHMENT
            | TextureUsages::TEXTURE_BINDING
            | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    CachedTexture {
        default_view: texture.create_view(&default()),
        texture,
    }
}

/// 模拟完整遮挡面。打洞时只把右下角最后一个像素的最后一个样本改成远平面。
fn draw_wall(
    device: &RenderDevice,
    encoder: &mut CommandEncoder,
    depth: &CachedTexture,
    hole: bool,
) {
    let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
        depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
            view: &depth.default_view,
            depth_ops: Some(Operations {
                load: LoadOp::Clear(0.75),
                store: StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        ..default()
    });
    if !hole {
        return;
    }
    let module = device.create_and_validate_shader_module(ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::Wgsl(
            "
            @vertex fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
                let corners = array(vec2f(-1,-1), vec2f(3,-1), vec2f(-1,3));
                return vec4f(corners[i], 0, 1);
            }"
            .into(),
        ),
    });
    let count = depth.texture.sample_count();
    let pipeline = device.create_render_pipeline(&RawRenderPipelineDescriptor {
        label: None,
        layout: None,
        fragment: None,
        multiview_mask: None,
        cache: None,
        primitive: default(),
        vertex: RawVertexState {
            module: &module,
            entry_point: None,
            buffers: &[],
            compilation_options: default(),
        },
        depth_stencil: Some(DepthStencilState {
            format: TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(CompareFunction::Always),
            stencil: default(),
            bias: default(),
        }),
        multisample: MultisampleState {
            count,
            mask: 1 << (count - 1),
            ..default()
        },
    });
    pass.set_pipeline(&pipeline);
    pass.set_scissor_rect(depth.texture.width() - 1, depth.texture.height() - 1, 1, 1);
    pass.draw(0..3, 0..1);
}

#[test]
#[ignore = "需要本机可用的 Compute 设备，执行真实深度附件、金字塔和两阶段命令回读"]
fn gpu_hiz_readback_recovers_exposed_slots_without_stale_commands() {
    let resources = bevy::tasks::block_on(initialize_renderer(
        Backends::from_env().unwrap_or(Backends::PRIMARY),
        None,
        &default(),
    ));
    let (device, queue) = (&resources.0, &resources.1);
    eprintln!("GPU {:?} {}", resources.2.backend, resources.2.name);
    // 90°、近面 1 的 Reverse-Z 投影，clip = (x, y, 1, -z)。
    let projection = Mat4::from_cols(Vec4::X, Vec4::Y, -Vec4::W, Vec4::Z);
    let native_mode = indirect_mode(
        resources.2.backend.into(),
        device.features(),
        resources.3.get_downlevel_capabilities().flags,
    )
    .unwrap();
    eprintln!("预通道实际提交模式 {native_mode:?}");
    let origin = ChunkCoord::default();
    let next = ChunkCoord::new(1, 0, 0);
    let shift = Vec3::X * 16.;
    for mode in [IndirectMode::Count, IndirectMode::Fixed] {
        let mut gpu = GpuCulling::new(device, mode);
        let mut pools = TerrainGpuPools::default();
        let mut bridge = TerrainArenaBridge::new(1024, 1024);
        bridge.set_anchor(origin);
        for (lo, hi) in [
            // 0 在遮挡面后，1 正对右下角，2 跨近平面，3 在视锥外。
            ([-0.1, -0.1, -2.1], [0.1, 0.1, -2.]),
            ([1.7, -1.99, -2.1], [1.99, -1.7, -2.]),
            ([-0.1, -0.1, -1.1], [0.1, 0.1, -0.9]),
            ([4., 0., -2.1], [5., 0.1, -2.]),
        ] {
            bridge.upload_chunk(
                vec![0; 48],
                vec![0, 0, 1, 0, 2, 0],
                3,
                3,
                false,
                next,
                lo.into(),
                hi.into(),
                0,
                true,
            );
        }
        let mut depth = depth_target(device, 33, 1);
        let arena = SharedTerrainArena::default();
        let decode_2bit = |word: u32, slot: u32| -> (bool, bool) {
            let bits = (word >> (slot * 2)) & 0b11;
            ((bits & 0b01) != 0, (bits & 0b10) != 0)
        };
        let expected_word_for_step = |step: usize| -> u32 {
            let hole = matches!(step, 1 | 4 | 6);
            let slot_bits = |slot: u32| -> u32 {
                let (f, h) = match slot {
                    _ if step == 9 => (false, false),
                    0 if step == 10 => (true, true),
                    0 => (true, false),
                    1 if step == 10 || hole => (true, true),
                    1 => (true, false),
                    2 => (true, true),
                    _ => (false, false),
                };
                u32::from(f) | (u32::from(h) << 1)
            };
            (0..4).fold(0_u32, |acc, s| acc | (slot_bits(s) << (s * 2)))
        };
        let mut last_fb_seq = 0_u64;
        for step in 0..11 {
            if step == 1 {
                bridge.record_rebase(next, shift);
            }
            if step == 3 {
                depth = depth_target(device, 35, 1);
            }
            if step == 5 {
                depth = depth_target(device, 35, 4);
            }
            if step == 7 {
                arena.reset_hiz_visibility_feedback(1);
            }
            let clip = if step == 0 {
                projection * Mat4::from_translation(-shift)
            } else if step == 9 {
                projection * Mat4::from_rotation_y(std::f32::consts::PI)
            } else {
                projection
            };
            let current_epoch = u64::from(step >= 7);
            gpu.poll_readback(device, &arena);
            if let Some(fb) = arena.take_hiz_visibility_feedback(current_epoch, last_fb_seq) {
                last_fb_seq = fb.frame_seq;
                let fb_step = (fb.frame_seq - 1) as usize;
                assert!(
                    matches!(fb_step, 1 | 2 | 4 | 6 | 9 | 10),
                    "{mode:?} 非两阶段帧 step {fb_step} 不得发布假遮挡回读"
                );
                assert_eq!(
                    fb.words[0] & 0xFF,
                    expected_word_for_step(fb_step),
                    "{mode:?} 异步回读环 step {fb_step} 2-bit 位图不匹配"
                );
            }
            pools.sync_from_delta(device, queue, &mut bridge.drain_frame_delta());
            gpu.begin_frame(&pools, device, queue);
            for i in 0..5 {
                let frustum = ViewFrustumPlanes::from_clip_from_world(clip, i != 0);
                let batches = gpu.queue_view(&pools, &frustum, i != 0);
                assert_eq!(batches.len(), 1);
                assert_eq!(batches[0].draw_count, 4);
            }
            gpu.main = Some((Entity::PLACEHOLDER, 0));
            gpu.prepare_groups(
                device,
                queue,
                &pools,
                Some(DepthFrame {
                    depth: &depth,
                    clip,
                    epoch: current_epoch,
                    frame_seq: step as u64 + 1,
                    reset: step == 8,
                }),
            );
            let valid = matches!(step, 1 | 2 | 4 | 6 | 9 | 10);
            let hole = matches!(step, 1 | 4 | 6);
            let mut encoder = device.create_command_encoder(&default());
            gpu.encode(&mut encoder);
            draw_wall(device, &mut encoder, &depth, hole);
            gpu.retest(device, &mut encoder);
            // 两种模式都核对命令布局，真实提交遵循设备选择（DX12 禁用 Count）。
            let probe = (hole && mode == native_mode)
                .then(|| prepass::draw(device, &mut encoder, &depth, &gpu, &pools, step == 1));
            // 主通道结束时深度已完整，下一帧仍应将 1 归入复检候选。
            draw_wall(device, &mut encoder, &depth, false);
            gpu.finish_depth(&mut encoder);
            assert_eq!(gpu.late_buffers(0).is_some(), valid);
            let stride = 4 + 4 * 20;
            let vis_bytes = if valid { 4_u64 } else { 0_u64 };
            let staging = device.create_buffer(&BufferDescriptor {
                label: None,
                size: stride * (5 + u64::from(valid)) + vis_bytes,
                usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            for (i, (args, counts)) in (0..5)
                .map(|i| gpu.buffers(i).unwrap())
                .chain(gpu.late_buffers(0))
                .enumerate()
            {
                encoder.copy_buffer_to_buffer(counts, 0, &staging, i as u64 * stride, 4);
                encoder.copy_buffer_to_buffer(args, 0, &staging, i as u64 * stride + 4, 80);
            }
            if valid {
                let vis_buf = gpu.occlusion.as_ref().unwrap().visibility.buffer().unwrap();
                encoder.copy_buffer_to_buffer(vis_buf, 0, &staging, stride * 6, vis_bytes);
            }
            queue.submit([encoder.finish()]);
            if let Some(probe) = probe {
                prepass::verify(device, probe);
            }
            let slice = staging.slice(..);
            slice.map_async(MapMode::Read, |r| r.unwrap());
            device.poll(PollType::wait_indefinitely()).unwrap();
            let bytes = slice.get_mapped_range().unwrap();
            let cmd_len = stride as usize * (5 + usize::from(valid));
            for (i, data) in bytes[..cmd_len].chunks_exact(stride as usize).enumerate() {
                let word = |s: &[u8]| u32::from_le_bytes(s[..4].try_into().unwrap());
                let n = word(data) as usize;
                assert!(n <= 4);
                let issued = if mode == IndirectMode::Fixed { 4 } else { n };
                let mut ids: Vec<_> = data[4..]
                    .chunks_exact(20)
                    .take(issued)
                    .filter(|cmd| word(&cmd[4..]) != 0)
                    .map(|cmd| word(&cmd[16..]))
                    .collect();
                ids.sort_unstable();
                let expected: &[u32] = match i {
                    _ if step == 9 => &[],
                    0 if valid && step != 10 => &[2],
                    5 if hole => &[1],
                    5 => &[],
                    _ => &[0, 1, 2],
                };
                assert_eq!(ids, expected, "{mode:?} step {step} view {i}");
            }
            if valid {
                let vis_word = u32::from_le_bytes(bytes[cmd_len..cmd_len + 4].try_into().unwrap());
                let expected_word = expected_word_for_step(step);
                assert_eq!(
                    vis_word & 0xFF,
                    expected_word,
                    "{mode:?} step {step} 2-bit visibility mismatch"
                );
                // 逐槽核对：0 遮挡(1,0)，1 复检恢复(1,1)或遮挡(1,0)，2 近面放行(1,1)，3 视锥外(0,0)。
                if step != 9 && step != 10 {
                    assert_eq!(decode_2bit(vis_word, 0), (true, false));
                    assert_eq!(decode_2bit(vis_word, 1), (true, hole));
                    assert_eq!(decode_2bit(vis_word, 2), (true, true));
                    assert_eq!(decode_2bit(vis_word, 3), (false, false));
                }
            }
        }
        // 冲刷尾拍，验证第 10 步异步环最终完整发布到共享邮箱。
        for _ in 0..2 {
            gpu.poll_readback(device, &arena);
            let _ = device.poll(PollType::wait_indefinitely());
        }
        let final_fb = arena
            .take_hiz_visibility_feedback(1, last_fb_seq)
            .expect("最终两阶段帧的 2-bit 可见性应通过 3 缓冲环完成异步回传");
        assert_eq!(final_fb.frame_seq, 11);
        assert_eq!(final_fb.words[0] & 0xFF, expected_word_for_step(10));
    }
}

#[test]
fn hiz_visibility_mailbox_enforces_epoch_and_latest_seq() {
    let arena = SharedTerrainArena::default();
    arena.publish_hiz_visibility_feedback(0, 5, vec![0b01]);
    arena.publish_hiz_visibility_feedback(0, 4, vec![0b11]);
    // 较旧 seq 不覆盖较新 seq。
    let fb = arena.take_hiz_visibility_feedback(0, 0).unwrap();
    assert_eq!(fb.frame_seq, 5);
    assert_eq!(fb.words, vec![0b01]);

    // 重置世界纪元后旧世界快照被立即丢弃并阻断。
    arena.publish_hiz_visibility_feedback(0, 6, vec![0b01]);
    arena.reset_hiz_visibility_feedback(1);
    arena.publish_hiz_visibility_feedback(0, 7, vec![0b11]);
    assert!(arena.take_hiz_visibility_feedback(1, 0).is_none());
    arena.publish_hiz_visibility_feedback(1, 1, vec![0b11]);
    let fb1 = arena.take_hiz_visibility_feedback(1, 0).unwrap();
    assert_eq!(fb1.world_epoch, 1);
    assert_eq!(fb1.frame_seq, 1);
    assert_eq!(fb1.words, vec![0b11]);
}
