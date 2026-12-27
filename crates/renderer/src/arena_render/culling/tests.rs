use super::*;
use crate::arena::{TerrainArenaBridge, TerrainSlotGpu};
use bevy::render::render_resource::{BufferDescriptor, MapMode, PollType};
use bevy::render::renderer::initialize_renderer;
use voxel::ChunkCoord;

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
    ] {
        assert!(SHADER.contains(&format!("const {name} = {value}u;")));
    }
    assert_eq!(DrawIndexedIndirectArgs::min_size().get(), 20);
    assert_eq!(CullView::min_size().get(), 112);
}

/// 只在离屏测试同步回读。每个视图的计数区后紧跟所有 20 B 命令。
fn check_output(
    gpu: &GpuCulling,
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
                let batches = gpu.queue_view(&pools, device, queue, &frustum, i != 0);
                assert_eq!(batches.len(), 3);
                assert!(batches.iter().all(|b| b.view_index == i));
            }
            check_output(&gpu, device, queue, &pools, delta.anchor);
        }
    }
    pools.sync_from_delta(device, queue, &mut bridge.drain_frame_delta());
    gpu.begin_frame(&pools, device, queue);
    assert!(gpu.groups.is_empty() && gpu.batches.is_empty() && gpu.buffers(0).is_none());
}
