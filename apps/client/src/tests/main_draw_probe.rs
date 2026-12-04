//! 在单相机离屏场景里核对已就绪地形与主不透明通道的最终索引绘制参数。

use std::{any::TypeId, collections::HashMap, sync::mpsc, time::Duration};

use bevy::{
    app::App,
    camera::{Camera, Camera3d},
    core_pipeline::core_3d::Opaque3d,
    ecs::query::With,
    mesh::Mesh3d,
    render::{
        RenderApp,
        batching::gpu_preprocessing::{
            IndirectBatchSet, IndirectParametersBuffers, IndirectParametersIndexed,
        },
        mesh::{RenderMesh, RenderMeshBufferInfo, allocator::MeshAllocator},
        render_asset::RenderAssets,
        render_resource::{
            Buffer, BufferDescriptor, BufferUsages, CommandEncoderDescriptor, MapMode, PollType,
            WgpuFeatures,
        },
        renderer::{RenderDevice, RenderQueue},
    },
};
use render::NaturalChunk;
use serde_json::{Value, json};

type MeshRange = (u32, u32, u32);

// 仅读取刚完成的单相机 RenderApp 更新；同步读回专用于单帧数量证据，不参加帧率测量。
pub(super) fn capture(app: &mut App) -> Value {
    let handles: Vec<_> = {
        let world = app.world_mut();
        let mut views = world.query_filtered::<&Camera, With<Camera3d>>();
        assert_eq!(
            views.iter(world).filter(|camera| camera.is_active).count(),
            1
        );
        let mut query = world.query::<(&Mesh3d, Option<&NaturalChunk>)>();
        query
            .iter(world)
            .map(|(mesh, terrain)| (mesh.id(), terrain.is_some()))
            .collect()
    };
    let render_world = app.sub_app(RenderApp).world();
    let meshes = render_world.resource::<RenderAssets<RenderMesh>>();
    let allocator = render_world.resource::<MeshAllocator>();
    let mut installed = 0;
    let mut ready = 0;
    let mut ready_indices = 0_u64;
    let mut mesh_ranges = HashMap::new();
    let mut slabs = None;
    for (id, is_terrain) in handles {
        installed += usize::from(is_terrain);
        let Some(mesh) = meshes.get(id) else { continue };
        if let RenderMeshBufferInfo::Indexed { count, .. } = mesh.buffer_info {
            let vertex = allocator
                .mesh_vertex_slice(&id)
                .expect("已准备网格缺少顶点范围");
            let index = allocator
                .mesh_index_slice(&id)
                .expect("已准备网格缺少索引范围");
            let pair = (vertex.buffer.id(), index.buffer.id());
            assert_eq!(
                *slabs.get_or_insert(pair),
                pair,
                "多组 slab 不能只凭偏移识别地形"
            );
            let key = (count, index.range.start, vertex.range.start);
            if let Some(previous) = mesh_ranges.insert(key, is_terrain) {
                assert_eq!(previous, is_terrain, "同一网格范围属于混合用途");
            }
            if is_terrain {
                ready += 1;
                ready_indices += u64::from(count);
            }
        } else {
            assert!(!is_terrain, "正式地形必须有索引");
        }
    }
    assert!(installed > 0 && ready > 0);
    assert_eq!(ready, installed, "该样本必须处于地形已上传的稳定阶段");
    let device = render_world.resource::<RenderDevice>();
    let queue = render_world.resource::<RenderQueue>();
    assert!(
        device
            .features()
            .contains(WgpuFeatures::MULTI_DRAW_INDIRECT_COUNT)
    );
    let phase = &render_world.resource::<IndirectParametersBuffers>()[&TypeId::of::<Opaque3d>()];
    let batches = phase.indexed.batch_count();
    let groups = phase.batch_set_count(true);
    assert!(batches > 0 && groups > 0);
    let commands = phase.indexed.data_buffer().unwrap();
    let sets = phase.indexed.batch_sets_buffer().unwrap();
    let (command_words, set_words) = read_pair(
        device,
        queue,
        [
            (commands, batches * size_of::<IndirectParametersIndexed>()),
            (sets, groups * size_of::<IndirectBatchSet>()),
        ],
    );
    let (commands, instances, indices) = tally(&command_words, &set_words, &mesh_ranges);
    assert!(commands > 0 && indices > 0);
    json!({"installed": installed, "gpu_ready": ready, "gpu_ready_indices": ready_indices,
           "main_indirect_commands": commands, "main_mesh_instances": instances,
           "main_instanced_indices": indices})
}

fn read_pair(
    device: &RenderDevice,
    queue: &RenderQueue,
    inputs: [(&Buffer, usize); 2],
) -> (Vec<u32>, Vec<u32>) {
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("terrain main draw snapshot"),
    });
    let stages = inputs.map(|(source, bytes)| {
        let size = u64::try_from(bytes).unwrap();
        assert!(source.usage().contains(BufferUsages::COPY_SRC) && source.size() >= size);
        let stage = device.create_buffer(&BufferDescriptor {
            label: Some("terrain draw snapshot readback"),
            size,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(source, 0, &stage, 0, size);
        stage
    });
    let submission = queue.submit([encoder.finish()]);
    let receipts = stages.each_ref().map(|stage| {
        let (send, recv) = mpsc::sync_channel(1);
        stage.slice(..).map_async(MapMode::Read, move |result| {
            let _ = send.send(result);
        });
        recv
    });
    let deadline = Duration::from_secs(5);
    device
        .poll(PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(deadline),
        })
        .unwrap();
    let [first, second] = receipts;
    let [draws, sets] = [(&stages[0], first), (&stages[1], second)].map(|(stage, done)| {
        done.recv_timeout(deadline).unwrap().unwrap();
        let view = stage.slice(..).get_mapped_range().unwrap();
        let words = view
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect();
        drop(view);
        stage.unmap();
        words
    });
    (draws, sets)
}

fn tally(
    commands: &[u32],
    groups: &[u32],
    mesh_ranges: &HashMap<MeshRange, bool>,
) -> (usize, u64, u64) {
    let mut totals = (0, 0, 0);
    let commands = commands.as_chunks::<5>();
    let groups = groups.as_chunks::<2>();
    assert!(commands.1.is_empty() && groups.1.is_empty());
    let mut occupied = vec![false; commands.0.len()];
    for &[count, base] in groups.0 {
        let base = usize::try_from(base).unwrap();
        let end = base.checked_add(usize::try_from(count).unwrap()).unwrap();
        for (&[index_count, instances, first_index, base_vertex, _], seen) in
            commands.0[base..end].iter().zip(&mut occupied[base..end])
        {
            assert!(!std::mem::replace(seen, true), "GPU 有效命令范围重叠");
            if instances == 0 {
                continue;
            }
            if mesh_ranges[&(index_count, first_index, base_vertex)] {
                totals.0 += 1;
                totals.1 += u64::from(instances);
                totals.2 += u64::from(instances) * u64::from(index_count);
            }
        }
    }
    totals
}

#[cfg(test)]
mod tests {
    use super::*;

    // 仅统计有效区间内的地形实例，已裁掉、其他资源和未使用槽位都不进入计数。
    #[test]
    fn counts_only_live_terrain_commands_in_the_gpu_batch_ranges() {
        let draws = [
            3, 99, 0, 0, 0, 12, 2, 20, 30, 1, 9, 0, 2, 3, 0, 6, 1, 80, 90, 3,
        ];
        let ranges = HashMap::from([((12, 20, 30), true), ((6, 80, 90), false)]);
        assert_eq!(tally(&draws, &[3, 1], &ranges), (1, 2, 24));
    }
}
