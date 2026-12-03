#[cfg(feature = "telemetry")]
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use bevy::{
    ecs::system::SystemParam,
    prelude::*,
    render::{renderer::RenderDevice, storage::ShaderBuffer},
};
use render::{NaturalScene, TerrainMaterial, TerrainResources};
use replica::ClientSession;
use terrain_display::DisplayMemoryBreakdown;

#[cfg(feature = "telemetry")]
use super::model::GpuAllocationGroup;
use super::{
    clock::{DiagnosticsControl, FrameClock},
    contract::TelemetrySource,
    model::{
        GpuAllocatorMemory, MemoryBasis, MemoryLine, Observed, PayloadMemory, Reading, Telemetry,
        Unavailable,
    },
    observation::FrameObservations,
};

#[derive(Default)]
pub(super) struct CollectionTimes {
    flow: Option<Duration>,
    memory: Option<Duration>,
}

#[derive(SystemParam)]
pub(super) struct AssetPayloads<'w> {
    meshes: Option<Res<'w, Assets<Mesh>>>,
    buffers: Option<Res<'w, Assets<ShaderBuffer>>>,
    images: Option<Res<'w, Assets<Image>>>,
    materials: Option<Res<'w, Assets<TerrainMaterial>>>,
}

/// 低频库存观测所需的只读来源，不对业务层隐藏资源或转发状态操作。
#[derive(SystemParam)]
pub(super) struct InventorySources<'w, S: TelemetrySource> {
    source: Option<Res<'w, S>>,
    session: Option<Res<'w, ClientSession>>,
    scene: Option<Res<'w, NaturalScene>>,
    content: Option<Res<'w, TerrainResources>>,
    device: Option<Res<'w, RenderDevice>>,
    assets: AssetPayloads<'w>,
}

/// 有界历史逐帧保存，重型库存只低频观察，不在 UI 绘制时重新遍历世界或顶点。
pub(super) fn collect_snapshots<S: TelemetrySource>(
    control: Res<'_, DiagnosticsControl>,
    clock: Res<'_, FrameClock>,
    sources: InventorySources<'_, S>,
    mut telemetry: ResMut<'_, Telemetry>,
    mut observations: ResMut<'_, FrameObservations>,
    mut times: Local<'_, CollectionTimes>,
) {
    let control = control.into_inner();
    let clock = clock.into_inner();
    let InventorySources {
        source,
        session,
        scene,
        content,
        device,
        assets,
    } = sources;
    let source = source.map(Res::into_inner);
    let session = session.map(Res::into_inner);
    let scene = scene.map(Res::into_inner);
    let content = content.map(Res::into_inner);
    let device = device.map(Res::into_inner);
    if !control.enabled() {
        times.flow = None;
        times.memory = None;
        return;
    }
    let at = clock.elapsed();
    if due(times.flow, at, Duration::from_millis(250)) {
        let next = match (source, session) {
            (Some(source), Some(session)) => source
                .flow_snapshot(session, scene)
                .map_or_else(Reading::default, |value| {
                    Reading::Value(Observed { at, value })
                }),
            _ => Reading::default(),
        };
        telemetry.flow_window = match (&telemetry.flow, &next) {
            (Reading::Value(previous), Reading::Value(current)) if times.flow.is_some() => {
                super::model::WorkWindow::between(
                    previous.at,
                    &previous.value.totals,
                    current.at,
                    &current.value.totals,
                )
                .map_or_else(
                    || {
                        Reading::Unavailable(Unavailable::Failed(
                            "Work counters or observation clock regressed".to_owned(),
                        ))
                    },
                    |value| Reading::Value(Observed { at, value }),
                )
            }
            _ => Reading::default(),
        };
        telemetry.flow = next;
        times.flow = Some(at);
    }
    if !due(times.memory, at, Duration::from_secs(1)) {
        return;
    }
    let started = Instant::now();
    times.memory = Some(at);
    telemetry.payload = match source {
        Some(source) => match payload_snapshot(source, session, &assets) {
            Ok(value) => Reading::Value(Observed { at, value }),
            Err(reason) => Reading::Unavailable(Unavailable::Failed(reason)),
        },
        None => Reading::Unavailable(Unavailable::NotSampled),
    };
    telemetry.gpu_logical.clear();
    if let Some(device) = device {
        if let Some(scene) = scene {
            telemetry.gpu_logical.push(line(
                "Terrain mesh/material groups (logical payload)",
                scene.stats().asset_bytes,
                MemoryBasis::GpuLogicalPayload,
            ));
        }
        if let Some(content) = content {
            telemetry.gpu_logical.push(line(
                "Shared terrain content (logical payload)",
                content.asset_bytes(),
                MemoryBasis::GpuLogicalPayload,
            ));
        }
        telemetry.gpu_allocator = allocator_snapshot(device, at);
    } else {
        telemetry.gpu_allocator = Reading::Unavailable(Unavailable::NoRenderDevice);
    }
    // 仅包住本次一秒库存工作。flow 观测、后台 OS 采样和其他诊断系统不在此段内。
    if let Some(stamp) = clock.current() {
        observations.record_inventory(stamp, started.elapsed());
    }
}

fn due(previous: Option<Duration>, now: Duration, period: Duration) -> bool {
    previous.is_none_or(|previous| now.saturating_sub(previous) >= period)
}

fn line(name: &str, bytes: usize, basis: MemoryBasis) -> MemoryLine {
    MemoryLine {
        name: name.to_owned(),
        bytes: match u64::try_from(bytes) {
            Ok(bytes) => Reading::Value(bytes),
            Err(error) => Reading::Unavailable(Unavailable::Failed(error.to_string())),
        },
        basis,
    }
}

fn payload_snapshot<S: TelemetrySource>(
    source: &S,
    session: Option<&ClientSession>,
    assets: &AssetPayloads<'_>,
) -> Result<PayloadMemory, String> {
    let Some(display) = source.display() else {
        return Err("Display owner has shut down".to_owned());
    };
    let parts = display.memory_breakdown();
    let total = parts.memory_usage().total_bytes();
    let stats = display.stats();
    if total != stats.mesh_bytes {
        return Err(format!(
            "Display accounting mismatch: parts={total}, cached={}",
            stats.mesh_bytes,
        ));
    }
    let mut memory = PayloadMemory {
        lines: display_lines(parts),
        display_accounted_total: u64::try_from(total).map_err(|error| error.to_string())?,
    };
    memory.lines.push(line(
        "In-flight frozen inputs (conservative budget charge)",
        stats.input_bytes,
        MemoryBasis::ReachablePayload,
    ));
    if let Some(replica) = session.and_then(|session| session.replica(source.replica_group())) {
        let confirmed = replica
            .confirmed()
            .chunks()
            .try_fold(0_usize, |total, snapshot| {
                total.checked_add(snapshot.data().data().memory_usage().total_bytes())
            })
            .ok_or("Confirmed payload accounting overflow")?;
        memory.lines.push(line(
            "Confirmed voxel payload",
            confirmed,
            MemoryBasis::ReachablePayload,
        ));
        memory.lines.push(line(
            "Replica staged payload",
            replica.stats().staged_bytes,
            MemoryBasis::ReachablePayload,
        ));
    }
    append_cpu_assets(&mut memory.lines, assets)?;
    Ok(memory)
}

fn display_lines(parts: DisplayMemoryBreakdown) -> Vec<MemoryLine> {
    let basis = MemoryBasis::ReachablePayload;
    [
        ("Display: natural vertices", parts.natural_vertices_bytes),
        ("Display: natural indices", parts.natural_indices_bytes),
        ("Display: RawCubes material IDs", parts.raw_materials_bytes),
        (
            "Display: derived material mixtures",
            parts.material_mixtures_bytes,
        ),
        ("Display: Block/Template quads", parts.block_geometry_bytes),
        ("Display: source manifests", parts.sources_bytes),
        ("Display: inline handles", parts.inline_bytes),
        (
            "Display: other structures / Arc headers",
            parts.structure_bytes,
        ),
    ]
    .into_iter()
    .map(|(name, bytes)| line(name, bytes, basis))
    .collect()
}

fn cpu_mesh_payload(mesh: &Mesh) -> Option<usize> {
    use bevy::mesh::{Indices, MeshAccessError};

    // 这里只计主世界仍持有的数组。移交 RenderWorld 后为零，不为采样强留一份副本。
    let vertices = match mesh.try_attributes() {
        Ok(mut attributes) => attributes.try_fold(0_usize, |total, (_, values)| {
            total.checked_add(values.get_bytes().len())
        })?,
        Err(MeshAccessError::ExtractedToRenderWorld | MeshAccessError::NotFound) => 0,
    };
    let indices = match mesh.try_indices_option() {
        Ok(Some(Indices::U16(values))) => size_of_val(values.as_slice()),
        Ok(Some(Indices::U32(values))) => size_of_val(values.as_slice()),
        Ok(None) | Err(MeshAccessError::ExtractedToRenderWorld | MeshAccessError::NotFound) => 0,
    };
    vertices.checked_add(indices)
}

fn append_cpu_assets(
    lines: &mut Vec<MemoryLine>,
    assets: &AssetPayloads<'_>,
) -> Result<(), String> {
    let basis = MemoryBasis::CpuSceneAsset;
    if let Some(meshes) = &assets.meshes {
        let bytes = meshes
            .iter()
            .try_fold(0_usize, |total, (_, mesh)| {
                total.checked_add(cpu_mesh_payload(mesh)?)
            })
            .ok_or("CPU mesh payload accounting overflow")?;
        lines.push(line(
            "CPU Mesh attributes / indices still held by Assets",
            bytes,
            basis,
        ));
    }
    if let Some(buffers) = &assets.buffers {
        let mut bytes = 0_usize;
        for (_, buffer) in buffers.iter() {
            // 未初始化的 GPU buffer 没有 CPU 数据，不把它的 GPU 逻辑长度算作 CPU 载荷。
            let data_bytes = match &buffer.data {
                bevy::render::storage::ShaderBufferData::Uninitialized(_) => 0,
                bevy::render::storage::ShaderBufferData::Initialized { data, .. } => data.len(),
            };
            bytes = bytes
                .checked_add(data_bytes)
                .ok_or("CPU buffer payload accounting overflow")?;
        }
        lines.push(line(
            "CPU ShaderBuffer data still held by Assets",
            bytes,
            basis,
        ));
    }
    if let Some(images) = &assets.images {
        let bytes = images
            .iter()
            .try_fold(0_usize, |total, (_, image)| {
                total.checked_add(image.data.as_ref().map_or(0, Vec::len))
            })
            .ok_or("CPU image payload accounting overflow")?;
        lines.push(line("CPU Image data still held by Assets", bytes, basis));
    }
    if let Some(materials) = &assets.materials {
        let bytes = materials
            .len()
            .checked_mul(size_of::<TerrainMaterial>())
            .ok_or("CPU material object accounting overflow")?;
        lines.push(line(
            "CPU terrain material objects (inline payload)",
            bytes,
            basis,
        ));
    }
    Ok(())
}

#[cfg(feature = "telemetry")]
fn allocator_snapshot(
    device: &RenderDevice,
    at: Duration,
) -> Reading<Observed<GpuAllocatorMemory>> {
    let Some(report) = device.wgpu_device().generate_allocator_report() else {
        return Reading::Unavailable(Unavailable::Unsupported(
            "The active backend did not provide an allocator report".to_owned(),
        ));
    };
    let mut groups = BTreeMap::<String, (u64, usize)>::new();
    let mut sum = 0_u64;
    for allocation in report.allocations {
        let name = if allocation.name.is_empty() {
            "Unlabelled allocation".to_owned()
        } else {
            allocation.name
        };
        let group = groups.entry(name).or_default();
        let Some(bytes) = group.0.checked_add(allocation.size) else {
            return Reading::Unavailable(Unavailable::Failed(
                "GPU allocation group overflow".to_owned(),
            ));
        };
        let Some(total) = sum.checked_add(allocation.size) else {
            return Reading::Unavailable(Unavailable::Failed(
                "GPU allocation total overflow".to_owned(),
            ));
        };
        group.0 = bytes;
        group.1 += 1;
        sum = total;
    }
    if sum != report.total_allocated_bytes || report.total_reserved_bytes < sum {
        return Reading::Unavailable(Unavailable::Failed(
            "GPU allocator report totals are inconsistent".to_owned(),
        ));
    }
    Reading::Value(Observed {
        at,
        value: GpuAllocatorMemory {
            allocated: report.total_allocated_bytes,
            reserved: report.total_reserved_bytes,
            groups: groups
                .into_iter()
                .map(|(name, (bytes, allocations))| GpuAllocationGroup {
                    name,
                    bytes,
                    allocations,
                })
                .collect(),
        },
    })
}

#[cfg(not(feature = "telemetry"))]
fn allocator_snapshot(
    _device: &RenderDevice,
    _at: Duration,
) -> Reading<Observed<GpuAllocatorMemory>> {
    Reading::Unavailable(Unavailable::Disabled)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Mesh 数据提取后载荷转移至提取副本，主世界数组载荷计为零。
    #[test]
    fn extracted_meshes_no_longer_charge_main_world_array_payload() {
        use bevy::{
            asset::RenderAssetUsages,
            mesh::{Indices, PrimitiveTopology},
        };

        let mut mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::RENDER_WORLD,
        );
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, vec![[0.0_f32; 3]; 3]);
        mesh.insert_indices(Indices::U32(vec![0, 1, 2]));
        assert_eq!(cpu_mesh_payload(&mesh), Some(48));
        let extracted = mesh.take_gpu_data().unwrap();
        assert_eq!(cpu_mesh_payload(&mesh), Some(0));
        assert_eq!(cpu_mesh_payload(&extracted), Some(48));
        assert!(!mesh.asset_usage.contains(RenderAssetUsages::MAIN_WORLD));
    }

    // CPU Mesh 载荷按实际属性和两种索引宽度累加。
    #[test]
    fn cpu_mesh_payload_counts_present_attributes_and_both_index_widths() {
        use bevy::{
            asset::RenderAssetUsages,
            mesh::{Indices, PrimitiveTopology},
        };

        let mut mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::MAIN_WORLD,
        );
        assert_eq!(cpu_mesh_payload(&mesh), Some(0));
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, vec![[0.0_f32; 3]; 3]);
        assert_eq!(cpu_mesh_payload(&mesh), Some(36));
        mesh.insert_indices(Indices::U16(vec![0, 1, 2]));
        assert_eq!(cpu_mesh_payload(&mesh), Some(42));
        mesh.insert_indices(Indices::U32(vec![0, 1, 2]));
        assert_eq!(cpu_mesh_payload(&mesh), Some(48));
    }

    // 分解后的八行与 DisplayRecord 载荷一致，不把各行再叠加进 RSS。
    #[test]
    fn display_rows_preserve_each_category_and_its_total() {
        let parts = DisplayMemoryBreakdown {
            inline_bytes: 1,
            natural_vertices_bytes: 2,
            natural_indices_bytes: 4,
            raw_materials_bytes: 16,
            material_mixtures_bytes: 32,
            block_geometry_bytes: 64,
            sources_bytes: 128,
            structure_bytes: 256,
        };
        let rows = display_lines(parts);
        let total = rows
            .iter()
            .map(|row| *row.bytes.value().unwrap())
            .sum::<u64>();
        assert_eq!(rows.len(), 8);
        assert_eq!(
            total,
            u64::try_from(parts.memory_usage().total_bytes()).unwrap()
        );
        assert!(
            rows.iter()
                .all(|row| row.basis == MemoryBasis::ReachablePayload)
        );
    }

    // 低频库存采集有固定间隔，关闭后重新打开允许立即取新样本。
    #[test]
    fn low_frequency_sampling_has_an_explicit_period() {
        let period = Duration::from_secs(1);
        assert!(due(None, Duration::ZERO, period));
        assert!(!due(
            Some(Duration::ZERO),
            Duration::from_millis(999),
            period
        ));
        assert!(due(Some(Duration::ZERO), period, period));
    }
}
