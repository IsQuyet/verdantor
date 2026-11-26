use std::sync::{
    Arc,
    atomic::{AtomicU8, Ordering},
};

use bevy::{
    app::SubApp,
    ecs::{
        schedule::{ApplyDeferred, IntoScheduleConfigs},
        system::{Res, ResMut},
        world::World,
    },
    prelude::{Resource, SystemSet},
    render::{
        Render, RenderSystems,
        diagnostic::resolve_encoder,
        renderer::{
            PendingCommandBuffers, RenderDevice, RenderGraph, RenderGraphSystems, RenderQueue,
        },
    },
};

use super::super::model::Unavailable;
use super::{
    bridge::{RenderBridge, SLOT_COUNT},
    cpu::RenderTimingState,
    decode::{QUERY_COUNT, RESULT_BYTES, Sample, capabilities, measured_frame, read_ticks},
};

const MAP_PENDING: u8 = 0;
const MAP_READY: u8 = 1;
const MAP_FAILED: u8 = 2;

/// CPU Submit 封套只依赖这个边界，不暴露查询池或查询系统的私有参数。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, SystemSet)]
pub(super) struct DrawTimestampEnd;

#[derive(Clone, Copy)]
enum SlotState {
    Free,
    Recording(Sample),
    MapPending(Sample),
}

struct QuerySlot {
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    completion: Arc<AtomicU8>,
    next_generation: Option<u64>,
    state: SlotState,
}

impl QuerySlot {
    fn new(device: &RenderDevice) -> Self {
        let raw = device.wgpu_device();
        Self {
            queries: raw.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("developer_tools_frame_timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: QUERY_COUNT,
            }),
            resolve: raw.create_buffer(&wgpu::BufferDescriptor {
                label: Some("developer_tools_timestamp_resolve"),
                size: RESULT_BYTES,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            readback: raw.create_buffer(&wgpu::BufferDescriptor {
                label: Some("developer_tools_timestamp_readback"),
                size: RESULT_BYTES,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            completion: Arc::new(AtomicU8::new(MAP_PENDING)),
            next_generation: Some(0),
            state: SlotState::Free,
        }
    }
}

/// 仅在 `RenderStartup` 分配，运行帧不增加 slot、buffer 或查询容量。
#[derive(Resource)]
struct QueryPool {
    epoch: u64,
    period_ns: f64,
    unavailable: Option<Unavailable>,
    slots: Vec<QuerySlot>,
    recording_slot: Option<usize>,
    bridge: RenderBridge,
}

impl QueryPool {
    fn retire(&mut self, reason: &Unavailable) {
        self.recording_slot = None;
        for slot in &mut self.slots {
            let state = std::mem::replace(&mut slot.state, SlotState::Free);
            match state {
                SlotState::Recording(sample) => {
                    self.bridge
                        .finish_gpu(sample.source.token, sample.source.gpu(reason.clone()));
                }
                SlotState::MapPending(sample) => {
                    // unmap 会取消仍在途的 map，不把其缓冲重新分给另一个帧。
                    slot.readback.unmap();
                    self.bridge
                        .finish_gpu(sample.source.token, sample.source.gpu(reason.clone()));
                }
                SlotState::Free => {}
            }
        }
    }
}

impl Drop for QueryPool {
    fn drop(&mut self) {
        self.retire(&Unavailable::PendingAtShutdown);
    }
}

pub(super) fn initialize_pool(world: &mut World) {
    if let Some(mut previous) = world.remove_resource::<QueryPool>() {
        previous.retire(&Unavailable::DeviceRecreated);
    }
    let bridge = world.resource::<RenderBridge>().clone();
    let epoch = world
        .resource_mut::<RenderTimingState>()
        .take_device_epoch();
    let device = world.get_resource::<RenderDevice>();
    let queue = world.get_resource::<RenderQueue>();
    let availability = match (epoch, device, queue) {
        (Some(_), Some(device), Some(queue)) => {
            capabilities(device.features(), f64::from(queue.get_timestamp_period()))
        }
        (None, _, _) => Err(Unavailable::Failed(
            "Render device epoch exhausted".to_owned(),
        )),
        _ => Err(Unavailable::NoRenderDevice),
    };
    let mut slots = Vec::with_capacity(SLOT_COUNT);
    let (period_ns, unavailable) = match availability {
        Ok(period) => {
            if let Some(device) = device {
                for _ in 0..SLOT_COUNT {
                    slots.push(QuerySlot::new(device));
                }
            }
            (period, None)
        }
        Err(reason) => {
            bridge.status(reason.clone());
            (0.0, Some(reason))
        }
    };
    world.insert_resource(QueryPool {
        // 0 仅出现在设备代际不可用的缺样记录，绝不用于发出 GPU 查询。
        epoch: epoch.unwrap_or(0),
        period_ns,
        unavailable,
        slots,
        recording_slot: None,
        bridge,
    });
}

pub(super) fn install_systems(render_app: &mut SubApp) {
    render_app
        .add_systems(Render, poll_completed.before(RenderSystems::Render))
        .add_systems(
            RenderGraph,
            (
                begin_graph
                    .before(RenderGraphSystems::Begin)
                    .before(RenderGraphSystems::Render)
                    .before(RenderGraphSystems::Submit)
                    .before(RenderGraphSystems::Finish),
                mark_draw_end
                    .in_set(DrawTimestampEnd)
                    .after(RenderGraphSystems::Begin)
                    .after(RenderGraphSystems::Render)
                    .before(resolve_encoder)
                    .before(RenderGraphSystems::Submit)
                    .before(RenderGraphSystems::Finish),
                (ApplyDeferred, end_graph_and_submit)
                    .chain()
                    .after(RenderGraphSystems::Begin)
                    .after(RenderGraphSystems::Render)
                    .after(RenderGraphSystems::Submit)
                    .after(RenderGraphSystems::Finish),
            ),
        );
}

fn begin_graph(
    mut state: ResMut<RenderTimingState>,
    mut pool: Option<ResMut<QueryPool>>,
    device: Option<Res<RenderDevice>>,
    mut pending: Option<ResMut<PendingCommandBuffers>>,
    bridge: Res<RenderBridge>,
) {
    let bridge = bridge.into_inner();
    state.graph_seen = true;
    let Some(frame) = state.active else {
        bridge.status(Unavailable::NotRendered);
        return;
    };
    let epoch = pool.as_ref().map_or(0, |pool| pool.epoch);
    if !state.enabled {
        bridge.missing(frame, epoch, Unavailable::Disabled, false);
        return;
    }
    let (Some(pool), Some(device), Some(pending)) = (pool.as_mut(), device, pending.as_mut())
    else {
        bridge.missing(frame, epoch, Unavailable::NoRenderDevice, true);
        return;
    };
    if let Some(reason) = &pool.unavailable {
        bridge.missing(frame, epoch, reason.clone(), true);
        return;
    }
    if pool.recording_slot.is_some() || !pending.is_empty() {
        bridge.missing(
            frame,
            epoch,
            Unavailable::Failed(
                "Render graph entered with an unfinished Pending sequence".to_owned(),
            ),
            true,
        );
        return;
    }
    let available = pool
        .slots
        .iter()
        .enumerate()
        .find_map(|(index, slot)| match slot.state {
            SlotState::Free => slot.next_generation.map(|generation| (index, generation)),
            SlotState::Recording(_) | SlotState::MapPending(_) => None,
        });
    let Some((index, generation)) = available else {
        bridge.missing(frame, epoch, Unavailable::PoolBusy, true);
        return;
    };
    let slot = &mut pool.slots[index];
    let source = frame.gpu_source(epoch, index, generation);
    if !bridge.begin_gpu(source) {
        return;
    }
    slot.next_generation = generation.checked_add(1);
    slot.state = SlotState::Recording(Sample {
        source,
        draw_recorded: false,
        pending_intact: true,
    });
    slot.completion.store(MAP_PENDING, Ordering::Relaxed);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("developer_tools_graph_begin"),
    });
    encoder.write_timestamp(&slot.queries, 0);
    // 不提前提交这个空 marker，避免把后续 CPU 编码空等装进 GPU 区间。
    pending.push_encoder(encoder, "developer_tools_graph_begin");
    pool.recording_slot = Some(index);
}

fn mark_draw_end(
    mut pool: Option<ResMut<QueryPool>>,
    device: Option<Res<RenderDevice>>,
    mut pending: Option<ResMut<PendingCommandBuffers>>,
) {
    let (Some(pool), Some(device), Some(pending)) = (pool.as_mut(), device, pending.as_mut())
    else {
        return;
    };
    let Some(index) = pool.recording_slot else {
        return;
    };
    let slot = &mut pool.slots[index];
    let SlotState::Recording(mut sample) = slot.state else {
        return;
    };
    // 已核实的标准 Bevy / egui 路径在 Submit 前不直接提交。
    // 此检查只能发现明显的提前 flush，不把长度当作任意第三方 submit 的完整证明。
    sample.pending_intact = !pending.is_empty();
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("developer_tools_draw_end"),
    });
    encoder.write_timestamp(&slot.queries, 1);
    pending.push_encoder(encoder, "developer_tools_draw_end");
    sample.draw_recorded = true;
    slot.state = SlotState::Recording(sample);
}

fn end_graph_and_submit(
    mut pool: Option<ResMut<QueryPool>>,
    device: Option<Res<RenderDevice>>,
    queue: Option<Res<RenderQueue>>,
    mut pending: Option<ResMut<PendingCommandBuffers>>,
) {
    let Some(pool) = pool.as_mut() else {
        return;
    };
    let Some(index) = pool.recording_slot.take() else {
        return;
    };
    let slot = &mut pool.slots[index];
    let SlotState::Recording(sample) = slot.state else {
        return;
    };
    let (Some(device), Some(queue), Some(pending)) = (device, queue, pending.as_mut()) else {
        slot.state = SlotState::Free;
        pool.bridge.finish_gpu(
            sample.source.token,
            sample.source.gpu(Unavailable::NoRenderDevice),
        );
        return;
    };
    let mut resolve = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("developer_tools_graph_end_resolve"),
    });
    if !sample.draw_recorded {
        // 只为使 resolve 的三个 query 均已写入，缺失的 draw 边界仍报告缺样。
        resolve.write_timestamp(&slot.queries, 1);
    }
    resolve.write_timestamp(&slot.queries, 2);
    resolve.resolve_query_set(&slot.queries, 0..QUERY_COUNT, &slot.resolve, 0);

    // 与 Bevy 的 Tracy 初始化一致，resolve / copy 分 encoder，仍在同次 submit 中。
    let mut copy = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("developer_tools_timestamp_copy"),
    });
    copy.copy_buffer_to_buffer(&slot.resolve, 0, &slot.readback, 0, RESULT_BYTES);
    let completion = Arc::clone(&slot.completion);
    copy.map_buffer_on_submit(&slot.readback, wgpu::MapMode::Read, .., move |result| {
        completion.store(
            if result.is_ok() {
                MAP_READY
            } else {
                MAP_FAILED
            },
            Ordering::Release,
        );
    });
    slot.state = SlotState::MapPending(sample);
    pending.push_encoder(resolve, "developer_tools_graph_end_resolve");
    pending.push_encoder(copy, "developer_tools_timestamp_copy");
    // finish 会恢复各 encoder 原有顺序。不能只提交自己的尾 marker 而越过已有 Pending。
    queue.submit(pending.finish());
}

fn poll_completed(mut pool: Option<ResMut<QueryPool>>, device: Option<Res<RenderDevice>>) {
    let (Some(pool), Some(device)) = (pool.as_mut(), device) else {
        return;
    };
    if pool
        .slots
        .iter()
        .all(|slot| matches!(slot.state, SlotState::Free))
    {
        return;
    }
    if let Err(error) = device.poll(wgpu::PollType::Poll) {
        pool.bridge.status(Unavailable::Failed(format!(
            "Nonblocking device poll failed: {error}"
        )));
        // 未确认完成的 slot 仍保留，不因 poll 失败就重用可能在途的缓冲。
    }
    let period_ns = pool.period_ns;
    let bridge = pool.bridge.clone();
    for slot in &mut pool.slots {
        let SlotState::MapPending(sample) = slot.state else {
            continue;
        };
        match slot.completion.load(Ordering::Acquire) {
            MAP_PENDING => continue,
            MAP_READY => {
                let frame = match read_ticks(&slot.readback) {
                    Ok(ticks) => measured_frame(sample, ticks, period_ns),
                    Err(reason) => sample.source.gpu(reason),
                };
                // 所有 BufferView 已在 read_ticks 返回时释放。
                slot.readback.unmap();
                bridge.finish_gpu(sample.source.token, frame);
            }
            _ => {
                slot.readback.unmap();
                bridge.finish_gpu(
                    sample.source.token,
                    sample.source.gpu(Unavailable::MapFailed),
                );
            }
        }
        slot.state = SlotState::Free;
    }
}

pub(super) fn finish_without_graph(world: &World) {
    let state = world.resource::<RenderTimingState>();
    if state.graph_seen {
        return;
    }
    let bridge = world.resource::<RenderBridge>();
    let Some(frame) = state.active else {
        bridge.status(Unavailable::NotRendered);
        return;
    };
    let epoch = world
        .get_resource::<QueryPool>()
        .map_or(0, |pool| pool.epoch);
    let reason = if state.enabled {
        Unavailable::NotRendered
    } else {
        Unavailable::Disabled
    };
    bridge.missing(frame, epoch, reason, state.enabled);
}
