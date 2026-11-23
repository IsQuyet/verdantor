use std::{
    sync::{
        Arc,
        atomic::{AtomicU8, Ordering},
    },
    time::Duration,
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

use super::super::model::{GpuFrame, Reading, Unavailable};
use super::{
    bridge::{GpuSource, RenderBridge, SLOT_COUNT},
    cpu::RenderTimingState,
};

const QUERY_COUNT: u32 = 3;
#[allow(
    clippy::cast_lossless,
    reason = "const 表达式尚不能调用 From，查询数量固定为三个"
)]
const RESULT_BYTES: u64 = (QUERY_COUNT as u64) * 8;
const MAP_PENDING: u8 = 0;
const MAP_READY: u8 = 1;
const MAP_FAILED: u8 = 2;

/// CPU Submit 封套只依赖这个边界，不暴露查询池或查询系统的私有参数。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, SystemSet)]
pub(super) struct DrawTimestampEnd;

#[derive(Clone, Copy)]
struct Sample {
    source: GpuSource,
    draw_recorded: bool,
    pending_intact: bool,
}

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

fn capabilities(features: wgpu::Features, period_ns: f64) -> Result<f64, Unavailable> {
    let required =
        wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
    if !features.contains(required) {
        return Err(Unavailable::Unsupported(
            "Device lacks enabled TIMESTAMP_QUERY and TIMESTAMP_QUERY_INSIDE_ENCODERS".to_owned(),
        ));
    }
    if !period_ns.is_finite() || period_ns <= 0.0 {
        return Err(Unavailable::Unsupported(
            "Device returned an invalid timestamp period".to_owned(),
        ));
    }
    Ok(period_ns)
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

fn read_ticks(buffer: &wgpu::Buffer) -> Result<[u64; 3], Unavailable> {
    let view = buffer.get_mapped_range(..).map_err(|error| {
        Unavailable::Failed(format!("Mapped timestamp range unavailable: {error}"))
    })?;
    if u64::try_from(view.len()).ok() != Some(RESULT_BYTES) {
        return Err(Unavailable::Failed(format!(
            "Mapped timestamp byte count is not {RESULT_BYTES}"
        )));
    }
    let mut ticks = [0; 3];
    for (tick, bytes) in ticks.iter_mut().zip(view.chunks_exact(8)) {
        let raw: [u8; 8] = bytes
            .try_into()
            .map_err(|_| Unavailable::Failed("Invalid timestamp word size".to_owned()))?;
        *tick = u64::from_le_bytes(raw);
    }
    Ok(ticks)
}

fn measured_frame(sample: Sample, ticks: [u64; 3], period_ns: f64) -> GpuFrame {
    let mut frame = sample.source.gpu(Unavailable::Pending);
    if !sample.pending_intact {
        let reason = Unavailable::Failed(
            "Pending was flushed before the draw boundary; scope cannot be verified".to_owned(),
        );
        frame.draw_commands = Reading::Unavailable(reason.clone());
        frame.render_graph = Reading::Unavailable(reason);
        return frame;
    }
    if sample.draw_recorded && !(ticks[0] <= ticks[1] && ticks[1] <= ticks[2]) {
        return sample.source.gpu(Unavailable::InvalidTimestampOrder);
    }
    frame.draw_commands = if sample.draw_recorded {
        elapsed(ticks[0], ticks[1], period_ns).map_or_else(Reading::Unavailable, Reading::Value)
    } else {
        Reading::Unavailable(Unavailable::Failed(
            "Draw timestamp boundary was not recorded".to_owned(),
        ))
    };
    frame.render_graph =
        elapsed(ticks[0], ticks[2], period_ns).map_or_else(Reading::Unavailable, Reading::Value);
    frame
}

#[expect(
    clippy::cast_precision_loss,
    reason = "先对整数 tick 做差，再以设备纳秒周期换算 Duration，避免绝对时间戳浮点相减"
)]
fn elapsed(begin: u64, end: u64, period_ns: f64) -> Result<Duration, Unavailable> {
    let ticks = end
        .checked_sub(begin)
        .ok_or(Unavailable::InvalidTimestampOrder)?;
    if !period_ns.is_finite() || period_ns <= 0.0 {
        return Err(Unavailable::Failed("Invalid timestamp period".to_owned()));
    }
    Duration::try_from_secs_f64((ticks as f64) * period_ns / 1e9).map_err(|_| {
        Unavailable::Failed("Timestamp duration is outside the representable range".to_owned())
    })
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::developer_tools::{
        clock::FrameStamp,
        model::{ContextFact, FrameContext, FrameId, UiState, WindowContext},
        render_timing::bridge::RenderFrame,
    };

    // 编码器时间戳查询要求设备已启用完整特性集合且周期有限为正。
    #[test]
    fn encoder_queries_require_enabled_device_features_and_valid_period() {
        assert!(capabilities(wgpu::Features::TIMESTAMP_QUERY, 1.0).is_err());
        let features =
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        assert_eq!(
            capabilities(features, 2.0).unwrap().to_bits(),
            2.0_f64.to_bits()
        );
        for period in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(capabilities(features, period).is_err());
        }
    }

    // 整数 tick 先作差再换算，保留大 tick 的小差值及真实零值，并拒绝倒序。
    #[test]
    fn tick_subtraction_precedes_float_conversion_and_preserves_zero() {
        assert_eq!(
            elapsed(u64::MAX - 3, u64::MAX - 1, 2.0).unwrap(),
            Duration::from_nanos(4)
        );
        assert_eq!(elapsed(91, 91, 1.0).unwrap(), Duration::ZERO);
        assert!(matches!(
            elapsed(5, 4, 1.0),
            Err(Unavailable::InvalidTimestampOrder)
        ));
    }

    // GPU 作用域独立解码，保留来源上下文并区分绘制边界缺失、待回读损坏及时间倒序。
    #[test]
    fn scopes_decode_independently_without_filling_a_missing_draw_boundary() {
        let source = RenderFrame {
            stamp: FrameStamp {
                id: FrameId(12),
                at: Duration::from_secs(2),
            },
            context: FrameContext {
                window: ContextFact::Value(WindowContext {
                    physical_size: [800, 600],
                    scale_factor: 2.0,
                    focused: false,
                }),
                ui: UiState::Closed,
                ..FrameContext::unobserved()
            },
            sequence: 10,
        }
        .gpu_source(3, 1, 7);
        let sample = Sample {
            source,
            draw_recorded: true,
            pending_intact: true,
        };
        let frame = measured_frame(sample, [100, 150, 250], 2.0);
        assert_eq!(frame.id, FrameId(12));
        assert_eq!(frame.device_epoch, 3);
        assert_eq!(frame.context, source.context);
        assert_eq!(
            frame.draw_commands.value(),
            Some(&Duration::from_nanos(100))
        );
        assert_eq!(frame.render_graph.value(), Some(&Duration::from_nanos(300)));
        let frame = measured_frame(
            Sample {
                draw_recorded: false,
                ..sample
            },
            [100, 200, 250],
            2.0,
        );
        assert!(frame.draw_commands.value().is_none());
        assert_eq!(frame.render_graph.value(), Some(&Duration::from_nanos(300)));
        let frame = measured_frame(
            Sample {
                pending_intact: false,
                ..sample
            },
            [100, 150, 250],
            2.0,
        );
        assert!(frame.draw_commands.value().is_none());
        assert!(frame.render_graph.value().is_none());
        let frame = measured_frame(sample, [100, 260, 250], 2.0);
        assert!(matches!(
            frame.draw_commands,
            Reading::Unavailable(Unavailable::InvalidTimestampOrder)
        ));
        assert!(matches!(
            frame.render_graph,
            Reading::Unavailable(Unavailable::InvalidTimestampOrder)
        ));
    }
}
