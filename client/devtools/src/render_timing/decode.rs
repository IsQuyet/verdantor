use std::time::Duration;

use super::super::model::{GpuFrame, Reading, Unavailable};
use super::bridge::GpuSource;

pub(super) const QUERY_COUNT: u32 = 3;
#[allow(
    clippy::cast_lossless,
    reason = "const 表达式尚不能调用 From，查询数量固定为三个"
)]
pub(super) const RESULT_BYTES: u64 = (QUERY_COUNT as u64) * 8;

#[derive(Clone, Copy)]
pub(super) struct Sample {
    pub source: GpuSource,
    pub draw_recorded: bool,
    pub pending_intact: bool,
}

pub(super) fn capabilities(features: wgpu::Features, period_ns: f64) -> Result<f64, Unavailable> {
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

pub(super) fn read_ticks(buffer: &wgpu::Buffer) -> Result<[u64; 3], Unavailable> {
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

pub(super) fn measured_frame(sample: Sample, ticks: [u64; 3], period_ns: f64) -> GpuFrame {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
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
