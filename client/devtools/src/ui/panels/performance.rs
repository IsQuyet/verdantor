use std::time::Duration;

use bevy_egui::egui;
use egui_plot::{Line, Plot, Points};

use super::super::super::model::{
    CpuMetric, FRAME_HISTORY, GpuFrame, GpuSampling, GpuScope, Reading, Telemetry,
};
use super::super::widgets::{
    duration_reading_cell, duration_reading_row, format_duration, format_time, missing,
    optional_duration_cell, optional_duration_row, sample_time, unavailable, value_grid, value_row,
};

const CHART_SURFACE: egui::Color32 = egui::Color32::from_rgb(26, 26, 25);
const CHART_LINE: egui::Color32 = egui::Color32::from_rgb(57, 135, 229);

fn recent_fps(telemetry: &Telemetry) -> Option<f64> {
    let (count, elapsed) = telemetry
        .cpu
        .iter()
        .rev()
        .take(60)
        .filter_map(|frame| frame.interval)
        .fold((0_u32, Duration::ZERO), |(count, elapsed), interval| {
            (count + 1, elapsed + interval)
        });
    if elapsed.is_zero() {
        return None;
    }
    Some(f64::from(count) / elapsed.as_secs_f64())
}

fn latest_measured_gpu(telemetry: &Telemetry) -> Option<&GpuFrame> {
    telemetry
        .gpu
        .iter()
        .filter(|frame| {
            frame.draw_commands.value().is_some() || frame.render_graph.value().is_some()
        })
        .max_by_key(|frame| frame.at)
}

pub(in super::super) fn performance_panel(
    ui: &mut egui::Ui,
    telemetry: &Telemetry,
    cpu_metric: &mut CpuMetric,
    sample_table: &mut bool,
) {
    ui.heading("Frame pacing");
    ui.weak(format!(
        "At most {FRAME_HISTORY} source samples. Missing samples are not zeros."
    ));
    if let Some(frame) = telemetry.cpu.back() {
        value_grid(ui, "frame_pacing_values").show(ui, |ui| {
            value_row(ui, "Main frame ID", frame.id.0.to_string());
            value_row(ui, "Source time", format_time(frame.at));
            optional_duration_row(ui, "Frame interval", frame.interval);
            value_row(
                ui,
                "FPS (mean of up to 60 intervals)",
                recent_fps(telemetry).map_or_else(|| "N/A".to_owned(), |fps| format!("{fps:.1}")),
            );
        });
    } else {
        missing(ui, "No main-frame samples yet");
    }
    duration_plot(
        ui,
        "frame_interval_plot",
        "Frame interval",
        telemetry
            .cpu
            .iter()
            .skip(telemetry.cpu.len().saturating_sub(FRAME_HISTORY))
            .map(|frame| (frame.at, frame.interval)),
    );
    ui.separator();
    ui.heading("CPU wall spans");
    ui.weak("Spans can nest or run in parallel. Do not add them together as frame CPU time.");
    ui.weak(
        "System envelopes include their scheduled work, not isolated graphics API call timings.",
    );
    egui::ComboBox::from_id_salt("cpu_wall_span_selector")
        .selected_text(cpu_metric.label())
        .show_ui(ui, |ui| {
            for metric in CpuMetric::ALL {
                ui.selectable_value(cpu_metric, metric, metric.label());
            }
        });
    // 优先显示已经收到异步渲染 CPU 回报的完整源帧，不把 M 帧的渲染时间拼到 N 帧。
    let cpu_frame = telemetry
        .cpu
        .iter()
        .rev()
        .find(|frame| frame.spans[CpuMetric::RenderSchedule.index()].is_some())
        .or_else(|| telemetry.cpu.back());
    if let Some(frame) = cpu_frame {
        ui.label(format!("CPU span source frame {}", frame.id.0));
        sample_time(ui, frame.at, telemetry.at);
    }
    value_grid(ui, "cpu_span_values").show(ui, |ui| {
        for metric in CpuMetric::ALL {
            optional_duration_row(
                ui,
                metric.label(),
                cpu_frame.and_then(|frame| frame.spans[metric.index()]),
            );
        }
    });
    duration_plot(
        ui,
        "cpu_wall_span_plot",
        cpu_metric.label(),
        telemetry
            .cpu
            .iter()
            .skip(telemetry.cpu.len().saturating_sub(FRAME_HISTORY))
            .map(|frame| (frame.at, frame.spans[cpu_metric.index()])),
    );
    ui.separator();
    gpu_performance_panel(ui, telemetry);
    ui.separator();
    ui.checkbox(sample_table, "Show source sample tables");
    if *sample_table {
        sample_tables(ui, telemetry, *cpu_metric);
    }
}

fn gpu_performance_panel(ui: &mut egui::Ui, telemetry: &Telemetry) {
    ui.heading("GPU timestamps");
    match &telemetry.gpu_status {
        Reading::Value(()) => {
            ui.label("Timestamp collection available");
        }
        Reading::Unavailable(reason) => {
            unavailable(ui, reason);
        }
    }
    ui.weak("Asynchronous GPU measurements keep their source frame ID, not the readback frame. Pass times are not summed.");
    ui.weak("Draw commands cover the standard Pending submission only, excluding independent clears, graph-external uploads and presentation.");
    ui.weak("Root graph queue elapsed spans submissions and may include gaps between them. It is not GPU busy and excludes graph-external uploads and presentation.");
    gpu_sampling_coverage(ui, &telemetry.gpu_sampling);
    if let Some(latest) = telemetry.gpu.iter().max_by_key(|frame| frame.at) {
        ui.label(format!(
            "Latest attempt: source {}, render {}, device {}",
            latest.id.0, latest.render_frame, latest.device_epoch
        ));
        if let Reading::Unavailable(reason) = &latest.render_graph {
            ui.weak(reason.description());
        }
    }
    if let Some(frame) = latest_measured_gpu(telemetry) {
        ui.label("Latest measured source frame (asynchronous)");
        sample_time(ui, frame.at, telemetry.at);
        value_grid(ui, "gpu_timestamp_values").show(ui, |ui| {
            value_row(ui, "Root graph scope", frame.scope.label());
            value_row(ui, "GPU source frame ID", frame.id.0.to_string());
            value_row(ui, "Render frame ID", frame.render_frame.to_string());
            value_row(ui, "Render device epoch", frame.device_epoch.to_string());
            value_row(ui, "GPU source time", format_time(frame.at));
            duration_reading_row(
                ui,
                "GPU draw commands (Pending submission)",
                &frame.draw_commands,
            );
            duration_reading_row(ui, frame.scope.label(), &frame.render_graph);
        });
    } else {
        missing(ui, "No GPU source-frame samples yet");
    }
    // 回读到达顺序不一定等于源帧顺序，图表只按模型记录的源时间排序。
    let mut gpu_frames: Vec<_> = telemetry
        .gpu
        .iter()
        .skip(telemetry.gpu.len().saturating_sub(FRAME_HISTORY))
        .collect();
    gpu_frames.sort_by_key(|frame| frame.at);
    duration_plot(
        ui,
        "gpu_draw_commands_plot",
        "GPU draw commands (Pending submission)",
        gpu_frames
            .iter()
            .map(|frame| (frame.at, frame.draw_commands.value().copied())),
    );
    duration_plot(
        ui,
        "gpu_render_graph_plot",
        GpuScope::RenderGraphQueueElapsed.label(),
        gpu_frames
            .iter()
            .map(|frame| (frame.at, frame.render_graph.value().copied())),
    );
    match &telemetry.gpu_passes {
        Reading::Value(passes) if !passes.is_empty() => {
            ui.collapsing("Latest GPU passes", |ui| {
                egui::Grid::new("gpu_pass_values")
                    .striped(true)
                    .show(ui, |ui| {
                        ui.strong("Pass");
                        ui.strong("Source frame");
                        ui.strong("GPU duration");
                        ui.end_row();
                        for pass in passes {
                            ui.label(&pass.name);
                            ui.label(
                                pass.frame.map_or_else(
                                    || "Unassociated".to_owned(),
                                    |id| id.0.to_string(),
                                ),
                            );
                            ui.monospace(format_duration(pass.elapsed));
                            ui.end_row();
                        }
                    });
            });
        }
        Reading::Value(_) => {}
        Reading::Unavailable(reason) => {
            ui.weak(format!("Named GPU passes: {}", reason.description()));
        }
    }
}

fn gpu_sampling_coverage(ui: &mut egui::Ui, sampling: &GpuSampling) {
    value_grid(ui, "gpu_sampling_coverage").show(ui, |ui| {
        value_row(
            ui,
            "Attempted samples (session)",
            sampling.attempted.to_string(),
        );
        value_row(
            ui,
            "Measured samples (session)",
            sampling.measured.to_string(),
        );
        value_row(ui, "Pending readbacks", sampling.pending.to_string());
        value_row(
            ui,
            "Skipped / query pool busy (session)",
            sampling.skipped_busy.to_string(),
        );
        value_row(ui, "Failed samples (session)", sampling.failed.to_string());
        value_row(
            ui,
            "Dropped samples (session)",
            sampling.dropped.to_string(),
        );
        value_row(
            ui,
            "Orphaned samples (session)",
            sampling.orphaned.to_string(),
        );
    });
}

fn duration_plot(
    ui: &mut egui::Ui,
    id: &'static str,
    title: &str,
    samples: impl IntoIterator<Item = (Duration, Option<Duration>)>,
) {
    ui.label(title);
    let segments = duration_segments(samples);
    if segments.is_empty() {
        missing(ui, "No measured values in retained history");
        return;
    }
    ui.scope(|ui| {
        ui.visuals_mut().extreme_bg_color = CHART_SURFACE;
        Plot::new(id)
            .height(140.0)
            .include_y(0.0)
            .x_axis_label("Source session time (s)")
            .y_axis_label("ms")
            .allow_scroll(false)
            .show(ui, |plot_ui| {
                for (index, points) in segments.into_iter().enumerate() {
                    if points.len() == 1 {
                        plot_ui.points(
                            Points::new(title, points)
                                .id(egui::Id::new((id, index)))
                                .radius(4.0)
                                .color(CHART_LINE),
                        );
                    } else {
                        plot_ui.line(
                            Line::new(title, points)
                                .id(egui::Id::new((id, index)))
                                .width(2.0)
                                .color(CHART_LINE),
                        );
                    }
                }
            });
    });
}

fn duration_segments(
    samples: impl IntoIterator<Item = (Duration, Option<Duration>)>,
) -> Vec<Vec<[f64; 2]>> {
    let mut segments = Vec::new();
    let mut current = Vec::new();
    for (at, duration) in samples.into_iter().take(FRAME_HISTORY) {
        if let Some(duration) = duration {
            current.push([at.as_secs_f64(), duration.as_secs_f64() * 1_000.0]);
        } else if !current.is_empty() {
            segments.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        segments.push(current);
    }
    segments
}

fn sample_tables(ui: &mut egui::Ui, telemetry: &Telemetry, metric: CpuMetric) {
    ui.label("CPU source samples (newest first)");
    egui::ScrollArea::both()
        .id_salt("cpu_source_table_scroll")
        .max_height(220.0)
        .show(ui, |ui| {
            egui::Grid::new("cpu_source_table")
                .striped(true)
                .show(ui, |ui| {
                    for heading in [
                        "Source frame",
                        "Session time",
                        "Frame interval",
                        metric.label(),
                    ] {
                        ui.strong(heading);
                    }
                    ui.end_row();
                    for frame in telemetry.cpu.iter().rev().take(FRAME_HISTORY) {
                        ui.monospace(frame.id.0.to_string());
                        ui.monospace(format_time(frame.at));
                        optional_duration_cell(ui, frame.interval);
                        optional_duration_cell(ui, frame.spans[metric.index()]);
                        ui.end_row();
                    }
                });
        });
    ui.label("GPU source samples (reverse retained order)");
    egui::ScrollArea::both()
        .id_salt("gpu_source_table_scroll")
        .max_height(220.0)
        .show(ui, |ui| {
            egui::Grid::new("gpu_source_table")
                .striped(true)
                .show(ui, |ui| {
                    for heading in [
                        "Source frame",
                        "Render frame",
                        "Device epoch",
                        "Root graph scope",
                        "Source time",
                        "Draw commands (Pending)",
                        "Root graph queue elapsed",
                    ] {
                        ui.strong(heading);
                    }
                    ui.end_row();
                    for frame in telemetry.gpu.iter().rev().take(FRAME_HISTORY) {
                        ui.monospace(frame.id.0.to_string());
                        ui.monospace(frame.render_frame.to_string());
                        ui.monospace(frame.device_epoch.to_string());
                        ui.label(frame.scope.label());
                        ui.monospace(format_time(frame.at));
                        duration_reading_cell(ui, &frame.draw_commands);
                        duration_reading_cell(ui, &frame.render_graph);
                        ui.end_row();
                    }
                });
        });
}

#[cfg(test)]
mod tests {
    use bevy::prelude::default;

    use super::*;
    use crate::model::{CpuFrame, FrameContext, FrameId, Unavailable};

    // FPS 从真实帧间隔计算，缺样或零间隔返回不可用。
    #[test]
    fn fps_uses_observed_intervals_and_missing_or_zero_is_not_infinity() {
        let mut telemetry = Telemetry::default();
        assert!(recent_fps(&telemetry).is_none());
        for id in 0..3 {
            let mut frame = CpuFrame::empty(FrameId(id), Duration::ZERO);
            frame.interval = Some(Duration::from_millis(20));
            telemetry.push_cpu(frame);
        }
        assert!((recent_fps(&telemetry).unwrap() - 50.0).abs() < f64::EPSILON);
        telemetry.clear_history();
        let mut frame = CpuFrame::empty(FrameId(4), Duration::ZERO);
        frame.interval = Some(Duration::ZERO);
        telemetry.push_cpu(frame);
        assert!(recent_fps(&telemetry).is_none());
    }

    // 最新 GPU 尝试待回读时，仍可取得此前最近完成的测量。
    #[test]
    fn pending_latest_attempt_does_not_hide_a_completed_gpu_measurement() {
        let mut telemetry = Telemetry::default();
        for (id, reading) in [
            (4, Reading::Value(Duration::from_millis(2))),
            (5, Reading::Unavailable(Unavailable::Pending)),
        ] {
            telemetry.push_gpu(GpuFrame {
                id: FrameId(id),
                at: Duration::from_secs(id),
                render_frame: id,
                device_epoch: 1,
                context: FrameContext::unobserved(),
                scope: GpuScope::RenderGraphQueueElapsed,
                draw_commands: reading.clone(),
                render_graph: reading,
            });
        }
        assert_eq!(latest_measured_gpu(&telemetry).unwrap().id, FrameId(4));
        assert_eq!(telemetry.gpu.back().unwrap().id, FrameId(5));
    }

    // 缺样将曲线切分为独立线段，真实零值仍保留为数据点。
    #[test]
    fn missing_samples_split_lines_instead_of_becoming_zeros_or_interpolation() {
        let samples = [
            (Duration::ZERO, Some(Duration::ZERO)),
            (Duration::from_secs(1), None),
            (Duration::from_secs(2), Some(Duration::from_millis(3))),
        ];
        assert_eq!(
            duration_segments(samples),
            vec![vec![[0.0, 0.0]], vec![[2.0, 3.0]]]
        );
    }

    // 曲线数据点总数受帧历史容量限制。
    #[test]
    fn chart_point_count_is_bounded() {
        let samples = (0..1_000).map(|second| (Duration::from_secs(second), Some(Duration::ZERO)));
        assert_eq!(
            duration_segments(samples)
                .iter()
                .map(Vec::len)
                .sum::<usize>(),
            FRAME_HISTORY
        );
    }

    // GPU 绘制与根图测量保持各自可用性，真实零值与待回读独立呈现。
    #[test]
    fn gpu_draw_and_root_graph_keep_independent_availability() {
        let frame = GpuFrame {
            id: FrameId(7),
            render_frame: 5,
            device_epoch: 2,
            at: Duration::from_secs(1),
            context: FrameContext::unobserved(),
            scope: GpuScope::RenderGraphQueueElapsed,
            draw_commands: Reading::Value(Duration::ZERO),
            render_graph: Reading::Unavailable(Unavailable::Pending),
        };
        let draw = duration_segments([(frame.at, frame.draw_commands.value().copied())]);
        let root_graph = duration_segments([(frame.at, frame.render_graph.value().copied())]);
        assert_eq!(draw, vec![vec![[1.0, 0.0]]]);
        assert!(root_graph.is_empty());
    }

    // 窄性能面板保留全部 CPU 数值单元格，文字边界保持在面板内。
    #[test]
    fn narrow_performance_panel_keeps_numeric_cells_inside_the_panel() {
        let ctx = egui::Context::default();
        let telemetry = Telemetry::default();
        let mut metric = CpuMetric::MainSchedule;
        let mut sample_table = false;
        for width in [220.0, 280.0, 480.0] {
            for _ in 0..3 {
                ctx.run_ui(
                    egui::RawInput {
                        screen_rect: Some(egui::Rect::from_min_size(
                            egui::Pos2::ZERO,
                            egui::vec2(width, 1800.0),
                        )),
                        ..default()
                    },
                    |root| {
                        egui::CentralPanel::default().show(root, |ui| {
                            performance_panel(ui, &telemetry, &mut metric, &mut sample_table);
                        });
                    },
                )
                .drop_without_applying_deltas();
            }
            let output = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(width, 1800.0),
                    )),
                    ..default()
                },
                |root| {
                    egui::CentralPanel::default().show(root, |ui| {
                        performance_panel(ui, &telemetry, &mut metric, &mut sample_table);
                    });
                },
            );
            let mut cells = 0;
            for clipped in &output.shapes {
                if let egui::Shape::Text(text) = &clipped.shape
                    && text.galley.text() == "N/A"
                {
                    cells += 1;
                    assert!(
                        clipped.shape.visual_bounding_rect().max.x <= width + 1.0,
                        "宽度 {width} 下数值单元格超出面板：{:?}",
                        clipped.shape.visual_bounding_rect()
                    );
                }
            }
            assert_eq!(
                cells,
                CpuMetric::ALL.len(),
                "宽度 {width} 下必须保留所有 CPU 数值单元格"
            );
            output.drop_without_applying_deltas();
        }
    }
}
