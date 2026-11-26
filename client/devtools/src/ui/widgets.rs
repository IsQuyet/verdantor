use std::time::Duration;

use bevy_egui::egui;

use super::super::model::{MemoryLine, Reading, Unavailable};

#[expect(
    clippy::cast_precision_loss,
    reason = "速率仅用于近似显示，报告保留整数计数和精确观测窗口"
)]
pub(super) fn format_rate(count: u64, seconds: f64) -> String {
    format!("{:.2}", count as f64 / seconds)
}

pub(super) fn value_grid(ui: &egui::Ui, id: impl egui::AsIdSalt) -> egui::Grid {
    // 两列在面板可用宽度内换行，不让长标签把数值推到裁剪区域之外。
    let column_width = (ui.available_width() - ui.spacing().item_spacing.x).max(0.0) * 0.5;
    egui::Grid::new(id)
        .num_columns(2)
        .min_col_width(0.0)
        .max_col_width(column_width)
}

pub(super) fn value_row(ui: &mut egui::Ui, label: &str, value: impl Into<egui::WidgetText>) {
    ui.label(label);
    ui.label(value);
    ui.end_row();
}

pub(super) fn optional_duration_row(ui: &mut egui::Ui, label: &str, value: Option<Duration>) {
    ui.label(label);
    optional_duration_cell(ui, value);
    ui.end_row();
}

pub(super) fn duration_reading_row(ui: &mut egui::Ui, label: &str, reading: &Reading<Duration>) {
    ui.label(label);
    duration_reading_cell(ui, reading);
    ui.end_row();
}

pub(super) fn duration_reading_cell(ui: &mut egui::Ui, reading: &Reading<Duration>) {
    match reading {
        Reading::Value(value) => {
            ui.monospace(format_duration(*value));
        }
        Reading::Unavailable(reason) => {
            unavailable(ui, reason);
        }
    }
}

pub(super) fn optional_duration_cell(ui: &mut egui::Ui, duration: Option<Duration>) {
    if let Some(duration) = duration {
        ui.monospace(format_duration(duration));
    } else {
        ui.weak("N/A")
            .on_hover_text("No measurement for this source frame");
    }
}

pub(super) fn unavailable(ui: &mut egui::Ui, reason: &Unavailable) {
    ui.weak(format!("N/A - {}", reason.description()));
}

pub(super) fn missing(ui: &mut egui::Ui, reason: &str) {
    ui.weak(format!("N/A - {reason}"));
}

pub(super) fn sample_time(ui: &mut egui::Ui, at: Duration, now: Duration) {
    ui.weak(format!(
        "Sampled at {}, age {} of this telemetry session",
        format_time(at),
        format_time(now.saturating_sub(at))
    ));
}

pub(super) fn format_duration(duration: Duration) -> String {
    format!("{:.3} ms", duration.as_secs_f64() * 1_000.0)
}

pub(super) fn format_time(at: Duration) -> String {
    format!("{:.3} s", at.as_secs_f64())
}

pub(super) fn optional_id(id: Option<u64>) -> String {
    id.map_or_else(|| "N/A".to_owned(), |id| id.to_string())
}

#[expect(
    clippy::cast_precision_loss,
    reason = "人类可读的字节显示允许舍入，原始整数保留在 Telemetry 中"
)]
pub(super) fn format_bytes(bytes: u64) -> String {
    const KIB: u64 = 1_024;
    const MIB: u64 = KIB * KIB;
    const GIB: u64 = MIB * KIB;
    if bytes >= GIB {
        format!("{:.2} GiB", bytes as f64 / GIB as f64)
    } else if bytes >= MIB {
        format!("{:.2} MiB", bytes as f64 / MIB as f64)
    } else if bytes >= KIB {
        format!("{:.2} KiB", bytes as f64 / KIB as f64)
    } else {
        format!("{bytes} B")
    }
}

pub(super) fn memory_lines<'a>(
    ui: &mut egui::Ui,
    id: &'static str,
    lines: impl IntoIterator<Item = &'a MemoryLine>,
) {
    let mut lines = lines.into_iter().peekable();
    if lines.peek().is_none() {
        missing(ui, "No tracked values reported for this accounting basis");
        return;
    }
    egui::ScrollArea::horizontal()
        .id_salt((id, "scroll"))
        .show(ui, |ui| {
            egui::Grid::new(id).striped(true).show(ui, |ui| {
                for heading in ["Counter", "Bytes", "Accounting basis"] {
                    ui.strong(heading);
                }
                ui.end_row();
                for line in lines {
                    ui.label(&line.name);
                    match &line.bytes {
                        Reading::Value(bytes) => {
                            ui.monospace(format_bytes(*bytes));
                        }
                        Reading::Unavailable(reason) => {
                            unavailable(ui, reason);
                        }
                    }
                    ui.label(line.basis.label());
                    ui.end_row();
                }
            });
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    // 真实零内存值格式化为零字节。
    #[test]
    fn true_zero_memory_is_displayed_as_zero_not_unavailable() {
        assert_eq!(format_bytes(0), "0 B");
    }
}
