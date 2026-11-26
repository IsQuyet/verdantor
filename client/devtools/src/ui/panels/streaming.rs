use bevy_egui::egui;

use super::super::super::model::{Reading, Telemetry};
use super::super::widgets::{
    format_bytes, format_rate, optional_id, sample_time, unavailable, value_grid, value_row,
};

pub(in super::super) fn streaming_panel(ui: &mut egui::Ui, telemetry: &Telemetry) {
    ui.heading("Streaming / world display");
    ui.weak("Read-only sampled counters. Freeze and Clear history do not pause, clear or edit the world.");
    match &telemetry.flow {
        Reading::Unavailable(reason) => {
            unavailable(ui, reason);
        }
        Reading::Value(sample) => {
            sample_time(ui, sample.at, telemetry.at);
            let flow = &sample.value;
            value_grid(ui, "streaming_values").show(ui, |ui| {
                value_row(ui, "Current session", &flow.current_session);
                value_row(ui, "Recovery stage", flow.recovery_stage.label());
                value_row(
                    ui,
                    "Projected session",
                    flow.applied_projection_session.as_deref().unwrap_or("N/A"),
                );
                value_row(
                    ui,
                    "Requested subscription",
                    optional_id(flow.requested_subscription),
                );
                value_row(
                    ui,
                    "Adopted subscription",
                    optional_id(flow.adopted_subscription),
                );
                value_row(
                    ui,
                    "World center (chunk)",
                    flow.center
                        .map_or_else(|| "N/A".to_owned(), |[x, y, z]| format!("{x}, {y}, {z}")),
                );
                value_row(
                    ui,
                    "Requested distance",
                    format!("{:.1} m", flow.requested_meters),
                );
                value_row(ui, "Mesher", &flow.mesher);
                value_row(ui, "Display targets", flow.display_targets.to_string());
                value_row(ui, "Confirmed chunks", flow.confirmed_chunks.to_string());
                value_row(ui, "Staged chunks", flow.staged_chunks.to_string());
                value_row(ui, "CPU meshes", flow.cpu_meshes.to_string());
                value_row(
                    ui,
                    "Nonempty scene groups",
                    flow.scene_nonempty_groups.to_string(),
                );
                value_row(ui, "In flight", flow.in_flight.to_string());
                value_row(ui, "Waiting", flow.waiting.to_string());
                value_row(ui, "CPU display blocked", flow.blocked.to_string());
                value_row(
                    ui,
                    "Scene installation blocked",
                    flow.scene_blocked.to_string(),
                );
                value_row(ui, "Retired groups", flow.retired_groups.to_string());
                value_row(
                    ui,
                    "Pending scene",
                    if flow.pending_scene { "Yes" } else { "No" },
                );
            });
            ui.separator();
            streaming_completion_rates(ui, telemetry);
            ui.separator();
            ui.heading("Session work totals");
            ui.weak("Cumulative work counters, not per-frame rates. Clearing chart history does not reset them.");
            value_grid(ui, "streaming_totals").show(ui, |ui| {
                let totals = &flow.totals;
                value_row(ui, "Adopted", totals.adopted.to_string());
                value_row(ui, "Mesh submitted", totals.mesh_submitted.to_string());
                value_row(ui, "Mesh installed", totals.mesh_installed.to_string());
                value_row(ui, "Mesh stale", totals.mesh_stale.to_string());
                value_row(ui, "Scene prepared", totals.scene_prepared.to_string());
                value_row(ui, "Scene installed", totals.scene_installed.to_string());
                value_row(ui, "Scene removed", totals.scene_removed.to_string());
                value_row(
                    ui,
                    "Scene submitted payload",
                    format_bytes(totals.scene_submitted_bytes),
                );
            });
        }
    }
}

fn streaming_completion_rates(ui: &mut egui::Ui, telemetry: &Telemetry) {
    ui.heading("Observed completion rates");
    match &telemetry.flow_window {
        Reading::Unavailable(reason) => unavailable(ui, reason),
        Reading::Value(window) => {
            let seconds = window.value.duration.as_secs_f64();
            ui.weak(format!(
                "Measured over {seconds:.3} s, not inferred from render FPS"
            ));
            let totals = &window.value.completed;
            value_grid(ui, "streaming_rates").show(ui, |ui| {
                for (label, count) in [
                    ("Adopted / s", totals.adopted),
                    ("Mesh submitted / s", totals.mesh_submitted),
                    ("Mesh installed / s", totals.mesh_installed),
                    ("Mesh stale / s", totals.mesh_stale),
                    ("Scene prepared / s", totals.scene_prepared),
                    ("Scene installed / s", totals.scene_installed),
                    ("Scene removed / s", totals.scene_removed),
                    ("Scene payload bytes / s", totals.scene_submitted_bytes),
                ] {
                    value_row(ui, label, format_rate(count, seconds));
                }
            });
        }
    }
}
