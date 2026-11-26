use bevy_egui::egui;

use super::super::super::model::{MemoryBasis, Reading, Telemetry};
use super::super::widgets::{
    format_bytes, memory_lines, missing, sample_time, unavailable, value_grid, value_row,
};

pub(in super::super) fn cpu_memory_panel(ui: &mut egui::Ui, telemetry: &Telemetry) {
    ui.heading("Process memory");
    ui.weak(
        "OS process counters. RSS and private commit are different views, not additive categories.",
    );
    match &telemetry.process {
        Reading::Value(sample) => {
            sample_time(ui, sample.at, telemetry.at);
            let memory = &sample.value;
            value_grid(ui, "process_memory_values").show(ui, |ui| {
                value_row(ui, "Working set / RSS", format_bytes(memory.working_set));
                value_row(ui, "Private commit", format_bytes(memory.private_commit));
                value_row(
                    ui,
                    "Peak working set",
                    format_bytes(memory.peak_working_set),
                );
                value_row(
                    ui,
                    "Virtual address space",
                    format_bytes(memory.virtual_bytes),
                );
            });
        }
        Reading::Unavailable(reason) => {
            unavailable(ui, reason);
        }
    }
    ui.separator();
    ui.heading("Tracked CPU payloads");
    ui.weak("Reachable payload and CPU asset payload use distinct accounting bases. They do not reconcile to RSS or private commit and must not be summed across bases.");
    ui.weak("Unattributed: integrated server residency, transport queues, worker scratch, ECS and CPU allocator overhead. No measured value is inferred from their configured limits.");
    match &telemetry.payload {
        Reading::Value(sample) => {
            sample_time(ui, sample.at, telemetry.at);
            value_grid(ui, "display_budget_accounting").show(ui, |ui| {
                value_row(
                    ui,
                    "Display budget accounting total",
                    format_bytes(sample.value.display_accounted_total),
                );
            });
            ui.weak("The display accounting total is a budget counter, not a process-memory total or a claim of disjoint allocations.");
            memory_lines(
                ui,
                "cpu_payload_lines",
                sample.value.lines.iter().filter(|line| {
                    matches!(
                        line.basis,
                        MemoryBasis::ReachablePayload | MemoryBasis::CpuSceneAsset
                    )
                }),
            );
        }
        Reading::Unavailable(reason) => {
            unavailable(ui, reason);
        }
    }
}

pub(in super::super) fn gpu_memory_panel(ui: &mut egui::Ui, telemetry: &Telemetry) {
    ui.heading("GPU allocator");
    ui.weak("Allocator allocations and reserved blocks are not logical resource payload or WDDM process usage. Allocated and reserved must not be added.");
    match &telemetry.gpu_allocator {
        Reading::Value(sample) => {
            sample_time(ui, sample.at, telemetry.at);
            value_grid(ui, "gpu_allocator_values").show(ui, |ui| {
                value_row(ui, "Allocated", format_bytes(sample.value.allocated));
                value_row(ui, "Reserved", format_bytes(sample.value.reserved));
            });
            ui.collapsing("Allocator groups", |ui| {
                egui::Grid::new("gpu_allocator_groups")
                    .striped(true)
                    .show(ui, |ui| {
                        for heading in ["Group", "Allocated bytes", "Allocations"] {
                            ui.strong(heading);
                        }
                        ui.end_row();
                        for group in &sample.value.groups {
                            ui.label(&group.name);
                            ui.monospace(format_bytes(group.bytes));
                            ui.monospace(group.allocations.to_string());
                            ui.end_row();
                        }
                    });
            });
        }
        Reading::Unavailable(reason) => {
            unavailable(ui, reason);
        }
    }
    ui.separator();
    ui.heading("Logical GPU payload");
    ui.weak("Resource payload estimates only. This is not allocator commitment, physical VRAM residency, or an additional quantity to add to those counters.");
    memory_lines(ui, "gpu_logical_lines", telemetry.gpu_logical.iter());
    if let Reading::Value(sample) = &telemetry.payload {
        memory_lines(
            ui,
            "gpu_payload_lines",
            sample
                .value
                .lines
                .iter()
                .filter(|line| matches!(line.basis, MemoryBasis::GpuLogicalPayload)),
        );
    }
    ui.separator();
    ui.heading("WDDM process usage");
    ui.weak("OS per-process counters, grouped by adapter instance. Dedicated and shared usage are shown separately and are not added to allocator or logical counters.");
    match &telemetry.gpu_process {
        Reading::Value(sample) => {
            sample_time(ui, sample.at, telemetry.at);
            if sample.value.is_empty() {
                missing(ui, "No adapter instance reported by the process sampler");
            }
            for adapter in &sample.value {
                ui.group(|ui| {
                    ui.label(&adapter.instance);
                    value_grid(ui, ("gpu_process_adapter", &adapter.instance)).show(ui, |ui| {
                        value_row(ui, "Dedicated usage", format_bytes(adapter.dedicated));
                        value_row(ui, "Shared usage", format_bytes(adapter.shared));
                    });
                });
            }
        }
        Reading::Unavailable(reason) => {
            unavailable(ui, reason);
        }
    }
}
