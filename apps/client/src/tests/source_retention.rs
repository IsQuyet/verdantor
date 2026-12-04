//! 在客户端帧边界按分配身份比较体素载荷的持有路径。

use std::{collections::HashMap, time::Instant};

use bevy::{input::keyboard::Key, prelude::*};
use render::NaturalScene;
use serde_json::{Value, json};
use space::ChunkKey;
use voxel::{Lookup, PayloadAllocation, PayloadAllocationId};
use world_state::CommitPoint;

use crate::runtime::ClientRuntime;

use super::{
    input_events::{press_right, tap},
    smooth_edit::{aim_at_seam, await_saved_display, presentation},
};

const CONFIRMED: u8 = 1;
const HELD: u8 = 2;
const PREDICTED: u8 = 4;
const DISPLAY: u8 = 8;
const INSTALLED: u8 = 16;
const REPLICA: u8 = CONFIRMED | HELD | PREDICTED;
const DERIVED: u8 = DISPLAY | INSTALLED;

#[derive(Default)]
struct Inventory<'a>(HashMap<PayloadAllocationId<'a>, (usize, u8)>);

impl<'a> Inventory<'a> {
    fn mark(&mut self, root: u8, item: PayloadAllocation<'a>) -> bool {
        let (bytes, roots) = self.0.entry(item.id()).or_insert((item.bytes(), 0));
        debug_assert_eq!(*bytes, item.bytes());
        let first = *roots & root == 0;
        *roots |= root;
        first
    }

    fn bytes(&self, select: impl Fn(u8) -> bool) -> usize {
        self.0
            .values()
            .filter(|(_, owners)| select(*owners))
            .map(|(bytes, _)| bytes)
            .sum()
    }
}

pub(super) fn snapshot(app: &App, stage: &str) -> Option<Value> {
    let start = Instant::now();
    let world = app.world();
    let view = presentation(world)?;
    let scene = world.get_resource::<NaturalScene>()?;
    let display = world.resource::<ClientRuntime>().display()?;
    let confirmed = view.confirmed();
    let mut inventory = Inventory::default();
    for chunk in confirmed.chunks() {
        chunk
            .data()
            .data()
            .visit_payload_allocations(|item| inventory.mark(CONFIRMED, item));
    }
    let mut held = 0;
    for entry in confirmed.holdings() {
        if !matches!(confirmed.snapshot(entry.key), Lookup::Known(_)) {
            let Lookup::Known(chunk) = confirmed.held_snapshot(entry.key) else {
                panic!("实际持有账必须可以读取对应区块：{:?}", entry.key);
            };
            held += 1;
            chunk
                .data()
                .data()
                .visit_payload_allocations(|item| inventory.mark(HELD, item));
        }
    }
    let mut predicted = 0;
    for chunk in view.predicted_chunks() {
        predicted += 1;
        chunk
            .data()
            .data()
            .visit_payload_allocations(|item| inventory.mark(PREDICTED, item));
    }
    display.visit_cached_sources(|sources| {
        sources.visit_payload_allocations(|item| inventory.mark(DISPLAY, item));
    });
    scene.visit_installed_sources(|sources| {
        sources.visit_payload_allocations(|item| inventory.mark(INSTALLED, item));
    });
    let scene = scene.stats();
    let display = display.stats();
    let count = inventory.0.len();
    let union = inventory.bytes(|_| true);
    let root = |root| inventory.bytes(|owners| owners & root != 0);
    Some(json!({
        "kind": "source_retention", "stage": stage, "allocations": count,
        "confirmed_chunks": confirmed.len(), "confirmed_commit": confirmed.at().map(|at| at.seq().value()),
        "unmaintained_chunks": held, "predicted_chunks": predicted,
        "display_cache_records": display.meshes, "display_in_flight": display.in_flight,
        "scene_packing": scene.packing, "scene_prepared": scene.prepared,
        "bytes": {
            "observed_union": union, "confirmed": root(CONFIRMED), "unmaintained": root(HELD),
            "predicted": root(PREDICTED), "replica": root(REPLICA), "display_cache": root(DISPLAY),
            "scene_installed": root(INSTALLED), "derived_union": root(DERIVED),
            "derived_outside_confirmed": inventory.bytes(|o| o & DERIVED != 0 && o & CONFIRMED == 0),
            "derived_outside_observed_replica": inventory.bytes(|o| o & DERIVED != 0 && o & REPLICA == 0),
            "display_outside_replica_and_scene": inventory.bytes(|o| o == DISPLAY),
            "scene_outside_replica_and_display": inventory.bytes(|o| o == INSTALLED),
        },
        "inventory_us": start.elapsed().as_micros(),
    }))
}

pub(super) fn measure_edit(app: &mut App, mut record: impl FnMut(&App, &str)) -> CommitPoint {
    let anchor = aim_at_seam(app);
    let other = anchor.checked_offset([1, 2, 0]).unwrap();
    let keys = [ChunkKey::containing(anchor), ChunkKey::containing(other)];
    assert_ne!(keys[0], keys[1]);
    tap(app, KeyCode::Digit2, Key::Character("2".into()));
    let before = presentation(app.world()).unwrap().confirmed().at().unwrap();
    record(app, "edit_before");
    press_right(app);
    record(app, "edit_after_input");
    let applied = await_saved_display(app, before, keys);
    record(app, "edit_confirmed_display");
    applied
}

#[cfg(test)]
mod tests {
    use voxel::{ChunkData, ChunkIndex, NaturalId, NaturalSample, VoxelSample};

    use super::*;

    // 两道显示根共享一个旧载荷时只计一次，仍被副本持有的共同分配不算额外留存。
    #[test]
    fn shared_old_allocations_count_once_without_double_billing_live_replica() {
        let mut editor = ChunkData::uniform(VoxelSample::AIR).edit();
        let index = ChunkIndex::new(0).unwrap();
        editor.set_natural(index, NaturalSample::new(NaturalId(0), 144).unwrap());
        let old = editor.finish();
        let mut editor = old.edit();
        editor.set_natural(index, NaturalSample::new(NaturalId(0), 145).unwrap());
        let current = editor.finish();
        let mut inventory = Inventory::default();
        for (data, root) in [(&current, CONFIRMED), (&old, DISPLAY), (&old, INSTALLED)] {
            data.visit_payload_allocations(|item| inventory.mark(root, item));
        }
        let old_heap = old.memory_usage().heap_bytes;
        let shared = inventory.bytes(|owners| owners & REPLICA != 0 && owners & DERIVED != 0);
        let old_only = inventory.bytes(|owners| owners & DERIVED != 0 && owners & REPLICA == 0);
        assert_eq!(inventory.bytes(|owners| owners & DERIVED != 0), old_heap);
        assert_eq!(old_only + shared, old_heap);
        assert!(shared > 0 && old_only > 0);
        assert_eq!(
            inventory.bytes(|owners| owners == DISPLAY || owners == INSTALLED),
            0
        );
    }
}
