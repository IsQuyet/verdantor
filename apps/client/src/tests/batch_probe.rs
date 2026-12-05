//! 在已完成的离屏渲染帧读取分箱工作与批次键，不改变调度。

use std::{any::TypeId, collections::HashSet, hash::Hash};

use bevy::{
    core_pipeline::core_3d::Opaque3d,
    pbr::{PrepassPipeline, Shadow},
    prelude::World,
    render::{
        batching::gpu_preprocessing::{SceneUnpackingBuffers, SceneUnpackingJob},
        render_phase::{UNIFORM_ALLOCATION_WORKGROUP_SIZE, ViewBinnedRenderPhases},
    },
};
use serde_json::{Value, json};

pub(super) fn capture(world: &World) -> Value {
    let buffers = world.resource::<SceneUnpackingBuffers>();
    let opaque = world.resource::<ViewBinnedRenderPhases<Opaque3d>>();
    let shadows = world.resource::<ViewBinnedRenderPhases<Shadow>>();
    let prepass = world.resource::<PrepassPipeline>();
    let mut views = Vec::new();
    for (key, buffers) in &buffers.view_phase_buffers {
        let jobs = buffers
            .indexed_unpacking_jobs
            .iter()
            .chain(&buffers.non_indexed_unpacking_jobs);
        if jobs.clone().next().is_none() {
            continue;
        }
        let (phase, material_split) = if key.phase == TypeId::of::<Opaque3d>() {
            let split = material_split(opaque[&key.view].multidrawable_meshes.keys(), |key| {
                &mut key.material_bind_group_index
            });
            ("main_opaque", Some(split))
        } else if key.phase == TypeId::of::<Shadow>() {
            let split = material_split(shadows[&key.view].multidrawable_meshes.keys(), |key| {
                &mut key.material_bind_group_index
            });
            ("shadow", Some(split))
        } else {
            ("other", None)
        };
        let counts = count_jobs(jobs);
        views.push((
            phase,
            key.view.subview_index,
            key.view.main_entity.to_bits(),
            json!({
                "phase": phase,
                "view": format!("{:?}", key.view),
                "indexed_jobs": buffers.indexed_unpacking_jobs.len(),
                "non_indexed_jobs": buffers.non_indexed_unpacking_jobs.len(),
                "singleton_jobs": counts.singleton_jobs,
                "bins": counts.bins,
                "instances": counts.instances,
                "uniform_allocation_workgroups": counts.allocation_workgroups,
                "material_split": material_split,
                "native_depth_clip_control": prepass.depth_clip_control_supported,
            }),
        ));
    }
    assert!(views.iter().any(|view| view.0 == "main_opaque"));
    views.sort_unstable_by_key(|view| (view.0, view.1, view.2));
    Value::Array(views.into_iter().map(|view| view.3).collect())
}

fn material_split<'a, K: Clone + Eq + Hash + 'a>(
    keys: impl ExactSizeIterator<Item = &'a K>,
    material_binding: impl Fn(&mut K) -> &mut Option<u32>,
) -> Value {
    let set_count = keys.len();
    let mut unbound_sets = 0;
    let mut groups = HashSet::new();
    let mut without_material = HashSet::new();
    for key in keys {
        let mut key = key.clone();
        if let Some(group) = material_binding(&mut key).take() {
            groups.insert(group);
        } else {
            unbound_sets += 1;
        }
        without_material.insert(key);
    }
    json!({
        "directory_sets": set_count,
        "sets_without_a_material_binding": unbound_sets,
        "distinct_material_bindings": groups.len(),
        "sets_without_material_in_key": without_material.len(),
    })
}

#[derive(Default)]
struct JobCounts {
    singleton_jobs: usize,
    bins: u64,
    instances: u64,
    allocation_workgroups: u64,
}

fn count_jobs<'a>(jobs: impl Iterator<Item = &'a SceneUnpackingJob>) -> JobCounts {
    let mut counts = JobCounts::default();
    for job in jobs {
        counts.singleton_jobs += usize::from(job.bin_count == 1 && job.mesh_instance_count == 1);
        counts.bins += u64::from(job.bin_count);
        counts.instances += u64::from(job.mesh_instance_count);
        let local = job.bin_count.div_ceil(UNIFORM_ALLOCATION_WORKGROUP_SIZE);
        // 多组才另做一组 global scan，再给首组以外的每组执行一次 fan。
        counts.allocation_workgroups += u64::from(local) * if local > 1 { 2 } else { 1 };
    }
    counts
}
