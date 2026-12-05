//! 在已完成的离屏渲染帧读取分箱工作与主通道批次键，不改变调度。

use std::{any::TypeId, collections::HashSet};

use bevy::{
    core_pipeline::core_3d::Opaque3d,
    pbr::Shadow,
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
            let sets = &opaque[&key.view].multidrawable_meshes;
            let mut groups = HashSet::new();
            let mut without_material = HashSet::new();
            for key in sets.keys() {
                groups.insert(key.material_bind_group_index);
                let mut key = key.clone();
                key.material_bind_group_index = None;
                without_material.insert(key);
            }
            (
                "main_opaque",
                Some(json!({
                    "directory_sets": sets.len(),
                    "distinct_material_bindings": groups.len(),
                    "sets_without_material_in_key": without_material.len(),
                })),
            )
        } else if key.phase == TypeId::of::<Shadow>() {
            ("shadow", None)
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
            }),
        ));
    }
    assert!(views.iter().any(|view| view.0 == "main_opaque"));
    views.sort_unstable_by_key(|view| (view.0, view.1, view.2));
    Value::Array(views.into_iter().map(|view| view.3).collect())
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
