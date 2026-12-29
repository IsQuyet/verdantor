use std::sync::Arc;

use content::ContentRegistry;
use voxel::{ChunkCoord, LodCoord};

use crate::visual_streamer::{VisualEvent, VisualSwapBatch};

use super::super::*;
use super::harness::{
    SyncHarness, coarse_lod1_view, fine_lod1_view, make_l0_pair, make_lod1_pair, sample_packed_arc,
};

#[test]
fn refinement_holds_parent_until_budget_allows_then_swaps_atomically() {
    let mut h = SyncHarness::new(false);

    let anc = LodCoord::new(2, ChunkCoord::new(5, 0, 0));
    h.ready_sample(anc);
    h.step_ecs();

    assert_eq!(h.world.entities().len(), h.baseline_entities);
    assert_eq!(h.sync.visible_mesh_count(), 1);
    assert_eq!(h.sync.lod_mesh_counts(), [0, 0, 1, 0, 0]);
    let anc_slot = h.sync.installed[&anc].slot_id;
    assert_eq!(h.sync.installed[&anc].slot_gpu.scale(), 4.0);
    assert!(h.sync.installed[&anc].slot_gpu.casts_shadow());

    // 先提交一个更近的 3 块换挡批次占满单帧上传预算（3 块/帧），迫使较远的 anc 细化批次跨帧滞留 pending_swaps。
    let closer_old = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
    h.ready_sample(closer_old);
    h.step_ecs();
    let closer_children = [
        LodCoord::l0(ChunkCoord::new(0, 0, 0)),
        LodCoord::l0(ChunkCoord::new(1, 0, 0)),
        LodCoord::l0(ChunkCoord::new(0, 0, 1)),
    ];
    h.apply_event(VisualEvent::MeshSwap(VisualSwapBatch {
        install: closer_children
            .into_iter()
            .map(|c| (c, Some(sample_packed_arc())))
            .collect(),
        unload: vec![closer_old],
    }));

    // 细化 anc -> 3 个 L1 子块：跨帧节流期间粗祖先保持在屏且先到子块不得提前安装。
    let children = [
        LodCoord::new(1, ChunkCoord::new(10, 0, 0)),
        LodCoord::new(1, ChunkCoord::new(11, 0, 0)),
        LodCoord::new(1, ChunkCoord::new(10, 0, 1)),
    ];
    h.apply_event(VisualEvent::MeshSwap(VisualSwapBatch {
        install: children
            .into_iter()
            .map(|c| (c, Some(sample_packed_arc())))
            .collect(),
        unload: vec![anc],
    }));
    assert_eq!(h.sync.superseded_count(), 2);

    // 第 1 帧仅提交更近的 3 块批次；anc 细化批次整批延后到第 2 帧。
    h.step_ecs();
    assert!(h.sync.installed.contains_key(&anc));
    assert_eq!(h.sync.installed[&anc].slot_id, anc_slot);
    for c in children {
        assert!(!h.sync.installed.contains_key(&c));
    }
    assert_eq!(h.sync.superseded_count(), 1);

    // 第 2 帧：整批原子安装全部子块并即时释放粗祖先槽位（零白洞、零 Z-fighting）。
    h.step_ecs();
    assert!(!h.sync.installed.contains_key(&anc));
    assert_eq!(h.sync.superseded_count(), 0);
    assert_eq!(h.sync.lod_mesh_counts(), [3, 3, 0, 0, 0]);
    assert_eq!(h.arena().stats_snapshot().active_slots, 6);
    assert_eq!(h.world.entities().len(), h.baseline_entities);
}

#[test]
fn coarsening_and_out_of_range_unloads_never_leak_entities_or_holes() {
    let mut h = SyncHarness::new(false);

    let t_src = LodCoord::l0(ChunkCoord::new(0, 0, 0));
    let c0 = LodCoord::l0(ChunkCoord::new(10, 0, 0));
    let c1 = LodCoord::l0(ChunkCoord::new(11, 0, 0));
    for coord in [t_src, c0, c1] {
        h.ready_sample(coord);
    }
    h.step_ecs();
    let far = LodCoord::new(3, ChunkCoord::new(5, 0, 0));
    h.ready_sample(far);
    h.step_ecs();
    assert_eq!(h.sync.lod_mesh_counts(), [3, 0, 0, 1, 0]);

    // 更近的粗化批次占满第 1 帧 3 块预算；较远的 c0/c1 -> anc (L1) 在 pending_swaps 跨帧等待，far 立即卸载。
    h.apply_event(VisualEvent::MeshSwap(VisualSwapBatch {
        install: vec![
            (
                LodCoord::new(1, ChunkCoord::new(0, 0, 0)),
                Some(sample_packed_arc()),
            ),
            (
                LodCoord::new(1, ChunkCoord::new(0, 1, 0)),
                Some(sample_packed_arc()),
            ),
            (
                LodCoord::new(1, ChunkCoord::new(0, 2, 0)),
                Some(sample_packed_arc()),
            ),
        ],
        unload: vec![t_src],
    }));
    let anc = LodCoord::new(1, ChunkCoord::new(5, 0, 0));
    h.apply_event(VisualEvent::MeshSwap(VisualSwapBatch {
        install: vec![(anc, Some(sample_packed_arc()))],
        unload: vec![c0, c1],
    }));
    h.apply_event(VisualEvent::MeshUnloaded(far));
    assert_eq!(h.sync.superseded_count(), 3);
    assert_eq!(h.arena().stats_snapshot().active_slots, 3);

    // 第 1 帧提交更近的 3 块粗化；c0/c1 仍保留在屏等待下一帧预算。
    h.step_ecs();
    assert_eq!(h.sync.superseded_count(), 2);
    assert!(h.sync.installed.contains_key(&c0));
    assert!(h.sync.installed.contains_key(&c1));

    // 第 2 帧提交 c0/c1 -> anc。
    h.step_ecs();
    assert_eq!(h.sync.superseded_count(), 0);
    assert_eq!(h.sync.lod_mesh_counts(), [0, 4, 0, 0, 0]);
    assert_eq!(h.arena().stats_snapshot().active_slots, 4);
    assert_eq!(h.world.entities().len(), h.baseline_entities);
}

#[test]
fn edit_during_refinement_shares_superseded_swap_rule_without_parent_child_overlap() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let mut h = SyncHarness::new(false);
    let (mut vworld, mut streamer) = make_lod1_pair(&content);

    // 1. 先在粗视距下安装 L1 父块 anc。
    let anc = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
    streamer.update_view(&vworld, coarse_lod1_view());
    let mut ev = Vec::new();
    streamer.wait_until_idle(&vworld, &mut ev);
    for e in ev.drain(..) {
        h.apply_event(e);
    }
    while !h.sync.pending_install.is_empty() || !h.sync.pending_swaps.is_empty() {
        h.step_ecs();
    }
    assert!(h.sync.installed.contains_key(&anc));

    // 2. 切入近距细化并暂停流式构网，使兄弟块尚未齐备，粗父块保持在屏等待。
    streamer.set_in_flight_limits(1, 0);
    streamer.update_view(&vworld, fine_lod1_view());

    // 3. 在兄弟块尚未齐备时即时编辑子块 c0：不得提前安装造成父子同屏重叠。
    let c0 = LodCoord::l0(ChunkCoord::new(2, 0, 0));
    let report = vworld.edit_block([2 * 32 + 4, 16, 4], brick).unwrap();
    assert_eq!(report.modified_voxels, 1);
    assert!(report.dirty_chunks.contains(&c0.coord));
    let lights = streamer.notify_world_edits(&vworld, &report);
    h.apply_edit_full_immediately(&vworld, &mut streamer, &lights, &report.dirty_chunks, None);
    assert!(
        !h.sync.installed.contains_key(&c0),
        "兄弟块未齐备前，编辑子块不得提前安装造成父子 Z-fighting"
    );
    assert!(h.sync.installed.contains_key(&anc));
    h.assert_installed_no_overlap_and_bytes_conserved();

    // 4. 放开构网限流：整组（含编辑后的 c0）原子替换并退役粗父块，全程零重叠。
    streamer.set_in_flight_limits(16, 16);
    for _ in 0..512 {
        ev.clear();
        streamer.wait_one_done_and_poll(&vworld, &mut ev);
        for e in ev.drain(..) {
            h.apply_event(e);
        }
        h.step_ecs();
        h.assert_installed_no_overlap_and_bytes_conserved();
        h.sync.streamer_idle = streamer.is_idle();
        if h.sync.is_settled() {
            break;
        }
    }
    assert!(h.sync.is_settled());
    assert!(!h.sync.installed.contains_key(&anc));
    assert_eq!(h.sync.superseded_count(), 0);
    assert!(h.sync.installed.contains_key(&c0));
    assert!(h.sync.installed[&c0].triangles > 0);
}

#[test]
fn cross_neighbor_transition_spec_swap_commits_atomically_same_frame() {
    let mut h = SyncHarness::new(false);

    // 1. 初始安装两个相邻 L1 粗块：anc (5,0,0) 与跨邻块 nb (6,0,0)，以及近处占位父块。
    let closer_old = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
    let anc = LodCoord::new(1, ChunkCoord::new(5, 0, 0));
    let nb = LodCoord::new(1, ChunkCoord::new(6, 0, 0));
    for coord in [closer_old, anc, nb] {
        h.ready_sample(coord);
    }
    h.step_ecs();
    let orig_nb_slot = h.sync.installed[&nb].slot_id;

    // 2. 更近的 3 块细化批次占满第 1 帧上传预算，使 anc -> {c0, nb(new)} 跨帧等待。
    h.apply_event(VisualEvent::MeshSwap(VisualSwapBatch {
        install: vec![
            (
                LodCoord::l0(ChunkCoord::new(0, 0, 0)),
                Some(sample_packed_arc()),
            ),
            (
                LodCoord::l0(ChunkCoord::new(1, 0, 0)),
                Some(sample_packed_arc()),
            ),
            (
                LodCoord::l0(ChunkCoord::new(0, 0, 1)),
                Some(sample_packed_arc()),
            ),
        ],
        unload: vec![closer_old],
    }));
    let c0 = LodCoord::l0(ChunkCoord::new(10, 0, 0));
    h.apply_event(VisualEvent::MeshSwap(VisualSwapBatch {
        install: vec![
            (c0, Some(sample_packed_arc())),
            (nb, Some(sample_packed_arc())),
        ],
        unload: vec![anc],
    }));

    // 第 1 帧仅提交近处批次：跨邻块 nb 不得提前热替，anc 不得提前销毁（零单边缝）。
    h.step_ecs();
    assert_eq!(
        h.sync.installed[&nb].slot_id, orig_nb_slot,
        "跨邻块过渡面网格必须与被细化子块同帧原子提交，不得抢跑制造 1 帧边界缝"
    );
    assert!(h.sync.installed.contains_key(&anc));
    assert!(!h.sync.installed.contains_key(&c0));

    // 第 2 帧：同帧一次性提交 c0 + 新 nb 并退役 anc。
    h.step_ecs();
    assert!(!h.sync.installed.contains_key(&anc));
    assert!(h.sync.installed.contains_key(&c0));
    assert_ne!(h.sync.installed[&nb].slot_id, orig_nb_slot);
    assert_eq!(h.sync.superseded_count(), 0);
    assert!(h.sync.pending_swaps.is_empty());
}

#[test]
fn chained_and_reversed_swap_batches_compose_cleanly_without_overlap_or_leak() {
    let mut h = SyncHarness::new(false);

    // 安装初始 L2 祖块 A（保留强引用以验证快速折返与 GPU LRU 恢复）。
    let a = LodCoord::new(2, ChunkCoord::new(0, 0, 0));
    let a_mesh = sample_packed_arc();
    h.ready_arc(a, Arc::clone(&a_mesh));
    h.step_ecs();
    let orig_a_slot = h.sync.installed[&a].slot_id;

    // 1. 尚未提交时快速折返：A -> {B0, B1} 立即逆转 {B0, B1} -> A（同一 Arc）直接抵消。
    let b0 = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
    let b1 = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
    h.apply_event(VisualEvent::MeshSwap(VisualSwapBatch {
        install: vec![
            (b0, Some(sample_packed_arc())),
            (b1, Some(sample_packed_arc())),
        ],
        unload: vec![a],
    }));
    assert_eq!(h.sync.superseded_count(), 1);
    h.apply_event(VisualEvent::MeshSwap(VisualSwapBatch {
        install: vec![(a, Some(Arc::clone(&a_mesh)))],
        unload: vec![b0, b1],
    }));
    assert!(
        h.sync.pending_swaps.is_empty(),
        "快速折返同一 Arc 必须直接抵消换挡批次"
    );
    assert_eq!(h.sync.installed[&a].slot_id, orig_a_slot);
    assert_eq!(h.sync.superseded_count(), 0);

    // 2. 提交 A -> {B0, B1} 使 A 泊入 GPU LRU，再逆转 {B0, B1} -> A（同一 Arc）验证零上传槽位恢复。
    h.apply_event(VisualEvent::MeshSwap(VisualSwapBatch {
        install: vec![
            (b0, Some(sample_packed_arc())),
            (b1, Some(sample_packed_arc())),
        ],
        unload: vec![a],
    }));
    h.step_ecs();
    assert!(!h.sync.installed.contains_key(&a));
    assert!(h.sync.gpu_lru.entries.contains_key(&a));

    h.apply_event(VisualEvent::MeshSwap(VisualSwapBatch {
        install: vec![(a, Some(Arc::clone(&a_mesh)))],
        unload: vec![b0, b1],
    }));
    h.step_ecs();
    assert_eq!(h.sync.installed[&a].slot_id, orig_a_slot);
    assert_eq!(h.sync.gpu_lru_restores_total, 1);
    assert!(!h.sync.gpu_lru.entries.contains_key(&a));

    // 3. 级联细化：A -> {B0, B1} 尚未提交时，B0 继续细化为 {C0, C1} -> 合并为净原子替换 A -> {B1, C0, C1}。
    let c0 = LodCoord::l0(ChunkCoord::new(0, 0, 0));
    let c1 = LodCoord::l0(ChunkCoord::new(1, 0, 0));
    h.apply_event(VisualEvent::MeshSwap(VisualSwapBatch {
        install: vec![
            (b0, Some(sample_packed_arc())),
            (b1, Some(sample_packed_arc())),
        ],
        unload: vec![a],
    }));
    h.apply_event(VisualEvent::MeshSwap(VisualSwapBatch {
        install: vec![
            (c0, Some(sample_packed_arc())),
            (c1, Some(sample_packed_arc())),
        ],
        unload: vec![b0],
    }));
    assert!(!h.sync.is_chunk_queued(b0));
    assert_eq!(h.sync.pending_swaps.len(), 1);
    assert_eq!(h.sync.superseded_count(), 1);

    h.step_ecs();
    assert!(!h.sync.installed.contains_key(&a));
    assert!(!h.sync.installed.contains_key(&b0));
    assert!(h.sync.installed.contains_key(&b1));
    assert!(h.sync.installed.contains_key(&c0));
    assert!(h.sync.installed.contains_key(&c1));
    assert!(h.sync.pending_swaps.is_empty());
    assert_eq!(h.sync.superseded_count(), 0);
}

#[test]
fn independent_child_mesh_ready_and_edit_inherit_pending_ancestor_unload_swap() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let mut h = SyncHarness::new(false);
    let (mut vworld, mut streamer) = make_l0_pair(&content);
    streamer.update_focus(&vworld, ChunkCoord::new(0, 0, 0), 1);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&vworld, &mut ev);
    ev.clear();
    streamer.poll(&vworld, &mut ev);

    // 1. 安装 L1 父块 P 与用于占满第 1 帧预算的粗化占位块。
    let parent = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
    let throttle_src = LodCoord::l0(ChunkCoord::new(20, 0, 0));
    h.ready_sample(parent);
    h.ready_sample(throttle_src);
    h.step_ecs();
    assert!(h.sync.installed.contains_key(&parent));

    // 2. 粗化占位批次优先占满第 1 帧 3 块预算，使 P -> C0 滞留于 pending_swaps。
    h.apply_event(VisualEvent::MeshSwap(VisualSwapBatch {
        install: vec![
            (
                LodCoord::new(1, ChunkCoord::new(10, 0, 0)),
                Some(sample_packed_arc()),
            ),
            (
                LodCoord::new(1, ChunkCoord::new(11, 0, 0)),
                Some(sample_packed_arc()),
            ),
            (
                LodCoord::new(1, ChunkCoord::new(12, 0, 0)),
                Some(sample_packed_arc()),
            ),
        ],
        unload: vec![throttle_src],
    }));
    let c0 = LodCoord::l0(ChunkCoord::new(0, 0, 0));
    let c1 = LodCoord::l0(ChunkCoord::new(1, 0, 0));
    let c2 = LodCoord::l0(ChunkCoord::new(0, 0, 1));
    h.apply_event(VisualEvent::MeshSwap(VisualSwapBatch {
        install: vec![(c0, Some(sample_packed_arc()))],
        unload: vec![parent],
    }));

    // 3. 视野扩展后视觉层对已退役 P 下的另一子块 C1 发独立 MeshReady：
    //    必须自动并入 P 的未提交换挡批次，跨帧节流期间 C1 不得与 P 同屏重叠。
    h.ready_sample(c1);
    h.step_ecs();
    assert!(
        h.sync.installed.contains_key(&parent) && !h.sync.installed.contains_key(&c1),
        "C1 必须等待所属父块 P 换挡批次一起提交，不得与 P 同屏重叠"
    );

    // 4. 在 P 仍未退役时，另一子块 C2 经即时编辑与 poll() 唯一出口进入 apply_edit_immediately：
    //    不得被 has_installed_ancestor 吞掉，而应并入 P 的换挡批次，同帧整批原子安装 C0/C1/C2 并退役 P。
    let report = vworld.edit_block([4, 16, 36], brick).unwrap();
    assert_eq!(report.modified_voxels, 1);
    assert!(report.dirty_chunks.contains(&c2.coord));
    let lights = streamer.notify_world_edits(&vworld, &report);
    h.apply_edit_full_immediately(&vworld, &mut streamer, &lights, &report.dirty_chunks, None);
    assert!(!h.sync.installed.contains_key(&parent));
    assert!(h.sync.installed.contains_key(&c0));
    assert!(h.sync.installed.contains_key(&c1));
    assert!(h.sync.installed.contains_key(&c2));
    assert!(h.sync.pending_swaps.is_empty());
    assert_eq!(h.sync.superseded_count(), 0);
}

#[test]
fn empty_swap_install_slot_is_visible_via_readonly_queue_observation() {
    let mut h = SyncHarness::new(false);

    let c0 = LodCoord::l0(ChunkCoord::new(0, 0, 0));
    let anc = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
    let nb = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
    h.ready_sample(c0);
    h.step_ecs();

    // 粗化批次：anc 为空网格（None），在未提交前两者均应出现在只读排队观测中。
    h.apply_event(VisualEvent::MeshSwap(VisualSwapBatch {
        install: vec![(anc, None), (nb, Some(sample_packed_arc()))],
        unload: vec![c0],
    }));

    assert!(h.sync.is_chunk_installed(c0));
    assert!(h.sync.is_pending_swap_unload(c0));
    assert!(h.sync.is_chunk_queued(anc));
    assert!(h.sync.is_chunk_queued(nb));
    let mut queued = Vec::new();
    h.sync.visit_queued_target_chunks(|c| queued.push(c));
    assert_eq!(
        queued.len(),
        2,
        "换挡批次中的 None(anc) 与 Some(nb) 必须均出现在只读排队观测中"
    );
    assert!(queued.contains(&anc));
    assert!(queued.contains(&nb));
}
