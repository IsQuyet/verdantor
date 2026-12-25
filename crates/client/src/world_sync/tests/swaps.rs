use bevy::light::NotShadowCaster;

use super::super::*;
use super::harness::{SyncHarness, sample_geometry};

#[test]
fn refinement_holds_parent_until_all_children_pack_then_swaps_atomically() {
    let mut h = SyncHarness::new(false);

    let anc = LodCoord::new(2, ChunkCoord::new(0, 0, 0));
    h.sync.apply_world_event(WorldEvent::MeshReady {
        coord: anc,
        geometry: sample_geometry(),
    });
    h.finish_pack_sample(anc);
    h.step_ecs();

    assert_eq!(h.sync.visible_mesh_count(), 1);
    assert_eq!(h.sync.lod_mesh_counts(), [0, 0, 1, 0, 0]);
    let anc_entity = h.sync.installed[&anc].entity;
    assert_eq!(
        h.world.entity(anc_entity).get::<Transform>().unwrap().scale,
        Vec3::splat(4.0)
    );
    assert!(!h.world.entity(anc_entity).contains::<NotShadowCaster>());

    // 细化为 3 个 L1 子块：通过权威 MeshSwapBatch 交接，在最后一个子块完成打包前，粗祖先保持可见且先打包好的子块不提前安装。
    let children = [
        LodCoord::new(1, ChunkCoord::new(0, 0, 0)),
        LodCoord::new(1, ChunkCoord::new(1, 0, 0)),
        LodCoord::new(1, ChunkCoord::new(0, 0, 1)),
    ];
    h.sync
        .apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
            install: children
                .into_iter()
                .map(|c| (c, sample_geometry()))
                .collect(),
            unload: vec![anc],
        }));
    assert_eq!(h.sync.superseded_count(), 1);
    assert_eq!(h.sync.installed.len(), 1);

    for c in children[..2].iter().copied() {
        h.finish_pack_sample(c);
    }
    // children[2] 仍在 pending_pack 中。
    h.step_ecs();
    assert!(h.world.get_entity(anc_entity).is_ok());
    assert_eq!(h.sync.installed.len(), 1);
    assert!(h.sync.installed.contains_key(&anc));
    assert_eq!(h.sync.superseded_count(), 1);

    // 最后一个子块完成打包：同一帧原子安装全部子块并即时销毁粗祖先（零白洞、零 Z-fighting）。
    h.finish_pack_sample(children[2]);
    h.step_ecs();

    assert!(h.world.get_entity(anc_entity).is_err());
    assert_eq!(h.sync.superseded_count(), 0);
    assert_eq!(h.sync.lod_mesh_counts(), [0, 3, 0, 0, 0]);
    assert_eq!(h.world.resource::<Assets<Mesh>>().len(), 3);
}

#[test]
fn coarsening_and_out_of_range_unloads_never_leak_entities_or_holes() {
    let mut h = SyncHarness::new(false);

    let c0 = LodCoord::new(0, ChunkCoord::new(0, 0, 0));
    let c1 = LodCoord::new(0, ChunkCoord::new(1, 0, 0));
    let far = LodCoord::new(3, ChunkCoord::new(5, 0, 0));
    for coord in [c0, c1, far] {
        h.finish_pack_sample(coord);
    }
    h.step_ecs();
    assert_eq!(h.sync.lod_mesh_counts(), [2, 0, 0, 1, 0]);

    // 粗化替换 c0/c1 -> anc (L1) 通过 MeshSwapBatch 交接，同时远景 far 离开视距立即进入常规卸载队列。
    let anc = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
    h.sync
        .apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
            install: vec![(anc, sample_geometry())],
            unload: vec![c0, c1],
        }));
    h.sync.apply_world_event(WorldEvent::MeshUnloaded(far));
    assert_eq!(h.sync.superseded_count(), 2);
    assert_eq!(h.sync.pending_despawn_count(), 1);

    h.step_ecs();
    assert_eq!(h.sync.pending_despawn_count(), 0);
    assert_eq!(h.sync.superseded_count(), 2);

    h.finish_pack_sample(anc);
    h.step_ecs();

    assert_eq!(h.sync.superseded_count(), 0);
    assert_eq!(h.sync.pending_despawn_count(), 0);
    assert_eq!(h.sync.lod_mesh_counts(), [0, 1, 0, 0, 0]);
    assert_eq!(h.world.resource::<Assets<Mesh>>().len(), 1);
}

#[test]
fn edit_during_refinement_shares_superseded_swap_rule_without_parent_child_overlap() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let mut h = SyncHarness::new(false);
    let mut streamer = WorldStreamer::new(
        TerrainGenerator::new(TerrainConfig::default()),
        StreamerConfig {
            max_lod: 0,
            ..StreamerConfig::default()
        },
    )
    .with_content(content);
    streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);
    ev.clear();
    streamer.poll(&mut ev);

    // 1. 安装 L1 粗父块。
    let anc = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
    h.finish_pack_sample(anc);
    h.step_ecs();
    let anc_entity = h.sync.installed[&anc].entity;

    // 2. 开始细化为 2 个 L0 子块：通过权威 MeshSwapBatch 入队打包，粗父块保持在屏等待。
    let c0 = LodCoord::l0(ChunkCoord::new(0, 0, 0));
    let c1 = LodCoord::l0(ChunkCoord::new(1, 0, 0));
    h.sync
        .apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
            install: vec![(c0, sample_geometry()), (c1, sample_geometry())],
            unload: vec![anc],
        }));
    assert_eq!(h.sync.superseded_count(), 1);
    assert_eq!(h.sync.installed.len(), 1);

    // 3. 在兄弟块 c1 仍在 pending_pack 时，即时编辑 c0 并经 poll() 唯一出口交付：
    //    必须与流式安装共用换挡规则——不得提前安装 c0 导致父子同屏重叠！
    let outcome = streamer.edit_block([4, 16, 4], brick);
    assert_eq!(outcome.modified_voxels, 1);
    assert!(outcome.dirty_chunks.contains(&c0.coord));
    let expected_tris = streamer
        .collider()
        .get(c0.coord)
        .unwrap()
        .geometry()
        .indices
        .len()
        / 3;
    h.apply_edit_immediately(&mut streamer, &outcome.dirty_chunks);
    assert!(
        !h.sync.installed.contains_key(&c0),
        "兄弟块未打包完成前，编辑子块不得提前安装造成父子 Z-fighting"
    );
    assert!(h.sync.pending_install.contains_key(&c0));
    assert!(h.world.get_entity(anc_entity).is_ok());

    // 4. 兄弟块 c1 完成打包：整组（含编辑后的 c0）原子替换并退役粗父块。
    h.finish_pack_sample(c1);
    h.step_ecs();

    assert!(h.world.get_entity(anc_entity).is_err());
    assert_eq!(h.sync.superseded_count(), 0);
    assert!(h.sync.installed.contains_key(&c0));
    assert!(h.sync.installed.contains_key(&c1));
    assert_eq!(
        h.sync.installed[&c0].triangles, expected_tris,
        "原子替换后必须使用编辑后的新几何"
    );
}

#[test]
fn cross_neighbor_transition_spec_swap_commits_atomically_same_frame() {
    let mut h = SyncHarness::new(false);

    // 1. 初始安装两个相邻 L1 粗块：anc (0,0,0) 与跨邻块 nb (1,0,0)。
    let anc = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
    let nb = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
    for coord in [anc, nb] {
        h.finish_pack_sample(coord);
    }
    h.step_ecs();
    let orig_anc_entity = h.sync.installed[&anc].entity;
    let orig_nb_entity = h.sync.installed[&nb].entity;

    // 2. 权威流式器发出单一原子换挡批次：细化 anc -> c0，并同步更新跨邻块 nb 的过渡面网格。
    let c0 = LodCoord::l0(ChunkCoord::new(0, 0, 0));
    h.sync
        .apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
            install: vec![(c0, sample_geometry()), (nb, sample_geometry())],
            unload: vec![anc],
        }));

    // 仅 nb 先打包完成，c0 仍在 pending_pack：跨邻块 nb 不得提前热替，anc 不得提前销毁（零单边缝）。
    h.finish_pack_sample(nb);
    h.step_ecs();
    assert_eq!(
        h.sync.installed[&nb].entity, orig_nb_entity,
        "跨邻块过渡面网格必须与被细化子块同帧原子提交，不得抢跑制造 1 帧边界缝"
    );
    assert!(h.sync.installed.contains_key(&anc));
    assert!(!h.sync.installed.contains_key(&c0));

    // c0 打包完成：同帧一次性提交 c0 + 新 nb 并退役 anc。
    h.finish_pack_sample(c0);
    h.step_ecs();
    assert!(h.world.get_entity(orig_anc_entity).is_err());
    assert!(h.sync.installed.contains_key(&c0));
    assert_ne!(h.sync.installed[&nb].entity, orig_nb_entity);
    assert_eq!(h.sync.superseded_count(), 0);
    assert!(h.sync.pending_swaps.is_empty());
}

#[test]
fn chained_and_reversed_swap_batches_compose_cleanly_without_overlap_or_leak() {
    let mut h = SyncHarness::new(false);

    // 安装初始 L2 祖块 A（保留强引用以验证快速折返零重打包）。
    let a = LodCoord::new(2, ChunkCoord::new(0, 0, 0));
    let a_geom = sample_geometry();
    h.finish_pack_arc(a, &a_geom);
    h.step_ecs();
    let orig_a_entity = h.sync.installed[&a].entity;

    // 1. 快速折返：A -> {B0, B1} 尚未打包完成时，立即逆转 {B0, B1} -> A（同一 Arc）。
    let b0 = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
    let b1 = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
    h.sync
        .apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
            install: vec![(b0, sample_geometry()), (b1, sample_geometry())],
            unload: vec![a],
        }));
    assert_eq!(h.sync.superseded_count(), 1);
    h.sync
        .apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
            install: vec![(a, Arc::clone(&a_geom))],
            unload: vec![b0, b1],
        }));
    assert!(
        h.sync.pending_swaps.is_empty() && h.sync.pending_pack.is_empty(),
        "快速折返同一 Arc 必须直接抵消换挡批次且零重打包"
    );
    assert_eq!(h.sync.installed[&a].entity, orig_a_entity);
    assert_eq!(h.sync.superseded_count(), 0);

    // 2. 级联细化：A -> {B0, B1} 尚未打包完成时，B0 继续细化为 {C0, C1} -> 合并为净原子替换 A -> {B1, C0, C1}。
    let c0 = LodCoord::l0(ChunkCoord::new(0, 0, 0));
    let c1 = LodCoord::l0(ChunkCoord::new(1, 0, 0));
    h.sync
        .apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
            install: vec![(b0, sample_geometry()), (b1, sample_geometry())],
            unload: vec![a],
        }));
    h.sync
        .apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
            install: vec![(c0, sample_geometry()), (c1, sample_geometry())],
            unload: vec![b0],
        }));
    assert!(!h.sync.pending_pack.contains_key(&b0));
    assert_eq!(h.sync.pending_swaps.len(), 1);
    assert_eq!(h.sync.superseded_count(), 1);

    for coord in [b1, c0, c1] {
        h.finish_pack_sample(coord);
    }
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
    let mut streamer = WorldStreamer::new(
        TerrainGenerator::new(TerrainConfig::default()),
        StreamerConfig {
            max_lod: 0,
            ..StreamerConfig::default()
        },
    )
    .with_content(content);
    streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);
    ev.clear();
    streamer.poll(&mut ev);

    // 1. 安装 L1 父块 P。
    let parent = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
    h.finish_pack_sample(parent);
    h.step_ecs();
    assert!(h.sync.installed.contains_key(&parent));

    // 2. 局部细化：仅 C0 替换 P（P 留在待退役批次，等待 C0 打包）。
    let c0 = LodCoord::l0(ChunkCoord::new(0, 0, 0));
    let c1 = LodCoord::l0(ChunkCoord::new(1, 0, 0));
    let c2 = LodCoord::l0(ChunkCoord::new(0, 0, 1));
    h.sync
        .apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
            install: vec![(c0, sample_geometry())],
            unload: vec![parent],
        }));

    // 3. 视野扩展后世界层对已退役 P 下的另一子块 C1 发独立 MeshReady：
    //    必须自动并入 P 的未提交换挡批次，即使 C1 先打包完也不得与 P 同屏重叠。
    h.sync.apply_world_event(WorldEvent::MeshReady {
        coord: c1,
        geometry: sample_geometry(),
    });
    h.finish_pack_sample(c1);
    h.step_ecs();
    assert!(
        h.sync.installed.contains_key(&parent) && !h.sync.installed.contains_key(&c1),
        "C1 必须等待所属父块 P 换挡批次一起提交，不得与 P 同屏重叠"
    );

    // 4. 在 P 仍未退役时，另一子块 C2 经即时编辑与 poll() 唯一出口进入 apply_edit_immediately：
    //    不得被 has_installed_ancestor 吞掉，而应并入 P 的换挡批次，随 C0 就绪后同帧原子上屏。
    let outcome = streamer.edit_block([4, 16, 36], brick);
    assert_eq!(outcome.modified_voxels, 1);
    assert!(outcome.dirty_chunks.contains(&c2.coord));
    h.apply_edit_immediately(&mut streamer, &outcome.dirty_chunks);
    assert!(
        h.sync.installed.contains_key(&parent) && !h.sync.installed.contains_key(&c2),
        "C0 未打包前 C2 必须挂在 P 的换挡批次内等待，不得提前安装也不得被静默丢弃"
    );

    // 5. C0 完成打包：单帧原子安装 C0/C1/C2 并退役 P（零重叠、零永久缺失）。
    h.finish_pack_sample(c0);
    h.step_ecs();
    assert!(!h.sync.installed.contains_key(&parent));
    assert!(h.sync.installed.contains_key(&c0));
    assert!(h.sync.installed.contains_key(&c1));
    assert!(h.sync.installed.contains_key(&c2));
    assert!(h.sync.pending_swaps.is_empty());
    assert_eq!(h.sync.superseded_count(), 0);
}

#[test]
fn empty_swap_install_slot_counts_as_queued_in_probe_and_demand_snapshot() {
    let mut h = SyncHarness::new(false);

    let c0 = LodCoord::l0(ChunkCoord::new(0, 0, 0));
    let anc = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
    let nb = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
    h.finish_pack_sample(c0);
    h.step_ecs();

    // 粗化批次：anc 为空几何（SwapInstallSlot::Empty），但同批邻块 nb 仍在等待打包，故 c0 暂留屏幕。
    h.sync
        .apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
            install: vec![
                (anc, Arc::new(SurfaceGeometry::default())),
                (nb, sample_geometry()),
            ],
            unload: vec![c0],
        }));

    assert_eq!(
        h.sync.probe_spatial_point([8.0, 8.0, 8.0], None),
        SpatialProbeStatus::ValidParentFallback,
        "空几何粗化槽等待同批邻块打包期间，旧细块合法在屏，必须分类为 ValidParentFallback"
    );
    let snap = h.sync.spatial_demand_snapshot(None);
    assert_eq!(
        snap.undelivered_target_chunks, 2,
        "pending_pack(nb) + SwapInstallSlot::Empty(anc) 必须均计入未交付排队数"
    );
}
