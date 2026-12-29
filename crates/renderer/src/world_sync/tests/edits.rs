use std::sync::Weak;
use std::time::Duration;

use content::ContentRegistry;
use voxel::{BlockId, ChunkCoord, LodCoord};
use world::VoxelWorld;
use worldgen::{TerrainConfig, TerrainGenerator};

use crate::lod_tree::{LodQuality, LodViewParams};
use crate::visual_streamer::{VisualEvent, VisualStreamer, VisualStreamerConfig, VisualSwapBatch};

use super::super::*;
use super::harness::{
    InMemoryColdSource, SyncHarness, coarse_lod1_view, fine_lod1_view, make_default_pair,
    make_l0_pair, make_lod1_pair, sample_packed_arc, sky_4000m_view,
};

#[test]
fn immediate_edit_replaces_mesh_same_frame() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let mut h = SyncHarness::new(false);
    let (mut vworld, mut streamer) = make_l0_pair(&content);

    streamer.update_focus(&vworld, ChunkCoord::new(0, 0, 0), 1);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&vworld, &mut ev);
    for e in ev.drain(..) {
        h.apply_event(e);
    }
    while !h.sync.pending_install.is_empty() || !h.sync.pending_swaps.is_empty() {
        h.step_ecs();
    }

    let coord = LodCoord::l0(ChunkCoord::new(0, 0, 0));
    let before_tris = h.sync.installed[&coord].triangles;
    let before_total = h.sync.total_triangles;

    let report = vworld.edit_block([4, 16, 4], brick).unwrap();
    assert_eq!(report.modified_voxels, 1);
    assert!(report.dirty_chunks.contains(&coord.coord));
    let lights = streamer.notify_world_edits(&vworld, &report);
    h.apply_edit_full_immediately(&vworld, &mut streamer, &lights, &report.dirty_chunks, None);

    let after_tris = h.sync.installed[&coord].triangles;
    assert_ne!(after_tris, before_tris, "编辑后三角形数必须反映新网格");
    assert_eq!(
        h.sync.total_triangles,
        before_total - before_tris + after_tris
    );
    assert!(h.sync.pending_install.is_empty());
    assert!(h.sync.pending_swaps.is_empty());
    h.assert_installed_no_overlap_and_bytes_conserved();
}

#[test]
fn interleaved_refinement_and_single_channel_edits_have_no_overlap_holes_or_byte_drift() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let mut h = SyncHarness::new(false);
    let (mut vworld, mut streamer) = make_lod1_pair(&content);

    // 1. 先在粗视距下稳态安装 L1 地形（确认 anc 作为 L1 已安装）。
    let anc = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
    streamer.update_view(&vworld, coarse_lod1_view());
    let mut events = Vec::new();
    streamer.wait_until_idle(&vworld, &mut events);
    for ev in events.drain(..) {
        h.apply_event(ev);
    }
    while !h.sync.pending_install.is_empty() || !h.sync.pending_swaps.is_empty() {
        h.step_ecs();
        h.assert_installed_no_overlap_and_bytes_conserved();
    }
    assert!(
        h.sync.installed.contains_key(&anc),
        "粗视距下应先安装 L1 节点"
    );
    let coarse_l0_count = h.sync.installed_by_level[0];

    // 2. 切入近距触发连续 L1 -> L0 细化，并在安装交错途中对已交付 L0 块执行即时本地编辑。
    streamer.update_view(&vworld, fine_lod1_view());
    let edited_lod = LodCoord::l0(ChunkCoord::new(0, 0, 0));
    let mut did_edit = false;
    for _ in 0..512 {
        events.clear();
        if !did_edit || streamer.is_idle() {
            streamer.poll_with_budget(&vworld, Duration::MAX, &mut events);
        } else {
            streamer.wait_one_done_and_poll(&vworld, &mut events);
        }
        for ev in events.drain(..) {
            h.apply_event(ev);
        }

        if !did_edit && h.sync.installed.contains_key(&edited_lod) {
            let report = vworld.edit_block([4, 16, 4], brick).unwrap();
            assert_eq!(report.modified_voxels, 1);
            assert!(report.dirty_chunks.contains(&edited_lod.coord));
            let lights = streamer.notify_world_edits(&vworld, &report);
            h.apply_edit_full_immediately(
                &vworld,
                &mut streamer,
                &lights,
                &report.dirty_chunks,
                None,
            );
            h.assert_installed_no_overlap_and_bytes_conserved();

            // poll() 单通道交付后，紧随的二次 poll() 不得重复发射相同 MeshReady。
            let mut poll_check = Vec::new();
            streamer.poll(&vworld, &mut poll_check);
            assert!(
                !poll_check.iter().any(|ev| matches!(
                    ev,
                    VisualEvent::MeshReady { coord, .. } if *coord == edited_lod
                )),
                "单通道交付后后续 poll() 不得重复发射 MeshReady"
            );
            for ev in poll_check {
                h.apply_event(ev);
            }
            did_edit = true;
        }

        h.step_ecs();
        h.assert_installed_no_overlap_and_bytes_conserved();

        h.sync.streamer_idle = streamer.is_idle();
        if h.sync.is_settled() {
            break;
        }
    }

    assert!(did_edit, "细化过程中应完成一次即时编辑");
    assert!(h.sync.is_settled(), "连续细化与编辑交错后必须完全收敛");
    assert_eq!(h.sync.superseded_count(), 0);
    assert!(!h.sync.installed.contains_key(&anc), "粗祖先细化后必须退役");
    assert!(h.sync.installed_by_level[0] > coarse_l0_count);
    assert_eq!(vworld.sample_voxel([4, 16, 4]).unwrap().block, brick);
}

#[test]
fn staged_edit_before_siblings_ready_defers_delivery_without_overlap_while_parent_pending_install()
{
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let mut h = SyncHarness::new(false);
    let (mut vworld, mut streamer) = make_lod1_pair(&content);

    let anc = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
    streamer.update_view(&vworld, coarse_lod1_view());
    let mut events = Vec::new();
    streamer.wait_until_idle(&vworld, &mut events);
    for ev in events.drain(..) {
        h.apply_event(ev);
    }
    // 故意先让父块 anc 滞留在客户端 pending_install（尚未安装）。
    assert!(h.sync.pending_install.contains_key(&anc));

    streamer.set_in_flight_limits(1, 0);
    streamer.update_view(&vworld, fine_lod1_view());

    // 在兄弟尚未齐备时编辑子块：经 poll() 单通道也不得提前发射暂存子块，也不得抢装造成重叠。
    let target_lod = LodCoord::l0(ChunkCoord::new(2, 0, 0));
    let report = vworld.edit_block([2 * 32 + 4, 16, 4], brick).unwrap();
    assert_eq!(report.modified_voxels, 1);
    assert!(report.dirty_chunks.contains(&target_lod.coord));
    let lights = streamer.notify_world_edits(&vworld, &report);
    h.apply_edit_full_immediately(&vworld, &mut streamer, &lights, &report.dirty_chunks, None);
    assert!(!h.sync.installed.contains_key(&target_lod));
    h.step_ecs();
    h.assert_ecs_visible_no_overlap_and_bytes_conserved();

    // 放开流式上限补齐剩余兄弟：target_lod 只通过 poll() 唯一交付一次且全程逐帧零重叠。
    streamer.set_in_flight_limits(16, 16);
    let mut target_mesh_ready_count = 0_usize;
    for _ in 0..512 {
        events.clear();
        streamer.wait_one_done_and_poll(&vworld, &mut events);
        for ev in events.drain(..) {
            match &ev {
                VisualEvent::MeshReady { coord, .. } if *coord == target_lod => {
                    target_mesh_ready_count += 1;
                }
                VisualEvent::MeshSwap(batch)
                    if batch.install.iter().any(|(coord, _)| *coord == target_lod) =>
                {
                    target_mesh_ready_count += 1;
                }
                _ => {}
            }
            h.apply_event(ev);
        }
        h.step_ecs();
        h.assert_ecs_visible_no_overlap_and_bytes_conserved();
        h.sync.streamer_idle = streamer.is_idle();
        if h.sync.is_settled() {
            break;
        }
    }
    assert!(h.sync.is_settled());
    assert_eq!(
        target_mesh_ready_count, 1,
        "暂存子块释放后必须仅交付唯一一次 MeshReady"
    );
    assert!(!h.sync.installed.contains_key(&anc));
    assert!(h.sync.installed.contains_key(&target_lod));
}

#[test]
fn edit_completing_refinement_with_seven_empty_siblings_hides_or_despawns_parent_same_frame() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let target_c0 = ChunkCoord::new(2, 2, 0);
    let target_lod = LodCoord::l0(target_c0);
    let anc = LodCoord::new(1, ChunkCoord::new(1, 1, 0));

    let cases = [(true, false), (false, false), (true, true), (false, true)];
    for (keep_parent_arc, carve_to_empty) in cases {
        let generator = TerrainGenerator::new(TerrainConfig {
            base_height: 60,
            relief: 0.0,
            caves: false,
            ..TerrainConfig::default()
        });
        let mut seed_chunk = generator.generate_chunk(target_c0);
        let lp = voxel::LocalPos::from_world_voxel(2 * 32 + 4, 2 * 32 + 4, 4);
        let mut editor = seed_chunk.edit();
        editor.set_block(lp.index(), brick);
        seed_chunk = editor.finish();
        let mut cold = InMemoryColdSource::default();
        cold.chunks.insert(target_c0, Arc::new(seed_chunk));
        let mut vworld =
            VoxelWorld::with_cold_source(generator, content.emissive_rules(), Arc::new(cold));

        let mut h = SyncHarness::new(false);
        let mut streamer = VisualStreamer::new(
            generator,
            Arc::clone(&content),
            VisualStreamerConfig {
                max_in_flight_gen: 16,
                max_in_flight_mesh: 16,
                unload_hysteresis: 0,
                max_lod: 1,
            },
        );

        let coarse_view = LodViewParams {
            camera_pos: [8.0, 80.0, 8.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            max_lod: 1,
            quality: LodQuality::Low,
            sse_threshold_override: Some(0.25),
            root_radius: 2,
        };
        streamer.update_view(&vworld, coarse_view);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&vworld, &mut ev);
        let mut anc_arc = None;
        for e in ev.drain(..) {
            if let VisualEvent::MeshReady { coord, ref mesh } = e
                && coord == anc
            {
                anc_arc = mesh.clone();
            }
            h.apply_event(e);
        }
        let anc_arc = anc_arc.expect("粗视距下应交付非空 L1 父块");
        while !h.sync.pending_install.is_empty() || !h.sync.pending_swaps.is_empty() {
            h.step_ecs();
        }
        if !keep_parent_arc {
            drop(anc_arc);
            if let Some(inst) = h.sync.installed.get_mut(&anc) {
                inst.source_mesh = Weak::new();
            }
        }
        assert!(h.sync.installed.contains_key(&anc));
        let anc_slot = h.sync.installed[&anc].slot_id;

        let fine_view = LodViewParams {
            camera_pos: [48.0, 48.0, 16.0],
            sse_threshold_override: Some(0.15),
            root_radius: 3,
            ..coarse_view
        };
        streamer.set_in_flight_limits(1, 64);
        streamer.update_view(&vworld, fine_view);
        for _ in 0..512 {
            let st = streamer.stats();
            if st.pending_mesh <= 1 && st.in_flight_mesh == 0 {
                break;
            }
            ev.clear();
            streamer.wait_one_done_and_poll(&vworld, &mut ev);
            for e in ev.drain(..) {
                h.apply_event(e);
            }
        }
        let pre_edit_stats = streamer.stats();
        assert!(
            pre_edit_stats.pending_mesh <= 1 && pre_edit_stats.in_flight_mesh == 0,
            "7 个空兄弟与 L1 邻块未在预期步数内就绪: stats={pre_edit_stats:?}"
        );
        h.step_ecs();
        assert!(
            h.sync.installed.contains_key(&anc),
            "编辑前父块 anc 仍应处于已安装可见态"
        );
        assert!(
            streamer.is_desired_l0(target_c0),
            "fine_view 下 target_c0 必须属于期望 L0 切面: stats={pre_edit_stats:?}"
        );

        let report = if carve_to_empty {
            vworld
                .edit_block([2 * 32 + 4, 2 * 32 + 4, 4], BlockId(0))
                .unwrap()
        } else {
            vworld
                .edit_block([2 * 32 + 4, 2 * 32 + 8, 4], brick)
                .unwrap()
        };
        assert_eq!(report.modified_voxels, 1);
        assert!(
            report.dirty_chunks.contains(&target_c0),
            "编辑结果应包含目标脏块"
        );
        assert!(
            !report
                .affected_lods
                .iter()
                .any(|&l| l.level == 1 && l != anc),
            "内部编辑不得波及无关 L1 邻块: affected_lods={:?}",
            report.affected_lods
        );
        let lights = streamer.notify_world_edits(&vworld, &report);
        h.apply_edit_full_immediately(&vworld, &mut streamer, &lights, &report.dirty_chunks, None);

        assert!(
            streamer.is_idle(),
            "case=({keep_parent_arc}, {carve_to_empty}) 内部编辑不得触发无关 L1 邻块异步刷新: post_stats={:?}",
            streamer.stats(),
        );
        if !h.sync.pending_swaps.is_empty() {
            assert!(h.sync.installed.contains_key(&anc));
            assert!(!h.sync.installed.contains_key(&target_lod));
            h.assert_ecs_visible_no_overlap_and_bytes_conserved();
            h.step_ecs();
        }
        assert!(
            h.sync.pending_swaps.is_empty(),
            "case=({keep_parent_arc}, {carve_to_empty}) 提交完成后不应残留未决 pending_swaps"
        );
        assert_eq!(
            h.sync.installed.contains_key(&target_lod),
            !carve_to_empty,
            "case=({keep_parent_arc}, {carve_to_empty}) pre=({pre_edit_stats:?}) anc_installed={} pending_install={} post_stats={:?}",
            h.sync.installed.contains_key(&anc),
            h.sync.pending_install.len(),
            streamer.stats(),
        );
        assert!(!h.sync.installed.contains_key(&anc));
        if keep_parent_arc {
            assert!(
                h.sync
                    .gpu_lru
                    .entries
                    .get(&anc)
                    .is_some_and(|e| e.chunk.slot_id == anc_slot && !e.chunk.slot_gpu.is_active()),
                "保留强引用时父块槽位必须泊入 GPU LRU 并清零 FLAG_ACTIVE"
            );
        } else {
            assert!(!h.sync.gpu_lru.entries.contains_key(&anc));
        }
        h.assert_ecs_visible_no_overlap_and_bytes_conserved();
        streamer.shutdown();
    }
}

#[test]
fn first_brick_in_empty_sky_4000m_and_cleared_high_sky_packs_and_installs_same_frame() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let sky_view = sky_4000m_view();
    let target_c0 = ChunkCoord::new(0, 250, 0);
    let target_lod = LodCoord::l0(target_c0);
    let orig = target_c0.origin_voxel().unwrap();

    // 1. +4000m 纯空天：零多余 L0 块，首砖当帧同步 GPU 打包并安装上屏。
    {
        let mut h = SyncHarness::new(false);
        let (mut vworld, mut streamer) = make_default_pair(&content);
        streamer.update_view(&vworld, sky_view);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&vworld, &mut ev);
        for e in ev.drain(..) {
            h.apply_event(e);
        }
        h.step_ecs();
        assert!(h.sync.installed.is_empty());
        assert!(h.sync.pending_swaps.is_empty() && h.sync.pending_install.is_empty());
        assert_eq!(streamer.stats().loaded_chunks, 0);

        let report = vworld
            .edit_block([orig[0] + 4, orig[1] + 4, orig[2] + 4], brick)
            .unwrap();
        assert_eq!(report.modified_voxels, 1);
        assert!(report.dirty_chunks.contains(&target_c0));
        let lights = streamer.notify_world_edits(&vworld, &report);
        h.apply_edit_full_immediately(&vworld, &mut streamer, &lights, &report.dirty_chunks, None);
        assert!(
            h.sync.installed.contains_key(&target_lod),
            "+4000m 纯空首砖必须在编辑当帧完成安装上屏"
        );
        h.step_ecs();
        assert!(h.sync.pending_swaps.is_empty());
        h.assert_ecs_visible_no_overlap_and_bytes_conserved();
    }

    // 2. 已清空高空 270 历史脏块后放首砖：同样零多余 L0 块，当帧安装上屏无上限截断。
    {
        let air_arc = Arc::new(voxel::ChunkData::uniform(voxel::VoxelSample::AIR));
        let mut cold = InMemoryColdSource::default();
        for cz in 0..5_i64 {
            for cy in 250..256_i64 {
                for cx in 0..9_i64 {
                    cold.chunks
                        .insert(ChunkCoord::new(cx, cy, cz), Arc::clone(&air_arc));
                }
            }
        }
        let mut vworld =
            VoxelWorld::with_cold_source(generator, content.emissive_rules(), Arc::new(cold));
        let mut h = SyncHarness::new(false);
        let mut streamer = VisualStreamer::new(
            generator,
            Arc::clone(&content),
            VisualStreamerConfig::default(),
        );
        streamer.update_view(&vworld, sky_view);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&vworld, &mut ev);
        for e in ev.drain(..) {
            h.apply_event(e);
        }
        h.step_ecs();
        assert!(h.sync.installed.is_empty());
        assert_eq!(streamer.stats().loaded_chunks, 0);

        let report = vworld
            .edit_block([orig[0] + 4, orig[1] + 4, orig[2] + 4], brick)
            .unwrap();
        assert_eq!(report.modified_voxels, 1);
        assert!(report.dirty_chunks.contains(&target_c0));
        let lights = streamer.notify_world_edits(&vworld, &report);
        h.apply_edit_full_immediately(&vworld, &mut streamer, &lights, &report.dirty_chunks, None);
        assert!(
            h.sync.installed.contains_key(&target_lod),
            "已清空高空 270 历史脏块后放首砖必须在编辑当帧上屏"
        );
        h.step_ecs();
        assert!(h.sync.pending_swaps.is_empty());
        h.assert_ecs_visible_no_overlap_and_bytes_conserved();
        streamer.shutdown();
    }
}

#[test]
fn empty_ancestor_first_brick_during_in_flight_pending_swap_commits_atomically_same_frame() {
    let mut h = SyncHarness::new(false);
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let (mut vworld, mut streamer) = make_default_pair(&content);

    let old_anc = LodCoord::new(2, ChunkCoord::new(0, 62, 0));
    let empty_l1 = LodCoord::new(1, ChunkCoord::new(0, 125, 0));
    let other_l1 = LodCoord::new(1, ChunkCoord::new(1, 125, 0));
    let target_c0 = ChunkCoord::new(0, 250, 0);
    let target_lod = LodCoord::l0(target_c0);
    assert!(empty_l1.has_ancestor(old_anc));
    assert!(target_lod.has_ancestor(empty_l1));

    let old_mesh = sample_packed_arc();
    h.ready_arc(old_anc, Arc::clone(&old_mesh));
    h.step_ecs();
    assert!(h.sync.installed.contains_key(&old_anc));

    let other_mesh = sample_packed_arc();
    h.apply_event(VisualEvent::MeshSwap(VisualSwapBatch {
        install: vec![(empty_l1, None), (other_l1, Some(Arc::clone(&other_mesh)))],
        unload: vec![old_anc],
    }));
    assert_eq!(h.sync.pending_swaps.len(), 1);

    streamer.update_view(&vworld, sky_4000m_view());
    let mut ev = Vec::new();
    streamer.wait_until_idle(&vworld, &mut ev);
    streamer.set_in_flight_limits(1, 0);

    h.apply_event(VisualEvent::MeshUnloaded(empty_l1));
    let orig = target_c0.origin_voxel().unwrap();
    let report = vworld
        .edit_block([orig[0] + 4, orig[1] + 4, orig[2] + 4], brick)
        .unwrap();
    assert_eq!(report.modified_voxels, 1);
    assert!(report.dirty_chunks.contains(&target_c0));
    let lights = streamer.notify_world_edits(&vworld, &report);
    h.apply_edit_full_immediately(&vworld, &mut streamer, &lights, &report.dirty_chunks, None);

    // 所属全量就绪换挡批次当帧整批原子提交：退役 old_anc 并同时安装 target_lod 与 other_l1（零重叠、零空洞）。
    assert!(h.sync.pending_swaps.is_empty());
    assert!(!h.sync.installed.contains_key(&old_anc));
    assert!(h.sync.installed.contains_key(&target_lod));
    assert!(h.sync.installed.contains_key(&other_l1));
    h.assert_ecs_visible_no_overlap_and_bytes_conserved();
}

#[test]
fn cross_chunk_boundary_edit_refreshes_both_sides_same_frame_without_half_seam() {
    let content = ContentRegistry::builtin_core_arc();
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 7,
        base_height: 16,
        sea_level: 0,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let mut vworld = VoxelWorld::new(generator, content.emissive_rules());
    let mut streamer = VisualStreamer::new(
        generator,
        Arc::clone(&content),
        VisualStreamerConfig {
            max_lod: 0,
            ..VisualStreamerConfig::default()
        },
    );
    let mut h = SyncHarness::new(false);

    streamer.update_focus(&vworld, ChunkCoord::new(0, 0, 0), 1);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&vworld, &mut ev);
    for e in ev.drain(..) {
        h.apply_event(e);
    }
    while !h.sync.pending_install.is_empty() || !h.sync.pending_swaps.is_empty() {
        h.step_ecs();
    }

    let side_a = LodCoord::l0(ChunkCoord::new(0, 0, 0));
    let side_b = LodCoord::l0(ChunkCoord::new(1, 0, 0));
    let before_a = (
        h.sync.installed[&side_a].slot_id,
        h.sync.installed[&side_a].triangles,
    );
    let before_b = (
        h.sync.installed[&side_b].slot_id,
        h.sync.installed[&side_b].triangles,
    );

    // 在 x=16.0m（chunk 0 与 chunk 1 交界面）球形开挖自然地表，两侧必须在同一次当帧提交中同时可见更新（不调用 step_ecs）。
    let report = vworld
        .edit_natural_sphere([16.0, 8.0, 8.0], 1.5, -2000, voxel::NaturalId(0))
        .unwrap();
    assert!(report.modified_voxels > 0);
    assert!(report.dirty_chunks.contains(&side_a.coord));
    assert!(report.dirty_chunks.contains(&side_b.coord));
    let lights = streamer.notify_world_edits(&vworld, &report);
    h.apply_edit_full_immediately(&vworld, &mut streamer, &lights, &report.dirty_chunks, None);

    let after_a = (
        h.sync.installed[&side_a].slot_id,
        h.sync.installed[&side_a].triangles,
    );
    let after_b = (
        h.sync.installed[&side_b].slot_id,
        h.sync.installed[&side_b].triangles,
    );
    assert_ne!(after_a.0, before_a.0, "跨界编辑当帧必须刷新 chunk_a 槽位");
    assert_ne!(after_b.0, before_b.0, "跨界编辑当帧必须刷新 chunk_b 槽位");
    assert_ne!(after_a.1, before_a.1, "chunk_a 三角数必须反映跨界新坑洞");
    assert_ne!(after_b.1, before_b.1, "chunk_b 三角数必须反映跨界新坑洞");
    assert!(h.sync.pending_install.is_empty());
    assert!(h.sync.pending_swaps.is_empty());
    h.assert_ecs_visible_no_overlap_and_bytes_conserved();
    streamer.shutdown();
}

#[test]
fn breaking_last_high_sky_brick_unloads_gpu_light_volume_slot_via_edit_fast_path() {
    use std::sync::Mutex;

    use crate::light_volume::{DEFAULT_SKY_TILE, LightVolumeState};

    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let sky_view = sky_4000m_view();
    let focus = ChunkCoord::new(0, 250, 0);
    let target_c0 = focus;
    let orig = target_c0.origin_voxel().unwrap();
    let vox = [orig[0] + 4, orig[1] + 4, orig[2] + 4];

    let mut h = SyncHarness::new(false);
    let (mut vworld, mut streamer) = make_default_pair(&content);
    streamer.update_view(&vworld, sky_view);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&vworld, &mut ev);
    for e in ev.drain(..) {
        h.apply_event(e);
    }
    h.step_ecs();

    let upload_queue = Arc::new(Mutex::new(Vec::new()));
    let mut lv = LightVolumeState::new(Arc::clone(&upload_queue));
    lv.sync_window(focus, &streamer);
    lv.flush_to_render_queue();
    upload_queue.lock().unwrap().clear();

    let place_rep = vworld.edit_block(vox, brick).unwrap();
    assert_eq!(place_rep.modified_voxels, 1);
    let place_lights = streamer.notify_world_edits(&vworld, &place_rep);
    h.apply_edit_full_immediately(
        &vworld,
        &mut streamer,
        &place_lights,
        &place_rep.dirty_chunks,
        Some(&mut lv),
    );
    assert_eq!(
        lv.slot_owner_for(target_c0),
        Some(target_c0),
        "放置高空砖块后 GPU 3D 光照体必须占用对应槽位"
    );
    upload_queue.lock().unwrap().clear();

    let remove_rep = vworld.edit_block(vox, BlockId(0)).unwrap();
    assert_eq!(remove_rep.modified_voxels, 1);
    let remove_lights = streamer.notify_world_edits(&vworld, &remove_rep);
    h.apply_edit_full_immediately(
        &vworld,
        &mut streamer,
        &remove_lights,
        &remove_rep.dirty_chunks,
        Some(&mut lv),
    );
    assert!(
        !h.sync.l0_skylight.contains_key(&target_c0),
        "高空区块卸载后主世界天光表必须移除该块"
    );
    assert_eq!(
        lv.slot_owner_for(target_c0),
        None,
        "高空拆空最后一块砖后 GPU 3D 光照体槽位必须被清空，绝不残留旧光照"
    );
    let expected_origin = LightVolumeState::texel_origin_for(target_c0);
    let uploads = upload_queue.lock().unwrap();
    assert!(
        uploads
            .iter()
            .any(|u| u.origin == expected_origin && u.data == DEFAULT_SKY_TILE),
        "渲染上传队列必须收到将卸载槽位清回 DEFAULT_SKY_TILE 的上传项"
    );
}
