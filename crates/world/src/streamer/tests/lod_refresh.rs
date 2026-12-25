use super::{
    super::{transition::edited_voxels_touch_lod_halo, *},
    fixtures::{TempWorldDir, lod_config, view_params, view_params_vh, wait_idle},
};
use crate::{
    content::ContentRegistry,
    lod::{LodCoord, MAX_LOD_LEVEL},
    lod_overlay::LodOverlayJob,
    lod_tree::{LodQuality, LodViewParams},
    storage::WorldStorage,
    worldgen::{TerrainConfig, TerrainGenerator},
};
use mesher::{SurfaceGeometry, TransitionFace, TransitionSpec};
use std::sync::Arc;
use voxel::{ChunkCoord, ChunkData, LocalPos, NaturalId, NaturalSample, VoxelSample, WorldVoxel};

#[test]
fn far_ln_edit_refreshes_coarse_mesh_without_l0_split_and_revert_folds_cleanly() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 23,
        base_height: 16,
        relief: 0.0,
        sea_level: 0,
        caves: false,
    });
    let mut streamer =
        WorldStreamer::new(generator, lod_config(MAX_LOD_LEVEL, 16, 0)).with_content(content);

    let view = view_params(
        [8.0, 20.0, 8.0],
        [0.0, 0.0, 0.0],
        MAX_LOD_LEVEL,
        LodQuality::Medium,
        4,
    );
    streamer.update_view(view);
    let mut ev = wait_idle(&mut streamer);

    // 选取一个已交付且完全在 L0 细化半径之外的远距 L2 粗节点（覆盖地表上方高空与地表）。
    let far_lod = streamer
        .scheduling
        .lod_tree()
        .desired()
        .iter()
        .copied()
        .find(|lod| {
            lod.level == 2 && streamer.is_delivered(*lod) && lod.coord.y == 0 && lod.coord.x >= 4
        })
        .expect("Medium 视距下必须存在远距已交付 L2 粗节点");
    let far_l0 = ChunkCoord::new(
        far_lod.coord.x * 4,
        far_lod.coord.y * 4 + 2,
        far_lod.coord.z * 4,
    );
    assert!(
        !streamer.is_desired_l0(far_l0),
        "前置条件：目标块必须位于远距 L2 下而非 L0"
    );
    assert!(!streamer.chunks().contains_key(&far_l0));

    // 1. 在远距 L2 节点的空域子块内建造 4×4×4 硬砖团（L2 step=4 足以稳定可见）。
    let orig = far_l0.origin_voxel().unwrap();
    let mut placed = Vec::new();
    for dz in 8..12_i64 {
        for dy in 8..12_i64 {
            for dx in 8..12_i64 {
                let v = [orig[0] + dx, orig[1] + dy, orig[2] + dz];
                placed.push(v);
                let out = streamer.edit_block(v, brick);
                assert_eq!(out.modified_voxels, 1);
            }
        }
    }
    assert!(
        !streamer.is_desired_l0(far_l0),
        "远距 Ln 内编辑绝不得强行把粗节点拆为 L0"
    );
    assert!(
        !streamer.chunks().contains_key(&far_l0),
        "远距 Ln 内编辑绝不得把目标块强行拉入视觉 L0 chunks"
    );
    assert!(streamer.is_desired(far_lod));
    assert_eq!(streamer.sample_voxel(placed[0]).unwrap().block, brick);

    ev.clear();
    streamer.wait_until_idle(&mut ev);
    let first_refresh = ev
        .iter()
        .rev()
        .find_map(|e| match e {
            WorldEvent::MeshReady { coord, geometry } if *coord == far_lod => {
                Some(Arc::clone(geometry))
            }
            _ => None,
        })
        .expect("远距 L2 节点必须收到刷新后的粗网格 MeshReady");
    assert!(!first_refresh.is_empty());

    // 2. 在同一已脏子块内二次追加第二簇 4×4×4 砖块（coverage_changed == false）：仍须立即派发刷新。
    let mut placed_second = Vec::new();
    for dz in 16..20_i64 {
        for dy in 8..12_i64 {
            for dx in 16..20_i64 {
                let v = [orig[0] + dx, orig[1] + dy, orig[2] + dz];
                placed_second.push(v);
                let out = streamer.edit_block(v, brick);
                assert_eq!(out.modified_voxels, 1);
            }
        }
    }
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    let second_refresh = ev
        .iter()
        .rev()
        .find_map(|e| match e {
            WorldEvent::MeshReady { coord, geometry } if *coord == far_lod => {
                Some(Arc::clone(geometry))
            }
            _ => None,
        })
        .expect("同块二次编辑也必须触发远距 L2 粗网格刷新");
    assert_ne!(
        second_refresh.indices.len(),
        first_refresh.indices.len(),
        "追加砖团后粗网格几何必须真实变化"
    );

    // 3. 将全部远距编辑回退为纯空气：脏块索引自动折叠，且远距 L2 粗网格刷新回无编辑基线。
    for v in placed.into_iter().chain(placed_second) {
        let out = streamer.edit_block(v, crate::BLOCK_AIR);
        assert_eq!(out.modified_voxels, 1);
    }
    assert!(
        !streamer.has_active_dirty_in_node(LodCoord::l0(far_l0)),
        "回退纯空气后活跃脏块必须干净折叠"
    );
    assert!(!streamer.residency.is_dirty_chunk(far_l0));
    assert!(!streamer.is_desired_l0(far_l0));

    ev.clear();
    streamer.wait_until_idle(&mut ev);
    let reverted_refresh = ev
        .iter()
        .rev()
        .find_map(|e| match e {
            WorldEvent::MeshReady { coord, geometry } if *coord == far_lod => {
                Some(Arc::clone(geometry))
            }
            _ => None,
        })
        .expect("回退纯空气后远距 L2 粗节点必须再次刷新清除建筑几何");
    assert!(
        reverted_refresh.indices.len() < first_refresh.indices.len(),
        "回退后粗网格索引数应小于含砖团时: reverted={}, with_bricks={}",
        reverted_refresh.indices.len(),
        first_refresh.indices.len()
    );
}

#[test]
fn empty_sky_4000m_and_deep_rock_idle_have_zero_l0_and_walk_raycast_stay_responsive() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer =
        WorldStreamer::new(generator, StreamerConfig::default()).with_content(Arc::clone(&content));

    // 1. +4000m 纯空高空闲置与移动：零多余 L0 块，步行与瞄准立即 Ready 不冻结。
    let sky_view = view_params(
        [8.0, 4_000.0, 8.0],
        [0.0, -1.0, 0.0],
        MAX_LOD_LEVEL,
        LodQuality::Medium,
        4,
    );
    let mut ev = Vec::new();
    for pos in [
        [8.0, 4_000.0, 8.0],
        [28.0, 4_012.0, -12.0],
        [8.0, 4_000.0, 8.0],
    ] {
        streamer.update_view(LodViewParams {
            camera_pos: pos,
            ..sky_view
        });
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(
            streamer.scheduling.lod_tree().desired_l0().is_empty(),
            "+4000m 纯空高空不得强拆多余 L0 块"
        );
        assert!(streamer.delivery.delivered_bucket(0).is_empty());
        assert!(streamer.residency.chunks_is_empty());
    }
    assert_eq!(
        streamer.prepare_walk_collision_aabb([7.6, 3_999.0, 7.6], [8.4, 4_001.0, 8.4]),
        AabbCollisionReadiness::Ready
    );
    let sky_aim = streamer.raycast_aim([8.0, 4_000.0, 8.0], [0.0, -1.0, 0.0], 12.0);
    assert_eq!(sky_aim.readiness, AabbCollisionReadiness::Ready);
    assert!(sky_aim.hit.is_none());
    assert!(streamer.scheduling.lod_tree().desired_l0().is_empty());

    // 2. +4000m 纯空首砖：当帧经 poll() 原子裂开至 L0、空 L4 祖先立即退场、不滞留 staged_meshes，且碰撞/射线立即可用不穿墙。
    let sky_chunk = ChunkCoord::new(0, 250, 0);
    let sky_lod = LodCoord::l0(sky_chunk);
    let sky_origin = sky_chunk.origin_voxel().unwrap();
    let sky_edit = streamer.edit_block(
        [sky_origin[0] + 4, sky_origin[1] + 4, sky_origin[2] + 4],
        brick,
    );
    assert_eq!(sky_edit.modified_voxels, 1);
    assert!(sky_edit.dirty_chunks.contains(&sky_chunk));
    assert!(streamer.collider().contains(sky_chunk));
    ev.clear();
    streamer.poll(&mut ev);
    assert!(
        ev.iter().any(|e| match e {
            WorldEvent::MeshReady { coord, geometry } => *coord == sky_lod && !geometry.is_empty(),
            WorldEvent::MeshSwap(batch) => batch
                .install
                .iter()
                .any(|(c, g)| *c == sky_lod && !g.is_empty()),
            _ => false,
        }),
        "+4000m 纯空首砖必须在当帧 poll() 结算返回非空 L0 网格"
    );
    assert!(streamer.is_delivered(sky_lod));
    assert!(!streamer.delivery.staged_contains(sky_lod));
    assert!(streamer.find_delivered_ancestor(sky_lod).is_none());
    assert!(streamer.delivery.stale_is_empty());

    let hit_brick = streamer.raycast_aim([2.25, 4_006.0, 2.25], [0.0, -1.0, 0.0], 8.0);
    assert_eq!(hit_brick.readiness, AabbCollisionReadiness::Ready);
    assert!(
        hit_brick.hit.is_some(),
        "首砖放置后瞄准射线必须立刻命中不穿墙"
    );
    assert_eq!(
        streamer.prepare_walk_collision_aabb([2.0, 4_002.0, 2.0], [2.5, 4_003.5, 2.5]),
        AabbCollisionReadiness::Ready
    );
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.delivery.staged_is_empty() && streamer.delivery.stale_is_empty());

    // 3. -1000m 深岩闲置与移动：零多余视觉 L0 块，步行/瞄准按需物理收敛且不冻结，首格编辑当帧交付。
    let deep_view = LodViewParams {
        camera_pos: [8.0, -1_000.0, 8.0],
        root_radius: 2,
        ..sky_view
    };
    for pos in [
        [8.0, -1_000.0, 8.0],
        [24.0, -1_004.0, 4.0],
        [8.0, -1_000.0, 8.0],
    ] {
        streamer.update_view(LodViewParams {
            camera_pos: pos,
            ..deep_view
        });
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(
            streamer.scheduling.lod_tree().desired_l0().is_empty(),
            "-1000m 深岩闲置/移动不得强拆多余 L0 块"
        );
        assert!(streamer.delivery.delivered_bucket(0).is_empty());
    }
    let _ = streamer.prepare_walk_collision_aabb([7.6, -1_001.0, 7.6], [8.4, -999.0, 8.4]);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert_eq!(
        streamer.prepare_walk_collision_aabb([7.6, -1_001.0, 7.6], [8.4, -999.0, 8.4]),
        AabbCollisionReadiness::Ready
    );
    assert!(
        streamer.scheduling.lod_tree().desired_l0().is_empty(),
        "深岩步行物理保活绝不得反向触发视觉 L0 细分"
    );
    streamer.clear_walk_collision_demand();
    streamer.clear_raycast_collision_demand();

    let deep_chunk = ChunkCoord::new(0, -63, 0);
    let deep_lod = LodCoord::l0(deep_chunk);
    let deep_origin = deep_chunk.origin_voxel().unwrap();
    let deep_edit = streamer.edit_block(
        [deep_origin[0] + 4, deep_origin[1] + 4, deep_origin[2] + 4],
        brick,
    );
    assert_eq!(deep_edit.modified_voxels, 1);
    assert!(deep_edit.dirty_chunks.contains(&deep_chunk));
    ev.clear();
    streamer.poll(&mut ev);
    assert!(
        ev.iter().any(|e| match e {
            WorldEvent::MeshReady { coord, geometry } => *coord == deep_lod && !geometry.is_empty(),
            WorldEvent::MeshSwap(batch) => batch
                .install
                .iter()
                .any(|(c, g)| *c == deep_lod && !g.is_empty()),
            _ => false,
        }),
        "-1000m 深岩首格编辑同样必须在当帧 poll() 结算交付非空 L0 网格"
    );
    assert!(streamer.is_delivered(deep_lod));
    assert!(!streamer.delivery.staged_contains(deep_lod));
    assert!(streamer.delivery.stale_is_empty());
}

#[test]
fn cleared_high_altitude_many_dirty_chunks_first_brick_delivers_in_single_frame() {
    let dir = TempWorldDir::new("cleared_sky_many_dirty");

    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let storage = Arc::new(
        WorldStorage::create_new(
            dir.path(),
            crate::WorldMeta::with_seed(generator.config().seed),
        )
        .unwrap(),
    );

    // 在 +4000m 高空批量制造 270 个（> MAX_EMPTY_SHORT_CIRCUIT_PER_DISPATCH=256）历史脏块并全部清空落盘。
    let mut brick_chunk = ChunkData::uniform(VoxelSample::AIR);
    {
        let mut ed = brick_chunk.edit();
        ed.set_block(LocalPos::new(4, 4, 4).unwrap().index(), brick);
        brick_chunk = ed.finish_compacted();
    }
    let brick_arc = Arc::new(brick_chunk);
    let air_arc = Arc::new(ChunkData::uniform(VoxelSample::AIR));
    let mut coords = Vec::with_capacity(270);
    for cz in 0..5_i64 {
        for cy in 250..256_i64 {
            for cx in 0..9_i64 {
                coords.push(ChunkCoord::new(cx, cy, cz));
            }
        }
    }
    assert_eq!(coords.len(), 270);
    let dirty_batch: Vec<_> = coords
        .iter()
        .map(|&c| (c, Arc::clone(&brick_arc)))
        .collect();
    storage
        .save_checkpoint_blocking(crate::storage::SaveCheckpoint {
            chunks: dirty_batch,
            meta: storage.meta(),
            player: None,
        })
        .unwrap();
    let clear_batch: Vec<_> = coords.iter().map(|&c| (c, Arc::clone(&air_arc))).collect();
    storage
        .save_checkpoint_blocking(crate::storage::SaveCheckpoint {
            chunks: clear_batch,
            meta: storage.meta(),
            player: None,
        })
        .unwrap();

    // 冷重开加载含 270 个已清空历史脏块的存档：高空应零多余 L0 块，且放首砖 1 帧同步交付无上限截断。
    let mut streamer =
        WorldStreamer::with_storage(generator, StreamerConfig::default(), Arc::clone(&storage))
            .with_content(Arc::clone(&content));
    let sky_view = view_params(
        [8.0, 4_000.0, 8.0],
        [0.0, -1.0, 0.0],
        MAX_LOD_LEVEL,
        LodQuality::Medium,
        4,
    );
    streamer.update_view(sky_view);
    let mut ev = wait_idle(&mut streamer);
    assert_eq!(streamer.residency.persisted_dirty_len(), 270);
    assert!(streamer.residency.active_dirty_is_empty());
    assert!(streamer.scheduling.lod_tree().desired_l0().is_empty());
    assert!(streamer.delivery.delivered_bucket(0).is_empty());

    let target_c0 = ChunkCoord::new(0, 250, 0);
    let target_lod = LodCoord::l0(target_c0);
    let orig = target_c0.origin_voxel().unwrap();
    let outcome = streamer.edit_block([orig[0] + 4, orig[1] + 4, orig[2] + 4], brick);
    assert_eq!(outcome.modified_voxels, 1);
    assert!(outcome.dirty_chunks.contains(&target_c0));
    ev.clear();
    streamer.poll(&mut ev);
    assert!(
        ev.iter().any(|e| match e {
            WorldEvent::MeshReady { coord, geometry } => {
                *coord == target_lod && !geometry.is_empty()
            }
            WorldEvent::MeshSwap(batch) => batch
                .install
                .iter()
                .any(|(c, g)| *c == target_lod && !g.is_empty()),
            _ => false,
        }),
        "已清空高空 270 历史脏块后放首砖必须在当帧 poll() 交付，不得滞留或被粗节点上限截断"
    );
    assert!(streamer.is_delivered(target_lod));
    assert!(!streamer.delivery.staged_contains(target_lod));
    assert!(streamer.delivery.stale_is_empty());
    assert!(streamer.find_delivered_ancestor(target_lod).is_none());

    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.delivery.staged_is_empty() && streamer.delivery.stale_is_empty());
    streamer.shutdown_discard();
    drop(storage);
}

#[test]
fn non_empty_face_and_edge_seam_and_non_empty_ancestor_defer_conservatively() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig {
        base_height: -64,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let cfg = lod_config(1, 8, 0);

    // 子场景 A：新砖贴共享面，相邻 L1 粗节点共享面采样带存在权威砖块（即使该粗节点被模拟为粗采样空网格，
    // 也严禁拿粗采样空网格代替精细无表面判定），空祖先禁止退场，保守走异步原子换挡等待。
    {
        let mut streamer = WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
        let view = view_params_vh(
            [-16.0, 8_008.0, 8.0],
            [1.0, 0.0, 0.0],
            180.0,
            1,
            LodQuality::Medium,
            4,
        );
        streamer.update_view(view);
        let mut ev = wait_idle(&mut streamer);

        // anc = L1(0, 250, 0) 距相机 16m (SSE≈13.6>7.0)，nb_face = L1(1, 250, 0) 距相机 48m (SSE≈4.53<=7.0)。
        // 编辑前两者均作为空 L1 交付；在 anc 紧贴共享面 x=63 放砖（落入 nb_face 的 NegX 采样带 [59, 72)），
        // 即使 nb_face 在屏网格为空，边界判定也必须依据权威体素而非屏幕空网格拒绝免锁。
        let nb_face = LodCoord::new(1, ChunkCoord::new(1, 250, 0));
        let anc = LodCoord::new(1, ChunkCoord::new(0, 250, 0));
        assert!(streamer.is_desired(nb_face) && streamer.is_delivered(nb_face));
        assert!(streamer.is_desired(anc) && streamer.is_delivered(anc));
        assert!(!streamer.delivered_non_empty(anc));
        assert!(!streamer.delivered_non_empty(nb_face));

        // 在 anc 内紧贴共享面 (x=63) 放砖，触发 anc 裂开且 nb_face 的 NegX 过渡面激活。
        let target_c0 = ChunkCoord::new(1, 500, 0);
        let target_lod = LodCoord::l0(target_c0);
        let outcome = streamer.edit_block([63, 500 * 32 + 4, 4], brick);
        assert_eq!(outcome.modified_voxels, 1);
        assert!(
            streamer.delivery.is_stale(anc) && streamer.is_delivered(anc),
            "共享面权威非无表面时，空祖先 anc 严禁提前退场"
        );
        assert!(
            streamer.needs_delivered_spec_update(nb_face),
            "共享面存在权威表面时，nb_face 必须等待 spec 更新"
        );
        assert!(streamer.delivery.staged_contains(target_lod));

        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(
            ev.iter().any(|e| match e {
                WorldEvent::MeshSwap(b) => {
                    b.unload.contains(&anc)
                        && b.install.iter().any(|(c, _)| *c == target_lod)
                        && b.install.iter().any(|(c, _)| *c == nb_face)
                }
                _ => false,
            }),
            "保守等待收敛时必须经同一原子 MeshSwap 同步卸载 anc、安装 target_lod 并更新 nb_face"
        );
        assert!(streamer.delivery.staged_is_empty() && streamer.delivery.stale_is_empty());
    }

    // 子场景 B：仅共享棱角（neighbor_faces 变化）的非空接缝，空祖先禁止退场并保守走原子换挡。
    {
        let mut streamer = WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
        let view = view_params_vh(
            [-16.0, 8_008.0, 32.0],
            [1.0, 0.0, 0.0],
            180.0,
            1,
            LodQuality::Medium,
            4,
        );
        streamer.update_view(view);
        let mut ev = wait_idle(&mut streamer);

        // 预裂 L1(0, 250, 1)（在远离棱角的 (8, y, 120) 放砖，避免提前沾染 anc）使 nb_diag = L1(1, 250, 1) 激活 NegX 面。
        let anc = LodCoord::new(1, ChunkCoord::new(0, 250, 0));
        let nb_x = LodCoord::new(1, ChunkCoord::new(1, 250, 0));
        let nb_diag = LodCoord::new(1, ChunkCoord::new(1, 250, 1));
        let _ = streamer.edit_block([8, 500 * 32 + 4, 120], brick);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.is_desired(anc) && streamer.is_delivered(anc));
        assert!(!streamer.delivered_non_empty(anc));
        assert!(streamer.is_desired(nb_x) && streamer.is_delivered(nb_x));
        assert!(streamer.is_desired(nb_diag) && streamer.is_delivered(nb_diag));
        let diag_spec_before = streamer.delivered_spec(nb_diag).unwrap();
        assert_ne!(diag_spec_before.faces & TransitionFace::NegX.bit(), 0);
        assert_eq!(
            diag_spec_before.neighbor_faces[TransitionFace::NegZ.index()],
            0
        );

        // 即使 nb_diag 当前在屏网格为空，在 anc 紧贴 (PosX, PosZ) 共享棱角 (63, y, 63) 放砖，
        // 触发 anc 裂开 -> nb_x 激活 NegX -> nb_diag.neighbor_faces[NegZ] 激活 NegX，棱角采样带命中权威砖块。
        let target_c0 = ChunkCoord::new(1, 500, 1);
        let target_lod = LodCoord::l0(target_c0);
        let outcome = streamer.edit_block([63, 500 * 32 + 4, 63], brick);
        assert_eq!(outcome.modified_voxels, 1);
        assert!(
            streamer.delivery.is_stale(anc) && streamer.is_delivered(anc),
            "棱角接缝非无表面时，空祖先 anc 禁止退场"
        );
        assert!(streamer.delivery.staged_contains(target_lod));

        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert_ne!(
            streamer.delivered_spec(nb_diag).unwrap().neighbor_faces[TransitionFace::NegZ.index()]
                & TransitionFace::NegX.bit(),
            0,
            "原子换挡收敛后 nb_diag 必须更新共享棱角 neighbor_faces"
        );
        assert!(streamer.delivery.staged_is_empty() && streamer.delivery.stale_is_empty());
    }

    // 子场景 C：旧非空粗祖先内直接编辑，严禁提前退场，保守走异步原子换挡等待。
    {
        let mut streamer = WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
        let far_view = view_params_vh(
            [-16.0, 8_008.0, 8.0],
            [1.0, 0.0, 0.0],
            180.0,
            1,
            LodQuality::Medium,
            4,
        );
        streamer.update_view(far_view);
        let mut ev = wait_idle(&mut streamer);

        // 先在远距 L1(1, 250, 0) 内写入一簇砖使其成为在屏非空粗祖先。
        let anc = LodCoord::new(1, ChunkCoord::new(1, 250, 0));
        for dz in 4..8_i64 {
            for dy in 4..8_i64 {
                for dx in 4..8_i64 {
                    let _ = streamer.edit_block([64 + dx, 500 * 32 + dy, dz], brick);
                }
            }
        }
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(
            streamer.delivered_non_empty(anc),
            "前置条件：anc 必须是在屏非空粗祖先"
        );

        // 移近使 anc 进入 L0 细化区（暂停派发后台任务以确定性观察编辑当帧状态），在 anc 内直接编辑。
        streamer.set_in_flight_limits(1, 1);
        let near_view = LodViewParams {
            camera_pos: [40.0, 8_008.0, 8.0],
            ..far_view
        };
        streamer.reconcile_view_inner(near_view, true, false);
        assert!(streamer.delivery.is_stale(anc) && streamer.is_delivered(anc));

        let target_c0 = ChunkCoord::new(2, 500, 0);
        let target_lod = LodCoord::l0(target_c0);
        let outcome = streamer.edit_block([64 + 12, 500 * 32 + 12, 12], brick);
        assert_eq!(outcome.modified_voxels, 1);
        assert!(
            streamer.is_delivered(anc) && streamer.delivery.is_stale(anc),
            "旧非空粗祖先绝不可提前退场造成画面空洞"
        );
        assert!(streamer.delivery.staged_contains(target_lod));

        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.is_delivered(target_lod) && !streamer.is_delivered(anc));
        assert!(streamer.delivery.staged_is_empty() && streamer.delivery.stale_is_empty());
    }
}

#[test]
fn back_to_back_edits_preserve_coarse_refresh_across_spec_promotion() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig {
        base_height: -64,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let cfg = lod_config(1, 8, 0);
    let mut streamer = WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
    let view = view_params_vh(
        [-16.0, 8_008.0, 8.0],
        [1.0, 0.0, 0.0],
        180.0,
        1,
        LodQuality::Medium,
        4,
    );
    streamer.update_view(view);
    let mut ev = wait_idle(&mut streamer);

    let anc_a = LodCoord::new(1, ChunkCoord::new(0, 250, 0));
    let nb_b = LodCoord::new(1, ChunkCoord::new(1, 250, 0));
    assert!(streamer.is_desired(anc_a) && streamer.is_delivered(anc_a));
    assert!(streamer.is_desired(nb_b) && streamer.is_delivered(nb_b));
    assert!(!streamer.delivered_non_empty(anc_a));
    assert!(!streamer.delivered_non_empty(nb_b));

    // 第一笔编辑落入粗节点 B 内部且远离 NegX 边界，触发 B 派发刷新任务（暂不 poll）。
    let outcome1 = streamer.edit_block([100, 16_016, 16], brick);
    assert_eq!(outcome1.modified_voxels, 1);
    assert!(
        streamer.scheduling.has_in_flight_lod(nb_b),
        "前置条件：第一笔编辑后 B 必须已派发进入 in_flight_lod"
    );
    assert!(
        streamer.residency.lod_overlay().has_refresh(nb_b),
        "派发后台刷新任务后，未交付前不得提前消费粗节点 B 的内容刷新义务"
    );

    // 紧接着在左邻空祖先 A 内远离共享面处放首砖：
    // B 尚有未交付内容刷新义务且 spec 发生变化，保守水密栅栏必须保留 B 的刷新义务并一起原子收敛。
    let target_a_lod = LodCoord::l0(ChunkCoord::new(0, 500, 0));
    let outcome2 = streamer.edit_block([12, 16_016, 16], brick);
    assert_eq!(outcome2.modified_voxels, 1);
    assert!(outcome2.dirty_chunks.contains(&target_a_lod.coord));
    assert!(
        streamer.residency.lod_overlay().has_refresh(nb_b),
        "第二笔编辑触发 spec 变化后，B 的第一笔内容刷新义务仍必须保留"
    );
    assert!(
        streamer.needs_delivered_spec_update(nb_b),
        "含未交付内容刷新义务的 B 必须继续等待 spec 更新"
    );
    // 暂停新派发后单次 poll()：保守水密栅栏下 A 应等待 B 刷新与 UpdateSpec 一并原子切换。
    streamer.set_in_flight_limits(1, 0);
    ev.clear();
    streamer.poll(&mut ev);
    assert!(
        streamer.is_delivered(anc_a),
        "邻块 B 尚有未交付刷新与 UpdateSpec 时，空祖先 A 应保守等待原子换挡"
    );
    assert!(streamer.residency.lod_overlay().has_refresh(nb_b));
    streamer.set_in_flight_limits(8, 8);

    streamer.wait_until_idle(&mut ev);
    assert!(streamer.is_delivered(target_a_lod));
    assert!(!streamer.is_delivered(anc_a));
    assert!(!streamer.residency.lod_overlay().has_refresh(nb_b));
    assert_ne!(
        streamer.delivered_spec(nb_b).unwrap().faces & TransitionFace::NegX.bit(),
        0,
        "收敛后 B 必须完成 NegX 过渡面更新"
    );
    assert!(
        streamer.delivered_non_empty(nb_b),
        "收敛后 B 必须交付包含第一笔编辑的非空网格，严禁丢刷新变空"
    );
    let mut last_b_non_empty = false;
    for e in &ev {
        match e {
            WorldEvent::MeshReady { coord, geometry } if *coord == nb_b => {
                last_b_non_empty = !geometry.is_empty();
            }
            WorldEvent::MeshSwap(batch) => {
                for (coord, geometry) in &batch.install {
                    if *coord == nb_b {
                        last_b_non_empty = !geometry.is_empty();
                    }
                }
            }
            _ => {}
        }
    }
    assert!(
        last_b_non_empty,
        "流式事件流中 B 最终交付给渲染层的网格必须非空"
    );
    assert!(streamer.delivery.staged_is_empty() && streamer.delivery.stale_is_empty());
}

#[test]
fn clearing_non_empty_cross_boundary_seam_under_single_slot_swaps_atomically() {
    let generator = TerrainGenerator::new(TerrainConfig {
        base_height: -64,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let cfg = lod_config(1, 8, 0);
    let mut streamer = WorldStreamer::new(generator, cfg);
    let view = view_params_vh(
        [-16.0, 8_008.0, 8.0],
        [1.0, 0.0, 0.0],
        180.0,
        1,
        LodQuality::Medium,
        4,
    );
    streamer.update_view(view);
    let mut ev = wait_idle(&mut streamer);

    let anc_a = LodCoord::new(1, ChunkCoord::new(0, 250, 0));
    let nb_b = LodCoord::new(1, ChunkCoord::new(1, 250, 0));
    let seam_l0 = LodCoord::l0(ChunkCoord::new(1, 500, 0));

    // 在 B 紧贴共享面 x=64..68 批量填实自然体并等稳：A 裂开（seam_l0 绘出左半边曲面），B 激活 NegX 且非空。
    let natural_solid = VoxelSample {
        natural: NaturalSample::saturated(NaturalId(1)),
        ..VoxelSample::AIR
    };
    let mut fill_edits = Vec::new();
    for z in 16..24_i64 {
        for y in 16_016..16_024_i64 {
            for x in 64..68_i64 {
                fill_edits.push((WorldVoxel::new(x, y, z), natural_solid));
            }
        }
    }
    let (_out, undo) = streamer.commit_vdb_edits(&fill_edits).unwrap();
    ev.clear();
    streamer.wait_until_idle(&mut ev);

    assert!(streamer.is_desired(seam_l0) && streamer.is_delivered(seam_l0));
    assert!(!streamer.is_delivered(anc_a));
    assert!(streamer.is_desired(nb_b) && streamer.is_delivered(nb_b));
    assert!(
        streamer.delivered_non_empty(nb_b),
        "前置条件：B 必须在屏非空"
    );
    assert_ne!(
        streamer.delivered_spec(nb_b).unwrap().faces & TransitionFace::NegX.bit(),
        0,
        "前置条件：B 必须已激活 NegX 过渡面"
    );

    // 切到单构网槽，整批撤销清空该自然体接缝：
    // B 严禁按编辑后全空抢先零拷贝晋升，必须与 A 的粗化换挡在同一原子 MeshSwap 中同步退场。
    streamer.set_in_flight_limits(1, 1);
    let undo_out = streamer.apply_vdb_undo(undo).unwrap();
    assert_eq!(undo_out.modified_voxels, fill_edits.len());
    assert!(
        streamer.residency.lod_overlay().has_refresh(nb_b),
        "撤销清空旧非空接缝后，B 必须保留未交付刷新义务"
    );
    assert!(
        streamer.needs_delivered_spec_update(nb_b),
        "B 在旧非空过渡网格仍停在屏上时严禁原地改标 spec，避免将 A 粗化与 B 清空拆批"
    );

    ev.clear();
    streamer.wait_until_idle(&mut ev);

    let mut saw_atomic_joint_swap = false;
    let mut saw_split_a_or_b = false;
    for e in &ev {
        match e {
            WorldEvent::MeshSwap(batch) => {
                let unloads_seam_l0 = batch.unload.contains(&seam_l0);
                let installs_a = batch.install.iter().any(|(c, _)| *c == anc_a);
                let installs_b_empty = batch
                    .install
                    .iter()
                    .any(|(c, g)| *c == nb_b && g.is_empty());
                if unloads_seam_l0 || installs_a || installs_b_empty {
                    if unloads_seam_l0 && installs_a && installs_b_empty {
                        saw_atomic_joint_swap = true;
                    } else {
                        saw_split_a_or_b = true;
                    }
                }
            }
            WorldEvent::MeshReady { coord, .. } if *coord == anc_a || *coord == nb_b => {
                saw_split_a_or_b = true;
            }
            WorldEvent::MeshUnloaded(coord) if *coord == seam_l0 => {
                saw_split_a_or_b = true;
            }
            _ => {}
        }
    }
    assert!(
        saw_atomic_joint_swap,
        "A 粗化卸载旧 L0 残面与 B 刷新清空旧过渡面必须落在同一个原子 MeshSwap 批次"
    );
    assert!(
        !saw_split_a_or_b,
        "单构网槽下清空旧非空接缝严禁把 A 粗化与 B 刷新拆成两批产生半边残面"
    );
    assert!(streamer.is_delivered(anc_a) && !streamer.delivered_non_empty(anc_a));
    assert!(streamer.is_delivered(nb_b) && !streamer.delivered_non_empty(nb_b));
    assert_eq!(streamer.delivered_spec(nb_b), Some(TransitionSpec::NONE));
    assert!(!streamer.residency.lod_overlay().has_refresh(nb_b));
    assert!(streamer.delivery.staged_is_empty() && streamer.delivery.stale_is_empty());
}

#[test]
fn stale_delivered_coarse_node_returning_to_desired_preserves_refresh_with_second_brick() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig {
        base_height: -64,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let cfg = lod_config(1, 8, 0);
    let mut streamer = WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
    let base_view = view_params_vh(
        [24.0, 8_008.0, 8.0],
        [1.0, 0.0, 0.0],
        45.0,
        1,
        LodQuality::Low,
        4,
    );
    streamer.update_view(base_view);
    let mut ev = wait_idle(&mut streamer);

    let anc_a = LodCoord::new(1, ChunkCoord::new(0, 250, 0));
    let nb_b = LodCoord::new(1, ChunkCoord::new(1, 250, 0));

    // 1. 稳态：仅放第一块砖 (100,16016,16)，记录单砖时 B 在屏几何基线。
    let _ = streamer.edit_block([100, 16_016, 16], brick);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.is_desired(anc_a) && streamer.is_delivered(anc_a));
    assert!(!streamer.delivered_non_empty(anc_a));
    assert!(streamer.is_desired(nb_b) && streamer.is_delivered(nb_b));
    assert!(streamer.delivered_non_empty(nb_b));

    let mut single_brick_geom: Option<Arc<SurfaceGeometry>> = None;
    for e in &ev {
        match e {
            WorldEvent::MeshReady { coord, geometry } if *coord == nb_b => {
                single_brick_geom = Some(Arc::clone(geometry));
            }
            WorldEvent::MeshSwap(batch) => {
                for (coord, geometry) in &batch.install {
                    if *coord == nb_b {
                        single_brick_geom = Some(Arc::clone(geometry));
                    }
                }
            }
            _ => {}
        }
    }
    let single_brick_geom = single_brick_geom.expect("第一块砖稳态必须交付 B 网格");
    let single_max_x = single_brick_geom
        .vertices
        .iter()
        .map(|v| v.position[0])
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(
        single_max_x < 20.0,
        "单砖基线 (100,16016,16) 在 B 局部粗坐标 X 应位于 [18,19]，实测 max_x={single_max_x}"
    );

    // 2. 暂停视觉派发，在 (108,16016,16) 加第二块砖，再移相机 x=32 使 B 裂分离开 desired 但仍在屏。
    streamer.set_in_flight_limits(1, 0);
    let outcome_second = streamer.edit_block([108, 16_016, 16], brick);
    assert_eq!(outcome_second.modified_voxels, 1);
    assert!(streamer.residency.lod_overlay().has_refresh(nb_b));

    let split_b_view = LodViewParams {
        camera_pos: [32.0, 8_008.0, 8.0],
        ..base_view
    };
    streamer.update_view(split_b_view);
    assert!(!streamer.is_desired(nb_b));
    assert!(
        streamer.is_delivered(nb_b) && streamer.delivery.is_stale(nb_b),
        "前置条件：派发暂停时 B 离开 desired 但仍停留在屏上"
    );
    assert!(
        streamer.residency.lod_overlay().has_refresh(nb_b),
        "仍在屏（stale_delivered）的旧 B 严禁因离开 desired 而丢失未交付内容刷新义务"
    );

    // 3. 在 (12,16016,16) 编辑并调用 poll()（邻块 B 尚有未交付刷新义务时保守留待原子换挡），
    //    再折回 x=24 让 B 重回 desired（新增 NegX 面），确认 B 的刷新义务不被丢失。
    let target_a_lod = LodCoord::l0(ChunkCoord::new(0, 500, 0));
    let outcome_a = streamer.edit_block([12, 16_016, 16], brick);
    assert_eq!(outcome_a.modified_voxels, 1);
    assert!(outcome_a.dirty_chunks.contains(&target_a_lod.coord));
    ev.clear();
    streamer.poll(&mut ev);
    assert!(streamer.is_delivered(anc_a));
    assert!(streamer.residency.lod_overlay().has_refresh(nb_b));

    streamer.update_view(base_view);
    assert!(streamer.is_desired(nb_b) && streamer.is_delivered(nb_b));
    assert!(
        streamer.residency.lod_overlay().has_refresh(nb_b),
        "B 折返重入 desired 后必须完整保留第二块砖的未交付刷新义务"
    );
    assert!(
        streamer.needs_delivered_spec_update(nb_b),
        "含未交付内容刷新义务的 B 折返后必须继续等待 spec 与刷新更新"
    );

    // 4. 恢复派发并收敛：严格核实最终交付的 B 几何包含第二块砖 (108,16016,16) 且与权威参考构网一致。
    streamer.set_in_flight_limits(8, 8);
    ev.clear();
    streamer.wait_until_idle(&mut ev);

    let final_b_spec = streamer.delivered_spec(nb_b).unwrap();
    assert_ne!(final_b_spec.faces & TransitionFace::NegX.bit(), 0);
    assert!(!streamer.residency.lod_overlay().has_refresh(nb_b));

    let mut final_b_geom: Option<Arc<SurfaceGeometry>> = None;
    for e in &ev {
        match e {
            WorldEvent::MeshReady { coord, geometry } if *coord == nb_b => {
                final_b_geom = Some(Arc::clone(geometry));
            }
            WorldEvent::MeshSwap(batch) => {
                for (coord, geometry) in &batch.install {
                    if *coord == nb_b {
                        final_b_geom = Some(Arc::clone(geometry));
                    }
                }
            }
            _ => {}
        }
    }
    let final_b_geom = final_b_geom.expect("收敛阶段必须实际交付刷新后的 B 网格");

    // 核对最终 B 网格严格匹配权威数据现算参考网格，且实际包含第二块砖 (108,16016,16) 的局部粗坐标 X∈[22,23]。
    let ref_job = streamer.residency.prepare_lod_job(nb_b);
    let mut expected_b_geom = SurfaceGeometry::default();
    let mut gs = WorldgenScratch::default();
    let mut ms = SurfaceScratch::default();
    LodOverlayJob::run_or_procedural(
        ref_job,
        &streamer.generator,
        nb_b,
        &mut gs,
        &mut ms,
        final_b_spec,
        &mut expected_b_geom,
    );
    assert_eq!(
        final_b_geom.vertices.len(),
        expected_b_geom.vertices.len(),
        "最终交付 B 的顶点数必须与包含两块砖的权威参考网格一致"
    );
    assert_eq!(
        final_b_geom.indices, expected_b_geom.indices,
        "最终交付 B 的索引必须与包含两块砖的权威参考网格一致"
    );
    assert!(
        final_b_geom.vertices.len() > single_brick_geom.vertices.len(),
        "最终交付 B 必须包含第二块砖，顶点数应显著大于单砖基线 ({} vs {})",
        final_b_geom.vertices.len(),
        single_brick_geom.vertices.len()
    );
    let final_max_x = final_b_geom
        .vertices
        .iter()
        .map(|v| v.position[0])
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(
        final_max_x >= 22.0,
        "最终交付 B 几何必须实际包含第二块砖 (108,16016,16)（局部粗坐标 X>=22），实测 max_x={final_max_x}"
    );
    assert!(streamer.delivery.staged_is_empty() && streamer.delivery.stale_is_empty());
}

#[test]
fn downscaled_max_lod_preserves_refresh_for_still_delivered_coarse_node() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig {
        base_height: -64,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let cfg = lod_config(1, 8, 0);
    let mut streamer = WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
    let view = view_params_vh(
        [24.0, 8_008.0, 8.0],
        [1.0, 0.0, 0.0],
        45.0,
        1,
        LodQuality::Low,
        4,
    );
    streamer.update_view(view);
    let mut ev = wait_idle(&mut streamer);

    let anc_a = LodCoord::new(1, ChunkCoord::new(0, 250, 0));
    let nb_b = LodCoord::new(1, ChunkCoord::new(1, 250, 0));

    // 1. 单砖稳态：B 在 (100,16016,16) 非空交付，A 为空。
    let _ = streamer.edit_block([100, 16_016, 16], brick);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.is_desired(anc_a) && streamer.is_delivered(anc_a));
    assert!(!streamer.delivered_non_empty(anc_a));
    assert!(streamer.is_desired(nb_b) && streamer.is_delivered(nb_b));
    assert!(streamer.delivered_non_empty(nb_b));

    // 2. 暂停视觉派发并临时降档 set_max_lod(0)，使旧非空 B 离开 desired 但仍停留在屏上。
    streamer.set_in_flight_limits(1, 0);
    streamer.set_max_lod(0);
    assert!(!streamer.is_desired(nb_b));
    assert!(
        streamer.is_delivered(nb_b) && streamer.delivery.is_stale(nb_b),
        "前置条件：临时降档且暂停派发时旧非空 B 必须仍停留在屏上"
    );

    // 3. 在降档期间先给 B 加第二块砖 (108,16016,16)，再在 A 的 (44,16016,16) 放砖。
    let out_b2 = streamer.edit_block([108, 16_016, 16], brick);
    assert_eq!(out_b2.modified_voxels, 1);
    assert!(
        streamer.residency.lod_overlay().has_refresh(nb_b),
        "临时降档 set_max_lod(0) 期间编辑，仍在屏的高层已交付粗块 B 必须正确登记刷新义务"
    );
    let out_a = streamer.edit_block([44, 16_016, 16], brick);
    assert_eq!(out_a.modified_voxels, 1);
    assert!(streamer.residency.lod_overlay().has_refresh(nb_b));

    // 4. 不 poll 就升回 set_max_lod(1) 并恢复派发：B 重入 desired（新增 NegX 面）不得被空带零拷贝晋升撤销补算。
    streamer.set_max_lod(1);
    assert!(streamer.is_desired(nb_b) && streamer.is_delivered(nb_b));
    assert!(
        streamer.residency.lod_overlay().has_refresh(nb_b),
        "切回 max_lod=1 后 B 必须继续保有第二块砖的未交付刷新义务"
    );
    assert!(
        streamer.needs_delivered_spec_update(nb_b),
        "切回 max_lod=1 后含未交付内容刷新义务的 B 严禁被空带零拷贝晋升"
    );

    streamer.set_in_flight_limits(8, 8);
    ev.clear();
    streamer.wait_until_idle(&mut ev);

    let final_b_spec = streamer.delivered_spec(nb_b).unwrap();
    assert_ne!(final_b_spec.faces & TransitionFace::NegX.bit(), 0);
    assert!(!streamer.residency.lod_overlay().has_refresh(nb_b));

    let mut final_b_geom: Option<Arc<SurfaceGeometry>> = None;
    for e in &ev {
        match e {
            WorldEvent::MeshReady { coord, geometry } if *coord == nb_b => {
                final_b_geom = Some(Arc::clone(geometry));
            }
            WorldEvent::MeshSwap(batch) => {
                for (coord, geometry) in &batch.install {
                    if *coord == nb_b {
                        final_b_geom = Some(Arc::clone(geometry));
                    }
                }
            }
            _ => {}
        }
    }
    let final_b_geom = final_b_geom.expect("恢复派发收敛阶段必须交付刷新后的 B 网格");

    let ref_job = streamer.residency.prepare_lod_job(nb_b);
    let mut expected_b_geom = SurfaceGeometry::default();
    let mut gs = WorldgenScratch::default();
    let mut ms = SurfaceScratch::default();
    LodOverlayJob::run_or_procedural(
        ref_job,
        &streamer.generator,
        nb_b,
        &mut gs,
        &mut ms,
        final_b_spec,
        &mut expected_b_geom,
    );
    assert_eq!(final_b_geom.vertices.len(), expected_b_geom.vertices.len());
    assert_eq!(final_b_geom.indices, expected_b_geom.indices);
    let final_max_x = final_b_geom
        .vertices
        .iter()
        .map(|v| v.position[0])
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(
        final_max_x >= 22.0,
        "最终交付 B 必须实际包含降档期间写入的第二块砖 (108,16016,16)（X>=22），实测 max_x={final_max_x}"
    );
    assert!(streamer.delivery.staged_is_empty() && streamer.delivery.stale_is_empty());
}

#[test]
fn edited_voxels_touch_lod_halo_rejects_stale_half_step() {
    // L1 原点 (0, 0, 0)（step=2, span=64）：自身共享 L0 Halo 为 [-4, 66]³。
    let l1 = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
    assert!(
        !edited_voxels_touch_lod_halo(l1, EditedVoxels::Points(&[[-5, 16, 16]])),
        "L1 原点 0 下 x=-5 位于共享 L0 Halo [-4, 66] 外，严禁触发伪刷新"
    );
    assert!(
        !edited_voxels_touch_lod_halo(l1, EditedVoxels::Points(&[[16, -5, 16]])),
        "L1 切向 y=-5 位于共享 L0 Halo 外，严禁触发伪刷新"
    );
    assert!(
        edited_voxels_touch_lod_halo(l1, EditedVoxels::Points(&[[-4, 16, 16]])),
        "L1 真实 Halo 负侧边界 x=-4 必须命中"
    );
    assert!(
        edited_voxels_touch_lod_halo(l1, EditedVoxels::Points(&[[66, 16, 16]])),
        "L1 真实 Halo 正侧边界 x=66 必须命中"
    );
    assert!(
        !edited_voxels_touch_lod_halo(l1, EditedVoxels::Points(&[[67, 16, 16]])),
        "L1 正侧 x=67 位于自身 36³ 共享 L0 Halo [-4, 66] 外，不触发伪刷新"
    );
    assert!(
        !edited_voxels_touch_lod_halo(l1, EditedVoxels::Points(&[[67, 67, 67]])),
        "L1 远对角外侧 (67,67,67) 位于 Halo 外，不触发伪刷新"
    );
    assert!(
        edited_voxels_touch_lod_halo(l1, EditedVoxels::Points(&[])),
        "空输入保守返回 true，避免漏刷"
    );
}

#[test]
fn odd_shared_face_natural_voxel_prevents_empty_ancestor_early_retire_and_half_seam() {
    let generator = TerrainGenerator::new(TerrainConfig {
        base_height: -64,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let cfg = lod_config(1, 8, 0);
    let mut streamer = WorldStreamer::new(generator, cfg);
    let far_view = view_params_vh(
        [-48.0, 8_008.0, 8.0],
        [1.0, 0.0, 0.0],
        180.0,
        1,
        LodQuality::Medium,
        4,
    );
    streamer.update_view(far_view);
    let mut ev = wait_idle(&mut streamer);

    let anc_a = LodCoord::new(1, ChunkCoord::new(0, 250, 0));
    let nb_b = LodCoord::new(1, ChunkCoord::new(1, 250, 0));
    assert!(streamer.is_desired(anc_a) && streamer.is_delivered(anc_a));
    assert!(streamer.is_desired(nb_b) && streamer.is_delivered(nb_b));

    // 在 A/B 共享面奇数坐标 (64, 16017, 17) 放置单个实心自然样本：
    // L1 粗采样步长为 2 会漏采该奇数点，导致旧 A/B 均 delivered_non_empty == false 且无待刷义务。
    let natural_solid = VoxelSample {
        natural: NaturalSample::saturated(NaturalId(1)),
        ..VoxelSample::AIR
    };
    let (out, _undo) = streamer
        .commit_vdb_edits(&[(WorldVoxel::new(64, 16_017, 17), natural_solid)])
        .unwrap();
    assert_eq!(out.modified_voxels, 1);
    ev.clear();
    streamer.wait_until_idle(&mut ev);

    assert!(!streamer.delivered_non_empty(anc_a));
    assert!(!streamer.delivered_non_empty(nb_b));
    assert!(!streamer.residency.lod_overlay().has_refresh(nb_b));
    assert!(
        streamer.has_active_dirty_in_node(nb_b),
        "前置条件：奇数实心点所在 L0 块必须仍在 B 的活跃脏索引内"
    );

    // 冻结新任务派发并移至 x=-16m 仅裂开 A：B 的新 NegX 过渡板条按细分辨率可采到该奇数点，
    // 空祖先 A 严禁提前退场，且 B 先就绪时严禁绕开 Refine(A) 单边发出半边接缝。
    streamer.set_in_flight_limits(1, 0);
    let split_view = LodViewParams {
        camera_pos: [-16.0, 8_008.0, 8.0],
        ..far_view
    };
    streamer.update_view(split_view);
    assert!(streamer.is_desired(nb_b) && streamer.needs_delivered_spec_update(nb_b));
    assert!(streamer.delivery.is_stale(anc_a) && streamer.is_delivered(anc_a));

    ev.clear();
    streamer.poll(&mut ev);
    assert!(
        streamer.is_delivered(anc_a) && streamer.delivery.is_stale(anc_a),
        "邻块 B 含活跃脏块时，空祖先 A 严禁仅凭 delivered_non_empty==false 提前退场"
    );
    assert!(
        !ev.iter().any(|e| match e {
            WorldEvent::MeshReady { coord, .. } => {
                *coord == anc_a || *coord == nb_b || coord.has_ancestor(anc_a)
            }
            WorldEvent::MeshUnloaded(coord) => *coord == anc_a || *coord == nb_b,
            WorldEvent::MeshSwap(b) => {
                b.unload.contains(&anc_a)
                    || b.unload.contains(&nb_b)
                    || b.install
                        .iter()
                        .any(|(c, _)| *c == anc_a || *c == nb_b || c.has_ancestor(anc_a))
            }
            _ => false,
        }),
        "A 子块尚未就绪前不得发出任何涉及 A/B 的换挡或单边卸载事件"
    );

    // 模拟 UpdateSpec(B) 先于 A 的子块就绪并暂存：核实新网格非空且绝不单边释放。
    let new_b_spec = streamer.scheduling.lod_tree().transition_spec(nb_b);
    assert_ne!(new_b_spec.faces & TransitionFace::NegX.bit(), 0);
    let job_b = streamer.residency.prepare_lod_job(nb_b);
    let mut b_geom = SurfaceGeometry::default();
    let mut gs = WorldgenScratch::default();
    let mut ms = SurfaceScratch::default();
    LodOverlayJob::run_or_procedural(
        job_b,
        &streamer.generator,
        nb_b,
        &mut gs,
        &mut ms,
        new_b_spec,
        &mut b_geom,
    );
    assert!(
        !b_geom.is_empty(),
        "前置条件：B 激活 NegX 过渡板条后必须读出奇数实心点的非空半边表面"
    );
    streamer.stage_lod_mesh(nb_b, new_b_spec, None, Arc::new(b_geom));
    ev.clear();
    streamer.poll(&mut ev);
    assert!(
        !ev.iter().any(|e| match e {
            WorldEvent::MeshReady { coord, .. } => *coord == nb_b,
            WorldEvent::MeshSwap(b) => b.install.iter().any(|(c, _)| *c == nb_b),
            _ => false,
        }),
        "A 尚未就绪时严禁单边释放 UpdateSpec(B) 产生半边接缝"
    );
    assert!(streamer.is_delivered(anc_a) && streamer.delivery.staged_contains(nb_b));

    // 解冻等待收敛：A 卸载与非空 B 更新必须落在同一笔原子 MeshSwap 中。
    streamer.set_in_flight_limits(8, 8);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(
        ev.iter().any(|e| match e {
            WorldEvent::MeshSwap(b) => {
                b.unload.contains(&anc_a)
                    && b.install.iter().any(|(c, g)| *c == nb_b && !g.is_empty())
            }
            _ => false,
        }),
        "解冻收敛后必须以同一笔原子 MeshSwap 同时卸载 A 并交付非空 B"
    );
    assert!(streamer.delivered_non_empty(nb_b));
    assert_eq!(streamer.delivered_spec(nb_b), Some(new_b_spec));
    assert!(streamer.delivery.staged_is_empty() && streamer.delivery.stale_is_empty());
}

#[test]
fn physics_retained_coarsening_l0_undo_does_not_emit_standalone_mesh_ready() {
    let generator = TerrainGenerator::new(TerrainConfig {
        base_height: -64,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let cfg = lod_config(1, 8, 0);
    let mut streamer = WorldStreamer::new(generator, cfg);
    let view = view_params_vh(
        [-16.0, 8_008.0, 8.0],
        [1.0, 0.0, 0.0],
        180.0,
        1,
        LodQuality::Medium,
        4,
    );
    streamer.update_view(view);
    let mut ev = wait_idle(&mut streamer);

    let anc_a = LodCoord::new(1, ChunkCoord::new(0, 250, 0));
    let nb_b = LodCoord::new(1, ChunkCoord::new(1, 250, 0));
    let seam_l0 = LodCoord::l0(ChunkCoord::new(1, 500, 0));

    let natural_solid = VoxelSample {
        natural: NaturalSample::saturated(NaturalId(1)),
        ..VoxelSample::AIR
    };
    let mut fill_edits = Vec::new();
    for z in 16..24_i64 {
        for y in 16_016..16_024_i64 {
            for x in 64..68_i64 {
                fill_edits.push((WorldVoxel::new(x, y, z), natural_solid));
            }
        }
    }
    let (_out, undo) = streamer.commit_vdb_edits(&fill_edits).unwrap();
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.is_desired(seam_l0) && streamer.is_delivered(seam_l0));
    assert!(streamer.collider().contains(seam_l0.coord));
    assert!(streamer.delivered_non_empty(nb_b));

    // 对 seam_l0 登记物理保活并暂停粗网格构网后撤销清空跨界自然体：
    // 物理碰撞体立即同步清空，但视觉侧严禁把已离视觉驻留、待粗化的 seam_l0 写入 staged_meshes 单边发空 MeshReady。
    let _ = streamer.retain_l0_collision(seam_l0.coord);
    streamer.set_in_flight_limits(1, 0);
    let undo_out = streamer.apply_vdb_undo(undo).unwrap();
    assert_eq!(undo_out.modified_voxels, fill_edits.len());
    assert!(
        !streamer.is_desired(seam_l0) && streamer.chunk(seam_l0.coord).is_none(),
        "前置条件：撤销折叠后 seam_l0 必须已离开视觉 desired 与 chunks 驻留"
    );
    assert!(
        !streamer.collider().contains(seam_l0.coord),
        "物理碰撞体应随同步撤销立即移除空几何"
    );
    assert!(!streamer.delivery.staged_contains(seam_l0));
    assert!(streamer.is_delivered(seam_l0) && streamer.delivery.is_stale(seam_l0));

    ev.clear();
    streamer.poll(&mut ev);
    assert!(
        !ev.iter().any(|e| match e {
            WorldEvent::MeshReady { coord, .. } => *coord == seam_l0,
            WorldEvent::MeshUnloaded(coord) => *coord == seam_l0,
            WorldEvent::MeshSwap(b) => {
                b.unload.contains(&seam_l0) || b.install.iter().any(|(c, _)| *c == seam_l0)
            }
            _ => false,
        }),
        "纯物理保活待粗化 L0 撤销期间严禁发出单边 MeshReady/MeshUnloaded 撕裂粗化换挡"
    );
    assert!(streamer.is_delivered(seam_l0) && streamer.delivery.is_stale(seam_l0));
    assert!(streamer.delivered_non_empty(nb_b));

    // 恢复单构网槽等待收敛：A 粗化卸载旧 seam_l0 与 B 清空过渡面必须落在同一原子 MeshSwap。
    streamer.set_in_flight_limits(1, 1);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(
        ev.iter().any(|e| match e {
            WorldEvent::MeshSwap(b) => {
                b.unload.contains(&seam_l0)
                    && b.install.iter().any(|(c, _)| *c == anc_a)
                    && b.install.iter().any(|(c, g)| *c == nb_b && g.is_empty())
            }
            _ => false,
        }),
        "解冻收敛后必须经同一笔原子 MeshSwap 卸载 seam_l0、安装 A 并清空 B"
    );
    streamer.release_l0_collision(seam_l0.coord);
    assert!(streamer.delivery.staged_is_empty() && streamer.delivery.stale_is_empty());
}
