use super::{
    super::{
        transition::{
            compute_lod_edit_impact, transition_edge_bit, transition_edge_influence_box,
            transition_face_influence_box,
        },
        *,
    },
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
        .lod_tree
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
    assert!(!streamer.vdb_cold_retained.contains(&far_l0));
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
            streamer.lod_tree.desired_l0().is_empty(),
            "+4000m 纯空高空不得强拆多余 L0 块"
        );
        assert!(streamer.delivered[0].is_empty());
        assert!(streamer.chunks.is_empty());
    }
    assert_eq!(
        streamer.prepare_walk_collision_aabb([7.6, 3_999.0, 7.6], [8.4, 4_001.0, 8.4]),
        AabbCollisionReadiness::Ready
    );
    let sky_aim = streamer.raycast_aim([8.0, 4_000.0, 8.0], [0.0, -1.0, 0.0], 12.0);
    assert_eq!(sky_aim.readiness, AabbCollisionReadiness::Ready);
    assert!(sky_aim.hit.is_none());
    assert!(streamer.lod_tree.desired_l0().is_empty());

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
    assert!(!streamer.staged_meshes.contains_key(&sky_lod));
    assert!(streamer.find_delivered_ancestor(sky_lod).is_none());
    assert!(streamer.stale_delivered.is_empty());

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
    assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());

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
            streamer.lod_tree.desired_l0().is_empty(),
            "-1000m 深岩闲置/移动不得强拆多余 L0 块"
        );
        assert!(streamer.delivered[0].is_empty());
    }
    let _ = streamer.prepare_walk_collision_aabb([7.6, -1_001.0, 7.6], [8.4, -999.0, 8.4]);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert_eq!(
        streamer.prepare_walk_collision_aabb([7.6, -1_001.0, 7.6], [8.4, -999.0, 8.4]),
        AabbCollisionReadiness::Ready
    );
    assert!(
        streamer.lod_tree.desired_l0().is_empty(),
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
    assert!(!streamer.staged_meshes.contains_key(&deep_lod));
    assert!(streamer.stale_delivered.is_empty());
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
    storage.mark_dirty_batch(&dirty_batch);
    storage.flush().unwrap();
    let clear_batch: Vec<_> = coords.iter().map(|&c| (c, Arc::clone(&air_arc))).collect();
    storage.mark_dirty_batch(&clear_batch);
    storage.flush().unwrap();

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
    assert_eq!(streamer.persisted_dirty.len(), 270);
    assert!(streamer.active_dirty_l0.is_empty());
    assert!(streamer.lod_tree.desired_l0().is_empty());
    assert!(streamer.delivered[0].is_empty());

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
    assert!(!streamer.staged_meshes.contains_key(&target_lod));
    assert!(streamer.stale_delivered.is_empty());
    assert!(streamer.find_delivered_ancestor(target_lod).is_none());

    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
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
            !outcome.updated_meshes.iter().any(|(c, _)| *c == target_lod),
            "贴共享面采样带首砖不得抢先交付，必须保守等待原子换挡"
        );
        assert!(
            streamer.stale_delivered.contains(&anc) && streamer.is_delivered(anc),
            "共享面权威非无表面时，空祖先 anc 严禁提前退场"
        );
        assert!(
            streamer.needs_delivered_spec_update(nb_face),
            "共享面存在权威表面时，nb_face 不得误晋升 spec"
        );
        assert!(streamer.staged_meshes.contains_key(&target_lod));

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
        assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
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
            !streamer.is_delivered_spec_update_boundary_free(nb_diag),
            "共享棱角存在权威砖块时，nb_diag 的 neighbor_faces 变化绝不可免锁"
        );
        assert!(
            !outcome.updated_meshes.iter().any(|(c, _)| *c == target_lod),
            "棱角非空接缝依赖下，首砖不得抢先交付"
        );
        assert!(
            streamer.stale_delivered.contains(&anc) && streamer.is_delivered(anc),
            "棱角接缝非无表面时，空祖先 anc 禁止退场"
        );
        assert!(streamer.staged_meshes.contains_key(&target_lod));

        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert_ne!(
            streamer.delivered_spec(nb_diag).unwrap().neighbor_faces[TransitionFace::NegZ.index()]
                & TransitionFace::NegX.bit(),
            0,
            "原子换挡收敛后 nb_diag 必须更新共享棱角 neighbor_faces"
        );
        assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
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
        assert!(streamer.stale_delivered.contains(&anc) && streamer.is_delivered(anc));

        let target_c0 = ChunkCoord::new(2, 500, 0);
        let target_lod = LodCoord::l0(target_c0);
        let outcome = streamer.edit_block([64 + 12, 500 * 32 + 12, 12], brick);
        assert_eq!(outcome.modified_voxels, 1);
        assert!(
            !outcome.updated_meshes.iter().any(|(c, _)| *c == target_lod),
            "旧非空粗祖先内直接编辑不得抢先单块交付，避免父子重叠"
        );
        assert!(
            streamer.is_delivered(anc) && streamer.stale_delivered.contains(&anc),
            "旧非空粗祖先绝不可提前退场造成画面空洞"
        );
        assert!(streamer.staged_meshes.contains_key(&target_lod));

        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.is_delivered(target_lod) && !streamer.is_delivered(anc));
        assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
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
        streamer.in_flight_lod.contains_key(&nb_b),
        "前置条件：第一笔编辑后 B 必须已派发进入 in_flight_lod"
    );
    assert!(
        streamer.lod_overlay.has_refresh(nb_b),
        "派发后台刷新任务后，未交付前不得提前消费粗节点 B 的内容刷新义务"
    );

    // 紧接着在左邻空祖先 A 内远离共享面处放首砖后调用 poll()：
    // A 裂开并应 1 帧交付首砖，同时 B 的 NegX 边界虽全空，但因 B 尚有未交付内容刷新义务，
    // 严禁零拷贝晋升 B 并删除其刷新任务。
    let target_a_lod = LodCoord::l0(ChunkCoord::new(0, 500, 0));
    let outcome2 = streamer.edit_block([12, 16_016, 16], brick);
    assert_eq!(outcome2.modified_voxels, 1);
    assert!(outcome2.dirty_chunks.contains(&target_a_lod.coord));
    assert!(
        streamer.lod_overlay.has_refresh(nb_b),
        "第二笔编辑触发 spec 变化后，B 的第一笔内容刷新义务仍必须保留"
    );
    assert!(
        streamer.needs_delivered_spec_update(nb_b),
        "含未交付内容刷新义务的 B 严禁被零拷贝晋升抹除 spec 更新"
    );
    // 暂停新派发后单次 poll() 结算 A 的 1 帧上屏，同时确保 B 的刷新义务不被误消。
    streamer.set_in_flight_limits(1, 0);
    ev.clear();
    streamer.poll(&mut ev);
    assert!(
        ev.iter().any(|e| match e {
            WorldEvent::MeshReady { coord, geometry } => {
                *coord == target_a_lod && !geometry.is_empty()
            }
            WorldEvent::MeshSwap(batch) => batch
                .install
                .iter()
                .any(|(c, g)| *c == target_a_lod && !g.is_empty()),
            _ => false,
        }),
        "A 的空域首砖仍应 1 帧原子上屏"
    );
    assert!(!streamer.is_delivered(anc_a));
    streamer.set_in_flight_limits(8, 8);

    streamer.wait_until_idle(&mut ev);
    assert!(!streamer.lod_overlay.has_refresh(nb_b));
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
    assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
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
        streamer.lod_overlay.has_refresh(nb_b),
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
    assert!(!streamer.lod_overlay.has_refresh(nb_b));
    assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
}

#[test]
fn diagonal_neighbor_unrelated_face_spec_update_does_not_block_empty_ancestor_first_brick() {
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
    let initial_view = view_params_vh(
        [-48.0, 8_008.0, 8.0],
        [1.0, 0.0, 0.0],
        180.0,
        1,
        LodQuality::Medium,
        4,
    );
    streamer.update_view(initial_view);
    let mut ev = wait_idle(&mut streamer);

    let anc_a = LodCoord::new(1, ChunkCoord::new(0, 250, 0));
    let far_front = LodCoord::new(1, ChunkCoord::new(0, 250, 1));
    let nb_diag = LodCoord::new(1, ChunkCoord::new(1, 250, 1));

    // 远端 (63, 16016, 120) 位于 L1(0, 250, 1) 内，贴近 nb_diag 的 NegX 面远端（远离共享棱 z=64）。
    let _ = streamer.edit_block([63, 16_016, 120], brick);
    ev.clear();
    streamer.wait_until_idle(&mut ev);

    assert!(streamer.is_desired(anc_a) && streamer.is_delivered(anc_a));
    assert!(!streamer.delivered_non_empty(anc_a));
    assert!(streamer.is_desired(far_front) && streamer.is_delivered(far_front));
    assert!(streamer.is_desired(nb_diag) && streamer.is_delivered(nb_diag));
    assert_eq!(streamer.delivered_spec(nb_diag), Some(TransitionSpec::NONE));

    // 暂停视觉异步派发，把相机移至 (-1, 8008, 8)：far_front 裂开使 nb_diag 的无关 NegX 面进入待更新 spec 状态，
    // 而 A 与 nb_diag 仅共 (NegX, NegZ) 棱且该棱带完全为空。
    streamer.set_in_flight_limits(0, 0);
    let moved_view = LodViewParams {
        camera_pos: [-1.0, 8_008.0, 8.0],
        ..initial_view
    };
    streamer.update_view(moved_view);

    assert!(streamer.is_desired(anc_a) && streamer.is_delivered(anc_a));
    assert!(!streamer.is_desired(far_front));
    assert!(streamer.needs_delivered_spec_update(nb_diag));
    assert!(
        !streamer.is_delivered_spec_update_boundary_free(nb_diag),
        "前置条件：nb_diag 的 NegX 远端面因 (63,16016,120) 砖块整体非无表面"
    );

    // 在 A 内远离任何共享面与棱角的 (12, 16016, 16) 放首砖：
    // A 与 nb_diag 的共享棱带全空，经 poll() 结算后 A 必须顺利退场且首砖当帧交付，不得被 nb_diag 无关 NegX 面误拦。
    let target_lod = LodCoord::l0(ChunkCoord::new(0, 500, 0));
    let outcome = streamer.edit_block([12, 16_016, 16], brick);
    assert_eq!(outcome.modified_voxels, 1);
    assert!(outcome.dirty_chunks.contains(&target_lod.coord));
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
        "对角邻居无关面的待更新 spec 不得误拦全空共棱的空祖先首砖 1 帧上屏"
    );
    assert!(streamer.is_delivered(target_lod));
    assert!(!streamer.staged_meshes.contains_key(&target_lod));
    assert!(!streamer.is_delivered(anc_a));

    // 恢复派发并等待其余远端更新收敛，验证最终零滞留且 nb_diag 完整更新 NegX 面与共享棱位。
    streamer.set_in_flight_limits(8, 8);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    let final_diag_spec = streamer.delivered_spec(nb_diag).unwrap();
    assert_ne!(final_diag_spec.faces & TransitionFace::NegX.bit(), 0);
    assert_ne!(
        final_diag_spec.neighbor_faces[TransitionFace::NegZ.index()] & TransitionFace::NegX.bit(),
        0
    );
    assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
}

#[test]
fn non_seam_whole_node_refresh_does_not_block_first_brick_delivery() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig {
        base_height: -64,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let cfg = lod_config(1, 8, 0);
    let view = view_params_vh(
        [24.0, 8_008.0, 8.0],
        [1.0, 0.0, 0.0],
        45.0,
        1,
        LodQuality::Low,
        4,
    );
    let anc_a = LodCoord::new(1, ChunkCoord::new(0, 250, 0));
    let nb_b = LodCoord::new(1, ChunkCoord::new(1, 250, 0));
    let target_lod = LodCoord::l0(ChunkCoord::new(1, 500, 0));

    // 子场景 A：稳态下 B 远端 (100,16016,16) 非空，直接于距相机 2m 的 (44,16016,16) 放首砖，
    // 虽与 B 块级邻接但旧新 B.NegX 带 x=[60,71) 全空，A 必须退场且首砖当帧同步交付。
    {
        let mut streamer = WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
        streamer.update_view(view);
        let mut ev = wait_idle(&mut streamer);

        let _ = streamer.edit_block([100, 16_016, 16], brick);
        ev.clear();
        streamer.wait_until_idle(&mut ev);

        assert!(streamer.is_desired(anc_a) && streamer.is_delivered(anc_a));
        assert!(!streamer.delivered_non_empty(anc_a));
        assert!(streamer.is_desired(nb_b) && streamer.is_delivered(nb_b));
        assert!(streamer.delivered_non_empty(nb_b));

        let outcome = streamer.edit_block([44, 16_016, 16], brick);
        assert_eq!(outcome.modified_voxels, 1);
        assert!(outcome.dirty_chunks.contains(&target_lod.coord));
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
            "旧新 B.NegX 采样带全空时，与 B 无关的首砖 (44,16016,16) 必须在当帧 poll() 交付，不得被块级粗刷误拦"
        );
        assert!(streamer.is_delivered(target_lod));
        assert!(!streamer.staged_meshes.contains_key(&target_lod));
        assert!(!streamer.is_delivered(anc_a));

        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
    }

    // 子场景 B：即便非空 B 自身确有未交付的远端内部刷新义务 (108,16016,16)，只要该刷新未触及 B.NegX，
    // 在 (44,16016,16) 放首砖仍应 1 帧上屏，且 B 自身仍保留内部刷新义务直至收敛交付第二块砖。
    {
        let mut streamer = WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
        streamer.update_view(view);
        let mut ev = wait_idle(&mut streamer);

        let _ = streamer.edit_block([100, 16_016, 16], brick);
        ev.clear();
        streamer.wait_until_idle(&mut ev);

        streamer.set_in_flight_limits(1, 0);
        let _ = streamer.edit_block([108, 16_016, 16], brick);
        assert!(
            streamer.lod_overlay.has_refresh(nb_b),
            "前置条件：B 远端内部编辑必须建立内容刷新义务"
        );
        assert!(
            !streamer
                .lod_overlay
                .has_refresh_on_face(nb_b, TransitionFace::NegX.bit()),
            "远端内部编辑 (108,16016,16) 不得污染 B.NegX 接缝脏掩码"
        );

        let outcome = streamer.edit_block([44, 16_016, 16], brick);
        assert_eq!(outcome.modified_voxels, 1);
        assert!(outcome.dirty_chunks.contains(&target_lod.coord));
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
            "B 仅存在未触及共享面的内部刷新义务时，首砖 (44,16016,16) 仍必须在当帧 poll() 1 帧上屏"
        );
        assert!(!streamer.is_delivered(anc_a));
        assert!(
            streamer.lod_overlay.has_refresh(nb_b),
            "首砖上屏不得误消 B 自身的内部内容刷新义务"
        );

        streamer.set_in_flight_limits(8, 8);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(!streamer.lod_overlay.has_refresh(nb_b));
        assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
    }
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
    assert!(streamer.lod_overlay.has_refresh(nb_b));

    let split_b_view = LodViewParams {
        camera_pos: [32.0, 8_008.0, 8.0],
        ..base_view
    };
    streamer.update_view(split_b_view);
    assert!(!streamer.is_desired(nb_b));
    assert!(
        streamer.is_delivered(nb_b) && streamer.stale_delivered.contains(&nb_b),
        "前置条件：派发暂停时 B 离开 desired 但仍停留在屏上"
    );
    assert!(
        streamer.lod_overlay.has_refresh(nb_b),
        "仍在屏（stale_delivered）的旧 B 严禁因离开 desired 而丢失未交付内容刷新义务"
    );

    // 3. 在 (12,16016,16) 编辑并经 poll() 结算使 A 裂开并安全退场，再折回 x=24 让 B 重回 desired（新增 NegX 面）。
    let target_a_lod = LodCoord::l0(ChunkCoord::new(0, 500, 0));
    let outcome_a = streamer.edit_block([12, 16_016, 16], brick);
    assert_eq!(outcome_a.modified_voxels, 1);
    assert!(outcome_a.dirty_chunks.contains(&target_a_lod.coord));
    ev.clear();
    streamer.poll(&mut ev);
    assert!(
        ev.iter().any(|e| match e {
            WorldEvent::MeshReady { coord, geometry } => {
                *coord == target_a_lod && !geometry.is_empty()
            }
            WorldEvent::MeshSwap(batch) => batch
                .install
                .iter()
                .any(|(c, g)| *c == target_a_lod && !g.is_empty()),
            _ => false,
        }),
        "A 应裂开并当帧经 poll() 交付首砖"
    );
    assert!(!streamer.is_delivered(anc_a));
    assert!(streamer.lod_overlay.has_refresh(nb_b));

    streamer.update_view(base_view);
    assert!(streamer.is_desired(nb_b) && streamer.is_delivered(nb_b));
    assert!(
        streamer.lod_overlay.has_refresh(nb_b),
        "B 折返重入 desired 后必须完整保留第二块砖的未交付刷新义务"
    );
    assert!(
        streamer.needs_delivered_spec_update(nb_b),
        "含未交付内容刷新义务的 B 折返后严禁被空带零拷贝晋升撤销补算"
    );

    // 4. 恢复派发并收敛：严格核实最终交付的 B 几何包含第二块砖 (108,16016,16) 且与权威参考构网一致。
    streamer.set_in_flight_limits(8, 8);
    ev.clear();
    streamer.wait_until_idle(&mut ev);

    let final_b_spec = streamer.delivered_spec(nb_b).unwrap();
    assert_ne!(final_b_spec.faces & TransitionFace::NegX.bit(), 0);
    assert!(!streamer.lod_overlay.has_refresh(nb_b));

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
    let ref_job = streamer
        .lod_overlay
        .prepare_lod_job(nb_b, streamer.storage.as_ref());
    let mut expected_b_geom = SurfaceGeometry::default();
    let mut gs = WorldgenScratch::default();
    let mut ms = SurfaceScratch::default();
    let faulted = LodOverlayJob::run_or_procedural(
        ref_job,
        &streamer.generator,
        nb_b,
        &mut gs,
        &mut ms,
        final_b_spec,
        &mut expected_b_geom,
    );
    assert!(faulted.is_empty());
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
    assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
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
        streamer.is_delivered(nb_b) && streamer.stale_delivered.contains(&nb_b),
        "前置条件：临时降档且暂停派发时旧非空 B 必须仍停留在屏上"
    );

    // 3. 在降档期间先给 B 加第二块砖 (108,16016,16)，再在 A 的 (44,16016,16) 放砖。
    let out_b2 = streamer.edit_block([108, 16_016, 16], brick);
    assert_eq!(out_b2.modified_voxels, 1);
    assert!(
        streamer.lod_overlay.has_refresh(nb_b),
        "临时降档 set_max_lod(0) 期间编辑，仍在屏的高层已交付粗块 B 必须正确登记刷新义务"
    );
    let out_a = streamer.edit_block([44, 16_016, 16], brick);
    assert_eq!(out_a.modified_voxels, 1);
    assert!(streamer.lod_overlay.has_refresh(nb_b));

    // 4. 不 poll 就升回 set_max_lod(1) 并恢复派发：B 重入 desired（新增 NegX 面）不得被空带零拷贝晋升撤销补算。
    streamer.set_max_lod(1);
    assert!(streamer.is_desired(nb_b) && streamer.is_delivered(nb_b));
    assert!(
        streamer.lod_overlay.has_refresh(nb_b),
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
    assert!(!streamer.lod_overlay.has_refresh(nb_b));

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

    let ref_job = streamer
        .lod_overlay
        .prepare_lod_job(nb_b, streamer.storage.as_ref());
    let mut expected_b_geom = SurfaceGeometry::default();
    let mut gs = WorldgenScratch::default();
    let mut ms = SurfaceScratch::default();
    let faulted = LodOverlayJob::run_or_procedural(
        ref_job,
        &streamer.generator,
        nb_b,
        &mut gs,
        &mut ms,
        final_b_spec,
        &mut expected_b_geom,
    );
    assert!(faulted.is_empty());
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
    assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
}

#[test]
fn batch_size_invariant_edge_impact_does_not_block_first_brick_delivery() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };
    let generator = TerrainGenerator::new(TerrainConfig {
        base_height: -64,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let cfg = lod_config(1, 8, 0);
    let view = view_params_vh(
        [-1.0, 8_008.0, 8.0],
        [1.0, 0.0, 0.0],
        180.0,
        1,
        LodQuality::Medium,
        4,
    );
    let anc_a = LodCoord::new(1, ChunkCoord::new(0, 250, 0));
    let nb_diag = LodCoord::new(1, ChunkCoord::new(1, 250, 1));
    let target_a_lod = LodCoord::l0(ChunkCoord::new(0, 500, 0));
    let shared_edge_bit = transition_edge_bit(TransitionFace::NegX, TransitionFace::NegZ);

    // 两列共 34 格位于同一 L0 块，分别落入 B.NegX (x=68,z=88) 与 B.NegZ (x=88,z=68)，
    // 均不触及共享棱 (NegX,NegZ) 盒 x∈[60,71) ∧ z∈[60,71)。
    let col1: Vec<(WorldVoxel, VoxelSample)> = (16_010..=16_026_i64)
        .map(|y| (WorldVoxel::new(68, y, 88), brick_sample))
        .collect();
    let col2: Vec<(WorldVoxel, VoxelSample)> = (16_010..=16_026_i64)
        .map(|y| (WorldVoxel::new(88, y, 68), brick_sample))
        .collect();
    assert_eq!(col1.len(), 17);
    assert_eq!(col2.len(), 17);

    let run_case = |split_batches: bool| -> (u8, u16) {
        let mut streamer = WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
        streamer.update_view(view);
        let mut ev = wait_idle(&mut streamer);

        // 预置对角块 B 远端非空并等稳。
        let _ = streamer.edit_block([100, 16_016, 100], brick);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.is_desired(anc_a) && streamer.is_delivered(anc_a));
        assert!(!streamer.delivered_non_empty(anc_a));
        assert!(streamer.is_desired(nb_diag) && streamer.is_delivered(nb_diag));
        assert!(streamer.delivered_non_empty(nb_diag));

        // 暂停视觉派发，以单批 34 格或分批 17+17 格提交完全相同的体素集合。
        streamer.set_in_flight_limits(1, 0);
        if split_batches {
            let (o1, _) = streamer.commit_vdb_edits(&col1).unwrap();
            let (o2, _) = streamer.commit_vdb_edits(&col2).unwrap();
            assert_eq!(o1.modified_voxels + o2.modified_voxels, 34);
        } else {
            let mut combined = Vec::with_capacity(34);
            combined.extend_from_slice(&col1);
            combined.extend_from_slice(&col2);
            let (o, _) = streamer.commit_vdb_edits(&combined).unwrap();
            assert_eq!(o.modified_voxels, 34);
        }

        let masks = streamer
            .lod_overlay
            .refresh_masks(nb_diag)
            .expect("B 必须登记未交付内容刷新义务");
        assert_eq!(
            masks.1 & shared_edge_bit,
            0,
            "34 格编辑均未触及 (NegX,NegZ) 共棱，严禁捏造共棱脏位 (split={split_batches})"
        );

        // 在 A 内 (12,16016,16) 放首砖：无论单批 34 格还是分批 17+17 格，经 poll() 结算后 A 均必须退场且首砖同帧交付。
        let outcome = streamer.edit_block([12, 16_016, 16], brick);
        assert_eq!(outcome.modified_voxels, 1);
        assert!(outcome.dirty_chunks.contains(&target_a_lod.coord));
        let mut ev = Vec::new();
        streamer.poll(&mut ev);
        assert!(
            ev.iter().any(|e| match e {
                WorldEvent::MeshReady { coord, geometry } => {
                    *coord == target_a_lod && !geometry.is_empty()
                }
                WorldEvent::MeshSwap(batch) => batch
                    .install
                    .iter()
                    .any(|(c, g)| *c == target_a_lod && !g.is_empty()),
                _ => false,
            }),
            "单批 34 格与分批 17+17 格语义必须严格一致，首砖均须在 poll() 同帧结算交付 (split={split_batches})"
        );
        assert!(streamer.is_delivered(target_a_lod));
        assert!(!streamer.staged_meshes.contains_key(&target_a_lod));
        assert!(!streamer.is_delivered(anc_a));

        streamer.set_in_flight_limits(8, 8);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
        masks
    };

    let single_batch_masks = run_case(false);
    let split_batch_masks = run_case(true);
    assert_eq!(
        single_batch_masks, split_batch_masks,
        "一次性 34 格与分批 17+17 格产生的面/棱刷新掩码必须逐位完全一致"
    );
}

#[test]
fn shared_l0_halo_edit_impact_rejects_stale_half_step_and_matches_influence_boxes() {
    let contains = |box_opt: Option<([i128; 3], [i128; 3])>, v: [i64; 3]| -> bool {
        let Some((lo, hi)) = box_opt else {
            return false;
        };
        (0..3).all(|i| {
            let p = i128::from(v[i]);
            p >= lo[i] && p < hi[i]
        })
    };

    // 1. L1 原点 (0, 0, 0)（step=2, span=64）：自身共享 L0 Halo 为 [-4, 66]³。
    //    旧 27-tap 半步位置 x=-5（及切向 y=-5 / z=-5）严禁再触发伪刷新，真实边界 x=-4 必须命中 NegX。
    let l1 = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
    assert_eq!(
        compute_lod_edit_impact(l1, EditedVoxels::Points(&[[-5, 16, 16]])),
        None,
        "L1 原点 0 下 x=-5 位于共享 L0 Halo [-4, 66] 外，严禁触发伪刷新"
    );
    assert_eq!(
        compute_lod_edit_impact(l1, EditedVoxels::Points(&[[16, -5, 16]])),
        None,
        "L1 切向 y=-5 位于共享 L0 Halo 外，严禁触发伪刷新"
    );
    assert_eq!(
        compute_lod_edit_impact(l1, EditedVoxels::Points(&[[-4, 16, 16]])),
        Some((TransitionFace::NegX.bit(), 0)),
        "L1 真实 Halo 负侧边界 x=-4 必须命中 NegX"
    );
    assert_eq!(
        compute_lod_edit_impact(l1, EditedVoxels::Points(&[[6, 16, 16]])),
        Some((TransitionFace::NegX.bit(), 0)),
        "L1 NegX 内侧 3*step=6 必须命中 NegX"
    );
    assert_eq!(
        compute_lod_edit_impact(l1, EditedVoxels::Points(&[[7, 16, 16]])),
        Some((0, 0)),
        "L1 x=7 超出 NegX 内侧 3*step=6（旧 3*step+half=7），仅命中块体内部而非 NegX 接缝"
    );
    assert_eq!(
        compute_lod_edit_impact(l1, EditedVoxels::Points(&[[67, 16, 16]])),
        Some((TransitionFace::PosX.bit(), 0)),
        "L1 PosX 外侧细子块 3*half=3（x=67）必须命中 PosX 双侧影响带"
    );
    assert_eq!(
        compute_lod_edit_impact(l1, EditedVoxels::Points(&[[68, 16, 16]])),
        None,
        "L1 PosX 外侧 x=68 超出细子块采样带，严禁触发伪刷新"
    );
    assert_eq!(
        compute_lod_edit_impact(l1, EditedVoxels::Points(&[[67, 67, 67]])),
        None,
        "L1 远对角外侧 (67,67,67) 既不在自身 Halo [-4,66]³ 也不在任何面/棱影响盒，严禁触发伪刷新"
    );

    // 2. 逐格核验 L1 与 L2 在关键边界坐标上，compute_lod_edit_impact 与 transition_face/edge_influence_box 严格等价。
    for level in [1_u8, 2_u8] {
        let lod = LodCoord::new(level, ChunkCoord::new(0, 0, 0));
        let step = 1_i64 << level;
        let half = step >> 1;
        let span = 32 * step;
        let xs = [
            -2 * step - 1,
            -2 * step,
            0,
            3 * step,
            3 * step + 1,
            span / 2,
            span - 3 * step - 1,
            span - 3 * step,
            span + step,
            span + step + 1,
            span + 3 * half,
            span + 3 * half + 1,
        ];
        for &x in &xs {
            for &y in &[
                -2 * step - 1,
                -2 * step,
                3 * step,
                span / 2,
                span + step,
                span + 3 * half,
            ] {
                for &z in &[
                    -2 * step - 1,
                    -2 * step,
                    span / 2,
                    span + step,
                    span + 3 * half,
                ] {
                    let p = [x, y, z];
                    let got = compute_lod_edit_impact(lod, EditedVoxels::Points(&[p]));
                    let mut exp_faces = 0_u8;
                    for face in TransitionFace::ALL {
                        if contains(transition_face_influence_box(lod, face), p) {
                            exp_faces |= face.bit();
                        }
                    }
                    let mut exp_edges = 0_u16;
                    for (i, &fa) in TransitionFace::ALL.iter().enumerate() {
                        for &fb in &TransitionFace::ALL[(i + 1)..] {
                            let bit = transition_edge_bit(fa, fb);
                            if bit != 0 && contains(transition_edge_influence_box(lod, fa, fb), p) {
                                exp_edges |= bit;
                            }
                        }
                    }
                    let in_self_halo = p.iter().all(|&c| c >= -2 * step && c <= span + step);
                    let expected = (in_self_halo || exp_faces != 0 || exp_edges != 0)
                        .then_some((exp_faces, exp_edges));
                    assert_eq!(
                        got, expected,
                        "L{level} 坐标 {p:?} 的 compute_lod_edit_impact 必须与自身 Halo 及全部面/棱影响盒逐格等价"
                    );
                }
            }
        }
    }
}
