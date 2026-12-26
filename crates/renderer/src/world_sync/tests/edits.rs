use std::time::Duration;

use super::super::pack_install::pack_with_tls;
use super::super::*;
use super::harness::{
    SyncHarness, TempDirGuard, coarse_lod1_view, fine_lod1_view, make_lod1_streamer,
    sample_geometry, sample_packed, sky_4000m_view,
};

#[test]
fn immediate_edit_replaces_mesh_and_invalidates_stale_async_pack() {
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
    for e in ev.drain(..) {
        h.sync.apply_world_event(e);
    }
    h.drain_pending_packs(None);
    while !h.sync.pending_install.is_empty() {
        h.step_ecs();
    }

    let coord = LodCoord::l0(ChunkCoord::new(0, 0, 0));
    let before_tris = h.sync.installed[&coord].triangles;
    let before_total = h.sync.total_triangles;

    // 模拟存在在途旧异步打包票据 99。
    h.sync.insert_in_flight_pack(coord, 99);
    let outcome = streamer.edit_block([4, 16, 4], brick);
    assert_eq!(outcome.modified_voxels, 1);
    assert!(outcome.dirty_chunks.contains(&coord.coord));
    h.apply_edit_immediately(&mut streamer, &outcome.dirty_chunks);

    let after_tris = h.sync.installed[&coord].triangles;
    assert_ne!(after_tris, before_tris, "编辑后三角形数必须反映新网格");
    assert_eq!(
        h.sync.total_triangles,
        before_total - before_tris + after_tris
    );
    assert!(h.sync.in_flight_pack.is_empty());

    // 滞后的旧异步打包结果到达必须被丢弃，不能覆写编辑结果。
    h.sync.apply_pack_done(PackDone {
        coord,
        ticket: 99,
        packed: Some(sample_packed()),
        source_geom: Weak::new(),
    });
    assert_eq!(h.sync.installed[&coord].triangles, after_tris);
    assert!(h.sync.pending_install.is_empty());
}

#[test]
fn interleaved_refinement_and_single_channel_edits_have_no_overlap_holes_or_byte_drift() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let mut h = SyncHarness::new(false);
    let mut streamer = make_lod1_streamer(&content);

    // 1. 先在粗视距下稳态安装 L1 地形（确认 anc 作为 L1 已安装）。
    let anc = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
    streamer.update_view(coarse_lod1_view());
    let mut events = Vec::new();
    streamer.wait_until_idle(&mut events);
    for ev in events.drain(..) {
        h.sync.apply_world_event(ev);
    }
    h.drain_pending_packs(None);
    while !h.sync.pending_install.is_empty() {
        h.step_ecs();
        h.assert_installed_no_overlap_and_bytes_conserved();
    }
    assert!(
        h.sync.installed.contains_key(&anc),
        "粗视距下应先安装 L1 节点"
    );
    let coarse_l0_count = h.sync.installed_by_level[0];

    // 2. 切入近距触发连续 L1 -> L0 细化，并在打包交错途中对已交付 L0 块执行即时本地编辑。
    streamer.update_view(fine_lod1_view());
    let edited_lod = LodCoord::l0(ChunkCoord::new(0, 0, 0));
    let mut did_edit = false;
    let settle_deadline = Instant::now() + Duration::from_secs(15);
    while Instant::now() < settle_deadline {
        events.clear();
        streamer.poll_with_budget(&mut events, None);
        for ev in events.drain(..) {
            h.sync.apply_world_event(ev);
        }

        // 每次仅打包少量队列，刻意拉长多帧细化换挡窗口并插入即时编辑。
        h.drain_pending_packs(Some(2));

        if !did_edit
            && h.sync.installed.contains_key(&edited_lod)
            && streamer.chunk(edited_lod.coord).is_some()
        {
            let outcome = streamer.edit_block([4, 16, 4], brick);
            assert_eq!(outcome.modified_voxels, 1);
            assert!(outcome.dirty_chunks.contains(&edited_lod.coord));
            h.apply_edit_immediately(&mut streamer, &outcome.dirty_chunks);
            h.assert_installed_no_overlap_and_bytes_conserved();

            // poll() 单通道交付后，紧随的二次 poll() 不得重复发射相同 MeshReady。
            let mut poll_check = Vec::new();
            streamer.poll(&mut poll_check);
            assert!(
                !poll_check.iter().any(|ev| matches!(
                    ev,
                    WorldEvent::MeshReady { coord, .. } if *coord == edited_lod
                )),
                "单通道交付后后续 poll() 不得重复发射 MeshReady"
            );
            for ev in poll_check {
                h.sync.apply_world_event(ev);
            }
            did_edit = true;
        }

        h.step_ecs();
        h.assert_installed_no_overlap_and_bytes_conserved();

        h.sync.streamer_idle = streamer.is_idle();
        if h.sync.is_settled() {
            break;
        }
        if !streamer.is_idle() {
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    assert!(did_edit, "细化过程中应完成一次即时编辑");
    assert!(h.sync.is_settled(), "连续细化与编辑交错后必须完全收敛");
    assert_eq!(h.sync.superseded_count(), 0);
    assert!(!h.sync.installed.contains_key(&anc), "粗祖先细化后必须退役");
    assert!(h.sync.installed_by_level[0] > coarse_l0_count);
    assert_eq!(
        h.sync.installed_by_level[0],
        streamer.collider().len(),
        "收敛后已安装 L0 网格数必须与非空 L0 碰撞体严格一致（零遗漏、零空洞）"
    );
    for &coord in streamer.chunks().keys() {
        if streamer.collider().contains(coord) {
            assert!(
                h.sync.installed.contains_key(&LodCoord::l0(coord)),
                "非空期望 L0 块 {coord:?} 不得遗漏空洞"
            );
        }
    }
    let installed_edited = h.sync.installed[&edited_lod]
        .source_geom
        .upgrade()
        .expect("编辑块源几何应保持一致");
    let collider_edited = streamer
        .collider()
        .get(edited_lod.coord)
        .expect("编辑块应存在于共享碰撞体中")
        .geometry();
    assert!(
        Arc::ptr_eq(&installed_edited, collider_edited),
        "收敛后客户端与服务端共享几何必须严格一致（无陈旧网格覆写）"
    );
    let edited_lp = voxel::LocalPos::from_world_voxel(4, 16, 4);
    assert_eq!(
        streamer
            .chunk(edited_lod.coord)
            .unwrap()
            .get(edited_lp.index())
            .block,
        brick
    );
}

#[test]
fn staged_edit_before_siblings_ready_defers_delivery_without_overlap_while_parent_pending_install()
{
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let mut h = SyncHarness::new(false);
    let mut streamer = make_lod1_streamer(&content);

    let anc = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
    streamer.update_view(coarse_lod1_view());
    let mut events = Vec::new();
    streamer.wait_until_idle(&mut events);
    for ev in events.drain(..) {
        h.sync.apply_world_event(ev);
    }
    h.drain_pending_packs(None);
    // 故意先让父块 anc 滞留在客户端 pending_install（尚未安装到 ECS）。
    assert!(h.sync.pending_install.contains_key(&anc));

    streamer.set_in_flight_limits(1, 0);
    streamer.update_view(fine_lod1_view());

    // 在兄弟尚未齐备时编辑子块：经 poll() 单通道也不得提前发射暂存子块，也不得抢装造成重叠。
    let target_lod = LodCoord::l0(ChunkCoord::new(2, 0, 0));
    let outcome = streamer.edit_block([2 * 32 + 4, 16, 4], brick);
    assert_eq!(outcome.modified_voxels, 1);
    assert!(outcome.dirty_chunks.contains(&target_lod.coord));
    h.apply_edit_immediately(&mut streamer, &outcome.dirty_chunks);
    assert!(!h.sync.installed.contains_key(&target_lod));
    h.step_ecs();
    h.assert_ecs_visible_no_overlap_and_bytes_conserved();

    // 放开流式上限补齐剩余兄弟：target_lod 只通过 poll() 唯一交付一次且全程逐帧零重叠。
    streamer.set_in_flight_limits(16, 16);
    let mut target_mesh_ready_count = 0_usize;
    let settle_deadline = Instant::now() + Duration::from_secs(15);
    while Instant::now() < settle_deadline {
        events.clear();
        streamer.poll_with_budget(&mut events, None);
        for ev in events.drain(..) {
            match &ev {
                WorldEvent::MeshReady { coord, .. } if *coord == target_lod => {
                    target_mesh_ready_count += 1;
                }
                WorldEvent::MeshSwap(batch)
                    if batch.install.iter().any(|(coord, _)| *coord == target_lod) =>
                {
                    target_mesh_ready_count += 1;
                }
                _ => {}
            }
            h.sync.apply_world_event(ev);
        }
        h.drain_pending_packs(None);
        h.step_ecs();
        h.assert_ecs_visible_no_overlap_and_bytes_conserved();
        h.sync.streamer_idle = streamer.is_idle();
        if h.sync.is_settled() {
            break;
        }
        if !streamer.is_idle() {
            std::thread::sleep(Duration::from_millis(1));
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
        let dir = TempDirGuard::new("seven_empty_siblings");

        // 设定 y=30m 平坦地表（base_height=60 体素），使 (1,1,-1) (y=16..32m) 属于真实地表 L0 需求块，
        // 且 anc=L1(1,1,0) (y=32..64m) 的 L1 构网 Halo 触及地表带（挖空后仍保持裂分为 L0 切面，不依赖相机强制 L0 球），
        // 同时其 8 个 L0 子块自身 Halo 均严格高于 y=30m，因此 7 个兄弟为空、target_c0 挖空后亦严格为空几何。
        let generator = TerrainGenerator::new(TerrainConfig {
            base_height: 60,
            relief: 0.0,
            caves: false,
            ..TerrainConfig::default()
        });
        let storage = Arc::new(
            WorldStorage::create_new(
                dir.path(),
                world::WorldMeta::with_seed(generator.config().seed),
            )
            .unwrap(),
        );
        let mut seed_chunk = generator.generate_chunk(target_c0);
        let lp = voxel::LocalPos::from_world_voxel(2 * 32 + 4, 2 * 32 + 4, 4);
        let mut editor = seed_chunk.edit();
        editor.set_block(lp.index(), brick);
        seed_chunk = editor.finish();
        storage
            .save_checkpoint_blocking(world::SaveCheckpoint {
                chunks: vec![(target_c0, Arc::new(seed_chunk))],
                meta: storage.meta(),
                player: None,
            })
            .unwrap();

        let mut h = SyncHarness::new(false);
        let mut streamer = WorldStreamer::with_storage(
            generator,
            StreamerConfig {
                max_in_flight_gen: 16,
                max_in_flight_mesh: 16,
                unload_hysteresis: 0,
                max_lod: 1,
            },
            Arc::clone(&storage),
        )
        .with_content(Arc::clone(&content));

        // 1. 直接在粗视距加载：anc 作为非空 L1 交付并安装到客户端，且不提前生成任何 L0 块。
        let coarse_view = LodViewParams {
            camera_pos: [8.0, 40.0, 8.0],
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 1.0,
            max_lod: 1,
            quality: LodQuality::Low,
            root_radius: 2,
            ..LodViewParams::default()
        };
        streamer.update_view(coarse_view);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);
        let mut anc_arc = None;
        for e in ev.drain(..) {
            if let WorldEvent::MeshReady {
                coord,
                ref geometry,
            } = e
                && coord == anc
            {
                anc_arc = Some(Arc::clone(geometry));
            }
            h.sync.apply_world_event(e);
        }
        let anc_arc = anc_arc.expect("粗视距下应交付非空 L1 父块");
        assert!(!anc_arc.is_empty());
        while let Some((&coord, _)) = h.sync.pending_pack.iter().next() {
            let geom = h.sync.remove_pending_pack(coord).unwrap();
            let packed = pack_with_tls(&geom);
            let source_geom = if coord == anc && !keep_parent_arc {
                Weak::new()
            } else {
                Arc::downgrade(&geom)
            };
            h.finish_pack(coord, packed, source_geom);
        }
        while !h.sync.pending_install.is_empty() {
            h.step_ecs();
        }
        if !keep_parent_arc {
            drop(anc_arc);
        }
        assert!(h.sync.installed.contains_key(&anc));
        let anc_entity = h.sync.installed[&anc].entity;

        // 2. 切入细化视图（仅令 anc 自身因相机落入其包围盒而细分，邻块保持 L1 不触发全图连带裂分），
        //    让 7 个空兄弟及其邻域先就绪，仅保留 target_c0 的远角邻块 (1,1,-1) 未生成以维持 anc 编辑前在屏。
        let fine_view = LodViewParams {
            camera_pos: [48.0, 48.0, 16.0],
            viewport_height_px: 9.0,
            root_radius: 3,
            ..coarse_view
        };
        streamer.set_in_flight_limits(1, 64);
        streamer.update_view(fine_view);
        let deadline = Instant::now() + Duration::from_secs(5);
        while streamer.stats().pending_mesh > 1 || streamer.stats().in_flight_mesh > 0 {
            assert!(
                Instant::now() < deadline,
                "7 个空兄弟与 L1 邻块就绪轮询超时"
            );
            ev.clear();
            streamer.poll_with_budget(&mut ev, None);
            for e in ev.drain(..) {
                h.sync.apply_world_event(e);
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(streamer.chunk(ChunkCoord::new(1, 1, -1)).is_none());
        assert!(streamer.chunk(target_c0).is_some());
        // 模拟本帧 ClientStep::Stream 刚执行完毕（下一帧 Stream 尚未到来）。
        h.step_ecs();
        assert!(
            h.sync.installed.contains_key(&anc),
            "编辑前父块 anc 仍应处于已安装可见态"
        );

        // 3. 同帧编辑唯一非空子块（加砖或挖空至空几何）将新几何写入 staged_meshes，
        //    随后由 apply_edit_meshes_immediately 经 poll() 唯一出口结算 release_refinement(anc) 并在当帧同步完成打包与换挡提交。
        let outcome = if carve_to_empty {
            streamer.edit_block([2 * 32 + 4, 2 * 32 + 4, 4], world::BLOCK_AIR)
        } else {
            streamer.edit_block([2 * 32 + 4, 2 * 32 + 8, 4], brick)
        };
        assert_eq!(outcome.modified_voxels, 1);
        assert!(
            outcome.dirty_chunks.contains(&target_c0),
            "编辑结果应包含目标脏块"
        );
        h.apply_edit_immediately(&mut streamer, &outcome.dirty_chunks);

        // 4. 移除逐面 surface_free 证明器后，anc 的原子换挡簇会保守纳入非空邻块 L1(1,0,0) 的 UpdateSpec；
        //    当批内存在未同步打包的邻块时必须保持 anc 在屏零重叠等待，并在邻块打包完毕后同帧原子隐藏/销毁 anc。
        if !h.sync.pending_swaps.is_empty() {
            assert!(h.sync.installed.contains_key(&anc));
            assert!(!h.sync.installed.contains_key(&target_lod));
            h.assert_ecs_visible_no_overlap_and_bytes_conserved();
            h.drain_pending_packs(None);
            h.step_ecs();
        }
        assert_eq!(h.sync.installed.contains_key(&target_lod), !carve_to_empty);
        assert!(!h.sync.installed.contains_key(&anc));
        if keep_parent_arc {
            assert!(h.sync.gpu_lru.contains_entity(anc, anc_entity));
            assert_eq!(
                *h.world.entity(anc_entity).get::<Visibility>().unwrap(),
                Visibility::Hidden
            );
        } else {
            assert!(h.world.get_entity(anc_entity).is_err());
        }
        h.assert_ecs_visible_no_overlap_and_bytes_conserved();

        streamer.shutdown_discard();
        drop(storage);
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
        let mut streamer = WorldStreamer::new(generator, StreamerConfig::default())
            .with_content(Arc::clone(&content));
        streamer.update_view(sky_view);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);
        for e in ev.drain(..) {
            h.sync.apply_world_event(e);
        }
        h.step_ecs();
        assert!(h.sync.installed.is_empty());
        assert!(h.sync.pending_swaps.is_empty() && h.sync.pending_pack.is_empty());
        assert_eq!(streamer.stats().loaded_chunks, 0);

        let outcome = streamer.edit_block([orig[0] + 4, orig[1] + 4, orig[2] + 4], brick);
        assert_eq!(outcome.modified_voxels, 1);
        assert!(outcome.dirty_chunks.contains(&target_c0));
        h.apply_edit_immediately(&mut streamer, &outcome.dirty_chunks);
        assert!(
            h.sync.installed.contains_key(&target_lod),
            "+4000m 纯空首砖必须在编辑当帧完成客户端 GPU 打包并安装上屏"
        );
        assert!(
            h.sync
                .pending_swaps
                .values()
                .all(|b| b.remaining_packs == 0),
            "首砖上屏当帧不应残留未打包完成的 pending_swaps"
        );
        h.step_ecs();
        assert!(h.sync.pending_swaps.is_empty());
        h.assert_ecs_visible_no_overlap_and_bytes_conserved();
    }

    // 2. 已清空高空 270 历史脏块后放首砖：同样零多余 L0 块，当帧 GPU 打包上屏无上限截断。
    {
        let dir = TempDirGuard::new("client_cleared_sky");
        let storage = Arc::new(
            WorldStorage::create_new(
                dir.path(),
                world::WorldMeta::with_seed(generator.config().seed),
            )
            .unwrap(),
        );
        let mut brick_chunk = voxel::ChunkData::uniform(voxel::VoxelSample::AIR);
        {
            let mut ed = brick_chunk.edit();
            ed.set_block(voxel::LocalPos::new(4, 4, 4).unwrap().index(), brick);
            brick_chunk = ed.finish_compacted();
        }
        let brick_arc = Arc::new(brick_chunk);
        let air_arc = Arc::new(voxel::ChunkData::uniform(voxel::VoxelSample::AIR));
        let mut coords = Vec::with_capacity(270);
        for cz in 0..5_i64 {
            for cy in 250..256_i64 {
                for cx in 0..9_i64 {
                    coords.push(ChunkCoord::new(cx, cy, cz));
                }
            }
        }
        let dirty_batch: Vec<_> = coords
            .iter()
            .map(|&c| (c, Arc::clone(&brick_arc)))
            .collect();
        storage
            .save_checkpoint_blocking(world::SaveCheckpoint {
                chunks: dirty_batch,
                meta: storage.meta(),
                player: None,
            })
            .unwrap();
        let clear_batch: Vec<_> = coords.iter().map(|&c| (c, Arc::clone(&air_arc))).collect();
        storage
            .save_checkpoint_blocking(world::SaveCheckpoint {
                chunks: clear_batch,
                meta: storage.meta(),
                player: None,
            })
            .unwrap();

        let mut h = SyncHarness::new(false);
        let mut streamer =
            WorldStreamer::with_storage(generator, StreamerConfig::default(), Arc::clone(&storage))
                .with_content(Arc::clone(&content));
        streamer.update_view(sky_view);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);
        for e in ev.drain(..) {
            h.sync.apply_world_event(e);
        }
        h.step_ecs();
        assert!(h.sync.installed.is_empty());
        assert_eq!(streamer.stats().loaded_chunks, 0);

        let outcome = streamer.edit_block([orig[0] + 4, orig[1] + 4, orig[2] + 4], brick);
        assert_eq!(outcome.modified_voxels, 1);
        assert!(outcome.dirty_chunks.contains(&target_c0));
        h.apply_edit_immediately(&mut streamer, &outcome.dirty_chunks);
        assert!(
            h.sync.installed.contains_key(&target_lod),
            "已清空高空 270 历史脏块后放首砖必须在编辑当帧上屏"
        );
        assert!(
            h.sync
                .pending_swaps
                .values()
                .all(|b| b.remaining_packs == 0),
            "已清空高空放首砖当帧不应残留未打包完成的 pending_swaps"
        );
        h.step_ecs();
        assert!(h.sync.pending_swaps.is_empty());
        h.assert_ecs_visible_no_overlap_and_bytes_conserved();
        streamer.shutdown_discard();
        drop(storage);
    }
}

#[test]
fn empty_ancestor_first_brick_during_in_flight_pending_swap_waits_conservatively_then_commits_atomically()
 {
    let mut h = SyncHarness::new(false);

    let generator = TerrainGenerator::new(TerrainConfig::default());
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let mut streamer =
        WorldStreamer::new(generator, StreamerConfig::default()).with_content(content);

    // 1. 客户端屏幕安装旧非空粗祖先 old_anc = L2(0, 62, 0)（覆盖 L0 y=248..252），模拟正在异步打包中的换挡批次：
    //    installs = { L1_empty(0,125,0): Empty, L1_other(1,125,0): Packing }, unloads = { old_anc }。
    let old_anc = LodCoord::new(2, ChunkCoord::new(0, 62, 0));
    let empty_l1 = LodCoord::new(1, ChunkCoord::new(0, 125, 0));
    let other_l1 = LodCoord::new(1, ChunkCoord::new(1, 125, 0));
    let target_c0 = ChunkCoord::new(0, 250, 0);
    let target_lod = LodCoord::l0(target_c0);
    assert!(empty_l1.has_ancestor(old_anc));
    assert!(target_lod.has_ancestor(empty_l1));

    let old_geom = sample_geometry();
    h.sync.apply_world_event(WorldEvent::MeshReady {
        coord: old_anc,
        geometry: Arc::clone(&old_geom),
    });
    h.finish_pack(old_anc, Some(sample_packed()), Arc::downgrade(&old_geom));
    h.step_ecs();
    assert!(h.sync.installed.contains_key(&old_anc));

    let other_geom = sample_geometry();
    h.sync
        .apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
            install: vec![
                (empty_l1, Arc::new(SurfaceGeometry::default())),
                (other_l1, Arc::clone(&other_geom)),
            ],
            unload: vec![old_anc],
        }));
    assert_eq!(h.sync.pending_swaps.len(), 1);
    assert!(h.sync.pending_pack.contains_key(&other_l1));

    // 2. 在 other_l1 仍处异步打包瞬态窗口时，空祖先 empty_l1 退场并由首砖经 poll() 结算交付 target_lod：
    //    客户端必须将 target_lod 保守并入在途 pending_swap，不抢装、不重叠。
    streamer.update_view(sky_4000m_view());
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);
    // 暂停后台异步构网派发，确保测试确定性维持 other_l1 的客户端在途打包瞬态窗口（不依赖线程时序）。
    streamer.set_in_flight_limits(1, 0);

    h.sync.apply_world_event(WorldEvent::MeshUnloaded(empty_l1));
    let orig = target_c0.origin_voxel().unwrap();
    let outcome = streamer.edit_block([orig[0] + 4, orig[1] + 4, orig[2] + 4], brick);
    assert_eq!(outcome.modified_voxels, 1);
    assert!(outcome.dirty_chunks.contains(&target_c0));
    h.apply_edit_immediately(&mut streamer, &outcome.dirty_chunks);

    // 当帧瞬态窗口：other_l1 仍在打包，old_anc 必须继续在屏，target_lod 绝不抢装重叠。
    assert_eq!(h.sync.pending_swaps.len(), 1);
    assert!(h.sync.installed.contains_key(&old_anc));
    assert!(
        !h.sync.installed.contains_key(&target_lod),
        "撞上在途 pending_swaps 瞬态窗口时，首砖必须保守等待整批原子提交"
    );
    h.assert_ecs_visible_no_overlap_and_bytes_conserved();

    // 3. other_l1 完成异步打包后：同帧原子退役 old_anc 并同时安装 target_lod 与 other_l1。
    h.finish_pack(other_l1, Some(sample_packed()), Arc::downgrade(&other_geom));
    h.step_ecs();
    assert!(h.sync.pending_swaps.is_empty());
    assert!(!h.sync.installed.contains_key(&old_anc));
    assert!(h.sync.installed.contains_key(&target_lod));
    assert!(h.sync.installed.contains_key(&other_l1));
    h.assert_ecs_visible_no_overlap_and_bytes_conserved();
}

#[test]
fn breaking_last_high_sky_brick_unloads_gpu_light_volume_slot_via_edit_fast_path() {
    use std::sync::Mutex;

    use crate::light_volume::{DEFAULT_SKY_TILE, LightVolumeState};

    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let sky_view = sky_4000m_view();
    let focus = ChunkCoord::new(0, 250, 0);
    let target_c0 = focus;
    let orig = target_c0.origin_voxel().unwrap();
    let vox = [orig[0] + 4, orig[1] + 4, orig[2] + 4];

    let mut h = SyncHarness::new(false);
    let mut streamer =
        WorldStreamer::new(generator, StreamerConfig::default()).with_content(Arc::clone(&content));
    streamer.update_view(sky_view);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);
    for e in ev.drain(..) {
        h.sync.apply_world_event(e);
    }
    h.step_ecs();

    let upload_queue = Arc::new(Mutex::new(Vec::new()));
    let mut lv = LightVolumeState::new(Arc::clone(&upload_queue));
    lv.sync_window(focus, &streamer);
    lv.flush_to_render_queue();
    upload_queue.lock().unwrap().clear();

    // 1. 高空放第一块砖：经统一编辑立即通道上屏并占用 GPU 3D 光照体槽位。
    let place = streamer.edit_block(vox, brick);
    assert_eq!(place.modified_voxels, 1);
    h.apply_edit_full_immediately(
        &mut streamer,
        &place.updated_lights,
        &place.dirty_chunks,
        Some(&mut lv),
    );
    assert_eq!(
        lv.slot_owner_for(target_c0),
        Some(target_c0),
        "放置高空砖块后 GPU 3D 光照体必须占用对应槽位"
    );
    upload_queue.lock().unwrap().clear();

    // 2. 原地拆除高空唯一一块砖使区块折叠回纯空并离场：
    //    编辑通道内 poll() 消费的 LightUnloaded 必须与常规路径一致清空 GPU 槽位并推入 DEFAULT_SKY_TILE。
    let remove = streamer.edit_block(vox, world::BLOCK_AIR);
    assert_eq!(remove.modified_voxels, 1);
    h.apply_edit_full_immediately(
        &mut streamer,
        &remove.updated_lights,
        &remove.dirty_chunks,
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
