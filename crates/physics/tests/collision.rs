use std::{collections::BTreeMap, num::NonZeroU16, sync::Arc};

use mesher::{
    ChunkNeighborhood, FIELD_EDGE, FIELD_EDGE2, HALO, SurfaceGeometry, SurfaceScratch,
    TRANSITION_SLAB_UV_EDGE, TRANSITION_SLAB_W_LAYERS, TransitionFace, TransitionSpec,
    extract_mc_transvoxel_into, transition_slab_index,
};
use physics::{CharacterInput, CharacterState, WorldCollider, step_character};
use voxel::{BlockId, ChunkCoord, ChunkData, NaturalId, NaturalSample, VoxelSample};

#[test]
fn mc_transvoxel_works_seamlessly_with_world_collider() {
    let make_chunk = |cx: i32| {
        ChunkData::from_fn(|idx| {
            let [lx, ly, lz] = idx.coords().map(i32::from);
            let wx = cx * 32 + lx;
            let h = 14.0 + 0.12 * wx as f32;
            let dist = (ly as f32 + 0.5) - h;
            let d = NaturalSample::encode_distance(f64::from(dist));
            let natural = NaturalSample::from_density(d, NonZeroU16::new(1).unwrap());
            let block = if cx == 0
                && (10..14).contains(&lx)
                && (12..18).contains(&ly)
                && (12..16).contains(&lz)
            {
                BlockId(2)
            } else {
                BlockId(0)
            };
            VoxelSample {
                natural,
                block,
                ..VoxelSample::AIR
            }
        })
    };
    let rock = ChunkData::uniform(VoxelSample {
        natural: NaturalSample::saturated(NaturalId(1)),
        ..VoxelSample::AIR
    });
    let air = ChunkData::uniform(VoxelSample::AIR);
    let c_neg = make_chunk(-1);
    let c0 = make_chunk(0);
    let c1 = make_chunk(1);
    let c2 = make_chunk(2);

    fn build_nb<'a>(
        center: &'a ChunkData,
        left: &'a ChunkData,
        right: &'a ChunkData,
        rock: &'a ChunkData,
        air: &'a ChunkData,
    ) -> ChunkNeighborhood<'a> {
        let mut nb = ChunkNeighborhood::new(center);
        for dz in -1..=1 {
            for dx in -1..=1 {
                nb.set_neighbor(dx, -1, dz, rock);
                nb.set_neighbor(dx, 1, dz, air);
                let src = match dx {
                    -1 => left,
                    0 => center,
                    _ => right,
                };
                if dx != 0 || dz != 0 {
                    nb.set_neighbor(dx, 0, dz, src);
                }
            }
        }
        nb
    }

    let mut scratch = SurfaceScratch::default();
    let mut collider = WorldCollider::new();
    for (cx, nb) in [
        (0, build_nb(&c0, &c_neg, &c1, &rock, &air)),
        (1, build_nb(&c1, &c0, &c2, &rock, &air)),
    ] {
        let mut g = SurfaceGeometry::default();
        extract_mc_transvoxel_into(&nb, &mut scratch, 0, TransitionSpec::NONE, &mut g);
        collider.upsert(ChunkCoord::new(cx, 0, 0), Arc::new(g));
    }

    // 1. 射线命中自然斜坡接缝附近 (x=16.0m, z=8.0m) 且命中硬方块 (11,17,13 -> x=5.75m, z=6.75m)。
    let nat_hit = collider
        .raycast([16.0, 14.0, 8.0], [0.0, -1.0, 0.0], 10.0)
        .expect("接缝处射线必须命中自然地形");
    assert!(!nat_hit.is_block);
    assert!(nat_hit.normal[1] > 0.8);

    let blk_hit = collider
        .raycast([5.75, 14.0, 6.75], [0.0, -1.0, 0.0], 10.0)
        .expect("射线必须命中接触硬方块顶面");
    assert!(blk_hit.is_block);

    // 2. 胶囊贴近接缝 (x=16.0m) 水平横穿应顺畅通过（无接缝卡阻），向下扫掠应可靠阻挡。
    let horiz = collider.sweep_capsule([15.0, 10.5, 4.0], [15.0, 11.5, 4.0], 0.35, [2.0, 0.0, 0.0]);
    assert!(horiz.is_none(), "跨越块接缝水平移动不应产生接缝卡阻");
    let down = collider.sweep_capsule([16.0, 10.5, 4.0], [16.0, 11.5, 4.0], 0.35, [0.0, -3.0, 0.0]);
    assert!(down.is_some(), "接缝处向下扫掠必须命中支撑面");
    let (push, _) = collider.resolve_capsule_overlaps([16.0, 8.8, 4.0], [16.0, 9.8, 4.0], 0.35);
    assert!(push[1] > 0.0, "接缝处胶囊嵌入应沿法向推出");
}

#[test]
fn character_walks_smoothly_across_1_2_lod_seam_without_snag_or_drop() {
    // 构造跨越 x = 0.25m（1:2 粗细接缝）的 30° 倾斜自然地形：
    // x < 0.25m 为 L1 粗块 [-64, 0, 0]（PosX 激活 Transvoxel 过渡），x >= 0.25m 为 L0 细块 [0, 0, 0]。
    let slope_sdf = |wx: f32, wy: f32| -> (f32, NaturalId) {
        let h = 16.0 + 0.5 * wx;
        ((wy - h) * 0.894, NaturalId(1))
    };

    let mut scratch = SurfaceScratch::default();
    {
        let (d, m) = scratch.halo_buffers_mut();
        for fz in 0..FIELD_EDGE {
            for fy in 0..FIELD_EDGE {
                let wy = ((fy as i32 - HALO as i32) * 2) as f32 + 0.5;
                let row = FIELD_EDGE * fy + FIELD_EDGE2 * fz;
                for fx in 0..FIELD_EDGE {
                    let wx = (-64 + (fx as i32 - HALO as i32) * 2) as f32 + 0.5;
                    let (dist, mat) = slope_sdf(wx, wy);
                    let enc = NaturalSample::encode_distance(f64::from(dist / 2.0));
                    let s =
                        NaturalSample::from_density(enc, NonZeroU16::new(mat.0.max(1)).unwrap());
                    d[row + fx] = s.density();
                    m[row + fx] = s.material();
                }
            }
        }
        let (sd, sm) = scratch.transition_slab_mut(TransitionFace::PosX);
        for w in 0..TRANSITION_SLAB_W_LAYERS {
            let wx = -(w as i32 - 1) as f32 + 0.5;
            for v in 0..TRANSITION_SLAB_UV_EDGE {
                let wy = (v as i32 - 2) as f32 + 0.5;
                for u in 0..TRANSITION_SLAB_UV_EDGE {
                    let (dist, mat) = slope_sdf(wx, wy);
                    let enc = NaturalSample::encode_distance(f64::from(dist));
                    let s =
                        NaturalSample::from_density(enc, NonZeroU16::new(mat.0.max(1)).unwrap());
                    let idx = transition_slab_index(u, v, w);
                    sd[idx] = s.density();
                    sm[idx] = s.material();
                }
            }
        }
    }
    let mut l1_geom = SurfaceGeometry::default();
    scratch.extract_mc_transvoxel_decoded(
        1,
        TransitionSpec::uniform(TransitionFace::PosX.bit()),
        &mut l1_geom,
    );
    let l1_right_half = SurfaceGeometry {
        vertices: l1_geom
            .vertices
            .iter()
            .map(|v| {
                let mut nv = *v;
                nv.position = [
                    v.position[0] * 2.0 - 32.0,
                    v.position[1] * 2.0,
                    v.position[2] * 2.0,
                ];
                nv
            })
            .collect(),
        indices: l1_geom.indices,
        ..Default::default()
    };

    let make_l0 = |origin: [i32; 3]| {
        ChunkData::from_fn(|idx| {
            let [lx, ly, lz] = idx.coords().map(i32::from);
            let (dist, mat) =
                slope_sdf((origin[0] + lx) as f32 + 0.5, (origin[1] + ly) as f32 + 0.5);
            let enc = NaturalSample::encode_distance(f64::from(dist));
            let _ = lz;
            VoxelSample {
                natural: NaturalSample::from_density(enc, NonZeroU16::new(mat.0.max(1)).unwrap()),
                ..VoxelSample::AIR
            }
        })
    };
    let mut grid_l0: BTreeMap<[i32; 3], ChunkData> = BTreeMap::new();
    for cz in -1..=1 {
        for cy in -1..=1 {
            for cx in -1..=1 {
                grid_l0.insert([cx, cy, cz], make_l0([cx * 32, cy * 32, cz * 32]));
            }
        }
    }
    let center_l0 = &grid_l0[&[0, 0, 0]];
    let mut nb_l0 = ChunkNeighborhood::new(center_l0);
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                if dx != 0 || dy != 0 || dz != 0 {
                    nb_l0.set_neighbor(
                        dx,
                        dy,
                        dz,
                        &grid_l0[&[i32::from(dx), i32::from(dy), i32::from(dz)]],
                    );
                }
            }
        }
    }
    let mut l0_geom = SurfaceGeometry::default();
    extract_mc_transvoxel_into(&nb_l0, &mut scratch, 0, TransitionSpec::NONE, &mut l0_geom);

    let mut collider = WorldCollider::new();
    collider.upsert(ChunkCoord::new(-1, 0, 0), Arc::new(l1_right_half));
    collider.upsert(ChunkCoord::new(0, 0, 0), Arc::new(l0_geom));

    let mut state = CharacterState::new([-3.0, 7.0, 8.0]);
    let input_idle = CharacterInput::default();
    for _ in 0..45 {
        step_character(&mut state, input_idle, 1.0 / 60.0, &collider);
    }
    assert!(
        state.grounded,
        "角色在 L1 粗坡面必须稳定接地: feet={:?}, vel={:?}",
        state.feet_pos, state.velocity
    );

    let walk_fwd = CharacterInput {
        move_xz: [1.0, 0.0],
        sprint: false,
        jump: false,
    };
    for _ in 0..90 {
        let prev_x = state.feet_pos[0];
        step_character(&mut state, walk_fwd, 1.0 / 60.0, &collider);
        assert!(
            state.feet_pos[0] > prev_x + 0.02,
            "跨 1:2 LOD 接缝行走时不得卡住: prev={prev_x}, cur={}",
            state.feet_pos[0]
        );
        assert!(state.grounded, "跨 1:2 LOD 接缝行走过程中必须始终保持贴地");
        assert!(state.feet_pos[1] > 6.5, "不得从接缝漏掉");
    }
    assert!(
        state.feet_pos[0] > 3.0,
        "角色应顺利穿过 x=0.25m 接缝进入 L0 区域，实际 x={}",
        state.feet_pos[0]
    );
}
