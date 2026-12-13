use voxel::{BlockId, CHUNK_EDGE_USIZE, NaturalId};

use crate::light::DEFAULT_VERTEX_LIGHT;
use crate::neighborhood::{BLOCK_EDGE, BLOCK_EDGE2, BLOCK_HALO, BLOCK_VOLUME};
use crate::surface_nets::{SurfaceGeometry, SurfaceVertex};

/// 硬方块材质高位标志位，编入 [`SurfaceVertex::materials`] 首槽位以与自然材质共享同一缓冲与单一 `TerrainMaterial`。
pub const BLOCK_MATERIAL_FLAG: u16 = 0x8000;

const SLICE_AREA: usize = CHUNK_EDGE_USIZE * CHUNK_EDGE_USIZE;
const ORIGIN: usize = BLOCK_HALO * (1 + BLOCK_EDGE + BLOCK_EDGE2);

/// 将非空 [`BlockId`] 编码为写入 [`SurfaceVertex::materials`] 的材质编号。
#[inline]
#[must_use]
pub const fn encode_block_material(block: BlockId) -> NaturalId {
    debug_assert!(block.0 != 0 && (block.0 & BLOCK_MATERIAL_FLAG) == 0);
    NaturalId(BLOCK_MATERIAL_FLAG | block.0)
}

/// 判断顶点材质槽位是否为硬方块材质。
#[inline]
#[must_use]
pub const fn is_block_material(id: NaturalId) -> bool {
    (id.0 & BLOCK_MATERIAL_FLAG) != 0
}

/// 解码顶点材质槽位中的硬方块编号；若为自然材质或空槽位则返回 `None`。
#[inline]
#[must_use]
pub const fn decode_block_material(id: NaturalId) -> Option<BlockId> {
    if is_block_material(id) {
        Some(BlockId(id.0 & !BLOCK_MATERIAL_FLAG))
    } else {
        None
    }
}

#[derive(Clone, Copy)]
struct FaceSpec {
    d_axis: usize,
    flip_winding: bool,
    normal: [f32; 3],
}

const FACE_NEG_X: u8 = 0;
const FACE_POS_X: u8 = 1;
const FACE_NEG_Y: u8 = 2;
const FACE_POS_Y: u8 = 3;
const FACE_NEG_Z: u8 = 4;
const FACE_POS_Z: u8 = 5;

#[inline]
const fn face_spec(face: u8) -> FaceSpec {
    match face {
        FACE_NEG_X => FaceSpec {
            d_axis: 0,
            flip_winding: true,
            normal: [-1.0, 0.0, 0.0],
        },
        FACE_POS_X => FaceSpec {
            d_axis: 0,
            flip_winding: false,
            normal: [1.0, 0.0, 0.0],
        },
        FACE_NEG_Y => FaceSpec {
            d_axis: 1,
            flip_winding: false,
            normal: [0.0, -1.0, 0.0],
        },
        FACE_POS_Y => FaceSpec {
            d_axis: 1,
            flip_winding: true,
            normal: [0.0, 1.0, 0.0],
        },
        FACE_NEG_Z => FaceSpec {
            d_axis: 2,
            flip_winding: true,
            normal: [0.0, 0.0, -1.0],
        },
        FACE_POS_Z => FaceSpec {
            d_axis: 2,
            flip_winding: false,
            normal: [0.0, 0.0, 1.0],
        },
        _ => unreachable!(),
    }
}

/// 单遍 2D 贪心合面提取中心 `32³` 块内的外露硬方块面并追加进 `out`（跨 Chunk 内面由 `34³` 边带剔除）。
pub(crate) fn append_block_mesh(blocks: &[BlockId; BLOCK_VOLUME], out: &mut SurfaceGeometry) {
    let mut neg_mask = [BlockId(0); SLICE_AREA];
    let mut pos_mask = [BlockId(0); SLICE_AREA];
    let mut active_x = 0_u32;
    let mut active_y = 0_u32;
    let mut active_z = 0_u32;
    let start_verts = out.vertices.len();
    let mut reserved_bulk = false;

    // 1. ±Z（u = X, v = Y, u 步长为 1）：顺便采集三轴非空切片位图供 ±Y / ±X 跳过空层。
    for z in 0..CHUNK_EDGE_USIZE {
        let mut neg_bits = [0_u32; CHUNK_EDGE_USIZE];
        let mut pos_bits = [0_u32; CHUNK_EDGE_USIZE];
        let mut neg_any = 0_u32;
        let mut pos_any = 0_u32;
        let z_base = ORIGIN + z * BLOCK_EDGE2;

        for y in 0..CHUNK_EDGE_USIZE {
            let row_idx = z_base + y * BLOCK_EDGE;
            let prev_row = &blocks[row_idx - BLOCK_EDGE2..row_idx - BLOCK_EDGE2 + CHUNK_EDGE_USIZE];
            let cur_row = &blocks[row_idx..row_idx + CHUNK_EDGE_USIZE];
            let next_row = &blocks[row_idx + BLOCK_EDGE2..row_idx + BLOCK_EDGE2 + CHUNK_EDGE_USIZE];
            let row_off = y * CHUNK_EDGE_USIZE;

            let mut row_occ = 0_u32;
            let mut nb = 0_u32;
            let mut pb = 0_u32;
            for x in 0..CHUNK_EDGE_USIZE {
                let cur = cur_row[x];
                if cur.0 != 0 {
                    let bit = 1_u32 << x;
                    row_occ |= bit;
                    if prev_row[x].0 == 0 {
                        neg_mask[row_off + x] = cur;
                        nb |= bit;
                    }
                    if next_row[x].0 == 0 {
                        pos_mask[row_off + x] = cur;
                        pb |= bit;
                    }
                }
            }
            if row_occ != 0 {
                active_x |= row_occ;
                active_y |= 1_u32 << y;
                active_z |= 1_u32 << z;
                neg_bits[y] = nb;
                pos_bits[y] = pb;
                neg_any |= nb;
                pos_any |= pb;
            }
        }

        let before = out.vertices.len();
        if neg_any != 0 {
            greedy_merge_slice::<FACE_NEG_Z>(&neg_mask, &mut neg_bits, z as f32, out);
        }
        if pos_any != 0 {
            greedy_merge_slice::<FACE_POS_Z>(&pos_mask, &mut pos_bits, (z + 1) as f32, out);
        }
        if !reserved_bulk {
            let emitted_verts = out.vertices.len() - before;
            if emitted_verts >= 512 {
                if z == 0 {
                    out.vertices.reserve(emitted_verts * 4);
                    out.indices.reserve((emitted_verts / 4) * 6 * 4);
                } else {
                    let remaining_z = CHUNK_EDGE_USIZE - z - 1;
                    let est_verts = emitted_verts * (remaining_z + 2 * CHUNK_EDGE_USIZE);
                    out.vertices.reserve_exact(est_verts);
                    out.indices.reserve_exact((est_verts / 4) * 6);
                    reserved_bulk = true;
                }
            }
        }
    }

    if active_z == 0 {
        return;
    }

    if !reserved_bulk {
        let z_verts = out.vertices.len() - start_verts;
        if z_verts > 0 {
            out.vertices.reserve(z_verts * 2);
            out.indices.reserve((z_verts / 2) * 6);
        }
    }

    // 2. ±Y（u = X, v = Z, u 步长为 1）：仅扫描存在非空方块的 (y, z) 行。
    let mut ym = active_y;
    while ym != 0 {
        let y = ym.trailing_zeros() as usize;
        ym &= ym - 1;

        let mut neg_bits = [0_u32; CHUNK_EDGE_USIZE];
        let mut pos_bits = [0_u32; CHUNK_EDGE_USIZE];
        let mut neg_any = 0_u32;
        let mut pos_any = 0_u32;
        let y_base = ORIGIN + y * BLOCK_EDGE;

        let mut zm = active_z;
        while zm != 0 {
            let z = zm.trailing_zeros() as usize;
            zm &= zm - 1;

            let row_idx = y_base + z * BLOCK_EDGE2;
            let prev_row = &blocks[row_idx - BLOCK_EDGE..row_idx - BLOCK_EDGE + CHUNK_EDGE_USIZE];
            let cur_row = &blocks[row_idx..row_idx + CHUNK_EDGE_USIZE];
            let next_row = &blocks[row_idx + BLOCK_EDGE..row_idx + BLOCK_EDGE + CHUNK_EDGE_USIZE];
            let row_off = z * CHUNK_EDGE_USIZE;

            let mut nb = 0_u32;
            let mut pb = 0_u32;
            for x in 0..CHUNK_EDGE_USIZE {
                let cur = cur_row[x];
                if cur.0 != 0 {
                    let bit = 1_u32 << x;
                    if prev_row[x].0 == 0 {
                        neg_mask[row_off + x] = cur;
                        nb |= bit;
                    }
                    if next_row[x].0 == 0 {
                        pos_mask[row_off + x] = cur;
                        pb |= bit;
                    }
                }
            }
            neg_bits[z] = nb;
            pos_bits[z] = pb;
            neg_any |= nb;
            pos_any |= pb;
        }

        if neg_any != 0 {
            greedy_merge_slice::<FACE_NEG_Y>(&neg_mask, &mut neg_bits, y as f32, out);
        }
        if pos_any != 0 {
            greedy_merge_slice::<FACE_POS_Y>(&pos_mask, &mut pos_bits, (y + 1) as f32, out);
        }
    }

    // 3. ±X（u = Y, v = Z）：仅扫描 active_x × active_z × active_y。
    let mut xm = active_x;
    while xm != 0 {
        let x = xm.trailing_zeros() as usize;
        xm &= xm - 1;

        let mut neg_bits = [0_u32; CHUNK_EDGE_USIZE];
        let mut pos_bits = [0_u32; CHUNK_EDGE_USIZE];
        let mut neg_any = 0_u32;
        let mut pos_any = 0_u32;
        let x_base = ORIGIN + x;

        let mut zm = active_z;
        while zm != 0 {
            let z = zm.trailing_zeros() as usize;
            zm &= zm - 1;

            let z_off = x_base + z * BLOCK_EDGE2;
            let row_off = z * CHUNK_EDGE_USIZE;
            let mut nb = 0_u32;
            let mut pb = 0_u32;

            let mut row_ym = active_y;
            while row_ym != 0 {
                let y = row_ym.trailing_zeros() as usize;
                row_ym &= row_ym - 1;

                let idx = z_off + y * BLOCK_EDGE;
                let cur = blocks[idx];
                if cur.0 != 0 {
                    let bit = 1_u32 << y;
                    if blocks[idx - 1].0 == 0 {
                        neg_mask[row_off + y] = cur;
                        nb |= bit;
                    }
                    if blocks[idx + 1].0 == 0 {
                        pos_mask[row_off + y] = cur;
                        pb |= bit;
                    }
                }
            }
            neg_bits[z] = nb;
            pos_bits[z] = pb;
            neg_any |= nb;
            pos_any |= pb;
        }

        if neg_any != 0 {
            greedy_merge_slice::<FACE_NEG_X>(&neg_mask, &mut neg_bits, x as f32, out);
        }
        if pos_any != 0 {
            greedy_merge_slice::<FACE_POS_X>(&pos_mask, &mut pos_bits, (x + 1) as f32, out);
        }
    }
}

fn greedy_merge_slice<const FACE: u8>(
    mask: &[BlockId; SLICE_AREA],
    bits: &mut [u32; CHUNK_EDGE_USIZE],
    d_plane: f32,
    out: &mut SurfaceGeometry,
) {
    if out.vertices.is_empty() {
        out.vertices.reserve(256);
        out.indices.reserve(384);
    }

    for v in 0..CHUNK_EDGE_USIZE {
        let mut row_bits = bits[v];
        while row_bits != 0 {
            let u = row_bits.trailing_zeros() as usize;
            let row_off = v * CHUNK_EDGE_USIZE;
            let block = mask[row_off + u];
            let max_w = (row_bits >> u).trailing_ones() as usize;
            let mut w = 1_usize;
            while w < max_w && mask[row_off + u + w] == block {
                w += 1;
            }
            let span_mask = if w == CHUNK_EDGE_USIZE {
                u32::MAX
            } else {
                ((1_u32 << w) - 1) << u
            };
            row_bits &= !span_mask;

            let mut h = 1_usize;
            while v + h < CHUNK_EDGE_USIZE {
                let next_bits = &mut bits[v + h];
                if (*next_bits & span_mask) != span_mask {
                    break;
                }
                let next_off = (v + h) * CHUNK_EDGE_USIZE + u;
                if w == 1 {
                    if mask[next_off] != block {
                        break;
                    }
                } else if !mask[next_off..next_off + w].iter().all(|&b| b == block) {
                    break;
                }
                *next_bits &= !span_mask;
                h += 1;
            }

            emit_quad::<FACE>(d_plane, u, v, w, h, block, out);
        }
    }
}

#[inline(always)]
fn emit_quad<const FACE: u8>(
    d_plane: f32,
    u: usize,
    v: usize,
    w: usize,
    h: usize,
    block: BlockId,
    out: &mut SurfaceGeometry,
) {
    let spec = const { face_spec(FACE) };
    let u0 = u as f32;
    let u1 = (u + w) as f32;
    let v0 = v as f32;
    let v1 = (v + h) as f32;

    let (p0, p1, p2, p3) = match spec.d_axis {
        0 => (
            [d_plane, u0, v0],
            [d_plane, u1, v0],
            [d_plane, u1, v1],
            [d_plane, u0, v1],
        ),
        1 => (
            [u0, d_plane, v0],
            [u1, d_plane, v0],
            [u1, d_plane, v1],
            [u0, d_plane, v1],
        ),
        _ => (
            [u0, v0, d_plane],
            [u1, v0, d_plane],
            [u1, v1, d_plane],
            [u0, v1, d_plane],
        ),
    };

    let materials = [
        encode_block_material(block),
        NaturalId(0),
        NaturalId(0),
        NaturalId(0),
    ];
    let weights = [1.0, 0.0, 0.0, 0.0];
    let base = u32::try_from(out.vertices.len()).expect("单 Chunk 顶点数不超过 u32 上限");
    out.vertices.extend_from_slice(&[
        SurfaceVertex {
            position: p0,
            normal: spec.normal,
            materials,
            weights,
            light: DEFAULT_VERTEX_LIGHT,
        },
        SurfaceVertex {
            position: p1,
            normal: spec.normal,
            materials,
            weights,
            light: DEFAULT_VERTEX_LIGHT,
        },
        SurfaceVertex {
            position: p2,
            normal: spec.normal,
            materials,
            weights,
            light: DEFAULT_VERTEX_LIGHT,
        },
        SurfaceVertex {
            position: p3,
            normal: spec.normal,
            materials,
            weights,
            light: DEFAULT_VERTEX_LIGHT,
        },
    ]);
    let inds = if spec.flip_winding {
        [base, base + 3, base + 2, base, base + 2, base + 1]
    } else {
        [base, base + 1, base + 2, base, base + 2, base + 3]
    };
    out.indices.extend_from_slice(&inds);
}

#[cfg(test)]
mod tests {
    use voxel::{ChunkData, VoxelSample};

    use super::*;
    use crate::{ChunkNeighborhood, SurfaceScratch, extract_surface};

    #[test]
    fn material_flag_round_trips_block_and_distinguishes_natural() {
        let b = BlockId(42);
        let encoded = encode_block_material(b);
        assert!(is_block_material(encoded));
        assert_eq!(decode_block_material(encoded), Some(b));
        assert!(!is_block_material(NaturalId(1)));
        assert_eq!(decode_block_material(NaturalId(1)), None);
        assert_eq!(decode_block_material(NaturalId(0)), None);
    }

    #[test]
    fn solid_wall_merges_into_six_quads_with_outward_winding() {
        let wall = ChunkData::from_fn(|index| {
            let [x, y, z] = index.coords();
            let block = if (8..16).contains(&x) && (8..16).contains(&y) && z == 16 {
                BlockId(3)
            } else {
                BlockId(0)
            };
            VoxelSample {
                block,
                ..VoxelSample::AIR
            }
        });
        let nb = ChunkNeighborhood::new(&wall);
        let mut scratch = SurfaceScratch::default();
        let mesh = extract_surface(&nb, &mut scratch);

        // 8x8x1 实心砖墙共 6 个外露面（每个面合并为 1 个 quad / 2 个三角），共 12 个三角形、24 个顶点。
        assert_eq!(mesh.triangle_count(), 12);
        assert_eq!(mesh.vertex_count(), 24);

        for tri in mesh.indices.chunks_exact(3) {
            let a = mesh.vertices[tri[0] as usize];
            let b = mesh.vertices[tri[1] as usize];
            let c = mesh.vertices[tri[2] as usize];
            assert_eq!(decode_block_material(a.materials[0]), Some(BlockId(3)));
            assert_eq!(a.weights, [1.0, 0.0, 0.0, 0.0]);
            let ab = [
                b.position[0] - a.position[0],
                b.position[1] - a.position[1],
                b.position[2] - a.position[2],
            ];
            let ac = [
                c.position[0] - a.position[0],
                c.position[1] - a.position[1],
                c.position[2] - a.position[2],
            ];
            let cross = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ];
            let dot = cross[0] * a.normal[0] + cross[1] * a.normal[1] + cross[2] * a.normal[2];
            assert!(dot > 0.0, "绕序必须与外向法线一致");
        }
    }

    #[test]
    fn cross_chunk_adjacent_blocks_cull_shared_faces() {
        let left = ChunkData::from_fn(|index| {
            let [x, y, z] = index.coords();
            let block = if x == 31 && y == 10 && z == 10 {
                BlockId(1)
            } else {
                BlockId(0)
            };
            VoxelSample {
                block,
                ..VoxelSample::AIR
            }
        });
        let right = ChunkData::from_fn(|index| {
            let [x, y, z] = index.coords();
            let block = if x == 0 && y == 10 && z == 10 {
                BlockId(2)
            } else {
                BlockId(0)
            };
            VoxelSample {
                block,
                ..VoxelSample::AIR
            }
        });
        let mut scratch = SurfaceScratch::default();
        let left_mesh = extract_surface(
            &ChunkNeighborhood::new(&left).with_neighbor(1, 0, 0, &right),
            &mut scratch,
        );
        let right_mesh = extract_surface(
            &ChunkNeighborhood::new(&right).with_neighbor(-1, 0, 0, &left),
            &mut scratch,
        );

        // 两个相邻砖块各自只有 5 个外露面（共享的 x=32 / x=0 贴合面均被剔除）。
        assert_eq!(left_mesh.triangle_count(), 10);
        assert_eq!(right_mesh.triangle_count(), 10);
        assert!(left_mesh.vertices.iter().all(|v| v.normal[0] <= 0.0));
        assert!(right_mesh.vertices.iter().all(|v| v.normal[0] >= 0.0));
    }
}
