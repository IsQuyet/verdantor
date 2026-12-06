use voxel::{
    BRICK_EDGE, BRICK_VOLUME, BlockId, BrickIndex, BrickView, BrickVoxel, CHUNK_EDGE_USIZE,
    ChunkData, ColumnKind, NaturalId, NaturalSample, VoxelSample,
};

pub const HALO: usize = 2;
pub const FIELD_EDGE: usize = CHUNK_EDGE_USIZE + 2 * HALO;
pub const FIELD_EDGE2: usize = FIELD_EDGE * FIELD_EDGE;
pub const FIELD_VOLUME: usize = FIELD_EDGE * FIELD_EDGE * FIELD_EDGE;

pub const BLOCK_HALO: usize = 1;
pub const BLOCK_EDGE: usize = CHUNK_EDGE_USIZE + 2 * BLOCK_HALO;
pub const BLOCK_EDGE2: usize = BLOCK_EDGE * BLOCK_EDGE;
pub const BLOCK_VOLUME: usize = BLOCK_EDGE * BLOCK_EDGE * BLOCK_EDGE;

const BRICK_EDGE_USIZE: usize = BRICK_EDGE as usize;
const OFFSETS: [i8; 3] = [-1, 0, 1];
static EMPTY_BLOCK_CHUNK: ChunkData = ChunkData::uniform(VoxelSample::AIR);

/// 轻量 3×3×3 邻域视图（零堆分配），中心槽位固定非空，缺失邻块按默认均匀体素处理。
#[derive(Debug, Clone, Copy)]
pub struct ChunkNeighborhood<'a> {
    chunks: [Option<&'a ChunkData>; 27],
    missing_default: NaturalSample,
}

impl<'a> ChunkNeighborhood<'a> {
    pub const CENTER_SLOT: usize = 13;

    #[must_use]
    pub const fn new(center: &'a ChunkData) -> Self {
        let mut chunks = [None; 27];
        chunks[Self::CENTER_SLOT] = Some(center);
        Self {
            chunks,
            missing_default: NaturalSample::AIR,
        }
    }

    #[must_use]
    pub const fn from_grid(chunks: [Option<&'a ChunkData>; 27]) -> Option<Self> {
        if chunks[Self::CENTER_SLOT].is_none() {
            return None;
        }
        Some(Self {
            chunks,
            missing_default: NaturalSample::AIR,
        })
    }

    #[must_use]
    pub const fn with_missing_default(mut self, sample: NaturalSample) -> Self {
        self.missing_default = sample;
        self
    }

    #[must_use]
    pub const fn with_neighbor(mut self, dx: i8, dy: i8, dz: i8, chunk: &'a ChunkData) -> Self {
        self.chunks[slot_index(dx, dy, dz)] = Some(chunk);
        self
    }

    pub fn set_neighbor(&mut self, dx: i8, dy: i8, dz: i8, chunk: &'a ChunkData) {
        self.chunks[slot_index(dx, dy, dz)] = Some(chunk);
    }

    #[must_use]
    pub const fn center(&self) -> &'a ChunkData {
        self.chunks[Self::CENTER_SLOT].expect("中心 Chunk 槽位在构造时保证非空")
    }

    #[must_use]
    pub const fn neighbor(&self, dx: i8, dy: i8, dz: i8) -> Option<&'a ChunkData> {
        self.chunks[slot_index(dx, dy, dz)]
    }

    #[must_use]
    pub(crate) fn all_uniform_same_side(&self) -> bool {
        let mut has_inside = false;
        let mut has_outside = false;
        for chunk_opt in self.chunks {
            let sample = match chunk_opt {
                None => self.missing_default,
                Some(chunk) => match chunk.uniform_value() {
                    Some(v) => v.natural,
                    None => return false,
                },
            };
            if sample.is_inside() {
                has_inside = true;
            } else {
                has_outside = true;
            }
            if has_inside && has_outside {
                return false;
            }
        }
        true
    }

    /// 将 36³ 自然边带高速解包到连续密度与材料数组中，返回边带内是否同时存在等值面两侧。
    pub(crate) fn decode_halo(&self, densities: &mut [u8], materials: &mut [NaturalId]) -> bool {
        debug_assert_eq!(densities.len(), FIELD_VOLUME);
        debug_assert_eq!(materials.len(), FIELD_VOLUME);

        if self.all_uniform_same_side() {
            return false;
        }

        let mut brick_buf = [NaturalSample::AIR; BRICK_VOLUME];
        let mut or_acc = 0_u8;
        let mut and_acc = u8::MAX;

        for dz in OFFSETS {
            let zp = axis_plan(dz);
            for dy in OFFSETS {
                let yp = axis_plan(dy);
                for dx in OFFSETS {
                    let xp = axis_plan(dx);
                    let chunk_opt = self.chunks[slot_index(dx, dy, dz)];
                    let uniform = match chunk_opt {
                        None => Some(self.missing_default),
                        Some(chunk) => chunk.uniform_value().map(|v| v.natural),
                    };
                    if let Some(sample) = uniform {
                        fill_box(
                            sample,
                            xp.dst_origin..xp.dst_origin + xp.chunk_span(),
                            yp.dst_origin..yp.dst_origin + yp.chunk_span(),
                            zp.dst_origin..zp.dst_origin + zp.chunk_span(),
                            densities,
                            materials,
                            &mut or_acc,
                            &mut and_acc,
                        );
                        continue;
                    }
                    let chunk = chunk_opt.expect("Uniform 分支已处理 None");
                    for bz in zp.brick_start..zp.brick_end {
                        let bz_dst =
                            zp.dst_origin + usize::from(bz - zp.brick_start) * BRICK_EDGE_USIZE;
                        for by in yp.brick_start..yp.brick_end {
                            let by_dst =
                                yp.dst_origin + usize::from(by - yp.brick_start) * BRICK_EDGE_USIZE;
                            for bx in xp.brick_start..xp.brick_end {
                                let bx_dst = xp.dst_origin
                                    + usize::from(bx - xp.brick_start) * BRICK_EDGE_USIZE;
                                let brick = BrickIndex::from_coords(bx, by, bz)
                                    .expect("Brick 坐标位于 0..4 合法范围内");
                                match chunk.natural_brick(brick) {
                                    BrickView::Uniform(sample) => {
                                        fill_box(
                                            sample,
                                            bx_dst..bx_dst + xp.src_len,
                                            by_dst..by_dst + yp.src_len,
                                            bz_dst..bz_dst + zp.src_len,
                                            densities,
                                            materials,
                                            &mut or_acc,
                                            &mut and_acc,
                                        );
                                    }
                                    BrickView::Mixed(mixed) => {
                                        mixed.decode_into(&mut brick_buf);
                                        for lz in 0..zp.src_len {
                                            let sz = zp.src_start + lz;
                                            let fz = bz_dst + lz;
                                            for ly in 0..yp.src_len {
                                                let sy = yp.src_start + ly;
                                                let fy = by_dst + ly;
                                                let src = xp.src_start
                                                    + BRICK_EDGE_USIZE
                                                        * (sy + BRICK_EDGE_USIZE * sz);
                                                let dst =
                                                    bx_dst + FIELD_EDGE * (fy + FIELD_EDGE * fz);
                                                for lx in 0..xp.src_len {
                                                    let sample = brick_buf[src + lx];
                                                    let density = sample.density();
                                                    or_acc |= density;
                                                    and_acc &= density;
                                                    densities[dst + lx] = density;
                                                    materials[dst + lx] = sample.material();
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let has_inside = (and_acc & 0x80) == 0;
        let has_outside = (or_acc & 0x80) != 0;
        has_inside && has_outside
    }

    #[inline]
    #[must_use]
    pub fn center_has_potential_blocks(&self) -> bool {
        !self
            .center()
            .shares_column(&EMPTY_BLOCK_CHUNK, ColumnKind::Block)
    }

    #[inline]
    #[must_use]
    pub fn any_potential_blocks(&self) -> bool {
        self.chunks.iter().any(|chunk_opt| {
            chunk_opt.is_some_and(|c| !c.shares_column(&EMPTY_BLOCK_CHUNK, ColumnKind::Block))
        })
    }

    /// 将中心 `32³` 与 1 格邻域 `BlockId` 一次解包到 `34³` 连续数组，返回 `(中心非空, 边带非空)`。
    pub(crate) fn decode_block_halo(&self, blocks: &mut [BlockId]) -> (bool, bool) {
        debug_assert_eq!(blocks.len(), BLOCK_VOLUME);
        if !self.any_potential_blocks() {
            return (false, false);
        }

        blocks.fill(BlockId(0));
        let mut brick_buf = [BlockId(0); BRICK_VOLUME];
        let mut center_has_blocks = false;
        let mut halo_has_blocks = false;

        for dz in OFFSETS {
            let zp = block_axis_plan(dz);
            for dy in OFFSETS {
                let yp = block_axis_plan(dy);
                for dx in OFFSETS {
                    let Some(chunk) = self.chunks[slot_index(dx, dy, dz)] else {
                        continue;
                    };
                    if chunk.shares_column(&EMPTY_BLOCK_CHUNK, ColumnKind::Block) {
                        continue;
                    }
                    let xp = block_axis_plan(dx);
                    let is_center = dx == 0 && dy == 0 && dz == 0;
                    if let Some(uniform) = chunk.uniform_value() {
                        if uniform.block.0 != 0 {
                            fill_block_box(
                                uniform.block,
                                xp.dst_origin..xp.dst_origin + xp.chunk_span(),
                                yp.dst_origin..yp.dst_origin + yp.chunk_span(),
                                zp.dst_origin..zp.dst_origin + zp.chunk_span(),
                                blocks,
                            );
                            halo_has_blocks = true;
                            center_has_blocks |= is_center;
                        }
                        continue;
                    }

                    let fixed_axes = u8::from(dx != 0) + u8::from(dy != 0) + u8::from(dz != 0);
                    for bz in zp.brick_start..zp.brick_end {
                        let bz_dst =
                            zp.dst_origin + usize::from(bz - zp.brick_start) * BRICK_EDGE_USIZE;
                        for by in yp.brick_start..yp.brick_end {
                            let by_dst =
                                yp.dst_origin + usize::from(by - yp.brick_start) * BRICK_EDGE_USIZE;
                            for bx in xp.brick_start..xp.brick_end {
                                let bx_dst = xp.dst_origin
                                    + usize::from(bx - xp.brick_start) * BRICK_EDGE_USIZE;
                                let brick = BrickIndex::from_coords(bx, by, bz)
                                    .expect("Brick 坐标位于 0..4 合法范围内");
                                match chunk.block_brick(brick) {
                                    BrickView::Uniform(block) => {
                                        if block.0 != 0 {
                                            fill_block_box(
                                                block,
                                                bx_dst..bx_dst + xp.src_len,
                                                by_dst..by_dst + yp.src_len,
                                                bz_dst..bz_dst + zp.src_len,
                                                blocks,
                                            );
                                            halo_has_blocks = true;
                                            center_has_blocks |= is_center;
                                        }
                                    }
                                    BrickView::Mixed(mixed) => {
                                        if !brick_slice_may_have_blocks(
                                            &mixed.mask(),
                                            dx,
                                            dy,
                                            dz,
                                            &xp,
                                            &yp,
                                            &zp,
                                        ) {
                                            continue;
                                        }
                                        if fixed_axes >= 2 {
                                            for lz in 0..zp.src_len {
                                                let sz = (zp.src_start + lz) as u8;
                                                let fz = bz_dst + lz;
                                                for ly in 0..yp.src_len {
                                                    let sy = (yp.src_start + ly) as u8;
                                                    let fy = by_dst + ly;
                                                    let dst = bx_dst
                                                        + BLOCK_EDGE * (fy + BLOCK_EDGE * fz);
                                                    for lx in 0..xp.src_len {
                                                        let sx = (xp.src_start + lx) as u8;
                                                        let bv = BrickVoxel::from_coords(
                                                            sx, sy, sz,
                                                        )
                                                        .expect("Brick 内坐标位于 0..8 合法范围内");
                                                        let block = mixed.get(bv);
                                                        if block.0 != 0 {
                                                            blocks[dst + lx] = block;
                                                            halo_has_blocks = true;
                                                        }
                                                    }
                                                }
                                            }
                                            continue;
                                        }

                                        mixed.decode_into(&mut brick_buf);
                                        if xp.src_len == BRICK_EDGE_USIZE {
                                            for lz in 0..zp.src_len {
                                                let sz = zp.src_start + lz;
                                                let fz = bz_dst + lz;
                                                for ly in 0..yp.src_len {
                                                    let sy = yp.src_start + ly;
                                                    let fy = by_dst + ly;
                                                    let src = BRICK_EDGE_USIZE
                                                        * (sy + BRICK_EDGE_USIZE * sz);
                                                    let dst = bx_dst
                                                        + BLOCK_EDGE * (fy + BLOCK_EDGE * fz);
                                                    blocks[dst..dst + BRICK_EDGE_USIZE]
                                                        .copy_from_slice(
                                                            &brick_buf[src..src + BRICK_EDGE_USIZE],
                                                        );
                                                }
                                            }
                                            halo_has_blocks = true;
                                            center_has_blocks |= is_center;
                                        } else {
                                            for lz in 0..zp.src_len {
                                                let sz = zp.src_start + lz;
                                                let fz = bz_dst + lz;
                                                for ly in 0..yp.src_len {
                                                    let sy = yp.src_start + ly;
                                                    let fy = by_dst + ly;
                                                    let src = xp.src_start
                                                        + BRICK_EDGE_USIZE
                                                            * (sy + BRICK_EDGE_USIZE * sz);
                                                    let dst = bx_dst
                                                        + BLOCK_EDGE * (fy + BLOCK_EDGE * fz);
                                                    let block = brick_buf[src];
                                                    blocks[dst] = block;
                                                    if block.0 != 0 {
                                                        halo_has_blocks = true;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        (center_has_blocks, halo_has_blocks)
    }
}

const fn slot_index(dx: i8, dy: i8, dz: i8) -> usize {
    assert!(dx >= -1 && dx <= 1 && dy >= -1 && dy <= 1 && dz >= -1 && dz <= 1);
    (dx + 1) as usize + 3 * (dy + 1) as usize + 9 * (dz + 1) as usize
}

#[derive(Clone, Copy)]
struct AxisPlan {
    brick_start: u8,
    brick_end: u8,
    dst_origin: usize,
    src_start: usize,
    src_len: usize,
}

impl AxisPlan {
    const fn chunk_span(self) -> usize {
        (self.brick_end - self.brick_start) as usize * self.src_len
    }
}

const fn axis_plan(d: i8) -> AxisPlan {
    match d {
        -1 => AxisPlan {
            brick_start: 3,
            brick_end: 4,
            dst_origin: 0,
            src_start: 6,
            src_len: 2,
        },
        0 => AxisPlan {
            brick_start: 0,
            brick_end: 4,
            dst_origin: HALO,
            src_start: 0,
            src_len: BRICK_EDGE_USIZE,
        },
        1 => AxisPlan {
            brick_start: 0,
            brick_end: 1,
            dst_origin: HALO + CHUNK_EDGE_USIZE,
            src_start: 0,
            src_len: 2,
        },
        _ => unreachable!(),
    }
}

const fn block_axis_plan(d: i8) -> AxisPlan {
    match d {
        -1 => AxisPlan {
            brick_start: 3,
            brick_end: 4,
            dst_origin: 0,
            src_start: 7,
            src_len: 1,
        },
        0 => AxisPlan {
            brick_start: 0,
            brick_end: 4,
            dst_origin: BLOCK_HALO,
            src_start: 0,
            src_len: BRICK_EDGE_USIZE,
        },
        1 => AxisPlan {
            brick_start: 0,
            brick_end: 1,
            dst_origin: BLOCK_HALO + CHUNK_EDGE_USIZE,
            src_start: 0,
            src_len: 1,
        },
        _ => unreachable!(),
    }
}

#[inline]
fn brick_slice_may_have_blocks(
    mask: &voxel::ColumnMask,
    dx: i8,
    dy: i8,
    dz: i8,
    xp: &AxisPlan,
    yp: &AxisPlan,
    zp: &AxisPlan,
) -> bool {
    if mask.is_empty() {
        return false;
    }
    if dx == 0 && dy == 0 && dz == 0 {
        return true;
    }
    let words = mask.words();
    let xy_mask = if dx != 0 && dy != 0 {
        1_u64 << (xp.src_start + 8 * yp.src_start)
    } else if dx != 0 {
        0x0101_0101_0101_0101_u64 << xp.src_start
    } else if dy != 0 {
        0xFF_u64 << (8 * yp.src_start)
    } else {
        u64::MAX
    };
    if dz != 0 {
        (words[zp.src_start] & xy_mask) != 0
    } else {
        words.iter().any(|&w| (w & xy_mask) != 0)
    }
}

fn fill_block_box(
    block: BlockId,
    x_range: std::ops::Range<usize>,
    y_range: std::ops::Range<usize>,
    z_range: std::ops::Range<usize>,
    blocks: &mut [BlockId],
) {
    let x_len = x_range.len();
    for fz in z_range {
        let z_off = fz * BLOCK_EDGE2;
        for fy in y_range.clone() {
            let dst = x_range.start + BLOCK_EDGE * fy + z_off;
            blocks[dst..dst + x_len].fill(block);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "边带均匀块填充内部辅助，直接传输出切片与累加器避免额外结构体开销"
)]
fn fill_box(
    sample: NaturalSample,
    x_range: std::ops::Range<usize>,
    y_range: std::ops::Range<usize>,
    z_range: std::ops::Range<usize>,
    densities: &mut [u8],
    materials: &mut [NaturalId],
    or_acc: &mut u8,
    and_acc: &mut u8,
) {
    let d = sample.density();
    let m = sample.material();
    *or_acc |= d;
    *and_acc &= d;
    let x_len = x_range.len();
    for fz in z_range {
        let z_off = fz * FIELD_EDGE2;
        for fy in y_range.clone() {
            let dst = x_range.start + FIELD_EDGE * fy + z_off;
            densities[dst..dst + x_len].fill(d);
            materials[dst..dst + x_len].fill(m);
        }
    }
}
