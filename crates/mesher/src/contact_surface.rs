use std::mem;

use voxel::{BlockId, NaturalId};

use crate::neighborhood::{BLOCK_EDGE, BLOCK_EDGE2, BLOCK_VOLUME};
use crate::surface_nets::{INVALID_VERTEX, SurfaceGeometry, SurfaceVertex, has_triangle_area};

const MAX_POLYGON_VERTICES: usize = 10;

#[derive(Debug, Clone, Copy)]
pub(crate) struct SolidBox {
    pub(crate) min: [f64; 3],
    pub(crate) max: [f64; 3],
}

impl SolidBox {
    const ZERO: Self = Self {
        min: [0.0; 3],
        max: [0.0; 3],
    };

    #[inline]
    fn contains_point(self, p: [f64; 3]) -> bool {
        self.min[0] <= p[0]
            && p[0] <= self.max[0]
            && self.min[1] <= p[1]
            && p[1] <= self.max[1]
            && self.min[2] <= p[2]
            && p[2] <= self.max[2]
    }

    #[inline]
    fn contains_triangle(self, tri: ClipTriangle) -> bool {
        self.contains_point(tri[0].position)
            && self.contains_point(tri[1].position)
            && self.contains_point(tri[2].position)
    }

    #[inline]
    fn overlaps_triangle_aabb(self, tri: ClipTriangle) -> bool {
        for axis in 0..3 {
            let t_min = tri[0].position[axis]
                .min(tri[1].position[axis])
                .min(tri[2].position[axis]);
            let t_max = tri[0].position[axis]
                .max(tri[1].position[axis])
                .max(tri[2].position[axis]);
            if self.max[axis] < t_min || self.min[axis] > t_max {
                return false;
            }
        }
        true
    }

    #[inline]
    fn planes(self) -> [Plane; 6] {
        [
            Plane {
                axis: 0,
                coordinate: self.min[0],
                positive: true,
            },
            Plane {
                axis: 0,
                coordinate: self.max[0],
                positive: false,
            },
            Plane {
                axis: 1,
                coordinate: self.min[1],
                positive: true,
            },
            Plane {
                axis: 1,
                coordinate: self.max[1],
                positive: false,
            },
            Plane {
                axis: 2,
                coordinate: self.min[2],
                positive: true,
            },
            Plane {
                axis: 2,
                coordinate: self.max[2],
                positive: false,
            },
        ]
    }

    fn intersects_area(self, tri: ClipTriangle, work: &mut ClipWork) -> bool {
        work.a.set_triangle(tri);
        for plane in self.planes() {
            match work.a.classify(plane) {
                PlaneRelation::AllOutsideOrCoplanar => return false,
                PlaneRelation::AllInside => continue,
                PlaneRelation::Straddles => {
                    work.a.clip_inside_into(plane, &mut work.b);
                    mem::swap(&mut work.a, &mut work.b);
                    if !work.a.has_area() {
                        return false;
                    }
                }
            }
        }
        work.a.has_area()
    }

    fn subtract_known_overlapping(
        self,
        tri: ClipTriangle,
        work: &mut ClipWork,
        mut emit: impl FnMut(ClipTriangle),
    ) {
        work.a.set_triangle(tri);
        for plane in self.planes() {
            match work.a.classify(plane) {
                PlaneRelation::AllOutsideOrCoplanar => {
                    work.a.for_each_triangle(&mut emit);
                    return;
                }
                PlaneRelation::AllInside => continue,
                PlaneRelation::Straddles => {
                    work.a.split_into(plane, &mut work.c, &mut work.b);
                    work.c.for_each_triangle(&mut emit);
                    mem::swap(&mut work.a, &mut work.b);
                    if !work.a.has_area() {
                        return;
                    }
                }
            }
        }
    }
}

struct ClipWork {
    a: Polygon,
    b: Polygon,
    c: Polygon,
}

impl ClipWork {
    fn new() -> Self {
        Self {
            a: Polygon::empty(),
            b: Polygon::empty(),
            c: Polygon::empty(),
        }
    }
}

#[derive(Clone, Copy)]
enum PlaneRelation {
    AllOutsideOrCoplanar,
    AllInside,
    Straddles,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ClipPoint {
    position: [f64; 3],
    bary: [f64; 3],
    original: Option<u32>,
}

impl ClipPoint {
    const ZERO: Self = Self {
        position: [0.0; 3],
        bary: [0.0; 3],
        original: None,
    };
}

pub(crate) type ClipTriangle = [ClipPoint; 3];

#[derive(Clone, Copy)]
struct Plane {
    axis: usize,
    coordinate: f64,
    positive: bool,
}

impl Plane {
    #[inline]
    fn signed_distance(self, point: ClipPoint) -> f64 {
        let d = point.position[self.axis] - self.coordinate;
        if self.positive { d } else { -d }
    }

    #[expect(
        clippy::float_cmp,
        reason = "闭体精确端点和恒定坐标必须原样保留，epsilon 会移动交线或破坏共边逐位一致"
    )]
    fn intersection(self, mut a: ClipPoint, mut b: ClipPoint) -> ClipPoint {
        if a.position[self.axis] > b.position[self.axis] {
            mem::swap(&mut a, &mut b);
        }
        if a.position[self.axis] == self.coordinate {
            return a;
        }
        if b.position[self.axis] == self.coordinate {
            return b;
        }
        let t = (self.coordinate - a.position[self.axis])
            / (b.position[self.axis] - a.position[self.axis]);
        let lerp = |u: f64, v: f64| if u == v { u } else { u + t * (v - u) };
        let mut position = [
            lerp(a.position[0], b.position[0]),
            lerp(a.position[1], b.position[1]),
            lerp(a.position[2], b.position[2]),
        ];
        position[self.axis] = self.coordinate;
        let bary = [
            lerp(a.bary[0], b.bary[0]),
            lerp(a.bary[1], b.bary[1]),
            lerp(a.bary[2], b.bary[2]),
        ];
        ClipPoint {
            position,
            bary,
            original: None,
        }
    }
}

struct Polygon {
    points: [ClipPoint; MAX_POLYGON_VERTICES],
    len: usize,
}

impl Polygon {
    #[inline]
    fn empty() -> Self {
        Self {
            points: [ClipPoint::ZERO; MAX_POLYGON_VERTICES],
            len: 0,
        }
    }

    #[inline]
    fn set_triangle(&mut self, tri: ClipTriangle) {
        self.points[..3].copy_from_slice(&tri);
        self.len = 3;
    }

    #[inline]
    fn classify(&self, plane: Plane) -> PlaneRelation {
        let mut has_neg = false;
        let mut has_pos = false;
        for &p in &self.points[..self.len] {
            let d = plane.signed_distance(p);
            has_neg |= d < 0.0;
            has_pos |= d > 0.0;
        }
        if !has_pos {
            PlaneRelation::AllOutsideOrCoplanar
        } else if !has_neg {
            PlaneRelation::AllInside
        } else {
            PlaneRelation::Straddles
        }
    }

    #[expect(
        clippy::float_cmp,
        reason = "只合并完全相同的相邻端点，避免吞掉合法微小面积薄片"
    )]
    #[inline]
    fn append(&mut self, point: ClipPoint) {
        if self.len < MAX_POLYGON_VERTICES
            && (self.len == 0 || self.points[self.len - 1].position != point.position)
        {
            self.points[self.len] = point;
            self.len += 1;
        }
    }

    #[expect(clippy::float_cmp, reason = "仅移除首尾精确重合端点，不引入容差偏差")]
    #[inline]
    fn dedup_wrap(&mut self) {
        if self.len > 1 && self.points[0].position == self.points[self.len - 1].position {
            self.len -= 1;
        }
    }

    fn clip_inside_into(&self, plane: Plane, out: &mut Self) {
        out.len = 0;
        if self.len == 0 {
            return;
        }
        let mut prev = self.points[self.len - 1];
        let mut prev_in = plane.signed_distance(prev) >= 0.0;
        for &curr in &self.points[..self.len] {
            let curr_in = plane.signed_distance(curr) >= 0.0;
            if prev_in != curr_in {
                out.append(plane.intersection(prev, curr));
            }
            if curr_in {
                out.append(curr);
            }
            prev = curr;
            prev_in = curr_in;
        }
        out.dedup_wrap();
    }

    fn split_into(&self, plane: Plane, outside: &mut Self, inside: &mut Self) {
        outside.len = 0;
        inside.len = 0;
        if self.len == 0 {
            return;
        }
        let mut prev = self.points[self.len - 1];
        let mut prev_d = plane.signed_distance(prev);
        for &curr in &self.points[..self.len] {
            let curr_d = plane.signed_distance(curr);
            let prev_in = prev_d >= 0.0;
            let curr_in = curr_d >= 0.0;
            if prev_in != curr_in {
                let hit = plane.intersection(prev, curr);
                inside.append(hit);
                outside.append(hit);
            }
            if curr_in {
                inside.append(curr);
            }
            if curr_d <= 0.0 {
                outside.append(curr);
            }
            prev = curr;
            prev_d = curr_d;
        }
        inside.dedup_wrap();
        outside.dedup_wrap();
    }

    #[inline]
    fn has_area(&self) -> bool {
        if self.len < 3 {
            return false;
        }
        let a = self.points[0].position;
        for i in 1..self.len - 1 {
            if has_area_f64(a, self.points[i].position, self.points[i + 1].position) {
                return true;
            }
        }
        false
    }

    #[inline]
    fn for_each_triangle(&self, mut f: impl FnMut(ClipTriangle)) {
        if self.len < 3 {
            return;
        }
        let p0 = self.points[0];
        for i in 1..self.len - 1 {
            let p1 = self.points[i];
            let p2 = self.points[i + 1];
            if has_area_f64(p0.position, p1.position, p2.position) {
                f([p0, p1, p2]);
            }
        }
    }
}

#[inline]
fn has_area_f64(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> bool {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let cx = ab[1] * ac[2] - ab[2] * ac[1];
    let cy = ab[2] * ac[0] - ab[0] * ac[2];
    let cz = ab[0] * ac[1] - ab[1] * ac[0];
    cx * cx + cy * cy + cz * cz > 1e-24
}

/// 单遍快速裁剪自然曲面，移除埋入硬方块闭盒内部或共面重叠的三角形并沿交线插值属性。
#[expect(
    clippy::too_many_arguments,
    reason = "复用 SurfaceScratch 内部多个独立缓冲，避免封装临时状态结构体"
)]
pub(crate) fn clip_contact_surface(
    blocks: &[BlockId; BLOCK_VOLUME],
    out: &mut SurfaceGeometry,
    nat_vertices: &mut Vec<SurfaceVertex>,
    nat_indices: &mut Vec<u32>,
    remap: &mut Vec<u32>,
    boxes: &mut Vec<SolidBox>,
    fragments: &mut Vec<ClipTriangle>,
    next_fragments: &mut Vec<ClipTriangle>,
) {
    if out.indices.is_empty() {
        return;
    }

    mem::swap(&mut out.vertices, nat_vertices);
    mem::swap(&mut out.indices, nat_indices);
    out.vertices.clear();
    out.indices.clear();
    out.vertices.reserve(nat_vertices.len());
    out.indices.reserve(nat_indices.len());

    remap.clear();
    remap.resize(nat_vertices.len(), INVALID_VERTEX);

    let mut stack_boxes = [SolidBox::ZERO; 64];
    let mut work = ClipWork::new();

    for tri_idx in nat_indices.chunks_exact(3) {
        let orig = [tri_idx[0], tri_idx[1], tri_idx[2]];
        let v0 = &nat_vertices[orig[0] as usize];
        let v1 = &nat_vertices[orig[1] as usize];
        let v2 = &nat_vertices[orig[2] as usize];

        let min_p = [
            v0.position[0].min(v1.position[0]).min(v2.position[0]),
            v0.position[1].min(v1.position[1]).min(v2.position[1]),
            v0.position[2].min(v1.position[2]).min(v2.position[2]),
        ];
        let max_p = [
            v0.position[0].max(v1.position[0]).max(v2.position[0]),
            v0.position[1].max(v1.position[1]).max(v2.position[1]),
            v0.position[2].max(v1.position[2]).max(v2.position[2]),
        ];

        #[expect(
            clippy::cast_possible_truncation,
            reason = "SurfaceNets 三角坐标位于有限邻域内，ceil/floor 转 i32 后立即裁剪到 [0, 33]"
        )]
        let (lo_x, hi_x, lo_y, hi_y, lo_z, hi_z) = (
            min_p[0].ceil() as i32,
            max_p[0].floor() as i32 + 1,
            min_p[1].ceil() as i32,
            max_p[1].floor() as i32 + 1,
            min_p[2].ceil() as i32,
            max_p[2].floor() as i32 + 1,
        );
        if hi_x < 0 || lo_x > 33 || hi_y < 0 || lo_y > 33 || hi_z < 0 || lo_z > 33 {
            emit_original_triangle(nat_vertices, orig, remap, out);
            continue;
        }
        let bx0 = lo_x.max(0) as usize;
        let bx1 = hi_x.min(33) as usize;
        let by0 = lo_y.max(0) as usize;
        let by1 = hi_y.min(33) as usize;
        let bz0 = lo_z.max(0) as usize;
        let bz1 = hi_z.min(33) as usize;
        if bx0 > bx1 || by0 > by1 || bz0 > bz1 {
            emit_original_triangle(nat_vertices, orig, remap, out);
            continue;
        }

        let dx = bx1 - bx0 + 1;
        let dy = by1 - by0 + 1;
        let dz = bz1 - bz0 + 1;

        let active_boxes: &[SolidBox] = if dx <= 4 && dy <= 4 && dz <= 4 {
            let mut occ = 0_u64;
            let stride_xy = dx * dy;
            for iz in 0..dz {
                for iy in 0..dy {
                    let row_idx = bx0 + (by0 + iy) * BLOCK_EDGE + (bz0 + iz) * BLOCK_EDGE2;
                    let bit_base = iy * dx + iz * stride_xy;
                    for ix in 0..dx {
                        if blocks[row_idx + ix].0 != 0 {
                            occ |= 1_u64 << (bit_base + ix);
                        }
                    }
                }
            }
            if occ == 0 {
                emit_original_triangle(nat_vertices, orig, remap, out);
                continue;
            }
            let count = merge_occ64(occ, bx0, by0, bz0, dx, dy, dz, &mut stack_boxes);
            &stack_boxes[..count]
        } else {
            boxes.clear();
            collect_merged_runs(blocks, bx0..=bx1, by0..=by1, bz0..=bz1, boxes);
            if boxes.is_empty() {
                emit_original_triangle(nat_vertices, orig, remap, out);
                continue;
            }
            boxes.as_slice()
        };

        let tri = [
            ClipPoint {
                position: v0.position.map(f64::from),
                bary: [1.0, 0.0, 0.0],
                original: Some(orig[0]),
            },
            ClipPoint {
                position: v1.position.map(f64::from),
                bary: [0.0, 1.0, 0.0],
                original: Some(orig[1]),
            },
            ClipPoint {
                position: v2.position.map(f64::from),
                bary: [0.0, 0.0, 1.0],
                original: Some(orig[2]),
            },
        ];

        if active_boxes.len() == 1 {
            let solid = active_boxes[0];
            if solid.contains_triangle(tri) {
                continue;
            }
            if !solid.intersects_area(tri, &mut work) {
                emit_original_triangle(nat_vertices, orig, remap, out);
                continue;
            }
            solid.subtract_known_overlapping(tri, &mut work, |frag| {
                emit_clipped_triangle(nat_vertices, orig, frag, remap, out);
            });
            continue;
        }

        if active_boxes.iter().any(|b| b.contains_triangle(tri)) {
            continue;
        }
        if !active_boxes
            .iter()
            .any(|b| b.intersects_area(tri, &mut work))
        {
            emit_original_triangle(nat_vertices, orig, remap, out);
            continue;
        }

        fragments.clear();
        fragments.push(tri);
        for &solid in active_boxes {
            next_fragments.clear();
            for &frag in fragments.iter() {
                if solid.contains_triangle(frag) {
                    continue;
                }
                if !solid.overlaps_triangle_aabb(frag) || !solid.intersects_area(frag, &mut work) {
                    next_fragments.push(frag);
                } else {
                    solid.subtract_known_overlapping(frag, &mut work, |sub| {
                        next_fragments.push(sub)
                    });
                }
            }
            mem::swap(fragments, next_fragments);
            if fragments.is_empty() {
                break;
            }
        }
        for &frag in fragments.iter() {
            emit_clipped_triangle(nat_vertices, orig, frag, remap, out);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "栈上 u64 占用位图就地贪心合并为最大闭盒"
)]
fn merge_occ64(
    mut occ: u64,
    bx0: usize,
    by0: usize,
    bz0: usize,
    dx: usize,
    dy: usize,
    dz: usize,
    out: &mut [SolidBox; 64],
) -> usize {
    let stride_xy = dx * dy;
    let mut count = 0_usize;
    while occ != 0 {
        let bit = occ.trailing_zeros() as usize;
        let iz = bit / stride_xy;
        let rem = bit % stride_xy;
        let iy = rem / dx;
        let ix = rem % dx;

        let mut w = 1_usize;
        while ix + w < dx && ((occ >> (bit + w)) & 1) != 0 {
            w += 1;
        }
        let row_mask = ((1_u64 << w) - 1) << bit;

        let mut h = 1_usize;
        let mut plane_mask = row_mask;
        while iy + h < dy {
            let next_row = row_mask << (h * dx);
            if (occ & next_row) != next_row {
                break;
            }
            plane_mask |= next_row;
            h += 1;
        }

        let mut d = 1_usize;
        let mut box_mask = plane_mask;
        while iz + d < dz {
            let next_plane = plane_mask << (d * stride_xy);
            if (occ & next_plane) != next_plane {
                break;
            }
            box_mask |= next_plane;
            d += 1;
        }

        occ &= !box_mask;
        let min_x = (bx0 + ix) as i32 - 1;
        let min_y = (by0 + iy) as i32 - 1;
        let min_z = (bz0 + iz) as i32 - 1;
        out[count] = SolidBox {
            min: [f64::from(min_x), f64::from(min_y), f64::from(min_z)],
            max: [
                f64::from(min_x + w as i32),
                f64::from(min_y + h as i32),
                f64::from(min_z + d as i32),
            ],
        };
        count += 1;
    }
    count
}

fn collect_merged_runs(
    blocks: &[BlockId; BLOCK_VOLUME],
    rx: std::ops::RangeInclusive<usize>,
    ry: std::ops::RangeInclusive<usize>,
    rz: std::ops::RangeInclusive<usize>,
    out: &mut Vec<SolidBox>,
) {
    let (bx0, bx1) = (*rx.start(), *rx.end());
    for bz in rz {
        let z_off = bz * BLOCK_EDGE2;
        let min_z = bz as i32 - 1;
        for by in ry.clone() {
            let row_base = by * BLOCK_EDGE + z_off;
            let min_y = by as i32 - 1;
            let mut bx = bx0;
            while bx <= bx1 {
                if blocks[row_base + bx].0 == 0 {
                    bx += 1;
                    continue;
                }
                let start_x = bx;
                bx += 1;
                while bx <= bx1 && blocks[row_base + bx].0 != 0 {
                    bx += 1;
                }
                out.push(SolidBox {
                    min: [
                        f64::from(start_x as i32 - 1),
                        f64::from(min_y),
                        f64::from(min_z),
                    ],
                    max: [
                        f64::from(bx as i32 - 1),
                        f64::from(min_y + 1),
                        f64::from(min_z + 1),
                    ],
                });
            }
        }
    }
}

#[inline]
fn remap_original_vertex(
    orig_idx: u32,
    nat_vertices: &[SurfaceVertex],
    remap: &mut [u32],
    out: &mut SurfaceGeometry,
) -> u32 {
    let slot = &mut remap[orig_idx as usize];
    if *slot != INVALID_VERTEX {
        return *slot;
    }
    let id = u32::try_from(out.vertices.len()).expect("单 Chunk 顶点数不超过 u32 上限");
    out.vertices.push(nat_vertices[orig_idx as usize]);
    *slot = id;
    id
}

#[inline]
fn emit_original_triangle(
    nat_vertices: &[SurfaceVertex],
    orig: [u32; 3],
    remap: &mut [u32],
    out: &mut SurfaceGeometry,
) {
    let i0 = remap_original_vertex(orig[0], nat_vertices, remap, out);
    let i1 = remap_original_vertex(orig[1], nat_vertices, remap, out);
    let i2 = remap_original_vertex(orig[2], nat_vertices, remap, out);
    out.indices.extend_from_slice(&[i0, i1, i2]);
}

fn emit_clipped_triangle(
    nat_vertices: &[SurfaceVertex],
    orig: [u32; 3],
    frag: ClipTriangle,
    remap: &mut [u32],
    out: &mut SurfaceGeometry,
) {
    let pos = frag.map(|pt| pt.position.map(|v| v as f32));
    if !has_triangle_area(pos[0], pos[1], pos[2]) {
        return;
    }

    let v0 = &nat_vertices[orig[0] as usize];
    let v1 = &nat_vertices[orig[1] as usize];
    let v2 = &nat_vertices[orig[2] as usize];

    let mut out_idx = [0_u32; 3];
    for corner in 0..3 {
        let pt = frag[corner];
        out_idx[corner] = if let Some(orig_idx) = pt.original {
            remap_original_vertex(orig_idx, nat_vertices, remap, out)
        } else {
            let b0 = pt.bary[0].max(0.0) as f32;
            let b1 = pt.bary[1].max(0.0) as f32;
            let b2 = pt.bary[2].max(0.0) as f32;
            let nx = b0 * v0.normal[0] + b1 * v1.normal[0] + b2 * v2.normal[0];
            let ny = b0 * v0.normal[1] + b1 * v1.normal[1] + b2 * v2.normal[1];
            let nz = b0 * v0.normal[2] + b1 * v1.normal[2] + b2 * v2.normal[2];
            let len_sq = nx * nx + ny * ny + nz * nz;
            let normal = if len_sq > 1e-12 {
                let inv = 1.0 / len_sq.sqrt();
                [nx * inv, ny * inv, nz * inv]
            } else {
                v0.normal
            };
            let (materials, weights) = interpolate_materials(v0, v1, v2, [b0, b1, b2]);
            let light = interpolate_light(v0.light, v1.light, v2.light, [b0, b1, b2]);
            let id = u32::try_from(out.vertices.len()).expect("单 Chunk 顶点数不超过 u32 上限");
            out.vertices.push(SurfaceVertex {
                position: pos[corner],
                normal,
                materials,
                weights,
                light,
            });
            id
        };
    }
    out.indices.extend_from_slice(&out_idx);
}

#[inline]
fn interpolate_materials(
    v0: &SurfaceVertex,
    v1: &SurfaceVertex,
    v2: &SurfaceVertex,
    b: [f32; 3],
) -> ([NaturalId; 4], [f32; 4]) {
    if v0.materials == v1.materials && v0.materials == v2.materials {
        let mut ids = [NaturalId(0); 4];
        let mut weights = [0.0_f32; 4];
        let mut count = 0_usize;
        let mut total = 0.0_f32;
        for slot in 0..4 {
            let id = v0.materials[slot];
            if id.0 == 0 {
                continue;
            }
            let w = b[0] * v0.weights[slot] + b[1] * v1.weights[slot] + b[2] * v2.weights[slot];
            if w > 0.0 {
                ids[count] = id;
                weights[count] = w;
                total += w;
                count += 1;
            }
        }
        if total > 0.0 {
            let inv = 1.0 / total;
            for w in &mut weights[..count] {
                *w *= inv;
            }
            return (ids, weights);
        }
        return ([NaturalId(0); 4], [0.0; 4]);
    }

    let mut accum = [(NaturalId(0), 0.0_f32); 12];
    let mut len = 0_usize;
    for (v, bw) in [(v0, b[0]), (v1, b[1]), (v2, b[2])] {
        if bw <= 0.0 {
            continue;
        }
        for slot in 0..4 {
            let id = v.materials[slot];
            let w = bw * v.weights[slot];
            if id.0 == 0 || w <= 0.0 {
                continue;
            }
            if let Some(entry) = accum[..len].iter_mut().find(|e| e.0 == id) {
                entry.1 += w;
            } else {
                accum[len] = (id, w);
                len += 1;
            }
        }
    }
    if len == 0 {
        return ([NaturalId(0); 4], [0.0; 4]);
    }
    accum[..len].sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let count = len.min(4);
    let total: f32 = accum[..count].iter().map(|&(_, w)| w).sum();
    let inv = if total > 0.0 { 1.0 / total } else { 0.0 };
    let mut ids = [NaturalId(0); 4];
    let mut weights = [0.0_f32; 4];
    for (slot, &(id, w)) in accum[..count].iter().enumerate() {
        ids[slot] = id;
        weights[slot] = w * inv;
    }
    (ids, weights)
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "重心插值并 clamp 到 0..=15"
)]
fn interpolate_light(l0: [u8; 4], l1: [u8; 4], l2: [u8; 4], b: [f32; 3]) -> [u8; 4] {
    std::array::from_fn(|ch| {
        (b[0] * f32::from(l0[ch]) + b[1] * f32::from(l1[ch]) + b[2] * f32::from(l2[ch]))
            .round()
            .clamp(0.0, 15.0) as u8
    })
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU16;

    use voxel::{ChunkData, NaturalSample, VoxelSample};

    use super::*;
    use crate::{ChunkNeighborhood, SurfaceScratch, extract_surface, is_block_material};

    #[test]
    fn contact_clip_removes_interior_centroids_and_keeps_untouched_triangles() {
        let mat = NonZeroU16::new(1).unwrap();
        let natural_only = ChunkData::from_fn(|index| {
            let [_x, y, _z] = index.coords().map(i32::from);
            let raw = (128 + 32 * (2 * y + 1) - 1024).clamp(0, 255) as u8;
            VoxelSample {
                natural: NaturalSample::from_density(raw, mat),
                ..VoxelSample::AIR
            }
        });
        let mixed = ChunkData::from_fn(|index| {
            let [x, y, z] = index.coords();
            let raw = (128 + 32 * (2 * i32::from(y) + 1) - 1024).clamp(0, 255) as u8;
            let block = if (12..20).contains(&x) && (14..18).contains(&y) && (12..20).contains(&z) {
                BlockId(5)
            } else {
                BlockId(0)
            };
            VoxelSample {
                natural: NaturalSample::from_density(raw, mat),
                block,
                ..VoxelSample::AIR
            }
        });

        let mut scratch = SurfaceScratch::default();
        let base_mesh = extract_surface(&ChunkNeighborhood::new(&natural_only), &mut scratch);
        let clipped_mesh = extract_surface(&ChunkNeighborhood::new(&mixed), &mut scratch);

        let mut natural_tris = 0_usize;
        let mut preserved_untouched = 0_usize;
        let inside_box = |p: [f32; 3]| {
            (12.0..=20.0).contains(&p[0])
                && (14.0..=18.0).contains(&p[1])
                && (12.0..=20.0).contains(&p[2])
        };

        for tri in clipped_mesh.indices.chunks_exact(3) {
            let v = [0, 1, 2].map(|i| clipped_mesh.vertices[tri[i] as usize]);
            if is_block_material(v[0].materials[0]) {
                continue;
            }
            natural_tris += 1;
            let centroid = [
                (v[0].position[0] + v[1].position[0] + v[2].position[0]) / 3.0,
                (v[0].position[1] + v[1].position[1] + v[2].position[1]) / 3.0,
                (v[0].position[2] + v[1].position[2] + v[2].position[2]) / 3.0,
            ];
            assert!(
                !inside_box(centroid),
                "残留自然三角重心落入硬方块内部: {centroid:?}"
            );
            for corner in v {
                for c in corner.position {
                    assert!(c.is_finite());
                }
                let n_len = (corner.normal[0].powi(2)
                    + corner.normal[1].powi(2)
                    + corner.normal[2].powi(2))
                .sqrt();
                assert!((n_len - 1.0).abs() < 1e-4);
                let w_sum: f32 = corner.weights.iter().sum();
                assert!((w_sum - 1.0).abs() < 1e-5);
            }
        }

        // 未触及硬方块的自然三角形必须 100% 原样保留。
        let clipped_positions: Vec<[[f32; 3]; 3]> = clipped_mesh
            .indices
            .chunks_exact(3)
            .filter(|tri| !is_block_material(clipped_mesh.vertices[tri[0] as usize].materials[0]))
            .map(|tri| [0, 1, 2].map(|i| clipped_mesh.vertices[tri[i] as usize].position))
            .collect();
        for tri in base_mesh.indices.chunks_exact(3) {
            let pos = [0, 1, 2].map(|i| base_mesh.vertices[tri[i] as usize].position);
            let touches = pos.iter().any(|&p| {
                (11.9..=20.1).contains(&p[0])
                    && (13.9..=18.1).contains(&p[1])
                    && (11.9..=20.1).contains(&p[2])
            });
            if !touches {
                assert!(clipped_positions.contains(&pos));
                preserved_untouched += 1;
            }
        }
        assert!(natural_tris > 0 && preserved_untouched > 1000);
    }

    #[test]
    fn large_multi_material_triangle_clips_cleanly_across_fallback_path() {
        let mut blocks = vec![BlockId(0); BLOCK_VOLUME];
        for bz in 10..15 {
            for by in 5..10 {
                for bx in 8..16 {
                    blocks[bx + BLOCK_EDGE * (by + BLOCK_EDGE * bz)] = BlockId(2);
                }
            }
        }
        let blocks_arr: &[BlockId; BLOCK_VOLUME] = blocks.as_slice().try_into().unwrap();

        let make_v = |pos: [f32; 3], m0: u16, m1: u16| SurfaceVertex {
            position: pos,
            normal: [0.0, 1.0, 0.0],
            materials: [NaturalId(m0), NaturalId(m1), NaturalId(0), NaturalId(0)],
            weights: [0.6, 0.4, 0.0, 0.0],
            light: crate::light::DEFAULT_VERTEX_LIGHT,
        };
        let mut geom = SurfaceGeometry {
            vertices: vec![
                make_v([2.0, 6.5, 5.0], 1, 2),
                make_v([20.0, 6.5, 5.0], 2, 3),
                make_v([11.0, 6.5, 20.0], 3, 4),
            ],
            indices: vec![0, 1, 2],
        };
        let (mut nv, mut ni, mut remap, mut boxes, mut frags, mut next) = (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        clip_contact_surface(
            blocks_arr, &mut geom, &mut nv, &mut ni, &mut remap, &mut boxes, &mut frags, &mut next,
        );
        assert!(geom.triangle_count() >= 3);
        for v in &geom.vertices {
            let w_sum: f32 = v.weights.iter().sum();
            assert!((w_sum - 1.0).abs() < 1e-5);
            for i in 0..4 {
                assert_eq!(v.materials[i].0 == 0, v.weights[i] == 0.0);
            }
        }
    }
}
