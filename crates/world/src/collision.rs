use std::{
    cell::RefCell,
    collections::HashMap,
    sync::{Arc, OnceLock},
};

use mesher::{SurfaceGeometry, is_block_material};
use voxel::{CHUNK_EDGE, ChunkCoord};

/// 单个体素边长（米，32³ Chunk 精确对应 16 米立方）。
pub const VOXEL_SIZE_METERS: f32 = 0.5;
/// 单个 L0 Chunk 边长（米）。
pub const CHUNK_SIZE_METERS: f32 = CHUNK_EDGE as f32 * VOXEL_SIZE_METERS;

const INV_VOXEL_SIZE: f32 = 1.0 / VOXEL_SIZE_METERS;
const OVERHANG_METERS: f32 = 0.26;
const CHUNK_PAD_VOX: f32 = OVERHANG_METERS * INV_VOXEL_SIZE + 0.08;
const CHUNK_PAD_METERS: f32 = CHUNK_PAD_VOX * VOXEL_SIZE_METERS;
const BVH_LEAF_MAX_TRIS: usize = 8;
const BVH_STACK_CAP: usize = 64;
const HIT_VOXEL_EPS: f32 = 0.5;

thread_local! {
    static BVH_SCRATCH: RefCell<Vec<TriCentroid>> = const { RefCell::new(Vec::new()) };
}

/// 紧凑扁平 BVH 节点（32 字节对齐半个缓存行，直接索引共享 `SurfaceGeometry` 顶点）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BvhNode {
    pub min: [f32; 3],
    pub max: [f32; 3],
    /// 叶节点：`tri_indices` 起始下标；内部节点：右子节点下标（左子节点固定为 `node + 1`）。
    pub first_or_right: u32,
    /// `> 0` 表示叶节点三角形数量；`0` 表示内部节点。
    pub count: u32,
}

const _: () = assert!(std::mem::size_of::<BvhNode>() == 32);

/// 单个 L0 Chunk 的零拷贝共享碰撞体（直接持有渲染同源 `Arc<SurfaceGeometry>`）。
#[derive(Debug, Clone)]
pub struct ChunkCollider {
    geometry: Arc<SurfaceGeometry>,
    nodes: Vec<BvhNode>,
    tri_indices: Vec<u32>,
}

#[derive(Clone, Copy)]
struct TriCentroid {
    c2: [f32; 3],
    tri: u32,
}

impl ChunkCollider {
    /// 基于共享 `Arc<SurfaceGeometry>` 构建紧凑扁平 BVH（不复制顶点、不转 `f64`）。
    #[must_use]
    pub fn new(geometry: Arc<SurfaceGeometry>) -> Self {
        let tri_count = geometry.triangle_count();
        if tri_count == 0 {
            return Self {
                geometry,
                nodes: Vec::new(),
                tri_indices: Vec::new(),
            };
        }

        let build = |entries: &mut Vec<TriCentroid>| -> (Vec<BvhNode>, Vec<u32>) {
            entries.clear();
            entries.reserve(tri_count);
            let verts = &geometry.vertices;
            let indices = &geometry.indices;
            for (tri_id, tri) in indices.chunks_exact(3).enumerate() {
                let p0 = verts[tri[0] as usize].position;
                let p1 = verts[tri[1] as usize].position;
                let p2 = verts[tri[2] as usize].position;
                entries.push(TriCentroid {
                    c2: [
                        min_f32(min_f32(p0[0], p1[0]), p2[0])
                            + max_f32(max_f32(p0[0], p1[0]), p2[0]),
                        min_f32(min_f32(p0[1], p1[1]), p2[1])
                            + max_f32(max_f32(p0[1], p1[1]), p2[1]),
                        min_f32(min_f32(p0[2], p1[2]), p2[2])
                            + max_f32(max_f32(p0[2], p1[2]), p2[2]),
                    ],
                    tri: tri_id as u32,
                });
            }

            let mut nodes =
                Vec::with_capacity((2 * tri_count / BVH_LEAF_MAX_TRIS + 4).min(2 * tri_count));
            build_bvh_node(&geometry, entries, 0, tri_count, &mut nodes);
            let tri_indices: Vec<u32> = entries.iter().map(|e| e.tri).collect();
            (nodes, tri_indices)
        };

        let (nodes, tri_indices) = BVH_SCRATCH.with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                build(&mut scratch)
            } else {
                let mut fallback = Vec::new();
                build(&mut fallback)
            }
        });

        Self {
            geometry,
            nodes,
            tri_indices,
        }
    }

    #[must_use]
    pub fn geometry(&self) -> &Arc<SurfaceGeometry> {
        &self.geometry
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    #[must_use]
    pub fn root_bounds_local(&self) -> Option<([f32; 3], [f32; 3])> {
        self.nodes.first().map(|n| (n.min, n.max))
    }

    /// 在区块局部体素坐标下查询 AABB 重叠的三角形索引并调用 `visit`。
    pub fn query_aabb_local(&self, qmin: [f32; 3], qmax: [f32; 3], mut visit: impl FnMut(u32)) {
        let Some(root) = self.nodes.first() else {
            return;
        };
        if !aabb_overlap(root.min, root.max, qmin, qmax) {
            return;
        }
        let mut stack = [0_u32; BVH_STACK_CAP];
        let mut sp = 1_usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node_idx = stack[sp] as usize;
            let node = self.nodes[node_idx];
            if node.count > 0 {
                let start = node.first_or_right as usize;
                let end = start + node.count as usize;
                for &tri_idx in &self.tri_indices[start..end] {
                    visit(tri_idx);
                }
                continue;
            }
            let left = node_idx + 1;
            let right = node.first_or_right as usize;
            if aabb_overlap(self.nodes[right].min, self.nodes[right].max, qmin, qmax)
                && sp < BVH_STACK_CAP
            {
                stack[sp] = right as u32;
                sp += 1;
            }
            if aabb_overlap(self.nodes[left].min, self.nodes[left].max, qmin, qmax)
                && sp < BVH_STACK_CAP
            {
                stack[sp] = left as u32;
                sp += 1;
            }
        }
    }

    fn raycast_local(
        &self,
        coord: ChunkCoord,
        origin_m: [f32; 3],
        dir: [f32; 3],
        inv_dir: [f32; 3],
        max_dist_m: f32,
    ) -> Option<RaycastHit> {
        let root = self.nodes.first()?;
        let ro = world_m_to_local_vox(coord, origin_m);
        let mut best_t_vox = max_dist_m * INV_VOXEL_SIZE;
        ray_aabb(ro, dir, inv_dir, root.min, root.max, best_t_vox)?;

        let verts = &self.geometry.vertices;
        let indices = &self.geometry.indices;
        let mut best: Option<(f32, [f32; 3], bool)> = None;

        let mut stack = [(0_u32, 0.0_f32); BVH_STACK_CAP];
        let mut sp = 1_usize;
        stack[0] = (0, 0.0);

        while sp > 0 {
            sp -= 1;
            let (node_idx, node_tmin) = stack[sp];
            if node_tmin > best_t_vox {
                continue;
            }
            let node = self.nodes[node_idx as usize];
            if node.count > 0 {
                let start = node.first_or_right as usize;
                let end = start + node.count as usize;
                for &tri_id in &self.tri_indices[start..end] {
                    let base = tri_id as usize * 3;
                    let v0 = &verts[indices[base] as usize];
                    let v1 = &verts[indices[base + 1] as usize];
                    let v2 = &verts[indices[base + 2] as usize];
                    if let Some((t_vox, normal)) =
                        ray_triangle(ro, dir, best_t_vox, v0.position, v1.position, v2.position)
                    {
                        best_t_vox = t_vox;
                        let is_block = is_block_material(v0.materials[0]);
                        best = Some((t_vox, normal, is_block));
                    }
                }
                continue;
            }

            let left_idx = node_idx + 1;
            let right_idx = node.first_or_right;
            let left_hit = ray_aabb(
                ro,
                dir,
                inv_dir,
                self.nodes[left_idx as usize].min,
                self.nodes[left_idx as usize].max,
                best_t_vox,
            );
            let right_hit = ray_aabb(
                ro,
                dir,
                inv_dir,
                self.nodes[right_idx as usize].min,
                self.nodes[right_idx as usize].max,
                best_t_vox,
            );

            match (left_hit, right_hit) {
                (Some(tl), Some(tr)) => {
                    // 先压入较远子节点，确保近子节点优先弹出尽早收紧 best_t_vox。
                    if tl <= tr {
                        if sp < BVH_STACK_CAP {
                            stack[sp] = (right_idx, tr);
                            sp += 1;
                        }
                        if sp < BVH_STACK_CAP {
                            stack[sp] = (left_idx, tl);
                            sp += 1;
                        }
                    } else {
                        if sp < BVH_STACK_CAP {
                            stack[sp] = (left_idx, tl);
                            sp += 1;
                        }
                        if sp < BVH_STACK_CAP {
                            stack[sp] = (right_idx, tr);
                            sp += 1;
                        }
                    }
                }
                (Some(tl), None) => {
                    if sp < BVH_STACK_CAP {
                        stack[sp] = (left_idx, tl);
                        sp += 1;
                    }
                }
                (None, Some(tr)) => {
                    if sp < BVH_STACK_CAP {
                        stack[sp] = (right_idx, tr);
                        sp += 1;
                    }
                }
                (None, None) => {}
            }
        }

        let (t_vox, normal, is_block) = best?;
        let distance = t_vox * VOXEL_SIZE_METERS;
        let point_m = [
            origin_m[0] + dir[0] * distance,
            origin_m[1] + dir[1] * distance,
            origin_m[2] + dir[2] * distance,
        ];
        let hit_local = [
            ro[0] + dir[0] * t_vox - normal[0] * HIT_VOXEL_EPS,
            ro[1] + dir[1] * t_vox - normal[1] * HIT_VOXEL_EPS,
            ro[2] + dir[2] * t_vox - normal[2] * HIT_VOXEL_EPS,
        ];
        let place_local = [
            ro[0] + dir[0] * t_vox + normal[0] * HIT_VOXEL_EPS,
            ro[1] + dir[1] * t_vox + normal[1] * HIT_VOXEL_EPS,
            ro[2] + dir[2] * t_vox + normal[2] * HIT_VOXEL_EPS,
        ];
        let hit_voxel = local_vox_to_world_voxel(coord, hit_local);
        let place_voxel = local_vox_to_world_voxel(coord, place_local);

        Some(RaycastHit {
            distance,
            point_m,
            normal,
            hit_voxel,
            place_voxel,
            is_block,
        })
    }
}

/// 射线拾取命中信息。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RaycastHit {
    pub distance: f32,
    pub point_m: [f32; 3],
    pub normal: [f32; 3],
    pub hit_voxel: [i64; 3],
    pub place_voxel: [i64; 3],
    pub is_block: bool,
}

/// 运动学胶囊碰撞接触结果。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapsuleHit {
    pub fraction: f32,
    pub point_m: [f32; 3],
    pub normal: [f32; 3],
    pub penetration: f32,
}

#[derive(Clone, Copy)]
struct TriSample {
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    min: [f32; 3],
    max: [f32; 3],
    normal: [f32; 3],
}

#[derive(Debug)]
struct ColliderSlot {
    geometry: Arc<SurfaceGeometry>,
    bvh: OnceLock<ChunkCollider>,
}

impl ColliderSlot {
    #[inline]
    fn new(geometry: Arc<SurfaceGeometry>) -> Self {
        Self {
            geometry,
            bvh: OnceLock::new(),
        }
    }

    #[inline]
    fn with_collider(collider: ChunkCollider) -> Self {
        let geometry = Arc::clone(collider.geometry());
        let bvh = OnceLock::new();
        let _ = bvh.set(collider);
        Self { geometry, bvh }
    }

    #[inline]
    fn get_or_build(&self) -> &ChunkCollider {
        self.bvh
            .get_or_init(|| ChunkCollider::new(Arc::clone(&self.geometry)))
    }
}

/// 近场 L0 共享几何碰撞管理与空间查询（默认仅存 `Arc<SurfaceGeometry>`，首次触及再按需懒建 BVH）。
#[derive(Debug, Default)]
pub struct WorldCollider {
    chunks: HashMap<ChunkCoord, ColliderSlot>,
}

impl WorldCollider {
    #[must_use]
    pub fn new() -> Self {
        Self {
            chunks: HashMap::new(),
        }
    }

    /// 插入或更新 L0 区块共享碰撞体（仅记录共享几何并重置懒建槽位；同 `Arc` 跳过以保留懒建 BVH）；空网格自动移除旧碰撞体。
    pub fn upsert(&mut self, coord: ChunkCoord, geometry: Arc<SurfaceGeometry>) {
        if geometry.is_empty() {
            self.chunks.remove(&coord);
        } else if self
            .chunks
            .get(&coord)
            .is_some_and(|slot| Arc::ptr_eq(&slot.geometry, &geometry))
        {
        } else {
            self.chunks.insert(coord, ColliderSlot::new(geometry));
        }
    }

    pub fn insert_collider(&mut self, coord: ChunkCoord, collider: ChunkCollider) {
        if collider.is_empty() {
            self.chunks.remove(&coord);
        } else {
            self.chunks
                .insert(coord, ColliderSlot::with_collider(collider));
        }
    }

    pub fn remove(&mut self, coord: ChunkCoord) -> Option<ChunkCollider> {
        self.chunks
            .remove(&coord)
            .and_then(|slot| slot.bvh.into_inner())
    }

    pub(crate) fn remove_geometry(&mut self, coord: ChunkCoord) -> Option<Arc<SurfaceGeometry>> {
        self.chunks.remove(&coord).map(|slot| slot.geometry)
    }

    pub fn clear(&mut self) {
        self.chunks.clear();
    }

    pub fn retain(&mut self, mut keep: impl FnMut(ChunkCoord) -> bool) {
        self.chunks.retain(|&coord, _| keep(coord));
    }

    #[must_use]
    pub fn contains(&self, coord: ChunkCoord) -> bool {
        self.chunks.contains_key(&coord)
    }

    #[must_use]
    pub fn get(&self, coord: ChunkCoord) -> Option<&ChunkCollider> {
        self.chunks.get(&coord).map(ColliderSlot::get_or_build)
    }

    #[must_use]
    pub fn built_bvh_count(&self) -> usize {
        self.chunks
            .values()
            .filter(|slot| slot.bvh.get().is_some())
            .count()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    /// 区块级 3D DDA + 共享 BVH 射线拾取（考虑跨越块边界 0.5 格的悬挑）。
    #[must_use]
    pub fn raycast(
        &self,
        origin_m: [f32; 3],
        dir: [f32; 3],
        max_dist_m: f32,
    ) -> Option<RaycastHit> {
        if self.chunks.is_empty() {
            return None;
        }
        let (dir, inv_dir) = normalize_ray(origin_m, dir, max_dist_m)?;

        let mut cell = [
            (f64::from(origin_m[0]) / f64::from(CHUNK_SIZE_METERS)).floor() as i64,
            (f64::from(origin_m[1]) / f64::from(CHUNK_SIZE_METERS)).floor() as i64,
            (f64::from(origin_m[2]) / f64::from(CHUNK_SIZE_METERS)).floor() as i64,
        ];
        let mut step = [0_i64; 3];
        let mut t_delta = [f32::INFINITY; 3];
        let mut t_max = [f32::INFINITY; 3];
        for a in 0..3 {
            if dir[a] > 1e-12 {
                step[a] = 1;
                t_delta[a] = CHUNK_SIZE_METERS / dir[a];
                let bound = (cell[a] + 1) as f64 * f64::from(CHUNK_SIZE_METERS);
                t_max[a] = ((bound - f64::from(origin_m[a])) as f32 / dir[a]).max(0.0);
            } else if dir[a] < -1e-12 {
                step[a] = -1;
                t_delta[a] = CHUNK_SIZE_METERS / (-dir[a]);
                let bound = cell[a] as f64 * f64::from(CHUNK_SIZE_METERS);
                t_max[a] = ((f64::from(origin_m[a]) - bound) as f32 / (-dir[a])).max(0.0);
            }
        }

        let mut tested: Vec<ChunkCoord> = Vec::with_capacity(16);
        let mut t_enter = 0.0_f32;
        let mut best_dist = max_dist_m;
        let mut best_hit: Option<RaycastHit> = None;

        while t_enter <= best_dist {
            let axis = if t_max[0] <= t_max[1] && t_max[0] <= t_max[2] {
                0
            } else if t_max[1] <= t_max[2] {
                1
            } else {
                2
            };
            let t_exit = t_max[axis].min(best_dist);

            let mut lo_c = [0_i64; 3];
            let mut hi_c = [0_i64; 3];
            for a in 0..3 {
                let p0 = f64::from(origin_m[a]) + f64::from(dir[a]) * f64::from(t_enter);
                let p1 = f64::from(origin_m[a]) + f64::from(dir[a]) * f64::from(t_exit);
                let lo = (p0.min(p1) - f64::from(CHUNK_PAD_METERS)) / f64::from(CHUNK_SIZE_METERS);
                let hi = (p0.max(p1) + f64::from(CHUNK_PAD_METERS)) / f64::from(CHUNK_SIZE_METERS);
                lo_c[a] = (lo.floor() as i64).clamp(cell[a] - 1, cell[a] + 1);
                hi_c[a] = (hi.floor() as i64).clamp(cell[a] - 1, cell[a] + 1);
            }

            for cz in lo_c[2]..=hi_c[2] {
                for cy in lo_c[1]..=hi_c[1] {
                    for cx in lo_c[0]..=hi_c[0] {
                        let coord = ChunkCoord::new(cx, cy, cz);
                        if tested.contains(&coord) {
                            continue;
                        }
                        tested.push(coord);
                        if let Some(hit) =
                            self.raycast_chunk(coord, origin_m, dir, inv_dir, best_dist)
                            && hit.distance < best_dist
                        {
                            best_dist = hit.distance;
                            best_hit = Some(hit);
                        }
                    }
                }
            }

            if t_max[axis] > best_dist || !t_max[axis].is_finite() {
                break;
            }
            t_enter = t_max[axis];
            cell[axis] += step[axis];
            t_max[axis] += t_delta[axis];
        }

        best_hit
    }

    /// 针对单个 L0 区块执行膨胀盒粗剔 + 共享 BVH 射线求交（与 `raycast` 共用同一权威求交逻辑）。
    #[must_use]
    pub(crate) fn raycast_chunk(
        &self,
        coord: ChunkCoord,
        origin_m: [f32; 3],
        norm_dir: [f32; 3],
        inv_dir: [f32; 3],
        max_dist_m: f32,
    ) -> Option<RaycastHit> {
        let slot = self.chunks.get(&coord)?;
        let ro = world_m_to_local_vox(coord, origin_m);
        let max_t_vox = max_dist_m * INV_VOXEL_SIZE;
        ray_aabb(
            ro,
            norm_dir,
            inv_dir,
            [-CHUNK_PAD_VOX; 3],
            [CHUNK_EDGE as f32 + CHUNK_PAD_VOX; 3],
            max_t_vox,
        )?;
        slot.get_or_build()
            .raycast_local(coord, origin_m, norm_dir, inv_dir, max_dist_m)
    }

    /// 解析静止胶囊与共享地形网格的重叠，返回推出位移向量与代表性接触信息（零穿透、零墙角粘滞）。
    #[must_use]
    pub fn resolve_capsule_overlaps(
        &self,
        seg_a_m: [f32; 3],
        seg_b_m: [f32; 3],
        radius_m: f32,
    ) -> ([f32; 3], Option<CapsuleHit>) {
        if self.chunks.is_empty() || radius_m <= 0.0 {
            return ([0.0; 3], None);
        }
        let margin = radius_m + 0.08;
        let qmin = [
            seg_a_m[0].min(seg_b_m[0]) - margin,
            seg_a_m[1].min(seg_b_m[1]) - margin,
            seg_a_m[2].min(seg_b_m[2]) - margin,
        ];
        let qmax = [
            seg_a_m[0].max(seg_b_m[0]) + margin,
            seg_a_m[1].max(seg_b_m[1]) + margin,
            seg_a_m[2].max(seg_b_m[2]) + margin,
        ];

        let mut tris = Vec::new();
        self.collect_triangles_in_aabb(qmin, qmax, &mut tris);
        if tris.is_empty() {
            return ([0.0; 3], None);
        }

        let mut offset = [0.0_f32; 3];
        let mut best_hit: Option<CapsuleHit> = None;
        let mut max_pen = 0.0_f32;

        for _ in 0..4 {
            let cur_a = add3(seg_a_m, offset);
            let cur_b = add3(seg_b_m, offset);
            let mut moved = false;
            for tri in &tris {
                if let Some((normal, pen, point_m)) =
                    capsule_triangle_contact(cur_a, cur_b, radius_m, tri)
                    && pen > 1e-5
                {
                    offset[0] += normal[0] * pen;
                    offset[1] += normal[1] * pen;
                    offset[2] += normal[2] * pen;
                    moved = true;
                    if pen > max_pen {
                        max_pen = pen;
                        best_hit = Some(CapsuleHit {
                            fraction: 0.0,
                            point_m,
                            normal,
                            penetration: pen,
                        });
                    }
                }
            }
            if !moved {
                break;
            }
        }

        (offset, best_hit)
    }

    /// 连续扫掠运动学胶囊 `[0.0, 1.0]`，返回首次阻挡命中（含时间比例、法线与接触点）。
    #[must_use]
    pub fn sweep_capsule(
        &self,
        seg_a_m: [f32; 3],
        seg_b_m: [f32; 3],
        radius_m: f32,
        delta_m: [f32; 3],
    ) -> Option<CapsuleHit> {
        if self.chunks.is_empty() || radius_m <= 0.0 {
            return None;
        }
        let move_len = dot3(delta_m, delta_m).sqrt();
        if !move_len.is_finite() || move_len <= 1e-6 {
            return None;
        }

        let end_a = add3(seg_a_m, delta_m);
        let end_b = add3(seg_b_m, delta_m);
        let pad = radius_m + 0.02;
        let qmin = [
            seg_a_m[0].min(seg_b_m[0]).min(end_a[0]).min(end_b[0]) - pad,
            seg_a_m[1].min(seg_b_m[1]).min(end_a[1]).min(end_b[1]) - pad,
            seg_a_m[2].min(seg_b_m[2]).min(end_a[2]).min(end_b[2]) - pad,
        ];
        let qmax = [
            seg_a_m[0].max(seg_b_m[0]).max(end_a[0]).max(end_b[0]) + pad,
            seg_a_m[1].max(seg_b_m[1]).max(end_a[1]).max(end_b[1]) + pad,
            seg_a_m[2].max(seg_b_m[2]).max(end_a[2]).max(end_b[2]) + pad,
        ];

        let mut tris = Vec::new();
        self.collect_triangles_in_aabb(qmin, qmax, &mut tris);
        if tris.is_empty() {
            return None;
        }

        let steps = ((move_len / (0.25 * radius_m)).ceil() as usize).clamp(1, 32);
        let mut prev_t = 0.0_f32;

        // 先检测起始点是否正朝已贴合表面内侧推进。
        if let Some(hit0) = deepest_approaching_hit(seg_a_m, seg_b_m, radius_m, delta_m, &tris) {
            return Some(CapsuleHit {
                fraction: 0.0,
                ..hit0
            });
        }

        for step_idx in 1..=steps {
            let cur_t = step_idx as f32 / steps as f32;
            let disp = scale3(delta_m, cur_t);
            let cur_a = add3(seg_a_m, disp);
            let cur_b = add3(seg_b_m, disp);

            if let Some(mut hit) = deepest_approaching_hit(cur_a, cur_b, radius_m, delta_m, &tris) {
                let mut lo = prev_t;
                let mut hi = cur_t;
                for _ in 0..6 {
                    let mid = 0.5 * (lo + hi);
                    let m_disp = scale3(delta_m, mid);
                    let m_a = add3(seg_a_m, m_disp);
                    let m_b = add3(seg_b_m, m_disp);
                    if let Some(mid_hit) =
                        deepest_approaching_hit(m_a, m_b, radius_m, delta_m, &tris)
                    {
                        hi = mid;
                        hit = mid_hit;
                    } else {
                        lo = mid;
                    }
                }
                return Some(CapsuleHit {
                    fraction: lo,
                    ..hit
                });
            }
            prev_t = cur_t;
        }

        None
    }

    fn collect_triangles_in_aabb(&self, qmin: [f32; 3], qmax: [f32; 3], out: &mut Vec<TriSample>) {
        let (min_c, max_c) = aabb_overhang_chunk_bounds(qmin, qmax);

        for cz in min_c[2]..=max_c[2] {
            for cy in min_c[1]..=max_c[1] {
                for cx in min_c[0]..=max_c[0] {
                    let coord = ChunkCoord::new(cx, cy, cz);
                    let Some(slot) = self.chunks.get(&coord) else {
                        continue;
                    };
                    let collider = slot.get_or_build();
                    let lmin = world_m_to_local_vox(coord, qmin);
                    let lmax = world_m_to_local_vox(coord, qmax);
                    let ox = coord.x as f64 * f64::from(CHUNK_SIZE_METERS);
                    let oy = coord.y as f64 * f64::from(CHUNK_SIZE_METERS);
                    let oz = coord.z as f64 * f64::from(CHUNK_SIZE_METERS);

                    let verts = &collider.geometry.vertices;
                    let indices = &collider.geometry.indices;
                    collider.query_aabb_local(lmin, lmax, |tri_id| {
                        let base = tri_id as usize * 3;
                        let a = verts[indices[base] as usize].position;
                        let b = verts[indices[base + 1] as usize].position;
                        let c = verts[indices[base + 2] as usize].position;
                        let tri_min = [
                            a[0].min(b[0]).min(c[0]),
                            a[1].min(b[1]).min(c[1]),
                            a[2].min(b[2]).min(c[2]),
                        ];
                        let tri_max = [
                            a[0].max(b[0]).max(c[0]),
                            a[1].max(b[1]).max(c[1]),
                            a[2].max(b[2]).max(c[2]),
                        ];
                        if !aabb_overlap(tri_min, tri_max, lmin, lmax) {
                            return;
                        }
                        let e1 = sub3(b, a);
                        let e2 = sub3(c, a);
                        let n_raw = cross3(e1, e2);
                        let n_len_sq = dot3(n_raw, n_raw);
                        if n_len_sq <= 1e-16 {
                            return;
                        }
                        let normal = scale3(n_raw, 1.0 / n_len_sq.sqrt());
                        let to_world = |p: [f32; 3]| -> [f32; 3] {
                            [
                                (ox + f64::from(p[0] * VOXEL_SIZE_METERS)) as f32,
                                (oy + f64::from(p[1] * VOXEL_SIZE_METERS)) as f32,
                                (oz + f64::from(p[2] * VOXEL_SIZE_METERS)) as f32,
                            ]
                        };
                        let p0 = to_world(a);
                        let p1 = to_world(b);
                        let p2 = to_world(c);
                        out.push(TriSample {
                            p0,
                            p1,
                            p2,
                            min: to_world(tri_min),
                            max: to_world(tri_max),
                            normal,
                        });
                    });
                }
            }
        }
    }
}

#[inline(always)]
fn min_f32(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

#[inline(always)]
fn max_f32(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

fn build_bvh_node(
    geometry: &SurfaceGeometry,
    entries: &mut [TriCentroid],
    start: usize,
    end: usize,
    nodes: &mut Vec<BvhNode>,
) -> ([f32; 3], [f32; 3]) {
    let count = end - start;
    if count <= BVH_LEAF_MAX_TRIS {
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        let verts = &geometry.vertices;
        let indices = &geometry.indices;
        for entry in &entries[start..end] {
            let base = entry.tri as usize * 3;
            let p0 = verts[indices[base] as usize].position;
            let p1 = verts[indices[base + 1] as usize].position;
            let p2 = verts[indices[base + 2] as usize].position;
            min = [
                min_f32(min[0], min_f32(min_f32(p0[0], p1[0]), p2[0])),
                min_f32(min[1], min_f32(min_f32(p0[1], p1[1]), p2[1])),
                min_f32(min[2], min_f32(min_f32(p0[2], p1[2]), p2[2])),
            ];
            max = [
                max_f32(max[0], max_f32(max_f32(p0[0], p1[0]), p2[0])),
                max_f32(max[1], max_f32(max_f32(p0[1], p1[1]), p2[1])),
                max_f32(max[2], max_f32(max_f32(p0[2], p1[2]), p2[2])),
            ];
        }
        nodes.push(BvhNode {
            min,
            max,
            first_or_right: start as u32,
            count: count as u32,
        });
        return (min, max);
    }

    let mut c2_min = [f32::INFINITY; 3];
    let mut c2_max = [f32::NEG_INFINITY; 3];
    for entry in &entries[start..end] {
        c2_min = [
            min_f32(c2_min[0], entry.c2[0]),
            min_f32(c2_min[1], entry.c2[1]),
            min_f32(c2_min[2], entry.c2[2]),
        ];
        c2_max = [
            max_f32(c2_max[0], entry.c2[0]),
            max_f32(c2_max[1], entry.c2[1]),
            max_f32(c2_max[2], entry.c2[2]),
        ];
    }
    let ext = [
        c2_max[0] - c2_min[0],
        c2_max[1] - c2_min[1],
        c2_max[2] - c2_min[2],
    ];
    let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
        0
    } else if ext[1] >= ext[2] {
        1
    } else {
        2
    };

    let mid = if ext[axis] > 1e-6 {
        let pivot = 0.5 * (c2_min[axis] + c2_max[axis]);
        let mut i = start;
        let mut j = end;
        while i < j {
            if entries[i].c2[axis] < pivot {
                i += 1;
            } else {
                j -= 1;
                entries.swap(i, j);
            }
        }
        if i == start || i == end {
            start + count / 2
        } else {
            i
        }
    } else {
        start + count / 2
    };

    let node_idx = nodes.len();
    nodes.push(BvhNode {
        min: [0.0; 3],
        max: [0.0; 3],
        first_or_right: 0,
        count: 0,
    });

    let (lmin, lmax) = build_bvh_node(geometry, entries, start, mid, nodes);
    let right_idx = nodes.len() as u32;
    let (rmin, rmax) = build_bvh_node(geometry, entries, mid, end, nodes);

    let min = [
        min_f32(lmin[0], rmin[0]),
        min_f32(lmin[1], rmin[1]),
        min_f32(lmin[2], rmin[2]),
    ];
    let max = [
        max_f32(lmax[0], rmax[0]),
        max_f32(lmax[1], rmax[1]),
        max_f32(lmax[2], rmax[2]),
    ];
    nodes[node_idx] = BvhNode {
        min,
        max,
        first_or_right: right_idx,
        count: 0,
    };
    (min, max)
}

#[inline]
pub(crate) fn aabb_overhang_chunk_bounds(qmin: [f32; 3], qmax: [f32; 3]) -> ([i64; 3], [i64; 3]) {
    let min_c = [
        ((f64::from(qmin[0]) - f64::from(OVERHANG_METERS)) / f64::from(CHUNK_SIZE_METERS)).floor()
            as i64,
        ((f64::from(qmin[1]) - f64::from(OVERHANG_METERS)) / f64::from(CHUNK_SIZE_METERS)).floor()
            as i64,
        ((f64::from(qmin[2]) - f64::from(OVERHANG_METERS)) / f64::from(CHUNK_SIZE_METERS)).floor()
            as i64,
    ];
    let max_c = [
        ((f64::from(qmax[0]) + f64::from(OVERHANG_METERS)) / f64::from(CHUNK_SIZE_METERS)).floor()
            as i64,
        ((f64::from(qmax[1]) + f64::from(OVERHANG_METERS)) / f64::from(CHUNK_SIZE_METERS)).floor()
            as i64,
        ((f64::from(qmax[2]) + f64::from(OVERHANG_METERS)) / f64::from(CHUNK_SIZE_METERS)).floor()
            as i64,
    ];
    (min_c, max_c)
}

/// 规范化射线参数（单位方向与安全倒数）；非法输入返回 `None`。
#[inline]
pub(crate) fn normalize_ray(
    origin_m: [f32; 3],
    dir: [f32; 3],
    max_dist_m: f32,
) -> Option<([f32; 3], [f32; 3])> {
    if !origin_m.iter().chain(dir.iter()).all(|v| v.is_finite())
        || !max_dist_m.is_finite()
        || max_dist_m <= 0.0
    {
        return None;
    }
    let dir_len_sq = dot3(dir, dir);
    if !dir_len_sq.is_finite() || dir_len_sq <= 1e-12 {
        return None;
    }
    let inv_len = 1.0 / dir_len_sq.sqrt();
    let norm_dir = [dir[0] * inv_len, dir[1] * inv_len, dir[2] * inv_len];
    let inv_dir = [
        if norm_dir[0].abs() > 1e-12 {
            1.0 / norm_dir[0]
        } else {
            0.0
        },
        if norm_dir[1].abs() > 1e-12 {
            1.0 / norm_dir[1]
        } else {
            0.0
        },
        if norm_dir[2].abs() > 1e-12 {
            1.0 / norm_dir[2]
        } else {
            0.0
        },
    ];
    Some((norm_dir, inv_dir))
}

/// 枚举射线 `[0, max_dist_m]` 与各 L0 区块膨胀悬挑包围盒相交的 `(t_enter_m, ChunkCoord)`，
/// 按进入距离由近到远确定性排序（与 `WorldCollider::raycast` 共用同一膨胀边界）。
pub(crate) fn collect_ray_overhang_chunks(
    origin_m: [f32; 3],
    norm_dir: [f32; 3],
    inv_dir: [f32; 3],
    max_dist_m: f32,
) -> Vec<(f32, ChunkCoord)> {
    let mut cell = [
        (f64::from(origin_m[0]) / f64::from(CHUNK_SIZE_METERS)).floor() as i64,
        (f64::from(origin_m[1]) / f64::from(CHUNK_SIZE_METERS)).floor() as i64,
        (f64::from(origin_m[2]) / f64::from(CHUNK_SIZE_METERS)).floor() as i64,
    ];
    let mut step = [0_i64; 3];
    let mut t_delta = [f32::INFINITY; 3];
    let mut t_max = [f32::INFINITY; 3];
    for a in 0..3 {
        if norm_dir[a] > 1e-12 {
            step[a] = 1;
            t_delta[a] = CHUNK_SIZE_METERS / norm_dir[a];
            let bound = (cell[a] + 1) as f64 * f64::from(CHUNK_SIZE_METERS);
            t_max[a] = ((bound - f64::from(origin_m[a])) as f32 / norm_dir[a]).max(0.0);
        } else if norm_dir[a] < -1e-12 {
            step[a] = -1;
            t_delta[a] = CHUNK_SIZE_METERS / (-norm_dir[a]);
            let bound = cell[a] as f64 * f64::from(CHUNK_SIZE_METERS);
            t_max[a] = ((f64::from(origin_m[a]) - bound) as f32 / (-norm_dir[a])).max(0.0);
        }
    }

    let max_t_vox = max_dist_m * INV_VOXEL_SIZE;
    let mut seen: Vec<ChunkCoord> = Vec::with_capacity(16);
    let mut out: Vec<(f32, ChunkCoord)> = Vec::with_capacity(16);
    let mut t_enter = 0.0_f32;

    while t_enter <= max_dist_m {
        let axis = if t_max[0] <= t_max[1] && t_max[0] <= t_max[2] {
            0
        } else if t_max[1] <= t_max[2] {
            1
        } else {
            2
        };
        let t_exit = t_max[axis].min(max_dist_m);

        let mut lo_c = [0_i64; 3];
        let mut hi_c = [0_i64; 3];
        for a in 0..3 {
            let p0 = f64::from(origin_m[a]) + f64::from(norm_dir[a]) * f64::from(t_enter);
            let p1 = f64::from(origin_m[a]) + f64::from(norm_dir[a]) * f64::from(t_exit);
            let lo = (p0.min(p1) - f64::from(CHUNK_PAD_METERS)) / f64::from(CHUNK_SIZE_METERS);
            let hi = (p0.max(p1) + f64::from(CHUNK_PAD_METERS)) / f64::from(CHUNK_SIZE_METERS);
            lo_c[a] = (lo.floor() as i64).clamp(cell[a] - 1, cell[a] + 1);
            hi_c[a] = (hi.floor() as i64).clamp(cell[a] - 1, cell[a] + 1);
        }

        for cz in lo_c[2]..=hi_c[2] {
            for cy in lo_c[1]..=hi_c[1] {
                for cx in lo_c[0]..=hi_c[0] {
                    let coord = ChunkCoord::new(cx, cy, cz);
                    if seen.contains(&coord) {
                        continue;
                    }
                    seen.push(coord);
                    let ro = world_m_to_local_vox(coord, origin_m);
                    if let Some(tmin_vox) = ray_aabb(
                        ro,
                        norm_dir,
                        inv_dir,
                        [-CHUNK_PAD_VOX; 3],
                        [CHUNK_EDGE as f32 + CHUNK_PAD_VOX; 3],
                        max_t_vox,
                    ) {
                        out.push((tmin_vox * VOXEL_SIZE_METERS, coord));
                    }
                }
            }
        }

        if t_max[axis] > max_dist_m || !t_max[axis].is_finite() {
            break;
        }
        t_enter = t_max[axis];
        cell[axis] += step[axis];
        t_max[axis] += t_delta[axis];
    }

    out.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    out
}

#[inline]
fn world_m_to_local_vox(coord: ChunkCoord, p_m: [f32; 3]) -> [f32; 3] {
    let ox = coord.x as f64 * f64::from(CHUNK_SIZE_METERS);
    let oy = coord.y as f64 * f64::from(CHUNK_SIZE_METERS);
    let oz = coord.z as f64 * f64::from(CHUNK_SIZE_METERS);
    [
        ((f64::from(p_m[0]) - ox) * f64::from(INV_VOXEL_SIZE)) as f32,
        ((f64::from(p_m[1]) - oy) * f64::from(INV_VOXEL_SIZE)) as f32,
        ((f64::from(p_m[2]) - oz) * f64::from(INV_VOXEL_SIZE)) as f32,
    ]
}

#[inline]
fn local_vox_to_world_voxel(coord: ChunkCoord, local_vox: [f32; 3]) -> [i64; 3] {
    let edge = i64::from(CHUNK_EDGE);
    [
        coord.x * edge + local_vox[0].floor() as i64,
        coord.y * edge + local_vox[1].floor() as i64,
        coord.z * edge + local_vox[2].floor() as i64,
    ]
}

#[inline]
fn aabb_overlap(a_min: [f32; 3], a_max: [f32; 3], b_min: [f32; 3], b_max: [f32; 3]) -> bool {
    a_min[0] <= b_max[0]
        && a_max[0] >= b_min[0]
        && a_min[1] <= b_max[1]
        && a_max[1] >= b_min[1]
        && a_min[2] <= b_max[2]
        && a_max[2] >= b_min[2]
}

#[inline]
fn ray_aabb(
    ro: [f32; 3],
    _dir: [f32; 3],
    inv_dir: [f32; 3],
    min: [f32; 3],
    max: [f32; 3],
    t_max: f32,
) -> Option<f32> {
    let mut tmin = 0.0_f32;
    let mut tmax = t_max;
    for a in 0..3 {
        let inv = inv_dir[a];
        if inv == 0.0 {
            if ro[a] < min[a] || ro[a] > max[a] {
                return None;
            }
            continue;
        }
        let t0 = (min[a] - ro[a]) * inv;
        let t1 = (max[a] - ro[a]) * inv;
        let (lo, hi) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
        tmin = tmin.max(lo);
        tmax = tmax.min(hi);
        if tmin > tmax {
            return None;
        }
    }
    Some(tmin)
}

#[inline]
fn ray_triangle(
    ro: [f32; 3],
    dir: [f32; 3],
    max_t: f32,
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
) -> Option<(f32, [f32; 3])> {
    const DET_EPS: f32 = 1e-8;
    const EDGE_EPS: f32 = 1e-5;

    let e1 = sub3(p1, p0);
    let e2 = sub3(p2, p0);
    let h = cross3(dir, e2);
    let det = dot3(e1, h);
    if det <= DET_EPS {
        return None;
    }
    let inv_det = 1.0 / det;
    let s = sub3(ro, p0);
    let u = dot3(s, h) * inv_det;
    if !(-EDGE_EPS..=1.0 + EDGE_EPS).contains(&u) {
        return None;
    }
    let q = cross3(s, e1);
    let v = dot3(dir, q) * inv_det;
    if v < -EDGE_EPS || u + v > 1.0 + EDGE_EPS {
        return None;
    }
    let t = dot3(e2, q) * inv_det;
    if t < 0.0 || t >= max_t {
        return None;
    }

    let n_raw = cross3(e1, e2);
    let n_len_sq = dot3(n_raw, n_raw);
    if n_len_sq <= 1e-16 {
        return None;
    }
    let normal = scale3(n_raw, 1.0 / n_len_sq.sqrt());
    Some((t, normal))
}

fn deepest_approaching_hit(
    seg_a: [f32; 3],
    seg_b: [f32; 3],
    radius: f32,
    delta: [f32; 3],
    tris: &[TriSample],
) -> Option<CapsuleHit> {
    let qmin = [
        seg_a[0].min(seg_b[0]) - radius,
        seg_a[1].min(seg_b[1]) - radius,
        seg_a[2].min(seg_b[2]) - radius,
    ];
    let qmax = [
        seg_a[0].max(seg_b[0]) + radius,
        seg_a[1].max(seg_b[1]) + radius,
        seg_a[2].max(seg_b[2]) + radius,
    ];

    let mut best: Option<CapsuleHit> = None;
    let mut best_pen = 0.0_f32;

    for tri in tris {
        if !aabb_overlap(tri.min, tri.max, qmin, qmax) {
            continue;
        }
        if let Some((normal, pen, point_m)) = capsule_triangle_contact(seg_a, seg_b, radius, tri)
            && dot3(delta, normal) < -1e-4
            && pen > best_pen
        {
            best_pen = pen;
            best = Some(CapsuleHit {
                fraction: 0.0,
                point_m,
                normal,
                penetration: pen,
            });
        }
    }
    best
}

#[inline]
fn capsule_triangle_contact(
    seg_a: [f32; 3],
    seg_b: [f32; 3],
    radius: f32,
    tri: &TriSample,
) -> Option<([f32; 3], f32, [f32; 3])> {
    let qmin = [
        seg_a[0].min(seg_b[0]) - radius,
        seg_a[1].min(seg_b[1]) - radius,
        seg_a[2].min(seg_b[2]) - radius,
    ];
    let qmax = [
        seg_a[0].max(seg_b[0]) + radius,
        seg_a[1].max(seg_b[1]) + radius,
        seg_a[2].max(seg_b[2]) + radius,
    ];
    if !aabb_overlap(tri.min, tri.max, qmin, qmax) {
        return None;
    }

    let (best_seg, best_tri, d2) =
        closest_points_segment_triangle(seg_a, seg_b, tri.p0, tri.p1, tri.p2, tri.normal);
    if d2 >= radius * radius {
        return None;
    }

    let diff = sub3(best_seg, best_tri);
    let side = dot3(diff, tri.normal);
    if side > 1e-6 {
        let dist = d2.sqrt();
        let normal = if dist > 1e-6 {
            scale3(diff, 1.0 / dist)
        } else {
            tri.normal
        };
        return Some((normal, radius - dist, best_tri));
    }

    // 仅当胶囊段中心穿透到三角形投影内部且处于浅层背面时按外法线推出，防止墙角边线粘滞或背面吸附。
    if point_projects_inside_triangle(best_seg, tri.p0, tri.p1, tri.p2, tri.normal) {
        let signed_d = dot3(sub3(best_seg, tri.p0), tri.normal);
        if signed_d > -radius {
            return Some((tri.normal, radius - signed_d, best_tri));
        }
    }
    None
}

#[inline]
fn point_projects_inside_triangle(
    p: [f32; 3],
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    normal: [f32; 3],
) -> bool {
    let e0 = sub3(b, a);
    let e1 = sub3(c, b);
    let e2 = sub3(a, c);
    let d0 = dot3(cross3(e0, sub3(p, a)), normal);
    let d1 = dot3(cross3(e1, sub3(p, b)), normal);
    let d2 = dot3(cross3(e2, sub3(p, c)), normal);
    d0 >= -1e-4 && d1 >= -1e-4 && d2 >= -1e-4
}

fn closest_points_segment_triangle(
    seg_a: [f32; 3],
    seg_b: [f32; 3],
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    normal: [f32; 3],
) -> ([f32; 3], [f32; 3], f32) {
    let da = dot3(sub3(seg_a, p0), normal);
    let db = dot3(sub3(seg_b, p0), normal);
    if (da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0) {
        let t = da / (da - db);
        let p_plane = add3(seg_a, scale3(sub3(seg_b, seg_a), t));
        if point_projects_inside_triangle(p_plane, p0, p1, p2, normal) {
            return (p_plane, p_plane, 0.0);
        }
    }

    let qa = closest_point_on_triangle(seg_a, p0, p1, p2);
    let mut best_seg = seg_a;
    let mut best_tri = qa;
    let mut best_d2 = dist_sq3(seg_a, qa);

    let qb = closest_point_on_triangle(seg_b, p0, p1, p2);
    let d2_b = dist_sq3(seg_b, qb);
    if d2_b < best_d2 {
        best_d2 = d2_b;
        best_seg = seg_b;
        best_tri = qb;
    }

    for (e0, e1) in [(p0, p1), (p1, p2), (p2, p0)] {
        let (cs, ct, d2_e) = closest_points_segments(seg_a, seg_b, e0, e1);
        if d2_e < best_d2 {
            best_d2 = d2_e;
            best_seg = cs;
            best_tri = ct;
        }
    }

    (best_seg, best_tri, best_d2)
}

#[inline]
fn closest_point_on_triangle(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return add3(a, scale3(ab, v));
    }

    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return add3(a, scale3(ac, w));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return add3(b, scale3(sub3(c, b), w));
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    add3(a, add3(scale3(ab, v), scale3(ac, w)))
}

#[inline]
fn closest_points_segments(
    p1: [f32; 3],
    q1: [f32; 3],
    p2: [f32; 3],
    q2: [f32; 3],
) -> ([f32; 3], [f32; 3], f32) {
    const EPS: f32 = 1e-12;
    let d1 = sub3(q1, p1);
    let d2 = sub3(q2, p2);
    let r = sub3(p1, p2);
    let a = dot3(d1, d1);
    let e = dot3(d2, d2);
    let f = dot3(d2, r);

    let (s, t) = if a <= EPS && e <= EPS {
        (0.0, 0.0)
    } else if a <= EPS {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = dot3(d1, r);
        if e <= EPS {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = dot3(d1, d2);
            let denom = a * e - b * b;
            let mut s = if denom != 0.0 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };

    let c1 = add3(p1, scale3(d1, s));
    let c2 = add3(p2, scale3(d2, t));
    (c1, c2, dist_sq3(c1, c2))
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dist_sq3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d = sub3(a, b);
    dot3(d, d)
}

#[cfg(test)]
mod tests {
    use mesher::{ChunkNeighborhood, SurfaceScratch, extract_surface};
    use voxel::{BlockId, ChunkData, LocalPos, VoxelSample};

    use super::*;

    #[test]
    fn chunk_collider_shares_arc_zero_copy_and_raycast_hits_block_with_exact_voxels() {
        let mut edit = ChunkData::uniform(VoxelSample::AIR).edit();
        edit.set_block(LocalPos::new(4, 5, 6).unwrap().index(), BlockId(1));
        let chunk = edit.finish();
        let mut scratch = SurfaceScratch::default();
        let geom = Arc::new(extract_surface(
            &ChunkNeighborhood::new(&chunk),
            &mut scratch,
        ));

        let mut world = WorldCollider::new();
        let coord = ChunkCoord::new(0, 0, 0);
        world.upsert(coord, Arc::clone(&geom));
        assert!(Arc::ptr_eq(world.get(coord).unwrap().geometry(), &geom));

        // 方块 (4,5,6) 位于世界米坐标 [2.0..2.5, 2.5..3.0, 3.0..3.5]。
        let hit = world
            .raycast([2.25, 4.0, 3.25], [0.0, -1.0, 0.0], 8.0)
            .expect("射线应命中硬方块顶面");
        assert!(hit.is_block);
        assert!((hit.distance - 1.0).abs() < 1e-4);
        assert_eq!(hit.normal, [0.0, 1.0, 0.0]);
        assert_eq!(hit.hit_voxel, [4, 5, 6]);
        assert_eq!(hit.place_voxel, [4, 6, 6]);
    }

    #[test]
    fn lazy_bvh_builds_only_for_touched_chunks_and_resets_on_upsert_or_remove() {
        let mut edit = ChunkData::uniform(VoxelSample::AIR).edit();
        edit.set_block(LocalPos::new(16, 16, 16).unwrap().index(), BlockId(1));
        let chunk = edit.finish();
        let mut scratch = SurfaceScratch::default();
        let geom = Arc::new(extract_surface(
            &ChunkNeighborhood::new(&chunk),
            &mut scratch,
        ));

        let mut world = WorldCollider::new();
        let c0 = ChunkCoord::new(0, 0, 0);
        let c1 = ChunkCoord::new(3, 0, 0);
        let c2 = ChunkCoord::new(0, 3, 0);
        world.upsert(c0, Arc::clone(&geom));
        world.upsert(c1, Arc::clone(&geom));
        world.upsert(c2, Arc::clone(&geom));
        assert_eq!(world.len(), 3);
        assert_eq!(world.built_bvh_count(), 0);

        // 射线仅穿过 c0：只懒建 c0 的 BVH，未触及的 c1/c2 保持零构建。
        let hit = world
            .raycast([8.25, 12.0, 8.25], [0.0, -1.0, 0.0], 8.0)
            .expect("应命中 c0 内硬方块");
        assert!(hit.is_block);
        assert_eq!(world.built_bvh_count(), 1);

        // 同 Arc 重复 upsert 跳过以保留已懒建的 BVH；替换为新几何体 Arc 后立即重置其懒建槽位。
        world.upsert(c0, Arc::clone(&geom));
        assert_eq!(world.built_bvh_count(), 1);
        world.upsert(c0, Arc::new((*geom).clone()));
        assert_eq!(world.built_bvh_count(), 0);

        // 胶囊重叠仅触及 c1：只懒建 c1 的 BVH。
        let (push, _) = world.resolve_capsule_overlaps([56.25, 8.3, 8.25], [56.25, 9.5, 8.25], 0.3);
        assert!(push[1] > 0.0);
        assert_eq!(world.built_bvh_count(), 1);

        assert!(world.remove(c1).is_some());
        assert_eq!(world.built_bvh_count(), 0);
        assert_eq!(world.len(), 2);
    }
}
