// 槽位与帧布局、整数减法与两个顶点着色器一致。只有历史投影需要补偿重基准。
struct TerrainSlot {
    chunk_l0_lo: vec4<u32>,
    chunk_l0_hi: vec4<i32>,
    local_aabb_min: vec4<f32>,
    local_aabb_max: vec4<f32>,
    pool_ids: u32,
    first_vertex: u32,
    first_index: u32,
    index_count: u32,
    flags: u32,
    lod_level: u32,
    pad0: u32,
    pad1: u32,
}

struct TerrainFrameUniform {
    rebase_shift: vec4<f32>,
    anchor_lo: vec4<u32>,
    anchor_hi: vec4<i32>,
}

struct CullView {
    planes: array<vec4<f32>, 6>,
    slot_limit: u32,
    bucket_count: u32,
    flags: u32,
    padding: u32,
    clip_from_world: mat4x4<f32>,
}

struct DrawIndexedIndirectArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
}

const FLAG_ACTIVE = 1u;
const FLAG_INDEX_U32 = 2u;
const FLAG_CASTS_SHADOW = 4u;
const SKIP_NEAR_PLANE = 1u;
const REQUIRE_CASTS_SHADOW = 2u;
const FIXED_COUNT = 4u;
const RETEST = 8u;

@group(0) @binding(0) var<storage, read> terrain_slots: array<TerrainSlot>;
@group(0) @binding(1) var<uniform> terrain_frame: TerrainFrameUniform;
@group(0) @binding(2) var<uniform> view: CullView;
// 每桶 (pool_ids, 索引格式位, 起始命令序号, 容量)，按前两项升序。
@group(0) @binding(3) var<storage, read> buckets: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> args: array<DrawIndexedIndirectArgs>;
@group(0) @binding(5) var<storage, read_write> counts: array<atomic<u32>>;
struct Candidates {
    count: atomic<u32>,
    ids: array<u32>,
}
@group(0) @binding(6) var<storage, read_write> candidates: Candidates;
@group(0) @binding(7) var hiz: texture_2d<f32>;
@group(0) @binding(8) var<storage, read_write> visibility: array<atomic<u32>>;

fn sub_i64_to_f32(a_lo: u32, a_hi: i32, b_lo: u32, b_hi: i32) -> f32 {
    let diff_lo = a_lo - b_lo;
    let borrow = select(0, 1, a_lo < b_lo);
    let diff_hi = a_hi - b_hi - borrow;
    let diff_hi_adj = diff_hi + select(0, 1, (diff_lo & 0x80000000u) != 0u);
    return f32(diff_hi_adj) * 4294967296.0 + f32(bitcast<i32>(diff_lo));
}

fn slot_translation_rel_anchor(slot: TerrainSlot) -> vec3<f32> {
    let rx = sub_i64_to_f32(slot.chunk_l0_lo.x, slot.chunk_l0_hi.x, terrain_frame.anchor_lo.x, terrain_frame.anchor_hi.x);
    let ry = sub_i64_to_f32(slot.chunk_l0_lo.y, slot.chunk_l0_hi.y, terrain_frame.anchor_lo.y, terrain_frame.anchor_hi.y);
    let rz = sub_i64_to_f32(slot.chunk_l0_lo.z, slot.chunk_l0_hi.z, terrain_frame.anchor_lo.z, terrain_frame.anchor_hi.z);
    return vec3<f32>(rx, ry, rz) * 16.0;
}

fn visible(slot: TerrainSlot) -> bool {
    if (view.flags & REQUIRE_CASTS_SHADOW) != 0u && (slot.flags & FLAG_CASTS_SHADOW) == 0u {
        return false;
    }
    let origin = slot_translation_rel_anchor(slot);
    let lo = origin + slot.local_aabb_min.xyz * slot.local_aabb_min.w;
    let hi = origin + slot.local_aabb_max.xyz * slot.local_aabb_min.w;
    let n = select(6u, 5u, (view.flags & SKIP_NEAR_PLANE) != 0u);
    for (var i = 0u; i < n; i++) {
        let p = view.planes[i];
        let v = select(lo, hi, p.xyz >= vec3<f32>(0.0));
        if p.x * v.x + p.y * v.y + p.z * v.z + p.w < 0.0 {
            return false;
        }
    }
    return true;
}

fn emit(id: u32, slot: TerrainSlot, keep: bool) {
    // 固定次数 MDI 首遍对每个活跃槽写一条命令。复检只追加可见块，其余命令已清零。
    if !keep && (view.flags & (FIXED_COUNT | RETEST)) != FIXED_COUNT { return; }

    let fmt = slot.flags & FLAG_INDEX_U32;
    var left = 0u;
    var right = view.bucket_count;
    while left < right {
        let mid = (left + right) / 2u;
        let b = buckets[mid];
        if b.x == slot.pool_ids && b.y == fmt {
            let idx = atomicAdd(&counts[mid], 1u);
            if idx < b.w {
                args[b.z + idx] = DrawIndexedIndirectArgs(
                    slot.index_count, u32(keep), slot.first_index, 0, id);
            }
            return;
        }
        if b.x < slot.pool_ids || (b.x == slot.pool_ids && b.y < fmt) {
            left = mid + 1u;
        } else {
            right = mid;
        }
    }
}

// 阴影、无历史和仅支持四个存储绑定的设备只使用此入口。
@compute @workgroup_size(64)
fn cull(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= view.slot_limit { return; }
    let slot = terrain_slots[id.x];
    if (slot.flags & FLAG_ACTIVE) == 0u || slot.index_count == 0u { return; }
    emit(id.x, slot, visible(slot));
}

fn occluded(slot: TerrainSlot, shift: vec3<f32>) -> bool {
    let origin = slot_translation_rel_anchor(slot);
    let lo = origin + slot.local_aabb_min.xyz * slot.local_aabb_min.w;
    let hi = origin + slot.local_aabb_max.xyz * slot.local_aabb_min.w;
    var uv_min = vec2(1.0);
    var uv_max = vec2(0.0);
    var nearest = 0.0;
    for (var i = 0u; i < 8u; i++) {
        let corner = select(lo, hi, (vec3(i) & vec3(1u, 2u, 4u)) != vec3(0u));
        let clip = view.clip_from_world * vec4(corner + shift, 1.0);
        // Reverse-Z 无限远透视的 clip.z 即 near。跨近面、视点后方均放行。
        if clip.w <= 0.0 || clip.z >= clip.w { return false; }
        let ndc = clip.xyz / clip.w;
        let uv = ndc.xy * vec2(0.5, -0.5) + 0.5;
        uv_min = min(uv_min, uv);
        uv_max = max(uv_max, uv);
        nearest = max(nearest, ndc.z);
    }
    // 屏外区域没有可靠深度，尤其是快速转身时上一帧视野之外的块。
    if any(uv_min < vec2(0.0)) || any(uv_max > vec2(1.0)) { return false; }
    let size = textureDimensions(hiz);
    // 两端各扩一格，覆盖像素边界舍入。以整数坐标选择最细的完整覆盖层。
    var a = vec2<u32>(uv_min * vec2<f32>(size));
    a = max(a, vec2(1u)) - 1u;
    var b = min(vec2<u32>(uv_max * vec2<f32>(size)) + 1u, size - 1u);
    var level = 0u;
    while any(b - a >= vec2(4u)) {
        a >>= vec2(1u);
        b >>= vec2(1u);
        level++;
    }
    var farthest = 1.0;
    for (var y = a.y; y <= b.y; y++) {
        for (var x = a.x; x <= b.x; x++) {
            farthest = min(farthest, textureLoad(hiz, vec2(x, y), level).x);
        }
    }
    return nearest < farthest;
}

fn mark_visibility(slot_id: u32, frustum_vis: bool, hiz_vis: bool) {
    let shift = (slot_id & 15u) * 2u;
    var bits = 0u;
    if frustum_vis {
        bits |= 1u << shift;
    }
    if hiz_vis {
        bits |= 2u << shift;
    }
    if bits != 0u {
        atomicOr(&visibility[slot_id >> 4u], bits);
    }
}

@compute @workgroup_size(64)
fn occlusion(@builtin(global_invocation_id) id: vec3<u32>) {
    if (view.flags & RETEST) != 0u {
        if id.x >= atomicLoad(&candidates.count) { return; }
        let index = candidates.ids[id.x];
        let slot = terrain_slots[index];
        let pass_retest = !occluded(slot, vec3(0.0));
        if pass_retest {
            mark_visibility(index, false, true);
        }
        emit(index, slot, pass_retest);
        return;
    }
    if id.x >= view.slot_limit { return; }
    let slot = terrain_slots[id.x];
    if (slot.flags & FLAG_ACTIVE) == 0u || slot.index_count == 0u { return; }
    var keep = visible(slot);
    if keep {
        let is_occluded = occluded(slot, terrain_frame.rebase_shift.xyz);
        if is_occluded {
            candidates.ids[atomicAdd(&candidates.count, 1u)] = id.x;
            keep = false;
        }
        mark_visibility(id.x, true, !is_occluded);
    }
    emit(id.x, slot, keep);
}
