// 槽位与帧布局、整数减法与两个顶点着色器一致。先相减再转浮点，重基准不叠加上一帧偏移。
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

@group(0) @binding(0) var<storage, read> terrain_slots: array<TerrainSlot>;
@group(0) @binding(1) var<uniform> terrain_frame: TerrainFrameUniform;
@group(0) @binding(2) var<uniform> view: CullView;
// 每桶 (pool_ids, 索引格式位, 起始命令序号, 容量)，按前两项升序。
@group(0) @binding(3) var<storage, read> buckets: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> args: array<DrawIndexedIndirectArgs>;
@group(0) @binding(5) var<storage, read_write> counts: array<atomic<u32>>;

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

@compute @workgroup_size(64)
fn cull(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= view.slot_limit { return; }
    let slot = terrain_slots[id.x];
    if (slot.flags & FLAG_ACTIVE) == 0u || slot.index_count == 0u { return; }

    let keep = visible(slot);
    // 固定次数 MDI 对每个活跃候选写一条命令，确保上一帧结果不会残留。
    if !keep && (view.flags & FIXED_COUNT) == 0u { return; }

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
                    slot.index_count, u32(keep), slot.first_index, 0, id.x);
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
