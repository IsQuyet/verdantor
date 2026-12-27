import bevy_pbr::prepass::io as prepass_io;
import bevy_pbr::render::view_transformations::position_world_to_clip;
@if(!TERRAIN_ARENA_PULLING)
import bevy_pbr::render::mesh_functions;
@if(MOTION_VECTOR_PREPASS)
import bevy_pbr::prepass::bindings as prepass_bindings;
@if(MOTION_VECTOR_PREPASS)
import bevy_pbr::render::mesh_view_bindings::view;

const PACKED_POS_MIN: f32 = -1.5;
const PACKED_POS_SPAN: f32 = 20.0;
const OCT_NORMAL_MAX: f32 = 2047.0;

@if(TERRAIN_ARENA_PULLING)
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

@if(TERRAIN_ARENA_PULLING)
struct TerrainFrameUniform {
    rebase_shift: vec4<f32>,
    anchor_lo: vec4<u32>,
    anchor_hi: vec4<i32>,
}

@if(TERRAIN_ARENA_PULLING)
@group(2) @binding(0) var<storage, read> terrain_slots: array<TerrainSlot>;
@if(TERRAIN_ARENA_PULLING)
@group(2) @binding(1) var<storage, read> terrain_vertices: array<vec4<u32>>;
@if(TERRAIN_ARENA_PULLING)
@group(2) @binding(2) var<uniform> terrain_frame: TerrainFrameUniform;

@if(TERRAIN_ARENA_PULLING)
fn sub_i64_to_f32(a_lo: u32, a_hi: i32, b_lo: u32, b_hi: i32) -> f32 {
    let diff_lo = a_lo - b_lo;
    let borrow = select(0, 1, a_lo < b_lo);
    let diff_hi = a_hi - b_hi - borrow;
    let diff_hi_adj = diff_hi + select(0, 1, (diff_lo & 0x80000000u) != 0u);
    return f32(diff_hi_adj) * 4294967296.0 + f32(bitcast<i32>(diff_lo));
}

@if(TERRAIN_ARENA_PULLING)
fn slot_translation_rel_anchor(slot: TerrainSlot) -> vec3<f32> {
    let rx = sub_i64_to_f32(slot.chunk_l0_lo.x, slot.chunk_l0_hi.x, terrain_frame.anchor_lo.x, terrain_frame.anchor_hi.x);
    let ry = sub_i64_to_f32(slot.chunk_l0_lo.y, slot.chunk_l0_hi.y, terrain_frame.anchor_lo.y, terrain_frame.anchor_hi.y);
    let rz = sub_i64_to_f32(slot.chunk_l0_lo.z, slot.chunk_l0_hi.z, terrain_frame.anchor_lo.z, terrain_frame.anchor_hi.z);
    return vec3<f32>(rx, ry, rz) * 16.0;
}

struct TerrainPrepassVertex {
    @builtin(instance_index) instance_index: u32,
@if(TERRAIN_ARENA_PULLING)
    @builtin(vertex_index) vertex_index: u32,
@else
    @location(0) packed: vec4<u32>,
}

fn unpack_local_pos(packed: vec4<u32>) -> vec3<f32> {
    let q = vec3<f32>(
        f32(packed.x & 0xFFFFu),
        f32(packed.x >> 16u),
        f32(packed.y & 0xFFFFu),
    );
    return vec3<f32>(PACKED_POS_MIN) + (q / 65535.0) * PACKED_POS_SPAN;
}

@if(NORMAL_PREPASS_OR_DEFERRED_PREPASS)
fn decode_octahedral_normal(packed: vec4<u32>) -> vec3<f32> {
    let qx = f32(i32(packed.w & 0xFFFu) - 2047);
    let qy = f32(i32((packed.w >> 12u) & 0xFFFu) - 2047);
    let e = clamp(vec2<f32>(qx, qy) / OCT_NORMAL_MAX, vec2<f32>(-1.0), vec2<f32>(1.0));
    var n = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    let t = max(-n.z, 0.0);
    let w = select(vec2<f32>(t), vec2<f32>(-t), n.xy >= vec2<f32>(0.0));
    return normalize(vec3<f32>(n.xy + w, n.z));
}

@vertex
fn vertex(in: TerrainPrepassVertex) -> prepass_io::VertexOutput {
    var out: prepass_io::VertexOutput;
@if(TERRAIN_ARENA_PULLING) {
    let slot = terrain_slots[in.instance_index];
    let packed = terrain_vertices[slot.first_vertex + in.vertex_index];
    let local_pos = unpack_local_pos(packed);
    let world_pos = slot_translation_rel_anchor(slot) + local_pos * slot.local_aabb_min.w;
    out.world_position = vec4<f32>(world_pos, 1.0);
    out.position = position_world_to_clip(out.world_position.xyz);
@if(UNCLIPPED_DEPTH_ORTHO_EMULATION) {
    out.unclipped_depth = out.position.z;
    out.position.z = min(out.position.z, 1.0);
}
@if(NORMAL_PREPASS_OR_DEFERRED_PREPASS) {
    out.world_normal = decode_octahedral_normal(packed);
}
@if(MOTION_VECTOR_PREPASS) {
    // 地形区块在浮动原点之间静态驻留；重基准帧加上 terrain_frame.rebase_shift 还原至上一帧原点坐标，消除 TAA 假运动拖影。
    out.previous_world_position = vec4<f32>(world_pos + terrain_frame.rebase_shift.xyz, 1.0);
}
}
@if(!TERRAIN_ARENA_PULLING) {
    let local_pos = unpack_local_pos(in.packed);
    let world_from_local = mesh_functions::get_world_from_local(in.instance_index);
    out.world_position = mesh_functions::mesh_position_local_to_world(
        world_from_local,
        vec4<f32>(local_pos, 1.0),
    );
    out.position = position_world_to_clip(out.world_position.xyz);
@if(UNCLIPPED_DEPTH_ORTHO_EMULATION) {
    out.unclipped_depth = out.position.z;
    out.position.z = min(out.position.z, 1.0);
}
@if(NORMAL_PREPASS_OR_DEFERRED_PREPASS) {
    let local_normal = decode_octahedral_normal(in.packed);
    out.world_normal = mesh_functions::mesh_normal_local_to_world(local_normal, in.instance_index);
}
@if(MOTION_VECTOR_PREPASS) {
    let prev_world_from_local = mesh_functions::get_previous_world_from_local(in.instance_index);
    out.previous_world_position = mesh_functions::mesh_position_local_to_world(
        prev_world_from_local,
        vec4<f32>(local_pos, 1.0),
    );
}
@if(VERTEX_OUTPUT_INSTANCE_INDEX)
    out.instance_index = in.instance_index;
@if(VISIBILITY_RANGE_DITHER)
    out.visibility_range_dither = mesh_functions::get_visibility_range_dither_level(
        in.instance_index,
        world_from_local[3],
    );
}
    return out;
}

@if(PREPASS_FRAGMENT)
@fragment
fn fragment(in: prepass_io::VertexOutput) -> prepass_io::FragmentOutput {
    var out: prepass_io::FragmentOutput;
@if(NORMAL_PREPASS) {
    out.normal = vec4<f32>(in.world_normal * 0.5 + vec3<f32>(0.5), 1.0);
}
@if(UNCLIPPED_DEPTH_ORTHO_EMULATION) {
    out.frag_depth = in.unclipped_depth;
}
@if(TERRAIN_ARENA_PULLING && MOTION_VECTOR_PREPASS) {
    let clip_t = view.unjittered_clip_from_world * in.world_position;
    let clip_p = clip_t.xy / clip_t.w;
    let prev_clip_t = prepass_bindings::previous_view_uniforms.unjittered_clip_from_world * in.previous_world_position;
    let prev_clip_p = prev_clip_t.xy / prev_clip_t.w;
    out.motion_vector = (clip_p - prev_clip_p) * vec2<f32>(0.5, -0.5);
}
    return out;
}
