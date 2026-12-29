import bevy_pbr::render::{
    forward_io,
    mesh_view_bindings::view,
    view_transformations::position_world_to_clip,
    pbr_functions::{alpha_discard, apply_pbr_lighting, calculate_view, main_pass_post_lighting_processing},
    pbr_types::STANDARD_MATERIAL_FLAGS_UNLIT_BIT,
};
import bevy_pbr::render::pbr_types;
@if(TERRAIN_ARENA_PULLING)
import bevy_pbr::render::mesh_types;
@if(!TERRAIN_ARENA_PULLING)
import bevy_pbr::render::{
    mesh_functions,
    pbr_fragment::pbr_input_from_standard_material,
};
@if(!TERRAIN_ARENA_PULLING)
import bevy_pbr::decal::clustered::apply_decals;
@if(!TERRAIN_ARENA_PULLING && VISIBILITY_RANGE_DITHER)
import bevy_pbr::render::pbr_functions::visibility_range_dither;

struct TerrainUniform {
    world_offset: vec4<f32>,
    sky_ambient_color: vec4<f32>,
    cave_ambient_color: vec4<f32>,
    light_vol_center_local: vec4<f32>,
    light_vol_half_extents: vec4<f32>,
    light_vol_anchor_wrap: vec4<f32>,
}

struct MaterialGpuParams {
    base_color_roughness: vec4<f32>,
    uv_scale: f32,
    texture_layer: u32,
    map_flags: u32,
    emissive_packed: u32,
}

struct MaterialTable {
    entries: array<MaterialGpuParams, 256>,
}

struct MaterialSlotMap {
    natural_to_slot: array<vec4<u32>, 64>,
    block_to_slot: array<vec4<u32>, 64>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<storage, read> terrain_uniform: TerrainUniform;
@group(constants::MATERIAL_BIND_GROUP) @binding(101) var<uniform> material_table: MaterialTable;
@group(constants::MATERIAL_BIND_GROUP) @binding(102) var<uniform> slot_map: MaterialSlotMap;
@group(constants::MATERIAL_BIND_GROUP) @binding(103) var albedo_array: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(104) var terrain_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(105) var normal_array: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(107) var orm_array: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(108) var light_volume: texture_3d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(109) var light_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(110) var light_valid_volume: texture_3d<f32>;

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

struct TerrainVertex {
    @builtin(instance_index) instance_index: u32,
@if(TERRAIN_ARENA_PULLING)
    @builtin(vertex_index) vertex_index: u32,
@else
    @location(0) packed: vec4<u32>,
}

struct TerrainVertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_position: vec4<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(6) @interpolate(flat) instance_index: u32,
@if(!TERRAIN_ARENA_PULLING && VISIBILITY_RANGE_DITHER)
    @location(7) @interpolate(flat) visibility_range_dither: i32,
    @location(8) @interpolate(flat) mat_ids: vec4<u32>,
    @location(9) mat_weights: vec4<f32>,
    @location(10) @interpolate(flat) is_block: u32,
}

const PACKED_POS_MIN: f32 = -1.5;
const PACKED_POS_SPAN: f32 = 20.0;
const OCT_NORMAL_MAX: f32 = 2047.0;
const MAT_WEIGHT_MAX_U32: u32 = 127u;
const MAT_WEIGHT_MAX_F32: f32 = 127.0;

fn unpack_local_pos(packed: vec4<u32>) -> vec3<f32> {
    let q = vec3<f32>(
        f32(packed.x & 0xFFFFu),
        f32(packed.x >> 16u),
        f32(packed.y & 0xFFFFu),
    );
    return vec3<f32>(PACKED_POS_MIN) + (q / 65535.0) * PACKED_POS_SPAN;
}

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
fn vertex(in: TerrainVertex) -> TerrainVertexOutput {
    var out: TerrainVertexOutput;
@if(TERRAIN_ARENA_PULLING) {
    // 槽位在 draw_indexed(..., first_instance = slot_id) 中直传为 @builtin(instance_index)。
    let slot = terrain_slots[in.instance_index];
    let packed = terrain_vertices[slot.first_vertex + in.vertex_index];
    let local_pos = unpack_local_pos(packed);
    let local_normal = decode_octahedral_normal(packed);
    let world_pos = slot_translation_rel_anchor(slot) + local_pos * slot.local_aabb_min.w;
    out.world_position = vec4<f32>(world_pos, 1.0);
    out.position = position_world_to_clip(out.world_position.xyz);
    out.world_normal = local_normal;
    out.instance_index = in.instance_index;
    let is_block = (packed.y >> 30u) & 1u;
    out.is_block = is_block;
    if is_block != 0u {
        out.mat_ids = vec4<u32>(packed.z, 0u, 0u, 0u);
        out.mat_weights = vec4<f32>(1.0, 0.0, 0.0, 0.0);
    } else {
        let raw_ids = packed.z;
        out.mat_ids = vec4<u32>(
            raw_ids & 0xFFu,
            (raw_ids >> 8u) & 0xFFu,
            (raw_ids >> 16u) & 0xFFu,
            (raw_ids >> 24u) & 0xFFu,
        );
        let w0 = (packed.y >> 16u) & MAT_WEIGHT_MAX_U32;
        let w1 = (packed.y >> 23u) & MAT_WEIGHT_MAX_U32;
        let w2 = (packed.w >> 24u) & MAT_WEIGHT_MAX_U32;
        let w3 = MAT_WEIGHT_MAX_U32 - min(w0 + w1 + w2, MAT_WEIGHT_MAX_U32);
        out.mat_weights = vec4<f32>(f32(w0), f32(w1), f32(w2), f32(w3)) / MAT_WEIGHT_MAX_F32;
    }
}
@if(!TERRAIN_ARENA_PULLING) {
    let packed = in.packed;
    let local_pos = unpack_local_pos(packed);
    let local_normal = decode_octahedral_normal(packed);
    let world_from_local = mesh_functions::get_world_from_local(in.instance_index);
    out.world_position = mesh_functions::mesh_position_local_to_world(
        world_from_local,
        vec4<f32>(local_pos, 1.0),
    );
    out.position = position_world_to_clip(out.world_position.xyz);
    out.world_normal = mesh_functions::mesh_normal_local_to_world(local_normal, in.instance_index);
    out.instance_index = in.instance_index;
    @if(VISIBILITY_RANGE_DITHER)
    out.visibility_range_dither = mesh_functions::get_visibility_range_dither_level(
        in.instance_index,
        world_from_local[3],
    );
    let is_block = (packed.y >> 30u) & 1u;
    out.is_block = is_block;
    if is_block != 0u {
        out.mat_ids = vec4<u32>(packed.z, 0u, 0u, 0u);
        out.mat_weights = vec4<f32>(1.0, 0.0, 0.0, 0.0);
    } else {
        let raw_ids = packed.z;
        out.mat_ids = vec4<u32>(
            raw_ids & 0xFFu,
            (raw_ids >> 8u) & 0xFFu,
            (raw_ids >> 16u) & 0xFFu,
            (raw_ids >> 24u) & 0xFFu,
        );
        let w0 = (packed.y >> 16u) & MAT_WEIGHT_MAX_U32;
        let w1 = (packed.y >> 23u) & MAT_WEIGHT_MAX_U32;
        let w2 = (packed.w >> 24u) & MAT_WEIGHT_MAX_U32;
        let w3 = MAT_WEIGHT_MAX_U32 - min(w0 + w1 + w2, MAT_WEIGHT_MAX_U32);
        out.mat_weights = vec4<f32>(f32(w0), f32(w1), f32(w2), f32(w3)) / MAT_WEIGHT_MAX_F32;
    }
}
    return out;
}

/// 沿几何法线外推 0.5m 后执行 2-tap 硬件三线性遮挡感知采样（与 8 角点防穿墙插值数学等价）。
/// 越出 256m × 192m × 256m 环形光照体窗口时基于几何法线 `geom_n.y` 执行平滑半球天光衰减回退（仅对朝下倒悬/底面压暗至 0.12，露天水平与垂直崖壁保持 1.0）。
fn sample_voxel_light(local_pos: vec3<f32>, geom_n: vec3<f32>) -> vec4<f32> {
    let p_local = local_pos + geom_n * 0.5;
    let half_ext = terrain_uniform.light_vol_half_extents.xyz;
    let norm_d = abs(p_local - terrain_uniform.light_vol_center_local.xyz) / half_ext;
    let edge = max(norm_d.x, max(norm_d.y, norm_d.z));
    let hemi_sky = mix(0.12, 1.0, smoothstep(-0.60, 0.0, geom_n.y));
    let oob_light = vec4<f32>(0.0, 0.0, 0.0, hemi_sky);
    if edge >= 0.99 {
        return oob_light;
    }
    let vol_size = half_ext * 2.0;
    let uvw = (p_local + terrain_uniform.light_vol_anchor_wrap.xyz) / vol_size;
    let raw_light = textureSampleLevel(light_volume, light_sampler, uvw, 0.0);
    let valid_w = textureSampleLevel(light_valid_volume, light_sampler, uvw, 0.0).r;
    let sampled = select(vec4<f32>(0.0, 0.0, 0.0, 0.0), raw_light / valid_w, valid_w > 1e-4);
    let fade = smoothstep(0.88, 0.99, edge);
    return mix(sampled, oob_light, fade);
}

const MAT_FLAG_HAS_ALBEDO: u32 = 1u << 0u;
const MAT_FLAG_HAS_NORMAL: u32 = 1u << 1u;
const MAT_FLAG_HAS_ROUGHNESS_MAP: u32 = 1u << 2u;
const MAT_FLAG_HAS_AO_MAP: u32 = 1u << 3u;
const MAT_FLAG_HAS_ORM: u32 = MAT_FLAG_HAS_ROUGHNESS_MAP | MAT_FLAG_HAS_AO_MAP;

struct PbrEval {
    albedo: vec3<f32>,
    world_normal: vec3<f32>,
    roughness: f32,
    ao: f32,
    emissive: vec3<f32>,
}

fn unpack_emissive_rgb(packed: u32) -> vec3<f32> {
    return vec3<f32>(
        f32((packed >> 16u) & 0xFFu),
        f32((packed >> 8u) & 0xFFu),
        f32(packed & 0xFFu),
    ) / 255.0;
}

fn modulate_emissive(params: MaterialGpuParams, albedo: vec3<f32>, ao: f32) -> vec3<f32> {
    if params.emissive_packed == 0u {
        return vec3<f32>(0.0);
    }
    let raw = unpack_emissive_rgb(params.emissive_packed);
    if (params.map_flags & MAT_FLAG_HAS_ALBEDO) != 0u {
        let luma = dot(albedo, vec3<f32>(0.299, 0.587, 0.114));
        let mask = smoothstep(0.08, 0.55, luma);
        return raw * mask;
    }
    return raw * mix(0.85, 1.12, ao);
}

struct PlaneSample {
    albedo: vec3<f32>,
    normal_t: vec3<f32>,
    roughness: f32,
    ao: f32,
}

fn select_uvec4_lane(v: vec4<u32>, lane: u32) -> u32 {
    let lo = select(v.x, v.y, (lane & 1u) != 0u);
    let hi = select(v.z, v.w, (lane & 1u) != 0u);
    return select(lo, hi, (lane & 2u) != 0u);
}

fn lookup_natural_slot(nat_id: u32) -> u32 {
    let clamped = select(0u, nat_id, nat_id < 256u);
    return select_uvec4_lane(slot_map.natural_to_slot[clamped >> 2u], clamped & 3u);
}

fn lookup_block_slot(block_id: u32) -> u32 {
    let clamped = select(0u, block_id, block_id < 256u);
    return select_uvec4_lane(slot_map.block_to_slot[clamped >> 2u], clamped & 3u);
}

fn sample_plane_pbr(
    params: MaterialGpuParams,
    uv: vec2<f32>,
    ddx_uv: vec2<f32>,
    ddy_uv: vec2<f32>,
    sample_normal: bool,
) -> PlaneSample {
    var albedo = params.base_color_roughness.rgb;
    if (params.map_flags & MAT_FLAG_HAS_ALBEDO) != 0u {
        albedo = textureSampleGrad(
            albedo_array,
            terrain_sampler,
            uv,
            params.texture_layer,
            ddx_uv,
            ddy_uv,
        ).rgb;
    }

    var roughness = params.base_color_roughness.a;
    var ao = 1.0;
    if (params.map_flags & MAT_FLAG_HAS_ORM) != 0u {
        let orm = textureSampleGrad(
            orm_array,
            terrain_sampler,
            uv,
            params.texture_layer,
            ddx_uv,
            ddy_uv,
        );
        ao = orm.r;
        roughness = orm.g;
    }

    var normal_t = vec3<f32>(0.0, 0.0, 1.0);
    if sample_normal && (params.map_flags & MAT_FLAG_HAS_NORMAL) != 0u {
        let raw_n = textureSampleGrad(
            normal_array,
            terrain_sampler,
            uv,
            params.texture_layer,
            ddx_uv,
            ddy_uv,
        ).xyz;
        normal_t = raw_n * 2.0 - 1.0;
    }

    return PlaneSample(albedo, normal_t, roughness, ao);
}

fn sample_x_plane(
    params: MaterialGpuParams,
    world_pos: vec3<f32>,
    dpdx_w: vec3<f32>,
    dpdy_w: vec3<f32>,
    n: vec3<f32>,
    sample_normal: bool,
) -> PbrEval {
    let sx = select(-1.0, 1.0, n.x >= 0.0);
    let scale = params.uv_scale;
    let uv = vec2<f32>(world_pos.z * (-sx), -world_pos.y) * scale;
    let ddx_uv = vec2<f32>(dpdx_w.z * (-sx), -dpdx_w.y) * scale;
    let ddy_uv = vec2<f32>(dpdy_w.z * (-sx), -dpdy_w.y) * scale;
    let s = sample_plane_pbr(params, uv, ddx_uv, ddy_uv, sample_normal);
    let wn = vec3<f32>(n.x * s.normal_t.z, n.y + s.normal_t.y, n.z - sx * s.normal_t.x);
    return PbrEval(
        s.albedo,
        wn,
        s.roughness,
        s.ao,
        unpack_emissive_rgb(params.emissive_packed),
    );
}

fn sample_y_plane(
    params: MaterialGpuParams,
    world_pos: vec3<f32>,
    dpdx_w: vec3<f32>,
    dpdy_w: vec3<f32>,
    n: vec3<f32>,
    sample_normal: bool,
) -> PbrEval {
    let sy = select(-1.0, 1.0, n.y >= 0.0);
    let scale = params.uv_scale;
    let uv = vec2<f32>(world_pos.x, world_pos.z * sy) * scale;
    let ddx_uv = vec2<f32>(dpdx_w.x, dpdx_w.z * sy) * scale;
    let ddy_uv = vec2<f32>(dpdy_w.x, dpdy_w.z * sy) * scale;
    let s = sample_plane_pbr(params, uv, ddx_uv, ddy_uv, sample_normal);
    let wn = vec3<f32>(n.x + s.normal_t.x, n.y * s.normal_t.z, n.z - sy * s.normal_t.y);
    return PbrEval(
        s.albedo,
        wn,
        s.roughness,
        s.ao,
        unpack_emissive_rgb(params.emissive_packed),
    );
}

fn sample_z_plane(
    params: MaterialGpuParams,
    world_pos: vec3<f32>,
    dpdx_w: vec3<f32>,
    dpdy_w: vec3<f32>,
    n: vec3<f32>,
    sample_normal: bool,
) -> PbrEval {
    let sz = select(-1.0, 1.0, n.z >= 0.0);
    let scale = params.uv_scale;
    let uv = vec2<f32>(world_pos.x * sz, -world_pos.y) * scale;
    let ddx_uv = vec2<f32>(dpdx_w.x * sz, -dpdx_w.y) * scale;
    let ddy_uv = vec2<f32>(dpdy_w.x * sz, -dpdy_w.y) * scale;
    let s = sample_plane_pbr(params, uv, ddx_uv, ddy_uv, sample_normal);
    let wn = vec3<f32>(n.x + sz * s.normal_t.x, n.y + s.normal_t.y, n.z * s.normal_t.z);
    return PbrEval(
        s.albedo,
        wn,
        s.roughness,
        s.ao,
        unpack_emissive_rgb(params.emissive_packed),
    );
}

fn eval_material_box(
    slot: u32,
    world_pos: vec3<f32>,
    dpdx_w: vec3<f32>,
    dpdy_w: vec3<f32>,
    n: vec3<f32>,
    an: vec3<f32>,
    sample_normal: bool,
) -> PbrEval {
    let params = material_table.entries[slot];
    var eval: PbrEval;
    if an.y >= an.x && an.y >= an.z {
        eval = sample_y_plane(params, world_pos, dpdx_w, dpdy_w, n, sample_normal);
    } else if an.x >= an.z {
        eval = sample_x_plane(params, world_pos, dpdx_w, dpdy_w, n, sample_normal);
    } else {
        eval = sample_z_plane(params, world_pos, dpdx_w, dpdy_w, n, sample_normal);
    }
    eval.emissive = modulate_emissive(params, eval.albedo, eval.ao);
    if sample_normal {
        let wn_len_sq = dot(eval.world_normal, eval.world_normal);
        eval.world_normal = select(
            n,
            eval.world_normal * inverseSqrt(max(wn_len_sq, 1e-10)),
            wn_len_sq > 1e-10,
        );
    }
    return eval;
}

fn eval_material_triplanar(
    slot: u32,
    world_pos: vec3<f32>,
    dpdx_w: vec3<f32>,
    dpdy_w: vec3<f32>,
    n: vec3<f32>,
    an: vec3<f32>,
    cam_dist: f32,
    sample_normal: bool,
) -> PbrEval {
    // 远景（>= 144m）直接单主轴采样，避免 2km 远山三轴重复取样导致主通道带宽翻倍。
    if cam_dist >= 144.0 {
        return eval_material_box(slot, world_pos, dpdx_w, dpdy_w, n, an, sample_normal);
    }

    let params = material_table.entries[slot];
    if params.map_flags == 0u {
        return PbrEval(
            params.base_color_roughness.rgb,
            n,
            params.base_color_roughness.a,
            1.0,
            modulate_emissive(params, params.base_color_roughness.rgb, 1.0),
        );
    }

    // 96–144m 平滑收敛至与 eval_material_box 同序的主轴，并以 C0 连续 0.06 死区替代阶跃硬切。
    let an2 = an * an;
    var tw_raw = an2 * an2;
    tw_raw = tw_raw / max(tw_raw.x + tw_raw.y + tw_raw.z, 1e-5);
    var dom = vec3<f32>(0.0, 0.0, 1.0);
    if an.y >= an.x && an.y >= an.z {
        dom = vec3<f32>(0.0, 1.0, 0.0);
    } else if an.x >= an.z {
        dom = vec3<f32>(1.0, 0.0, 0.0);
    }
    let far_t = smoothstep(96.0, 144.0, cam_dist);
    var tw = mix(tw_raw, dom, far_t);
    tw = max(tw - vec3<f32>(0.06), vec3<f32>(0.0));
    tw = tw / max(tw.x + tw.y + tw.z, 1e-5);

    var albedo = vec3<f32>(0.0);
    var wn = vec3<f32>(0.0);
    var roughness = 0.0;
    var ao = 0.0;

    if tw.x > 0.0 {
        let sx = sample_x_plane(params, world_pos, dpdx_w, dpdy_w, n, sample_normal);
        albedo += sx.albedo * tw.x;
        wn += sx.world_normal * tw.x;
        roughness += sx.roughness * tw.x;
        ao += sx.ao * tw.x;
    }
    if tw.y > 0.0 {
        let sy = sample_y_plane(params, world_pos, dpdx_w, dpdy_w, n, sample_normal);
        albedo += sy.albedo * tw.y;
        wn += sy.world_normal * tw.y;
        roughness += sy.roughness * tw.y;
        ao += sy.ao * tw.y;
    }
    if tw.z > 0.0 {
        let sz = sample_z_plane(params, world_pos, dpdx_w, dpdy_w, n, sample_normal);
        albedo += sz.albedo * tw.z;
        wn += sz.world_normal * tw.z;
        roughness += sz.roughness * tw.z;
        ao += sz.ao * tw.z;
    }

    let wn_len_sq = dot(wn, wn);
    let out_n = select(
        n,
        wn * inverseSqrt(max(wn_len_sq, 1e-10)),
        wn_len_sq > 1e-10,
    );

    return PbrEval(
        albedo,
        out_n,
        roughness,
        ao,
        modulate_emissive(params, albedo, ao),
    );
}

@fragment
fn fragment(in: TerrainVertexOutput, @builtin(front_facing) is_front: bool) -> forward_io::FragmentOutput {
@if(!TERRAIN_ARENA_PULLING && VISIBILITY_RANGE_DITHER)
    visibility_range_dither(in.position, in.visibility_range_dither);

    let geom_n = normalize(in.world_normal);
    let an = abs(geom_n);
    let world_pos = in.world_position.xyz + terrain_uniform.world_offset.xyz;
    let dpdx_w = dpdx(world_pos);
    let dpdy_w = dpdy(world_pos);
    let vox_light = sample_voxel_light(in.world_position.xyz, geom_n);
    let b_raw = clamp(vox_light.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
    let b_rgb = b_raw * b_raw;
    let b_lum = dot(b_rgb, vec3<f32>(0.299, 0.587, 0.114));
    let dl_dx = dpdx(b_lum);
    let dl_dy = dpdy(b_lum);
    let cam_dist = length(view.world_position.xyz - in.world_position.xyz);
    let sample_normal = cam_dist < 192.0;
    let normal_strength = 1.0 - smoothstep(128.0, 192.0, cam_dist);

    var eval: PbrEval;
    if in.is_block != 0u {
        let slot = lookup_block_slot(in.mat_ids.x);
        eval = eval_material_box(slot, world_pos, dpdx_w, dpdy_w, geom_n, an, sample_normal);
    } else {
        let ids = in.mat_ids;
        var w = max(in.mat_weights, vec4<f32>(0.0));

        // 合并重复材质槽位权重（含 NaturalId >= 256 映射到 0 号回退槽的条目），避免对同一材质重复采样。
        if ids.y == ids.x {
            w.x += w.y;
            w.y = 0.0;
        }
        if ids.z == ids.x {
            w.x += w.z;
            w.z = 0.0;
        } else if ids.z == ids.y {
            w.y += w.z;
            w.z = 0.0;
        }
        if ids.w == ids.x {
            w.x += w.w;
            w.w = 0.0;
        } else if ids.w == ids.y {
            w.y += w.w;
            w.w = 0.0;
        } else if ids.w == ids.z {
            w.z += w.w;
            w.w = 0.0;
        }

        // 沿 1–4 路有效自然材质权重平滑混合，跳过零权重与空槽位以保持 1–2 材质零额外采样。
        var active_w = 0.0;
        var albedo = vec3<f32>(0.0);
        var wn = vec3<f32>(0.0);
        var roughness = 0.0;
        var ao = 0.0;
        var emissive = vec3<f32>(0.0);

        let w_sum = dot(w, vec4<f32>(1.0));
        if w_sum > 1e-5 {
            w = w / w_sum;
            for (var i = 0u; i < 4u; i += 1u) {
                let wi = w[i];
                if wi > 1e-4 {
                    let slot = lookup_natural_slot(ids[i]);
                    let ei = eval_material_triplanar(
                        slot,
                        world_pos,
                        dpdx_w,
                        dpdy_w,
                        geom_n,
                        an,
                        cam_dist,
                        sample_normal,
                    );
                    albedo += ei.albedo * wi;
                    wn += ei.world_normal * wi;
                    roughness += ei.roughness * wi;
                    ao += ei.ao * wi;
                    emissive += ei.emissive * wi;
                    active_w += wi;
                }
            }
        }

        if active_w > 1e-5 {
            let inv_w = 1.0 / active_w;
            let n_len_sq = dot(wn, wn);
            let blended_n = select(
                geom_n,
                wn * inverseSqrt(max(n_len_sq, 1e-10)),
                n_len_sq > 1e-10,
            );
            eval = PbrEval(
                albedo * inv_w,
                blended_n,
                roughness * inv_w,
                ao * inv_w,
                emissive * inv_w,
            );
        } else {
            var fallback_id = 0u;
            if ids.x != 0u {
                fallback_id = ids.x;
            } else if ids.y != 0u {
                fallback_id = ids.y;
            } else if ids.z != 0u {
                fallback_id = ids.z;
            } else if ids.w != 0u {
                fallback_id = ids.w;
            }
            eval = eval_material_triplanar(
                lookup_natural_slot(fallback_id),
                world_pos,
                dpdx_w,
                dpdy_w,
                geom_n,
                an,
                cam_dist,
                sample_normal,
            );
        }
    }

    var pbr: pbr_types::PbrInput;
@if(TERRAIN_ARENA_PULLING) {
    // 1. Arena 路径下直接构建等价 PbrInput（@group(2) 为地形池，@group(3) 为全局 TerrainMaterial）。
    pbr = pbr_types::pbr_input_new();
    pbr.flags = mesh_types::MESH_FLAGS_SHADOW_RECEIVER_BIT
        | mesh_types::MESH_FLAGS_SIGN_DETERMINANT_MODEL_3X3_BIT;
    pbr.is_orthographic = view.clip_from_view[3].w == 1.0;
    pbr.V = calculate_view(in.world_position, pbr.is_orthographic);
    pbr.frag_coord = in.position;
    pbr.world_position = in.world_position;
    pbr.world_normal = geom_n;
    pbr.N = geom_n;
    // TerrainMaterial 固定为前向不透明、受雾效影响的 StandardMaterial，避免依赖非 BINDLESS 材质绑定。
    pbr.material.flags = pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_OPAQUE
        | pbr_types::STANDARD_MATERIAL_FLAGS_FOG_ENABLED_BIT;
    pbr.material.alpha_cutoff = 0.5;
    pbr.material.deferred_lighting_pass_id = 1u;
}
@if(!TERRAIN_ARENA_PULLING) {
    var standard: forward_io::VertexOutput;
    standard.position = in.position;
    standard.world_position = in.world_position;
    standard.world_normal = in.world_normal;
    standard.instance_index = in.instance_index;
    @if(VISIBILITY_RANGE_DITHER)
    standard.visibility_range_dither = in.visibility_range_dither;
    pbr = pbr_input_from_standard_material(standard, is_front);
}
    pbr.material.base_color = vec4<f32>(eval.albedo, 1.0);
    pbr.material.perceptual_roughness = clamp(eval.roughness, 0.089, 1.0);
    pbr.material.metallic = 0.0;
    pbr.diffuse_occlusion = vec3<f32>(eval.ao);
    pbr.specular_occlusion = mix(0.45, 1.0, eval.ao);
    if sample_normal {
        pbr.N = normalize(mix(geom_n, normalize(eval.world_normal), normal_strength));
    }

    // 1. 洞穴天光裁剪：仅缩放定向日光阴影，不误伤洞穴内的手持点光源。
    let sun_gate = smoothstep(0.02, 0.22, vox_light.w);
    pbr.directional_shadow_factor = sun_gate;

    // 2. 天空环境光 + 洞穴极暗轮廓保底。
    let s = clamp(vox_light.w, 0.0, 1.0);
    let sky_factor = s * sqrt(s);
    let ambient_lit = eval.albedo
        * eval.ao
        * (terrain_uniform.sky_ambient_color.rgb * sky_factor
            + terrain_uniform.cave_ambient_color.rgb);

    // 3. 法线浮雕增强的静态 RGB 方块光（仅在存在非零方块光时计算）。
    var blocklight = vec3<f32>(0.0);
    if b_lum > 1e-4 {
        var b_relief = 1.0;
        let len_dx = max(dot(dpdx_w, dpdx_w), 1e-8);
        let len_dy = max(dot(dpdy_w, dpdy_w), 1e-8);
        let grad_w = dpdx_w * (dl_dx / len_dx) + dpdy_w * (dl_dy / len_dy);
        let grad_len = length(grad_w);
        if grad_len > 1e-5 {
            let light_dir_approx = grad_w / grad_len;
            let ndotl = clamp(dot(pbr.N, light_dir_approx), -1.0, 1.0);
            b_relief = mix(0.78, 1.22, 0.5 + 0.5 * ndotl);
        }
        blocklight = eval.albedo
            * b_rgb
            * terrain_uniform.cave_ambient_color.w
            * b_relief
            * mix(0.55, 1.0, eval.ao);
    }

    // 4. 物质自发光（纹理亮度调制后的受控 HDR 倍率稳定触发柔光 Bloom，emissive.a = 0 绕过 BLENDER 曝光压暗）。
    let self_emissive = eval.emissive * 3.8;
    pbr.material.emissive = vec4<f32>(
        ambient_lit + blocklight + self_emissive,
        0.0,
    );

    pbr.material.base_color = alpha_discard(
        pbr.material.flags,
        pbr.material.alpha_cutoff,
        pbr.material.base_color,
    );
@if(!TERRAIN_ARENA_PULLING) {
    apply_decals(&pbr);
}

    var out: forward_io::FragmentOutput;
    const DEBUG_VIEW_LOD: u32 = 1u;
    const DEBUG_VIEW_LIGHTING: u32 = 2u;
    let debug_view = u32(round(terrain_uniform.world_offset.w));
    if debug_view == DEBUG_VIEW_LOD {
        // LOD & Chunk Map: 按槽位缩放或实例矩阵读取真实 LOD 层级（0 额外顶点开销），并沿地表绘制抗锯齿区块网格线。
        var lod_scale: f32;
        var lod_level: u32;
@if(TERRAIN_ARENA_PULLING) {
        lod_scale = max(terrain_slots[in.instance_index].local_aabb_min.w, 1.0);
        lod_level = min(terrain_slots[in.instance_index].lod_level, 4u);
}
@if(!TERRAIN_ARENA_PULLING) {
        let m = mesh_functions::get_world_from_local(in.instance_index);
        lod_scale = max(length(m[0].xyz), 1.0);
        lod_level = u32(clamp(round(log2(lod_scale)), 0.0, 4.0));
}
        const LOD_COLORS = array<vec3<f32>, 5>(
            vec3<f32>(0.07, 0.68, 0.21), // L0: Green  (16m)
            vec3<f32>(0.04, 0.48, 0.86), // L1: Cyan   (32m)
            vec3<f32>(0.86, 0.60, 0.02), // L2: Yellow (64m)
            vec3<f32>(0.88, 0.28, 0.04), // L3: Orange (128m)
            vec3<f32>(0.48, 0.20, 0.88), // L4: Purple (256m)
        );
        let lod_rgb = LOD_COLORS[lod_level];
        let sun_hint = clamp(dot(geom_n, normalize(vec3<f32>(0.45, 0.82, 0.35))) * 0.5 + 0.5, 0.0, 1.0);
        let relief = mix(0.36, 1.0, sun_hint) * mix(0.62, 1.0, eval.ao);
        let chunk_span = 16.0 * lod_scale;
        let g = world_pos / chunk_span;
        let fw = max(abs(dpdx_w) + abs(dpdy_w), vec3<f32>(1e-4)) / chunk_span;
        let dist_edge = min(fract(g), 1.0 - fract(g)) / fw;
        let wx = select(1.0, 0.0, an.x > 0.85);
        let wy = select(1.0, 0.0, an.y > 0.85);
        let wz = select(1.0, 0.0, an.z > 0.85);
        let lx = (1.0 - smoothstep(0.6, 1.8, dist_edge.x)) * wx;
        let ly = (1.0 - smoothstep(0.6, 1.8, dist_edge.y)) * wy;
        let lz = (1.0 - smoothstep(0.6, 1.8, dist_edge.z)) * wz;
        let grid_line = max(lx, max(ly, lz));
        let tinted = mix(lod_rgb * relief, vec3<f32>(0.02, 0.025, 0.03), grid_line * 0.72);
        out.color = vec4<f32>(tinted, 1.0);
        return out;
    } else if debug_view == DEBUG_VIEW_LIGHTING {
        // Lighting: 剥离贴图但保留柔和地形起伏，白->灰表示天光衰减，彩色表示 RGB 方块光，纯黑表示无光洞穴。
        let sun_hint = clamp(dot(geom_n, normalize(vec3<f32>(0.45, 0.82, 0.35))) * 0.5 + 0.5, 0.0, 1.0);
        let relief = mix(0.45, 1.0, sun_hint) * mix(0.65, 1.0, eval.ao);
        let sky_vis = vec3<f32>(sky_factor * 0.72) * relief;
        let blk_vis = b_rgb * 2.2 * relief + eval.emissive * 2.0;
        out.color = vec4<f32>(sky_vis + blk_vis, 1.0);
        return out;
    }
    if (pbr.material.flags & STANDARD_MATERIAL_FLAGS_UNLIT_BIT) == 0u {
        out.color = apply_pbr_lighting(pbr);
    } else {
        out.color = pbr.material.base_color;
    }
    out.color = main_pass_post_lighting_processing(pbr, out.color);
    return out;
}
