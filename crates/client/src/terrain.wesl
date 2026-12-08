import bevy_pbr::render::{
    forward_io,
    mesh_functions,
    view_transformations::position_world_to_clip,
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{alpha_discard, apply_pbr_lighting, main_pass_post_lighting_processing},
    pbr_types::STANDARD_MATERIAL_FLAGS_UNLIT_BIT,
};
import bevy_pbr::decal::clustered::apply_decals;
@if(VISIBILITY_RANGE_DITHER)
import bevy_pbr::render::pbr_functions::visibility_range_dither;

struct TerrainUniform {
    world_offset: vec4<f32>,
}

struct NaturalMaterialParams {
    base_color_roughness: vec4<f32>,
    secondary_color_scale: vec4<f32>,
}

struct BlockMaterialParams {
    base_color_roughness: vec4<f32>,
    edge_color_flags: vec4<f32>,
}

struct NaturalMaterialTable {
    entries: array<NaturalMaterialParams, 256>,
}

struct BlockMaterialTable {
    entries: array<BlockMaterialParams, 256>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> terrain_uniform: TerrainUniform;
@group(constants::MATERIAL_BIND_GROUP) @binding(101) var<uniform> natural_materials: NaturalMaterialTable;
@group(constants::MATERIAL_BIND_GROUP) @binding(102) var<uniform> block_materials: BlockMaterialTable;

struct TerrainVertex {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(8) mat_ids: vec2<u32>,
    @location(9) mat_weights: vec4<f32>,
}

struct TerrainVertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_position: vec4<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(6) @interpolate(flat) instance_index: u32,
    @if(VISIBILITY_RANGE_DITHER)
    @location(7) @interpolate(flat) visibility_range_dither: i32,
    @location(8) @interpolate(flat) mat_ids: vec2<u32>,
    @location(9) mat_weights: vec4<f32>,
}

@vertex
fn vertex(in: TerrainVertex) -> TerrainVertexOutput {
    var out: TerrainVertexOutput;
    let world_from_local = mesh_functions::get_world_from_local(in.instance_index);
    out.world_position = mesh_functions::mesh_position_local_to_world(
        world_from_local,
        vec4<f32>(in.position, 1.0),
    );
    out.position = position_world_to_clip(out.world_position.xyz);
    out.world_normal = mesh_functions::mesh_normal_local_to_world(in.normal, in.instance_index);
    out.instance_index = in.instance_index;
    @if(VISIBILITY_RANGE_DITHER)
    out.visibility_range_dither = mesh_functions::get_visibility_range_dither_level(
        in.instance_index,
        world_from_local[3],
    );
    out.mat_ids = in.mat_ids;
    out.mat_weights = in.mat_weights;
    return out;
}

const BLOCK_MATERIAL_FLAG: u32 = 0x8000u;

fn quintic3(t: vec3<f32>) -> vec3<f32> {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn grad3_dot(p: vec3<i32>, d: vec3<f32>) -> f32 {
    var h = ((bitcast<u32>(p.x) * 0x9E3779B1u)
        ^ (bitcast<u32>(p.y) * 0x85EBCA77u)
        ^ (bitcast<u32>(p.z) * 0xC2B2AE3Du))
        + 0x27D4EB2Du;
    h ^= h >> 15u;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12u;
    let s0 = f32(h & 1u) * 2.0 - 1.0;
    let s1 = f32((h >> 1u) & 1u) * 2.0 - 1.0;
    let axis = (h >> 2u) % 3u;
    let a = select(select(d.z, d.y, axis == 1u), d.x, axis == 0u);
    let b = select(select(d.x, d.z, axis == 1u), d.y, axis == 0u);
    return s0 * a + s1 * b;
}

fn noise3(p: vec3<f32>) -> f32 {
    let fl = floor(p);
    let f = p - fl;
    let i = vec3<i32>(fl);
    let u = quintic3(f);

    let c000 = grad3_dot(i + vec3<i32>(0, 0, 0), f - vec3<f32>(0.0, 0.0, 0.0));
    let c100 = grad3_dot(i + vec3<i32>(1, 0, 0), f - vec3<f32>(1.0, 0.0, 0.0));
    let c010 = grad3_dot(i + vec3<i32>(0, 1, 0), f - vec3<f32>(0.0, 1.0, 0.0));
    let c110 = grad3_dot(i + vec3<i32>(1, 1, 0), f - vec3<f32>(1.0, 1.0, 0.0));
    let c001 = grad3_dot(i + vec3<i32>(0, 0, 1), f - vec3<f32>(0.0, 0.0, 1.0));
    let c101 = grad3_dot(i + vec3<i32>(1, 0, 1), f - vec3<f32>(1.0, 0.0, 1.0));
    let c011 = grad3_dot(i + vec3<i32>(0, 1, 1), f - vec3<f32>(0.0, 1.0, 1.0));
    let c111 = grad3_dot(i + vec3<i32>(1, 1, 1), f - vec3<f32>(1.0, 1.0, 1.0));

    let x00 = mix(c000, c100, u.x);
    let x10 = mix(c010, c110, u.x);
    let x01 = mix(c001, c101, u.x);
    let x11 = mix(c011, c111, u.x);

    let y0 = mix(x00, x10, u.y);
    let y1 = mix(x01, x11, u.y);
    return clamp(0.5 + 0.65 * mix(y0, y1, u.z), 0.0, 1.0);
}

fn hash31_voxel(cell: vec3<i32>) -> f32 {
    var h = ((bitcast<u32>(cell.x) * 0x9E3779B1u)
        ^ (bitcast<u32>(cell.y) * 0x85EBCA77u)
        ^ (bitcast<u32>(cell.z) * 0xC2B2AE3Du))
        + 0x27D4EB2Du;
    h ^= h >> 15u;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12u;
    return f32(h & 0xFFFFu) / 65535.0;
}

fn eval_block_material(
    block_id: u32,
    vp: vec3<f32>,
    fw: vec3<f32>,
    n: vec3<f32>,
) -> vec4<f32> {
    let slot = select(0u, block_id, block_id < 256u);
    let params = block_materials.entries[slot];
    let base_col = params.base_color_roughness.rgb;
    let roughness = params.base_color_roughness.a;
    let edge_col = params.edge_color_flags.rgb;

    let an = abs(n);
    let is_normal_axis = an > vec3<f32>(0.5);
    let f = fract(vp);
    let edge_axis = min(f, 1.0 - f);
    let face_dist = select(edge_axis, vec3<f32>(1.0), is_normal_axis);
    let edge_dist = min(face_dist.x, min(face_dist.y, face_dist.z));

    let face_fw = select(fw, vec3<f32>(0.0), is_normal_axis);
    let px = max(face_fw.x, max(face_fw.y, face_fw.z));
    let aa = clamp(px * 1.15, 0.008, 0.25);
    let line_half = 0.045;
    let inner_mask = smoothstep(line_half - aa, line_half + aa, edge_dist);
    let far_fade = 1.0 - smoothstep(0.18, 0.45, px);
    let edge_blend = (1.0 - inner_mask) * far_fade;

    let cell = vec3<i32>(floor(vp - n * 0.25));
    let cell_tint = mix(0.95, 1.05, hash31_voxel(cell));
    let albedo = mix(base_col * cell_tint, edge_col, edge_blend);
    let final_rough = clamp(mix(roughness, min(roughness + 0.08, 1.0), edge_blend), 0.04, 1.0);
    return vec4<f32>(albedo, final_rough);
}

fn eval_natural_material(mat_id: u32, world_pos: vec3<f32>, slope: f32) -> vec4<f32> {
    let slot = select(0u, mat_id, mat_id < 256u);
    let params = natural_materials.entries[slot];
    let base_col = params.base_color_roughness.rgb;
    let roughness = params.base_color_roughness.a;
    let sec_col = params.secondary_color_scale.rgb;
    let detail_scale = params.secondary_color_scale.a;

    let n_val = noise3(world_pos * detail_scale);
    let blend_t = clamp(n_val * 0.68 + slope * 0.52 - 0.10, 0.0, 1.0);
    let shade = mix(0.90, 1.10, n_val);
    let albedo = mix(base_col, sec_col, blend_t) * shade;
    let final_rough = clamp(roughness + (0.5 - n_val) * 0.06, 0.04, 1.0);
    return vec4<f32>(albedo, final_rough);
}

@fragment
fn fragment(in: TerrainVertexOutput, @builtin(front_facing) is_front: bool) -> forward_io::FragmentOutput {
    @if(VISIBILITY_RANGE_DITHER)
    visibility_range_dither(in.position, in.visibility_range_dither);

    let n = normalize(in.world_normal);
    let world_pos = in.world_position.xyz + terrain_uniform.world_offset.xyz;
    let vp = world_pos * 2.0;
    let fw = fwidth(vp);

    var albedo = vec3<f32>(0.0);
    var roughness = 0.0;
    if (in.mat_ids.x & BLOCK_MATERIAL_FLAG) != 0u {
        let sample = eval_block_material(in.mat_ids.x & 0x7FFFu, vp, fw, n);
        albedo = sample.rgb;
        roughness = sample.a;
    } else {
        let slope = 1.0 - smoothstep(0.45, 0.82, n.y);
        let ids = vec4<u32>(
            in.mat_ids.x & 0xffffu,
            in.mat_ids.x >> 16u,
            in.mat_ids.y & 0xffffu,
            in.mat_ids.y >> 16u,
        );
        let w_sum = max(dot(in.mat_weights, vec4<f32>(1.0)), 1e-5);
        let w = in.mat_weights / w_sum;

        for (var slot = 0u; slot < 4u; slot += 1u) {
            let weight = w[slot];
            let mat_id = ids[slot];
            if weight > 0.0001 && mat_id != 0u {
                let sample = eval_natural_material(mat_id, world_pos, slope);
                albedo += sample.rgb * weight;
                roughness += sample.a * weight;
            }
        }
    }

    var standard: forward_io::VertexOutput;
    standard.position = in.position;
    standard.world_position = in.world_position;
    standard.world_normal = in.world_normal;
    standard.instance_index = in.instance_index;
    @if(VISIBILITY_RANGE_DITHER)
    standard.visibility_range_dither = in.visibility_range_dither;

    var pbr = pbr_input_from_standard_material(standard, is_front);
    pbr.material.base_color = vec4<f32>(albedo, 1.0);
    pbr.material.perceptual_roughness = clamp(roughness, 0.089, 1.0);
    pbr.material.metallic = 0.0;

    pbr.material.base_color = alpha_discard(
        pbr.material.flags,
        pbr.material.alpha_cutoff,
        pbr.material.base_color,
    );
    apply_decals(&pbr);

    var out: forward_io::FragmentOutput;
    if (pbr.material.flags & STANDARD_MATERIAL_FLAGS_UNLIT_BIT) == 0u {
        out.color = apply_pbr_lighting(pbr);
    } else {
        out.color = pbr.material.base_color;
    }
    out.color = main_pass_post_lighting_processing(pbr, out.color);
    return out;
}
