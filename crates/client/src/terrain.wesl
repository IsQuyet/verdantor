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

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> terrain_uniform: TerrainUniform;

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

fn hash21(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(123.34, 456.21));
    let r = q + dot(q, q + 45.32);
    return fract(r.x * r.y);
}

fn value_noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn triplanar_noise(pos: vec3<f32>, tri_w: vec3<f32>, scale: f32) -> f32 {
    let nx = value_noise2(pos.yz * scale);
    let ny = value_noise2(pos.xz * scale);
    let nz = value_noise2(pos.xy * scale);
    return nx * tri_w.x + ny * tri_w.y + nz * tri_w.z;
}

fn eval_material(
    mat_id: u32,
    pos: vec3<f32>,
    n: vec3<f32>,
    macro_n: f32,
    micro_n: f32,
) -> vec4<f32> {
    if mat_id == 1u {
        // MAT_GRASS: 草顶与坡缘自然过渡，带微细叶斑变化
        let top_factor = smoothstep(0.42, 0.78, n.y);
        let lush = mix(vec3<f32>(0.18, 0.34, 0.11), vec3<f32>(0.29, 0.48, 0.15), macro_n);
        let blades = mix(lush * 0.88, lush * 1.12, micro_n);
        let edge_earth = vec3<f32>(0.27, 0.24, 0.14);
        let albedo = mix(edge_earth, blades, top_factor);
        let roughness = mix(0.92, 0.85, top_factor);
        return vec4<f32>(albedo, roughness);
    }
    if mat_id == 2u {
        // MAT_SOIL: 暖褐色壤土，颗粒起伏粗糙度高
        let base = mix(vec3<f32>(0.24, 0.16, 0.10), vec3<f32>(0.34, 0.24, 0.15), macro_n);
        let grain = mix(base * 0.86, base * 1.10, micro_n);
        return vec4<f32>(grain, 0.94);
    }
    if mat_id == 3u {
        // MAT_ROCK: 沉积岩层理 + 岩屑纹理
        let strata = 0.5 + 0.5 * sin(pos.y * 1.35 + macro_n * 3.1);
        let slate = mix(vec3<f32>(0.28, 0.29, 0.31), vec3<f32>(0.42, 0.43, 0.44), strata);
        let detail = mix(slate * 0.87, slate * 1.12, micro_n);
        return vec4<f32>(detail, mix(0.84, 0.72, micro_n));
    }
    if mat_id == 4u {
        // MAT_SAND: 暖沙色配合风积波纹
        let ripple = 0.5 + 0.5 * sin((pos.x + pos.z) * 3.8 + macro_n * 2.8);
        let base = mix(vec3<f32>(0.68, 0.60, 0.42), vec3<f32>(0.78, 0.70, 0.50), ripple * 0.5 + micro_n * 0.5);
        return vec4<f32>(base, 0.90);
    }
    return vec4<f32>(0.45, 0.45, 0.45, 0.92);
}

@fragment
fn fragment(in: TerrainVertexOutput, @builtin(front_facing) is_front: bool) -> forward_io::FragmentOutput {
    @if(VISIBILITY_RANGE_DITHER)
    visibility_range_dither(in.position, in.visibility_range_dither);

    var standard: forward_io::VertexOutput;
    standard.position = in.position;
    standard.world_position = in.world_position;
    standard.world_normal = in.world_normal;
    standard.instance_index = in.instance_index;
    @if(VISIBILITY_RANGE_DITHER)
    standard.visibility_range_dither = in.visibility_range_dither;

    var pbr = pbr_input_from_standard_material(standard, is_front);
    let n = normalize(pbr.world_normal);
    let abs_n = abs(n);
    let sharp = pow(abs_n / max(max(abs_n.x, abs_n.y), max(abs_n.z, 1e-5)), vec3<f32>(4.0));
    let tri_w = sharp / (sharp.x + sharp.y + sharp.z);

    let world_pos = in.world_position.xyz + terrain_uniform.world_offset.xyz;
    let macro_n = triplanar_noise(world_pos, tri_w, 0.18);
    let micro_n = triplanar_noise(world_pos, tri_w, 1.35);

    let ids = vec4<u32>(
        in.mat_ids.x & 0xffffu,
        in.mat_ids.x >> 16u,
        in.mat_ids.y & 0xffffu,
        in.mat_ids.y >> 16u,
    );
    let w_sum = max(dot(in.mat_weights, vec4<f32>(1.0)), 1e-5);
    let w = in.mat_weights / w_sum;

    var albedo = vec3<f32>(0.0);
    var roughness = 0.0;
    for (var slot = 0u; slot < 4u; slot += 1u) {
        let weight = w[slot];
        let mat_id = ids[slot];
        if weight > 0.0001 && mat_id != 0u {
            let sample = eval_material(mat_id, world_pos, n, macro_n, micro_n);
            albedo += sample.rgb * weight;
            roughness += sample.a * weight;
        }
    }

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
