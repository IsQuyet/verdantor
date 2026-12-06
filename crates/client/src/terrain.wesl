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

fn hash22_grad(p: vec2<i32>) -> vec2<f32> {
    var h = ((bitcast<u32>(p.x) * 0x9E3779B1u) ^ (bitcast<u32>(p.y) * 0x85EBCA77u)) + 0x27D4EB2Du;
    h ^= h >> 15u;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12u;
    h *= 0x297A2D39u;
    h ^= h >> 15u;
    let b0 = f32(h & 1u) * 2.0 - 1.0;
    let b1 = f32((h >> 1u) & 1u) * 2.0 - 1.0;
    let diag = (h & 4u) != 0u;
    let swap = (h & 8u) != 0u;
    let card = select(vec2<f32>(b0, 0.0), vec2<f32>(0.0, b0), swap);
    let dvec = vec2<f32>(b0, b1) * 0.70710678;
    return select(card, dvec, diag);
}

fn quintic(t: vec2<f32>) -> vec2<f32> {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn perlin_noise2(p: vec2<f32>) -> f32 {
    let fl = floor(p);
    let f = p - fl;
    let i = vec2<i32>(fl);
    let u = quintic(f);

    let g00 = hash22_grad(i);
    let g10 = hash22_grad(i + vec2<i32>(1, 0));
    let g01 = hash22_grad(i + vec2<i32>(0, 1));
    let g11 = hash22_grad(i + vec2<i32>(1, 1));

    let d00 = dot(g00, f);
    let d10 = dot(g10, f - vec2<f32>(1.0, 0.0));
    let d01 = dot(g01, f - vec2<f32>(0.0, 1.0));
    let d11 = dot(g11, f - vec2<f32>(1.0, 1.0));

    let nx0 = mix(d00, d10, u.x);
    let nx1 = mix(d01, d11, u.x);
    return clamp(0.5 + 0.65 * mix(nx0, nx1, u.y), 0.0, 1.0);
}

fn fbm_noise2(p: vec2<f32>) -> f32 {
    let n0 = perlin_noise2(p);
    let p1 = vec2<f32>(0.8 * p.x - 0.6 * p.y, 0.6 * p.x + 0.8 * p.y) * 2.13 + vec2<f32>(17.3, -29.1);
    let n1 = perlin_noise2(p1);
    return n0 * 0.68 + n1 * 0.32;
}

fn triplanar_noise(pos: vec3<f32>, tri_w: vec3<f32>, scale: f32, multi_octave: bool) -> f32 {
    var acc = 0.0;
    if tri_w.x > 0.0005 {
        let uv = pos.yz * scale;
        let sample = select(perlin_noise2(uv), fbm_noise2(uv), multi_octave);
        acc += sample * tri_w.x;
    }
    if tri_w.y > 0.0005 {
        let uv = pos.xz * scale;
        let sample = select(perlin_noise2(uv), fbm_noise2(uv), multi_octave);
        acc += sample * tri_w.y;
    }
    if tri_w.z > 0.0005 {
        let uv = pos.xy * scale;
        let sample = select(perlin_noise2(uv), fbm_noise2(uv), multi_octave);
        acc += sample * tri_w.z;
    }
    return acc;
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
        // MAT_SAND: 暖沙色配合柔和风积沙丘与细沙颗粒变化（无周期性平行条纹）
        let dune = smoothstep(0.22, 0.78, macro_n);
        let grain = mix(0.95, 1.04, micro_n);
        let base = mix(vec3<f32>(0.69, 0.61, 0.43), vec3<f32>(0.77, 0.69, 0.49), dune) * grain;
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
    let macro_n = triplanar_noise(world_pos, tri_w, 0.18, true);
    let micro_n = triplanar_noise(world_pos, tri_w, 1.35, false);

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
