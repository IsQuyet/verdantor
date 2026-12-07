import bevy_pbr::render::{
    forward_io,
    mesh_functions,
    mesh_view_bindings::view,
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

fn triplanar_perlin(pos: vec3<f32>, tri_w: vec3<f32>, scale: f32) -> f32 {
    var acc = 0.0;
    if tri_w.x > 0.0 {
        acc += perlin_noise2(pos.yz * scale) * tri_w.x;
    }
    if tri_w.y > 0.0 {
        acc += perlin_noise2(pos.xz * scale) * tri_w.y;
    }
    if tri_w.z > 0.0 {
        acc += perlin_noise2(pos.xy * scale) * tri_w.z;
    }
    return acc;
}

fn triplanar_fbm(pos: vec3<f32>, tri_w: vec3<f32>, scale: f32) -> f32 {
    var acc = 0.0;
    if tri_w.x > 0.0 {
        acc += fbm_noise2(pos.yz * scale) * tri_w.x;
    }
    if tri_w.y > 0.0 {
        acc += fbm_noise2(pos.xz * scale) * tri_w.y;
    }
    if tri_w.z > 0.0 {
        acc += fbm_noise2(pos.xy * scale) * tri_w.z;
    }
    return acc;
}

const BLOCK_MATERIAL_FLAG: u32 = 0x8000u;
const BLOCK_BRICK: u32 = 1u;
const BLOCK_STONE: u32 = 2u;
const BLOCK_WOOD: u32 = 3u;

fn hash21_block(p: vec2<i32>) -> f32 {
    var h = ((bitcast<u32>(p.x) * 0x9E3779B1u) ^ (bitcast<u32>(p.y) * 0x85EBCA77u)) + 0x27D4EB2Du;
    h ^= h >> 15u;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12u;
    h *= 0x297A2D39u;
    h ^= h >> 15u;
    return f32(h & 0xFFFFu) / 65535.0;
}

fn eval_block_material(
    block_id: u32,
    pos: vec3<f32>,
    n: vec3<f32>,
    micro_n: f32,
    px: f32,
) -> vec4<f32> {
    let bp = pos * 2.0;
    let an = abs(n);
    var uv: vec2<f32>;
    if an.y >= an.x && an.y >= an.z {
        uv = bp.xz;
    } else if an.x >= an.z {
        uv = vec2<f32>(bp.z, bp.y);
    } else {
        uv = vec2<f32>(bp.x, bp.y);
    }

    var uv_scale = vec2<f32>(1.0, 1.0);
    var seam_half = vec2<f32>(0.04, 0.04);
    var aa_min = vec2<f32>(0.015, 0.02);
    var cell_bias = vec2<i32>(0, 0);
    if block_id == BLOCK_BRICK {
        uv_scale = vec2<f32>(2.0, 4.0);
        seam_half = vec2<f32>(0.065, 0.13);
        aa_min = vec2<f32>(0.015, 0.025);
        cell_bias = vec2<i32>(i32(an.x > 0.5) * 19, i32(an.y > 0.5) * 37);
    } else if block_id == BLOCK_STONE {
        uv_scale = vec2<f32>(1.0, 2.0);
        seam_half = vec2<f32>(0.040, 0.080);
        aa_min = vec2<f32>(0.012, 0.020);
        cell_bias = vec2<i32>(71 + i32(an.z > 0.5) * 23, 13);
    } else if block_id == BLOCK_WOOD {
        uv_scale = vec2<f32>(0.5, 2.0);
        seam_half = vec2<f32>(0.022, 0.065);
        aa_min = vec2<f32>(0.010, 0.020);
        cell_bias = vec2<i32>(43, 97);
    } else {
        return vec4<f32>(0.55, 0.52, 0.48, 0.85);
    }

    var st = uv * uv_scale;
    let row = floor(st.y);
    st.x += (row - 2.0 * floor(row * 0.5)) * 0.5;
    let cell = vec2<i32>(floor(st));
    let f = fract(st);
    let aa = clamp(uv_scale * px, aa_min, vec2<f32>(0.45));
    let edge_m = smoothstep(seam_half - aa, seam_half + aa, min(f, 1.0 - f));
    let mask = edge_m.x * edge_m.y;
    let h = hash21_block(cell + cell_bias);

    let detail_fade = 1.0 - smoothstep(0.18, 0.52, px);
    let block_edge = fract(uv);
    let edge_d = min(min(block_edge.x, 1.0 - block_edge.x), min(block_edge.y, 1.0 - block_edge.y));
    let block_bevel = mix(0.92, 1.02, smoothstep(0.0, 0.08, edge_d));

    var seam_col: vec3<f32>;
    var face_col: vec3<f32>;
    var avg_face: vec3<f32>;
    var avg_blend: f32;
    var r_seam: f32;
    var r_face: f32;

    if block_id == BLOCK_BRICK {
        let brick_col = mix(vec3<f32>(0.36, 0.10, 0.06), vec3<f32>(0.55, 0.19, 0.10), h);
        seam_col = vec3<f32>(0.48, 0.44, 0.39);
        face_col = brick_col * mix(0.90, 1.10, micro_n);
        avg_face = brick_col;
        avg_blend = 0.78;
        r_seam = 0.94;
        r_face = 0.84;
    } else if block_id == BLOCK_STONE {
        let stone_col = mix(vec3<f32>(0.33, 0.36, 0.40), vec3<f32>(0.47, 0.50, 0.54), h);
        let speck = perlin_noise2(uv * 5.5);
        seam_col = vec3<f32>(0.19, 0.21, 0.24);
        face_col = stone_col * mix(0.89, 1.09, micro_n * 0.6 + speck * 0.4);
        avg_face = stone_col;
        avg_blend = 0.86;
        r_seam = 0.92;
        r_face = 0.78;
    } else {
        let grain_n = perlin_noise2(vec2<f32>(uv.x * 1.4, uv.y * 9.5 + h * 7.0));
        let ring = 0.5 + 0.5 * sin(uv.y * 18.0 + grain_n * 5.0 + h * 6.283);
        let base = mix(vec3<f32>(0.36, 0.20, 0.09), vec3<f32>(0.50, 0.30, 0.14), h);
        seam_col = vec3<f32>(0.14, 0.08, 0.03);
        face_col = base * mix(0.84, 1.12, ring * 0.65 + grain_n * 0.35);
        avg_face = base;
        avg_blend = 0.88;
        r_seam = 0.90;
        r_face = 0.74;
    }

    let avg_col = mix(seam_col, avg_face, avg_blend);
    let raw_col = mix(seam_col, face_col * block_bevel, mask);
    let albedo = mix(avg_col, raw_col, detail_fade);
    let roughness = mix(r_seam, r_face, mask * detail_fade);
    return vec4<f32>(albedo, roughness);
}

fn eval_natural_material(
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

    let n = normalize(in.world_normal);
    let abs_n = abs(n);
    let s = abs_n / max(max(abs_n.x, abs_n.y), max(abs_n.z, 1e-5));
    let s2 = s * s;
    let sharp = s2 * s2;
    let sum_sharp = sharp.x + sharp.y + sharp.z;
    let w_cut = max(sharp - vec3<f32>(0.015 * sum_sharp), vec3<f32>(0.0));
    let tri_w = w_cut / max(w_cut.x + w_cut.y + w_cut.z, 1e-5);

    let world_pos = in.world_position.xyz + terrain_uniform.world_offset.xyz;

    var albedo = vec3<f32>(0.0);
    var roughness = 0.0;
    if (in.mat_ids.x & BLOCK_MATERIAL_FLAG) != 0u {
        let micro_n = triplanar_perlin(world_pos, tri_w, 1.35);
        let view_vec = view.world_position.xyz - in.world_position.xyz;
        let dist = length(view_vec);
        let ndotv = max(abs(dot(n, view_vec)) / max(dist, 1e-4), 0.15);
        let px = (4.0 * dist) / (max(abs(view.clip_from_view[1][1]), 0.1) * max(view.viewport.w, 1.0) * ndotv);
        let sample = eval_block_material(in.mat_ids.x & 0x7FFFu, world_pos, n, micro_n, px);
        albedo = sample.rgb;
        roughness = sample.a;
    } else {
        let macro_n = triplanar_fbm(world_pos, tri_w, 0.18);
        let micro_n = triplanar_perlin(world_pos, tri_w, 1.35);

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
                let sample = eval_natural_material(mat_id, world_pos, n, macro_n, micro_n);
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
