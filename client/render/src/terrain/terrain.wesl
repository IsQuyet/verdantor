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
import package::terrain::evaluation::{terrain_uniform, evaluate_terrain, surface_value, SurfaceValue};

struct TerrainVertex {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(8) material_span: vec2<u32>,
    @location(9) barycentric: vec4<f32>,
}

struct TerrainVertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_position: vec4<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(6) @interpolate(flat) instance_index: u32,
    @if(VISIBILITY_RANGE_DITHER)
    @location(7) @interpolate(flat) visibility_range_dither: i32,
    @location(8) local_cells: vec3<f32>,
    @location(9) @interpolate(perspective, centroid) barycentric: vec3<f32>,
    @location(10) @interpolate(flat) material_span: vec2<u32>,
}

@vertex
fn vertex(in: TerrainVertex) -> TerrainVertexOutput {
    var out: TerrainVertexOutput;
    let world_from_local = mesh_functions::get_world_from_local(in.instance_index);
    out.world_position = mesh_functions::mesh_position_local_to_world(world_from_local, vec4<f32>(in.position, 1.0));
    out.position = position_world_to_clip(out.world_position.xyz);
    out.world_normal = mesh_functions::mesh_normal_local_to_world(in.normal, in.instance_index);
    out.instance_index = in.instance_index;
    @if(VISIBILITY_RANGE_DITHER)
    out.visibility_range_dither = mesh_functions::get_visibility_range_dither_level(in.instance_index, world_from_local[3]);
    out.local_cells = in.position * 2.0;
    out.barycentric = in.barycentric.xyz;
    out.material_span = in.material_span;
    out.uv = in.uv;
    return out;
}

@fragment
fn fragment(in: TerrainVertexOutput, @builtin(front_facing) is_front: bool) -> forward_io::FragmentOutput {
    // 导数始终在一致控制流求取，材料循环只消费显式梯度。
    let dx = dpdx(in.local_cells);
    let dy = dpdy(in.local_cells);
    let uv_dx = dpdx(in.uv);
    let uv_dy = dpdy(in.uv);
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
    if terrain_uniform.mode == 1u {
        pbr.material.base_color = vec4<f32>(0.55, 0.59, 0.53, 1.0);
        pbr.material.perceptual_roughness = 0.95;
        pbr.material.metallic = 0.0;
    } else {
        var value: SurfaceValue;
        if in.material_span.y == 0u {
            // Cube 直接引用逐面表面，UV 在合并矩形上连续重复，不走自然材料混合。
            value = surface_value(in.material_span.x, in.uv, uv_dx, uv_dy);
        } else {
            value = evaluate_terrain(in.material_span, in.barycentric, in.local_cells, pbr.world_normal, dx, dy);
        }
        // 当前生产能力为 opaque，纹理 alpha 不改变几何覆盖。
        pbr.material.base_color = vec4<f32>(value.color, 1.0);
        pbr.material.perceptual_roughness = value.roughness;
        pbr.material.metallic = value.metallic;
    }
    pbr.material.base_color = alpha_discard(pbr.material.flags, pbr.material.alpha_cutoff, pbr.material.base_color);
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
