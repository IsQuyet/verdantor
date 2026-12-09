import bevy_pbr::prepass::io as prepass_io;
import bevy_pbr::render::{
    mesh_functions,
    view_transformations::position_world_to_clip,
};

const PACKED_POS_MIN: f32 = -1.5;
const PACKED_POS_SPAN: f32 = 20.0;

struct TerrainPrepassVertex {
    @builtin(instance_index) instance_index: u32,
    @location(0) packed_pos: vec4<f32>,
    @if(NORMAL_PREPASS_OR_DEFERRED_PREPASS)
    @location(1) packed_normal: vec2<f32>,
}

@if(NORMAL_PREPASS_OR_DEFERRED_PREPASS)
fn decode_octahedral_normal(e: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    let t = max(-n.z, 0.0);
    let w = select(vec2<f32>(t), vec2<f32>(-t), n.xy >= vec2<f32>(0.0));
    return normalize(vec3<f32>(n.xy + w, n.z));
}

@vertex
fn vertex(in: TerrainPrepassVertex) -> prepass_io::VertexOutput {
    var out: prepass_io::VertexOutput;
    let local_pos = vec3<f32>(PACKED_POS_MIN) + in.packed_pos.xyz * PACKED_POS_SPAN;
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
    let local_normal = decode_octahedral_normal(in.packed_normal);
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
    return out;
}
