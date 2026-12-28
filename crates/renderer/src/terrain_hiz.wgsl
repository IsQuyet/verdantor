// 每个入口只绑定一个源和一个目的 mip。Reverse-Z 的 0（背景）必须一直传到根。
@group(0) @binding(0) var dst: texture_storage_2d<r32float, write>;
@group(0) @binding(1) var depth: texture_depth_2d;
@group(0) @binding(2) var ms_depth: texture_depth_multisampled_2d;
@group(0) @binding(3) var prev: texture_2d<f32>;

// 两端分别向下、向上取整。非整数边界两侧共享跨界的源像素。
fn footprint(p: vec2<u32>, src: vec2<u32>, size: vec2<u32>) -> vec4<u32> {
    return vec4(p * src / size, ((p + 1u) * src + size - 1u) / size);
}

@compute @workgroup_size(8, 8)
fn seed(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(dst);
    if any(id.xy >= size) { return; }
    let rect = footprint(id.xy, textureDimensions(depth), size);
    var z = 1.0;
    for (var y = rect.y; y < rect.w; y++) {
        for (var x = rect.x; x < rect.z; x++) {
            z = min(z, textureLoad(depth, vec2(x, y), 0));
        }
    }
    textureStore(dst, id.xy, vec4(z));
}

@compute @workgroup_size(8, 8)
fn seed_msaa(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(dst);
    if any(id.xy >= size) { return; }
    let rect = footprint(id.xy, textureDimensions(ms_depth), size);
    var z = 1.0;
    for (var y = rect.y; y < rect.w; y++) {
        for (var x = rect.x; x < rect.z; x++) {
            for (var s = 0u; s < textureNumSamples(ms_depth); s++) {
                z = min(z, textureLoad(ms_depth, vec2(x, y), s));
            }
        }
    }
    textureStore(dst, id.xy, vec4(z));
}

@compute @workgroup_size(8, 8)
fn reduce(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(dst)) { return; }
    let a = id.xy * 2u;
    // 短轴到达 1 后只沿长轴继续规约。
    let b = min(a + 1u, textureDimensions(prev) - 1u);
    let top = min(textureLoad(prev, a, 0).x, textureLoad(prev, vec2(b.x, a.y), 0).x);
    let bottom = min(textureLoad(prev, vec2(a.x, b.y), 0).x, textureLoad(prev, b, 0).x);
    textureStore(dst, id.xy, vec4(min(top, bottom)));
}
