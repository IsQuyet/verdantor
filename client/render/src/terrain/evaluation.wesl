import package::terrain::types::{TerrainUniform, GpuTexture, GpuSurface, GpuNatural, GpuInfluence};

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> terrain_uniform: TerrainUniform;
@group(constants::MATERIAL_BIND_GROUP) @binding(101) var terrain_image: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(103) var<storage, read> terrain_surfaces: array<GpuSurface>;
@group(constants::MATERIAL_BIND_GROUP) @binding(104) var<storage, read> terrain_naturals: array<GpuNatural>;
@group(constants::MATERIAL_BIND_GROUP) @binding(105) var<storage, read> terrain_hard_neighbors: array<u32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(106) var<storage, read> terrain_influences: array<GpuInfluence>;

struct SurfaceValue {
    color: vec3<f32>,
    roughness: f32,
    metallic: f32,
}

fn wrapped_texel(position: vec2<i32>, dimensions: vec2<i32>) -> vec2<i32> {
    return ((position % dimensions) + dimensions) % dimensions;
}

fn sample_native_bilinear(texture_: GpuTexture, uv: vec2<f32>, level: u32) -> vec3<f32> {
    let dimensions = max(texture_.dimensions.xy >> vec2<u32>(level), vec2<u32>(1u));
    let position = fract(uv) * vec2<f32>(dimensions) - vec2<f32>(0.5);
    let low = vec2<i32>(floor(position));
    let fraction = fract(position);
    let extent = vec2<i32>(dimensions);
    let layer = i32(texture_.dimensions.z);
    // Rgba8UnormSrgb 的 textureLoad 已由纹理单元解码成线性值。
    let a = textureLoad(terrain_image, wrapped_texel(low, extent), layer, i32(level)).rgb;
    let b = textureLoad(terrain_image, wrapped_texel(low + vec2<i32>(1, 0), extent), layer, i32(level)).rgb;
    let c = textureLoad(terrain_image, wrapped_texel(low + vec2<i32>(0, 1), extent), layer, i32(level)).rgb;
    let d = textureLoad(terrain_image, wrapped_texel(low + vec2<i32>(1, 1), extent), layer, i32(level)).rgb;
    return mix(mix(a, b, fraction.x), mix(c, d, fraction.x), fraction.y);
}

fn sample_native_texture(texture_: GpuTexture, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> vec3<f32> {
    let dimensions = vec2<f32>(texture_.dimensions.xy);
    let footprint = max(length(dx * dimensions), length(dy * dimensions));
    let max_level = texture_.dimensions.w - 1u;
    let lod = clamp(log2(max(footprint, 1.0)), 0.0, f32(max_level));
    let low = u32(floor(lod));
    let high = min(low + 1u, max_level);
    return mix(sample_native_bilinear(texture_, uv, low), sample_native_bilinear(texture_, uv, high), fract(lod));
}

fn surface_value(index: u32, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> SurfaceValue {
    let surface = terrain_surfaces[index];
    var value: SurfaceValue;
    value.color = sample_native_texture(GpuTexture(surface.texture), uv, dx, dy) * surface.tint.rgb;
    value.roughness = surface.parameters.x;
    value.metallic = surface.parameters.y;
    return value;
}

fn natural_value(influence: GpuInfluence, local_cells: vec3<f32>, normal: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>) -> SurfaceValue {
    let natural = terrain_naturals[influence.material.x];
    let rate = natural.projection.y;
    let position = influence.phase.xyz + local_cells * rate;
    let derivative_x = dx * rate;
    let derivative_y = dy * rate;
    let absolute_normal = abs(normal);
    let largest = max(max(absolute_normal.x, absolute_normal.y), absolute_normal.z);
    // 先除最大分量，让极大正锐度也至少有一轴权重为一，避免全部下溢。
    let unnormalized = pow(absolute_normal / largest, vec3<f32>(natural.projection.x));
    let weights = unnormalized / (unnormalized.x + unnormalized.y + unnormalized.z);
    let vertical_surface = select(natural.surfaces.z, natural.surfaces.y, normal.y >= 0.0);
    let x = surface_value(natural.surfaces.x, position.yz, derivative_x.yz, derivative_y.yz);
    let y = surface_value(vertical_surface, position.xz, derivative_x.xz, derivative_y.xz);
    let z = surface_value(natural.surfaces.x, position.xy, derivative_x.xy, derivative_y.xy);
    var value: SurfaceValue;
    value.color = x.color * weights.x + y.color * weights.y + z.color * weights.z;
    value.roughness = x.roughness * weights.x + y.roughness * weights.y + z.roughness * weights.z;
    value.metallic = x.metallic * weights.x + y.metallic * weights.y + z.metallic * weights.z;
    return value;
}

fn smooth_with(a: u32, b: u32) -> bool {
    if a == b {
        return true;
    }
    let neighbors = terrain_naturals[a].hard_neighbors;
    var low = neighbors.x;
    var high = low + neighbors.y;
    while low < high {
        let middle = low + (high - low) / 2u;
        let candidate = terrain_hard_neighbors[middle];
        if candidate < b {
            low = middle + 1u;
        } else {
            high = middle;
        }
    }
    return low == neighbors.x + neighbors.y || terrain_hard_neighbors[low] != b;
}

fn influence_weight(influence: GpuInfluence, barycentric: vec3<f32>) -> f32 {
    return max(dot(influence.weights.xyz, barycentric), 0.0);
}

// 每个 Hard 对独立竞争，权重相等时稳定编号小者获胜。
// 全局最大项必定保留，且任意 Hard 对不可能同时保留两端，归一化分母因而严格为正。
fn survives_hard_pairs(span: vec2<u32>, barycentric: vec3<f32>, candidate: GpuInfluence) -> bool {
    let weight = influence_weight(candidate, barycentric);
    if weight <= 0.0 {
        return false;
    }
    let natural = terrain_naturals[candidate.material.x];
    if natural.hard_neighbors.y == 0u {
        return true;
    }
    for (var item = 0u; item < span.y; item += 1u) {
        let other = terrain_influences[span.x + item];
        let other_weight = influence_weight(other, barycentric);
        let other_id = terrain_naturals[other.material.x].surfaces.w;
        let stronger = other_weight > weight || (other_weight == weight && other_id < natural.surfaces.w);
        if stronger && !smooth_with(candidate.material.x, other.material.x) {
            return false;
        }
    }
    return true;
}

fn evaluate_terrain(span: vec2<u32>, barycentric: vec3<f32>, local_cells: vec3<f32>, normal: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>) -> SurfaceValue {
    var selected_sum = 0.0;
    for (var item = 0u; item < span.y; item += 1u) {
        let influence = terrain_influences[span.x + item];
        if survives_hard_pairs(span, barycentric, influence) {
            selected_sum += influence_weight(influence, barycentric);
        }
    }
    var value: SurfaceValue;
    value.color = vec3<f32>(0.0);
    value.roughness = 0.0;
    value.metallic = 0.0;
    for (var item = 0u; item < span.y; item += 1u) {
        let influence = terrain_influences[span.x + item];
        if survives_hard_pairs(span, barycentric, influence) {
            let factor = influence_weight(influence, barycentric) / selected_sum;
            let sampled = natural_value(influence, local_cells, normal, dx, dy);
            value.color += sampled.color * factor;
            value.roughness += sampled.roughness * factor;
            value.metallic += sampled.metallic * factor;
        }
    }
    return value;
}
