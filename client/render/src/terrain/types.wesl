struct TerrainUniform {
    mode: u32,
    padding_0: u32,
    padding_1: u32,
    padding_2: u32,
}

struct GpuTexture {
    dimensions: vec4<u32>,
}

struct GpuSurface {
    texture: vec4<u32>,
    tint: vec4<f32>,
    parameters: vec4<f32>,
}

struct GpuNatural {
    surfaces: vec4<u32>,
    projection: vec4<f32>,
    hard_neighbors: vec4<u32>,
}

struct GpuInfluence {
    weights: vec4<f32>,
    material: vec4<u32>,
    phase: vec4<f32>,
}
