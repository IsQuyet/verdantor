//! 主视图独占的深度金字塔。上帧读完后原地复用，预通道和帧末各写一次。
use bevy::prelude::*;
use bevy::render::render_resource::{
    BindGroup, BindGroupEntries, CommandEncoder, ComputePassDescriptor, ComputePipeline, Extent3d,
    ShaderModuleDescriptor, ShaderSource, Texture, TextureDescriptor, TextureDimension,
    TextureFormat, TextureUsages, TextureView, TextureViewDescriptor,
};
use bevy::render::renderer::RenderDevice;

pub(super) struct Pipelines {
    seed: ComputePipeline,
    seed_msaa: ComputePipeline,
    reduce: ComputePipeline,
}

impl Pipelines {
    pub fn new(device: &RenderDevice) -> Self {
        let module = device.create_and_validate_shader_module(ShaderModuleDescriptor {
            label: Some("terrain_hiz"),
            source: ShaderSource::Wgsl(include_str!("../../terrain_hiz.wgsl").into()),
        });
        Self {
            seed: super::pipeline(device, &module, "seed"),
            seed_msaa: super::pipeline(device, &module, "seed_msaa"),
            reduce: super::pipeline(device, &module, "reduce"),
        }
    }

    fn seed(&self, samples: u32) -> (&ComputePipeline, u32) {
        if samples == 1 {
            (&self.seed, 1)
        } else {
            (&self.seed_msaa, 2)
        }
    }
}

fn base_size(source: UVec2) -> UVec2 {
    UVec2::new(1 << source.x.ilog2(), 1 << source.y.ilog2())
}

pub(super) struct Pyramid {
    pub view: TextureView,
    size: UVec2,
    samples: u32,
    source: TextureView,
    groups: Vec<BindGroup>,
}

impl Pyramid {
    pub fn new(
        device: &RenderDevice,
        pipelines: &Pipelines,
        depth: &TextureView,
        size: UVec2,
        samples: u32,
    ) -> Self {
        let size = base_size(size);
        let levels = size.max_element().ilog2() + 1;
        let texture: Texture = device.create_texture(&TextureDescriptor {
            label: Some("terrain_hiz"),
            size: Extent3d {
                width: size.x,
                height: size.y,
                depth_or_array_layers: 1,
            },
            mip_level_count: levels,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::R32Float,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let mip = |level| {
            texture.create_view(&TextureViewDescriptor {
                base_mip_level: level,
                mip_level_count: Some(1),
                ..default()
            })
        };
        let mut groups = Vec::with_capacity(levels as usize);
        let mut prev = mip(0);
        let (seed, binding) = pipelines.seed(samples);
        groups.push(device.create_bind_group(
            "terrain_hiz_seed",
            &seed.get_bind_group_layout(0).into(),
            &BindGroupEntries::with_indices(((0, &prev), (binding, depth))),
        ));
        let layout = pipelines.reduce.get_bind_group_layout(0).into();
        for level in 1..levels {
            let next = mip(level);
            groups.push(device.create_bind_group(
                "terrain_hiz_reduce",
                &layout,
                &BindGroupEntries::with_indices(((0, &next), (3, &prev))),
            ));
            prev = next;
        }
        Self {
            view: texture.create_view(&default()),
            size,
            samples,
            source: depth.clone(),
            groups,
        }
    }

    pub fn matches(&self, depth: &TextureView) -> bool {
        self.source.id() == depth.id()
    }

    pub fn build(&self, pipelines: &Pipelines, encoder: &mut CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("terrain_hiz"),
            timestamp_writes: None,
        });
        let mut size = self.size;
        pass.set_pipeline(pipelines.seed(self.samples).0);
        for (level, group) in self.groups.iter().enumerate() {
            if level == 1 {
                pass.set_pipeline(&pipelines.reduce);
            }
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(size.x.div_ceil(8), size.y.div_ceil(8), 1);
            size = (size / 2).max(UVec2::ONE);
        }
    }
}

#[test]
fn base_preserves_powers_of_two_and_narrow_axes() {
    for (src, dst) in [
        ([2560, 1440], [2048, 1024]),
        ([1920, 1080], [1024, 1024]),
        ([1024, 512], [1024, 512]),
        ([1, 17], [1, 16]),
        ([1, 1], [1, 1]),
    ] {
        assert_eq!(base_size(src.into()), UVec2::from(dst));
    }
}
