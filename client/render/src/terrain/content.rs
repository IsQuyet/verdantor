use std::{
    collections::{BTreeMap, BTreeSet},
    mem::size_of,
    num::NonZeroUsize,
    sync::Arc,
};

use bevy_asset::{Assets, Handle, RenderAssetUsages, UntypedAssetId};
use bevy_image::Image;
use bevy_math::{UVec4, Vec4};
use bevy_render::{
    render_resource::{
        Extent3d, TextureDataOrder, TextureDimension, TextureFormat, TextureViewDescriptor,
        TextureViewDimension, WgpuLimits,
    },
    storage::ShaderBuffer,
};
use content::{CompiledContent, TexturePeriod, TransitionMode};
use voxel::NaturalId;

use super::{GpuNatural, GpuSurface, GpuTexture, ShadingMode, TerrainError};

/// 来自实际设备和共享资源所有者的限制，不把适配器理论能力当设备已启用能力。
#[derive(Debug, Clone)]
pub struct ContentGpuLimits {
    pub(crate) asset_bytes: NonZeroUsize,
    pub(crate) contents: NonZeroUsize,
    dimension: u32,
    layers: u32,
    buffer_bytes: u64,
}

impl ContentGpuLimits {
    /// 固定本次所有者预算，正式程序应传 `RenderDevice::limits()`。
    ///
    /// # Errors
    ///
    /// 设备不能容纳标准前向 PBR 与本材质的 storage buffer 时返回错误。
    pub fn new(
        max_asset_bytes: NonZeroUsize,
        max_contents: NonZeroUsize,
        device: &WgpuLimits,
    ) -> Result<Self, TerrainError> {
        // 常规 PBR 的 cluster 三项与 mesh 一项占四个片元 storage，本扩展另占四个。
        check_limit(
            "标准前向 PBR 与自然材质片元 storage buffer 数量",
            8,
            u64::from(device.max_storage_buffers_per_shader_stage),
        )?;
        check_limit("材质绑定组索引", 4, u64::from(device.max_bind_groups))?;
        check_limit(
            "材质 binding 编号范围",
            107,
            u64::from(device.max_bindings_per_bind_group),
        )?;
        check_limit(
            "顶点 shader location 范围",
            10,
            u64::from(device.max_vertex_attributes),
        )?;
        Ok(Self {
            asset_bytes: max_asset_bytes,
            contents: max_contents,
            dimension: device.max_texture_dimension_2d,
            layers: device.max_texture_array_layers,
            buffer_bytes: device
                .max_buffer_size
                .min(device.max_storage_buffer_binding_size),
        })
    }

    pub(crate) fn check_buffer(&self, bytes: usize) -> Result<(), TerrainError> {
        check_limit(
            "storage buffer 字节",
            u64::try_from(bytes).map_err(|_| TerrainError::SizeOverflow)?,
            self.buffer_bytes,
        )
    }
}

/// 已通过预算检查但尚未注册到 Bevy 的完整内容资源。
///
/// 像素保持原生尺寸，在物理数组的各 mip 中仅补存储空白，不重采样。
pub struct ContentGpuPlan {
    pub(super) content: Arc<CompiledContent>,
    pub(super) mode: ShadingMode,
    image: Image,
    surfaces: Vec<GpuSurface>,
    naturals: Vec<GpuNatural>,
    hard_neighbors: Vec<u32>,
    material_rows: BTreeMap<NaturalId, u32>,
    bytes: usize,
}

/// 某一冻结内容快照的共享 GPU 资产，由资源所有者统一计费与回收。
pub struct ContentGpuAssets {
    pub(crate) content: Arc<CompiledContent>,
    pub(crate) mode: ShadingMode,
    pub(crate) image: Handle<Image>,
    pub(crate) surfaces: Handle<ShaderBuffer>,
    pub(crate) naturals: Handle<ShaderBuffer>,
    pub(crate) hard_neighbors: Handle<ShaderBuffer>,
    material_rows: BTreeMap<NaturalId, u32>,
    bytes: usize,
}

impl ContentGpuAssets {
    /// 计划冻结内容的完整 GPU 投影，所有尺寸与总字节检查先于像素分配。
    ///
    /// # Errors
    ///
    /// 引用不一致、设备能力不足、整数溢出或预算不足时明确拒绝。
    pub fn plan(
        content: Arc<CompiledContent>,
        mode: ShadingMode,
        limits: &ContentGpuLimits,
    ) -> Result<ContentGpuPlan, TerrainError> {
        ContentGpuPlan::build(content, mode, limits)
    }

    /// 本资产解释的唯一冻结内容来源。
    #[must_use]
    pub fn content(&self) -> &Arc<CompiledContent> {
        &self.content
    }

    /// 所有者应计入的实际纹理及描述表逻辑字节，不含驱动开销。
    #[must_use]
    pub const fn asset_bytes(&self) -> usize {
        self.bytes
    }

    pub(crate) fn material_row(&self, id: NaturalId) -> Result<u32, TerrainError> {
        self.material_rows.get(&id).copied().ok_or_else(|| {
            if self.content.natural_name(id).is_some() {
                TerrainError::MissingAppearance(id)
            } else {
                TerrainError::UnknownMaterial(id)
            }
        })
    }

    pub(crate) fn period(&self, id: NaturalId) -> Result<TexturePeriod, TerrainError> {
        self.content
            .natural_appearance(id)
            .map(|appearance| appearance.period())
            .ok_or(TerrainError::MissingAppearance(id))
    }

    pub(super) fn remove(
        &self,
        images: &mut Assets<Image>,
        buffers: &mut Assets<ShaderBuffer>,
    ) -> impl Iterator<Item = UntypedAssetId> + use<> {
        let image = self.image.id();
        images.remove(image);
        let tables = [&self.surfaces, &self.naturals, &self.hard_neighbors].map(|handle| {
            let id = handle.id();
            buffers.remove(id);
            id.untyped()
        });
        std::iter::once(image.untyped()).chain(tables)
    }
}

impl ContentGpuPlan {
    /// 完整共享载荷的逻辑字节。
    #[must_use]
    pub const fn asset_bytes(&self) -> usize {
        self.bytes
    }

    /// 将受检计划一次性交给资源系统，不重新读取内容或解码图像。
    #[must_use]
    pub fn install(
        self,
        images: &mut Assets<Image>,
        buffers: &mut Assets<ShaderBuffer>,
    ) -> ContentGpuAssets {
        ContentGpuAssets {
            content: self.content,
            mode: self.mode,
            image: images.add(self.image),
            surfaces: buffers.add(ShaderBuffer::new(
                self.surfaces,
                RenderAssetUsages::RENDER_WORLD,
            )),
            naturals: buffers.add(ShaderBuffer::new(
                self.naturals,
                RenderAssetUsages::RENDER_WORLD,
            )),
            hard_neighbors: buffers.add(ShaderBuffer::new(
                self.hard_neighbors,
                RenderAssetUsages::RENDER_WORLD,
            )),
            material_rows: self.material_rows,
            bytes: self.bytes,
        }
    }

    pub(crate) fn matches(&self, content: &Arc<CompiledContent>, mode: ShadingMode) -> bool {
        Arc::ptr_eq(&self.content, content) && self.mode == mode
    }

    #[expect(
        clippy::too_many_lines,
        reason = "完整内容投影先统一校验预算，再装配相互引用的类型表"
    )]
    pub(crate) fn build(
        content: Arc<CompiledContent>,
        mode: ShadingMode,
        limits: &ContentGpuLimits,
    ) -> Result<Self, TerrainError> {
        if mode == ShadingMode::Geometry {
            return Self::geometry(content, limits);
        }
        let layout = TextureLayout::checked(&content, limits)?;
        let texture_count = content.textures().len().max(1);
        let surface_count = content.surfaces().len().max(1);
        let natural_count = content
            .natural_materials()
            .filter(|(id, _)| content.natural_appearance(*id).is_some())
            .count();
        let hard_count = content
            .transitions()
            .filter(|(a, b, mode)| {
                *mode == TransitionMode::Hard
                    && content.natural_appearance(*a).is_some()
                    && content.natural_appearance(*b).is_some()
            })
            .count()
            .checked_mul(2)
            .ok_or(TerrainError::SizeOverflow)?;
        let bytes = shared_bytes(
            layout.bytes,
            surface_count,
            natural_count.max(1),
            hard_count.max(1),
            limits,
        )?;
        let mut array_offsets = Vec::with_capacity(content.texture_arrays().len());
        let mut offset = 0_u32;
        for array in content.texture_arrays() {
            array_offsets.push(offset);
            offset = offset
                .checked_add(
                    u32::try_from(array.layers().len()).map_err(|_| TerrainError::SizeOverflow)?,
                )
                .ok_or(TerrainError::SizeOverflow)?;
        }
        let mut textures = vec![GpuTexture::default(); texture_count];
        for (id, texture) in content.textures() {
            let array = content
                .texture_arrays()
                .get(texture.array().index())
                .ok_or(TerrainError::InvalidContent("纹理数组引用越界"))?;
            if usize::try_from(texture.layer()).map_err(|_| TerrainError::SizeOverflow)?
                >= array.layers().len()
            {
                return Err(TerrainError::InvalidContent("纹理层引用越界"));
            }
            let layer = array_offsets[texture.array().index()]
                .checked_add(texture.layer())
                .ok_or(TerrainError::SizeOverflow)?;
            let slot = textures
                .get_mut(id.index())
                .ok_or(TerrainError::InvalidContent("纹理编号不是稠密表位置"))?;
            *slot = GpuTexture {
                dimensions: UVec4::new(
                    array.width(),
                    array.height(),
                    layer,
                    mip_count(array.width(), array.height()),
                ),
            };
        }
        let mut surfaces = vec![GpuSurface::default(); surface_count];
        for (id, surface) in content.surfaces() {
            if content.texture(surface.albedo()).is_none() {
                return Err(TerrainError::InvalidContent("表面纹理引用越界"));
            }
            let parameters = surface.parameters();
            let tint = parameters.tint();
            let slot = surfaces
                .get_mut(id.index())
                .ok_or(TerrainError::InvalidContent("表面编号不是稠密表位置"))?;
            *slot = GpuSurface {
                texture: textures
                    .get(surface.albedo().index())
                    .ok_or(TerrainError::InvalidContent("表面颜色纹理索引越界"))?
                    .dimensions,
                tint: Vec4::new(tint[0], tint[1], tint[2], 1.0),
                parameters: Vec4::new(parameters.roughness(), parameters.metallic(), 0.0, 0.0),
            };
        }
        let mut naturals = Vec::with_capacity(natural_count.max(1));
        let mut material_rows = BTreeMap::new();
        for (id, _) in content.natural_materials() {
            let Some(appearance) = content.natural_appearance(id) else {
                continue;
            };
            let row = u32::try_from(naturals.len()).map_err(|_| TerrainError::SizeOverflow)?;
            let surface_indices =
                [appearance.sides(), appearance.top(), appearance.bottom()].map(|surface| {
                    if content.surface(surface).is_none() {
                        Err(TerrainError::InvalidContent("自然外观表面引用越界"))
                    } else {
                        u32::try_from(surface.index()).map_err(|_| TerrainError::SizeOverflow)
                    }
                });
            let [sides, top, bottom] = surface_indices;
            let period = appearance.period();
            naturals.push(GpuNatural {
                surfaces: UVec4::new(sides?, top?, bottom?, u32::from(id.0)),
                projection: Vec4::new(
                    appearance.projection_sharpness(),
                    texture_rate(period),
                    0.0,
                    0.0,
                ),
                hard_neighbors: UVec4::ZERO,
            });
            material_rows.insert(id, row);
        }
        let mut adjacency = vec![BTreeSet::new(); naturals.len()];
        for (a, b, transition) in content.transitions() {
            if transition != TransitionMode::Hard {
                continue;
            }
            let (Some(&a), Some(&b)) = (material_rows.get(&a), material_rows.get(&b)) else {
                continue;
            };
            adjacency[usize::try_from(a).map_err(|_| TerrainError::SizeOverflow)?].insert(b);
            adjacency[usize::try_from(b).map_err(|_| TerrainError::SizeOverflow)?].insert(a);
        }
        let mut hard_neighbors = Vec::with_capacity(hard_count.max(1));
        for (natural, neighbors) in naturals.iter_mut().zip(adjacency) {
            natural.hard_neighbors = UVec4::new(
                u32::try_from(hard_neighbors.len()).map_err(|_| TerrainError::SizeOverflow)?,
                u32::try_from(neighbors.len()).map_err(|_| TerrainError::SizeOverflow)?,
                0,
                0,
            );
            hard_neighbors.extend(neighbors);
        }
        if naturals.is_empty() {
            naturals.push(GpuNatural::default());
        }
        if hard_neighbors.is_empty() {
            hard_neighbors.push(0);
        }
        let image = layout.pack(&content)?;
        Ok(Self {
            content,
            mode,
            image,
            surfaces,
            naturals,
            hard_neighbors,
            material_rows,
            bytes,
        })
    }

    fn geometry(
        content: Arc<CompiledContent>,
        limits: &ContentGpuLimits,
    ) -> Result<Self, TerrainError> {
        let bytes = shared_bytes(4, 1, 1, 1, limits)?;
        let mut image = Image::new(
            Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            vec![255; 4],
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::RENDER_WORLD,
        );
        image.texture_view_descriptor = Some(TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2Array),
            ..Default::default()
        });
        Ok(Self {
            content,
            mode: ShadingMode::Geometry,
            image,
            surfaces: vec![GpuSurface::default()],
            naturals: vec![GpuNatural::default()],
            hard_neighbors: vec![0],
            material_rows: BTreeMap::new(),
            bytes,
        })
    }
}

struct TextureLayout {
    width: u32,
    height: u32,
    layers: u32,
    mips: u32,
    bytes: usize,
}

impl TextureLayout {
    fn checked(content: &CompiledContent, limits: &ContentGpuLimits) -> Result<Self, TerrainError> {
        let mut width = 1;
        let mut height = 1;
        let mut layers = 0_u32;
        for array in content.texture_arrays() {
            width = width.max(array.width());
            height = height.max(array.height());
            layers = layers
                .checked_add(
                    u32::try_from(array.layers().len()).map_err(|_| TerrainError::SizeOverflow)?,
                )
                .ok_or(TerrainError::SizeOverflow)?;
            let expected = mip_count(array.width(), array.height());
            for layer in array.layers() {
                if layer.mips().len()
                    != usize::try_from(expected).map_err(|_| TerrainError::SizeOverflow)?
                {
                    return Err(TerrainError::InvalidContent("纹理 mip 链不完整"));
                }
                for (level, pixels) in layer.mips().iter().enumerate() {
                    let level = u32::try_from(level).map_err(|_| TerrainError::SizeOverflow)?;
                    if pixels.width() != (array.width() >> level).max(1)
                        || pixels.height() != (array.height() >> level).max(1)
                    {
                        return Err(TerrainError::InvalidContent("纹理 mip 原生尺寸不一致"));
                    }
                }
            }
        }
        layers = layers.max(1);
        check_limit(
            "二维纹理宽度",
            u64::from(width),
            u64::from(limits.dimension),
        )?;
        check_limit(
            "二维纹理高度",
            u64::from(height),
            u64::from(limits.dimension),
        )?;
        check_limit("二维数组层数", u64::from(layers), u64::from(limits.layers))?;
        let mips = mip_count(width, height);
        let mut bytes = 0_usize;
        for level in 0..mips {
            let level_bytes = u64::from((width >> level).max(1))
                .checked_mul(u64::from((height >> level).max(1)))
                .and_then(|value| value.checked_mul(4))
                .and_then(|value| value.checked_mul(u64::from(layers)))
                .ok_or(TerrainError::SizeOverflow)?;
            bytes = bytes
                .checked_add(usize::try_from(level_bytes).map_err(|_| TerrainError::SizeOverflow)?)
                .ok_or(TerrainError::SizeOverflow)?;
        }
        Ok(Self {
            width,
            height,
            layers,
            mips,
            bytes,
        })
    }

    fn pack(&self, content: &CompiledContent) -> Result<Image, TerrainError> {
        let mut data = vec![0; self.bytes];
        let mut destination = 0_usize;
        for array in content.texture_arrays() {
            for layer in array.layers() {
                for level in 0..self.mips {
                    let width = (self.width >> level).max(1);
                    let height = (self.height >> level).max(1);
                    let row_bytes = usize::try_from(width)
                        .map_err(|_| TerrainError::SizeOverflow)?
                        .checked_mul(4)
                        .ok_or(TerrainError::SizeOverflow)?;
                    if let Some(source) = layer
                        .mips()
                        .get(usize::try_from(level).map_err(|_| TerrainError::SizeOverflow)?)
                    {
                        let source_row = usize::try_from(source.width())
                            .map_err(|_| TerrainError::SizeOverflow)?
                            .checked_mul(4)
                            .ok_or(TerrainError::SizeOverflow)?;
                        for (row, pixels) in source.rgba().chunks_exact(source_row).enumerate() {
                            let begin = destination
                                .checked_add(
                                    row.checked_mul(row_bytes)
                                        .ok_or(TerrainError::SizeOverflow)?,
                                )
                                .ok_or(TerrainError::SizeOverflow)?;
                            data.get_mut(
                                begin
                                    ..begin
                                        .checked_add(source_row)
                                        .ok_or(TerrainError::SizeOverflow)?,
                            )
                            .ok_or(TerrainError::InvalidContent("纹理打包范围越界"))?
                            .copy_from_slice(pixels);
                        }
                    }
                    destination = destination
                        .checked_add(
                            row_bytes
                                .checked_mul(
                                    usize::try_from(height)
                                        .map_err(|_| TerrainError::SizeOverflow)?,
                                )
                                .ok_or(TerrainError::SizeOverflow)?,
                        )
                        .ok_or(TerrainError::SizeOverflow)?;
                }
            }
        }
        let mut image = Image::new_uninit(
            Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: self.layers,
            },
            TextureDimension::D2,
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::RENDER_WORLD,
        );
        image.data = Some(data);
        image.data_order = TextureDataOrder::LayerMajor;
        image.texture_descriptor.mip_level_count = self.mips;
        image.texture_view_descriptor = Some(TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2Array),
            ..Default::default()
        });
        Ok(image)
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "仅将求出的有界局部周期频率量化为 GPU f32"
)]
pub(super) fn texture_rate(period: TexturePeriod) -> f32 {
    (f64::from(period.repeats.get()) / f64::from(period.cells.get())) as f32
}

fn mip_count(width: u32, height: u32) -> u32 {
    u32::BITS - width.max(height).leading_zeros()
}

fn shared_bytes(
    image: usize,
    surfaces: usize,
    naturals: usize,
    hard: usize,
    limits: &ContentGpuLimits,
) -> Result<usize, TerrainError> {
    let mut total = image;
    for (count, stride) in [
        (surfaces, size_of::<GpuSurface>()),
        (naturals, size_of::<GpuNatural>()),
        (hard, size_of::<u32>()),
    ] {
        let bytes = count
            .checked_mul(stride)
            .ok_or(TerrainError::SizeOverflow)?;
        limits.check_buffer(bytes)?;
        total = total.checked_add(bytes).ok_or(TerrainError::SizeOverflow)?;
    }
    if total > limits.asset_bytes.get() {
        return Err(TerrainError::Budget {
            required: total,
            limit: limits.asset_bytes.get(),
        });
    }
    Ok(total)
}

fn check_limit(resource: &'static str, required: u64, limit: u64) -> Result<(), TerrainError> {
    if required > limit {
        Err(TerrainError::DeviceLimit {
            resource,
            required,
            limit,
        })
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use content::{PackSource, compile};

    use super::*;

    fn content() -> Arc<CompiledContent> {
        let source = PackSource::parse(
            r#"{"format_version":4,"id":"test","dependencies":[]}"#,
            r#"[
                {"operation":"define","id":"test:tex_a","definition":{"kind":"texture","source":{"kind":"solid","size":[3,5],"color":[17,67,131,255]}}},
                {"operation":"define","id":"test:tex_b","definition":{"kind":"texture","source":{"kind":"checker","size":[7,2],"cell_size":1,"colors":[[11,31,97,255],[211,71,23,255]]}}},
                {"operation":"define","id":"test:surface_a","definition":{"kind":"surface","albedo":"test:tex_a","roughness":0.25,"metallic":0.75}},
                {"operation":"define","id":"test:surface_b","definition":{"kind":"surface","albedo":"test:tex_b","tint":[0.5,0.75,1.0]}},
                {"operation":"define","id":"test:a","definition":{"kind":"natural","appearance":{"sides":"test:surface_a","top":"test:surface_b","period":{"cells":7,"repeats":3},"projection_sharpness":4.0}}},
                {"operation":"define","id":"test:b","definition":{"kind":"natural","appearance":{"sides":"test:surface_b","period":{"cells":11,"repeats":2},"projection_sharpness":2.0}}},
                {"operation":"define","id":"test:c","definition":{"kind":"natural","appearance":{"sides":"test:surface_a","period":{"cells":5,"repeats":1},"projection_sharpness":1.0}}},
                {"operation":"define","id":"test:semantic","definition":{"kind":"natural"}},
                {"operation":"define","id":"test:hard","definition":{"kind":"transition","materials":["test:b","test:a"],"mode":"hard"}}
            ]"#,
        ).unwrap();
        Arc::new(compile(&[source]).unwrap())
    }

    fn limits(bytes: usize, device: &WgpuLimits) -> ContentGpuLimits {
        ContentGpuLimits::new(
            NonZeroUsize::new(bytes).unwrap(),
            NonZeroUsize::new(4).unwrap(),
            device,
        )
        .unwrap()
    }

    // 不同尺寸纹理的每级原生像素保持原样且物理padding不参与语义。
    #[test]
    fn texture_mips_preserve_native_pixels_and_dimensions_with_physical_padding() {
        let content = content();
        let plan = ContentGpuAssets::plan(
            Arc::clone(&content),
            ShadingMode::Content,
            &limits(1_000_000, &WgpuLimits::default()),
        )
        .unwrap();
        assert_eq!(
            plan.image.texture_descriptor.size,
            Extent3d {
                width: 7,
                height: 5,
                depth_or_array_layers: 2
            }
        );
        assert_eq!(plan.image.texture_descriptor.mip_level_count, 3);
        assert_eq!(
            plan.image.texture_descriptor.format,
            TextureFormat::Rgba8UnormSrgb
        );
        let data = plan.image.data.as_ref().unwrap();
        let layer_bytes = (7 * 5 + 3 * 2 + 1) * 4;
        for (id, texture) in content.textures() {
            let surface_id = content
                .surfaces()
                .find_map(|(surface_id, surface)| (surface.albedo() == id).then_some(surface_id))
                .unwrap();
            let descriptor = plan.surfaces[surface_id.index()].texture;
            let array = &content.texture_arrays()[texture.array().index()];
            let layer = &array.layers()[usize::try_from(texture.layer()).unwrap()];
            assert_eq!(descriptor.x, array.width());
            assert_eq!(descriptor.y, array.height());
            assert_eq!(usize::try_from(descriptor.w).unwrap(), layer.mips().len());
            let mut offset = usize::try_from(descriptor.z).unwrap() * layer_bytes;
            for (level, source) in layer.mips().iter().enumerate() {
                let physical_width = (7_usize >> level).max(1);
                let physical_height = (5_usize >> level).max(1);
                let native_row = usize::try_from(source.width()).unwrap() * 4;
                for (row, pixels) in source.rgba().chunks_exact(native_row).enumerate() {
                    let begin = offset + row * physical_width * 4;
                    assert_eq!(&data[begin..begin + native_row], pixels);
                    assert!(
                        data[begin + native_row..begin + physical_width * 4]
                            .iter()
                            .all(|&value| value == 0)
                    );
                }
                offset += physical_width * physical_height * 4;
            }
        }
        let actual_bytes = data.len()
            + bytemuck::cast_slice::<_, u8>(&plan.surfaces).len()
            + bytemuck::cast_slice::<_, u8>(&plan.naturals).len()
            + bytemuck::cast_slice::<_, u8>(&plan.hard_neighbors).len();
        assert_eq!(plan.asset_bytes(), actual_bytes);
    }

    // 显式硬边材料对形成对称稀疏邻接且默认平滑不占表。
    #[test]
    fn hard_material_pairs_form_symmetric_sparse_adjacency() {
        let content = content();
        let plan = ContentGpuAssets::plan(
            Arc::clone(&content),
            ShadingMode::Content,
            &limits(1_000_000, &WgpuLimits::default()),
        )
        .unwrap();
        let rows = ["test:a", "test:b", "test:c"]
            .map(|name| plan.material_rows[&content.natural_id(name).unwrap()]);
        for (index, &row) in rows.iter().enumerate() {
            let range = plan.naturals[usize::try_from(row).unwrap()].hard_neighbors;
            let begin = usize::try_from(range.x).unwrap();
            let end = begin + usize::try_from(range.y).unwrap();
            assert_eq!(
                &plan.hard_neighbors[begin..end],
                if index == 0 {
                    &rows[1..2]
                } else if index == 1 {
                    &rows[0..1]
                } else {
                    &[]
                }
            );
        }
        assert_eq!(plan.hard_neighbors.len(), 2);
    }

    // 缺外观只在显式几何模式可绘制且不会得到默认内容行。
    #[test]
    fn missing_appearance_is_reported_in_content_mode_and_allowed_in_geometry_mode() {
        let content = content();
        let semantic = content.natural_id("test:semantic").unwrap();
        let plan = ContentGpuAssets::plan(
            Arc::clone(&content),
            ShadingMode::Content,
            &limits(1_000_000, &WgpuLimits::default()),
        )
        .unwrap();
        let mut images = Assets::<Image>::default();
        let mut buffers = Assets::<ShaderBuffer>::default();
        let assets = plan.install(&mut images, &mut buffers);
        assert_eq!(
            assets.material_row(semantic),
            Err(TerrainError::MissingAppearance(semantic))
        );
        let debug = ContentGpuAssets::plan(
            content,
            ShadingMode::Geometry,
            &limits(1_000_000, &WgpuLimits::default()),
        )
        .unwrap();
        assert_eq!(debug.mode, ShadingMode::Geometry);
        assert!(debug.material_rows.is_empty());
    }

    // 实际设备尺寸层数及完整共享字节超限均拒绝而不裁切。
    #[test]
    fn rejects_device_dimension_layer_and_shared_byte_limits() {
        let content = content();
        let device = WgpuLimits {
            max_texture_dimension_2d: 6,
            ..WgpuLimits::default()
        };
        assert!(matches!(
            ContentGpuAssets::plan(
                Arc::clone(&content),
                ShadingMode::Content,
                &limits(1_000_000, &device)
            ),
            Err(TerrainError::DeviceLimit { .. })
        ));
        let device = WgpuLimits {
            max_texture_dimension_2d: 8192,
            max_texture_array_layers: 1,
            ..WgpuLimits::default()
        };
        assert!(matches!(
            ContentGpuAssets::plan(
                Arc::clone(&content),
                ShadingMode::Content,
                &limits(1_000_000, &device)
            ),
            Err(TerrainError::DeviceLimit { .. })
        ));
        let plan = ContentGpuAssets::plan(
            Arc::clone(&content),
            ShadingMode::Content,
            &limits(1_000_000, &WgpuLimits::default()),
        )
        .unwrap();
        assert!(matches!(
            ContentGpuAssets::plan(
                content,
                ShadingMode::Content,
                &limits(plan.asset_bytes() - 1, &WgpuLimits::default())
            ),
            Err(TerrainError::Budget { .. })
        ));
    }
}
