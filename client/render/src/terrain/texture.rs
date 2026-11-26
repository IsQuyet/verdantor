use bevy_asset::RenderAssetUsages;
use bevy_image::Image;
use bevy_render::render_resource::{
    Extent3d, TextureDataOrder, TextureDimension, TextureFormat, TextureViewDescriptor,
    TextureViewDimension,
};
use content::{CompiledContent, TexturePeriod};

use super::{
    TerrainError,
    limits::{ContentGpuLimits, check_limit},
};

pub(super) struct TextureLayout {
    width: u32,
    height: u32,
    layers: u32,
    mips: u32,
    pub(super) bytes: usize,
}

impl TextureLayout {
    pub(super) fn checked(
        content: &CompiledContent,
        limits: &ContentGpuLimits,
    ) -> Result<Self, TerrainError> {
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

    pub(super) fn pack(&self, content: &CompiledContent) -> Result<Image, TerrainError> {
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

pub(super) fn mip_count(width: u32, height: u32) -> u32 {
    u32::BITS - width.max(height).leading_zeros()
}
