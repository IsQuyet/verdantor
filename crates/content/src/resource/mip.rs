use std::num::NonZeroU128;

use super::{TextureError, TexturePixels, byte_length, srgb};

/// 完整 mip 链使用 GPU 的逐级向下取整尺寸，奇数边通过整数覆盖权重纳入全部像素。
pub(crate) fn mip_chain(base: TexturePixels) -> Result<Vec<TexturePixels>, TextureError> {
    let mut result = vec![base];
    while let Some(previous) = result.last() {
        if previous.width() == 1 && previous.height() == 1 {
            break;
        }
        let next = downsample(previous)?;
        result.push(next);
    }
    Ok(result)
}

pub(crate) fn validate_mips(mips: &[TexturePixels]) -> Result<bool, TextureError> {
    let Some(first) = mips.first() else {
        return Ok(false);
    };
    let mut previous = first;
    for current in &mips[1..] {
        if previous.width() == 1 && previous.height() == 1 {
            return Ok(false);
        }
        if downsample(previous)? != *current {
            return Ok(false);
        }
        previous = current;
    }
    Ok(previous.width() == 1 && previous.height() == 1)
}

fn downsample(source: &TexturePixels) -> Result<TexturePixels, TextureError> {
    let width = (source.width() / 2).max(1);
    let height = (source.height() / 2).max(1);
    let mut rgba = Vec::with_capacity(byte_length(width, height)?);
    for y in 0..height {
        for x in 0..width {
            rgba.extend_from_slice(&filter(source, [x, y], [width, height])?);
        }
    }
    TexturePixels::new(width, height, rgba)
}

fn filter(
    source: &TexturePixels,
    [x, y]: [u32; 2],
    [width, height]: [u32; 2],
) -> Result<[u8; 4], TextureError> {
    let x_range = coverage(x, source.width(), width);
    let y_range = coverage(y, source.height(), height);
    let mut color = [0_u128; 3];
    let mut alpha = 0_u128;
    let area = u128::from(source.width()) * u128::from(source.height());
    for source_y in y_range.0..y_range.1 {
        let weight_y = overlap(y, source_y, source.height(), height);
        for source_x in x_range.0..x_range.1 {
            let weight =
                u128::from(weight_y) * u128::from(overlap(x, source_x, source.width(), width));
            let offset = usize::try_from(
                (u64::from(source_y) * u64::from(source.width()) + u64::from(source_x)) * 4,
            )
            .map_err(|_| TextureError::SizeOverflow)?;
            let pixel = &source.rgba()[offset..offset + 4];
            let weighted_alpha = u128::from(pixel[3]) * weight;
            alpha += weighted_alpha;
            for (sum, &channel) in color.iter_mut().zip(pixel) {
                *sum += u128::from(srgb::decode(channel)) * weighted_alpha;
            }
        }
    }
    // RGB 在线性空间按覆盖率预乘后过滤，避免透明彩边。alpha 始终按线性覆盖率平均。
    let mut output = [0; 4];
    if let Some(coverage) = NonZeroU128::new(alpha) {
        for (target, sum) in output.iter_mut().zip(color) {
            let linear = u64::try_from((sum + alpha / 2) / coverage)
                .map_err(|_| TextureError::SizeOverflow)?;
            *target = srgb::encode(linear);
        }
    }
    output[3] = u8::try_from((alpha + area / 2) / area).map_err(|_| TextureError::SizeOverflow)?;
    Ok(output)
}

fn coverage(index: u32, source: u32, destination: u32) -> (u32, u32) {
    let start = u64::from(index) * u64::from(source);
    let end = u64::from(index + 1) * u64::from(source);
    // 两个商都不超过 source，因此转换由范围不变量保证。
    (
        quotient(start, destination),
        quotient(end.div_ceil(u64::from(destination)), 1),
    )
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "覆盖区间的商不超过 u32 源维度"
)]
fn quotient(value: u64, divisor: u32) -> u32 {
    (value / u64::from(divisor)) as u32
}

fn overlap(destination_index: u32, source_index: u32, source: u32, destination: u32) -> u64 {
    let left = (u64::from(destination_index) * u64::from(source))
        .max(u64::from(source_index) * u64::from(destination));
    let right = (u64::from(destination_index + 1) * u64::from(source))
        .min((u64::from(source_index) + 1) * u64::from(destination));
    right - left
}

#[cfg(test)]
mod tests {
    use super::*;

    // 黑白像素在线性空间平均后编码为 sRGB 188。
    #[test]
    fn black_white_average_is_filtered_in_linear_space() {
        let levels =
            mip_chain(TexturePixels::new(2, 1, vec![0, 0, 0, 255, 255, 255, 255, 255]).unwrap())
                .unwrap();
        assert_eq!(levels[1].rgba(), &[188, 188, 188, 255]);
    }

    // 奇数边尾部像素参与降采样，三像素黑黑白平均编码为 156。
    #[test]
    fn odd_edge_pixels_contribute_to_downsampling() {
        let levels = mip_chain(
            TexturePixels::new(3, 1, vec![0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 255]).unwrap(),
        )
        .unwrap();
        assert_eq!(levels[1].rgba(), &[156, 156, 156, 255]);
    }

    // 全透明覆盖降采样后保持透明黑。
    #[test]
    fn fully_transparent_pixels_downsample_to_transparent_black() {
        let levels =
            mip_chain(TexturePixels::new(2, 1, vec![255, 0, 0, 0, 0, 0, 255, 0]).unwrap()).unwrap();
        assert_eq!(levels[1].rgba(), &[0; 4]);
    }

    // 透明彩色像素的颜色不污染不透明像素，覆盖率仍参与平均。
    #[test]
    fn transparent_colors_do_not_bleed_into_opaque_pixels() {
        let levels =
            mip_chain(TexturePixels::new(2, 1, vec![255, 0, 0, 0, 0, 0, 255, 255]).unwrap())
                .unwrap();
        assert_eq!(levels[1].rgba(), &[0, 0, 255, 128]);
    }
}
