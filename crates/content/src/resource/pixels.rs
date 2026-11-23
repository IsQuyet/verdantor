use std::fmt;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// 纹理尺寸、字节布局或过程纹理参数无效。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TextureError {
    /// 两个维度都必须非零。
    EmptySize,
    /// 尺寸无法由当前地址空间中的 RGBA8 载荷表达。
    SizeOverflow,
    /// 字节数必须精确等于宽乘高乘四。
    ByteLength {
        /// 布局要求的字节数。
        expected: usize,
        /// 实际字节数。
        actual: usize,
    },
    /// 棋盘单元边长不能为零。
    EmptyCell,
}
impl fmt::Display for TextureError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySize => formatter.write_str("纹理宽高必须非零"),
            Self::SizeOverflow => formatter.write_str("纹理 RGBA8 字节数超出可表示范围"),
            Self::ByteLength { expected, actual } => {
                write!(formatter, "纹理需要 {expected} 字节，实际为 {actual}")
            }
            Self::EmptyCell => formatter.write_str("棋盘纹理单元边长必须非零"),
        }
    }
}
impl std::error::Error for TextureError {}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct PixelData {
    #[schemars(range(min = 1))]
    width: u32,
    #[schemars(range(min = 1))]
    height: u32,
    rgba: Vec<u8>,
}

/// 紧密排列的可信 RGBA8 sRGB 像素，alpha 为线性覆盖率。
///
/// 图像解码由 I/O 层执行。本类型只保证非零尺寸和精确字节布局，编译预算另行验证。
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(try_from = "PixelData")]
pub struct TexturePixels(PixelData);
impl TexturePixels {
    /// 校验已解码图像的尺寸和字节布局，不截断也不补齐输入。
    ///
    /// # Errors
    ///
    /// 零尺寸、受检运算溢出或 RGBA8 字节长度不符时返回错误。
    pub fn new(width: u32, height: u32, rgba: Vec<u8>) -> Result<Self, TextureError> {
        let expected = byte_length(width, height)?;
        if rgba.len() != expected {
            return Err(TextureError::ByteLength {
                expected,
                actual: rgba.len(),
            });
        }
        Ok(Self(PixelData {
            width,
            height,
            rgba,
        }))
    }

    /// 基于像素的宽度。
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.0.width
    }

    /// 基于像素的高度。
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.0.height
    }

    /// 行优先、无填充的 RGBA8 sRGB 字节。
    #[must_use]
    pub fn rgba(&self) -> &[u8] {
        &self.0.rgba
    }

    /// 将像素所有权交给上传或编码适配器。
    #[must_use]
    pub fn into_rgba(self) -> Vec<u8> {
        self.0.rgba
    }

    pub(crate) fn is_opaque(&self) -> bool {
        self.0.rgba.chunks_exact(4).all(|pixel| pixel[3] == u8::MAX)
    }
}
impl Serialize for TexturePixels {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}
impl TryFrom<PixelData> for TexturePixels {
    type Error = TextureError;

    fn try_from(value: PixelData) -> Result<Self, Self::Error> {
        Self::new(value.width, value.height, value.rgba)
    }
}

pub(crate) fn byte_length(width: u32, height: u32) -> Result<usize, TextureError> {
    if width == 0 || height == 0 {
        return Err(TextureError::EmptySize);
    }
    u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|pixels| pixels.checked_mul(4))
        .and_then(|bytes| usize::try_from(bytes).ok())
        .ok_or(TextureError::SizeOverflow)
}

pub(crate) fn mip_texels(mut width: u32, mut height: u32) -> Result<u64, TextureError> {
    byte_length(width, height)?;
    let mut total = 0_u64;
    loop {
        total = total
            .checked_add(u64::from(width) * u64::from(height))
            .ok_or(TextureError::SizeOverflow)?;
        if width == 1 && height == 1 {
            return Ok(total);
        }
        width = (width / 2).max(1);
        height = (height / 2).max(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 可信像素拒绝零尺寸、字节长度不符及尺寸溢出，反序列化同样验证布局。
    #[test]
    fn texture_pixels_reject_zero_size_invalid_length_and_overflow() {
        assert_eq!(
            TexturePixels::new(0, 1, vec![]),
            Err(TextureError::EmptySize)
        );
        assert_eq!(
            TexturePixels::new(1, 1, vec![0; 3]),
            Err(TextureError::ByteLength {
                expected: 4,
                actual: 3
            })
        );
        assert_eq!(
            TexturePixels::new(u32::MAX, u32::MAX, vec![]),
            Err(TextureError::SizeOverflow)
        );
        assert!(
            serde_json::from_str::<TexturePixels>(r#"{"width":1,"height":1,"rgba":[0]}"#).is_err()
        );
    }
}
