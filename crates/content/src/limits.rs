use crate::{CompileError, TextureError, resource::mip_texels};

/// 实际内容编译与产物加载共用的资源预算，不对超限输入做缩放或裁剪。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContentLimits {
    /// 输入操作数和最终有效定义数的分别上限。
    pub max_definitions: usize,
    /// 源形状定义数与旋转后唯一编译几何数的分别上限，Cube 也占一个编译几何。
    pub max_shapes: usize,
    /// 源盒总数、规范定义盒总数和唯一编译形状盒总数的分别上限。
    pub max_shape_boxes: usize,
    /// 唯一编译形状的外露矩形总数上限。
    pub max_shape_patches: usize,
    /// 单次形状编译的坐标分割单元上限，在临时三维工作集分配前检查。
    pub max_shape_cells: usize,
    /// 有效纹理数量上限。
    pub max_textures: usize,
    /// 任一纹理边的像素上限。
    pub max_texture_dimension: u32,
    /// 所有纹理完整 mip 链的像素总数上限。
    pub max_total_texels: u64,
    /// 完整 mip 链 RGBA8 载荷的总字节上限。
    pub max_compiled_bytes: usize,
    /// 完整 JSON 产物的字节上限，在反序列化前检查。
    pub max_artifact_bytes: usize,
}
impl Default for ContentLimits {
    fn default() -> Self {
        Self {
            max_definitions: 65_535,
            max_shapes: 4_096,
            max_shape_boxes: 65_536,
            max_shape_patches: 262_144,
            max_shape_cells: 1_048_576,
            max_textures: 4_096,
            max_texture_dimension: 4_096,
            max_total_texels: 16 * 1024 * 1024,
            max_compiled_bytes: 64 * 1024 * 1024,
            max_artifact_bytes: 512 * 1024 * 1024,
        }
    }
}

pub(crate) struct TextureBudget {
    limits: ContentLimits,
    textures: usize,
    texels: u64,
}
impl TextureBudget {
    pub(crate) const fn new(limits: ContentLimits) -> Self {
        Self {
            limits,
            textures: 0,
            texels: 0,
        }
    }

    pub(crate) fn reserve(&mut self, width: u32, height: u32) -> Result<(), CompileError> {
        let texels = mip_texels(width, height).map_err(CompileError::Texture)?;
        check(
            "纹理边长",
            u64::from(width.max(height)),
            u64::from(self.limits.max_texture_dimension),
        )?;
        let textures = self
            .textures
            .checked_add(1)
            .ok_or(CompileError::Texture(TextureError::SizeOverflow))?;
        check_usize("纹理数量", textures, self.limits.max_textures)?;
        let total = self
            .texels
            .checked_add(texels)
            .ok_or(CompileError::Texture(TextureError::SizeOverflow))?;
        check("完整 mip 像素总数", total, self.limits.max_total_texels)?;
        let bytes = total
            .checked_mul(4)
            .ok_or(CompileError::Texture(TextureError::SizeOverflow))?;
        check(
            "编译像素总字节",
            bytes,
            as_u64(self.limits.max_compiled_bytes)?,
        )?;
        self.textures = textures;
        self.texels = total;
        Ok(())
    }
}

pub(crate) fn check_usize(
    limit: &'static str,
    actual: usize,
    maximum: usize,
) -> Result<(), CompileError> {
    check(limit, as_u64(actual)?, as_u64(maximum)?)
}

fn as_u64(value: usize) -> Result<u64, CompileError> {
    u64::try_from(value).map_err(|_| CompileError::Texture(TextureError::SizeOverflow))
}

fn check(limit: &'static str, actual: u64, maximum: u64) -> Result<(), CompileError> {
    if actual > maximum {
        return Err(CompileError::LimitExceeded {
            limit,
            actual,
            maximum,
        });
    }
    Ok(())
}
