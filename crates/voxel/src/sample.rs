use std::num::NonZeroU16;

use crate::{BlockId, LiquidId, NaturalId, VoxelError};

/// 格心处的合法自然采样。
///
/// 始终满足 `(material == 0) == (density >= 128)`，材料与密度只能一起构造。
///
/// ```
/// use voxel::{NaturalId, NaturalSample};
/// let rock = NaturalSample::new(NaturalId(1), 96)?;
/// assert!(rock.is_inside());
/// assert!(NaturalSample::new(NaturalId(0), 96).is_err());
/// # Ok::<(), voxel::VoxelError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NaturalSample {
    material: NaturalId,
    density: u8,
}

impl NaturalSample {
    /// 饱和的外部采样，既无自然材料也无详细密度。
    pub const AIR: Self = Self {
        material: NaturalId(0),
        density: u8::MAX,
    };
    /// 自然场的表面阈值，小于该值的采样在内部。
    pub const SURFACE: u8 = 128;
    /// 每个采样间距对应的密度单位数。
    pub const UNITS_PER_VOXEL: u8 = 64;

    /// 距表面达到该采样间距数时，两侧都已进入饱和值。
    pub const SATURATION_DISTANCE: u8 = Self::SURFACE.div_ceil(Self::UNITS_PER_VOXEL);

    /// 将相对表面的有符号距离按采样间距量化，负数表示内部。
    ///
    /// 调用方提供已经过校验或内部计算的距离。无穷远距离量化为相应饱和值。
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "显式四舍五入并将标量饱和到 u8 值域后量化"
    )]
    pub fn encode_distance(distance: f64) -> u8 {
        debug_assert!(!distance.is_nan());
        (f64::from(Self::SURFACE) + f64::from(Self::UNITS_PER_VOXEL) * distance)
            .round()
            .clamp(0.0, f64::from(u8::MAX)) as u8
    }

    /// 受检构造自然采样，不静默修正材料或密度。
    ///
    /// # Errors
    ///
    /// 材料是否为空与密度的内外关系不一致时返回错误。
    pub const fn new(material: NaturalId, density: u8) -> Result<Self, VoxelError> {
        if (material.0 == 0) == (density >= Self::SURFACE) {
            Ok(Self { material, density })
        } else {
            Err(VoxelError::InconsistentNaturalSample)
        }
    }

    /// 根据密度与选定的内部材料生成合法采样。
    ///
    /// `inside_material` 是内部一侧的材料选择，不是待验证的实际材料值。
    /// 外部采样按定义没有自然材料。解码既有材料/密度对仍使用 [`Self::new`]。
    #[must_use]
    pub const fn from_density(density: u8, inside_material: NonZeroU16) -> Self {
        Self {
            material: NaturalId(if density < Self::SURFACE {
                inside_material.get()
            } else {
                0
            }),
            density,
        }
    }

    pub(crate) fn from_encoded(material: NaturalId, density: u8) -> Self {
        // 编码只接收合法采样，默认密度由同一材料恢复，不再引入未受检输入。
        debug_assert_eq!(material.0 == 0, density >= Self::SURFACE);
        Self { material, density }
    }

    /// 根据材料恢复其默认饱和密度。
    #[must_use]
    pub const fn saturated(material: NaturalId) -> Self {
        Self {
            material,
            density: if material.0 == 0 { u8::MAX } else { 0 },
        }
    }

    /// 自然材料编号。
    #[must_use]
    pub const fn material(self) -> NaturalId {
        self.material
    }

    /// 格心处的密度值。
    #[must_use]
    pub const fn density(self) -> u8 {
        self.density
    }

    /// 采样是否在自然场内部，不表示格盒是否与曲面相交。
    #[must_use]
    pub const fn is_inside(self) -> bool {
        self.density < Self::SURFACE
    }
}

/// 单格三列结果，只保证结构合法，不自行解释内容编号与共存规则。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VoxelSample {
    /// 材料与密度作为一个不可分的合法采样。
    pub natural: NaturalSample,
    /// 方块状态编号。
    pub block: BlockId,
    /// 液体状态编号。
    pub liquid: LiquidId,
}

impl VoxelSample {
    /// 三列均无内容的饱和空气。
    pub const AIR: Self = Self {
        natural: NaturalSample::AIR,
        block: BlockId(0),
        liquid: LiquidId(0),
    };
}

/// 由绑定的内容快照提供编号存在性与共存规则。
///
/// 数据构造与玩家放置是不同职责。生成、解码和编辑发布前均可使用此检查，
/// 权限、掉落与放置替换规则不进入该接口。同一采样在同一内容上下文中
/// 必须得到相同判定，检查的次数和遍历顺序不属于该接口的语义。
pub trait SampleRules {
    /// 内容校验的具体诊断，由内容系统定义。
    type Error;

    /// 检查三列编号是否存在，以及这组内容能否同格存在。
    ///
    /// # Errors
    ///
    /// 任一编号或共存关系不符合该内容快照时返回对应诊断。
    fn validate(&self, sample: VoxelSample) -> Result<(), Self::Error>;
}

#[cfg(test)]
mod tests {
    use super::*;

    // 同一标量编码保留格心的半格距离，并在窄带两侧饱和。
    #[test]
    fn signed_distance_encodes_half_cells_and_saturation() {
        for (distance, expected) in [(-2.0, 0), (-0.5, 96), (0.0, 128), (0.5, 160), (2.0, 255)] {
            assert_eq!(NaturalSample::encode_distance(distance), expected);
        }
    }

    // 所有密度与材料组合严格遵循同一关系。
    #[test]
    fn all_density_material_pairs_follow_the_same_invariant() {
        for material in [NaturalId(0), NaturalId(1), NaturalId(u16::MAX)] {
            for density in 0..=u8::MAX {
                let sample = NaturalSample::new(material, density);
                assert_eq!(sample.is_ok(), (material.0 == 0) == (density >= 128));
                if let Ok(sample) = sample {
                    assert_eq!((sample.material(), sample.density()), (material, density));
                }
            }
        }
    }

    // 密度构造器从内部材料选择生成同一条合法关系。
    #[test]
    fn density_constructor_uses_inside_material_to_preserve_the_invariant() {
        for material in [NonZeroU16::MIN, NonZeroU16::new(u16::MAX).unwrap()] {
            for density in 0..=u8::MAX {
                let sample = NaturalSample::from_density(density, material);
                let actual = NaturalId(if density < 128 { material.get() } else { 0 });
                assert_eq!(sample, NaturalSample::new(actual, density).unwrap());
            }
        }
    }

    // 默认密度由材料恢复但详细外部密度并非空气默认值。
    #[test]
    fn materials_restore_default_density_without_erasing_detailed_outside_samples() {
        assert_eq!(NaturalSample::saturated(NaturalId(0)), NaturalSample::AIR);
        assert_eq!(NaturalSample::saturated(NaturalId(9)).density(), 0);
        let outside = NaturalSample::new(NaturalId(0), 144).unwrap();
        assert!(!outside.is_inside());
        assert_ne!(outside, NaturalSample::AIR);
    }
}
