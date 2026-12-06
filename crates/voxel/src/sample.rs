use std::num::NonZeroU16;

/// 自然材料运行时编号，`0` 表示无材料。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct NaturalId(pub u16);

/// 方块状态运行时编号，`0` 表示空气。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct BlockId(pub u16);

/// 液体状态运行时编号，`0` 表示无液体。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct LiquidId(pub u16);

/// 格心处的合法自然采样，始终保持 `(material == 0) == (density >= SURFACE)`。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NaturalSample {
    material: NaturalId,
    density: u8,
}

impl NaturalSample {
    pub const AIR: Self = Self {
        material: NaturalId(0),
        density: u8::MAX,
    };
    pub const SURFACE: u8 = 128;
    pub const UNITS_PER_VOXEL: u8 = 64;

    /// 受检构造自然采样；材料为空与密度内外关系不一致时返回 `None`。
    #[must_use]
    pub const fn new(material: NaturalId, density: u8) -> Option<Self> {
        if (material.0 == 0) == (density >= Self::SURFACE) {
            Some(Self { material, density })
        } else {
            None
        }
    }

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

    #[must_use]
    pub const fn saturated(material: NaturalId) -> Self {
        Self {
            material,
            density: if material.0 == 0 { u8::MAX } else { 0 },
        }
    }

    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "显式四舍五入并 clamp 到 u8 值域后量化"
    )]
    pub fn encode_distance(distance: f64) -> u8 {
        debug_assert!(!distance.is_nan());
        (f64::from(Self::SURFACE) + f64::from(Self::UNITS_PER_VOXEL) * distance)
            .round()
            .clamp(0.0, f64::from(u8::MAX)) as u8
    }

    pub(crate) fn from_encoded(material: NaturalId, density: u8) -> Self {
        debug_assert_eq!(material.0 == 0, density >= Self::SURFACE);
        Self { material, density }
    }

    #[must_use]
    pub const fn material(self) -> NaturalId {
        self.material
    }

    #[must_use]
    pub const fn density(self) -> u8 {
        self.density
    }

    #[must_use]
    pub const fn is_inside(self) -> bool {
        self.density < Self::SURFACE
    }
}

/// 单格三列采样。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VoxelSample {
    pub natural: NaturalSample,
    pub block: BlockId,
    pub liquid: LiquidId,
}

impl VoxelSample {
    pub const AIR: Self = Self {
        natural: NaturalSample::AIR,
        block: BlockId(0),
        liquid: LiquidId(0),
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn natural_sample_enforces_material_density_invariant() {
        for (distance, expected) in [(-2.0, 0), (-0.5, 96), (0.0, 128), (0.5, 160), (2.0, 255)] {
            assert_eq!(NaturalSample::encode_distance(distance), expected);
        }
        assert!(NaturalSample::new(NaturalId(0), 127).is_none());
        assert!(NaturalSample::new(NaturalId(1), 128).is_none());
        assert_eq!(NaturalSample::saturated(NaturalId(0)), NaturalSample::AIR);
        assert_eq!(NaturalSample::saturated(NaturalId(3)).density(), 0);
        let from_d = NaturalSample::from_density(96, NonZeroU16::new(2).unwrap());
        assert_eq!(from_d.material(), NaturalId(2));
        assert!(from_d.is_inside());
    }
}
