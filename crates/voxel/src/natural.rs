use std::io;

use crate::{
    BRICK_VOLUME, BrickVoxel, ColumnMask, DensityEncoding, IdEncoding, NaturalId, NaturalSample,
    PaletteBrick,
    codec::{ByteReader, invalid_data},
    density::DensityPayload,
};

/// 不可变自然列 Brick：调色板材料编号 + 4 档按需密度载荷。
#[derive(Debug, Clone)]
pub struct NaturalBrick {
    ids: PaletteBrick<NaturalId>,
    density: DensityPayload,
}

impl NaturalBrick {
    #[must_use]
    pub fn uniform(value: NaturalSample) -> Self {
        Self {
            ids: PaletteBrick::uniform(value.material()),
            density: DensityPayload::uniform(value),
        }
    }

    #[must_use]
    pub fn from_array(samples: &[NaturalSample; BRICK_VOLUME]) -> Self {
        Self {
            ids: PaletteBrick::from_array(&samples.map(NaturalSample::material)),
            density: DensityPayload::encode(samples),
        }
    }

    /// 检查自然砖内是否实际存在满足谓词的材质编号（调色板未命中 `O(P)` 零解包，命中时最坏 `O(512)` 校验位码，全程免密度解包）。
    #[must_use]
    pub fn any_active_material(&self, pred: impl Fn(NaturalId) -> bool) -> bool {
        self.ids.any_active_entry(pred)
    }

    #[must_use]
    pub fn get(&self, voxel: BrickVoxel) -> NaturalSample {
        let material = self.ids.get(voxel);
        let default = NaturalSample::saturated(material).density();
        NaturalSample::from_encoded(material, self.density.get(voxel, default))
    }

    /// 线性高速解包全部自然采样到连续数组（供 `SurfaceNets` 批量拷贝）。
    pub fn decode_into(&self, output: &mut [NaturalSample; BRICK_VOLUME]) {
        if let Some(uniform) = self.uniform_value() {
            output.fill(uniform);
            return;
        }
        let mut materials = [NaturalId(0); BRICK_VOLUME];
        self.ids.decode_into(&mut materials);
        match &self.density {
            DensityPayload::Default => {
                for (out, mat) in output.iter_mut().zip(materials) {
                    *out = NaturalSample::saturated(mat);
                }
            }
            DensityPayload::Constant(density) => {
                for (out, mat) in output.iter_mut().zip(materials) {
                    *out = NaturalSample::from_encoded(mat, *density);
                }
            }
            DensityPayload::Dense(densities) => {
                for (out, (mat, &density)) in output
                    .iter_mut()
                    .zip(materials.into_iter().zip(densities.iter()))
                {
                    *out = NaturalSample::from_encoded(mat, density);
                }
            }
            DensityPayload::Bitmap { present, values } => {
                for (out, mat) in output.iter_mut().zip(materials) {
                    *out = NaturalSample::saturated(mat);
                }
                let mut cursor = 0;
                for (word_idx, &word) in present.iter().enumerate() {
                    let mut bits = word;
                    let base = word_idx * 64;
                    while bits != 0 {
                        let tz = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let linear = base + tz;
                        output[linear] =
                            NaturalSample::from_encoded(materials[linear], values[cursor]);
                        cursor += 1;
                    }
                }
            }
        }
    }

    /// 仅解包 512 字节标量密度场（供仅需密度的构网快速路径使用）。
    pub fn decode_densities_into(&self, output: &mut [u8; BRICK_VOLUME]) {
        match &self.density {
            DensityPayload::Constant(density) => output.fill(*density),
            DensityPayload::Dense(densities) => output.copy_from_slice(densities.as_slice()),
            DensityPayload::Default => {
                if let Some(material) = self.ids.uniform_value() {
                    output.fill(NaturalSample::saturated(material).density());
                    return;
                }
                let mut materials = [NaturalId(0); BRICK_VOLUME];
                self.ids.decode_into(&mut materials);
                for (out, mat) in output.iter_mut().zip(materials) {
                    *out = NaturalSample::saturated(mat).density();
                }
            }
            DensityPayload::Bitmap { present, values } => {
                if let Some(material) = self.ids.uniform_value() {
                    output.fill(NaturalSample::saturated(material).density());
                } else {
                    let mut materials = [NaturalId(0); BRICK_VOLUME];
                    self.ids.decode_into(&mut materials);
                    for (out, mat) in output.iter_mut().zip(materials) {
                        *out = NaturalSample::saturated(mat).density();
                    }
                }
                let mut cursor = 0;
                for (word_idx, &word) in present.iter().enumerate() {
                    let mut bits = word;
                    let base = word_idx * 64;
                    while bits != 0 {
                        let tz = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        output[base + tz] = values[cursor];
                        cursor += 1;
                    }
                }
            }
        }
    }

    #[must_use]
    pub fn edited(&self, edits: &[(BrickVoxel, NaturalSample)]) -> Self {
        let mut output = self.clone();
        let mut samples = [NaturalSample::AIR; BRICK_VOLUME];
        self.decode_into(&mut samples);
        for &(voxel, sample) in edits {
            samples[voxel.linear()] = sample;
            output.ids.set(voxel, sample.material());
        }
        output.density = DensityPayload::encode(&samples);
        output
    }

    #[must_use]
    pub fn compacted(&self) -> Self {
        Self {
            ids: self.ids.compacted(),
            density: self.density.clone(),
        }
    }

    #[must_use]
    pub fn uniform_value(&self) -> Option<NaturalSample> {
        let material = self.ids.uniform_value()?;
        let density = match self.density {
            DensityPayload::Default => NaturalSample::saturated(material).density(),
            DensityPayload::Constant(value) => value,
            _ => return None,
        };
        Some(NaturalSample::from_encoded(material, density))
    }

    #[must_use]
    pub fn mask(&self) -> ColumnMask {
        self.ids.mask()
    }

    #[must_use]
    pub fn id_encoding(&self) -> IdEncoding {
        self.ids.encoding()
    }

    #[must_use]
    pub fn density_encoding(&self) -> DensityEncoding {
        self.density.encoding()
    }

    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        self.ids.heap_bytes() + self.density.heap_bytes()
    }

    pub(crate) fn encode_bytes(&self, out: &mut Vec<u8>) {
        self.ids.encode_tagged(out, |id| id.0);
        self.density.encode_bytes(out);
    }

    pub(crate) fn decode_bytes(reader: &mut ByteReader<'_>) -> io::Result<Self> {
        let ids = PaletteBrick::<NaturalId>::decode_tagged(reader, NaturalId)?;
        let density = DensityPayload::decode_bytes(reader)?;
        match &density {
            DensityPayload::Default => {}
            DensityPayload::Constant(d) => {
                let expect_air = *d >= NaturalSample::SURFACE;
                let valid = if expect_air {
                    ids.mask().is_empty()
                } else {
                    usize::from(ids.mask().count()) == BRICK_VOLUME
                };
                if !valid {
                    return Err(invalid_data(
                        "natural constant density violates material invariant",
                    ));
                }
            }
            DensityPayload::Bitmap { present, values } => {
                let mut cursor = 0;
                for (word_idx, &word) in present.iter().enumerate() {
                    let mut bits = word;
                    let base = word_idx * 64;
                    while bits != 0 {
                        let tz = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let mat = ids.get_linear(base + tz);
                        let den = values[cursor];
                        if (mat.0 == 0) != (den >= NaturalSample::SURFACE) {
                            return Err(invalid_data(
                                "natural bitmap density violates material invariant",
                            ));
                        }
                        cursor += 1;
                    }
                }
            }
            DensityPayload::Dense(densities) => {
                let mut materials = [NaturalId(0); BRICK_VOLUME];
                ids.decode_into(&mut materials);
                for (&mat, &den) in materials.iter().zip(densities.iter()) {
                    if (mat.0 == 0) != (den >= NaturalSample::SURFACE) {
                        return Err(invalid_data(
                            "natural dense density violates material invariant",
                        ));
                    }
                }
            }
        }
        Ok(Self { ids, density })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn natural_brick_decode_and_outside_density_round_trip() {
        let samples = std::array::from_fn(|i| {
            let y = (i / 8) % 8;
            let density = [0, 0, 32, 96, 160, 224, 255, 255][y];
            NaturalSample::new(NaturalId(u16::from(density < 128)), density).unwrap()
        });
        let brick = NaturalBrick::from_array(&samples);
        assert_eq!(brick.density_encoding(), DensityEncoding::Bitmap);
        let mut decoded = [NaturalSample::AIR; BRICK_VOLUME];
        brick.decode_into(&mut decoded);
        assert_eq!(decoded, samples);
        let mut densities = [0_u8; BRICK_VOLUME];
        brick.decode_densities_into(&mut densities);
        assert_eq!(densities, samples.map(NaturalSample::density));

        // 材料全零仍保留外部详细密度。
        let outside = NaturalSample::new(NaturalId(0), 144).unwrap();
        let edited = NaturalBrick::uniform(NaturalSample::AIR)
            .edited(&[(BrickVoxel::new(7).unwrap(), outside)])
            .compacted();
        assert_eq!(edited.mask().count(), 0);
        assert_eq!(edited.uniform_value(), None);
        assert_eq!(edited.get(BrickVoxel::new(7).unwrap()), outside);
    }
}
