use crate::{
    BRICK_VOLUME, BrickIndex, ColumnMask, DensityEncoding, IdEncoding, NaturalId, NaturalSample,
    PaletteBrick, density::DensityPayload,
};

/// 不可变自然列 Brick，材料与密度作为一组可信采样共同编码。
///
/// 即使材料全部为零，也会保留外部的详细密度。内容占用为零不是删除密度的依据。
#[derive(Debug, Clone)]
pub struct NaturalBrick {
    ids: PaletteBrick<NaturalId>,
    density: DensityPayload,
}

impl NaturalBrick {
    /// 构造全 Brick 相同的自然采样。
    #[must_use]
    pub fn uniform(value: NaturalSample) -> Self {
        Self {
            ids: PaletteBrick::uniform(value.material()),
            density: DensityPayload::uniform(value),
        }
    }

    /// 编码完整的合法采样数组，不接受独立的材料数组与密度数组。
    #[must_use]
    pub fn from_array(samples: &[NaturalSample; BRICK_VOLUME]) -> Self {
        Self {
            ids: PaletteBrick::from_array(&samples.map(NaturalSample::material)),
            density: DensityPayload::encode(samples),
        }
    }

    /// 读取完整自然采样，使用材料恢复未保存的默认密度。
    #[must_use]
    pub fn get(&self, index: BrickIndex) -> NaturalSample {
        let material = self.ids.get(index);
        let default = NaturalSample::saturated(material).density();
        NaturalSample::from_encoded(material, self.density.get(index, default))
    }

    /// 解码到可复用的连续工作数组。
    pub fn decode_into(&self, output: &mut [NaturalSample; BRICK_VOLUME]) {
        for index in BrickIndex::all() {
            output[index.linear()] = self.get(index);
        }
    }

    /// 批量编辑时只解码和重新编码一次密度，材料沿用调色板增长规则。
    #[must_use]
    pub fn edited(&self, edits: &[(BrickIndex, NaturalSample)]) -> Self {
        let mut output = self.clone();
        let mut samples = [NaturalSample::AIR; BRICK_VOLUME];
        self.decode_into(&mut samples);
        for &(index, sample) in edits {
            samples[index.linear()] = sample;
            output.ids.set(index, sample.material());
        }
        output.density = DensityPayload::encode(&samples);
        output
    }

    /// 清理材料死条目和编码，不改变采样值。
    #[must_use]
    pub fn compacted(&self) -> Self {
        Self {
            ids: self.ids.compacted(),
            density: self.density.clone(),
        }
    }

    /// 当前编码已经证明均匀时返回其采样。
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

    /// 自然材料的内容占用，不是格盒的几何候选掩码。
    #[must_use]
    pub fn mask(&self) -> ColumnMask {
        self.ids.mask()
    }

    /// 材料当前使用的调色板编码。
    #[must_use]
    pub fn id_encoding(&self) -> IdEncoding {
        self.ids.encoding()
    }

    /// 密度当前使用的按需编码。
    #[must_use]
    pub fn density_encoding(&self) -> DensityEncoding {
        self.density.encoding()
    }

    /// 密度载荷的堆字节数，不含内联常量、枚举与分配器元数据。
    #[must_use]
    pub fn density_heap_bytes(&self) -> usize {
        self.density.heap_bytes()
    }

    /// 此 Brick 拥有的堆字节数，不含对象本身。
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        self.ids.heap_bytes() + self.density.heap_bytes()
    }

    /// 克隆后实际保留的堆分配字节数，不含对象本身。
    pub(crate) fn clone_heap_bytes(&self) -> usize {
        self.ids.clone_heap_bytes() + self.density.clone_heap_bytes()
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    // 自然材料全零仍保留详细密度且整理无损。
    #[test]
    fn zero_materials_preserve_detailed_density_through_compaction() {
        let samples = std::array::from_fn(|index| {
            NaturalSample::new(NaturalId(0), if index == 0 { 144 } else { 255 }).unwrap()
        });
        let brick = NaturalBrick::from_array(&samples);
        assert_eq!(brick.mask().count(), 0);
        assert_eq!(brick.id_encoding(), IdEncoding::Uniform);
        assert_eq!(brick.density_encoding(), DensityEncoding::Bitmap);
        assert_eq!(brick.uniform_value(), None);
        let mut decoded = [NaturalSample::AIR; BRICK_VOLUME];
        brick.compacted().decode_into(&mut decoded);
        assert_eq!(decoded, samples);
    }

    // 平面详细采样形成三百二十字节载荷。
    #[test]
    fn detailed_plane_samples_use_a_320_byte_density_payload() {
        let samples = std::array::from_fn(|index| {
            let y = index / 8 % 8;
            let density = [0, 0, 32, 96, 160, 224, 255, 255][y];
            NaturalSample::new(NaturalId(u16::from(density < 128)), density).unwrap()
        });
        let brick = NaturalBrick::from_array(&samples);
        assert_eq!(brick.density_encoding(), DensityEncoding::Bitmap);
        assert_eq!(brick.density_heap_bytes(), 320);
        for index in BrickIndex::all() {
            assert_eq!(brick.get(index), samples[index.linear()]);
        }
    }

    fn check_natural_batch_edits(
        edits: Vec<(u16, u8, u16)>,
    ) -> proptest::test_runner::TestCaseResult {
        let mut values = [NaturalSample::AIR; BRICK_VOLUME];
        let edits: Vec<_> = edits
            .into_iter()
            .map(|(index, density, material)| {
                let index = BrickIndex::new(index).unwrap();
                let material = NaturalId(if density < 128 { material } else { 0 });
                let sample = NaturalSample::new(material, density).unwrap();
                values[index.linear()] = sample;
                (index, sample)
            })
            .collect();
        let original = NaturalBrick::uniform(NaturalSample::AIR);
        let brick = original.edited(&edits);
        let compact = brick.compacted();
        for index in BrickIndex::all() {
            prop_assert_eq!(original.get(index), NaturalSample::AIR);
            prop_assert_eq!(brick.get(index), values[index.linear()]);
            prop_assert_eq!(compact.get(index), values[index.linear()]);
        }
        Ok(())
    }

    proptest! {
        // 自然批量编辑与朴素采样数组一致。
        #[test]
        fn natural_batch_edits_match_a_plain_sample_array(
            edits in prop::collection::vec((0_u16..512, any::<u8>(), 1_u16..=u16::MAX), 0..1000),
        ) {
            check_natural_batch_edits(edits)?;
        }
    }
}
