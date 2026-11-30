use space::{ChunkKey, WorldPos};

/// 一个 Surface Nets 面实际跨过的格心采样边，最小端点位于归属 Chunk。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NaturalFaceSource {
    lower: [u8; 3],
    direction: u8,
}

impl NaturalFaceSource {
    pub(crate) const fn new(lower: [u8; 3], axis: u8, lower_inside: bool) -> Self {
        Self {
            lower,
            direction: axis + if lower_inside { 0 } else { 3 },
        }
    }

    /// 按自然内部、外部顺序返回实际采样位置。
    ///
    /// `key` 是该面所属 Chunk，按该原点解释采样边。若端点无法寻址，返回 `None`。
    #[must_use]
    pub fn samples(self, key: ChunkKey) -> Option<[WorldPos; 2]> {
        let lower = self.lower.map(i64::from);
        let mut upper = lower;
        upper[usize::from(self.direction % 3)] += 1;
        // 世界边缘使用恒定延拓，延伸到世界外的采样边不会跨面。
        let low = key.origin().checked_offset(lower).ok()?;
        let high = key.origin().checked_offset(upper).ok()?;
        Some(if self.direction < 3 {
            [low, high]
        } else {
            [high, low]
        })
    }
}
