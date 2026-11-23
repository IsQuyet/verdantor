use voxel::{MemoryUsage, NaturalId};

use super::AppearanceError;

/// 一个真实自然材料对源顶点的非负显示贡献，不是 GPU 层号。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaterialInfluence {
    pub(super) material: NaturalId,
    pub(super) weight: f32,
}

impl MaterialInfluence {
    /// 来源内容快照中的自然材料编号，永不指向空气。
    #[must_use]
    pub const fn material(self) -> NaturalId {
        self.material
    }

    /// 此顶点的归一化权重，GPU 转换只损失 f32 表达精度，不截取前几个材料。
    #[must_use]
    pub const fn weight(self) -> f32 {
        self.weight
    }
}

#[derive(Debug, Clone, Copy)]
struct Span {
    start: u32,
    count: u32,
}

/// 与源几何顶点逐一对应的稀疏材料分布，列表按真实材料编号排序。
///
/// 曲面分布从同一冻结场求得。原始格盒保持占据格的单材料权重 1，
/// 不借曲面插值来平滑格盒的材料身份。
#[derive(Debug)]
pub struct MaterialMixtures {
    spans: Box<[Span]>,
    influences: Box<[MaterialInfluence]>,
}

impl MaterialMixtures {
    /// 对应的源几何顶点数。
    #[must_use]
    pub fn len(&self) -> usize {
        self.spans.len()
    }

    /// 是否为已知没有顶点的结果。
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    /// 取得源顶点的完整材料集合，不是拆点后的 GPU 顶点编号。
    #[must_use]
    pub fn vertex(&self, index: u32) -> Option<&[MaterialInfluence]> {
        let span = self.spans.get(usize::try_from(index).ok()?)?;
        let start = usize::try_from(span.start).ok()?;
        let end = start.checked_add(usize::try_from(span.count).ok()?)?;
        self.influences.get(start..end)
    }

    /// 该表的 Rust 载荷，不计外部 Arc 头、分配器或共享内容。
    #[must_use]
    pub fn memory_usage(&self) -> MemoryUsage {
        MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes: size_of_val(self.spans.as_ref()) + size_of_val(self.influences.as_ref()),
        }
    }
}

pub(crate) enum MixtureResult {
    Complete(MaterialMixtures),
    Oversize { usage: MemoryUsage },
}

pub(super) struct MixtureBuilder {
    spans: Vec<Span>,
    influences: Vec<MaterialInfluence>,
    vertices: u32,
    count: u32,
    max_heap_bytes: usize,
    retained: bool,
}

impl Default for MixtureBuilder {
    fn default() -> Self {
        Self::new(usize::MAX)
    }
}

impl MixtureBuilder {
    pub(super) fn new(max_heap_bytes: usize) -> Self {
        Self {
            spans: Vec::new(),
            influences: Vec::new(),
            vertices: 0,
            count: 0,
            max_heap_bytes,
            retained: true,
        }
    }

    pub(super) fn push(
        &mut self,
        influences: impl IntoIterator<Item = MaterialInfluence>,
    ) -> Result<(), AppearanceError> {
        let start = self.count;
        self.vertices = self
            .vertices
            .checked_add(1)
            .ok_or(AppearanceError::IndexLimit)?;
        for influence in influences {
            self.count = self
                .count
                .checked_add(1)
                .ok_or(AppearanceError::IndexLimit)?;
            self.enforce_budget()?;
            if self.retained {
                self.influences.push(influence);
            }
        }
        self.enforce_budget()?;
        if self.retained {
            self.spans.push(Span {
                start,
                count: self.count - start,
            });
        }
        Ok(())
    }

    fn usage(&self) -> Result<MemoryUsage, AppearanceError> {
        let vertices = usize::try_from(self.vertices).map_err(|_| AppearanceError::IndexLimit)?;
        let count = usize::try_from(self.count).map_err(|_| AppearanceError::IndexLimit)?;
        let heap_bytes = vertices
            .checked_mul(size_of::<Span>())
            .and_then(|bytes| bytes.checked_add(count.checked_mul(size_of::<MaterialInfluence>())?))
            .ok_or(AppearanceError::SizeOverflow)?;
        Ok(MemoryUsage {
            inline_bytes: size_of::<MaterialMixtures>(),
            heap_bytes,
        })
    }

    fn enforce_budget(&mut self) -> Result<(), AppearanceError> {
        if self.retained && self.usage()?.heap_bytes > self.max_heap_bytes {
            // 超限后仍计算准确需求，但不继续积累结果载荷，也不把截断后的部分交给 GPU。
            self.spans = Vec::new();
            self.influences = Vec::new();
            self.retained = false;
        }
        Ok(())
    }

    pub(super) fn finish(self) -> Result<MixtureResult, AppearanceError> {
        if !self.retained {
            return Ok(MixtureResult::Oversize {
                usage: self.usage()?,
            });
        }
        Ok(MixtureResult::Complete(MaterialMixtures {
            spans: self.spans.into_boxed_slice(),
            influences: self.influences.into_boxed_slice(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 完整稀疏结果精确计费并在边界预算内交付。
    #[test]
    fn complete_mixtures_fit_the_exact_heap_budget() {
        let required = size_of::<Span>() + size_of::<MaterialInfluence>();
        let mut builder = MixtureBuilder::new(required);
        builder
            .push([MaterialInfluence {
                material: NaturalId(7),
                weight: 1.0,
            }])
            .unwrap();
        let MixtureResult::Complete(result) = builder.finish().unwrap() else {
            panic!("精确预算应当交付完整结果");
        };
        assert_eq!(result.memory_usage().heap_bytes, required);
        assert_eq!(result.len(), 1);
        assert_eq!(result.vertex(0).unwrap()[0].material(), NaturalId(7));
        assert!(result.vertex(u32::MAX).is_none());
    }

    // 超限停止持有结果但继续给出所有材料的完整计费而不截断交付。
    #[test]
    fn oversize_mixtures_release_payload_and_keep_complete_accounting() {
        let mut builder = MixtureBuilder::new(1);
        for _ in 0..3 {
            builder
                .push((1..=64).map(|id| MaterialInfluence {
                    material: NaturalId(id),
                    weight: 1.0 / 64.0,
                }))
                .unwrap();
            assert!(builder.spans.is_empty());
            assert!(builder.influences.is_empty());
            assert_eq!(builder.spans.capacity(), 0);
            assert_eq!(builder.influences.capacity(), 0);
        }
        let MixtureResult::Oversize { usage } = builder.finish().unwrap() else {
            panic!("超限不能交付残缺材料集合");
        };
        assert_eq!(usage.inline_bytes, size_of::<MaterialMixtures>());
        assert_eq!(
            usage.heap_bytes,
            3 * size_of::<Span>() + 192 * size_of::<MaterialInfluence>()
        );
    }

    // 零预算仍可交付真正的已知空结果。
    #[test]
    fn zero_budget_delivers_known_empty_mixtures() {
        let MixtureResult::Complete(result) = MixtureBuilder::new(0).finish().unwrap() else {
            panic!("空结果不需要堆载荷");
        };
        assert!(result.is_empty());
        assert_eq!(result.memory_usage().heap_bytes, 0);
    }
}
