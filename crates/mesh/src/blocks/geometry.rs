use std::sync::Arc;

use content::{SurfaceId, TexturePeriod};
use space::ChunkKey;
use voxel::{BlockId, MemoryUsage};
use world_state::SourceManifest;

use crate::{CubeFace, MeshError};

/// 同一表面与纹理周期的轴向外露矩形，坐标使用根 Chunk 局部格单位。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockQuad {
    pub(super) origin: [f64; 3],
    pub(super) face: CubeFace,
    pub(super) size: [f64; 2],
    pub(super) surface: SurfaceId,
    pub(super) period: TexturePeriod,
}
impl BlockQuad {
    /// 相对所属 Chunk 原点的分量最小角点，不在 CPU 层乘世界米制尺度。
    #[must_use]
    pub const fn origin(&self) -> [f64; 3] {
        self.origin
    }

    /// 正向 u、v 坐标轴，u × v 指向外部。
    ///
    /// 四角依次是 O、O+u·width、O+u·width+v·height、O+v·height。
    #[must_use]
    pub fn axes(&self) -> [usize; 2] {
        self.face.axes()
    }

    /// 沿 u、v 轴的有限正尺寸，单位为格。
    #[must_use]
    pub const fn size(&self) -> [f64; 2] {
        self.size
    }

    /// 世界六面方向，决定法线、绕序与纹理投影。
    #[must_use]
    pub const fn face(&self) -> CubeFace {
        self.face
    }

    /// 由本结果冻结内容解释的表面身份。
    #[must_use]
    pub const fn surface(&self) -> SurfaceId {
        self.surface
    }

    /// 完整保留的精确世界格纹理周期，不因裁剪或矩形尺寸重置。
    #[must_use]
    pub const fn period(&self) -> TexturePeriod {
        self.period
    }

    pub(super) fn validate(&self, block: BlockId) -> Result<(), MeshError> {
        let invalid = MeshError::InvalidBlockGeometry { block };
        if self
            .origin
            .into_iter()
            .any(|value| !value.is_finite() || !(0.0..=32.0).contains(&value))
            || self
                .size
                .into_iter()
                .any(|value| !value.is_finite() || value <= 0.0)
        {
            return Err(invalid);
        }
        for (axis, size) in self.axes().into_iter().zip(self.size) {
            let end = self.origin[axis] + size;
            if !end.is_finite() || end <= self.origin[axis] || end > 32.0 {
                return Err(invalid);
            }
        }
        Ok(())
    }
}

/// 单个方块几何结果的可达 Rust 载荷分项，所有字段均以字节计。
///
/// 分项互不重叠，合计与 [`BlockMesh::memory_usage`] 一致。共享载荷按本结果完整计入，
/// 不跨外部共享扣重，不包含共享内容表、分配器元数据、RSS 或物理 GPU 占用。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockMeshMemoryBreakdown {
    /// `BlockMesh` 句柄本身的大小。
    pub inline_bytes: usize,
    /// Cube 与 Template 的实际外露矩形数组，包含逐面表面与纹理周期。
    pub quads_bytes: usize,
    /// 来源清单自身及其容器容量，不含共享内容表。
    pub sources_bytes: usize,
    /// 矩形与来源两个 Arc 的计数器，不含数组与来源清单。
    pub structure_bytes: usize,
}
impl BlockMeshMemoryBreakdown {
    /// 按原口径恢复句柄与堆载荷计费，单位为字节。
    #[must_use]
    pub const fn memory_usage(&self) -> MemoryUsage {
        MemoryUsage {
            inline_bytes: self.inline_bytes,
            heap_bytes: self.quads_bytes + self.sources_bytes + self.structure_bytes,
        }
    }
}

/// 一个 Chunk 所有 Cube、Template 自有面的不可变矩形及来源。
#[derive(Debug, Clone)]
pub struct BlockMesh {
    key: ChunkKey,
    quads: Arc<[BlockQuad]>,
    sources: Arc<SourceManifest>,
}
impl BlockMesh {
    pub(super) fn new(key: ChunkKey, quads: Vec<BlockQuad>, sources: SourceManifest) -> Self {
        Self {
            key,
            quads: Arc::from(quads.into_boxed_slice()),
            sources: Arc::new(sources),
        }
    }

    /// 输出面片的所有者与局部坐标原点。
    #[must_use]
    pub const fn key(&self) -> ChunkKey {
        self.key
    }

    /// 仅包含本 Chunk 所有者的外露部分，不生成邻 Chunk 的面。
    #[must_use]
    pub fn quads(&self) -> &[BlockQuad] {
        &self.quads
    }

    /// 构建绑定的方块列及唯一内容解释。
    #[must_use]
    pub fn sources(&self) -> &SourceManifest {
        &self.sources
    }

    fn fixed_memory_breakdown(sources: &SourceManifest) -> BlockMeshMemoryBreakdown {
        BlockMeshMemoryBreakdown {
            inline_bytes: size_of::<Self>(),
            quads_bytes: 0,
            sources_bytes: sources.memory_usage().total_bytes(),
            structure_bytes: 4 * size_of::<usize>(),
        }
    }

    /// 按字节拆分本结果的可达载荷，不跨外部共享扣重，不创建载荷副本。
    #[must_use]
    pub fn memory_breakdown(&self) -> BlockMeshMemoryBreakdown {
        BlockMeshMemoryBreakdown {
            quads_bytes: size_of_val(self.quads()),
            ..Self::fixed_memory_breakdown(&self.sources)
        }
    }

    /// 单结果可达 Rust 载荷，不跨外部共享扣重，不含内容表及分配器元数据。
    #[must_use]
    pub fn memory_usage(&self) -> MemoryUsage {
        self.memory_breakdown().memory_usage()
    }

    pub(super) fn required_bytes(sources: &SourceManifest, count: usize) -> Option<usize> {
        let fixed = Self::fixed_memory_breakdown(sources);
        count
            .checked_mul(size_of::<BlockQuad>())?
            .checked_add(fixed.inline_bytes)?
            .checked_add(fixed.structure_bytes)?
            .checked_add(fixed.sources_bytes)
    }
}

#[cfg(test)]
mod tests {
    use std::{
        num::{NonZeroU16, NonZeroU32},
        sync::Arc,
    };

    use content::{PackSource, TexturePeriod};
    use space::{ChunkKey, SpaceId};
    use voxel::MemoryUsage;
    use world_state::{RunEpoch, SourceManifest, WorldId, WorldRun};

    use super::{BlockMesh, BlockMeshMemoryBreakdown, BlockQuad, CubeFace};

    fn mesh(count: usize) -> BlockMesh {
        let pack = PackSource::parse(
            &format!(
                r#"{{"format_version":{},"id":"test","dependencies":[]}}"#,
                content::SOURCE_FORMAT_VERSION,
            ),
            r#"[
                {"operation":"define","id":"test:paint","definition":{"kind":"texture","source":{"kind":"solid","size":[1,1],"color":[128,128,128,255]}}},
                {"operation":"define","id":"test:surface","definition":{"kind":"surface","albedo":"test:paint"}}
            ]"#,
        )
        .unwrap();
        let content = Arc::new(content::compile(&[pack]).unwrap());
        let quad = BlockQuad {
            origin: [1.0; 3],
            face: CubeFace::PositiveY,
            size: [1.0; 2],
            surface: content.surface_id("test:surface").unwrap(),
            period: TexturePeriod {
                cells: NonZeroU32::MIN,
                repeats: NonZeroU16::MIN,
            },
        };
        let sources = SourceManifest::new(
            WorldRun {
                world: WorldId::new(uuid::Uuid::from_u128(1)),
                epoch: RunEpoch::FIRST,
            },
            content,
        );
        BlockMesh::new(
            ChunkKey::new(SpaceId(1), [0; 3]).unwrap(),
            vec![quad; count],
            sources,
        )
    }

    // 方块网格分项计费与实际布局、容量预估一致，共享几何的克隆保留相同计费。
    #[test]
    fn block_mesh_breakdown_matches_layout_and_required_bytes() {
        for count in [0, 1, 7] {
            let mesh = mesh(count);
            let breakdown = mesh.memory_breakdown();
            assert_eq!(
                breakdown,
                BlockMeshMemoryBreakdown {
                    inline_bytes: size_of::<BlockMesh>(),
                    quads_bytes: count * size_of::<BlockQuad>(),
                    sources_bytes: mesh.sources().memory_usage().total_bytes(),
                    structure_bytes: 4 * size_of::<usize>(),
                }
            );
            assert_eq!(
                breakdown.memory_usage(),
                MemoryUsage {
                    inline_bytes: size_of::<BlockMesh>(),
                    heap_bytes: 4 * size_of::<usize>()
                        + size_of_val(mesh.quads())
                        + mesh.sources().memory_usage().total_bytes(),
                }
            );
            assert_eq!(breakdown.memory_usage(), mesh.memory_usage());
            assert_eq!(
                BlockMesh::required_bytes(mesh.sources(), count),
                Some(breakdown.memory_usage().total_bytes())
            );
            let clone = mesh.clone();
            assert!(Arc::ptr_eq(&mesh.quads, &clone.quads));
            assert_eq!(clone.memory_breakdown(), breakdown);
        }
    }

    // 超出可表示范围的面数使容量预估明确返回溢出。
    #[test]
    fn required_bytes_still_rejects_overflow() {
        let mesh = mesh(0);
        assert_eq!(BlockMesh::required_bytes(mesh.sources(), usize::MAX), None);
    }
}
