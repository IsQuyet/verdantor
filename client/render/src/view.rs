use mesh::{NaturalMesh, NaturalMethod, RawNaturalMesh};
use space::ChunkKey;
use voxel::MemoryUsage;
use world_state::SourceManifest;

/// 显示网格或完整显示记录的可达 Rust 载荷分项，所有字段均以字节计。
///
/// 分项互不重叠，合计严格保持对应对象的 `memory_usage()` 口径。自然列顶点与索引
/// 包含当前实际表示，RawCubes 不伪造八角输入。`DisplayMesh` 不持有的派生材料与
/// Block 几何对应字段为零，`DisplayRecord` 则汇总其全部载荷。
///
/// 来源按原有计费逐层累计，不跨外部共享扣重，也不按 Arc 引用数推断独占占用。
/// 这不是 RSS 或物理 GPU 占用，不包含共享内容表、分配器元数据或对齐取整。
/// 本值按需计算，不存入每条记录。多个结果可用 `+=` 累计，仍不跨结果去重。
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DisplayMemoryBreakdown {
    /// 接受查询的 `DisplayMesh` 或 `DisplayRecord` 自身大小。
    pub inline_bytes: usize,
    /// 自然列当前显示表示的完整顶点数组，包括 `Surface` 或 `RawCubes` 的真实顶点。
    pub natural_vertices_bytes: usize,
    /// 自然列当前显示表示的三角形索引数组。
    pub natural_indices_bytes: usize,
    /// 曲面每顶点八角材料与密度的原始输入数组，RawCubes 为零。
    pub natural_material_inputs_bytes: usize,
    /// `RawCubes` 的逐顶点自然材料编号数组，曲面表示为零。
    pub raw_materials_bytes: usize,
    /// 派生 `MaterialMixtures` 的完整 Rust 载荷，包含表结构及数组，不含其外部 Arc 计数器。
    pub material_mixtures_bytes: usize,
    /// Block 的 Cube 与 Template 外露矩形数组，不含网格句柄、来源或 Arc 计数器。
    pub block_geometry_bytes: usize,
    /// 所有已计费来源清单自身及其容器容量，不含共享内容表。
    pub sources_bytes: usize,
    /// 除自身内联大小外的网格结构、嵌套句柄及 Arc 计数器，不含其他已列分项。
    pub structure_bytes: usize,
}
impl DisplayMemoryBreakdown {
    /// 按原口径恢复自身内联与可达堆载荷计费，单位为字节。
    #[must_use]
    pub const fn memory_usage(&self) -> MemoryUsage {
        MemoryUsage {
            inline_bytes: self.inline_bytes,
            heap_bytes: self.natural_vertices_bytes
                + self.natural_indices_bytes
                + self.natural_material_inputs_bytes
                + self.raw_materials_bytes
                + self.material_mixtures_bytes
                + self.block_geometry_bytes
                + self.sources_bytes
                + self.structure_bytes,
        }
    }
}
impl std::ops::AddAssign for DisplayMemoryBreakdown {
    fn add_assign(&mut self, other: Self) {
        self.inline_bytes += other.inline_bytes;
        self.natural_vertices_bytes += other.natural_vertices_bytes;
        self.natural_indices_bytes += other.natural_indices_bytes;
        self.natural_material_inputs_bytes += other.natural_material_inputs_bytes;
        self.raw_materials_bytes += other.raw_materials_bytes;
        self.material_mixtures_bytes += other.material_mixtures_bytes;
        self.block_geometry_bytes += other.block_geometry_bytes;
        self.sources_bytes += other.sources_bytes;
        self.structure_bytes += other.structure_bytes;
    }
}

/// 自然列的显示表示，不把原始格盒当作自然场的曲面提取算法。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NaturalView {
    /// 按格心标量重建自然曲面。
    Surface(NaturalMethod),
    /// 直接显示非空自然材料的原始格盒，不合并格边界。
    RawCubes,
}
impl Default for NaturalView {
    fn default() -> Self {
        Self::Surface(NaturalMethod::default())
    }
}

/// 已构建的自然显示载荷，各表示保留自己的真实顶点与材料语义。
#[derive(Debug, Clone)]
pub enum DisplayMesh {
    /// 顶点绑定产生它的插值单元及八角材料采样。
    Surface(NaturalMesh),
    /// 整数格盒顶点直接绑定占据格的自然材料编号。
    RawCubes(RawNaturalMesh),
}
impl DisplayMesh {
    /// 产生本结果的实际显示表示。
    #[must_use]
    pub const fn mode(&self) -> NaturalView {
        match self {
            Self::Surface(mesh) => NaturalView::Surface(mesh.method()),
            Self::RawCubes(_) => NaturalView::RawCubes,
        }
    }

    /// 输出几何的精确世界归属，顶点仍相对此 Chunk 原点。
    #[must_use]
    pub fn key(&self) -> ChunkKey {
        match self {
            Self::Surface(mesh) => mesh.geometry().key(),
            Self::RawCubes(mesh) => mesh.geometry().key(),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        match self {
            Self::Surface(mesh) => mesh.geometry().indices().is_empty(),
            Self::RawCubes(mesh) => mesh.geometry().indices().is_empty(),
        }
    }

    /// 实际绑定的不可变输入与解释上下文，不因显示表示而伪造世界变化。
    #[must_use]
    pub fn sources(&self) -> &SourceManifest {
        match self {
            Self::Surface(mesh) => mesh.sources(),
            Self::RawCubes(mesh) => mesh.sources(),
        }
    }

    /// 自然曲面的真实载荷，原始格盒不会伪装成带插值单元的结果。
    #[must_use]
    pub const fn surface(&self) -> Option<&NaturalMesh> {
        match self {
            Self::Surface(mesh) => Some(mesh),
            Self::RawCubes(_) => None,
        }
    }

    /// 原始格盒的真实载荷，不生成虚构的八角材料输入。
    #[must_use]
    pub const fn raw_cubes(&self) -> Option<&RawNaturalMesh> {
        match self {
            Self::RawCubes(mesh) => Some(mesh),
            Self::Surface(_) => None,
        }
    }

    /// 按字节拆分当前自然表示的可达载荷，不跨外部共享扣重，不创建载荷副本。
    #[must_use]
    pub fn memory_breakdown(&self) -> DisplayMemoryBreakdown {
        match self {
            Self::Surface(mesh) => {
                let inner = mesh.memory_breakdown();
                DisplayMemoryBreakdown {
                    inline_bytes: size_of::<Self>(),
                    natural_vertices_bytes: inner.vertices_bytes,
                    natural_indices_bytes: inner.indices_bytes,
                    natural_material_inputs_bytes: inner.material_inputs_bytes,
                    sources_bytes: inner.sources_bytes,
                    structure_bytes: inner.structure_bytes,
                    ..DisplayMemoryBreakdown::default()
                }
            }
            Self::RawCubes(mesh) => {
                let inner = mesh.memory_breakdown();
                DisplayMemoryBreakdown {
                    inline_bytes: size_of::<Self>(),
                    natural_vertices_bytes: inner.vertices_bytes,
                    natural_indices_bytes: inner.indices_bytes,
                    raw_materials_bytes: inner.materials_bytes,
                    sources_bytes: inner.sources_bytes,
                    structure_bytes: inner.structure_bytes,
                    ..DisplayMemoryBreakdown::default()
                }
            }
        }
    }

    /// 单结果可达 Rust 载荷，不跨外部共享扣重，不包含共享内容表和分配器元数据。
    #[must_use]
    pub fn memory_usage(&self) -> MemoryUsage {
        self.memory_breakdown().memory_usage()
    }

    pub(crate) fn payload_usage(inner: MemoryUsage) -> MemoryUsage {
        MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes: inner.heap_bytes,
        }
    }
}

#[cfg(test)]
mod tests {
    use voxel::MemoryUsage;

    use super::DisplayMemoryBreakdown;

    #[test]
    fn accumulation_keeps_each_component_in_its_original_category() {
        let part = DisplayMemoryBreakdown {
            inline_bytes: 1,
            natural_vertices_bytes: 2,
            natural_indices_bytes: 4,
            natural_material_inputs_bytes: 8,
            raw_materials_bytes: 16,
            material_mixtures_bytes: 32,
            block_geometry_bytes: 64,
            sources_bytes: 128,
            structure_bytes: 256,
        };
        let mut total = DisplayMemoryBreakdown::default();
        total += part;
        assert_eq!(total, part);
        total += part;
        assert_eq!(
            total,
            DisplayMemoryBreakdown {
                inline_bytes: 2,
                natural_vertices_bytes: 4,
                natural_indices_bytes: 8,
                natural_material_inputs_bytes: 16,
                raw_materials_bytes: 32,
                material_mixtures_bytes: 64,
                block_geometry_bytes: 128,
                sources_bytes: 256,
                structure_bytes: 512,
            }
        );
        assert_eq!(
            total.memory_usage(),
            MemoryUsage {
                inline_bytes: 2,
                heap_bytes: 1020,
            }
        );
    }
}
