use std::{num::NonZeroU64, sync::Arc};

use mesh::BlockMesh;
use voxel::MemoryUsage;
use world_state::SourceManifest;

use crate::{DisplayMemoryBreakdown, DisplayMesh, MaterialMixtures};

pub(super) const DISPLAY_RECORD_ARC_BYTES: usize = size_of::<[usize; 8]>();

/// 一次显示取快照的票号，只在所属运行、区域和用途内比较，不是世界提交号。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DisplayTicket(pub(super) NonZeroU64);

impl DisplayTicket {
    /// 诊断和表现映射使用的数值，不为它提供跨区域的排序语义。
    #[must_use]
    pub const fn value(self) -> u64 {
        self.0.get()
    }
}

/// 已采用的显示版本，不构成新的确认事实或权威交互几何。
#[derive(Debug, Clone)]
pub struct DisplayRecord {
    pub(super) ticket: DisplayTicket,
    pub(super) mesh: Arc<DisplayMesh>,
    pub(super) materials: Arc<MaterialMixtures>,
    pub(super) blocks: Arc<BlockMesh>,
    pub(super) sources: Arc<SourceManifest>,
    pub(crate) speculative: bool,
    pub(super) usage: MemoryUsage,
}

impl DisplayRecord {
    /// 该区域本次显示的取快照票号。
    #[must_use]
    pub const fn ticket(&self) -> DisplayTicket {
        self.ticket
    }

    /// 绑定原内容解释的不可变网格，换相机锚点不重建。
    #[must_use]
    pub const fn mesh(&self) -> &Arc<DisplayMesh> {
        &self.mesh
    }

    /// 从同一冻结输入构建的完整源顶点材料分布。
    #[must_use]
    pub fn materials(&self) -> &MaterialMixtures {
        &self.materials
    }

    /// 与自然表示分离的 Cube 与 Template 硬几何，保留真实部分面覆盖。
    #[must_use]
    pub fn blocks(&self) -> &BlockMesh {
        &self.blocks
    }

    /// 本次 Chunk 显示的完整依赖，包含自然列与方块列，不含液体列。
    #[must_use]
    pub fn sources(&self) -> &SourceManifest {
        &self.sources
    }

    /// 持有本条记录的来源凭证，以便在异步准备结束后复核。
    #[must_use]
    pub fn shared_sources(&self) -> Arc<SourceManifest> {
        Arc::clone(&self.sources)
    }

    pub(super) fn rebind_sources(
        &mut self,
        sources: SourceManifest,
        speculative: bool,
        available: usize,
    ) -> bool {
        let Some(usage) = Self::rebound_usage(self.usage, &self.sources, &sources)
            .filter(|usage| usage.total_bytes() <= available)
        else {
            return false;
        };
        // 保留构建产物及其构建时来源；记录清单负责后续兼容性与替换。
        self.sources = Arc::new(sources);
        self.speculative = speculative;
        self.usage = usage;
        true
    }

    /// 当前来源是否包含本地预测覆盖。
    #[must_use]
    pub const fn is_speculative(&self) -> bool {
        self.speculative
    }

    /// 自然几何和硬面均为空。调用方应和仍无有效记录的情况分别处理。
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.mesh.is_empty() && self.blocks.quads().is_empty()
    }

    /// 按字节拆分本条记录的全部可达载荷，分项合计与缓存的内存计费一致。
    ///
    /// 逐层保留原有来源清单计费，不跨外部共享扣重，不改变缓存、布局或预算。
    #[must_use]
    pub fn memory_breakdown(&self) -> DisplayMemoryBreakdown {
        let mesh = self.mesh.memory_breakdown();
        let blocks = self.blocks.memory_breakdown();
        DisplayMemoryBreakdown {
            inline_bytes: size_of::<Self>(),
            material_mixtures_bytes: self.materials.memory_usage().total_bytes(),
            block_geometry_bytes: blocks.quads_bytes,
            sources_bytes: mesh.sources_bytes
                + blocks.sources_bytes
                + self.sources.memory_usage().total_bytes(),
            structure_bytes: DISPLAY_RECORD_ARC_BYTES
                + mesh.inline_bytes
                + mesh.structure_bytes
                + blocks.inline_bytes
                + blocks.structure_bytes,
            ..mesh
        }
    }

    /// 本条显示记录的可达 Rust 载荷，不跨外部共享扣重，不含共享内容表。
    #[must_use]
    pub const fn memory_usage(&self) -> MemoryUsage {
        self.usage
    }

    pub(super) fn rebound_usage(
        usage: MemoryUsage,
        previous: &SourceManifest,
        current: &SourceManifest,
    ) -> Option<MemoryUsage> {
        Some(MemoryUsage {
            inline_bytes: usage.inline_bytes,
            heap_bytes: (usage.heap_bytes - previous.memory_usage().total_bytes())
                .checked_add(current.memory_usage().total_bytes())?,
        })
    }

    pub(crate) fn layout_usage(
        mesh: MemoryUsage,
        materials: MemoryUsage,
        blocks: MemoryUsage,
        sources: &SourceManifest,
    ) -> Option<MemoryUsage> {
        let heap_bytes = DISPLAY_RECORD_ARC_BYTES
            .checked_add(mesh.inline_bytes)?
            .checked_add(mesh.heap_bytes)?
            .checked_add(materials.inline_bytes)?
            .checked_add(materials.heap_bytes)?
            .checked_add(blocks.total_bytes())?
            .checked_add(sources.memory_usage().total_bytes())?;
        Some(MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{DISPLAY_RECORD_ARC_BYTES, DisplayRecord};
    use crate::display::tests::support::record;
    use crate::{DisplayMemoryBreakdown, DisplayMesh, MaterialMixtures, NaturalView};
    use mesh::{BlockMesh, NaturalMethod, RawGeometry, SurfaceGeometry};
    use std::sync::Arc;
    use voxel::MemoryUsage;

    // 三种真实表示的内存分项合计保持原网格载荷计费。
    #[test]
    fn mesh_breakdown_matches_original_payload_for_all_representations() {
        for mode in [
            NaturalView::Surface(NaturalMethod::SurfaceNets),
            NaturalView::Surface(NaturalMethod::MarchingCubes),
            NaturalView::RawCubes,
        ] {
            let record = record(mode, true);
            let (vertices, indices, raw_materials, structure, inner) = match record.mesh().as_ref()
            {
                DisplayMesh::Surface(mesh) => (
                    size_of_val(mesh.geometry().vertices()),
                    size_of_val(mesh.geometry().indices()),
                    0,
                    size_of::<SurfaceGeometry>() + 4 * size_of::<usize>(),
                    mesh.memory_usage(),
                ),
                DisplayMesh::RawCubes(mesh) => (
                    size_of_val(mesh.geometry().vertices()),
                    size_of_val(mesh.geometry().indices()),
                    size_of_val(mesh.materials()),
                    size_of::<RawGeometry>() + 6 * size_of::<usize>(),
                    mesh.memory_usage(),
                ),
            };
            assert!(vertices > 0);
            assert!(indices > 0);
            let expected = DisplayMemoryBreakdown {
                inline_bytes: size_of::<DisplayMesh>(),
                natural_vertices_bytes: vertices,
                natural_indices_bytes: indices,
                raw_materials_bytes: raw_materials,
                material_mixtures_bytes: 0,
                block_geometry_bytes: 0,
                sources_bytes: record.mesh().sources().memory_usage().total_bytes(),
                structure_bytes: structure,
            };
            assert_eq!(record.mesh().memory_breakdown(), expected);
            assert_eq!(expected.memory_usage(), record.mesh().memory_usage());
            assert_eq!(expected.memory_usage(), DisplayMesh::payload_usage(inner));
        }
    }

    // 显示记录的逐组件分解保持缓存计费与各来源 Arc 引用数。
    #[test]
    fn record_breakdown_maps_components_without_changing_cached_charge() {
        for mode in [
            NaturalView::Surface(NaturalMethod::SurfaceNets),
            NaturalView::Surface(NaturalMethod::MarchingCubes),
            NaturalView::RawCubes,
        ] {
            let record = record(mode, true);
            let mesh = record.mesh().memory_breakdown();
            let blocks = record.blocks().memory_breakdown();
            assert!(!record.blocks().quads().is_empty());
            let expected = DisplayMemoryBreakdown {
                inline_bytes: size_of::<DisplayRecord>(),
                natural_vertices_bytes: mesh.natural_vertices_bytes,
                natural_indices_bytes: mesh.natural_indices_bytes,
                raw_materials_bytes: mesh.raw_materials_bytes,
                material_mixtures_bytes: record.materials().memory_usage().total_bytes(),
                block_geometry_bytes: size_of_val(record.blocks().quads()),
                sources_bytes: mesh.sources_bytes
                    + record.blocks().sources().memory_usage().total_bytes()
                    + record.sources().memory_usage().total_bytes(),
                structure_bytes: size_of::<[usize; 8]>()
                    + size_of::<DisplayMesh>()
                    + mesh.structure_bytes
                    + size_of::<BlockMesh>()
                    + blocks.structure_bytes,
            };
            let refs_before = (
                Arc::strong_count(&record.mesh),
                Arc::strong_count(&record.materials),
                Arc::strong_count(&record.blocks),
                Arc::strong_count(&record.sources),
            );
            assert_eq!(record.memory_breakdown(), expected);
            assert_eq!(expected.memory_usage(), record.memory_usage());
            assert_eq!(
                refs_before,
                (
                    Arc::strong_count(&record.mesh),
                    Arc::strong_count(&record.materials),
                    Arc::strong_count(&record.blocks),
                    Arc::strong_count(&record.sources),
                )
            );
            assert_eq!(
                record.memory_usage(),
                MemoryUsage {
                    inline_bytes: size_of::<DisplayRecord>(),
                    heap_bytes: DISPLAY_RECORD_ARC_BYTES
                        + record.mesh().memory_usage().total_bytes()
                        + record.materials().memory_usage().total_bytes()
                        + record.blocks().memory_usage().total_bytes()
                        + record.sources().memory_usage().total_bytes(),
                }
            );
            assert_eq!(record.clone().memory_breakdown(), expected);
        }
    }

    // 已知空几何仍计入解释来源、材料容器与必要结构。
    #[test]
    fn empty_record_breakdown_keeps_sources_and_structure() {
        for mode in [
            NaturalView::Surface(NaturalMethod::SurfaceNets),
            NaturalView::Surface(NaturalMethod::MarchingCubes),
            NaturalView::RawCubes,
        ] {
            let record = record(mode, false);
            let breakdown = record.memory_breakdown();
            assert_eq!(breakdown.natural_vertices_bytes, 0);
            assert_eq!(breakdown.natural_indices_bytes, 0);
            assert_eq!(breakdown.raw_materials_bytes, 0);
            assert_eq!(breakdown.block_geometry_bytes, 0);
            assert_eq!(
                breakdown.material_mixtures_bytes,
                size_of::<MaterialMixtures>()
            );
            assert!(breakdown.sources_bytes > 0);
            assert!(breakdown.structure_bytes > 0);
            assert_eq!(breakdown.memory_usage(), record.memory_usage());
            assert_eq!(
                record.mesh().memory_breakdown().memory_usage(),
                record.mesh().memory_usage()
            );
        }
    }

    // 多条记录逐项累计可达载荷，共享 Arc 保持原有逐记录计费。
    #[test]
    fn accumulated_breakdown_matches_charges_without_cross_record_deduplication() {
        let surface = record(NaturalView::Surface(NaturalMethod::MarchingCubes), true);
        let raw = record(NaturalView::RawCubes, true);
        let records = [surface.clone(), surface, raw];
        let mut breakdown = DisplayMemoryBreakdown::default();
        for record in &records {
            breakdown += record.memory_breakdown();
        }
        assert_eq!(
            breakdown.memory_usage(),
            MemoryUsage {
                inline_bytes: records
                    .iter()
                    .map(|record| record.memory_usage().inline_bytes)
                    .sum(),
                heap_bytes: records
                    .iter()
                    .map(|record| record.memory_usage().heap_bytes)
                    .sum(),
            }
        );
        assert!(breakdown.raw_materials_bytes > 0);
        assert!(breakdown.material_mixtures_bytes > 0);
        assert!(breakdown.block_geometry_bytes > 0);
    }

    // 记录布局合计发生整数溢出时明确拒绝。
    #[test]
    fn layout_usage_still_rejects_heap_overflow() {
        let record = record(NaturalView::RawCubes, false);
        assert_eq!(
            DisplayRecord::layout_usage(
                MemoryUsage {
                    inline_bytes: 0,
                    heap_bytes: usize::MAX,
                },
                record.materials().memory_usage(),
                record.blocks().memory_usage(),
                record.sources(),
            ),
            None
        );
    }
}
