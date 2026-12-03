//! 冻结内容的地形材质表顺序及着色模式，可在设备创建前确定。

use std::{collections::BTreeMap, sync::Arc};

use content::{CompiledContent, TexturePeriod};
use voxel::NaturalId;

use super::{ShadingMode, TerrainError};

/// 着色模式和密排行号绑定到同一个不可变内容版本。内容表与几何打包使用同一映射。
pub struct TerrainLayout {
    content: Arc<CompiledContent>,
    mode: ShadingMode,
    rows: BTreeMap<NaturalId, u32>,
}

impl TerrainLayout {
    /// 为一个不可变内容版本建立设备无关的材质行布局。
    ///
    /// # Errors
    ///
    /// 自然材质行数无法表示为 GPU 表格索引时返回错误。
    pub fn new(content: Arc<CompiledContent>, mode: ShadingMode) -> Result<Self, TerrainError> {
        let mut rows = BTreeMap::new();
        if mode == ShadingMode::Content {
            for (id, _) in content.natural_materials() {
                if content.natural_appearance(id).is_some() {
                    let row = u32::try_from(rows.len()).map_err(|_| TerrainError::SizeOverflow)?;
                    rows.insert(id, row);
                }
            }
        }
        Ok(Self {
            content,
            mode,
            rows,
        })
    }

    /// 返回行号解释所绑定的唯一编译内容。
    #[must_use]
    pub const fn content(&self) -> &Arc<CompiledContent> {
        &self.content
    }

    /// 本布局对应的材质着色模式。
    #[must_use]
    pub const fn mode(&self) -> ShadingMode {
        self.mode
    }

    pub(crate) fn matches(&self, content: &Arc<CompiledContent>, mode: ShadingMode) -> bool {
        Arc::ptr_eq(self.content(), content) && self.mode == mode
    }

    /// 按 GPU 表格的稠密行号遍历具备图形外观的自然材料。
    #[must_use]
    pub fn rows(&self) -> impl ExactSizeIterator<Item = (NaturalId, u32)> + '_ {
        self.rows.iter().map(|(&id, &row)| (id, row))
    }

    /// 查询材料行；无外观或未知编号返回 `None`。
    #[must_use]
    pub fn row(&self, id: NaturalId) -> Option<u32> {
        self.rows.get(&id).copied()
    }

    pub(crate) fn material_row(&self, id: NaturalId) -> Result<u32, TerrainError> {
        self.row(id).ok_or_else(|| {
            if self.content.natural_name(id).is_some() {
                TerrainError::MissingAppearance(id)
            } else {
                TerrainError::UnknownMaterial(id)
            }
        })
    }

    pub(crate) fn period(&self, id: NaturalId) -> Result<TexturePeriod, TerrainError> {
        self.content
            .natural_appearance(id)
            .map(|appearance| appearance.period())
            .ok_or(TerrainError::MissingAppearance(id))
    }
}
