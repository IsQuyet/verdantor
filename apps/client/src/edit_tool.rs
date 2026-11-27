use content::CompiledContent;
use edit::{EditContent, EditMode, EditShape, Precondition, SphereBrush};
use voxel::{BlockId, ColumnKind};

use crate::edit_interaction::VoxelHit;

const PLACE_BLOCK_NAME: &str = "verdantor:stone_cube";
const FILL_MATERIAL_NAME: &str = "verdantor:rock";
const BRUSH_RADIUS: f32 = 5.0;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum EditTool {
    #[default]
    Cell,
    Smooth,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ToolRequest {
    pub(crate) shape: EditShape,
    pub(crate) mode: EditMode,
    pub(crate) precondition: Precondition,
}

impl EditTool {
    pub(crate) const fn toggle(self) -> Self {
        match self {
            Self::Cell => Self::Smooth,
            Self::Smooth => Self::Cell,
        }
    }

    pub(crate) fn label(self) -> String {
        match self {
            Self::Cell => "单格：左键拆 / F 或中键放石块 · B 切换".to_owned(),
            Self::Smooth => format!("平滑：左键挖 / F 或中键填（半径 {BRUSH_RADIUS} 格） · B 切换"),
        }
    }

    pub(crate) fn request(
        self,
        remove: bool,
        hit: VoxelHit,
        content: &CompiledContent,
    ) -> Result<ToolRequest, &'static str> {
        if self == Self::Smooth {
            let (origin, mode) = if remove {
                (hit.hit, EditMode::CarveSmooth)
            } else {
                let origin = hit.place.ok_or("没有可用于填充的相邻空格")?;
                let material = content
                    .natural_id(FILL_MATERIAL_NAME)
                    .ok_or("当前内容包缺少基础岩石")?;
                (origin, EditMode::FillSmooth(material))
            };
            let brush =
                SphereBrush::new(origin, [0.5; 3], BRUSH_RADIUS).map_err(|_| "笔刷超出坐标范围")?;
            return Ok(ToolRequest {
                shape: EditShape::Sphere(brush),
                mode,
                precondition: Precondition::None,
            });
        }
        if remove {
            let column = if hit.has_block {
                ColumnKind::Block
            } else {
                ColumnKind::Natural
            };
            return Ok(ToolRequest {
                shape: EditShape::Voxel(hit.hit),
                mode: EditMode::Remove(column),
                precondition: Precondition::None,
            });
        }
        let pos = hit.place.ok_or("没有可用于放置的相邻空格")?;
        let block = content
            .block_id(PLACE_BLOCK_NAME)
            .ok_or("当前内容包缺少基础石块")?;
        Ok(ToolRequest {
            shape: EditShape::Voxel(pos),
            mode: EditMode::Place(EditContent::Block(block)),
            precondition: Precondition::Expect {
                pos,
                content: EditContent::Block(BlockId(0)),
            },
        })
    }
}
