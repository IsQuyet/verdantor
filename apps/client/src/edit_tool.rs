use content::CompiledContent;
use interaction::{Action, SMOOTH_RADIUS};

const PLACE_BLOCK_NAME: &str = "verdantor:stone_cube";
const FILL_MATERIAL_NAME: &str = "verdantor:rock";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum EditTool {
    #[default]
    Cell,
    Smooth,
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
            Self::Smooth => {
                format!("平滑：左键挖 / F 或中键填（半径 {SMOOTH_RADIUS} 格） · B 切换")
            }
        }
    }

    pub(crate) fn action(
        self,
        remove: bool,
        content: &CompiledContent,
    ) -> Result<Action, &'static str> {
        match (self, remove) {
            (Self::Cell, true) => Ok(Action::RemoveCell),
            (Self::Smooth, true) => Ok(Action::Carve),
            (Self::Cell, false) => content
                .block_id(PLACE_BLOCK_NAME)
                .map(Action::PlaceBlock)
                .ok_or("当前内容包缺少基础石块"),
            (Self::Smooth, false) => content
                .natural_id(FILL_MATERIAL_NAME)
                .map(Action::Fill)
                .ok_or("当前内容包缺少基础岩石"),
        }
    }
}
