use content::CompiledContent;
use interaction::Action;

/// 当前工具可接收的两个游戏意图。具体效果由工具规则决定。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ToolIntent {
    Attack,
    Use,
}

impl ToolIntent {
    pub(crate) const fn binding(self) -> player_controls::Action {
        match self {
            Self::Attack => player_controls::Action::Attack,
            Self::Use => player_controls::Action::Use,
        }
    }

    pub(crate) const ALL: [Self; 2] = [Self::Attack, Self::Use];
}

const PLACE_BLOCK_NAME: &str = "verdantor:stone_cube";
const FILL_MATERIAL_NAME: &str = "verdantor:rock";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum EditTool {
    #[default]
    Cell,
    Smooth,
}

impl EditTool {
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Cell => "单格",
            Self::Smooth => "平滑刷",
        }
    }

    pub(crate) fn action(
        self,
        intent: ToolIntent,
        content: &CompiledContent,
    ) -> Result<Action, &'static str> {
        match (self, intent) {
            (Self::Cell, ToolIntent::Attack) => Ok(Action::RemoveCell),
            (Self::Smooth, ToolIntent::Attack) => Ok(Action::Carve),
            (Self::Cell, ToolIntent::Use) => content
                .block_id(PLACE_BLOCK_NAME)
                .map(Action::PlaceBlock)
                .ok_or("当前内容包缺少基础石块"),
            (Self::Smooth, ToolIntent::Use) => content
                .natural_id(FILL_MATERIAL_NAME)
                .map(Action::Fill)
                .ok_or("当前内容包缺少基础岩石"),
        }
    }
}
