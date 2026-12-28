//! Verdantor 纯内容定义、统一物质/物品/配方注册表与只读核心包探测加载库。

pub mod core_pack;
mod registry;

pub use registry::{
    ContentRegistry, ItemDef, MAX_BLOCK_ID, MAX_ITEM_GRID_SIZE, MAX_NATURAL_ID, MAX_SCULPT_RADIUS,
    MaterialDef, MaterialForm, MineCapability, PackMeta, PlaceCapability, RecipeDef,
    RecipeIngredient, ShapeCapability,
};
