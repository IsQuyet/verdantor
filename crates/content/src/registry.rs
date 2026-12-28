use std::{
    collections::{HashMap, HashSet},
    fs, io,
    path::{Component, Path, PathBuf},
    sync::{Arc, OnceLock},
};

use serde::{Deserialize, Serialize};
use voxel::{BlockId, EmissiveRules, NaturalId};

/// 自然材质槽位上限（0 保留给空气/无材质，对应 GPU 查找表 1..=255）。
pub const MAX_NATURAL_ID: usize = 255;
/// 硬方块逻辑 ID 上限（0 保留给空气，对应 `BlockId(u16)` 非零值域 1..=65535）。
pub const MAX_BLOCK_ID: usize = u16::MAX as usize;
/// 物品在背包网格中允许占用的最大单边尺寸。
pub const MAX_ITEM_GRID_SIZE: u8 = 8;
/// SDF 塑形工具允许的最大离散体素半径（`1..=2`）。
pub const MAX_SCULPT_RADIUS: u8 = 2;

const BUILTIN_PACK_TOML: &str = include_str!("../../../packs/core/pack.toml");
const BUILTIN_MATERIALS_TOML: &str = include_str!("../../../packs/core/materials.toml");
const BUILTIN_RECIPES_TOML: &str = include_str!("../../../packs/core/recipes.toml");

static BUILTIN_CORE: OnceLock<Arc<ContentRegistry>> = OnceLock::new();

/// 官方/扩展内容包元信息（对应 `pack.toml`）。
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackMeta {
    pub id: String,
    pub name: String,
    pub version: String,
}

/// 统一物质可表现的体素形态。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaterialForm {
    Natural,
    Block,
}

/// 烘焙后的只读统一物质定义（热路径按槽位、`NaturalId` 或 `BlockId` O(1) 下标访问）。
#[derive(Debug, Clone, PartialEq)]
pub struct MaterialDef {
    /// 统一物质槽位下标（`0` 保留给空气，对应 `ContentRegistry::materials()` 与 GPU 材质表槽位 `1..=N`）。
    pub slot: u16,
    pub id: String,
    pub display_name: String,
    pub has_natural: bool,
    pub has_block: bool,
    pub natural_id: Option<NaturalId>,
    pub block_id: Option<BlockId>,
    pub hardness: f32,
    pub diggable: bool,
    pub base_color: [f32; 3],
    pub roughness: f32,
    pub uv_scale: f32,
    /// 自发光体素光照强度 `(r, g, b)`，每通道 `0..=15`（`[0, 0, 0]` 为非自发光体）。
    pub emissive_light: [u8; 3],
    pub albedo: String,
    pub normal: String,
    pub roughness_map: String,
    pub ao_map: String,
}

impl MaterialDef {
    fn air() -> Self {
        Self {
            slot: 0,
            id: String::new(),
            display_name: "Air".to_owned(),
            has_natural: false,
            has_block: false,
            natural_id: None,
            block_id: None,
            hardness: 0.0,
            diggable: false,
            base_color: [0.0; 3],
            roughness: 1.0,
            uv_scale: 1.0,
            emissive_light: [0; 3],
            albedo: String::new(),
            normal: String::new(),
            roughness_map: String::new(),
            ao_map: String::new(),
        }
    }

    #[inline]
    #[must_use]
    pub fn supports(&self, form: MaterialForm) -> bool {
        match form {
            MaterialForm::Natural => self.has_natural,
            MaterialForm::Block => self.has_block,
        }
    }

    #[inline]
    fn is_active(&self) -> bool {
        !self.id.is_empty()
    }
}

/// 物品可放置为世界体素的能力描述（纯数据组合，零 Trait）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaceCapability {
    pub material_index: u16,
    pub supported_forms: Vec<MaterialForm>,
}

impl PlaceCapability {
    #[inline]
    #[must_use]
    pub fn supports(&self, form: MaterialForm) -> bool {
        self.supported_forms.contains(&form)
    }
}

/// 物品可加速挖掘世界体素的能力描述（纯数据组合，零 Trait）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MineCapability {
    pub speed_multiplier: f32,
}

/// 物品可对自然地形执行独立零套利 SDF 塑形的能力描述（纯数据组合，零 Trait）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShapeCapability {
    pub max_radius: u8,
}

/// 统一物品定义（物质与工具共用同一表，供背包空间、合成与交互数据驱动查询）。
#[derive(Debug, Clone, PartialEq)]
pub struct ItemDef {
    pub id: String,
    pub display_name: String,
    pub grid_size: [u8; 2],
    pub stack_limit: u32,
    pub swatch_color: [f32; 3],
    pub place: Option<PlaceCapability>,
    pub mine: Option<MineCapability>,
    pub shape: Option<ShapeCapability>,
}

/// 加工配方的单条原料需求。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecipeIngredient {
    pub item_id: String,
    pub count: u32,
}

/// 数据驱动加工配方定义（全部引用统一物品 ID）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecipeDef {
    pub id: String,
    pub output_item: String,
    pub output_count: u32,
    pub inputs: Vec<RecipeIngredient>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawMaterialsFile {
    #[serde(default)]
    materials: Vec<RawMaterial>,
}

const fn default_diggable() -> bool {
    true
}

const fn default_grid_size() -> [u8; 2] {
    [1, 1]
}

const fn default_stack_limit() -> u32 {
    100
}

const fn default_tool_stack_limit() -> u32 {
    1
}

const fn default_tool_color() -> [f32; 3] {
    [0.56, 0.60, 0.66]
}

const fn default_one() -> u32 {
    1
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawMaterial {
    id: String,
    display_name: String,
    forms: Vec<MaterialForm>,
    #[serde(default = "default_grid_size")]
    grid_size: [u8; 2],
    #[serde(default = "default_stack_limit")]
    stack_limit: u32,
    hardness: f32,
    #[serde(default = "default_diggable")]
    diggable: bool,
    base_color: [f32; 3],
    roughness: f32,
    uv_scale: f32,
    #[serde(default)]
    emissive_light: [u8; 3],
    #[serde(default)]
    albedo: String,
    #[serde(default)]
    normal: String,
    #[serde(default)]
    roughness_map: String,
    #[serde(default)]
    ao_map: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRecipesFile {
    #[serde(default)]
    tools: Vec<RawTool>,
    #[serde(default)]
    recipes: Vec<RawRecipe>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTool {
    id: String,
    display_name: String,
    #[serde(default = "default_grid_size")]
    grid_size: [u8; 2],
    #[serde(default = "default_tool_stack_limit")]
    stack_limit: u32,
    mining_speed: f32,
    #[serde(default = "default_tool_color")]
    base_color: [f32; 3],
    #[serde(default)]
    shape_radius: Option<u8>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawIngredient {
    item: String,
    count: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRecipe {
    id: String,
    output: String,
    #[serde(default = "default_one")]
    output_count: u32,
    inputs: Vec<RawIngredient>,
}

/// 引擎内单一只读统一物质注册表（加载期烘焙为扁平下标表，热路径零字符串比较与零 `HashMap` 查找）。
#[derive(Debug, Clone)]
pub struct ContentRegistry {
    pack: PackMeta,
    pack_dir: Option<PathBuf>,
    materials: Vec<MaterialDef>,
    material_by_name: HashMap<String, u16>,
    natural_to_slot: Vec<u16>,
    block_to_slot: Vec<u16>,
    natural_emissives: Vec<[u8; 3]>,
    block_emissives: Vec<[u8; 3]>,
    emissive_rules: EmissiveRules,
    placeable_blocks: Vec<MaterialDef>,
    natural_by_name: HashMap<String, NaturalId>,
    block_by_name: HashMap<String, BlockId>,
    natural_palette: Vec<(u16, String)>,
    block_palette: Vec<(u16, String)>,
    items: Vec<ItemDef>,
    item_by_id: HashMap<String, usize>,
    recipes: Vec<RecipeDef>,
    recipe_by_id: HashMap<String, usize>,
}

impl ContentRegistry {
    /// 返回编译期内嵌的官方 `core` 内容包（直接复用 `packs/core/*.toml` 单一真相源）。
    #[must_use]
    pub fn builtin_core() -> &'static Self {
        BUILTIN_CORE
            .get_or_init(|| {
                Arc::new(
                    Self::from_pack_toml_strs(
                        BUILTIN_PACK_TOML,
                        BUILTIN_MATERIALS_TOML,
                        BUILTIN_RECIPES_TOML,
                    )
                    .expect("内置官方 packs/core 内容包必须合法"),
                )
            })
            .as_ref()
    }

    /// 返回编译期内嵌官方 `core` 内容包的共享 `Arc` 句柄（O(1) 零拷贝共享）。
    #[must_use]
    pub fn builtin_core_arc() -> Arc<Self> {
        let _ = Self::builtin_core();
        Arc::clone(BUILTIN_CORE.get().expect("builtin_core 已初始化"))
    }

    /// 从磁盘内容包目录加载并校验 `pack.toml`、`materials.toml` 与可选 `recipes.toml`（缺失时回退空配方）。
    pub fn load_from_dir(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref();
        let read = |name: &str| -> Result<String, String> {
            let path = dir.join(name);
            fs::read_to_string(&path)
                .map_err(|e| format!("Failed to read pack file '{}': {e}", path.display()))
        };
        let pack_toml = read("pack.toml")?;
        let materials_toml = read("materials.toml")?;
        let recipes_path = dir.join("recipes.toml");
        let recipes_toml = match fs::read_to_string(&recipes_path) {
            Ok(text) => text,
            Err(e) if e.kind() == io::ErrorKind::NotFound => String::new(),
            Err(e) => {
                return Err(format!(
                    "Failed to read pack file '{}': {e}",
                    recipes_path.display()
                ));
            }
        };
        let mut reg = Self::from_pack_toml_strs(&pack_toml, &materials_toml, &recipes_toml)?;
        reg.pack_dir = Some(dir.to_path_buf());
        Ok(reg)
    }

    /// 从 `pack.toml` 与 `materials.toml` 文本解析并校验烘焙统一物质注册表（无配方）。
    pub fn from_toml_strs(pack_toml: &str, materials_toml: &str) -> Result<Self, String> {
        Self::from_pack_toml_strs(pack_toml, materials_toml, "")
    }

    /// 从 `pack.toml`、`materials.toml` 与 `recipes.toml` 文本解析并校验统一物质、工具、物品与配方表。
    pub fn from_pack_toml_strs(
        pack_toml: &str,
        materials_toml: &str,
        recipes_toml: &str,
    ) -> Result<Self, String> {
        let pack: PackMeta =
            toml::from_str(pack_toml).map_err(|e| format!("Failed to parse pack.toml: {e}"))?;
        validate_non_empty("pack.id", &pack.id)?;
        validate_non_empty("pack.name", &pack.name)?;
        validate_non_empty("pack.version", &pack.version)?;

        let raw_mats: RawMaterialsFile = toml::from_str(materials_toml)
            .map_err(|e| format!("Failed to parse materials.toml: {e}"))?;
        if raw_mats.materials.len() > MAX_BLOCK_ID {
            return Err(format!(
                "Material count {} exceeds limit {MAX_BLOCK_ID}",
                raw_mats.materials.len()
            ));
        }

        let raw_recipes: RawRecipesFile = if recipes_toml.trim().is_empty() {
            RawRecipesFile {
                tools: Vec::new(),
                recipes: Vec::new(),
            }
        } else {
            toml::from_str(recipes_toml)
                .map_err(|e| format!("Failed to parse recipes.toml: {e}"))?
        };

        let mut materials = Vec::with_capacity(raw_mats.materials.len() + 1);
        materials.push(MaterialDef::air());
        let mut material_by_name = HashMap::with_capacity(raw_mats.materials.len());

        let mut natural_to_slot = vec![0_u16];
        let mut natural_emissives = vec![[0_u8; 3]];
        let mut natural_by_name = HashMap::new();
        let mut natural_palette = Vec::new();
        let mut block_to_slot = vec![0_u16];
        let mut block_emissives = vec![[0_u8; 3]];
        let mut block_by_name = HashMap::new();
        let mut block_palette = Vec::new();
        let mut placeable_blocks = Vec::new();

        let mut items = Vec::with_capacity(raw_mats.materials.len() + raw_recipes.tools.len());
        let mut item_by_id =
            HashMap::with_capacity(raw_mats.materials.len() + raw_recipes.tools.len());

        for (idx, raw) in raw_mats.materials.into_iter().enumerate() {
            validate_non_empty("material.id", &raw.id)?;
            validate_non_empty(
                &format!("material '{}' display_name", raw.id),
                &raw.display_name,
            )?;
            let (has_natural, has_block) = parse_forms(&raw.id, &raw.forms)?;
            validate_grid_size(&raw.id, raw.grid_size)?;
            validate_stack_limit(&raw.id, raw.stack_limit)?;
            validate_hardness(&raw.id, raw.hardness)?;
            validate_rgb("base_color", &raw.id, raw.base_color)?;
            validate_roughness(&raw.id, raw.roughness)?;
            validate_uv_scale(&raw.id, raw.uv_scale)?;
            validate_emissive_light(&raw.id, raw.emissive_light)?;
            validate_rel_texture_path(&raw.id, "albedo", &raw.albedo)?;
            validate_rel_texture_path(&raw.id, "normal", &raw.normal)?;
            validate_rel_texture_path(&raw.id, "roughness_map", &raw.roughness_map)?;
            validate_rel_texture_path(&raw.id, "ao_map", &raw.ao_map)?;

            let slot = u16::try_from(idx + 1).expect("物质数量已校验 <= u16::MAX");
            if material_by_name.insert(raw.id.clone(), slot).is_some() {
                return Err(format!(
                    "Duplicate material ID '{}' in materials.toml",
                    raw.id
                ));
            }

            let natural_id = if has_natural {
                let next_nat = natural_palette.len() + 1;
                if next_nat > MAX_NATURAL_ID {
                    return Err(format!(
                        "Natural material count {} exceeds limit {MAX_NATURAL_ID}",
                        next_nat
                    ));
                }
                let nat_u16 = next_nat as u16;
                let nat_id = NaturalId(nat_u16);
                natural_by_name.insert(raw.id.clone(), nat_id);
                natural_palette.push((nat_u16, raw.id.clone()));
                natural_to_slot.push(slot);
                natural_emissives.push(raw.emissive_light);
                Some(nat_id)
            } else {
                None
            };

            let block_id = if has_block {
                let next_blk = block_palette.len() + 1;
                if next_blk > MAX_BLOCK_ID {
                    return Err(format!(
                        "Block material count {} exceeds limit {MAX_BLOCK_ID}",
                        next_blk
                    ));
                }
                let blk_u16 = next_blk as u16;
                let blk_id = BlockId(blk_u16);
                block_by_name.insert(raw.id.clone(), blk_id);
                block_palette.push((blk_u16, raw.id.clone()));
                block_to_slot.push(slot);
                block_emissives.push(raw.emissive_light);
                Some(blk_id)
            } else {
                None
            };

            let item_idx = items.len();
            item_by_id.insert(raw.id.clone(), item_idx);
            items.push(ItemDef {
                id: raw.id.clone(),
                display_name: raw.display_name.clone(),
                grid_size: raw.grid_size,
                stack_limit: raw.stack_limit,
                swatch_color: raw.base_color,
                place: Some(PlaceCapability {
                    material_index: slot,
                    supported_forms: raw.forms,
                }),
                mine: None,
                shape: None,
            });

            let mat = MaterialDef {
                slot,
                id: raw.id,
                display_name: raw.display_name,
                has_natural,
                has_block,
                natural_id,
                block_id,
                hardness: raw.hardness,
                diggable: raw.diggable,
                base_color: raw.base_color,
                roughness: raw.roughness,
                uv_scale: raw.uv_scale,
                emissive_light: raw.emissive_light,
                albedo: raw.albedo,
                normal: raw.normal,
                roughness_map: raw.roughness_map,
                ao_map: raw.ao_map,
            };
            if has_block {
                placeable_blocks.push(mat.clone());
            }
            materials.push(mat);
        }

        for tool in raw_recipes.tools {
            validate_non_empty("tool.id", &tool.id)?;
            validate_non_empty(
                &format!("tool '{}' display_name", tool.id),
                &tool.display_name,
            )?;
            validate_grid_size(&tool.id, tool.grid_size)?;
            validate_stack_limit(&tool.id, tool.stack_limit)?;
            validate_mining_speed(&tool.id, tool.mining_speed)?;
            if let Some(radius) = tool.shape_radius {
                validate_shape_radius(&tool.id, radius)?;
            }
            validate_rgb("base_color", &tool.id, tool.base_color)?;

            if item_by_id.contains_key(&tool.id) {
                return Err(format!("Duplicate item ID '{}'", tool.id));
            }
            let item_idx = items.len();
            item_by_id.insert(tool.id.clone(), item_idx);
            items.push(ItemDef {
                id: tool.id,
                display_name: tool.display_name,
                grid_size: tool.grid_size,
                stack_limit: tool.stack_limit,
                swatch_color: tool.base_color,
                place: None,
                mine: Some(MineCapability {
                    speed_multiplier: tool.mining_speed,
                }),
                shape: tool
                    .shape_radius
                    .map(|max_radius| ShapeCapability { max_radius }),
            });
        }

        let mut recipes = Vec::with_capacity(raw_recipes.recipes.len());
        let mut recipe_by_id = HashMap::with_capacity(raw_recipes.recipes.len());
        for raw_rec in raw_recipes.recipes {
            validate_non_empty("recipe.id", &raw_rec.id)?;
            validate_non_empty(&format!("recipe '{}' output", raw_rec.id), &raw_rec.output)?;
            if recipe_by_id.contains_key(&raw_rec.id) {
                return Err(format!(
                    "Duplicate recipe ID '{}' in recipes.toml",
                    raw_rec.id
                ));
            }
            if raw_rec.output_count == 0 {
                return Err(format!("Recipe '{}' output_count cannot be 0", raw_rec.id));
            }
            if !item_by_id.contains_key(&raw_rec.output) {
                return Err(format!(
                    "Recipe '{}' references unknown output item '{}'",
                    raw_rec.id, raw_rec.output
                ));
            }
            if raw_rec.inputs.is_empty() {
                return Err(format!("Recipe '{}' inputs cannot be empty", raw_rec.id));
            }
            let mut seen_inputs = HashSet::with_capacity(raw_rec.inputs.len());
            let mut inputs = Vec::with_capacity(raw_rec.inputs.len());
            for ing in raw_rec.inputs {
                validate_non_empty(&format!("recipe '{}' input.item", raw_rec.id), &ing.item)?;
                if ing.count == 0 {
                    return Err(format!(
                        "Recipe '{}' ingredient '{}' count cannot be 0",
                        raw_rec.id, ing.item
                    ));
                }
                if !item_by_id.contains_key(&ing.item) {
                    return Err(format!(
                        "Recipe '{}' references unknown ingredient item '{}'",
                        raw_rec.id, ing.item
                    ));
                }
                if !seen_inputs.insert(ing.item.clone()) {
                    return Err(format!(
                        "Recipe '{}' has duplicate ingredient '{}'",
                        raw_rec.id, ing.item
                    ));
                }
                inputs.push(RecipeIngredient {
                    item_id: ing.item,
                    count: ing.count,
                });
            }
            let rec_idx = recipes.len();
            recipe_by_id.insert(raw_rec.id.clone(), rec_idx);
            recipes.push(RecipeDef {
                id: raw_rec.id,
                output_item: raw_rec.output,
                output_count: raw_rec.output_count,
                inputs,
            });
        }

        let emissive_rules = build_emissive_rules(&block_emissives, &natural_emissives);

        Ok(Self {
            pack,
            pack_dir: None,
            materials,
            material_by_name,
            natural_to_slot,
            block_to_slot,
            natural_emissives,
            block_emissives,
            emissive_rules,
            placeable_blocks,
            natural_by_name,
            block_by_name,
            natural_palette,
            block_palette,
            items,
            item_by_id,
            recipes,
            recipe_by_id,
        })
    }

    #[must_use]
    pub fn pack(&self) -> &PackMeta {
        &self.pack
    }

    /// 若从磁盘目录加载，返回内容包根目录路径；内嵌核心包返回 `None`。
    #[must_use]
    pub fn pack_dir(&self) -> Option<&Path> {
        self.pack_dir.as_deref()
    }

    /// 返回全部统一物质定义切片（下标 `0` 为空气/保留槽，下标 `1..=N` 对应 `MaterialDef::slot`）。
    #[must_use]
    pub fn materials(&self) -> &[MaterialDef] {
        &self.materials
    }

    /// O(1) 按统一物质槽位下标查询物质定义（`0` 或越界返回 `None`）。
    #[inline]
    #[must_use]
    pub fn material(&self, index: u16) -> Option<&MaterialDef> {
        self.materials
            .get(usize::from(index))
            .filter(|def| def.is_active())
    }

    /// O(1) 按运行时 `NaturalId` 查询统一物质定义（`0` 或越界返回 `None`）。
    #[inline]
    #[must_use]
    pub fn natural(&self, id: NaturalId) -> Option<&MaterialDef> {
        let &slot = self.natural_to_slot.get(usize::from(id.0))?;
        self.material(slot)
    }

    /// O(1) 按运行时 `BlockId` 查询统一物质定义（`0` 或越界返回 `None`）。
    #[inline]
    #[must_use]
    pub fn block(&self, id: BlockId) -> Option<&MaterialDef> {
        let &slot = self.block_to_slot.get(usize::from(id.0))?;
        self.material(slot)
    }

    /// O(1) 按运行时 `NaturalId` 查询自发光 RGB（每通道 `0..=15`，`0` 或越界返回 `[0, 0, 0]`）。
    #[inline]
    #[must_use]
    pub fn natural_emissive(&self, id: NaturalId) -> [u8; 3] {
        self.natural_emissives
            .get(usize::from(id.0))
            .copied()
            .unwrap_or([0, 0, 0])
    }

    /// O(1) 按运行时 `BlockId` 查询自发光 RGB（每通道 `0..=15`，`0` 或越界返回 `[0, 0, 0]`）。
    #[inline]
    #[must_use]
    pub fn block_emissive(&self, id: BlockId) -> [u8; 3] {
        self.block_emissives
            .get(usize::from(id.0))
            .copied()
            .unwrap_or([0, 0, 0])
    }

    /// 返回面向 `VdbVolume` `EMISSIVE` 摘要的紧凑只读自发光查找表（`O(1)` 共享克隆，与当前绑定调色板完全一致）。
    #[inline]
    #[must_use]
    pub fn emissive_rules(&self) -> EmissiveRules {
        self.emissive_rules.clone()
    }

    /// 返回按 `BlockId` 顺序排列的可放置硬方块物质列表（供建造选块与 HUD 数据驱动使用）。
    #[must_use]
    pub fn placeable_blocks(&self) -> &[MaterialDef] {
        &self.placeable_blocks
    }

    /// 加载/初始化期按字符串 ID 解析统一物质定义（热路径禁用）。
    #[must_use]
    pub fn material_by_name(&self, id: &str) -> Option<&MaterialDef> {
        let &slot = self.material_by_name.get(id)?;
        self.material(slot)
    }

    /// 加载/初始化期按字符串 ID 解析运行时 `NaturalId`（热路径禁用）。
    #[must_use]
    pub fn natural_id_by_name(&self, id: &str) -> Option<NaturalId> {
        self.natural_by_name.get(id).copied()
    }

    /// 加载/初始化期按字符串 ID 解析运行时 `BlockId`（热路径禁用）。
    #[must_use]
    pub fn block_id_by_name(&self, id: &str) -> Option<BlockId> {
        self.block_by_name.get(id).copied()
    }

    /// 返回世界绑定的自然材质调色板条目 `(id, string_id)`。
    #[must_use]
    pub fn natural_palette(&self) -> &[(u16, String)] {
        &self.natural_palette
    }

    /// 返回世界绑定的硬方块调色板条目 `(id, string_id)`。
    #[must_use]
    pub fn block_palette(&self) -> &[(u16, String)] {
        &self.block_palette
    }

    /// 返回统一物品表切片（含物质与工具，顺序由内容包声明顺序决定）。
    #[must_use]
    pub fn items(&self) -> &[ItemDef] {
        &self.items
    }

    /// 按统一物品字符串 ID 查询只读物品定义。
    #[must_use]
    pub fn item_by_id(&self, id: &str) -> Option<&ItemDef> {
        let &idx = self.item_by_id.get(id)?;
        self.items.get(idx)
    }

    /// 返回加工配方定义切片（无 `recipes.toml` 时为空切片）。
    #[must_use]
    pub fn recipes(&self) -> &[RecipeDef] {
        &self.recipes
    }

    /// 按配方 ID 查询加工配方定义。
    #[must_use]
    pub fn recipe_by_id(&self, id: &str) -> Option<&RecipeDef> {
        let &idx = self.recipe_by_id.get(id)?;
        self.recipes.get(idx)
    }

    /// 绑定已有世界的存档 ID 调色板：优先保留 `world.meta` 中旧槽位对应关系，再将新内容包条目追加到后续空闲槽位。
    pub fn bind_world_palette(
        &self,
        saved_naturals: &[(u16, String)],
        saved_blocks: &[(u16, String)],
    ) -> Result<Self, String> {
        let active_naturals: Vec<&MaterialDef> = self
            .materials
            .iter()
            .filter(|d| d.is_active() && d.has_natural)
            .collect();
        let BoundSlots {
            max_id: max_nat_id,
            by_name: nat_map,
            palette: natural_palette,
            ..
        } = bind_slots("natural", MAX_NATURAL_ID, saved_naturals, &active_naturals)?;
        let natural_by_name: HashMap<String, NaturalId> = nat_map
            .iter()
            .map(|(k, &v)| (k.clone(), NaturalId(v)))
            .collect();

        let active_blocks: Vec<&MaterialDef> = self.placeable_blocks.iter().collect();
        let BoundSlots {
            max_id: max_blk_id,
            active_slots: bound_block_order,
            by_name: blk_map,
            palette: block_palette,
        } = bind_slots("block", MAX_BLOCK_ID, saved_blocks, &active_blocks)?;
        let block_by_name: HashMap<String, BlockId> = blk_map
            .iter()
            .map(|(k, &v)| (k.clone(), BlockId(v)))
            .collect();

        let mut materials = self.materials.clone();
        let mut natural_to_slot = vec![0_u16; usize::from(max_nat_id) + 1];
        let mut block_to_slot = vec![0_u16; usize::from(max_blk_id) + 1];
        let mut natural_emissives = vec![[0_u8; 3]; usize::from(max_nat_id) + 1];
        let mut block_emissives = vec![[0_u8; 3]; usize::from(max_blk_id) + 1];

        for mat in &mut materials {
            if !mat.is_active() {
                continue;
            }
            mat.natural_id = nat_map.get(&mat.id).copied().map(|id| {
                natural_to_slot[usize::from(id)] = mat.slot;
                natural_emissives[usize::from(id)] = mat.emissive_light;
                NaturalId(id)
            });
            mat.block_id = blk_map.get(&mat.id).copied().map(|id| {
                block_to_slot[usize::from(id)] = mat.slot;
                block_emissives[usize::from(id)] = mat.emissive_light;
                BlockId(id)
            });
        }

        let placeable_blocks = bound_block_order
            .into_iter()
            .map(|slot| materials[usize::from(slot)].clone())
            .collect();
        let emissive_rules = build_emissive_rules(&block_emissives, &natural_emissives);

        Ok(Self {
            pack: self.pack.clone(),
            pack_dir: self.pack_dir.clone(),
            materials,
            material_by_name: self.material_by_name.clone(),
            natural_to_slot,
            block_to_slot,
            natural_emissives,
            block_emissives,
            emissive_rules,
            placeable_blocks,
            natural_by_name,
            block_by_name,
            natural_palette,
            block_palette,
            items: self.items.clone(),
            item_by_id: self.item_by_id.clone(),
            recipes: self.recipes.clone(),
            recipe_by_id: self.recipe_by_id.clone(),
        })
    }
}

fn build_emissive_rules(
    block_emissives: &[[u8; 3]],
    natural_emissives: &[[u8; 3]],
) -> EmissiveRules {
    let blocks = block_emissives
        .iter()
        .enumerate()
        .skip(1)
        .filter(|&(_, &rgb)| rgb != [0, 0, 0])
        .map(|(id, _)| BlockId(u16::try_from(id).expect("BlockId <= u16::MAX")));
    let naturals = natural_emissives
        .iter()
        .enumerate()
        .skip(1)
        .filter(|&(_, &rgb)| rgb != [0, 0, 0])
        .map(|(id, _)| NaturalId(u16::try_from(id).expect("NaturalId <= u16::MAX")));
    EmissiveRules::from_ids(blocks, naturals, std::iter::empty())
}

struct BoundSlots {
    max_id: u16,
    active_slots: Vec<u16>,
    by_name: HashMap<String, u16>,
    palette: Vec<(u16, String)>,
}

fn bind_slots(
    kind: &str,
    max_id: usize,
    saved: &[(u16, String)],
    current_defs: &[&MaterialDef],
) -> Result<BoundSlots, String> {
    let mut used_ids = HashSet::with_capacity(saved.len());
    let mut seen_saved_names = HashSet::with_capacity(saved.len());
    let mut max_assigned = 0_u16;

    for (id, name) in saved {
        if *id == 0 || usize::from(*id) > max_id {
            return Err(format!(
                "world.meta {kind} palette ID {} out of range 1..={max_id}",
                id
            ));
        }
        if name.trim().is_empty() {
            return Err(format!("world.meta {kind} palette ID {id} has empty name"));
        }
        if !used_ids.insert(*id) {
            return Err(format!(
                "Duplicate {kind} palette slot ID {id} in world.meta"
            ));
        }
        if !seen_saved_names.insert(name.as_str()) {
            return Err(format!(
                "Duplicate {kind} palette name '{name}' in world.meta"
            ));
        }
        max_assigned = max_assigned.max(*id);
    }

    let current_by_name: HashMap<&str, &MaterialDef> =
        current_defs.iter().map(|&d| (d.id.as_str(), d)).collect();

    let mut assigned_by_name: HashMap<String, u16> = HashMap::with_capacity(current_defs.len());
    let mut palette: Vec<(u16, String)> = Vec::with_capacity(saved.len() + current_defs.len());
    let mut active_items: Vec<(u16, u16)> = Vec::with_capacity(current_defs.len());

    for (saved_id, saved_name) in saved {
        palette.push((*saved_id, saved_name.clone()));
        if let Some(&def) = current_by_name.get(saved_name.as_str()) {
            assigned_by_name.insert(saved_name.clone(), *saved_id);
            active_items.push((*saved_id, def.slot));
        }
    }

    for &def in current_defs {
        if assigned_by_name.contains_key(def.id.as_str()) {
            continue;
        }
        let next = usize::from(max_assigned) + 1;
        if next > max_id {
            return Err(format!(
                "Palette count for {kind} exceeds limit {max_id} after binding (needs slot {next})"
            ));
        }
        let next_u16 = next as u16;
        max_assigned = next_u16;
        assigned_by_name.insert(def.id.clone(), next_u16);
        palette.push((next_u16, def.id.clone()));
        active_items.push((next_u16, def.slot));
    }

    active_items.sort_unstable_by_key(|(id, _)| *id);
    palette.sort_unstable_by_key(|(id, _)| *id);

    Ok(BoundSlots {
        max_id: max_assigned,
        active_slots: active_items.into_iter().map(|(_, slot)| slot).collect(),
        by_name: assigned_by_name,
        palette,
    })
}

fn parse_forms(id: &str, forms: &[MaterialForm]) -> Result<(bool, bool), String> {
    if forms.is_empty() {
        return Err(format!("Material '{id}' forms cannot be empty"));
    }
    let mut has_natural = false;
    let mut has_block = false;
    for &form in forms {
        match form {
            MaterialForm::Natural => {
                if has_natural {
                    return Err(format!("Material '{id}' forms has duplicate 'natural'"));
                }
                has_natural = true;
            }
            MaterialForm::Block => {
                if has_block {
                    return Err(format!("Material '{id}' forms has duplicate 'block'"));
                }
                has_block = true;
            }
        }
    }
    Ok((has_natural, has_block))
}

fn validate_non_empty(label: &str, value: &str) -> Result<(), String> {
    if value.trim().is_empty() {
        return Err(format!("{label} cannot be empty"));
    }
    Ok(())
}

fn validate_hardness(id: &str, hardness: f32) -> Result<(), String> {
    if !hardness.is_finite() || hardness < 0.0 {
        return Err(format!(
            "'{id}' hardness ({hardness}) must be a non-negative finite number"
        ));
    }
    Ok(())
}

fn validate_grid_size(id: &str, grid_size: [u8; 2]) -> Result<(), String> {
    if grid_size[0] == 0
        || grid_size[1] == 0
        || grid_size[0] > MAX_ITEM_GRID_SIZE
        || grid_size[1] > MAX_ITEM_GRID_SIZE
    {
        return Err(format!(
            "'{id}' grid_size ({grid_size:?}) must be within 1..={MAX_ITEM_GRID_SIZE}"
        ));
    }
    Ok(())
}

fn validate_stack_limit(id: &str, stack_limit: u32) -> Result<(), String> {
    if stack_limit == 0 {
        return Err(format!("'{id}' stack_limit cannot be 0"));
    }
    Ok(())
}

fn validate_mining_speed(id: &str, speed: f32) -> Result<(), String> {
    if !speed.is_finite() || speed <= 0.0 {
        return Err(format!(
            "'{id}' mining_speed ({speed}) must be a positive finite number"
        ));
    }
    Ok(())
}

fn validate_shape_radius(id: &str, radius: u8) -> Result<(), String> {
    if radius == 0 || radius > MAX_SCULPT_RADIUS {
        return Err(format!(
            "'{id}' shape_radius ({radius}) must be within 1..={MAX_SCULPT_RADIUS}"
        ));
    }
    Ok(())
}

fn validate_roughness(id: &str, roughness: f32) -> Result<(), String> {
    if !roughness.is_finite() || !(0.04..=1.0).contains(&roughness) {
        return Err(format!(
            "'{id}' roughness ({roughness}) must be within 0.04..=1.0"
        ));
    }
    Ok(())
}

fn validate_uv_scale(id: &str, uv_scale: f32) -> Result<(), String> {
    if !uv_scale.is_finite() || uv_scale <= 0.0 {
        return Err(format!(
            "'{id}' uv_scale ({uv_scale}) must be a positive finite number"
        ));
    }
    Ok(())
}

fn validate_emissive_light(id: &str, emissive: [u8; 3]) -> Result<(), String> {
    if emissive.iter().any(|&c| c > 15) {
        return Err(format!(
            "'{id}' emissive_light ({emissive:?}) channels must be within 0..=15"
        ));
    }
    Ok(())
}

fn validate_rgb(field: &str, id: &str, rgb: [f32; 3]) -> Result<(), String> {
    if rgb
        .iter()
        .any(|c| !c.is_finite() || !(0.0..=1.0).contains(c))
    {
        return Err(format!(
            "'{id}' {field} ({rgb:?}) color components must be within 0.0..=1.0"
        ));
    }
    Ok(())
}

fn validate_rel_texture_path(id: &str, field: &str, rel: &str) -> Result<(), String> {
    if rel.is_empty() {
        return Ok(());
    }
    let path = Path::new(rel);
    if path.is_absolute()
        || rel.starts_with('/')
        || rel.starts_with('\\')
        || path.components().any(|c| matches!(c, Component::ParentDir))
    {
        return Err(format!(
            "'{id}' {field} ('{rel}') must be a safe relative path inside the pack"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    struct TempPackDir {
        path: PathBuf,
    }

    impl TempPackDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "verdantor_content_test_{tag}_{}_{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp pack dir");
            Self { path }
        }
    }

    impl Drop for TempPackDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn loads_disk_core_pack_and_matches_builtin_single_source_of_truth() {
        let disk_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../packs/core");
        let disk = ContentRegistry::load_from_dir(&disk_dir).expect("加载磁盘 packs/core 失败");
        let builtin = ContentRegistry::builtin_core();

        assert_eq!(disk.pack(), builtin.pack());
        assert_eq!(disk.pack().id, "core");
        assert_eq!(disk.pack_dir(), Some(disk_dir.as_path()));
        assert_eq!(builtin.pack_dir(), None);

        // 0 = Air + 15 unified materials (terrain + building + emissive sets)
        assert_eq!(disk.materials().len(), 16);
        assert!(disk.material(0).is_none());
        assert_eq!(disk.placeable_blocks().len(), 15);
        assert_eq!(disk.items().len(), 17);
        assert_eq!(disk.recipes().len(), 14);

        assert_eq!(disk.natural_id_by_name("core:grass"), Some(NaturalId(1)));
        assert_eq!(disk.natural_id_by_name("core:soil"), Some(NaturalId(2)));
        assert_eq!(disk.natural_id_by_name("core:rock"), Some(NaturalId(3)));
        assert_eq!(disk.natural_id_by_name("core:sand"), Some(NaturalId(4)));
        assert_eq!(
            disk.natural_id_by_name("core:lantern_stone"),
            Some(NaturalId(5))
        );
        assert_eq!(
            disk.natural_id_by_name("core:glow_crystal"),
            Some(NaturalId(6))
        );
        assert_eq!(disk.natural_id_by_name("core:magma"), Some(NaturalId(7)));
        assert_eq!(disk.natural_id_by_name("core:snow"), Some(NaturalId(8)));

        assert_eq!(disk.block_id_by_name("core:grass"), Some(BlockId(1)));
        assert_eq!(disk.block_id_by_name("core:soil"), Some(BlockId(2)));
        assert_eq!(disk.block_id_by_name("core:rock"), Some(BlockId(3)));
        assert_eq!(disk.block_id_by_name("core:sand"), Some(BlockId(4)));
        assert_eq!(disk.block_id_by_name("core:brick"), Some(BlockId(5)));
        assert_eq!(disk.block_id_by_name("core:stone"), Some(BlockId(6)));
        assert_eq!(disk.block_id_by_name("core:wood"), Some(BlockId(7)));
        assert_eq!(
            disk.block_id_by_name("core:lantern_stone"),
            Some(BlockId(8))
        );
        assert_eq!(disk.block_id_by_name("core:glow_crystal"), Some(BlockId(9)));
        assert_eq!(disk.block_id_by_name("core:magma"), Some(BlockId(10)));
        assert_eq!(disk.block_id_by_name("core:cobblestone"), Some(BlockId(11)));
        assert_eq!(disk.block_id_by_name("core:plaster"), Some(BlockId(12)));
        assert_eq!(disk.block_id_by_name("core:slate"), Some(BlockId(13)));
        assert_eq!(disk.block_id_by_name("core:snow"), Some(BlockId(14)));
        assert_eq!(disk.block_id_by_name("core:iron"), Some(BlockId(15)));

        assert_eq!(disk.natural_emissive(NaturalId(0)), [0, 0, 0]);
        assert_eq!(disk.block_emissive(BlockId(0)), [0, 0, 0]);
        assert_eq!(disk.natural_emissive(NaturalId(3)), [0, 0, 0]);
        assert_eq!(disk.natural_emissive(NaturalId(5)), [15, 11, 6]);
        assert_eq!(disk.block_emissive(BlockId(8)), [15, 11, 6]);
        assert_eq!(disk.natural_emissive(NaturalId(6)), [4, 12, 15]);
        assert_eq!(disk.block_emissive(BlockId(9)), [4, 12, 15]);
        assert_eq!(disk.natural_emissive(NaturalId(7)), [15, 5, 1]);
        assert_eq!(disk.block_emissive(BlockId(10)), [15, 5, 1]);
        assert_eq!(disk.natural_emissive(NaturalId(255)), [0, 0, 0]);
        assert_eq!(disk.block_emissive(BlockId(255)), [0, 0, 0]);

        let pick = disk.item_by_id("core:stone_pick").expect("stone_pick");
        assert_eq!(pick.grid_size, [1, 2]);
        assert_eq!(pick.stack_limit, 1);
        assert!(pick.place.is_none());
        assert_eq!(
            pick.mine,
            Some(MineCapability {
                speed_multiplier: 2.5
            })
        );
        assert!(pick.shape.is_none());

        let shaper = disk
            .item_by_id("core:terrain_shaper")
            .expect("terrain_shaper");
        assert_eq!(shaper.display_name, "Terrain Shaper");
        assert_eq!(shaper.grid_size, [1, 2]);
        assert_eq!(shaper.stack_limit, 1);
        assert!(shaper.place.is_none());
        assert_eq!(
            shaper.mine,
            Some(MineCapability {
                speed_multiplier: 1.0
            })
        );
        assert_eq!(shaper.shape, Some(ShapeCapability { max_radius: 2 }));
        let brick_item = disk.item_by_id("core:brick").expect("brick item");
        assert_eq!(brick_item.grid_size, [2, 1]);
        assert_eq!(brick_item.stack_limit, 200);
        assert!(brick_item.mine.is_none());
        assert!(
            brick_item
                .place
                .as_ref()
                .unwrap()
                .supports(MaterialForm::Block)
        );

        assert!(disk.natural(NaturalId(0)).is_none());
        assert!(disk.block(BlockId(0)).is_none());
        assert_eq!(disk.block(BlockId(6)).unwrap().display_name, "Stone");
        assert_eq!(disk.materials(), builtin.materials());
        assert_eq!(disk.placeable_blocks(), builtin.placeable_blocks());
        assert_eq!(disk.items(), builtin.items());
        assert_eq!(disk.recipes(), builtin.recipes());
    }

    #[test]
    fn dual_form_material_shares_single_material_def_in_natural_and_block_paths() {
        let reg = ContentRegistry::builtin_core();
        let rock_nat = reg.natural_id_by_name("core:rock").expect("rock natural");
        let rock_blk = reg.block_id_by_name("core:rock").expect("rock block");

        let from_nat = reg.natural(rock_nat).expect("natural def");
        let from_blk = reg.block(rock_blk).expect("block def");
        let from_slot = reg.material(from_nat.slot).expect("unified slot");

        assert!(std::ptr::eq(from_nat, from_blk));
        assert!(std::ptr::eq(from_nat, from_slot));
        assert!(from_nat.supports(MaterialForm::Natural));
        assert!(from_nat.supports(MaterialForm::Block));
        assert_eq!(from_nat.albedo, "textures/rock_albedo.jpg");
        assert_eq!(from_nat.normal, "textures/rock_normal.jpg");
    }

    #[test]
    fn rejects_invalid_toml_duplicate_ids_and_out_of_range_values() {
        let pack = BUILTIN_PACK_TOML;
        let mats = BUILTIN_MATERIALS_TOML;

        // 1. 非法 TOML 语法
        assert!(ContentRegistry::from_toml_strs("not = [valid", mats).is_err());

        // 2. 重复字符串 ID
        let dup_mats = format!("{mats}\n{mats}");
        assert!(ContentRegistry::from_toml_strs(pack, &dup_mats).is_err());

        // 3. 空 ID 与空/重复 forms
        let empty_id = mats.replace("core:brick", "   ");
        assert!(ContentRegistry::from_toml_strs(pack, &empty_id).is_err());

        let empty_forms = mats.replace("forms = [\"block\"]", "forms = []");
        assert!(ContentRegistry::from_toml_strs(pack, &empty_forms).is_err());

        let dup_forms = mats.replace("forms = [\"block\"]", "forms = [\"block\", \"block\"]");
        assert!(ContentRegistry::from_toml_strs(pack, &dup_forms).is_err());

        // 3b. grid_size / stack_limit / recipes / tools 严格校验
        let bad_grid = mats.replace("grid_size = [2, 1]", "grid_size = [0, 1]");
        assert!(ContentRegistry::from_toml_strs(pack, &bad_grid).is_err());
        let big_grid = mats.replace("grid_size = [2, 1]", "grid_size = [9, 1]");
        assert!(ContentRegistry::from_toml_strs(pack, &big_grid).is_err());
        let zero_stack = mats.replace("stack_limit = 200", "stack_limit = 0");
        assert!(ContentRegistry::from_toml_strs(pack, &zero_stack).is_err());

        let recs = BUILTIN_RECIPES_TOML;
        assert!(ContentRegistry::from_pack_toml_strs(pack, mats, "bad = [toml").is_err());
        let dup_tool = recs.replace("id = \"core:stone_pick\"", "id = \"core:rock\"");
        assert!(ContentRegistry::from_pack_toml_strs(pack, mats, &dup_tool).is_err());
        let bad_speed = recs.replace("mining_speed = 2.5", "mining_speed = 0.0");
        assert!(ContentRegistry::from_pack_toml_strs(pack, mats, &bad_speed).is_err());
        let zero_shape = recs.replace("shape_radius = 2", "shape_radius = 0");
        assert!(ContentRegistry::from_pack_toml_strs(pack, mats, &zero_shape).is_err());
        let huge_shape = recs.replace("shape_radius = 2", "shape_radius = 9");
        assert!(ContentRegistry::from_pack_toml_strs(pack, mats, &huge_shape).is_err());
        let bad_ref = recs.replace("item = \"core:soil\"", "item = \"core:missing\"");
        assert!(ContentRegistry::from_pack_toml_strs(pack, mats, &bad_ref).is_err());
        let zero_in = recs.replace("count = 2", "count = 0");
        assert!(ContentRegistry::from_pack_toml_strs(pack, mats, &zero_in).is_err());
        let empty_rec_id = recs.replace("id = \"core:brick_from_soil\"", "id = \" \"");
        assert!(ContentRegistry::from_pack_toml_strs(pack, mats, &empty_rec_id).is_err());

        // 4. 颜色越界 (> 1.0 或 < 0.0)
        let bad_color = mats.replace(
            "base_color = [0.23, 0.40, 0.13]",
            "base_color = [1.2, 0.4, 0.1]",
        );
        assert!(ContentRegistry::from_toml_strs(pack, &bad_color).is_err());

        let neg_color = mats.replace(
            "base_color = [0.47, 0.15, 0.08]",
            "base_color = [-0.1, 0.5, 0.5]",
        );
        assert!(ContentRegistry::from_toml_strs(pack, &neg_color).is_err());

        // 5. roughness 越界 (< 0.04 或 > 1.0)
        let bad_rough_lo = mats.replace("roughness = 0.84", "roughness = 0.02");
        assert!(ContentRegistry::from_toml_strs(pack, &bad_rough_lo).is_err());
        let bad_rough_hi = mats.replace("roughness = 0.86", "roughness = 1.05");
        assert!(ContentRegistry::from_toml_strs(pack, &bad_rough_hi).is_err());

        // 6. hardness < 0 与 uv_scale <= 0
        let bad_hardness = mats.replace("hardness = 2.0", "hardness = -1.0");
        assert!(ContentRegistry::from_toml_strs(pack, &bad_hardness).is_err());

        let bad_uv = mats.replace("uv_scale = 0.5", "uv_scale = 0.0");
        assert!(ContentRegistry::from_toml_strs(pack, &bad_uv).is_err());

        // 7. 越权贴图路径
        let bad_path = mats.replace(
            "albedo = \"textures/grass_albedo.jpg\"",
            "albedo = \"../escape.jpg\"",
        );
        assert!(ContentRegistry::from_toml_strs(pack, &bad_path).is_err());

        // 8. 拒绝 M5.2 已废弃字段
        let legacy_field = format!("{mats}\nedge_color = [0.1, 0.1, 0.1]\n");
        assert!(ContentRegistry::from_toml_strs(pack, &legacy_field).is_err());

        // 9. 超过 255 种自然材质
        let mut too_many_mats = String::new();
        for i in 0..256 {
            too_many_mats.push_str(&format!(
                "[[materials]]\nid = \"test:mat_{i}\"\ndisplay_name = \"M{i}\"\nforms = [\"natural\"]\nhardness = 1.0\ndiggable = true\nbase_color = [0.5, 0.5, 0.5]\nroughness = 0.8\nuv_scale = 1.0\n"
            ));
        }
        assert!(ContentRegistry::from_toml_strs(pack, &too_many_mats).is_err());
    }

    #[test]
    fn bind_world_palette_preserves_slots_across_reordering_and_extensions() {
        let dir = TempPackDir::new("reordered");
        fs::write(dir.path.join("pack.toml"), BUILTIN_PACK_TOML).unwrap();
        let reordered_materials = r#"
[[materials]]
id = "core:grass"
display_name = "Grass"
forms = ["natural"]
hardness = 0.6
base_color = [0.23, 0.40, 0.13]
roughness = 0.86
uv_scale = 0.5

[[materials]]
id = "core:soil"
display_name = "Soil"
forms = ["natural"]
hardness = 0.8
base_color = [0.24, 0.16, 0.10]
roughness = 0.94
uv_scale = 0.5

[[materials]]
id = "core:rock"
display_name = "Rock"
forms = ["natural", "block"]
hardness = 2.5
base_color = [0.29, 0.30, 0.32]
roughness = 0.78
uv_scale = 0.5

[[materials]]
id = "core:sand"
display_name = "Sand"
forms = ["natural"]
hardness = 0.5
base_color = [0.68, 0.60, 0.42]
roughness = 0.90
uv_scale = 0.5

[[materials]]
id = "core:wood"
display_name = "Wood"
forms = ["block"]
hardness = 1.5
base_color = [0.44, 0.26, 0.12]
roughness = 0.74
uv_scale = 1.0

[[materials]]
id = "core:copper"
display_name = "Copper"
forms = ["block"]
hardness = 2.5
base_color = [0.76, 0.42, 0.22]
roughness = 0.45
uv_scale = 1.0

[[materials]]
id = "core:stone"
display_name = "Stone"
forms = ["block"]
hardness = 3.0
base_color = [0.40, 0.43, 0.47]
roughness = 0.78
uv_scale = 1.0

[[materials]]
id = "core:brick"
display_name = "Brick"
forms = ["block"]
hardness = 2.0
base_color = [0.47, 0.15, 0.08]
roughness = 0.84
uv_scale = 1.0
"#;
        fs::write(dir.path.join("materials.toml"), reordered_materials).unwrap();

        let reloaded = ContentRegistry::load_from_dir(&dir.path).expect("加载重排扩展包");
        assert!(reloaded.recipes().is_empty());
        let saved_nats = vec![
            (1, "core:grass".to_owned()),
            (2, "core:soil".to_owned()),
            (3, "core:rock".to_owned()),
            (4, "core:sand".to_owned()),
        ];
        let saved_blocks = vec![
            (1, "core:brick".to_owned()),
            (2, "core:stone".to_owned()),
            (3, "core:wood".to_owned()),
        ];

        let bound = reloaded
            .bind_world_palette(&saved_nats, &saved_blocks)
            .expect("绑定调色板成功");

        // 旧条目必须保持原始存档槽位不变，新增的双形态 core:rock 与 core:copper 按声明顺序分配到后续空闲槽位。
        assert_eq!(bound.block_id_by_name("core:brick"), Some(BlockId(1)));
        assert_eq!(bound.block_id_by_name("core:stone"), Some(BlockId(2)));
        assert_eq!(bound.block_id_by_name("core:wood"), Some(BlockId(3)));
        assert_eq!(bound.block_id_by_name("core:rock"), Some(BlockId(4)));
        assert_eq!(bound.block_id_by_name("core:copper"), Some(BlockId(5)));

        assert_eq!(bound.block(BlockId(1)).unwrap().id, "core:brick");
        assert_eq!(bound.block(BlockId(3)).unwrap().id, "core:wood");
        assert_eq!(bound.block(BlockId(4)).unwrap().id, "core:rock");
        assert_eq!(bound.block(BlockId(5)).unwrap().id, "core:copper");
        assert!(std::ptr::eq(
            bound.natural(NaturalId(3)).unwrap(),
            bound.block(BlockId(4)).unwrap()
        ));
        assert_eq!(bound.placeable_blocks().len(), 5);
        assert_eq!(
            bound.block_palette(),
            &[
                (1, "core:brick".to_owned()),
                (2, "core:stone".to_owned()),
                (3, "core:wood".to_owned()),
                (4, "core:rock".to_owned()),
                (5, "core:copper".to_owned()),
            ]
        );
    }

    #[test]
    fn emissive_light_parses_defaults_rejects_out_of_range_and_survives_palette_rebind() {
        let pack_toml = include_str!("../../../packs/core/pack.toml");
        let valid_mats = r#"
[[materials]]
id = "test:lamp"
display_name = "Lamp"
forms = ["natural", "block"]
hardness = 1.0
base_color = [1.0, 0.8, 0.4]
roughness = 0.5
uv_scale = 1.0
emissive_light = [15, 7, 1]

[[materials]]
id = "test:dull"
display_name = "Dull"
forms = ["block"]
hardness = 1.0
base_color = [0.5, 0.5, 0.5]
roughness = 0.8
uv_scale = 1.0
"#;
        let reg = ContentRegistry::from_pack_toml_strs(pack_toml, valid_mats, "")
            .expect("含 emissive_light 内容包应解析成功");
        assert_eq!(reg.natural_emissive(NaturalId(1)), [15, 7, 1]);
        assert_eq!(reg.block_emissive(BlockId(1)), [15, 7, 1]);
        assert_eq!(reg.block_emissive(BlockId(2)), [0, 0, 0]);

        let rebound = reg
            .bind_world_palette(
                &[],
                &[(1, "test:dull".to_owned()), (2, "test:lamp".to_owned())],
            )
            .expect("调色板重绑应保留 emissive 查找表");
        assert_eq!(rebound.block_emissive(BlockId(1)), [0, 0, 0]);
        assert_eq!(rebound.block_emissive(BlockId(2)), [15, 7, 1]);

        let bad_mats = valid_mats.replace("[15, 7, 1]", "[16, 0, 0]");
        let err = ContentRegistry::from_pack_toml_strs(pack_toml, &bad_mats, "")
            .expect_err("超过 15 的 emissive_light 必须被拒绝");
        assert!(err.contains("emissive_light"));
    }

    #[test]
    fn builtin_core_emissive_rules_match_registry_and_stay_compact() {
        let reg = ContentRegistry::builtin_core();
        let rules = reg.emissive_rules();

        assert!(!rules.is_empty());
        assert!(rules.has_block_rules());
        assert!(rules.has_natural_rules());
        assert!(!rules.has_liquid_rules());
        assert!(
            rules.heap_bytes() <= 128,
            "核心包自发光查找表堆占用应极低，实测 {} B",
            rules.heap_bytes()
        );

        for id in 0..=255_u16 {
            assert_eq!(
                rules.matches_block(BlockId(id)),
                reg.block_emissive(BlockId(id)) != [0, 0, 0],
                "BlockId({id}) 自发光规则必须与 ContentRegistry 一致"
            );
            assert_eq!(
                rules.matches_natural(NaturalId(id)),
                reg.natural_emissive(NaturalId(id)) != [0, 0, 0],
                "NaturalId({id}) 自发光规则必须与 ContentRegistry 一致"
            );
        }
    }

    #[test]
    fn dynamic_materials_toml_emissive_changes_sync_vdb_summaries_end_to_end() {
        use voxel::{
            ChunkCoord, ChunkData, LiquidId, NaturalSample, VdbVolume, VoxelSample, WorldVoxel,
        };

        let dir = TempPackDir::new("dynamic_emissive");
        fs::write(dir.path.join("pack.toml"), BUILTIN_PACK_TOML).unwrap();

        let mats_v1 = r#"
[[materials]]
id = "custom:basalt"
display_name = "Basalt"
forms = ["natural", "block"]
hardness = 2.0
base_color = [0.22, 0.23, 0.26]
roughness = 0.85
uv_scale = 1.0

[[materials]]
id = "custom:amber"
display_name = "Amber"
forms = ["natural", "block"]
hardness = 1.4
base_color = [0.85, 0.56, 0.16]
roughness = 0.35
uv_scale = 1.0

[[materials]]
id = "custom:rune_stone"
display_name = "Rune Stone"
forms = ["block"]
hardness = 2.5
base_color = [0.95, 0.72, 0.30]
roughness = 0.40
uv_scale = 1.0
emissive_light = [14, 8, 2]
"#;
        fs::write(dir.path.join("materials.toml"), mats_v1).unwrap();
        let reg_v1 = ContentRegistry::load_from_dir(&dir.path).expect("加载 v1 内容包");
        let saved_nats = reg_v1.natural_palette().to_vec();
        let saved_blocks = reg_v1.block_palette().to_vec();

        let basalt_nat = reg_v1.natural_id_by_name("custom:basalt").unwrap();
        let amber_nat = reg_v1.natural_id_by_name("custom:amber").unwrap();
        let amber_blk = reg_v1.block_id_by_name("custom:amber").unwrap();
        let rune_blk = reg_v1.block_id_by_name("custom:rune_stone").unwrap();

        let mut vol = VdbVolume::new(reg_v1.emissive_rules());

        // 区域 A (Super 0, Mid 0, Chunk (0,0,0)): 混合页写入 custom:rune_stone 方块（v1 发光）
        let rune_sample = VoxelSample {
            natural: NaturalSample::AIR,
            block: rune_blk,
            liquid: LiquidId(0),
        };
        vol.commit_edits(&[(WorldVoxel::new(5, 6, 7), rune_sample)]);

        // 区域 B (Super 0, Mid (1,0,0) -> [128..256, 0..128, 0..128]): 混合页 + 均匀块写入 custom:amber 自然材质（v1 不发光）
        let amber_nat_sample = VoxelSample {
            natural: NaturalSample::saturated(amber_nat),
            block: BlockId(0),
            liquid: LiquidId(0),
        };
        vol.insert_chunk32(
            ChunkCoord::new(4, 0, 0),
            ChunkData::uniform(amber_nat_sample),
        );
        vol.commit_edits(&[(WorldVoxel::new(165, 2, 3), amber_nat_sample)]);

        // 区域 C (Super (1,0,0) -> [512..1024, 0..512, 0..512]): 混合页含 custom:amber 方块 + basalt 自然 + 普通水（FLUID_ACTIVE）
        let amber_blk_with_water = VoxelSample {
            natural: NaturalSample::saturated(basalt_nat),
            block: amber_blk,
            liquid: LiquidId(1),
        };
        vol.commit_edits(&[(WorldVoxel::new(520, 4, 4), amber_blk_with_water)]);

        let has_emissive =
            |v: &VdbVolume, min, edge| v.query_region_summary(min, edge).flags.is_emissive();
        let has_fluid =
            |v: &VdbVolume, min, edge| v.query_region_summary(min, edge).flags.is_fluid_active();

        // 验证 v1：仅区域 A 发光，区域 B/C 不发光，区域 C 保持 FLUID_ACTIVE
        for edge in [16, 32, 128, 512] {
            assert!(has_emissive(&vol, [0, 0, 0], edge));
        }
        assert!(!has_emissive(&vol, [128, 0, 0], 128));
        assert!(!has_emissive(&vol, [512, 0, 0], 512));
        assert!(has_fluid(&vol, [512, 0, 0], 512));

        // v2：修改磁盘 materials.toml（打乱顺序 + 取消 rune_stone 发光 + 新增 amber 发光 + 追加新发光材质 custom:void_lamp）
        let mats_v2 = r#"
[[materials]]
id = "custom:void_lamp"
display_name = "Void Lamp"
forms = ["natural", "block"]
hardness = 1.6
base_color = [0.55, 0.25, 0.95]
roughness = 0.30
uv_scale = 1.0
emissive_light = [9, 2, 15]

[[materials]]
id = "custom:rune_stone"
display_name = "Rune Stone"
forms = ["block"]
hardness = 2.5
base_color = [0.95, 0.72, 0.30]
roughness = 0.40
uv_scale = 1.0
emissive_light = [0, 0, 0]

[[materials]]
id = "custom:amber"
display_name = "Amber"
forms = ["natural", "block"]
hardness = 1.4
base_color = [0.85, 0.56, 0.16]
roughness = 0.35
uv_scale = 1.0
emissive_light = [6, 15, 10]

[[materials]]
id = "custom:basalt"
display_name = "Basalt"
forms = ["natural", "block"]
hardness = 2.0
base_color = [0.22, 0.23, 0.26]
roughness = 0.85
uv_scale = 1.0
"#;
        fs::write(dir.path.join("materials.toml"), mats_v2).unwrap();
        let reg_v2 = ContentRegistry::load_from_dir(&dir.path)
            .expect("加载 v2 内容包")
            .bind_world_palette(&saved_nats, &saved_blocks)
            .expect("绑定既有世界调色板");

        // 既有槽位保持不变，新增材质分配到新槽位。
        assert_eq!(reg_v2.block_id_by_name("custom:rune_stone"), Some(rune_blk));
        assert_eq!(reg_v2.natural_id_by_name("custom:amber"), Some(amber_nat));
        assert_eq!(reg_v2.block_id_by_name("custom:amber"), Some(amber_blk));
        let void_nat = reg_v2.natural_id_by_name("custom:void_lamp").unwrap();
        let void_blk = reg_v2.block_id_by_name("custom:void_lamp").unwrap();

        vol.rebuild_summaries(reg_v2.emissive_rules());

        // 区域 A 取消发光；区域 B/C 同步变为发光；Super(0,0,0) 因区域 B 仍保持发光；区域 C 流体位保留。
        for edge in [16, 32, 128] {
            assert!(!has_emissive(&vol, [0, 0, 0], edge));
        }
        for (min, edge) in [
            ([128, 0, 0], 32),
            ([160, 0, 0], 32),
            ([128, 0, 0], 128),
            ([0, 0, 0], 512),
            ([512, 0, 0], 32),
            ([512, 0, 0], 512),
        ] {
            assert!(has_emissive(&vol, min, edge));
        }
        assert!(has_fluid(&vol, [512, 0, 0], 512));

        // 动态追加的 custom:void_lamp 无需重新编译即可即时触发 EMISSIVE 摘要。
        let void_nat_sample = VoxelSample {
            natural: NaturalSample::saturated(void_nat),
            block: BlockId(0),
            liquid: LiquidId(0),
        };
        let void_blk_sample = VoxelSample {
            natural: NaturalSample::AIR,
            block: void_blk,
            liquid: LiquidId(0),
        };
        vol.commit_edits(&[
            (WorldVoxel::new(-10, 1, 1), void_nat_sample),
            (WorldVoxel::new(-50, 1, 1), void_blk_sample),
        ]);
        for (min, edge) in [([-32, 0, 0], 32), ([-64, 0, 0], 32), ([-512, 0, 0], 512)] {
            assert!(has_emissive(&vol, min, edge));
        }

        // v3：取消全部材质的自发光后重刷，全目录各级 EMISSIVE 必须同步清零且规则表零堆分配。
        let mats_v3 = mats_v2
            .replace("emissive_light = [9, 2, 15]", "")
            .replace("emissive_light = [6, 15, 10]", "");
        fs::write(dir.path.join("materials.toml"), mats_v3).unwrap();
        let reg_v3 = ContentRegistry::load_from_dir(&dir.path)
            .expect("加载 v3 内容包")
            .bind_world_palette(reg_v2.natural_palette(), reg_v2.block_palette())
            .expect("绑定 v3 调色板");
        let rules_v3 = reg_v3.emissive_rules();
        assert!(rules_v3.is_empty());
        assert_eq!(rules_v3.heap_bytes(), 0);

        vol.rebuild_summaries(rules_v3);
        for (min, edge) in [
            ([0, 0, 0], 512_u32),
            ([128, 0, 0], 128),
            ([128, 0, 0], 32),
            ([160, 0, 0], 32),
            ([512, 0, 0], 512),
            ([512, 0, 0], 32),
            ([-512, 0, 0], 512),
            ([-32, 0, 0], 32),
            ([-64, 0, 0], 32),
        ] {
            assert!(
                !has_emissive(&vol, min, edge),
                "取消全部发光后区域 {min:?} edge={edge} 不得残留 EMISSIVE 位"
            );
        }
        assert!(has_fluid(&vol, [512, 0, 0], 512));
    }
}
