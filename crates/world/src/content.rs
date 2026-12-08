use std::{
    collections::{HashMap, HashSet},
    fs,
    path::Path,
    sync::OnceLock,
};

use serde::Deserialize;
use voxel::{BlockId, NaturalId};

/// 自然材质槽位上限（0 保留给空气/无材质，对应 GPU 查找表 1..=255）。
pub const MAX_NATURAL_ID: usize = 255;
/// 硬方块逻辑 ID 上限（0 保留给空气，对应 `BlockId(u16)` 非零值域 1..=65535）。
pub const MAX_BLOCK_ID: usize = u16::MAX as usize;

const BUILTIN_PACK_TOML: &str = include_str!("../../../packs/core/pack.toml");
const BUILTIN_MATERIALS_TOML: &str = include_str!("../../../packs/core/materials.toml");
const BUILTIN_BLOCKS_TOML: &str = include_str!("../../../packs/core/blocks.toml");

static BUILTIN_CORE: OnceLock<ContentRegistry> = OnceLock::new();

/// 官方/扩展内容包元信息（对应 `pack.toml`）。
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackMeta {
    pub id: String,
    pub name: String,
    pub version: String,
}

/// 烘焙后的只读自然材质定义（热路径按 `NaturalId` O(1) 下标访问）。
#[derive(Debug, Clone, PartialEq)]
pub struct NaturalDef {
    pub runtime_id: NaturalId,
    pub id: String,
    pub display_name: String,
    pub hardness: f32,
    pub diggable: bool,
    pub base_color: [f32; 3],
    pub secondary_color: [f32; 3],
    pub roughness: f32,
    pub detail_scale: f32,
    pub texture: String,
}

impl NaturalDef {
    fn air(runtime_id: NaturalId) -> Self {
        Self {
            runtime_id,
            id: String::new(),
            display_name: "Air".to_owned(),
            hardness: 0.0,
            diggable: false,
            base_color: [0.0; 3],
            secondary_color: [0.0; 3],
            roughness: 1.0,
            detail_scale: 1.0,
            texture: String::new(),
        }
    }

    #[inline]
    fn is_active(&self) -> bool {
        !self.id.is_empty()
    }
}

/// 烘焙后的只读硬方块定义（热路径按 `BlockId` O(1) 下标访问）。
#[derive(Debug, Clone, PartialEq)]
pub struct BlockDef {
    pub runtime_id: BlockId,
    pub id: String,
    pub display_name: String,
    pub hardness: f32,
    pub base_color: [f32; 3],
    pub edge_color: [f32; 3],
    pub roughness: f32,
    pub texture: String,
}

impl BlockDef {
    fn air(runtime_id: BlockId) -> Self {
        Self {
            runtime_id,
            id: String::new(),
            display_name: "Air".to_owned(),
            hardness: 0.0,
            base_color: [0.0; 3],
            edge_color: [0.0; 3],
            roughness: 1.0,
            texture: String::new(),
        }
    }

    #[inline]
    fn is_active(&self) -> bool {
        !self.id.is_empty()
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawMaterialsFile {
    #[serde(default)]
    materials: Vec<RawMaterial>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawMaterial {
    id: String,
    display_name: String,
    hardness: f32,
    diggable: bool,
    base_color: [f32; 3],
    secondary_color: [f32; 3],
    roughness: f32,
    detail_scale: f32,
    #[serde(default)]
    texture: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawBlocksFile {
    #[serde(default)]
    blocks: Vec<RawBlock>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawBlock {
    id: String,
    display_name: String,
    hardness: f32,
    base_color: [f32; 3],
    edge_color: [f32; 3],
    roughness: f32,
    #[serde(default)]
    texture: String,
}

/// 引擎内单一只读内容注册表（加载期烘焙为扁平下标表，热路径零字符串比较与零 `HashMap` 查找）。
#[derive(Debug, Clone)]
pub struct ContentRegistry {
    pack: PackMeta,
    naturals: Vec<NaturalDef>,
    blocks: Vec<BlockDef>,
    placeable_blocks: Vec<BlockDef>,
    natural_by_name: HashMap<String, NaturalId>,
    block_by_name: HashMap<String, BlockId>,
    natural_palette: Vec<(u16, String)>,
    block_palette: Vec<(u16, String)>,
}

impl ContentRegistry {
    /// 返回编译期内嵌的官方 `core` 内容包（直接复用 `packs/core/*.toml` 单一真相源）。
    #[must_use]
    pub fn builtin_core() -> &'static Self {
        BUILTIN_CORE.get_or_init(|| {
            Self::from_toml_strs(
                BUILTIN_PACK_TOML,
                BUILTIN_MATERIALS_TOML,
                BUILTIN_BLOCKS_TOML,
            )
            .expect("内置官方 packs/core 内容包必须合法")
        })
    }

    /// 从磁盘内容包目录加载并校验 `pack.toml`、`materials.toml` 与 `blocks.toml`。
    pub fn load_from_dir(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref();
        let read = |name: &str| -> Result<String, String> {
            let path = dir.join(name);
            fs::read_to_string(&path)
                .map_err(|e| format!("读取内容包文件 '{}' 失败: {e}", path.display()))
        };
        let pack_toml = read("pack.toml")?;
        let materials_toml = read("materials.toml")?;
        let blocks_toml = read("blocks.toml")?;
        Self::from_toml_strs(&pack_toml, &materials_toml, &blocks_toml)
    }

    /// 从三份 TOML 文本解析并校验烘焙内容注册表。
    pub fn from_toml_strs(
        pack_toml: &str,
        materials_toml: &str,
        blocks_toml: &str,
    ) -> Result<Self, String> {
        let pack: PackMeta =
            toml::from_str(pack_toml).map_err(|e| format!("解析 pack.toml 失败: {e}"))?;
        validate_non_empty("pack.id", &pack.id)?;
        validate_non_empty("pack.name", &pack.name)?;
        validate_non_empty("pack.version", &pack.version)?;

        let raw_mats: RawMaterialsFile =
            toml::from_str(materials_toml).map_err(|e| format!("解析 materials.toml 失败: {e}"))?;
        if raw_mats.materials.len() > MAX_NATURAL_ID {
            return Err(format!(
                "自然材质数量 {} 超过上限 {MAX_NATURAL_ID}",
                raw_mats.materials.len()
            ));
        }

        let mut naturals = Vec::with_capacity(raw_mats.materials.len() + 1);
        naturals.push(NaturalDef::air(NaturalId(0)));
        let mut natural_by_name = HashMap::with_capacity(raw_mats.materials.len());
        let mut natural_palette = Vec::with_capacity(raw_mats.materials.len());

        for (idx, raw) in raw_mats.materials.into_iter().enumerate() {
            validate_non_empty("material.id", &raw.id)?;
            validate_non_empty(
                &format!("material '{}' display_name", raw.id),
                &raw.display_name,
            )?;
            validate_hardness(&raw.id, raw.hardness)?;
            validate_rgb("base_color", &raw.id, raw.base_color)?;
            validate_rgb("secondary_color", &raw.id, raw.secondary_color)?;
            validate_roughness(&raw.id, raw.roughness)?;
            if !raw.detail_scale.is_finite() || raw.detail_scale <= 0.0 {
                return Err(format!(
                    "自然材质 '{}' detail_scale ({}) 必须为正有限数",
                    raw.id, raw.detail_scale
                ));
            }
            let num_id = u16::try_from(idx + 1).expect("自然材质数量已校验 <= 255");
            let runtime_id = NaturalId(num_id);
            if natural_by_name.insert(raw.id.clone(), runtime_id).is_some() {
                return Err(format!("materials.toml 存在重复自然材质 ID '{}'", raw.id));
            }
            natural_palette.push((num_id, raw.id.clone()));
            naturals.push(NaturalDef {
                runtime_id,
                id: raw.id,
                display_name: raw.display_name,
                hardness: raw.hardness,
                diggable: raw.diggable,
                base_color: raw.base_color,
                secondary_color: raw.secondary_color,
                roughness: raw.roughness,
                detail_scale: raw.detail_scale,
                texture: raw.texture,
            });
        }

        let raw_blocks: RawBlocksFile =
            toml::from_str(blocks_toml).map_err(|e| format!("解析 blocks.toml 失败: {e}"))?;
        if raw_blocks.blocks.len() > MAX_BLOCK_ID {
            return Err(format!(
                "硬方块数量 {} 超过上限 {MAX_BLOCK_ID}",
                raw_blocks.blocks.len()
            ));
        }

        let mut blocks = Vec::with_capacity(raw_blocks.blocks.len() + 1);
        blocks.push(BlockDef::air(BlockId(0)));
        let mut placeable_blocks = Vec::with_capacity(raw_blocks.blocks.len());
        let mut block_by_name = HashMap::with_capacity(raw_blocks.blocks.len());
        let mut block_palette = Vec::with_capacity(raw_blocks.blocks.len());

        for (idx, raw) in raw_blocks.blocks.into_iter().enumerate() {
            validate_non_empty("block.id", &raw.id)?;
            validate_non_empty(
                &format!("block '{}' display_name", raw.id),
                &raw.display_name,
            )?;
            validate_hardness(&raw.id, raw.hardness)?;
            validate_rgb("base_color", &raw.id, raw.base_color)?;
            validate_rgb("edge_color", &raw.id, raw.edge_color)?;
            validate_roughness(&raw.id, raw.roughness)?;

            let num_id = u16::try_from(idx + 1).expect("硬方块数量已校验 <= 65535");
            let runtime_id = BlockId(num_id);
            if block_by_name.insert(raw.id.clone(), runtime_id).is_some() {
                return Err(format!("blocks.toml 存在重复硬方块 ID '{}'", raw.id));
            }
            let def = BlockDef {
                runtime_id,
                id: raw.id.clone(),
                display_name: raw.display_name,
                hardness: raw.hardness,
                base_color: raw.base_color,
                edge_color: raw.edge_color,
                roughness: raw.roughness,
                texture: raw.texture,
            };
            block_palette.push((num_id, raw.id));
            placeable_blocks.push(def.clone());
            blocks.push(def);
        }

        Ok(Self {
            pack,
            naturals,
            blocks,
            placeable_blocks,
            natural_by_name,
            block_by_name,
            natural_palette,
            block_palette,
        })
    }

    #[must_use]
    pub fn pack(&self) -> &PackMeta {
        &self.pack
    }

    /// O(1) 下标查询自然材质定义（`0` 或越界返回 `None`）。
    #[inline]
    #[must_use]
    pub fn natural(&self, id: NaturalId) -> Option<&NaturalDef> {
        self.naturals
            .get(usize::from(id.0))
            .filter(|def| def.is_active())
    }

    /// O(1) 下标查询硬方块定义（`0` 或越界返回 `None`）。
    #[inline]
    #[must_use]
    pub fn block(&self, id: BlockId) -> Option<&BlockDef> {
        self.blocks
            .get(usize::from(id.0))
            .filter(|def| def.is_active())
    }

    /// 返回按运行时 `NaturalId` 索引对齐的扁平数组（下标 `0` 为空气/保留槽）。
    #[must_use]
    pub fn naturals(&self) -> &[NaturalDef] {
        &self.naturals
    }

    /// 返回按运行时 `BlockId` 索引对齐的扁平数组（下标 `0` 为空气/保留槽）。
    #[must_use]
    pub fn blocks(&self) -> &[BlockDef] {
        &self.blocks
    }

    /// 返回所有可放置硬方块定义切片（供建造选块与 HUD 数据驱动使用）。
    #[must_use]
    pub fn placeable_blocks(&self) -> &[BlockDef] {
        &self.placeable_blocks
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

    /// 绑定已有世界的存档 ID 调色板：优先保留 `world.meta` 中旧槽位对应关系，再将新内容包条目追加到后续空闲槽位。
    pub fn bind_world_palette(
        &self,
        saved_naturals: &[(u16, String)],
        saved_blocks: &[(u16, String)],
    ) -> Result<Self, String> {
        let active_naturals: Vec<&NaturalDef> =
            self.naturals.iter().filter(|d| d.is_active()).collect();
        let BoundSlots {
            flat: naturals,
            by_name: nat_map,
            palette: natural_palette,
            ..
        } = bind_slots(
            "自然材质",
            MAX_NATURAL_ID,
            saved_naturals,
            &active_naturals,
            |d| d.id.as_str(),
            |d, id| {
                let mut cloned = (*d).clone();
                cloned.runtime_id = NaturalId(id);
                cloned
            },
            |id| NaturalDef::air(NaturalId(id)),
        )?;
        let natural_by_name = nat_map
            .into_iter()
            .map(|(k, v)| (k, NaturalId(v)))
            .collect();

        let active_blocks: Vec<&BlockDef> = self.placeable_blocks.iter().collect();
        let BoundSlots {
            flat: blocks,
            active: placeable_blocks,
            by_name: blk_map,
            palette: block_palette,
        } = bind_slots(
            "硬方块",
            MAX_BLOCK_ID,
            saved_blocks,
            &active_blocks,
            |d| d.id.as_str(),
            |d, id| {
                let mut cloned = (*d).clone();
                cloned.runtime_id = BlockId(id);
                cloned
            },
            |id| BlockDef::air(BlockId(id)),
        )?;
        let block_by_name = blk_map.into_iter().map(|(k, v)| (k, BlockId(v))).collect();

        Ok(Self {
            pack: self.pack.clone(),
            naturals,
            blocks,
            placeable_blocks,
            natural_by_name,
            block_by_name,
            natural_palette,
            block_palette,
        })
    }
}

struct BoundSlots<T> {
    flat: Vec<T>,
    active: Vec<T>,
    by_name: HashMap<String, u16>,
    palette: Vec<(u16, String)>,
}

fn bind_slots<T: Clone>(
    kind: &str,
    max_id: usize,
    saved: &[(u16, String)],
    current_defs: &[&T],
    get_name: impl Fn(&T) -> &str,
    clone_with_id: impl Fn(&T, u16) -> T,
    empty_slot: impl Fn(u16) -> T,
) -> Result<BoundSlots<T>, String> {
    let mut used_ids = HashSet::with_capacity(saved.len());
    let mut seen_saved_names = HashSet::with_capacity(saved.len());
    let mut max_assigned = 0_u16;

    for (id, name) in saved {
        if *id == 0 || usize::from(*id) > max_id {
            return Err(format!(
                "world.meta 中{kind}调色板 ID {} 超出合法范围 1..={max_id}",
                id
            ));
        }
        if name.trim().is_empty() {
            return Err(format!("world.meta 中{kind}调色板 ID {id} 名称为空"));
        }
        if !used_ids.insert(*id) {
            return Err(format!("world.meta 中{kind}调色板存在重复槽位 ID {id}"));
        }
        if !seen_saved_names.insert(name.as_str()) {
            return Err(format!("world.meta 中{kind}调色板存在重复名称 '{name}'"));
        }
        max_assigned = max_assigned.max(*id);
    }

    let current_by_name: HashMap<&str, &T> =
        current_defs.iter().map(|&d| (get_name(d), d)).collect();

    let mut assigned_by_name: HashMap<String, u16> = HashMap::with_capacity(current_defs.len());
    let mut palette: Vec<(u16, String)> = Vec::with_capacity(saved.len() + current_defs.len());
    let mut active_items: Vec<(u16, T)> = Vec::with_capacity(current_defs.len());

    for (saved_id, saved_name) in saved {
        palette.push((*saved_id, saved_name.clone()));
        if let Some(&def) = current_by_name.get(saved_name.as_str()) {
            assigned_by_name.insert(saved_name.clone(), *saved_id);
            active_items.push((*saved_id, clone_with_id(def, *saved_id)));
        }
    }

    for &def in current_defs {
        let name = get_name(def);
        if assigned_by_name.contains_key(name) {
            continue;
        }
        let next = usize::from(max_assigned) + 1;
        if next > max_id {
            return Err(format!(
                "绑定世界调色板后{kind}数量超过上限 {max_id}（当前需要槽位 {next}）"
            ));
        }
        let next_u16 = next as u16;
        max_assigned = next_u16;
        assigned_by_name.insert(name.to_owned(), next_u16);
        palette.push((next_u16, name.to_owned()));
        active_items.push((next_u16, clone_with_id(def, next_u16)));
    }

    active_items.sort_unstable_by_key(|(id, _)| *id);
    palette.sort_unstable_by_key(|(id, _)| *id);

    let mut flat: Vec<T> = (0..=usize::from(max_assigned))
        .map(|slot| empty_slot(slot as u16))
        .collect();
    let mut active_list = Vec::with_capacity(active_items.len());
    for (id, item) in active_items {
        flat[usize::from(id)] = item.clone();
        active_list.push(item);
    }

    Ok(BoundSlots {
        flat,
        active: active_list,
        by_name: assigned_by_name,
        palette,
    })
}

fn validate_non_empty(label: &str, value: &str) -> Result<(), String> {
    if value.trim().is_empty() {
        return Err(format!("{label} 不能为空"));
    }
    Ok(())
}

fn validate_hardness(id: &str, hardness: f32) -> Result<(), String> {
    if !hardness.is_finite() || hardness < 0.0 {
        return Err(format!("'{id}' hardness ({hardness}) 必须为非负有限数"));
    }
    Ok(())
}

fn validate_roughness(id: &str, roughness: f32) -> Result<(), String> {
    if !roughness.is_finite() || !(0.04..=1.0).contains(&roughness) {
        return Err(format!(
            "'{id}' roughness ({roughness}) 必须在 0.04..=1.0 之间"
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
            "'{id}' {field} ({rgb:?}) 每个颜色分量必须在 0.0..=1.0 之间"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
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
        assert_eq!(disk.naturals().len(), 5);
        assert_eq!(disk.blocks().len(), 4);
        assert_eq!(disk.placeable_blocks().len(), 3);

        assert_eq!(disk.natural_id_by_name("core:grass"), Some(NaturalId(1)));
        assert_eq!(disk.natural_id_by_name("core:soil"), Some(NaturalId(2)));
        assert_eq!(disk.natural_id_by_name("core:rock"), Some(NaturalId(3)));
        assert_eq!(disk.natural_id_by_name("core:sand"), Some(NaturalId(4)));

        assert_eq!(disk.block_id_by_name("core:brick"), Some(BlockId(1)));
        assert_eq!(disk.block_id_by_name("core:stone"), Some(BlockId(2)));
        assert_eq!(disk.block_id_by_name("core:wood"), Some(BlockId(3)));

        assert!(disk.natural(NaturalId(0)).is_none());
        assert!(disk.block(BlockId(0)).is_none());
        assert_eq!(disk.natural(NaturalId(3)).unwrap().id, "core:rock");
        assert_eq!(disk.block(BlockId(2)).unwrap().display_name, "Stone");
        assert_eq!(disk.naturals(), builtin.naturals());
        assert_eq!(disk.blocks(), builtin.blocks());
    }

    #[test]
    fn rejects_invalid_toml_duplicate_ids_and_out_of_range_values() {
        let pack = BUILTIN_PACK_TOML;
        let mats = BUILTIN_MATERIALS_TOML;
        let blocks = BUILTIN_BLOCKS_TOML;

        // 1. 非法 TOML 语法
        assert!(ContentRegistry::from_toml_strs("not = [valid", mats, blocks).is_err());

        // 2. 重复字符串 ID
        let dup_blocks = format!("{blocks}\n{blocks}");
        assert!(ContentRegistry::from_toml_strs(pack, mats, &dup_blocks).is_err());

        let dup_mats = format!("{mats}\n{mats}");
        assert!(ContentRegistry::from_toml_strs(pack, &dup_mats, blocks).is_err());

        // 3. 空 ID
        let empty_id_block = blocks.replace("core:brick", "   ");
        assert!(ContentRegistry::from_toml_strs(pack, mats, &empty_id_block).is_err());

        // 4. 颜色越界 (> 1.0 或 < 0.0)
        let bad_color = mats.replace(
            "base_color = [0.23, 0.40, 0.13]",
            "base_color = [1.2, 0.4, 0.1]",
        );
        assert!(ContentRegistry::from_toml_strs(pack, &bad_color, blocks).is_err());

        let neg_color = blocks.replace(
            "edge_color = [0.62, 0.57, 0.50]",
            "edge_color = [-0.1, 0.5, 0.5]",
        );
        assert!(ContentRegistry::from_toml_strs(pack, mats, &neg_color).is_err());

        // 5. roughness 越界 (< 0.04 或 > 1.0)
        let bad_rough_lo = blocks.replace("roughness = 0.84", "roughness = 0.02");
        assert!(ContentRegistry::from_toml_strs(pack, mats, &bad_rough_lo).is_err());
        let bad_rough_hi = mats.replace("roughness = 0.86", "roughness = 1.05");
        assert!(ContentRegistry::from_toml_strs(pack, &bad_rough_hi, blocks).is_err());

        // 6. hardness < 0
        let bad_hardness = blocks.replace("hardness = 2.0", "hardness = -1.0");
        assert!(ContentRegistry::from_toml_strs(pack, mats, &bad_hardness).is_err());

        // 7. 超过 255 种自然材质
        let mut too_many_mats = String::new();
        for i in 0..256 {
            too_many_mats.push_str(&format!(
                "[[materials]]\nid = \"test:mat_{i}\"\ndisplay_name = \"M{i}\"\nhardness = 1.0\ndiggable = true\nbase_color = [0.5, 0.5, 0.5]\nsecondary_color = [0.4, 0.4, 0.4]\nroughness = 0.8\ndetail_scale = 1.0\n"
            ));
        }
        assert!(ContentRegistry::from_toml_strs(pack, &too_many_mats, blocks).is_err());
    }

    #[test]
    fn bind_world_palette_preserves_legacy_slots_across_reordering_and_extensions() {
        let dir = TempPackDir::new("reordered");
        fs::write(dir.path.join("pack.toml"), BUILTIN_PACK_TOML).unwrap();
        fs::write(dir.path.join("materials.toml"), BUILTIN_MATERIALS_TOML).unwrap();
        let reordered_blocks = r#"
[[blocks]]
id = "core:wood"
display_name = "Wood"
hardness = 1.5
base_color = [0.44, 0.26, 0.12]
edge_color = [0.20, 0.11, 0.04]
roughness = 0.74

[[blocks]]
id = "core:copper"
display_name = "Copper"
hardness = 2.5
base_color = [0.76, 0.42, 0.22]
edge_color = [0.35, 0.18, 0.09]
roughness = 0.45

[[blocks]]
id = "core:stone"
display_name = "Stone"
hardness = 3.0
base_color = [0.40, 0.43, 0.47]
edge_color = [0.20, 0.22, 0.26]
roughness = 0.78

[[blocks]]
id = "core:brick"
display_name = "Brick"
hardness = 2.0
base_color = [0.47, 0.15, 0.08]
edge_color = [0.62, 0.57, 0.50]
roughness = 0.84
"#;
        fs::write(dir.path.join("blocks.toml"), reordered_blocks).unwrap();

        let reloaded = ContentRegistry::load_from_dir(&dir.path).expect("加载重排扩展包");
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

        // 旧条目必须保持原始存档槽位不变，新增的 core:copper 分配到槽位 4。
        assert_eq!(bound.block_id_by_name("core:brick"), Some(BlockId(1)));
        assert_eq!(bound.block_id_by_name("core:stone"), Some(BlockId(2)));
        assert_eq!(bound.block_id_by_name("core:wood"), Some(BlockId(3)));
        assert_eq!(bound.block_id_by_name("core:copper"), Some(BlockId(4)));

        assert_eq!(bound.block(BlockId(1)).unwrap().id, "core:brick");
        assert_eq!(bound.block(BlockId(3)).unwrap().id, "core:wood");
        assert_eq!(bound.block(BlockId(4)).unwrap().id, "core:copper");
        assert_eq!(bound.placeable_blocks().len(), 4);
        assert_eq!(
            bound.block_palette(),
            &[
                (1, "core:brick".to_owned()),
                (2, "core:stone".to_owned()),
                (3, "core:wood".to_owned()),
                (4, "core:copper".to_owned()),
            ]
        );
    }
}
