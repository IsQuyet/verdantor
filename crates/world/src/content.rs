use std::{
    collections::{HashMap, HashSet},
    fs,
    path::{Component, Path, PathBuf},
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

static BUILTIN_CORE: OnceLock<ContentRegistry> = OnceLock::new();

/// 官方/扩展内容包元信息（对应 `pack.toml`）。
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackMeta {
    pub id: String,
    pub name: String,
    pub version: String,
}

/// 统一物质可表现的体素形态。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize)]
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

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawMaterialsFile {
    #[serde(default)]
    materials: Vec<RawMaterial>,
}

const fn default_diggable() -> bool {
    true
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawMaterial {
    id: String,
    display_name: String,
    forms: Vec<MaterialForm>,
    hardness: f32,
    #[serde(default = "default_diggable")]
    diggable: bool,
    base_color: [f32; 3],
    roughness: f32,
    uv_scale: f32,
    #[serde(default)]
    albedo: String,
    #[serde(default)]
    normal: String,
    #[serde(default)]
    roughness_map: String,
    #[serde(default)]
    ao_map: String,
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
    placeable_blocks: Vec<MaterialDef>,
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
            Self::from_toml_strs(BUILTIN_PACK_TOML, BUILTIN_MATERIALS_TOML)
                .expect("内置官方 packs/core 内容包必须合法")
        })
    }

    /// 从磁盘内容包目录加载并校验 `pack.toml` 与唯一 `materials.toml`。
    pub fn load_from_dir(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref();
        let read = |name: &str| -> Result<String, String> {
            let path = dir.join(name);
            fs::read_to_string(&path)
                .map_err(|e| format!("读取内容包文件 '{}' 失败: {e}", path.display()))
        };
        let pack_toml = read("pack.toml")?;
        let materials_toml = read("materials.toml")?;
        let mut reg = Self::from_toml_strs(&pack_toml, &materials_toml)?;
        reg.pack_dir = Some(dir.to_path_buf());
        Ok(reg)
    }

    /// 从 `pack.toml` 与 `materials.toml` 文本解析并校验烘焙统一物质注册表。
    pub fn from_toml_strs(pack_toml: &str, materials_toml: &str) -> Result<Self, String> {
        let pack: PackMeta =
            toml::from_str(pack_toml).map_err(|e| format!("解析 pack.toml 失败: {e}"))?;
        validate_non_empty("pack.id", &pack.id)?;
        validate_non_empty("pack.name", &pack.name)?;
        validate_non_empty("pack.version", &pack.version)?;

        let raw_mats: RawMaterialsFile =
            toml::from_str(materials_toml).map_err(|e| format!("解析 materials.toml 失败: {e}"))?;
        if raw_mats.materials.len() > MAX_BLOCK_ID {
            return Err(format!(
                "物质总数 {} 超过上限 {MAX_BLOCK_ID}",
                raw_mats.materials.len()
            ));
        }

        let mut materials = Vec::with_capacity(raw_mats.materials.len() + 1);
        materials.push(MaterialDef::air());
        let mut material_by_name = HashMap::with_capacity(raw_mats.materials.len());

        let mut natural_to_slot = vec![0_u16];
        let mut natural_by_name = HashMap::new();
        let mut natural_palette = Vec::new();

        for (idx, raw) in raw_mats.materials.into_iter().enumerate() {
            validate_non_empty("material.id", &raw.id)?;
            validate_non_empty(
                &format!("material '{}' display_name", raw.id),
                &raw.display_name,
            )?;
            let (has_natural, has_block) = parse_forms(&raw.id, &raw.forms)?;
            validate_hardness(&raw.id, raw.hardness)?;
            validate_rgb("base_color", &raw.id, raw.base_color)?;
            validate_roughness(&raw.id, raw.roughness)?;
            validate_uv_scale(&raw.id, raw.uv_scale)?;
            validate_rel_texture_path(&raw.id, "albedo", &raw.albedo)?;
            validate_rel_texture_path(&raw.id, "normal", &raw.normal)?;
            validate_rel_texture_path(&raw.id, "roughness_map", &raw.roughness_map)?;
            validate_rel_texture_path(&raw.id, "ao_map", &raw.ao_map)?;

            let slot = u16::try_from(idx + 1).expect("物质数量已校验 <= u16::MAX");
            if material_by_name.insert(raw.id.clone(), slot).is_some() {
                return Err(format!("materials.toml 存在重复物质 ID '{}'", raw.id));
            }

            let natural_id = if has_natural {
                let next_nat = natural_palette.len() + 1;
                if next_nat > MAX_NATURAL_ID {
                    return Err(format!(
                        "自然形态物质数量 {} 超过上限 {MAX_NATURAL_ID}",
                        next_nat
                    ));
                }
                let nat_u16 = next_nat as u16;
                let nat_id = NaturalId(nat_u16);
                natural_by_name.insert(raw.id.clone(), nat_id);
                natural_palette.push((nat_u16, raw.id.clone()));
                natural_to_slot.push(slot);
                Some(nat_id)
            } else {
                None
            };

            materials.push(MaterialDef {
                slot,
                id: raw.id,
                display_name: raw.display_name,
                has_natural,
                has_block,
                natural_id,
                block_id: None,
                hardness: raw.hardness,
                diggable: raw.diggable,
                base_color: raw.base_color,
                roughness: raw.roughness,
                uv_scale: raw.uv_scale,
                albedo: raw.albedo,
                normal: raw.normal,
                roughness_map: raw.roughness_map,
                ao_map: raw.ao_map,
            });
        }

        // 先按声明顺序分配纯硬方块槽位，再分配双形态物质的硬方块槽位，
        // 确保 `core:brick=1, core:stone=2, core:wood=3, core:rock=4` 与旧无调色板存档完全兼容。
        let mut block_slots: Vec<u16> = materials
            .iter()
            .filter(|m| m.is_active() && m.has_block && !m.has_natural)
            .map(|m| m.slot)
            .collect();
        block_slots.extend(
            materials
                .iter()
                .filter(|m| m.is_active() && m.has_block && m.has_natural)
                .map(|m| m.slot),
        );
        if block_slots.len() > MAX_BLOCK_ID {
            return Err(format!(
                "硬方块形态物质数量 {} 超过上限 {MAX_BLOCK_ID}",
                block_slots.len()
            ));
        }

        let mut block_to_slot = Vec::with_capacity(block_slots.len() + 1);
        block_to_slot.push(0);
        let mut placeable_blocks = Vec::with_capacity(block_slots.len());
        let mut block_by_name = HashMap::with_capacity(block_slots.len());
        let mut block_palette = Vec::with_capacity(block_slots.len());

        for (idx, slot) in block_slots.into_iter().enumerate() {
            let num_id = u16::try_from(idx + 1).expect("硬方块数量已校验 <= 65535");
            let blk_id = BlockId(num_id);
            let mat = &mut materials[usize::from(slot)];
            mat.block_id = Some(blk_id);
            block_to_slot.push(slot);
            block_by_name.insert(mat.id.clone(), blk_id);
            block_palette.push((num_id, mat.id.clone()));
            placeable_blocks.push(mat.clone());
        }

        Ok(Self {
            pack,
            pack_dir: None,
            materials,
            material_by_name,
            natural_to_slot,
            block_to_slot,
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
        } = bind_slots("自然材质", MAX_NATURAL_ID, saved_naturals, &active_naturals)?;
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
        } = bind_slots("硬方块", MAX_BLOCK_ID, saved_blocks, &active_blocks)?;
        let block_by_name: HashMap<String, BlockId> = blk_map
            .iter()
            .map(|(k, &v)| (k.clone(), BlockId(v)))
            .collect();

        let mut materials = self.materials.clone();
        let mut natural_to_slot = vec![0_u16; usize::from(max_nat_id) + 1];
        let mut block_to_slot = vec![0_u16; usize::from(max_blk_id) + 1];

        for mat in &mut materials {
            if !mat.is_active() {
                continue;
            }
            mat.natural_id = nat_map.get(&mat.id).copied().map(|id| {
                natural_to_slot[usize::from(id)] = mat.slot;
                NaturalId(id)
            });
            mat.block_id = blk_map.get(&mat.id).copied().map(|id| {
                block_to_slot[usize::from(id)] = mat.slot;
                BlockId(id)
            });
        }

        let placeable_blocks = bound_block_order
            .into_iter()
            .map(|slot| materials[usize::from(slot)].clone())
            .collect();

        Ok(Self {
            pack: self.pack.clone(),
            pack_dir: self.pack_dir.clone(),
            materials,
            material_by_name: self.material_by_name.clone(),
            natural_to_slot,
            block_to_slot,
            placeable_blocks,
            natural_by_name,
            block_by_name,
            natural_palette,
            block_palette,
        })
    }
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
                "绑定世界调色板后{kind}数量超过上限 {max_id}（当前需要槽位 {next}）"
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
        return Err(format!("物质 '{id}' forms 不能为空"));
    }
    let mut has_natural = false;
    let mut has_block = false;
    for &form in forms {
        match form {
            MaterialForm::Natural => {
                if has_natural {
                    return Err(format!("物质 '{id}' forms 存在重复项 'natural'"));
                }
                has_natural = true;
            }
            MaterialForm::Block => {
                if has_block {
                    return Err(format!("物质 '{id}' forms 存在重复项 'block'"));
                }
                has_block = true;
            }
        }
    }
    Ok((has_natural, has_block))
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

fn validate_uv_scale(id: &str, uv_scale: f32) -> Result<(), String> {
    if !uv_scale.is_finite() || uv_scale <= 0.0 {
        return Err(format!("'{id}' uv_scale ({uv_scale}) 必须为正有限数"));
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
            "'{id}' {field} ('{rel}') 必须为内容包内的安全相对路径"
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

        // 0 = Air + 7 unified materials
        assert_eq!(disk.materials().len(), 8);
        assert!(disk.material(0).is_none());
        assert_eq!(disk.placeable_blocks().len(), 4);

        assert_eq!(disk.natural_id_by_name("core:grass"), Some(NaturalId(1)));
        assert_eq!(disk.natural_id_by_name("core:soil"), Some(NaturalId(2)));
        assert_eq!(disk.natural_id_by_name("core:rock"), Some(NaturalId(3)));
        assert_eq!(disk.natural_id_by_name("core:sand"), Some(NaturalId(4)));

        assert_eq!(disk.block_id_by_name("core:brick"), Some(BlockId(1)));
        assert_eq!(disk.block_id_by_name("core:stone"), Some(BlockId(2)));
        assert_eq!(disk.block_id_by_name("core:wood"), Some(BlockId(3)));
        assert_eq!(disk.block_id_by_name("core:rock"), Some(BlockId(4)));

        assert!(disk.natural(NaturalId(0)).is_none());
        assert!(disk.block(BlockId(0)).is_none());
        assert_eq!(disk.block(BlockId(2)).unwrap().display_name, "Stone");
        assert_eq!(disk.materials(), builtin.materials());
        assert_eq!(disk.placeable_blocks(), builtin.placeable_blocks());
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

        let dup_forms = mats.replace(
            "forms = [\"natural\"]",
            "forms = [\"natural\", \"natural\"]",
        );
        assert!(ContentRegistry::from_toml_strs(pack, &dup_forms).is_err());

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
    fn bind_world_palette_preserves_legacy_slots_across_reordering_and_extensions() {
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

        // 旧条目必须保持原始存档槽位不变，新增的 core:copper 与双形态 core:rock 分配到后续空闲槽位。
        assert_eq!(bound.block_id_by_name("core:brick"), Some(BlockId(1)));
        assert_eq!(bound.block_id_by_name("core:stone"), Some(BlockId(2)));
        assert_eq!(bound.block_id_by_name("core:wood"), Some(BlockId(3)));
        assert_eq!(bound.block_id_by_name("core:copper"), Some(BlockId(4)));
        assert_eq!(bound.block_id_by_name("core:rock"), Some(BlockId(5)));

        assert_eq!(bound.block(BlockId(1)).unwrap().id, "core:brick");
        assert_eq!(bound.block(BlockId(3)).unwrap().id, "core:wood");
        assert_eq!(bound.block(BlockId(4)).unwrap().id, "core:copper");
        assert_eq!(bound.block(BlockId(5)).unwrap().id, "core:rock");
        assert!(std::ptr::eq(
            bound.natural(NaturalId(3)).unwrap(),
            bound.block(BlockId(5)).unwrap()
        ));
        assert_eq!(bound.placeable_blocks().len(), 5);
        assert_eq!(
            bound.block_palette(),
            &[
                (1, "core:brick".to_owned()),
                (2, "core:stone".to_owned()),
                (3, "core:wood".to_owned()),
                (4, "core:copper".to_owned()),
                (5, "core:rock".to_owned()),
            ]
        );
    }
}
