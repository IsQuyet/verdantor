use std::collections::HashSet;

use content::{ContentRegistry, ItemDef, RecipeDef};
use serde::{Deserialize, Serialize};

use crate::placement::QuickAccessBar;

/// 默认空间背包列数（横向格数）。
pub const DEFAULT_INVENTORY_WIDTH: u8 = 10;
/// 默认空间背包行数（纵向格数）。
pub const DEFAULT_INVENTORY_HEIGHT: u8 = 8;

const MAX_PERSISTED_DIM: u8 = 32;

/// 单世界游玩模式（持久化至 `world.redb` 的 `player_state` 表，切换回 `Survival` 保留原 10×8 背包）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlayMode {
    #[default]
    Survival,
    Creative,
}

/// 10×8 空间背包中的单个占用实例（`instance_id` 单调递增，供 M6.3b Dock 直接引用）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ItemInstance {
    pub instance_id: u64,
    pub item_id: String,
    pub count: u32,
    pub x: u8,
    pub y: u8,
    pub rotated: bool,
}

/// 背包拖拽移动/旋转/合并操作的原子结果。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoveOutcome {
    Moved,
    Merged {
        target_id: u64,
        moved_count: u32,
        remainder: u32,
    },
    Rejected,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MoveResolution {
    Move,
    Merge {
        target_idx: usize,
        moved_count: u32,
        remainder: u32,
    },
    Reject,
}

/// 二维网格空间背包内核（严格保证不越界、不重叠、不凭空复制或丢失）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpatialInventory {
    width: u8,
    height: u8,
    next_instance_id: u64,
    instances: Vec<ItemInstance>,
}

impl Default for SpatialInventory {
    fn default() -> Self {
        Self::new(DEFAULT_INVENTORY_WIDTH, DEFAULT_INVENTORY_HEIGHT)
    }
}

impl SpatialInventory {
    /// 构造指定宽高（至少 `1×1`）的空空间背包。
    #[must_use]
    pub fn new(width: u8, height: u8) -> Self {
        Self {
            width: width.max(1),
            height: height.max(1),
            next_instance_id: 1,
            instances: Vec::new(),
        }
    }

    #[inline]
    #[must_use]
    pub const fn width(&self) -> u8 {
        self.width
    }

    #[inline]
    #[must_use]
    pub const fn height(&self) -> u8 {
        self.height
    }

    #[inline]
    #[must_use]
    pub const fn next_instance_id(&self) -> u64 {
        self.next_instance_id
    }

    #[inline]
    #[must_use]
    pub fn instances(&self) -> &[ItemInstance] {
        &self.instances
    }

    #[must_use]
    pub fn instance(&self, instance_id: u64) -> Option<&ItemInstance> {
        self.instances.iter().find(|i| i.instance_id == instance_id)
    }

    /// 网格总格数（`width × height`）。
    #[inline]
    #[must_use]
    pub fn total_cells(&self) -> usize {
        usize::from(self.width) * usize::from(self.height)
    }

    /// 返回物品实例考虑 `rotated` 后的实际占用尺寸 `(w, h)`。
    #[must_use]
    pub fn effective_size(
        &self,
        inst: &ItemInstance,
        content: &ContentRegistry,
    ) -> Option<(u8, u8)> {
        content
            .item_by_id(&inst.item_id)
            .map(|def| rotated_dims(def, inst.rotated))
    }

    /// 返回当前背包已占用的总格数。
    #[must_use]
    pub fn occupied_cells(&self, content: &ContentRegistry) -> usize {
        self.instances
            .iter()
            .map(|inst| {
                let (w, h) = self.effective_size(inst, content).unwrap_or((1, 1));
                usize::from(w) * usize::from(h)
            })
            .sum()
    }

    /// 查询网格坐标 `(x, y)` 当前所属物品的 `instance_id`。
    #[must_use]
    pub fn instance_at(&self, x: u8, y: u8, content: &ContentRegistry) -> Option<u64> {
        if x >= self.width || y >= self.height {
            return None;
        }
        self.instances
            .iter()
            .find(|inst| {
                let (w, h) = self.effective_size(inst, content).unwrap_or((1, 1));
                rect_contains(inst.x, inst.y, w, h, x, y)
            })
            .map(|inst| inst.instance_id)
    }

    /// 校验矩形 `(x, y, w, h)` 是否完全在背包边界内且不与其它实例重叠。
    #[must_use]
    pub fn can_place_rect(
        &self,
        x: u8,
        y: u8,
        w: u8,
        h: u8,
        ignore_instance_id: Option<u64>,
        content: &ContentRegistry,
    ) -> bool {
        if !rect_in_bounds(self.width, self.height, x, y, w, h) {
            return false;
        }
        for inst in &self.instances {
            if Some(inst.instance_id) == ignore_instance_id {
                continue;
            }
            let (iw, ih) = self.effective_size(inst, content).unwrap_or((1, 1));
            if rects_overlap([x, y, w, h], [inst.x, inst.y, iw, ih]) {
                return false;
            }
        }
        true
    }

    /// 只读判定将 `instance_id` 以 `rotated` 朝向放到 `(target_x, target_y)` 是否可移动或合并。
    #[must_use]
    pub fn can_move_or_merge(
        &self,
        instance_id: u64,
        target_x: u8,
        target_y: u8,
        rotated: bool,
        content: &ContentRegistry,
    ) -> bool {
        !matches!(
            self.resolve_move(instance_id, target_x, target_y, rotated, content),
            MoveResolution::Reject
        )
    }

    /// 向背包加入指定数量统一物品，返回未装下的余量（先填同类未满堆叠，再优先原朝向找空位，放不下试旋转 90°）。
    pub fn add_item(&mut self, item_id: &str, count: u32, content: &ContentRegistry) -> u32 {
        let Some(def) = content.item_by_id(item_id) else {
            return count;
        };
        if count == 0 {
            return 0;
        }
        let mut remaining = count;

        for inst in &mut self.instances {
            if inst.item_id == item_id && inst.count < def.stack_limit {
                let space = def.stack_limit - inst.count;
                let add = remaining.min(space);
                inst.count += add;
                remaining -= add;
                if remaining == 0 {
                    return 0;
                }
            }
        }

        while remaining > 0 {
            let Some((x, y, rotated)) =
                self.find_free_slot(def.grid_size[0], def.grid_size[1], content)
            else {
                break;
            };
            let stack_count = remaining.min(def.stack_limit);
            let instance_id = self.alloc_instance_id();
            self.instances.push(ItemInstance {
                instance_id,
                item_id: item_id.to_owned(),
                count: stack_count,
                x,
                y,
                rotated,
            });
            remaining -= stack_count;
        }

        remaining
    }

    /// 移动/旋转实例至 `(target_x, target_y)`，或在恰好只重叠 1 个同类未满堆叠时合并（其余情况拒绝并保持原状态不变）。
    pub fn move_or_merge(
        &mut self,
        instance_id: u64,
        target_x: u8,
        target_y: u8,
        rotated: bool,
        content: &ContentRegistry,
    ) -> MoveOutcome {
        let Some(src_idx) = self
            .instances
            .iter()
            .position(|i| i.instance_id == instance_id)
        else {
            return MoveOutcome::Rejected;
        };
        match self.resolve_move(instance_id, target_x, target_y, rotated, content) {
            MoveResolution::Move => {
                let inst = &mut self.instances[src_idx];
                inst.x = target_x;
                inst.y = target_y;
                inst.rotated = rotated;
                MoveOutcome::Moved
            }
            MoveResolution::Merge {
                target_idx,
                moved_count,
                remainder,
            } => {
                let target_id = self.instances[target_idx].instance_id;
                self.instances[target_idx].count += moved_count;
                if remainder == 0 {
                    self.instances.remove(src_idx);
                } else {
                    self.instances[src_idx].count = remainder;
                }
                MoveOutcome::Merged {
                    target_id,
                    moved_count,
                    remainder,
                }
            }
            MoveResolution::Reject => MoveOutcome::Rejected,
        }
    }

    /// 从指定堆叠拆出 `split_count` 个物品到首个可用空位，返回新 `instance_id`；满包或数量不合法时拒绝不丢物。
    pub fn split_stack(
        &mut self,
        instance_id: u64,
        split_count: u32,
        content: &ContentRegistry,
    ) -> Option<u64> {
        let src_idx = self
            .instances
            .iter()
            .position(|i| i.instance_id == instance_id)?;
        let src_count = self.instances[src_idx].count;
        if split_count == 0 || split_count >= src_count {
            return None;
        }
        let item_id = self.instances[src_idx].item_id.clone();
        let def = content.item_by_id(&item_id)?;
        let (x, y, rotated) = self.find_free_slot(def.grid_size[0], def.grid_size[1], content)?;

        self.instances[src_idx].count = src_count - split_count;
        let new_id = self.alloc_instance_id();
        self.instances.push(ItemInstance {
            instance_id: new_id,
            item_id,
            count: split_count,
            x,
            y,
            rotated,
        });
        Some(new_id)
    }

    /// 移除并返回指定 `instance_id` 实例（用于丢弃或外部转移）。
    pub fn remove_instance(&mut self, instance_id: u64) -> Option<ItemInstance> {
        let idx = self
            .instances
            .iter()
            .position(|i| i.instance_id == instance_id)?;
        Some(self.instances.remove(idx))
    }

    /// 跨堆叠汇总背包内指定统一物品的总数量。
    #[must_use]
    pub fn total_count(&self, item_id: &str) -> u32 {
        self.instances
            .iter()
            .filter(|i| i.item_id == item_id)
            .fold(0_u32, |acc, i| acc.saturating_add(i.count))
    }

    /// 跨堆叠原子扣减指定数量物品（不足返回 `false` 且零修改；归零实例立即移除以释放空间）。
    pub fn consume_item(&mut self, item_id: &str, amount: u32) -> bool {
        if amount == 0 {
            return true;
        }
        if self.total_count(item_id) < amount {
            return false;
        }

        // 优先扣减较小堆叠以尽早释放空位，数量相同时按实例 ID 稳定排序。
        let mut candidates: Vec<(u32, u64, usize)> = self
            .instances
            .iter()
            .enumerate()
            .filter(|(_, i)| i.item_id == item_id)
            .map(|(idx, i)| (i.count, i.instance_id, idx))
            .collect();
        candidates.sort_unstable();

        let mut remaining = amount;
        for (_, _, idx) in candidates {
            let inst = &mut self.instances[idx];
            let take = remaining.min(inst.count);
            inst.count -= take;
            remaining -= take;
            if remaining == 0 {
                break;
            }
        }
        self.instances.retain(|i| i.count > 0);
        true
    }

    /// 判定当前背包是否足以完成该配方加工（原子干跑：允许消耗原料腾出的格子用于存放产出）。
    #[must_use]
    pub fn can_craft(&self, recipe: &RecipeDef, content: &ContentRegistry) -> bool {
        self.try_craft_inner(recipe, content).is_some()
    }

    /// 执行原子合成：成功则扣减原料并放入产出返回 `true`；原料不足或满包放不下则返回 `false` 且绝不吞料。
    pub fn craft(&mut self, recipe: &RecipeDef, content: &ContentRegistry) -> bool {
        let Some(next) = self.try_craft_inner(recipe, content) else {
            return false;
        };
        *self = next;
        true
    }

    /// 返回当前背包内工具提供的最佳挖掘速度倍率（无工具时返回 `1.0`）。
    #[must_use]
    pub fn best_mining_speed(&self, content: &ContentRegistry) -> f32 {
        self.instances
            .iter()
            .filter_map(|inst| content.item_by_id(&inst.item_id)?.mine)
            .map(|mine| mine.speed_multiplier)
            .fold(1.0_f32, f32::max)
    }

    fn alloc_instance_id(&mut self) -> u64 {
        let id = self.next_instance_id.max(1);
        self.next_instance_id = id + 1;
        id
    }

    fn find_free_slot(&self, w: u8, h: u8, content: &ContentRegistry) -> Option<(u8, u8, bool)> {
        for y in 0..self.height {
            for x in 0..self.width {
                if self.can_place_rect(x, y, w, h, None, content) {
                    return Some((x, y, false));
                }
            }
        }
        if w != h {
            for y in 0..self.height {
                for x in 0..self.width {
                    if self.can_place_rect(x, y, h, w, None, content) {
                        return Some((x, y, true));
                    }
                }
            }
        }
        None
    }

    fn resolve_move(
        &self,
        instance_id: u64,
        target_x: u8,
        target_y: u8,
        rotated: bool,
        content: &ContentRegistry,
    ) -> MoveResolution {
        let Some(src_idx) = self
            .instances
            .iter()
            .position(|i| i.instance_id == instance_id)
        else {
            return MoveResolution::Reject;
        };
        let src = &self.instances[src_idx];
        let Some(def) = content.item_by_id(&src.item_id) else {
            return MoveResolution::Reject;
        };
        let (w, h) = rotated_dims(def, rotated);
        if !rect_in_bounds(self.width, self.height, target_x, target_y, w, h) {
            return MoveResolution::Reject;
        }

        let mut overlap_idx = None;
        for (idx, other) in self.instances.iter().enumerate() {
            if idx == src_idx {
                continue;
            }
            let (ow, oh) = self.effective_size(other, content).unwrap_or((1, 1));
            if rects_overlap([target_x, target_y, w, h], [other.x, other.y, ow, oh]) {
                if overlap_idx.is_some() {
                    return MoveResolution::Reject;
                }
                overlap_idx = Some(idx);
            }
        }

        match overlap_idx {
            None => MoveResolution::Move,
            Some(target_idx) => {
                let target = &self.instances[target_idx];
                if target.item_id == src.item_id && target.count < def.stack_limit {
                    let space = def.stack_limit - target.count;
                    let moved_count = src.count.min(space);
                    let remainder = src.count - moved_count;
                    MoveResolution::Merge {
                        target_idx,
                        moved_count,
                        remainder,
                    }
                } else {
                    MoveResolution::Reject
                }
            }
        }
    }

    fn try_craft_inner(&self, recipe: &RecipeDef, content: &ContentRegistry) -> Option<Self> {
        if recipe.inputs.is_empty()
            || recipe.output_count == 0
            || content.item_by_id(&recipe.output_item).is_none()
        {
            return None;
        }
        let mut trial = self.clone();
        for ing in &recipe.inputs {
            if !trial.consume_item(&ing.item_id, ing.count) {
                return None;
            }
        }
        let leftover = trial.add_item(&recipe.output_item, recipe.output_count, content);
        (leftover == 0).then_some(trial)
    }
}

/// 单个世界绑定的玩家状态（持久化于 `world.redb` 的 `player_state` 表，与地形脏块单笔 ACID 提交）。
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PlayerProfile {
    pub play_mode: PlayMode,
    pub inventory: SpatialInventory,
    pub dock: QuickAccessBar,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPlayerProfile {
    play_mode: PlayMode,
    width: u8,
    height: u8,
    next_instance_id: u64,
    #[serde(default)]
    instances: Vec<ItemInstance>,
    #[serde(default)]
    dock: QuickAccessBar,
}

fn parse_and_validate_raw(text: &str) -> Result<RawPlayerProfile, String> {
    let raw: RawPlayerProfile =
        toml::from_str(text).map_err(|e| format!("Failed to parse player profile: {e}"))?;
    if raw.width == 0
        || raw.height == 0
        || raw.width > MAX_PERSISTED_DIM
        || raw.height > MAX_PERSISTED_DIM
    {
        return Err(format!(
            "Invalid player profile inventory dimensions {}x{}",
            raw.width, raw.height
        ));
    }
    if raw.next_instance_id == 0 {
        return Err("player profile next_instance_id must be non-zero".to_owned());
    }

    let mut seen_ids = HashSet::with_capacity(raw.instances.len());
    for inst in &raw.instances {
        if inst.instance_id == 0 || inst.instance_id >= raw.next_instance_id {
            return Err(format!(
                "player profile instance ID {} out of range 1..{}",
                inst.instance_id, raw.next_instance_id
            ));
        }
        if !seen_ids.insert(inst.instance_id) {
            return Err(format!(
                "Duplicate instance ID {} in player profile",
                inst.instance_id
            ));
        }
        if inst.item_id.trim().is_empty() || inst.count == 0 {
            return Err(format!(
                "player profile instance {} has empty item_id or zero count",
                inst.instance_id
            ));
        }
        if inst.x >= raw.width || inst.y >= raw.height {
            return Err(format!(
                "player profile instance {} ('{}') origin ({}, {}) out of bounds {}x{}",
                inst.instance_id, inst.item_id, inst.x, inst.y, raw.width, raw.height
            ));
        }
    }
    Ok(raw)
}

impl PlayerProfile {
    /// 从 TOML 载荷解析并校验背包坐标、堆叠上限与非重叠不变量。
    pub fn from_toml_str(text: &str, content: &ContentRegistry) -> Result<Self, String> {
        let raw = parse_and_validate_raw(text)?;

        let mut inv = SpatialInventory::new(raw.width, raw.height);
        inv.next_instance_id = raw.next_instance_id;

        for inst in raw.instances {
            let (w, h) = match content.item_by_id(&inst.item_id) {
                Some(def) => {
                    if inst.count > def.stack_limit {
                        return Err(format!(
                            "player profile instance {} ('{}') count {} exceeds limit {}",
                            inst.instance_id, inst.item_id, inst.count, def.stack_limit
                        ));
                    }
                    rotated_dims(def, inst.rotated)
                }
                None => (1, 1),
            };
            if !inv.can_place_rect(inst.x, inst.y, w, h, None, content) {
                return Err(format!(
                    "player profile instance {} ('{}') at ({}, {}) size {}x{} is out of bounds or overlaps",
                    inst.instance_id, inst.item_id, inst.x, inst.y, w, h
                ));
            }
            inv.instances.push(inst);
        }

        Ok(Self {
            play_mode: raw.play_mode,
            inventory: inv,
            dock: raw.dock,
        })
    }

    /// 转换为 `storage::PersistedPlayerState`（结构化持久化模型）。
    #[must_use]
    pub fn to_persisted(&self) -> storage::PersistedPlayerState {
        let play_mode = match self.play_mode {
            PlayMode::Survival => storage::PersistedPlayMode::Survival,
            PlayMode::Creative => storage::PersistedPlayMode::Creative,
        };
        let instances = self
            .inventory
            .instances
            .iter()
            .map(|inst| storage::PersistedItemInstance {
                instance_id: inst.instance_id,
                item_id: inst.item_id.clone(),
                count: inst.count,
                x: inst.x,
                y: inst.y,
                rotated: inst.rotated,
            })
            .collect();
        let entries = self
            .dock
            .slots()
            .iter()
            .enumerate()
            .filter_map(|(slot, entry)| {
                let entry = entry.as_ref()?;
                let target = match &entry.target {
                    crate::placement::DockTarget::ItemType { item_id } => {
                        storage::PersistedDockTarget::ItemType {
                            item_id: item_id.clone(),
                        }
                    }
                    crate::placement::DockTarget::Instance {
                        instance_id,
                        item_id,
                    } => storage::PersistedDockTarget::Instance {
                        instance_id: *instance_id,
                        item_id: item_id.clone(),
                    },
                };
                let shape = match entry.context.shape {
                    crate::placement::PlacementShape::Single => {
                        storage::PersistedPlacementShape::Single
                    }
                    crate::placement::PlacementShape::Wall => {
                        storage::PersistedPlacementShape::Wall
                    }
                    crate::placement::PlacementShape::Slab => {
                        storage::PersistedPlacementShape::Slab
                    }
                    crate::placement::PlacementShape::Sphere => {
                        storage::PersistedPlacementShape::Sphere
                    }
                };
                let natural_mode = match entry.context.natural_mode {
                    crate::placement::NaturalPlacementMode::Standard => {
                        storage::PersistedNaturalPlacementMode::Standard
                    }
                    crate::placement::NaturalPlacementMode::Adaptive => {
                        storage::PersistedNaturalPlacementMode::Adaptive
                    }
                    crate::placement::NaturalPlacementMode::Flatten => {
                        storage::PersistedNaturalPlacementMode::Flatten
                    }
                };
                let sculpt_mode = match entry.sculpt.mode {
                    crate::sculpt::SculptMode::Smooth => storage::PersistedSculptMode::Smooth,
                    crate::sculpt::SculptMode::Sharpen => storage::PersistedSculptMode::Sharpen,
                };
                Some(storage::PersistedDockEntry {
                    slot: slot as u8,
                    target,
                    context: storage::PersistedPlacementContext {
                        surface: entry.context.surface,
                        shape,
                        size: entry.context.effective_size(),
                        rotation: entry.context.rotation % 4,
                        natural_mode,
                    },
                    sculpt: storage::PersistedSculptContext {
                        mode: sculpt_mode,
                        radius: entry
                            .sculpt
                            .effective_radius(crate::sculpt::MAX_SCULPT_RADIUS),
                        strength: entry.sculpt.strength_level(),
                    },
                })
            })
            .collect();
        storage::PersistedPlayerState {
            play_mode,
            inventory_width: self.inventory.width,
            inventory_height: self.inventory.height,
            next_instance_id: self.inventory.next_instance_id.max(1),
            instances,
            dock: storage::PersistedDockState {
                active_slot: self
                    .dock
                    .active_slot()
                    .min(self.dock.slot_count().saturating_sub(1))
                    as u8,
                entries,
            },
        }
    }

    /// 从 `storage::PersistedPlayerState` 校验并还原运行时玩家状态（`None` 返回默认值）。
    pub fn from_persisted(
        state: Option<&storage::PersistedPlayerState>,
        content: &ContentRegistry,
    ) -> Result<Self, String> {
        let Some(state) = state else {
            return Ok(Self::default());
        };
        state
            .validate(std::io::ErrorKind::InvalidData)
            .map_err(|e| e.to_string())?;
        let play_mode = match state.play_mode {
            storage::PersistedPlayMode::Survival => PlayMode::Survival,
            storage::PersistedPlayMode::Creative => PlayMode::Creative,
        };
        let mut inv = SpatialInventory::new(state.inventory_width, state.inventory_height);
        inv.next_instance_id = state.next_instance_id;
        for inst in &state.instances {
            let (w, h) = match content.item_by_id(&inst.item_id) {
                Some(def) => {
                    if inst.count > def.stack_limit {
                        return Err(format!(
                            "player profile instance {} ('{}') count {} exceeds limit {}",
                            inst.instance_id, inst.item_id, inst.count, def.stack_limit
                        ));
                    }
                    rotated_dims(def, inst.rotated)
                }
                None => (1, 1),
            };
            if !inv.can_place_rect(inst.x, inst.y, w, h, None, content) {
                return Err(format!(
                    "player profile instance {} ('{}') at ({}, {}) size {}x{} is out of bounds or overlaps",
                    inst.instance_id, inst.item_id, inst.x, inst.y, w, h
                ));
            }
            inv.instances.push(ItemInstance {
                instance_id: inst.instance_id,
                item_id: inst.item_id.clone(),
                count: inst.count,
                x: inst.x,
                y: inst.y,
                rotated: inst.rotated,
            });
        }
        let mut dock = QuickAccessBar::default();
        let _ = dock.select(usize::from(state.dock.active_slot));
        for entry in &state.dock.entries {
            let shape = match entry.context.shape {
                storage::PersistedPlacementShape::Single => {
                    crate::placement::PlacementShape::Single
                }
                storage::PersistedPlacementShape::Wall => crate::placement::PlacementShape::Wall,
                storage::PersistedPlacementShape::Slab => crate::placement::PlacementShape::Slab,
                storage::PersistedPlacementShape::Sphere => {
                    crate::placement::PlacementShape::Sphere
                }
            };
            let natural_mode = match entry.context.natural_mode {
                storage::PersistedNaturalPlacementMode::Standard => {
                    crate::placement::NaturalPlacementMode::Standard
                }
                storage::PersistedNaturalPlacementMode::Adaptive => {
                    crate::placement::NaturalPlacementMode::Adaptive
                }
                storage::PersistedNaturalPlacementMode::Flatten => {
                    crate::placement::NaturalPlacementMode::Flatten
                }
            };
            let sculpt_mode = match entry.sculpt.mode {
                storage::PersistedSculptMode::Smooth => crate::sculpt::SculptMode::Smooth,
                storage::PersistedSculptMode::Sharpen => crate::sculpt::SculptMode::Sharpen,
            };
            let context = crate::placement::PlacementContext::new(
                entry.context.surface,
                shape,
                entry.context.size,
                entry.context.rotation,
            )
            .with_natural_mode(natural_mode);
            let sculpt = crate::sculpt::SculptContext::new(
                sculpt_mode,
                entry.sculpt.radius,
                entry.sculpt.strength,
            );
            let slot = usize::from(entry.slot);
            match &entry.target {
                storage::PersistedDockTarget::ItemType { item_id } => {
                    let _ = dock.bind_type(slot, item_id.clone(), context);
                }
                storage::PersistedDockTarget::Instance {
                    instance_id,
                    item_id,
                } => {
                    let _ = dock.bind_instance(slot, *instance_id, item_id.clone(), context);
                }
            }
            if let Some(slot_entry) = dock.entry_mut(slot) {
                slot_entry.sculpt = sculpt;
            }
        }
        Ok(Self {
            play_mode,
            inventory: inv,
            dock,
        })
    }

    /// 序列化为 `world.redb` 权威玩家状态载荷（TOML 编码文本）。
    pub fn to_toml_string(&self) -> Result<String, String> {
        if self.inventory.width == 0
            || self.inventory.height == 0
            || self.inventory.width > MAX_PERSISTED_DIM
            || self.inventory.height > MAX_PERSISTED_DIM
        {
            return Err(format!(
                "Invalid player profile inventory dimensions {}x{}",
                self.inventory.width, self.inventory.height
            ));
        }
        let raw = RawPlayerProfile {
            play_mode: self.play_mode,
            width: self.inventory.width,
            height: self.inventory.height,
            next_instance_id: self.inventory.next_instance_id.max(1),
            instances: self.inventory.instances.clone(),
            dock: self.dock.clone(),
        };
        toml::to_string_pretty(&raw).map_err(|e| format!("Failed to serialize player profile: {e}"))
    }
}

#[inline]
#[must_use]
pub const fn rotated_dims(def: &ItemDef, rotated: bool) -> (u8, u8) {
    if rotated {
        (def.grid_size[1], def.grid_size[0])
    } else {
        (def.grid_size[0], def.grid_size[1])
    }
}

#[inline]
const fn rect_in_bounds(width: u8, height: u8, x: u8, y: u8, w: u8, h: u8) -> bool {
    w > 0
        && h > 0
        && (x as usize) + (w as usize) <= (width as usize)
        && (y as usize) + (h as usize) <= (height as usize)
}

#[inline]
const fn rect_contains(rx: u8, ry: u8, rw: u8, rh: u8, px: u8, py: u8) -> bool {
    px >= rx
        && py >= ry
        && (px as usize) < (rx as usize) + (rw as usize)
        && (py as usize) < (ry as usize) + (rh as usize)
}

#[inline]
const fn rects_overlap(a: [u8; 4], b: [u8; 4]) -> bool {
    (a[0] as usize) < (b[0] as usize) + (b[2] as usize)
        && (a[0] as usize) + (a[2] as usize) > (b[0] as usize)
        && (a[1] as usize) < (b[1] as usize) + (b[3] as usize)
        && (a[1] as usize) + (a[3] as usize) > (b[1] as usize)
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        path::PathBuf,
        sync::atomic::{AtomicU64, Ordering},
    };

    use content::MaterialForm;

    use super::*;
    use storage::{SaveCheckpoint, WorldMeta, WorldStorage};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "verdantor_inv_test_{tag}_{}_{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn spatial_placement_auto_rotate_bounds_and_unified_material_stacking() {
        let reg = ContentRegistry::builtin_core();
        let mut inv = SpatialInventory::default();
        assert_eq!(inv.width(), 10);
        assert_eq!(inv.height(), 8);
        assert_eq!(inv.total_cells(), 80);
        assert_eq!(inv.occupied_cells(reg), 0);

        // 1. 统一物质模型：core:rock（自然或硬质同一 item_id）直接合并进同一 1x1 堆叠，直到 stack_limit=100。
        assert_eq!(inv.add_item("core:rock", 40, reg), 0);
        assert_eq!(inv.add_item("core:rock", 70, reg), 0);
        assert_eq!(inv.total_count("core:rock"), 110);
        assert_eq!(inv.instances().len(), 2);
        assert_eq!(inv.instances()[0].count, 100);
        assert_eq!(inv.instances()[1].count, 10);
        assert_eq!(inv.occupied_cells(reg), 2);
        assert_eq!(
            inv.instance_at(0, 0, reg),
            Some(inv.instances()[0].instance_id)
        );
        assert_eq!(inv.instance_at(10, 0, reg), None);

        // 验证核心包中自然物质均支持双形态。
        for mat_id in ["core:grass", "core:soil", "core:rock", "core:sand"] {
            let place = reg.item_by_id(mat_id).unwrap().place.as_ref().unwrap();
            assert!(place.supports(MaterialForm::Natural));
            assert!(place.supports(MaterialForm::Block));
        }

        // 2. 在只剩最右侧 1x2 竖条空位时添加 2x1 砖块 -> 必须自动旋转 90° (1x2) 放入，再加满后准确返回余量。
        let mut narrow = SpatialInventory::new(3, 2);
        for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let id = narrow.alloc_instance_id();
            narrow.instances.push(ItemInstance {
                instance_id: id,
                item_id: "core:grass".to_owned(),
                count: 1,
                x,
                y,
                rotated: false,
            });
        }
        assert!(!narrow.can_place_rect(2, 0, 2, 1, None, reg));
        assert!(narrow.can_place_rect(2, 0, 1, 2, None, reg));
        assert_eq!(narrow.add_item("core:brick", 250, reg), 50);
        let brick = narrow.instances().last().unwrap();
        assert_eq!(
            (brick.x, brick.y, brick.rotated, brick.count),
            (2, 0, true, 200)
        );
        assert_eq!(narrow.occupied_cells(reg), 6);
    }

    #[test]
    fn move_rotate_merge_overflow_and_atomic_split_and_consume() {
        let reg = ContentRegistry::builtin_core();
        let mut inv = SpatialInventory::new(4, 3);
        assert_eq!(inv.add_item("core:brick", 150, reg), 0); // id=1 @ (0,0) 2x1
        let id1 = inv.instances()[0].instance_id;

        // 越界移动必须拒绝且原坐标不变。
        assert_eq!(
            inv.move_or_merge(id1, 3, 0, false, reg),
            MoveOutcome::Rejected
        );
        assert_eq!(inv.instance(id1).unwrap().x, 0);

        // 旋转 90° 放在 (3, 0) (占 1x2: (3,0)-(3,1))。
        assert_eq!(inv.move_or_merge(id1, 3, 0, true, reg), MoveOutcome::Moved);
        assert_eq!(
            inv.effective_size(inv.instance(id1).unwrap(), reg),
            Some((1, 2))
        );
        assert_eq!(inv.instance_at(3, 1, reg), Some(id1));

        // 对半拆分 -> id2 数量 75, id1 数量 75。
        let id2 = inv.split_stack(id1, 75, reg).expect("split half");
        assert_eq!(inv.instance(id1).unwrap().count, 75);
        assert_eq!(inv.instance(id2).unwrap().count, 75);
        assert_eq!(inv.total_count("core:brick"), 150);

        // 添加至 2x2 测试合并溢出：放第三堆叠 150 个，向 75 堆叠合并时目标满 200、余量 25 留原位。
        assert_eq!(inv.move_or_merge(id2, 0, 0, false, reg), MoveOutcome::Moved);
        let _id3 = inv.split_stack(id1, 25, reg).expect("split 25");
        assert_eq!(inv.instance(id1).unwrap().count, 50);
        assert_eq!(
            inv.move_or_merge(id1, 0, 0, false, reg),
            MoveOutcome::Merged {
                target_id: id2,
                moved_count: 50,
                remainder: 0,
            }
        );
        assert!(inv.instance(id1).is_none());
        assert_eq!(inv.instance(id2).unwrap().count, 125);

        // 再合并 id3(25) + 另一满堆或溢出：先加满一格后合并，验证余量留原位。
        assert_eq!(inv.add_item("core:brick", 120, reg), 0); // id2 满 200, id3 增至 70
        let id4_count = inv.total_count("core:brick");
        assert_eq!(id4_count, 270);
        // 新建一个小堆 80 合并到 id3(70) (stack_limit=200) -> 全部并入；再试跨界多碰撞拒绝。
        let mut merge_inv = SpatialInventory::new(4, 2);
        let a = merge_inv.alloc_instance_id();
        merge_inv.instances.push(ItemInstance {
            instance_id: a,
            item_id: "core:brick".to_owned(),
            count: 150,
            x: 0,
            y: 0,
            rotated: false,
        });
        let b = merge_inv.alloc_instance_id();
        merge_inv.instances.push(ItemInstance {
            instance_id: b,
            item_id: "core:brick".to_owned(),
            count: 100,
            x: 2,
            y: 0,
            rotated: false,
        });
        let c = merge_inv.alloc_instance_id();
        merge_inv.instances.push(ItemInstance {
            instance_id: c,
            item_id: "core:soil".to_owned(),
            count: 5,
            x: 1,
            y: 1,
            rotated: false,
        });
        // 同时重叠 b 与 c（2 个实例）-> 必须拒绝且数量与坐标零变化。
        assert_eq!(
            merge_inv.move_or_merge(a, 1, 0, true, reg),
            MoveOutcome::Rejected
        );
        assert_eq!(merge_inv.instance(a).unwrap().count, 150);
        assert_eq!(merge_inv.instance(b).unwrap().count, 100);
        // 仅重叠 b -> 合并 100 至 b(200)，余量 50 留原位 a(0,0)。
        assert_eq!(
            merge_inv.move_or_merge(a, 2, 0, false, reg),
            MoveOutcome::Merged {
                target_id: b,
                moved_count: 100,
                remainder: 50,
            }
        );
        assert_eq!(merge_inv.instance(a).unwrap().count, 50);
        assert_eq!(merge_inv.instance(b).unwrap().count, 200);

        // 满包拆分必须拒绝且不丢物。
        let mut full = SpatialInventory::new(1, 1);
        full.add_item("core:rock", 10, reg);
        let r_id = full.instances()[0].instance_id;
        assert_eq!(full.split_stack(r_id, 5, reg), None);
        assert_eq!(full.total_count("core:rock"), 10);

        // 跨堆叠扣减：不足原子拒绝，足够时按需跨堆扣减并释放归零实例。
        assert!(!merge_inv.consume_item("core:brick", 251));
        assert_eq!(merge_inv.total_count("core:brick"), 250);
        assert!(merge_inv.consume_item("core:brick", 60));
        assert_eq!(merge_inv.total_count("core:brick"), 190);
        assert!(merge_inv.instance(a).is_none());
        assert_eq!(merge_inv.instance(b).unwrap().count, 190);
    }

    #[test]
    fn atomic_crafting_frees_ingredient_cells_and_never_consumes_when_full() {
        let reg = ContentRegistry::builtin_core();
        let stone_recipe = reg.recipe_by_id("core:stone_from_rock").unwrap();
        let pick_recipe = reg.recipe_by_id("core:stone_pick").unwrap();

        // 1. 恰好 2x1 满格背包放 2 堆叠 core:rock x1 -> 扣料后腾出 2x1 格子刚好容纳 core:stone x2 (2x1)！
        let mut tight = SpatialInventory::new(2, 1);
        let id1 = tight.alloc_instance_id();
        tight.instances.push(ItemInstance {
            instance_id: id1,
            item_id: "core:rock".to_owned(),
            count: 1,
            x: 0,
            y: 0,
            rotated: false,
        });
        let id2 = tight.alloc_instance_id();
        tight.instances.push(ItemInstance {
            instance_id: id2,
            item_id: "core:rock".to_owned(),
            count: 1,
            x: 1,
            y: 0,
            rotated: false,
        });
        assert!(tight.can_craft(stone_recipe, reg));
        assert!(tight.craft(stone_recipe, reg));
        assert_eq!(tight.total_count("core:rock"), 0);
        assert_eq!(tight.total_count("core:stone"), 2);
        assert_eq!(tight.occupied_cells(reg), 2);

        // 2. 1x2? 若 2x1 格子装了 core:rock x3，无法放下 stone_pick(1x2) 且不旋转...
        // 注意 1x2 旋转 90° 可成 2x1；故改用 3x1 装 core:rock x3 + 2x1 阻挡：
        // 在 3x1 背包放入 (0,0) rock x1, (1,0) rock x3 (仅消耗一部分时未释放格子!) -> 只腾出 1 格，放不下 2x1 stone_pick!
        let mut blocked = SpatialInventory::new(3, 1);
        blocked.add_item("core:grass", 1, reg); // (0,0)
        blocked.add_item("core:soil", 1, reg); // (1,0)
        blocked.add_item("core:rock", 5, reg); // (2,0) 占 1 格，消耗 3 后剩余 2 仍占 (2,0) -> 0 空位！
        assert!(!blocked.can_craft(pick_recipe, reg));
        assert!(!blocked.craft(pick_recipe, reg));
        assert_eq!(blocked.total_count("core:rock"), 5); // 绝不吞料！

        // 3. 合成 core:stone_pick 成功后最佳挖矿倍率自动提升至 2.5x。
        let mut bag = SpatialInventory::default();
        assert!((bag.best_mining_speed(reg) - 1.0).abs() < 1e-6);
        bag.add_item("core:rock", 3, reg);
        assert!(bag.craft(pick_recipe, reg));
        assert_eq!(bag.total_count("core:rock"), 0);
        assert_eq!(bag.total_count("core:stone_pick"), 1);
        assert!((bag.best_mining_speed(reg) - 2.5).abs() < 1e-6);
    }

    #[test]
    fn player_profile_redb_roundtrip_initial_default_and_corruption_rejection() {
        let reg = ContentRegistry::builtin_core();
        let dir = TempDir::new("player_redb");

        // 1. 新建 world.redb 时 `player_state` 表初始为空，解码为默认空 10x8 Survival 档案，绝不生成独立 player.toml。
        let storage =
            WorldStorage::create_new(&dir.0, WorldMeta::with_seed(42)).expect("create storage");
        assert!(!dir.0.join("player.toml").exists());
        let raw_initial = storage.load_player_state().expect("initial player state");
        assert!(raw_initial.is_none());
        let initial = PlayerProfile::from_persisted(raw_initial.as_ref(), reg)
            .expect("initial player profile");
        assert_eq!(initial.play_mode, PlayMode::Survival);
        assert_eq!(initial.inventory.width(), 10);
        assert_eq!(initial.inventory.height(), 8);
        assert!(initial.inventory.instances().is_empty());

        // 2. 写入非默认位置、旋转、数量与 Creative 模式，单笔事务落盘后重载完全一致且零 player.toml。
        let mut profile = PlayerProfile {
            play_mode: PlayMode::Creative,
            inventory: SpatialInventory::default(),
            dock: QuickAccessBar::default(),
        };
        profile.inventory.add_item("core:brick", 12, reg);
        let id = profile.inventory.instances()[0].instance_id;
        assert_eq!(
            profile.inventory.move_or_merge(id, 7, 4, true, reg),
            MoveOutcome::Moved
        );
        profile.inventory.add_item("core:stone_pick", 1, reg);
        let meta = storage.meta();
        storage
            .save_checkpoint_blocking(SaveCheckpoint {
                chunks: Vec::new(),
                meta,
                player_state: Some(profile.to_persisted()),
            })
            .expect("commit player profile to world.redb");
        storage.flush_and_shutdown().expect("shutdown");
        assert!(!dir.0.join("player.toml").exists());

        let reloaded_raw = WorldStorage::read_player_state(&dir.0).expect("reload bytes");
        let reloaded =
            PlayerProfile::from_persisted(reloaded_raw.as_ref(), reg).expect("reload profile");
        assert_eq!(reloaded, profile);

        // 3. 损坏/越界/重叠载荷必须严格拒绝。
        let bad_overlap = r#"
play_mode = "survival"
width = 4
height = 4
next_instance_id = 3
[[instances]]
instance_id = 1
item_id = "core:brick"
count = 5
x = 0
y = 0
rotated = false
[[instances]]
instance_id = 2
item_id = "core:rock"
count = 1
x = 1
y = 0
rotated = false
"#;
        assert!(PlayerProfile::from_toml_str(bad_overlap, reg).is_err());
    }
}
