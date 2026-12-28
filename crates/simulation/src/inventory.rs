//! 纯运行时二维网格空间背包与玩家状态模型（零持久化、零 serde 依赖）。

use content::{ContentRegistry, ItemDef, RecipeDef};

use crate::placement::QuickAccessBar;

/// 默认空间背包列数（横向格数）。
pub const DEFAULT_INVENTORY_WIDTH: u8 = 10;
/// 默认空间背包行数（纵向格数）。
pub const DEFAULT_INVENTORY_HEIGHT: u8 = 8;

/// 单世界游玩模式（切换回 `Survival` 保留原 10×8 背包）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PlayMode {
    #[default]
    Survival,
    Creative,
}

/// 二维网格空间背包中的单个占用实例（`instance_id` 单调递增，供快捷栏直接引用）。
#[derive(Debug, Clone, PartialEq, Eq)]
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

    /// 从经外部校验的持久化记录还原背包，逐项复核堆叠上限与非重叠不变量。
    pub fn from_parts(
        width: u8,
        height: u8,
        next_instance_id: u64,
        instances: Vec<ItemInstance>,
        content: &ContentRegistry,
    ) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err(format!("Invalid inventory dimensions {width}x{height}"));
        }
        if next_instance_id == 0 {
            return Err("Inventory next_instance_id must be non-zero".to_owned());
        }
        let mut inv = Self::new(width, height);
        inv.next_instance_id = next_instance_id;
        for inst in instances {
            if inst.instance_id == 0 || inst.instance_id >= next_instance_id {
                return Err(format!(
                    "Inventory instance ID {} out of range 1..{next_instance_id}",
                    inst.instance_id
                ));
            }
            if inv
                .instances
                .iter()
                .any(|existing| existing.instance_id == inst.instance_id)
            {
                return Err(format!(
                    "Duplicate inventory instance ID {}",
                    inst.instance_id
                ));
            }
            if inst.item_id.trim().is_empty() || inst.count == 0 {
                return Err(format!(
                    "Inventory instance {} has empty item_id or zero count",
                    inst.instance_id
                ));
            }
            let (w, h) = match content.item_by_id(&inst.item_id) {
                Some(def) => {
                    if inst.count > def.stack_limit {
                        return Err(format!(
                            "Inventory instance {} ('{}') count {} exceeds limit {}",
                            inst.instance_id, inst.item_id, inst.count, def.stack_limit
                        ));
                    }
                    rotated_dims(def, inst.rotated)
                }
                None => (1, 1),
            };
            if !inv.can_place_rect(inst.x, inst.y, w, h, None, content) {
                return Err(format!(
                    "Inventory instance {} ('{}') at ({}, {}) size {}x{} is out of bounds or overlaps",
                    inst.instance_id, inst.item_id, inst.x, inst.y, w, h
                ));
            }
            inv.instances.push(inst);
        }
        Ok(inv)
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

/// 单个世界绑定的纯运行时玩家模拟状态（与存储模型解耦，由调用层显式转换落盘）。
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PlayerProfile {
    pub play_mode: PlayMode,
    pub inventory: SpatialInventory,
    pub dock: QuickAccessBar,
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
    use content::MaterialForm;

    use super::*;

    #[test]
    fn spatial_placement_auto_rotate_bounds_and_unified_material_stacking() {
        let reg = ContentRegistry::builtin_core();
        let mut inv = SpatialInventory::default();
        assert_eq!(inv.width(), 10);
        assert_eq!(inv.height(), 8);
        assert_eq!(inv.total_cells(), 80);
        assert_eq!(inv.occupied_cells(reg), 0);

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

        for mat_id in ["core:grass", "core:soil", "core:rock", "core:sand"] {
            let place = reg.item_by_id(mat_id).unwrap().place.as_ref().unwrap();
            assert!(place.supports(MaterialForm::Natural));
            assert!(place.supports(MaterialForm::Block));
        }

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
        assert_eq!(inv.add_item("core:brick", 150, reg), 0);
        let id1 = inv.instances()[0].instance_id;

        assert_eq!(
            inv.move_or_merge(id1, 3, 0, false, reg),
            MoveOutcome::Rejected
        );
        assert_eq!(inv.instance(id1).unwrap().x, 0);

        assert_eq!(inv.move_or_merge(id1, 3, 0, true, reg), MoveOutcome::Moved);
        assert_eq!(
            inv.effective_size(inv.instance(id1).unwrap(), reg),
            Some((1, 2))
        );
        assert_eq!(inv.instance_at(3, 1, reg), Some(id1));

        let id2 = inv.split_stack(id1, 75, reg).expect("split half");
        assert_eq!(inv.instance(id1).unwrap().count, 75);
        assert_eq!(inv.instance(id2).unwrap().count, 75);
        assert_eq!(inv.total_count("core:brick"), 150);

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

        assert_eq!(inv.add_item("core:brick", 120, reg), 0);
        assert_eq!(inv.total_count("core:brick"), 270);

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
        assert_eq!(
            merge_inv.move_or_merge(a, 1, 0, true, reg),
            MoveOutcome::Rejected
        );
        assert_eq!(merge_inv.instance(a).unwrap().count, 150);
        assert_eq!(merge_inv.instance(b).unwrap().count, 100);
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

        let mut full = SpatialInventory::new(1, 1);
        full.add_item("core:rock", 10, reg);
        let r_id = full.instances()[0].instance_id;
        assert_eq!(full.split_stack(r_id, 5, reg), None);
        assert_eq!(full.total_count("core:rock"), 10);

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

        let mut blocked = SpatialInventory::new(3, 1);
        blocked.add_item("core:grass", 1, reg);
        blocked.add_item("core:soil", 1, reg);
        blocked.add_item("core:rock", 5, reg);
        assert!(!blocked.can_craft(pick_recipe, reg));
        assert!(!blocked.craft(pick_recipe, reg));
        assert_eq!(blocked.total_count("core:rock"), 5);

        let mut bag = SpatialInventory::default();
        assert!((bag.best_mining_speed(reg) - 1.0).abs() < 1e-6);
        bag.add_item("core:rock", 3, reg);
        assert!(bag.craft(pick_recipe, reg));
        assert_eq!(bag.total_count("core:rock"), 0);
        assert_eq!(bag.total_count("core:stone_pick"), 1);
        assert!((bag.best_mining_speed(reg) - 2.5).abs() < 1e-6);
    }

    #[test]
    fn from_parts_rejects_overlap_duplicate_ids_and_stack_overflow() {
        let reg = ContentRegistry::builtin_core();
        let bad_overlap = vec![
            ItemInstance {
                instance_id: 1,
                item_id: "core:brick".to_owned(),
                count: 5,
                x: 0,
                y: 0,
                rotated: false,
            },
            ItemInstance {
                instance_id: 2,
                item_id: "core:rock".to_owned(),
                count: 1,
                x: 1,
                y: 0,
                rotated: false,
            },
        ];
        assert!(SpatialInventory::from_parts(4, 4, 3, bad_overlap, reg).is_err());

        let overflow = vec![ItemInstance {
            instance_id: 1,
            item_id: "core:rock".to_owned(),
            count: 999,
            x: 0,
            y: 0,
            rotated: false,
        }];
        assert!(SpatialInventory::from_parts(4, 4, 2, overflow, reg).is_err());
    }
}
