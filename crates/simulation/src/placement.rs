//! 纯运行时快捷栏纯引用模型、多形状建造预览与原子建造事务（零持久化、零 serde 依赖）。

use std::{
    collections::{HashMap, HashSet},
    num::NonZeroU16,
    sync::Arc,
};

use content::{ContentRegistry, ItemDef, MaterialForm};
use physics::{CHARACTER_HEIGHT, CHARACTER_RADIUS, CharacterState};
use voxel::{
    BlockId, ChunkCoord, ChunkData, LocalPos, NaturalId, NaturalSample, VOXEL_SIZE_METERS,
    VoxelSample,
};
use world::{BLOCK_AIR, EditOutcome, block_dirty_chunks, natural_dirty_chunks};

use crate::{
    interaction::checked_add_voxel,
    inventory::{ItemInstance, PlayMode, SpatialInventory},
    sculpt::SculptContext,
    world_access::SimulationWorld,
};

/// 默认底部纯引用 Dock 槽位数（对应快捷键 `1..=8`）。
pub const DEFAULT_DOCK_SLOTS: usize = 8;
/// 统一建造上下文尺寸上限（`1..=3`，确保多格单帧提交 `< 16 ms`）。
pub const MAX_PLACEMENT_SIZE: u8 = 3;

const PLAYER_AABB_EPS: f32 = 1e-4;

/// 快捷栏纯引用目标（不拥有额外存储容量，可跨 Dock 与后续轮盘共享）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DockTarget {
    /// 引用可堆叠物品类型（实时汇总背包同类总数；耗尽归零仍保留引用，补货自动恢复）。
    ItemType { item_id: String },
    /// 引用具体不可堆叠实例（如工具；移动或旋转背包位置不影响，丢弃后识别为 `MissingInstance`）。
    Instance { instance_id: u64, item_id: String },
}

impl DockTarget {
    #[inline]
    #[must_use]
    pub fn item_id(&self) -> &str {
        match self {
            Self::ItemType { item_id } | Self::Instance { item_id, .. } => item_id,
        }
    }
}

/// 统一多形状建造几何模板。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PlacementShape {
    #[default]
    Single,
    Wall,
    Slab,
    Sphere,
}

/// 自然体素放置成形策略（100% 保持 1:1 离散体素计量不变量）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum NaturalPlacementMode {
    #[default]
    Standard,
    Adaptive,
    Flatten,
}

/// 绑定到单个 Dock 条目的建造上下文预设。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlacementContext {
    pub surface: MaterialForm,
    pub shape: PlacementShape,
    pub size: u8,
    pub rotation: u8,
    pub natural_mode: NaturalPlacementMode,
}

impl Default for PlacementContext {
    fn default() -> Self {
        Self {
            surface: MaterialForm::Block,
            shape: PlacementShape::Single,
            size: 1,
            rotation: 0,
            natural_mode: NaturalPlacementMode::Standard,
        }
    }
}

impl PlacementContext {
    /// 构造并规范化建造上下文（`size` 钳制 `1..=3`、`rotation` 模 `4`）。
    #[inline]
    #[must_use]
    pub const fn new(surface: MaterialForm, shape: PlacementShape, size: u8, rotation: u8) -> Self {
        Self {
            surface,
            shape,
            size: clamp_context_size(shape, size),
            rotation: rotation % 4,
            natural_mode: NaturalPlacementMode::Standard,
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_natural_mode(mut self, natural_mode: NaturalPlacementMode) -> Self {
        self.natural_mode = natural_mode;
        self
    }

    #[inline]
    #[must_use]
    pub const fn normalized(self) -> Self {
        Self::new(self.surface, self.shape, self.size, self.rotation)
            .with_natural_mode(self.natural_mode)
    }

    /// 按内容包数据驱动选择物品默认放置上下文（零物品特判）。
    #[must_use]
    pub fn default_for_item(item_id: &str, content: &ContentRegistry) -> Self {
        let surface = content
            .item_by_id(item_id)
            .and_then(|def| def.place.as_ref())
            .and_then(|p| p.supported_forms.first().copied())
            .unwrap_or(MaterialForm::Block);
        Self::new(surface, PlacementShape::Single, 1, 0)
    }

    #[inline]
    #[must_use]
    pub const fn effective_size(self) -> u8 {
        clamp_context_size(self.shape, self.size)
    }

    #[inline]
    pub const fn rotate_cw(&mut self) {
        self.rotation = (self.rotation + 1) % 4;
    }
}

#[inline]
const fn clamp_context_size(shape: PlacementShape, size: u8) -> u8 {
    if matches!(shape, PlacementShape::Single) || size < 1 {
        1
    } else if size > MAX_PLACEMENT_SIZE {
        MAX_PLACEMENT_SIZE
    } else {
        size
    }
}

/// 单个快捷栏槽位条目（纯引用 + 独立建造上下文预设 + 塑形参数）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DockEntry {
    pub target: DockTarget,
    pub context: PlacementContext,
    pub sculpt: SculptContext,
}

/// Dock 槽位解析状态。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DockSlotStatus {
    Empty,
    Ready,
    Depleted,
    MissingInstance,
    UnknownItem,
}

/// Dock 槽位实时解析结果（同步背包真实存量与工具挖掘速度）。
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedDockSlot<'a> {
    pub slot: usize,
    pub status: DockSlotStatus,
    pub entry: Option<&'a DockEntry>,
    pub item_def: Option<&'a ItemDef>,
    pub available_count: u32,
    pub mining_speed: f32,
}

/// 纯引用快捷访问栏（默认 8 槽，供底部 Dock 与轮盘共享）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuickAccessBar {
    slots: Vec<Option<DockEntry>>,
    active_slot: usize,
}

impl Default for QuickAccessBar {
    fn default() -> Self {
        Self::new(DEFAULT_DOCK_SLOTS)
    }
}

impl QuickAccessBar {
    #[must_use]
    pub fn new(slot_count: usize) -> Self {
        Self {
            slots: vec![None; slot_count.max(1)],
            active_slot: 0,
        }
    }

    #[inline]
    #[must_use]
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    #[must_use]
    pub const fn active_slot(&self) -> usize {
        self.active_slot
    }

    #[inline]
    #[must_use]
    pub fn slots(&self) -> &[Option<DockEntry>] {
        &self.slots
    }

    #[must_use]
    pub fn entry(&self, slot: usize) -> Option<&DockEntry> {
        self.slots.get(slot)?.as_ref()
    }

    pub fn entry_mut(&mut self, slot: usize) -> Option<&mut DockEntry> {
        self.slots.get_mut(slot)?.as_mut()
    }

    #[must_use]
    pub fn active_entry(&self) -> Option<&DockEntry> {
        self.entry(self.active_slot)
    }

    pub fn active_entry_mut(&mut self) -> Option<&mut DockEntry> {
        self.entry_mut(self.active_slot)
    }

    pub fn bind_type(
        &mut self,
        slot: usize,
        item_id: impl Into<String>,
        context: PlacementContext,
    ) -> bool {
        let item_id = item_id.into();
        if slot >= self.slots.len() || item_id.trim().is_empty() {
            return false;
        }
        self.slots[slot] = Some(DockEntry {
            target: DockTarget::ItemType { item_id },
            context: context.normalized(),
            sculpt: SculptContext::default(),
        });
        true
    }

    pub fn bind_instance(
        &mut self,
        slot: usize,
        instance_id: u64,
        item_id: impl Into<String>,
        context: PlacementContext,
    ) -> bool {
        let item_id = item_id.into();
        if slot >= self.slots.len() || instance_id == 0 || item_id.trim().is_empty() {
            return false;
        }
        self.slots[slot] = Some(DockEntry {
            target: DockTarget::Instance {
                instance_id,
                item_id,
            },
            context: context.normalized(),
            sculpt: SculptContext::default(),
        });
        true
    }

    /// 按物品定义自动建立引用（可堆叠物建 `ItemType`，不可堆叠实例建 `Instance`）。
    pub fn bind_inventory_item(
        &mut self,
        slot: usize,
        inst: &ItemInstance,
        content: &ContentRegistry,
    ) -> bool {
        let Some(def) = content.item_by_id(&inst.item_id) else {
            return false;
        };
        let context = PlacementContext::default_for_item(&inst.item_id, content);
        if def.stack_limit <= 1 {
            self.bind_instance(slot, inst.instance_id, inst.item_id.clone(), context)
        } else {
            self.bind_type(slot, inst.item_id.clone(), context)
        }
    }

    pub fn unbind(&mut self, slot: usize) -> Option<DockEntry> {
        self.slots.get_mut(slot)?.take()
    }

    pub fn select(&mut self, slot: usize) -> bool {
        if slot < self.slots.len() {
            self.active_slot = slot;
            true
        } else {
            false
        }
    }

    pub fn cycle(&mut self, delta: isize) {
        let len = self.slots.len() as isize;
        if len > 0 {
            self.active_slot = (self.active_slot as isize + delta).rem_euclid(len) as usize;
        }
    }

    /// 若当前 Dock 尚无该物品引用且存在空槽，则在首个空槽建立默认快捷引用。
    pub fn auto_bind_default(
        &mut self,
        item_id: &str,
        instance_id: Option<u64>,
        content: &ContentRegistry,
    ) -> Option<usize> {
        if self
            .slots
            .iter()
            .flatten()
            .any(|entry| entry.target.item_id() == item_id)
        {
            return None;
        }
        let def = content.item_by_id(item_id)?;
        let empty_slot = self.slots.iter().position(Option::is_none)?;
        let context = PlacementContext::default_for_item(item_id, content);
        let bound = if def.stack_limit <= 1 {
            let id = instance_id?;
            self.bind_instance(empty_slot, id, item_id, context)
        } else {
            self.bind_type(empty_slot, item_id, context)
        };
        bound.then_some(empty_slot)
    }

    #[must_use]
    pub fn resolve_slot<'a>(
        &'a self,
        slot: usize,
        inventory: &SpatialInventory,
        content: &'a ContentRegistry,
    ) -> ResolvedDockSlot<'a> {
        let Some(Some(entry)) = self.slots.get(slot) else {
            return ResolvedDockSlot {
                slot,
                status: DockSlotStatus::Empty,
                entry: None,
                item_def: None,
                available_count: 0,
                mining_speed: 1.0,
            };
        };
        let Some(item_def) = content.item_by_id(entry.target.item_id()) else {
            return ResolvedDockSlot {
                slot,
                status: DockSlotStatus::UnknownItem,
                entry: Some(entry),
                item_def: None,
                available_count: 0,
                mining_speed: 1.0,
            };
        };

        let (status, available_count) = match &entry.target {
            DockTarget::ItemType { item_id } => {
                let count = inventory.total_count(item_id);
                let st = if count > 0 {
                    DockSlotStatus::Ready
                } else {
                    DockSlotStatus::Depleted
                };
                (st, count)
            }
            DockTarget::Instance {
                instance_id,
                item_id,
            } => match inventory.instance(*instance_id) {
                Some(inst) if inst.item_id == *item_id && inst.count > 0 => {
                    (DockSlotStatus::Ready, inst.count)
                }
                _ => (DockSlotStatus::MissingInstance, 0),
            },
        };

        let mining_speed = if status == DockSlotStatus::Ready {
            item_def.mine.map_or(1.0, |m| m.speed_multiplier)
        } else {
            1.0
        };

        ResolvedDockSlot {
            slot,
            status,
            entry: Some(entry),
            item_def: Some(item_def),
            available_count,
            mining_speed,
        }
    }

    #[must_use]
    pub fn resolve_active<'a>(
        &'a self,
        inventory: &SpatialInventory,
        content: &'a ContentRegistry,
    ) -> ResolvedDockSlot<'a> {
        self.resolve_slot(self.active_slot, inventory, content)
    }

    /// 查询当前手持激活 Dock 条目提供的挖掘速度倍率（仅有效工具条目生效，否则返回 `1.0`）。
    #[must_use]
    pub fn active_mining_speed(
        &self,
        inventory: &SpatialInventory,
        content: &ContentRegistry,
    ) -> f32 {
        self.resolve_active(inventory, content).mining_speed
    }
}

/// 玩家行走碰撞 AABB（米，用于多形状放置防自卡过滤）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlayerAabb {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl PlayerAabb {
    #[must_use]
    pub fn from_character(character: &CharacterState) -> Self {
        let p = character.feet_pos;
        Self {
            min: [p[0] - CHARACTER_RADIUS, p[1], p[2] - CHARACTER_RADIUS],
            max: [
                p[0] + CHARACTER_RADIUS,
                p[1] + CHARACTER_HEIGHT,
                p[2] + CHARACTER_RADIUS,
            ],
        }
    }
}

/// 统一多形状体素建造请求。
#[derive(Debug, Clone, PartialEq)]
pub struct PlacementRequest {
    pub item_id: String,
    pub anchor: [i64; 3],
    pub place_normal: [f32; 3],
    pub context: PlacementContext,
}

/// 统一建造预览结果（客户端 Gizmo 与服务端原子事务共享同一计算结果）。
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PlacementPreview {
    pub effective_voxels: Vec<[i64; 3]>,
    pub cost: u32,
}

/// 原子体素建造事务结果。
#[derive(Debug, Clone)]
pub enum PlacementOutcome {
    Placed {
        voxels_placed: u32,
        consumed: u32,
        edit_outcome: EditOutcome,
    },
    InsufficientResources {
        needed: u32,
        available: u32,
    },
    NothingToPlace,
    InvalidItem,
    UnsupportedSurface,
}

#[inline]
fn dominant_normal_step(n: [f32; 3]) -> [i64; 3] {
    if !n.iter().all(|v| v.is_finite()) {
        return [0, 1, 0];
    }
    let ax = n[0].abs();
    let ay = n[1].abs();
    let az = n[2].abs();
    if ax < 1e-6 && ay < 1e-6 && az < 1e-6 {
        return [0, 1, 0];
    }
    if ax >= ay && ax >= az {
        [if n[0] >= 0.0 { 1 } else { -1 }, 0, 0]
    } else if ay >= az {
        [0, if n[1] >= 0.0 { 1 } else { -1 }, 0]
    } else {
        [0, 0, if n[2] >= 0.0 { 1 } else { -1 }]
    }
}

#[inline]
fn add_scaled(base: [i64; 3], a: [i64; 3], sa: i64, b: [i64; 3], sb: i64) -> Option<[i64; 3]> {
    Some([
        base[0]
            .checked_add(a[0].checked_mul(sa)?)?
            .checked_add(b[0].checked_mul(sb)?)?,
        base[1]
            .checked_add(a[1].checked_mul(sa)?)?
            .checked_add(b[1].checked_mul(sb)?)?,
        base[2]
            .checked_add(a[2].checked_mul(sa)?)?
            .checked_add(b[2].checked_mul(sb)?)?,
    ])
}

/// 按统一 `PlacementShape` / `size` / `rotation` 展开候选世界体素坐标（始终贴合 `anchor` 外侧生长，绝不反向捅进墙体）。
#[must_use]
pub fn generate_shape_voxels(
    anchor: [i64; 3],
    place_normal: [f32; 3],
    ctx: PlacementContext,
) -> Vec<[i64; 3]> {
    let ctx = ctx.normalized();
    let s = i64::from(ctx.effective_size());
    let rot = ctx.rotation % 4;
    let n = dominant_normal_step(place_normal);

    match ctx.shape {
        PlacementShape::Single => vec![anchor],
        PlacementShape::Wall => {
            let (axis_a, axis_b) = if n[1] != 0 {
                let horiz = match rot {
                    0 => [1, 0, 0],
                    1 => [0, 0, 1],
                    2 => [-1, 0, 0],
                    _ => [0, 0, -1],
                };
                (n, horiz)
            } else {
                let horiz_t = [-n[2], 0, n[0]];
                match rot {
                    0 => ([0, 1, 0], horiz_t),
                    1 => (n, [0, 1, 0]),
                    2 => ([0, 1, 0], [-horiz_t[0], 0, -horiz_t[2]]),
                    _ => (n, [0, -1, 0]),
                }
            };
            let mut out = Vec::with_capacity((s * s) as usize);
            for a in 0..s {
                for b in 0..s {
                    if let Some(v) = add_scaled(anchor, axis_a, a, axis_b, b) {
                        out.push(v);
                    }
                }
            }
            out
        }
        PlacementShape::Slab => {
            let mut out = Vec::with_capacity((s * s) as usize);
            if n[1] != 0 {
                let (sx, sz) = match rot {
                    0 => (1, 1),
                    1 => (-1, 1),
                    2 => (-1, -1),
                    _ => (1, -1),
                };
                for dz in 0..s {
                    for dx in 0..s {
                        if let Some(v) = checked_add_voxel(anchor, [dx * sx, 0, dz * sz]) {
                            out.push(v);
                        }
                    }
                }
            } else {
                let horiz_t = [-n[2], 0, n[0]];
                let t_sign = if rot.is_multiple_of(2) { 1 } else { -1 };
                for a in 0..s {
                    for b in 0..s {
                        if let Some(v) = add_scaled(anchor, n, a, horiz_t, b * t_sign) {
                            out.push(v);
                        }
                    }
                }
            }
            out
        }
        PlacementShape::Sphere => {
            let Some(center) = add_scaled(anchor, n, s, [0, 0, 0], 0) else {
                return Vec::new();
            };
            let r2 = s * s;
            let cap = ((2 * s + 1) * (2 * s + 1) * (2 * s + 1)) as usize;
            let mut out = Vec::with_capacity(cap);
            for dz in -s..=s {
                for dy in -s..=s {
                    for dx in -s..=s {
                        if dx * dx + dy * dy + dz * dz <= r2
                            && let Some(v) = checked_add_voxel(center, [dx, dy, dz])
                        {
                            out.push(v);
                        }
                    }
                }
            }
            out
        }
    }
}

#[inline]
fn voxel_overlaps_player_aabb(voxel: [i64; 3], aabb: PlayerAabb) -> bool {
    let bmin = [
        voxel[0] as f32 * VOXEL_SIZE_METERS,
        voxel[1] as f32 * VOXEL_SIZE_METERS,
        voxel[2] as f32 * VOXEL_SIZE_METERS,
    ];
    let bmax = [
        bmin[0] + VOXEL_SIZE_METERS,
        bmin[1] + VOXEL_SIZE_METERS,
        bmin[2] + VOXEL_SIZE_METERS,
    ];
    bmin[0] < aabb.max[0] - PLAYER_AABB_EPS
        && bmax[0] > aabb.min[0] + PLAYER_AABB_EPS
        && bmin[1] < aabb.max[1] - PLAYER_AABB_EPS
        && bmax[1] > aabb.min[1] + PLAYER_AABB_EPS
        && bmin[2] < aabb.max[2] - PLAYER_AABB_EPS
        && bmax[2] > aabb.min[2] + PLAYER_AABB_EPS
}

#[inline]
fn is_placeable_air(
    sample: &mut impl FnMut([i64; 3]) -> Option<VoxelSample>,
    coord: [i64; 3],
) -> bool {
    sample(coord).is_some_and(|s| s.block == BLOCK_AIR && !s.natural.is_inside())
}

/// 纯只读权威建造候选采样：经唯一权威体素只读路径取样，剔除已有硬方块、已有自然实体与玩家碰撞重叠格。
#[must_use]
pub fn sample_placement_candidates(
    world: &impl SimulationWorld,
    player_aabb_opt: Option<PlayerAabb>,
    content: &ContentRegistry,
    req: &PlacementRequest,
) -> PlacementPreview {
    let Some(item) = content.item_by_id(&req.item_id) else {
        return PlacementPreview::default();
    };
    let Some(place) = item.place.as_ref() else {
        return PlacementPreview::default();
    };
    if !place.supports(req.context.surface) {
        return PlacementPreview::default();
    }
    let Some(mat) = content.material(place.material_index) else {
        return PlacementPreview::default();
    };
    let valid_id = match req.context.surface {
        MaterialForm::Block => mat.block_id.is_some_and(|id| id.0 != 0),
        MaterialForm::Natural => mat.natural_id.is_some_and(|id| id.0 != 0),
    };
    if !valid_id {
        return PlacementPreview::default();
    }

    let candidates = generate_shape_voxels(req.anchor, req.place_normal, req.context);
    let mut cold_cache = None;
    let mut sample = |v: [i64; 3]| world.sample_voxel_cached(v, &mut cold_cache);
    let effective_voxels: Vec<[i64; 3]> = candidates
        .into_iter()
        .filter(|&v| {
            is_placeable_air(&mut sample, v)
                && player_aabb_opt.is_none_or(|aabb| !voxel_overlaps_player_aabb(v, aabb))
        })
        .collect();
    let cost = effective_voxels.len() as u32;
    PlacementPreview {
        effective_voxels,
        cost,
    }
}

/// 预览统一多形状建造：保证预览与 [`execute_placement_transaction`] 严格遵守 1:1 体素集合与成本契约。
#[must_use]
pub fn preview_placement(
    world: &impl SimulationWorld,
    player_aabb_opt: Option<PlayerAabb>,
    content: &ContentRegistry,
    req: &PlacementRequest,
) -> PlacementPreview {
    let mut preview = sample_placement_candidates(world, player_aabb_opt, content, req);
    if world.is_readonly() {
        preview.effective_voxels.clear();
        preview.cost = 0;
        return preview;
    }
    preview.cost = preview.effective_voxels.len() as u32;
    preview
}

#[derive(Clone, Copy)]
enum BatchMaterialId {
    Block(BlockId),
    Natural {
        id: NaturalId,
        anchor: [i64; 3],
        mode: NaturalPlacementMode,
    },
}

struct PreparedBatch {
    modified_chunks: Vec<(ChunkCoord, Arc<ChunkData>)>,
    dirty_set: HashSet<ChunkCoord>,
    modified_voxels: usize,
}

#[inline]
fn effective_natural_density(sample: VoxelSample) -> f32 {
    if sample.block != BLOCK_AIR {
        0.0
    } else {
        f32::from(sample.natural.density())
    }
}

fn adaptive_natural_density(
    sample: &mut impl FnMut([i64; 3]) -> Option<VoxelSample>,
    coord: [i64; 3],
) -> u8 {
    let mut total_w = 0.0_f32;
    let mut solid_w = 0.0_f32;
    let mut weighted_d = 0.0_f32;

    for dz in -1_i64..=1 {
        for dy in -1_i64..=1 {
            for dx in -1_i64..=1 {
                if dx == 0 && dy == 0 && dz == 0 {
                    continue;
                }
                let Some(nb) = checked_add_voxel(coord, [dx, dy, dz]) else {
                    continue;
                };
                let Some(s) = sample(nb) else {
                    continue;
                };
                let dist_sq = (dx * dx + dy * dy + dz * dz) as f32;
                let w = 1.0 / dist_sq.sqrt();
                let d = effective_natural_density(s);
                total_w += w;
                weighted_d += w * d;
                if s.natural.is_inside() || s.block != BLOCK_AIR {
                    solid_w += w;
                }
            }
        }
    }

    if total_w <= 0.0 || solid_w <= 0.0 {
        return 64;
    }

    let solid_ratio = (solid_w / total_w).clamp(0.0, 1.0);
    let avg_d = weighted_d / total_w;
    let surface_proximity =
        (1.0 - (avg_d - f32::from(NaturalSample::SURFACE)).abs() / 128.0).clamp(0.0, 1.0);

    let mut gx = 0.0_f32;
    let mut gy = 0.0_f32;
    let mut gz = 0.0_f32;
    if let (Some(px_c), Some(nx_c)) = (
        checked_add_voxel(coord, [1, 0, 0]),
        checked_add_voxel(coord, [-1, 0, 0]),
    ) && let (Some(px), Some(nx)) = (sample(px_c), sample(nx_c))
    {
        gx = effective_natural_density(px) - effective_natural_density(nx);
    }
    if let (Some(py_c), Some(ny_c)) = (
        checked_add_voxel(coord, [0, 1, 0]),
        checked_add_voxel(coord, [0, -1, 0]),
    ) && let (Some(py), Some(ny)) = (sample(py_c), sample(ny_c))
    {
        gy = effective_natural_density(py) - effective_natural_density(ny);
    }
    if let (Some(pz_c), Some(nz_c)) = (
        checked_add_voxel(coord, [0, 0, 1]),
        checked_add_voxel(coord, [0, 0, -1]),
    ) && let (Some(pz), Some(nz)) = (sample(pz_c), sample(nz_c))
    {
        gz = effective_natural_density(pz) - effective_natural_density(nz);
    }
    let grad_norm =
        ((gx * gx + gy * gy + gz * gz).sqrt() / (255.0 * 3.0_f32.sqrt())).clamp(0.0, 1.0);

    let offset = 24.0 + 48.0 * solid_ratio + 20.0 * (1.0 - grad_norm) * surface_proximity;
    (f32::from(NaturalSample::SURFACE) - offset)
        .round()
        .clamp(16.0, 112.0) as u8
}

#[inline]
fn flatten_natural_density(coord: [i64; 3], anchor: [i64; 3]) -> u8 {
    let dy = i128::from(coord[1]) - i128::from(anchor[1]);
    if dy <= -2 {
        0
    } else if dy == -1 {
        24
    } else if dy == 0 {
        96
    } else {
        (96 + dy.min(2) * 10) as u8
    }
}

fn build_batch_edits(
    world: &mut impl SimulationWorld,
    voxels: &[[i64; 3]],
    material: BatchMaterialId,
) -> Option<PreparedBatch> {
    let mut grouped: HashMap<ChunkCoord, Vec<(LocalPos, [i64; 3])>> = HashMap::new();
    for &coord in voxels {
        let cc = ChunkCoord::from_world_voxel(coord[0], coord[1], coord[2]);
        let lp = LocalPos::from_world_voxel(coord[0], coord[1], coord[2]);
        grouped.entry(cc).or_default().push((lp, coord));
    }

    let mut coords: Vec<ChunkCoord> = grouped.keys().copied().collect();
    coords.sort_unstable_by_key(|c| (c.z, c.y, c.x));

    let mut resolved_chunks: Vec<(ChunkCoord, Arc<ChunkData>)> = Vec::with_capacity(coords.len());
    for &cc in &coords {
        let chunk = world.resolve_chunk_for_edit(cc)?;
        resolved_chunks.push((cc, chunk));
    }

    let mut cold_cache = None;
    let mut sample_neighbor = |c: [i64; 3]| world.sample_voxel_cached(c, &mut cold_cache);

    let mut modified_chunks = Vec::with_capacity(resolved_chunks.len());
    let mut dirty_set = HashSet::new();
    let mut modified_voxels = 0_usize;
    let mut block_edits = Vec::new();
    let mut nat_edits = Vec::new();

    for (cc, chunk) in resolved_chunks {
        let mut locals = grouped.remove(&cc).unwrap_or_default();
        locals.sort_unstable_by_key(|(lp, _)| lp.index().linear());

        let mut editor = chunk.edit();
        let mut chunk_modified = 0_usize;
        let mut i = 0;

        while i < locals.len() {
            let (brick, _) = locals[i].0.index().split();
            block_edits.clear();
            nat_edits.clear();
            while i < locals.len() && locals[i].0.index().split().0 == brick {
                let (lp, world_coord) = locals[i];
                let idx = lp.index();
                let old = chunk.get(idx);
                if old.block == BLOCK_AIR && !old.natural.is_inside() {
                    let bv = idx.split().1;
                    match material {
                        BatchMaterialId::Block(block_id) => {
                            block_edits.push((bv, block_id));
                            dirty_set.extend(block_dirty_chunks(cc, lp));
                        }
                        BatchMaterialId::Natural { id, anchor, mode } => {
                            let sample = match mode {
                                NaturalPlacementMode::Standard => NaturalSample::saturated(id),
                                NaturalPlacementMode::Adaptive => {
                                    let d =
                                        adaptive_natural_density(&mut sample_neighbor, world_coord);
                                    let nz = NonZeroU16::new(id.0).expect("有效自然材质编号非零");
                                    NaturalSample::from_density(d, nz)
                                }
                                NaturalPlacementMode::Flatten => {
                                    let d = flatten_natural_density(world_coord, anchor);
                                    let nz = NonZeroU16::new(id.0).expect("有效自然材质编号非零");
                                    NaturalSample::from_density(d, nz)
                                }
                            };
                            nat_edits.push((bv, sample));
                            dirty_set.extend(natural_dirty_chunks(cc, lp));
                        }
                    }
                    chunk_modified += 1;
                }
                i += 1;
            }
            if !block_edits.is_empty() {
                editor.edit_block_brick(brick, &block_edits);
            }
            if !nat_edits.is_empty() {
                editor.edit_natural_brick(brick, &nat_edits);
            }
        }

        if chunk_modified > 0 {
            modified_chunks.push((cc, Arc::new(editor.finish_compacted())));
            modified_voxels += chunk_modified;
        }
    }

    Some(PreparedBatch {
        modified_chunks,
        dirty_set,
        modified_voxels,
    })
}

/// 原子执行多形状离散体素建造事务：先全量校验只读状态、能力、有效空气格与库存，再单批提交内存世界写入并标记脏集，最后扣减库存。
pub fn execute_placement_transaction(
    inventory: &mut SpatialInventory,
    play_mode: PlayMode,
    world: &mut impl SimulationWorld,
    player_aabb_opt: Option<PlayerAabb>,
    content: &ContentRegistry,
    req: &PlacementRequest,
) -> PlacementOutcome {
    if world.is_readonly() {
        return PlacementOutcome::NothingToPlace;
    }

    let Some(item) = content.item_by_id(&req.item_id) else {
        return PlacementOutcome::InvalidItem;
    };
    let Some(place) = item.place.as_ref() else {
        return PlacementOutcome::UnsupportedSurface;
    };
    if !place.supports(req.context.surface) {
        return PlacementOutcome::UnsupportedSurface;
    }
    let Some(mat) = content.material(place.material_index) else {
        return PlacementOutcome::InvalidItem;
    };
    let material = match req.context.surface {
        MaterialForm::Block => match mat.block_id.filter(|id| id.0 != 0) {
            Some(id) => BatchMaterialId::Block(id),
            None => return PlacementOutcome::UnsupportedSurface,
        },
        MaterialForm::Natural => match mat.natural_id.filter(|id| id.0 != 0) {
            Some(id) => BatchMaterialId::Natural {
                id,
                anchor: req.anchor,
                mode: req.context.natural_mode,
            },
            None => return PlacementOutcome::UnsupportedSurface,
        },
    };

    let preview = preview_placement(world, player_aabb_opt, content, req);
    if preview.cost == 0 {
        return PlacementOutcome::NothingToPlace;
    }

    if play_mode == PlayMode::Survival {
        let available = inventory.total_count(&req.item_id);
        if available < preview.cost {
            return PlacementOutcome::InsufficientResources {
                needed: preview.cost,
                available,
            };
        }
    }

    let Some(batch) = build_batch_edits(world, &preview.effective_voxels, material) else {
        return PlacementOutcome::NothingToPlace;
    };
    let edit_outcome = world.commit_chunk_batch(
        batch.modified_chunks,
        batch.dirty_set,
        batch.modified_voxels,
        &preview.effective_voxels,
    );
    let placed = edit_outcome.modified_voxels as u32;
    if placed == 0 {
        return PlacementOutcome::NothingToPlace;
    }

    let consumed = if play_mode == PlayMode::Survival {
        let ok = inventory.consume_item(&req.item_id, placed);
        debug_assert!(ok, "预校验库存充足后扣减绝不能失败");
        placed
    } else {
        0
    };

    PlacementOutcome::Placed {
        voxels_placed: placed,
        consumed,
        edit_outcome,
    }
}

#[cfg(test)]
mod tests {
    use voxel::ChunkIndex;

    use super::*;
    use crate::{inventory::MoveOutcome, world_access::test_world::MemoryWorld};

    fn sample_flat_world(grass_id: NaturalId) -> MemoryWorld {
        let mut world = MemoryWorld::default();
        let cc = ChunkCoord::new(0, 0, 0);
        let chunk = ChunkData::from_fn(|idx| {
            let [_, ly, _] = idx.coords();
            if ly <= 10 {
                VoxelSample {
                    natural: NaturalSample::saturated(grass_id),
                    ..VoxelSample::AIR
                }
            } else {
                VoxelSample::AIR
            }
        });
        world.insert_chunk(cc, chunk);
        world
    }

    fn solid_natural_snapshot(chunk: &ChunkData) -> Vec<(ChunkIndex, NaturalSample)> {
        ChunkIndex::all()
            .filter_map(|idx| {
                let nat = chunk.get(idx).natural;
                nat.is_inside().then_some((idx, nat))
            })
            .collect()
    }

    #[test]
    fn dock_reference_lifecycle_stack_moves_deplete_restock_drop_tool_and_unbind() {
        let reg = ContentRegistry::builtin_core();
        let mut inv = SpatialInventory::default();
        let mut dock = QuickAccessBar::default();
        assert_eq!(dock.slot_count(), DEFAULT_DOCK_SLOTS);

        assert_eq!(inv.add_item("core:rock", 120, reg), 0);
        let rock_a = inv.instances()[0].instance_id;
        let rock_b = inv.instances()[1].instance_id;
        assert!(dock.bind_type(
            0,
            "core:rock",
            PlacementContext::new(MaterialForm::Natural, PlacementShape::Sphere, 2, 0),
        ));
        assert!(dock.bind_type(
            1,
            "core:rock",
            PlacementContext::new(MaterialForm::Block, PlacementShape::Wall, 3, 1),
        ));
        assert!(dock.bind_type(
            2,
            "core:rock",
            PlacementContext::new(MaterialForm::Block, PlacementShape::Slab, 2, 2),
        ));

        assert_eq!(
            inv.move_or_merge(rock_b, 5, 3, false, reg),
            MoveOutcome::Moved
        );
        let split_id = inv.split_stack(rock_a, 40, reg).expect("split 40");
        assert_eq!(
            inv.move_or_merge(split_id, 6, 4, false, reg),
            MoveOutcome::Moved
        );
        for slot in 0..3 {
            let r = dock.resolve_slot(slot, &inv, reg);
            assert_eq!(r.status, DockSlotStatus::Ready);
            assert_eq!(r.available_count, 120);
            assert!((r.mining_speed - 1.0).abs() < 1e-6);
        }

        assert!(inv.consume_item("core:rock", 120));
        for slot in 0..3 {
            let r = dock.resolve_slot(slot, &inv, reg);
            assert_eq!(r.status, DockSlotStatus::Depleted);
            assert_eq!(r.available_count, 0);
        }
        assert_eq!(inv.add_item("core:rock", 25, reg), 0);
        for slot in 0..3 {
            let r = dock.resolve_slot(slot, &inv, reg);
            assert_eq!(r.status, DockSlotStatus::Ready);
            assert_eq!(r.available_count, 25);
        }

        assert_eq!(inv.add_item("core:stone_pick", 1, reg), 0);
        let pick_inst = inv
            .instances()
            .iter()
            .find(|i| i.item_id == "core:stone_pick")
            .unwrap()
            .clone();
        assert!(dock.bind_inventory_item(3, &pick_inst, reg));
        assert!(matches!(
            dock.entry(3).unwrap().target,
            DockTarget::Instance { instance_id, .. } if instance_id == pick_inst.instance_id
        ));
        assert_eq!(
            inv.move_or_merge(pick_inst.instance_id, 8, 5, true, reg),
            MoveOutcome::Moved
        );
        dock.select(3);
        assert_eq!(dock.resolve_active(&inv, reg).status, DockSlotStatus::Ready);
        assert!((dock.active_mining_speed(&inv, reg) - 2.5).abs() < 1e-6);

        assert!(inv.remove_instance(pick_inst.instance_id).is_some());
        assert_eq!(
            dock.resolve_active(&inv, reg).status,
            DockSlotStatus::MissingInstance
        );
        assert!((dock.active_mining_speed(&inv, reg) - 1.0).abs() < 1e-6);

        assert!(dock.unbind(0).is_some());
        assert_eq!(
            dock.resolve_slot(0, &inv, reg).status,
            DockSlotStatus::Empty
        );
        assert_eq!(inv.total_count("core:rock"), 25);

        assert_eq!(dock.auto_bind_default("core:rock", None, reg), None);
        assert_eq!(inv.add_item("core:sand", 4, reg), 0);
        assert_eq!(dock.auto_bind_default("core:sand", None, reg), Some(0));
        dock.select(0);
        dock.cycle(-1);
        assert_eq!(dock.active_slot(), DEFAULT_DOCK_SLOTS - 1);
        dock.cycle(1);
        assert_eq!(dock.active_slot(), 0);
    }

    #[test]
    fn shape_expansion_outward_invariants_and_atomic_placement_transaction() {
        let reg = ContentRegistry::builtin_core();
        let anchor = [10, 20, 30];
        for normal in [
            [0.0_f32, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ] {
            let n = dominant_normal_step(normal);
            for (shape, size, expected_len) in [
                (PlacementShape::Single, 3, 1_usize),
                (PlacementShape::Wall, 2, 4),
                (PlacementShape::Wall, 3, 9),
                (PlacementShape::Slab, 2, 4),
                (PlacementShape::Slab, 3, 9),
                (PlacementShape::Sphere, 1, 7),
                (PlacementShape::Sphere, 2, 33),
                (PlacementShape::Sphere, 3, 123),
            ] {
                let mut rot_sets = Vec::new();
                for rot in 0..4 {
                    let ctx = PlacementContext::new(MaterialForm::Block, shape, size, rot);
                    let vox = generate_shape_voxels(anchor, normal, ctx);
                    assert_eq!(vox.len(), expected_len);
                    let unique: HashSet<[i64; 3]> = vox.iter().copied().collect();
                    assert_eq!(unique.len(), vox.len());
                    assert!(unique.contains(&anchor));
                    for v in &vox {
                        let dot = (v[0] - anchor[0]) * n[0]
                            + (v[1] - anchor[1]) * n[1]
                            + (v[2] - anchor[2]) * n[2];
                        assert!(dot >= 0);
                    }
                    rot_sets.push(unique);
                }
                if shape == PlacementShape::Wall && size >= 2 {
                    assert_ne!(rot_sets[0], rot_sets[1]);
                    assert_ne!(rot_sets[0], rot_sets[2]);
                }
            }
        }

        let grass_id = reg.natural_id_by_name("core:grass").unwrap();
        let rock_id = reg.natural_id_by_name("core:rock").unwrap();
        let brick_id = reg.block_id_by_name("core:brick").unwrap();
        let mut world = sample_flat_world(grass_id);
        let cc = ChunkCoord::new(0, 0, 0);
        // 在球体候选域内预置 1 格实心草，验证预览与提交严禁覆写已有实体且精确扣减 6 格。
        world.set_voxel(
            [11, 12, 10],
            VoxelSample {
                natural: NaturalSample::saturated(grass_id),
                ..VoxelSample::AIR
            },
        );
        let original_solid = solid_natural_snapshot(world.chunk(cc).unwrap());
        let original_set: HashSet<ChunkIndex> = original_solid.iter().map(|&(i, _)| i).collect();

        let sphere_req = PlacementRequest {
            item_id: "core:rock".to_owned(),
            anchor: [10, 11, 10],
            place_normal: [0.0, 1.0, 0.0],
            context: PlacementContext::new(MaterialForm::Natural, PlacementShape::Sphere, 1, 0),
        };
        let preview = preview_placement(&world, None, reg, &sphere_req);
        assert_eq!(preview.cost, 6);
        assert_eq!(preview.effective_voxels.len(), 6);

        // 缺料严格拒绝，世界 0 改、库存 0 扣。
        let mut inv = SpatialInventory::default();
        assert_eq!(inv.add_item("core:rock", 5, reg), 0);
        let denied = execute_placement_transaction(
            &mut inv,
            PlayMode::Survival,
            &mut world,
            None,
            reg,
            &sphere_req,
        );
        assert!(matches!(
            denied,
            PlacementOutcome::InsufficientResources {
                needed: 6,
                available: 5
            }
        ));
        assert_eq!(world.commit_count, 0);
        assert_eq!(
            solid_natural_snapshot(world.chunk(cc).unwrap()),
            original_solid
        );

        // 补齐 1 个后提交成功，精确写入 6 格、原实体零改动。
        assert_eq!(inv.add_item("core:rock", 1, reg), 0);
        match execute_placement_transaction(
            &mut inv,
            PlayMode::Survival,
            &mut world,
            None,
            reg,
            &sphere_req,
        ) {
            PlacementOutcome::Placed {
                voxels_placed,
                consumed,
                edit_outcome,
            } => {
                assert_eq!(
                    (voxels_placed, consumed, edit_outcome.modified_voxels),
                    (6, 6, 6)
                );
            }
            other => panic!("unexpected placement outcome: {other:?}"),
        }
        assert_eq!(inv.total_count("core:rock"), 0);
        for (idx, nat) in original_solid {
            assert_eq!(world.chunk(cc).unwrap().get(idx).natural, nat);
        }
        for &v in &preview.effective_voxels {
            let s = world.sample_voxel(v).unwrap();
            assert!(s.natural.is_inside() && s.natural.material() == rock_id);
        }
        assert_eq!(
            solid_natural_snapshot(world.chunk(cc).unwrap()).len(),
            original_set.len() + 6
        );

        // 玩家 AABB 防自卡过滤 + 能力校验 + Creative 零扣料。
        let wall_anchor = [16, 15, 16];
        let wall_req = PlacementRequest {
            item_id: "core:brick".to_owned(),
            anchor: wall_anchor,
            place_normal: [0.0, 1.0, 0.0],
            context: PlacementContext::new(MaterialForm::Block, PlacementShape::Wall, 2, 0),
        };
        let char_feet = [
            wall_anchor[0] as f32 * VOXEL_SIZE_METERS + 0.10,
            wall_anchor[1] as f32 * VOXEL_SIZE_METERS,
            wall_anchor[2] as f32 * VOXEL_SIZE_METERS + 0.25,
        ];
        let aabb = PlayerAabb::from_character(&CharacterState::new(char_feet));
        let wall_preview = preview_placement(&world, Some(aabb), reg, &wall_req);
        assert_eq!(wall_preview.cost, 2);
        assert_eq!(inv.add_item("core:brick", 2, reg), 0);
        assert!(matches!(
            execute_placement_transaction(
                &mut inv,
                PlayMode::Survival,
                &mut world,
                Some(aabb),
                reg,
                &wall_req,
            ),
            PlacementOutcome::Placed {
                voxels_placed: 2,
                consumed: 2,
                ..
            }
        ));
        for &v in &wall_preview.effective_voxels {
            assert_eq!(world.sample_voxel(v).unwrap().block, brick_id);
        }

        // 只读态拒绝预览与提交。
        world.set_readonly(true);
        assert_eq!(preview_placement(&world, None, reg, &wall_req).cost, 0);
        assert!(matches!(
            execute_placement_transaction(
                &mut inv,
                PlayMode::Creative,
                &mut world,
                None,
                reg,
                &wall_req,
            ),
            PlacementOutcome::NothingToPlace
        ));
        world.set_readonly(false);

        let unsupported_req = PlacementRequest {
            item_id: "core:brick".to_owned(),
            anchor: wall_anchor,
            place_normal: [0.0, 1.0, 0.0],
            context: PlacementContext::new(MaterialForm::Natural, PlacementShape::Single, 1, 0),
        };
        assert!(matches!(
            execute_placement_transaction(
                &mut inv,
                PlayMode::Creative,
                &mut world,
                None,
                reg,
                &unsupported_req,
            ),
            PlacementOutcome::UnsupportedSurface
        ));
        let tool_req = PlacementRequest {
            item_id: "core:stone_pick".to_owned(),
            anchor: wall_anchor,
            place_normal: [0.0, 1.0, 0.0],
            context: PlacementContext::default(),
        };
        assert!(matches!(
            execute_placement_transaction(
                &mut inv,
                PlayMode::Creative,
                &mut world,
                None,
                reg,
                &tool_req,
            ),
            PlacementOutcome::UnsupportedSurface
        ));
    }

    #[test]
    fn adaptive_and_flatten_natural_modes_preserve_cost_and_smooth_densities() {
        let reg = ContentRegistry::builtin_core();
        let grass_id = reg.natural_id_by_name("core:grass").unwrap();
        let soil_id = reg.natural_id_by_name("core:soil").unwrap();
        let rock_id = reg.natural_id_by_name("core:rock").unwrap();
        let mut world = sample_flat_world(grass_id);
        let cc = ChunkCoord::new(0, 0, 0);
        let original_solid = solid_natural_snapshot(world.chunk(cc).unwrap());

        let adp_req = PlacementRequest {
            item_id: "core:soil".to_owned(),
            anchor: [10, 11, 10],
            place_normal: [0.0, 1.0, 0.0],
            context: PlacementContext::new(MaterialForm::Natural, PlacementShape::Slab, 2, 0)
                .with_natural_mode(NaturalPlacementMode::Adaptive),
        };
        let adp_preview = preview_placement(&world, None, reg, &adp_req);
        assert_eq!(adp_preview.cost, 4);
        let mut inv = SpatialInventory::default();
        assert_eq!(inv.add_item("core:soil", 16, reg), 0);
        assert!(matches!(
            execute_placement_transaction(
                &mut inv,
                PlayMode::Survival,
                &mut world,
                None,
                reg,
                &adp_req,
            ),
            PlacementOutcome::Placed {
                voxels_placed: 4,
                consumed: 4,
                ..
            }
        ));
        assert_eq!(inv.total_count("core:soil"), 12);
        for (idx, nat) in &original_solid {
            assert_eq!(world.chunk(cc).unwrap().get(*idx).natural, *nat);
        }
        for &v in &adp_preview.effective_voxels {
            let nat = world.sample_voxel(v).unwrap().natural;
            assert!(nat.is_inside() && nat.material() == soil_id);
            assert!((1..NaturalSample::SURFACE).contains(&nat.density()));
        }

        let flat_anchor = [20, 24, 20];
        let flat_req = PlacementRequest {
            item_id: "core:rock".to_owned(),
            anchor: flat_anchor,
            place_normal: [1.0, 0.0, 0.0],
            context: PlacementContext::new(MaterialForm::Natural, PlacementShape::Sphere, 1, 0)
                .with_natural_mode(NaturalPlacementMode::Flatten),
        };
        assert_eq!(inv.add_item("core:rock", 7, reg), 0);
        assert!(matches!(
            execute_placement_transaction(
                &mut inv,
                PlayMode::Survival,
                &mut world,
                None,
                reg,
                &flat_req,
            ),
            PlacementOutcome::Placed {
                voxels_placed: 7,
                consumed: 7,
                ..
            }
        ));
        let d_below = world
            .sample_voxel([flat_anchor[0] + 1, flat_anchor[1] - 1, flat_anchor[2]])
            .unwrap()
            .natural;
        let d_top = world
            .sample_voxel([flat_anchor[0] + 1, flat_anchor[1], flat_anchor[2]])
            .unwrap()
            .natural;
        let d_above = world
            .sample_voxel([flat_anchor[0] + 1, flat_anchor[1] + 1, flat_anchor[2]])
            .unwrap()
            .natural;
        for s in [d_below, d_top, d_above] {
            assert!(s.is_inside() && s.material() == rock_id);
        }
        assert!(d_below.density() < d_top.density());
        assert!(d_top.density() < d_above.density());
    }
}
