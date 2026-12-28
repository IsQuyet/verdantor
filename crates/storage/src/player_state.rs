//! 结构化玩家持久化数据模型、不变量校验与 TOML 编解码。

use std::{collections::HashSet, io};

use content::MaterialForm;
use serde::{Deserialize, Serialize};

/// 持久化空间背包默认列数。
pub const DEFAULT_PERSISTED_INVENTORY_WIDTH: u8 = 10;
/// 持久化空间背包默认行数。
pub const DEFAULT_PERSISTED_INVENTORY_HEIGHT: u8 = 8;
/// 持久化空间背包单轴允许的最大维度。
pub const MAX_PERSISTED_INVENTORY_DIM: u8 = 32;
/// 持久化快捷栏槽位数。
pub const PERSISTED_DOCK_SLOTS: usize = 8;
/// 持久化建造上下文尺寸上限。
pub const MAX_PERSISTED_PLACEMENT_SIZE: u8 = 3;
/// 持久化 SDF 塑形半径上限。
pub const MAX_PERSISTED_SCULPT_RADIUS: u8 = content::MAX_SCULPT_RADIUS;
/// 持久化 SDF 塑形强度档位上限（`0..=2`）。
pub const MAX_PERSISTED_SCULPT_STRENGTH: u8 = 2;

/// 持久化游玩模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PersistedPlayMode {
    #[default]
    Survival,
    Creative,
}

/// 持久化空间背包物品实例。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PersistedItemInstance {
    pub instance_id: u64,
    pub item_id: String,
    pub count: u32,
    pub x: u8,
    pub y: u8,
    pub rotated: bool,
}

/// 持久化多形状建造模板。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PersistedPlacementShape {
    #[default]
    Single,
    Wall,
    Slab,
    Sphere,
}

/// 持久化自然体素放置成形策略。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PersistedNaturalPlacementMode {
    #[default]
    Standard,
    Adaptive,
    Flatten,
}

/// 持久化快捷栏建造上下文预设。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PersistedPlacementContext {
    pub surface: MaterialForm,
    pub shape: PersistedPlacementShape,
    pub size: u8,
    pub rotation: u8,
    pub natural_mode: PersistedNaturalPlacementMode,
}

impl Default for PersistedPlacementContext {
    fn default() -> Self {
        Self {
            surface: MaterialForm::Block,
            shape: PersistedPlacementShape::Single,
            size: 1,
            rotation: 0,
            natural_mode: PersistedNaturalPlacementMode::Standard,
        }
    }
}

/// 持久化 SDF 塑形模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PersistedSculptMode {
    #[default]
    Smooth,
    Sharpen,
}

/// 持久化 SDF 塑形参数预设。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PersistedSculptContext {
    pub mode: PersistedSculptMode,
    pub radius: u8,
    pub strength: u8,
}

impl Default for PersistedSculptContext {
    fn default() -> Self {
        Self {
            mode: PersistedSculptMode::Smooth,
            radius: 1,
            strength: 1,
        }
    }
}

/// 持久化快捷栏纯引用目标。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PersistedDockTarget {
    ItemType { item_id: String },
    Instance { instance_id: u64, item_id: String },
}

/// 持久化单个快捷栏槽位条目。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PersistedDockEntry {
    pub slot: u8,
    pub target: PersistedDockTarget,
    pub context: PersistedPlacementContext,
    pub sculpt: PersistedSculptContext,
}

/// 持久化快捷栏状态。
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PersistedDockState {
    pub active_slot: u8,
    pub entries: Vec<PersistedDockEntry>,
}

/// 写入 `world.redb` `player_state` 表的结构化权威玩家状态。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PersistedPlayerState {
    pub play_mode: PersistedPlayMode,
    pub inventory_width: u8,
    pub inventory_height: u8,
    pub next_instance_id: u64,
    pub instances: Vec<PersistedItemInstance>,
    pub dock: PersistedDockState,
}

impl Default for PersistedPlayerState {
    fn default() -> Self {
        Self {
            play_mode: PersistedPlayMode::Survival,
            inventory_width: DEFAULT_PERSISTED_INVENTORY_WIDTH,
            inventory_height: DEFAULT_PERSISTED_INVENTORY_HEIGHT,
            next_instance_id: 1,
            instances: Vec::new(),
            dock: PersistedDockState::default(),
        }
    }
}

impl PersistedPlayerState {
    /// 校验结构化玩家状态的维度、编号唯一性、槽位边界与参数范围不变量。
    pub fn validate(&self, err_kind: io::ErrorKind) -> io::Result<()> {
        let invalid = |msg: String| io::Error::new(err_kind, msg);

        if self.inventory_width == 0
            || self.inventory_height == 0
            || self.inventory_width > MAX_PERSISTED_INVENTORY_DIM
            || self.inventory_height > MAX_PERSISTED_INVENTORY_DIM
        {
            return Err(invalid(format!(
                "invalid player_state inventory dimensions {}x{}",
                self.inventory_width, self.inventory_height
            )));
        }
        if self.next_instance_id == 0 {
            return Err(invalid(
                "player_state next_instance_id must be non-zero".to_owned(),
            ));
        }

        let mut seen_ids = HashSet::with_capacity(self.instances.len());
        for inst in &self.instances {
            if inst.instance_id == 0 || inst.instance_id >= self.next_instance_id {
                return Err(invalid(format!(
                    "player_state instance_id {} out of range 1..{}",
                    inst.instance_id, self.next_instance_id
                )));
            }
            if !seen_ids.insert(inst.instance_id) {
                return Err(invalid(format!(
                    "duplicate player_state instance_id {}",
                    inst.instance_id
                )));
            }
            if inst.item_id.trim().is_empty() || inst.count == 0 {
                return Err(invalid(format!(
                    "player_state instance {} has empty item_id or zero count",
                    inst.instance_id
                )));
            }
            if inst.x >= self.inventory_width || inst.y >= self.inventory_height {
                return Err(invalid(format!(
                    "player_state instance {} ('{}') origin ({}, {}) out of bounds {}x{}",
                    inst.instance_id,
                    inst.item_id,
                    inst.x,
                    inst.y,
                    self.inventory_width,
                    self.inventory_height
                )));
            }
        }

        if usize::from(self.dock.active_slot) >= PERSISTED_DOCK_SLOTS {
            return Err(invalid(format!(
                "player_state dock active_slot {} out of range 0..{PERSISTED_DOCK_SLOTS}",
                self.dock.active_slot
            )));
        }
        let mut seen_slots = HashSet::with_capacity(self.dock.entries.len());
        for entry in &self.dock.entries {
            if usize::from(entry.slot) >= PERSISTED_DOCK_SLOTS {
                return Err(invalid(format!(
                    "player_state dock slot {} out of range 0..{PERSISTED_DOCK_SLOTS}",
                    entry.slot
                )));
            }
            if !seen_slots.insert(entry.slot) {
                return Err(invalid(format!(
                    "duplicate player_state dock slot {}",
                    entry.slot
                )));
            }
            match &entry.target {
                PersistedDockTarget::ItemType { item_id } => {
                    if item_id.trim().is_empty() {
                        return Err(invalid(format!(
                            "player_state dock slot {} has empty item_id",
                            entry.slot
                        )));
                    }
                }
                PersistedDockTarget::Instance {
                    instance_id,
                    item_id,
                } => {
                    if *instance_id == 0 || item_id.trim().is_empty() {
                        return Err(invalid(format!(
                            "player_state dock slot {} has invalid instance reference",
                            entry.slot
                        )));
                    }
                }
            }
            let ctx = entry.context;
            if ctx.size == 0 || ctx.size > MAX_PERSISTED_PLACEMENT_SIZE {
                return Err(invalid(format!(
                    "player_state dock slot {} placement size {} out of range 1..={MAX_PERSISTED_PLACEMENT_SIZE}",
                    entry.slot, ctx.size
                )));
            }
            if ctx.shape == PersistedPlacementShape::Single && ctx.size != 1 {
                return Err(invalid(format!(
                    "player_state dock slot {} single shape requires size 1, got {}",
                    entry.slot, ctx.size
                )));
            }
            if ctx.rotation >= 4 {
                return Err(invalid(format!(
                    "player_state dock slot {} rotation {} out of range 0..4",
                    entry.slot, ctx.rotation
                )));
            }
            let sculpt = entry.sculpt;
            if sculpt.radius == 0 || sculpt.radius > MAX_PERSISTED_SCULPT_RADIUS {
                return Err(invalid(format!(
                    "player_state dock slot {} sculpt radius {} out of range 1..={MAX_PERSISTED_SCULPT_RADIUS}",
                    entry.slot, sculpt.radius
                )));
            }
            if sculpt.strength > MAX_PERSISTED_SCULPT_STRENGTH {
                return Err(invalid(format!(
                    "player_state dock slot {} sculpt strength {} out of range 0..={MAX_PERSISTED_SCULPT_STRENGTH}",
                    entry.slot, sculpt.strength
                )));
            }
        }
        Ok(())
    }

    /// 校验并将结构化玩家状态编码为 UTF-8 TOML 字节载荷。
    pub(crate) fn encode_toml(&self) -> io::Result<Vec<u8>> {
        self.validate(io::ErrorKind::InvalidInput)?;
        toml::to_string_pretty(self)
            .map(String::into_bytes)
            .map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("failed to serialize player_state: {e}"),
                )
            })
    }

    /// 解析 UTF-8 TOML 载荷并执行结构化不变量校验。
    pub(crate) fn decode_toml(bytes: &[u8]) -> io::Result<Self> {
        let text = std::str::from_utf8(bytes).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid player_state UTF-8 payload",
            )
        })?;
        let state: Self = toml::from_str(text).map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("failed to parse player_state TOML: {e}"),
            )
        })?;
        state.validate(io::ErrorKind::InvalidData)?;
        Ok(state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_state() -> PersistedPlayerState {
        PersistedPlayerState {
            play_mode: PersistedPlayMode::Creative,
            inventory_width: 10,
            inventory_height: 8,
            next_instance_id: 4,
            instances: vec![
                PersistedItemInstance {
                    instance_id: 1,
                    item_id: "core:rock".to_owned(),
                    count: 40,
                    x: 0,
                    y: 0,
                    rotated: false,
                },
                PersistedItemInstance {
                    instance_id: 2,
                    item_id: "core:brick".to_owned(),
                    count: 12,
                    x: 7,
                    y: 4,
                    rotated: true,
                },
                PersistedItemInstance {
                    instance_id: 3,
                    item_id: "core:terrain_shaper".to_owned(),
                    count: 1,
                    x: 2,
                    y: 1,
                    rotated: false,
                },
            ],
            dock: PersistedDockState {
                active_slot: 4,
                entries: vec![
                    PersistedDockEntry {
                        slot: 0,
                        target: PersistedDockTarget::ItemType {
                            item_id: "core:rock".to_owned(),
                        },
                        context: PersistedPlacementContext {
                            surface: MaterialForm::Natural,
                            shape: PersistedPlacementShape::Sphere,
                            size: 2,
                            rotation: 0,
                            natural_mode: PersistedNaturalPlacementMode::Adaptive,
                        },
                        sculpt: PersistedSculptContext::default(),
                    },
                    PersistedDockEntry {
                        slot: 4,
                        target: PersistedDockTarget::Instance {
                            instance_id: 3,
                            item_id: "core:terrain_shaper".to_owned(),
                        },
                        context: PersistedPlacementContext {
                            surface: MaterialForm::Block,
                            shape: PersistedPlacementShape::Single,
                            size: 1,
                            rotation: 3,
                            natural_mode: PersistedNaturalPlacementMode::Flatten,
                        },
                        sculpt: PersistedSculptContext {
                            mode: PersistedSculptMode::Sharpen,
                            radius: 2,
                            strength: 2,
                        },
                    },
                ],
            },
        }
    }

    #[test]
    fn structured_player_state_roundtrips_toml_and_defaults() {
        let default_state = PersistedPlayerState::default();
        let default_bytes = default_state.encode_toml().unwrap();
        assert_eq!(
            PersistedPlayerState::decode_toml(&default_bytes).unwrap(),
            default_state
        );

        let rich = sample_state();
        let bytes = rich.encode_toml().unwrap();
        assert_eq!(PersistedPlayerState::decode_toml(&bytes).unwrap(), rich);
    }

    #[test]
    fn structured_player_state_rejects_unknown_fields_and_invalid_invariants() {
        let with_unknown = br#"
play_mode = "survival"
inventory_width = 10
inventory_height = 8
next_instance_id = 1
instances = []
legacy_field = true

[dock]
active_slot = 0
entries = []
"#;
        assert_eq!(
            PersistedPlayerState::decode_toml(with_unknown)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );

        let mut bad_dim = sample_state();
        bad_dim.inventory_width = 0;
        assert_eq!(
            bad_dim.encode_toml().unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );

        let mut dup_id = sample_state();
        dup_id.instances[1].instance_id = dup_id.instances[0].instance_id;
        assert!(dup_id.encode_toml().is_err());

        let mut oob_inst = sample_state();
        oob_inst.instances[0].x = oob_inst.inventory_width;
        assert!(oob_inst.encode_toml().is_err());

        let mut dup_slot = sample_state();
        dup_slot.dock.entries[1].slot = dup_slot.dock.entries[0].slot;
        assert!(dup_slot.encode_toml().is_err());

        let mut bad_active = sample_state();
        bad_active.dock.active_slot = PERSISTED_DOCK_SLOTS as u8;
        assert!(bad_active.encode_toml().is_err());

        let mut bad_single_size = sample_state();
        bad_single_size.dock.entries[1].context.size = 2;
        assert!(bad_single_size.encode_toml().is_err());

        let mut bad_rot = sample_state();
        bad_rot.dock.entries[0].context.rotation = 4;
        assert!(bad_rot.encode_toml().is_err());

        let mut bad_sculpt_radius = sample_state();
        bad_sculpt_radius.dock.entries[1].sculpt.radius = MAX_PERSISTED_SCULPT_RADIUS + 1;
        assert!(bad_sculpt_radius.encode_toml().is_err());

        let mut bad_sculpt_strength = sample_state();
        bad_sculpt_strength.dock.entries[1].sculpt.strength = MAX_PERSISTED_SCULPT_STRENGTH + 1;
        assert!(bad_sculpt_strength.encode_toml().is_err());
    }
}
