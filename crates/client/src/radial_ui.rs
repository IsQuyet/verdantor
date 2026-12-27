use std::borrow::Cow;
use std::f32::consts::TAU;
use std::sync::Arc;

use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy::text::FontSize;
use bevy::ui::RelativeCursorPosition;
use bevy::window::PrimaryWindow;
use world::{
    DEFAULT_DOCK_SLOTS, DockSlotStatus, MaterialForm, NaturalPlacementMode, PlacementShape,
    ResolvedDockSlot, SculptMode,
};

use crate::dock_ui::{
    SLOT_ACTIVE_BG, SLOT_DEPLETED_BG, SLOT_HOVER_BG, SLOT_IDLE_BG, SLOT_IDLE_BORDER,
    SLOT_MISSING_BORDER, TEXT_ERR, format_dock_meta, reset_rel_if_set, short_name,
};
use crate::editing::EditState;
use crate::inventory_ui::PlayerInventory;
use crate::menu::{
    ACCENT_BORDER, BTN_PRESS_BG, CARD_BG, CARD_BORDER, GameMode, MenuStep, OVERLAY_BG,
    PauseMenuState, TEXT_MUTED, TEXT_PRIMARY, UiPage, set_flex_vis, set_text,
};
use renderer::camera::CameraState;

/// 轮盘中心取消死区半径（像素）。
pub(crate) const RADIAL_DEADZONE_PX: f32 = 28.0;

const WHEEL_SIZE_PX: f32 = 560.0;
const RING_RADIUS_PX: f32 = 195.0;
const SECTOR_W_PX: f32 = 114.0;
const SECTOR_H_PX: f32 = 66.0;
const HUB_DIAMETER_PX: f32 = 188.0;

#[derive(Resource, Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RadialWheelState {
    pub(crate) hovered_slot: Option<usize>,
}

#[derive(Component)]
pub(crate) struct RadialWheelOverlay;

#[derive(Component, Clone, Copy)]
pub(crate) struct RadialSectorButton(pub(crate) usize);

#[derive(Component, Clone, Copy)]
struct RadialSectorSwatch(usize);

#[derive(Component)]
struct RadialCenterHub;

#[derive(Component, Clone, Copy, PartialEq, Eq)]
enum RadialTextSlot {
    Title(usize),
    Meta(usize),
    Qty(usize),
    CenterTitle,
    CenterMeta,
    CenterHint,
}

pub struct RadialUiPlugin;

impl Plugin for RadialUiPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<RadialWheelState>().add_systems(
            Update,
            (
                handle_radial_wheel.in_set(MenuStep::HandleDock),
                sync_radial_wheel.in_set(MenuStep::Sync),
            ),
        );
        app.add_systems(Startup, spawn_radial_wheel);
    }
}

/// 由屏幕中心偏移量计算极角扇区索引（顶部 `12` 点钟方向为槽位 `0`，顺时针 `0..8`；死区内返回 `None`）。
#[inline]
#[must_use]
pub(crate) fn polar_sector_from_offset(offset: Vec2, deadzone_px: f32) -> Option<usize> {
    if !offset.is_finite() || offset.length_squared() <= deadzone_px * deadzone_px {
        return None;
    }
    let step = TAU / DEFAULT_DOCK_SLOTS as f32;
    let cw = offset.x.atan2(-offset.y).rem_euclid(TAU);
    let idx = ((cw + step * 0.5).rem_euclid(TAU) / step).floor() as usize;
    Some(idx % DEFAULT_DOCK_SLOTS)
}

fn spawn_radial_wheel(
    mut commands: Commands,
    cam_state: Res<CameraState>,
    menu: Res<PauseMenuState>,
) {
    if !cam_state.interactive {
        return;
    }
    let show = menu.active_page() == Some(UiPage::RadialWheel);
    commands
        .spawn((
            RadialWheelOverlay,
            GlobalZIndex(22),
            if show {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            },
            Node {
                display: if show { Display::Flex } else { Display::None },
                position_type: PositionType::Absolute,
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            BackgroundColor(OVERLAY_BG),
        ))
        .with_children(|root| {
            root.spawn(Node {
                position_type: PositionType::Relative,
                width: Val::Px(WHEEL_SIZE_PX),
                height: Val::Px(WHEEL_SIZE_PX),
                ..default()
            })
            .with_children(|wheel| {
                let half = WHEEL_SIZE_PX * 0.5;
                let hub_offset = half - HUB_DIAMETER_PX * 0.5;
                wheel
                    .spawn((
                        RadialCenterHub,
                        Node {
                            position_type: PositionType::Absolute,
                            left: Val::Px(hub_offset),
                            top: Val::Px(hub_offset),
                            width: Val::Px(HUB_DIAMETER_PX),
                            height: Val::Px(HUB_DIAMETER_PX),
                            padding: UiRect::all(Val::Px(14.0)),
                            flex_direction: FlexDirection::Column,
                            justify_content: JustifyContent::Center,
                            align_items: AlignItems::Center,
                            row_gap: Val::Px(6.0),
                            border: UiRect::all(Val::Px(1.5)),
                            border_radius: BorderRadius::all(Val::Px(HUB_DIAMETER_PX * 0.5)),
                            ..default()
                        },
                        BackgroundColor(CARD_BG),
                        BorderColor::all(CARD_BORDER),
                    ))
                    .with_children(|hub| {
                        hub.spawn((
                            RadialTextSlot::CenterTitle,
                            Text::new("RADIAL DOCK"),
                            TextFont::from_font_size(FontSize::Px(14.0)),
                            TextColor(TEXT_PRIMARY),
                        ));
                        hub.spawn((
                            RadialTextSlot::CenterMeta,
                            Text::new("Move >28px to pick"),
                            TextFont::from_font_size(FontSize::Px(11.0)),
                            TextColor(TEXT_MUTED),
                        ));
                        hub.spawn((
                            RadialTextSlot::CenterHint,
                            Text::new("Release Tab / Esc to cancel"),
                            TextFont::from_font_size(FontSize::Px(10.0)),
                            TextColor(TEXT_MUTED),
                        ));
                    });

                for slot in 0..DEFAULT_DOCK_SLOTS {
                    let angle = (slot as f32) * (TAU / DEFAULT_DOCK_SLOTS as f32);
                    let cx = half + RING_RADIUS_PX * angle.sin();
                    let cy = half - RING_RADIUS_PX * angle.cos();
                    wheel
                        .spawn((
                            RadialSectorButton(slot),
                            RelativeCursorPosition::default(),
                            Node {
                                position_type: PositionType::Absolute,
                                left: Val::Px(cx - SECTOR_W_PX * 0.5),
                                top: Val::Px(cy - SECTOR_H_PX * 0.5),
                                width: Val::Px(SECTOR_W_PX),
                                height: Val::Px(SECTOR_H_PX),
                                padding: UiRect::axes(Val::Px(8.0), Val::Px(6.0)),
                                flex_direction: FlexDirection::Column,
                                justify_content: JustifyContent::SpaceBetween,
                                align_items: AlignItems::Stretch,
                                border: UiRect::all(Val::Px(1.5)),
                                border_radius: BorderRadius::all(Val::Px(7.0)),
                                ..default()
                            },
                            BackgroundColor(SLOT_IDLE_BG),
                            BorderColor::all(SLOT_IDLE_BORDER),
                        ))
                        .with_children(|cell| {
                            cell.spawn((
                                RadialSectorSwatch(slot),
                                Node {
                                    width: Val::Percent(100.0),
                                    height: Val::Px(3.0),
                                    border_radius: BorderRadius::all(Val::Px(2.0)),
                                    ..default()
                                },
                                BackgroundColor(Color::srgba(0.20, 0.26, 0.34, 0.45)),
                            ));
                            cell.spawn((
                                RadialTextSlot::Title(slot),
                                Text::new(format!("[{}] Empty", slot + 1)),
                                TextFont::from_font_size(FontSize::Px(12.0)),
                                TextColor(TEXT_MUTED),
                            ));
                            cell.spawn(Node {
                                flex_direction: FlexDirection::Row,
                                justify_content: JustifyContent::SpaceBetween,
                                align_items: AlignItems::Center,
                                ..default()
                            })
                            .with_children(|bottom| {
                                bottom.spawn((
                                    RadialTextSlot::Meta(slot),
                                    Text::new("--"),
                                    TextFont::from_font_size(FontSize::Px(10.0)),
                                    TextColor(TEXT_MUTED),
                                ));
                                bottom.spawn((
                                    RadialTextSlot::Qty(slot),
                                    Text::new(""),
                                    TextFont::from_font_size(FontSize::Px(11.0)),
                                    TextColor(TEXT_PRIMARY),
                                ));
                            });
                        });
                }
            });
        });
}

#[expect(
    clippy::too_many_arguments,
    reason = "轮盘输入处理需要统一读取键鼠、窗口光标坐标与共有 Dock 状态"
)]
fn handle_radial_wheel(
    keys: Res<ButtonInput<KeyCode>>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    mut cam_state: ResMut<CameraState>,
    mut menu: ResMut<PauseMenuState>,
    mut inventory: ResMut<PlayerInventory>,
    mut radial: ResMut<RadialWheelState>,
    sectors: Query<(&RadialSectorButton, &RelativeCursorPosition)>,
    mut primary: Query<&mut Window, With<PrimaryWindow>>,
) {
    if !cam_state.interactive || menu.active_page() != Some(UiPage::RadialWheel) {
        if radial.hovered_slot.is_some() {
            radial.hovered_slot = None;
        }
        return;
    }

    let card_hovered = sectors
        .iter()
        .find(|(_, rel)| rel.cursor_over)
        .map(|(btn, _)| btn.0);
    let polar_hovered = primary.single().ok().and_then(|win| {
        if win.width() <= 0.0 || win.height() <= 0.0 {
            return None;
        }
        let cursor = win.cursor_position()?;
        let center = Vec2::new(win.width() * 0.5, win.height() * 0.5);
        polar_sector_from_offset(cursor - center, RADIAL_DEADZONE_PX)
    });
    let hovered = card_hovered.or(polar_hovered);
    if radial.hovered_slot != hovered {
        radial.hovered_slot = hovered;
    }

    if menu.window_unfocused || menu.nav.input_consumed_this_frame {
        return;
    }

    let left_held = mouse_buttons.pressed(MouseButton::Left);
    if keys.just_released(KeyCode::Tab) {
        if let Some(slot) = hovered {
            let _ = inventory.profile.dock.select(slot);
        }
        let mut win = primary.single_mut().ok();
        menu.enter_playing(&mut cam_state, win.as_deref_mut(), left_held);
        radial.hovered_slot = None;
        return;
    }

    if menu.nav.can_process_click(&mouse_buttons)
        && let Some(slot) = hovered
    {
        menu.nav.consume_click();
        let _ = inventory.profile.dock.select(slot);
        let mut win = primary.single_mut().ok();
        menu.enter_playing(&mut cam_state, win.as_deref_mut(), left_held);
        radial.hovered_slot = None;
    }
}

type RadialOverlayQ<'w, 's> = Query<
    'w,
    's,
    (&'static mut Node, &'static mut Visibility),
    (With<RadialWheelOverlay>, Without<RadialCenterHub>),
>;
type RadialSectorBtnQ<'w, 's> = Query<
    'w,
    's,
    (
        &'static RadialSectorButton,
        &'static mut RelativeCursorPosition,
        &'static mut BackgroundColor,
        &'static mut BorderColor,
    ),
    (Without<RadialSectorSwatch>, Without<RadialCenterHub>),
>;
type RadialSwatchQ<'w, 's> = Query<
    'w,
    's,
    (&'static RadialSectorSwatch, &'static mut BackgroundColor),
    (Without<RadialSectorButton>, Without<RadialCenterHub>),
>;
type RadialHubQ<'w, 's> =
    Query<'w, 's, &'static mut BorderColor, (With<RadialCenterHub>, Without<RadialSectorButton>)>;
type RadialTextQ<'w, 's> = Query<
    'w,
    's,
    (
        &'static RadialTextSlot,
        &'static mut Text,
        &'static mut TextColor,
    ),
>;

#[derive(SystemParam)]
struct RadialUiNodes<'w, 's> {
    overlay: RadialOverlayQ<'w, 's>,
    sectors: RadialSectorBtnQ<'w, 's>,
    swatches: RadialSwatchQ<'w, 's>,
    hub: RadialHubQ<'w, 's>,
    texts: RadialTextQ<'w, 's>,
}

#[derive(Default)]
struct RadialSyncCache {
    initialized: bool,
    last_show: bool,
    route_key: Option<(GameMode, Option<UiPage>, u64)>,
    registry_epoch: u64,
    registry_ptr: usize,
    last_hovered_slot: Option<usize>,
    last_visual_left_held: bool,
}

#[derive(SystemParam)]
struct RadialSyncSources<'w> {
    mouse_buttons: Res<'w, ButtonInput<MouseButton>>,
    cam_state: Res<'w, CameraState>,
    menu: Res<'w, PauseMenuState>,
    edit_state: Res<'w, EditState>,
    inventory: Res<'w, PlayerInventory>,
    radial: Res<'w, RadialWheelState>,
}

fn sync_radial_wheel(
    src: RadialSyncSources,
    mut cache: Local<RadialSyncCache>,
    mut ui: RadialUiNodes,
) {
    if !src.cam_state.interactive {
        return;
    }

    let active_page = src.menu.active_page();
    let show = active_page == Some(UiPage::RadialWheel);
    let route_key = (src.menu.mode, active_page, src.menu.nav.route_epoch);
    let route_changed = cache.route_key != Some(route_key);
    cache.route_key = Some(route_key);

    if !show {
        if !cache.initialized || cache.last_show || route_changed {
            if let Ok((mut node, mut vis)) = ui.overlay.single_mut() {
                set_flex_vis(&mut node, &mut vis, false);
            }
            for (_, mut rel, _, _) in &mut ui.sectors {
                reset_rel_if_set(&mut rel);
            }
            cache.initialized = true;
            cache.last_show = false;
            cache.last_hovered_slot = None;
            cache.last_visual_left_held = false;
        }
        return;
    }

    if (!cache.initialized || !cache.last_show)
        && let Ok((mut node, mut vis)) = ui.overlay.single_mut()
    {
        set_flex_vis(&mut node, &mut vis, true);
    }

    let content = src.edit_state.registry();
    let registry_epoch = src.edit_state.registry_epoch();
    let registry_ptr = Arc::as_ptr(content) as usize;
    let registry_changed = !cache.initialized
        || cache.registry_epoch != registry_epoch
        || cache.registry_ptr != registry_ptr;
    cache.registry_epoch = registry_epoch;
    cache.registry_ptr = registry_ptr;

    let inv_changed = src.inventory.is_changed();
    let visual_left_held =
        src.mouse_buttons.pressed(MouseButton::Left) && !src.menu.nav.await_left_release;
    let hovered = src.radial.hovered_slot;
    let data_dirty =
        !cache.initialized || !cache.last_show || route_changed || inv_changed || registry_changed;
    let hover_dirty = data_dirty
        || cache.last_hovered_slot != hovered
        || cache.last_visual_left_held != visual_left_held;

    if !hover_dirty {
        cache.initialized = true;
        cache.last_show = true;
        return;
    }

    let dock = &src.inventory.profile.dock;
    let bag = &src.inventory.profile.inventory;
    let is_creative = src.inventory.is_creative();
    let active_slot = dock.active_slot();
    let resolved_slots: [ResolvedDockSlot<'_>; DEFAULT_DOCK_SLOTS] =
        std::array::from_fn(|slot| dock.resolve_slot(slot, bag, content));

    for (btn, mut rel, mut bg, mut border) in &mut ui.sectors {
        if route_changed {
            reset_rel_if_set(&mut rel);
        }
        let r = &resolved_slots[btn.0];
        let is_hovered = hovered == Some(btn.0);
        let is_active = btn.0 == active_slot;
        let next_bg = if is_hovered && visual_left_held {
            BTN_PRESS_BG
        } else if is_hovered {
            SLOT_HOVER_BG
        } else if is_active {
            SLOT_ACTIVE_BG
        } else if r.status == DockSlotStatus::Depleted && !is_creative {
            SLOT_DEPLETED_BG
        } else {
            SLOT_IDLE_BG
        };
        let next_border = BorderColor::all(if is_hovered || is_active {
            ACCENT_BORDER
        } else if matches!(
            r.status,
            DockSlotStatus::MissingInstance | DockSlotStatus::UnknownItem
        ) {
            SLOT_MISSING_BORDER
        } else {
            SLOT_IDLE_BORDER
        });
        if bg.0 != next_bg {
            bg.0 = next_bg;
        }
        if *border != next_border {
            *border = next_border;
        }
    }

    if let Ok(mut hub_border) = ui.hub.single_mut() {
        let target = BorderColor::all(if hovered.is_some() {
            ACCENT_BORDER
        } else {
            CARD_BORDER
        });
        if *hub_border != target {
            *hub_border = target;
        }
    }

    if data_dirty {
        for (swatch, mut bg) in &mut ui.swatches {
            let r = &resolved_slots[swatch.0];
            let next_color = match (r.item_def, r.status) {
                (Some(def), DockSlotStatus::Depleted) if !is_creative => {
                    let [r, g, b] = def.swatch_color;
                    Color::srgba(r * 0.45, g * 0.45, b * 0.45, 0.55)
                }
                (Some(_), DockSlotStatus::MissingInstance | DockSlotStatus::UnknownItem) => {
                    SLOT_MISSING_BORDER
                }
                (Some(def), _) => {
                    let [r, g, b] = def.swatch_color;
                    Color::srgba(r * 0.8 + 0.12, g * 0.8 + 0.12, b * 0.8 + 0.12, 0.96)
                }
                (None, _) => Color::srgba(0.20, 0.26, 0.34, 0.35),
            };
            if bg.0 != next_color {
                bg.0 = next_color;
            }
        }
    }

    let (center_title, center_meta, center_hint) = format_center_summary(
        hovered,
        &resolved_slots[active_slot],
        hovered.map(|s| &resolved_slots[s]),
        is_creative,
    );

    for (text_slot, mut text, mut color) in &mut ui.texts {
        match *text_slot {
            RadialTextSlot::CenterTitle => set_text(&mut text, &center_title),
            RadialTextSlot::CenterMeta => set_text(&mut text, &center_meta),
            RadialTextSlot::CenterHint => set_text(&mut text, center_hint),
            RadialTextSlot::Title(slot) if data_dirty => {
                let r = &resolved_slots[slot];
                let label = match r.item_def {
                    Some(def) => format!("[{}] {}", slot + 1, short_name(&def.display_name)),
                    None => match r.entry {
                        Some(e) => format!("[{}] {}", slot + 1, e.target.item_id()),
                        None => format!("[{}] Empty", slot + 1),
                    },
                };
                set_text(&mut text, &label);
                let next_color = match r.status {
                    DockSlotStatus::Empty => TEXT_MUTED,
                    DockSlotStatus::Depleted if !is_creative => TEXT_MUTED,
                    DockSlotStatus::MissingInstance | DockSlotStatus::UnknownItem => TEXT_ERR,
                    _ => TEXT_PRIMARY,
                };
                if color.0 != next_color {
                    color.0 = next_color;
                }
            }
            RadialTextSlot::Meta(slot) if data_dirty => {
                set_text(&mut text, &format_dock_meta(&resolved_slots[slot]));
                if color.0 != TEXT_MUTED {
                    color.0 = TEXT_MUTED;
                }
            }
            RadialTextSlot::Qty(slot) if data_dirty => {
                let r = &resolved_slots[slot];
                let (qty_str, qty_color): (Cow<'static, str>, Color) = match r.status {
                    DockSlotStatus::Empty => (Cow::Borrowed(""), TEXT_MUTED),
                    DockSlotStatus::MissingInstance => (Cow::Borrowed("MISS"), TEXT_ERR),
                    DockSlotStatus::UnknownItem => (Cow::Borrowed("ERR"), TEXT_ERR),
                    _ if is_creative => (Cow::Borrowed("INF"), TEXT_PRIMARY),
                    DockSlotStatus::Depleted => (Cow::Borrowed("x0"), TEXT_MUTED),
                    DockSlotStatus::Ready => {
                        (Cow::Owned(format!("x{}", r.available_count)), TEXT_PRIMARY)
                    }
                };
                set_text(&mut text, &qty_str);
                if color.0 != qty_color {
                    color.0 = qty_color;
                }
            }
            _ => {}
        }
    }

    cache.initialized = true;
    cache.last_show = true;
    cache.last_hovered_slot = hovered;
    cache.last_visual_left_held = visual_left_held;
}

fn format_center_summary(
    hovered_slot: Option<usize>,
    active: &ResolvedDockSlot<'_>,
    hovered: Option<&ResolvedDockSlot<'_>>,
    is_creative: bool,
) -> (Cow<'static, str>, Cow<'static, str>, &'static str) {
    let Some(slot) = hovered_slot else {
        let title = match active.item_def {
            Some(def) => Cow::Owned(format!("[{}] {}", active.slot + 1, def.display_name)),
            None => Cow::Borrowed("RADIAL DOCK"),
        };
        return (
            title,
            Cow::Borrowed("Move >28px to pick slot"),
            "Release Tab / Esc to keep",
        );
    };
    let r = hovered.unwrap_or(active);
    let title = match r.item_def {
        Some(def) => Cow::Owned(format!("[{}] {}", slot + 1, def.display_name)),
        None => match r.entry {
            Some(e) => Cow::Owned(format!("[{}] {}", slot + 1, e.target.item_id())),
            None => Cow::Owned(format!("[{}] Empty Slot", slot + 1)),
        },
    };
    let stock: Cow<'static, str> = match r.status {
        DockSlotStatus::Empty => Cow::Borrowed("--"),
        DockSlotStatus::MissingInstance => Cow::Borrowed("MISS"),
        DockSlotStatus::UnknownItem => Cow::Borrowed("ERR"),
        _ if is_creative => Cow::Borrowed("INF"),
        _ => Cow::Owned(format!("x{}", r.available_count)),
    };
    let meta = match (r.entry, r.item_def) {
        (Some(entry), Some(def)) => {
            if let Some(shape) = def.shape {
                let mode = match entry.sculpt.mode {
                    SculptMode::Smooth => "Smooth",
                    SculptMode::Sharpen => "Sharpen",
                };
                Cow::Owned(format!(
                    "Sculpt {mode} R={} {}",
                    entry.sculpt.effective_radius(shape.max_radius),
                    entry.sculpt.strength_label()
                ))
            } else if let Some(mine) = def.mine {
                Cow::Owned(format!("Tool {:.1}x | {stock}", mine.speed_multiplier))
            } else {
                let surf = match (entry.context.surface, entry.context.natural_mode) {
                    (MaterialForm::Natural, NaturalPlacementMode::Standard) => "Nat",
                    (MaterialForm::Natural, NaturalPlacementMode::Adaptive) => "Nat.Adp",
                    (MaterialForm::Natural, NaturalPlacementMode::Flatten) => "Nat.Flt",
                    (MaterialForm::Block, _) => "Blk",
                };
                let shp = match entry.context.shape {
                    PlacementShape::Single => "1x1",
                    PlacementShape::Wall => "Wall",
                    PlacementShape::Slab => "Slab",
                    PlacementShape::Sphere => "Sphere",
                };
                Cow::Owned(format!(
                    "{surf} {shp}{} | {stock}",
                    entry.context.effective_size()
                ))
            }
        }
        _ => Cow::Borrowed("Unbound Dock slot"),
    };
    (title, meta, "Release Tab / Click to equip")
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    use bevy::app::{AppExit, TaskPoolPlugin};
    use bevy::gizmos::config::{DefaultGizmoConfigGroup, GizmoConfig, GizmoConfigStore};
    use bevy::gizmos::gizmos::GizmoStorage;
    use bevy::input::keyboard::KeyboardInput;
    use bevy::input::mouse::MouseWheel;
    use bevy::window::{CursorOptions, PresentMode, WindowFocused, WindowResolution};
    use bevy::winit::UpdateMode;
    use voxel::{ChunkCoord, ChunkIndex};
    use world::{CharacterState, MaterialForm, PlacementContext, PlacementShape, SculptContext};

    use super::*;
    use crate::data_paths::LocalDataPaths;
    use crate::dock_ui::{
        DockRoot, DockUiPlugin, ItemContextAction, ItemContextButton, ItemContextOverlay,
    };
    use crate::editing::EditingPlugin;
    use crate::hud::HudPlugin;
    use crate::inventory_ui::{InventoryOverlay, InventoryUiPlugin};
    use crate::menu::MenuPlugin;
    use crate::persist::PersistExitPlugin;
    use crate::player::{ColliderHoldState, MoveMode, PlayerPlugin, PlayerState};
    use crate::title::{BaseContentRegistry, TitleAction, TitleButton, TitlePlugin};
    use renderer::camera::{CameraPlugin, FlyCamera, ViewConfig};
    use renderer::material::{SharedTerrainMaterial, TerrainMaterial};
    use renderer::world_sync::{StreamerHost, WorldSyncPlugin, WorldSyncState};

    struct TempSaves(PathBuf);

    impl TempSaves {
        fn new() -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("verdantor_radial_{}_{id}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempSaves {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn setup_app(saves: PathBuf) -> App {
        let mut app = App::new();
        let mut gizmo = GizmoConfigStore::default();
        gizmo.insert(GizmoConfig::default(), DefaultGizmoConfigGroup);
        app.add_plugins(TaskPoolPlugin::default())
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<bevy::input::mouse::AccumulatedMouseMotion>()
            .init_resource::<Time>()
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<TerrainMaterial>>()
            .insert_resource(gizmo)
            .init_resource::<GizmoStorage<DefaultGizmoConfigGroup, ()>>()
            .insert_resource(SharedTerrainMaterial(Handle::default()))
            .add_message::<WindowFocused>()
            .add_message::<MouseWheel>()
            .add_message::<KeyboardInput>()
            .add_message::<AppExit>()
            .insert_resource(ViewConfig {
                radius_chunks: 1,
                lod_max: 0,
                ..default()
            })
            .insert_resource(CameraState::new(true))
            .insert_resource(PauseMenuState::for_mode(GameMode::Title))
            .insert_resource(LocalDataPaths::from_root(saves))
            .insert_resource(BaseContentRegistry::default());

        app.world_mut().spawn((
            PrimaryWindow,
            Window {
                focused: true,
                present_mode: PresentMode::AutoVsync,
                resolution: WindowResolution::new(1280, 720),
                ..default()
            },
            CursorOptions::default(),
        ));

        let content = Arc::clone(&app.world().resource::<BaseContentRegistry>().0);
        app.add_plugins((
            WorldSyncPlugin {
                burst_load_budget: false,
                lod_max: 0,
                load_initial_world: false,
                storage: None,
                content,
            },
            CameraPlugin,
            PlayerPlugin,
            EditingPlugin,
            HudPlugin { enabled: true },
            MenuPlugin,
            TitlePlugin,
            DockUiPlugin,
            RadialUiPlugin,
            InventoryUiPlugin,
            PersistExitPlugin,
        ));
        app.update();
        app
    }

    fn press_key(app: &mut App, key: KeyCode) {
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(key);
        app.update();
        let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        keys.release(key);
        keys.clear();
    }

    fn click_title(app: &mut App, action: TitleAction) {
        let world = app.world_mut();
        for (btn, mut rel) in world
            .query::<(&TitleButton, &mut RelativeCursorPosition)>()
            .iter_mut(world)
        {
            rel.cursor_over = btn.0 == action;
        }
        world
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .reset_all();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
    }

    fn click_ctx(app: &mut App, action: ItemContextAction) {
        let world = app.world_mut();
        for (btn, mut rel) in world
            .query::<(&ItemContextButton, &mut RelativeCursorPosition)>()
            .iter_mut(world)
        {
            rel.cursor_over = btn.0 == action;
        }
        world
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .reset_all();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
    }

    #[test]
    fn radial_wheel_shared_dock_context_sculpt_and_zero_arbitrage_loop() {
        let saves = TempSaves::new();
        let mut app = setup_app(saves.0.clone());

        click_title(&mut app, TitleAction::OpenNewWorld);
        click_title(&mut app, TitleAction::CreateAndPlay);
        let deadline = std::time::Instant::now() + Duration::from_secs(60);
        let mut ready = false;
        while std::time::Instant::now() < deadline {
            app.update();
            let mesh_synced = {
                let sync = app.world().resource::<WorldSyncState>();
                let snap = sync.queue_snapshot();
                sync.visible_mesh_count() > 0
                    && snap.pending_pack == 0
                    && snap.in_flight_pack == 0
                    && snap.pending_install == 0
            };
            let local_ready = app
                .world()
                .non_send::<StreamerHost>()
                .streamer
                .as_ref()
                .is_some_and(|s| {
                    s.is_aabb_collision_ready([7.8, -4.0, 5.8], [8.7, 24.0, 8.7])
                        && s.collider()
                            .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
                            .is_some()
                        && s.collider()
                            .raycast([8.25, 24.0, 6.25], [0.0, -1.0, 0.0], 32.0)
                            .is_some()
                });
            if mesh_synced && local_ready {
                ready = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(ready, "新世界进入后局部碰撞网格与射线拾取必须在超时前就绪");

        // 1. 准备材料并合成 core:terrain_shaper，绑定共享 Dock（槽0=Rock，槽2=Terrain Shaper）。
        let shaper_id = {
            let world = app.world_mut();
            let reg = Arc::clone(world.resource::<EditState>().registry());
            let recipe = reg.recipe_by_id("core:terrain_shaper").unwrap().clone();
            let mut inv = world.resource_mut::<PlayerInventory>();
            assert_eq!(inv.profile.inventory.add_item("core:rock", 5, &reg), 0);
            assert_eq!(inv.profile.inventory.add_item("core:sand", 2, &reg), 0);
            assert!(inv.profile.inventory.craft(&recipe, &reg));
            let shaper = inv
                .profile
                .inventory
                .instances()
                .iter()
                .find(|i| i.item_id == "core:terrain_shaper")
                .unwrap()
                .clone();
            assert!(
                inv.profile.dock.bind_type(
                    0,
                    "core:rock",
                    PlacementContext::new(MaterialForm::Natural, PlacementShape::Sphere, 1, 0)
                        .with_natural_mode(NaturalPlacementMode::Adaptive),
                )
            );
            assert!(inv.profile.dock.bind_instance(
                2,
                shaper.instance_id,
                "core:terrain_shaper",
                PlacementContext::default(),
            ));
            let _ = inv.profile.dock.select(0);
            shaper.instance_id
        };
        app.update();

        // Playing 稳态：轮盘隐藏。
        {
            let world = app.world_mut();
            assert_eq!(
                world
                    .query_filtered::<&Node, With<RadialWheelOverlay>>()
                    .single(world)
                    .unwrap()
                    .display,
                Display::None
            );
        }

        // 2. 按住 Tab 进入 UiPage::RadialWheel：验证排他 Flex、Paused 降载、共享 Dock 实时反映、死区取消与极角划选。
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Tab);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .clear();
        assert_eq!(
            app.world().resource::<PauseMenuState>().active_page(),
            Some(UiPage::RadialWheel)
        );
        assert!(!app.world().resource::<CameraState>().cursor_locked);
        assert!(matches!(
            app.world().resource::<bevy::winit::WinitSettings>().focused_mode,
            UpdateMode::Reactive { wait, .. } if wait == Duration::from_millis(33)
        ));
        {
            let world = app.world_mut();
            assert_eq!(
                world
                    .query_filtered::<&Node, With<RadialWheelOverlay>>()
                    .single(world)
                    .unwrap()
                    .display,
                Display::Flex
            );
            assert_eq!(
                world
                    .query_filtered::<&Node, With<DockRoot>>()
                    .single(world)
                    .unwrap()
                    .display,
                Display::None
            );
            assert_eq!(
                world
                    .query_filtered::<&Node, With<InventoryOverlay>>()
                    .single(world)
                    .unwrap()
                    .display,
                Display::None
            );
            assert_eq!(
                world
                    .query_filtered::<&Node, With<ItemContextOverlay>>()
                    .single(world)
                    .unwrap()
                    .display,
                Display::None
            );
            let slot0_title = world
                .query::<(&RadialTextSlot, &Text)>()
                .iter(world)
                .find(|(s, _)| **s == RadialTextSlot::Title(0))
                .map(|(_, t)| t.0.clone())
                .unwrap();
            assert_eq!(slot0_title, "[1] Rock");
            let slot2_meta = world
                .query::<(&RadialTextSlot, &Text)>()
                .iter(world)
                .find(|(s, _)| **s == RadialTextSlot::Meta(2))
                .map(|(_, t)| t.0.clone())
                .unwrap();
            assert_eq!(slot2_meta, "Scl Sm R1");
        }

        // 死区内松开 Tab -> 取消切换，保持槽 0。
        {
            let world = app.world_mut();
            world
                .query_filtered::<&mut Window, With<PrimaryWindow>>()
                .single_mut(world)
                .unwrap()
                .set_cursor_position(Some(Vec2::new(652.0, 368.0)));
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::Tab);
        }
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .clear();
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Playing
        );
        assert_eq!(
            app.world()
                .resource::<PlayerInventory>()
                .profile
                .dock
                .active_slot(),
            0
        );

        // 再次按住 Tab -> 极角划选右侧槽 2 -> 松开 Tab 切槽并锁鼠；再打开轮盘左键点击槽 2 验证防穿透。
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Tab);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .clear();
        {
            let world = app.world_mut();
            world
                .query_filtered::<&mut Window, With<PrimaryWindow>>()
                .single_mut(world)
                .unwrap()
                .set_cursor_position(Some(Vec2::new(790.0, 360.0)));
        }
        app.update();
        assert_eq!(
            app.world().resource::<RadialWheelState>().hovered_slot,
            Some(2)
        );
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(KeyCode::Tab);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .clear();
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Playing
        );
        assert_eq!(
            app.world()
                .resource::<PlayerInventory>()
                .profile
                .dock
                .active_slot(),
            2
        );
        assert!(app.world().resource::<CameraState>().cursor_locked);

        // 3. 瞄准自然草坡，按 C 打开 ItemContext 切换 Smooth/Sharpen & 半径 & 强度，并验证左键点击扇区防穿透。
        let aim_coord = {
            let world = app.world_mut();
            let (stand_hit, aim_hit, picked) = {
                let s = world.non_send::<StreamerHost>().streamer.as_ref().unwrap();
                let stand = s
                    .collider()
                    .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
                    .unwrap();
                let aim = s
                    .collider()
                    .raycast([8.25, 24.0, 6.25], [0.0, -1.0, 0.0], 32.0)
                    .unwrap();
                let picked = s.pick_voxel_from_hit(aim).unwrap();
                assert!(!picked.is_block);
                (stand, aim, picked)
            };
            let mut p = world.resource_mut::<PlayerState>();
            p.mode = MoveMode::Walk;
            p.collider_hold = ColliderHoldState::Active;
            p.character = CharacterState::new([8.25, stand_hit.point_m[1], 8.25]);
            p.character.grounded = true;
            let eye = p.character.eye_pos();
            let mut tf = world
                .query_filtered::<&mut Transform, With<FlyCamera>>()
                .single_mut(world)
                .unwrap();
            tf.translation = Vec3::from_array(eye);
            tf.look_at(Vec3::from_array(aim_hit.point_m), Vec3::Y);
            picked.break_coord
        };

        // 用轮盘按住左键选槽 2 验证防点击穿透挖掘。
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Tab);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .clear();
        {
            let world = app.world_mut();
            for (btn, mut rel) in world
                .query::<(&RadialSectorButton, &mut RelativeCursorPosition)>()
                .iter_mut(world)
            {
                rel.cursor_over = btn.0 == 2;
            }
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .press(MouseButton::Left);
        }
        app.update();
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Playing
        );
        assert!(
            app.world()
                .resource::<PauseMenuState>()
                .nav
                .await_left_release
        );
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .clear();
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(Duration::from_millis(500));
        app.update();
        assert_eq!(app.world().resource::<EditState>().mining.progress, 0.0);
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .reset_all();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();

        // 按 C 切换 Sharpen + Radius 2 + High -> 返回 Playing -> 右键塑形。
        press_key(&mut app, KeyCode::KeyC);
        assert_eq!(
            app.world().resource::<PauseMenuState>().active_page(),
            Some(UiPage::ItemContext)
        );
        click_ctx(
            &mut app,
            ItemContextAction::SetSculptMode(world::SculptMode::Sharpen),
        );
        click_ctx(&mut app, ItemContextAction::SetSculptRadius(2));
        click_ctx(&mut app, ItemContextAction::SetSculptStrength(2));
        assert_eq!(
            app.world()
                .resource::<PlayerInventory>()
                .profile
                .dock
                .entry(2)
                .unwrap()
                .sculpt,
            SculptContext::new(world::SculptMode::Sharpen, 2, 2)
        );
        press_key(&mut app, KeyCode::Escape);

        let target_cc = ChunkCoord::from_world_voxel(aim_coord[0], aim_coord[1], aim_coord[2]);
        let draw_ids_before: Vec<_> = {
            let world = app.world_mut();
            world
                .query_filtered::<&renderer::arena_render::TerrainChunkDraw, With<renderer::world_sync::TerrainChunk>>()
                .iter(world)
                .map(|d| (d.slot_id, d.first_index, d.index_count))
                .collect()
        };
        let solid_before: usize = ChunkIndex::all()
            .filter(|&idx| {
                app.world()
                    .non_send::<StreamerHost>()
                    .streamer
                    .as_ref()
                    .unwrap()
                    .chunk(target_cc)
                    .unwrap()
                    .get(idx)
                    .natural
                    .is_inside()
            })
            .count();

        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Right);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .reset_all();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();

        assert!(app.world().resource::<EditState>().last_edit_voxels > 0);
        let draw_ids_after: Vec<_> = {
            let world = app.world_mut();
            world
                .query_filtered::<&renderer::arena_render::TerrainChunkDraw, With<renderer::world_sync::TerrainChunk>>()
                .iter(world)
                .map(|d| (d.slot_id, d.first_index, d.index_count))
                .collect()
        };
        assert_ne!(
            draw_ids_after, draw_ids_before,
            "sculpt must refresh chunk arena draw allocation in WorldSyncState"
        );
        let solid_after: usize = ChunkIndex::all()
            .filter(|&idx| {
                app.world()
                    .non_send::<StreamerHost>()
                    .streamer
                    .as_ref()
                    .unwrap()
                    .chunk(target_cc)
                    .unwrap()
                    .get(idx)
                    .natural
                    .is_inside()
            })
            .count();
        assert_eq!(solid_after, solid_before);

        let inv = &app.world().resource::<PlayerInventory>().profile.inventory;
        assert_eq!(inv.total_count("core:rock"), 3);
        assert_eq!(inv.total_count("core:sand"), 0);
        assert_eq!(inv.total_count("core:terrain_shaper"), 1);
        assert!(inv.instance(shaper_id).is_some());

        // 4. Esc 取消轮盘保持当前槽位，并验证 C 面板动态切换 NaturalMode（Block 时隐藏）。
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Tab);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .clear();
        {
            let world = app.world_mut();
            world
                .query_filtered::<&mut Window, With<PrimaryWindow>>()
                .single_mut(world)
                .unwrap()
                .set_cursor_position(Some(Vec2::new(640.0, 200.0)));
        }
        app.update();
        assert_eq!(
            app.world().resource::<RadialWheelState>().hovered_slot,
            Some(0)
        );
        press_key(&mut app, KeyCode::Escape);
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Playing
        );
        assert_eq!(
            app.world()
                .resource::<PlayerInventory>()
                .profile
                .dock
                .active_slot(),
            2
        );

        press_key(&mut app, KeyCode::Digit1);
        press_key(&mut app, KeyCode::KeyC);
        click_ctx(
            &mut app,
            ItemContextAction::SetNaturalMode(NaturalPlacementMode::Flatten),
        );
        assert_eq!(
            app.world()
                .resource::<PlayerInventory>()
                .profile
                .dock
                .entry(0)
                .unwrap()
                .context
                .natural_mode,
            NaturalPlacementMode::Flatten
        );
        press_key(&mut app, KeyCode::Escape);

        // 5. Playing 稳态空闲帧：轮盘 UI 组件标脏数为 0。
        app.update();
        let snapshot_ticks = |app: &mut App| {
            let world = app.world_mut();
            let overlay = world
                .query_filtered::<(Ref<Node>, Ref<Visibility>), With<RadialWheelOverlay>>()
                .single(world)
                .map(|(n, v)| (n.last_changed(), v.last_changed()))
                .unwrap();
            let sectors: Vec<_> = world
                .query_filtered::<(
                    Ref<Node>,
                    Ref<Visibility>,
                    Ref<BackgroundColor>,
                    Ref<BorderColor>,
                    Ref<RelativeCursorPosition>,
                ), With<RadialSectorButton>>()
                .iter(world)
                .map(|(n, v, bg, bd, rel)| {
                    (
                        n.last_changed(),
                        v.last_changed(),
                        bg.last_changed(),
                        bd.last_changed(),
                        rel.last_changed(),
                    )
                })
                .collect();
            let texts: Vec<_> = world
                .query_filtered::<(Ref<Text>, Ref<TextColor>), With<RadialTextSlot>>()
                .iter(world)
                .map(|(t, c)| (t.last_changed(), c.last_changed()))
                .collect();
            (overlay, sectors, texts)
        };
        let before_ticks = snapshot_ticks(&mut app);
        app.update();
        let after_ticks = snapshot_ticks(&mut app);
        assert_eq!(after_ticks, before_ticks);
    }
}
