use std::borrow::Cow;
use std::sync::Arc;

use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy::text::FontSize;
use bevy::ui::RelativeCursorPosition;
use bevy::window::PrimaryWindow;
use simulation::{
    DEFAULT_DOCK_SLOTS, DockSlotStatus, MAX_PLACEMENT_SIZE, MAX_SCULPT_RADIUS,
    NaturalPlacementMode, PlacementContext, PlacementShape, ResolvedDockSlot, SculptMode,
};
use world::{ContentRegistry, MaterialForm};

use crate::editing::EditState;
use crate::inventory_ui::{InventoryCell, InventoryUiState, PlayerInventory};
use crate::menu::{
    ACCENT_BORDER, BTN_BG, BTN_BORDER, ButtonTone, CARD_BG, CARD_BORDER, GameMode, MenuStep,
    OVERLAY_BG, PauseMenuState, ROW_BG, TEXT_MUTED, TEXT_PRIMARY, UiPage, apply_button_style,
    set_flex_vis, set_text,
};
use renderer::camera::CameraState;

const DOCK_KEYS: [KeyCode; DEFAULT_DOCK_SLOTS] = [
    KeyCode::Digit1,
    KeyCode::Digit2,
    KeyCode::Digit3,
    KeyCode::Digit4,
    KeyCode::Digit5,
    KeyCode::Digit6,
    KeyCode::Digit7,
    KeyCode::Digit8,
];

pub(crate) const SLOT_IDLE_BG: Color = Color::srgba(0.08, 0.11, 0.16, 0.90);
pub(crate) const SLOT_IDLE_BORDER: Color = Color::srgba(0.32, 0.42, 0.56, 0.72);
pub(crate) const SLOT_HOVER_BG: Color = Color::srgba(0.14, 0.20, 0.29, 0.94);
pub(crate) const SLOT_ACTIVE_BG: Color = Color::srgba(0.13, 0.28, 0.37, 0.95);
pub(crate) const SLOT_DEPLETED_BG: Color = Color::srgba(0.07, 0.09, 0.13, 0.78);
pub(crate) const SLOT_MISSING_BORDER: Color = Color::srgba(0.90, 0.28, 0.28, 0.92);
const DISABLED_BG: Color = Color::srgba(0.09, 0.12, 0.16, 0.55);
const DISABLED_BORDER: Color = Color::srgba(0.24, 0.28, 0.35, 0.45);
pub(crate) const TEXT_ERR: Color = Color::srgb(0.96, 0.38, 0.36);

#[derive(Component)]
pub(crate) struct DockRoot;

#[derive(Component)]
struct DockShortageBanner;

#[derive(Component, Clone, Copy)]
pub(crate) struct DockSlotButton(pub(crate) usize);

#[derive(Component, Clone, Copy)]
struct DockSwatch(usize);

#[derive(Component, Clone, Copy, PartialEq, Eq)]
enum DockTextSlot {
    Title(usize),
    Meta(usize),
    Qty(usize),
    Shortage,
}

#[derive(Component)]
pub(crate) struct ItemContextOverlay;

#[derive(Component, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ItemContextAction {
    Close,
    SetSurface(MaterialForm),
    SetNaturalMode(NaturalPlacementMode),
    SetShape(PlacementShape),
    SizeDown,
    SizeUp,
    SetRotation(u8),
    SetSculptMode(SculptMode),
    SetSculptRadius(u8),
    SetSculptStrength(u8),
    UnbindActive,
}

#[derive(Component)]
pub(crate) struct ItemContextButton(pub(crate) ItemContextAction);

#[derive(Component, Clone, Copy, PartialEq, Eq)]
enum ItemContextRegion {
    PlaceSection,
    NaturalModeRow,
    ShapeSection,
    MineSection,
    EmptySection,
    UnbindRow,
}

#[derive(Component, Clone, Copy, PartialEq, Eq)]
enum ItemContextTextSlot {
    Header,
    Summary,
    SizeValue,
    SizeHint,
    MineSpeed,
    EmptyHint,
}

pub struct DockUiPlugin;

impl Plugin for DockUiPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, spawn_dock_and_context_ui)
            .add_systems(
                Update,
                (
                    handle_dock_and_context_ui.in_set(MenuStep::HandleDock),
                    sync_dock_and_context_ui.in_set(MenuStep::Sync),
                ),
            );
    }
}

fn spawn_dock_and_context_ui(
    mut commands: Commands,
    cam_state: Res<CameraState>,
    menu: Res<PauseMenuState>,
) {
    if !cam_state.interactive {
        return;
    }

    let active_page = menu.active_page();
    let show_dock = menu.is_playing() || active_page == Some(UiPage::Inventory);
    spawn_bottom_dock(&mut commands, show_dock);
    spawn_item_context_panel(&mut commands, active_page == Some(UiPage::ItemContext));
}

fn spawn_bottom_dock(commands: &mut Commands, show_dock: bool) {
    commands
        .spawn((
            DockRoot,
            GlobalZIndex(25),
            if show_dock {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            },
            Node {
                display: if show_dock {
                    Display::Flex
                } else {
                    Display::None
                },
                position_type: PositionType::Absolute,
                bottom: Val::Px(14.0),
                width: Val::Percent(100.0),
                flex_direction: FlexDirection::Column,
                align_items: AlignItems::Center,
                row_gap: Val::Px(6.0),
                ..default()
            },
        ))
        .with_children(|root| {
            root.spawn((
                DockShortageBanner,
                Visibility::Hidden,
                Node {
                    display: Display::None,
                    padding: UiRect::axes(Val::Px(12.0), Val::Px(4.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    border_radius: BorderRadius::all(Val::Px(5.0)),
                    ..default()
                },
                BackgroundColor(Color::srgba(0.32, 0.08, 0.09, 0.90)),
                BorderColor::all(SLOT_MISSING_BORDER),
            ))
            .with_child((
                DockTextSlot::Shortage,
                Text::new(""),
                TextFont::from_font_size(FontSize::Px(13.0)),
                TextColor(TEXT_ERR),
            ));

            root.spawn((
                Node {
                    flex_direction: FlexDirection::Row,
                    column_gap: Val::Px(6.0),
                    padding: UiRect::all(Val::Px(6.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    border_radius: BorderRadius::all(Val::Px(8.0)),
                    ..default()
                },
                BackgroundColor(Color::srgba(0.05, 0.07, 0.11, 0.80)),
                BorderColor::all(CARD_BORDER),
            ))
            .with_children(|bar| {
                for slot in 0..DEFAULT_DOCK_SLOTS {
                    bar.spawn((
                        DockSlotButton(slot),
                        RelativeCursorPosition::default(),
                        Node {
                            width: Val::Px(112.0),
                            height: Val::Px(64.0),
                            padding: UiRect::axes(Val::Px(7.0), Val::Px(5.0)),
                            flex_direction: FlexDirection::Column,
                            justify_content: JustifyContent::SpaceBetween,
                            align_items: AlignItems::Stretch,
                            border: UiRect::all(Val::Px(1.5)),
                            border_radius: BorderRadius::all(Val::Px(6.0)),
                            ..default()
                        },
                        BackgroundColor(SLOT_IDLE_BG),
                        BorderColor::all(SLOT_IDLE_BORDER),
                    ))
                    .with_children(|cell| {
                        cell.spawn((
                            DockSwatch(slot),
                            Node {
                                width: Val::Percent(100.0),
                                height: Val::Px(3.0),
                                border_radius: BorderRadius::all(Val::Px(2.0)),
                                ..default()
                            },
                            BackgroundColor(Color::srgba(0.20, 0.26, 0.34, 0.45)),
                        ));
                        cell.spawn((
                            DockTextSlot::Title(slot),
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
                                DockTextSlot::Meta(slot),
                                Text::new("--"),
                                TextFont::from_font_size(FontSize::Px(10.0)),
                                TextColor(TEXT_MUTED),
                            ));
                            bottom.spawn((
                                DockTextSlot::Qty(slot),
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

fn spawn_item_context_panel(commands: &mut Commands, show_ctx: bool) {
    commands
        .spawn((
            ItemContextOverlay,
            GlobalZIndex(20),
            if show_ctx {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            },
            Node {
                display: if show_ctx {
                    Display::Flex
                } else {
                    Display::None
                },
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
            root.spawn((
                Node {
                    width: Val::Px(540.0),
                    padding: UiRect::all(Val::Px(22.0)),
                    flex_direction: FlexDirection::Column,
                    align_items: AlignItems::Stretch,
                    row_gap: Val::Px(12.0),
                    border: UiRect::all(Val::Px(1.5)),
                    border_radius: BorderRadius::all(Val::Px(10.0)),
                    ..default()
                },
                BackgroundColor(CARD_BG),
                BorderColor::all(CARD_BORDER),
            ))
            .with_children(|card| {
                card.spawn(Node {
                    flex_direction: FlexDirection::Row,
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(10.0),
                    ..default()
                })
                .with_children(|hdr| {
                    hdr.spawn((
                        ItemContextTextSlot::Header,
                        Text::new("ITEM CONTEXT - Slot [1]: Empty"),
                        TextFont::from_font_size(FontSize::Px(19.0)),
                        TextColor(TEXT_PRIMARY),
                    ));
                    spawn_ctx_btn(
                        hdr,
                        "Close (C)",
                        ItemContextAction::Close,
                        Val::Px(98.0),
                        32.0,
                    );
                });

                card.spawn((
                    Node {
                        padding: UiRect::axes(Val::Px(12.0), Val::Px(8.0)),
                        border_radius: BorderRadius::all(Val::Px(6.0)),
                        ..default()
                    },
                    BackgroundColor(ROW_BG),
                ))
                .with_child((
                    ItemContextTextSlot::Summary,
                    Text::new(""),
                    TextFont::from_font_size(FontSize::Px(13.0)),
                    TextColor(TEXT_MUTED),
                ));

                card.spawn((
                    ItemContextRegion::PlaceSection,
                    Visibility::Hidden,
                    Node {
                        display: Display::None,
                        flex_direction: FlexDirection::Column,
                        align_items: AlignItems::Stretch,
                        row_gap: Val::Px(10.0),
                        ..default()
                    },
                ))
                .with_children(|place| {
                    spawn_ctx_row(place, "Surface", |row| {
                        spawn_ctx_btn(
                            row,
                            "Natural (Smooth)",
                            ItemContextAction::SetSurface(MaterialForm::Natural),
                            Val::Px(148.0),
                            32.0,
                        );
                        spawn_ctx_btn(
                            row,
                            "Block (Rigid)",
                            ItemContextAction::SetSurface(MaterialForm::Block),
                            Val::Px(134.0),
                            32.0,
                        );
                    });

                    place
                        .spawn((
                            ItemContextRegion::NaturalModeRow,
                            Visibility::Hidden,
                            Node {
                                display: Display::None,
                                flex_direction: FlexDirection::Row,
                                justify_content: JustifyContent::SpaceBetween,
                                align_items: AlignItems::Center,
                                padding: UiRect::axes(Val::Px(12.0), Val::Px(9.0)),
                                border_radius: BorderRadius::all(Val::Px(6.0)),
                                ..default()
                            },
                            BackgroundColor(ROW_BG),
                        ))
                        .with_children(|row| {
                            row.spawn((
                                Text::new("Mode"),
                                TextFont::from_font_size(FontSize::Px(14.0)),
                                TextColor(TEXT_PRIMARY),
                            ));
                            row.spawn(Node {
                                flex_direction: FlexDirection::Row,
                                align_items: AlignItems::Center,
                                column_gap: Val::Px(6.0),
                                ..default()
                            })
                            .with_children(|ctrl| {
                                for (label, mode) in [
                                    ("Standard", NaturalPlacementMode::Standard),
                                    ("Adaptive", NaturalPlacementMode::Adaptive),
                                    ("Flatten", NaturalPlacementMode::Flatten),
                                ] {
                                    spawn_ctx_btn(
                                        ctrl,
                                        label,
                                        ItemContextAction::SetNaturalMode(mode),
                                        Val::Px(92.0),
                                        32.0,
                                    );
                                }
                            });
                        });

                    spawn_ctx_row(place, "Shape", |row| {
                        for (label, shape) in [
                            ("Single", PlacementShape::Single),
                            ("Wall", PlacementShape::Wall),
                            ("Slab", PlacementShape::Slab),
                            ("Sphere", PlacementShape::Sphere),
                        ] {
                            spawn_ctx_btn(
                                row,
                                label,
                                ItemContextAction::SetShape(shape),
                                Val::Px(74.0),
                                32.0,
                            );
                        }
                    });

                    spawn_ctx_row(place, "Size", |row| {
                        spawn_ctx_btn(row, "-", ItemContextAction::SizeDown, Val::Px(36.0), 32.0);
                        row.spawn((
                            ItemContextTextSlot::SizeValue,
                            Text::new("1"),
                            TextFont::from_font_size(FontSize::Px(15.0)),
                            TextColor(TEXT_PRIMARY),
                        ));
                        spawn_ctx_btn(row, "+", ItemContextAction::SizeUp, Val::Px(36.0), 32.0);
                        row.spawn((
                            ItemContextTextSlot::SizeHint,
                            Text::new("1x1x1"),
                            TextFont::from_font_size(FontSize::Px(12.0)),
                            TextColor(TEXT_MUTED),
                        ));
                    });

                    spawn_ctx_row(place, "Rotation", |row| {
                        for (rot, label) in
                            [(0, "0 deg"), (1, "90 deg"), (2, "180 deg"), (3, "270 deg")]
                        {
                            spawn_ctx_btn(
                                row,
                                label,
                                ItemContextAction::SetRotation(rot),
                                Val::Px(74.0),
                                32.0,
                            );
                        }
                    });
                });

                card.spawn((
                    ItemContextRegion::ShapeSection,
                    Visibility::Hidden,
                    Node {
                        display: Display::None,
                        flex_direction: FlexDirection::Column,
                        align_items: AlignItems::Stretch,
                        row_gap: Val::Px(10.0),
                        ..default()
                    },
                ))
                .with_children(|shape| {
                    spawn_ctx_row(shape, "Sculpt Mode", |row| {
                        spawn_ctx_btn(
                            row,
                            "Smooth",
                            ItemContextAction::SetSculptMode(SculptMode::Smooth),
                            Val::Px(110.0),
                            32.0,
                        );
                        spawn_ctx_btn(
                            row,
                            "Sharpen",
                            ItemContextAction::SetSculptMode(SculptMode::Sharpen),
                            Val::Px(110.0),
                            32.0,
                        );
                    });

                    spawn_ctx_row(shape, "Radius", |row| {
                        for r in 1..=MAX_SCULPT_RADIUS {
                            spawn_ctx_btn(
                                row,
                                &r.to_string(),
                                ItemContextAction::SetSculptRadius(r),
                                Val::Px(64.0),
                                32.0,
                            );
                        }
                    });

                    spawn_ctx_row(shape, "Strength", |row| {
                        for (lvl, label) in [(0, "Low"), (1, "Med"), (2, "High")] {
                            spawn_ctx_btn(
                                row,
                                label,
                                ItemContextAction::SetSculptStrength(lvl),
                                Val::Px(78.0),
                                32.0,
                            );
                        }
                    });
                });

                card.spawn((
                    ItemContextRegion::MineSection,
                    Visibility::Hidden,
                    Node {
                        display: Display::None,
                        flex_direction: FlexDirection::Row,
                        justify_content: JustifyContent::SpaceBetween,
                        align_items: AlignItems::Center,
                        padding: UiRect::axes(Val::Px(12.0), Val::Px(10.0)),
                        border_radius: BorderRadius::all(Val::Px(6.0)),
                        ..default()
                    },
                    BackgroundColor(ROW_BG),
                ))
                .with_children(|mine| {
                    mine.spawn((
                        Text::new("Tool Capability"),
                        TextFont::from_font_size(FontSize::Px(14.0)),
                        TextColor(TEXT_PRIMARY),
                    ));
                    mine.spawn((
                        ItemContextTextSlot::MineSpeed,
                        Text::new("Mining Speed: 1.0x"),
                        TextFont::from_font_size(FontSize::Px(14.0)),
                        TextColor(TEXT_PRIMARY),
                    ));
                });

                card.spawn((
                    ItemContextRegion::EmptySection,
                    Visibility::Hidden,
                    Node {
                        display: Display::None,
                        padding: UiRect::axes(Val::Px(12.0), Val::Px(14.0)),
                        border_radius: BorderRadius::all(Val::Px(6.0)),
                        ..default()
                    },
                    BackgroundColor(ROW_BG),
                ))
                .with_child((
                    ItemContextTextSlot::EmptyHint,
                    Text::new("Open Bag [E] and click or press 1-8 to bind an item."),
                    TextFont::from_font_size(FontSize::Px(13.0)),
                    TextColor(TEXT_MUTED),
                ));

                card.spawn((
                    ItemContextRegion::UnbindRow,
                    Visibility::Hidden,
                    Node {
                        display: Display::None,
                        justify_content: JustifyContent::FlexEnd,
                        ..default()
                    },
                ))
                .with_children(|row| {
                    spawn_ctx_btn(
                        row,
                        "Unbind Slot",
                        ItemContextAction::UnbindActive,
                        Val::Px(116.0),
                        32.0,
                    );
                });
            });
        });
}

fn spawn_ctx_row(
    parent: &mut ChildSpawnerCommands,
    label: &str,
    build_controls: impl FnOnce(&mut ChildSpawnerCommands),
) {
    parent
        .spawn((
            Node {
                flex_direction: FlexDirection::Row,
                justify_content: JustifyContent::SpaceBetween,
                align_items: AlignItems::Center,
                padding: UiRect::axes(Val::Px(12.0), Val::Px(9.0)),
                border_radius: BorderRadius::all(Val::Px(6.0)),
                ..default()
            },
            BackgroundColor(ROW_BG),
        ))
        .with_children(|row| {
            row.spawn((
                Text::new(label),
                TextFont::from_font_size(FontSize::Px(14.0)),
                TextColor(TEXT_PRIMARY),
            ));
            row.spawn(Node {
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                column_gap: Val::Px(6.0),
                ..default()
            })
            .with_children(build_controls);
        });
}

fn spawn_ctx_btn(
    parent: &mut ChildSpawnerCommands,
    label: &str,
    action: ItemContextAction,
    width: Val,
    height_px: f32,
) {
    parent
        .spawn((
            ItemContextButton(action),
            RelativeCursorPosition::default(),
            Node {
                width,
                height: Val::Px(height_px),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                border: UiRect::all(Val::Px(1.0)),
                border_radius: BorderRadius::all(Val::Px(5.0)),
                ..default()
            },
            BackgroundColor(BTN_BG),
            BorderColor::all(BTN_BORDER),
        ))
        .with_child((
            Text::new(label),
            TextFont::from_font_size(FontSize::Px(12.0)),
            TextColor(TEXT_PRIMARY),
        ));
}

#[expect(
    clippy::too_many_arguments,
    reason = "在 MenuStep::HandleDock 统一处理背包绑槽、右键解绑与 C 上下文面板输入"
)]
fn handle_dock_and_context_ui(
    keys: Res<ButtonInput<KeyCode>>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    mut cam_state: ResMut<CameraState>,
    mut menu: ResMut<PauseMenuState>,
    edit_state: Res<EditState>,
    mut inventory: ResMut<PlayerInventory>,
    inv_ui: Option<Res<InventoryUiState>>,
    inv_cells: Query<(&InventoryCell, &RelativeCursorPosition)>,
    dock_btns: Query<(&DockSlotButton, &RelativeCursorPosition)>,
    ctx_btns: Query<(&ItemContextButton, &RelativeCursorPosition)>,
    mut primary: Query<&mut Window, With<PrimaryWindow>>,
) {
    if !cam_state.interactive {
        return;
    }

    let active_page = menu.active_page();
    let content = Arc::clone(edit_state.registry());
    let left_held = mouse_buttons.pressed(MouseButton::Left);

    if active_page == Some(UiPage::Inventory)
        && !menu.window_unfocused
        && !menu.nav.input_consumed_this_frame
    {
        for (slot, &key) in DOCK_KEYS.iter().enumerate() {
            if keys.just_pressed(key) {
                let target_inst_id = inv_ui
                    .as_deref()
                    .and_then(|s| s.holding.map(|h| h.instance_id))
                    .or_else(|| {
                        inv_cells
                            .iter()
                            .find(|(_, rel)| rel.cursor_over)
                            .and_then(|(cell, _)| {
                                inventory
                                    .profile
                                    .inventory
                                    .instance_at(cell.x, cell.y, &content)
                            })
                    });
                if let Some(inst_id) = target_inst_id
                    && let Some(inst) = inventory.profile.inventory.instance(inst_id).cloned()
                {
                    let _ = inventory
                        .profile
                        .dock
                        .bind_inventory_item(slot, &inst, &content);
                    let _ = inventory.profile.dock.select(slot);
                    menu.nav.consume_click();
                }
                break;
            }
        }

        let hovered_slot = dock_btns
            .iter()
            .find(|(_, rel)| rel.cursor_over)
            .map(|(b, _)| b.0);
        if let Some(slot) = hovered_slot {
            if menu.nav.can_process_click(&mouse_buttons) {
                menu.nav.consume_click();
                if let Some(held) = inv_ui.as_deref().and_then(|s| s.holding)
                    && let Some(inst) = inventory
                        .profile
                        .inventory
                        .instance(held.instance_id)
                        .cloned()
                {
                    let _ = inventory
                        .profile
                        .dock
                        .bind_inventory_item(slot, &inst, &content);
                }
                let _ = inventory.profile.dock.select(slot);
            } else if !menu.nav.regained_focus_this_frame
                && mouse_buttons.just_pressed(MouseButton::Right)
            {
                menu.nav.consume_click();
                let _ = inventory.profile.dock.unbind(slot);
            }
        }
        return;
    }

    if active_page == Some(UiPage::ItemContext)
        && !menu.window_unfocused
        && !menu.nav.input_consumed_this_frame
    {
        for (slot, &key) in DOCK_KEYS.iter().enumerate() {
            if keys.just_pressed(key) {
                let _ = inventory.profile.dock.select(slot);
                break;
            }
        }
        if keys.just_pressed(KeyCode::KeyR) {
            let active_slot = inventory.profile.dock.active_slot();
            let can_place = {
                let r = inventory.profile.dock.resolve_slot(
                    active_slot,
                    &inventory.profile.inventory,
                    &content,
                );
                r.status != DockSlotStatus::MissingInstance
                    && r.item_def.is_some_and(|d| d.place.is_some())
            };
            if can_place && let Some(entry) = inventory.profile.dock.active_entry_mut() {
                entry.context.rotate_cw();
            }
        }

        if menu.nav.can_process_click(&mouse_buttons) {
            let active_slot = inventory.profile.dock.active_slot();
            let triggered = {
                let resolved = inventory.profile.dock.resolve_slot(
                    active_slot,
                    &inventory.profile.inventory,
                    &content,
                );
                ctx_btns
                    .iter()
                    .find(|(btn, rel)| rel.cursor_over && context_action_enabled(btn.0, &resolved))
                    .map(|(btn, _)| btn.0)
            };
            if let Some(action) = triggered {
                menu.nav.consume_click();
                match action {
                    ItemContextAction::Close => {
                        let mut win = primary.single_mut().ok();
                        let _ = menu.navigate_back(&mut cam_state, win.as_deref_mut(), left_held);
                    }
                    _ => apply_context_action(action, &mut inventory, &content),
                }
            }
        }
    }
}

fn apply_context_action(
    action: ItemContextAction,
    inventory: &mut PlayerInventory,
    content: &ContentRegistry,
) {
    let active_slot = inventory.profile.dock.active_slot();
    if matches!(action, ItemContextAction::UnbindActive) {
        let _ = inventory.profile.dock.unbind(active_slot);
        return;
    }

    let (status_ok, place_cap, shape_cap) = {
        let r =
            inventory
                .profile
                .dock
                .resolve_slot(active_slot, &inventory.profile.inventory, content);
        let ok = r.status != DockSlotStatus::MissingInstance;
        let place = r.item_def.and_then(|d| d.place.clone());
        let shape = r.item_def.and_then(|d| d.shape);
        (ok, place, shape)
    };
    if !status_ok {
        return;
    }
    let Some(entry) = inventory.profile.dock.active_entry_mut() else {
        return;
    };

    match action {
        ItemContextAction::SetSculptMode(mode) => {
            if let Some(cap) = shape_cap {
                entry.sculpt.mode = mode;
                entry.sculpt = entry.sculpt.normalized(cap.max_radius);
            }
        }
        ItemContextAction::SetSculptRadius(radius) => {
            if let Some(cap) = shape_cap
                && radius >= 1
                && radius <= cap.max_radius.min(MAX_SCULPT_RADIUS)
            {
                entry.sculpt.radius = radius;
                entry.sculpt = entry.sculpt.normalized(cap.max_radius);
            }
        }
        ItemContextAction::SetSculptStrength(level) => {
            if let Some(cap) = shape_cap {
                entry.sculpt.strength = level;
                entry.sculpt = entry.sculpt.normalized(cap.max_radius);
            }
        }
        ItemContextAction::SetSurface(form) => {
            if place_cap.as_ref().is_some_and(|p| p.supports(form)) {
                entry.context.surface = form;
            }
        }
        ItemContextAction::SetNaturalMode(mode) => {
            if place_cap.is_some() && entry.context.surface == MaterialForm::Natural {
                entry.context.natural_mode = mode;
            }
        }
        ItemContextAction::SetShape(shape) => {
            if place_cap.is_some() {
                entry.context.shape = shape;
                entry.context = entry.context.normalized();
            }
        }
        ItemContextAction::SizeDown => {
            if place_cap.is_some() && entry.context.shape != PlacementShape::Single {
                entry.context.size = entry
                    .context
                    .size
                    .saturating_sub(1)
                    .clamp(1, MAX_PLACEMENT_SIZE);
            }
        }
        ItemContextAction::SizeUp => {
            if place_cap.is_some() && entry.context.shape != PlacementShape::Single {
                entry.context.size = (entry.context.size + 1).clamp(1, MAX_PLACEMENT_SIZE);
            }
        }
        ItemContextAction::SetRotation(rot) => {
            if place_cap.is_some() {
                entry.context.rotation = rot % 4;
            }
        }
        ItemContextAction::Close | ItemContextAction::UnbindActive => {}
    }
}

fn context_action_enabled(action: ItemContextAction, resolved: &ResolvedDockSlot<'_>) -> bool {
    match action {
        ItemContextAction::Close => true,
        ItemContextAction::UnbindActive => resolved.entry.is_some(),
        _ => {
            let Some(entry) = resolved.entry else {
                return false;
            };
            if resolved.status == DockSlotStatus::MissingInstance {
                return false;
            }
            let Some(def) = resolved.item_def else {
                return false;
            };
            match action {
                ItemContextAction::SetSculptMode(_) | ItemContextAction::SetSculptStrength(_) => {
                    def.shape.is_some()
                }
                ItemContextAction::SetSculptRadius(r) => def
                    .shape
                    .is_some_and(|s| r >= 1 && r <= s.max_radius.min(MAX_SCULPT_RADIUS)),
                _ => {
                    let Some(place) = def.place.as_ref() else {
                        return false;
                    };
                    match action {
                        ItemContextAction::SetSurface(form) => place.supports(form),
                        ItemContextAction::SetNaturalMode(_) => {
                            entry.context.surface == MaterialForm::Natural
                        }
                        ItemContextAction::SetShape(_) | ItemContextAction::SetRotation(_) => true,
                        ItemContextAction::SizeDown => {
                            entry.context.shape != PlacementShape::Single
                                && entry.context.effective_size() > 1
                        }
                        ItemContextAction::SizeUp => {
                            entry.context.shape != PlacementShape::Single
                                && entry.context.effective_size() < MAX_PLACEMENT_SIZE
                        }
                        ItemContextAction::Close
                        | ItemContextAction::UnbindActive
                        | ItemContextAction::SetSculptMode(_)
                        | ItemContextAction::SetSculptRadius(_)
                        | ItemContextAction::SetSculptStrength(_) => false,
                    }
                }
            }
        }
    }
}

type DockRootQ<'w, 's> = Query<
    'w,
    's,
    (&'static mut Node, &'static mut Visibility),
    (
        With<DockRoot>,
        Without<DockShortageBanner>,
        Without<ItemContextOverlay>,
        Without<ItemContextRegion>,
    ),
>;
type DockBannerQ<'w, 's> = Query<
    'w,
    's,
    (&'static mut Node, &'static mut Visibility),
    (
        With<DockShortageBanner>,
        Without<DockRoot>,
        Without<ItemContextOverlay>,
        Without<ItemContextRegion>,
    ),
>;
type CtxOverlayQ<'w, 's> = Query<
    'w,
    's,
    (&'static mut Node, &'static mut Visibility),
    (
        With<ItemContextOverlay>,
        Without<DockRoot>,
        Without<DockShortageBanner>,
        Without<ItemContextRegion>,
    ),
>;
type CtxRegionQ<'w, 's> = Query<
    'w,
    's,
    (
        &'static ItemContextRegion,
        &'static mut Node,
        &'static mut Visibility,
    ),
    (
        Without<DockRoot>,
        Without<DockShortageBanner>,
        Without<ItemContextOverlay>,
    ),
>;
type DockBtnQ<'w, 's> = Query<
    'w,
    's,
    (
        &'static DockSlotButton,
        &'static mut RelativeCursorPosition,
        &'static mut BackgroundColor,
        &'static mut BorderColor,
    ),
    (Without<ItemContextButton>, Without<DockSwatch>),
>;
type DockSwatchQ<'w, 's> = Query<
    'w,
    's,
    (&'static DockSwatch, &'static mut BackgroundColor),
    (Without<DockSlotButton>, Without<ItemContextButton>),
>;
type CtxBtnQ<'w, 's> = Query<
    'w,
    's,
    (
        &'static ItemContextButton,
        &'static mut RelativeCursorPosition,
        &'static mut BackgroundColor,
        &'static mut BorderColor,
    ),
    (Without<DockSlotButton>, Without<DockSwatch>),
>;
type DockTextQ<'w, 's> = Query<
    'w,
    's,
    (
        &'static DockTextSlot,
        &'static mut Text,
        &'static mut TextColor,
    ),
    Without<ItemContextTextSlot>,
>;
type CtxTextQ<'w, 's> = Query<
    'w,
    's,
    (
        &'static ItemContextTextSlot,
        &'static mut Text,
        &'static mut TextColor,
    ),
    Without<DockTextSlot>,
>;

#[derive(SystemParam)]
struct DockAndCtxNodes<'w, 's> {
    dock_root: DockRootQ<'w, 's>,
    shortage_banner: DockBannerQ<'w, 's>,
    ctx_overlay: CtxOverlayQ<'w, 's>,
    ctx_regions: CtxRegionQ<'w, 's>,
    dock_buttons: DockBtnQ<'w, 's>,
    dock_swatches: DockSwatchQ<'w, 's>,
    ctx_buttons: CtxBtnQ<'w, 's>,
    dock_texts: DockTextQ<'w, 's>,
    ctx_texts: CtxTextQ<'w, 's>,
}

struct DockSyncCache {
    initialized: bool,
    route_key: Option<(GameMode, Option<UiPage>, u64)>,
    registry_epoch: u64,
    registry_ptr: usize,
    last_dock_show: bool,
    last_ctx_show: bool,
    last_inv_interactive: bool,
    last_shortage: Option<(u32, u32)>,
    last_dock_hover_mask: u8,
    dock_active_slot: usize,
    dock_is_creative: bool,
    dock_slot_statuses: [DockSlotStatus; DEFAULT_DOCK_SLOTS],
    last_ctx_visual_left_held: bool,
    last_ctx_hover_mask: u64,
}

impl Default for DockSyncCache {
    fn default() -> Self {
        Self {
            initialized: false,
            route_key: None,
            registry_epoch: 0,
            registry_ptr: 0,
            last_dock_show: false,
            last_ctx_show: false,
            last_inv_interactive: false,
            last_shortage: None,
            last_dock_hover_mask: 0,
            dock_active_slot: 0,
            dock_is_creative: false,
            dock_slot_statuses: [DockSlotStatus::Empty; DEFAULT_DOCK_SLOTS],
            last_ctx_visual_left_held: false,
            last_ctx_hover_mask: 0,
        }
    }
}

#[inline]
pub(crate) fn reset_rel_if_set(rel: &mut RelativeCursorPosition) {
    if rel.cursor_over || rel.normalized.is_some() {
        *rel = RelativeCursorPosition::default();
    }
}

#[inline]
fn apply_dock_button_style(
    is_active: bool,
    hovered: bool,
    status: DockSlotStatus,
    is_creative: bool,
    bg: &mut BackgroundColor,
    border: &mut BorderColor,
) {
    let next_bg = if is_active {
        SLOT_ACTIVE_BG
    } else if hovered {
        SLOT_HOVER_BG
    } else if status == DockSlotStatus::Depleted && !is_creative {
        SLOT_DEPLETED_BG
    } else {
        SLOT_IDLE_BG
    };
    let next_border = BorderColor::all(if is_active {
        ACCENT_BORDER
    } else if matches!(
        status,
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

fn sync_dock_and_context_ui(
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    cam_state: Res<CameraState>,
    menu: Res<PauseMenuState>,
    edit_state: Res<EditState>,
    inventory: Res<PlayerInventory>,
    mut cache: Local<DockSyncCache>,
    mut ui: DockAndCtxNodes,
) {
    if !cam_state.interactive {
        return;
    }

    let active_page = menu.active_page();
    let route_key = (menu.mode, active_page, menu.nav.route_epoch);
    let route_changed = cache.route_key != Some(route_key);
    cache.route_key = Some(route_key);

    let content = edit_state.registry();
    let registry_epoch = edit_state.registry_epoch();
    let registry_ptr = Arc::as_ptr(content) as usize;
    let registry_changed = !cache.initialized
        || cache.registry_epoch != registry_epoch
        || cache.registry_ptr != registry_ptr;
    cache.registry_epoch = registry_epoch;
    cache.registry_ptr = registry_ptr;

    let show_dock = menu.is_playing() || active_page == Some(UiPage::Inventory);
    let show_ctx = active_page == Some(UiPage::ItemContext);
    let inv_interactive = active_page == Some(UiPage::Inventory);

    if (!cache.initialized || cache.last_dock_show != show_dock)
        && let Ok((mut node, mut vis)) = ui.dock_root.single_mut()
    {
        set_flex_vis(&mut node, &mut vis, show_dock);
    }
    if (!cache.initialized || cache.last_ctx_show != show_ctx)
        && let Ok((mut node, mut vis)) = ui.ctx_overlay.single_mut()
    {
        set_flex_vis(&mut node, &mut vis, show_ctx);
    }

    let shortage = if menu.is_playing() {
        edit_state.preview_shortage
    } else {
        None
    };
    let shortage_changed =
        !cache.initialized || cache.last_dock_show != show_dock || cache.last_shortage != shortage;
    if shortage_changed && let Ok((mut node, mut vis)) = ui.shortage_banner.single_mut() {
        set_flex_vis(&mut node, &mut vis, show_dock && shortage.is_some());
    }

    let dock = &inventory.profile.dock;
    let bag = &inventory.profile.inventory;
    let is_creative = inventory.is_creative();
    let inv_changed = inventory.is_changed();

    if !show_dock {
        for (_, mut rel, _, _) in &mut ui.dock_buttons {
            reset_rel_if_set(&mut rel);
        }
        cache.last_dock_hover_mask = 0;
    } else {
        let dock_data_dirty = !cache.initialized
            || !cache.last_dock_show
            || route_changed
            || inv_changed
            || registry_changed
            || cache.last_inv_interactive != inv_interactive;

        if dock_data_dirty {
            let resolved_slots: [ResolvedDockSlot<'_>; DEFAULT_DOCK_SLOTS] =
                std::array::from_fn(|slot| dock.resolve_slot(slot, bag, content));
            let active_slot = dock.active_slot();
            cache.dock_active_slot = active_slot;
            cache.dock_is_creative = is_creative;
            for (slot, r) in resolved_slots.iter().enumerate() {
                cache.dock_slot_statuses[slot] = r.status;
            }

            let mut hover_mask = 0_u8;
            for (btn, mut rel, mut bg, mut border) in &mut ui.dock_buttons {
                if route_changed || !inv_interactive {
                    reset_rel_if_set(&mut rel);
                }
                let r = &resolved_slots[btn.0];
                let hovered = inv_interactive && rel.cursor_over;
                if hovered && btn.0 < DEFAULT_DOCK_SLOTS {
                    hover_mask |= 1_u8 << btn.0;
                }
                apply_dock_button_style(
                    btn.0 == active_slot,
                    hovered,
                    r.status,
                    is_creative,
                    &mut bg,
                    &mut border,
                );
            }
            cache.last_dock_hover_mask = hover_mask;

            for (swatch, mut bg) in &mut ui.dock_swatches {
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

            for (text_slot, mut text, mut color) in &mut ui.dock_texts {
                match *text_slot {
                    DockTextSlot::Shortage => {
                        if let Some((needed, available)) = shortage {
                            set_text(&mut text, &format!("Need x{needed} (Have x{available})"));
                        }
                    }
                    DockTextSlot::Title(slot) => {
                        let r = &resolved_slots[slot];
                        let label = match r.item_def {
                            Some(def) => {
                                format!("[{}] {}", slot + 1, short_name(&def.display_name))
                            }
                            None => match r.entry {
                                Some(e) => format!("[{}] {}", slot + 1, e.target.item_id()),
                                None => format!("[{}] Empty", slot + 1),
                            },
                        };
                        set_text(&mut text, &label);
                        let next_color = match r.status {
                            DockSlotStatus::Empty => TEXT_MUTED,
                            DockSlotStatus::Depleted if !is_creative => TEXT_MUTED,
                            DockSlotStatus::MissingInstance | DockSlotStatus::UnknownItem => {
                                TEXT_ERR
                            }
                            _ => TEXT_PRIMARY,
                        };
                        if color.0 != next_color {
                            color.0 = next_color;
                        }
                    }
                    DockTextSlot::Meta(slot) => {
                        let r = &resolved_slots[slot];
                        set_text(&mut text, &format_dock_meta(r));
                        if color.0 != TEXT_MUTED {
                            color.0 = TEXT_MUTED;
                        }
                    }
                    DockTextSlot::Qty(slot) => {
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
                }
            }
        } else {
            if inv_interactive {
                let mut hover_mask = 0_u8;
                for (btn, rel, _, _) in ui.dock_buttons.iter() {
                    if rel.cursor_over && btn.0 < DEFAULT_DOCK_SLOTS {
                        hover_mask |= 1_u8 << btn.0;
                    }
                }
                if hover_mask != cache.last_dock_hover_mask {
                    cache.last_dock_hover_mask = hover_mask;
                    let active_slot = cache.dock_active_slot;
                    let creative = cache.dock_is_creative;
                    for (btn, rel, mut bg, mut border) in &mut ui.dock_buttons {
                        apply_dock_button_style(
                            btn.0 == active_slot,
                            rel.cursor_over,
                            cache.dock_slot_statuses[btn.0],
                            creative,
                            &mut bg,
                            &mut border,
                        );
                    }
                }
            }
            if shortage_changed && let Some((needed, available)) = shortage {
                for (text_slot, mut text, _) in &mut ui.dock_texts {
                    if matches!(*text_slot, DockTextSlot::Shortage) {
                        set_text(&mut text, &format!("Need x{needed} (Have x{available})"));
                        break;
                    }
                }
            }
        }
    }

    if !show_ctx {
        for (_, mut rel, _, _) in &mut ui.ctx_buttons {
            reset_rel_if_set(&mut rel);
        }
        cache.last_ctx_hover_mask = 0;
        cache.last_ctx_visual_left_held = false;
    } else {
        let visual_left_held =
            mouse_buttons.pressed(MouseButton::Left) && !menu.nav.await_left_release;
        let ctx_data_dirty = !cache.initialized
            || !cache.last_ctx_show
            || route_changed
            || inv_changed
            || registry_changed;
        let ctx_hover_mask = if route_changed {
            0
        } else {
            let mut mask = 0_u64;
            for (idx, (_, rel, _, _)) in ui.ctx_buttons.iter().enumerate() {
                if rel.cursor_over && idx < 64 {
                    mask |= 1_u64 << idx;
                }
            }
            mask
        };
        let ctx_btns_dirty = ctx_data_dirty
            || cache.last_ctx_visual_left_held != visual_left_held
            || cache.last_ctx_hover_mask != ctx_hover_mask;

        if ctx_data_dirty || ctx_btns_dirty {
            let active_slot = dock.active_slot();
            let resolved = dock.resolve_slot(active_slot, bag, content);

            if ctx_data_dirty {
                let has_place = resolved.status != DockSlotStatus::MissingInstance
                    && resolved.item_def.is_some_and(|d| d.place.is_some());
                let has_shape = resolved.status != DockSlotStatus::MissingInstance
                    && resolved.item_def.is_some_and(|d| d.shape.is_some());
                let has_mine = resolved.status != DockSlotStatus::MissingInstance
                    && resolved.item_def.is_some_and(|d| d.mine.is_some());
                let show_nat_mode = has_place
                    && resolved
                        .entry
                        .is_some_and(|e| e.context.surface == MaterialForm::Natural);
                let show_empty = !has_place && !has_mine && !has_shape;

                for (region, mut node, mut vis) in &mut ui.ctx_regions {
                    let active = match *region {
                        ItemContextRegion::PlaceSection => has_place,
                        ItemContextRegion::NaturalModeRow => show_nat_mode,
                        ItemContextRegion::ShapeSection => has_shape,
                        ItemContextRegion::MineSection => has_mine,
                        ItemContextRegion::EmptySection => show_empty,
                        ItemContextRegion::UnbindRow => resolved.entry.is_some(),
                    };
                    set_flex_vis(&mut node, &mut vis, active);
                }

                let item_title = resolved
                    .item_def
                    .map_or("Empty", |d| d.display_name.as_str());
                let header_str = if resolved.status == DockSlotStatus::MissingInstance {
                    format!(
                        "ITEM CONTEXT - Slot [{}]: {} (MISSING)",
                        active_slot + 1,
                        item_title
                    )
                } else {
                    format!("ITEM CONTEXT - Slot [{}]: {}", active_slot + 1, item_title)
                };

                let stock_str: Cow<'static, str> = if is_creative {
                    Cow::Borrowed("INF")
                } else {
                    Cow::Owned(format!("x{}", resolved.available_count))
                };
                let summary_str: Cow<'static, str> = match (
                    resolved.status,
                    resolved.entry,
                    resolved.item_def,
                ) {
                    (DockSlotStatus::Empty, _, _) => Cow::Borrowed(
                        "Slot is empty. Open Bag [E] and click or press 1-8 to bind an item.",
                    ),
                    (DockSlotStatus::MissingInstance, _, _) => {
                        Cow::Borrowed("Bound tool instance was dropped or removed from bag.")
                    }
                    (DockSlotStatus::UnknownItem, Some(e), _) => Cow::Owned(format!(
                        "Item '{}' is missing from active pack.",
                        e.target.item_id()
                    )),
                    (_, Some(entry), Some(def)) => {
                        if let Some(shape) = def.shape {
                            let mode = match entry.sculpt.mode {
                                SculptMode::Smooth => "Smooth",
                                SculptMode::Sharpen => "Sharpen",
                            };
                            let eff_r = entry.sculpt.effective_radius(shape.max_radius);
                            Cow::Owned(format!(
                                "Sculpt Tool | Mode: {mode} | Radius: {eff_r}/{} | Strength: {} ({:.2})",
                                shape.max_radius,
                                entry.sculpt.strength_label(),
                                entry.sculpt.strength_f32(),
                            ))
                        } else if let Some(mine) = def.mine {
                            Cow::Owned(format!(
                                "Tool | Mining Speed: {:.1}x | Stock: {stock_str}",
                                mine.speed_multiplier
                            ))
                        } else {
                            let surf = match (entry.context.surface, entry.context.natural_mode) {
                                (MaterialForm::Natural, NaturalPlacementMode::Standard) => {
                                    "Natural (Std)"
                                }
                                (MaterialForm::Natural, NaturalPlacementMode::Adaptive) => {
                                    "Natural (Adaptive)"
                                }
                                (MaterialForm::Natural, NaturalPlacementMode::Flatten) => {
                                    "Natural (Flatten)"
                                }
                                (MaterialForm::Block, _) => "Block",
                            };
                            let shape = match entry.context.shape {
                                PlacementShape::Single => "Single",
                                PlacementShape::Wall => "Wall",
                                PlacementShape::Slab => "Slab",
                                PlacementShape::Sphere => "Sphere",
                            };
                            Cow::Owned(format!(
                                "Surface: {surf} | Shape: {shape} | Size: {} | Rot: {} deg | Stock: {stock_str}",
                                entry.context.effective_size(),
                                u16::from(entry.context.rotation % 4) * 90,
                            ))
                        }
                    }
                    _ => Cow::Borrowed(""),
                };

                let ctx = resolved
                    .entry
                    .map_or_else(PlacementContext::default, |e| e.context);
                let eff_size = ctx.effective_size();
                let size_hint: Cow<'static, str> = match ctx.shape {
                    PlacementShape::Single => Cow::Borrowed("1x1x1"),
                    PlacementShape::Wall => Cow::Owned(format!("{eff_size}x{eff_size}x1 Wall")),
                    PlacementShape::Slab => Cow::Owned(format!("{eff_size}x1x{eff_size} Slab")),
                    PlacementShape::Sphere => {
                        let approx = match eff_size {
                            1 => 7,
                            2 => 33,
                            _ => 123,
                        };
                        Cow::Owned(format!("R={eff_size} (~{approx} vox)"))
                    }
                };

                for (slot, mut text, mut color) in &mut ui.ctx_texts {
                    match *slot {
                        ItemContextTextSlot::Header => set_text(&mut text, &header_str),
                        ItemContextTextSlot::Summary => {
                            set_text(&mut text, &summary_str);
                            let next_color = if resolved.status == DockSlotStatus::MissingInstance {
                                TEXT_ERR
                            } else {
                                TEXT_MUTED
                            };
                            if color.0 != next_color {
                                color.0 = next_color;
                            }
                        }
                        ItemContextTextSlot::SizeValue => {
                            set_text(&mut text, &eff_size.to_string());
                        }
                        ItemContextTextSlot::SizeHint => set_text(&mut text, &size_hint),
                        ItemContextTextSlot::MineSpeed => {
                            let spd = resolved
                                .item_def
                                .and_then(|d| d.mine)
                                .map_or(1.0, |m| m.speed_multiplier);
                            set_text(&mut text, &format!("Mining Speed: {spd:.1}x"));
                        }
                        ItemContextTextSlot::EmptyHint => {
                            let msg = if resolved.status == DockSlotStatus::MissingInstance {
                                "Bound tool instance was removed from bag. Unbind or rebind in Bag [E]."
                            } else {
                                "Open Bag [E] and click or press 1-8 to bind an item."
                            };
                            set_text(&mut text, msg);
                        }
                    }
                }
            }

            if ctx_btns_dirty {
                let disabled_border = BorderColor::all(DISABLED_BORDER);
                for (btn, mut rel, mut bg, mut border) in &mut ui.ctx_buttons {
                    if route_changed {
                        reset_rel_if_set(&mut rel);
                    }
                    let enabled = context_action_enabled(btn.0, &resolved);
                    if !enabled {
                        if bg.0 != DISABLED_BG {
                            bg.0 = DISABLED_BG;
                        }
                        if *border != disabled_border {
                            *border = disabled_border;
                        }
                        continue;
                    }
                    let hovered = rel.cursor_over;
                    let pressed = hovered && visual_left_held;
                    let active_ctx = resolved.entry.map(|e| e.context);
                    let active_sculpt = resolved.entry.map(|e| e.sculpt);
                    let max_sculpt_r = resolved
                        .item_def
                        .and_then(|d| d.shape)
                        .map_or(MAX_SCULPT_RADIUS, |s| s.max_radius);
                    let tone = match btn.0 {
                        ItemContextAction::Close => ButtonTone::Accent,
                        ItemContextAction::UnbindActive => ButtonTone::Danger,
                        ItemContextAction::SetSurface(form)
                            if active_ctx.is_some_and(|c| c.surface == form) =>
                        {
                            ButtonTone::Accent
                        }
                        ItemContextAction::SetNaturalMode(mode)
                            if active_ctx.is_some_and(|c| {
                                c.surface == MaterialForm::Natural && c.natural_mode == mode
                            }) =>
                        {
                            ButtonTone::Accent
                        }
                        ItemContextAction::SetShape(shape)
                            if active_ctx.is_some_and(|c| c.shape == shape) =>
                        {
                            ButtonTone::Accent
                        }
                        ItemContextAction::SetRotation(rot)
                            if active_ctx.is_some_and(|c| c.rotation % 4 == rot) =>
                        {
                            ButtonTone::Accent
                        }
                        ItemContextAction::SetSculptMode(mode)
                            if active_sculpt.is_some_and(|s| s.mode == mode) =>
                        {
                            ButtonTone::Accent
                        }
                        ItemContextAction::SetSculptRadius(r)
                            if active_sculpt
                                .is_some_and(|s| s.effective_radius(max_sculpt_r) == r) =>
                        {
                            ButtonTone::Accent
                        }
                        ItemContextAction::SetSculptStrength(lvl)
                            if active_sculpt.is_some_and(|s| s.strength_level() == lvl) =>
                        {
                            ButtonTone::Accent
                        }
                        _ => ButtonTone::Normal,
                    };
                    apply_button_style(tone, hovered, pressed, &mut bg, &mut border);
                }
            }
        }
        cache.last_ctx_hover_mask = ctx_hover_mask;
        cache.last_ctx_visual_left_held = visual_left_held;
    }

    cache.initialized = true;
    cache.last_dock_show = show_dock;
    cache.last_ctx_show = show_ctx;
    cache.last_inv_interactive = inv_interactive;
    cache.last_shortage = shortage;
}

pub(crate) fn short_name(name: &str) -> &str {
    name.split_whitespace().next().unwrap_or(name)
}

pub(crate) fn format_dock_meta(resolved: &ResolvedDockSlot<'_>) -> Cow<'static, str> {
    let Some(entry) = resolved.entry else {
        return Cow::Borrowed("--");
    };
    let Some(def) = resolved.item_def else {
        return Cow::Borrowed("ERR");
    };
    if let Some(shape) = def.shape {
        let mode = match entry.sculpt.mode {
            SculptMode::Smooth => "Sm",
            SculptMode::Sharpen => "Sh",
        };
        return Cow::Owned(format!(
            "Scl {mode} R{}",
            entry.sculpt.effective_radius(shape.max_radius)
        ));
    }
    if let Some(mine) = def.mine {
        return Cow::Owned(format!("Tool {:.1}x", mine.speed_multiplier));
    }
    let surf = match (entry.context.surface, entry.context.natural_mode) {
        (MaterialForm::Natural, NaturalPlacementMode::Standard) => "Nat",
        (MaterialForm::Natural, NaturalPlacementMode::Adaptive) => "Nat.Adp",
        (MaterialForm::Natural, NaturalPlacementMode::Flatten) => "Nat.Flt",
        (MaterialForm::Block, _) => "Blk",
    };
    let s = entry.context.effective_size();
    match entry.context.shape {
        PlacementShape::Single => Cow::Owned(format!("{surf} 1x1")),
        PlacementShape::Wall => Cow::Owned(format!("{surf} Wall{s}")),
        PlacementShape::Slab => Cow::Owned(format!("{surf} Slab{s}")),
        PlacementShape::Sphere => Cow::Owned(format!("{surf} Sph{s}")),
    }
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
    use storage::WorldStorage;
    use voxel::{BlockId, ChunkCoord, LocalPos};
    use world::{CharacterState, VOXEL_SIZE_METERS};

    use super::*;
    use crate::data_paths::LocalDataPaths;
    use crate::editing::EditingPlugin;
    use crate::hud::HudPlugin;
    use crate::inventory_ui::{InventoryOverlay, InventoryUiPlugin};
    use crate::menu::{GameMode, MenuAction, MenuButton, MenuPlugin};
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
                std::env::temp_dir().join(format!("verdantor_dock_ui_{}_{id}", std::process::id()));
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

    fn click_cell(app: &mut App, x: u8, y: u8) {
        let world = app.world_mut();
        for (_, mut rel) in world
            .query::<(&DockSlotButton, &mut RelativeCursorPosition)>()
            .iter_mut(world)
        {
            rel.cursor_over = false;
        }
        for (cell, mut rel) in world
            .query::<(&InventoryCell, &mut RelativeCursorPosition)>()
            .iter_mut(world)
        {
            rel.cursor_over = cell.x == x && cell.y == y;
        }
        world
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .reset_all();
    }

    fn click_dock_slot(app: &mut App, slot: usize, button: MouseButton) {
        let world = app.world_mut();
        for (_, mut rel) in world
            .query::<(&InventoryCell, &mut RelativeCursorPosition)>()
            .iter_mut(world)
        {
            rel.cursor_over = false;
        }
        for (btn, mut rel) in world
            .query::<(&DockSlotButton, &mut RelativeCursorPosition)>()
            .iter_mut(world)
        {
            rel.cursor_over = btn.0 == slot;
        }
        world
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(button);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .reset_all();
    }

    fn click_ctx(app: &mut App, action: ItemContextAction, release: bool) {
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
        if release {
            app.world_mut()
                .resource_mut::<ButtonInput<MouseButton>>()
                .reset_all();
        }
    }

    fn click_title_or_menu(app: &mut App, title: Option<TitleAction>, menu: Option<MenuAction>) {
        let world = app.world_mut();
        for (btn, mut rel) in world
            .query::<(&TitleButton, &mut RelativeCursorPosition)>()
            .iter_mut(world)
        {
            rel.cursor_over = title.is_some_and(|t| btn.0 == t);
        }
        for (btn, mut rel) in world
            .query::<(&MenuButton, &mut RelativeCursorPosition)>()
            .iter_mut(world)
        {
            rel.cursor_over = menu.is_some_and(|m| btn.0 == m);
        }
        world
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .reset_all();
    }

    fn settle_world(app: &mut App) {
        let deadline = std::time::Instant::now() + Duration::from_secs(15);
        while std::time::Instant::now() < deadline {
            app.update();
            let sync = app.world().resource::<WorldSyncState>();
            if sync.is_settled() && sync.visible_mesh_count() > 0 {
                return;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        panic!("world settle timeout");
    }

    #[test]
    fn dock_bind_context_c_panel_multi_shape_shortage_and_save_reload_roundtrip() {
        let saves = TempSaves::new();
        let mut app = setup_app(saves.0.clone());

        click_title_or_menu(&mut app, Some(TitleAction::OpenNewWorld), None);
        click_title_or_menu(&mut app, Some(TitleAction::CreateAndPlay), None);
        settle_world(&mut app);

        // 1. 给予 10 个 core:rock 与 1 把 core:stone_pick，在背包中把同一堆 rock 绑定到槽 1 和槽 2，工具绑定到槽 3。
        {
            let world = app.world_mut();
            let reg = Arc::clone(world.resource::<EditState>().registry());
            let mut inv = world.resource_mut::<PlayerInventory>();
            assert_eq!(inv.profile.inventory.add_item("core:rock", 10, &reg), 0);
            assert_eq!(
                inv.profile.inventory.add_item("core:stone_pick", 1, &reg),
                0
            );
        }
        press_key(&mut app, KeyCode::KeyE);
        assert_eq!(
            app.world().resource::<PauseMenuState>().active_page(),
            Some(UiPage::Inventory)
        );
        // 选中 (0,0) 的 core:rock，左键点击 Dock 槽 0 与槽 1 建立两条独立纯引用。
        click_cell(&mut app, 0, 0);
        click_dock_slot(&mut app, 0, MouseButton::Left);
        click_dock_slot(&mut app, 1, MouseButton::Left);
        // 移开 Dock 光标并右键取消手持，再拿起工具 (1,0) 绑定到槽 3 (index 2)，绑定槽 4 (index 3) 后右键解绑槽 4 验证不丢物。
        {
            let world = app.world_mut();
            for (_, mut rel) in world
                .query::<(&DockSlotButton, &mut RelativeCursorPosition)>()
                .iter_mut(world)
            {
                rel.cursor_over = false;
            }
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .press(MouseButton::Right);
        }
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .reset_all();
        click_cell(&mut app, 1, 0);
        click_dock_slot(&mut app, 2, MouseButton::Left);
        click_dock_slot(&mut app, 3, MouseButton::Left);
        click_dock_slot(&mut app, 3, MouseButton::Right);
        {
            let dock = &app.world().resource::<PlayerInventory>().profile.dock;
            assert_eq!(dock.entry(0).unwrap().target.item_id(), "core:rock");
            assert_eq!(dock.entry(1).unwrap().target.item_id(), "core:rock");
            assert!(matches!(
                dock.entry(2).unwrap().target,
                simulation::DockTarget::Instance { ref item_id, .. } if item_id == "core:stone_pick"
            ));
            assert!(dock.entry(3).is_none());
        }
        assert_eq!(
            app.world()
                .resource::<PlayerInventory>()
                .profile
                .inventory
                .total_count("core:stone_pick"),
            1
        );
        press_key(&mut app, KeyCode::KeyE);
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Playing
        );

        // 2. 切回槽 1，按 C 打开 UiPage::ItemContext 验证排他 Flex，设为 Natural + Sphere (size=1 -> ~7格)，按住 LMB 点 Close 防穿透。
        press_key(&mut app, KeyCode::Digit1);
        press_key(&mut app, KeyCode::KeyC);
        assert_eq!(
            app.world().resource::<PauseMenuState>().active_page(),
            Some(UiPage::ItemContext)
        );
        {
            let world = app.world_mut();
            assert_eq!(
                world
                    .query_filtered::<&Node, With<ItemContextOverlay>>()
                    .single(world)
                    .unwrap()
                    .display,
                Display::Flex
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
                    .query_filtered::<&Node, With<DockRoot>>()
                    .single(world)
                    .unwrap()
                    .display,
                Display::None
            );
        }
        click_ctx(
            &mut app,
            ItemContextAction::SetSurface(MaterialForm::Natural),
            true,
        );
        click_ctx(
            &mut app,
            ItemContextAction::SetShape(PlacementShape::Sphere),
            true,
        );
        click_ctx(&mut app, ItemContextAction::Close, false);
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

        // 切槽 2 -> C -> 设为 Block + Wall + Size 2 (4格) + Rotation 1。
        press_key(&mut app, KeyCode::Digit2);
        press_key(&mut app, KeyCode::KeyC);
        click_ctx(
            &mut app,
            ItemContextAction::SetSurface(MaterialForm::Block),
            true,
        );
        click_ctx(
            &mut app,
            ItemContextAction::SetShape(PlacementShape::Wall),
            true,
        );
        click_ctx(&mut app, ItemContextAction::SizeUp, true);
        click_ctx(&mut app, ItemContextAction::SetRotation(1), true);
        press_key(&mut app, KeyCode::Escape);
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Playing
        );

        // 3. 对准地表，先用槽 1 (Natural Sphere size=1 -> <=7格) 建造扣料，再在前方开阔处切槽 2 (Block Wall size=2 -> 4格，剩余2个触发缺料红框拒绝！)。
        let (target_place, wall_aim_point) = {
            let world = app.world_mut();
            let (stand_hit, hit, wall_hit) = {
                let c = world
                    .non_send::<StreamerHost>()
                    .streamer
                    .as_ref()
                    .unwrap()
                    .collider();
                (
                    c.raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
                        .unwrap(),
                    c.raycast([8.25, 24.0, 6.25], [0.0, -1.0, 0.0], 32.0)
                        .unwrap(),
                    c.raycast([10.25, 24.0, 6.25], [0.0, -1.0, 0.0], 32.0)
                        .unwrap(),
                )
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
            tf.look_at(Vec3::from_array(hit.point_m), Vec3::Y);
            (hit.place_voxel, wall_hit.point_m)
        };

        press_key(&mut app, KeyCode::Digit1);
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Right);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .reset_all();
        let after_sphere = app
            .world()
            .resource::<PlayerInventory>()
            .profile
            .inventory
            .total_count("core:rock");
        assert!((3..10).contains(&after_sphere));
        let sphere_cc =
            ChunkCoord::from_world_voxel(target_place[0], target_place[1], target_place[2]);
        let sphere_lp =
            LocalPos::from_world_voxel(target_place[0], target_place[1], target_place[2]);
        assert!(
            app.world()
                .non_send::<StreamerHost>()
                .streamer
                .as_ref()
                .unwrap()
                .chunk(sphere_cc)
                .unwrap()
                .get(sphere_lp.index())
                .natural
                .is_inside()
        );

        // 将剩余 core:rock 消耗到 2 个，瞄准旁边开阔地表切槽 2 (Wall 2x2) 触发缺料红框与拒建！
        if after_sphere > 2 {
            let excess = after_sphere - 2;
            app.world_mut()
                .resource_mut::<PlayerInventory>()
                .profile
                .inventory
                .consume_item("core:rock", excess);
        }
        {
            let world = app.world_mut();
            let mut tf = world
                .query_filtered::<&mut Transform, With<FlyCamera>>()
                .single_mut(world)
                .unwrap();
            tf.look_at(Vec3::from_array(wall_aim_point), Vec3::Y);
        }
        press_key(&mut app, KeyCode::Digit2);
        app.update();
        let shortage = app
            .world()
            .resource::<EditState>()
            .preview_shortage
            .expect("Wall 2x2 with only 2 rock must report shortage");
        assert!(shortage.0 >= 3 && shortage.1 == 2);
        // 确认右键缺料严格拒建：0扣料、0落块。
        let wall_check = {
            let world = app.world_mut();
            let (tr, fwd) = {
                let tf = world
                    .query_filtered::<&Transform, With<FlyCamera>>()
                    .single(world)
                    .unwrap();
                (tf.translation, *tf.forward())
            };
            let origin = world.resource::<CameraState>().world_meters_f32(tr);
            let s = world.non_send::<StreamerHost>().streamer.as_ref().unwrap();
            let h = s
                .collider()
                .raycast(origin, [fwd.x, fwd.y, fwd.z], 12.0)
                .unwrap();
            simulation::pick_voxel_from_hit(s, h).unwrap().place_coord
        };
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Right);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .reset_all();
        assert_eq!(
            app.world()
                .resource::<PlayerInventory>()
                .profile
                .inventory
                .total_count("core:rock"),
            2
        );
        let w_cc = ChunkCoord::from_world_voxel(wall_check[0], wall_check[1], wall_check[2]);
        let w_lp = LocalPos::from_world_voxel(wall_check[0], wall_check[1], wall_check[2]);
        assert_eq!(
            app.world()
                .non_send::<StreamerHost>()
                .streamer
                .as_ref()
                .unwrap()
                .chunk(w_cc)
                .unwrap()
                .get(w_lp.index())
                .block,
            BlockId(0)
        );

        // 4. Save & Title -> 重开世界，完整恢复 Dock 槽预设与激活槽！
        press_key(&mut app, KeyCode::Escape);
        click_title_or_menu(&mut app, None, Some(MenuAction::SaveAndTitle));
        let reg = Arc::clone(&app.world().resource::<BaseContentRegistry>().0);
        let saves_dir = LocalDataPaths::from_root(saves.0.clone()).saves_dir();
        let world_dir = storage::list_worlds(&saves_dir)
            .into_iter()
            .find(|w| w.display_name == "world-1")
            .unwrap()
            .path;
        assert!(!world_dir.join("player.toml").exists());
        let saved_raw = WorldStorage::read_player_state(&world_dir).unwrap();
        let saved = crate::persist::persisted_to_profile(saved_raw.as_ref(), &reg).unwrap();
        assert_eq!(saved.dock.active_slot(), 1);
        assert_eq!(
            saved.dock.entry(0).unwrap().context,
            PlacementContext::new(MaterialForm::Natural, PlacementShape::Sphere, 1, 0)
        );
        assert_eq!(
            saved.dock.entry(1).unwrap().context,
            PlacementContext::new(MaterialForm::Block, PlacementShape::Wall, 2, 1)
        );

        let row = app
            .world()
            .resource::<crate::title::TitleState>()
            .worlds
            .iter()
            .position(|w| w.display_name == "world-1")
            .unwrap();
        click_title_or_menu(&mut app, Some(TitleAction::PlayRow(row)), None);
        let restored = &app.world().resource::<PlayerInventory>().profile.dock;
        assert_eq!(restored.active_slot(), 1);
        assert_eq!(
            restored.entry(0).unwrap().context,
            PlacementContext::new(MaterialForm::Natural, PlacementShape::Sphere, 1, 0)
        );
        assert_eq!(
            restored.entry(1).unwrap().context,
            PlacementContext::new(MaterialForm::Block, PlacementShape::Wall, 2, 1)
        );
        let _ = VOXEL_SIZE_METERS;
    }
}
