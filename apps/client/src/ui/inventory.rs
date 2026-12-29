use std::sync::Arc;

use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy::text::FontSize;
use bevy::ui::{FocusPolicy, RelativeCursorPosition};
use bevy::window::PrimaryWindow;
use content::{ContentRegistry, RecipeDef};
use physics::{CHARACTER_EYE_HEIGHT, CharacterState};
use simulation::{
    DEFAULT_INVENTORY_HEIGHT, DEFAULT_INVENTORY_WIDTH, MoveOutcome, PlacementContext, PlayMode,
    PlayerProfile, rotated_dims,
};

use crate::interaction::editing::EditState;
use crate::interaction::player::{ColliderHoldState, MoveMode, PlayerState};
use crate::ui::menu::{
    ACCENT_BORDER, BTN_BG, BTN_BORDER, ButtonTone, CARD_BG, CARD_BORDER, MenuStep, OVERLAY_BG,
    PauseMenuState, ROW_BG, TEXT_MUTED, TEXT_PRIMARY, UiPage, apply_button_style, set_flex_vis,
    set_text,
};
use renderer::camera::{CameraState, FlyCamera};

const GRID_COLS: u8 = DEFAULT_INVENTORY_WIDTH;
const GRID_ROWS: u8 = DEFAULT_INVENTORY_HEIGHT;
const GRID_SLOTS: usize = (GRID_COLS as usize) * (GRID_ROWS as usize);
const MAX_RECIPE_SLOTS: usize = 20;
const MAX_CREATIVE_SLOTS: usize = 24;

const CELL_PX: f32 = 44.0;
const CELL_GAP: f32 = 2.0;
const CELL_STEP: f32 = CELL_PX + CELL_GAP;
const GRID_W_PX: f32 = GRID_COLS as f32 * CELL_STEP - CELL_GAP;
const GRID_H_PX: f32 = GRID_ROWS as f32 * CELL_STEP - CELL_GAP;

const CELL_IDLE_BG: Color = Color::srgba(0.11, 0.15, 0.21, 0.90);
const CELL_IDLE_BORDER: Color = Color::srgba(0.28, 0.36, 0.48, 0.65);
const CELL_HOVER_BG: Color = Color::srgba(0.18, 0.25, 0.35, 0.95);
const CELL_VALID_BG: Color = Color::srgba(0.15, 0.48, 0.26, 0.90);
const CELL_VALID_BORDER: Color = Color::srgba(0.38, 0.92, 0.52, 0.98);
const CELL_INVALID_BG: Color = Color::srgba(0.52, 0.16, 0.16, 0.90);
const CELL_INVALID_BORDER: Color = Color::srgba(0.95, 0.36, 0.36, 0.98);
const RECIPE_DISABLED_BG: Color = Color::srgba(0.09, 0.12, 0.16, 0.55);
const RECIPE_DISABLED_BORDER: Color = Color::srgba(0.24, 0.28, 0.35, 0.45);

/// 客户端单世界玩家背包与游玩模式资源（切世界时彻底重置并从 `world.redb` 加载）。
#[derive(Resource, Debug, Clone, Default)]
pub struct PlayerInventory {
    pub profile: PlayerProfile,
}

impl PlayerInventory {
    #[must_use]
    pub fn from_profile(profile: PlayerProfile) -> Self {
        Self { profile }
    }

    #[inline]
    #[must_use]
    pub const fn is_creative(&self) -> bool {
        matches!(self.profile.play_mode, PlayMode::Creative)
    }

    pub fn reset(&mut self) {
        self.profile = PlayerProfile::default();
    }
}

/// 统一切换游玩模式：切回 `Survival` 时自动回步行并完整保留原 10×8 生存背包。
pub(crate) fn set_play_mode(
    inventory: &mut PlayerInventory,
    next: PlayMode,
    player: Option<&mut PlayerState>,
    cam_state: &CameraState,
    camera_tf: Option<&Transform>,
) {
    inventory.profile.play_mode = next;
    if next == PlayMode::Survival
        && let Some(player) = player
        && player.mode == MoveMode::Fly
    {
        if let Some(tf) = camera_tf {
            let eye = cam_state.world_meters_f32(tf.translation);
            player.character = CharacterState::new([eye[0], eye[1] - CHARACTER_EYE_HEIGHT, eye[2]]);
        }
        player.mode = MoveMode::Walk;
        player.collider_hold = ColliderHoldState::Active;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HeldItem {
    pub(crate) instance_id: u64,
    pub(crate) rotated: bool,
}

#[derive(Resource, Debug, Default)]
pub(crate) struct InventoryUiState {
    pub(crate) holding: Option<HeldItem>,
}

#[derive(Component)]
pub(crate) struct InventoryOverlay;

#[derive(Component, Clone, Copy, PartialEq, Eq)]
pub(crate) struct InventoryCell {
    pub(crate) x: u8,
    pub(crate) y: u8,
}

#[derive(Component, Clone, Copy)]
struct InventoryItemCard(usize);

#[derive(Component, Clone, Copy, PartialEq, Eq)]
enum InventoryAction {
    Close,
    ToggleMode,
    DropHeld,
    CraftRecipe(usize),
    BindCreativeItem(usize),
}

#[derive(Component)]
struct InventoryButton(InventoryAction);

#[derive(Component, Clone, Copy)]
struct InventoryRecipeRow(usize);

#[derive(Component, Clone, Copy)]
struct InventoryCreativeRow(usize);

#[derive(Component, Clone, Copy, PartialEq, Eq)]
enum InventoryTextSlot {
    SpaceHeader,
    ModeBtn,
    StatusHint,
    RightPanelTitle,
    CardLabel(usize),
    RecipeTitle(usize),
    RecipeInputs(usize),
    CreativeLabel(usize),
}

pub struct InventoryUiPlugin;

impl Plugin for InventoryUiPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<PlayerInventory>()
            .init_resource::<InventoryUiState>()
            .add_systems(Startup, spawn_inventory_ui)
            .add_systems(Update, drive_inventory_ui.in_set(MenuStep::HandleInventory));
    }
}

fn spawn_inventory_ui(mut commands: Commands, menu: Res<PauseMenuState>) {
    let show = menu.active_page() == Some(UiPage::Inventory);
    commands
        .spawn((
            InventoryOverlay,
            GlobalZIndex(20),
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
                padding: UiRect::bottom(Val::Px(72.0)),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            BackgroundColor(OVERLAY_BG),
        ))
        .with_children(|root| {
            root.spawn((
                Node {
                    width: Val::Px(820.0),
                    padding: UiRect::all(Val::Px(20.0)),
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
                // Header bar
                card.spawn(Node {
                    flex_direction: FlexDirection::Row,
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(10.0),
                    ..default()
                })
                .with_children(|hdr| {
                    hdr.spawn((
                        InventoryTextSlot::SpaceHeader,
                        Text::new("INVENTORY (Space: 0 / 80)"),
                        TextFont::from_font_size(FontSize::Px(20.0)),
                        TextColor(TEXT_PRIMARY),
                    ));
                    hdr.spawn(Node {
                        flex_direction: FlexDirection::Row,
                        column_gap: Val::Px(8.0),
                        ..default()
                    })
                    .with_children(|btns| {
                        spawn_inv_btn(
                            btns,
                            "Mode: Survival",
                            InventoryAction::ToggleMode,
                            Val::Px(148.0),
                            32.0,
                            InventoryTextSlot::ModeBtn,
                        );
                        spawn_inv_btn(
                            btns,
                            "Close (E)",
                            InventoryAction::Close,
                            Val::Px(96.0),
                            32.0,
                            (),
                        );
                    });
                });

                // Status & Drop bar
                card.spawn((
                    Node {
                        flex_direction: FlexDirection::Row,
                        justify_content: JustifyContent::SpaceBetween,
                        align_items: AlignItems::Center,
                        padding: UiRect::axes(Val::Px(10.0), Val::Px(6.0)),
                        border_radius: BorderRadius::all(Val::Px(6.0)),
                        ..default()
                    },
                    BackgroundColor(ROW_BG),
                ))
                .with_children(|bar| {
                    bar.spawn((
                        InventoryTextSlot::StatusHint,
                        Text::new(
                            "LMB: Pick/Place | R: Rotate | RMB: Split/Cancel | 1-8/Dock: Bind | X: Drop",
                        ),
                        TextFont::from_font_size(FontSize::Px(13.0)),
                        TextColor(TEXT_MUTED),
                    ));
                    spawn_inv_btn(
                        bar,
                        "Drop (X)",
                        InventoryAction::DropHeld,
                        Val::Px(84.0),
                        26.0,
                        (),
                    );
                });

                // Main split: 10x8 spatial grid (left) + Crafting list (right)
                card.spawn(Node {
                    flex_direction: FlexDirection::Row,
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::FlexStart,
                    column_gap: Val::Px(16.0),
                    ..default()
                })
                .with_children(|body| {
                    // 10x8 Grid container
                    body.spawn(Node {
                        position_type: PositionType::Relative,
                        width: Val::Px(GRID_W_PX),
                        height: Val::Px(GRID_H_PX),
                        ..default()
                    })
                    .with_children(|grid| {
                        for y in 0..GRID_ROWS {
                            for x in 0..GRID_COLS {
                                grid.spawn((
                                    InventoryCell { x, y },
                                    RelativeCursorPosition::default(),
                                    Node {
                                        position_type: PositionType::Absolute,
                                        left: Val::Px(f32::from(x) * CELL_STEP),
                                        top: Val::Px(f32::from(y) * CELL_STEP),
                                        width: Val::Px(CELL_PX),
                                        height: Val::Px(CELL_PX),
                                        border: UiRect::all(Val::Px(1.0)),
                                        border_radius: BorderRadius::all(Val::Px(4.0)),
                                        ..default()
                                    },
                                    BackgroundColor(CELL_IDLE_BG),
                                    BorderColor::all(CELL_IDLE_BORDER),
                                ));
                            }
                        }

                        for slot_idx in 0..GRID_SLOTS {
                            grid.spawn((
                                InventoryItemCard(slot_idx),
                                FocusPolicy::Pass,
                                Visibility::Hidden,
                                Node {
                                    display: Display::None,
                                    position_type: PositionType::Absolute,
                                    justify_content: JustifyContent::Center,
                                    align_items: AlignItems::Center,
                                    padding: UiRect::all(Val::Px(3.0)),
                                    border: UiRect::all(Val::Px(1.5)),
                                    border_radius: BorderRadius::all(Val::Px(4.0)),
                                    ..default()
                                },
                                BackgroundColor(BTN_BG),
                                BorderColor::all(BTN_BORDER),
                            ))
                            .with_child((
                                InventoryTextSlot::CardLabel(slot_idx),
                                Text::new(""),
                                TextFont::from_font_size(FontSize::Px(11.0)),
                                TextColor(TEXT_PRIMARY),
                            ));
                        }
                    });

                    // Crafting / Creative Catalog panel (2-column wrap grid so expanded packs fit within 720p)
                    body.spawn((
                        Node {
                            width: Val::Px(380.0),
                            min_height: Val::Px(GRID_H_PX),
                            padding: UiRect::all(Val::Px(10.0)),
                            flex_direction: FlexDirection::Column,
                            align_items: AlignItems::Stretch,
                            row_gap: Val::Px(8.0),
                            border: UiRect::all(Val::Px(1.0)),
                            border_radius: BorderRadius::all(Val::Px(6.0)),
                            ..default()
                        },
                        BackgroundColor(ROW_BG),
                        BorderColor::all(CELL_IDLE_BORDER),
                    ))
                    .with_children(|craft| {
                        craft.spawn((
                            InventoryTextSlot::RightPanelTitle,
                            Text::new("CRAFTING"),
                            TextFont::from_font_size(FontSize::Px(15.0)),
                            TextColor(TEXT_PRIMARY),
                        ));
                        craft
                            .spawn(Node {
                                width: Val::Percent(100.0),
                                flex_direction: FlexDirection::Row,
                                flex_wrap: FlexWrap::Wrap,
                                align_items: AlignItems::FlexStart,
                                row_gap: Val::Px(6.0),
                                column_gap: Val::Px(6.0),
                                ..default()
                            })
                            .with_children(|list| {
                                for idx in 0..MAX_RECIPE_SLOTS {
                                    list.spawn((
                                        InventoryRecipeRow(idx),
                                        InventoryButton(InventoryAction::CraftRecipe(idx)),
                                        RelativeCursorPosition::default(),
                                        Visibility::Hidden,
                                        Node {
                                            display: Display::None,
                                            width: Val::Percent(48.5),
                                            flex_direction: FlexDirection::Column,
                                            align_items: AlignItems::FlexStart,
                                            row_gap: Val::Px(2.0),
                                            padding: UiRect::axes(Val::Px(8.0), Val::Px(5.0)),
                                            border: UiRect::all(Val::Px(1.0)),
                                            border_radius: BorderRadius::all(Val::Px(5.0)),
                                            ..default()
                                        },
                                        BackgroundColor(BTN_BG),
                                        BorderColor::all(BTN_BORDER),
                                    ))
                                    .with_children(|row| {
                                        row.spawn((
                                            InventoryTextSlot::RecipeTitle(idx),
                                            Text::new(""),
                                            TextFont::from_font_size(FontSize::Px(12.0)),
                                            TextColor(TEXT_PRIMARY),
                                        ));
                                        row.spawn((
                                            InventoryTextSlot::RecipeInputs(idx),
                                            Text::new(""),
                                            TextFont::from_font_size(FontSize::Px(10.0)),
                                            TextColor(TEXT_MUTED),
                                        ));
                                    });
                                }
                                for idx in 0..MAX_CREATIVE_SLOTS {
                                    list.spawn((
                                        InventoryCreativeRow(idx),
                                        InventoryButton(InventoryAction::BindCreativeItem(idx)),
                                        RelativeCursorPosition::default(),
                                        Visibility::Hidden,
                                        Node {
                                            display: Display::None,
                                            width: Val::Percent(48.5),
                                            flex_direction: FlexDirection::Row,
                                            justify_content: JustifyContent::SpaceBetween,
                                            align_items: AlignItems::Center,
                                            padding: UiRect::axes(Val::Px(8.0), Val::Px(5.0)),
                                            border: UiRect::all(Val::Px(1.0)),
                                            border_radius: BorderRadius::all(Val::Px(5.0)),
                                            ..default()
                                        },
                                        BackgroundColor(BTN_BG),
                                        BorderColor::all(BTN_BORDER),
                                    ))
                                    .with_child((
                                        InventoryTextSlot::CreativeLabel(idx),
                                        Text::new(""),
                                        TextFont::from_font_size(FontSize::Px(11.5)),
                                        TextColor(TEXT_PRIMARY),
                                    ));
                                }
                            });
                    });
                });
            });
        });
}

fn spawn_inv_btn(
    parent: &mut ChildSpawnerCommands,
    label: &str,
    action: InventoryAction,
    width: Val,
    height_px: f32,
    text_marker: impl Bundle,
) {
    parent
        .spawn((
            InventoryButton(action),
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
            TextFont::from_font_size(FontSize::Px(13.0)),
            TextColor(TEXT_PRIMARY),
            text_marker,
        ));
}

type InvOverlayQ<'w, 's> = Query<
    'w,
    's,
    (&'static mut Node, &'static mut Visibility),
    (
        With<InventoryOverlay>,
        Without<InventoryItemCard>,
        Without<InventoryRecipeRow>,
        Without<InventoryCreativeRow>,
    ),
>;
type InvCellQ<'w, 's> = Query<
    'w,
    's,
    (
        &'static InventoryCell,
        &'static mut RelativeCursorPosition,
        &'static mut BackgroundColor,
        &'static mut BorderColor,
    ),
    (Without<InventoryItemCard>, Without<InventoryButton>),
>;
type InvCardQ<'w, 's> = Query<
    'w,
    's,
    (
        &'static InventoryItemCard,
        &'static mut Node,
        &'static mut Visibility,
        &'static mut BackgroundColor,
        &'static mut BorderColor,
    ),
    (
        Without<InventoryOverlay>,
        Without<InventoryRecipeRow>,
        Without<InventoryCreativeRow>,
        Without<InventoryCell>,
        Without<InventoryButton>,
    ),
>;
type InvBtnQ<'w, 's> = Query<
    'w,
    's,
    (
        &'static InventoryButton,
        &'static mut RelativeCursorPosition,
        &'static mut BackgroundColor,
        &'static mut BorderColor,
    ),
    (Without<InventoryCell>, Without<InventoryItemCard>),
>;
type InvRecipeRowQ<'w, 's> = Query<
    'w,
    's,
    (
        &'static InventoryRecipeRow,
        &'static mut Node,
        &'static mut Visibility,
    ),
    (
        Without<InventoryOverlay>,
        Without<InventoryItemCard>,
        Without<InventoryCreativeRow>,
    ),
>;
type InvCreativeRowQ<'w, 's> = Query<
    'w,
    's,
    (
        &'static InventoryCreativeRow,
        &'static mut Node,
        &'static mut Visibility,
    ),
    (
        Without<InventoryOverlay>,
        Without<InventoryItemCard>,
        Without<InventoryRecipeRow>,
    ),
>;
type InvTextQ<'w, 's> = Query<
    'w,
    's,
    (
        &'static InventoryTextSlot,
        &'static mut Text,
        &'static mut TextColor,
    ),
>;

#[derive(SystemParam)]
struct InventoryUiNodes<'w, 's> {
    overlay: InvOverlayQ<'w, 's>,
    cells: InvCellQ<'w, 's>,
    cards: InvCardQ<'w, 's>,
    buttons: InvBtnQ<'w, 's>,
    recipe_rows: InvRecipeRowQ<'w, 's>,
    creative_rows: InvCreativeRowQ<'w, 's>,
    texts: InvTextQ<'w, 's>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "背包界面在单帧内同步空间拖拽、旋转预览、合成操作与统一路由显隐"
)]
fn drive_inventory_ui(
    keys: Res<ButtonInput<KeyCode>>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    mut menu: ResMut<PauseMenuState>,
    mut cam_state: ResMut<CameraState>,
    mut player: ResMut<PlayerState>,
    fly_cam: Query<&Transform, With<FlyCamera>>,
    edit_state: Res<EditState>,
    mut inventory: ResMut<PlayerInventory>,
    mut ui_state: ResMut<InventoryUiState>,
    mut primary: Query<&mut Window, With<PrimaryWindow>>,
    mut last_route_key: Local<Option<(Option<UiPage>, u64)>>,
    mut ui: InventoryUiNodes,
) {
    if !cam_state.interactive {
        return;
    }

    let route_key = (menu.active_page(), menu.nav.route_epoch);
    let route_changed = *last_route_key != Some(route_key);
    *last_route_key = Some(route_key);

    let show_inv = menu.active_page() == Some(UiPage::Inventory);
    if !show_inv {
        ui_state.holding = None;
        if let Ok((mut node, mut vis)) = ui.overlay.single_mut() {
            set_flex_vis(&mut node, &mut vis, false);
        }
        for (_, mut rel, _, _) in &mut ui.cells {
            *rel = RelativeCursorPosition::default();
        }
        for (_, mut rel, _, _) in &mut ui.buttons {
            *rel = RelativeCursorPosition::default();
        }
        return;
    }

    let content = Arc::clone(edit_state.registry());
    if let Some(held) = ui_state.holding
        && inventory
            .profile
            .inventory
            .instance(held.instance_id)
            .is_none()
    {
        ui_state.holding = None;
    }

    let left_held = mouse_buttons.pressed(MouseButton::Left);
    let hovered_cell = ui
        .cells
        .iter()
        .find(|(_, rel, _, _)| rel.cursor_over)
        .map(|(c, _, _, _)| (c.x, c.y));

    if !menu.window_unfocused && !menu.nav.input_consumed_this_frame {
        if keys.just_pressed(KeyCode::KeyR)
            && let Some(ref mut held) = ui_state.holding
        {
            held.rotated = !held.rotated;
        }
        if keys.just_pressed(KeyCode::KeyX)
            && let Some(held) = ui_state.holding.take()
        {
            let _ = inventory
                .profile
                .inventory
                .remove_instance(held.instance_id);
        }

        if menu.nav.can_process_click(&mouse_buttons) {
            let is_creative = inventory.is_creative();
            let triggered_btn = ui
                .buttons
                .iter()
                .find(|(btn, rel, _, _)| {
                    inventory_action_visible(
                        btn.0,
                        ui_state.holding.is_some(),
                        is_creative,
                        &content,
                    ) && rel.cursor_over
                })
                .map(|(btn, _, _, _)| btn.0);

            if let Some(action) = triggered_btn {
                menu.nav.consume_click();
                match action {
                    InventoryAction::Close => {
                        ui_state.holding = None;
                        let mut win = primary.single_mut().ok();
                        let _ = menu.navigate_back(&mut cam_state, win.as_deref_mut(), left_held);
                    }
                    InventoryAction::ToggleMode => {
                        let next = match inventory.profile.play_mode {
                            PlayMode::Survival => PlayMode::Creative,
                            PlayMode::Creative => PlayMode::Survival,
                        };
                        set_play_mode(
                            &mut inventory,
                            next,
                            Some(&mut player),
                            &cam_state,
                            fly_cam.single().ok(),
                        );
                    }
                    InventoryAction::DropHeld => {
                        if let Some(held) = ui_state.holding.take() {
                            let _ = inventory
                                .profile
                                .inventory
                                .remove_instance(held.instance_id);
                        }
                    }
                    InventoryAction::CraftRecipe(idx) => {
                        if let Some(recipe) = content.recipes().get(idx)
                            && inventory.profile.inventory.craft(recipe, &content)
                        {
                            let crafted_inst_id = inventory
                                .profile
                                .inventory
                                .instances()
                                .iter()
                                .rev()
                                .find(|i| i.item_id == recipe.output_item)
                                .map(|i| i.instance_id);
                            let _ = inventory.profile.dock.auto_bind_default(
                                &recipe.output_item,
                                crafted_inst_id,
                                &content,
                            );
                            if let Some(held) = ui_state.holding
                                && inventory
                                    .profile
                                    .inventory
                                    .instance(held.instance_id)
                                    .is_none()
                            {
                                ui_state.holding = None;
                            }
                        }
                    }
                    InventoryAction::BindCreativeItem(idx) => {
                        if let Some(item) = content.items().get(idx) {
                            let slot = inventory.profile.dock.active_slot();
                            let existing_inst = inventory
                                .profile
                                .inventory
                                .instances()
                                .iter()
                                .find(|i| i.item_id == item.id)
                                .cloned();
                            if item.stack_limit <= 1
                                && let Some(inst) = existing_inst
                            {
                                let _ = inventory
                                    .profile
                                    .dock
                                    .bind_inventory_item(slot, &inst, &content);
                            } else {
                                let ctx = PlacementContext::default_for_item(&item.id, &content);
                                let _ =
                                    inventory.profile.dock.bind_type(slot, item.id.clone(), ctx);
                            }
                        }
                    }
                }
            } else if let Some((cx, cy)) = hovered_cell {
                menu.nav.consume_click();
                if let Some(held) = ui_state.holding {
                    match inventory.profile.inventory.move_or_merge(
                        held.instance_id,
                        cx,
                        cy,
                        held.rotated,
                        &content,
                    ) {
                        MoveOutcome::Moved | MoveOutcome::Merged { .. } => {
                            ui_state.holding = None;
                        }
                        MoveOutcome::Rejected => {}
                    }
                } else if let Some(inst_id) =
                    inventory.profile.inventory.instance_at(cx, cy, &content)
                    && let Some(inst) = inventory.profile.inventory.instance(inst_id)
                {
                    ui_state.holding = Some(HeldItem {
                        instance_id: inst_id,
                        rotated: inst.rotated,
                    });
                }
            }
        } else if !menu.nav.regained_focus_this_frame
            && mouse_buttons.just_pressed(MouseButton::Right)
        {
            if ui_state.holding.is_some() {
                ui_state.holding = None;
                menu.nav.consume_click();
            } else if let Some((cx, cy)) = hovered_cell
                && let Some(inst_id) = inventory.profile.inventory.instance_at(cx, cy, &content)
                && let Some(inst) = inventory.profile.inventory.instance(inst_id)
                && inst.count >= 2
            {
                let half = inst.count / 2;
                let _ = inventory
                    .profile
                    .inventory
                    .split_stack(inst_id, half, &content);
                menu.nav.consume_click();
            }
        }
    }

    let now_visible = menu.active_page() == Some(UiPage::Inventory);
    if let Ok((mut node, mut vis)) = ui.overlay.single_mut() {
        set_flex_vis(&mut node, &mut vis, now_visible);
    }
    if !now_visible {
        ui_state.holding = None;
        for (_, mut rel, _, _) in &mut ui.cells {
            *rel = RelativeCursorPosition::default();
        }
        for (_, mut rel, _, _) in &mut ui.buttons {
            *rel = RelativeCursorPosition::default();
        }
        return;
    }

    let visual_left_held = left_held && !menu.nav.await_left_release;
    sync_inventory_ui(
        &inventory,
        &ui_state,
        &content,
        hovered_cell,
        visual_left_held,
        route_changed,
        &mut ui,
    );
}

#[inline]
fn inventory_action_visible(
    action: InventoryAction,
    has_holding: bool,
    is_creative: bool,
    content: &ContentRegistry,
) -> bool {
    match action {
        InventoryAction::Close | InventoryAction::ToggleMode => true,
        InventoryAction::DropHeld => has_holding,
        InventoryAction::CraftRecipe(idx) => {
            !is_creative && idx < content.recipes().len().min(MAX_RECIPE_SLOTS)
        }
        InventoryAction::BindCreativeItem(idx) => {
            is_creative && idx < content.items().len().min(MAX_CREATIVE_SLOTS)
        }
    }
}

fn sync_inventory_ui(
    inventory: &PlayerInventory,
    ui_state: &InventoryUiState,
    content: &ContentRegistry,
    hovered_cell: Option<(u8, u8)>,
    left_held: bool,
    route_changed: bool,
    ui: &mut InventoryUiNodes,
) {
    let bag = &inventory.profile.inventory;
    let recipes = content.recipes();
    let held_preview = ui_state.holding.and_then(|h| {
        let inst = bag.instance(h.instance_id)?;
        let def = content.item_by_id(&inst.item_id)?;
        let (w, h_cells) = rotated_dims(def, h.rotated);
        let valid = hovered_cell.is_some_and(|(hx, hy)| {
            bag.can_move_or_merge(h.instance_id, hx, hy, h.rotated, content)
        });
        Some((h, inst, def, w, h_cells, valid))
    });

    // Cells & hover footprint preview
    for (cell, mut rel, mut bg, mut border) in &mut ui.cells {
        if route_changed {
            *rel = RelativeCursorPosition::default();
        }
        let in_preview = held_preview.as_ref().is_some_and(|&(_, _, _, w, h, _)| {
            hovered_cell.is_some_and(|(hx, hy)| {
                cell.x >= hx
                    && cell.y >= hy
                    && (cell.x as usize) < (hx as usize) + (w as usize)
                    && (cell.y as usize) < (hy as usize) + (h as usize)
            })
        });
        let (next_bg, next_border) = if in_preview {
            let valid = held_preview.as_ref().is_some_and(|p| p.5);
            if valid {
                (CELL_VALID_BG, CELL_VALID_BORDER)
            } else {
                (CELL_INVALID_BG, CELL_INVALID_BORDER)
            }
        } else if rel.cursor_over {
            (CELL_HOVER_BG, ACCENT_BORDER)
        } else {
            (CELL_IDLE_BG, CELL_IDLE_BORDER)
        };
        if bg.0 != next_bg {
            bg.0 = next_bg;
        }
        let next_b = BorderColor::all(next_border);
        if *border != next_b {
            *border = next_b;
        }
    }

    // Item cards
    let instances = bag.instances();
    for (card_slot, mut node, mut vis, mut bg, mut border) in &mut ui.cards {
        let Some(inst) = instances.get(card_slot.0) else {
            set_flex_vis(&mut node, &mut vis, false);
            continue;
        };
        let Some(def) = content.item_by_id(&inst.item_id) else {
            set_flex_vis(&mut node, &mut vis, false);
            continue;
        };
        set_flex_vis(&mut node, &mut vis, true);
        let (w, h) = rotated_dims(def, inst.rotated);
        node.left = Val::Px(f32::from(inst.x) * CELL_STEP);
        node.top = Val::Px(f32::from(inst.y) * CELL_STEP);
        node.width = Val::Px(f32::from(w) * CELL_STEP - CELL_GAP);
        node.height = Val::Px(f32::from(h) * CELL_STEP - CELL_GAP);

        let is_held = ui_state
            .holding
            .is_some_and(|held| held.instance_id == inst.instance_id);
        let [r, g, b] = def.swatch_color;
        let alpha = if is_held { 0.55 } else { 0.94 };
        bg.0 = Color::srgba(r * 0.55 + 0.08, g * 0.55 + 0.08, b * 0.55 + 0.08, alpha);
        *border = BorderColor::all(if is_held {
            ACCENT_BORDER
        } else {
            Color::srgba(0.68, 0.78, 0.90, 0.85)
        });
    }

    // Recipe & Creative catalog rows visibility
    let is_creative = inventory.is_creative();
    for (row, mut node, mut vis) in &mut ui.recipe_rows {
        let active = !is_creative && row.0 < recipes.len();
        set_flex_vis(&mut node, &mut vis, active);
    }
    let items = content.items();
    for (row, mut node, mut vis) in &mut ui.creative_rows {
        let active = is_creative && row.0 < items.len();
        set_flex_vis(&mut node, &mut vis, active);
    }

    // Buttons hover/tone styling
    for (btn, mut rel, mut bg, mut border) in &mut ui.buttons {
        let visible =
            inventory_action_visible(btn.0, ui_state.holding.is_some(), is_creative, content);
        if route_changed || !visible {
            *rel = RelativeCursorPosition::default();
        }
        let hovered = visible && rel.cursor_over;
        let pressed = hovered && left_held;
        match btn.0 {
            InventoryAction::CraftRecipe(idx) => {
                let craftable = recipes.get(idx).is_some_and(|r| bag.can_craft(r, content));
                if craftable {
                    apply_button_style(ButtonTone::Normal, hovered, pressed, &mut bg, &mut border);
                } else {
                    bg.0 = RECIPE_DISABLED_BG;
                    *border = BorderColor::all(RECIPE_DISABLED_BORDER);
                }
            }
            InventoryAction::BindCreativeItem(idx) => {
                let is_bound_active = items.get(idx).is_some_and(|it| {
                    inventory
                        .profile
                        .dock
                        .active_entry()
                        .is_some_and(|e| e.target.item_id() == it.id)
                });
                let tone = if is_bound_active {
                    ButtonTone::Accent
                } else {
                    ButtonTone::Normal
                };
                apply_button_style(tone, hovered, pressed, &mut bg, &mut border);
            }
            InventoryAction::ToggleMode => {
                let tone = if is_creative {
                    ButtonTone::Accent
                } else {
                    ButtonTone::Normal
                };
                apply_button_style(tone, hovered, pressed, &mut bg, &mut border);
            }
            InventoryAction::DropHeld => {
                let tone = if ui_state.holding.is_some() {
                    ButtonTone::Danger
                } else {
                    ButtonTone::Normal
                };
                apply_button_style(tone, hovered, pressed, &mut bg, &mut border);
            }
            InventoryAction::Close => {
                apply_button_style(ButtonTone::Accent, hovered, pressed, &mut bg, &mut border);
            }
        }
    }

    // Text slots
    let space_str = format!(
        "INVENTORY (Space: {} / {})",
        bag.occupied_cells(content),
        bag.total_cells()
    );
    let mode_str = match inventory.profile.play_mode {
        PlayMode::Survival => "Mode: Survival",
        PlayMode::Creative => "Mode: Creative",
    };
    let status_str = match held_preview {
        Some((_, inst, def, w, h, _)) => format!(
            "Holding: {} ({}x{}) x{} | [R] Rotate | [1-8/Click Dock] Bind | [RMB] Cancel | [X] Drop",
            def.display_name, w, h, inst.count
        ),
        None => {
            "LMB: Pick/Place | R: Rotate | RMB: Split/Cancel | 1-8/Dock: Bind | X: Drop".to_owned()
        }
    };
    let right_title = if is_creative {
        format!(
            "CREATIVE CATALOG -> SLOT [{}]",
            inventory.profile.dock.active_slot() + 1
        )
    } else {
        "CRAFTING".to_owned()
    };

    for (slot, mut text, mut color) in &mut ui.texts {
        match *slot {
            InventoryTextSlot::SpaceHeader => set_text(&mut text, &space_str),
            InventoryTextSlot::ModeBtn => set_text(&mut text, mode_str),
            InventoryTextSlot::RightPanelTitle => set_text(&mut text, &right_title),
            InventoryTextSlot::StatusHint => {
                set_text(&mut text, &status_str);
                color.0 = if ui_state.holding.is_some() {
                    TEXT_PRIMARY
                } else {
                    TEXT_MUTED
                };
            }
            InventoryTextSlot::CardLabel(idx) => {
                if let Some(inst) = instances.get(idx)
                    && let Some(def) = content.item_by_id(&inst.item_id)
                {
                    let (w, _) = rotated_dims(def, inst.rotated);
                    let label = if w >= 2 {
                        format!("{} x{}", def.display_name, inst.count)
                    } else {
                        format!("{}\nx{}", def.display_name.replace(' ', "\n"), inst.count)
                    };
                    set_text(&mut text, &label);
                }
            }
            InventoryTextSlot::RecipeTitle(idx) => {
                if let Some(recipe) = recipes.get(idx)
                    && let Some(out_def) = content.item_by_id(&recipe.output_item)
                {
                    let craftable = bag.can_craft(recipe, content);
                    let title = format!(
                        "{} x{} ({}x{})",
                        out_def.display_name,
                        recipe.output_count,
                        out_def.grid_size[0],
                        out_def.grid_size[1]
                    );
                    set_text(&mut text, &title);
                    color.0 = if craftable { TEXT_PRIMARY } else { TEXT_MUTED };
                }
            }
            InventoryTextSlot::RecipeInputs(idx) => {
                if let Some(recipe) = recipes.get(idx) {
                    set_text(&mut text, &format_recipe_inputs(recipe, content));
                }
            }
            InventoryTextSlot::CreativeLabel(idx) => {
                if let Some(item) = items.get(idx) {
                    let kind_tag = if item.shape.is_some() {
                        "[Sculpt]"
                    } else if item.mine.is_some() {
                        "[Tool]"
                    } else {
                        "[Mat]"
                    };
                    set_text(&mut text, &format!("{} {}", item.display_name, kind_tag));
                }
            }
        }
    }
}

fn format_recipe_inputs(recipe: &RecipeDef, content: &ContentRegistry) -> String {
    let mut out = String::new();
    for (i, ing) in recipe.inputs.iter().enumerate() {
        if i > 0 {
            out.push_str(" + ");
        }
        let name = content
            .item_by_id(&ing.item_id)
            .map_or(ing.item_id.as_str(), |d| d.display_name.as_str());
        out.push_str(name);
        out.push_str(&format!(" x{}", ing.count));
    }
    out
}
