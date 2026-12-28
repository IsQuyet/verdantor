use std::sync::Arc;

use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy::text::FontSize;
use bevy::ui::{FocusPolicy, RelativeCursorPosition};
use bevy::window::PrimaryWindow;
use simulation::{
    DEFAULT_INVENTORY_HEIGHT, DEFAULT_INVENTORY_WIDTH, MoveOutcome, PlacementContext, PlayMode,
    PlayerProfile, rotated_dims,
};
use world::{CHARACTER_EYE_HEIGHT, CharacterState, ContentRegistry, RecipeDef};

use crate::editing::EditState;
use crate::menu::{
    ACCENT_BORDER, BTN_BG, BTN_BORDER, ButtonTone, CARD_BG, CARD_BORDER, MenuStep, OVERLAY_BG,
    PauseMenuState, ROW_BG, TEXT_MUTED, TEXT_PRIMARY, UiPage, apply_button_style, set_flex_vis,
    set_text,
};
use crate::player::{ColliderHoldState, MoveMode, PlayerState};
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
    use storage::WorldStorage;
    use voxel::{BlockId, ChunkCoord, LocalPos};

    use super::*;
    use crate::data_paths::LocalDataPaths;
    use crate::editing::EditingPlugin;
    use crate::hud::HudPlugin;
    use crate::menu::{GameMode, MenuAction, MenuButton, MenuPlugin};
    use crate::persist::PersistExitPlugin;
    use crate::player::PlayerPlugin;
    use crate::title::{BaseContentRegistry, TitleAction, TitlePlugin};
    use renderer::camera::{CameraPlugin, ViewConfig};
    use renderer::material::{SharedTerrainMaterial, TerrainMaterial};
    use renderer::world_sync::{StreamerHost, WorldSyncPlugin, WorldSyncState};

    struct TempSaves(PathBuf);

    impl TempSaves {
        fn new() -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("verdantor_inv_ui_{}_{id}", std::process::id()));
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

    fn click_inv(app: &mut App, target: InventoryAction) {
        let world = app.world_mut();
        for (_, mut rel, _, _) in world
            .query::<(
                &InventoryCell,
                &mut RelativeCursorPosition,
                &mut BackgroundColor,
                &mut BorderColor,
            )>()
            .iter_mut(world)
        {
            rel.cursor_over = false;
        }
        for (btn, mut rel, _, _) in world
            .query::<(
                &InventoryButton,
                &mut RelativeCursorPosition,
                &mut BackgroundColor,
                &mut BorderColor,
            )>()
            .iter_mut(world)
        {
            rel.cursor_over = btn.0 == target;
        }
        world
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .reset_all();
    }

    fn click_cell(app: &mut App, x: u8, y: u8) {
        let world = app.world_mut();
        for (_, mut rel, _, _) in world
            .query::<(
                &InventoryButton,
                &mut RelativeCursorPosition,
                &mut BackgroundColor,
                &mut BorderColor,
            )>()
            .iter_mut(world)
        {
            rel.cursor_over = false;
        }
        for (cell, mut rel, _, _) in world
            .query::<(
                &InventoryCell,
                &mut RelativeCursorPosition,
                &mut BackgroundColor,
                &mut BorderColor,
            )>()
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

    fn click_title_or_menu(app: &mut App, title: Option<TitleAction>, menu: Option<MenuAction>) {
        let world = app.world_mut();
        for (btn, mut rel) in world
            .query::<(&crate::title::TitleButton, &mut RelativeCursorPosition)>()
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
    fn survival_mine_bag_craft_rotate_anti_bleed_build_and_world_switch_persistence() {
        let saves = TempSaves::new();
        let mut app = setup_app(saves.0.clone());

        // 1. 新建世界 A：固定确定性地形种子，默认 Survival + Walk，按 F 不可切换飞行。
        click_title_or_menu(&mut app, Some(TitleAction::OpenNewWorld), None);
        app.world_mut()
            .resource_mut::<crate::title::TitleState>()
            .seed_input = "inv-test-a".to_owned();
        click_title_or_menu(&mut app, Some(TitleAction::CreateAndPlay), None);
        settle_world(&mut app);
        assert_eq!(
            app.world().resource::<PlayerInventory>().profile.play_mode,
            PlayMode::Survival
        );
        assert_eq!(app.world().resource::<PlayerState>().mode, MoveMode::Walk);
        press_key(&mut app, KeyCode::KeyF);
        assert_eq!(app.world().resource::<PlayerState>().mode, MoveMode::Walk);

        // 在前方 2m 地表放置 1 格自然 core:rock 与 1 格硬方块 core:rock，角色站定原地不穿模。
        let (p1, p2) = {
            let world = app.world_mut();
            let reg = Arc::clone(world.resource::<EditState>().registry());
            let rock_nat = reg.natural_id_by_name("core:rock").unwrap();
            let rock_blk = reg.block_id_by_name("core:rock").unwrap();
            let stand_hit = world
                .non_send::<StreamerHost>()
                .streamer
                .as_ref()
                .unwrap()
                .collider()
                .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
                .unwrap();
            let target_hit = world
                .non_send::<StreamerHost>()
                .streamer
                .as_ref()
                .unwrap()
                .collider()
                .raycast([8.25, 24.0, 6.25], [0.0, -1.0, 0.0], 32.0)
                .unwrap();
            let p1 = target_hit.place_voxel;
            let p2 = [p1[0], p1[1] + 1, p1[2]];
            {
                let mut host = world.non_send_mut::<StreamerHost>();
                let s = host.streamer.as_mut().unwrap();
                assert_eq!(s.place_natural_voxel(p1, rock_nat).modified_voxels, 1);
                assert_eq!(s.edit_block(p2, rock_blk).modified_voxels, 1);
            }
            let mut p = world.resource_mut::<PlayerState>();
            p.character = CharacterState::new([8.25, stand_hit.point_m[1], 8.25]);
            p.character.grounded = true;
            let eye = p.character.eye_pos();
            let mut tf = world
                .query_filtered::<&mut Transform, With<FlyCamera>>()
                .single_mut(world)
                .unwrap();
            tf.translation = Vec3::from_array(eye);
            (p1, p2)
        };
        let voxel_center = |v: [i64; 3]| {
            Vec3::new(
                (v[0] as f32 + 0.5) * 0.5,
                (v[1] as f32 + 0.5) * 0.5,
                (v[2] as f32 + 0.5) * 0.5,
            )
        };
        // 两次完整左键挖掘（先后瞄准硬块 p2 与自然 p1），均按统一 core:rock 1:1 入包。
        for target in [p2, p1] {
            {
                let world = app.world_mut();
                let mut tf = world
                    .query_filtered::<&mut Transform, With<FlyCamera>>()
                    .single_mut(world)
                    .unwrap();
                tf.look_at(voxel_center(target), Vec3::Y);
            }
            app.world_mut()
                .resource_mut::<Time>()
                .advance_by(Duration::from_millis(950));
            app.world_mut()
                .resource_mut::<ButtonInput<MouseButton>>()
                .press(MouseButton::Left);
            app.update();
            app.world_mut()
                .resource_mut::<ButtonInput<MouseButton>>()
                .reset_all();
            app.world_mut()
                .resource_mut::<Time>()
                .advance_by(Duration::from_millis(150));
            app.update();
        }
        assert_eq!(
            app.world()
                .resource::<PlayerInventory>()
                .profile
                .inventory
                .total_count("core:rock"),
            2
        );

        // 2. 按 E 打开 UiPage::Inventory：排他 Display::Flex、解锁光标、Paused 降载。
        press_key(&mut app, KeyCode::KeyE);
        assert_eq!(
            app.world().resource::<PauseMenuState>().active_page(),
            Some(UiPage::Inventory)
        );
        assert!(!app.world().resource::<CameraState>().cursor_locked);
        assert!(matches!(
            app.world().resource::<bevy::winit::WinitSettings>().focused_mode,
            UpdateMode::Reactive { wait, .. } if wait == Duration::from_millis(33)
        ));
        {
            let world = app.world_mut();
            let inv_disp = world
                .query_filtered::<&Node, With<InventoryOverlay>>()
                .single(world)
                .unwrap()
                .display;
            assert_eq!(inv_disp, Display::Flex);
        }

        // 3. 合成 core:stone (2x1) 并拿起 -> 按 R 旋转 90° -> 移至 (7, 4)。
        let stone_rec_idx = app
            .world()
            .resource::<EditState>()
            .registry()
            .recipes()
            .iter()
            .position(|r| r.id == "core:stone_from_rock")
            .unwrap();
        click_inv(&mut app, InventoryAction::CraftRecipe(stone_rec_idx));
        assert_eq!(
            app.world()
                .resource::<PlayerInventory>()
                .profile
                .inventory
                .total_count("core:stone"),
            2
        );
        click_cell(&mut app, 0, 0);
        assert!(app.world().resource::<InventoryUiState>().holding.is_some());
        press_key(&mut app, KeyCode::KeyR);
        click_cell(&mut app, 7, 4);
        assert!(app.world().resource::<InventoryUiState>().holding.is_none());
        let inst = &app
            .world()
            .resource::<PlayerInventory>()
            .profile
            .inventory
            .instances()[0];
        assert_eq!((inst.x, inst.y, inst.rotated, inst.count), (7, 4, true, 2));

        // 4. 保持左键按住点击 Close (E) -> 必须回 Playing 且跨越未松手帧绝不穿透挖掘。
        {
            let world = app.world_mut();
            for (btn, mut rel, _, _) in world
                .query::<(
                    &InventoryButton,
                    &mut RelativeCursorPosition,
                    &mut BackgroundColor,
                    &mut BorderColor,
                )>()
                .iter_mut(world)
            {
                rel.cursor_over = btn.0 == InventoryAction::Close;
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
        // 下一帧保持左键按住（仅 clear just_pressed），验证仍阻断挖掘。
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

        // 5. 瞄准地表，选 Stone (Digit2，合成后自动绑定至槽2) 建造扣料（2 -> 1），再切 Brick (Digit3, 0 存货) 禁止放置。
        app.world_mut()
            .resource_mut::<PlayerInventory>()
            .profile
            .dock
            .bind_type(2, "core:brick", PlacementContext::default());
        let current_place_voxel = |app: &mut App| -> [i64; 3] {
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
        {
            let world = app.world_mut();
            let mut tf = world
                .query_filtered::<&mut Transform, With<FlyCamera>>()
                .single_mut(world)
                .unwrap();
            tf.look_at(voxel_center(p1) - Vec3::Y * 0.45, Vec3::Y);
        }
        let placed_vox = current_place_voxel(&mut app);
        press_key(&mut app, KeyCode::Digit2);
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
                .total_count("core:stone"),
            1
        );
        let b_cc = ChunkCoord::from_world_voxel(placed_vox[0], placed_vox[1], placed_vox[2]);
        let b_lp = LocalPos::from_world_voxel(placed_vox[0], placed_vox[1], placed_vox[2]);
        assert_eq!(
            app.world()
                .non_send::<StreamerHost>()
                .streamer
                .as_ref()
                .unwrap()
                .chunk(b_cc)
                .unwrap()
                .get(b_lp.index())
                .block,
            BlockId(6)
        );
        let blocked_vox = current_place_voxel(&mut app);
        press_key(&mut app, KeyCode::Digit3);
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Right);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .reset_all();
        let e_cc = ChunkCoord::from_world_voxel(blocked_vox[0], blocked_vox[1], blocked_vox[2]);
        let e_lp = LocalPos::from_world_voxel(blocked_vox[0], blocked_vox[1], blocked_vox[2]);
        assert_eq!(
            app.world()
                .non_send::<StreamerHost>()
                .streamer
                .as_ref()
                .unwrap()
                .chunk(e_cc)
                .unwrap()
                .get(e_lp.index())
                .block,
            BlockId(0)
        );

        // 切 Creative 保留生存背包，允许 F 飞行，再切回 Survival 强制回 Walk。
        press_key(&mut app, KeyCode::KeyE);
        click_inv(&mut app, InventoryAction::ToggleMode);
        assert!(app.world().resource::<PlayerInventory>().is_creative());
        press_key(&mut app, KeyCode::KeyE);
        press_key(&mut app, KeyCode::KeyF);
        assert_eq!(app.world().resource::<PlayerState>().mode, MoveMode::Fly);
        press_key(&mut app, KeyCode::KeyE);
        click_inv(&mut app, InventoryAction::ToggleMode);
        assert_eq!(app.world().resource::<PlayerState>().mode, MoveMode::Walk);
        assert_eq!(
            app.world()
                .resource::<PlayerInventory>()
                .profile
                .inventory
                .total_count("core:stone"),
            1
        );
        press_key(&mut app, KeyCode::KeyE);

        // 6. Save & Title -> 新建世界 B (空背包零串包) -> 再重开世界 A 精确恢复坐标/旋转/数量。
        press_key(&mut app, KeyCode::Escape);
        click_title_or_menu(&mut app, None, Some(MenuAction::SaveAndTitle));
        assert_eq!(
            app.world()
                .resource::<PlayerInventory>()
                .profile
                .inventory
                .instances()
                .len(),
            0
        );
        let reg = Arc::clone(&app.world().resource::<BaseContentRegistry>().0);
        let saves_dir = LocalDataPaths::from_root(saves.0.clone()).saves_dir();
        let world_a_dir = storage::list_worlds(&saves_dir)
            .into_iter()
            .find(|w| w.display_name == "world-1")
            .unwrap()
            .path;
        assert!(!world_a_dir.join("player.toml").exists());
        let saved_a_raw = WorldStorage::read_player_state(&world_a_dir).unwrap();
        let saved_a = crate::persist::persisted_to_profile(saved_a_raw.as_ref(), &reg).unwrap();
        assert_eq!(saved_a.inventory.instances().len(), 1);
        assert_eq!(
            (
                saved_a.inventory.instances()[0].x,
                saved_a.inventory.instances()[0].y,
                saved_a.inventory.instances()[0].rotated,
                saved_a.inventory.instances()[0].count,
            ),
            (7, 4, true, 1)
        );

        click_title_or_menu(&mut app, Some(TitleAction::OpenNewWorld), None);
        app.world_mut()
            .resource_mut::<crate::title::TitleState>()
            .seed_input = "inv-test-b".to_owned();
        click_title_or_menu(&mut app, Some(TitleAction::CreateAndPlay), None);
        assert_eq!(
            app.world()
                .resource::<PlayerInventory>()
                .profile
                .inventory
                .instances()
                .len(),
            0
        );

        press_key(&mut app, KeyCode::Escape);
        click_title_or_menu(&mut app, None, Some(MenuAction::SaveAndTitle));
        let row_w1 = app
            .world()
            .resource::<crate::title::TitleState>()
            .worlds
            .iter()
            .position(|w| w.display_name == "world-1")
            .unwrap();
        click_title_or_menu(&mut app, Some(TitleAction::PlayRow(row_w1)), None);
        let restored = &app
            .world()
            .resource::<PlayerInventory>()
            .profile
            .inventory
            .instances()[0];
        assert_eq!(
            (restored.x, restored.y, restored.rotated, restored.count),
            (7, 4, true, 1)
        );
    }
}
