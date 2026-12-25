use std::sync::Arc;
use std::time::Instant;

use bevy::ecs::system::SystemParam;
use bevy::input::mouse::MouseWheel;
use bevy::prelude::*;
use bevy::window::PrimaryWindow;
use voxel::{CHUNK_EDGE, ChunkCoord};
use world::{
    ContentRegistry, DockSlotStatus, MaterialForm, MinedVoxel, PickedVoxel, PlacementContext,
    PlacementOutcome, PlacementPreview, PlacementRequest, PlayerAabb, SculptContext, SculptMode,
    VOXEL_SIZE_METERS, WorldStorage, WorldStreamer, execute_placement_transaction,
    execute_sdf_sculpt, preview_placement,
};

use crate::camera::{CameraState, ClientStep, FlyCamera};
use crate::inventory_ui::PlayerInventory;
use crate::light_volume::LightVolumeState;
use crate::material::SharedTerrainMaterial;
use crate::menu::PauseMenuState;
use crate::persist::build_updated_meta;
use crate::player::{MoveMode, PlayerState};
use crate::world_sync::{StreamerHost, WorldSyncState};

const MAX_REACH_METERS: f32 = 12.0;
const MINING_COOLDOWN_SECS: f32 = 0.12;
const CREATIVE_MINING_DURATION_SECS: f32 = 0.08;
const SCULPT_COOLDOWN_SECS: f32 = 0.15;

const DOCK_KEYS: [KeyCode; 8] = [
    KeyCode::Digit1,
    KeyCode::Digit2,
    KeyCode::Digit3,
    KeyCode::Digit4,
    KeyCode::Digit5,
    KeyCode::Digit6,
    KeyCode::Digit7,
    KeyCode::Digit8,
];

/// 左键按 `hardness` 推进挖掘进度的轻量状态机。
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MiningState {
    pub target: Option<[i64; 3]>,
    pub progress: f32,
    pub cooldown_secs: f32,
}

impl MiningState {
    pub fn reset(&mut self) {
        self.target = None;
        self.progress = 0.0;
    }

    /// 按指定挖掘耗时推进单帧进度；到达 `1.0` 时清零进度、写入短冷却并返回 `true`。
    pub fn step_with_duration(
        &mut self,
        active: bool,
        lmb_held: bool,
        target_coord: Option<[i64; 3]>,
        duration_secs: f32,
        dt: f32,
    ) -> bool {
        let dt = dt.max(0.0);
        let cooling = self.cooldown_secs > 0.0;
        if cooling {
            self.cooldown_secs = (self.cooldown_secs - dt).max(0.0);
        }
        if !active || !lmb_held {
            self.reset();
            return false;
        }
        let Some(coord) = target_coord else {
            self.reset();
            return false;
        };
        if self.target != Some(coord) {
            self.target = Some(coord);
            self.progress = 0.0;
        }
        if cooling {
            return false;
        }
        let duration = duration_secs.max(0.01);
        self.progress = (self.progress + dt / duration).min(1.0);
        if self.progress >= 1.0 {
            self.reset();
            self.cooldown_secs = MINING_COOLDOWN_SECS;
            true
        } else {
            false
        }
    }
}

#[inline]
#[must_use]
pub fn survival_mining_duration_secs(hardness: f32, speed_multiplier: f32) -> f32 {
    ((hardness * 0.35) / speed_multiplier.max(0.1)).clamp(0.08, 2.5)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PreviewKey {
    anchor: [i64; 3],
    normal_step: [i8; 3],
    active_slot: usize,
    context: PlacementContext,
    world_edit_epoch: u64,
    vdb_generation: u64,
    loaded_chunks: usize,
    chunks_installed_total: u64,
    chunks_unloaded_total: u64,
    registry_epoch: u64,
    player_aabb: Option<[i64; 6]>,
}

#[derive(Debug, Clone, Default)]
struct PlacementPreviewCache {
    key: Option<PreviewKey>,
    item_id: String,
    preview: PlacementPreview,
}

impl PlacementPreviewCache {
    fn clear(&mut self) {
        self.key = None;
        self.item_id.clear();
        self.preview.effective_voxels.clear();
        self.preview.cost = 0;
    }

    #[inline]
    fn matches(&self, key: PreviewKey, item_id: &str) -> bool {
        self.key == Some(key) && self.item_id == item_id
    }

    fn store(&mut self, key: PreviewKey, item_id: &str, preview: PlacementPreview) {
        self.key = Some(key);
        self.item_id.clear();
        self.item_id.push_str(item_id);
        self.preview = preview;
    }
}

#[inline]
fn quantize_normal_step(n: [f32; 3]) -> [i8; 3] {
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
fn quantize_aabb(aabb: PlayerAabb) -> [i64; 6] {
    let q = |v: f32| (f64::from(v) * 1024.0).round() as i64;
    [
        q(aabb.min[0]),
        q(aabb.min[1]),
        q(aabb.min[2]),
        q(aabb.max[0]),
        q(aabb.max[1]),
        q(aabb.max[2]),
    ]
}

#[derive(Resource)]
pub struct EditState {
    pub mining: MiningState,
    pub sculpt_cooldown_secs: f32,
    pub last_edit_ms: Option<f64>,
    pub last_edit_voxels: usize,
    pub last_mined: Option<MinedVoxel>,
    pub preview_shortage: Option<(u32, u32)>,
    registry: Arc<ContentRegistry>,
    registry_epoch: u64,
    world_edit_epoch: u64,
    preview_cache: PlacementPreviewCache,
}

impl EditState {
    #[must_use]
    pub fn from_registry(registry: Arc<ContentRegistry>) -> Self {
        Self {
            mining: MiningState::default(),
            sculpt_cooldown_secs: 0.0,
            last_edit_ms: None,
            last_edit_voxels: 0,
            last_mined: None,
            preview_shortage: None,
            registry,
            registry_epoch: 0,
            world_edit_epoch: 0,
            preview_cache: PlacementPreviewCache::default(),
        }
    }

    pub(crate) fn set_registry(&mut self, registry: Arc<ContentRegistry>) {
        self.registry = registry;
        self.mining = MiningState::default();
        self.sculpt_cooldown_secs = 0.0;
        self.last_edit_ms = None;
        self.last_edit_voxels = 0;
        self.last_mined = None;
        self.preview_shortage = None;
        self.registry_epoch = self.registry_epoch.wrapping_add(1);
        self.world_edit_epoch = self.world_edit_epoch.wrapping_add(1);
        self.preview_cache.clear();
    }

    pub(crate) fn clear_transient_interaction(&mut self) {
        self.mining.reset();
        self.sculpt_cooldown_secs = 0.0;
        self.preview_shortage = None;
        self.preview_cache.clear();
    }

    #[inline]
    #[must_use]
    pub(crate) const fn registry_epoch(&self) -> u64 {
        self.registry_epoch
    }

    #[must_use]
    pub fn registry(&self) -> &Arc<ContentRegistry> {
        &self.registry
    }

    fn target_hardness(&self, streamer: &WorldStreamer, picked: PickedVoxel) -> Option<f32> {
        let sample = streamer.sample_voxel(picked.break_coord)?;
        let def = if picked.is_block {
            self.registry.block(sample.block)?
        } else {
            self.registry.natural(sample.natural.material())?
        };
        def.diggable.then_some(def.hardness)
    }
}

impl Default for EditState {
    fn default() -> Self {
        Self::from_registry(Arc::new(ContentRegistry::builtin_core().clone()))
    }
}

#[derive(Component)]
pub(crate) struct CrosshairRoot;

#[derive(Component)]
pub(crate) struct MiningBarRoot;

#[derive(Component)]
pub(crate) struct MiningBarFill;

pub struct EditingPlugin;

impl Plugin for EditingPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<EditState>()
            .init_resource::<PlayerInventory>()
            .add_systems(Startup, spawn_crosshair)
            .add_systems(Update, handle_editing.in_set(ClientStep::Edit));
    }
}

fn spawn_crosshair(mut commands: Commands, cam_state: Res<CameraState>) {
    if !cam_state.interactive {
        return;
    }
    commands
        .spawn((
            CrosshairRoot,
            if cam_state.cursor_locked {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            },
            Node {
                position_type: PositionType::Absolute,
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
        ))
        .with_children(|parent| {
            parent
                .spawn(Node {
                    width: Val::Px(16.0),
                    height: Val::Px(16.0),
                    ..default()
                })
                .with_children(|cross| {
                    cross.spawn((
                        Node {
                            position_type: PositionType::Absolute,
                            left: Val::Px(1.0),
                            top: Val::Px(7.0),
                            width: Val::Px(14.0),
                            height: Val::Px(2.0),
                            ..default()
                        },
                        BackgroundColor(Color::srgba(1.0, 1.0, 1.0, 0.85)),
                    ));
                    cross.spawn((
                        Node {
                            position_type: PositionType::Absolute,
                            left: Val::Px(7.0),
                            top: Val::Px(1.0),
                            width: Val::Px(2.0),
                            height: Val::Px(14.0),
                            ..default()
                        },
                        BackgroundColor(Color::srgba(1.0, 1.0, 1.0, 0.85)),
                    ));
                    cross
                        .spawn((
                            MiningBarRoot,
                            Visibility::Hidden,
                            Node {
                                position_type: PositionType::Absolute,
                                left: Val::Px(-20.0),
                                top: Val::Px(24.0),
                                width: Val::Px(56.0),
                                height: Val::Px(5.0),
                                padding: UiRect::all(Val::Px(1.0)),
                                ..default()
                            },
                            BackgroundColor(Color::srgba(0.05, 0.08, 0.12, 0.80)),
                        ))
                        .with_children(|bar| {
                            bar.spawn((
                                MiningBarFill,
                                Node {
                                    width: Val::Percent(0.0),
                                    height: Val::Percent(100.0),
                                    ..default()
                                },
                                BackgroundColor(Color::srgba(0.98, 0.72, 0.22, 0.96)),
                            ));
                        });
                });
        });
}

#[derive(SystemParam)]
struct EditInput<'w, 's> {
    time: Res<'w, Time>,
    keys: Res<'w, ButtonInput<KeyCode>>,
    mouse_buttons: Res<'w, ButtonInput<MouseButton>>,
    wheel: MessageReader<'w, 's, MouseWheel>,
    cam_state: Res<'w, CameraState>,
    menu: Option<Res<'w, PauseMenuState>>,
    player: Res<'w, PlayerState>,
    inventory: ResMut<'w, PlayerInventory>,
    camera: Single<'w, 's, &'static Transform, With<FlyCamera>>,
    primary: Query<'w, 's, &'static Window, With<PrimaryWindow>>,
}

#[derive(SystemParam)]
struct EditUi<'w, 's> {
    crosshair:
        Query<'w, 's, &'static mut Visibility, (With<CrosshairRoot>, Without<MiningBarRoot>)>,
    bar_root: Query<'w, 's, &'static mut Visibility, (With<MiningBarRoot>, Without<CrosshairRoot>)>,
    bar_fill: Query<'w, 's, &'static mut Node, With<MiningBarFill>>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "Bevy 系统直接声明编辑所需输入、UI、网格同步与 Gizmo 参数"
)]
fn handle_editing(
    mut commands: Commands,
    mut input: EditInput,
    shared_mat: Res<SharedTerrainMaterial>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut streamer_host: NonSendMut<StreamerHost>,
    mut sync: ResMut<WorldSyncState>,
    mut light_volume: Option<ResMut<LightVolumeState>>,
    mut edit_state: ResMut<EditState>,
    mut ui: EditUi,
    mut gizmos: Gizmos,
) {
    let playing = input.menu.as_deref().is_none_or(PauseMenuState::is_playing);
    let window_focused = input.primary.single().is_ok_and(|w| w.focused);
    let active =
        input.cam_state.interactive && playing && window_focused && input.cam_state.cursor_locked;
    if let Ok(mut vis) = ui.crosshair.single_mut() {
        let next = if active {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        if *vis != next {
            *vis = next;
        }
    }
    if !active {
        if let Some(streamer) = streamer_host.streamer.as_mut() {
            streamer.clear_raycast_collision_demand();
        }
        edit_state.clear_transient_interaction();
        sync_mining_bar(0.0, false, &mut ui);
        input.wheel.clear();
        return;
    }
    let Some(streamer) = streamer_host.streamer.as_mut() else {
        edit_state.clear_transient_interaction();
        sync_mining_bar(0.0, false, &mut ui);
        input.wheel.clear();
        return;
    };
    if sync.sync_storage_poison(streamer) {
        streamer.clear_raycast_collision_demand();
        edit_state.clear_transient_interaction();
        sync_mining_bar(0.0, false, &mut ui);
        input.wheel.clear();
        return;
    }

    let dt = input.time.delta_secs().max(0.0);
    if edit_state.sculpt_cooldown_secs > 0.0 {
        edit_state.sculpt_cooldown_secs = (edit_state.sculpt_cooldown_secs - dt).max(0.0);
    }

    let keys = &input.keys;
    for (idx, &key) in DOCK_KEYS.iter().enumerate() {
        if keys.just_pressed(key) {
            let _ = input.inventory.profile.dock.select(idx);
            break;
        }
    }
    for ev in input.wheel.read() {
        if ev.y > 0.0 {
            input.inventory.profile.dock.cycle(1);
        } else if ev.y < 0.0 {
            input.inventory.profile.dock.cycle(-1);
        }
    }
    if keys.just_pressed(KeyCode::KeyR)
        && let Some(entry) = input.inventory.profile.dock.active_entry_mut()
    {
        entry.context.rotate_cw();
    }

    let origin_m = input.cam_state.world_meters_f32(input.camera.translation);
    let forward = *input.camera.forward();
    let aim = streamer.raycast_aim(
        origin_m,
        [forward.x, forward.y, forward.z],
        MAX_REACH_METERS,
    );
    let picked = aim
        .hit
        .and_then(|h| streamer.pick_voxel_from_hit(h).map(|p| (h.normal, p)));

    let Some((hit_normal, target)) = picked else {
        edit_state.mining.reset();
        edit_state.preview_shortage = None;
        sync_mining_bar(0.0, false, &mut ui);
        return;
    };

    let await_release = input
        .menu
        .as_deref()
        .is_some_and(|m| m.nav.await_left_release);
    let can_interact = !input.cam_state.just_locked_this_frame && !await_release;
    let is_creative = input.inventory.is_creative();
    let mining_target = edit_state
        .target_hardness(streamer, target)
        .map(|h| (target.break_coord, h));
    let mining_duration = mining_target.map_or(1.0, |(_, h)| {
        if is_creative {
            CREATIVE_MINING_DURATION_SECS
        } else {
            let speed = input
                .inventory
                .profile
                .dock
                .active_mining_speed(&input.inventory.profile.inventory, &edit_state.registry);
            survival_mining_duration_secs(h, speed)
        }
    });
    let lmb_held = can_interact && input.mouse_buttons.pressed(MouseButton::Left);

    let player_aabb_opt = (input.player.mode == MoveMode::Walk)
        .then(|| PlayerAabb::from_character(&input.player.character));
    let play_mode = input.inventory.profile.play_mode;
    let active_slot = input.inventory.profile.dock.active_slot();
    let place_meta = {
        let resolved = input
            .inventory
            .profile
            .dock
            .resolve_active(&input.inventory.profile.inventory, &edit_state.registry);
        resolved.entry.and_then(|entry| {
            let def = resolved.item_def?;
            if resolved.status == DockSlotStatus::MissingInstance
                || !def
                    .place
                    .as_ref()
                    .is_some_and(|p| p.supports(entry.context.surface))
            {
                return None;
            }
            Some((entry.context, resolved.available_count))
        })
    };
    let place_state = place_meta.and_then(|(context, available_count)| {
        let item_id = input
            .inventory
            .profile
            .dock
            .entry(active_slot)?
            .target
            .item_id();
        let cache_key = PreviewKey {
            anchor: target.place_coord,
            normal_step: quantize_normal_step(hit_normal),
            active_slot,
            context,
            world_edit_epoch: edit_state.world_edit_epoch,
            vdb_generation: streamer.vdb().generation(),
            loaded_chunks: streamer.chunks().len(),
            chunks_installed_total: sync.chunks_installed_total,
            chunks_unloaded_total: sync.chunks_unloaded_total,
            registry_epoch: edit_state.registry_epoch,
            player_aabb: player_aabb_opt.map(quantize_aabb),
        };
        if !edit_state.preview_cache.matches(cache_key, item_id) {
            let req = PlacementRequest {
                item_id: item_id.to_owned(),
                anchor: target.place_coord,
                place_normal: hit_normal,
                context,
            };
            let preview = preview_placement(streamer, player_aabb_opt, &edit_state.registry, &req);
            edit_state.preview_cache.store(cache_key, item_id, preview);
        }
        let preview_cost = edit_state.preview_cache.preview.cost;
        let insufficient = !is_creative && preview_cost > available_count;
        Some((context, insufficient, preview_cost, available_count))
    });
    let next_shortage = place_state
        .filter(|(_, insuff, cost, _)| *insuff && *cost > 0)
        .map(|(_, _, cost, avail)| (cost, avail));
    if edit_state.preview_shortage != next_shortage {
        edit_state.preview_shortage = next_shortage;
    }

    let sculpt_meta = (!target.is_block)
        .then(|| {
            let resolved = input
                .inventory
                .profile
                .dock
                .resolve_active(&input.inventory.profile.inventory, &edit_state.registry);
            let entry = resolved.entry?;
            let shape = resolved.item_def?.shape?;
            let valid = resolved.status == DockSlotStatus::Ready
                || (is_creative && resolved.status != DockSlotStatus::MissingInstance);
            valid.then(|| entry.sculpt.normalized(shape.max_radius))
        })
        .flatten();

    let start = Instant::now();
    let should_break = edit_state.mining.step_with_duration(
        can_interact,
        lmb_held,
        mining_target.map(|(coord, _)| coord),
        mining_duration,
        dt,
    );

    if should_break {
        let storage_arc = streamer.storage().cloned();
        let edit_tx = storage_arc.as_deref().map(WorldStorage::begin_edit_tx);
        let reg = Arc::clone(&edit_state.registry);
        let (outcome, mined) = if target.is_block {
            streamer.break_voxel(target.break_coord, &reg)
        } else {
            streamer.break_natural_voxel(target.break_coord, &reg)
        };
        if outcome.modified_voxels > 0 {
            if !is_creative
                && let Some(m) = mined
                && let Some(mat) = reg.material(m.material_index as u16)
            {
                let _ = input.inventory.profile.inventory.add_item(&mat.id, 1, &reg);
                let _ = input
                    .inventory
                    .profile
                    .dock
                    .auto_bind_default(&mat.id, None, &reg);
            }
            let froze = if sync.sync_storage_poison(streamer) {
                drop(edit_tx);
                edit_state.clear_transient_interaction();
                sync_mining_bar(0.0, false, &mut ui);
                true
            } else {
                commit_edit_tx_or_freeze(
                    edit_tx,
                    storage_arc.as_deref(),
                    streamer,
                    &mut sync,
                    &mut edit_state,
                    &input.cam_state,
                    &input.player,
                    *input.camera,
                    &input.inventory.profile,
                    &mut ui,
                )
            };
            sync.apply_edit_immediately(
                streamer,
                &outcome.updated_lights,
                &outcome.dirty_chunks,
                &mut commands,
                &mut meshes,
                &shared_mat,
                light_volume.as_deref_mut(),
                input.cam_state.anchor,
            );
            edit_state.last_edit_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
            edit_state.last_edit_voxels = outcome.modified_voxels;
            edit_state.last_mined = mined;
            edit_state.world_edit_epoch = edit_state.world_edit_epoch.wrapping_add(1);
            if froze {
                return;
            }
        } else if sync.sync_storage_poison(streamer) {
            drop(edit_tx);
            edit_state.clear_transient_interaction();
            sync_mining_bar(0.0, false, &mut ui);
            return;
        }
    } else if can_interact
        && let Some(sculpt_ctx) = sculpt_meta
        && (input.mouse_buttons.just_pressed(MouseButton::Right)
            || (input.mouse_buttons.pressed(MouseButton::Right)
                && edit_state.sculpt_cooldown_secs <= 0.0))
    {
        let storage_arc = streamer.storage().cloned();
        let edit_tx = storage_arc.as_deref().map(WorldStorage::begin_edit_tx);
        let outcome = execute_sdf_sculpt(
            streamer,
            target.break_coord,
            sculpt_ctx.mode,
            sculpt_ctx.radius,
            sculpt_ctx.strength_f32(),
        );
        if outcome.modified_voxels > 0 {
            let froze = if sync.sync_storage_poison(streamer) {
                drop(edit_tx);
                edit_state.clear_transient_interaction();
                sync_mining_bar(0.0, false, &mut ui);
                true
            } else {
                commit_edit_tx_or_freeze(
                    edit_tx,
                    storage_arc.as_deref(),
                    streamer,
                    &mut sync,
                    &mut edit_state,
                    &input.cam_state,
                    &input.player,
                    *input.camera,
                    &input.inventory.profile,
                    &mut ui,
                )
            };
            sync.apply_edit_immediately(
                streamer,
                &outcome.edit_outcome.updated_lights,
                &outcome.edit_outcome.dirty_chunks,
                &mut commands,
                &mut meshes,
                &shared_mat,
                light_volume.as_deref_mut(),
                input.cam_state.anchor,
            );
            edit_state.last_edit_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
            edit_state.last_edit_voxels = outcome.modified_voxels;
            edit_state.world_edit_epoch = edit_state.world_edit_epoch.wrapping_add(1);
            if froze {
                return;
            }
        } else if sync.sync_storage_poison(streamer) {
            drop(edit_tx);
            edit_state.clear_transient_interaction();
            sync_mining_bar(0.0, false, &mut ui);
            return;
        }
        edit_state.sculpt_cooldown_secs = SCULPT_COOLDOWN_SECS;
    } else if can_interact
        && input.mouse_buttons.just_pressed(MouseButton::Right)
        && let Some((context, _, _, _)) = place_state
        && let Some(entry) = input.inventory.profile.dock.active_entry()
    {
        let storage_arc = streamer.storage().cloned();
        let edit_tx = storage_arc.as_deref().map(WorldStorage::begin_edit_tx);
        let req = PlacementRequest {
            item_id: entry.target.item_id().to_owned(),
            anchor: target.place_coord,
            place_normal: hit_normal,
            context,
        };
        let reg = Arc::clone(&edit_state.registry);
        match execute_placement_transaction(
            &mut input.inventory.profile.inventory,
            play_mode,
            streamer,
            player_aabb_opt,
            &reg,
            &req,
            edit_tx.as_ref(),
        ) {
            PlacementOutcome::Placed {
                voxels_placed,
                edit_outcome,
                ..
            } => {
                let froze = if sync.sync_storage_poison(streamer) {
                    drop(edit_tx);
                    edit_state.clear_transient_interaction();
                    sync_mining_bar(0.0, false, &mut ui);
                    true
                } else {
                    commit_edit_tx_or_freeze(
                        edit_tx,
                        storage_arc.as_deref(),
                        streamer,
                        &mut sync,
                        &mut edit_state,
                        &input.cam_state,
                        &input.player,
                        *input.camera,
                        &input.inventory.profile,
                        &mut ui,
                    )
                };
                sync.apply_edit_immediately(
                    streamer,
                    &edit_outcome.updated_lights,
                    &edit_outcome.dirty_chunks,
                    &mut commands,
                    &mut meshes,
                    &shared_mat,
                    light_volume.as_deref_mut(),
                    input.cam_state.anchor,
                );
                edit_state.last_edit_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
                edit_state.last_edit_voxels = voxels_placed as usize;
                edit_state.world_edit_epoch = edit_state.world_edit_epoch.wrapping_add(1);
                if froze {
                    return;
                }
            }
            PlacementOutcome::StoragePoisoned => {
                drop(edit_tx);
                let _ = sync.sync_storage_poison(streamer);
                edit_state.clear_transient_interaction();
                sync_mining_bar(0.0, false, &mut ui);
                return;
            }
            PlacementOutcome::InsufficientResources { needed, available } => {
                edit_state.preview_shortage = Some((needed, available));
            }
            PlacementOutcome::RequiresEditTx
            | PlacementOutcome::NothingToPlace
            | PlacementOutcome::InvalidItem
            | PlacementOutcome::UnsupportedSurface => {}
        }
    }

    let bar_progress = if edit_state.mining.target == Some(target.break_coord) {
        edit_state.mining.progress
    } else {
        0.0
    };
    sync_mining_bar(bar_progress, true, &mut ui);
    draw_selection_gizmos(
        &mut gizmos,
        input.cam_state.anchor,
        target,
        bar_progress,
        sculpt_meta,
        place_state
            .map(|(ctx, insuff, _, _)| (ctx.surface, &edit_state.preview_cache.preview, insuff)),
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "集中提交编辑事务并在触发毒锁时立即冻结客户端编辑态与 UI"
)]
fn commit_edit_tx_or_freeze(
    edit_tx: Option<world::EditTxGuard<'_>>,
    storage: Option<&WorldStorage>,
    streamer: &WorldStreamer,
    sync: &mut WorldSyncState,
    edit_state: &mut EditState,
    cam_state: &CameraState,
    player: &PlayerState,
    camera: &Transform,
    profile: &world::PlayerProfile,
    ui: &mut EditUi,
) -> bool {
    if let Some(tx) = edit_tx
        && let Some(storage) = storage
    {
        let updated_meta = build_updated_meta(storage, cam_state, player, Some(camera));
        if let Err(err) = tx.commit(Some(updated_meta), Some(profile)) {
            if sync.sync_storage_poison(streamer) {
                edit_state.clear_transient_interaction();
                sync_mining_bar(0.0, false, ui);
                return true;
            }
            eprintln!("verdantor: failed to publish player edit snapshot: {err}");
        }
    }
    false
}

fn sync_mining_bar(progress: f32, active: bool, ui: &mut EditUi) {
    let show = active && progress > 0.0;
    if let Ok(mut vis) = ui.bar_root.single_mut() {
        let next = if show {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        if *vis != next {
            *vis = next;
        }
    }
    if let Ok(mut node) = ui.bar_fill.single_mut() {
        let target_width = Val::Percent(if show {
            (progress * 100.0).clamp(0.0, 100.0)
        } else {
            0.0
        });
        if node.width != target_width {
            node.width = target_width;
        }
    }
}

fn draw_selection_gizmos(
    gizmos: &mut Gizmos,
    anchor: ChunkCoord,
    target: PickedVoxel,
    progress: f32,
    sculpt_meta: Option<SculptContext>,
    preview_opt: Option<(MaterialForm, &PlacementPreview, bool)>,
) {
    let t = progress.clamp(0.0, 1.0);
    let break_center = voxel_local_center(anchor, target.break_coord);
    let place_center = voxel_local_center(anchor, target.place_coord);

    if target.is_block {
        let break_color = Color::srgba(
            0.90 + 0.10 * t,
            0.95 - 0.43 * t,
            0.86 - 0.74 * t,
            0.88 + 0.10 * t,
        );
        gizmos.cube(
            Transform::from_translation(break_center)
                .with_scale(Vec3::splat(VOXEL_SIZE_METERS + 0.008)),
            break_color,
        );
    } else {
        let break_color = Color::srgba(
            0.86 + 0.14 * t,
            0.95 - 0.45 * t,
            0.98 - 0.86 * t,
            0.86 + 0.12 * t,
        );
        draw_corner_ticks(
            gizmos,
            break_center,
            VOXEL_SIZE_METERS * 0.5 + 0.004,
            VOXEL_SIZE_METERS * 0.22,
            break_color,
        );
    }

    if let Some(sculpt_ctx) = sculpt_meta {
        let ring_color = match sculpt_ctx.mode {
            SculptMode::Smooth => Color::srgba(0.28, 0.85, 0.96, 0.80),
            SculptMode::Sharpen => Color::srgba(0.98, 0.72, 0.28, 0.84),
        };
        let radius_m = (f32::from(sculpt_ctx.radius) + 0.5) * VOXEL_SIZE_METERS;
        gizmos.sphere(
            Isometry3d::from_translation(break_center),
            radius_m,
            ring_color,
        );
    }

    if let Some((surface, preview, insufficient)) = preview_opt {
        let color = if insufficient {
            Color::srgba(0.96, 0.22, 0.20, 0.90)
        } else {
            Color::srgba(0.32, 0.92, 0.62, 0.65)
        };
        if preview.effective_voxels.is_empty() {
            draw_place_cross(
                gizmos,
                place_center,
                VOXEL_SIZE_METERS * 0.18,
                Color::srgba(0.96, 0.22, 0.20, 0.85),
            );
            return;
        }
        for &v in &preview.effective_voxels {
            let center = voxel_local_center(anchor, v);
            match surface {
                MaterialForm::Block => {
                    gizmos.cube(
                        Transform::from_translation(center)
                            .with_scale(Vec3::splat(VOXEL_SIZE_METERS + 0.004)),
                        color,
                    );
                }
                MaterialForm::Natural => {
                    draw_corner_ticks(
                        gizmos,
                        center,
                        VOXEL_SIZE_METERS * 0.48,
                        VOXEL_SIZE_METERS * 0.18,
                        color,
                    );
                }
            }
        }
    }
}

fn draw_corner_ticks(gizmos: &mut Gizmos, center: Vec3, half: f32, tick: f32, color: Color) {
    for sx in [-1.0_f32, 1.0] {
        for sy in [-1.0_f32, 1.0] {
            for sz in [-1.0_f32, 1.0] {
                let corner = center + Vec3::new(sx * half, sy * half, sz * half);
                gizmos.line(corner, corner - Vec3::new(sx * tick, 0.0, 0.0), color);
                gizmos.line(corner, corner - Vec3::new(0.0, sy * tick, 0.0), color);
                gizmos.line(corner, corner - Vec3::new(0.0, 0.0, sz * tick), color);
            }
        }
    }
}

fn draw_place_cross(gizmos: &mut Gizmos, center: Vec3, radius: f32, color: Color) {
    gizmos.line(center - Vec3::X * radius, center + Vec3::X * radius, color);
    gizmos.line(center - Vec3::Y * radius, center + Vec3::Y * radius, color);
    gizmos.line(center - Vec3::Z * radius, center + Vec3::Z * radius, color);
}

#[inline]
fn voxel_local_center(anchor: ChunkCoord, voxel: [i64; 3]) -> Vec3 {
    let edge = i64::from(CHUNK_EDGE);
    Vec3::new(
        ((voxel[0] - anchor.x * edge) as f32 + 0.5) * VOXEL_SIZE_METERS,
        ((voxel[1] - anchor.y * edge) as f32 + 0.5) * VOXEL_SIZE_METERS,
        ((voxel[2] - anchor.z * edge) as f32 + 0.5) * VOXEL_SIZE_METERS,
    )
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use bevy::gizmos::config::{DefaultGizmoConfigGroup, GizmoConfig, GizmoConfigStore};
    use bevy::gizmos::gizmos::GizmoStorage;
    use bevy::input::mouse::{MouseScrollUnit, MouseWheel};
    use bevy::input::touch::TouchPhase;
    use bevy::window::{CursorOptions, WindowResolution};
    use mesher::decode_block_material;
    use voxel::{BlockId, ChunkCoord, LocalPos};
    use world::{
        CharacterState, PlacementShape, StreamerConfig, TerrainConfig, TerrainGenerator,
        WorldStreamer,
    };

    use super::*;
    use crate::camera::{CameraPlugin, CameraState, ViewConfig};
    use crate::material::{TerrainExtension, TerrainMaterial};
    use crate::player::{ColliderHoldState, PlayerPlugin, PlayerState};

    struct TempPackDir(PathBuf);

    impl TempPackDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "verdantor_edit_ext_{tag}_{}_{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempPackDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn placement_guard_blocks_body_overlap_but_allows_floor_below_feet() {
        let reg = ContentRegistry::builtin_core();
        let aabb = PlayerAabb::from_character(&CharacterState::new([8.25, 2.0, 8.25]));
        let mut streamer = WorldStreamer::new(
            TerrainGenerator::new(TerrainConfig {
                seed: 1,
                base_height: -64,
                relief: 0.0,
                sea_level: -64,
                caves: false,
            }),
            StreamerConfig::default(),
        );
        streamer.update_focus(ChunkCoord::new(0, 0, 0), 0);
        streamer.wait_until_idle(&mut Vec::new());
        let check = |anchor: [i64; 3]| -> u32 {
            preview_placement(
                &streamer,
                Some(aabb),
                reg,
                &PlacementRequest {
                    item_id: "core:brick".to_owned(),
                    anchor,
                    place_normal: [0.0, 1.0, 0.0],
                    context: PlacementContext::default(),
                },
            )
            .cost
        };
        // 脚底下方紧贴的一格 [16, 3, 16] (y ∈ [1.5, 2.0]) 应允许垫脚放置。
        assert_eq!(check([16, 3, 16]), 1);
        // 脚踝/躯干内部 [16, 4, 16] (y ∈ [2.0, 2.5]) 与 [16, 6, 16] (y ∈ [3.0, 3.5]) 必须禁止自卡。
        assert_eq!(check([16, 4, 16]), 0);
        assert_eq!(check([16, 6, 16]), 0);
        // 距离碰撞体外侧远处的格允许放置。
        assert_eq!(check([18, 4, 16]), 1);
    }

    #[test]
    fn fifth_block_added_in_materials_toml_flows_end_to_end_without_rust_changes() {
        let pack_dir = TempPackDir::new("copper");
        fs::write(
            pack_dir.0.join("pack.toml"),
            include_str!("../../../packs/core/pack.toml"),
        )
        .unwrap();
        let materials_with_copper = format!(
            "{}\n[[materials]]\nid = \"core:copper\"\ndisplay_name = \"Copper\"\nforms = [\"block\"]\nhardness = 2.5\nbase_color = [0.76, 0.42, 0.22]\nroughness = 0.45\nuv_scale = 1.0\n",
            include_str!("../../../packs/core/materials.toml")
        );
        fs::write(pack_dir.0.join("materials.toml"), materials_with_copper).unwrap();

        let base_blocks = ContentRegistry::builtin_core().placeable_blocks().len();
        let expected_copper_id = BlockId((base_blocks + 1) as u16);
        let registry =
            Arc::new(ContentRegistry::load_from_dir(&pack_dir.0).expect("加载含 copper 内容包"));
        let copper_id = registry
            .block_id_by_name("core:copper")
            .expect("core:copper");
        assert_eq!(copper_id, expected_copper_id);
        assert_eq!(registry.placeable_blocks().len(), base_blocks + 1);

        // 1. 验证统一 GPU 材质表已按数据填充 core:copper 参数并正确映射 BlockId。
        let gpu_ext = TerrainExtension::from_registry(&registry);
        let copper_slot = gpu_ext.slot_map.block_slot(copper_id) as usize;
        assert_eq!(
            copper_slot,
            usize::from(registry.block(copper_id).unwrap().slot)
        );
        let gpu_copper = gpu_ext.materials.entries[copper_slot];
        assert_eq!(
            gpu_copper.base_color_roughness,
            Vec4::new(0.76, 0.42, 0.22, 0.45)
        );
        assert_eq!(gpu_copper.uv_scale, 1.0);

        // 2. 验证 Bevy 统一编辑链路：数字键/滚轮选择硬方块与自然形态、Paused 门控、RMB 放置与 LMB 按 hardness 挖掘。
        use std::time::Duration;

        let mut app = App::new();
        let mut gizmo_store = GizmoConfigStore::default();
        gizmo_store.insert(GizmoConfig::default(), DefaultGizmoConfigGroup);
        app.init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<bevy::input::mouse::AccumulatedMouseMotion>()
            .init_resource::<Time>()
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<TerrainMaterial>>()
            .insert_resource(gizmo_store)
            .init_resource::<GizmoStorage<DefaultGizmoConfigGroup, ()>>()
            .insert_resource(SharedTerrainMaterial(Handle::default()))
            .add_message::<MouseWheel>()
            .insert_resource(ViewConfig {
                radius_chunks: 1,
                lod_max: 0,
                ..default()
            });
        let mut cam_state = CameraState::new(true);
        cam_state.cursor_locked = true;
        app.insert_resource(cam_state)
            .insert_resource(PlayerState::default())
            .insert_resource(PauseMenuState {
                mode: crate::menu::GameMode::Playing,
                ..default()
            })
            .insert_resource(EditState::from_registry(Arc::clone(&registry)));

        let generator =
            TerrainGenerator::from_registry(TerrainConfig::default(), &registry).unwrap();
        let mut streamer = WorldStreamer::new(
            generator,
            StreamerConfig {
                max_lod: 0,
                ..StreamerConfig::default()
            },
        );
        streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);
        app.insert_non_send(StreamerHost::from_streamer(streamer));
        app.insert_resource(WorldSyncState::new(false));
        let win_entity = app
            .world_mut()
            .spawn((
                PrimaryWindow,
                Window {
                    focused: true,
                    resolution: WindowResolution::new(1280, 720),
                    ..default()
                },
                CursorOptions::default(),
            ))
            .id();
        app.add_plugins((CameraPlugin, PlayerPlugin, EditingPlugin));
        let block_id_1 = registry.block_id_by_name("core:grass").unwrap();
        {
            let mut inv = app.world_mut().resource_mut::<PlayerInventory>();
            inv.profile.inventory.add_item("core:copper", 1, &registry);
            inv.profile.inventory.add_item("core:sand", 1, &registry);
            inv.profile.inventory.add_item("core:rock", 1, &registry);
            inv.profile.inventory.add_item("core:grass", 1, &registry);
            let _ = inv.profile.dock.bind_type(
                7,
                "core:copper",
                PlacementContext::new(MaterialForm::Block, PlacementShape::Single, 1, 0),
            );
            let _ = inv.profile.dock.bind_type(
                2,
                "core:rock",
                PlacementContext::new(MaterialForm::Block, PlacementShape::Single, 1, 0),
            );
            let _ = inv.profile.dock.bind_type(
                1,
                "core:sand",
                PlacementContext::new(MaterialForm::Natural, PlacementShape::Single, 1, 0),
            );
            let _ = inv.profile.dock.bind_type(
                0,
                "core:grass",
                PlacementContext::new(MaterialForm::Block, PlacementShape::Single, 1, 0),
            );
        }
        app.update();

        // 先探明地表精确高度，再将相机置于地表上方 4m 垂直向下对准（使用 NEG_Z 避免与 -Y 共线）。
        let (ground_point, target_voxel) = {
            let host = app.world().non_send::<StreamerHost>();
            let streamer = host.streamer.as_ref().unwrap();
            let ground_hit = streamer
                .collider()
                .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
                .expect("初始地表必须存在");
            let place_coord = streamer
                .pick_voxel_from_hit(ground_hit)
                .unwrap()
                .place_coord;
            (ground_hit.point_m, place_coord)
        };
        {
            let world = app.world_mut();
            let mut p = world.resource_mut::<PlayerState>();
            p.mode = MoveMode::Walk;
            p.collider_hold = ColliderHoldState::Active;
            p.character = CharacterState::new([
                8.25,
                ground_point[1] + 4.0 - world::CHARACTER_EYE_HEIGHT,
                8.25,
            ]);
            let mut q = world.query_filtered::<&mut Transform, With<FlyCamera>>();
            let mut tf = q.single_mut(world).unwrap();
            tf.translation = Vec3::new(8.25, ground_point[1] + 4.0, 8.25);
            tf.look_at(Vec3::new(8.25, ground_point[1], 8.25), Vec3::NEG_Z);
        }

        // 选中新增方块 "Copper" (Digit8 -> Dock 槽 7)；Paused 态下右键不得穿透放置。
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Digit8);
        app.update();
        {
            let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            keys.release(KeyCode::Digit8);
            keys.clear();
        }
        assert_eq!(
            app.world()
                .resource::<PlayerInventory>()
                .profile
                .dock
                .active_entry()
                .unwrap()
                .target
                .item_id(),
            "core:copper"
        );

        app.world_mut().resource_mut::<PauseMenuState>().mode = crate::menu::GameMode::Paused;
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Right);
        app.update();
        {
            let mut mb = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            mb.release(MouseButton::Right);
            mb.clear();
        }
        let cc = ChunkCoord::from_world_voxel(target_voxel[0], target_voxel[1], target_voxel[2]);
        let lp = LocalPos::from_world_voxel(target_voxel[0], target_voxel[1], target_voxel[2]);
        assert_eq!(
            app.world()
                .non_send::<StreamerHost>()
                .streamer
                .as_ref()
                .unwrap()
                .chunk(cc)
                .unwrap()
                .get(lp.index())
                .block,
            BlockId(0)
        );

        // 恢复 Playing 后右键放置 Copper 并验证 SurfaceGeometry 材质编号为 copper_id。
        app.world_mut().resource_mut::<PauseMenuState>().mode = crate::menu::GameMode::Playing;
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Right);
        app.update();
        {
            let mut mb = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            mb.release(MouseButton::Right);
            mb.clear();
        }
        {
            let host = app.world().non_send::<StreamerHost>();
            let streamer = host.streamer.as_ref().unwrap();
            assert_eq!(streamer.chunk(cc).unwrap().get(lp.index()).block, copper_id);
            let geom = streamer.collider().get(cc).unwrap().geometry();
            assert!(
                geom.vertices
                    .iter()
                    .any(|v| decode_block_material(v.materials[0]) == Some(copper_id)),
                "构网顶点必须编码新增方块 copper 的材质 ID"
            );
        }

        // 左键按 Copper hardness (2.5 -> 0.875s) 推进挖掘，Paused 清零，重新按住满值破坏并返回 MinedVoxel。
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(Duration::from_millis(450));
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        app.update();
        assert!(app.world().resource::<EditState>().mining.progress > 0.45);

        app.world_mut().resource_mut::<PauseMenuState>().mode = crate::menu::GameMode::Paused;
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(Duration::from_millis(900));
        app.update();
        assert_eq!(app.world().resource::<EditState>().mining.progress, 0.0);
        assert_eq!(
            app.world()
                .non_send::<StreamerHost>()
                .streamer
                .as_ref()
                .unwrap()
                .chunk(cc)
                .unwrap()
                .get(lp.index())
                .block,
            copper_id
        );

        app.world_mut().resource_mut::<PauseMenuState>().mode = crate::menu::GameMode::Playing;
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(Duration::from_millis(900));
        app.update();
        {
            let mut mb = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            mb.release(MouseButton::Left);
            mb.clear();
        }
        assert_eq!(
            app.world().resource::<EditState>().last_mined,
            Some(MinedVoxel {
                coord: target_voxel,
                material_index: copper_slot,
                form: MaterialForm::Block,
                block_id: Some(copper_id),
                natural_id: None,
            })
        );
        assert_eq!(
            app.world()
                .non_send::<StreamerHost>()
                .streamer
                .as_ref()
                .unwrap()
                .chunk(cc)
                .unwrap()
                .get(lp.index())
                .block,
            BlockId(0)
        );

        // 切至 Dock 槽 2 ("core:rock" Block) 后再切槽 1 ("core:sand" Natural)，右键放置自然沙子，最后滚轮环绕到槽 0 (BlockId(1))。
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Digit3);
        app.update();
        {
            let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            keys.release(KeyCode::Digit3);
            keys.clear();
        }
        assert_eq!(
            app.world()
                .resource::<PlayerInventory>()
                .profile
                .dock
                .active_entry()
                .unwrap()
                .target
                .item_id(),
            "core:rock"
        );

        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Digit2);
        app.update();
        {
            let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            keys.release(KeyCode::Digit2);
            keys.clear();
        }
        assert_eq!(
            app.world()
                .resource::<PlayerInventory>()
                .profile
                .dock
                .active_entry()
                .unwrap()
                .context
                .surface,
            MaterialForm::Natural
        );

        // 右键放置自然沙子到空气格，验证客户端自然放置分支生效且保持实体 Sand。
        let sand_id = registry.natural_id_by_name("core:sand").unwrap();
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Right);
        app.update();
        {
            let mut mb = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            mb.release(MouseButton::Right);
            mb.clear();
        }
        let placed_nat = app
            .world()
            .non_send::<StreamerHost>()
            .streamer
            .as_ref()
            .unwrap()
            .chunk(cc)
            .unwrap()
            .get(lp.index())
            .natural;
        assert!(placed_nat.is_inside());
        assert_eq!(placed_nat.material(), sand_id);

        app.world_mut().write_message(MouseWheel {
            unit: MouseScrollUnit::Line,
            x: 0.0,
            y: -1.0,
            window: win_entity,
            phase: TouchPhase::Moved,
        });
        app.update();
        let active_slot_item = app
            .world()
            .resource::<PlayerInventory>()
            .profile
            .dock
            .active_entry()
            .unwrap()
            .target
            .item_id()
            .to_owned();
        assert_eq!(
            registry.block_id_by_name(&active_slot_item),
            Some(block_id_1)
        );
    }

    #[test]
    fn mining_state_machine_tracks_hardness_resets_and_cooldown() {
        let mut m = MiningState::default();
        let a = [1, 2, 3];
        let b = [1, 2, 4];
        let dur = survival_mining_duration_secs(2.0, 1.0);

        // 1. 按 hardness=2.0 (duration=0.70s) 推进，换格或松手立即清零。
        assert!(!m.step_with_duration(true, true, Some(a), dur, 0.35));
        assert!((m.progress - 0.5).abs() < 1e-5);
        assert!(!m.step_with_duration(true, true, Some(b), dur, 0.14));
        assert_eq!(m.target, Some(b));
        assert!((m.progress - 0.2).abs() < 1e-5);
        assert!(!m.step_with_duration(true, false, Some(b), dur, 0.10));
        assert_eq!(m.progress, 0.0);

        // 2. 满值触发破坏并进入 0.12s 冷却，期间不连续穿挖两格。
        assert!(!m.step_with_duration(true, true, Some(b), dur, 0.35));
        assert!(m.step_with_duration(true, true, Some(b), dur, 0.40));
        assert_eq!(m.progress, 0.0);
        assert!(!m.step_with_duration(true, true, Some(b), dur, 0.10));
        assert_eq!(m.progress, 0.0);
        assert!(!m.step_with_duration(true, true, Some(b), dur, 0.05));
        assert!(!m.step_with_duration(true, true, Some(b), dur, 0.35));
        assert!((m.progress - 0.5).abs() < 1e-5);

        // 3. 切入 Paused (!active) 立即清零。
        assert!(!m.step_with_duration(false, true, Some(b), dur, 0.016));
        assert_eq!(m.progress, 0.0);
        assert_eq!(m.target, None);
    }

    #[test]
    fn poisoned_storage_freezes_break_place_and_sculpt_with_zero_inventory_mutation() {
        use std::time::Duration;
        use world::{PlacementShape, PlayMode, WorldMeta};

        let _ = bevy::tasks::AsyncComputeTaskPool::get_or_init(bevy::tasks::TaskPool::default);

        let make_persisted_app = |dir: &std::path::Path| {
            let registry = Arc::new(ContentRegistry::builtin_core().clone());
            let storage = Arc::new(
                WorldStorage::create_new(dir, WorldMeta::with_seed(TerrainConfig::default().seed))
                    .expect("create storage"),
            );
            let generator =
                TerrainGenerator::from_registry(TerrainConfig::default(), &registry).unwrap();
            let mut streamer = WorldStreamer::with_storage(
                generator,
                StreamerConfig {
                    max_lod: 0,
                    ..StreamerConfig::default()
                },
                Arc::clone(&storage),
            );
            streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
            streamer.wait_until_idle(&mut Vec::new());

            let ground_hit = streamer
                .collider()
                .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
                .expect("ground hit");
            let picked = streamer.pick_voxel_from_hit(ground_hit).expect("picked");
            assert!(!picked.is_block);

            let mut app = App::new();
            let mut gizmo_store = GizmoConfigStore::default();
            gizmo_store.insert(GizmoConfig::default(), DefaultGizmoConfigGroup);
            app.init_resource::<ButtonInput<KeyCode>>()
                .init_resource::<ButtonInput<MouseButton>>()
                .init_resource::<bevy::input::mouse::AccumulatedMouseMotion>()
                .init_resource::<Time>()
                .init_resource::<Assets<Mesh>>()
                .init_resource::<Assets<TerrainMaterial>>()
                .insert_resource(gizmo_store)
                .init_resource::<GizmoStorage<DefaultGizmoConfigGroup, ()>>()
                .insert_resource(SharedTerrainMaterial(Handle::default()))
                .add_message::<MouseWheel>()
                .insert_resource(ViewConfig {
                    radius_chunks: 1,
                    lod_max: 0,
                    ..default()
                });
            let mut cam_state = CameraState::new(true);
            cam_state.cursor_locked = true;
            app.insert_resource(cam_state)
                .insert_resource(PlayerState {
                    mode: MoveMode::Walk,
                    collider_hold: ColliderHoldState::Active,
                    character: CharacterState::new([
                        8.25,
                        ground_hit.point_m[1] + 4.0 - world::CHARACTER_EYE_HEIGHT,
                        8.25,
                    ]),
                })
                .insert_resource(PauseMenuState {
                    mode: crate::menu::GameMode::Playing,
                    ..default()
                })
                .insert_resource(EditState::from_registry(Arc::clone(&registry)))
                .insert_non_send(StreamerHost::from_streamer(streamer))
                .insert_resource(WorldSyncState::new(false));
            app.world_mut().spawn((
                PrimaryWindow,
                Window {
                    focused: true,
                    resolution: WindowResolution::new(1280, 720),
                    ..default()
                },
                CursorOptions::default(),
            ));
            app.add_plugins((CameraPlugin, PlayerPlugin, EditingPlugin));
            {
                let mut inv = app.world_mut().resource_mut::<PlayerInventory>();
                inv.profile.play_mode = PlayMode::Survival;
                assert_eq!(
                    inv.profile.inventory.add_item("core:brick", 10, &registry),
                    0
                );
                assert_eq!(
                    inv.profile
                        .inventory
                        .add_item("core:terrain_shaper", 1, &registry),
                    0
                );
                assert_eq!(
                    inv.profile
                        .inventory
                        .add_item("core:stone_pick", 1, &registry),
                    0
                );
                assert!(inv.profile.dock.bind_type(
                    0,
                    "core:brick",
                    PlacementContext::new(MaterialForm::Block, PlacementShape::Single, 1, 0),
                ));
                assert!(inv.profile.dock.bind_type(
                    1,
                    "core:terrain_shaper",
                    PlacementContext::default(),
                ));
                assert!(inv.profile.dock.bind_type(
                    2,
                    "core:stone_pick",
                    PlacementContext::default(),
                ));
                assert!(inv.profile.dock.select(0));
            }
            app.update();
            {
                let world = app.world_mut();
                let mut q = world.query_filtered::<&mut Transform, With<FlyCamera>>();
                let mut tf = q.single_mut(world).unwrap();
                tf.translation = Vec3::new(8.25, ground_hit.point_m[1] + 4.0, 8.25);
                tf.look_at(Vec3::new(8.25, ground_hit.point_m[1], 8.25), Vec3::NEG_Z);
            }
            (app, storage, registry, ground_hit, picked)
        };

        // 1. 先在健康世界用合法生存工具验证放置/破坏/塑形三路均真实可用，再触发毒锁验证全冻结且背包零变化。
        let dir1 = TempPackDir::new("poison_freeze_edit");
        let (mut app, storage, reg, ground_hit, picked) = make_persisted_app(&dir1.0);
        let brick_id = reg.block_id_by_name("core:brick").unwrap();
        let rock_nat = reg.natural_id_by_name("core:rock").unwrap();
        let target_cc = ChunkCoord::from_world_voxel(
            picked.place_coord[0],
            picked.place_coord[1],
            picked.place_coord[2],
        );
        {
            let inv = app.world().resource::<PlayerInventory>();
            for slot in 0..3 {
                assert_eq!(
                    inv.profile
                        .dock
                        .resolve_slot(slot, &inv.profile.inventory, &reg)
                        .status,
                    DockSlotStatus::Ready,
                    "dock slot {slot} must be Ready in healthy Survival control"
                );
            }
        }
        // 在瞄准点旁放 1 格岩石凸起并把相机移到其上方验证健康态 Smooth 塑形真实改动密度。
        let sculpt_aim_x = 9.25_f32;
        let sculpt_hit = app
            .world()
            .non_send::<StreamerHost>()
            .streamer
            .as_ref()
            .unwrap()
            .collider()
            .raycast([sculpt_aim_x, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
            .expect("sculpt ground hit");
        let sculpt_picked = app
            .world()
            .non_send::<StreamerHost>()
            .streamer
            .as_ref()
            .unwrap()
            .pick_voxel_from_hit(sculpt_hit)
            .expect("sculpt picked");
        assert_eq!(
            app.world_mut()
                .non_send_mut::<StreamerHost>()
                .streamer
                .as_mut()
                .unwrap()
                .place_natural_voxel(sculpt_picked.place_coord, rock_nat)
                .modified_voxels,
            1
        );

        // (h1) 健康态右键放置：10 -> 9。
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Right);
        app.update();
        {
            let mut mb = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            mb.release(MouseButton::Right);
            mb.clear();
        }
        assert_eq!(
            app.world()
                .resource::<PlayerInventory>()
                .profile
                .inventory
                .total_count("core:brick"),
            9
        );
        assert_eq!(
            app.world()
                .non_send::<StreamerHost>()
                .streamer
                .as_ref()
                .unwrap()
                .sample_voxel(picked.place_coord)
                .unwrap()
                .block,
            brick_id
        );

        // (h2) 健康态持 stone_pick 左键破坏刚才放置的砖块（hardness=2.0, speed=2.5 -> 0.28s）：9 -> 10。
        app.world_mut()
            .resource_mut::<PlayerInventory>()
            .profile
            .dock
            .select(2);
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(Duration::from_millis(400));
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        app.update();
        {
            let mut mb = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            mb.release(MouseButton::Left);
            mb.clear();
        }
        assert_eq!(
            app.world()
                .resource::<PlayerInventory>()
                .profile
                .inventory
                .total_count("core:brick"),
            10
        );
        assert_eq!(
            app.world()
                .non_send::<StreamerHost>()
                .streamer
                .as_ref()
                .unwrap()
                .sample_voxel(picked.place_coord)
                .unwrap()
                .block,
            BlockId(0)
        );
        assert!(app.world().resource::<EditState>().last_mined.is_some());

        // (h3) 健康态持 terrain_shaper 对准自然岩石凸起右键 Smooth 塑形：
        // 同步更新 Walk 角色眼位与相机，并清零 last_edit_voxels 与留存塑形前块快照以证实真实改动体素。
        let sculpt_cc = ChunkCoord::from_world_voxel(
            sculpt_picked.place_coord[0],
            sculpt_picked.place_coord[1],
            sculpt_picked.place_coord[2],
        );
        let sculpt_chunk_before = app
            .world()
            .non_send::<StreamerHost>()
            .streamer
            .as_ref()
            .unwrap()
            .sample_chunk(sculpt_cc)
            .unwrap();
        {
            let world = app.world_mut();
            let mut p = world.resource_mut::<PlayerState>();
            p.character = CharacterState::new([
                sculpt_aim_x,
                sculpt_hit.point_m[1] + 4.0 - world::CHARACTER_EYE_HEIGHT,
                8.25,
            ]);
            let mut q = world.query_filtered::<&mut Transform, With<FlyCamera>>();
            let mut tf = q.single_mut(world).unwrap();
            tf.translation = Vec3::new(sculpt_aim_x, sculpt_hit.point_m[1] + 4.0, 8.25);
            tf.look_at(
                Vec3::new(sculpt_aim_x, sculpt_hit.point_m[1], 8.25),
                Vec3::NEG_Z,
            );
        }
        app.world_mut().resource_mut::<EditState>().last_edit_voxels = 0;
        app.world_mut()
            .resource_mut::<PlayerInventory>()
            .profile
            .dock
            .select(1);
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Right);
        app.update();
        {
            let mut mb = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            mb.release(MouseButton::Right);
            mb.clear();
        }
        assert!(app.world().resource::<EditState>().last_edit_voxels > 0);
        let sculpt_chunk_after = app
            .world()
            .non_send::<StreamerHost>()
            .streamer
            .as_ref()
            .unwrap()
            .sample_chunk(sculpt_cc)
            .unwrap();
        assert!(
            voxel::ChunkIndex::all()
                .any(|idx| sculpt_chunk_after.get(idx) != sculpt_chunk_before.get(idx)),
            "healthy Smooth sculpt must mutate actual voxel densities on the rock mound"
        );

        // 切回 [8.25, y, 8.25] 并放回一块砖块（10 -> 9），为毒锁后破坏与放置提供真实目标。
        {
            let world = app.world_mut();
            let mut p = world.resource_mut::<PlayerState>();
            p.character = CharacterState::new([
                8.25,
                ground_hit.point_m[1] + 4.0 - world::CHARACTER_EYE_HEIGHT,
                8.25,
            ]);
            let mut q = world.query_filtered::<&mut Transform, With<FlyCamera>>();
            let mut tf = q.single_mut(world).unwrap();
            tf.translation = Vec3::new(8.25, ground_hit.point_m[1] + 4.0, 8.25);
            tf.look_at(Vec3::new(8.25, ground_hit.point_m[1], 8.25), Vec3::NEG_Z);
        }
        app.world_mut()
            .resource_mut::<PlayerInventory>()
            .profile
            .dock
            .select(0);
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Right);
        app.update();
        {
            let mut mb = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            mb.release(MouseButton::Right);
            mb.clear();
        }
        assert_eq!(
            app.world()
                .resource::<PlayerInventory>()
                .profile
                .inventory
                .total_count("core:brick"),
            9
        );

        // 在未提交 EditTxGuard 内写入并 drop 触发毒锁。
        {
            let tx = storage.begin_edit_tx();
            let mut host = app.world_mut().non_send_mut::<StreamerHost>();
            let streamer = host.streamer.as_mut().unwrap();
            assert_eq!(streamer.edit_block([2, 24, 2], brick_id).modified_voxels, 1);
            drop(tx);
        }
        assert!(storage.is_poisoned());

        let vdb_gen_before = app
            .world()
            .non_send::<StreamerHost>()
            .streamer
            .as_ref()
            .unwrap()
            .vdb()
            .generation();
        let chunk_before = app
            .world()
            .non_send::<StreamerHost>()
            .streamer
            .as_ref()
            .unwrap()
            .sample_chunk(target_cc)
            .unwrap();
        let last_mined_before = app.world().resource::<EditState>().last_mined;
        let last_edit_voxels_before = app.world().resource::<EditState>().last_edit_voxels;

        // (a) 毒锁后尝试右键放置（Survival 扣料）：零扣料、零地形修改、立即同步毒锁状态。
        let next_place_vox = [
            picked.place_coord[0],
            picked.place_coord[1] + 1,
            picked.place_coord[2],
        ];
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Right);
        app.update();
        {
            let mut mb = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            mb.release(MouseButton::Right);
            mb.clear();
        }
        assert!(
            app.world()
                .resource::<WorldSyncState>()
                .is_storage_poisoned()
        );
        assert!(
            app.world()
                .resource::<WorldSyncState>()
                .storage_poison_reason()
                .is_some()
        );
        assert_eq!(
            app.world()
                .resource::<PlayerInventory>()
                .profile
                .inventory
                .total_count("core:brick"),
            9
        );
        assert_eq!(
            app.world()
                .non_send::<StreamerHost>()
                .streamer
                .as_ref()
                .unwrap()
                .sample_voxel(next_place_vox)
                .unwrap()
                .block,
            BlockId(0)
        );

        // (b) 毒锁后持合法 Ready 的 stone_pick 左键长按破坏（先清空冷却，再推进 1.5s >> 0.28s）：零进度、砖块保留、零背包增加。
        app.world_mut()
            .resource_mut::<EditState>()
            .mining
            .cooldown_secs = 0.0;
        app.world_mut()
            .resource_mut::<PlayerInventory>()
            .profile
            .dock
            .select(2);
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(Duration::from_millis(1500));
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        app.update();
        {
            let mut mb = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            mb.release(MouseButton::Left);
            mb.clear();
        }
        assert_eq!(app.world().resource::<EditState>().mining.progress, 0.0);
        assert_eq!(
            app.world().resource::<EditState>().last_mined,
            last_mined_before
        );
        assert_eq!(
            app.world()
                .non_send::<StreamerHost>()
                .streamer
                .as_ref()
                .unwrap()
                .sample_voxel(picked.place_coord)
                .unwrap()
                .block,
            brick_id
        );
        assert_eq!(
            app.world()
                .resource::<PlayerInventory>()
                .profile
                .inventory
                .total_count("core:brick"),
            9
        );

        // (c) 毒锁后同步角色眼位并移回自然凸起，持合法 Ready 的 terrain_shaper 右键塑形：零地形修改。
        {
            let world = app.world_mut();
            let mut p = world.resource_mut::<PlayerState>();
            p.character = CharacterState::new([
                sculpt_aim_x,
                sculpt_hit.point_m[1] + 4.0 - world::CHARACTER_EYE_HEIGHT,
                8.25,
            ]);
            let mut q = world.query_filtered::<&mut Transform, With<FlyCamera>>();
            let mut tf = q.single_mut(world).unwrap();
            tf.translation = Vec3::new(sculpt_aim_x, sculpt_hit.point_m[1] + 4.0, 8.25);
            tf.look_at(
                Vec3::new(sculpt_aim_x, sculpt_hit.point_m[1], 8.25),
                Vec3::NEG_Z,
            );
        }
        app.world_mut()
            .resource_mut::<PlayerInventory>()
            .profile
            .dock
            .select(1);
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(Duration::from_millis(300));
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Right);
        app.update();
        {
            let mut mb = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            mb.release(MouseButton::Right);
            mb.clear();
        }
        assert_eq!(
            app.world().resource::<EditState>().last_edit_voxels,
            last_edit_voxels_before
        );
        let host = app.world().non_send::<StreamerHost>();
        let streamer = host.streamer.as_ref().unwrap();
        assert_eq!(streamer.vdb().generation(), vdb_gen_before);
        let chunk_after = streamer.sample_chunk(target_cc).unwrap();
        assert!(voxel::ChunkIndex::all().all(|idx| chunk_after.get(idx) == chunk_before.get(idx)));

        // 模拟返回标题并清空会话态，验证毒锁状态完全清零。
        if let Some(s) = app
            .world_mut()
            .non_send_mut::<StreamerHost>()
            .take_and_reset_channel()
        {
            s.shutdown_discard();
        }
        app.world_mut()
            .resource_mut::<WorldSyncState>()
            .set_active_world(Some("Healthy".to_owned()), 2);
        assert!(
            !app.world()
                .resource::<WorldSyncState>()
                .is_storage_poisoned()
        );
        assert!(
            app.world()
                .resource::<WorldSyncState>()
                .storage_poison_reason()
                .is_none()
        );

        // 2. 验证本笔提交 `tx.commit` 编码失败触发毒锁时当笔内存/库存/磁盘配对一致，且后续点击立刻冻结。
        let dir2 = TempPackDir::new("poison_on_commit");
        let (mut app2, storage2, reg2, _, picked2) = make_persisted_app(&dir2.0);
        let cc2 = ChunkCoord::from_world_voxel(
            picked2.place_coord[0],
            picked2.place_coord[1],
            picked2.place_coord[2],
        );
        // 先在磁盘落下初始 V0/P0 快照（0 脏块，背包 10 砖），便于重开后核对未发生半落盘扣料。
        {
            let host = app2.world().non_send::<StreamerHost>();
            let streamer = host.streamer.as_ref().unwrap();
            let cam_state = app2.world().resource::<CameraState>();
            let player = app2.world().resource::<PlayerState>();
            let inv = app2.world().resource::<PlayerInventory>();
            crate::persist::save_active_world(
                streamer,
                cam_state,
                player,
                None,
                Some(&inv.profile),
            )
            .expect("save initial V0/P0 snapshot");
        }
        assert_eq!(storage2.saved_chunk_count(), 0);
        assert_eq!(
            storage2
                .load_player_profile(&reg2)
                .unwrap()
                .inventory
                .total_count("core:brick"),
            10
        );
        // 非有限 yaw 会使 build_updated_meta 编码失败并在持有脏块批次的 EditTxGuard::commit 内锁存 poison。
        app2.world_mut().resource_mut::<CameraState>().yaw = f32::NAN;
        app2.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Right);
        app2.update();
        {
            let mut mb = app2.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            mb.release(MouseButton::Right);
            mb.clear();
        }
        assert!(storage2.is_poisoned());
        assert!(
            app2.world()
                .resource::<WorldSyncState>()
                .is_storage_poisoned()
        );
        // 核对触发当笔的体素/库存/磁盘配对状态：内存体素与背包配对为 1 格已放置 (10 -> 9)，磁盘零落盘零待写。
        assert_eq!(
            app2.world()
                .resource::<PlayerInventory>()
                .profile
                .inventory
                .total_count("core:brick"),
            9
        );
        assert_eq!(
            app2.world()
                .non_send::<StreamerHost>()
                .streamer
                .as_ref()
                .unwrap()
                .sample_voxel(picked2.place_coord)
                .unwrap()
                .block,
            brick_id
        );
        assert_eq!(storage2.saved_chunk_count(), 0);
        assert_eq!(storage2.pending_dirty_count(), 0);
        assert!(storage2.load_chunk(cc2).unwrap().is_none());
        let save_err = {
            let host = app2.world().non_send::<StreamerHost>();
            let streamer = host.streamer.as_ref().unwrap();
            let cam_state = app2.world().resource::<CameraState>();
            let player = app2.world().resource::<PlayerState>();
            let inv = app2.world().resource::<PlayerInventory>();
            crate::persist::save_active_world(streamer, cam_state, player, None, Some(&inv.profile))
        };
        assert!(save_err.is_err(), "poisoned world save must fail");
        let vdb_gen_after_trigger = app2
            .world()
            .non_send::<StreamerHost>()
            .streamer
            .as_ref()
            .unwrap()
            .vdb()
            .generation();
        // 后续再次点击右键必须立刻被冻结，零额外扣料、零 VDB 修改。
        let next_place_vox2 = [
            picked2.place_coord[0],
            picked2.place_coord[1] + 1,
            picked2.place_coord[2],
        ];
        app2.world_mut().resource_mut::<CameraState>().yaw = 0.0;
        app2.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Right);
        app2.update();
        {
            let mut mb = app2.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            mb.release(MouseButton::Right);
            mb.clear();
        }
        assert_eq!(
            app2.world()
                .resource::<PlayerInventory>()
                .profile
                .inventory
                .total_count("core:brick"),
            9
        );
        assert_eq!(
            app2.world()
                .non_send::<StreamerHost>()
                .streamer
                .as_ref()
                .unwrap()
                .sample_voxel(next_place_vox2)
                .unwrap()
                .block,
            BlockId(0)
        );
        assert_eq!(
            app2.world()
                .non_send::<StreamerHost>()
                .streamer
                .as_ref()
                .unwrap()
                .vdb()
                .generation(),
            vdb_gen_after_trigger
        );
        if let Some(s) = app2
            .world_mut()
            .non_send_mut::<StreamerHost>()
            .take_and_reset_channel()
        {
            s.shutdown_discard();
        }
        drop(storage2);
        let reopened = WorldStorage::open_existing(&dir2.0).expect("reopen clean disk");
        assert_eq!(reopened.saved_chunk_count(), 0);
        assert!(reopened.load_chunk(cc2).unwrap().is_none());
        assert_eq!(
            reopened
                .load_player_profile(&reg2)
                .expect("load reopened player profile")
                .inventory
                .total_count("core:brick"),
            10
        );
        reopened.flush_and_shutdown().unwrap();
    }
}
