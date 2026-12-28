use std::fs;
use std::io;
use std::path::Path;
#[cfg(test)]
use std::path::PathBuf;
use std::sync::Arc;
#[cfg(test)]
use std::time::{SystemTime, UNIX_EPOCH};

use bevy::app::{AppExit, OnAppExitSystems};
use bevy::prelude::*;
use simulation::{
    DockTarget, NaturalPlacementMode, PlacementContext, PlacementShape, PlayMode, PlayerProfile,
    SculptContext, SculptMode, SpatialInventory,
};
use storage::{
    PersistedDockEntry, PersistedDockState, PersistedDockTarget, PersistedItemInstance,
    PersistedNaturalPlacementMode, PersistedPlacementContext, PersistedPlacementShape,
    PersistedPlayMode, PersistedPlayerState, PersistedSculptContext, PersistedSculptMode,
    WorldMeta, WorldStorage,
};
#[cfg(test)]
use voxel::BlockId;
use voxel::ChunkCoord;
use world::{ContentRegistry, WorldStreamer};

use crate::inventory_ui::PlayerInventory;
use crate::menu::PauseSaveError;
use crate::player::{MoveMode, PlayerState};
use renderer::camera::{CameraState, ClientStep, FlyCamera};
use renderer::material::TerrainGlobals;
use renderer::world_sync::StreamerHost;

#[cfg(test)]
pub(crate) fn create_world_storage(
    dir: &Path,
    seed: u64,
    base_registry: &ContentRegistry,
) -> Result<(Arc<WorldStorage>, WorldMeta, ContentRegistry), String> {
    let mut meta = WorldMeta::with_seed(seed);
    meta.natural_palette = base_registry.natural_palette().to_vec();
    meta.block_palette = base_registry.block_palette().to_vec();
    let storage = WorldStorage::create_new(dir, meta)
        .map_err(|e| format!("Failed to create world directory '{}': {e}", dir.display()))?;
    bind_storage_palette(storage, dir, base_registry)
}

/// 打开已有世界存储时的结构化错误：保留展示消息与“是否已由真实打开/读取边界确认为主库内容/schema 故障”。
#[derive(Debug)]
pub(crate) struct OpenWorldError {
    pub(crate) message: String,
    pub(crate) confirmed_db_fault: Option<String>,
}

pub(crate) fn format_db_fault_reason(err: &io::Error) -> String {
    let msg = err.to_string();
    if msg.is_ascii() && !msg.is_empty() {
        format!("Invalid or unreadable world.redb: {msg}")
    } else {
        format!("Invalid or unreadable world.redb ({:?})", err.kind())
    }
}

fn is_non_empty_regular_redb(dir: &Path) -> bool {
    fs::symlink_metadata(dir.join("world.redb")).is_ok_and(|meta| meta.is_file() && meta.len() > 0)
}

pub(crate) fn open_world_storage(
    dir: &Path,
    base_registry: &ContentRegistry,
) -> Result<(Arc<WorldStorage>, WorldMeta, ContentRegistry), OpenWorldError> {
    let storage = WorldStorage::open_existing(dir).map_err(|err| {
        let confirmed_db_fault = (WorldStorage::is_confirmed_db_fault_error(&err)
            && is_non_empty_regular_redb(dir))
        .then(|| format_db_fault_reason(&err));
        OpenWorldError {
            message: format!("Failed to open world directory '{}': {err}", dir.display()),
            confirmed_db_fault,
        }
    })?;
    bind_storage_palette(storage, dir, base_registry).map_err(|message| OpenWorldError {
        message,
        confirmed_db_fault: None,
    })
}

fn bind_storage_palette(
    storage: WorldStorage,
    dir: &Path,
    base_registry: &ContentRegistry,
) -> Result<(Arc<WorldStorage>, WorldMeta, ContentRegistry), String> {
    let mut meta = storage.meta();
    let bound = base_registry.bind_world_palette(&meta.natural_palette, &meta.block_palette)?;
    if meta.natural_palette != bound.natural_palette()
        || meta.block_palette != bound.block_palette()
    {
        meta.natural_palette = bound.natural_palette().to_vec();
        meta.block_palette = bound.block_palette().to_vec();
        storage
            .save_meta(meta.clone())
            .map_err(|e| format!("Failed to save world palette to '{}': {e}", dir.display()))?;
    }
    Ok((Arc::new(storage), meta, bound))
}

#[cfg(test)]
pub(crate) struct TempWorldDir {
    path: PathBuf,
}

#[cfg(test)]
impl TempWorldDir {
    pub(crate) fn prepare() -> Result<Self, String> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "verdantor_persist_test_{}_{nanos}",
            std::process::id()
        ));
        if dir.exists() {
            let _ = fs::remove_dir_all(&dir);
        }
        fs::create_dir_all(&dir).map_err(|e| {
            format!(
                "Failed to create temp persist directory '{}': {e}",
                dir.display()
            )
        })?;
        Ok(Self { path: dir })
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

#[cfg(test)]
impl Drop for TempWorldDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

pub(crate) const AUTOSAVE_INTERVAL_SECS: f32 = 30.0;
pub(crate) const AUTOSAVE_DIRTY_THRESHOLD: usize = 128;

struct PendingAutosave {
    expected_seq: u64,
    profile_rev: u64,
    pose: Option<([f32; 3], [f32; 2], bool)>,
}

#[derive(Resource)]
pub(crate) struct PersistExitGuard {
    flushed: bool,
    last_storage_ptr: Option<usize>,
    profile_rev: u64,
    saved_profile_rev: u64,
    last_pose: Option<([f32; 3], [f32; 2], bool)>,
    pending_autosave: Option<PendingAutosave>,
    autosave_timer: Timer,
}

impl Default for PersistExitGuard {
    fn default() -> Self {
        Self {
            flushed: false,
            last_storage_ptr: None,
            profile_rev: 0,
            saved_profile_rev: 0,
            last_pose: None,
            pending_autosave: None,
            autosave_timer: Timer::from_seconds(AUTOSAVE_INTERVAL_SECS, TimerMode::Repeating),
        }
    }
}

impl PersistExitGuard {
    fn reset_tracking(&mut self, storage_ptr: Option<usize>) {
        self.last_storage_ptr = storage_ptr;
        self.profile_rev = 0;
        self.saved_profile_rev = 0;
        self.last_pose = None;
        self.pending_autosave = None;
        self.autosave_timer.reset();
    }

    #[inline]
    pub(crate) fn mark_flushed(&mut self) {
        self.flushed = true;
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn is_flushed(&self) -> bool {
        self.flushed
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn has_pending_autosave(&self) -> bool {
        self.pending_autosave.is_some()
    }

    #[inline]
    fn has_dirty_profile(&self) -> bool {
        self.profile_rev != self.saved_profile_rev
    }
}

/// 持久化生命周期插件：启动时对齐世界锚点材质偏移，游玩期定时或按脏块阈值提交后台整世界检查点，退出时单笔 ACID 提交并安全关闭。
pub(crate) struct PersistExitPlugin;

impl Plugin for PersistExitPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<PersistExitGuard>()
            .add_systems(Startup, sync_initial_world_offset)
            .add_systems(Update, autosave_world_checkpoint.after(ClientStep::Edit))
            .add_systems(Last, flush_and_save_on_exit.in_set(OnAppExitSystems));
    }
}

#[derive(bevy::ecs::system::SystemParam)]
struct AutosaveContext<'w, 's> {
    time: Res<'w, Time>,
    cam_state: Option<Res<'w, CameraState>>,
    player: Option<Res<'w, PlayerState>>,
    camera: Query<'w, 's, &'static Transform, With<FlyCamera>>,
    inventory: Option<Res<'w, PlayerInventory>>,
    save_error: Option<Res<'w, PauseSaveError>>,
}

fn autosave_world_checkpoint(
    ctx: AutosaveContext,
    mut streamer_host: NonSendMut<StreamerHost>,
    mut sync: Option<ResMut<renderer::world_sync::WorldSyncState>>,
    mut guard: ResMut<PersistExitGuard>,
) {
    let Some(streamer) = streamer_host.streamer.as_mut() else {
        guard.reset_tracking(None);
        return;
    };
    streamer.poll_checkpoint();
    let Some(storage) = streamer.storage() else {
        guard.reset_tracking(None);
        return;
    };
    let ptr = Arc::as_ptr(storage) as usize;
    if guard.last_storage_ptr != Some(ptr) {
        guard.reset_tracking(Some(ptr));
    }

    // 使用单调回执序号对账，确保即使 poll_with_budget 已提前收割回执，也不会漏掉或误判自动保存结果。
    let (completed_seq, completed_ok) = streamer.last_checkpoint_outcome();
    if let Some(pending) = guard.pending_autosave.as_ref()
        && completed_seq >= pending.expected_seq
    {
        let pending_seq = pending.expected_seq;
        let pending_profile_rev = pending.profile_rev;
        let pending_pose = pending.pose;
        guard.pending_autosave = None;
        if completed_seq == pending_seq && completed_ok {
            guard.saved_profile_rev = pending_profile_rev;
            guard.last_pose = pending_pose;
        }
    }

    if let Some(sync) = sync.as_deref_mut()
        && sync.sync_storage_status(streamer)
    {
        guard.pending_autosave = None;
        guard.saved_profile_rev = guard.profile_rev;
        return;
    }
    if storage.is_fatal() {
        guard.pending_autosave = None;
        guard.saved_profile_rev = guard.profile_rev;
        return;
    }

    if let Some(inv) = ctx.inventory.as_ref()
        && inv.is_changed()
    {
        guard.profile_rev = guard.profile_rev.wrapping_add(1);
    }

    // 手动存盘失败后待用户抉择期间（Retry / Discard / Resume）禁止提交新的后台检查点，
    // 防止瞬态故障恢复后自动保存越过用户随后的 Discard 决定。
    if ctx.save_error.as_deref().is_some_and(|e| e.0.is_some()) {
        return;
    }

    let dirty_chunks = streamer.pending_dirty_chunks();
    let camera_tf = ctx.camera.single().ok();
    let updated_meta = ctx
        .cam_state
        .as_deref()
        .zip(ctx.player.as_deref())
        .map(|(cs, pl)| build_updated_meta(storage, cs, pl, camera_tf));
    let cur_pose = updated_meta
        .as_ref()
        .map(|m| (m.player_pos, m.player_yaw_pitch, m.walk_mode));
    let pose_changed = cur_pose.is_some() && cur_pose != guard.last_pose;

    guard.autosave_timer.tick(ctx.time.delta());
    if guard.pending_autosave.is_some() {
        return;
    }
    let hit_threshold = dirty_chunks >= AUTOSAVE_DIRTY_THRESHOLD;
    let timer_due = guard.autosave_timer.just_finished()
        && (dirty_chunks > 0 || guard.has_dirty_profile() || pose_changed);
    if !hit_threshold && !timer_due {
        return;
    }

    let meta = updated_meta.unwrap_or_else(|| storage.meta());
    let player_state = ctx
        .inventory
        .as_deref()
        .map(|inv| profile_to_persisted(&inv.profile));
    let target_profile_rev = guard.profile_rev;
    if streamer.try_submit_checkpoint(meta, player_state.as_ref()) {
        // 投递瞬间不推进 saved_profile_rev 与 last_pose；仅在确认成功回执后提交已保存状态。
        guard.pending_autosave = Some(PendingAutosave {
            expected_seq: completed_seq.wrapping_add(1),
            profile_rev: target_profile_rev,
            pose: cur_pose,
        });
        guard.autosave_timer.reset();
    }
}

fn sync_initial_world_offset(
    cam_state: Res<CameraState>,
    mut terrain_globals: Option<ResMut<TerrainGlobals>>,
) {
    if cam_state.anchor == ChunkCoord::default() {
        return;
    }
    if let Some(globals) = terrain_globals.as_deref_mut() {
        globals.set_world_offset(cam_state.anchor);
    }
}

pub(crate) fn format_io_save_error(context: &str, err: &std::io::Error) -> String {
    let msg = err.to_string();
    if msg.is_ascii() && !msg.chars().any(|c| c.is_ascii_control()) {
        format!("{context}: {msg}")
    } else {
        format!("{context}: {:?}", err.kind())
    }
}

pub(crate) fn build_updated_meta(
    storage: &WorldStorage,
    cam_state: &CameraState,
    player: &PlayerState,
    camera_tf: Option<&Transform>,
) -> WorldMeta {
    let prev_meta = storage.meta();
    let player_pos = camera_tf.map_or(prev_meta.player_pos, |tf| {
        cam_state.world_meters_f32(tf.translation)
    });
    WorldMeta {
        player_pos,
        player_yaw_pitch: [cam_state.yaw, cam_state.pitch],
        walk_mode: player.mode == MoveMode::Walk,
        ..prev_meta
    }
}

/// 将运行时 `simulation::PlayerProfile` 显式映射为持久化层 `storage::PersistedPlayerState`。
#[must_use]
pub(crate) fn profile_to_persisted(profile: &PlayerProfile) -> PersistedPlayerState {
    let play_mode = match profile.play_mode {
        PlayMode::Survival => PersistedPlayMode::Survival,
        PlayMode::Creative => PersistedPlayMode::Creative,
    };
    let instances = profile
        .inventory
        .instances()
        .iter()
        .map(|inst| PersistedItemInstance {
            instance_id: inst.instance_id,
            item_id: inst.item_id.clone(),
            count: inst.count,
            x: inst.x,
            y: inst.y,
            rotated: inst.rotated,
        })
        .collect();
    let entries = profile
        .dock
        .slots()
        .iter()
        .enumerate()
        .filter_map(|(slot, entry)| {
            let entry = entry.as_ref()?;
            let target = match &entry.target {
                DockTarget::ItemType { item_id } => PersistedDockTarget::ItemType {
                    item_id: item_id.clone(),
                },
                DockTarget::Instance {
                    instance_id,
                    item_id,
                } => PersistedDockTarget::Instance {
                    instance_id: *instance_id,
                    item_id: item_id.clone(),
                },
            };
            let shape = match entry.context.shape {
                PlacementShape::Single => PersistedPlacementShape::Single,
                PlacementShape::Wall => PersistedPlacementShape::Wall,
                PlacementShape::Slab => PersistedPlacementShape::Slab,
                PlacementShape::Sphere => PersistedPlacementShape::Sphere,
            };
            let natural_mode = match entry.context.natural_mode {
                NaturalPlacementMode::Standard => PersistedNaturalPlacementMode::Standard,
                NaturalPlacementMode::Adaptive => PersistedNaturalPlacementMode::Adaptive,
                NaturalPlacementMode::Flatten => PersistedNaturalPlacementMode::Flatten,
            };
            let sculpt_mode = match entry.sculpt.mode {
                SculptMode::Smooth => PersistedSculptMode::Smooth,
                SculptMode::Sharpen => PersistedSculptMode::Sharpen,
            };
            Some(PersistedDockEntry {
                slot: slot as u8,
                target,
                context: PersistedPlacementContext {
                    surface: entry.context.surface,
                    shape,
                    size: entry.context.effective_size(),
                    rotation: entry.context.rotation % 4,
                    natural_mode,
                },
                sculpt: PersistedSculptContext {
                    mode: sculpt_mode,
                    radius: entry.sculpt.effective_radius(simulation::MAX_SCULPT_RADIUS),
                    strength: entry.sculpt.strength_level(),
                },
            })
        })
        .collect();
    PersistedPlayerState {
        play_mode,
        inventory_width: profile.inventory.width(),
        inventory_height: profile.inventory.height(),
        next_instance_id: profile.inventory.next_instance_id().max(1),
        instances,
        dock: PersistedDockState {
            active_slot: profile
                .dock
                .active_slot()
                .min(profile.dock.slot_count().saturating_sub(1)) as u8,
            entries,
        },
    }
}

/// 将持久化层 `storage::PersistedPlayerState` 校验并还原为运行时 `simulation::PlayerProfile`。
pub(crate) fn persisted_to_profile(
    state: Option<&PersistedPlayerState>,
    content: &ContentRegistry,
) -> Result<PlayerProfile, String> {
    let Some(state) = state else {
        return Ok(PlayerProfile::default());
    };
    state
        .validate(io::ErrorKind::InvalidData)
        .map_err(|e| e.to_string())?;
    let play_mode = match state.play_mode {
        PersistedPlayMode::Survival => PlayMode::Survival,
        PersistedPlayMode::Creative => PlayMode::Creative,
    };
    let instances = state
        .instances
        .iter()
        .map(|inst| simulation::ItemInstance {
            instance_id: inst.instance_id,
            item_id: inst.item_id.clone(),
            count: inst.count,
            x: inst.x,
            y: inst.y,
            rotated: inst.rotated,
        })
        .collect();
    let inventory = SpatialInventory::from_parts(
        state.inventory_width,
        state.inventory_height,
        state.next_instance_id,
        instances,
        content,
    )?;
    let mut dock = simulation::QuickAccessBar::default();
    let _ = dock.select(usize::from(state.dock.active_slot));
    for entry in &state.dock.entries {
        let shape = match entry.context.shape {
            PersistedPlacementShape::Single => PlacementShape::Single,
            PersistedPlacementShape::Wall => PlacementShape::Wall,
            PersistedPlacementShape::Slab => PlacementShape::Slab,
            PersistedPlacementShape::Sphere => PlacementShape::Sphere,
        };
        let natural_mode = match entry.context.natural_mode {
            PersistedNaturalPlacementMode::Standard => NaturalPlacementMode::Standard,
            PersistedNaturalPlacementMode::Adaptive => NaturalPlacementMode::Adaptive,
            PersistedNaturalPlacementMode::Flatten => NaturalPlacementMode::Flatten,
        };
        let sculpt_mode = match entry.sculpt.mode {
            PersistedSculptMode::Smooth => SculptMode::Smooth,
            PersistedSculptMode::Sharpen => SculptMode::Sharpen,
        };
        let context = PlacementContext::new(
            entry.context.surface,
            shape,
            entry.context.size,
            entry.context.rotation,
        )
        .with_natural_mode(natural_mode);
        let sculpt = SculptContext::new(sculpt_mode, entry.sculpt.radius, entry.sculpt.strength);
        let slot = usize::from(entry.slot);
        match &entry.target {
            PersistedDockTarget::ItemType { item_id } => {
                let _ = dock.bind_type(slot, item_id.clone(), context);
            }
            PersistedDockTarget::Instance {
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
    Ok(PlayerProfile {
        play_mode,
        inventory,
        dock,
    })
}

/// Phase 1 of two-phase Save & Return / Save & Quit: atomically commit dirty terrain chunks,
/// `WorldMeta` (player pose/orientation/move mode), and `PlayerProfile` (play mode/inventory/dock)
/// inside a single `world.redb` ACID transaction while keeping `WorldStreamer` intact.
pub(crate) fn save_active_world(
    streamer: &mut WorldStreamer,
    cam_state: &CameraState,
    player: &PlayerState,
    camera_tf: Option<&Transform>,
    profile: Option<&PlayerProfile>,
) -> Result<(), String> {
    let Some(storage) = streamer.storage() else {
        return Ok(());
    };
    let updated_meta = build_updated_meta(storage, cam_state, player, camera_tf);
    let persisted = profile.map(profile_to_persisted);
    streamer
        .save_snapshot(updated_meta, persisted.as_ref())
        .map_err(|err| format_io_save_error("Failed to save world state", &err))
}

/// Phase 2 shutdown after Phase 1 atomic save succeeded: take and shut down `WorldStreamer`,
/// optionally marking [`PersistExitGuard`] as flushed so `OnAppExitSystems` does not double-save.
pub(crate) fn shutdown_saved_streamer(
    streamer_host: &mut StreamerHost,
    guard: Option<&mut PersistExitGuard>,
) -> Option<String> {
    if let Some(guard) = guard {
        guard.mark_flushed();
    }
    streamer_host.take_and_reset_channel().and_then(|streamer| {
        streamer
            .shutdown()
            .err()
            .map(|e| format_io_save_error("Failed to flush and close world storage", &e))
    })
}

/// Discard active world session without saving pending dirty state, shutting down `WorldStreamer`
/// and optionally marking [`PersistExitGuard`] as flushed when exiting the application.
pub(crate) fn discard_active_streamer(
    streamer_host: &mut StreamerHost,
    guard: Option<&mut PersistExitGuard>,
) {
    if let Some(guard) = guard {
        guard.mark_flushed();
    }
    if let Some(streamer) = streamer_host.take_and_reset_channel() {
        streamer.shutdown_discard();
    }
}

pub(crate) fn save_and_shutdown_streamer(
    mut streamer: WorldStreamer,
    cam_state: &CameraState,
    player: &PlayerState,
    camera_tf: Option<&Transform>,
    profile: Option<&PlayerProfile>,
) -> Result<(), String> {
    let commit_res = if let Some(storage) = streamer.storage() {
        let updated_meta = build_updated_meta(storage, cam_state, player, camera_tf);
        let persisted = profile.map(profile_to_persisted);
        streamer
            .save_snapshot(updated_meta, persisted.as_ref())
            .map_err(|err| format_io_save_error("Failed to save world state", &err))
    } else {
        Ok(())
    };
    let shutdown_res = match &commit_res {
        Ok(()) => streamer
            .shutdown()
            .map_err(|err| format_io_save_error("Failed to flush and close world storage", &err)),
        Err(_) => {
            streamer.shutdown_discard();
            Ok(())
        }
    };
    match (commit_res, shutdown_res) {
        (Err(e), _) | (Ok(()), Err(e)) => Err(e),
        (Ok(()), Ok(())) => Ok(()),
    }
}

fn flush_and_save_on_exit(
    mut exits: MessageReader<AppExit>,
    cam_state: Res<CameraState>,
    player: Res<PlayerState>,
    inventory: Option<Res<PlayerInventory>>,
    camera: Query<&Transform, With<FlyCamera>>,
    mut streamer_host: NonSendMut<StreamerHost>,
    mut guard: ResMut<PersistExitGuard>,
) {
    if guard.flushed || exits.read().next().is_none() {
        return;
    }
    guard.flushed = true;
    let Some(streamer) = streamer_host.take_and_reset_channel() else {
        return;
    };
    if let Err(err) = save_and_shutdown_streamer(
        streamer,
        &cam_state,
        &player,
        camera.single().ok(),
        inventory.as_deref().map(|i| &i.profile),
    ) {
        eprintln!("verdantor: {err}");
    }
}

#[cfg(test)]
mod tests {
    use voxel::LocalPos;
    use world::{StreamerConfig, TerrainConfig, terrain_generator_from_registry};

    use renderer::mesh_pack::CHUNK_SIZE_METERS;

    use super::*;

    #[test]
    fn temp_world_dir_auto_cleans_on_drop() {
        let path = {
            let guard = TempWorldDir::prepare().expect("应能创建唯一临时目录");
            assert!(guard.path().exists());
            guard.path().to_path_buf()
        };
        assert!(!path.exists(), "临时目录必须在 Drop 后自动清理");
    }

    #[test]
    fn distant_saved_pose_computes_local_anchor_and_roundtrips_meta() {
        let dir = TempWorldDir::prepare().expect("temp dir");
        let base_reg = ContentRegistry::builtin_core();
        let custom_meta = {
            let (storage, initial_meta, _) =
                create_world_storage(dir.path(), TerrainConfig::default().seed, base_reg)
                    .expect("create");
            let updated = WorldMeta {
                seed: 0xDEAD_BEEF_CAFE_0001,
                player_pos: [2408.5, 42.25, -1812.75],
                player_yaw_pitch: [1.12, -0.34],
                walk_mode: true,
                display_name: "我的世界 CON 1!".to_owned(),
                ..initial_meta
            };
            storage.save_meta(updated.clone()).expect("save meta");
            storage.flush_and_shutdown().expect("shutdown");
            updated
        };

        let (reopened, restored, _) = open_world_storage(dir.path(), base_reg).expect("reopen");
        assert_eq!(restored, custom_meta);
        let cam = CameraState::from_pose(
            true,
            restored.player_pos,
            restored.player_yaw_pitch[0],
            restored.player_yaw_pitch[1],
        );
        assert_ne!(cam.anchor, ChunkCoord::default());
        let local = cam.local_from_world(restored.player_pos);
        assert!(local.abs().max_element() < CHUNK_SIZE_METERS + 1e-4);
        reopened.flush_and_shutdown().expect("shutdown");
    }

    #[test]
    fn reordered_and_extended_blocks_preserve_saved_world_ids_without_corruption() {
        let pack_dir = TempWorldDir::prepare().expect("pack temp dir");
        let world_dir = TempWorldDir::prepare().expect("world temp dir");

        let pack_toml = include_str!("../../../packs/core/pack.toml");
        let mats_toml = include_str!("../../../packs/core/materials.toml");
        fs::write(pack_dir.path().join("pack.toml"), pack_toml).unwrap();
        fs::write(pack_dir.path().join("materials.toml"), mats_toml).unwrap();

        let (brick_vox, wood_vox) = {
            let reg_v1 = ContentRegistry::load_from_dir(pack_dir.path()).expect("load v1");
            let (storage, meta, bound_v1) =
                create_world_storage(world_dir.path(), TerrainConfig::default().seed, &reg_v1)
                    .expect("create v1 world");
            let brick_id = bound_v1.block_id_by_name("core:brick").unwrap();
            let wood_id = bound_v1.block_id_by_name("core:wood").unwrap();
            assert_eq!(brick_id, BlockId(5));
            assert_eq!(wood_id, BlockId(7));

            let generator = terrain_generator_from_registry(
                TerrainConfig {
                    seed: meta.seed,
                    ..TerrainConfig::default()
                },
                &bound_v1,
            )
            .unwrap();
            let mut streamer = WorldStreamer::with_storage(
                generator,
                StreamerConfig {
                    max_lod: 0,
                    ..StreamerConfig::default()
                },
                Arc::clone(&storage),
            );
            streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
            let mut ev = Vec::new();
            streamer.wait_until_idle(&mut ev);

            let hit = streamer
                .collider()
                .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
                .expect("初始地表命中");
            let brick_vox = hit.place_voxel;
            let wood_vox = [brick_vox[0] + 1, brick_vox[1], brick_vox[2]];
            assert_eq!(streamer.edit_block(brick_vox, brick_id).modified_voxels, 1);
            assert_eq!(streamer.edit_block(wood_vox, wood_id).modified_voxels, 1);
            streamer.shutdown_storage().expect("flush v1");
            (brick_vox, wood_vox)
        };

        // 倒置 materials.toml 中硬方块声明顺序，并追加 core:copper。
        let reordered_materials_toml = r#"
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

[[materials]]
id = "core:copper"
display_name = "Copper"
forms = ["block"]
hardness = 2.5
base_color = [0.76, 0.42, 0.22]
roughness = 0.45
uv_scale = 1.0
"#;
        fs::write(
            pack_dir.path().join("materials.toml"),
            reordered_materials_toml,
        )
        .unwrap();

        let reg_v2 = ContentRegistry::load_from_dir(pack_dir.path()).expect("load v2");
        assert_eq!(reg_v2.block_id_by_name("core:rock"), Some(BlockId(1)));
        assert_eq!(reg_v2.block_id_by_name("core:wood"), Some(BlockId(2)));
        assert_eq!(reg_v2.block_id_by_name("core:brick"), Some(BlockId(4)));
        assert_eq!(reg_v2.block_id_by_name("core:copper"), Some(BlockId(5)));

        let base_blocks = ContentRegistry::builtin_core().placeable_blocks().len();
        let copper_id = BlockId((base_blocks + 1) as u16);
        let (storage2, meta2, bound_v2) =
            open_world_storage(world_dir.path(), &reg_v2).expect("reopen v2 world");
        // 绑定世界调色板后：1..=base_blocks 保持原槽位，新增 copper 占空闲槽位 base_blocks + 1。
        assert_eq!(bound_v2.block_id_by_name("core:rock"), Some(BlockId(3)));
        assert_eq!(bound_v2.block_id_by_name("core:brick"), Some(BlockId(5)));
        assert_eq!(bound_v2.block_id_by_name("core:stone"), Some(BlockId(6)));
        assert_eq!(bound_v2.block_id_by_name("core:wood"), Some(BlockId(7)));
        assert_eq!(bound_v2.block_id_by_name("core:copper"), Some(copper_id));
        assert_eq!(bound_v2.block(BlockId(3)).unwrap().id, "core:rock");
        assert_eq!(bound_v2.block(BlockId(5)).unwrap().id, "core:brick");
        assert_eq!(bound_v2.block(BlockId(7)).unwrap().id, "core:wood");
        assert_eq!(bound_v2.block(copper_id).unwrap().id, "core:copper");

        let gen2 = terrain_generator_from_registry(
            TerrainConfig {
                seed: meta2.seed,
                ..TerrainConfig::default()
            },
            &bound_v2,
        )
        .unwrap();
        let mut streamer2 = WorldStreamer::with_storage(
            gen2,
            StreamerConfig {
                max_lod: 0,
                ..StreamerConfig::default()
            },
            storage2,
        );
        streamer2.update_focus(ChunkCoord::new(0, 0, 0), 1);
        let mut ev2 = Vec::new();
        streamer2.wait_until_idle(&mut ev2);

        let b_cc = ChunkCoord::from_world_voxel(brick_vox[0], brick_vox[1], brick_vox[2]);
        let b_lp = LocalPos::from_world_voxel(brick_vox[0], brick_vox[1], brick_vox[2]);
        let w_cc = ChunkCoord::from_world_voxel(wood_vox[0], wood_vox[1], wood_vox[2]);
        let w_lp = LocalPos::from_world_voxel(wood_vox[0], wood_vox[1], wood_vox[2]);
        let loaded_brick_id = streamer2.chunk(b_cc).unwrap().get(b_lp.index()).block;
        let loaded_wood_id = streamer2.chunk(w_cc).unwrap().get(w_lp.index()).block;
        assert_eq!(loaded_brick_id, BlockId(5));
        assert_eq!(loaded_wood_id, BlockId(7));
        assert_eq!(bound_v2.block(loaded_brick_id).unwrap().id, "core:brick");
        assert_eq!(bound_v2.block(loaded_wood_id).unwrap().id, "core:wood");

        // 再建新增的 copper 并校验重启后依旧精确恢复。
        let copper_vox = [brick_vox[0], brick_vox[1] + 1, brick_vox[2]];
        let copper_out = streamer2.edit_block(copper_vox, copper_id);
        assert_eq!(copper_out.modified_voxels, 1);
        let mut copper_ev = Vec::new();
        streamer2.poll(&mut copper_ev);
        assert!(copper_ev.iter().any(|ev| {
            match ev {
                world::WorldEvent::MeshReady { geometry, .. } => geometry
                    .vertices
                    .iter()
                    .any(|v| mesher::decode_block_material(v.materials[0]) == Some(copper_id)),
                world::WorldEvent::MeshSwap(b) => b.install.iter().any(|(_, g)| {
                    g.vertices
                        .iter()
                        .any(|v| mesher::decode_block_material(v.materials[0]) == Some(copper_id))
                }),
                _ => false,
            }
        }));
        streamer2.shutdown_storage().expect("flush v2");

        let (storage3, meta3, bound_v3) =
            open_world_storage(world_dir.path(), &reg_v2).expect("reopen v3");
        assert_eq!(meta3.block_palette.len(), base_blocks + 1);
        assert_eq!(meta3.block_palette[2], (3, "core:rock".to_owned()));
        assert_eq!(meta3.block_palette[4], (5, "core:brick".to_owned()));
        assert_eq!(meta3.block_palette[6], (7, "core:wood".to_owned()));
        assert_eq!(
            meta3.block_palette.last(),
            Some(&(copper_id.0, "core:copper".to_owned()))
        );
        let c_cc = ChunkCoord::from_world_voxel(copper_vox[0], copper_vox[1], copper_vox[2]);
        let c_lp = LocalPos::from_world_voxel(copper_vox[0], copper_vox[1], copper_vox[2]);
        let reloaded_copper = storage3.load_chunk(c_cc).unwrap().unwrap();
        assert_eq!(reloaded_copper.get(c_lp.index()).block, copper_id);
        assert_eq!(bound_v3.block(copper_id).unwrap().id, "core:copper");
        storage3.flush_and_shutdown().unwrap();
    }

    #[test]
    fn save_active_world_preserves_streamer_on_write_failure_and_recovers_on_retry() {
        use simulation::{PlacementContext, PlacementShape, PlayMode};
        use world::MaterialForm;

        let world_dir = TempWorldDir::prepare().expect("temp world dir");
        let base_reg = ContentRegistry::builtin_core();
        let brick = base_reg.block_id_by_name("core:brick").unwrap();
        let (storage, meta, bound) =
            create_world_storage(world_dir.path(), TerrainConfig::default().seed, base_reg)
                .expect("create");
        let generator = terrain_generator_from_registry(
            TerrainConfig {
                seed: meta.seed,
                ..TerrainConfig::default()
            },
            &bound,
        )
        .unwrap();
        let mut streamer = WorldStreamer::with_storage(
            generator,
            StreamerConfig {
                max_lod: 0,
                ..StreamerConfig::default()
            },
            storage,
        );
        streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        let edited_vox = [2, 20, 2];
        assert_eq!(streamer.edit_block(edited_vox, brick).modified_voxels, 1);

        let mut cam_state = CameraState::new(true);
        cam_state.yaw = 0.91;
        cam_state.pitch = -0.22;
        let cam_tf = Transform::from_xyz(12.5, 22.0, -4.5);
        let player = PlayerState {
            mode: MoveMode::Walk,
            ..default()
        };
        let mut profile = PlayerProfile {
            play_mode: PlayMode::Creative,
            ..PlayerProfile::default()
        };
        assert_eq!(profile.inventory.add_item("core:brick", 3, &bound), 0);
        assert!(profile.dock.bind_type(
            2,
            "core:brick",
            PlacementContext::new(MaterialForm::Block, PlacementShape::Wall, 2, 1),
        ));
        assert!(profile.dock.select(2));

        // Inject a pre-commit failure via non-finite yaw so WorldMeta::encode fails before redb commit.
        cam_state.yaw = f32::NAN;

        let err = save_active_world(
            &mut streamer,
            &cam_state,
            &player,
            Some(&cam_tf),
            Some(&profile),
        )
        .expect_err("non-finite meta must cause save_active_world to fail");
        assert!(
            err.contains("Failed to save world state"),
            "unexpected error message: {err}"
        );

        // Streamer remains alive and still holds the in-memory edit.
        let cc = ChunkCoord::from_world_voxel(edited_vox[0], edited_vox[1], edited_vox[2]);
        let lp = LocalPos::from_world_voxel(edited_vox[0], edited_vox[1], edited_vox[2]);
        assert_eq!(streamer.chunk(cc).unwrap().get(lp.index()).block, brick);

        // Restore valid yaw and retry save.
        cam_state.yaw = 0.91;
        save_active_world(
            &mut streamer,
            &cam_state,
            &player,
            Some(&cam_tf),
            Some(&profile),
        )
        .expect("retry save_active_world must succeed");
        streamer.shutdown().expect("shutdown streamer");

        assert!(
            !world_dir.path().join("player.toml").exists(),
            "world.redb single-file persistence must never create player.toml"
        );

        // Reopen storage and verify chunks, world_meta, and player_state persisted atomically in world.redb.
        let (reopened, saved_meta, bound_reopen) =
            open_world_storage(world_dir.path(), base_reg).expect("reopen");
        assert_eq!(saved_meta.player_pos, [12.5, 22.0, -4.5]);
        assert_eq!(saved_meta.player_yaw_pitch, [0.91, -0.22]);
        assert!(saved_meta.walk_mode);
        let loaded_chunk = reopened.load_chunk(cc).unwrap().unwrap();
        assert_eq!(loaded_chunk.get(lp.index()).block, brick);
        let saved_profile = persisted_to_profile(
            reopened.load_player_state().expect("load profile").as_ref(),
            &bound_reopen,
        )
        .expect("load profile from world.redb");
        assert_eq!(saved_profile, profile);
        reopened.flush_and_shutdown().expect("shutdown reopened");
    }

    #[test]
    fn save_and_shutdown_streamer_rolls_back_chunks_meta_and_profile_atomically_on_failure() {
        use simulation::PlayMode;

        let world_dir = TempWorldDir::prepare().expect("temp world dir");
        let base_reg = ContentRegistry::builtin_core();
        let brick = base_reg.block_id_by_name("core:brick").unwrap();
        let (storage, initial_meta, bound) =
            create_world_storage(world_dir.path(), TerrainConfig::default().seed, base_reg)
                .expect("create");
        let generator = terrain_generator_from_registry(
            TerrainConfig {
                seed: initial_meta.seed,
                ..TerrainConfig::default()
            },
            &bound,
        )
        .unwrap();
        let mut streamer = WorldStreamer::with_storage(
            generator,
            StreamerConfig {
                max_lod: 0,
                ..StreamerConfig::default()
            },
            storage,
        );
        streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        let mut cam_state = CameraState::new(true);
        cam_state.yaw = 1.45;
        cam_state.pitch = -0.35;
        let cam_tf = Transform::from_xyz(33.0, 25.0, -14.0);
        let player = PlayerState {
            mode: MoveMode::Walk,
            ..default()
        };
        let mut profile = PlayerProfile {
            play_mode: PlayMode::Creative,
            ..PlayerProfile::default()
        };
        assert_eq!(profile.inventory.add_item("core:brick", 2, &bound), 0);

        let edited_vox = [2, 20, 2];
        let edited_chunk = ChunkCoord::new(0, 0, 0);
        let storage_ref = Arc::clone(streamer.storage().expect("storage attached"));
        let updated_meta = build_updated_meta(&storage_ref, &cam_state, &player, Some(&cam_tf));
        assert_eq!(streamer.edit_block(edited_vox, brick).modified_voxels, 1);
        assert_eq!(streamer.pending_dirty_chunks(), 1);
        assert_eq!(storage_ref.saved_chunk_count(), 0);

        // Inject pre-commit failure via non-finite yaw so commit is rolled back before redb write.
        let mut bad_cam_state = CameraState::new(true);
        bad_cam_state.yaw = f32::NAN;
        bad_cam_state.pitch = cam_state.pitch;
        bad_cam_state.anchor = cam_state.anchor;
        let err = save_and_shutdown_streamer(
            streamer,
            &bad_cam_state,
            &player,
            Some(&cam_tf),
            Some(&profile),
        )
        .expect_err("non-finite meta must roll back atomic save and report error");
        assert!(
            err.contains("Failed to save world state"),
            "unexpected error: {err}"
        );

        assert!(!world_dir.path().join("player.toml").exists());

        let (reopened, restored_meta, bound_reopen) =
            open_world_storage(world_dir.path(), base_reg).expect("reopen after failed exit");
        let lp = LocalPos::from_world_voxel(edited_vox[0], edited_vox[1], edited_vox[2]);
        assert_eq!(reopened.saved_chunk_count(), 0);
        assert!(reopened.load_chunk(edited_chunk).unwrap().is_none());
        assert_eq!(restored_meta, initial_meta);
        assert_eq!(
            persisted_to_profile(
                reopened.load_player_state().unwrap().as_ref(),
                &bound_reopen
            )
            .unwrap(),
            PlayerProfile::default()
        );

        let retry_gen = terrain_generator_from_registry(
            TerrainConfig {
                seed: restored_meta.seed,
                ..TerrainConfig::default()
            },
            &bound_reopen,
        )
        .unwrap();
        let mut retry_streamer = WorldStreamer::with_storage(
            retry_gen,
            StreamerConfig {
                max_lod: 0,
                ..StreamerConfig::default()
            },
            reopened,
        );
        retry_streamer.update_focus(edited_chunk, 1);
        ev.clear();
        retry_streamer.wait_until_idle(&mut ev);
        assert_eq!(
            retry_streamer.edit_block(edited_vox, brick).modified_voxels,
            1
        );
        save_and_shutdown_streamer(
            retry_streamer,
            &cam_state,
            &player,
            Some(&cam_tf),
            Some(&profile),
        )
        .expect("retry save_and_shutdown after removing barrier must succeed");

        let (verified, verified_meta, bound_verified) =
            open_world_storage(world_dir.path(), base_reg).expect("reopen after retry save");
        let verified_chunk = verified
            .load_chunk(edited_chunk)
            .expect("load chunk after retry")
            .expect("edited chunk must persist after retry");
        assert_eq!(verified_chunk.get(lp.index()).block, brick);
        assert_eq!(verified_meta.player_pos, updated_meta.player_pos);
        assert_eq!(verified_meta.walk_mode, updated_meta.walk_mode);
        assert_eq!(
            persisted_to_profile(
                verified
                    .load_player_state()
                    .expect("profile after retry")
                    .as_ref(),
                &bound_verified
            )
            .expect("profile after retry"),
            profile
        );
        verified.flush_and_shutdown().expect("shutdown verified");
    }

    #[test]
    fn autosave_advances_profile_and_pose_only_after_checkpoint_succeeds() {
        let world_dir = TempWorldDir::prepare().expect("temp world dir");
        let base_reg = ContentRegistry::builtin_core();
        let (storage, initial_meta, bound) =
            create_world_storage(world_dir.path(), TerrainConfig::default().seed, base_reg)
                .expect("create");
        let generator = terrain_generator_from_registry(
            TerrainConfig {
                seed: initial_meta.seed,
                ..TerrainConfig::default()
            },
            &bound,
        )
        .unwrap();
        let streamer = WorldStreamer::with_storage(
            generator,
            StreamerConfig {
                max_lod: 0,
                ..StreamerConfig::default()
            },
            Arc::clone(&storage),
        );

        let mut app = App::new();
        app.insert_resource(Time::<()>::default());
        app.insert_resource(PersistExitGuard::default());
        let mut cam_state = CameraState::new(true);
        cam_state.yaw = 0.25;
        cam_state.pitch = -0.1;
        app.insert_resource(cam_state);
        app.insert_resource(PlayerState::default());
        let mut inv = PlayerInventory::default();
        assert_eq!(inv.profile.inventory.add_item("core:brick", 2, &bound), 0);
        app.insert_resource(inv);
        let cam_entity = app
            .world_mut()
            .spawn((FlyCamera, Transform::from_xyz(4.0, 20.0, 4.0)))
            .id();
        app.insert_non_send(StreamerHost::from_streamer(streamer));
        app.add_systems(Update, autosave_world_checkpoint);

        // 1. 首次自动保存失败（非有限位置）：投递瞬间与失败回执后均不得清零脏位或推进 last_pose。
        app.world_mut()
            .get_mut::<Transform>(cam_entity)
            .unwrap()
            .translation
            .y = f32::NAN;
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_secs_f32(
                AUTOSAVE_INTERVAL_SECS + 0.1,
            ));
        app.update();
        {
            let guard = app.world().resource::<PersistExitGuard>();
            assert!(guard.pending_autosave.is_some());
            assert!(guard.has_dirty_profile(), "投递瞬间不得提前清除背包脏状态");
            assert!(guard.last_pose.is_none(), "投递瞬间不得提前推进位姿快照");
        }
        while app
            .world()
            .non_send::<StreamerHost>()
            .streamer
            .as_ref()
            .unwrap()
            .storage()
            .unwrap()
            .has_in_flight_checkpoint()
        {
            std::thread::yield_now();
            app.world_mut()
                .non_send_mut::<StreamerHost>()
                .streamer
                .as_mut()
                .unwrap()
                .poll_checkpoint();
        }
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_secs_f32(0.1));
        app.update();
        {
            let guard = app.world().resource::<PersistExitGuard>();
            assert!(guard.pending_autosave.is_none());
            assert!(
                guard.has_dirty_profile(),
                "后台失败后必须保留背包脏状态以便重试"
            );
            assert!(guard.last_pose.is_none(), "后台失败后不得推进位姿快照");
        }

        // 2. 恢复有效位姿并到达下一次自动保存周期：重试提交，仅在成功回执后推进状态并停止重复提交。
        let saved_tf = Transform::from_xyz(4.0, 20.0, 4.0);
        *app.world_mut().get_mut::<Transform>(cam_entity).unwrap() = saved_tf;
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_secs_f32(
                AUTOSAVE_INTERVAL_SECS + 0.1,
            ));
        app.update();
        assert!(
            app.world()
                .resource::<PersistExitGuard>()
                .has_dirty_profile(),
            "重试投递瞬间仍不得提前清除脏状态"
        );
        while app
            .world()
            .resource::<PersistExitGuard>()
            .pending_autosave
            .is_some()
        {
            std::thread::yield_now();
            app.world_mut()
                .resource_mut::<Time>()
                .advance_by(std::time::Duration::from_secs_f32(0.05));
            app.update();
        }
        let seq_after_success = app
            .world()
            .non_send::<StreamerHost>()
            .streamer
            .as_ref()
            .unwrap()
            .last_checkpoint_outcome()
            .0;
        {
            let guard = app.world().resource::<PersistExitGuard>();
            assert!(
                !guard.has_dirty_profile(),
                "确认成功回执后必须推进背包已保存修订"
            );
            assert_eq!(
                guard.last_pose,
                Some(([4.0, 20.0, 4.0], [0.25, -0.1], false))
            );
        }

        // 3. 无新改动再过一个周期：不得重复发起检查点。
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_secs_f32(
                AUTOSAVE_INTERVAL_SECS + 0.1,
            ));
        app.update();
        assert!(
            app.world()
                .resource::<PersistExitGuard>()
                .pending_autosave
                .is_none()
        );
        assert_eq!(
            app.world()
                .non_send::<StreamerHost>()
                .streamer
                .as_ref()
                .unwrap()
                .last_checkpoint_outcome()
                .0,
            seq_after_success
        );

        let streamer = app
            .world_mut()
            .non_send_mut::<StreamerHost>()
            .streamer
            .take()
            .unwrap();
        streamer.shutdown().unwrap();
        let (reopened, reopened_meta, bound_reopen) =
            open_world_storage(world_dir.path(), base_reg).unwrap();
        assert_eq!(reopened_meta.player_pos, [4.0, 20.0, 4.0]);
        assert_eq!(
            persisted_to_profile(
                reopened.load_player_state().unwrap().as_ref(),
                &bound_reopen
            )
            .unwrap()
            .inventory
            .instances()[0]
                .count,
            2
        );
        reopened.flush_and_shutdown().unwrap();
    }

    #[test]
    fn open_world_storage_rejects_corrupted_redb_legacy_log_and_missing_redb_without_truncating() {
        let base_reg = ContentRegistry::builtin_core();

        // 1. 损坏的 world.redb 必须报错且原文件字节保持不变。
        let corrupt_dir = TempWorldDir::prepare().expect("temp corrupt dir");
        {
            let (storage, _, _) =
                create_world_storage(corrupt_dir.path(), TerrainConfig::default().seed, base_reg)
                    .expect("create");
            storage.flush_and_shutdown().expect("shutdown");
        }
        let redb_path = corrupt_dir.path().join("world.redb");
        let mut bytes = fs::read(&redb_path).unwrap();
        bytes[0] ^= 0xFF;
        bytes[16] ^= 0xFF;
        fs::write(&redb_path, &bytes).unwrap();
        let corrupt_err = open_world_storage(corrupt_dir.path(), base_reg)
            .err()
            .expect("corrupted world.redb must fail open_world_storage");
        assert!(
            corrupt_err.confirmed_db_fault.is_some(),
            "corrupted non-empty world.redb must report confirmed_db_fault: {corrupt_err:?}"
        );
        assert_eq!(fs::read(&redb_path).unwrap(), bytes);

        // 1b. 完整库头下仅截去末尾 1 字节：真实打开路径必须直接返回 confirmed_db_fault。
        let tail_trunc_dir = TempWorldDir::prepare().expect("temp tail trunc dir");
        {
            let (storage, _, _) = create_world_storage(
                tail_trunc_dir.path(),
                TerrainConfig::default().seed,
                base_reg,
            )
            .expect("create");
            storage.flush_and_shutdown().expect("shutdown");
        }
        let tail_redb = tail_trunc_dir.path().join("world.redb");
        let mut tail_bytes = fs::read(&tail_redb).unwrap();
        tail_bytes.pop();
        fs::write(&tail_redb, &tail_bytes).unwrap();
        let tail_err = open_world_storage(tail_trunc_dir.path(), base_reg)
            .err()
            .expect("1-byte tail truncated world.redb must fail open_world_storage");
        assert!(
            tail_err.confirmed_db_fault.is_some(),
            "1-byte tail truncated world.redb must report confirmed_db_fault: {tail_err:?}"
        );

        // 2. 完整 world.meta + 遗留 player.toml 但缺失 world.redb：必须判为 Faulted、拒开报错、且绝不新建空 world.redb。
        let missing_dir = TempWorldDir::prepare().expect("temp missing redb dir");
        let missing_world = storage::create_world_dir(
            missing_dir.path(),
            "missing-redb",
            88,
            base_reg.natural_palette(),
            base_reg.block_palette(),
            None,
        )
        .unwrap();
        fs::write(
            missing_world.join("player.toml"),
            b"play_mode = \"survival\"\n",
        )
        .unwrap();
        let meta_before = fs::read(missing_world.join("world.meta")).unwrap();
        let player_before = fs::read(missing_world.join("player.toml")).unwrap();
        fs::remove_file(missing_world.join("world.redb")).unwrap();

        let listed = storage::list_worlds(missing_dir.path());
        assert_eq!(listed.len(), 1);
        assert!(!listed[0].is_healthy());
        assert_eq!(listed[0].fault_reason(), Some("Missing world.redb"));

        let err = open_world_storage(&missing_world, base_reg)
            .err()
            .expect("open_world_storage must reject missing world.redb");
        assert!(
            err.message.contains("world.redb"),
            "error must clearly mention missing world.redb: {err:?}"
        );
        assert!(err.confirmed_db_fault.is_none());
        assert!(
            !missing_world.join("world.redb").exists(),
            "open_world_storage 拒开后绝不可在磁盘创建新的 world.redb"
        );
        assert_eq!(
            fs::read(missing_world.join("world.meta")).unwrap(),
            meta_before
        );
        assert_eq!(
            fs::read(missing_world.join("player.toml")).unwrap(),
            player_before
        );
    }
}
