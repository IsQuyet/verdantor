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
use content::ContentRegistry;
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
use voxel::ChunkCoord;
use world::VoxelWorld;

use crate::app::runtime::WorldRuntime;
use crate::camera::ClientStep;
use crate::interaction::player::{MoveMode, PlayerState};
use crate::ui::inventory::PlayerInventory;
use crate::ui::menu::PauseSaveError;
use renderer::camera::{CameraState, FlyCamera};
use renderer::material::TerrainGlobals;
use renderer::world_sync::{ActiveVoxelWorld, VisualHost};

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
    mut voxel_world: NonSendMut<ActiveVoxelWorld>,
    mut runtime: ResMut<WorldRuntime>,
    mut guard: ResMut<PersistExitGuard>,
) {
    let Some(vworld) = voxel_world.0.as_mut() else {
        guard.reset_tracking(None);
        return;
    };
    runtime.poll_checkpoint(Some(vworld));
    let Some(storage_ptr) = runtime.storage().map(|s| Arc::as_ptr(s) as usize) else {
        guard.reset_tracking(None);
        return;
    };
    if guard.last_storage_ptr != Some(storage_ptr) {
        guard.reset_tracking(Some(storage_ptr));
    }

    let (completed_seq, completed_ok) = runtime.last_checkpoint_outcome();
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

    if runtime.is_storage_fatal() {
        guard.pending_autosave = None;
        guard.saved_profile_rev = guard.profile_rev;
        return;
    }

    if let Some(inv) = ctx.inventory.as_ref()
        && inv.is_changed()
    {
        guard.profile_rev = guard.profile_rev.wrapping_add(1);
    }

    if ctx.save_error.as_deref().is_some_and(|e| e.0.is_some()) {
        return;
    }

    let dirty_chunks = vworld.pending_dirty_chunks();
    let camera_tf = ctx.camera.single().ok();
    let updated_meta = runtime
        .storage()
        .zip(ctx.cam_state.as_deref())
        .zip(ctx.player.as_deref())
        .map(|((storage, cs), pl)| build_updated_meta(storage, cs, pl, camera_tf));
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

    let Some(storage_meta) = runtime.storage().map(|s| s.meta()) else {
        return;
    };
    let meta = updated_meta.unwrap_or(storage_meta);
    let player_state = ctx
        .inventory
        .as_deref()
        .map(|inv| profile_to_persisted(&inv.profile));
    let target_profile_rev = guard.profile_rev;
    if runtime.try_submit_checkpoint(vworld, meta, player_state.as_ref()) {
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

/// 两段式退出/切档的第一阶段：单笔 ACID 提交脏块、`WorldMeta` 与 `PlayerProfile`，失败时保留内存现场。
pub(crate) fn save_active_world(
    runtime: &mut WorldRuntime,
    voxel_world: &mut VoxelWorld,
    cam_state: &CameraState,
    player: &PlayerState,
    camera_tf: Option<&Transform>,
    profile: Option<&PlayerProfile>,
) -> Result<(), String> {
    let Some(storage) = runtime.storage().cloned() else {
        return Ok(());
    };
    let updated_meta = build_updated_meta(&storage, cam_state, player, camera_tf);
    let persisted = profile.map(profile_to_persisted);
    runtime
        .save_snapshot_blocking(voxel_world, updated_meta, persisted.as_ref())
        .map_err(|err| format_io_save_error("Failed to save world state", &err))
}

/// 两段式退出/切档的第二阶段：在第一阶段提交成功后关闭视觉线程与存储句柄。
pub(crate) fn shutdown_saved_world(
    runtime: &mut WorldRuntime,
    voxel_world_slot: &mut ActiveVoxelWorld,
    visual_host: &mut VisualHost,
    guard: Option<&mut PersistExitGuard>,
) -> Option<String> {
    if let Some(guard) = guard {
        guard.mark_flushed();
    }
    runtime.shutdown_saved(voxel_world_slot, visual_host)
}

/// 显式放弃当前未保存修改并关闭活跃会话。
pub(crate) fn discard_active_world(
    runtime: &mut WorldRuntime,
    voxel_world_slot: &mut ActiveVoxelWorld,
    visual_host: &mut VisualHost,
    guard: Option<&mut PersistExitGuard>,
) {
    if let Some(guard) = guard {
        guard.mark_flushed();
    }
    runtime.shutdown_discard(voxel_world_slot, visual_host);
}

pub(crate) fn save_and_shutdown_world(
    runtime: &mut WorldRuntime,
    voxel_world_slot: &mut ActiveVoxelWorld,
    visual_host: &mut VisualHost,
    cam_state: &CameraState,
    player: &PlayerState,
    camera_tf: Option<&Transform>,
    profile: Option<&PlayerProfile>,
) -> Result<(), String> {
    let commit_res = if let Some(vworld) = voxel_world_slot.0.as_mut() {
        save_active_world(runtime, vworld, cam_state, player, camera_tf, profile)
    } else {
        Ok(())
    };
    if let Err(err) = commit_res {
        // 保存失败时显式保留错误日志并拒绝静默刷写，由调用方决定保留会话或终止退出。
        error!("verdantor: save_and_shutdown_world failed: {err}");
        return Err(err);
    }
    if let Some(err) = runtime.shutdown_saved(voxel_world_slot, visual_host) {
        error!("verdantor: shutdown_saved failed: {err}");
        return Err(err);
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "退出落盘系统同时访问退出消息、玩家位姿、世界运行时与视觉宿主"
)]
fn flush_and_save_on_exit(
    mut exits: MessageReader<AppExit>,
    cam_state: Res<CameraState>,
    player: Res<PlayerState>,
    inventory: Option<Res<PlayerInventory>>,
    camera: Query<&Transform, With<FlyCamera>>,
    mut runtime: ResMut<WorldRuntime>,
    mut voxel_world_slot: NonSendMut<ActiveVoxelWorld>,
    mut visual_host: NonSendMut<VisualHost>,
    mut guard: ResMut<PersistExitGuard>,
) {
    if guard.flushed || exits.read().next().is_none() {
        return;
    }
    guard.flushed = true;
    if voxel_world_slot.0.is_none() && runtime.storage().is_none() {
        return;
    }
    if let Err(err) = save_and_shutdown_world(
        &mut runtime,
        &mut voxel_world_slot,
        &mut visual_host,
        &cam_state,
        &player,
        camera.single().ok(),
        inventory.as_deref().map(|i| &i.profile),
    ) {
        eprintln!("verdantor: exit save failed, unsaved changes were not flushed: {err}");
        runtime.shutdown_discard(&mut voxel_world_slot, &mut visual_host);
    }
}

#[cfg(test)]
mod tests {
    use worldgen::TerrainConfig;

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

    #[test]
    fn save_and_shutdown_failure_preserves_session_and_recovers_on_retry() {
        let dir = TempWorldDir::prepare().expect("temp dir");
        let base_reg = ContentRegistry::builtin_core();
        let seed = TerrainConfig::default().seed;
        let (storage, _, _) = create_world_storage(dir.path(), seed, base_reg).expect("create");
        let generator = renderer::terrain_generator_from_registry(
            TerrainConfig {
                seed,
                base_height: 16,
                relief: 0.0,
                caves: false,
                sea_level: -64,
                ..TerrainConfig::default()
            },
            base_reg,
        )
        .expect("generator");
        let brick = base_reg.block_id_by_name("core:brick").expect("core:brick");
        let mut vworld = VoxelWorld::with_cold_source(
            generator,
            base_reg.emissive_rules(),
            Arc::new(crate::app::runtime::StorageColdSource(Arc::clone(&storage))),
        );
        let target = [4_i64, 20, 4];
        let report = vworld.edit_block(target, brick).expect("edit dirty voxel");
        assert_eq!(report.modified_voxels, 1);
        assert_eq!(vworld.pending_dirty_chunks(), 1);

        let mut runtime = WorldRuntime::new(seed);
        runtime.storage = Some(Arc::clone(&storage));
        let mut vworld_slot = ActiveVoxelWorld(Some(vworld));
        let mut visual_host = VisualHost::empty();
        let player = PlayerState::default();
        let mut cam_state = CameraState::new(false);
        cam_state.yaw = f32::NAN;

        // 1. 事务前编码校验失败：必须返回 Err、保留活跃世界与脏块，绝不静默刷盘或销毁会话。
        let err = save_and_shutdown_world(
            &mut runtime,
            &mut vworld_slot,
            &mut visual_host,
            &cam_state,
            &player,
            None,
            None,
        )
        .expect_err("non-finite yaw must abort save_and_shutdown_world");
        assert!(!err.is_empty());
        assert!(vworld_slot.0.is_some());
        assert!(runtime.storage().is_some());
        assert_eq!(vworld_slot.0.as_ref().unwrap().pending_dirty_chunks(), 1);
        assert_eq!(storage.saved_chunk_count(), 0);

        // 2. 修复合法位姿后重试：一次性提交脏块与元数据并干净关闭，重开核验零丢失。
        cam_state.yaw = 0.75;
        save_and_shutdown_world(
            &mut runtime,
            &mut vworld_slot,
            &mut visual_host,
            &cam_state,
            &player,
            None,
            None,
        )
        .expect("retry save_and_shutdown_world must succeed");
        assert!(vworld_slot.0.is_none());
        assert!(runtime.storage().is_none());

        let (reopened, meta, _) = open_world_storage(dir.path(), base_reg).expect("reopen");
        assert_eq!(reopened.saved_chunk_count(), 1);
        assert!((meta.player_yaw_pitch[0] - 0.75).abs() < 1e-6);
        let chunk = reopened
            .load_chunk(ChunkCoord::from_world_voxel(
                target[0], target[1], target[2],
            ))
            .expect("load chunk")
            .expect("saved chunk exists");
        let idx = voxel::LocalPos::from_world_voxel(target[0], target[1], target[2]).index();
        assert_eq!(chunk.get(idx).block, brick);
        reopened.flush_and_shutdown().expect("shutdown");
    }

    #[test]
    fn attach_world_restores_persisted_preset_and_rejects_unknown_or_mismatched_version() {
        use crate::app::runtime::WorldRuntime;
        use renderer::world_sync::WorldSyncState;
        use worldgen::{GENERATOR_VERSION, TerrainPreset};

        let saves_root = TempWorldDir::prepare().expect("temp preset dir");
        let base_reg = ContentRegistry::builtin_core();
        let world_dir = storage::create_world_dir_with_generator(
            saves_root.path(),
            "sky-test",
            0xABCD_1234,
            TerrainPreset::SkyIslands.as_str(),
            GENERATOR_VERSION,
            base_reg.natural_palette(),
            base_reg.block_palette(),
            None,
        )
        .expect("create sky_islands world");

        let (storage, meta, bound) = open_world_storage(&world_dir, base_reg).expect("open");
        assert_eq!(meta.generator_preset, "sky_islands");
        assert_eq!(meta.generator_version, GENERATOR_VERSION);

        let mut runtime = WorldRuntime::new(1);
        let mut vworld_slot = ActiveVoxelWorld(None);
        let mut visual_host = VisualHost::default();
        let mut sync = WorldSyncState::new(false);
        runtime
            .attach_world(
                &mut vworld_slot,
                &mut visual_host,
                &mut sync,
                Some(Arc::clone(&storage)),
                Some("sky-test".to_owned()),
                1,
                TerrainPreset::ClassicHills,
                0,
                &Arc::new(bound.clone()),
            )
            .expect("attach sky_islands save");
        assert_eq!(runtime.active_preset(), TerrainPreset::SkyIslands);
        assert_eq!(
            vworld_slot.0.as_ref().unwrap().generator().config().preset,
            TerrainPreset::SkyIslands
        );
        if let Some(s) = visual_host.take() {
            s.shutdown();
        }
        runtime.storage.take();
        storage.flush_and_shutdown().expect("shutdown");

        // 未知预设与不匹配生成器版本必须显式拒绝，禁止静默回退 ClassicHills。
        let bad_preset_dir = storage::create_world_dir_with_generator(
            saves_root.path(),
            "bad-preset",
            42,
            "future_unknown_preset",
            GENERATOR_VERSION,
            base_reg.natural_palette(),
            base_reg.block_palette(),
            None,
        )
        .expect("create unknown preset world");
        let (bad_storage, _, bad_bound) =
            open_world_storage(&bad_preset_dir, base_reg).expect("open unknown preset");
        let err = runtime
            .attach_world(
                &mut vworld_slot,
                &mut visual_host,
                &mut sync,
                Some(Arc::clone(&bad_storage)),
                None,
                42,
                TerrainPreset::ClassicHills,
                0,
                &Arc::new(bad_bound),
            )
            .unwrap_err();
        assert!(
            err.is_ascii() && err.contains("future_unknown_preset"),
            "err={err}"
        );
        bad_storage.flush_and_shutdown().expect("shutdown");

        // 磁盘元数据严禁接受非规范短别名（如 "SKY"）
        let alias_dir = storage::create_world_dir_with_generator(
            saves_root.path(),
            "alias-preset",
            42,
            "SKY",
            GENERATOR_VERSION,
            base_reg.natural_palette(),
            base_reg.block_palette(),
            None,
        )
        .expect("create alias preset world");
        let (alias_storage, _, alias_bound) =
            open_world_storage(&alias_dir, base_reg).expect("open alias preset");
        let alias_err = runtime
            .attach_world(
                &mut vworld_slot,
                &mut visual_host,
                &mut sync,
                Some(Arc::clone(&alias_storage)),
                None,
                42,
                TerrainPreset::ClassicHills,
                0,
                &Arc::new(alias_bound),
            )
            .unwrap_err();
        assert!(
            alias_err.is_ascii() && alias_err.contains("SKY"),
            "err={alias_err}"
        );
        alias_storage.flush_and_shutdown().expect("shutdown");

        let bad_ver_dir = storage::create_world_dir_with_generator(
            saves_root.path(),
            "bad-ver",
            42,
            TerrainPreset::AlpineCanyons.as_str(),
            GENERATOR_VERSION + 99,
            base_reg.natural_palette(),
            base_reg.block_palette(),
            None,
        )
        .expect("create future version world");
        let (ver_storage, _, ver_bound) =
            open_world_storage(&bad_ver_dir, base_reg).expect("open future version");
        let ver_err = runtime
            .attach_world(
                &mut vworld_slot,
                &mut visual_host,
                &mut sync,
                Some(Arc::clone(&ver_storage)),
                None,
                42,
                TerrainPreset::ClassicHills,
                0,
                &Arc::new(ver_bound),
            )
            .unwrap_err();
        assert!(
            ver_err.is_ascii() && ver_err.contains("v100"),
            "err={ver_err}"
        );
        ver_storage.flush_and_shutdown().expect("shutdown");
    }
}
