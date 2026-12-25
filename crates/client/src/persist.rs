use std::collections::HashMap;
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
use voxel::{BlockId, ChunkCoord, NaturalSample};
use world::{ContentRegistry, PlayerProfile, WorldMeta, WorldStorage, WorldStreamer};

use crate::camera::{CameraState, ClientStep, FlyCamera};
use crate::inventory_ui::PlayerInventory;
use crate::material::TerrainGlobals;
use crate::player::{MoveMode, PlayerState};
use crate::world_sync::StreamerHost;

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
            "verdantor_persist_bench_{}_{nanos}",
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

#[derive(Resource, Default)]
struct PersistExitGuard {
    flushed: bool,
    last_storage_ptr: Option<usize>,
    profile_dirty: bool,
}

/// 持久化生命周期插件：启动时对齐世界锚点材质偏移，游玩期随地形脏块暂存玩家状态以实现单事务自动落盘，退出时单笔 ACID 提交并安全关闭。
pub(crate) struct PersistExitPlugin;

impl Plugin for PersistExitPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<PersistExitGuard>()
            .add_systems(Startup, sync_initial_world_offset)
            .add_systems(
                Update,
                stage_player_profile_for_pending_chunks.after(ClientStep::Edit),
            )
            .add_systems(Last, flush_and_save_on_exit.in_set(OnAppExitSystems));
    }
}

fn stage_player_profile_for_pending_chunks(
    cam_state: Option<Res<CameraState>>,
    player: Option<Res<PlayerState>>,
    camera: Query<&Transform, With<FlyCamera>>,
    inventory: Option<Res<PlayerInventory>>,
    streamer_host: NonSend<StreamerHost>,
    mut guard: ResMut<PersistExitGuard>,
) {
    let Some(storage) = streamer_host
        .streamer
        .as_ref()
        .and_then(WorldStreamer::storage)
    else {
        guard.last_storage_ptr = None;
        guard.profile_dirty = false;
        return;
    };
    let ptr = Arc::as_ptr(storage) as usize;
    if guard.last_storage_ptr != Some(ptr) {
        guard.last_storage_ptr = Some(ptr);
        guard.profile_dirty = false;
        return;
    }
    if storage.is_poisoned() {
        guard.profile_dirty = false;
        return;
    }
    let Some(inventory) = inventory else {
        return;
    };
    if inventory.is_changed() {
        guard.profile_dirty = true;
    }
    if guard.profile_dirty && storage.pending_dirty_count() > 0 {
        let updated_meta = cam_state
            .as_deref()
            .zip(player.as_deref())
            .map(|(cs, pl)| build_updated_meta(storage, cs, pl, camera.single().ok()));
        if let Err(err) = storage.stage_player_state(updated_meta, Some(&inventory.profile)) {
            eprintln!("verdantor: failed to stage player profile: {err}");
        } else {
            guard.profile_dirty = false;
        }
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

/// Phase 1 of two-phase Save & Return to Title: atomically commit dirty terrain chunks,
/// `WorldMeta` (player pose/orientation/move mode), and `PlayerProfile` (play mode/inventory/dock)
/// inside a single `world.redb` ACID transaction while keeping `WorldStreamer` intact.
pub(crate) fn save_active_world(
    streamer: &WorldStreamer,
    cam_state: &CameraState,
    player: &PlayerState,
    camera_tf: Option<&Transform>,
    profile: Option<&PlayerProfile>,
) -> Result<(), String> {
    let Some(storage) = streamer.storage() else {
        return Ok(());
    };
    let updated_meta = build_updated_meta(storage, cam_state, player, camera_tf);
    streamer
        .save_snapshot(updated_meta, profile)
        .map_err(|err| format_io_save_error("Failed to save world state", &err))
}

pub(crate) fn save_and_shutdown_streamer(
    streamer: WorldStreamer,
    cam_state: &CameraState,
    player: &PlayerState,
    camera_tf: Option<&Transform>,
    profile: Option<&PlayerProfile>,
) -> Result<(), String> {
    let commit_res = if let Some(storage) = streamer.storage() {
        let updated_meta = build_updated_meta(storage, cam_state, player, camera_tf);
        streamer
            .save_snapshot(updated_meta, profile)
            .map_err(|err| format_io_save_error("Failed to save world state", &err))
    } else {
        Ok(())
    };
    let shutdown_res = match &commit_res {
        Ok(()) => streamer
            .shutdown()
            .map_err(|err| format_io_save_error("Failed to flush and close world storage", &err)),
        Err(_) => {
            // 单笔快照事务失败回滚后，不得在关闭阶段单独刷盘地形脏块，确保地形与玩家状态严格原子一致。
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

#[derive(Clone)]
pub(crate) struct PersistExpectation {
    pub(crate) meta: WorldMeta,
    pub(crate) focus_chunk: ChunkCoord,
    pub(crate) brick_checks: Vec<([i64; 3], BlockId)>,
    pub(crate) brick_ray_checks: Vec<([f32; 3], [f32; 3], [i64; 3])>,
    pub(crate) sculpt_voxel_samples: Vec<([i64; 3], NaturalSample)>,
    pub(crate) sculpt_ray_check: ([f32; 3], [f32; 3], [f32; 3]),
    pub(crate) expected_non_empty_meshes: HashMap<ChunkCoord, (usize, usize)>,
    pub(crate) target_chunks: Vec<ChunkCoord>,
}

#[cfg(test)]
mod tests {
    use voxel::LocalPos;
    use world::{StreamerConfig, TerrainConfig, TerrainGenerator};

    use crate::mesh_pack::CHUNK_SIZE_METERS;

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
                format_version: 1,
                seed: 0xDEAD_BEEF_CAFE_0001,
                player_pos: [2408.5, 42.25, -1812.75],
                player_yaw_pitch: [1.12, -0.34],
                walk_mode: true,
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

            let generator = TerrainGenerator::from_registry(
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

        let gen2 = TerrainGenerator::from_registry(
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
        use world::{MaterialForm, PlacementContext, PlacementShape, PlayMode};

        let world_dir = TempWorldDir::prepare().expect("temp world dir");
        let base_reg = ContentRegistry::builtin_core();
        let brick = base_reg.block_id_by_name("core:brick").unwrap();
        let (storage, meta, bound) =
            create_world_storage(world_dir.path(), TerrainConfig::default().seed, base_reg)
                .expect("create");
        let generator = TerrainGenerator::from_registry(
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

        // Inject a real write failure on `world.meta.tmp`.
        let barrier = world_dir.path().join("world.meta.tmp");
        fs::create_dir_all(&barrier).expect("create barrier dir");

        let err = save_active_world(
            &streamer,
            &cam_state,
            &player,
            Some(&cam_tf),
            Some(&profile),
        )
        .expect_err("write barrier must cause save_active_world to fail");
        assert!(
            err.contains("Failed to save world state"),
            "unexpected error message: {err}"
        );

        // Streamer remains alive and still holds the in-memory edit.
        let cc = ChunkCoord::from_world_voxel(edited_vox[0], edited_vox[1], edited_vox[2]);
        let lp = LocalPos::from_world_voxel(edited_vox[0], edited_vox[1], edited_vox[2]);
        assert_eq!(streamer.chunk(cc).unwrap().get(lp.index()).block, brick);

        // Remove barrier and retry save.
        fs::remove_dir(&barrier).expect("remove barrier dir");
        save_active_world(
            &streamer,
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
        let saved_profile = reopened
            .load_player_profile(&bound_reopen)
            .expect("load profile from world.redb");
        assert_eq!(saved_profile, profile);
        reopened.flush_and_shutdown().expect("shutdown reopened");
    }

    #[test]
    fn save_and_shutdown_streamer_rolls_back_chunks_meta_and_profile_atomically_on_failure() {
        use world::PlayMode;

        let world_dir = TempWorldDir::prepare().expect("temp world dir");
        let base_reg = ContentRegistry::builtin_core();
        let brick = base_reg.block_id_by_name("core:brick").unwrap();
        let (storage, initial_meta, bound) =
            create_world_storage(world_dir.path(), TerrainConfig::default().seed, base_reg)
                .expect("create");
        let generator = TerrainGenerator::from_registry(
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

        let barrier = world_dir.path().join("world.meta.tmp");
        fs::create_dir_all(&barrier).expect("create world.meta.tmp barrier");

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
        {
            let edit_tx = storage_ref.begin_edit_tx();
            assert_eq!(streamer.edit_block(edited_vox, brick).modified_voxels, 1);
            assert_eq!(storage_ref.pending_dirty_count(), 1);
            assert_eq!(storage_ref.saved_chunk_count(), 0);
            edit_tx
                .commit(Some(updated_meta.clone()), Some(&profile))
                .expect("publish paired edit_tx before save_and_shutdown");
        }

        let err = save_and_shutdown_streamer(
            streamer,
            &cam_state,
            &player,
            Some(&cam_tf),
            Some(&profile),
        )
        .expect_err("world.meta barrier must roll back atomic save and report error");
        assert!(
            err.contains("Failed to save world state"),
            "unexpected error: {err}"
        );

        fs::remove_dir(&barrier).expect("remove barrier");
        assert!(!world_dir.path().join("player.toml").exists());

        // Verify all three tables (chunk_diffs, world_meta, player_state) stayed strictly atomic:
        // either all at prior V0/P0 (when commit_snapshot ran before the 250ms coalesce window) or
        // all at committed V1/P1 (if OS preemption > 250ms allowed background auto-flush of the
        // already-paired edit_tx before save_and_shutdown_streamer ran). The deterministic
        // zero-chunk rollback proof under writer pause lives in `world::storage` unit tests.
        let (reopened, restored_meta, bound_reopen) =
            open_world_storage(world_dir.path(), base_reg).expect("reopen after failed exit");
        let lp = LocalPos::from_world_voxel(edited_vox[0], edited_vox[1], edited_vox[2]);
        let saved_count = reopened.saved_chunk_count();
        let restored_chunk = reopened
            .load_chunk(edited_chunk)
            .expect("load_chunk after failed exit");
        let restored_profile = reopened
            .load_player_profile(&bound_reopen)
            .expect("load_player_profile after failed exit");
        let all_v0 = saved_count == 0
            && restored_chunk.is_none()
            && restored_meta == initial_meta
            && restored_profile == PlayerProfile::default();
        let all_v1 = saved_count == 1
            && restored_chunk
                .as_ref()
                .is_some_and(|c| c.get(lp.index()).block == brick)
            && restored_meta == updated_meta
            && restored_profile == profile;
        assert!(
            all_v0 || all_v1,
            "reopened world.redb must never split chunk_diffs/world_meta/player_state across V0/V1: \
             saved_count={saved_count}, restored_meta={restored_meta:?}, restored_profile={restored_profile:?}"
        );

        // Retry phase after barrier removal: edit (if still at V0) + save_and_shutdown_streamer must persist all 3 tables cleanly.
        let retry_gen = TerrainGenerator::from_registry(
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
        if all_v0 {
            let retry_storage = Arc::clone(retry_streamer.storage().expect("retry storage"));
            let retry_tx = retry_storage.begin_edit_tx();
            assert_eq!(
                retry_streamer.edit_block(edited_vox, brick).modified_voxels,
                1
            );
            let retry_meta = build_updated_meta(&retry_storage, &cam_state, &player, Some(&cam_tf));
            retry_tx
                .commit(Some(retry_meta), Some(&profile))
                .expect("commit retry edit_tx");
        }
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
            verified
                .load_player_profile(&bound_verified)
                .expect("profile after retry"),
            profile
        );
        verified.flush_and_shutdown().expect("shutdown verified");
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

        // 2. 旧版 chunks.log 目录必须拒绝打开，且绝不生成 world.redb 或破坏 chunks.log。
        let legacy_dir = TempWorldDir::prepare().expect("temp legacy dir");
        world::create_world_dir(legacy_dir.path(), "legacy-save", 77, base_reg).unwrap();
        let world_sub = legacy_dir.path().join("legacy-save");
        fs::remove_file(world_sub.join("world.redb")).unwrap();
        let legacy_bytes = b"VDRC_OLD_FORMAT".to_vec();
        fs::write(world_sub.join("chunks.log"), &legacy_bytes).unwrap();
        let legacy_err = open_world_storage(&world_sub, base_reg)
            .err()
            .expect("legacy chunks.log must fail open_world_storage");
        assert!(legacy_err.confirmed_db_fault.is_none());
        assert!(!world_sub.join("world.redb").exists());
        assert_eq!(
            fs::read(world_sub.join("chunks.log")).unwrap(),
            legacy_bytes
        );

        // 3. 完整 world.meta + 遗留 player.toml 但缺失 world.redb：必须判为 Faulted、拒开报错、且绝不新建空 world.redb。
        let missing_dir = TempWorldDir::prepare().expect("temp missing redb dir");
        let missing_world =
            world::create_world_dir(missing_dir.path(), "missing-redb", 88, base_reg).unwrap();
        fs::write(
            missing_world.join("player.toml"),
            b"play_mode = \"survival\"\n",
        )
        .unwrap();
        let meta_before = fs::read(missing_world.join("world.meta")).unwrap();
        let player_before = fs::read(missing_world.join("player.toml")).unwrap();
        fs::remove_file(missing_world.join("world.redb")).unwrap();

        let listed = world::list_worlds(missing_dir.path());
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
