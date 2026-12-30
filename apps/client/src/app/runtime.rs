//! 客户端本地权威世界宿主：协调 `VoxelWorld`、`PhysicsWorld`、`WorldStorage` 与 `renderer::VisualHost`。
//!
//! 本模块承接持久化生命周期、冷块读取适配与近身物理派生，
//! 使 `world` 保持零 I/O/零物理依赖，`renderer` 保持零存储/只读借用权威世界。

use std::collections::HashMap;
use std::io;
use std::sync::Arc;

use content::ContentRegistry;
use physics::PhysicsWorld;
use renderer::terrain_generator_from_registry;
use renderer::visual_streamer::{VisualStreamer, VisualStreamerConfig};
use renderer::world_sync::{ActiveVoxelWorld, VisualHost, WorldSyncState};
use storage::{
    PersistedPlayerState, SaveCheckpoint, StorageStats, WorldMeta, WorldStorage, parse_seed_input,
};
use voxel::{CHUNK_SIZE_METERS, ChunkCoord, ChunkData, MAX_LOD_LEVEL};
use world::{
    ChunkUniformSummary, ColdChunkSource, DEFAULT_ACTIVE_ANCHOR_RADIUS, LOCAL_PLAYER_ANCHOR,
    VoxelWorld,
};
use worldgen::{GENERATOR_VERSION, TerrainConfig, TerrainPreset};

/// 解析 CLI `--seed <seed>` 参数（支持 `0x` 十六进制、十进制或文本）。
pub(crate) fn parse_cli_seed_arg(raw: &str) -> Result<u64, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("--seed 不能为空".to_owned());
    }
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        return u64::from_str_radix(hex, 16)
            .map_err(|e| format!("--seed 十六进制参数 '{raw}' 无效: {e}"));
    }
    Ok(parse_seed_input(trimmed))
}

/// 将 `Arc<WorldStorage>` 适配为 `world::ColdChunkSource` 只读冷块源。
pub(crate) struct StorageColdSource(pub(crate) Arc<WorldStorage>);

impl ColdChunkSource for StorageColdSource {
    fn load_chunk(&self, coord: ChunkCoord) -> io::Result<Option<Arc<ChunkData>>> {
        self.0.load_chunk(coord)
    }

    fn saved_chunk_coords(&self) -> Vec<ChunkCoord> {
        self.0.saved_chunk_coords()
    }

    fn peek_uniform_summary(
        &self,
        coords: &[ChunkCoord],
    ) -> HashMap<ChunkCoord, ChunkUniformSummary> {
        self.0
            .peek_uniform_summary(coords)
            .into_iter()
            .map(|(coord, summary)| {
                (
                    coord,
                    ChunkUniformSummary {
                        full: summary.full,
                        solid: Some(summary.solid),
                    },
                )
            })
            .collect()
    }

    fn is_readonly(&self) -> bool {
        self.0.is_fatal()
    }

    fn readonly_reason(&self) -> Option<String> {
        self.0.fatal_reason()
    }
}

/// 客户端活动世界的物理、存储与检查点运行时宿主（与渲染侧 `ActiveVoxelWorld` / `VisualHost` 协同）。
#[derive(bevy::prelude::Resource)]
pub(crate) struct WorldRuntime {
    pub(crate) physics: PhysicsWorld,
    pub(crate) storage: Option<Arc<WorldStorage>>,
    active_seed: u64,
    active_preset: TerrainPreset,
    active_world_name: Option<String>,
    last_save_error: Option<String>,
    storage_fatal_reason: Option<String>,
    last_storage_stats: Option<StorageStats>,
    completed_checkpoint_seq: u64,
    completed_checkpoint_ok: bool,
}

impl Default for WorldRuntime {
    fn default() -> Self {
        Self::new(TerrainConfig::default().seed)
    }
}

/// 校验持久化存档元数据中的生成器版本与规范预设名，拒绝未知预设、非规范别名或版本不匹配。
pub(crate) fn resolve_saved_generator_config(meta: &WorldMeta) -> Result<TerrainConfig, String> {
    if meta.generator_version != GENERATOR_VERSION {
        return Err(format!(
            "Unsupported terrain generator version v{} (expected v{GENERATOR_VERSION})",
            meta.generator_version
        ));
    }
    let preset = TerrainPreset::from_canonical_str(&meta.generator_preset)
        .ok_or_else(|| format!("Unknown world terrain preset '{}'", meta.generator_preset))?;
    Ok(TerrainConfig::with_preset(meta.seed, preset))
}

impl WorldRuntime {
    #[must_use]
    pub(crate) fn new(seed: u64) -> Self {
        Self::new_with_preset(seed, TerrainPreset::ClassicHills)
    }

    #[must_use]
    pub(crate) fn new_with_preset(seed: u64, preset: TerrainPreset) -> Self {
        Self {
            physics: PhysicsWorld::new(),
            storage: None,
            active_seed: seed,
            active_preset: preset,
            active_world_name: None,
            last_save_error: None,
            storage_fatal_reason: None,
            last_storage_stats: None,
            completed_checkpoint_seq: 0,
            completed_checkpoint_ok: false,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn active_seed(&self) -> u64 {
        self.active_seed
    }

    #[inline]
    #[must_use]
    pub(crate) const fn active_preset(&self) -> TerrainPreset {
        self.active_preset
    }

    #[inline]
    #[must_use]
    pub(crate) fn active_world_name(&self) -> Option<&str> {
        self.active_world_name.as_deref()
    }

    #[inline]
    #[must_use]
    pub(crate) fn storage(&self) -> Option<&Arc<WorldStorage>> {
        self.storage.as_ref()
    }

    #[inline]
    #[must_use]
    pub(crate) fn storage_stats(&self) -> Option<StorageStats> {
        self.last_storage_stats
    }

    #[inline]
    #[must_use]
    pub(crate) fn is_storage_fatal(&self) -> bool {
        self.storage_fatal_reason.is_some()
            || self.storage.as_deref().is_some_and(WorldStorage::is_fatal)
    }

    #[inline]
    #[must_use]
    pub(crate) fn last_save_error(&self) -> Option<&str> {
        self.last_save_error.as_deref()
    }

    #[inline]
    #[must_use]
    pub(crate) const fn last_checkpoint_outcome(&self) -> (u64, bool) {
        (self.completed_checkpoint_seq, self.completed_checkpoint_ok)
    }

    /// 同步底层 `WorldStorage` 的只读故障态、最近保存错误与统计快照。
    pub(crate) fn sync_storage_status(&mut self, voxel_world: Option<&VoxelWorld>) -> bool {
        let Some(storage) = self.storage.as_deref() else {
            self.last_storage_stats = None;
            self.last_save_error = None;
            self.storage_fatal_reason = None;
            return false;
        };
        let mut stats = storage.stats();
        if let Some(world) = voxel_world {
            stats.pending_dirty = world.pending_dirty_chunks();
        }
        self.last_storage_stats = Some(stats);
        self.last_save_error = storage.last_save_error();
        if storage.is_fatal() {
            if self.storage_fatal_reason.is_none() {
                self.storage_fatal_reason = storage.fatal_reason();
            }
            return true;
        }
        self.storage_fatal_reason = None;
        false
    }

    /// 构造并绑定新的权威世界、纯视觉流式器与本地物理缓存（支持纯内存与持久化存档模式）。
    #[expect(
        clippy::too_many_arguments,
        reason = "世界初始化原子组装体素核、物理缓存、存储句柄、视觉流式器与同步代次"
    )]
    pub(crate) fn attach_world(
        &mut self,
        voxel_world_slot: &mut ActiveVoxelWorld,
        visual_host: &mut VisualHost,
        sync: &mut WorldSyncState,
        storage: Option<Arc<WorldStorage>>,
        world_name: Option<String>,
        seed: u64,
        preset: TerrainPreset,
        lod_max: u8,
        content: &Arc<ContentRegistry>,
    ) -> Result<(), String> {
        let terrain_cfg = match storage.as_ref() {
            Some(s) => resolve_saved_generator_config(&s.meta())?,
            None => TerrainConfig::with_preset(seed, preset),
        };
        let effective_seed = terrain_cfg.seed;
        let effective_preset = terrain_cfg.preset;
        let generator = terrain_generator_from_registry(terrain_cfg, content)?;
        let emissive = content.emissive_rules();
        let vworld = match &storage {
            Some(s) => {
                let cold: Arc<dyn ColdChunkSource> = Arc::new(StorageColdSource(Arc::clone(s)));
                VoxelWorld::with_cold_source(generator, emissive, cold)
            }
            None => VoxelWorld::new(generator, emissive),
        };
        let initial_pos = storage
            .as_ref()
            .map_or(renderer::camera::CameraState::DEFAULT_SPAWN_POS, |s| {
                s.meta().player_pos
            });
        let initial_chunk = ChunkCoord::new(
            (initial_pos[0] / CHUNK_SIZE_METERS).floor() as i64,
            (initial_pos[1] / CHUNK_SIZE_METERS).floor() as i64,
            (initial_pos[2] / CHUNK_SIZE_METERS).floor() as i64,
        );
        vworld.set_active_anchor(
            LOCAL_PLAYER_ANCHOR,
            initial_chunk,
            DEFAULT_ACTIVE_ANCHOR_RADIUS,
        );
        let streamer = VisualStreamer::new(
            generator,
            Arc::clone(content),
            VisualStreamerConfig {
                max_lod: lod_max.min(MAX_LOD_LEVEL),
                ..VisualStreamerConfig::default()
            },
        );
        self.physics.clear();
        self.storage = storage;
        self.active_seed = effective_seed;
        self.active_preset = effective_preset;
        self.active_world_name = world_name;
        self.last_save_error = None;
        self.storage_fatal_reason = None;
        self.completed_checkpoint_seq = 0;
        self.completed_checkpoint_ok = false;
        let _ = self.sync_storage_status(Some(&vworld));
        voxel_world_slot.0 = Some(vworld);
        visual_host.attach(streamer);
        sync.bump_world_epoch();
        Ok(())
    }

    /// 非阻塞收割已完成的后台检查点回执，并据此更新 `VoxelWorld` 脏块/淘汰状态。
    pub(crate) fn poll_checkpoint(&mut self, mut voxel_world: Option<&mut VoxelWorld>) {
        let Some(storage) = self.storage.as_deref() else {
            return;
        };
        if let Some(result) = storage.poll_checkpoint_result() {
            self.apply_checkpoint_receipt(result, voxel_world.as_deref_mut());
        }
        let _ = self.sync_storage_status(voxel_world.as_deref());
    }

    /// 若当前无在途检查点且处于健康态，则从 `VoxelWorld` 摘取脏块提交后台异步检查点。
    pub(crate) fn try_submit_checkpoint(
        &mut self,
        voxel_world: &mut VoxelWorld,
        meta: WorldMeta,
        player_state: Option<&PersistedPlayerState>,
    ) -> bool {
        let Some(storage) = self.storage.as_deref() else {
            return false;
        };
        if storage.is_fatal() || storage.has_in_flight_checkpoint() {
            return false;
        }
        let chunks = voxel_world.take_dirty_chunks_for_checkpoint();
        let cp = SaveCheckpoint {
            chunks,
            meta,
            player_state: player_state.cloned(),
        };
        match storage.submit_checkpoint(cp) {
            Ok(true) => {
                let _ = self.sync_storage_status(Some(voxel_world));
                true
            }
            Ok(false) | Err(_) => {
                voxel_world.apply_checkpoint_result(false, &[]);
                let _ = self.sync_storage_status(Some(voxel_world));
                false
            }
        }
    }

    /// 阻塞等待任何在途检查点回执并立即执行一笔单事务 ACID 快照提交。
    pub(crate) fn save_snapshot_blocking(
        &mut self,
        voxel_world: &mut VoxelWorld,
        meta: WorldMeta,
        player_state: Option<&PersistedPlayerState>,
    ) -> io::Result<()> {
        let Some(storage) = self.storage.clone() else {
            return Ok(());
        };
        if let Some(prev) = storage.wait_in_flight_checkpoint() {
            self.apply_checkpoint_receipt(prev, Some(voxel_world));
        }
        let chunks = voxel_world.take_dirty_chunks_for_checkpoint();
        let res = storage.save_checkpoint_blocking(SaveCheckpoint {
            chunks,
            meta,
            player_state: player_state.cloned(),
        });
        match res {
            Ok(_) => {
                voxel_world.apply_checkpoint_result(true, &[]);
                let _ = self.sync_storage_status(Some(voxel_world));
                Ok(())
            }
            Err(err) => {
                voxel_world.apply_checkpoint_result(false, &[]);
                let _ = self.sync_storage_status(Some(voxel_world));
                Err(err)
            }
        }
    }

    /// 阶段二安全收尾：等待在途检查点、关闭视觉线程并刷盘关闭 `WorldStorage`（保留失败原因）。
    pub(crate) fn shutdown_saved(
        &mut self,
        voxel_world_slot: &mut ActiveVoxelWorld,
        visual_host: &mut VisualHost,
    ) -> Option<String> {
        if let Some(streamer) = visual_host.take() {
            streamer.shutdown();
        }
        let mut world = voxel_world_slot.0.take();
        self.physics.clear();
        let err = self.storage.take().and_then(|storage| {
            if let Some(prev) = storage.wait_in_flight_checkpoint() {
                let ok = prev.is_ok();
                if let Some(w) = world.as_mut() {
                    match &prev {
                        Ok(_) => w.apply_checkpoint_result(true, &[]),
                        Err((failed, _)) => w.apply_checkpoint_result(false, failed),
                    }
                }
                self.completed_checkpoint_seq = self.completed_checkpoint_seq.wrapping_add(1);
                self.completed_checkpoint_ok = ok;
            }
            storage.flush_and_shutdown().err().map(|e| {
                crate::app::persist::format_io_save_error(
                    "Failed to flush and close world storage",
                    &e,
                )
            })
        });
        self.last_storage_stats = None;
        self.active_world_name = None;
        self.storage_fatal_reason = None;
        self.last_save_error = err.clone();
        err
    }

    /// 丢弃未保存修改并立即关闭视觉线程、体素核与存储句柄。
    pub(crate) fn shutdown_discard(
        &mut self,
        voxel_world_slot: &mut ActiveVoxelWorld,
        visual_host: &mut VisualHost,
    ) {
        if let Some(streamer) = visual_host.take() {
            streamer.shutdown();
        }
        let _ = voxel_world_slot.0.take();
        self.physics.clear();
        if let Some(storage) = self.storage.take() {
            storage.shutdown_without_flush();
        }
        self.last_storage_stats = None;
        self.active_world_name = None;
        self.storage_fatal_reason = None;
        self.last_save_error = None;
    }

    fn apply_checkpoint_receipt(
        &mut self,
        result: storage::CheckpointResult,
        voxel_world: Option<&mut VoxelWorld>,
    ) {
        self.completed_checkpoint_seq = self.completed_checkpoint_seq.wrapping_add(1);
        match result {
            Ok(_) => {
                self.completed_checkpoint_ok = true;
                if let Some(world) = voxel_world {
                    world.apply_checkpoint_result(true, &[]);
                }
            }
            Err((failed_coords, err)) => {
                self.completed_checkpoint_ok = false;
                self.last_save_error = Some(err.to_string());
                if let Some(world) = voxel_world {
                    world.apply_checkpoint_result(false, &failed_coords);
                }
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn set_test_save_status(
        &mut self,
        save_error: Option<String>,
        fatal_reason: Option<String>,
    ) {
        self.last_save_error = save_error;
        self.storage_fatal_reason = fatal_reason;
    }

    #[cfg(test)]
    pub(crate) fn set_test_world_identity(&mut self, world_name: Option<String>, seed: u64) {
        self.active_world_name = world_name;
        self.active_seed = seed;
    }
}
