//! 独立基准二进制的本地权威世界宿主：组装 `VoxelWorld`、`PhysicsWorld`、`WorldStorage` 与 `VisualHost`。

use std::collections::HashMap;
use std::io;
use std::sync::Arc;

use content::ContentRegistry;
use physics::PhysicsWorld;
use renderer::terrain_generator_from_registry;
use renderer::visual_streamer::{VisualStreamer, VisualStreamerConfig};
use renderer::world_sync::{ActiveVoxelWorld, VisualHost, WorldSyncState};
use storage::{SaveCheckpoint, WorldMeta, WorldStorage, parse_seed_input};
use voxel::{ChunkCoord, ChunkData, MAX_LOD_LEVEL};
use world::{ChunkUniformSummary, ColdChunkSource, VoxelWorld};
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
pub(crate) struct BenchStorageColdSource(pub(crate) Arc<WorldStorage>);

impl ColdChunkSource for BenchStorageColdSource {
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

/// 基准进程持有的物理、存储与活动种子运行时状态。
#[derive(bevy::prelude::Resource)]
pub(crate) struct BenchWorldRuntime {
    pub(crate) physics: PhysicsWorld,
    pub(crate) storage: Option<Arc<WorldStorage>>,
    pub(crate) active_seed: u64,
    pub(crate) active_preset: TerrainPreset,
}

impl Default for BenchWorldRuntime {
    fn default() -> Self {
        Self::new(TerrainConfig::default().seed)
    }
}

/// 严格按持久化规范预设标识符与生成器版本解析基准存档地形配置，拒绝别名、未知预设与不匹配版本。
pub(crate) fn resolve_bench_generator_config(meta: &WorldMeta) -> Result<TerrainConfig, String> {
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

impl BenchWorldRuntime {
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
        }
    }

    /// 构造并绑定新的基准权威世界与纯视觉流式生产器。
    #[expect(
        clippy::too_many_arguments,
        reason = "基准世界重置需原子装配体素核、物理缓存、存储句柄与视觉流式器"
    )]
    pub(crate) fn attach_world(
        &mut self,
        voxel_world_slot: &mut ActiveVoxelWorld,
        visual_host: &mut VisualHost,
        sync: &mut WorldSyncState,
        storage: Option<Arc<WorldStorage>>,
        seed: u64,
        preset: TerrainPreset,
        lod_max: u8,
        content: &Arc<ContentRegistry>,
    ) -> Result<(), String> {
        let terrain_cfg = match storage.as_ref() {
            Some(s) => resolve_bench_generator_config(&s.meta())?,
            None => TerrainConfig::with_preset(seed, preset),
        };
        let effective_seed = terrain_cfg.seed;
        let effective_preset = terrain_cfg.preset;
        let generator = terrain_generator_from_registry(terrain_cfg, content)?;
        let emissive = content.emissive_rules();
        let vworld = match &storage {
            Some(s) => {
                let cold: Arc<dyn ColdChunkSource> =
                    Arc::new(BenchStorageColdSource(Arc::clone(s)));
                VoxelWorld::with_cold_source(generator, emissive, cold)
            }
            None => VoxelWorld::new(generator, emissive),
        };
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
        voxel_world_slot.0 = Some(vworld);
        visual_host.attach(streamer);
        sync.bump_world_epoch();
        Ok(())
    }

    /// 提交当前世界检查点并关闭视觉线程与存储句柄。
    pub(crate) fn save_and_shutdown(
        &mut self,
        voxel_world_slot: &mut ActiveVoxelWorld,
        visual_host: &mut VisualHost,
        updated_meta: WorldMeta,
    ) -> Result<(), String> {
        let storage = self.storage.take();
        let mut vworld = voxel_world_slot.0.take();
        if let Some(streamer) = visual_host.take() {
            streamer.shutdown();
        }
        self.physics.clear();
        let Some(storage) = storage else {
            return Ok(());
        };
        if let Some(prev) = storage.wait_in_flight_checkpoint()
            && let Some(w) = vworld.as_mut()
        {
            match &prev {
                Ok(_) => w.apply_checkpoint_result(true, &[]),
                Err((failed, _)) => w.apply_checkpoint_result(false, failed),
            }
        }
        let chunks = vworld
            .as_mut()
            .map_or_else(Vec::new, VoxelWorld::take_dirty_chunks_for_checkpoint);
        if let Err(err) = storage.save_checkpoint_blocking(SaveCheckpoint {
            chunks,
            meta: updated_meta,
            player_state: None,
        }) {
            if let Some(w) = vworld.as_mut() {
                w.apply_checkpoint_result(false, &[]);
            }
            storage.shutdown_without_flush();
            return Err(format!("Failed to save world state: {err}"));
        }
        if let Some(w) = vworld.as_mut() {
            w.apply_checkpoint_result(true, &[]);
        }
        storage
            .flush_and_shutdown()
            .map_err(|err| format!("Failed to flush and close world storage: {err}"))
    }

    /// 不刷盘直接释放当前世界与视觉线程。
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_bench_generator_config_enforces_canonical_preset_and_version() {
        let valid = WorldMeta::with_seed_and_preset(
            0x1234_5678,
            TerrainPreset::AlpineCanyons.as_str(),
            GENERATOR_VERSION,
        );
        let cfg = resolve_bench_generator_config(&valid).expect("canonical preset succeeds");
        assert_eq!(cfg.seed, 0x1234_5678);
        assert_eq!(cfg.preset, TerrainPreset::AlpineCanyons);

        let alias = WorldMeta::with_seed_and_preset(1, "ALPINE", GENERATOR_VERSION);
        assert!(resolve_bench_generator_config(&alias).is_err());

        let unknown = WorldMeta::with_seed_and_preset(1, "unknown_world", GENERATOR_VERSION);
        assert!(resolve_bench_generator_config(&unknown).is_err());

        let bad_ver = WorldMeta::with_seed_and_preset(
            1,
            TerrainPreset::SkyIslands.as_str(),
            GENERATOR_VERSION + 1,
        );
        assert!(resolve_bench_generator_config(&bad_ver).is_err());
    }
}
