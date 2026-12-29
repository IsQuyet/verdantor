use std::collections::HashMap;
use std::io;
use std::sync::{Arc, Weak};
use std::time::Duration;

use content::ContentRegistry;
use mesher::SurfaceVertex;
use voxel::{ChunkCoord, ChunkData, LodCoord, MAX_LOD_LEVEL, NaturalId};
use world::{ChunkUniformSummary, ColdChunkSource, VoxelWorld};
use worldgen::{TerrainConfig, TerrainGenerator};

use crate::arena::SharedTerrainArena;
use crate::lighting::LightChunkUpdate;
use crate::lod_tree::{LodQuality, LodViewParams};
use crate::mesh_pack::{MeshPackScratch, PackedTerrainMesh, pack_terrain_mesh};
use crate::visual_streamer::{VisualEvent, VisualStreamer, VisualStreamerConfig};

use super::super::gpu_cache::lod_overlaps;
use super::super::pack_install::pack_with_tls;
use super::super::*;

/// 内存态只读冷块源（替代原 `WorldStorage` 单测替身，保持 `renderer` 零 `storage` 依赖）。
#[derive(Default)]
pub(super) struct InMemoryColdSource {
    pub(super) chunks: HashMap<ChunkCoord, Arc<ChunkData>>,
}

impl ColdChunkSource for InMemoryColdSource {
    fn load_chunk(&self, coord: ChunkCoord) -> io::Result<Option<Arc<ChunkData>>> {
        Ok(self.chunks.get(&coord).cloned())
    }

    fn saved_chunk_coords(&self) -> Vec<ChunkCoord> {
        let mut coords: Vec<ChunkCoord> = self.chunks.keys().copied().collect();
        coords.sort_unstable();
        coords
    }

    fn peek_uniform_summary(
        &self,
        coords: &[ChunkCoord],
    ) -> HashMap<ChunkCoord, ChunkUniformSummary> {
        let mut out = HashMap::new();
        for &coord in coords {
            if let Some(chunk) = self.chunks.get(&coord)
                && (chunk.uniform_value().is_some() || chunk.solid_uniform_value().is_some())
            {
                out.insert(
                    coord,
                    ChunkUniformSummary {
                        full: chunk.uniform_value(),
                        solid: chunk.solid_uniform_value(),
                    },
                );
            }
        }
        out
    }

    fn is_readonly(&self) -> bool {
        false
    }

    fn readonly_reason(&self) -> Option<String> {
        None
    }
}

pub(super) fn sample_vertex(pos: [f32; 3]) -> SurfaceVertex {
    SurfaceVertex {
        position: pos,
        normal: [0.0, 1.0, 0.0],
        materials: [NaturalId(1), NaturalId(0), NaturalId(0), NaturalId(0)],
        weights: [1.0, 0.0, 0.0, 0.0],
    }
}

pub(super) fn sample_geometry() -> Arc<SurfaceGeometry> {
    Arc::new(SurfaceGeometry {
        vertices: vec![
            sample_vertex([0.0, 0.0, 0.0]),
            sample_vertex([1.0, 0.0, 0.0]),
            sample_vertex([0.0, 0.0, 1.0]),
        ],
        indices: vec![0, 1, 2],
        enclosed_underground: false,
    })
}

pub(super) fn pack_geom(geom: &SurfaceGeometry) -> PackedTerrainMesh {
    let mut scratch = MeshPackScratch::default();
    pack_terrain_mesh(geom, &mut scratch).expect("测试几何必能成功打包")
}

pub(super) fn sample_packed() -> PackedTerrainMesh {
    pack_geom(&sample_geometry())
}

pub(super) fn sample_enclosed_packed() -> PackedTerrainMesh {
    let mut geom = (*sample_geometry()).clone();
    geom.enclosed_underground = true;
    pack_geom(&geom)
}

pub(super) fn make_lod1_pair(content: &Arc<ContentRegistry>) -> (VoxelWorld, VisualStreamer) {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let world = VoxelWorld::new(generator, content.emissive_rules());
    let streamer = VisualStreamer::new(
        generator,
        Arc::clone(content),
        VisualStreamerConfig {
            max_in_flight_gen: 16,
            max_in_flight_mesh: 16,
            unload_hysteresis: 0,
            max_lod: 1,
        },
    );
    (world, streamer)
}

pub(super) fn make_default_pair(content: &Arc<ContentRegistry>) -> (VoxelWorld, VisualStreamer) {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let world = VoxelWorld::new(generator, content.emissive_rules());
    let streamer = VisualStreamer::new(
        generator,
        Arc::clone(content),
        VisualStreamerConfig::default(),
    );
    (world, streamer)
}

pub(super) fn make_l0_pair(content: &Arc<ContentRegistry>) -> (VoxelWorld, VisualStreamer) {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let world = VoxelWorld::new(generator, content.emissive_rules());
    let streamer = VisualStreamer::new(
        generator,
        Arc::clone(content),
        VisualStreamerConfig {
            max_lod: 0,
            ..VisualStreamerConfig::default()
        },
    );
    (world, streamer)
}

pub(super) fn coarse_lod1_view() -> LodViewParams {
    LodViewParams {
        camera_pos: [8.0, 16.0, 8.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 25.0,
        max_lod: 1,
        quality: LodQuality::Low,
        root_radius: 2,
    }
}

pub(super) fn fine_lod1_view() -> LodViewParams {
    LodViewParams {
        camera_pos: [40.0, 16.0, 8.0],
        viewport_height_px: 99.0,
        ..coarse_lod1_view()
    }
}

pub(super) fn sky_4000m_view() -> LodViewParams {
    LodViewParams {
        camera_pos: [8.0, 4_000.0, 8.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: MAX_LOD_LEVEL,
        quality: LodQuality::Medium,
        root_radius: 4,
    }
}

pub(super) struct SyncHarness {
    pub(super) world: World,
    pub(super) sync: WorldSyncState,
    pub(super) baseline_entities: u32,
    next_ticket: u64,
}

impl SyncHarness {
    pub(super) fn new(burst_load_budget: bool) -> Self {
        let mut world = World::new();
        world.insert_resource(SharedTerrainArena::default());
        let baseline_entities = world.entities().len();
        Self {
            world,
            sync: WorldSyncState::new(burst_load_budget),
            baseline_entities,
            next_ticket: 1,
        }
    }

    pub(super) fn arena(&self) -> SharedTerrainArena {
        self.world.resource::<SharedTerrainArena>().clone()
    }

    pub(super) fn apply_event(&mut self, ev: VisualEvent) {
        let arena = self.arena();
        self.sync.apply_visual_event(ev, Some(&arena));
    }

    pub(super) fn step_ecs(&mut self) {
        let arena = self.arena();
        let now = Instant::now() + Duration::from_secs(60);
        self.sync.sweep_dead_gpu_lru(&arena);
        self.sync
            .install_ready_meshes(&arena, ChunkCoord::default(), now);
    }

    pub(super) fn alloc_ticket(&mut self) -> u64 {
        let t = self.next_ticket;
        self.next_ticket += 1;
        t
    }

    pub(super) fn finish_pack(
        &mut self,
        coord: LodCoord,
        packed: Option<PackedTerrainMesh>,
        source_geom: Weak<SurfaceGeometry>,
    ) {
        self.sync.remove_pending_pack(coord);
        let ticket = self.alloc_ticket();
        self.sync.insert_in_flight_pack(coord, ticket);
        let arena = self.arena();
        self.sync.apply_pack_done(
            PackDone {
                coord,
                ticket,
                packed,
                source_geom,
            },
            Some(&arena),
        );
    }

    pub(super) fn finish_pack_sample(&mut self, coord: LodCoord) {
        self.finish_pack(coord, Some(sample_packed()), Weak::new());
    }

    pub(super) fn finish_pack_arc(
        &mut self,
        coord: LodCoord,
        geom: &Arc<SurfaceGeometry>,
    ) -> usize {
        let packed = pack_geom(geom);
        let gpu_bytes = packed.stats.gpu_bytes;
        self.finish_pack(coord, Some(packed), Arc::downgrade(geom));
        gpu_bytes
    }

    pub(super) fn install_fresh(&mut self, coord: LodCoord, packed: PackedTerrainMesh) {
        let arena = self.arena();
        self.sync.insert_pending_install(
            coord,
            PendingInstallItem::Fresh {
                packed: Box::new(packed),
                source_geom: Weak::new(),
            },
            Some(&arena),
        );
    }

    pub(super) fn drain_pending_packs(&mut self, max_count: Option<usize>) {
        let limit = max_count.unwrap_or(usize::MAX);
        let batch: Vec<LodCoord> = self.sync.pending_pack.keys().copied().take(limit).collect();
        let arena = self.arena();
        for coord in batch {
            if let Some(geom) = self.sync.remove_pending_pack(coord) {
                let packed = pack_with_tls(&geom);
                let ticket = self.alloc_ticket();
                self.sync.insert_in_flight_pack(coord, ticket);
                self.sync.apply_pack_done(
                    PackDone {
                        coord,
                        ticket,
                        packed,
                        source_geom: Arc::downgrade(&geom),
                    },
                    Some(&arena),
                );
            }
        }
    }

    pub(super) fn apply_edit_full_immediately(
        &mut self,
        voxel_world: &VoxelWorld,
        streamer: &mut VisualStreamer,
        updated_lights: &[LightChunkUpdate],
        dirty_chunks: &[ChunkCoord],
        light_volume: Option<&mut crate::light_volume::LightVolumeState>,
    ) {
        let arena = self.arena();
        self.sync.apply_edit_immediately(
            voxel_world,
            streamer,
            updated_lights,
            dirty_chunks,
            &arena,
            light_volume,
        );
    }

    pub(super) fn apply_light_tile(&mut self, tile: &LightChunkUpdate) {
        let arena = self.arena();
        self.sync.apply_light_tile_state(tile, Some(&arena), None);
    }

    pub(super) fn clear_all(&mut self) {
        let arena = self.arena();
        self.sync.clear_all(&arena);
    }

    pub(super) fn live_ecs_bytes(&mut self) -> usize {
        let mut total = 0_usize;
        for chunk in self.sync.installed.values() {
            total += chunk.gpu_bytes;
        }
        for entry in self.sync.gpu_lru.entries.values() {
            total += entry.chunk.gpu_bytes;
        }
        for item in self.sync.pending_install.values() {
            if let PendingInstallItem::Restored(chunk) = item {
                total += chunk.gpu_bytes;
            }
        }
        total
    }

    pub(super) fn assert_installed_no_overlap_and_bytes_conserved(&mut self) {
        let live_coords: Vec<LodCoord> = self.sync.installed.keys().copied().collect();
        for &node in &live_coords {
            let mut cur = node;
            while cur.level < MAX_LOD_LEVEL {
                cur = cur.parent();
                assert!(
                    !live_coords.contains(&cur),
                    "细化/编辑交错期间不得出现父子重叠: child={node:?}, parent={cur:?}"
                );
            }
        }
        assert_eq!(self.sync.resident_gpu_bytes(), self.live_ecs_bytes());
    }

    pub(super) fn assert_ecs_visible_no_overlap_and_bytes_conserved(&mut self) {
        assert_eq!(
            self.world.entities().len(),
            self.baseline_entities,
            "无 ECS 实体直驱模式下不得创建任何每块 ECS 实体"
        );
        let visible_coords: Vec<LodCoord> = self.sync.installed.keys().copied().collect();
        for (i, &a) in visible_coords.iter().enumerate() {
            for &b in &visible_coords[i + 1..] {
                assert!(
                    !lod_overlaps(a, b),
                    "同帧可见区块出现重叠: a={a:?}, b={b:?}"
                );
            }
        }
        assert_eq!(self.sync.resident_gpu_bytes(), self.live_ecs_bytes());
    }
}
