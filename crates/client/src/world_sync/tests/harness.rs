use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use bevy::ecs::system::SystemState;
use mesher::SurfaceVertex;
use voxel::NaturalId;
use world::LightChunkUpdate;

use crate::material::SharedTerrainMaterial;
use crate::mesh_pack::{MeshPackScratch, PackedTerrainMesh, mesh_gpu_bytes, pack_terrain_mesh};

use super::super::gpu_cache::lod_overlaps;
use super::super::pack_install::pack_with_tls;
use super::super::*;

pub(super) struct TempDirGuard(PathBuf);

impl TempDirGuard {
    pub(super) fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "verdantor_{tag}_{}_{nanos}_{id}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    pub(super) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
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

pub(super) fn sample_quad_geometry() -> Arc<SurfaceGeometry> {
    Arc::new(SurfaceGeometry {
        vertices: vec![
            sample_vertex([0.0, 0.0, 0.0]),
            sample_vertex([1.0, 0.0, 0.0]),
            sample_vertex([1.0, 0.0, 1.0]),
            sample_vertex([0.0, 0.0, 1.0]),
        ],
        indices: vec![0, 1, 2, 0, 2, 3],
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

pub(super) fn make_lod1_streamer(content: &Arc<ContentRegistry>) -> WorldStreamer {
    WorldStreamer::new(
        TerrainGenerator::new(TerrainConfig::default()),
        StreamerConfig {
            max_in_flight_gen: 16,
            max_in_flight_mesh: 16,
            unload_hysteresis: 0,
            max_lod: 1,
        },
    )
    .with_content(Arc::clone(content))
}

pub(super) fn coarse_lod1_view() -> LodViewParams {
    LodViewParams {
        camera_pos: [8.0, 16.0, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 45.0,
        max_lod: 1,
        quality: LodQuality::Low,
        root_radius: 2,
    }
}

pub(super) fn fine_lod1_view() -> LodViewParams {
    LodViewParams {
        camera_pos: [40.0, 16.0, 8.0],
        viewport_height_px: 180.0,
        ..coarse_lod1_view()
    }
}

pub(super) fn sky_4000m_view() -> LodViewParams {
    LodViewParams {
        camera_pos: [8.0, 4_000.0, 8.0],
        camera_forward: [0.0, -1.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: MAX_LOD_LEVEL,
        quality: LodQuality::Medium,
        root_radius: 4,
    }
}

pub(super) struct SyncHarness {
    pub(super) world: World,
    pub(super) mat: SharedTerrainMaterial,
    pub(super) sync: WorldSyncState,
    next_ticket: u64,
}

impl SyncHarness {
    pub(super) fn new(burst_load_budget: bool) -> Self {
        let mut world = World::new();
        world.insert_resource(Assets::<Mesh>::default());
        Self {
            world,
            mat: SharedTerrainMaterial(Handle::default()),
            sync: WorldSyncState::new(burst_load_budget),
            next_ticket: 1,
        }
    }

    pub(super) fn step_ecs(&mut self) {
        let mut state: SystemState<(Commands, ResMut<Assets<Mesh>>)> =
            SystemState::new(&mut self.world);
        let (mut commands, mut meshes) = state.get_mut(&mut self.world).unwrap();
        let now = Instant::now() + Duration::from_secs(60);
        self.sync
            .flush_pending_despawns(&mut commands, &mut meshes, now);
        self.sync.install_ready_meshes(
            &mut commands,
            &mut meshes,
            &self.mat,
            ChunkCoord::default(),
            ChunkCoord::default(),
            now,
        );
        state.apply(&mut self.world);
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
        self.sync.apply_pack_done(PackDone {
            coord,
            ticket,
            packed,
            source_geom,
        });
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
        self.sync.insert_pending_install(
            coord,
            PendingInstallItem::Fresh {
                packed: Box::new(packed),
                source_geom: Weak::new(),
            },
        );
    }

    pub(super) fn drain_pending_packs(&mut self, max_count: Option<usize>) {
        let limit = max_count.unwrap_or(usize::MAX);
        let batch: Vec<LodCoord> = self.sync.pending_pack.keys().copied().take(limit).collect();
        for coord in batch {
            if let Some(geom) = self.sync.remove_pending_pack(coord) {
                let packed = pack_with_tls(&geom);
                let ticket = self.alloc_ticket();
                self.sync.insert_in_flight_pack(coord, ticket);
                self.sync.apply_pack_done(PackDone {
                    coord,
                    ticket,
                    packed,
                    source_geom: Arc::downgrade(&geom),
                });
            }
        }
    }

    pub(super) fn apply_edit_immediately(
        &mut self,
        streamer: &mut WorldStreamer,
        updates: &[(LodCoord, Arc<SurfaceGeometry>)],
    ) {
        self.apply_edit_with_dirty_immediately(streamer, &[], updates);
    }

    pub(super) fn apply_edit_with_dirty_immediately(
        &mut self,
        streamer: &mut WorldStreamer,
        dirty_chunks: &[ChunkCoord],
        updates: &[(LodCoord, Arc<SurfaceGeometry>)],
    ) {
        self.apply_edit_full_immediately(streamer, &[], dirty_chunks, updates, None);
    }

    pub(super) fn apply_edit_full_immediately(
        &mut self,
        streamer: &mut WorldStreamer,
        updated_lights: &[LightChunkUpdate],
        dirty_chunks: &[ChunkCoord],
        updates: &[(LodCoord, Arc<SurfaceGeometry>)],
        light_volume: Option<&mut crate::light_volume::LightVolumeState>,
    ) {
        let mut state: SystemState<(Commands, ResMut<Assets<Mesh>>)> =
            SystemState::new(&mut self.world);
        let (mut commands, mut meshes) = state.get_mut(&mut self.world).unwrap();
        self.sync.apply_edit_immediately(
            streamer,
            updated_lights,
            dirty_chunks,
            updates,
            &mut commands,
            &mut meshes,
            &self.mat,
            light_volume,
            ChunkCoord::default(),
        );
        state.apply(&mut self.world);
    }

    pub(super) fn apply_light_tile(&mut self, tile: &LightChunkUpdate) {
        let mut state: SystemState<Commands> = SystemState::new(&mut self.world);
        let mut commands = state.get_mut(&mut self.world).unwrap();
        self.sync.apply_light_tile_state(tile, &mut commands, None);
        state.apply(&mut self.world);
    }

    pub(super) fn clear_all(&mut self) {
        type ClearParams<'w, 's> = (
            Commands<'w, 's>,
            ResMut<'w, Assets<Mesh>>,
            Query<'w, 's, Entity, With<TerrainChunk>>,
        );
        let mut state: SystemState<ClearParams> = SystemState::new(&mut self.world);
        let (mut commands, mut meshes, terrain_q) = state.get_mut(&mut self.world).unwrap();
        self.sync.clear_all(&mut commands, &mut meshes, &terrain_q);
        state.apply(&mut self.world);
    }

    pub(super) fn live_ecs_bytes(&mut self) -> usize {
        let mut q = self.world.query_filtered::<&Mesh3d, With<TerrainChunk>>();
        let mesh_ids: Vec<_> = q.iter(&self.world).map(|m| m.0.id()).collect();
        let meshes = self.world.resource::<Assets<Mesh>>();
        mesh_ids
            .into_iter()
            .map(|id| mesh_gpu_bytes(meshes.get(id).expect("live mesh asset")))
            .sum()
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
        let mut entity_coords: HashMap<Entity, LodCoord> = HashMap::new();
        for (&coord, chunk) in &self.sync.installed {
            entity_coords.insert(chunk.entity, coord);
        }
        for (&coord, entry) in &self.sync.gpu_lru.entries {
            entity_coords.insert(entry.chunk.entity, coord);
        }
        for old in &self.sync.pending_despawn {
            entity_coords.insert(old.entity, old.coord);
        }

        let mut q = self
            .world
            .query_filtered::<(Entity, Option<&Visibility>, &Mesh3d), With<TerrainChunk>>();
        let mut visible_coords = Vec::new();
        let mut live_mesh_ids = Vec::new();
        for (entity, vis, mesh3d) in q.iter(&self.world) {
            live_mesh_ids.push(mesh3d.0.id());
            if !matches!(vis, Some(Visibility::Hidden)) {
                let coord = *entity_coords
                    .get(&entity)
                    .expect("可见 TerrainChunk 必须可追溯到 WorldSyncState 协调节点");
                visible_coords.push(coord);
            }
        }
        for (i, &a) in visible_coords.iter().enumerate() {
            for &b in &visible_coords[i + 1..] {
                assert!(
                    !lod_overlaps(a, b),
                    "ECS 同帧可见实体出现重叠: a={a:?}, b={b:?}"
                );
            }
        }

        let meshes = self.world.resource::<Assets<Mesh>>();
        let live_bytes: usize = live_mesh_ids
            .into_iter()
            .map(|id| mesh_gpu_bytes(meshes.get(id).expect("live mesh asset")))
            .sum();
        assert_eq!(self.sync.resident_gpu_bytes(), live_bytes);
    }
}
