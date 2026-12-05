use std::{
    num::{NonZeroU16, NonZeroU64, NonZeroUsize},
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use bevy::{
    app::App,
    asset::{Assets, Handle},
    ecs::{
        entity::Entity,
        prelude::Commands,
        system::{ResMut, SystemState},
    },
    image::Image,
    mesh::{Mesh, Mesh3d},
    pbr::{MeshMaterial3d, StandardMaterial},
    render::storage::ShaderBuffer,
};
use bevy_reflect::tuple_struct::TupleStruct;
use content::{CompiledContent, ContentChunk};
use net::{
    BatchChange, BatchId, BatchManifest, ChunkResult, ServerControl, SessionId, SubscriptionId,
};
use render::{
    NaturalChunk, NaturalScene, SceneAssets, SceneBudget, SceneProgress, TerrainMaterial,
    TerrainResources,
};
use replica::{Replica, ReplicaLimits};
use space::{CHUNK_EDGE, ChunkKey, Frame, SpaceId};
use terrain_display::{DisplayBudget, DisplayRecord, NaturalDisplay};
use uuid::Uuid;
use voxel::{BlockId, ChunkData, Lookup, NaturalId, NaturalSample, VoxelSample};
use world_state::{
    ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, GenerationId, RunEpoch, WorldId, WorldRun,
};

use super::{
    harness::GPU_WAIT,
    support::{approval, column_changes},
};

#[derive(Clone, Copy)]
pub(super) enum Plane {
    PositiveY,
    PositiveX,
    NegativeY,
}

impl Plane {
    const fn axis(self) -> usize {
        match self {
            Self::PositiveX => 0,
            Self::PositiveY | Self::NegativeY => 1,
        }
    }

    const fn positive(self) -> bool {
        !matches!(self, Self::NegativeY)
    }
}

#[derive(Clone, Copy)]
pub(super) enum InsideMaterials {
    One(NaturalId),
    ByWorldX([NaturalId; 3]),
}

impl InsideMaterials {
    fn at(self, relative: [i32; 3]) -> NaturalId {
        match self {
            Self::One(material) => material,
            Self::ByWorldX([a, b, c]) => match relative[0].rem_euclid(8) {
                0 => a,
                1 => b,
                _ => c,
            },
        }
    }
}

#[derive(Clone, Copy)]
struct ConfirmedField<'a> {
    plane: Plane,
    materials: InsideMaterials,
    cube_cells: &'a [([u8; 3], BlockId)],
}

pub(super) fn nonzero(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).unwrap()
}

pub(super) fn test_run() -> WorldRun {
    WorldRun {
        world: WorldId::new(Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    }
}

pub(super) fn key(coords: [i64; 3]) -> ChunkKey {
    ChunkKey::new(SpaceId(1), coords).unwrap()
}

pub(super) fn scene_budget() -> SceneBudget {
    SceneBudget {
        updates: 8,
        upload_bytes: usize::MAX,
        removals: 8,
    }
}

pub(super) fn await_display(app: &mut App, root: ChunkKey, view: &Arc<replica::ConfirmedView>) {
    let deadline = Instant::now() + GPU_WAIT;
    loop {
        {
            let mut display = app.world_mut().resource_mut::<NaturalDisplay>();
            display
                .advance(DisplayBudget {
                    results: 8,
                    requests: 8,
                })
                .unwrap_or_else(|error| panic!("推进 CPU 自然网格失败：{error}"));
            if let Lookup::Known(record) = display.displayed(root)
                && record.sources().matches(|source| view.snapshot(source))
            {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "45 秒内未从完整 27 Chunk 确认邻域得到 SurfaceNets 结果，issue={:?}, stats={:?}",
                display.issue(root),
                display.stats()
            );
        }
        thread::sleep(Duration::from_millis(1));
    }
}

pub(super) fn display_record(app: &App, root: ChunkKey) -> &DisplayRecord {
    let Lookup::Known(record) = app.world().resource::<NaturalDisplay>().displayed(root) else {
        panic!("确认输入已经完成 CPU 网格构建");
    };
    record
}

pub(super) fn advance_scene(app: &mut App, frame: Frame, budget: SceneBudget) -> SceneProgress {
    let world = app.world_mut();
    let mut state = SystemState::<(
        Commands,
        ResMut<NaturalDisplay>,
        ResMut<NaturalScene>,
        ResMut<TerrainResources>,
        ResMut<Assets<Mesh>>,
        ResMut<Assets<TerrainMaterial>>,
        ResMut<Assets<ShaderBuffer>>,
        ResMut<Assets<Image>>,
    )>::new(world);
    let result = {
        let (
            mut commands,
            display,
            mut scene,
            mut resources,
            mut meshes,
            mut materials,
            mut buffers,
            mut images,
        ) = state
            .get_mut(world)
            .unwrap_or_else(|error| panic!("自然场景 SystemParam 无法取得：{error}"));
        scene.advance(
            &display,
            frame,
            &mut SceneAssets {
                meshes: &mut meshes,
                materials: &mut materials,
                buffers: &mut buffers,
                images: &mut images,
            },
            &mut resources,
            &mut commands,
            budget,
        )
    };
    state.apply(world);
    result
        .unwrap_or_else(|error| panic!("自然场景 GPU 资产组推进失败：{error}"))
        .progress()
}

pub(super) fn make_active_materials_unlit(app: &mut App) {
    let handles = {
        let world = app.world_mut();
        let mut query = world.query::<(&NaturalChunk, &MeshMaterial3d<TerrainMaterial>)>();
        query
            .iter(world)
            .map(|(_, material)| material.0.clone())
            .collect::<Vec<_>>()
    };
    let world = app.world_mut();
    let mut materials = world.resource_mut::<Assets<TerrainMaterial>>();
    for handle in handles {
        let needs_update = materials.get(&handle).is_some_and(|material| {
            // 颜色校验暂时关闭灯光；只在夹具中通过反射访问实际 PBR 参数。
            !material
                .base
                .field(0)
                .unwrap()
                .try_downcast_ref::<StandardMaterial>()
                .unwrap()
                .unlit
        });
        if needs_update {
            let mut material = materials
                .get_mut(&handle)
                .expect("自然场景实体必须引用已安装材质");
            material
                .base
                .field_mut(0)
                .unwrap()
                .try_downcast_mut::<StandardMaterial>()
                .unwrap()
                .unlit = true;
        }
    }
}

pub(super) fn active_assets(
    app: &mut App,
    root: ChunkKey,
) -> (Entity, Handle<Mesh>, Handle<TerrainMaterial>) {
    let world = app.world_mut();
    let mut query = world.query::<(
        Entity,
        &NaturalChunk,
        &Mesh3d,
        &MeshMaterial3d<TerrainMaterial>,
    )>();
    query
        .iter(world)
        .find_map(|(entity, chunk, mesh, material)| {
            (chunk.0 == root).then(|| (entity, mesh.0.clone(), material.0.clone()))
        })
        .expect("指定 root 必须有真实 NaturalChunk、Mesh3d 和 TerrainMaterial")
}

pub(super) fn confirmed_view(
    root: ChunkKey,
    content: &Arc<CompiledContent>,
    generation: u8,
    sequence: u64,
    plane: Plane,
    materials: InsideMaterials,
    cube_cells: &[([u8; 3], BlockId)],
) -> Arc<replica::ConfirmedView> {
    let mut keys = Vec::with_capacity(27);
    for z in -1..=1 {
        for y in -1..=1 {
            for x in -1..=1 {
                keys.push(root.checked_offset([x, y, z]).unwrap());
            }
        }
    }
    let subscription = SubscriptionId::new(SessionId::new(Uuid::from_u128(2)), NonZeroU64::MIN);
    let batch = BatchId::new(
        subscription,
        NonZeroU64::new(sequence).expect("快照提交序号必须非零"),
    );
    let mut replica = Replica::new(
        test_run(),
        Arc::clone(content),
        subscription,
        ReplicaLimits {
            pending_batches: nonzero(2),
            chunks_per_batch: nonzero(27),
            staged_chunks: nonzero(27),
            staged_bytes: nonzero(128 * 1024 * 1024),
            rebuild_bytes: nonzero(128 * 1024 * 1024),
            confirmed_chunks: nonzero(27),
            confirmed_bytes: nonzero(128 * 1024 * 1024),
            max_wait: GPU_WAIT,
        },
    );
    let now = Instant::now();
    let commit = CommitPoint::new(test_run(), CommitSeq::new(sequence));
    replica
        .receive_control(
            ServerControl::Manifest(
                BatchManifest::new(
                    batch,
                    BatchChange::Snapshot { at: commit },
                    approval(subscription, root),
                    keys.clone(),
                )
                .unwrap(),
            ),
            now,
        )
        .unwrap();

    let field = ConfirmedField {
        plane,
        materials,
        cube_cells,
    };
    for chunk_key in keys.iter().copied() {
        let snapshot = confirmed_snapshot(root, chunk_key, generation, sequence, content, field);
        replica
            .receive_chunk(
                ChunkResult {
                    batch,
                    update: world_state::ChunkUpdate::full(snapshot),
                },
                now,
            )
            .unwrap();
    }

    let candidate = replica.prepare(now).unwrap().expect("27 块快照必须完整");
    replica.adopt(candidate, now).unwrap();
    let confirmed = Arc::clone(replica.confirmed());
    assert!(
        keys.iter()
            .all(|&chunk_key| matches!(confirmed.snapshot(chunk_key), Lookup::Known(_))),
        "曲面自然邻域的 27 块都必须来自已确认快照，Unknown 不能补空气"
    );
    confirmed
}

fn confirmed_snapshot(
    root: ChunkKey,
    chunk_key: ChunkKey,
    generation: u8,
    sequence: u64,
    content: &Arc<CompiledContent>,
    field: ConfirmedField<'_>,
) -> ChunkSnapshot {
    let chunk_origin: [i32; 3] = std::array::from_fn(|axis| {
        i32::try_from(chunk_key.coords()[axis] - root.coords()[axis]).unwrap()
            * i32::try_from(CHUNK_EDGE).unwrap()
    });
    let data = ChunkData::from_fn(|index| {
        let local = index.coords().map(i32::from);
        let relative = std::array::from_fn(|axis| chunk_origin[axis] + local[axis]);
        let signed_distance = 2 * relative[field.plane.axis()] + 1 - 2 * 8;
        let raw_density = if field.plane.positive() {
            128 + 32 * signed_distance
        } else {
            128 - 32 * signed_distance
        };
        let density = u8::try_from(raw_density.clamp(0, 255)).unwrap();
        let inside_material = field.materials.at(relative);
        let block = if chunk_key == root {
            field
                .cube_cells
                .iter()
                .find_map(|&(cell, block)| {
                    (cell == local.map(|value| u8::try_from(value).unwrap())).then_some(block)
                })
                .unwrap_or(BlockId(0))
        } else {
            BlockId(0)
        };
        VoxelSample {
            natural: NaturalSample::from_density(
                density,
                NonZeroU16::new(inside_material.0).expect("自然材料字段不能使用空气编号"),
            ),
            block,
            ..VoxelSample::AIR
        }
    });
    let mut generation_bytes = vec![generation];
    for coord in chunk_key.coords() {
        generation_bytes.extend_from_slice(&coord.to_le_bytes());
    }
    ChunkSnapshot::new(
        chunk_key,
        GenerationId::from_hash(blake3::hash(&generation_bytes)),
        ContentChunk::new(Arc::clone(content), data).unwrap(),
        if chunk_key == root {
            [
                ColumnVersion::from_commit(CommitSeq::new(sequence)),
                ColumnVersion::BASELINE,
                ColumnVersion::BASELINE,
            ]
        } else {
            [ColumnVersion::BASELINE; 3]
        },
        if chunk_key == root {
            CommitPoint::new(test_run(), CommitSeq::new(sequence))
        } else {
            CommitPoint::baseline(test_run())
        },
        column_changes(if chunk_key == root {
            [
                ColumnVersion::from_commit(CommitSeq::new(sequence)),
                ColumnVersion::BASELINE,
                ColumnVersion::BASELINE,
            ]
        } else {
            [ColumnVersion::BASELINE; 3]
        }),
    )
    .unwrap()
}
