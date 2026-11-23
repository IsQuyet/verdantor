//! 通过真实 27 Chunk 确认副本验收 Template 接触、显示来源和场景资产生命周期。

mod support;

use std::{
    collections::BTreeMap,
    fmt::Write as _,
    num::{NonZeroU16, NonZeroU64, NonZeroUsize},
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use bevy_asset::{Assets, Handle, RenderAssetUsages};
use bevy_ecs::{
    prelude::{Commands, Entity, World},
    world::CommandQueue,
};
use bevy_image::Image;
use bevy_math::DVec3;
use bevy_mesh::{Mesh, Mesh3d, VertexAttributeValues};
use bevy_pbr::MeshMaterial3d;
use bevy_reflect::{PartialReflect, ReflectRef};
use bevy_render::{
    render_asset::RenderAssets,
    render_resource::{AsBindGroupShaderType, WgpuLimits, encase},
    storage::{ShaderBuffer, ShaderBufferData},
};
use bevy_transform::components::Transform;
use content::{
    BlockState, CompiledBlock, CompiledContent, ContentChunk, PackSource, QuarterTurn, ShapeBox,
    StableName, compile,
};
use mesh::{BlockQuad, CubeFace, NaturalMethod, SurfaceGeometry};
use net::{
    BatchChange, BatchId, BatchManifest, ChunkResult, ServerControl, SessionId, SubscriptionId,
};
use rayon::{ThreadPool, ThreadPoolBuilder};
use render::{
    ContentGpuLimits, DisplayBudget, DisplayGroupId, DisplayLimits, DisplayRecord, NaturalChunk,
    NaturalDisplay, NaturalScene, NaturalView, SceneAssets, SceneBudget, SceneLimits,
    SceneProgress, ShadingMode, TerrainMaterial, TerrainResources, chunk_translation,
};
use replica::{ConfirmedView, Replica, ReplicaLimits};
use space::{CELL_EDGE_METERS, CHUNK_EDGE, ChunkKey, Frame, SpaceId};
use uuid::Uuid;
use voxel::{
    BlockId, ChunkData, ChunkIndex, ColumnKind, LiquidId, Lookup, NaturalSample, VoxelSample,
};
use world_state::{
    ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, GenerationId, RunEpoch, WorldId, WorldRun,
};

use support::{approval, column_changes};

const WAIT: Duration = Duration::from_secs(10);
const BYTES: usize = 128_000_000;
const CELL: [u8; 3] = [8; 3];
const METHODS: [NaturalMethod; 2] = [NaturalMethod::SurfaceNets, NaturalMethod::MarchingCubes];
type Triangle = [[f64; 3]; 3];
type ByteSections = BTreeMap<String, Vec<u8>>;

// 在 RenderAssetUsages::RENDER_WORLD 的提取前读取正式资产，不能为验收留下常驻 CPU 副本。
fn canonical_words(bytes: &[u8]) -> Vec<u8> {
    assert!(bytes.len().is_multiple_of(4));
    bytes
        .chunks_exact(4)
        .flat_map(|word| u32::from_ne_bytes(word.try_into().unwrap()).to_le_bytes())
        .collect()
}

fn reflected_field<'a>(value: &'a dyn PartialReflect, name: &str) -> &'a dyn PartialReflect {
    let ReflectRef::Struct(fields) = value.reflect_ref() else {
        panic!("材质的公开 Reflect 表面必须仍是结构体");
    };
    fields
        .field(name)
        .unwrap_or_else(|| panic!("材质缺少实际绑定字段 {name}"))
}

fn mesh_sections(mesh: &Mesh) -> ByteSections {
    assert_eq!(mesh.asset_usage, RenderAssetUsages::RENDER_WORLD);
    assert!(mesh.count_vertices() > 0);
    let mut sections = ByteSections::new();
    let mut layout = format!(
        "{:?}\nvertices={}\n",
        mesh.primitive_topology(),
        mesh.count_vertices()
    );
    let mut offset = 0;
    for (attribute, values) in mesh.attributes() {
        assert_eq!(
            values.len(),
            mesh.count_vertices(),
            "不能接受被 Bevy 截短的属性"
        );
        assert!(matches!(
            values,
            VertexAttributeValues::Float32x2(_)
                | VertexAttributeValues::Float32x3(_)
                | VertexAttributeValues::Uint32x2(_)
        ));
        writeln!(
            layout,
            "{} {:?} {:?} offset={offset}",
            attribute.name, attribute.id, attribute.format
        )
        .unwrap();
        offset += attribute.format.size();
        sections.insert(
            format!("attribute/{}", attribute.name),
            canonical_words(values.get_bytes()),
        );
    }
    assert_eq!(sections.len(), 5, "正式地形的五类属性必须全部导出");
    writeln!(layout, "stride={offset}\nindices=Uint32").unwrap();
    assert!(matches!(mesh.indices(), Some(bevy_mesh::Indices::U32(_))));
    let vertices = mesh.create_packed_vertex_buffer_data();
    assert_eq!(vertices.len(), mesh.get_vertex_buffer_size());
    sections.insert("mesh/layout".into(), layout.into_bytes());
    sections.insert("mesh/vertices".into(), canonical_words(&vertices));
    sections.insert(
        "mesh/indices".into(),
        canonical_words(mesh.get_index_buffer_bytes().unwrap()),
    );
    sections
}

fn material_sections(scene: &SceneFixture, material: &TerrainMaterial) -> ByteSections {
    let mut sections = ByteSections::new();
    let mut base = encase::UniformBuffer::new(Vec::new());
    base.write::<bevy_pbr::StandardMaterialUniform>(
        &material
            .base
            .as_bind_group_shader_type(&RenderAssets::default()),
    )
    .unwrap();
    sections.insert(
        "material/base_uniform".into(),
        canonical_words(&base.into_inner()),
    );
    let uniform = reflected_field(&material.extension, "uniform");
    let ReflectRef::Struct(fields) = uniform.reflect_ref() else {
        panic!("TerrainUniform 必须公开逐字段反射");
    };
    let mut uniform_bytes = Vec::new();
    for (_, field) in fields.iter_fields() {
        uniform_bytes.extend_from_slice(&field.try_downcast_ref::<u32>().unwrap().to_le_bytes());
    }
    sections.insert("material/terrain_uniform".into(), uniform_bytes);
    for name in ["surfaces", "naturals", "hard_neighbors", "influences"] {
        let handle = reflected_field(&material.extension, name)
            .try_downcast_ref::<Handle<ShaderBuffer>>()
            .unwrap();
        let buffer = scene.buffers.get(handle).expect("实际材质绑定必须存在");
        assert_eq!(buffer.asset_usage, RenderAssetUsages::RENDER_WORLD);
        let ShaderBufferData::Initialized { data, buffer_size } = &buffer.data else {
            panic!("{name} 没有实际上传字节，不能作为验收通过");
        };
        assert!(!data.is_empty());
        assert_eq!(u64::try_from(data.len()).unwrap(), *buffer_size);
        sections.insert(format!("material/{name}"), canonical_words(data));
    }
    let handle = reflected_field(&material.extension, "image")
        .try_downcast_ref::<Handle<Image>>()
        .unwrap();
    let image = scene.images.get(handle).expect("实际纹理绑定必须存在");
    assert_eq!(image.asset_usage, RenderAssetUsages::RENDER_WORLD);
    sections.insert(
        "material/image_layout".into(),
        format!(
            "{:?}\n{:?}\n{:?}\n{:?}\n",
            image.texture_descriptor,
            image.texture_view_descriptor,
            image.data_order,
            image.sampler
        )
        .into_bytes(),
    );
    let pixels = image.data.as_ref().expect("必须在提取前读取实际纹理字节");
    assert!(!pixels.is_empty());
    sections.insert("material/image".into(), pixels.clone());
    sections
}

fn encode_sections(sections: &ByteSections) -> Vec<u8> {
    // 长度定界、名称排序、32 位字均用小端，排除 Handle、指针、票号和内存计费。
    let mut bytes = b"verdantor-gpu-payload-v1\0".to_vec();
    bytes.extend_from_slice(&u64::try_from(sections.len()).unwrap().to_le_bytes());
    for (name, data) in sections {
        bytes.extend_from_slice(&u64::try_from(name.len()).unwrap().to_le_bytes());
        bytes.extend_from_slice(name.as_bytes());
        bytes.extend_from_slice(&u64::try_from(data.len()).unwrap().to_le_bytes());
        bytes.extend_from_slice(data);
    }
    bytes
}

fn assert_same_bytes(label: &str, expected: &[u8], actual: &[u8]) {
    let first_difference = expected
        .iter()
        .zip(actual)
        .position(|(left, right)| left != right)
        .or_else(|| (expected.len() != actual.len()).then_some(expected.len().min(actual.len())));
    assert!(
        first_difference.is_none(),
        "{label} 字节不同，首个偏移={first_difference:?}，基线长度={}，实际长度={}",
        expected.len(),
        actual.len()
    );
}

fn assert_mixed_contact(record: &DisplayRecord) {
    let content = record.sources().content();
    let block = content.block_state_id(&state(QuarterTurn::R0)).unwrap();
    let geometry = record.mesh().surface().unwrap().geometry();
    assert!(!geometry.indices().is_empty());
    assert!(!record.blocks().quads().is_empty());
    assert_eq!(record.materials().len(), geometry.vertices().len());
    assert!(
        (0..record.materials().len()).any(|vertex| {
            record
                .materials()
                .vertex(u32::try_from(vertex).unwrap())
                .unwrap()
                .iter()
                .filter(|influence| influence.weight() > 0.0)
                .count()
                == 3
        }),
        "确定场景必须包含三种正权重材料"
    );
    let cell = ShapeBox {
        min: [8.0; 3],
        max: [9.0; 3],
    };
    let cell_area: f64 = triangles(geometry)
        .map(|triangle| overlap_area(triangle, &cell))
        .sum();
    assert!(
        (cell_area - 0.875).abs() < 1e-10,
        "必须实际裁掉 Template 两根立柱"
    );
    for part in content.block_shape(block).unwrap().boxes() {
        let solid = ShapeBox {
            min: std::array::from_fn(|axis| part.min[axis] + f64::from(CELL[axis])),
            max: std::array::from_fn(|axis| part.max[axis] + f64::from(CELL[axis])),
        };
        assert!(triangles(geometry).all(|triangle| overlap_area(triangle, &solid) < 1e-12));
    }
}

struct ByteSnapshot {
    name: String,
    sections: ByteSections,
}

fn byte_snapshots(
    fixture: &Fixture,
    root: ChunkKey,
    view: &Arc<ConfirmedView>,
    method: NaturalMethod,
) -> Vec<ByteSnapshot> {
    let display = fixture.display(root, view, method);
    let current = record(&display, root);
    assert_eq!(current.mesh().mode(), NaturalView::Surface(method));
    assert_mixed_contact(current);
    let mut snapshots = Vec::new();
    for shading in [ShadingMode::Content, ShadingMode::Geometry] {
        let mut scene = SceneFixture::new(&display, shading);
        let progress = scene.advance(&display, Frame::from(root), budget());
        assert_eq!((progress.prepared, progress.installed), (1, 1));
        let entity = scene.entity(root);
        let (mesh, material) = scene.handles(entity);
        let mut sections = mesh_sections(scene.assets.get(&mesh).unwrap());
        sections.extend(material_sections(
            &scene,
            scene.materials.get(&material).unwrap(),
        ));
        snapshots.push(ByteSnapshot {
            name: format!("{method:?}-{shading:?}"),
            sections,
        });
    }
    assert!(display.shutdown().wait().unwrap().fault.is_none());
    snapshots
}

// 混合材料与接触裁剪的同一输入重复打包后，网格及材料载荷在两种曲面算法和着色模式下逐字节一致。
#[test]
fn packed_surface_payloads_are_byte_deterministic_with_mixed_materials_and_contact() {
    let fixture = Fixture::with_materials(&["test:rock", "test:sand", "test:soil"]);
    let root = key([0; 3]);
    let view = fixture.view(
        root,
        1,
        [ColumnVersion::BASELINE; 3],
        Some(QuarterTurn::R0),
        true,
        LiquidId(0),
    );
    for method in METHODS {
        let first = byte_snapshots(&fixture, root, &view, method);
        let second = byte_snapshots(&fixture, root, &view, method);
        for (first, second) in first.iter().zip(&second) {
            assert_eq!(first.name, second.name);
            assert_same_bytes(
                &first.name,
                &encode_sections(&first.sections),
                &encode_sections(&second.sections),
            );
        }
    }
}

// 规范载荷比较遇到字节变化、缺少末字节或多出末字节时均报告失败。
#[test]
fn canonical_payload_comparison_rejects_changed_or_missing_bytes() {
    assert!(std::panic::catch_unwind(|| assert_same_bytes("一位变化", &[0, 1], &[0, 0])).is_err());
    assert!(std::panic::catch_unwind(|| assert_same_bytes("缺少末字节", &[0, 1], &[0])).is_err());
    assert!(std::panic::catch_unwind(|| assert_same_bytes("多出末字节", &[0], &[0, 1])).is_err());
}

fn count(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).unwrap()
}

fn run() -> WorldRun {
    WorldRun {
        world: WorldId::new(Uuid::from_u128(53)),
        epoch: RunEpoch::FIRST,
    }
}

fn key(coords: [i64; 3]) -> ChunkKey {
    ChunkKey::new(SpaceId(1), coords).unwrap()
}

fn state(rotation: QuarterTurn) -> BlockState {
    BlockState {
        kind: StableName::new("test:window").unwrap(),
        rotation,
    }
}

struct Fixture {
    content: Arc<CompiledContent>,
    pool: Arc<ThreadPool>,
    materials: Vec<NonZeroU16>,
}

/// 单个场景的既定事实：根区域变化与外观锚点，逐 Chunk 构造快照时原样应用。
struct SceneRules {
    root: ChunkKey,
    columns: [ColumnVersion; 3],
    plane: bool,
    block: BlockId,
    liquid: LiquidId,
    at: CommitPoint,
}

impl Fixture {
    fn new() -> Self {
        Self::with_materials(&["test:rock"])
    }

    fn with_materials(material_names: &[&str]) -> Self {
        let mut definitions = vec![
            serde_json::json!({
                "operation": "define", "id": "test:paint",
                "definition": {"kind": "texture", "source": {
                    "kind": "solid", "size": [1, 1], "color": [90, 160, 70, 255]
                }}
            }),
            serde_json::json!({
                "operation": "define", "id": "test:water",
                "definition": {"kind": "liquid", "max_level": 1}
            }),
            serde_json::json!({
                "operation": "define", "id": "test:window_shape",
                "definition": {"kind": "shape", "boxes": [
                    {"min": [0.0, 0.0, 0.0], "max": [0.25, 1.0, 0.25]},
                    {"min": [0.75, 0.0, 0.0], "max": [1.0, 1.0, 0.25]},
                    {"min": [0.0, 0.75, 0.0], "max": [1.0, 1.0, 0.25]}
                ]}
            }),
            serde_json::json!({
                "operation": "define", "id": "test:window",
                "definition": {
                    "kind": "template", "shape": "test:window_shape",
                    "faces": ["test:surface_nx", "test:surface_px", "test:surface_ny",
                              "test:surface_py", "test:surface_nz", "test:surface_pz"],
                    "period": {"cells": 7, "repeats": 3},
                    "rotations": ["r0", "r90"],
                    "coexistence": {"natural": true, "liquid": true}
                }
            }),
        ];
        for face in ["nx", "px", "ny", "py", "nz", "pz"] {
            definitions.push(serde_json::json!({
                "operation": "define", "id": format!("test:surface_{face}"),
                "definition": {"kind": "surface", "albedo": "test:paint"}
            }));
        }
        for name in material_names {
            definitions.push(serde_json::json!({
                "operation": "define", "id": name,
                "definition": {"kind": "natural", "appearance": {
                    "sides": "test:surface_py", "period": {"cells": 7, "repeats": 3},
                    "projection_sharpness": 4.0
                }}
            }));
        }
        let source = PackSource::parse(
            r#"{"format_version":4,"id":"test","dependencies":[]}"#,
            &serde_json::to_string(&definitions).unwrap(),
        )
        .unwrap();
        let content = Arc::new(compile(&[source]).unwrap());
        let materials = material_names
            .iter()
            .map(|name| NonZeroU16::new(content.natural_id(name).unwrap().0).unwrap())
            .collect();
        Self {
            content,
            pool: Arc::new(ThreadPoolBuilder::new().num_threads(1).build().unwrap()),
            materials,
        }
    }

    /// 构造单个 Chunk 的场景快照：平地密度只落在根 Chunk，旋转方块与液体也只锚定根。
    fn scene_snapshot(&self, chunk: ChunkKey, rules: &SceneRules) -> ChunkSnapshot {
        let offset = std::array::from_fn::<_, 3, _>(|axis| {
            (chunk.coords()[axis] - rules.root.coords()[axis]) * CHUNK_EDGE
        });
        let data = ChunkData::from_fn(|index| {
            let coords = index.coords();
            // 密度取样于格心，完整边带共享 y=8.625 的真实平面，不把格索引当角点。
            let y = offset[1] + i64::from(coords[1]);
            let x = offset[0] + i64::from(coords[0]);
            let material = match x.rem_euclid(8) {
                0 => 0,
                1 => 1,
                _ => 2,
            } % self.materials.len();
            let density = u8::try_from((128 + 32 * (2 * y + 1) - 552).clamp(0, 255)).unwrap();
            VoxelSample {
                natural: if rules.plane {
                    NaturalSample::from_density(density, self.materials[material])
                } else {
                    NaturalSample::AIR
                },
                block: if chunk == rules.root && coords == CELL {
                    rules.block
                } else {
                    BlockId(0)
                },
                liquid: if chunk == rules.root && coords == [2, 20, 2] {
                    rules.liquid
                } else {
                    LiquidId(0)
                },
            }
        });
        let is_root = chunk == rules.root;
        let versions = if is_root {
            rules.columns
        } else {
            [ColumnVersion::BASELINE; 3]
        };
        ChunkSnapshot::new(
            chunk,
            GenerationId::from_hash(blake3::hash(b"template-scene-generation")),
            ContentChunk::new(Arc::clone(&self.content), data).unwrap(),
            versions,
            if is_root {
                rules.at
            } else {
                CommitPoint::baseline(run())
            },
            column_changes(versions),
        )
        .unwrap()
    }

    fn view(
        &self,
        root: ChunkKey,
        sequence: u64,
        columns: [ColumnVersion; 3],
        rotation: Option<QuarterTurn>,
        plane: bool,
        liquid: LiquidId,
    ) -> Arc<ConfirmedView> {
        let keys = (-1..=1)
            .flat_map(|z| (-1..=1).flat_map(move |y| (-1..=1).map(move |x| [x, y, z])))
            .map(|offset| root.checked_offset(offset).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(keys.len(), 27);
        let subscription =
            SubscriptionId::new(SessionId::new(Uuid::from_u128(54)), NonZeroU64::MIN);
        let batch = BatchId::new(subscription, NonZeroU64::new(sequence).unwrap());
        let mut replica = Replica::new(
            run(),
            Arc::clone(&self.content),
            subscription,
            ReplicaLimits {
                pending_batches: count(2),
                chunks_per_batch: count(27),
                staged_chunks: count(27),
                staged_bytes: count(BYTES),
                rebuild_bytes: count(BYTES),
                confirmed_chunks: count(27),
                confirmed_bytes: count(BYTES),
                max_wait: WAIT,
            },
        );
        let now = Instant::now();
        let at = CommitPoint::new(run(), CommitSeq::new(sequence));
        replica
            .receive_control(
                ServerControl::Manifest(
                    BatchManifest::new(
                        batch,
                        BatchChange::Snapshot { at },
                        approval(subscription, root),
                        keys.clone(),
                    )
                    .unwrap(),
                ),
                now,
            )
            .unwrap();
        let block = rotation.map_or(BlockId(0), |turn| {
            self.content.block_state_id(&state(turn)).unwrap()
        });
        let rules = SceneRules {
            root,
            columns,
            plane,
            block,
            liquid,
            at,
        };
        for &chunk in &keys {
            let snapshot = self.scene_snapshot(chunk, &rules);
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
        let candidate = replica
            .prepare(now)
            .unwrap()
            .expect("27 Chunk 确认事务必须完整");
        replica.adopt(candidate, now).unwrap();
        let view = Arc::clone(replica.confirmed());
        assert!(
            keys.iter()
                .all(|&chunk| matches!(view.snapshot(chunk), Lookup::Known(_)))
        );
        view
    }

    fn display(
        &self,
        root: ChunkKey,
        view: &Arc<ConfirmedView>,
        method: NaturalMethod,
    ) -> NaturalDisplay {
        let mut display = NaturalDisplay::new(
            run(),
            Arc::clone(&self.pool),
            DisplayLimits {
                max_targets: count(1),
                max_in_flight: count(1),
                max_input_bytes: count(BYTES),
                max_meshes: count(1),
                max_mesh_bytes: count(BYTES),
                max_build_bytes: count(BYTES),
            },
        );
        display.set_mode(NaturalView::Surface(method)).unwrap();
        display
            .set_targets(DisplayGroupId(0), root, &[root], Arc::clone(view))
            .unwrap();
        await_record(&mut display, root, view);
        display
    }
}

fn record(display: &NaturalDisplay, root: ChunkKey) -> &DisplayRecord {
    let Lookup::Known(record) = display.displayed(root) else {
        panic!("目标必须已有真实后台显示结果");
    };
    record
}

fn await_record(display: &mut NaturalDisplay, root: ChunkKey, view: &Arc<ConfirmedView>) {
    let deadline = Instant::now() + WAIT;
    loop {
        display
            .advance(DisplayBudget {
                results: 8,
                requests: 8,
            })
            .unwrap();
        if let Lookup::Known(record) = display.displayed(root)
            && record.sources().matches(|chunk| view.snapshot(chunk))
        {
            return;
        }
        assert!(Instant::now() < deadline, "Template 显示结果未及时完成");
        thread::sleep(Duration::from_millis(1));
    }
}

fn budget() -> SceneBudget {
    SceneBudget {
        updates: 8,
        upload_bytes: usize::MAX,
        removals: 0,
    }
}

struct SceneFixture {
    scene: NaturalScene,
    assets: Assets<Mesh>,
    materials: Assets<TerrainMaterial>,
    buffers: Assets<ShaderBuffer>,
    images: Assets<Image>,
    resources: TerrainResources,
    world: World,
}

impl SceneFixture {
    fn new(display: &NaturalDisplay, shading: ShadingMode) -> Self {
        Self {
            scene: NaturalScene::new(
                display,
                shading,
                SceneLimits {
                    max_meshes: count(4),
                    max_asset_bytes: count(BYTES),
                },
            ),
            assets: Assets::default(),
            materials: Assets::default(),
            buffers: Assets::default(),
            images: Assets::default(),
            resources: TerrainResources::new(
                ContentGpuLimits::new(count(BYTES), count(2), &WgpuLimits::default()).unwrap(),
            ),
            world: World::new(),
        }
    }

    fn advance(
        &mut self,
        display: &NaturalDisplay,
        frame: Frame,
        budget: SceneBudget,
    ) -> SceneProgress {
        let mut queue = CommandQueue::default();
        let progress = self
            .scene
            .advance(
                display,
                frame,
                &mut SceneAssets {
                    meshes: &mut self.assets,
                    materials: &mut self.materials,
                    buffers: &mut self.buffers,
                    images: &mut self.images,
                },
                &mut self.resources,
                &mut Commands::new(&mut queue, &self.world),
                budget,
            )
            .unwrap();
        queue.apply(&mut self.world);
        progress
    }

    fn reclaim_one(&mut self, display: &NaturalDisplay, root: ChunkKey) -> SceneProgress {
        self.advance(
            display,
            Frame::from(root),
            SceneBudget {
                removals: 1,
                ..budget()
            },
        )
    }

    fn entity(&mut self, root: ChunkKey) -> Entity {
        self.world
            .query::<(Entity, &NaturalChunk)>()
            .iter(&self.world)
            .find_map(|(entity, chunk)| (chunk.0 == root).then_some(entity))
            .expect("场景必须安装真实 Template 实体")
    }

    fn handles(&self, entity: Entity) -> (Handle<Mesh>, Handle<TerrainMaterial>) {
        (
            self.world.get::<Mesh3d>(entity).unwrap().0.clone(),
            self.world
                .get::<MeshMaterial3d<TerrainMaterial>>(entity)
                .unwrap()
                .0
                .clone(),
        )
    }
}

fn triangles(geometry: &SurfaceGeometry) -> impl Iterator<Item = Triangle> + '_ {
    geometry.indices().chunks_exact(3).map(|indices| {
        [indices[0], indices[1], indices[2]]
            .map(|index| geometry.vertices()[usize::try_from(index).unwrap()].position())
    })
}

fn area(triangle: Triangle) -> f64 {
    let [a, b, c] = triangle.map(DVec3::from_array);
    (b - a).cross(c - a).length() * 0.5
}

// 独立验收 oracle：逐半空间裁出实际三角形与闭盒的交集面积，不只检查顶点或质心。
fn overlap_area(triangle: Triangle, solid: &ShapeBox) -> f64 {
    let mut polygon = triangle.to_vec();
    for axis in 0..3 {
        for (boundary, sign) in [(solid.min[axis], 1.0), (solid.max[axis], -1.0)] {
            let mut output = Vec::new();
            for edge in 0..polygon.len() {
                let a = polygon[edge];
                let b = polygon[(edge + 1) % polygon.len()];
                let da = sign * (a[axis] - boundary);
                let db = sign * (b[axis] - boundary);
                if da >= 0.0 {
                    output.push(a);
                }
                if (da < 0.0 && db > 0.0) || (da > 0.0 && db < 0.0) {
                    let t = da / (da - db);
                    let mut point = std::array::from_fn(|i| a[i] + t * (b[i] - a[i]));
                    point[axis] = boundary;
                    output.push(point);
                }
            }
            polygon = output;
        }
    }
    (1..polygon.len().saturating_sub(1))
        .map(|i| area([polygon[0], polygon[i], polygon[i + 1]]))
        .sum()
}

fn quad_positions(quad: &BlockQuad) -> [[f64; 3]; 6] {
    let [u, v] = quad.axes();
    let [width, height] = quad.size();
    [
        [0.0, 0.0],
        [width, 0.0],
        [width, height],
        [0.0, 0.0],
        [width, height],
        [0.0, height],
    ]
    .map(|[du, dv]| {
        let mut point = quad.origin();
        point[u] += du;
        point[v] += dv;
        point
    })
}

fn local_meters(point: [f64; 3]) -> [f32; 3] {
    (DVec3::from_array(point) * CELL_EDGE_METERS)
        .as_vec3()
        .to_array()
}

fn positions(mesh: &Mesh) -> &[[f32; 3]] {
    mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        .unwrap()
        .as_float3()
        .unwrap()
}

#[expect(
    clippy::float_cmp,
    reason = "此夹具只有一种自然材料，完整分布必须是可精确表达的单位权重，不能以容差掩盖遗漏"
)]
fn assert_natural_contact(
    record: &DisplayRecord,
    solids: &[ShapeBox],
    hole: &ShapeBox,
    cell: &ShapeBox,
) {
    let geometry = record.mesh().surface().unwrap().geometry();
    assert!(!geometry.indices().is_empty());
    assert_eq!(record.materials().len(), geometry.vertices().len());
    for vertex in 0..record.materials().len() {
        let influences = record
            .materials()
            .vertex(u32::try_from(vertex).unwrap())
            .unwrap();
        assert_eq!(influences.len(), 1);
        assert_eq!(
            influences[0].material(),
            record.sources().content().natural_id("test:rock").unwrap()
        );
        assert_eq!(influences[0].weight(), 1.0);
    }
    for triangle in triangles(geometry) {
        assert!(area(triangle) > 0.0);
        assert!(
            triangle
                .iter()
                .all(|point| (point[1] - 8.625).abs() < 1e-12)
        );
        for solid in solids {
            assert!(
                overlap_area(triangle, solid) < 1e-12,
                "自然面穿入 Template：{triangle:?}"
            );
        }
    }
    let cell_area = triangles(geometry)
        .map(|t| overlap_area(t, cell))
        .sum::<f64>();
    let hole_area = triangles(geometry)
        .map(|t| overlap_area(t, hole))
        .sum::<f64>();
    assert!(
        (cell_area - 0.875).abs() < 1e-10,
        "同格应只裁掉两根立柱，实际面积 {cell_area}"
    );
    assert!(
        (hole_area - 0.125).abs() < 1e-10,
        "开口中的自然面必须完整保留"
    );
}

#[expect(
    clippy::float_cmp,
    reason = "夹具采用可精确表达的四分格坐标与二进制有理面积，外露面一致性和开口零覆盖必须严格成立"
)]
fn assert_template_surfaces(record: &DisplayRecord, block: BlockId, hole_interior: &ShapeBox) {
    let content = record.sources().content();
    let shape = content.block_shape(block).unwrap();
    let CompiledBlock::Template(template) = content.block(block).unwrap() else {
        panic!("必须解释为 Template");
    };
    assert_eq!(record.blocks().quads().len(), shape.surface_patches().len());
    for patch in shape.surface_patches() {
        let face = CubeFace::ALL[2 * patch.axis + usize::from(patch.positive)];
        let [u, v] = face.axes();
        let origin: [f64; 3] = std::array::from_fn(|axis| patch.min[axis] + f64::from(CELL[axis]));
        let size = [patch.max[u] - patch.min[u], patch.max[v] - patch.min[v]];
        assert!(
            record.blocks().quads().iter().any(|quad| {
                quad.face() == face && quad.origin() == origin && quad.size() == size
            }),
            "场景硬几何遗漏实际外露面：{patch:?}"
        );
    }
    let mut face_areas = [0.0; 6];
    for quad in record.blocks().quads() {
        let face = CubeFace::ALL
            .iter()
            .position(|&face| face == quad.face())
            .unwrap();
        assert_eq!(quad.surface(), template.faces()[face]);
        assert_eq!(quad.period(), template.period());
        face_areas[face] += quad.size().into_iter().product::<f64>();
        for triangle in quad_positions(quad).chunks_exact(3) {
            assert_eq!(
                overlap_area([triangle[0], triangle[1], triangle[2]], hole_interior),
                0.0
            );
        }
    }
    assert_eq!(face_areas, [0.4375, 0.4375, 0.25, 0.25, 0.625, 0.625]);
}

fn assert_projected_positions(mesh: &Mesh, natural: &[[f32; 3]], hard: &[[f32; 3]]) {
    let actual = positions(mesh);
    let indices: Vec<_> = mesh.indices().unwrap().iter().collect();
    let expanded: Vec<_> = indices.iter().map(|&index| actual[index]).collect();
    assert_eq!(&expanded[..natural.len()], natural);
    assert_eq!(&expanded[natural.len()..], hard);
    assert_eq!(indices.len(), natural.len() + hard.len());
    assert!(actual.len() < expanded.len());
}

// 同格自然与template在sn和mc保留真实接触开口并以相同几何安装内容场景。
#[test]
fn natural_template_contact_preserves_openings_and_scene_geometry_in_both_methods() {
    let fixture = Fixture::new();
    let root = key([0; 3]);
    let block = fixture
        .content
        .block_state_id(&state(QuarterTurn::R0))
        .unwrap();
    let view = fixture.view(
        root,
        1,
        [ColumnVersion::BASELINE; 3],
        Some(QuarterTurn::R0),
        true,
        LiquidId(0),
    );
    let Lookup::Known(snapshot) = view.snapshot(root) else {
        panic!("root 已确认");
    };
    let sample = snapshot
        .data()
        .data()
        .get(ChunkIndex::from_coords(CELL).unwrap());
    assert_eq!(sample.block, block);
    assert!(sample.natural.is_inside());
    let shape = fixture.content.block_shape(block).unwrap();
    let solids = shape
        .boxes()
        .iter()
        .map(|part| ShapeBox {
            min: std::array::from_fn(|axis| part.min[axis] + f64::from(CELL[axis])),
            max: std::array::from_fn(|axis| part.max[axis] + f64::from(CELL[axis])),
        })
        .collect::<Vec<_>>();
    let hole = ShapeBox {
        min: [8.25, 8.0, 8.0],
        max: [8.75, 8.75, 8.25],
    };
    let hole_interior = ShapeBox {
        min: [8.3125, 8.0625, 8.0],
        max: [8.6875, 8.6875, 8.25],
    };
    let cell = ShapeBox {
        min: [8.0; 3],
        max: [9.0; 3],
    };

    for method in METHODS {
        let display = fixture.display(root, &view, method);
        let current = record(&display, root);
        assert!(current.sources().matches(|chunk| view.snapshot(chunk)));
        assert!(Arc::ptr_eq(current.sources().content(), &fixture.content));
        assert_eq!(current.mesh().mode(), NaturalView::Surface(method));
        let geometry = current.mesh().surface().unwrap().geometry();
        assert_natural_contact(current, &solids, &hole, &cell);
        assert_template_surfaces(current, block, &hole_interior);
        let natural_positions = triangles(geometry)
            .flatten()
            .map(local_meters)
            .collect::<Vec<_>>();
        let hard_positions = current
            .blocks()
            .quads()
            .iter()
            .flat_map(quad_positions)
            .map(local_meters)
            .collect::<Vec<_>>();
        assert!(!natural_positions.is_empty() && !hard_positions.is_empty());
        let mut reference = None;
        for shading in [ShadingMode::Content, ShadingMode::Geometry] {
            let mut scene = SceneFixture::new(&display, shading);
            let progress = scene.advance(&display, Frame::from(root), budget());
            assert_eq!((progress.prepared, progress.installed), (1, 1));
            let entity = scene.entity(root);
            let (mesh_handle, material_handle) = scene.handles(entity);
            assert!(scene.materials.get(&material_handle).is_some());
            let mesh = scene.assets.get(&mesh_handle).unwrap();
            assert_projected_positions(mesh, &natural_positions, &hard_positions);
            if let Some((old_positions, old_normals, old_indices)) = &reference {
                assert_eq!(
                    mesh.attribute(Mesh::ATTRIBUTE_POSITION),
                    Some(old_positions)
                );
                assert_eq!(mesh.attribute(Mesh::ATTRIBUTE_NORMAL), Some(old_normals));
                assert_eq!(
                    mesh.indices().unwrap().iter().collect::<Vec<_>>(),
                    *old_indices
                );
            } else {
                reference = Some((
                    mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap().clone(),
                    mesh.attribute(Mesh::ATTRIBUTE_NORMAL).unwrap().clone(),
                    mesh.indices().unwrap().iter().collect::<Vec<_>>(),
                ));
            }
        }
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}

// 旋转按方块来源换票保留外部旧arc而液体不重建且移除后回收template资产。
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "同一显示实例连续经历旋转、液体更新和移除，保留票号、外部旧 Arc 与资产组的跨阶段断言便于完整核查"
)]
fn template_rotation_rebuilds_preserves_old_arcs_and_ignores_liquid_changes() {
    let fixture = Fixture::new();
    let root = key([0; 3]);
    let original = fixture.view(
        root,
        1,
        [ColumnVersion::BASELINE; 3],
        Some(QuarterTurn::R0),
        false,
        LiquidId(0),
    );
    let mut display = fixture.display(root, &original, NaturalMethod::SurfaceNets);
    let old = Arc::new(record(&display, root).clone());
    let old_quads = old.blocks().quads().to_vec();
    let old_mesh = Arc::clone(old.mesh());
    let mut scene = SceneFixture::new(&display, ShadingMode::Content);
    scene.advance(&display, Frame::from(root), budget());
    let entity = scene.entity(root);
    let (old_asset, old_material) = scene.handles(entity);
    let old_positions = positions(scene.assets.get(&old_asset).unwrap()).to_vec();
    let r0 = fixture
        .content
        .block_state_id(&state(QuarterTurn::R0))
        .unwrap();
    let r90 = fixture
        .content
        .block_state_id(&state(QuarterTurn::R90))
        .unwrap();
    assert_ne!(r0, r90);
    assert_ne!(
        fixture.content.block_shape(r0).unwrap(),
        fixture.content.block_shape(r90).unwrap()
    );
    let rotated_columns = [
        ColumnVersion::BASELINE,
        ColumnVersion::from_commit(CommitSeq::new(2)),
        ColumnVersion::BASELINE,
    ];
    let rotated = fixture.view(
        root,
        2,
        rotated_columns,
        Some(QuarterTurn::R90),
        false,
        LiquidId(0),
    );
    let Lookup::Known(initial_chunk) = original.snapshot(root) else {
        panic!("初始 root 已确认");
    };
    let Lookup::Known(rotated_chunk) = rotated.snapshot(root) else {
        panic!("旋转 root 已确认");
    };
    let index = ChunkIndex::from_coords(CELL).unwrap();
    assert_eq!(initial_chunk.data().data().get(index).block, r0);
    assert_eq!(rotated_chunk.data().data().get(index).block, r90);
    assert!(initial_chunk.same_column(rotated_chunk, ColumnKind::Natural));
    assert!(initial_chunk.same_column(rotated_chunk, ColumnKind::Liquid));
    assert!(!initial_chunk.same_column(rotated_chunk, ColumnKind::Block));
    assert!(!old.sources().matches(|chunk| rotated.snapshot(chunk)));
    assert!(
        old.mesh()
            .surface()
            .unwrap()
            .geometry()
            .indices()
            .is_empty()
    );
    assert!(
        old.mesh()
            .sources()
            .matches(|chunk| rotated.snapshot(chunk))
    );
    assert!(
        !old.blocks()
            .sources()
            .matches(|chunk| rotated.snapshot(chunk))
    );
    display
        .set_targets(DisplayGroupId(0), root, &[root], Arc::clone(&rotated))
        .unwrap();
    await_record(&mut display, root, &rotated);
    let current = record(&display, root);
    assert!(current.ticket().value() > old.ticket().value());
    assert!(current.sources().matches(|chunk| rotated.snapshot(chunk)));
    assert!(!current.sources().matches(|chunk| original.snapshot(chunk)));
    assert_ne!(current.blocks().quads(), old_quads);
    assert_eq!(old.blocks().quads(), old_quads);
    assert!(Arc::ptr_eq(old.mesh(), &old_mesh));
    assert!(old.sources().matches(|chunk| original.snapshot(chunk)));
    let ticket = current.ticket();
    let quads = current.blocks().quads().to_vec();
    scene.advance(&display, Frame::from(root), budget());
    let (rotated_asset, rotated_material) = scene.handles(entity);
    assert_ne!(rotated_asset, old_asset);
    assert_ne!(rotated_material, old_material);
    assert_eq!(
        positions(scene.assets.get(&old_asset).unwrap()),
        old_positions
    );
    assert_ne!(
        positions(scene.assets.get(&rotated_asset).unwrap()),
        old_positions
    );
    assert_eq!(scene.scene.stats().retired, 1);
    assert_eq!(scene.reclaim_one(&display, root).removed, 1);
    assert!(scene.assets.get(&old_asset).is_none());
    assert!(scene.materials.get(&old_material).is_none());

    let wet = fixture.view(
        root,
        3,
        [
            rotated_columns[0],
            rotated_columns[1],
            ColumnVersion::from_commit(CommitSeq::new(3)),
        ],
        Some(QuarterTurn::R90),
        false,
        LiquidId(1),
    );
    let Lookup::Known(wet_chunk) = wet.snapshot(root) else {
        panic!("液体更新 root 已确认");
    };
    assert!(rotated_chunk.same_column(wet_chunk, ColumnKind::Natural));
    assert!(rotated_chunk.same_column(wet_chunk, ColumnKind::Block));
    assert!(!rotated_chunk.same_column(wet_chunk, ColumnKind::Liquid));
    assert_eq!(
        wet_chunk
            .data()
            .data()
            .get(ChunkIndex::from_coords([2, 20, 2]).unwrap())
            .liquid,
        LiquidId(1)
    );
    assert!(
        record(&display, root)
            .sources()
            .matches(|chunk| wet.snapshot(chunk))
    );
    display
        .set_targets(DisplayGroupId(0), root, &[root], Arc::clone(&wet))
        .unwrap();
    let progress = display
        .advance(DisplayBudget {
            results: 8,
            requests: 8,
        })
        .unwrap();
    assert_eq!(progress.submitted, 0);
    assert_eq!(display.stats().in_flight, 0);
    assert_eq!(record(&display, root).ticket(), ticket);
    assert_eq!(record(&display, root).blocks().quads(), quads);
    assert_eq!(
        scene.advance(&display, Frame::from(root), budget()),
        SceneProgress::default()
    );
    assert_eq!(
        scene.handles(entity),
        (rotated_asset.clone(), rotated_material.clone())
    );

    let removed = fixture.view(
        root,
        4,
        [
            rotated_columns[0],
            ColumnVersion::from_commit(CommitSeq::new(4)),
            ColumnVersion::from_commit(CommitSeq::new(3)),
        ],
        None,
        false,
        LiquidId(1),
    );
    display
        .set_targets(DisplayGroupId(0), root, &[root], Arc::clone(&removed))
        .unwrap();
    await_record(&mut display, root, &removed);
    assert!(record(&display, root).blocks().quads().is_empty());
    assert!(record(&display, root).ticket().value() > ticket.value());
    assert_eq!(
        scene
            .advance(&display, Frame::from(root), budget())
            .installed,
        1
    );
    assert!(scene.world.get_entity(entity).is_err());
    assert_eq!(scene.scene.stats().retired, 1);
    assert!(scene.assets.get(&rotated_asset).is_some());
    assert_eq!(scene.reclaim_one(&display, root).removed, 1);
    assert!(scene.assets.get(&rotated_asset).is_none());
    assert!(scene.materials.get(&rotated_material).is_none());
    assert_eq!(
        (
            scene.assets.len(),
            scene.materials.len(),
            scene.buffers.len(),
            scene.images.len()
        ),
        (0, 0, 0, 0)
    );
    assert_eq!(
        (
            scene.scene.stats().visible_meshes,
            scene.scene.stats().asset_bytes,
            scene.resources.content_count()
        ),
        (0, 0, 0)
    );
    assert_eq!(old.blocks().quads(), old_quads);
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}

// 同一远坐标root换frame只更新transform且真实template网格uv保持世界周期。
#[test]
#[expect(
    clippy::float_cmp,
    reason = "参考系的整数格差乘半米尺度可精确表达，重定位结果必须严格等于预期坐标"
)]
fn far_template_reanchoring_only_changes_transforms_and_preserves_world_uv_phase() {
    let fixture = Fixture::new();
    let root = key([
        7 * (1_i64 << 50) + 5,
        -(1_i64 << 49) + 3,
        (1_i64 << 50) + 11,
    ]);
    let view = fixture.view(
        root,
        1,
        [ColumnVersion::BASELINE; 3],
        Some(QuarterTurn::R90),
        false,
        LiquidId(0),
    );
    let display = fixture.display(root, &view, NaturalMethod::MarchingCubes);
    let mut scene = SceneFixture::new(&display, ShadingMode::Content);
    let frame = Frame::from(root);
    scene.advance(&display, frame, budget());
    let entity = scene.entity(root);
    let handles = scene.handles(entity);
    let ticket = record(&display, root).ticket();
    let before = *scene.world.get::<Transform>(entity).unwrap();
    let mesh = scene.assets.get(&handles.0).unwrap();
    let old_positions = mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap().clone();
    let old_uvs = mesh.attribute(Mesh::ATTRIBUTE_UV_0).unwrap().clone();
    let VertexAttributeValues::Float32x2(uvs) = &old_uvs else {
        panic!("真实 UV 必须为 float2");
    };
    let expanded: Vec<_> = mesh
        .indices()
        .unwrap()
        .iter()
        .map(|index| uvs[index])
        .collect();
    assert_eq!(
        expanded.len(),
        record(&display, root).blocks().quads().len() * 6
    );
    assert!(!uvs.is_empty());
    assert!(uvs.len() < expanded.len());
    for (quad, actual) in record(&display, root)
        .blocks()
        .quads()
        .iter()
        .zip(expanded.chunks_exact(6))
    {
        let texture_axes = quad.axes();
        for (point, uv) in quad_positions(quad).into_iter().zip(actual) {
            for component in 0..2 {
                let axis = texture_axes[component];
                let residue = (i128::from(root.origin().coords[axis]) * 3).rem_euclid(7);
                let expected =
                    f64::from(u32::try_from(residue).unwrap()) / 7.0 + point[axis] * 3.0 / 7.0;
                assert!(
                    (f64::from(uv[component]) - expected).abs() < 0.000_002,
                    "远坐标 UV 相位不符：{uv:?}, {expected}"
                );
            }
        }
        assert!(
            (f64::from(actual[1][0] - actual[0][0]) - quad.size()[0] * 3.0 / 7.0).abs() < 0.000_002
        );
        assert!(
            (f64::from(actual[2][1] - actual[1][1]) - quad.size()[1] * 3.0 / 7.0).abs() < 0.000_002
        );
    }
    let shifted = Frame::from(root.checked_offset([2, -1, 1]).unwrap());
    assert_eq!(
        scene.advance(&display, shifted, budget()),
        SceneProgress::default()
    );
    assert_eq!(scene.entity(root), entity);
    assert_eq!(scene.handles(entity), handles);
    assert_eq!(record(&display, root).ticket(), ticket);
    let after = scene.world.get::<Transform>(entity).unwrap();
    assert_ne!(before.translation, after.translation);
    assert_eq!(after.translation, chunk_translation(shifted, root).unwrap());
    assert_eq!(after.translation.to_array(), [-32.0, 16.0, -16.0]);
    assert_eq!(after.rotation, before.rotation);
    assert_eq!(after.scale, before.scale);
    let mesh = scene.assets.get(&handles.0).unwrap();
    assert_eq!(
        mesh.attribute(Mesh::ATTRIBUTE_POSITION),
        Some(&old_positions)
    );
    assert_eq!(mesh.attribute(Mesh::ATTRIBUTE_UV_0), Some(&old_uvs));
    assert_eq!(
        (
            scene.assets.len(),
            scene.materials.len(),
            scene.resources.content_count()
        ),
        (1, 1, 1)
    );
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}
