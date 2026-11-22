//! scoped 订阅器核实真实提取阶段与空结果，保持几何和预算语义。

use std::{
    fmt::Write,
    sync::{Arc, Mutex},
};

use content::ContentChunk;
use mesh::{
    BlockNeighborhood, BlockScratch, ChunkNeighborhood, MeshError, SurfaceScratch, block_mesh,
    surface_nets,
};
use tracing::{
    Event, Subscriber,
    field::{Field, Visit},
    span::{Attributes, Id},
};
use tracing_subscriber::{
    Layer,
    layer::{Context, SubscriberExt},
};
use voxel::{ChunkData, Lookup, VoxelSample};
use world_state::{ChunkSnapshot, GenerationId};

use super::fixtures::{natural_content, root, run};

#[derive(Clone, Default)]
struct Capture(Arc<Mutex<String>>);

struct Fields(String);
impl Visit for Fields {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        write!(self.0, " {}={value:?}", field.name()).unwrap();
    }
}

impl<S: Subscriber> Layer<S> for Capture {
    fn register_callsite(
        &self,
        metadata: &'static tracing::Metadata<'static>,
    ) -> tracing::subscriber::Interest {
        writeln!(
            self.0.lock().unwrap(),
            "registered {} thread={:?}",
            metadata.name(),
            std::thread::current().id()
        )
        .unwrap();
        tracing::subscriber::Interest::always()
    }

    fn on_new_span(&self, attrs: &Attributes<'_>, _: &Id, _: Context<'_, S>) {
        let mut fields = Fields(attrs.metadata().name().to_owned());
        attrs.record(&mut fields);
        writeln!(self.0.lock().unwrap(), "{}", fields.0).unwrap();
    }

    fn on_event(&self, event: &Event<'_>, _: Context<'_, S>) {
        let mut fields = Fields(String::new());
        event.record(&mut fields);
        writeln!(self.0.lock().unwrap(), "{}", fields.0).unwrap();
    }
}

// 实际 Brick 全空气证明跳过计数及填充，完成记录、自然准备与预算拒绝保持。
#[test]
fn scoped_profile_preserves_empty_geometry_and_budget_rejection() {
    // 锁定的 tracing-core 0.1.36 单 dispatcher 快路径使用注册线程的当前订阅器。
    // 保留第二个注册者，让并发无订阅线程首次注册 callsite 时也合并 scoped 订阅器的兴趣。
    let _unscoped_interest = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let capture = Capture::default();
    let subscriber = tracing_subscriber::registry().with(capture.clone());
    let content = natural_content();
    let lookup = |key| {
        Lookup::Known(ChunkSnapshot::baseline(
            run(),
            key,
            GenerationId::from_hash(blake3::hash(b"profiling")),
            ContentChunk::new(Arc::clone(&content), ChunkData::uniform(VoxelSample::AIR)).unwrap(),
        ))
    };
    let blocks = BlockNeighborhood::gather(root(), lookup).unwrap();
    let input = ChunkNeighborhood::gather(root(), lookup).unwrap();
    tracing::subscriber::with_default(subscriber, || {
        let mesh = block_mesh(
            &blocks,
            &mut BlockScratch::default(),
            usize::MAX,
            usize::MAX,
        )
        .unwrap();
        assert!(mesh.quads().is_empty());
        assert!(!mesh.sources().is_empty());
        assert!(matches!(
            block_mesh(&blocks, &mut BlockScratch::default(), 0, usize::MAX),
            Err(MeshError::OutputBytes { limit: 0, .. })
        ));
        assert!(
            tracing::dispatcher::get_default(|dispatch| dispatch
                .downcast_ref::<Capture>()
                .is_some()),
            "提取前 scoped dispatcher 已丢失"
        );
        assert!(
            tracing::enabled!(target: "verdantor::profiling", tracing::Level::INFO),
            "提取前 INFO 已禁用"
        );
        let mesh = surface_nets(&input, &mut SurfaceScratch::default()).unwrap();
        assert!(mesh.geometry().indices().is_empty());
    });
    let text = capture.0.lock().unwrap().clone();
    for stage in [
        "mesh.blocks.complete",
        "mesh.surface_nets.prepare",
        "mesh.surface_nets.complete",
    ] {
        let line = text
            .lines()
            .find(|line| line.contains(stage) && !line.starts_with("registered "))
            .unwrap_or_else(|| panic!("缺少 {stage}: {text}"));
        assert!(
            line.contains(&format!("key={:?}", root())),
            "当前阶段缺少真实 key: {line}"
        );
    }
    assert!(text.contains("empty=true"), "缺少空结果: {text}");
    assert!(text.contains("fill_skipped=true"), "缺少跳填充分支: {text}");
    assert!(text.contains("air_proven=true"), "缺少实际空气证明: {text}");
    assert!(
        !text
            .lines()
            .any(|line| line.starts_with("mesh.blocks.count")),
        "空气证明后执行了计数: {text}"
    );
    assert!(
        !text
            .lines()
            .any(|line| line.starts_with("mesh.blocks.fill")),
        "空结果执行了填充: {text}"
    );
}

// 实体证明回退完整计数；全遮挡保留零计数分支，外露实体仍执行填充。
#[test]
fn scoped_profile_distinguishes_air_proof_fallback_count_and_fill() {
    let _interest = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let pack = content::PackSource::parse(
        &format!(r#"{{"format_version":{},"id":"test","dependencies":[]}}"#, content::SOURCE_FORMAT_VERSION),
        r#"[
            {"operation":"define","id":"test:paint","definition":{"kind":"texture","source":{"kind":"solid","size":[1,1],"color":[128,64,32,255]}}},
            {"operation":"define","id":"test:surface","definition":{"kind":"surface","albedo":"test:paint"}},
            {"operation":"define","id":"test:cube","definition":{"kind":"cube","faces":["test:surface","test:surface","test:surface","test:surface","test:surface","test:surface"],"period":{"cells":1,"repeats":1}}}
        ]"#,
    ).unwrap();
    let content = Arc::new(content::compile(&[pack]).unwrap());
    let cube = content.block_id("test:cube").unwrap();
    for occluded in [false, true] {
        let blocks = BlockNeighborhood::gather_faces(root(), |key| {
            Lookup::Known(ChunkSnapshot::baseline(
                run(),
                key,
                GenerationId::from_hash(blake3::hash(b"profiling-fallback")),
                ContentChunk::new(
                    Arc::clone(&content),
                    ChunkData::uniform(VoxelSample {
                        block: if occluded || key == root() {
                            cube
                        } else {
                            voxel::BlockId(0)
                        },
                        ..VoxelSample::AIR
                    }),
                )
                .unwrap(),
            ))
        })
        .unwrap();
        let capture = Capture::default();
        let subscriber = tracing_subscriber::registry().with(capture.clone());
        tracing::subscriber::with_default(subscriber, || {
            let mesh = block_mesh(
                &blocks,
                &mut BlockScratch::default(),
                usize::MAX,
                usize::MAX,
            )
            .unwrap();
            assert_eq!(mesh.quads().is_empty(), occluded);
        });
        let text = capture.0.lock().unwrap().clone();
        assert!(
            text.lines()
                .any(|line| line.starts_with("mesh.blocks.count")),
            "{text}"
        );
        assert_eq!(
            text.lines()
                .any(|line| line.starts_with("mesh.blocks.fill")),
            !occluded,
            "{text}"
        );
        assert!(text.contains("air_proven=false"), "{text}");
    }
}

// 接触仍逐三角扫描，实际空气证明命中后逐格形状查询为零且复用几何 Arc。
#[test]
fn scoped_contact_reports_actual_air_domains_without_shape_queries() {
    let _interest = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let content = natural_content();
    let rock = std::num::NonZeroU16::new(content.natural_id("test:rock").unwrap().0).unwrap();
    let lookup = |key: space::ChunkKey| {
        Lookup::Known(ChunkSnapshot::baseline(
            run(),
            key,
            GenerationId::from_hash(blake3::hash(b"contact-profiling")),
            ContentChunk::new(
                Arc::clone(&content),
                ChunkData::from_fn(|index| {
                    let y = space::CHUNK_EDGE * key.coords()[1] + i64::from(index.coords()[1]);
                    voxel::VoxelSample {
                        natural: voxel::NaturalSample::from_density(
                            u8::try_from((128 + 8 * (2 * y + 1) - 248).clamp(0, 255)).unwrap(),
                            rock,
                        ),
                        ..VoxelSample::AIR
                    }
                }),
            )
            .unwrap(),
        ))
    };
    let natural = ChunkNeighborhood::gather(root(), lookup).unwrap();
    let blocks = BlockNeighborhood::gather(root(), lookup).unwrap();
    let before = surface_nets(&natural, &mut SurfaceScratch::default()).unwrap();
    let triangles = before.geometry().indices().len() / 3;
    assert!(triangles > 0);
    let capture = Capture::default();
    let subscriber = tracing_subscriber::registry().with(capture.clone());
    tracing::subscriber::with_default(subscriber, || {
        let after = mesh::contact_surface(
            &natural,
            &blocks,
            &before,
            &mut mesh::ContactScratch::default(),
            usize::MAX,
        )
        .unwrap();
        assert!(Arc::ptr_eq(before.geometry(), after.geometry()));
    });
    let text = capture.0.lock().unwrap().clone();
    let work = text
        .lines()
        .find(|line| line.contains("message=mesh.contact.scan.complete"))
        .unwrap_or_else(|| panic!("{text}"));
    assert!(work.contains(&format!("triangles={triangles}")), "{text}");
    assert!(work.contains(&format!("air_domains={triangles}")), "{text}");
    assert!(work.contains("shape_cells=0"), "{text}");
}

fn emit_scoped_probe() {
    let _span = tracing::info_span!(target: "verdantor::profiling", "mesh.profiling.scoped_probe", identity = 7_u64).entered();
    tracing::info!(target: "verdantor::profiling", identity = 7_u64, "mesh.profiling.scoped_probe.complete");
}

// 无订阅线程确定先注册 callsite，scoped 线程随后仍能按自己的 dispatcher 接收记录。
#[test]
fn scoped_dispatcher_receives_callsites_first_registered_on_unsubscribed_thread() {
    // 同上：额外注册者只修正 tracing-core 0.1.36 的兴趣合并前提，不设全局订阅器。
    let _unscoped_interest = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let capture = Capture::default();
    let dispatch = tracing::Dispatch::new(tracing_subscriber::registry().with(capture.clone()));
    let registration_thread = std::thread::spawn(|| {
        emit_scoped_probe();
        std::thread::current().id()
    })
    .join()
    .unwrap();
    assert_ne!(registration_thread, std::thread::current().id());
    tracing::dispatcher::with_default(&dispatch, emit_scoped_probe);
    let text = capture.0.lock().unwrap().clone();
    assert!(
        text.contains(&format!(
            "registered mesh.profiling.scoped_probe thread={registration_thread:?}"
        )),
        "首次注册必须发生在无订阅线程: {text}"
    );
    assert_eq!(
        text.lines()
            .filter(|line| line.starts_with("mesh.profiling.scoped_probe identity=7"))
            .count(),
        1,
        "仅 scoped 调用产生 span: {text}"
    );
    assert_eq!(
        text.lines()
            .filter(|line| line.contains("message=mesh.profiling.scoped_probe.complete"))
            .count(),
        1,
        "仅 scoped 调用产生事件: {text}"
    );
}
