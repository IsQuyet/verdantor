use std::{
    collections::VecDeque,
    num::{NonZeroU16, NonZeroU64, NonZeroUsize},
    sync::Arc,
    time::{Duration, Instant},
};

use net::{
    BatchChange, BatchId, BatchManifest, ChunkResult, InterestApproval, InterestCapacity,
    InterestRequest, InterestVersion, ServerControl, SessionId, SubscriptionId,
};
use replica::{Replica, ReplicaLimits};
use space::{ChunkKey, SpaceId};
use voxel::{ChunkData, Lookup, NaturalSample, VoxelSample};
use world_state::{ChunkSnapshot, CommitPoint, GenerationId, RunEpoch, WorldId, WorldRun};

use terrain_display::{
    DisplayBudget, DisplayGroupId, DisplayLimits, DisplayRecord, NaturalDisplay,
};

use crate::terrain::{ContentGpuAssets, ContentGpuLimits, ShadingMode};

fn approval(subscription: SubscriptionId, center: ChunkKey) -> InterestApproval {
    let request = InterestRequest::new(
        InterestVersion::new(NonZeroU64::MIN),
        center,
        8,
        2,
        4,
        3,
        InterestCapacity::new(128, 64, 256),
    );
    InterestApproval::from_request(subscription, request, 8, 4).unwrap()
}

fn packing_content() -> Arc<content::CompiledContent> {
    let source = content::PackSource::parse(
        &format!(
            r#"{{"format_version":{},"id":"test","dependencies":[]}}"#,
            content::SOURCE_FORMAT_VERSION
        ),
        r#"[
            {"operation":"define","id":"test:paint","definition":{"kind":"texture","source":{"kind":"solid","size":[1,1],"color":[120,140,160,255]}}},
            {"operation":"define","id":"test:surface","definition":{"kind":"surface","albedo":"test:paint"}},
            {"operation":"define","id":"test:a","definition":{"kind":"natural","appearance":{"sides":"test:surface","period":{"cells":7,"repeats":3},"projection_sharpness":4.0}}},
            {"operation":"define","id":"test:b","definition":{"kind":"natural","appearance":{"sides":"test:surface","period":{"cells":7,"repeats":3},"projection_sharpness":4.0}}}
        ]"#,
    )
    .unwrap();
    Arc::new(content::compile(&[source]).unwrap())
}

fn packing_snapshot(
    key: ChunkKey,
    run: WorldRun,
    content: &Arc<content::CompiledContent>,
    mixed: bool,
) -> ChunkSnapshot {
    let a = NonZeroU16::new(content.natural_id("test:a").unwrap().0).unwrap();
    let b = NonZeroU16::new(content.natural_id("test:b").unwrap().0).unwrap();
    let data = ChunkData::from_fn(|index| {
        let local = index.coords();
        let x = key.coords()[0] * 32 + i64::from(local[0]);
        let y = key.coords()[1] * 32 + i64::from(local[1]);
        let density = u8::try_from((128 + 4 * (2 * y + 1 - 17)).clamp(0, 255)).unwrap();
        VoxelSample {
            natural: NaturalSample::from_density(
                density,
                if mixed && x.rem_euclid(6) < 3 { b } else { a },
            ),
            ..VoxelSample::AIR
        }
    });
    ChunkSnapshot::baseline(
        run,
        key,
        GenerationId::from_hash(blake3::hash(b"packing-fixture")),
        content::ContentChunk::new(Arc::clone(content), data).unwrap(),
    )
}

pub(super) fn packing_gpu(
    content: Arc<content::CompiledContent>,
    mode: ShadingMode,
) -> Arc<ContentGpuAssets> {
    let count = |value| NonZeroUsize::new(value).unwrap();
    let limits = ContentGpuLimits::new(
        count(1_000_000),
        count(1),
        &bevy_render::render_resource::WgpuLimits::default(),
    )
    .unwrap();
    Arc::new(
        ContentGpuAssets::plan(content, mode, &limits)
            .unwrap()
            .install(
                &mut bevy_asset::Assets::default(),
                &mut bevy_asset::Assets::default(),
            ),
    )
}

pub(super) fn projection_fixture(mixed: bool) -> (NaturalDisplay, Arc<ContentGpuAssets>) {
    let (display, content) = projection_display(mixed);
    (display, packing_gpu(content, ShadingMode::Content))
}

pub(super) fn projection_display(mixed: bool) -> (NaturalDisplay, Arc<content::CompiledContent>) {
    let content = packing_content();
    let run = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(71)),
        epoch: RunEpoch::FIRST,
    };
    let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let keys: Vec<_> = (-1..=1)
        .flat_map(|z| (-1..=1).flat_map(move |y| (-1..=1).map(move |x| [x, y, z])))
        .map(|offset| root.checked_offset(offset).unwrap())
        .collect();
    let subscription =
        SubscriptionId::new(SessionId::new(uuid::Uuid::from_u128(72)), NonZeroU64::MIN);
    let batch = BatchId::new(subscription, NonZeroU64::MIN);
    let count = |value| NonZeroUsize::new(value).unwrap();
    let mut replica = Replica::new(
        run,
        Arc::clone(&content),
        subscription,
        ReplicaLimits {
            pending_batches: count(1),
            chunks_per_batch: count(27),
            staged_chunks: count(27),
            staged_bytes: count(32_000_000),
            rebuild_bytes: count(32_000_000),
            confirmed_chunks: count(27),
            confirmed_bytes: count(32_000_000),
            max_wait: Duration::from_secs(10),
        },
    );
    let now = Instant::now();
    replica
        .receive_control(
            ServerControl::Manifest(
                BatchManifest::new(
                    batch,
                    BatchChange::Snapshot {
                        at: CommitPoint::baseline(run),
                    },
                    approval(subscription, root),
                    keys.clone(),
                )
                .unwrap(),
            ),
            now,
        )
        .unwrap();
    for key in keys {
        let snapshot = packing_snapshot(key, run, &content, mixed);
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
    let candidate = replica.prepare(now).unwrap().unwrap();
    replica.adopt(candidate, now).unwrap();
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap(),
    );
    let mut display = NaturalDisplay::new(
        run,
        pool,
        DisplayLimits {
            max_targets: count(1),
            max_in_flight: count(1),
            max_input_bytes: count(32_000_000),
            max_meshes: count(1),
            max_mesh_bytes: count(32_000_000),
            max_build_bytes: count(32_000_000),
        },
    );
    display
        .set_targets(
            DisplayGroupId(0),
            root,
            &[root],
            Arc::clone(replica.confirmed()),
        )
        .unwrap();
    await_projection(&mut display, root);
    (display, content)
}

#[track_caller]
pub(super) fn await_projection(display: &mut NaturalDisplay, root: ChunkKey) {
    let timeout = Duration::from_secs(10);
    let started = Instant::now();
    let origin = std::panic::Location::caller();
    let budget = DisplayBudget {
        results: 1,
        requests: 1,
    };
    let mut history = VecDeque::with_capacity(8);
    loop {
        display.advance(budget).unwrap_or_else(|error| {
            panic!(
                "等待投影结果时推进失败：site={origin}, target={root:?}, elapsed={:?}, stats={:?}, issue={:?}, fault={:?}, error={error:?}, history={history:?}",
                started.elapsed(),
                display.stats(),
                display.issue(root),
                display.fault(),
            )
        });
        let elapsed = started.elapsed();
        if let Some(fault) = display.fault() {
            panic!(
                "显示域已故障：site={origin}, target={root:?}, elapsed={elapsed:?}, fault={fault:?}, history={history:?}"
            );
        }
        if matches!(display.displayed(root), Lookup::Known(_)) {
            return;
        }
        assert!(
            elapsed < timeout,
            "投影结果未及时准备：site={origin}, target={root:?}, elapsed={elapsed:?}, timeout={timeout:?}, stats={:?}, issue={:?}, fault={:?}, history={history:?}",
            display.stats(),
            display.issue(root),
            display.fault(),
        );
        if history
            .back()
            .is_none_or(|(at, _)| elapsed.saturating_sub(*at) >= timeout / 8)
        {
            if history.len() == 8 {
                history.pop_front();
            }
            history.push_back((
                elapsed,
                format!(
                    "stats={:?}, issue={:?}",
                    display.stats(),
                    display.issue(root),
                ),
            ));
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

pub(super) fn display_record(display: &NaturalDisplay) -> &DisplayRecord {
    let key = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let Lookup::Known(record) = display.displayed(key) else {
        panic!("完整显示")
    };
    record
}
