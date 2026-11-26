use std::{
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
    time::Instant,
};

#[cfg(feature = "profiling")]
use std::sync::Mutex;

use net::{BatchId, ClientTransport, ServerControl, SubscriptionId};
use space::{ChunkKey, ChunkRange, RegionId, SpaceId, VoxelBox};
use voxel::{ChunkData, Lookup, NaturalId, NaturalSample, VoxelSample};

use super::super::Session;
use crate::{
    SessionLimits,
    reconciliation::Reconciliation,
    tests::{publication::publication_fixture, support::RECEIVE_LIMITS},
};

#[cfg(feature = "profiling")]
#[derive(Clone)]
pub(super) struct ProfilingCapture(pub(super) Arc<Mutex<Vec<String>>>);

#[cfg(feature = "profiling")]
impl<S> tracing_subscriber::Layer<S> for ProfilingCapture
where
    S: tracing::Subscriber + for<'lookup> tracing_subscriber::registry::LookupSpan<'lookup>,
{
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        let mut fields = ProfilingFields::default();
        event.record(&mut fields);
        self.0.lock().unwrap().push(format!(
            "{}:{}:{}",
            event.metadata().target(),
            event.metadata().name(),
            fields.0,
        ));
    }
}

#[cfg(feature = "profiling")]
#[derive(Default)]
struct ProfilingFields(String);

#[cfg(feature = "profiling")]
impl tracing::field::Visit for ProfilingFields {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        use std::fmt::Write as _;
        let _ = write!(self.0, "{}={value:?};", field.name());
    }
}

pub(super) struct PendingPair {
    pub(super) world: world::Residency<worldgen::TerrainGenerator>,
    pub(super) session: Session,
    pub(super) client: net::LocalClient,
    pub(super) limits: SessionLimits,
    pub(super) now: Instant,
    pub(super) batches: [BatchId; 2],
    pub(super) small_bytes: usize,
}

pub(super) fn id(session: &Session, serial: u64) -> SubscriptionId {
    SubscriptionId::new(session.id, NonZeroU64::new(serial).unwrap())
}

pub(super) fn bounds(key: ChunkKey) -> VoxelBox {
    VoxelBox::new(key.origin(), RegionId::from(key).max_inclusive()).unwrap()
}

fn subscription_world(
    original: &world::Residency<worldgen::TerrainGenerator>,
    session: &Session,
) -> world::Residency<worldgen::TerrainGenerator> {
    let first = &session.subscriptions[&1];
    let key = first.range.keys().next().unwrap();
    let Lookup::Known(snapshot) = original.snapshot(key) else {
        panic!("初始驻留上下文");
    };
    let generator = worldgen::TerrainGenerator::new(
        Arc::clone(snapshot.data().content()),
        worldgen::TerrainParameters::default(),
        &worldgen::TerrainBindings::default(),
    )
    .unwrap();
    let count = |value| NonZeroUsize::new(value).unwrap();
    let mut world = world::Residency::new(
        original.run_id(),
        Arc::new(generator),
        world::ResidencyLimits {
            max_interest_work: count(16),
            max_in_flight: count(4),
            max_resident_chunks: count(4),
            max_resident_bytes: count(1_000_000),
        },
    );
    world
        .set_interest(
            first.interest,
            first.load,
            first.retention,
            first.priority,
            world::InterestOrder::RangeMidpoint,
        )
        .unwrap();
    for job in world.load_requests(4).unwrap() {
        world
            .complete(job.run(&mut worldgen::Scratch::default()))
            .unwrap();
    }
    world
}

pub(super) fn pending_pair() -> PendingPair {
    let (mut world, mut session, mut client, mut limits) = publication_fixture();
    limits.subscriptions_per_connection = NonZeroUsize::new(4).unwrap();
    let load = session.subscriptions[&1].load;
    world = subscription_world(&world, &session);
    let now = Instant::now();
    session.fixture_range(&mut world, id(&session, 2), load, load, 0);
    session
        .requests(&mut world, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut world, limits, 0, now).unwrap();
    let first = &session.subscriptions[&1];
    let small_bytes = first
        .reconciliation
        .initial_full_owned_bytes(first.delivery.as_ref().unwrap());
    session.supply(&mut world, limits, 8, now).unwrap();
    let mut batches = [0; 2].map(|_| {
        let ServerControl::Manifest(manifest) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
        else {
            panic!("初始小批清单");
        };
        client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
        manifest.id()
    });
    batches.sort_unstable_by_key(|batch| batch.subscription().serial());
    PendingPair {
        world,
        session,
        client,
        limits,
        now,
        batches,
        small_bytes,
    }
}

pub(super) fn subscribe_member(
    fixture: &mut PendingPair,
    serial: u64,
    key: ChunkKey,
) -> SubscriptionId {
    let subscription = id(&fixture.session, serial);
    let load = bounds(key);
    fixture
        .session
        .fixture_range(&mut fixture.world, subscription, load, load, 0);
    fixture
        .session
        .requests(
            &mut fixture.world,
            &mut (serial - 1),
            fixture.limits,
            8,
            fixture.now,
        )
        .unwrap();
    subscription
}

pub(super) fn large_member(fixture: &mut PendingPair) -> (SubscriptionId, ChunkKey, usize) {
    let key = ChunkKey::new(SpaceId(1), [1, 32, 0]).unwrap();
    let subscription = subscribe_member(fixture, 3, key);
    for job in fixture.world.load_requests(2).unwrap() {
        fixture
            .world
            .complete(job.run(&mut worldgen::Scratch::default()))
            .unwrap();
    }
    let Lookup::Known(snapshot) = fixture.world.snapshot(key) else {
        panic!("新成员已驻留");
    };
    let dense = ChunkData::from_fn(|index| VoxelSample {
        natural: NaturalSample::new(
            NaturalId(0),
            128 + u8::try_from(index.linear() % 127).unwrap(),
        )
        .unwrap(),
        ..VoxelSample::AIR
    });
    fixture
        .world
        .publish(vec![world::ChunkReplacement {
            key,
            base: snapshot.changed_at(),
            data: content::ContentChunk::new(Arc::clone(snapshot.data().content()), dense).unwrap(),
        }])
        .unwrap();
    let mut probe = Reconciliation::new();
    probe.change_range(None, &ChunkRange::from_box(bounds(key)));
    let delivery = probe
        .prepare_at(
            subscription,
            &fixture.world,
            fixture.now,
            usize::MAX.into(),
            |_, _| false,
        )
        .unwrap()
        .unwrap();
    let bytes = probe.initial_full_owned_bytes(&delivery);
    (subscription, key, bytes)
}
