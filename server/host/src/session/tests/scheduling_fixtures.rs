use std::{
    collections::VecDeque,
    num::{NonZeroU64, NonZeroUsize},
    sync::{Arc, Mutex},
    time::Instant,
};

use net::{
    BatchId, ChunkResult, ClientControl, PayloadSharing, ReceiveError, ReceiveLimits, SendRejected,
    ServerControl, ServerTransport, SubscriptionId,
};
use space::{ChunkKey, RegionId, SpaceId, VoxelBox};
use voxel::{ChunkData, Lookup, NaturalId, NaturalSample, VoxelSample};

use super::super::{delivery::Channel, owner::Session};
use crate::{DisconnectReason, SessionLimits, tests::publication::publication_fixture};

#[derive(Clone, Copy, Debug)]
pub(super) struct Accepted {
    pub(super) channel: Channel,
    pub(super) batch: Option<BatchId>,
    pub(super) key: Option<ChunkKey>,
}

pub(super) struct QueueState {
    pub(super) controls: VecDeque<ServerControl>,
    pub(super) chunks: VecDeque<ChunkResult>,
    pub(super) requests: VecDeque<ClientControl>,
    pub(super) log: Vec<Accepted>,
    pub(super) control_bytes: usize,
    pub(super) chunk_bytes: usize,
    pub(super) control_limit: usize,
    pub(super) chunk_limit: usize,
    pub(super) block_control: bool,
    pub(super) block_chunk: bool,
}

impl Default for QueueState {
    fn default() -> Self {
        Self {
            controls: VecDeque::new(),
            chunks: VecDeque::new(),
            requests: VecDeque::new(),
            log: Vec::new(),
            control_bytes: 0,
            chunk_bytes: 0,
            control_limit: 1_000_000,
            chunk_limit: 1_000_000,
            block_control: false,
            block_chunk: false,
        }
    }
}

pub(super) fn control_bytes(message: &ServerControl) -> usize {
    size_of::<ServerControl>()
        + match message {
            ServerControl::InterestResult(response) => size_of_val(response.as_ref()),
            ServerControl::Manifest(manifest) => manifest.heap_bytes(),
            ServerControl::CachedTarget { target, .. } => target.memory_usage().total_bytes(),
            _ => 0,
        }
}

pub(super) fn chunk_bytes(message: &ChunkResult) -> usize {
    size_of::<ChunkResult>() + message.update.memory_usage().heap_bytes
}

struct QueuedTransport(Arc<Mutex<QueueState>>);

impl ServerTransport for QueuedTransport {
    fn payload_sharing(&self) -> PayloadSharing {
        PayloadSharing::Shared
    }
    fn try_send_control(
        &mut self,
        message: ServerControl,
    ) -> Result<(), SendRejected<ServerControl>> {
        let mut state = self.0.lock().unwrap();
        let bytes = control_bytes(&message);
        if bytes > state.control_limit {
            return Err(SendRejected::TooLarge(message));
        }
        if state.block_control || state.control_bytes + bytes > state.control_limit {
            return Err(SendRejected::Full(message));
        }
        let (batch, key) = match &message {
            ServerControl::Manifest(manifest) => (Some(manifest.id()), None),
            ServerControl::CachedTarget { batch, target } => (Some(*batch), Some(target.key())),
            _ => (None, None),
        };
        state.log.push(Accepted {
            channel: Channel::Control,
            batch,
            key,
        });
        state.control_bytes += bytes;
        state.controls.push_back(message);
        Ok(())
    }
    fn try_send_chunk(&mut self, message: ChunkResult) -> Result<(), SendRejected<ChunkResult>> {
        let mut state = self.0.lock().unwrap();
        let bytes = chunk_bytes(&message);
        if bytes > state.chunk_limit {
            return Err(SendRejected::TooLarge(message));
        }
        if state.block_chunk || state.chunk_bytes + bytes > state.chunk_limit {
            return Err(SendRejected::Full(message));
        }
        state.log.push(Accepted {
            channel: Channel::Chunk,
            batch: Some(message.batch),
            key: Some(message.update.key()),
        });
        state.chunk_bytes += bytes;
        state.chunks.push_back(message);
        Ok(())
    }
    fn try_receive(&mut self, _limits: ReceiveLimits) -> Result<ClientControl, ReceiveError> {
        self.0
            .lock()
            .unwrap()
            .requests
            .pop_front()
            .ok_or(ReceiveError::Empty)
    }
}

pub(super) type Fixture = (
    world::Residency<worldgen::TerrainGenerator>,
    Session,
    SessionLimits,
    Arc<Mutex<QueueState>>,
    Instant,
);

pub(super) fn two_subscriptions() -> Fixture {
    let (mut world, mut session, _client, mut limits) = publication_fixture();
    limits.subscriptions_per_connection = NonZeroUsize::new(2).unwrap();
    let subscription = SubscriptionId::new(session.id, NonZeroU64::new(2).unwrap());
    let key = ChunkKey::new(SpaceId(1), [0, 32, 0]).unwrap();
    let bounds = VoxelBox::new(key.origin(), RegionId::from(key).max_inclusive()).unwrap();
    session.fixture_range(&mut world, subscription, bounds, bounds, 0);
    let now = Instant::now();
    session
        .requests(&mut world, &mut 1, limits, 8, now)
        .unwrap();
    let state = Arc::new(Mutex::new(QueueState::default()));
    session.connection = Some(Box::new(QueuedTransport(Arc::clone(&state))));
    (world, session, limits, state, now)
}

pub(super) fn drain(state: &mut QueueState) -> (Vec<ServerControl>, Vec<ChunkResult>) {
    state.control_bytes = 0;
    state.chunk_bytes = 0;
    (
        state.controls.drain(..).collect(),
        state.chunks.drain(..).collect(),
    )
}

pub(super) fn acknowledge_all(
    session: &mut Session,
    world: &mut world::Residency<worldgen::TerrainGenerator>,
    limits: SessionLimits,
    state: &Arc<Mutex<QueueState>>,
    now: Instant,
    fact: &mut u64,
) {
    let mut state = state.lock().unwrap();
    let (controls, chunks) = drain(&mut state);
    let batches = controls
        .into_iter()
        .map(|control| {
            let ServerControl::Manifest(manifest) = control else {
                panic!("测试批次清单");
            };
            assert_eq!(
                chunks
                    .iter()
                    .filter(|chunk| chunk.batch == manifest.id())
                    .count(),
                manifest.required().len()
            );
            manifest.id()
        })
        .collect::<Vec<_>>();
    for batch in batches {
        *fact += 1;
        state.requests.push_back(ClientControl::Installed {
            fact: NonZeroU64::new(*fact).unwrap(),
            batch,
            discarded: Box::new([]),
        });
    }
    drop(state);
    session.requests(world, &mut 2, limits, 8, now).unwrap();
}

pub(super) fn pop_chunk(state: &mut QueueState) -> ChunkResult {
    let result = state.chunks.pop_front().unwrap();
    state.chunk_bytes -= chunk_bytes(&result);
    result
}

pub(super) fn dense_subscriptions() -> Fixture {
    let (mut world, mut session, limits, state, now) = two_subscriptions();
    let mut fact = 0;
    session.supply(&mut world, limits, 8, now).unwrap();
    acknowledge_all(&mut session, &mut world, limits, &state, now, &mut fact);
    let key = ChunkKey::new(SpaceId(1), [0, 32, 0]).unwrap();
    let Lookup::Known(original) = world.snapshot(key) else {
        panic!("原始驻留事实");
    };
    let dense = ChunkData::from_fn(|index| VoxelSample {
        natural: NaturalSample::new(
            NaturalId(0),
            128 + u8::try_from(index.linear() % 127).unwrap(),
        )
        .unwrap(),
        ..VoxelSample::AIR
    });
    world
        .publish(vec![world::ChunkReplacement {
            key,
            base: original.changed_at(),
            data: content::ContentChunk::new(Arc::clone(original.data().content()), dense).unwrap(),
        }])
        .unwrap();
    session.supply(&mut world, limits, 8, now).unwrap();
    acknowledge_all(&mut session, &mut world, limits, &state, now, &mut fact);
    (world, session, limits, state, now)
}

pub(super) fn line_key(x: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, 32, 0]).unwrap()
}

pub(super) fn quoted_three_members(cached_x: i64) -> Fixture {
    let (mut world, mut previous, _client, mut limits) = publication_fixture();
    let load = VoxelBox::new(
        line_key(0).origin(),
        RegionId::from(line_key(2)).max_inclusive(),
    )
    .unwrap();
    previous.fixture_range(&mut world, previous.subscriptions[&1].id, load, load, 0);
    for job in world.load_requests(2).unwrap() {
        world
            .complete(job.run(&mut worldgen::Scratch::default()))
            .unwrap();
    }
    previous.disconnect(DisconnectReason::PeerClosed, &mut world);
    limits.held_chunks_per_subscription = NonZeroUsize::new(128).unwrap();
    let state = Arc::new(Mutex::new(QueueState::default()));
    let mut session = Session::fixture(
        net::SessionId::new(uuid::Uuid::from_u128(45)),
        QueuedTransport(Arc::clone(&state)),
    );
    let id = SubscriptionId::new(session.id, NonZeroU64::MIN);
    let now = Instant::now();
    state
        .lock()
        .unwrap()
        .requests
        .push_back(ClientControl::CacheOffer {
            world: world.run_id().world,
            content: world.content_id(),
            entries: 1,
            page_entries: std::num::NonZeroU32::MIN,
        });
    session
        .requests(&mut world, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut world, limits, 8, now).unwrap();
    let (controls, chunks) = drain(&mut state.lock().unwrap());
    assert!(chunks.is_empty());
    assert!(matches!(
        controls.as_slice(),
        [ServerControl::CacheRead { offset: 0, .. }]
    ));
    let Lookup::Known(snapshot) = world.snapshot(line_key(cached_x)) else {
        panic!("报价来源");
    };
    state
        .lock()
        .unwrap()
        .requests
        .push_back(ClientControl::CachePage {
            offset: 0,
            entries: vec![net::CacheEntry {
                key: snapshot.key(),
                content: snapshot.content_id(),
            }]
            .into_boxed_slice(),
        });
    session
        .requests(&mut world, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut world, limits, 8, now).unwrap();
    let (controls, chunks) = drain(&mut state.lock().unwrap());
    assert!(chunks.is_empty());
    assert_eq!(controls, [ServerControl::CacheReady { accepted: true }]);
    state.lock().unwrap().log.clear();
    state
        .lock()
        .unwrap()
        .requests
        .push_back(ClientControl::Subscribe {
            subscription: id,
            request: crate::tests::support::request(load, 0, 1),
        });
    session
        .requests(&mut world, &mut 1, limits, 8, now)
        .unwrap();
    (world, session, limits, state, now)
}
