//! 真实 Session/world 路径上的增量工作量、通知所有权与冻结义务。

use crate::tests::support::RECEIVE_LIMITS;

use std::{
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
    time::{Duration, Instant},
};

use content::{CompiledContent, ContentChunk, ContentRuleError, PackSource, compile};
use net::{
    BatchChange, ClientControl, ClientTransport, LocalLimits, QueueLimits, ReceiveError,
    ServerControl, SessionId, SubscriptionId, local_connection,
};
use space::{ChunkKey, RegionId, SpaceId, VoxelBox, WorldPos};
use voxel::{ChunkData, ChunkIndex, Lookup, VoxelSample};
use world::{InterestId, Residency, ResidencyLimits};
use world_state::{GenerationId, RunEpoch, SavedWatermark, WorldId, WorldRun};
use worldgen::{DensityBounds, Generator};

use super::publication::{acknowledged_fixture, edited_update, publication_fixture_for_chunks};
use crate::{ServerConnection, SessionLimits, session::Session};

fn key(x: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, 32, 0]).unwrap()
}

fn bounds(first: i64, last: i64) -> VoxelBox {
    VoxelBox::new(
        key(first).origin(),
        RegionId::from(key(last)).max_inclusive(),
    )
    .unwrap()
}

fn subscription(serial: u64) -> SubscriptionId {
    SubscriptionId::new(
        SessionId::new(uuid::Uuid::from_u128(2)),
        NonZeroU64::new(serial).unwrap(),
    )
}

fn empty_fixture() -> (
    Residency<worldgen::TerrainGenerator>,
    Session,
    net::LocalClient,
    SessionLimits,
) {
    let source = PackSource::parse(
        include_str!("../../../../content/verdantor.base/manifest.json"),
        include_str!("../../../../content/verdantor.base/definitions.json"),
    )
    .unwrap();
    let generator = worldgen::TerrainGenerator::new(
        Arc::new(compile(&[source]).unwrap()),
        worldgen::TerrainParameters::default(),
        &worldgen::TerrainBindings::default(),
    )
    .unwrap();
    let count = |n| NonZeroUsize::new(n).unwrap();
    let residency = Residency::new(
        WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: RunEpoch::FIRST,
        },
        Arc::new(generator),
        ResidencyLimits {
            max_interest_work: count(128),
            max_in_flight: count(128),
            max_resident_chunks: count(128),
            max_resident_bytes: count(16_000_000),
        },
    );
    let queue = QueueLimits {
        messages: count(256),
        bytes: count(16_000_000),
    };
    let (client, server) = local_connection(LocalLimits {
        requests: queue,
        control: queue,
        chunks: queue,
    });
    let session = Session::new(ServerConnection::new(subscription(1).session(), server));
    let limits = SessionLimits {
        connections: count(1),
        subscriptions_per_connection: count(4),
        held_chunks_per_subscription: count(128),
        receive: RECEIVE_LIMITS,
        pending_payload_bytes: count(16_000_000),
        batch_max_age: Duration::from_secs(5),
        audit: crate::HostAuditLimits::for_capacity(count(128), Duration::from_secs(5)).unwrap(),
        cache: crate::HostCacheLimits::for_capacity(count(128), Duration::from_secs(5)).unwrap(),
    };
    (residency, session, client, limits)
}

struct UniformGenerator {
    chunk: ContentChunk,
}

impl Generator for UniformGenerator {
    type Scratch = ();

    fn content(&self) -> &Arc<CompiledContent> {
        self.chunk.content()
    }

    fn input_id(&self, _space: SpaceId) -> GenerationId {
        GenerationId::from_hash(blake3::hash(b"incremental-supply-uniform"))
    }

    fn point(&self, _pos: WorldPos) -> VoxelSample {
        VoxelSample::AIR
    }

    fn bounds(&self, _region: RegionId) -> DensityBounds {
        DensityBounds { min: 255, max: 255 }
    }

    fn chunk(
        &self,
        _key: ChunkKey,
        _scratch: &mut (),
    ) -> Result<ContentChunk, (ChunkIndex, ContentRuleError)> {
        Ok(self.chunk.clone())
    }
}

fn cube_bounds(x: i64) -> VoxelBox {
    let first = ChunkKey::new(SpaceId(1), [x, 32, 0]).unwrap();
    let last = ChunkKey::new(SpaceId(1), [x + 18, 50, 18]).unwrap();
    VoxelBox::new(first.origin(), RegionId::from(last).max_inclusive()).unwrap()
}

fn cube_fixture() -> (
    Residency<UniformGenerator>,
    Session,
    net::LocalClient,
    SessionLimits,
) {
    let count = |n| NonZeroUsize::new(n).unwrap();
    let generator = UniformGenerator {
        chunk: ContentChunk::new(
            Arc::new(compile(&[]).unwrap()),
            ChunkData::uniform(VoxelSample::AIR),
        )
        .unwrap(),
    };
    let residency = Residency::new(
        WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: RunEpoch::FIRST,
        },
        Arc::new(generator),
        ResidencyLimits {
            max_interest_work: count(8000),
            max_in_flight: count(8000),
            max_resident_chunks: count(8000),
            max_resident_bytes: count(64_000_000),
        },
    );
    let queue = QueueLimits {
        messages: count(8000),
        bytes: count(64_000_000),
    };
    let (client, server) = local_connection(LocalLimits {
        requests: queue,
        control: queue,
        chunks: queue,
    });
    let session = Session::new(ServerConnection::new(subscription(1).session(), server));
    let limits = SessionLimits {
        connections: count(1),
        subscriptions_per_connection: count(1),
        held_chunks_per_subscription: count(8000),
        receive: RECEIVE_LIMITS,
        pending_payload_bytes: count(64_000_000),
        batch_max_age: Duration::from_secs(5),
        audit: crate::HostAuditLimits::for_capacity(count(8000), Duration::from_secs(5)).unwrap(),
        cache: crate::HostCacheLimits::for_capacity(count(8000), Duration::from_secs(5)).unwrap(),
    };
    (residency, session, client, limits)
}

// 完整确认后稳定 tick 不查询快照，单 key 净发布只查询该 key，消费后清空表容量。
#[test]
fn stable_ticks_check_zero_snapshots_and_single_publication_checks_one() {
    let (mut residency, mut session, mut client, limits, initial, originals) =
        acknowledged_fixture(2);
    let now = Instant::now();
    session.take_supply_work(initial.id().subscription());
    for _ in 0..16 {
        session.supply(&mut residency, limits, 8, now).unwrap();
    }
    assert_eq!(session.take_supply_work(initial.id().subscription()).0, 0);
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
    let at = residency
        .publish(vec![edited_update(&originals[0], 200)])
        .unwrap()
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(delta) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("单键增量")
    };
    assert_eq!(delta.required(), [originals[0].key()]);
    assert_eq!(delta.change().target(), at);
    assert_eq!(
        client
            .try_receive_chunk(RECEIVE_LIMITS)
            .unwrap()
            .update
            .key(),
        originals[0].key()
    );
    let (checks, changes, sizes) = session.take_supply_work(initial.id().subscription());
    assert_eq!(checks, 1);
    assert_eq!(changes, 0);
    assert_eq!(sizes, [0, 0, 0, 0, 0, 0, 2]);
}

// 大范围移动只触达两个进出面，已 Resident 的进入项在生成通知之外也立即检查。
#[test]
fn moving_large_range_touches_only_boundary_and_checks_resident_entrant() {
    let (mut residency, mut session, mut client, limits) = empty_fixture();
    let now = Instant::now();
    residency
        .set_interest(InterestId(99), bounds(32, 32), bounds(32, 32), 0)
        .unwrap();
    for job in residency.load_requests(128).unwrap() {
        residency
            .complete(job.run(&mut worldgen::Scratch::default()))
            .unwrap();
    }
    client
        .try_send(ClientControl::Subscribe {
            subscription: subscription(1),
            load: bounds(0, 31),
            retention: bounds(0, 32),
            priority: 0,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 0, limits, 128, 8, now)
        .unwrap();
    for job in residency.load_requests(128).unwrap() {
        residency
            .complete(job.run(&mut worldgen::Scratch::default()))
            .unwrap();
    }
    session.supply(&mut residency, limits, 128, now).unwrap();
    let ServerControl::Manifest(initial) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("初始范围")
    };
    assert_eq!(initial.required().len(), 32);
    for _ in 0..32 {
        client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    }
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: initial.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 128, 8, now)
        .unwrap();
    assert_eq!(session.take_supply_work(subscription(1)).0, 32);
    client
        .try_send(ClientControl::UpdateInterest {
            subscription: subscription(1),
            load: bounds(1, 32),
            retention: bounds(0, 32),
            priority: 0,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 128, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 128, now).unwrap();
    let ServerControl::Manifest(moved) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("面交接")
    };
    assert_eq!(moved.unmaintained(), [key(0)]);
    assert_eq!(moved.required(), [key(32)]);
    assert_eq!(
        client
            .try_receive_chunk(RECEIVE_LIMITS)
            .unwrap()
            .update
            .key(),
        key(32)
    );
    let (checks, changes, sizes) = session.take_supply_work(subscription(1));
    assert_eq!(checks, 1);
    assert_eq!(changes, 2);
    assert_eq!(sizes, [0, 0, 1, 0, 0, 0, 32]);
    assert!(residency.load_requests(128).unwrap().is_empty());
}

// take 后未知进入项交给通知等待，稳定 tick 与无关 cut 不重复扫描，也不启动整需求期限。
#[test]
fn unavailable_entrant_waits_for_generation_without_polling_or_a_loading_deadline() {
    let (mut residency, mut session, mut client, limits, initial, originals) =
        acknowledged_fixture(2);
    let now = Instant::now();
    session.take_supply_work(subscription(1));
    client
        .try_send(ClientControl::UpdateInterest {
            subscription: subscription(1),
            load: bounds(1, 2),
            retention: bounds(0, 2),
            priority: 0,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(exit) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("未就绪前先退出")
    };
    assert_eq!(exit.unmaintained(), [key(0)]);
    assert!(exit.required().is_empty());
    assert_eq!(session.take_supply_work(subscription(1)).0, 1);
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::new(2).unwrap(),
            batch: exit.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    session
        .supply(&mut residency, limits, 8, now + limits.batch_max_age / 4)
        .unwrap();
    assert_eq!(session.take_supply_work(subscription(1)).0, 0);
    let at = residency
        .publish(vec![edited_update(&originals[0], 200)])
        .unwrap()
        .unwrap();
    session
        .supply(&mut residency, limits, 8, now + limits.batch_max_age / 2)
        .unwrap();
    let ServerControl::Manifest(delta) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("无关空 Delta")
    };
    assert!(delta.required().is_empty());
    assert_eq!(
        delta.change(),
        BatchChange::Delta {
            base: initial.change().target(),
            target: at
        }
    );
    assert_eq!(session.take_supply_work(subscription(1)).0, 0);
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::new(3).unwrap(),
            batch: delta.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(
            &mut residency,
            &mut 1,
            limits,
            4,
            8,
            now + limits.batch_max_age / 2,
        )
        .unwrap();
    session
        .supply(&mut residency, limits, 8, now + limits.batch_max_age * 3)
        .unwrap();
    let (checks, _, sizes) = session.take_supply_work(subscription(1));
    assert_eq!(checks, 0);
    assert_eq!(sizes[0], 0);
    assert_eq!(sizes[2], 1);
}

// 已维护区域在 take 后缺快照时阻塞 cut，其他 ready 变化保留到 Installed 通知重试。
#[test]
fn blocked_build_keeps_taken_ready_changes_until_generation_notification() {
    let (mut residency, mut session, mut client, limits, initial, originals) =
        acknowledged_fixture(2);
    let now = Instant::now();
    session.take_supply_work(subscription(1));
    client
        .try_send(ClientControl::UpdateInterest {
            subscription: subscription(1),
            load: bounds(1, 1),
            retention: bounds(1, 1),
            priority: 0,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    assert_eq!(
        residency
            .evict_saved(1, SavedWatermark::baseline(residency.run_id()))
            .unwrap(),
        [key(0)]
    );
    client
        .try_send(ClientControl::UpdateInterest {
            subscription: subscription(1),
            load: bounds(0, 1),
            retention: bounds(0, 1),
            priority: 0,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    let at = residency
        .publish(vec![edited_update(&originals[1], 200)])
        .unwrap()
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let (checks, _, sizes) = session.take_supply_work(subscription(1));
    // 无分配的资格预检已发现必要成员未驻留，本轮保留两项工作且不进入指纹规划。
    assert_eq!(checks, 0);
    assert_eq!(sizes[0], 2);
    assert_eq!(sizes[3], 0);
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
    session.supply(&mut residency, limits, 8, now).unwrap();
    assert_eq!(session.take_supply_work(subscription(1)).0, 0);
    for job in residency.load_requests(2).unwrap() {
        residency
            .complete(job.run(&mut worldgen::Scratch::default()))
            .unwrap();
    }
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(delta) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("重试保留变化")
    };
    assert_eq!(
        delta.change(),
        BatchChange::Delta {
            base: initial.change().target(),
            target: at
        }
    );
    assert_eq!(delta.required(), [key(1)]);
    assert_eq!(
        client
            .try_receive_chunk(RECEIVE_LIMITS)
            .unwrap()
            .update
            .key(),
        key(1)
    );
    assert_eq!(session.take_supply_work(subscription(1)).0, 2);
}

// blocked 键退出后立即解除屏障，已 take 的另一个变化随退出交接，不越过为空 Delta。
#[test]
fn leaving_blocked_member_releases_cut_and_preserves_other_taken_change() {
    let (mut residency, mut session, mut client, limits, _, originals) = acknowledged_fixture(2);
    let now = Instant::now();
    client
        .try_send(ClientControl::UpdateInterest {
            subscription: subscription(1),
            load: bounds(1, 1),
            retention: bounds(1, 1),
            priority: 0,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    residency
        .evict_saved(1, SavedWatermark::baseline(residency.run_id()))
        .unwrap();
    client
        .try_send(ClientControl::UpdateInterest {
            subscription: subscription(1),
            load: bounds(0, 1),
            retention: bounds(0, 1),
            priority: 0,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    let at = residency
        .publish(vec![edited_update(&originals[1], 200)])
        .unwrap()
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
    client
        .try_send(ClientControl::UpdateInterest {
            subscription: subscription(1),
            load: bounds(1, 1),
            retention: bounds(1, 1),
            priority: 0,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(handoff) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("解除阻塞后交接")
    };
    assert_eq!(handoff.change().target(), at);
    assert_eq!(handoff.unmaintained(), [key(0)]);
    assert_eq!(handoff.required(), [key(1)]);
    assert_eq!(
        client
            .try_receive_chunk(RECEIVE_LIMITS)
            .unwrap()
            .update
            .key(),
        key(1)
    );
}

// pending 保持 C，D 的通知留在 world，ACK 后下一批仍检查 D；Drop 无新 cut 直接触发补齐。
#[test]
fn frozen_batch_preserves_later_notification_and_drop_refills_without_new_cut() {
    let (mut residency, mut session, mut client, limits, _, originals) = acknowledged_fixture(1);
    let now = Instant::now();
    session.take_supply_work(subscription(1));
    let c = residency
        .publish(vec![edited_update(&originals[0], 200)])
        .unwrap()
        .unwrap();
    session.supply(&mut residency, limits, 1, now).unwrap();
    let ServerControl::Manifest(frozen) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("C 清单")
    };
    let Lookup::Known(snapshot) = residency.snapshot(key(0)) else {
        panic!("C")
    };
    let d = residency
        .publish(vec![edited_update(&snapshot, 201)])
        .unwrap()
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let patch = client.try_receive_chunk(RECEIVE_LIMITS).unwrap().update;
    assert_eq!(patch.changed_at(), c);
    assert_eq!(session.take_supply_work(subscription(1)).0, 1);
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::new(2).unwrap(),
            batch: frozen.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(next) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("D 清单")
    };
    assert_eq!(next.change(), BatchChange::Delta { base: c, target: d });
    assert_eq!(
        client
            .try_receive_chunk(RECEIVE_LIMITS)
            .unwrap()
            .update
            .changed_at(),
        d
    );
    assert_eq!(session.take_supply_work(subscription(1)).0, 1);
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::new(3).unwrap(),
            batch: next.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    client
        .try_send(ClientControl::Discarded {
            fact: NonZeroU64::new(4).unwrap(),
            subscription: subscription(1),
            keys: vec![key(0)].into_boxed_slice(),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(refill) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("Drop 补齐")
    };
    assert_eq!(refill.change().target(), d);
    assert_eq!(refill.required(), [key(0)]);
    assert_eq!(
        client
            .try_receive_chunk(RECEIVE_LIMITS)
            .unwrap()
            .update
            .kind(),
        world_state::ChunkUpdateKind::Full
    );
    assert_eq!(session.take_supply_work(subscription(1)).0, 1);
}

// pending 的 required 退出、返回再退出，最终只保留最新范围及旧安装产生的退出义务。
#[test]
fn consecutive_pending_movements_keep_installation_exit_obligations() {
    let (mut residency, mut session, mut client, limits) = publication_fixture_for_chunks(2);
    let now = Instant::now();
    session.supply(&mut residency, limits, 1, now).unwrap();
    let ServerControl::Manifest(initial) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("旧冻结范围")
    };
    for (first, last) in [(2, 2), (0, 1), (1, 1)] {
        client
            .try_send(ClientControl::UpdateInterest {
                subscription: subscription(1),
                load: bounds(first, last),
                retention: bounds(first, last),
                priority: 0,
            })
            .unwrap();
    }
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let mut delivered = [
        client
            .try_receive_chunk(RECEIVE_LIMITS)
            .unwrap()
            .update
            .key(),
        client
            .try_receive_chunk(RECEIVE_LIMITS)
            .unwrap()
            .update
            .key(),
    ];
    delivered.sort_unstable_by_key(|key| key.coords());
    assert_eq!(delivered, [key(0), key(1)]);
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: initial.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(latest) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("最终退出")
    };
    assert_eq!(latest.unmaintained(), [key(0)]);
    assert!(latest.required().is_empty());
    let (_, _, sizes) = session.take_supply_work(subscription(1));
    assert_eq!(sizes[2], 0);
    assert_eq!(sizes[6], 1);
    assert!(residency.load_requests(2).unwrap().is_empty());
}

// 独立订阅分别消费自己的通知，同一发布仅触达包含该键的订阅，稳定后均为零检查。
#[test]
fn independent_subscriptions_keep_separate_notification_and_work_sets() {
    let (mut residency, mut session, mut client, limits) = empty_fixture();
    let now = Instant::now();
    for serial in 1..=2 {
        let x = i64::try_from(serial - 1).unwrap();
        client
            .try_send(ClientControl::Subscribe {
                subscription: subscription(serial),
                load: bounds(x, x),
                retention: bounds(x, x),
                priority: 0,
            })
            .unwrap();
    }
    session
        .requests(&mut residency, &mut 0, limits, 128, 8, now)
        .unwrap();
    for job in residency.load_requests(128).unwrap() {
        residency
            .complete(job.run(&mut worldgen::Scratch::default()))
            .unwrap();
    }
    session.supply(&mut residency, limits, 128, now).unwrap();
    let mut manifests = Vec::new();
    for _ in 0..2 {
        let ServerControl::Manifest(manifest) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
        else {
            panic!("独立初始清单")
        };
        manifests.push(manifest);
    }
    for _ in 0..2 {
        client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    }
    for (index, manifest) in manifests.iter().enumerate() {
        client
            .try_send(ClientControl::Installed {
                fact: NonZeroU64::new(u64::try_from(index + 1).unwrap()).unwrap(),
                batch: manifest.id(),
                discarded: Box::new([]),
            })
            .unwrap();
    }
    session
        .requests(&mut residency, &mut 2, limits, 128, 8, now)
        .unwrap();
    for serial in 1..=2 {
        assert_eq!(session.take_supply_work(subscription(serial)).0, 1);
    }
    let Lookup::Known(original) = residency.snapshot(key(0)) else {
        panic!("第一个订阅事实")
    };
    let at = residency
        .publish(vec![edited_update(&original, 200)])
        .unwrap()
        .unwrap();
    session.supply(&mut residency, limits, 128, now).unwrap();
    for index in 0..2 {
        let ServerControl::Manifest(manifest) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
        else {
            panic!("独立切点")
        };
        assert_eq!(manifest.change().target(), at);
        if manifest.id().subscription() == subscription(1) {
            assert_eq!(manifest.required(), [key(0)]);
        } else {
            assert!(manifest.required().is_empty());
        }
        client
            .try_send(ClientControl::Installed {
                fact: NonZeroU64::new(3 + index).unwrap(),
                batch: manifest.id(),
                discarded: Box::new([]),
            })
            .unwrap();
    }
    assert_eq!(
        client
            .try_receive_chunk(RECEIVE_LIMITS)
            .unwrap()
            .update
            .key(),
        key(0)
    );
    assert_eq!(session.take_supply_work(subscription(1)).0, 1);
    assert_eq!(session.take_supply_work(subscription(2)).0, 0);
    session
        .requests(&mut residency, &mut 2, limits, 128, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 128, now).unwrap();
    assert_eq!(session.take_supply_work(subscription(1)).0, 0);
    assert_eq!(session.take_supply_work(subscription(2)).0, 0);
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
    assert!(matches!(
        client.try_receive_chunk(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    ));
}

// pending 退出批不能被重入追溯改写，ACK 后重新登记 missing 并只补重入键。
#[test]
fn reentry_before_exit_acknowledgement_keeps_dirty_and_refills_after_installation() {
    let (mut residency, mut session, mut client, limits, _, _) = acknowledged_fixture(2);
    let now = Instant::now();
    session.take_supply_work(subscription(1));
    client
        .try_send(ClientControl::UpdateInterest {
            subscription: subscription(1),
            load: bounds(1, 1),
            retention: bounds(0, 1),
            priority: 0,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(exit) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("冻结退出")
    };
    assert_eq!(exit.unmaintained(), [key(0)]);
    client
        .try_send(ClientControl::UpdateInterest {
            subscription: subscription(1),
            load: bounds(0, 1),
            retention: bounds(0, 1),
            priority: 0,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let (checks, _, sizes) = session.take_supply_work(subscription(1));
    assert_eq!(checks, 0);
    assert_eq!(sizes[0], 1);
    assert_eq!(sizes[2], 0);
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::new(2).unwrap(),
            batch: exit.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    let (_, _, sizes) = session.take_supply_work(subscription(1));
    assert_eq!(sizes[0], 1);
    assert_eq!(sizes[2], 1);
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(reentry) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("重入补齐")
    };
    assert_eq!(reentry.required(), [key(0)]);
    assert!(reentry.unmaintained().is_empty());
    assert_eq!(reentry.change().target(), exit.change().target());
    assert_eq!(
        client
            .try_receive_chunk(RECEIVE_LIMITS)
            .unwrap()
            .update
            .key(),
        key(0)
    );
    assert_eq!(session.take_supply_work(subscription(1)).0, 1);
}

// 19³ 的真实初始采用后移动一个 Chunk，仅处理进出各 361 个成员，6498 个交集不读快照。
#[test]
fn moving_nineteen_cubed_interest_checks_only_entering_face() {
    let (mut residency, mut session, mut client, limits) = cube_fixture();
    let now = Instant::now();
    client
        .try_send(ClientControl::Subscribe {
            subscription: subscription(1),
            load: cube_bounds(0),
            retention: cube_bounds(0),
            priority: 0,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 0, limits, 8000, 8, now)
        .unwrap();
    let jobs = residency.load_requests(8000).unwrap();
    assert_eq!(jobs.len(), 6859);
    for job in jobs {
        residency.complete(job.run(&mut ())).unwrap();
    }
    session.supply(&mut residency, limits, 8000, now).unwrap();
    let ServerControl::Manifest(initial) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("19³ 初始清单")
    };
    assert_eq!(initial.required().len(), 6859);
    for _ in 0..6859 {
        client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    }
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: initial.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8000, 8, now)
        .unwrap();
    let (checks, changes, sizes) = session.take_supply_work(subscription(1));
    assert_eq!(checks, 6859);
    assert_eq!(changes, 6859);
    assert_eq!(sizes, [0, 0, 0, 0, 0, 0, 6859]);
    client
        .try_send(ClientControl::UpdateInterest {
            subscription: subscription(1),
            load: cube_bounds(1),
            retention: cube_bounds(1),
            priority: 0,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8000, 8, now)
        .unwrap();
    let jobs = residency.load_requests(8000).unwrap();
    assert_eq!(jobs.len(), 361);
    for job in jobs {
        residency.complete(job.run(&mut ())).unwrap();
    }
    session.supply(&mut residency, limits, 8000, now).unwrap();
    let ServerControl::Manifest(moved) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("361 面交接")
    };
    assert_eq!(moved.required().len(), 361);
    assert_eq!(moved.unmaintained().len(), 361);
    assert!(moved.required().iter().all(|key| key.coords()[0] == 19));
    assert!(moved.unmaintained().iter().all(|key| key.coords()[0] == 0));
    for _ in 0..361 {
        assert_eq!(
            client
                .try_receive_chunk(RECEIVE_LIMITS)
                .unwrap()
                .update
                .key()
                .coords()[0],
            19
        );
    }
    let (checks, changes, sizes) = session.take_supply_work(subscription(1));
    assert_eq!(checks, 361);
    assert_eq!(changes, 722);
    assert_eq!(6859 - checks, 6498);
    assert_eq!(sizes, [0, 0, 361, 0, 0, 0, 6859]);
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::new(2).unwrap(),
            batch: moved.id(),
            discarded: moved.unmaintained().into(),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8000, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8000, now).unwrap();
    assert_eq!(session.take_supply_work(subscription(1)).0, 0);
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
}

// 1024→1 的真实需求收缩释放 current-load 表的高水位容量，初始 ACK 也释放 missing 表。
#[test]
fn shrinking_interest_compacts_current_load_key_tables() {
    let (mut residency, mut session, mut client, limits) = cube_fixture();
    let now = Instant::now();
    client
        .try_send(ClientControl::Subscribe {
            subscription: subscription(1),
            load: bounds(0, 1023),
            retention: bounds(0, 1023),
            priority: 0,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 0, limits, 8000, 8, now)
        .unwrap();
    let before = session.supply_key_capacities(subscription(1));
    assert!(before[0] >= 1024);
    assert!(before[1] >= 1024);
    assert!(before[2] >= 1024);
    client
        .try_send(ClientControl::UpdateInterest {
            subscription: subscription(1),
            load: bounds(0, 0),
            retention: bounds(0, 0),
            priority: 0,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8000, 8, now)
        .unwrap();
    let after = session.supply_key_capacities(subscription(1));
    assert!(after[..3].iter().all(|&capacity| capacity <= 4));
    assert_eq!(&after[3..], &[0, 0]);
    let jobs = residency.load_requests(8000).unwrap();
    assert_eq!(jobs.len(), 1);
    for job in jobs {
        residency.complete(job.run(&mut ())).unwrap();
    }
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(initial) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("收缩后初始采用")
    };
    assert_eq!(initial.required(), [key(0)]);
    client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: initial.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8000, 8, now)
        .unwrap();
    let capacities = session.supply_key_capacities(subscription(1));
    assert!(capacities[0] <= 4);
    assert_eq!(&capacities[1..], &[0, 0, 0, 0]);
    session.supply(&mut residency, limits, 8, now).unwrap();
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
}
