use std::{
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
    time::{Duration, Instant},
};

use content::{CompiledContent, ContentChunk, ContentRuleError};
use net::{
    BatchId, ClientControl, ClientTransport, InterestCapacity, InterestOutcome, InterestRejection,
    InterestRequest, InterestResponse, InterestVersion, LocalLimits, QueueLimits, ReceiveError,
    ServerControl, SessionId, SubscriptionId,
};
use space::{ChunkKey, ChunkRange, RegionId, SpaceId, VoxelBox, WorldPos};
use voxel::{ChunkData, ChunkIndex, Lookup, VoxelSample};
use world::{Residency, ResidencyLimits};
use world_state::{GenerationId, RunEpoch, WorldId, WorldRun};
use worldgen::{DensityBounds, Generator};

use super::super::{ServerConnection, Session};
use crate::{DisconnectReason, HostInterestLimits, SessionLimits, tests::support::RECEIVE_LIMITS};

struct AirGenerator {
    content: Arc<CompiledContent>,
}

impl Generator for AirGenerator {
    type Scratch = ();

    fn content(&self) -> &Arc<CompiledContent> {
        &self.content
    }
    fn input_id(&self, space: SpaceId) -> GenerationId {
        GenerationId::from_hash(blake3::hash(&space.0.to_le_bytes()))
    }
    fn point(&self, _position: WorldPos) -> VoxelSample {
        VoxelSample::AIR
    }
    fn bounds(&self, _region: RegionId) -> DensityBounds {
        DensityBounds { min: 0, max: 0 }
    }
    fn chunk(
        &self,
        _key: ChunkKey,
        _scratch: &mut (),
    ) -> Result<ContentChunk, (ChunkIndex, ContentRuleError)> {
        ContentChunk::new(
            Arc::clone(&self.content),
            ChunkData::uniform(VoxelSample::AIR),
        )
    }
}

struct Fixture {
    world: Residency<AirGenerator>,
    session: Session,
    client: net::LocalClient,
    limits: SessionLimits,
    next_interest: u64,
    now: Instant,
}

fn count(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).unwrap()
}
fn key(x: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap()
}
fn version(value: u64) -> InterestVersion {
    InterestVersion::new(NonZeroU64::new(value).unwrap())
}
fn capacity(value: u64) -> InterestCapacity {
    InterestCapacity::new(value, value, value)
}
fn request(
    v: u64,
    center: ChunkKey,
    r: u32,
    h: u32,
    e: u32,
    cap: InterestCapacity,
) -> InterestRequest {
    InterestRequest::new(version(v), center, r, h, e, 0, cap)
}

impl Fixture {
    fn new(work: usize, resident: usize, controls: usize) -> Self {
        let run = WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(91)),
            epoch: RunEpoch::FIRST,
        };
        let queue = QueueLimits {
            messages: count(256),
            bytes: count(4_000_000),
        };
        let (client, server) = net::local_connection(LocalLimits {
            requests: queue,
            control: QueueLimits {
                messages: count(controls),
                ..queue
            },
            chunks: queue,
        });
        let limits = SessionLimits {
            connections: count(1),
            subscriptions_per_connection: count(4),
            interest: HostInterestLimits {
                max_display_radius: 32,
                max_retention_extra: 32,
                max_input_halo: 2,
            },
            held_chunks_per_subscription: count(1024),
            receive: RECEIVE_LIMITS,
            pending_payload_bytes: count(4_000_000),
            batch_max_age: Duration::from_secs(5),
            audit: crate::HostAuditLimits::for_capacity(count(1024), Duration::from_secs(5))
                .unwrap(),
            cache: crate::HostCacheLimits::for_capacity(count(1024), Duration::from_secs(5))
                .unwrap(),
        };
        Self {
            world: Residency::new(
                run,
                Arc::new(AirGenerator {
                    content: Arc::new(content::compile(&[]).unwrap()),
                }),
                ResidencyLimits {
                    max_interest_work: count(work),
                    max_in_flight: count(resident),
                    max_resident_chunks: count(resident),
                    max_resident_bytes: count(4_000_000),
                },
            ),
            session: Session::new(ServerConnection::new(
                SessionId::new(uuid::Uuid::from_u128(92)),
                server,
            )),
            client,
            limits,
            next_interest: 0,
            now: Instant::now(),
        }
    }

    fn id(&self, serial: u64) -> SubscriptionId {
        SubscriptionId::new(self.session.id, NonZeroU64::new(serial).unwrap())
    }
    fn requests(&mut self) -> Result<(), DisconnectReason> {
        self.session.requests(
            &mut self.world,
            &mut self.next_interest,
            self.limits,
            256,
            self.now,
        )
    }
    fn supply(&mut self, budget: usize) -> Result<(), DisconnectReason> {
        self.session
            .supply(&mut self.world, self.limits, budget, self.now)
    }
    fn generate(&mut self) -> Vec<ChunkKey> {
        let jobs = self.world.load_requests(1024).unwrap();
        let keys = jobs.iter().map(world::GenerationJob::key).collect();
        for job in jobs {
            self.world.complete(job.run(&mut ())).unwrap();
        }
        keys
    }
    fn response(&mut self) -> InterestResponse {
        let ServerControl::InterestResult(response) =
            self.client.try_receive_control(RECEIVE_LIMITS).unwrap()
        else {
            panic!("兴趣结果");
        };
        *response
    }
}

// r/e 服从服务端配置，h 与明确中心保持原值，世界端点的裁剪同时用于计数和真实兴趣。
#[test]
fn policy_clips_only_preferences_and_keeps_the_boundary_center_and_input_halo() {
    let mut f = Fixture::new(128, 128, 256);
    f.limits.interest.max_display_radius = 1;
    f.limits.interest.max_retention_extra = 2;
    let center = ChunkKey::containing(WorldPos::new(SpaceId(u32::MAX), [i64::MAX; 3]));
    let demand = request(1, center, u32::MAX, 1, u32::MAX, capacity(27));
    f.client
        .try_send(ClientControl::Subscribe {
            subscription: f.id(1),
            request: demand,
        })
        .unwrap();
    f.requests().unwrap();
    f.supply(1).unwrap();
    let response = f.response();
    assert_eq!(response.outcome(), InterestOutcome::Accepted);
    let approved = response.approved().unwrap();
    assert_eq!(approved.request(), demand);
    assert_eq!(approved.center(), center);
    assert_eq!(approved.display_radius(), 1);
    assert_eq!(approved.required_input_halo(), 1);
    assert_eq!(approved.retention_extra(), 2);
    let subscription = &f.session.subscriptions[&1];
    assert_eq!(
        subscription.load,
        VoxelBox::from(&ChunkRange::around(center, 2))
    );
    assert_eq!(
        subscription.retention,
        VoxelBox::from(&ChunkRange::around(center, 4))
    );
    assert_eq!(f.world.desired_len(), 27);
    let generated = f.generate();
    assert_eq!(generated.len(), 27);
    assert_eq!(generated[0], center);
    assert!(
        generated
            .iter()
            .all(|key| ChunkRange::around(center, 2).contains(*key))
    );
}

// 维护规模、单批必要项和该组累计暂存三项各自独立受检，整组最坏原子变化不能靠初发分窗规避。
#[test]
fn every_client_count_is_checked_before_approving_the_complete_load_set() {
    for cap in [
        InterestCapacity::new(26, 27, 27),
        InterestCapacity::new(27, 26, 27),
        InterestCapacity::new(27, 27, 26),
        capacity(0),
    ] {
        let mut f = Fixture::new(128, 128, 256);
        f.client
            .try_send(ClientControl::Subscribe {
                subscription: f.id(1),
                request: request(1, key(0), 1, 0, 0, cap),
            })
            .unwrap();
        f.requests().unwrap();
        assert_eq!(f.world.desired_len(), 0);
        assert_eq!(f.next_interest, 0);
        assert!(f.session.subscriptions.is_empty());
        assert_eq!(f.session.interests.len(), 1);
        f.supply(1).unwrap();
        let rejected = f.response();
        assert_eq!(
            rejected.outcome(),
            InterestOutcome::Rejected(InterestRejection::Capacity)
        );
        assert_eq!(rejected.approved(), None);
        f.client
            .try_send(ClientControl::UpdateInterest {
                subscription: f.id(1),
                request: request(2, key(0), 1, 0, 0, capacity(27)),
            })
            .unwrap();
        f.requests().unwrap();
        f.supply(1).unwrap();
        assert_eq!(f.response().outcome(), InterestOutcome::Accepted);
        assert_eq!(f.world.desired_len(), 27);
    }
}

// 同版相同正文重送原结果，冲突正文回送明确结果，旧请求完整保留最高进度与待回复槽。
#[test]
fn retries_conflicts_stale_requests_and_exhausted_versions_preserve_authoritative_progress() {
    let mut f = Fixture::new(128, 128, 256);
    let first = request(1, key(0), 0, 0, 0, capacity(1));
    f.client
        .try_send(ClientControl::Subscribe {
            subscription: f.id(1),
            request: first,
        })
        .unwrap();
    f.requests().unwrap();
    f.supply(1).unwrap();
    let accepted = f.response();
    let approved = accepted.approved().unwrap();
    for demand in [first, request(1, key(10), 0, 0, 0, capacity(1)), first] {
        f.client
            .try_send(ClientControl::UpdateInterest {
                subscription: f.id(1),
                request: demand,
            })
            .unwrap();
        f.requests().unwrap();
        f.supply(1).unwrap();
        let response = f.response();
        assert_eq!(response.approved(), Some(approved));
        if demand == first {
            assert_eq!(response, accepted);
        } else {
            assert_eq!(
                response.outcome(),
                InterestOutcome::Rejected(InterestRejection::VersionConflict)
            );
        }
        assert_eq!(f.session.interests[&1].request, first);
    }
    let rejected = request(2, key(20), 0, 0, 0, capacity(0));
    f.client
        .try_send(ClientControl::UpdateInterest {
            subscription: f.id(1),
            request: rejected,
        })
        .unwrap();
    f.requests().unwrap();
    let highest = f.session.interests[&1].result;
    let slot = std::ptr::from_ref(f.session.interests[&1].pending.as_deref().unwrap());
    f.client
        .try_send(ClientControl::UpdateInterest {
            subscription: f.id(1),
            request: first,
        })
        .unwrap();
    f.requests().unwrap();
    assert_eq!(f.session.interests[&1].result, highest);
    assert!(std::ptr::eq(
        f.session.interests[&1].pending.as_deref().unwrap(),
        slot
    ));
    assert_eq!(highest.processed_version(), version(2));
    assert_eq!(highest.approved(), Some(approved));
    f.client
        .try_send(ClientControl::UpdateInterest {
            subscription: f.id(1),
            request: request(u64::MAX, key(30), 0, 0, 0, capacity(1)),
        })
        .unwrap();
    f.requests().unwrap();
    let exhausted = f.session.interests[&1].result;
    f.client
        .try_send(ClientControl::UpdateInterest {
            subscription: f.id(1),
            request: first,
        })
        .unwrap();
    f.requests().unwrap();
    assert_eq!(f.session.interests[&1].result, exhausted);
    assert_eq!(exhausted.processed_version(), version(u64::MAX));
    assert_eq!(exhausted.approved().unwrap().center(), key(30));
}

// 新版容量/非法请求只推进尝试事实；旧 world、确认、待交付对象、差额和批次绝对期限全部保留。
#[test]
fn rejected_updates_leave_world_reconciliation_frozen_delivery_and_original_deadline_unchanged() {
    let mut f = Fixture::new(128, 128, 256);
    f.client
        .try_send(ClientControl::Subscribe {
            subscription: f.id(1),
            request: request(1, key(0), 1, 0, 0, capacity(27)),
        })
        .unwrap();
    f.requests().unwrap();
    f.generate();
    f.supply(1).unwrap();
    let approved = f.response().approved();
    let original = &f.session.subscriptions[&1];
    let range = original.range.clone();
    let bytes = original.reconciliation.payload_bytes();
    let sizes = original.reconciliation.work_sizes();
    let capacities = original.reconciliation.key_capacities();
    let head = original.delivery.as_ref().unwrap().head();
    let object = std::ptr::from_ref(original.delivery.as_ref().unwrap());
    for demand in [
        request(2, key(50), 1, 0, 0, capacity(26)),
        request(3, key(50), 0, 3, 0, capacity(1024)),
    ] {
        f.client
            .try_send(ClientControl::UpdateInterest {
                subscription: f.id(1),
                request: demand,
            })
            .unwrap();
        f.requests().unwrap();
        let current = &f.session.subscriptions[&1];
        assert_eq!(current.range, range);
        assert_eq!(f.world.desired_len(), 27);
        assert_eq!(current.reconciliation.payload_bytes(), bytes);
        assert_eq!(current.reconciliation.work_sizes(), sizes);
        assert_eq!(current.reconciliation.key_capacities(), capacities);
        assert_eq!(current.reconciliation.confirmed_position(), None);
        assert_eq!(current.reconciliation.held_len(), 0);
        assert_eq!(current.delivery.as_ref().unwrap().head(), head);
        assert!(std::ptr::eq(current.delivery.as_ref().unwrap(), object));
        assert_eq!(f.session.interests[&1].result.approved(), approved);
    }
    assert_eq!(
        f.session.interests[&1].result.outcome(),
        InterestOutcome::Rejected(InterestRejection::InvalidRequest)
    );
    f.now += f
        .limits
        .batch_max_age
        .checked_sub(Duration::from_nanos(1))
        .unwrap();
    f.supply(0).unwrap();
    f.now += Duration::from_nanos(1);
    assert!(matches!(f.supply(0), Err(DisconnectReason::TimedOut)));
    assert!(f.world.load_requests(128).unwrap().is_empty());
}

// world 工作预算或含 retention 保护的 K 失败时，拒绝在任何兴趣变更前完成。
#[test]
fn world_work_and_retained_residency_capacity_fail_atomically() {
    for work_failure in [true, false] {
        let mut f = Fixture::new(if work_failure { 1 } else { 128 }, 1, 256);
        f.client
            .try_send(ClientControl::Subscribe {
                subscription: f.id(1),
                request: request(1, key(0), 0, 0, 0, capacity(128)),
            })
            .unwrap();
        f.requests().unwrap();
        f.generate();
        f.supply(1).unwrap();
        let approved = f.response().approved();
        let original = f.session.subscriptions[&1].range.clone();
        let demand = if work_failure {
            request(2, key(8), 1, 0, 0, capacity(128))
        } else {
            request(2, key(8), 0, 0, 8, capacity(128))
        };
        f.client
            .try_send(ClientControl::UpdateInterest {
                subscription: f.id(1),
                request: demand,
            })
            .unwrap();
        f.requests().unwrap();
        assert_eq!(
            f.session.interests[&1].result.outcome(),
            InterestOutcome::Rejected(InterestRejection::Capacity)
        );
        assert_eq!(f.session.interests[&1].result.approved(), approved);
        assert_eq!(f.session.subscriptions[&1].range, original);
        assert_eq!(f.world.desired_len(), 1);
        assert!(matches!(f.world.snapshot(key(0)), Lookup::Known(_)));
        assert!(f.world.load_requests(128).unwrap().is_empty());
    }
}

// 首次拒绝保留有界生命周期及结果责任，不能靠连续拒绝绕过订阅额度；取消后新身份才可占槽。
#[test]
fn first_rejections_consume_subscription_slots_and_cancel_retires_the_result_responsibility() {
    let mut f = Fixture::new(128, 128, 256);
    f.limits.subscriptions_per_connection = count(2);
    for serial in 1..=2 {
        f.client
            .try_send(ClientControl::Subscribe {
                subscription: f.id(serial),
                request: request(1, key(0), 0, 3, 0, capacity(1)),
            })
            .unwrap();
    }
    f.requests().unwrap();
    assert_eq!(f.session.interests.len(), 2);
    assert!(f.session.subscriptions.is_empty());
    f.client
        .try_send(ClientControl::Subscribe {
            subscription: f.id(3),
            request: request(1, key(0), 0, 0, 0, capacity(1)),
        })
        .unwrap();
    assert!(matches!(f.requests(), Err(DisconnectReason::Capacity)));
    f.client.try_send(ClientControl::Cancel(f.id(1))).unwrap();
    f.requests().unwrap();
    assert_eq!(f.session.interests.len(), 1);
    f.client
        .try_send(ClientControl::Subscribe {
            subscription: f.id(4),
            request: request(1, key(0), 0, 0, 0, capacity(1)),
        })
        .unwrap();
    f.requests().unwrap();
    f.client
        .try_send(ClientControl::Subscribe {
            subscription: f.id(1),
            request: request(2, key(10), 0, 0, 0, capacity(1)),
        })
        .unwrap();
    f.requests().unwrap();
    assert_eq!(f.session.interests.len(), 2);
    assert!(!f.session.interests.contains_key(&1));
    assert_eq!(f.world.desired_len(), 1);
}

// 控制满时原 Box 原位重试，持续新尝试只占一个槽，并完整报告最高进度及当前成功批准。
#[test]
fn backpressure_and_merging_keep_one_reliable_latest_result_slot() {
    let mut f = Fixture::new(128, 128, 1);
    let filler = ServerControl::Cancelled(BatchId::new(f.id(1), NonZeroU64::MIN));
    f.session
        .connection
        .as_mut()
        .unwrap()
        .transport
        .try_send_control(filler.clone())
        .unwrap();
    for v in 1..=100 {
        f.client
            .try_send(if v == 1 {
                ClientControl::Subscribe {
                    subscription: f.id(1),
                    request: request(v, key(0), 0, 0, 0, capacity(1)),
                }
            } else {
                ClientControl::UpdateInterest {
                    subscription: f.id(1),
                    request: request(v, key(10), 0, 0, 0, capacity(0)),
                }
            })
            .unwrap();
        f.requests().unwrap();
        f.supply(1).unwrap();
        assert_eq!(f.session.interests.len(), 1);
        assert_eq!(
            f.session.interests[&1]
                .pending
                .as_ref()
                .unwrap()
                .processed_version(),
            version(v)
        );
    }
    let object = std::ptr::from_ref(f.session.interests[&1].pending.as_deref().unwrap());
    for _ in 0..3 {
        f.supply(1).unwrap();
        assert!(std::ptr::eq(
            f.session.interests[&1].pending.as_deref().unwrap(),
            object
        ));
    }
    assert_eq!(
        f.client.try_receive_control(RECEIVE_LIMITS).unwrap(),
        filler
    );
    f.supply(1).unwrap();
    let response = f.response();
    assert_eq!(response.processed_version(), version(100));
    assert_eq!(response.approved().unwrap().request_version(), version(1));
    assert_eq!(
        response.outcome(),
        InterestOutcome::Rejected(InterestRejection::Capacity)
    );
    assert!(f.session.interests[&1].pending.is_none());
    assert_eq!(
        f.client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
}

// 每个组的 M/required/staged 独立计数；持续活跃的两个可靠结果 owner 在单消息预算下轮转。
#[test]
fn per_subscription_counts_and_one_message_result_fairness_are_independent() {
    let mut f = Fixture::new(2, 2, 256);
    for serial in 1..=2 {
        f.client
            .try_send(ClientControl::Subscribe {
                subscription: f.id(serial),
                request: request(1, key(i64::try_from(serial).unwrap()), 0, 0, 0, capacity(1)),
            })
            .unwrap();
    }
    f.requests().unwrap();
    assert_eq!(f.world.desired_len(), 2);
    for v in 2..=8 {
        f.supply(1).unwrap();
        let first = f.response();
        f.client
            .try_send(ClientControl::UpdateInterest {
                subscription: first.subscription(),
                request: request(v, first.approved().unwrap().center(), 0, 0, 0, capacity(1)),
            })
            .unwrap();
        f.requests().unwrap();
        f.supply(1).unwrap();
        let second = f.response();
        assert_ne!(first.subscription(), second.subscription());
        f.client
            .try_send(ClientControl::UpdateInterest {
                subscription: second.subscription(),
                request: request(v, second.approved().unwrap().center(), 0, 0, 0, capacity(1)),
            })
            .unwrap();
        f.requests().unwrap();
    }
}

// 旧 manifest/载荷在新版批准后仍按自己的批准完成 Installed，下一批才绑定新中心与范围。
#[test]
fn a_new_approval_does_not_rewrite_the_frozen_batch_or_its_installation() {
    let mut f = Fixture::new(128, 128, 256);
    f.client
        .try_send(ClientControl::Subscribe {
            subscription: f.id(1),
            request: request(1, key(0), 0, 0, 0, capacity(1)),
        })
        .unwrap();
    f.requests().unwrap();
    f.generate();
    f.supply(0).unwrap();
    let old = f.session.interests[&1].result.approved().unwrap();
    f.client
        .try_send(ClientControl::UpdateInterest {
            subscription: f.id(1),
            request: request(2, key(10), 0, 0, 0, capacity(1)),
        })
        .unwrap();
    f.requests().unwrap();
    f.supply(8).unwrap();
    let current = f.response().approved().unwrap();
    assert_eq!(current.request_version(), version(2));
    let ServerControl::Manifest(manifest) = f.client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("旧冻结批");
    };
    assert_eq!(manifest.approval(), old);
    assert_eq!(manifest.required(), [key(0)]);
    assert_eq!(
        f.client
            .try_receive_chunk(RECEIVE_LIMITS)
            .unwrap()
            .update
            .key(),
        key(0)
    );
    f.client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: manifest.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    f.requests().unwrap();
    assert_eq!(f.session.interests[&1].result.approved(), Some(current));
    assert_eq!(
        f.session.holding_boundary(f.id(1)).unwrap().batch(),
        manifest.id()
    );
    f.generate();
    f.supply(8).unwrap();
    let ServerControl::Manifest(next) = f.client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("新批准批");
    };
    assert_eq!(next.approval(), current);
    assert_eq!(next.unmaintained(), [key(0)]);
    assert_eq!(next.required(), [key(10)]);
}

// 显示和 retention 改变而 L 相同，只发送新批准；旧 M 保持有效且无需伪造数据批次。
#[test]
fn changed_display_and_retention_with_the_same_load_need_only_an_interest_result() {
    let mut f = Fixture::new(128, 128, 256);
    f.client
        .try_send(ClientControl::Subscribe {
            subscription: f.id(1),
            request: request(1, key(0), 1, 0, 0, capacity(27)),
        })
        .unwrap();
    f.requests().unwrap();
    f.generate();
    f.supply(64).unwrap();
    f.response();
    let ServerControl::Manifest(initial) = f.client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("初始批");
    };
    for _ in 0..27 {
        f.client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    }
    f.client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: initial.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    f.requests().unwrap();
    f.client
        .try_send(ClientControl::UpdateInterest {
            subscription: f.id(1),
            request: request(2, key(0), 0, 1, 3, capacity(27)),
        })
        .unwrap();
    f.requests().unwrap();
    f.supply(64).unwrap();
    let approved = f.response().approved().unwrap();
    assert_eq!(approved.display_radius(), 0);
    assert_eq!(approved.required_input_halo(), 1);
    assert_eq!(approved.retention_extra(), 3);
    assert_eq!(f.world.desired_len(), 27);
    assert_eq!(
        f.session.holding_boundary(f.id(1)).unwrap().batch(),
        initial.id()
    );
    assert_eq!(
        f.client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
    assert!(matches!(
        f.client.try_receive_chunk(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    ));
}

fn cube_client(run: WorldRun, session: SessionId, transport: net::LocalClient) -> bevy_app::App {
    use bevy_app::App;
    use replica::{ClientLimits, ClientSession, GroupId, ReplicaLimits};
    let replica = ReplicaLimits {
        pending_batches: count(4),
        chunks_per_batch: count(27),
        staged_chunks: count(27),
        staged_bytes: count(4_000_000),
        rebuild_bytes: count(4_000_000),
        confirmed_chunks: count(27),
        confirmed_bytes: count(4_000_000),
        max_wait: Duration::from_secs(5),
    };
    let mut client = ClientSession::new(
        run,
        Arc::new(content::compile(&[]).unwrap()),
        session,
        ClientLimits {
            groups: count(1),
            pending_facts: count(16),
            pending_fact_bytes: count(1_000_000),
            receive: RECEIVE_LIMITS,
            receive_control: count(64),
            receive_chunks: count(64),
            send_control: count(64),
            resync_attempts: count(2),
            audit: replica::ClientAuditLimits::for_replica(replica).unwrap(),
            replica,
        },
        transport,
    )
    .unwrap();
    client.request(GroupId(0), key(0), 1, 0, 0, 0).unwrap();
    let mut app = App::new();
    replica::install_client(&mut app, client).unwrap();
    app
}

// 新协议的真实客户端经过批准、完整批采用及 Installed 移动，部分近处结果保持旧完整视图。
#[test]
fn actual_client_uses_approved_cubes_and_atomically_installs_the_complete_movement_batch() {
    use replica::{ClientSession, GroupId};

    let Fixture {
        mut world,
        mut session,
        client: transport,
        limits,
        mut next_interest,
        now,
    } = Fixture::new(256, 256, 256);
    let id = SubscriptionId::new(session.id, NonZeroU64::MIN);
    let mut app = cube_client(world.run_id(), session.id, transport);
    app.update();
    session
        .requests(&mut world, &mut next_interest, limits, 64, now)
        .unwrap();
    let jobs = world.load_requests(256).unwrap();
    assert_eq!(jobs.len(), 27);
    for job in jobs {
        world.complete(job.run(&mut ())).unwrap();
    }
    session.supply(&mut world, limits, 64, now).unwrap();
    app.update();
    {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        let candidate = client.prepare(GroupId(0), now).unwrap().unwrap();
        assert_eq!(candidate.approval().center(), key(0));
        assert_eq!(candidate.view().chunks().count(), 27);
        client.adopt(GroupId(0), candidate, now).unwrap();
    }
    app.update();
    session
        .requests(&mut world, &mut next_interest, limits, 64, now)
        .unwrap();
    let old = Arc::clone(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .confirmed(),
    );
    {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        assert_eq!(client.request(GroupId(0), key(1), 1, 0, 0, 0).unwrap(), id);
    }
    app.update();
    session
        .requests(&mut world, &mut next_interest, limits, 64, now)
        .unwrap();
    let jobs = world.load_requests(256).unwrap();
    assert_eq!(jobs.len(), 9);
    for job in jobs {
        world.complete(job.run(&mut ())).unwrap();
    }
    session.supply(&mut world, limits, 3, now).unwrap();
    app.update();
    {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        assert!(client.prepare(GroupId(0), now).unwrap().is_none());
        assert!(Arc::ptr_eq(
            client.replica(GroupId(0)).unwrap().confirmed(),
            &old
        ));
    }
    session.supply(&mut world, limits, 64, now).unwrap();
    app.update();
    {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        let candidate = client.prepare(GroupId(0), now).unwrap().unwrap();
        assert_eq!(candidate.approval().center(), key(1));
        assert_eq!(candidate.approval().request_version(), version(2));
        let range = ChunkRange::around(key(1), 1);
        assert_eq!(candidate.view().chunks().count(), 27);
        assert!(
            candidate
                .view()
                .chunks()
                .all(|snapshot| range.contains(snapshot.key()))
        );
        client.adopt(GroupId(0), candidate, now).unwrap();
    }
    app.update();
    session
        .requests(&mut world, &mut next_interest, limits, 64, now)
        .unwrap();
    assert_eq!(session.held_len(id), 27);
    assert_eq!(
        session.interests[&1].result.approved().unwrap().center(),
        key(1)
    );
}

// 审计 Frozen 后的新需求按版本拒绝，审计边界和旧批准仍完整保留；停止后仍需先取消生命周期。
#[test]
fn interest_requests_during_a_frozen_audit_keep_the_old_approval_and_boundary() {
    use net::HoldingDigestBuilder;

    let mut f = Fixture::new(128, 128, 256);
    f.client
        .try_send(ClientControl::Subscribe {
            subscription: f.id(1),
            request: request(1, key(0), 0, 0, 0, capacity(1)),
        })
        .unwrap();
    f.requests().unwrap();
    f.generate();
    f.supply(8).unwrap();
    let approved = f.response().approved();
    let ServerControl::Manifest(initial) = f.client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("初始批");
    };
    f.client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    f.client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: initial.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    f.requests().unwrap();
    f.session.audit_due(f.id(1), f.now);
    f.supply(8).unwrap();
    let ServerControl::AuditBegin { round, boundary } =
        f.client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("审计 Begin");
    };
    let mut builder = HoldingDigestBuilder::new(f.world.content_id(), boundary);
    for entry in f.session.holding_entries(f.id(1)) {
        builder.push(entry).unwrap();
    }
    f.client
        .try_send(ClientControl::AuditFrozen {
            round,
            boundary,
            through: Some(NonZeroU64::MIN),
            digest: builder.finish(),
            page_entries: std::num::NonZeroU32::MIN,
        })
        .unwrap();
    f.requests().unwrap();
    f.client
        .try_send(ClientControl::UpdateInterest {
            subscription: f.id(1),
            request: request(2, key(10), 0, 0, 0, capacity(1)),
        })
        .unwrap();
    f.requests().unwrap();
    assert_eq!(
        f.session.interests[&1].result.outcome(),
        InterestOutcome::Rejected(InterestRejection::InvalidRequest)
    );
    assert_eq!(f.session.interests[&1].result.approved(), approved);
    assert_eq!(f.session.holding_boundary(f.id(1)), Some(boundary));
    assert_eq!(f.world.desired_len(), 1);
    assert_eq!(
        f.session.subscriptions[&1].range,
        ChunkRange::around(key(0), 0)
    );
}

// 新范围缩小也先保护完整旧 M 和非空 H；拒绝后连同当前补丁冻结与确认边界一起保留。
#[test]
fn smaller_candidate_limits_cannot_erase_existing_maintenance_holdings_or_pending_work() {
    let mut f = Fixture::new(128, 128, 256);
    f.client
        .try_send(ClientControl::Subscribe {
            subscription: f.id(1),
            request: request(1, key(0), 1, 0, 0, capacity(27)),
        })
        .unwrap();
    f.requests().unwrap();
    f.generate();
    f.supply(64).unwrap();
    let approved = f.response().approved();
    let ServerControl::Manifest(initial) = f.client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("初始批");
    };
    for _ in 0..27 {
        f.client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    }
    f.client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: initial.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    f.requests().unwrap();
    let holdings = f.session.holding_entries(f.id(1));
    let boundary = f.session.holding_boundary(f.id(1));
    let Lookup::Known(original) = f.world.snapshot(key(0)) else {
        panic!("确认来源");
    };
    f.world
        .publish(vec![crate::tests::publication::edited_update(
            &original, 200,
        )])
        .unwrap();
    f.supply(0).unwrap();
    let bytes = f.session.subscriptions[&1].reconciliation.payload_bytes();
    let head = f.session.subscriptions[&1]
        .delivery
        .as_ref()
        .unwrap()
        .head();
    for (v, cap) in [
        (2, InterestCapacity::new(26, 27, 27)),
        (3, InterestCapacity::new(27, 26, 27)),
        (4, InterestCapacity::new(27, 27, 26)),
    ] {
        f.client
            .try_send(ClientControl::UpdateInterest {
                subscription: f.id(1),
                request: request(v, key(50), 0, 0, 0, cap),
            })
            .unwrap();
        f.requests().unwrap();
        assert_eq!(
            f.session.interests[&1].result.outcome(),
            InterestOutcome::Rejected(InterestRejection::Capacity)
        );
        assert_eq!(f.session.interests[&1].result.approved(), approved);
        assert_eq!(f.session.holding_entries(f.id(1)), holdings);
        assert_eq!(f.session.holding_boundary(f.id(1)), boundary);
        assert_eq!(
            f.session.subscriptions[&1].reconciliation.payload_bytes(),
            bytes
        );
        assert_eq!(
            f.session.subscriptions[&1]
                .delivery
                .as_ref()
                .unwrap()
                .head(),
            head
        );
        assert_eq!(
            f.session.subscriptions[&1].range,
            ChunkRange::around(key(0), 1)
        );
    }
}

// world 容量拒绝消耗尝试版；资源后来释放时同版重试仍回原结果，显式新版才重新接纳。
#[test]
fn rejected_versions_do_not_reexecute_admission_after_world_capacity_is_released() {
    let mut f = Fixture::new(1, 1, 256);
    for serial in 1..=2 {
        f.client
            .try_send(ClientControl::Subscribe {
                subscription: f.id(serial),
                request: request(1, key(i64::try_from(serial).unwrap()), 0, 0, 0, capacity(1)),
            })
            .unwrap();
    }
    f.requests().unwrap();
    let rejected = f.session.interests[&2].result;
    assert_eq!(
        rejected.outcome(),
        InterestOutcome::Rejected(InterestRejection::Capacity)
    );
    f.client.try_send(ClientControl::Cancel(f.id(1))).unwrap();
    f.requests().unwrap();
    f.client
        .try_send(ClientControl::Subscribe {
            subscription: f.id(2),
            request: request(1, key(2), 0, 0, 0, capacity(1)),
        })
        .unwrap();
    f.requests().unwrap();
    assert_eq!(f.session.interests[&2].result, rejected);
    assert_eq!(f.world.desired_len(), 0);
    f.client
        .try_send(ClientControl::UpdateInterest {
            subscription: f.id(2),
            request: request(2, key(2), 0, 0, 0, capacity(1)),
        })
        .unwrap();
    f.requests().unwrap();
    assert_eq!(
        f.session.interests[&2].result.outcome(),
        InterestOutcome::Accepted
    );
    assert_eq!(f.world.desired_len(), 1);
}
