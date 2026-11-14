use std::{
    collections::{HashMap, VecDeque},
    time::Instant,
};

use net::{
    BatchChange, BatchId, BatchManifest, ChunkResult, ClientControl, ReceiveError, SendError,
    ServerControl, ServerTransport, SessionId, SubscriptionId,
};
use space::{CHUNK_LEVEL, ChunkKey, VoxelBox};
use world::{InterestId, Residency, ResidencyError};
use world_state::{CommitPoint, WorldRun};
use worldgen::Generator;

use crate::{DisconnectReason, SessionLimits};

/// 已建立的窄传输连接。宿主只装配能力，不读取传输实现的内部状态。
///
/// 不同实现可以同时接入同一次运行，连接身份由建立会话的调用方分配。
pub struct ServerConnection {
    pub(crate) id: SessionId,
    transport: Box<dyn ServerTransport + Send + Sync>,
}
impl ServerConnection {
    /// 移交一条已建立的连接，不通过控制句柄暴露世界查询。
    #[must_use]
    pub fn new(id: SessionId, transport: impl ServerTransport + Send + Sync + 'static) -> Self {
        Self {
            id,
            transport: Box::new(transport),
        }
    }

    /// 本连接身份。
    #[must_use]
    pub const fn id(&self) -> SessionId {
        self.id
    }
}

struct Delivery {
    control: Option<ServerControl>,
    chunks: VecDeque<ChunkResult>,
}
impl Delivery {
    fn payload_bytes(&self) -> Option<usize> {
        self.chunks.iter().try_fold(0_usize, |bytes, result| {
            bytes.checked_add(result.snapshot.data().data().memory_usage().total_bytes())
        })
    }

    fn send(
        &mut self,
        transport: &mut dyn ServerTransport,
        budget: &mut usize,
    ) -> Result<bool, DisconnectReason> {
        if *budget == 0 {
            return Ok(false);
        }
        if let Some(control) = self.control.take() {
            match transport.try_send_control(control) {
                Ok(()) => *budget -= 1,
                Err(SendError::Full(control)) => {
                    self.control = Some(control);
                    return Ok(false);
                }
                Err(SendError::TooLarge(_)) => return Err(DisconnectReason::MessageTooLarge),
                Err(SendError::Disconnected(_)) => return Err(DisconnectReason::PeerClosed),
            }
        }
        while *budget != 0 {
            let Some(result) = self.chunks.pop_front() else {
                break;
            };
            match transport.try_send_chunk(result) {
                Ok(()) => *budget -= 1,
                Err(SendError::Full(result)) => {
                    self.chunks.push_front(result);
                    return Ok(false);
                }
                Err(SendError::TooLarge(_)) => return Err(DisconnectReason::MessageTooLarge),
                Err(SendError::Disconnected(_)) => return Err(DisconnectReason::PeerClosed),
            }
        }
        Ok(self.control.is_none() && self.chunks.is_empty())
    }
}

struct Subscription {
    id: SubscriptionId,
    interest: InterestId,
    load: VoxelBox,
    retention: VoxelBox,
    priority: u8,
    keys: Vec<ChunkKey>,
    started: Instant,
    delivery: Option<Delivery>,
    delivered: bool,
}

pub(crate) struct Session {
    id: SessionId,
    connection: Option<ServerConnection>,
    latest_serial: u64,
    subscriptions: HashMap<u64, Subscription>,
    reason: Option<DisconnectReason>,
}
impl Session {
    pub(crate) fn new(connection: ServerConnection) -> Self {
        Self {
            id: connection.id,
            connection: Some(connection),
            latest_serial: 0,
            subscriptions: HashMap::new(),
            reason: None,
        }
    }

    pub(crate) fn disconnect<G: Generator + 'static>(
        &mut self,
        reason: DisconnectReason,
        residency: &mut Residency<G>,
    ) {
        self.connection = None;
        for (_, subscription) in self.subscriptions.drain() {
            residency.remove_interest(subscription.interest);
        }
        self.reason = Some(reason);
    }

    pub(crate) fn requests<G: Generator + 'static>(
        &mut self,
        residency: &mut Residency<G>,
        next_interest: &mut u64,
        limits: SessionLimits,
        resident_limit: usize,
        budget: usize,
        now: Instant,
    ) -> Result<(), DisconnectReason> {
        if self.connection.is_none() {
            return Ok(());
        }
        for _ in 0..budget {
            let control = match self
                .connection
                .as_mut()
                .map(|connection| connection.transport.try_receive())
            {
                Some(Ok(control)) => control,
                Some(Err(ReceiveError::Empty)) | None => break,
                Some(Err(ReceiveError::Disconnected)) => return Err(DisconnectReason::PeerClosed),
            };
            let subscription = match &control {
                ClientControl::Subscribe { subscription, .. }
                | ClientControl::Cancel(subscription)
                | ClientControl::Resync(subscription) => *subscription,
            };
            if subscription.session() != self.id {
                return Err(DisconnectReason::InvalidRequest);
            }
            let serial = subscription.serial().get();
            match control {
                ClientControl::Subscribe {
                    subscription,
                    load,
                    retention,
                    priority,
                } => {
                    if serial <= self.latest_serial {
                        if let Some(previous) = self.subscriptions.get(&serial)
                            && (previous.load != load
                                || previous.retention != retention
                                || previous.priority != priority)
                        {
                            return Err(DisconnectReason::InvalidRequest);
                        }
                        continue;
                    }
                    if self.subscriptions.len() == limits.subscriptions_per_connection.get() {
                        return Err(DisconnectReason::Capacity);
                    }
                    *next_interest = next_interest
                        .checked_add(1)
                        .ok_or(DisconnectReason::InvalidRequest)?;
                    let interest = InterestId(*next_interest);
                    residency
                        .set_interest(interest, load, retention, priority)
                        .map_err(DisconnectReason::Request)?;
                    if residency.stats().desired > resident_limit {
                        residency.remove_interest(interest);
                        return Err(DisconnectReason::Capacity);
                    }
                    let keys = load.cover_at_level(CHUNK_LEVEL).and_then(|cover| {
                        cover.map(ChunkKey::try_from).collect::<Result<Vec<_>, _>>()
                    });
                    let keys = match keys {
                        Ok(keys) => keys,
                        Err(error) => {
                            residency.remove_interest(interest);
                            return Err(DisconnectReason::Request(ResidencyError::Space(error)));
                        }
                    };
                    self.subscriptions.insert(
                        serial,
                        Subscription {
                            id: subscription,
                            interest,
                            load,
                            retention,
                            priority,
                            keys,
                            started: now,
                            delivery: None,
                            delivered: false,
                        },
                    );
                }
                ClientControl::Cancel(_) | ClientControl::Resync(_) => {
                    if let Some(previous) = self.subscriptions.remove(&serial) {
                        residency.remove_interest(previous.interest);
                    }
                }
            }
            self.latest_serial = self.latest_serial.max(serial);
        }
        Ok(())
    }

    pub(crate) fn wants(&self, key: ChunkKey) -> bool {
        self.subscriptions
            .values()
            .any(|subscription| subscription.keys.contains(&key))
    }

    pub(crate) fn supply<G: Generator + 'static>(
        &mut self,
        residency: &Residency<G>,
        run: WorldRun,
        limits: SessionLimits,
        mut budget: usize,
        now: Instant,
    ) -> Result<(), DisconnectReason> {
        let Some(connection) = &mut self.connection else {
            return Ok(());
        };
        if self.subscriptions.values().any(|subscription| {
            !subscription.delivered
                && now.saturating_duration_since(subscription.started) >= limits.max_wait
        }) {
            return Err(DisconnectReason::TimedOut);
        }
        let mut bytes = self
            .subscriptions
            .values()
            .filter_map(|subscription| subscription.delivery.as_ref())
            .try_fold(0_usize, |used, delivery| {
                used.checked_add(delivery.payload_bytes()?)
            })
            .ok_or(DisconnectReason::Capacity)?;
        for subscription in self.subscriptions.values_mut() {
            if subscription.delivered {
                continue;
            }
            if subscription.delivery.is_none() {
                let snapshots: Option<Vec<_>> = subscription
                    .keys
                    .iter()
                    .map(|&key| match residency.snapshot(key) {
                        voxel::Lookup::Known(snapshot) => Some(snapshot),
                        voxel::Lookup::NotResident => None,
                    })
                    .collect();
                let Some(snapshots) = snapshots else {
                    continue;
                };
                let batch = BatchId::new(subscription.id, std::num::NonZeroU64::MIN);
                let manifest = BatchManifest::new(
                    batch,
                    BatchChange::Snapshot {
                        at: CommitPoint::baseline(run),
                    },
                    subscription.keys.clone(),
                )
                .map_err(|_| DisconnectReason::InvalidRequest)?;
                let delivery = Delivery {
                    control: Some(ServerControl::Manifest(manifest)),
                    chunks: snapshots
                        .into_iter()
                        .map(|snapshot| ChunkResult { batch, snapshot })
                        .collect(),
                };
                bytes = bytes
                    .checked_add(delivery.payload_bytes().ok_or(DisconnectReason::Capacity)?)
                    .ok_or(DisconnectReason::Capacity)?;
                if bytes > limits.pending_payload_bytes.get() {
                    return Err(DisconnectReason::Capacity);
                }
                subscription.delivery = Some(delivery);
            }
            if let Some(delivery) = &mut subscription.delivery {
                let before = delivery.payload_bytes().ok_or(DisconnectReason::Capacity)?;
                subscription.delivered =
                    delivery.send(connection.transport.as_mut(), &mut budget)?;
                let remaining = delivery.payload_bytes().ok_or(DisconnectReason::Capacity)?;
                bytes -= before - remaining;
                if subscription.delivered {
                    subscription.delivery = None;
                } else {
                    break;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn finish(self) -> ConnectionReport {
        ConnectionReport {
            session: self.id,
            disconnected: self.reason,
        }
    }
}

/// 一条初始连接的结束原因，不携带权威数据或客户端副本。
#[derive(Debug)]
pub struct ConnectionReport {
    /// 连接身份。
    pub session: SessionId,
    /// 因连接故障提前退出时的原因，正常随世界停止时为 None。
    pub disconnected: Option<DisconnectReason>,
}
