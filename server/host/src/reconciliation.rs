use std::{
    collections::HashSet,
    num::NonZeroU64,
    time::{Duration, Instant},
};

use net::{BatchChange, BatchId, BatchManifest, SubscriptionId};
use space::ChunkKey;
use voxel::Lookup;
use world::Residency;
use world_state::{ChunkSnapshot, CommitPoint};
use worldgen::Generator;

use crate::DisconnectReason;

struct Confirmed {
    batch: BatchId,
    at: CommitPoint,
    maintained: HashSet<ChunkKey>,
}

struct Pending {
    manifest: BatchManifest,
    maintained: HashSet<ChunkKey>,
    started: Instant,
}

/// 仅由采用回执推进维护集合和切点，范围更新不追溯改写在途批次。
pub(crate) struct Reconciliation {
    confirmed: Option<Confirmed>,
    pending: Option<Pending>,
    // 连续未满足需求的起点独立于批次，空增量和部分采用不能续期。
    missing_since: Option<Instant>,
}

impl Reconciliation {
    pub(crate) const fn new(now: Instant) -> Self {
        Self {
            confirmed: None,
            pending: None,
            missing_since: Some(now),
        }
    }

    pub(crate) fn update_demand(&mut self, desired: &[ChunkKey], now: Instant) {
        let satisfied = self
            .confirmed
            .as_ref()
            .is_some_and(|confirmed| desired.iter().all(|key| confirmed.maintained.contains(key)));
        if satisfied {
            self.missing_since = None;
        } else {
            self.missing_since.get_or_insert(now);
        }
    }

    pub(crate) fn timed_out(&self, now: Instant, max_wait: Duration) -> bool {
        self.missing_since
            .is_some_and(|started| now.saturating_duration_since(started) >= max_wait)
            || self
                .pending
                .as_ref()
                .is_some_and(|pending| now.saturating_duration_since(pending.started) >= max_wait)
    }

    pub(crate) fn acknowledge(
        &mut self,
        batch: BatchId,
        sending: bool,
    ) -> Result<(), DisconnectReason> {
        if self
            .confirmed
            .as_ref()
            .is_some_and(|previous| previous.batch == batch)
        {
            return Ok(());
        }
        let Some(pending) = &self.pending else {
            return Err(DisconnectReason::InvalidRequest);
        };
        if pending.manifest.id() != batch || sending {
            return Err(DisconnectReason::InvalidRequest);
        }
        let pending = self
            .pending
            .take()
            .ok_or(DisconnectReason::InvalidRequest)?;
        self.confirmed = Some(Confirmed {
            batch,
            at: pending.manifest.change().target(),
            maintained: pending.maintained,
        });
        Ok(())
    }

    pub(crate) fn prepare<G: Generator + 'static>(
        &mut self,
        id: SubscriptionId,
        keys: &[ChunkKey],
        residency: &Residency<G>,
        now: Instant,
    ) -> Result<Option<(BatchManifest, Vec<ChunkSnapshot>)>, DisconnectReason> {
        if self.pending.is_some() {
            return Ok(None);
        }
        let target = residency.published_at();
        let desired: HashSet<_> = keys.iter().copied().collect();
        let mut maintained = HashSet::with_capacity(keys.len());
        let mut snapshots = Vec::new();
        for &key in keys {
            let held = self
                .confirmed
                .as_ref()
                .is_some_and(|confirmed| confirmed.maintained.contains(&key));
            let Lookup::Known(snapshot) = residency.snapshot(key) else {
                if held {
                    return Ok(None);
                }
                continue;
            };
            maintained.insert(key);
            if !held
                || self.confirmed.as_ref().is_some_and(|confirmed| {
                    snapshot.brick_changes().since(confirmed.at.seq()) != [0; 3]
                })
            {
                snapshots.push(snapshot);
            }
        }
        let mut removed: Vec<_> = self.confirmed.as_ref().map_or_else(Vec::new, |confirmed| {
            confirmed.maintained.difference(&desired).copied().collect()
        });
        removed.sort_unstable_by_key(|key| (key.space().0, key.coords()));
        let required = snapshots.iter().map(ChunkSnapshot::key).collect();
        let manifest = match &self.confirmed {
            None => {
                if maintained.is_empty() && !keys.is_empty() {
                    return Ok(None);
                }
                BatchManifest::new(
                    BatchId::new(id, NonZeroU64::MIN),
                    BatchChange::Snapshot { at: target },
                    required,
                )
            }
            Some(previous) => {
                let membership_changed = maintained != previous.maintained;
                if !membership_changed && previous.at == target {
                    return Ok(None);
                }
                let serial = previous
                    .batch
                    .serial()
                    .get()
                    .checked_add(1)
                    .and_then(NonZeroU64::new)
                    .ok_or(DisconnectReason::InvalidRequest)?;
                let batch = BatchId::new(id, serial);
                if membership_changed {
                    BatchManifest::range(batch, previous.at, target, required, removed)
                } else {
                    BatchManifest::new(
                        batch,
                        BatchChange::Delta {
                            base: previous.at,
                            target,
                        },
                        required,
                    )
                }
            }
        }
        .map_err(|_| DisconnectReason::InvalidRequest)?;
        self.pending = Some(Pending {
            manifest: manifest.clone(),
            maintained,
            started: now,
        });
        Ok(Some((manifest, snapshots)))
    }
}

#[cfg(test)]
mod tests {
    use net::SessionId;
    use space::SpaceId;
    use world_state::{RunEpoch, WorldId, WorldRun};

    use super::*;

    fn key(x: i64) -> ChunkKey {
        ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap()
    }

    fn pending(serial: u64, keys: &[ChunkKey], started: Instant) -> Pending {
        let run = WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: RunEpoch::FIRST,
        };
        Pending {
            manifest: BatchManifest::new(
                BatchId::new(
                    SubscriptionId::new(SessionId::new(uuid::Uuid::from_u128(2)), NonZeroU64::MIN),
                    NonZeroU64::new(serial).unwrap(),
                ),
                BatchChange::Snapshot {
                    at: CommitPoint::baseline(run),
                },
                keys.to_vec(),
            )
            .unwrap(),
            maintained: keys.iter().copied().collect(),
            started,
        }
    }

    // 初始部分采用保留原需求期限，旧在途回执也不能把最新缺失需求视为完成。
    #[test]
    fn partial_adoption_preserves_missing_deadline_across_inflight_demand_updates() {
        let now = Instant::now();
        let wait = Duration::from_secs(5);
        let mut reconciliation = Reconciliation::new(now);
        let first = pending(1, &[key(0)], now);
        let batch = first.manifest.id();
        reconciliation.pending = Some(first);
        reconciliation.update_demand(&[key(0), key(1)], now + wait / 2);
        reconciliation.acknowledge(batch, false).unwrap();
        reconciliation.update_demand(&[key(0), key(1)], now + wait / 2);
        assert!(reconciliation.timed_out(now + wait, wait));
    }

    // 需求全部确认后停止就绪计时，后续移动从新缺失开始而不继承旧期限。
    #[test]
    fn satisfied_demand_ends_wait_and_later_movement_starts_a_fresh_deadline() {
        let now = Instant::now();
        let wait = Duration::from_secs(5);
        let mut reconciliation = Reconciliation::new(now);
        let first = pending(1, &[key(0)], now);
        let batch = first.manifest.id();
        reconciliation.pending = Some(first);
        reconciliation.acknowledge(batch, false).unwrap();
        reconciliation.update_demand(&[key(0)], now);
        let later = now + wait * 10;
        assert!(!reconciliation.timed_out(later, wait));
        reconciliation.update_demand(&[key(0), key(1)], later);
        assert!(!reconciliation.timed_out(later + wait / 2, wait));
        assert!(reconciliation.timed_out(later + wait, wait));
    }

    // 最新需求已满足也不能取消旧冻结批次的回执期限。
    #[test]
    fn satisfied_demand_does_not_cancel_pending_batch_deadline() {
        let now = Instant::now();
        let wait = Duration::from_secs(5);
        let mut reconciliation = Reconciliation::new(now);
        let first = pending(1, &[key(0)], now);
        let batch = first.manifest.id();
        reconciliation.pending = Some(first);
        reconciliation.acknowledge(batch, false).unwrap();
        reconciliation.update_demand(&[key(0)], now);
        let later = now + wait * 10;
        reconciliation.pending = Some(pending(2, &[key(0)], later));
        reconciliation.update_demand(&[key(0)], later + wait / 2);
        assert!(!reconciliation.timed_out(later + wait / 2, wait));
        assert!(reconciliation.timed_out(later + wait, wait));
    }
}
