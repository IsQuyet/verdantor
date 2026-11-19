use std::{
    collections::{HashMap, HashSet},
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
    held: HashMap<ChunkKey, CommitPoint>,
}

impl Reconciliation {
    pub(crate) fn new(now: Instant) -> Self {
        Self {
            confirmed: None,
            pending: None,
            missing_since: Some(now),
            held: HashMap::new(),
        }
    }

    pub(crate) fn update_demand(&mut self, desired: &[ChunkKey], now: Instant) {
        let satisfied = self.confirmed.as_ref().is_some_and(|confirmed| {
            desired
                .iter()
                .all(|key| confirmed.maintained.contains(key) && self.held.contains_key(key))
        });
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
        discarded: &[ChunkKey],
        held_limit: usize,
    ) -> Result<(), DisconnectReason> {
        let Some(pending) = &self.pending else {
            return Err(DisconnectReason::InvalidRequest);
        };
        if pending.manifest.id() != batch || sending {
            return Err(DisconnectReason::InvalidRequest);
        }
        if discarded
            .iter()
            .any(|key| !pending.manifest.unmaintained().contains(key))
        {
            return Err(DisconnectReason::InvalidRequest);
        }
        let added = pending
            .manifest
            .required()
            .iter()
            .filter(|key| !self.held.contains_key(key))
            .count();
        let removed = discarded
            .iter()
            .filter(|key| self.held.contains_key(key))
            .count();
        if self
            .held
            .len()
            .checked_sub(removed)
            .and_then(|len| len.checked_add(added))
            .is_none_or(|len| len > held_limit)
        {
            return Err(DisconnectReason::Capacity);
        }
        let pending = self
            .pending
            .take()
            .ok_or(DisconnectReason::InvalidRequest)?;
        let target = pending.manifest.change().target();
        for &key in pending.manifest.required() {
            self.held.insert(key, target);
        }
        for key in &pending.maintained {
            if let Some(observed) = self.held.get_mut(key) {
                *observed = target;
            }
        }
        self.discard(discarded);
        self.confirmed = Some(Confirmed {
            batch,
            at: pending.manifest.change().target(),
            maintained: pending.maintained,
        });
        Ok(())
    }

    pub(crate) fn held_len(&self) -> usize {
        self.held.len()
    }

    pub(crate) fn discard(&mut self, keys: &[ChunkKey]) {
        for key in keys {
            self.held.remove(key);
        }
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
            let maintained_before = self
                .confirmed
                .as_ref()
                .is_some_and(|confirmed| confirmed.maintained.contains(&key));
            let held = self.held.get(&key).copied();
            let Lookup::Known(snapshot) = residency.snapshot(key) else {
                if maintained_before {
                    return Ok(None);
                }
                continue;
            };
            maintained.insert(key);
            if !maintained_before
                || held.is_none()
                || held.is_some_and(|observed| {
                    snapshot.brick_changes().since(observed.seq()) != [0; 3]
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
                if !membership_changed && previous.at == target && snapshots.is_empty() {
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
                if membership_changed || previous.at == target {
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
        reconciliation.acknowledge(batch, false, &[], 16).unwrap();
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
        reconciliation.acknowledge(batch, false, &[], 16).unwrap();
        reconciliation.update_demand(&[key(0)], now);
        let later = now + wait * 10;
        assert!(!reconciliation.timed_out(later, wait));
        reconciliation.update_demand(&[key(0), key(1)], later);
        assert!(!reconciliation.timed_out(later + wait / 2, wait));
        assert!(reconciliation.timed_out(later + wait, wait));
    }

    // 缓存累积超过持有账容量时，拒绝整次回执且不截断旧事实或吞掉待确认批。
    #[test]
    fn held_capacity_failure_preserves_confirmed_facts_and_pending_batch() {
        let now = Instant::now();
        let mut reconciliation = Reconciliation::new(now);
        let first = pending(1, &[key(0)], now);
        let initial = first.manifest.id();
        reconciliation.pending = Some(first);
        reconciliation.acknowledge(initial, false, &[], 1).unwrap();
        let mut next = pending(2, &[key(1)], now);
        let batch = next.manifest.id();
        let at = next.manifest.change().target();
        next.manifest = BatchManifest::range(batch, at, at, vec![key(1)], vec![key(0)]).unwrap();
        reconciliation.pending = Some(next);
        assert!(matches!(
            reconciliation.acknowledge(batch, false, &[], 1),
            Err(DisconnectReason::Capacity)
        ));
        assert_eq!(reconciliation.held.len(), 1);
        assert!(reconciliation.held.contains_key(&key(0)));
        assert_eq!(reconciliation.confirmed.as_ref().unwrap().batch, initial);
        assert_eq!(
            reconciliation.pending.as_ref().unwrap().manifest.id(),
            batch
        );
        reconciliation
            .acknowledge(batch, false, &[key(0)], 1)
            .unwrap();
        assert_eq!(reconciliation.held.len(), 1);
        assert!(reconciliation.held.contains_key(&key(1)));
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
        reconciliation.acknowledge(batch, false, &[], 16).unwrap();
        reconciliation.update_demand(&[key(0)], now);
        let later = now + wait * 10;
        reconciliation.pending = Some(pending(2, &[key(0)], later));
        reconciliation.update_demand(&[key(0)], later + wait / 2);
        assert!(!reconciliation.timed_out(later + wait / 2, wait));
        assert!(reconciliation.timed_out(later + wait, wait));
    }
}
