use std::{num::NonZeroU64, time::Instant};

use net::{BatchChange, BatchId, BatchManifest, SubscriptionId};
use space::ChunkKey;
use voxel::Lookup;
use world::Residency;
use world_state::CommitPoint;
use worldgen::Generator;

use crate::DisconnectReason;

/// 发送中的清单和已确认基底分别保存，传输接纳不推进客户端事实。
pub(crate) struct Reconciliation {
    confirmed: Option<(BatchId, CommitPoint)>,
    pending: Option<BatchManifest>,
    pub(crate) started: Instant,
}

impl Reconciliation {
    pub(crate) const fn new(now: Instant) -> Self {
        Self {
            confirmed: None,
            pending: None,
            started: now,
        }
    }

    pub(crate) fn waiting(&self) -> bool {
        self.confirmed.is_none() || self.pending.is_some()
    }

    pub(crate) fn acknowledge(
        &mut self,
        batch: BatchId,
        sending: bool,
    ) -> Result<(), DisconnectReason> {
        if self
            .confirmed
            .is_some_and(|(previous, _)| previous == batch)
        {
            return Ok(());
        }
        let Some(pending) = &self.pending else {
            return Err(DisconnectReason::InvalidRequest);
        };
        if pending.id() != batch || sending {
            return Err(DisconnectReason::InvalidRequest);
        }
        self.confirmed = Some((batch, pending.change().target()));
        self.pending = None;
        Ok(())
    }

    pub(crate) fn prepare<G: Generator + 'static>(
        &mut self,
        id: SubscriptionId,
        keys: &[ChunkKey],
        residency: &Residency<G>,
        now: Instant,
    ) -> Result<Option<(BatchManifest, Vec<world_state::ChunkSnapshot>)>, DisconnectReason> {
        if self.pending.is_some() {
            return Ok(None);
        }
        let target = residency.published_at();
        if self.confirmed.is_some_and(|(_, at)| at == target) {
            return Ok(None);
        }
        let mut snapshots = Vec::new();
        for &key in keys {
            let Lookup::Known(snapshot) = residency.snapshot(key) else {
                return Ok(None);
            };
            if self
                .confirmed
                .is_none_or(|(_, base)| snapshot.brick_changes().since(base.seq()) != [0; 3])
            {
                snapshots.push(snapshot);
            }
        }
        let (serial, change) = match self.confirmed {
            None => (NonZeroU64::MIN, BatchChange::Snapshot { at: target }),
            Some((previous, base)) => (
                previous
                    .serial()
                    .get()
                    .checked_add(1)
                    .and_then(NonZeroU64::new)
                    .ok_or(DisconnectReason::InvalidRequest)?,
                BatchChange::Delta { base, target },
            ),
        };
        let manifest = BatchManifest::new(
            BatchId::new(id, serial),
            change,
            snapshots
                .iter()
                .map(world_state::ChunkSnapshot::key)
                .collect(),
        )
        .map_err(|_| DisconnectReason::InvalidRequest)?;
        self.pending = Some(manifest.clone());
        if self.confirmed.is_some() {
            self.started = now;
        }
        Ok(Some((manifest, snapshots)))
    }
}
