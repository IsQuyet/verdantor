use std::{
    collections::VecDeque,
    num::{NonZeroU32, NonZeroU64},
};

use net::{
    AuditEnd, AuditId, BatchId, ClientControl, HoldingBoundary, HoldingDigest, SubscriptionId,
};
use space::ChunkKey;

use crate::{ClientError, ClientFault, ClientLimits};

pub(crate) enum Fact {
    Installed {
        batch: BatchId,
        discarded: Box<[ChunkKey]>,
    },
    Discarded {
        subscription: SubscriptionId,
        keys: Box<[ChunkKey]>,
    },
}

impl Fact {
    fn bytes(&self) -> usize {
        size_of::<QueuedFact>()
            + match self {
                Self::Installed { discarded, .. } => size_of_val(discarded.as_ref()),
                Self::Discarded { keys, .. } => size_of_val(keys.as_ref()),
            }
    }

    fn subscription(&self) -> SubscriptionId {
        match self {
            Self::Installed { batch, .. } => batch.subscription(),
            Self::Discarded { subscription, .. } => *subscription,
        }
    }

    fn control(&self, fact: NonZeroU64) -> ClientControl {
        match self {
            Self::Installed { batch, discarded } => ClientControl::Installed {
                fact,
                batch: *batch,
                discarded: discarded.clone(),
            },
            Self::Discarded { subscription, keys } => ClientControl::Discarded {
                fact,
                subscription: *subscription,
                keys: keys.clone(),
            },
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum AuditBarrier {
    Frozen {
        round: AuditId,
        boundary: HoldingBoundary,
        through: Option<NonZeroU64>,
        digest: HoldingDigest,
        page_entries: NonZeroU32,
    },
    Ended {
        round: AuditId,
        end: AuditEnd,
    },
}

impl AuditBarrier {
    fn round(self) -> AuditId {
        match self {
            Self::Frozen { round, .. } | Self::Ended { round, .. } => round,
        }
    }

    fn control(self) -> ClientControl {
        match self {
            Self::Frozen {
                round,
                boundary,
                through,
                digest,
                page_entries,
            } => ClientControl::AuditFrozen {
                round,
                boundary,
                through,
                digest,
                page_entries,
            },
            Self::Ended { round, end } => ClientControl::AuditEnded { round, end },
        }
    }
}

pub(crate) enum QueuedFact {
    Numbered { serial: NonZeroU64, fact: Fact },
    Barrier(AuditBarrier),
}

impl QueuedFact {
    pub(crate) fn control(&self) -> ClientControl {
        match self {
            Self::Numbered { serial, fact } => fact.control(*serial),
            Self::Barrier(barrier) => barrier.control(),
        }
    }

    fn subscription(&self) -> SubscriptionId {
        match self {
            Self::Numbered { fact, .. } => fact.subscription(),
            Self::Barrier(barrier) => barrier.round().subscription(),
        }
    }
}

#[derive(Default)]
pub(crate) struct Facts {
    queue: VecDeque<QueuedFact>,
    bytes: usize,
    count: usize,
    barriers: usize,
}

impl Facts {
    pub(crate) fn check(&self, fact: &Fact, limits: ClientLimits) -> Result<(), ClientError> {
        if self.count >= limits.pending_facts.get()
            || self
                .bytes
                .checked_add(fact.bytes())
                .is_none_or(|bytes| bytes > limits.pending_fact_bytes.get())
        {
            return Err(ClientError::FactCapacity);
        }
        Ok(())
    }

    // 实际事实与审计屏障分别占额，满载事实仍保留本轮两个预留屏障槽。
    pub(crate) fn push(&mut self, serial: NonZeroU64, fact: Fact) {
        self.bytes += fact.bytes();
        self.count += 1;
        self.queue.push_back(QueuedFact::Numbered { serial, fact });
    }

    pub(crate) fn push_barrier(&mut self, barrier: AuditBarrier) -> Result<(), ClientFault> {
        if self.barriers == 2 {
            return Err(ClientFault::AuditProtocol);
        }
        self.barriers += 1;
        self.queue.push_back(QueuedFact::Barrier(barrier));
        Ok(())
    }

    pub(crate) fn front(&self) -> Option<&QueuedFact> {
        self.queue.front()
    }

    pub(crate) fn pop(&mut self) {
        match self.queue.pop_front() {
            Some(QueuedFact::Numbered { fact, .. }) => {
                self.bytes -= fact.bytes();
                self.count -= 1;
            }
            Some(QueuedFact::Barrier(_)) => self.barriers -= 1,
            None => {}
        }
    }

    pub(crate) fn installed(&self, subscription: SubscriptionId) -> bool {
        self.queue.iter().any(|entry| matches!(entry, QueuedFact::Numbered { fact: Fact::Installed { batch, .. }, .. } if batch.subscription() == subscription))
    }

    pub(crate) fn contains_subscription(&self, subscription: SubscriptionId) -> bool {
        self.queue
            .iter()
            .any(|entry| entry.subscription() == subscription)
    }
}
