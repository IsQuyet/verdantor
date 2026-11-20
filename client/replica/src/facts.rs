use std::{collections::VecDeque, num::NonZeroU64};

use net::{BatchId, ClientControl, SubscriptionId};
use space::ChunkKey;

use crate::{ClientError, ClientLimits};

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

pub(crate) struct QueuedFact {
    serial: NonZeroU64,
    fact: Fact,
}

impl QueuedFact {
    pub(crate) fn control(&self) -> ClientControl {
        self.fact.control(self.serial)
    }
}

#[derive(Default)]
pub(crate) struct Facts {
    queue: VecDeque<QueuedFact>,
    bytes: usize,
}

impl Facts {
    pub(crate) fn check(&self, fact: &Fact, limits: ClientLimits) -> Result<(), ClientError> {
        if self.queue.len() >= limits.pending_facts.get()
            || self
                .bytes
                .checked_add(fact.bytes())
                .is_none_or(|bytes| bytes > limits.pending_fact_bytes.get())
        {
            return Err(ClientError::FactCapacity);
        }
        Ok(())
    }

    // 调用者在改变实际持有状态前已预检同一事实，不在此处吞掉已发生的变化。
    pub(crate) fn push(&mut self, serial: NonZeroU64, fact: Fact) {
        self.bytes += fact.bytes();
        self.queue.push_back(QueuedFact { serial, fact });
    }

    pub(crate) fn front(&self) -> Option<&QueuedFact> {
        self.queue.front()
    }

    pub(crate) fn pop(&mut self) {
        if let Some(fact) = self.queue.pop_front() {
            self.bytes -= fact.fact.bytes();
        }
    }

    pub(crate) fn installed(&self, subscription: SubscriptionId) -> bool {
        self.queue.iter().any(|entry| matches!(entry.fact, Fact::Installed { batch, .. } if batch.subscription() == subscription))
    }
}
