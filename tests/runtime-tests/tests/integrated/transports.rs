use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
    mpsc,
};

use net::{
    ChunkResult, ClientControl, ClientTransport, LocalClient, LocalServer, PayloadSharing,
    ReceiveError, SendRejected, ServerControl, ServerTransport, SubscriptionId,
};
use space::ChunkKey;

pub(super) struct PanickingTransport {
    pub(super) inner: LocalServer,
    pub(super) panic: Arc<AtomicBool>,
    pub(super) triggered: mpsc::Sender<()>,
}

impl ServerTransport for PanickingTransport {
    fn payload_sharing(&self) -> PayloadSharing {
        self.inner.payload_sharing()
    }

    fn try_send_control(
        &mut self,
        message: ServerControl,
    ) -> Result<(), SendRejected<ServerControl>> {
        self.inner.try_send_control(message)
    }

    fn try_send_chunk(&mut self, message: ChunkResult) -> Result<(), SendRejected<ChunkResult>> {
        self.inner.try_send_chunk(message)
    }

    fn try_receive(&mut self, limits: net::ReceiveLimits) -> Result<ClientControl, ReceiveError> {
        if self.panic.load(Ordering::Acquire) {
            let _ = self.triggered.send(());
            panic!("模拟线程传输故障注入");
        }
        self.inner.try_receive(limits)
    }
}

#[derive(Default)]
pub(super) struct AuditEvidence {
    pub(super) pages: AtomicUsize,
    pub(super) dropped: AtomicBool,
    pub(super) reconciled: AtomicBool,
    pub(super) closed: AtomicBool,
    pub(super) full_after_close: AtomicBool,
}

pub(super) struct LedgerDriftTransport {
    pub(super) inner: LocalServer,
    pub(super) evidence: Arc<AuditEvidence>,
}

impl ServerTransport for LedgerDriftTransport {
    fn payload_sharing(&self) -> PayloadSharing {
        self.inner.payload_sharing()
    }

    fn try_send_control(
        &mut self,
        message: ServerControl,
    ) -> Result<(), SendRejected<ServerControl>> {
        let reconciled = matches!(
            &message,
            ServerControl::AuditFinish {
                outcome: net::AuditOutcome::Reconciled,
                ..
            }
        );
        let closed = matches!(
            &message,
            ServerControl::AuditClosed {
                outcome: net::AuditOutcome::Reconciled,
                ..
            }
        );
        self.inner.try_send_control(message)?;
        if reconciled {
            self.evidence.reconciled.store(true, Ordering::Release);
        }
        if closed {
            self.evidence.closed.store(true, Ordering::Release);
        }
        Ok(())
    }

    fn try_send_chunk(&mut self, message: ChunkResult) -> Result<(), SendRejected<ChunkResult>> {
        let refill = self.evidence.closed.load(Ordering::Acquire)
            && message.update.kind() == world_state::ChunkUpdateKind::Full;
        self.inner.try_send_chunk(message)?;
        if refill {
            self.evidence
                .full_after_close
                .store(true, Ordering::Release);
        }
        Ok(())
    }

    fn try_receive(&mut self, limits: net::ReceiveLimits) -> Result<ClientControl, ReceiveError> {
        let message = self.inner.try_receive(limits)?;
        if matches!(message, ClientControl::AuditPage { .. }) {
            self.evidence.pages.fetch_add(1, Ordering::AcqRel);
        }
        if let ClientControl::Discarded {
            fact, subscription, ..
        } = &message
            && !self.evidence.dropped.swap(true, Ordering::AcqRel)
        {
            // 模拟持有账漏删，保持连续事实号，使单条协议校验无法暴露漂移。
            return Ok(ClientControl::Discarded {
                fact: *fact,
                subscription: *subscription,
                keys: Box::new([]),
            });
        }
        Ok(message)
    }
}

#[derive(Default)]
pub(super) struct CacheEvidence {
    pub(super) targets: Mutex<Vec<(net::BatchId, world_state::ChunkTarget)>>,
    pub(super) transfers: Mutex<Vec<(net::BatchId, ChunkKey, world_state::ChunkRevisionId)>>,
    pub(super) repairs: Mutex<Vec<(net::BatchId, ChunkKey, world_state::ChunkRevisionId)>>,
    pub(super) installed: Mutex<Vec<net::BatchId>>,
    pub(super) replace_claim: Mutex<Option<(ChunkKey, world_state::ChunkContentId)>>,
    pub(super) pages: AtomicUsize,
}

pub(super) struct CacheTransport {
    pub(super) inner: LocalServer,
    pub(super) evidence: Arc<CacheEvidence>,
}

impl ServerTransport for CacheTransport {
    fn payload_sharing(&self) -> PayloadSharing {
        self.inner.payload_sharing()
    }

    fn try_send_control(
        &mut self,
        message: ServerControl,
    ) -> Result<(), SendRejected<ServerControl>> {
        let target = match &message {
            ServerControl::CachedTarget { batch, target } => {
                Some((*batch, target.as_ref().clone()))
            }
            _ => None,
        };
        self.inner.try_send_control(message)?;
        if let Some(target) = target {
            self.evidence.targets.lock().unwrap().push(target);
        }
        Ok(())
    }

    fn try_send_chunk(&mut self, message: ChunkResult) -> Result<(), SendRejected<ChunkResult>> {
        let transfer = (
            message.batch,
            message.update.key(),
            message.update.revision(),
        );
        assert_eq!(message.update.kind(), world_state::ChunkUpdateKind::Full);
        self.inner.try_send_chunk(message)?;
        self.evidence.transfers.lock().unwrap().push(transfer);
        Ok(())
    }

    fn try_receive(&mut self, limits: net::ReceiveLimits) -> Result<ClientControl, ReceiveError> {
        let mut message = self.inner.try_receive(limits)?;
        match &mut message {
            ClientControl::CachePage { entries, .. } => {
                self.evidence.pages.fetch_add(1, Ordering::AcqRel);
                if let Some((key, content)) = *self.evidence.replace_claim.lock().unwrap() {
                    for entry in entries.iter_mut() {
                        if entry.key == key {
                            // 模拟缓存索引仍报价原哈希，实际缓存载荷已经损坏。
                            entry.content = content;
                        }
                    }
                }
            }
            ClientControl::MissingBase { batch, key, target } => {
                self.evidence
                    .repairs
                    .lock()
                    .unwrap()
                    .push((*batch, *key, *target));
            }
            ClientControl::Installed { batch, .. } => {
                self.evidence.installed.lock().unwrap().push(*batch);
            }
            _ => {}
        }
        Ok(message)
    }
}

#[derive(Default)]
pub(super) struct InterestEvidence {
    pub(super) results: Mutex<Vec<net::InterestResponse>>,
    pub(super) received_results: Mutex<Vec<net::InterestResponse>>,
    pub(super) manifests: Mutex<Vec<net::BatchManifest>>,
    pub(super) installed: Mutex<Vec<net::BatchId>>,
    pub(super) cancelled: Mutex<Vec<SubscriptionId>>,
    pub(super) chunks_open: AtomicBool,
}

pub(super) struct InterestTransport {
    pub(super) inner: LocalServer,
    pub(super) evidence: Arc<InterestEvidence>,
}

impl ServerTransport for InterestTransport {
    fn payload_sharing(&self) -> PayloadSharing {
        self.inner.payload_sharing()
    }

    fn try_send_control(
        &mut self,
        message: ServerControl,
    ) -> Result<(), SendRejected<ServerControl>> {
        let result = match &message {
            ServerControl::InterestResult(response) => Some(**response),
            _ => None,
        };
        let manifest = match &message {
            ServerControl::Manifest(manifest) => Some(manifest.clone()),
            _ => None,
        };
        self.inner.try_send_control(message)?;
        if let Some(result) = result {
            self.evidence.results.lock().unwrap().push(result);
        }
        if let Some(manifest) = manifest {
            self.evidence.manifests.lock().unwrap().push(manifest);
        }
        Ok(())
    }

    fn try_send_chunk(&mut self, message: ChunkResult) -> Result<(), SendRejected<ChunkResult>> {
        if !self.evidence.chunks_open.load(Ordering::Acquire) {
            return Err(SendRejected::Full(message));
        }
        self.inner.try_send_chunk(message)
    }

    fn try_receive(&mut self, limits: net::ReceiveLimits) -> Result<ClientControl, ReceiveError> {
        let message = self.inner.try_receive(limits)?;
        match &message {
            ClientControl::Installed { batch, .. } => {
                self.evidence.installed.lock().unwrap().push(*batch);
            }
            ClientControl::Cancel(subscription) => {
                self.evidence.cancelled.lock().unwrap().push(*subscription);
            }
            _ => {}
        }
        Ok(message)
    }
}

pub(super) struct InterestClientTransport {
    pub(super) inner: LocalClient,
    pub(super) evidence: Arc<InterestEvidence>,
}

impl ClientTransport for InterestClientTransport {
    fn payload_sharing(&self) -> PayloadSharing {
        self.inner.payload_sharing()
    }

    fn try_send(&mut self, message: ClientControl) -> Result<(), SendRejected<ClientControl>> {
        self.inner.try_send(message)
    }

    fn try_receive_control(
        &mut self,
        limits: net::ReceiveLimits,
    ) -> Result<ServerControl, ReceiveError> {
        let message = self.inner.try_receive_control(limits)?;
        if let ServerControl::InterestResult(response) = &message {
            self.evidence
                .received_results
                .lock()
                .unwrap()
                .push(**response);
        }
        Ok(message)
    }

    fn try_receive_chunk(
        &mut self,
        limits: net::ReceiveLimits,
    ) -> Result<ChunkResult, ReceiveError> {
        self.inner.try_receive_chunk(limits)
    }
}
