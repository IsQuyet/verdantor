use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use net::{
    ChunkResult, ClientControl, PayloadSharing, ReceiveError, ReceiveLimits, SendRejected,
    ServerControl, ServerTransport,
};

use crate::{AcceptRejected, ServerAcceptor};

pub(super) struct ProbeTransport {
    pub(super) identity: Arc<()>,
    pub(super) drops: Arc<AtomicUsize>,
    pub(super) reentered: Arc<AtomicBool>,
    pub(super) on_drop: Option<ServerAcceptor>,
    pub(super) panic_on_drop: bool,
}

impl ProbeTransport {
    pub(super) fn new() -> Self {
        Self {
            identity: Arc::new(()),
            drops: Arc::new(AtomicUsize::new(0)),
            reentered: Arc::new(AtomicBool::new(false)),
            on_drop: None,
            panic_on_drop: false,
        }
    }
}

impl ServerTransport for ProbeTransport {
    fn payload_sharing(&self) -> PayloadSharing {
        PayloadSharing::Shared
    }

    fn try_send_control(&mut self, _: ServerControl) -> Result<(), SendRejected<ServerControl>> {
        Ok(())
    }

    fn try_send_chunk(&mut self, _: ChunkResult) -> Result<(), SendRejected<ChunkResult>> {
        Ok(())
    }

    fn try_receive(&mut self, _: ReceiveLimits) -> Result<ClientControl, ReceiveError> {
        Err(ReceiveError::Empty)
    }
}

impl Drop for ProbeTransport {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::Relaxed);
        if let Some(acceptor) = &self.on_drop {
            let Err(AcceptRejected::Closed(_)) = acceptor.accept(Self::new()) else {
                panic!("关闭端点析构期间接纳入口应已关闭");
            };
            self.reentered.store(true, Ordering::Release);
        }
        assert!(!self.panic_on_drop, "未安装端点析构故障注入");
    }
}
