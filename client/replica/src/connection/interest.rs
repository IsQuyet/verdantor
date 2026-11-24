use net::{
    InterestApproval, InterestCapacity, InterestRequest, InterestResponse, InterestVersion,
    SubscriptionId,
};
use space::ChunkKey;

use crate::ClientFault;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Interest {
    pub(super) center: ChunkKey,
    pub(super) display_radius: u32,
    pub(super) required_input_halo: u32,
    pub(super) retention_extra: u32,
    pub(super) priority: u8,
}

impl Interest {
    pub(super) fn request(
        self,
        version: InterestVersion,
        capacity: InterestCapacity,
    ) -> InterestRequest {
        InterestRequest::new(
            version,
            self.center,
            self.display_radius,
            self.required_input_halo,
            self.retention_extra,
            self.priority,
            capacity,
        )
    }

    pub(super) fn matches_request(self, request: InterestRequest) -> bool {
        self.center == request.center()
            && self.display_radius == request.display_radius()
            && self.required_input_halo == request.required_input_halo()
            && self.retention_extra == request.retention_extra()
            && self.priority == request.priority()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct InterestState {
    pub(super) next_version: Option<InterestVersion>,
    pub(super) last_request: Option<InterestRequest>,
    pub(super) processed_version: Option<InterestVersion>,
    pub(super) approval: Option<InterestApproval>,
    pub(super) retry_pending: bool,
}

impl InterestState {
    pub(super) const fn new() -> Self {
        Self {
            next_version: Some(InterestVersion::new(std::num::NonZeroU64::MIN)),
            last_request: None,
            processed_version: None,
            approval: None,
            retry_pending: false,
        }
    }

    pub(super) fn restart(&mut self) {
        *self = Self::new();
    }

    pub(super) fn validate_approval(
        &self,
        subscription: SubscriptionId,
        incoming: InterestApproval,
        capacity: InterestCapacity,
    ) -> Result<(), ClientFault> {
        let Some(request) = self.last_request else {
            return Err(ClientFault::InterestProtocol);
        };
        if incoming.subscription() != subscription
            || incoming.capacity() != capacity
            || incoming.request_version() > request.version()
            || (incoming.request_version() == request.version() && incoming.request() != request)
            || self.approval.is_some_and(|current| {
                current.request_version() == incoming.request_version() && current != incoming
            })
        {
            return Err(ClientFault::InterestProtocol);
        }
        Ok(())
    }

    pub(super) fn receive(
        &mut self,
        response: InterestResponse,
        capacity: InterestCapacity,
    ) -> Result<(), ClientFault> {
        let Some(request) = self.last_request else {
            return Err(ClientFault::InterestProtocol);
        };
        let processed = response.processed_version();
        if processed > request.version() {
            return Err(ClientFault::InterestProtocol);
        }
        if let Some(approval) = response.approved() {
            self.validate_approval(response.subscription(), approval, capacity)?;
        }
        if self
            .processed_version
            .is_some_and(|previous| processed <= previous)
        {
            return Ok(());
        }
        if let (Some(current), Some(incoming)) = (self.approval, response.approved())
            && incoming.request_version() < current.request_version()
        {
            return Err(ClientFault::InterestProtocol);
        }
        self.processed_version = Some(processed);
        if let Some(approved) = response.approved() {
            self.approval = Some(approved);
        }
        Ok(())
    }
}
